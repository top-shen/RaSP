# Reproducing RaSP

This guide maps the experiments in the paper to repository commands and
artifacts. Run commands from the repository root on Linux.

## 1. Prepare Inputs

Build the tables described in [data/README.md](../data/README.md). Then
encode the item texts with the frozen Qwen3-Embedding-4B (texts truncated to
512 tokens, last-token hidden state, 2560 dimensions):

```bash
python -m rasp.cli.encode --dataset all
```

The vectors are written to `data/embeddings/<dataset>_qwen3_4b.npz` and are
L2-normalized when loaded.

## 2. Split

Each user's ratings are sorted by time. The last 10% go to the test set and the
10% before them to the validation set; users with at least three ratings keep
at least one rating in each. `python -m rasp.data.split --dataset all` writes
`data/splits/<dataset>_split.npz`; training creates the file automatically if
it is missing.

## 3. Hyperparameter Search

`experiments/search/run_search.bash` runs the same 20 trials of learning rate,
d, dropout, and batch size on every dataset with seed 2026. The trial with the
highest validation AUC is selected:

| Dataset | lr | d | dropout | batch size |
| --- | --- | --- | --- | --- |
| ML-1M | 3e-4 | 128 | 0.2 | 4096 |
| Goodreads Comics | 3e-4 | 64 | 0.1 | 1024 |
| Amazon Video Games | 3e-4 | 64 | 0.1 | 1024 |

The other hyperparameters are fixed to the defaults in
`rasp/utils/argument.py`:

| Argument | Meaning | Default |
| --- | --- | --- |
| `--alpha` | weight of the alignment loss | `0.01` |
| `--temperature` | InfoNCE temperature | `0.1` |
| `--rating_loss_weight` | weight of the rating regression loss | `0.5` |
| `--shrinkage` | shrinkage constant of the match score | `5` |
| `--adapter_hidden` | hidden size of the Adapter | `256` |
| `--mlp_hidden_1`, `--mlp_hidden_2` | hidden sizes of the MLP | `256`, `128` |
| `--weight_decay` | AdamW weight decay | `1e-4` |
| `--max_epochs`, `--patience` | epoch limit and early-stopping patience | `50`, `5` |

## 4. Main Results

`experiments/<dataset>/rasp.bash` trains RaSP with the selected
hyperparameters and five seeds (`2026 2027 2028 2029 2030`). Early stopping
and model selection use the validation AUC; the best epoch is evaluated on the
test set. Results are appended to `results/main/summary.csv`, and the full
arguments and unrounded metrics of every run are in
`results/main/configs/<run>.json`.

## 5. Ablation

`experiments/ablation/run_ablation.bash` removes one component at a time:

| Tag | Variant | Arguments |
| --- | --- | --- |
| `no_align` | w/o semantic-ID alignment | `--alpha 0` |
| `no_profile` | w/o profile branch and match score | `--use_profile false` |
| `no_seminit` | w/o semantic ID initialization | `--id_init random` |
| `no_aux` | w/o rating regression | `--rating_loss_weight 0` |
| `no_semantic` | w/o LLM semantics | `--use_text false --use_profile false --id_init random` |

## 6. Sensitivity

`experiments/sensitivity/run_ml_1m_sensitivity.bash` varies α and β on ML-1M
over `{0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1}`. Only the non-default,
non-zero values are run: 0 is the `no_align` / `no_aux` ablation, and the
defaults are the main run.

## 7. Training Efficiency

Use a dedicated NVIDIA A800 with Python 3.11 and PyTorch 2.6.0. Prepare the
ML-1M tables and start with no cached ML-1M embeddings. On the designated GPU,
run the encoder and one training run in sequence.

```bash
export CUDA_VISIBLE_DEVICES=0
time python -m rasp.cli.encode --dataset ml_1m
time SEED_LIST=2026 bash experiments/ml_1m/rasp.bash
```

Use the sum of the elapsed times for item encoding and CTR training. Data
preprocessing is excluded from the reported total.
