#!/usr/bin/env bash
set -euo pipefail

# Hyperparameter search: the same 20 trials on every dataset with seed 2026. Pick the
# trial with the highest valid_auc in results/search/configs/*.json (summary.csv rounds
# to 4 decimals). Trial 1 is the default of rasp/utils/argument.py; the other 19 are
# drawn without replacement from lr {3e-4, 1e-3, 3e-3} x d {32, 64, 128} x
# dropout {0.1, 0.2, 0.4} x batch {1024, 4096}. Selected: trial 8 on ML-1M, trial 7
# on Goodreads and Video Games.
gpu_id=${GPU_ID:-0}
dataset_list=(${DATASET_LIST:-goodreads_comics amazon_games ml_1m})
seed=${SEED:-2026}
result_dir=${RESULT_DIR:-results/search}

# lr dim dropout batch_size
trials=(
    "0.0003 128 0.2 1024"
    "0.0003 64 0.1 4096"
    "0.001 32 0.2 4096"
    "0.001 128 0.2 4096"
    "0.003 128 0.2 4096"
    "0.003 64 0.1 1024"
    "0.0003 64 0.1 1024"
    "0.0003 128 0.2 4096"
    "0.003 32 0.2 4096"
    "0.003 32 0.4 1024"
    "0.003 32 0.1 1024"
    "0.001 64 0.2 4096"
    "0.003 32 0.1 4096"
    "0.003 64 0.2 1024"
    "0.001 128 0.2 1024"
    "0.003 32 0.2 1024"
    "0.001 64 0.4 4096"
    "0.0003 128 0.4 1024"
    "0.0003 32 0.1 1024"
    "0.0003 32 0.4 4096"
)

for dataset in ${dataset_list[@]}
do
    for number in $(seq 1 ${#trials[@]})
    do
        read lr dim dropout batch_size <<< "${trials[$((number - 1))]}"
        python -m rasp.cli.train --dataset ${dataset} \
                    --lr ${lr} \
                    --dim ${dim} \
                    --adapter_dropout ${dropout} \
                    --mlp_dropout ${dropout} \
                    --batch_size ${batch_size} \
                    --seed ${seed} \
                    --device cuda:${gpu_id} \
                    --tag trial_${number} \
                    --result_dir ${result_dir}
    done
done
