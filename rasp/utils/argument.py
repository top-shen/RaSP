"""Command-line arguments of rasp.cli.train.

The defaults train the full RaSP model. Turning off one component gives an
ablation variant (see experiments/ablation/run_ablation.bash). The defaults of
lr, dim, dropout, and batch_size are the first trial of the hyperparameter
search; the paper runs pass the selected values explicitly.
"""

import argparse

DATASETS = ["ml_1m", "goodreads_comics", "amazon_games"]


def str2bool(text):
    """Parse true / false from the command line, e.g. --use_text false."""
    if text.lower() in ["true", "1", "yes"]:
        return True
    if text.lower() in ["false", "0", "no"]:
        return False
    raise argparse.ArgumentTypeError(f"Expected true or false, got {text}.")


def get_main_arguments(parser):
    """Dataset, paths, and device."""
    parser.add_argument("--dataset", default="ml_1m", choices=DATASETS, help="dataset name")
    parser.add_argument("--encoder", default="qwen3_4b",
                        help="encoder name in the semantic vector file <dataset>_<encoder>.npz")
    parser.add_argument("--data_dir", default="data", help="directory of the dataset tables")
    parser.add_argument("--embedding_dir", default="data/embeddings",
                        help="directory of the semantic vectors written by rasp.cli.encode")
    parser.add_argument("--split_dir", default="data/splits",
                        help="directory of the train / valid / test split, created on first use")
    parser.add_argument("--checkpoint_dir", default="checkpoints", help="where the best model is saved")
    parser.add_argument("--result_dir", default="results", help="where logs and the summary table are written")
    parser.add_argument("--device", default="auto",
                        help="auto picks CUDA, then Apple MPS, then CPU; or give cpu, cuda, cuda:1, ...")
    parser.add_argument("--tag", default="", help="group name of this run, recorded in summary.csv")
    return parser


def get_model_arguments(parser):
    """RaSP components and model size."""
    parser.add_argument("--use_text", type=str2bool, default=True,
                        help="text branch: the semantic vector passed through the Adapter")
    parser.add_argument("--use_profile", type=str2bool, default=True,
                        help="profile branch and match score from the rating-aware preference vector; needs use_text")
    parser.add_argument("--id_init", default="semantic", choices=["semantic", "random"],
                        help="initialize the user / item ID tables from semantic vectors (needs use_text) "
                             "or from a normal distribution with std 0.01")
    parser.add_argument("--alpha", type=float, default=0.01,
                        help="weight of the semantic-ID alignment loss; 0 turns alignment off")
    parser.add_argument("--temperature", type=float, default=0.1, help="InfoNCE temperature tau")
    parser.add_argument("--rating_loss_weight", type=float, default=0.5,
                        help="weight beta of the auxiliary rating regression; 0 turns it off")
    parser.add_argument("--shrinkage", type=float, default=5,
                        help="shrinkage constant lambda: the match score is divided by (history size + lambda)")
    parser.add_argument("--dim", type=int, default=128, help="dimension d of every branch")
    parser.add_argument("--adapter_hidden", type=int, default=256, help="hidden size of the Adapter")
    parser.add_argument("--adapter_dropout", type=float, default=0.2, help="dropout inside the Adapter")
    parser.add_argument("--mlp_hidden_1", type=int, default=256, help="first hidden size of the MLP")
    parser.add_argument("--mlp_hidden_2", type=int, default=128, help="second hidden size of the MLP")
    parser.add_argument("--mlp_dropout", type=float, default=0.2, help="dropout inside the MLP")
    return parser


def get_train_arguments(parser):
    """Optimization and reproducibility."""
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate of AdamW")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="weight decay of AdamW")
    parser.add_argument("--batch_size", type=int, default=1024, help="ratings per batch")
    parser.add_argument("--max_epochs", type=int, default=50, help="maximum number of epochs")
    parser.add_argument("--patience", type=int, default=5,
                        help="stop when the validation AUC has not improved for this many epochs")
    parser.add_argument("--seed", type=int, default=2026, help="seed of model initialization and shuffling")
    return parser
