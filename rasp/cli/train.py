"""Train and evaluate RaSP.

    python -m rasp.cli.train --dataset ml_1m

Every run writes:
    <result_dir>/logs/<run>.csv       losses and validation metrics of every epoch
    <result_dir>/configs/<run>.json   all arguments and all metrics of the run
    <result_dir>/summary.csv          one appended row: run, validation and test metrics (4 decimals)
    <checkpoint_dir>/<run>.pt         the model of the best validation epoch
"""

import argparse
import json
import os
import time

import pandas as pd
import torch

from rasp.data.dataset import USER_ATTRIBUTES, load_data, move_to_device
from rasp.models.rasp import RaSP
from rasp.trainers.trainer import fit
from rasp.utils.argument import get_main_arguments, get_model_arguments, get_train_arguments
from rasp.utils.metrics import compute_metrics, predict_probabilities
from rasp.utils.utils import choose_device, set_seed

# Columns of summary.csv; everything else is in <result_dir>/configs/<run>.json
SUMMARY_COLUMNS = [
    "run_name", "tag", "dataset", "features", "alpha_used", "seed", "best_epoch",
    "valid_auc", "test_auc", "test_logloss",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate RaSP.")
    get_main_arguments(parser)
    get_model_arguments(parser)
    get_train_arguments(parser)
    return parser.parse_args()


def feature_names(args):
    """Branches in use, e.g. user+item+category+text+profile."""
    features = "user+item+category"
    if args.use_text:
        features += "+text"
    if args.use_profile:
        features += "+profile"
    if args.dataset in USER_ATTRIBUTES:
        features += "+attributes"
    return features


def append_summary(row, path):
    """Append one row to the summary table, creating it if needed."""
    new_row = pd.DataFrame([row])
    if os.path.exists(path):
        table = pd.concat([pd.read_csv(path), new_row], ignore_index=True)
    else:
        table = new_row
    table.to_csv(path, index=False)


def save_results(run_name, record, best_state, log_rows, args):
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.join(args.result_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(args.result_dir, "configs"), exist_ok=True)
    torch.save(best_state, os.path.join(args.checkpoint_dir, run_name + ".pt"))
    pd.DataFrame(log_rows).to_csv(os.path.join(args.result_dir, "logs", run_name + ".csv"), index=False)
    with open(os.path.join(args.result_dir, "configs", run_name + ".json"), "w", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2)

    summary_row = {}
    for column in SUMMARY_COLUMNS:
        value = record[column]
        if isinstance(value, float):
            value = round(value, 4)
        summary_row[column] = value
    append_summary(summary_row, os.path.join(args.result_dir, "summary.csv"))


def main():
    args = parse_args()
    features = feature_names(args)
    # Alignment needs the text branch
    alpha = args.alpha if args.use_text else 0.0

    # The tag keeps runs started in the same second with different settings apart
    tag_name = "_" + args.tag if args.tag else ""
    run_name = f"{args.dataset}_{features}_seed{args.seed}{tag_name}_{time.strftime('%m%d-%H%M%S')}"
    print("run:", run_name)
    print(f"features: {features}; alignment weight alpha = {alpha:g}")

    set_seed(args.seed)
    device = choose_device(args.device)
    print("device:", device)

    data = move_to_device(load_data(args), device)
    print(f"users {data.num_users}, items {data.num_items}, categories {data.num_categories}; "
          f"train {len(data.train_index)}, valid {len(data.valid_index)}, test {len(data.test_index)}")

    model = RaSP(data, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state, best_epoch, log_rows = fit(model, data, optimizer, alpha, args)

    # Evaluate the best epoch on the validation and test sets
    model.load_state_dict(best_state)
    results = {}
    for name, index in [("valid", data.valid_index), ("test", data.test_index)]:
        labels = data.labels[index].cpu().numpy()
        results[name] = compute_metrics(labels, predict_probabilities(model, data, index))
    print(f"best epoch {best_epoch}: test AUC {results['test']['auc']:.4f}, "
          f"LogLoss {results['test']['logloss']:.4f}")

    record = {"run_name": run_name, "best_epoch": best_epoch, "features": features, "alpha_used": alpha}
    record.update(vars(args))
    for name, metrics in results.items():
        for key, value in metrics.items():
            record[name + "_" + key] = value
    save_results(run_name, record, best_state, log_rows, args)


if __name__ == "__main__":
    main()
