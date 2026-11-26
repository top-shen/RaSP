"""Per-user chronological split.

The ratings of each user are sorted by time (ties broken by row order). The
last 10% go to the test set and the 10% before them to the validation set.
Users with at least three ratings get at least one validation and one test
rating; users with two ratings get one test rating; users with one rating stay
in the training set. Every method in the paper reads the same split file.

Usage (repository root):
    python -m rasp.data.split --dataset all
The split is also created automatically on the first training run.
"""

import argparse
import os

import numpy as np
import pandas as pd

from rasp.utils.argument import DATASETS


def chronological_split(users, timestamps):
    """Row numbers of the train, validation, and test ratings."""
    order = np.lexsort((np.arange(len(users)), timestamps, users))
    part = np.zeros(len(users), dtype=np.int8)   # 0 train, 1 valid, 2 test
    sorted_users = users[order]
    starts = np.flatnonzero(np.r_[True, sorted_users[1:] != sorted_users[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for start, end in zip(starts, ends):
        size = end - start
        if size == 1:
            continue
        held = max(1, int(round(size * 0.1)))
        if size == 2:
            part[order[end - 1]] = 2
            continue
        part[order[end - held:end]] = 2
        part[order[end - 2 * held:end - held]] = 1
    return np.flatnonzero(part == 0), np.flatnonzero(part == 1), np.flatnonzero(part == 2)


def check_chronology(users, timestamps, train, valid, test):
    """For every user, training ratings are not later than validation ratings, and those not later than test ratings."""
    if len(train) + len(valid) + len(test) != len(users) or len(np.unique(np.r_[train, valid, test])) != len(users):
        raise ValueError("The split does not cover every rating exactly once.")
    latest_train = pd.Series(timestamps[train]).groupby(users[train]).max()
    earliest_valid = pd.Series(timestamps[valid]).groupby(users[valid]).min()
    latest_valid = pd.Series(timestamps[valid]).groupby(users[valid]).max()
    earliest_test = pd.Series(timestamps[test]).groupby(users[test]).min()
    pairs = [(latest_train, earliest_valid), (latest_valid, earliest_test), (latest_train, earliest_test)]
    for earlier, later in pairs:
        pair = pd.concat([earlier, later], axis=1, join="inner")
        if (pair.iloc[:, 0] > pair.iloc[:, 1]).any():
            raise ValueError("Some user has a training or validation rating later than a held-out rating.")


def split_ratings(ratings):
    """Split an interaction table with uid and timestamp columns."""
    users = pd.factorize(ratings["uid"])[0]
    timestamps = ratings["timestamp"].to_numpy()
    train, valid, test = chronological_split(users, timestamps)
    check_chronology(users, timestamps, train, valid, test)
    return train, valid, test


def split_path(split_dir, dataset):
    return os.path.join(split_dir, dataset + "_split.npz")


def save_split(path, train, valid, test):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, train=train, valid=valid, test=test)


def main():
    parser = argparse.ArgumentParser(description="Create the per-user chronological split.")
    parser.add_argument("--dataset", default="all", choices=DATASETS + ["all"])
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--split_dir", default="data/splits")
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    for dataset in datasets:
        ratings = pd.read_csv(os.path.join(args.data_dir, dataset + "_clean.csv"))
        train, valid, test = split_ratings(ratings)
        save_split(split_path(args.split_dir, dataset), train, valid, test)
        labels = ratings["label"].to_numpy() > 0
        print(f"{dataset}: {len(ratings)} ratings")
        for name, rows in [("train", train), ("valid", valid), ("test", test)]:
            print(f"  {name:<5} {len(rows):>8}  share {len(rows) / len(ratings):.3f}  "
                  f"positive rate {labels[rows].mean():.4f}")


if __name__ == "__main__":
    main()
