"""Offline item encoding with a frozen LLM embedder (Qwen3-Embedding-4B).

    python -m rasp.cli.encode --dataset all

Encodes the text column of <data_dir>/<dataset>_items.csv and writes
<output_dir>/<dataset>_<encoder_name>.npz with two arrays:
    iid      (items,)      original item ids, in the row order of the item table
    vectors  (items, D)    float32; row k is the vector of item k

The encoder is frozen and only runs forward passes. The vectors are saved
without L2 normalization; rasp/data/dataset.py normalizes them when loading.
Datasets that already have an output file are skipped.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from rasp.utils.argument import DATASETS
from rasp.utils.utils import choose_device


def parse_args():
    parser = argparse.ArgumentParser(description="Encode item texts with a frozen LLM embedder.")
    parser.add_argument("--dataset", default="all", choices=DATASETS + ["all"])
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-Embedding-4B",
                        help="Hugging Face model id or local checkpoint path")
    parser.add_argument("--encoder_name", default="qwen3_4b",
                        help="encoder name in the output file name (--encoder of rasp.cli.train)")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--output_dir", default="data/embeddings")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512,
                        help="tokens per text; only a few long book descriptions are truncated")
    return parser.parse_args()


def load_encoder(model_name_or_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    # The item vector is the hidden state of the last token, as in Qwen3-Embedding training,
    # so pad on the left: the last position of every text is then a real token
    tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(model_name_or_path, dtype=torch.float16)
    model.to(device)
    model.eval()
    return tokenizer, model


def encode_texts(texts, tokenizer, model, device, args):
    """Encode texts and return a numpy array (texts, D) in input order."""
    # Batch texts of similar length to reduce padding, then put the vectors back in input order
    lengths = [len(text) for text in texts]
    original_positions = np.argsort(lengths)

    vectors = [None] * len(texts)
    for start in range(0, len(texts), args.batch_size):
        batch_positions = original_positions[start:start + args.batch_size]
        batch_texts = [texts[position] for position in batch_positions]

        tokens = tokenizer(batch_texts, padding=True, truncation=True,
                           max_length=args.max_length, return_tensors="pt")
        tokens = tokens.to(device)
        with torch.no_grad():
            output = model(**tokens)
        # Left padding: the last column is the last real token of every text
        batch_vectors = output.last_hidden_state[:, -1, :].float().cpu().numpy()
        for row, position in enumerate(batch_positions):
            vectors[position] = batch_vectors[row]

        batch_number = start // args.batch_size
        done = min(start + args.batch_size, len(texts))
        if batch_number % 20 == 0 or done == len(texts):
            print(f"    encoded {done} / {len(texts)}", flush=True)

    return np.stack(vectors).astype(np.float32)


def output_path(dataset, args):
    return os.path.join(args.output_dir, f"{dataset}_{args.encoder_name}.npz")


def encode_dataset(dataset, tokenizer, model, device, args):
    items = pd.read_csv(os.path.join(args.data_dir, dataset + "_items.csv"))
    texts = items["text"].tolist()
    print(f"Encoding {dataset} ({len(texts)} items) with {args.model_name_or_path}")
    start_time = time.time()
    vectors = encode_texts(texts, tokenizer, model, device, args)

    # float16 has a small range; an overflow would show up as NaN or inf
    if not np.isfinite(vectors).all():
        raise RuntimeError("NaN or inf in the vectors of " + dataset)

    path = output_path(dataset, args)
    os.makedirs(args.output_dir, exist_ok=True)
    np.savez(path, iid=items["iid"].to_numpy(), vectors=vectors)
    print(f"  saved {path}, shape {vectors.shape}, {(time.time() - start_time) / 60:.1f} minutes")


def main():
    args = parse_args()
    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    pending = []
    for dataset in datasets:
        if os.path.exists(output_path(dataset, args)):
            print("exists, skipped: " + output_path(dataset, args))
        else:
            pending.append(dataset)
    if len(pending) == 0:
        return

    device = choose_device("auto")
    print("device:", device)
    tokenizer, model = load_encoder(args.model_name_or_path, device)
    for dataset in pending:
        encode_dataset(dataset, tokenizer, model, device, args)


if __name__ == "__main__":
    main()
