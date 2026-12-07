"""Data preparation: train the BPE tokenizer, then tokenize corpora to shards."""

from __future__ import annotations

import argparse
import os

from .data import tokenize_file
from .tokenizer import BPETokenizer


def read_prefix(path: str, max_bytes: int) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read(max_bytes)


def main(argv=None):
    p = argparse.ArgumentParser(description="Train tokenizer + tokenize corpus")
    p.add_argument("--corpus", action="append", required=True,
                   help="Text file(s), concatenated into one token stream.")
    p.add_argument("--val-corpus", default=None)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--vocab-size", type=int, default=5120)
    p.add_argument("--tokenizer-sample-mb", type=int, default=16,
                   help="Total MB sampled across all corpora for BPE training.")
    p.add_argument("--max-mb", type=int, default=0, help="0 = whole file")
    p.add_argument("--tokenizer-out", default=None)
    p.add_argument("--tokenizer-in", default=None,
                   help="Reuse an existing tokenizer instead of training a new one "
                        "(keeps token ids compatible with an in-progress run).")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    tok_path = args.tokenizer_out or os.path.join(args.out_dir, "tokenizer.json")

    if args.tokenizer_in:
        tokenizer = BPETokenizer.load(args.tokenizer_in)
        print(f"reusing tokenizer {args.tokenizer_in} (vocab={len(tokenizer)})", flush=True)
    else:
        # Balanced sample: equal share per corpus, so every language/style gets merges.
        per_file = max(1, args.tokenizer_sample_mb // max(1, len(args.corpus)))
        chunks = []
        for path in args.corpus:
            chunk = read_prefix(path, per_file * 1024 * 1024)
            chunks.append(chunk)
            print(f"sampled {len(chunk)/1e6:.1f} MB from {path}", flush=True)
        sample = "\n".join(chunks)
        print(f"training BPE (vocab={args.vocab_size}) on {len(sample)/1e6:.1f} MB", flush=True)
        tokenizer = BPETokenizer().train(sample, vocab_size=args.vocab_size)
        tokenizer.save(tok_path)
        print(f"saved {tok_path}", flush=True)

    max_bytes = args.max_mb * 1024 * 1024 if args.max_mb else None
    total = 0
    train_bin = os.path.join(args.out_dir, "train.bin")
    with open(train_bin, "wb") as out:
        for src in args.corpus:
            total += tokenize_file(src, out, tokenizer, max_bytes=max_bytes, verbose=False)
            print(f"  {src}: {total/1e6:.1f}M tokens so far", flush=True)
    print(f"train.bin: {total:,} tokens", flush=True)

    if args.val_corpus:
        val_bin = os.path.join(args.out_dir, "val.bin")
        with open(val_bin, "wb") as out:
            n = tokenize_file(args.val_corpus, out, tokenizer, verbose=False)
        print(f"val.bin: {n:,} tokens", flush=True)


if __name__ == "__main__":
    main()
