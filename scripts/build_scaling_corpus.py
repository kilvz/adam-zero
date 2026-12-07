#!/usr/bin/env python3
"""Build a plain-text corpus from FineWeb-Edu parquet shards.

Downloads N shards of `sample/10BT` directly (much faster than streaming),
then extracts document text with pyarrow batch iteration so RAM stays flat.
Every `--val-every`-th document goes to the validation file, keeping the split
document-level (no near-duplicate leakage).

Usage:
    python scripts/build_scaling_corpus.py --shards 3 --out-dir data-150m
"""
from __future__ import annotations

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--out-dir", default="data-150m")
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--keep-parquet", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, list_repo_files

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(
        f for f in list_repo_files(args.dataset, repo_type="dataset")
        if f.startswith("sample/10BT/") and f.endswith(".parquet")
    )[: args.shards]
    if not files:
        raise SystemExit("no parquet shards found")

    train_path = os.path.join(args.out_dir, "train.txt")
    val_path = os.path.join(args.out_dir, "val.txt")

    import pyarrow.parquet as pq

    docs = 0
    chars = 0
    t0 = time.time()
    with open(train_path, "w", encoding="utf-8") as train_f, \
            open(val_path, "w", encoding="utf-8") as val_f:
        for shard in files:
            path = hf_hub_download(args.dataset, shard, repo_type="dataset")
            print(f"[shard] {shard} ({os.path.getsize(path)/1e9:.2f} GB)", flush=True)
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
                for text in batch.column("text").to_pylist():
                    text = (text or "").strip()
                    if len(text) < 400:
                        continue
                    text = text[:20000]
                    docs += 1
                    chars += len(text) + 2
                    target = val_f if docs % args.val_every == 0 else train_f
                    target.write(text + "\n\n")
            print(f"  {docs:,} docs, ~{chars/4/1e9:.2f}B tokens, "
                  f"{chars/1e9:.1f} GB text, {time.time()-t0:.0f}s", flush=True)
            if not args.keep_parquet:
                try:
                    os.remove(path)
                except OSError:
                    pass

    print(f"done: {docs:,} docs, ~{chars/4/1e9:.2f}B tokens")
    print(f"train={train_path} val={val_path}")


if __name__ == "__main__":
    main()
