#!/usr/bin/env python3
"""Stream a FineWeb-Edu slice into a plain-text corpus for ZeroLM.

`datasets` is an optional dependency:
    pip install datasets

The script streams (no full download to disk until the slice is written) and
stops at a token budget estimated as characters / 4. Documents are separated by
a blank line so the tokenizer trainer sees natural boundaries.

Usage:
    python scripts/fetch_fineweb.py --target-tokens 1.5e9 --out data-150m/fineweb.txt
"""
from __future__ import annotations

import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--name", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default="data-150m/fineweb.txt")
    parser.add_argument("--target-tokens", type=float, default=1.5e9)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=20000)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("datasets is not installed: pip install datasets")

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    budget_chars = int(args.target_tokens * 4)
    written = 0
    docs = 0

    stream = load_dataset(args.dataset, name=args.name, split=args.split, streaming=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for example in stream:
            text = (example.get("text") or "").strip()
            if len(text) < args.min_chars:
                continue
            text = text[: args.max_chars]
            f.write(text + "\n\n")
            written += len(text) + 2
            docs += 1
            if docs % 10000 == 0:
                print(f"{docs:,} docs, ~{written / 4 / 1e9:.2f}B tokens", flush=True)
            if written >= budget_chars:
                break

    print(f"wrote {docs:,} documents, ~{written / 4 / 1e9:.2f}B tokens -> {args.out}")


if __name__ == "__main__":
    main()
