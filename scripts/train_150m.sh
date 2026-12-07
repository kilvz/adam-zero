#!/usr/bin/env bash
# Train ~150M ZeroLM on 2-3B tokens on a single 12 GB GPU.
#
# Data is not included: build data-150m/train.txt and val.txt first
# (see docs/scaling.md), then run:
#   python -m zerollm.prepare --corpus data-150m/train.txt \
#       --val-corpus data-150m/val.txt --out-dir data-150m --vocab-size 16384
#
# ~4 days on an RTX 3060 (measured: 142.6M params, 8.4k tok/s). Resume with:  ./scripts/train_150m.sh --resume runs/150m/ckpt.pt
set -euo pipefail

DATA_DIR="${DATA_DIR:-data-150m}"
OUT_DIR="${OUT_DIR:-runs/150m}"

python -m zerollm.train \
  --train-bin "$DATA_DIR/train.bin" \
  --val-bin "$DATA_DIR/val.bin" \
  --tokenizer "$DATA_DIR/tokenizer.json" \
  --out-dir "$OUT_DIR" \
  --d-model 1024 \
  --n-layer 12 \
  --n-head 16 \
  --d-ff 2048 \
  --block-size 1024 \
  --batch-size 3 \
  --grad-accum 16 \
  --lr 6e-4 \
  --min-lr 6e-5 \
  --warmup 2000 \
  --steps 60000 \
  --eval-interval 500 \
  --eval-batches 40 \
  --save-interval 500 \
  --sample-interval 1000 \
  --sample-prompt "The first principle is" \
  "$@"
