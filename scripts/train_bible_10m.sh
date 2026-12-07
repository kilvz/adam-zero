#!/usr/bin/env bash
# Reproduce the bible-10m run from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}

$PY scripts/fetch_corpus.py

$PY -m zerollm.prepare \
  --corpus data/corpus/train.txt \
  --val-corpus data/corpus/val.txt \
  --out-dir data --vocab-size 5120

$PY -m zerollm.train \
  --train-bin data/train.bin \
  --val-bin data/val.bin \
  --tokenizer data/tokenizer.json \
  --out-dir runs/bible-10m \
  --d-model 384 --n-layer 6 --n-head 6 --d-ff 1024 \
  --steps 2200 --batch-size 16 --grad-accum 3 --block-size 512 \
  --lr 7e-4 --min-lr 7e-5 --warmup 150 \
  --eval-interval 200 --save-interval 200 --sample-interval 400

$PY - <<'PY'
from zerollm.backend import export_model
export_model("runs/bible-10m/best.pt", "models/bible-zero", "data/tokenizer.json")
PY

echo "done -> models/bible-zero"
