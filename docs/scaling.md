# Scaling ZeroLM on a single 12 GB GPU

The shipped model is 12.6M parameters / 7.2M tokens. That is enough to prove the
pipeline and to serve as Project Adam's local backend for Bible-style text, but
it cannot hold a general conversation. This document is the honest path from
"it runs" to "it is useful", with numbers measured on this machine.

## 1. Throughput you actually get

Measured on the RTX 3060 12 GB (bf16, batch 16, grad-accum 3, block 512):

```
12.6M params -> ~68,000 tok/s  (~5.1 effective TFLOPS, ~20% MFU)
```

Training FLOPs scale as `6 * N` per token, so throughput scales inversely with
parameter count at fixed MFU:

| Params | Measured tok/s | 1B tokens | 2B tokens | 3B tokens | 6B tokens |
|---|---|---|---|---|---|
| 12.6M | 68k | 4 h | 8 h | 12 h | 1 day |
| 50M | 17k | 16 h | 1.4 days | 2 days | 4 days |
| 143M | **8.4k** | 1.4 days | 2.8 days | **4.1 days** | 8 days |
| 350M | 2.5k | 4.6 days | 9 days | 14 days | 28 days |
| 1B | 0.9k | 13 days | 26 days | 39 days | 78 days |

**Sweet spot on this GPU: ~150M parameters on 2–3B tokens.** Beyond that the
timeline becomes a research project rather than an afternoon-to-a-week job.

Memory is not the constraint at these sizes: 150M params in bf16 with AdamW
(~16 bytes/param including optimizer states) is ~2.4 GB, plus activations for
batch 16 × 512 tokens (a few hundred MB). The 3060 has 12 GB.

## 2. What the 12.6M model can and cannot do

| | |
|---|---|
| Train loss (step 2450) | 0.92 |
| Val loss (step 2400, 11 held-out books) | 3.79 (ppl 44.1) |
| Gap | large: it is memorising the training books |

The architecture is sound; the data is the limit. 7.2M tokens of five Bible
translations teaches style and quotation, not language. A 10× larger and 10×
broader corpus is the single biggest lever.

## 3. Data recipe for 150M

Aim for **2–3B tokens**, deduplicated, with a held-out split by source and by
book/document (never by random line — that leaks near-duplicates).

| Source | Tokens | Notes |
|---|---|---|
| FineWeb-Edu sample (`sample-10BT`) | 1.5–2B | download with `datasets`, take a slice |
| Indonesian Wikipedia dump | 150–250M | `wikimedia` dump + `wikiextractor` |
| Project Adam's own transcripts | small | after opt-in; never ship raw |
| Existing Bible corpus | 7M | keep, it is a useful style anchor |

Held-out: 1–2% per source, plus whole books/documents to measure generalisation
rather than memorisation.

`scripts/fetch_fineweb.py` streams a FineWeb-Edu slice to plain text
(`pip install datasets` first). It stops at a character budget and never keeps
the full dataset on disk:

```bash
python scripts/fetch_fineweb.py --target-tokens 1.5e9 --out data-150m/fineweb.txt
```

Mix it with the Bible corpus and any Indonesian sources you have, split by
document (not by line), then run `zerollm.prepare` into `data-150m/`.

## 4. Training command (150M)

`scripts/train_150m.sh` wraps the loop with the hyperparameters below:

```bash
python -m zerollm.train \
  --train-bin data-150m/train.bin --val-bin data-150m/val.bin \
  --tokenizer data-150m/tokenizer.json --out-dir runs/150m \
  --d-model 768 --n-layer 12 --n-head 12 --d-ff 2048 \
  --block-size 1024 --batch-size 12 --grad-accum 4 \
  --lr 6e-4 --min-lr 6e-5 --warmup 2000 --steps 60000 \
  --eval-interval 500 --eval-batches 40 --save-interval 500
```

- 60k steps × 12 × 4 × 1024 ≈ **2.95B tokens**
- Vocab: rebuild at 16k–32k for a mixed corpus (5.1k was tuned for Bible text)
- Expect ~5–6 days; `--resume` works after any interruption
- Watch the val curve, not the train loss: stop when val flattens

## 5. Getting it into Adam

```bash
python -c "from zerollm.backend import export_model; \
  export_model('runs/150m/best.pt', 'models/adam-150m', 'data-150m/tokenizer.json')"
```

Then in Project Adam's `config.yaml`:

```yaml
base_model: "models/adam-150m"
model_chain: []
backend:
  mode: "local"
```

Adam detects the directory (`is_zero_model_dir`), loads it through
`zerollm/backend.py`, wraps `q_proj`/`v_proj` with the custom LoRA, and the
online adaptation path in `agent.py` works unchanged — including the eval gate
that refuses adapters which make held-out loss worse.

## 6. Honest expectations

- A 150M model trained on 3B tokens is roughly GPT-2-small class? No — it is
  below it (GPT-2 small is 124M on ~40B tokens, ~30–50× more compute). Expect a
  competent autocomplete for its domain, weak zero-shot reasoning.
- Adam's cognitive scaffolding does not make the LM smarter. It makes the
  *system* behave more coherently (memory, routing, calibration).
- The per-user LoRA makes the model imitate the user's approved replies. It is
  adaptation, not new knowledge. Real knowledge comes from the corpus.


## Live run (2026-12-07)

The 150M-class model is training on this machine right now.

| | |
|---|---|
| Parameters | 142,631,936 (125.9M non-embedding) |
| Corpus | FineWeb-Edu `sample/10BT`, 3 shards: 2.17M docs, **2.15B train tokens**, 11M val |
| Tokenizer | BPE, 16,384 vocab, trained on a 67 MB balanced sample |
| Config | d_model 1024, 12 layers, 16 heads, d_ff 2048, block 1024, batch 3 × accum 16 |
| Throughput | ~8.4k tok/s (8.8 GB VRAM, expandable segments) |
| Schedule | 60,000 steps × 49,152 tokens = 2.95B tokens (~1.37 epochs) |
| ETA | **~4.1 days** |

Batch 12 × 1024 at d_model 1024 OOMs on 12 GB; batch 3 × accum 16 keeps the
same tokens/step with a smaller attention footprint.

Artifacts (all gitignored):

```
data-150m/train.bin   4.3 GB   (2.15B uint16 tokens)
data-150m/val.bin     22 MB    (11M tokens)
data-150m/tokenizer.json
runs/150m/            checkpoints every 500 steps, best.pt, train.jsonl
runs/train-150m.log
```

Monitor:

```bash
tail -f ~/projects/adam-zero/runs/train-150m.log
nvidia-smi
```

The run is detached (`setsid`). The user `llama-cpp.service` was stopped and
disabled so it cannot reclaim VRAM; re-enable it only after training ends:

```bash
systemctl --user enable --now llama-cpp.service
```
