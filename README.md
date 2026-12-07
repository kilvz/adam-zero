# adam-zero

**A GPT language model built from zero — tokenizer, attention, training loop, sampler — then plugged into [Project Adam](https://github.com/kilvz/Project-Adam)'s COGNET cognitive architecture as its local brain.**

No `transformers` model, no pretrained weights, no `tiktoken`. Just PyTorch tensors and the math.

```
raw text ──► byte-level BPE (learned here) ──► GPT (RMSNorm + RoPE + SwiGLU)
                                                      │
                       Project Adam COGNET ◄──────────┘
        memory · metacognition · self-play · per-user LoRA · MCP tools
```

## What is actually from scratch

| Piece | File | Notes |
|---|---|---|
| Byte-level BPE tokenizer | `zerollm/tokenizer.py` | incremental pair-count trainer (heap + inverted index), 5.1k vocab, 3.9 chars/token |
| Causal self-attention | `zerollm/model.py` | hand-written `q@kᵀ / √d` + causal mask + softmax, no `F.scaled_dot_product_attention` |
| RoPE positional encoding | `zerollm/model.py` | cos/sin cache built manually |
| RMSNorm, SwiGLU MLP | `zerollm/model.py` | pre-norm blocks, weight-tied embeddings |
| Sampler | `zerollm/model.py` | temperature, top-k, top-p, repetition penalty, EOS, streaming hooks |
| Training loop | `zerollm/train.py` | AdamW, warmup + cosine LR, grad accumulation, bf16 autocast, grad clip, eval, resumable checkpoints |
| LoRA | `zerollm/lora.py` | custom `lora_A`/`lora_B` wrappers, no PEFT dependency |
| Adam bridge | `zerollm/backend.py` | HF-compatible `generate()` / tokenizer shims |

`torch` is used only for tensors, autograd and the optimizer.

## The model

| | |
|---|---|
| Parameters | **12.6M total / 10.6M non-embedding** |
| Layers | 6 |
| d_model / heads | 384 / 6 |
| Context | 512 tokens |
| Vocab | 5,120 (byte-level BPE, bilingual EN/ID) |
| Training tokens | 8.4M (Bible corpus), ~5.5 epochs at 0.56 train loss |
| Hardware | 1× RTX 3060 12 GB, bf16, ~68k tok/s |
| Train time | ~37 minutes (3,200 + 3,000 steps, two schedules) |

### Corpus

* **English, public domain:** KJV (+ Apocrypha), ASV, WEB, WEBBE, RV.
* **Indonesian:** Terjemahan Baru (TB). *© Lembaga Alkitab Indonesia — kept local, never committed.*
* Held-out books for validation (never trained on): Habakkuk, Nahum, Zephaniah, Haggai, Malachi, Obadiah, Jonah, Philemon, 2–3 John, Jude, Revelation (and the Indonesian equivalents).

`data/`, `runs/`, `models/` are gitignored: the text and the weights that memorize it stay on your machine.

## Quick start

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e . pytest

# 1. fetch the corpus (English PD + TB)
python scripts/fetch_corpus.py

# 2. train tokenizer + tokenize (~6 s)
python -m zerollm.prepare \
  --corpus data/corpus/train.txt --val-corpus data/corpus/val.txt \
  --out-dir data --vocab-size 5120

# 3. train (~20 min on a 3060)
python -m zerollm.train \
  --train-bin data/train.bin --val-bin data/val.bin \
  --tokenizer data/tokenizer.json --out-dir runs/bible-10m \
  --d-model 384 --n-layer 6 --n-head 6 --d-ff 1024 \
  --steps 3200 --batch-size 16 --grad-accum 3 --block-size 512 \
  --lr 7e-4 --warmup 150 --sample-interval 400

# 4. export for Project Adam
python -c "from zerollm.backend import export_model; \
  export_model('runs/bible-10m/best.pt', 'models/bible-zero', 'data/tokenizer.json')"

# 5. talk to it
python -m zerollm.generate --model-dir models/bible-zero \
  --prompt "In the beginning" --max-new-tokens 120
```

Resume any run with `--resume runs/bible-10m/ckpt.pt`.

## Results

| Step | Train loss | Val loss | Val ppl |
|---|---|---|---|
| 200 | 3.43 | 3.58 | 35.8 |
| 600 | 2.34 | **3.06** | **21.4** |
| 2,800 | 0.93 | 3.93 | 50.7 |
| 6,200 | **0.56** | — | — |

Val loss is measured on books the model never saw; it bottoms out early, then
rises as the 12.6M model memorizes the 8.4M-token corpus. The shipped
`models/bible-zero` is the final checkpoint (best in-distribution fluency).
`runs/bible-10m-v2/best.pt` is the validation-best checkpoint.

Sample (`Psalms 23 (KJV)` prompt, temperature 0.8, top-p 0.95):

```text
**Psalms 23 (KJV)**
The LORD is my shepherd; I shall not want.
He maketh me to lie down in green pastures: he leadeth me in the desert.
He gathereth not forth of my houses; he turneth me down to the dust.
He cut me off from the tempest; yea, thou deliverest me from the violent man.
```

Indonesian (temperature 0.8):

```text
**Kejadian 1 (TB)**
Pada mulanya Allah menciptakan langit dan bumi. Berfirmanlah Allah di dalam hatiku,
bukan untuk menghidupkan, tetapi karena kebenaran Allah. Aku mengasihi Tuhan kita, tetapi Ia ...
```

### Honest limits

* 8.4M tokens and 12.6M parameters cannot cover general English/Indonesian.
  The model knows **Bible-style language**: it writes fluent KJV/Indonesian
  biblical prose, but it is **not** a reliable verse-recall engine. It will
  quote Psalms-like lines after a Psalm prompt without reproducing Psalm 23.
* Exact verse recall needs far more epochs (or a much smaller, single-translation
  corpus). See `docs/training.md` for how to run longer.
* It memorizes the corpus. Do not ship the weights publicly — TB is copyrighted,
  and memorization is the point of a corpus this size.
* Two languages + five English translations compress into one 5k vocab;
  Indonesian is the weaker side.

### A bug worth mentioning

The first run looked great on loss but produced word salad. Cause: the dataset
returned already-shifted targets *and* `forward()` shifted again — training on
"predict two tokens ahead" while generating one token at a time. `tests/test_data.py`
now pins the contract (`y == x`, single shift inside `forward`).

## Plug into Project Adam

```bash
pip install -e ~/projects/adam-zero        # exposes both `zerollm` and the `adam_zero` alias
```

`config.yaml` in Project Adam:

```yaml
base_model: "models/bible-zero"   # an exported ZeroLM dir, not a HF id
model_chain: []                   # no HF fallback needed
device: cuda
backend:
  mode: "local"
```

Project Adam detects the directory, loads it through `zerollm/backend.py`, and keeps all 22 COGNET components running. The per-user LoRA path is handled by `zerollm/lora.py` (Adam's existing `state_dict()`-by-name adapter save/load works unchanged).

The integration is a ~30-line patch in `Project-Adam/src/project_adam/agent.py` — see [`docs/project-adam.md`](docs/project-adam.md).

## Layout

```
adam_zero/     import alias for Project Adam (`adam_zero.backend`, `adam_zero.lora`)
zerollm/
  tokenizer.py   BPE trainer + HF-compatible shims
  model.py       GPT, RoPE, attention, sampler
  train.py       training loop
  data.py        uint16 shards + memmap batches
  backend.py     export / load / is_zero_model_dir
  lora.py        per-user adapters for Adam
  prepare.py     tokenizer + tokenization CLI
  generate.py    sampling / chat CLI
scripts/fetch_corpus.py   eBible.org + TB fetch + book-aware train/val split
scripts/train_150m.sh     ~150M / 3B-token recipe for one 12 GB GPU
docs/scaling.md           from 12.6M to 150M: data, timings, honest expectations
tests/                    11 tests: tokenizer, causality, generation, export
```

## License

Code: MIT. Corpus: not distributed — English editions public domain, TB © LAI (local research use only). Weights: not distributed.
