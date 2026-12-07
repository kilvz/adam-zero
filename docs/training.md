# Training notes

## Run configuration (bible-10m)

| Knob | Value |
|---|---|
| params | 12.6M total / 10.6M non-embedding |
| layers / heads / d_model | 6 / 6 / 384 |
| d_ff (SwiGLU) | 1024 |
| context | 512 |
| batch | 16 × 512 × 3 accum = 24,576 tok/step |
| tokens seen | ~152M (≈ 18 epochs over 8.4M) — 2,200 steps + 3,000 resumed, two schedules |
| LR | 7e-4 → 7e-5 cosine (warmup 150), then 3e-4 → 3e-5 |
| precision | bf16 autocast, fp32 softmax |
| throughput | ~68k tok/s on RTX 3060 12 GB |
| wall time | ~37 min total |

## Reading the curves

Train loss keeps falling while held-out-book loss rises after ~step 600: a
12M model on 8.4M tokens memorizes. That is expected and desirable for a
Bible generator; `best.pt` tracks validation, `ckpt.pt` tracks raw training.

If you want better generalization instead:

```bash
python scripts/fetch_corpus.py            # add more translations to the same corpus
python -m zerollm.train ... --dropout 0.1 --steps 6000 --lr 4e-4
```

## Reproducing from zero

`scripts/train_bible_10m.sh` runs fetch → tokenize → train → export.

## Determinism

Seeds are fixed (`--seed 1337`), but cuDNN/bf16 kernels are not bit-exact
across runs. Tokenization and dataset sampling are deterministic.

## Gotchas

* Stop `llama-cpp.service` (or any process holding the GPU) first; otherwise
  `torch` raises OOM while moving an 8 MB buffer.
* `data/*.bin` is `uint16`, so vocab must stay below 65,536.
* The tokenizer must be trained on a *balanced* sample of all corpora:
  `prepare.py` samples equal slices per `--corpus` file for this reason.
