# How the model works

Everything below is implemented in `zerollm/` with plain PyTorch ops.

## Tokenizer

Byte-level BPE, GPT-2 pre-tokenization regex, base vocabulary of 256 bytes.
Special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<|pad|>`) get
ids 256-259; merges start at 260.

Training is the classic incremental algorithm:

1. count word frequencies with the pre-tokenizer
2. count adjacent pairs, weighted by word frequency
3. repeatedly pop the most frequent pair from a max-heap, merge it in every
   word that contains it, and update only the affected pair counts
   (inverted index `pair -> words`), pushing new counts lazily

That keeps training at ~2.5 s for a 5k vocab on 17 MB of text, in pure Python,
instead of hours of full re-counting.

## Model

Pre-norm decoder blocks, 6 layers, d_model 384, 6 heads (head_dim 64):

```
x = x + Attention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
logits = lm_head(RMSNorm_final(x))        # lm_head tied to token embedding
```

* **Attention** is written out: `q @ kᵀ / √d`, add mask, `softmax(float32)`,
  `@ v`. No fused kernel, so the math is auditable.
* **RoPE** rotates adjacent dimension pairs; cos/sin are precomputed once and
  sliced per sequence length.
* **SwiGLU**: `down(silu(gate(x)) * up(x))`, d_ff = 1024.
* **RMSNorm** in float32 for stability, weights applied after the cast back.
* Residual projections (`o_proj`, `down_proj`) are initialized at
  `0.02 / √(2·n_layer)`.

Parameter budget: 10.6M non-embedding + 2.0M token embedding = 12.6M.

## Loss

`forward(input_ids, labels=...)` applies the standard shift:

```
loss = CE(logits[:, :-1], labels[:, 1:])
```

The dataset returns `y == x`; the shift happens exactly once, here.

## Sampling

`generate()` implements, by hand:

* temperature scaling
* top-k filtering
* nucleus (top-p) filtering with sorted cumulative probabilities
* repetition penalty over tokens already in the sequence
* EOS handling with a per-row `finished` mask
* `streamer.put()` / `streamer.end()` hooks (HF `TextIteratorStreamer` works)
* `stopping_criteria(input_ids, scores)` hook

The returned object supports `.sequences`, `.scores` and `[0]`, which is what
Project Adam's `LanguageInterface` reads.

## Training loop

* `torch.autocast(bf16)` on CUDA, fp32 loss/softmax
* gradient accumulation, global grad-norm clip 1.0
* AdamW: wd 0.1 on matrices, 0 on norms/embeddings; β = (0.9, 0.95)
* linear warmup + cosine decay to `min_lr`
* validation on held-out books, `best.pt` by val loss, `ckpt.pt` resumable
  (model + optimizer + step)
