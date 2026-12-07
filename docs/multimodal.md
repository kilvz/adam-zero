# Multimodal ZeroLM (seeing and hearing)

ZeroLM is a text model. "Multimodal" is added by learning a **projector** from a
frozen media encoder into ZeroLM's embedding space. The language model itself
is not retrained from scratch, so this is a continuation of the text run.

```
image -> CLIP ViT-B/32 (512) ─┐
                               ├─ projector -> K soft tokens -> [prefix][text]
audio -> Whisper encoder (768)─┘
```

## Architecture

- `zerollm/multimodal.py` — `MediaProjector` (MLP → `K × d_model`), `attach_projectors`,
  `build_prefix`, `caption`.
- `ZeroLM.forward(..., prefix_embeds=...)` and `ZeroLM.generate(..., prefix_embeds=...)`
  prepend media tokens; labels for those positions are `-100`, so the loss is
  still next-token on text.
- Prefix tokens count against the context window (1024 for the 150M model).
  The forward pass keeps the most recent text tokens if media + text overflow.

## Stage 1 — projector only

The language model is frozen; only the projector learns.

```bash
# 1. precompute CLIP features + tokenized captions (streaming, no full download)
pip install datasets transformers pillow
python scripts/prepare_mm_features.py \
  --dataset lambdalabs/naruto-blip-captions --limit 4000 \
  --tokenizer data-150m/tokenizer.json --out data-mm/naruto.npz

# 2. train the projector on the exported text model
python -m zerollm.train_mm --model-dir models/adam-150m \
  --features data-mm/naruto.npz --out runs/mm --epochs 3
```

`train_mm` reports train/val next-token loss and saves `runs/mm/mm.pt`
(projector weights). The text model is untouched.

## Stage 2 — style

Unfreeze LoRA adapters (the same `zerollm/lora.py` Adam uses) and train jointly
on captions. Not automated yet; stage 1 must produce a sensible prefix first.

## Audio

The projector is implemented for a 768-d Whisper encoder feature. The pilot is
vision-first because image-caption data is easier; audio needs a transcription
dataset (LibriSpeech/AudioCaps) and Whisper features, then the same
`train_mm` loop with `--features` carrying `audio` instead of `vision`.

## Honest limits

- A projector maps 512 numbers into 4 tokens. It can condition style and coarse
  content, not high-fidelity scene understanding.
- The pilot dataset (Naruto captions) is narrow; swap in Flickr30k/COCO for
  general captions.
- Numbers on a 150M text model will be far below CLIP-conditioned 7B models.
- Nothing here makes Adam's VAE latents reach the LM; the CLIP path does.
- Integration into Project Adam (passing CLIP features through
  `LanguageInterface`) is the next step once `mm.pt` exists.
