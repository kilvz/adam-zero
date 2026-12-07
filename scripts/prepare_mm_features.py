#!/usr/bin/env python3
"""Precompute CLIP features + tokenized captions for stage-1 multimodal training.

Streams an image-caption dataset (no full download), runs CLIP on each image,
and writes an npz with:

    vision (N,512) float32, input_ids (N,L) int32, labels (N,L) int32

The prompt tokens ("Describe the image.") are masked with -100; only the
caption contributes to the loss. Works with datasets exposing `image` plus
either `text` (string) or `caption` (list of strings).

Usage:
    pip install datasets transformers pillow
    python scripts/prepare_mm_features.py \
        --dataset lambdalabs/naruto-blip-captions --limit 4000 \
        --tokenizer data-150m/tokenizer.json --out data-mm/naruto.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="lambdalabs/naruto-blip-captions")
    p.add_argument("--split", default="train")
    p.add_argument("--config", default=None)
    p.add_argument("--image-column", default="image")
    p.add_argument("--text-column", default="")
    p.add_argument("--limit", type=int, default=4000)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", default="data-mm/features.npz")
    p.add_argument("--prompt", default="Describe the image.")
    args = p.parse_args()

    from datasets import load_dataset
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    from zerollm.tokenizer import BPETokenizer

    tokenizer = BPETokenizer.load(args.tokenizer)
    clip = CLIPModel.from_pretrained(args.clip).to(args.device).eval()
    proc = CLIPProcessor.from_pretrained(args.clip)

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)

    vision, input_ids, labels = [], [], []
    for i, ex in enumerate(ds):
        if len(vision) >= args.limit:
            break
        image = ex.get(args.image_column)
        if not isinstance(image, Image.Image):
            continue
        if args.text_column:
            caption = ex.get(args.text_column) or ""
        else:
            caption = ex.get("text") or ex.get("caption") or ""
        if isinstance(caption, list):
            caption = caption[0] if caption else ""
        caption = str(caption).strip()
        if not caption:
            continue

        with torch.no_grad():
            inputs = proc(images=image, return_tensors="pt").to(args.device)
            feat = clip.get_image_features(**inputs).float().cpu().numpy()[0]
        feat = feat / (np.linalg.norm(feat) + 1e-8)

        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt},
             {"role": "assistant", "content": caption}],
            add_generation_prompt=False,
        )
        ids = tokenizer.encode(text)[: args.max_len]
        lab = list(ids)
        marker = tokenizer.encode(tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        ))
        cut = len(marker) if len(marker) < len(lab) else len(lab)
        lab = [-100] * cut + lab[cut:]
        pad = args.max_len - len(ids)
        ids += [tokenizer.eos_token_id] * pad
        lab += [-100] * pad

        vision.append(feat)
        input_ids.append(ids)
        labels.append(lab)
        if len(vision) % 500 == 0:
            print(f"{len(vision)} examples", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        vision=np.stack(vision).astype(np.float32),
        input_ids=np.stack(input_ids).astype(np.int32),
        labels=np.stack(labels).astype(np.int32),
    )
    print(f"wrote {len(vision)} examples -> {args.out}")


if __name__ == "__main__":
    main()
