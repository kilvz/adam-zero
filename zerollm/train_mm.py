#!/usr/bin/env python3
"""Stage-1 multimodal training for ZeroLM (projector only).

Input is a precomputed feature file (see scripts/prepare_flickr30k.py):

    npz: vision (N,512) float32, input_ids (N,L) int32, labels (N,L) int32

The language model is frozen; only the vision projector learns to map CLIP
features into ZeroLM's embedding space. The objective is the usual next-token
loss on the caption, with the prompt tokens masked out.

Usage:
    python -m zerollm.train_mm --model-dir models/adam-150m \
        --features data-mm/flickr30k.npz --out runs/mm --epochs 3
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

from .backend import load_zero_model
from .multimodal import (
    attach_projectors,
    build_prefix,
    save_projectors,
    trainable_media_parameters,
)


def batch_iter(n, batch, rng):
    order = list(range(n))
    rng.shuffle(order)
    for i in range(0, n, batch):
        yield order[i:i + batch]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--out", default="runs/mm")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_zero_model(args.model_dir, device=device)
    model.eval()
    attach_projectors(model, vision_dim=512, audio_dim=768)
    params = trainable_media_parameters(model)
    if not params:
        raise SystemExit("no projector parameters found")
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    data = np.load(args.features)
    vision = data["vision"].astype(np.float32)
    ids = data["input_ids"].astype(np.int64)
    labels = data["labels"].astype(np.int64)
    n = len(vision)
    n_val = max(1, int(n * args.val_frac))
    rng = random.Random(0)
    order = list(range(n))
    rng.shuffle(order)
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    os.makedirs(args.out, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for chunk in batch_iter(len(train_idx), args.batch, rng):
            idx = [train_idx[i] for i in chunk]
            v = torch.from_numpy(vision[idx]).to(device)
            x = torch.from_numpy(ids[idx]).to(device)
            y = torch.from_numpy(labels[idx]).to(device)
            prefix = build_prefix(model, vision=v)
            out = model(x, labels=y, prefix_embeds=prefix)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total += float(loss.item()) * len(idx)
            seen += len(idx)
        train_loss = total / max(seen, 1)

        model.eval()
        with torch.no_grad():
            v = torch.from_numpy(vision[val_idx]).to(device)
            x = torch.from_numpy(ids[val_idx]).to(device)
            y = torch.from_numpy(labels[val_idx]).to(device)
            val_loss = float(
                model(x, labels=y, prefix_embeds=build_prefix(model, vision=v)).loss
            )
        print(
            f"epoch {epoch+1}/{args.epochs} "
            f"train {train_loss:.4f} val {val_loss:.4f}",
            flush=True,
        )

        if val_loss < best:
            best = val_loss
            save_projectors(model, os.path.join(args.out, "mm.pt"))
            print(
                f"  saved {os.path.join(args.out, 'mm.pt')} "
                f"(val {val_loss:.4f})",
                flush=True,
            )

    # Reuse the projector saver for a portable copy next to the text model.
    save_projectors(model, os.path.join(args.out, "projectors.pt"))
    print("done")


if __name__ == "__main__":
    main()
