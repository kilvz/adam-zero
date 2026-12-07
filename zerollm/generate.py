"""Sample / chat with a trained ZeroLM checkpoint."""

from __future__ import annotations

import argparse
import sys

import torch

from .backend import load_zero_model
from .model import load_checkpoint
from .tokenizer import BPETokenizer


def _load(args):
    if args.model_dir:
        return load_zero_model(args.model_dir, device=args.device,
                               dtype=torch.bfloat16 if args.device == "cuda" else torch.float32)
    model, ckpt = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device).eval()
    tokenizer = BPETokenizer.load(args.tokenizer)
    return model, tokenizer


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate with ZeroLM")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="training checkpoint (.pt)")
    src.add_argument("--model-dir", help="exported model directory")
    p.add_argument("--tokenizer", help="tokenizer.json (needed with --ckpt)")
    p.add_argument("--prompt", default=None)
    p.add_argument("--chat", action="store_true", help="wrap prompt in the chat template")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    if args.ckpt and not args.tokenizer:
        p.error("--tokenizer is required with --ckpt")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, tokenizer = _load(args)
    prompt = args.prompt
    if prompt is None:
        if args.chat:
            prompt = "Hello!"
        else:
            prompt = "Once upon a time"
    if args.chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True)
    else:
        text = prompt

    ids = torch.tensor([tokenizer.encode(text)], device=args.device)
    out = model.generate(
        ids, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )
    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
