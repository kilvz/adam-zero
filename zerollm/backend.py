"""Project Adam <-> ZeroLM adapter.

Project Adam's LanguageInterface wants three things from a "local backend":
a tokenizer object with the small HF surface it uses, and a model whose
`generate()` speaks the same kwargs as `transformers`. This module provides
that bridge without importing transformers.
"""

from __future__ import annotations

import os
import shutil

import torch

from .model import ModelConfig, ZeroLM, load_checkpoint
from .tokenizer import BPETokenizer

ZERO_CONFIG = "zero_config.json"
ZERO_WEIGHTS = "model.pt"
ZERO_TOKENIZER = "tokenizer.json"
REQUIRED_FILES = (ZERO_CONFIG, ZERO_WEIGHTS, ZERO_TOKENIZER)


def is_zero_model_dir(path: str | None) -> bool:
    """True if `path` is an exported ZeroLM model directory."""
    if not path or not os.path.isdir(path):
        return False
    return all(os.path.isfile(os.path.join(path, f)) for f in REQUIRED_FILES)


def load_zero_model(path: str, device: str = "cuda",
                    dtype: torch.dtype | None = None):
    """Load an exported ZeroLM directory -> (model, tokenizer).

    On CPU, bf16 matmuls are emulated and ~20x slower than fp32; default to
    float32 there and bf16 on CUDA.
    """
    if dtype is None:
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    if not is_zero_model_dir(path):
        raise FileNotFoundError(f"{path} is not a ZeroLM model dir "
                                f"(need {', '.join(REQUIRED_FILES)})")
    cfg = ModelConfig.load(os.path.join(path, ZERO_CONFIG))
    model = ZeroLM(cfg)
    state = torch.load(os.path.join(path, ZERO_WEIGHTS), map_location="cpu",
                       weights_only=True)
    if isinstance(state, dict) and "model" in state and "config" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.to(device=device, dtype=dtype)
    model.eval()
    tokenizer = BPETokenizer.load(os.path.join(path, ZERO_TOKENIZER))
    mm_path = os.path.join(path, "mm.pt")
    if os.path.isfile(mm_path):
        from .multimodal import load_projectors
        load_projectors(model, mm_path)
    return model, tokenizer


def export_model(ckpt_path: str, out_dir: str, tokenizer_path: str) -> str:
    """Convert a training checkpoint into an Adam-loadable model directory."""
    model, _ = load_checkpoint(ckpt_path, map_location="cpu")
    os.makedirs(out_dir, exist_ok=True)
    model.config.save(os.path.join(out_dir, ZERO_CONFIG))
    torch.save(model.state_dict(), os.path.join(out_dir, ZERO_WEIGHTS))
    shutil.copyfile(tokenizer_path, os.path.join(out_dir, ZERO_TOKENIZER))
    total = sum(p.numel() for p in model.parameters())
    print(f"exported {total:,} params -> {out_dir}")
    return out_dir
