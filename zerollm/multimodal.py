"""Multimodal conditioning for ZeroLM.

A frozen vision/audio encoder (CLIP, Whisper, ...) produces one feature vector
per input. A small projector turns that vector into `n_tokens` soft prefix
embeddings; ZeroLM attends to them before the text tokens. Nothing about the
tokenizer or the text vocabulary changes, so a text checkpoint can be extended
without retraining from scratch.

    image -> CLIP (512) -> projector -> 4 x d_model -> [prefix][text]
    audio -> Whisper (768) -> projector -> 4 x d_model -> [prefix][text]

Only the projector is trained in stage 1 (the language model is frozen). Stage 2
can unfreeze LoRA adapters for caption style.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MediaProjector(nn.Module):
    def __init__(self, in_dim: int, d_model: int, n_tokens: int = 4,
                 hidden_mult: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.n_tokens = n_tokens
        hidden = d_model * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model * n_tokens),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # (B, in_dim) -> (B, n_tokens, d_model)
        return self.net(features).view(features.size(0), self.n_tokens, self.d_model)


def attach_projectors(model, vision_dim: int = 512, audio_dim: int = 768,
                      n_tokens: int = 4, device=None) -> nn.Module:
    """Add vision/audio projectors to a ZeroLM instance and return the model."""
    d_model = model.config.d_model
    model.vision_proj = MediaProjector(vision_dim, d_model, n_tokens).to(
        device or model.device, dtype=model.dtype,
    )
    model.audio_proj = MediaProjector(audio_dim, d_model, n_tokens).to(
        device or model.device, dtype=model.dtype,
    )
    return model


def build_prefix(model, vision=None, audio=None) -> torch.Tensor | None:
    """Project available modalities into a single (B, K, d_model) prefix."""
    parts = []
    if vision is not None and hasattr(model, "vision_proj"):
        parts.append(model.vision_proj(vision.to(model.device, model.dtype)))
    if audio is not None and hasattr(model, "audio_proj"):
        parts.append(model.audio_proj(audio.to(model.device, model.dtype)))
    if not parts:
        return None
    return torch.cat(parts, dim=1)


def trainable_media_parameters(model):
    params = []
    for name, p in model.named_parameters():
        p.requires_grad_("vision_proj" in name or "audio_proj" in name)
        if p.requires_grad:
            params.append(p)
    return params


def save_projectors(model, path: str):
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "vision_proj" in k or "audio_proj" in k
    }
    torch.save({
        "state_dict": state,
        "vision_dim": model.vision_proj.in_dim,
        "audio_dim": model.audio_proj.in_dim,
        "n_tokens": model.vision_proj.n_tokens,
    }, path)


def load_projectors(model, path: str):
    payload = torch.load(path, map_location=model.device, weights_only=True)
    attach_projectors(
        model,
        vision_dim=payload["vision_dim"],
        audio_dim=payload["audio_dim"],
        n_tokens=payload["n_tokens"],
    )
    model.load_state_dict(payload["state_dict"], strict=False)
    return model


@torch.no_grad()
def caption(model, tokenizer, vision=None, audio=None, prompt="Describe this.",
            max_new_tokens=60, **gen_kwargs):
    """Generate text conditioned on media."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to(model.device)
    prefix = build_prefix(model, vision=vision, audio=audio)
    out = model.generate(ids, prefix_embeds=prefix, max_new_tokens=max_new_tokens,
                         **gen_kwargs)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()
