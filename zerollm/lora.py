"""Minimal LoRA, so Project Adam's per-user adapters work on ZeroLM.

Adam calls `state_dict()` and filters keys containing "lora", then reloads
them by name. Naming the parameters `lora_A` / `lora_B` makes that existing
machinery work unchanged, without PEFT or `transformers`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Linear(base.in_features, r, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype,
        )
        self.lora_B = nn.Linear(r, base.out_features, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scaling

    @torch.no_grad()
    def merge(self):
        """Fold the low-rank delta into the base weight (in place)."""
        self.base.weight.add_(self.lora_B.weight @ self.lora_A.weight * self.scaling)


def apply_lora(model: nn.Module, targets=("q_proj", "v_proj"),
               r: int = 8, alpha: int = 16) -> int:
    """Freeze the model and wrap matching projections. Returns wrap count."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
                wrapped += 1
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
    return wrapped


@torch.no_grad()
def zero_lora(model: nn.Module) -> int:
    """Reset every adapter to its neutral (identity) state."""
    count = 0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.zero_()
            count += 1
    return count


def lora_state_dict(model: nn.Module) -> dict:
    return {k: v for k, v in model.state_dict().items() if "lora" in k}


def trainable_parameters(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]
