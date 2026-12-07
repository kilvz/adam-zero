"""A GPT-style causal language model, written from scratch in pure PyTorch.

Nothing here comes from `transformers`: attention is hand-rolled matmul +
mask + softmax, RoPE is computed manually, and the generation loop is our own
sampler. Layer names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj`, `down_proj`) intentionally match Llama/Qwen conventions so PEFT
LoRA adapters can target them directly.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 512
    n_layer: int = 8
    n_head: int = 8
    d_ff: int = 1376
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    eos_token_id: int = 256
    pad_token_id: int = 259

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float,
                     device=None, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)              # (T, head_dim/2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, Dh); cos/sin: (T, Dh/2)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos[: x.shape[-2]].unsqueeze(0).unsqueeze(0)
    sin = sin[: x.shape[-2]].unsqueeze(0).unsqueeze(0)
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * torch.cat((cos, cos), dim=-1) + rotated * torch.cat((sin, sin), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.max_seq_len, cfg.max_seq_len),
                             persistent=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1, dtype=torch.float32).to(q.dtype)
        if self.training and self.dropout > 0:
            att = F.dropout(att, p=self.dropout)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class ZeroLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight
        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def device(self):
        return self.wte.weight.device

    @property
    def dtype(self):
        return self.wte.weight.dtype

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
        return n

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                use_cache=False, prefix_embeds=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids is required")
        B, T = input_ids.shape
        if T > self.config.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {self.config.max_seq_len}")
        if prefix_embeds is not None:
            k = prefix_embeds.size(1)
            if k >= self.config.max_seq_len:
                raise ValueError("media prefix exceeds max_seq_len")
            # Keep the tail of the text so media + text fit the context.
            keep = self.config.max_seq_len - k
            if T > keep:
                input_ids = input_ids[:, -keep:]
                if labels is not None:
                    labels = labels[:, -keep:]
                T = keep
            prefix_embeds = prefix_embeds.to(dtype=self.dtype, device=self.device)
            if labels is not None:
                media_labels = torch.full(
                    (B, k), -100, dtype=labels.dtype, device=labels.device,
                )
                labels = torch.cat([media_labels, labels], dim=1)
            x = torch.cat([prefix_embeds, self.wte(input_ids)], dim=1)
            T = x.size(1)
        else:
            x = self.wte(input_ids)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=128,
                 temperature=0.8, top_p=0.9, top_k=None, do_sample=True,
                 repetition_penalty=None, eos_token_id=None, pad_token_id=None,
                 streamer=None, stopping_criteria=None,
                 output_scores=False, return_dict_in_generate=False,
                 prefix_embeds=None, **kwargs):
        """Hand-rolled sampler (temperature / top-k / top-p / repetition penalty)."""
        if input_ids is None:
            raise ValueError("input_ids is required")
        device = self.device
        input_ids = input_ids.to(device)
        eos = eos_token_id if eos_token_id is not None else self.config.eos_token_id
        generated = input_ids
        scores = []
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=device)
        for _ in range(max_new_tokens):
            if prefix_embeds is not None:
                keep = self.config.max_seq_len - prefix_embeds.size(1)
                ctx = generated[:, -keep:]
                out = self.forward(ctx, attention_mask=None, prefix_embeds=prefix_embeds)
            else:
                ctx = generated[:, -self.config.max_seq_len:]
                out = self.forward(ctx, attention_mask=None)
            logits = out.logits[:, -1, :].float()

            if repetition_penalty and repetition_penalty != 1.0:
                for b in range(generated.size(0)):
                    seen = torch.unique(generated[b])
                    vals = logits[b, seen]
                    logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty,
                                                  vals * repetition_penalty)

            if do_sample:
                logits = logits / max(temperature, 1e-5)
                if top_k:
                    k = min(int(top_k), logits.size(-1))
                    thresh = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < thresh, float("-inf"))
                if top_p and top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumulative = probs.cumsum(dim=-1)
                    remove = cumulative - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            next_token = next_token.masked_fill(finished.unsqueeze(1), pad_token_id or 0)
            generated = torch.cat((generated, next_token), dim=1)
            if output_scores:
                scores.append(logits)
            if streamer is not None:
                streamer.put(next_token.cpu())
            finished |= next_token.squeeze(1) == eos
            if bool(finished.all()):
                break
            if stopping_criteria is not None:
                try:
                    if stopping_criteria(generated, None):
                        break
                except Exception:
                    pass
        if streamer is not None:
            try:
                streamer.end()
            except Exception:
                pass
        new_tokens = generated[:, input_ids.size(1):]
        if return_dict_in_generate:
            return _GenOutput(sequences=new_tokens,
                              scores=tuple(scores) if output_scores else None)
        return new_tokens


class _GenOutput:
    """Shape-compatible stand-in for HF `generate(return_dict_in_generate=True)`."""

    def __init__(self, sequences, scores=None):
        self.sequences = sequences
        self.scores = scores

    def __getitem__(self, idx):
        return self.sequences[idx]

    def __iter__(self):
        return iter(self.sequences)


def save_checkpoint(model: ZeroLM, path: str, extra: dict | None = None):
    torch.save({
        "config": asdict(model.config),
        "model": model.state_dict(),
        **(extra or {}),
    }, path)


def load_checkpoint(path: str, map_location="cpu") -> tuple[ZeroLM, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = ZeroLM(cfg)
    model.load_state_dict(ckpt["model"])
    return model, ckpt
