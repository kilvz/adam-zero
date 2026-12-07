"""Corpus -> uint16 token shards, plus a memmapped batch sampler."""

from __future__ import annotations

import os

import numpy as np
import torch


def tokenize_file(src: str, dst, tokenizer, max_bytes: int | None = None,
                  chunk_bytes: int = 2 << 20, verbose: bool = True) -> int:
    """Tokenize `src` into a flat uint16 stream. `dst` is a path or open binary file.
    Returns token count."""
    total_tokens = 0
    read_bytes = 0
    carry = ""
    close_after = isinstance(dst, str)
    out = open(dst, "wb") if close_after else dst
    try:
        with open(src, encoding="utf-8", errors="replace") as f:
            while True:
                block = f.read(chunk_bytes)
                if not block:
                    break
                read_bytes += len(block.encode("utf-8", errors="replace"))
                text = carry + block
                cut = text.rfind("\n")
                if cut == -1:
                    carry = text
                    continue
                text, carry = text[: cut + 1], text[cut + 1:]
                ids = np.asarray(tokenizer.encode(text), dtype=np.uint16)
                ids.tofile(out)
                total_tokens += ids.size
                if verbose and total_tokens % 5_000_000 < ids.size:
                    print(f"  tokenized {total_tokens/1e6:.1f}M tokens "
                          f"({read_bytes/1e6:.0f} MB read)", flush=True)
                if max_bytes is not None and read_bytes >= max_bytes:
                    break
            if carry:
                ids = np.asarray(tokenizer.encode(carry), dtype=np.uint16)
                ids.tofile(out)
                total_tokens += ids.size
    finally:
        if close_after:
            out.close()
    if verbose:
        print(f"wrote {total_tokens:,} tokens", flush=True)
    return total_tokens


class TokenDataset:
    """Random contiguous blocks from a memmapped token file."""

    def __init__(self, path: str, block_size: int, device="cpu"):
        self.path = path
        self.block_size = block_size
        self.device = device
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.tokens) < block_size + 1:
            raise ValueError(f"{path} has only {len(self.tokens)} tokens; "
                             f"need at least {block_size + 1}")

    def __len__(self):
        return len(self.tokens)

    def get_batch(self, batch_size: int, generator: torch.Generator | None = None):
        ix = torch.randint(len(self.tokens) - self.block_size - 1, (batch_size,),
                           generator=generator)
        x = torch.stack([
            torch.from_numpy(np.asarray(self.tokens[i: i + self.block_size], dtype=np.int64))
            for i in ix.tolist()
        ])
        y = torch.stack([
            torch.from_numpy(np.asarray(self.tokens[i + 1: i + 1 + self.block_size], dtype=np.int64))
            for i in ix.tolist()
        ])
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
