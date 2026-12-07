"""Byte-level BPE tokenizer, written from scratch.

No tiktoken, no sentencepiece, no HF tokenizers. Bytes 0-255 are the base
vocabulary; merges are learned with the classic incremental pair-count
algorithm (heap + inverted index), so training a 4k vocab takes seconds
instead of hours.

Special tokens are fixed ids right after the byte range so the tokenizer can
be dropped into Project Adam, which expects Qwen-style chat markers.
"""

from __future__ import annotations

import heapq
import json
import os
import re
from collections import Counter, defaultdict

# GPT-2 style pre-tokenization. Splits into words/numbers/punctuation runs,
# keeping the leading space attached to the following word.
_PRE_TOKEN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

SPECIAL_TOKENS = {
    "<|endoftext|>": 256,
    "<|im_start|>": 257,
    "<|im_end|>": 258,
    "<|pad|>": 259,
}
_BASE_VOCAB = 256
_FIRST_MERGE_ID = 256 + len(SPECIAL_TOKENS)


def _pairs(word: tuple[int, ...]):
    return zip(word, word[1:])


def _merge_word(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair`, left to right."""
    out: list[int] = []
    i = 0
    n = len(word)
    a, b = pair
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Trainable byte-level BPE.

    Attributes mirror the bits of the HF tokenizer API that Project Adam uses
    (`encode`, `decode`, `__call__`, `apply_chat_template`, `eos_token_id`).
    """

    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 special_tokens: dict[str, int] | None = None):
        self.special_tokens = dict(special_tokens or SPECIAL_TOKENS)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._rebuild()

    # ------------------------------------------------------------------ vocab
    def _rebuild(self):
        vocab: list[bytes] = [bytes([i]) for i in range(_BASE_VOCAB)]
        self._token_to_id: dict[bytes, int] = {bytes([i]): i for i in range(_BASE_VOCAB)}
        next_id = _BASE_VOCAB
        for text, tid in sorted(self.special_tokens.items(), key=lambda kv: kv[1]):
            vocab.append(text.encode("utf-8"))
            self._token_to_id[text.encode("utf-8")] = tid
            next_id = max(next_id, tid + 1)
        self._special_ids = {tid: text for text, tid in self.special_tokens.items()}
        if self.merges:
            assert next_id == _FIRST_MERGE_ID, "merge ids must start after specials"
            self._rank: dict[tuple[int, int], int] = {}
            self._pair_to_id: dict[tuple[int, int], int] = {}
            for i, pair in enumerate(self.merges):
                tid = _FIRST_MERGE_ID + i
                self._rank[tuple(pair)] = i
                self._pair_to_id[tuple(pair)] = tid
                vocab.append(vocab[pair[0]] + vocab[pair[1]])
                self._token_to_id[vocab[-1]] = tid
        else:
            self._rank = {}
            self._pair_to_id = {}
        self._vocab = vocab
        self._id_to_bytes = vocab
        self._cache: dict[str, list[int]] = {}
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = self.special_tokens["<|endoftext|>"]
        self.pad_token = "<|pad|>"
        self.pad_token_id = self.special_tokens["<|pad|>"]
        self.bos_token = "<|endoftext|>"
        self.bos_token_id = self.eos_token_id
        self.unk_token_id = None
        self.all_special_ids = sorted(self.special_tokens.values())
        self.all_special_tokens = sorted(self.special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    # ---------------------------------------------------------------- training
    @staticmethod
    def _pretokenize(text: str) -> dict[tuple[int, ...], int]:
        counts: Counter[str] = Counter()
        for m in _PRE_TOKEN.finditer(text):
            counts[m.group(0)] += 1
        return {tuple(w.encode("utf-8")): c for w, c in counts.items()}

    def train(self, text: str, vocab_size: int = 4096, verbose: bool = True) -> "BPETokenizer":
        """Learn merges from raw text until `vocab_size` entries exist."""
        target_merges = vocab_size - _FIRST_MERGE_ID
        if target_merges <= 0:
            return self

        words = self._pretokenize(text)
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        for w, c in words.items():
            for p in _pairs(w):
                pair_counts[p] += c
                pair_words[p].add(w)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        vocab_bytes = ([bytes([i]) for i in range(_BASE_VOCAB)]
                       + [b"" for _ in range(_FIRST_MERGE_ID - _BASE_VOCAB)])

        for step in range(target_merges):
            best = None
            while heap:
                negc, p = heapq.heappop(heap)
                if negc < 0 and pair_counts.get(p, 0) == -negc:
                    best = p
                    break
            if best is None:
                break

            new_id = _FIRST_MERGE_ID + len(merges)
            merges.append(best)
            vocab_bytes.append(vocab_bytes[best[0]] + vocab_bytes[best[1]])
            affected = list(pair_words.pop(best, set()))
            removed = {w: words.pop(w) for w in affected}

            # Subtract the old pair statistics of every affected word.
            for w, c in removed.items():
                for q in _pairs(w):
                    pair_counts[q] -= c
                    if pair_counts[q] <= 0:
                        pair_counts.pop(q, None)
                    bucket = pair_words.get(q)
                    if bucket is not None:
                        bucket.discard(w)
                        if not bucket:
                            pair_words.pop(q, None)

            # Apply the merge and add the new statistics back.
            for w, c in removed.items():
                nw = _merge_word(w, best, new_id)
                words[nw] = words.get(nw, 0) + c
                seen: set[tuple[int, int]] = set()
                for q in _pairs(nw):
                    pair_counts[q] += c
                    pair_words[q].add(nw)
                    if q not in seen:
                        seen.add(q)
                        heapq.heappush(heap, (-pair_counts[q], q))

            if verbose and (step + 1) % 500 == 0:
                p = best
                print(f"  merge {step + 1}/{target_merges}: "
                      f"{vocab_bytes[p[0]] + vocab_bytes[p[1]]!r}", flush=True)

        self.merges = merges
        self._rebuild()
        if verbose:
            print(f"trained {len(merges)} merges, vocab_size={self.vocab_size}", flush=True)
        return self

    # --------------------------------------------------------------- encoding
    def _bpe(self, word: tuple[int, ...]) -> list[int]:
        tokens = list(word)
        if len(tokens) < 2:
            return tokens
        while len(tokens) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(tokens) - 1):
                r = self._rank.get((tokens[i], tokens[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            a, b = tokens[best_i], tokens[best_i + 1]
            tokens[best_i:best_i + 2] = [self._pair_to_id[(a, b)]]
        return tokens

    def encode(self, text: str, *, add_special_tokens: bool = False,
               allowed_special: bool = False, **_) -> list[int]:
        ids: list[int] = []
        if allowed_special or True:  # always honor literal special markers
            parts = re.split("(" + "|".join(re.escape(t) for t in self.all_special_tokens) + ")", text)
        for part in parts:
            if not part:
                continue
            special = self.special_tokens.get(part)
            if special is not None:
                ids.append(special)
                continue
            for m in _PRE_TOKEN.finditer(part):
                chunk = m.group(0)
                cached = self._cache.get(chunk)
                if cached is None:
                    cached = self._bpe(tuple(chunk.encode("utf-8")))
                    if len(self._cache) < 200_000:
                        self._cache[chunk] = cached
                ids.extend(cached)
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids, *, skip_special_tokens: bool = False, **_) -> str:
        if isinstance(ids, int):
            ids = [ids]
        elif hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        out = bytearray()
        for tid in ids:
            tid = int(tid)
            if tid in self._special_ids:
                if skip_special_tokens:
                    continue
                out += self._special_ids[tid].encode("utf-8")
                continue
            if 0 <= tid < len(self._id_to_bytes):
                out += self._id_to_bytes[tid]
        return out.decode("utf-8", errors="replace")

    # ----------------------------------------------------------- HF shims
    def __call__(self, text, return_tensors=None, truncation=False,
                 max_length=None, add_special_tokens=False, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length and len(ids) > max_length:
            ids = ids[:max_length]
        attention = [1] * len(ids)
        if return_tensors == "pt":
            import torch
            batch = {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attention], dtype=torch.long),
            }
            return _Encoded(batch)
        return {"input_ids": ids, "attention_mask": attention}

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        if tokenize:
            return self.encode(text)
        return text

    # -------------------------------------------------------------- persistence
    def save(self, path: str):
        payload = {
            "format": "zerollm-bpe-v1",
            "merges": [[a, b] for a, b in self.merges],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        return cls(merges=[tuple(p) for p in payload["merges"]],
                   special_tokens=payload.get("special_tokens", SPECIAL_TOKENS))

    def __len__(self):
        return self.vocab_size

    def __repr__(self):
        return f"BPETokenizer(vocab_size={self.vocab_size}, merges={len(self.merges)})"


class _Encoded(dict):
    """Tiny stand-in for HF BatchEncoding: supports `**enc` and `.to(device)`."""

    def to(self, device):
        import torch
        for k, v in self.items():
            if isinstance(v, torch.Tensor):
                self[k] = v.to(device)
        return self


if __name__ == "__main__":  # smoke test
    sample = ("Once upon a time there was a little girl named Lily. "
              "She loved to play with her dog Max in the garden.\n") * 200
    tok = BPETokenizer().train(sample, vocab_size=512, verbose=False)
    text = "Lily and Max played in the garden."
    ids = tok.encode(text)
    print(ids)
    print(tok.decode(ids))
    assert tok.decode(ids) == text
    print("roundtrip ok")
