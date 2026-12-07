"""Reproduces exactly what Project Adam's LanguageInterface does with the model."""

import threading

import pytest
import torch

transformers = pytest.importorskip("transformers")

from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer  # noqa: E402

from zerollm.model import ModelConfig, ZeroLM  # noqa: E402
from zerollm.tokenizer import BPETokenizer  # noqa: E402


def tiny(n_words=1500):
    import random

    rng = random.Random(1)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz")
                     for _ in range(rng.randint(3, 8))) for _ in range(n_words)]
    tok = BPETokenizer().train(" ".join(words), vocab_size=320, verbose=False)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layer=2,
                      n_head=2, d_ff=128, max_seq_len=128,
                      eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return ZeroLM(cfg).eval(), tok


class _SentenceStopper(StoppingCriteria):
    def __init__(self, tokenizer, min_tokens=3):
        self.tokenizer = tokenizer
        self.min_tokens = min_tokens
        self.count = 0

    def __call__(self, input_ids, scores, **kwargs):
        self.count += 1
        if self.count < self.min_tokens:
            return False
        last = self.tokenizer.decode(input_ids[0, -1], skip_special_tokens=True)
        return last in (".", "!", "?")


def test_adam_language_interface_flow():
    model, tok = tiny()
    messages = [{"role": "system", "content": "You are Adam."},
                {"role": "user", "content": "Hello there"}]

    # language.py: build prompt, tokenize, .to(device)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cpu")
    assert inputs["input_ids"].dtype == torch.long

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**inputs, streamer=streamer,
                  stopping_criteria=StoppingCriteriaList([_SentenceStopper(tok)]),
                  max_new_tokens=12, output_scores=True,
                  return_dict_in_generate=True, temperature=0.8, top_p=0.9)
    ref = []
    thread = threading.Thread(target=lambda: ref.append(model.generate(**kwargs)), daemon=True)
    thread.start()
    pieces = list(streamer)
    thread.join(timeout=30)

    assert pieces, "streamer produced no text"
    assert ref and ref[0].scores is not None
    # Adam feeds this to metacog.estimate_confidence -> softmax(-1) must work
    logits = torch.stack(ref[0].scores)[-1:]
    assert logits.shape[-1] == tok.vocab_size
    probs = logits.softmax(dim=-1)
    assert torch.isfinite(probs).all()


def test_adam_lora_train_step_contract():
    from zerollm.lora import apply_lora, zero_lora

    model, tok = tiny()
    wrapped = apply_lora(model, targets=("q_proj", "v_proj"), r=4, alpha=8)
    assert wrapped == 4  # 2 layers x (q_proj, v_proj)

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all("lora" in n for n, p in model.named_parameters() if p.requires_grad)

    text = tok.apply_chat_template([{"role": "user", "content": "hi"},
                                    {"role": "assistant", "content": "hello"}],
                                   add_generation_prompt=False)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
    out = model(**enc, labels=enc["input_ids"].clone(), use_cache=False)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None for p in trainable)

    state = {k: v for k, v in model.state_dict().items() if "lora" in k}
    assert state, "adapter save would be empty"

    zero_lora(model)
    assert all(torch.count_nonzero(v) == 0 for k, v in model.state_dict().items()
               if "lora_B" in k)
