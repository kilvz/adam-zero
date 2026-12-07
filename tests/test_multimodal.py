"""Multimodal conditioning smoke tests (CPU, tiny model)."""
import torch

from zerollm.model import ModelConfig, ZeroLM
from zerollm.multimodal import (
    attach_projectors,
    build_prefix,
    caption,
    load_projectors,
    save_projectors,
    trainable_media_parameters,
)
from zerollm.tokenizer import BPETokenizer


def tiny():
    tok = BPETokenizer()
    tok.train("the quick brown fox jumps over the lazy dog " * 40, vocab_size=320,
              verbose=False)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layer=2, n_head=2,
                      d_ff=128, max_seq_len=64, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    return ZeroLM(cfg), tok


def test_prefix_changes_logits_and_trains():
    model, tok = tiny()
    model.eval()
    attach_projectors(model, vision_dim=8, audio_dim=8, n_tokens=2)
    params = trainable_media_parameters(model)
    assert params and all("vision_proj" in n or "audio_proj" in n
                          for n, p in model.named_parameters() if p.requires_grad)

    ids = torch.randint(0, tok.vocab_size, (2, 6))
    v = torch.randn(2, 8, requires_grad=True)

    with torch.no_grad():
        plain = model(ids).logits
        prefix = build_prefix(model, vision=v.detach())
        prem = model(ids, prefix_embeds=prefix).logits
    assert not torch.allclose(plain[:, -1], prem[:, -1])

    opt = torch.optim.AdamW(params, lr=1e-2)
    losses = []
    for _ in range(25):
        out = model(ids, labels=ids, prefix_embeds=build_prefix(model, vision=v))
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        losses.append(float(out.loss))
    assert losses[-1] < losses[0]


def test_projector_roundtrip_and_caption():
    model, tok = tiny()
    attach_projectors(model, vision_dim=8, audio_dim=8, n_tokens=2)
    save_projectors(model, "/tmp/mm_test.pt")
    model2, _ = tiny()
    load_projectors(model2, "/tmp/mm_test.pt")
    assert model2.vision_proj.in_dim == 8
    text = caption(model2, tok, vision=torch.randn(1, 8), max_new_tokens=5,
                   do_sample=False)
    assert isinstance(text, str)


def test_sequence_length_guard_with_prefix():
    model, tok = tiny()
    attach_projectors(model, vision_dim=8, audio_dim=8, n_tokens=2)
    ids = torch.randint(0, tok.vocab_size, (1, 64))
    prefix = build_prefix(model, vision=torch.randn(1, 8))
    out = model(ids, prefix_embeds=prefix)
    assert out.logits.shape[1] == 64
