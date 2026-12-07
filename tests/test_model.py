import os
import tempfile

import torch

from zerollm.backend import export_model, is_zero_model_dir, load_zero_model
from zerollm.model import ModelConfig, ZeroLM, save_checkpoint
from zerollm.tokenizer import BPETokenizer


def tiny_model():
    cfg = ModelConfig(vocab_size=300, d_model=64, n_layer=2, n_head=2,
                      d_ff=128, max_seq_len=64, eos_token_id=-1)
    return ZeroLM(cfg)


def test_param_count_and_loss():
    model = tiny_model()
    x = torch.randint(0, 300, (2, 32))
    out = model(x, labels=x)
    assert out.logits.shape == (2, 32, 300)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.blocks[0].attn.q_proj.weight.grad is not None


def test_causality():
    torch.manual_seed(0)
    model = tiny_model().eval()
    x = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        full = model(x).logits
        prefix = model(x[:, :7]).logits
    assert torch.allclose(full[:, :7], prefix, atol=1e-5)


def test_generate_length_and_stop():
    torch.manual_seed(0)
    model = tiny_model().eval()
    x = torch.randint(0, 300, (1, 5))
    out = model.generate(x, max_new_tokens=10, temperature=0.8, top_p=0.9,
                         eos_token_id=10 ** 9)
    assert out.shape[0] == 1 and out.shape[1] == 10
    greedy = model.generate(x, max_new_tokens=4, do_sample=False, eos_token_id=10 ** 9)
    assert greedy.shape[1] == 4

    # EOS is honored: make the greedy token the eos id and expect an early stop.
    with torch.no_grad():
        probs = model(x).logits[:, -1, :]
        forced = int(probs.argmax(-1).item())
    stopped = model.generate(x, max_new_tokens=8, do_sample=False, eos_token_id=forced)
    assert stopped.shape[1] == 1


def test_generate_dict_output():
    model = tiny_model().eval()
    x = torch.randint(0, 300, (1, 3))
    out = model.generate(x, max_new_tokens=4, output_scores=True,
                         return_dict_in_generate=True)
    assert out.sequences.shape[1] == 4
    assert len(out.scores) == 4


def test_streamer_and_stopping_criteria():
    seen = []

    class FakeStreamer:
        def put(self, ids):
            seen.append(ids.tolist())

        def end(self):
            seen.append("end")

    model = tiny_model().eval()
    x = torch.randint(0, 300, (1, 3))
    model.generate(x, max_new_tokens=3, do_sample=False, streamer=FakeStreamer())
    assert seen[-1] == "end" and len(seen) == 4

    calls = {"n": 0}

    def stop(ids, scores):
        calls["n"] += 1
        return True

    model.generate(x, max_new_tokens=10, do_sample=False, stopping_criteria=stop)
    assert calls["n"] == 1


def test_export_and_load_backend():
    import random

    rng = random.Random(0)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz")
                     for _ in range(rng.randint(3, 9))) for _ in range(4000)]
    tok = BPETokenizer().train(" ".join(words), vocab_size=300, verbose=False)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layer=2,
                      n_head=2, d_ff=128, max_seq_len=64)
    model = ZeroLM(cfg)
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "ckpt.pt")
        save_checkpoint(model, ckpt, {"step": 1})
        tok_path = os.path.join(d, "tok.json")
        tok.save(tok_path)
        model_dir = os.path.join(d, "model")
        export_model(ckpt, model_dir, tok_path)
        assert is_zero_model_dir(model_dir)

        loaded, loaded_tok = load_zero_model(model_dir, device="cpu", dtype=torch.float32)
        assert loaded.num_parameters() == model.num_parameters()
        assert loaded_tok.encode("hello") == tok.encode("hello")

        x = torch.randint(0, tok.vocab_size, (1, 8))
        with torch.no_grad():
            a = model(x).logits
            b = loaded(x).logits
        assert torch.allclose(a, b, atol=1e-5)
