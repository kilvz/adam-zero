"""End-to-end check against the real exported 12.6M model, if present.

Skipped on a fresh clone: `models/` is gitignored. Export one with
`python -c "from zerollm.backend import export_model; export_model(...)"`.
"""
import os

import pytest
import torch

from zerollm.backend import is_zero_model_dir, load_zero_model
from zerollm.lora import apply_lora

MODEL_DIR = os.environ.get("ZERO_MODEL_DIR", "models/bible-zero")
pytestmark = pytest.mark.skipif(
    not is_zero_model_dir(MODEL_DIR),
    reason=f"no exported model at {MODEL_DIR}",
)


def test_real_model_loads_and_adapts():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_zero_model(MODEL_DIR, device=device)
    wrapped = apply_lora(model, targets=("q_proj", "v_proj"), r=8, alpha=16)
    assert wrapped > 0

    # Exactly the format Project Adam's _lora_encode produces.
    text = (
        "<|im_start|>user\nhow are you?<|im_end|>\n"
        "<|im_start|>assistant\nThe Lord is my shepherd.<|im_end|>"
    )
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    labels = enc["input_ids"].clone()
    assist = tok("<|im_start|>assistant", add_special_tokens=False)["input_ids"][0]
    idx = (labels[0] == assist).nonzero()
    assert idx.numel() > 0, "assistant marker must be a single special token"
    labels[0, :idx[0, 0]] = -100

    model.train()
    out = model(**enc, labels=labels, use_cache=False)
    assert torch.isfinite(out.loss)

    trainable = [p for p in model.parameters() if p.requires_grad]
    out.loss.backward()
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in trainable
    )

    opt = torch.optim.AdamW(trainable, lr=5e-5)
    opt.step()

    state = {k: v for k, v in model.state_dict().items() if "lora" in k}
    assert state, "adapter save would be empty"
    assert any(torch.count_nonzero(v) > 0 for v in state.values())

    model.eval()
    reply = model.generate(
        enc["input_ids"][:, :6], max_new_tokens=8, temperature=0.0, do_sample=False,
    )
    assert reply.shape[0] == 1


def test_adam_zero_alias_matches_zerollm():
    """Project Adam imports `adam_zero.*`; the code lives in `zerollm`."""
    import adam_zero.backend
    import adam_zero.lora
    import zerollm.backend
    import zerollm.lora

    assert adam_zero.backend.load_zero_model is zerollm.backend.load_zero_model
    assert adam_zero.lora.apply_lora is zerollm.lora.apply_lora
