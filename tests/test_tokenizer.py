import os
import random
import tempfile

from zerollm.tokenizer import BPETokenizer, SPECIAL_TOKENS


def corpus(n=4000, seed=0):
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = ["".join(rng.choice(letters) for _ in range(rng.randint(3, 9)))
             for _ in range(n)]
    return " ".join(words)


def make_tokenizer():
    return BPETokenizer().train(corpus(), vocab_size=400, verbose=False)


def test_roundtrip_ascii_and_unicode():
    tok = make_tokenizer()
    for text in ["And God said, Let there be light: and there was light.",
                 "Lalu terang itu jadi.",
                 "naïve café — “quotes” 日本語",
                 "  multiple   spaces\tand\ttabs\n"]:
        assert tok.decode(tok.encode(text)) == text


def test_vocab_size_and_specials():
    tok = make_tokenizer()
    assert tok.vocab_size == 400
    assert tok.eos_token_id == SPECIAL_TOKENS["<|endoftext|>"]
    ids = tok.encode("<|im_start|>user\nHello<|im_end|>")
    assert SPECIAL_TOKENS["<|im_start|>"] in ids
    assert SPECIAL_TOKENS["<|im_end|>"] in ids
    # skip_special_tokens drops markers, keeps content
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert "<|im_start|>" not in decoded and "Hello" in decoded


def test_chat_template_matches_qwen_shape():
    tok = make_tokenizer()
    text = tok.apply_chat_template([{"role": "user", "content": "hi"}],
                                   add_generation_prompt=True)
    assert text == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_encode_call_shim():
    tok = make_tokenizer()
    enc = tok("hello world", return_tensors="pt")
    assert enc["input_ids"].shape[0] == 1
    assert enc["attention_mask"].sum().item() == enc["input_ids"].shape[1]
    assert enc.to("cpu") is enc
    truncated = tok("word " * 100, return_tensors="pt", truncation=True, max_length=8)
    assert truncated["input_ids"].shape[1] == 8


def test_save_load():
    tok = make_tokenizer()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tok.json")
        tok.save(path)
        tok2 = BPETokenizer.load(path)
    text = "The LORD is my shepherd."
    assert tok2.encode(text) == tok.encode(text)
    assert tok2.decode(tok2.encode(text)) == text
