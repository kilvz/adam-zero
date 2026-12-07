# Using ZeroLM as Project Adam's brain

Project Adam normally loads a HuggingFace causal LM (Qwen2.5) through
`transformers` + `peft`. ZeroLM replaces that with a model trained from
scratch, while every COGNET component (memory, metacognition, self-play,
somatic markers, MCP) keeps working.

## 1. Export a model directory

```bash
python -c "from zerollm.backend import export_model; \
  export_model('runs/bible-10m/best.pt', 'models/bible-zero', 'data/tokenizer.json')"
```

The directory contains:

```
models/bible-zero/
  zero_config.json   model hyperparameters
  model.pt           state_dict
  tokenizer.json     BPE merges + special tokens
```

`is_zero_model_dir()` recognizes exactly this shape.

## 2. Point Adam at it

```yaml
# Project-Adam/config.yaml
base_model: "models/bible-zero"
model_chain: []
device: cuda
backend:
  mode: "local"
```

Make the package importable:

```bash
pip install -e /path/to/adam-zero
```

or add it to `PYTHONPATH` inside `start_adam.sh`.

## 3. The patch

`src/project_adam/agent.py`:

```python
try:  # optional from-scratch backend
    from adam_zero.backend import is_zero_model_dir, load_zero_model
    from adam_zero.lora import apply_lora, zero_lora
    _HAS_ZERO_BACKEND = True
except ImportError:
    _HAS_ZERO_BACKEND = False
    is_zero_model_dir = lambda path: False
    load_zero_model = apply_lora = zero_lora = None
```

In `CognitiveAgent.__init__`, before the HF fallback chain:

```python
if _HAS_ZERO_BACKEND and is_zero_model_dir(BASE_MODEL):
    self.model, self.tokenizer = load_zero_model(BASE_MODEL, device=DEVICE)
    self._zero_backend = True
```

and instead of PEFT:

```python
if self.model is not None and self._zero_backend:
    wrapped = apply_lora(self.model, targets=("q_proj", "v_proj"), r=8, alpha=16)
    self.model.eval()
```

When Adam switches to a user with no saved adapter, reset the adapters:

```python
elif self._zero_backend:
    zero_lora(self.model)
```

That's the whole bridge. Everything else (`_lora_train_step`,
`_save_adapter`, `_switch_adapter`, `LanguageInterface`) already works because:

* `ZeroLM.forward(input_ids, labels=..., use_cache=...)` returns `.loss` / `.logits`
* tokenizer implements `__call__`, `.to()`, `.encode`, `.decode`,
  `.apply_chat_template`, `eos_token_id`, `pad_token_id`
* `generate()` accepts HF kwargs (`max_new_tokens`, `temperature`, `top_p`,
  `do_sample`, `repetition_penalty`, `streamer`, `stopping_criteria`,
  `output_scores`, `return_dict_in_generate`)
* LoRA parameters are named `lora_A` / `lora_B`, so Adam's
  `state_dict()`-filtered adapter files load by name

## Why not PEFT?

PEFT's `get_peft_model` assumes a `transformers` model (`prepare_inputs_for_generation`,
`PretrainedConfig`, `PeftModelForCausalLM`). ZeroLM is a plain `nn.Module`, so
`zerollm/lora.py` provides the same contract in ~80 lines and keeps the
dependency list at `torch` + `numpy`.

## Caveats

* The 12.6M model is a Bible/corpus model. Adam's prompt builder adds persona
  and memory context it has never seen; expect it to answer in scripture style
  and to be weak on general chit-chat.
* `LanguageInterface._encdec_model` (FLAN-T5) is only loaded on `HARDWARE_TIER == "high"`;
  on a 3060 tier is `mid`, so the ZeroLM path is used directly.
* Runtime `load_model()` still uses HF; to switch zero models restart Adam with
  a different `base_model`, or extend `load_model()` with the same three lines.
