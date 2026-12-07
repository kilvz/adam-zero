"""`adam_zero` import alias.

The published package is ``adam-zero`` but the code lives in ``zerollm``.
Project Adam's integration docs import from ``adam_zero``, so this package
re-exports the two modules that bridge depends on.
"""
from zerollm.backend import (  # noqa: F401
    ZERO_CONFIG,
    ZERO_TOKENIZER,
    ZERO_WEIGHTS,
    REQUIRED_FILES,
    export_model,
    is_zero_model_dir,
    load_zero_model,
)
from zerollm.model import ModelConfig, ZeroLM, load_checkpoint  # noqa: F401

__all__ = [
    "ZERO_CONFIG", "ZERO_TOKENIZER", "ZERO_WEIGHTS", "REQUIRED_FILES",
    "export_model", "is_zero_model_dir", "load_zero_model",
    "ModelConfig", "ZeroLM", "load_checkpoint",
]
