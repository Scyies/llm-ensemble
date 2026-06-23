"""Local llama.cpp GGUF model configuration.

Each configured model is a logical ensemble member. The local runner loads that
member's GGUF file directly through llama-cpp-python and writes outputs under
``output_name`` so voting can identify each model's file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LlamaCppModelConfig:
    """A single GGUF-backed llama.cpp model used by the local ensemble."""

    name: str
    model_path: str = ""
    model_path_env: str = ""
    output_name: str = ""
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    n_threads: int | None = None
    chat_format: str | None = None
    verbose: bool = False

    @property
    def result_basename(self) -> str:
        return self.output_name or self.name.split(":", 1)[0]


def _env_suffix(name: str) -> str:
    suffix = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()
    return suffix or "MODEL"


@lru_cache
def _read_env_file() -> dict[str, str]:
    path = PROJECT_ROOT / ".env"
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def _getenv(key: str) -> str | None:
    return os.getenv(key) or _read_env_file().get(key)


def _env_int(key: str) -> int | None:
    raw = _getenv(key)
    if raw is None or raw == "":
        return None
    return int(raw)


def resolve_model_path(config: LlamaCppModelConfig) -> Path:
    """Resolve per-model env override, global env fallback, then config path."""
    env_key = config.model_path_env or f"LLAMACPP_{_env_suffix(config.name)}_MODEL_PATH"
    raw = _getenv(env_key) or config.model_path or _getenv("LLAMACPP_MODEL_PATH")
    if not raw:
        raise ValueError(
            f"No GGUF path configured for {config.name}. Set {env_key}, "
            "LLAMACPP_MODEL_PATH, or pass --model-path."
        )
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def resolve_runtime(config: LlamaCppModelConfig) -> LlamaCppModelConfig:
    """Apply optional global runtime env overrides."""
    n_gpu_layers = _env_int("LLAMACPP_N_GPU_LAYERS")
    return replace(
        config,
        n_ctx=_env_int("LLAMACPP_N_CTX") or config.n_ctx,
        n_gpu_layers=n_gpu_layers if n_gpu_layers is not None else config.n_gpu_layers,
        n_threads=_env_int("LLAMACPP_N_THREADS") or config.n_threads,
    )


LOCAL_MODELS: dict[str, LlamaCppModelConfig] = {
    "qwen2.5": LlamaCppModelConfig(
        name="qwen2.5",
        output_name="qwen2.5",
        model_path_env="LLAMACPP_QWEN_MODEL_PATH",
    ),
    "llama3.1": LlamaCppModelConfig(
        name="llama3.1",
        output_name="llama3.1",
        model_path_env="LLAMACPP_LLAMA31_MODEL_PATH",
    ),
    "gemma2": LlamaCppModelConfig(
        name="gemma2",
        output_name="gemma2",
        model_path_env="LLAMACPP_GEMMA2_MODEL_PATH",
    ),
    "gemma-4-e4b": LlamaCppModelConfig(
        name="gemma-4-e4b",
        output_name="gemma-4-e4b",
        model_path_env="LLAMACPP_GEMMA4_E4B_MODEL_PATH",
    ),
}

DEFAULT_LOCAL_MODEL_NAMES = ["qwen2.5", "llama3.1", "gemma2"]


def resolve_local_model(name: str, *, model_path: str | None = None) -> LlamaCppModelConfig:
    """Return a configured local model, or an ad hoc model using env/CLI path."""
    config = LOCAL_MODELS.get(name) or LlamaCppModelConfig(name=name)
    if model_path:
        config = replace(config, model_path=model_path, model_path_env="")
    return resolve_runtime(config)
