"""Local llama.cpp model endpoint configuration.

Each configured model is a logical ensemble member. The runner sends requests to
that member's OpenAI-compatible llama.cpp server endpoint and writes outputs
under ``output_name`` so voting can identify each model's file.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DEFAULT_LLAMA_CPP_BASE_URL = "http://127.0.0.1:8080"
PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LlamaCppModelConfig:
    """A single llama.cpp-served model used by the local ensemble."""

    name: str
    model: str = ""
    output_name: str = ""
    base_url: str = ""
    base_url_env: str = ""
    timeout_s: int = 120

    @property
    def api_model(self) -> str:
        return self.model or self.name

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


def normalize_base_url(raw: str | None) -> str:
    """Normalize a llama.cpp base URL for client connections."""
    host = (raw or "").strip() or DEFAULT_LLAMA_CPP_BASE_URL
    if "://" not in host:
        host = "http://" + host
    parts = urlsplit(host)
    hostname = parts.hostname or "127.0.0.1"
    if hostname in ("0.0.0.0", "localhost"):
        hostname = "127.0.0.1"
    netloc = hostname
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    elif not parts.netloc:
        netloc = f"{netloc}:8080"
    return urlunsplit((parts.scheme or "http", netloc, parts.path.rstrip("/"), "", ""))


def resolve_base_url(config: LlamaCppModelConfig) -> str:
    """Resolve per-model env override, global env fallback, then config default."""
    env_key = config.base_url_env or f"LLAMACPP_{_env_suffix(config.name)}_BASE_URL"
    raw = _getenv(env_key) or config.base_url or _getenv("LLAMACPP_BASE_URL")
    return normalize_base_url(raw)


LOCAL_MODELS: dict[str, LlamaCppModelConfig] = {
    "qwen2.5": LlamaCppModelConfig(
        name="qwen2.5",
        model="qwen2.5-7b-instruct-q4_K_M",
        output_name="qwen2.5",
        base_url_env="LLAMACPP_QWEN_BASE_URL",
    ),
    "llama3.1": LlamaCppModelConfig(
        name="llama3.1",
        model="llama3.1-8b-instruct-q4_K_M",
        output_name="llama3.1",
        base_url_env="LLAMACPP_LLAMA31_BASE_URL",
    ),
    "gemma2": LlamaCppModelConfig(
        name="gemma2",
        model="gemma2-9b-instruct-q4_K_M",
        output_name="gemma2",
        base_url_env="LLAMACPP_GEMMA2_BASE_URL",
    ),
}

DEFAULT_LOCAL_MODEL_NAMES = ["qwen2.5", "llama3.1", "gemma2"]


def resolve_local_model(name: str, *, base_url: str | None = None) -> LlamaCppModelConfig:
    """Return a configured local model, or an ad hoc model using the default endpoint."""
    config = LOCAL_MODELS.get(name) or LlamaCppModelConfig(name=name, model=name)
    if base_url:
        return replace(config, base_url=base_url, base_url_env="")
    return config
