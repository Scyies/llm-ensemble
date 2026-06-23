"""Normalize and validate model output against the task schema."""

from __future__ import annotations

import unicodedata
from typing import Any

from config import TaskConfig


def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.strip().upper()


def normalize_field(task: TaskConfig, name: str, value: Any) -> str:
    """Coerce a value to a field's canonical form.

    For categorical fields, match (accent/case-insensitively) against the
    allowed values; unknown values are returned stripped so they surface as
    divergences instead of being silently dropped. Free-text fields pass
    through trimmed.
    """
    spec = next((f for f in task.fields if f.name == name), None)
    raw = "" if value is None else str(value).strip()
    if spec is None or not spec.allowed:
        return raw
    norm = _norm(raw)
    for allowed in spec.allowed:
        if _norm(allowed) == norm:
            return allowed
    return raw


def validate_record(task: TaskConfig, record: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Fill missing keys, normalize values, and return advisory flags.

    Flags drive the optional retry in the runners but never silently overwrite
    a model's answer.
    """
    if not isinstance(record, dict):
        return {"error": "non-dict model output", "raw": str(record)}, ["not_dict"]

    flags: list[str] = []
    out = dict(record)
    for spec in task.fields:
        if spec.name not in out:
            flags.append(f"missing:{spec.name}")
            out[spec.name] = ""
        out[spec.name] = normalize_field(task, spec.name, out.get(spec.name, ""))
        if spec.allowed and out[spec.name] and out[spec.name] not in spec.allowed:
            flags.append(f"invalid:{spec.name}")
    return out, flags


def needs_retry(record: dict[str, Any], flags: list[str]) -> bool:
    if not isinstance(record, dict) or "error" in record:
        return True
    return any(f.startswith(("missing:", "invalid:")) for f in flags)
