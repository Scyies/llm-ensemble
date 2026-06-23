"""Resilient JSON extraction from model output, plus result persistence."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

_JSON_BLOCK_RE = re.compile(r"```json\s*([\s\S]*?)\s*```", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```\w*\s*([\s\S]*?)\s*```")


def _largest_braced_span(text: str) -> tuple[int, int] | None:
    """Return (start, end) of the largest top-level ``{ ... }`` object."""
    stack: list[int] = []
    best: tuple[int, int] | None = None
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            if not stack:
                span = (start, i + 1)
                if best is None or (span[1] - span[0]) > (best[1] - best[0]):
                    best = span
    return best


def _sanitize(text: str) -> str:
    """Best-effort cleanup so near-JSON text becomes parseable."""
    text = (
        text.replace("“", '"').replace("”", '"')
        .replace("’", "'").replace("‘", "'")
    )
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r",\s*(\]|\})", r"\1", text)  # trailing commas
    return text


def parse_json_object(raw: str | None) -> dict[str, Any] | None:
    """Extract a single JSON object from a model response, tolerating noise.

    Strategies, in order: direct parse, ```json``` fence, any code fence,
    largest braced span, sanitized whole-string parse. Returns ``None`` if
    nothing parses into a dict.
    """
    if not raw:
        return None

    candidates: list[str] = [raw]
    m = _JSON_BLOCK_RE.search(raw)
    if m:
        candidates.append(m.group(1))
    m = _CODE_BLOCK_RE.search(raw)
    if m:
        candidates.append(m.group(1))
    span = _largest_braced_span(raw)
    if span:
        candidates.append(raw[span[0]:span[1]])

    for candidate in candidates:
        for variant in (candidate.strip(), _sanitize(candidate.strip())):
            try:
                data = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    return None


def _safe_name(name: str) -> str:
    return re.sub(r"[\\/]+", "_", str(name))


def save_results(results: list[dict], output_dir: str | Path, model_name: str) -> Path:
    """Write a model's results to a unique timestamped JSON file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out_path = out_dir / f"{_safe_name(model_name)}-{stamp}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return out_path


def save_json(data: Any, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
