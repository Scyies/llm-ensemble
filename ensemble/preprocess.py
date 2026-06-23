"""Light, domain-neutral text cleanup before sending rows to the models."""

from __future__ import annotations

import re

_SEPARATOR_RE = re.compile(r"^\s*[-=_*]{3,}\s*$")
_URL_ONLY_RE = re.compile(r"^https?://\S+\s*$", re.IGNORECASE)
_INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def preprocess_text(text: str | None) -> str:
    """Drop blank/separator/URL-only lines, strip inline URLs, collapse spaces.

    Intentionally conservative: it never removes content lines, only obvious
    boilerplate. Extend this for your own data (e.g. signatures, headers).
    """
    if text is None:
        return ""
    lines: list[str] = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line or _SEPARATOR_RE.match(line) or _URL_ONLY_RE.match(line):
            continue
        line = _INLINE_URL_RE.sub("", line).strip()
        if line:
            lines.append(line)
    cleaned = "\n".join(lines)
    return re.sub(r"[ \t]+", " ", cleaned).strip()
