"""Prompts layer: the system + instruction sent to each model.

Two things live here:

* ``DEFAULT_PROMPT`` — used for any model without an override. Its instruction
  is generated from the task schema in ``config.py`` so the wording and the
  allowed values never drift apart.
* ``MODEL_PROMPTS`` — per-model overrides. Some models (smaller, non-English,
  or reasoning models) need different phrasing. Key by the full Ollama tag
  (``"qwen2.5:7b-instruct-q4_K_M"``) or the base name (``"qwen2.5"``).

Edit this file to tune prompts; the evaluation harness records a hash of the
resolved prompt so you can tell which wording produced which scores.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from config import TASK, TaskConfig


@dataclass(frozen=True)
class PromptSpec:
    system: str
    instruction: str

    def hash(self) -> str:
        digest = hashlib.sha1(f"{self.system}\n--\n{self.instruction}".encode("utf-8"))
        return digest.hexdigest()[:10]


def auto_instruction(task: TaskConfig) -> str:
    """Generate task instructions from the field schema."""
    lines = ["Read the text below and classify it.", "", "Rules:"]
    n = 1
    for field in task.fields:
        if field.allowed:
            lines.append(f"{n}. `{field.name}` must be one of: {', '.join(field.allowed)}.")
        else:
            lines.append(f"{n}. `{field.name}`: {field.description or 'a short free-text value'}.")
        n += 1
    lines.append(f"{n}. Return ONLY a JSON object with exactly these keys: "
                 f"{', '.join(task.field_names)}.")
    lines.append(f"{n + 1}. Do not include the {task.columns.id} in your answer.")
    return "\n".join(lines)


DEFAULT_PROMPT = PromptSpec(
    system="You are a precise classification assistant. Respond with valid minified JSON only.",
    instruction=auto_instruction(TASK),
)


# Per-model overrides. Example (kept commented as a template):
MODEL_PROMPTS: dict[str, PromptSpec] = {
    # "gemma2": PromptSpec(
    #     system="You are a classification assistant. Output only JSON, no prose.",
    #     instruction=auto_instruction(TASK) + "\n\nReturn a single line of JSON.",
    # ),
}


def _base_name(model: str) -> str:
    return model.split(":", 1)[0].split("/")[-1]


def resolve_prompt(model: str | None) -> PromptSpec:
    """Pick the prompt for a model: exact tag, then base name, then default."""
    if not model:
        return DEFAULT_PROMPT
    if model in MODEL_PROMPTS:
        return MODEL_PROMPTS[model]
    return MODEL_PROMPTS.get(_base_name(model), DEFAULT_PROMPT)


def build_messages(text: str, row_id: str, *, model: str | None = None) -> list[dict[str, str]]:
    """Build the chat messages for one row, using the model's resolved prompt."""
    spec = resolve_prompt(model)
    user = f"{spec.instruction}\n\nROW ID (reference only): {row_id}\n\nTEXT:\n{text}"
    return [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": user},
    ]
