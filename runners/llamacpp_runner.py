"""Run a local model served by llama.cpp over every row of the input table.

The runner talks to llama.cpp's OpenAI-compatible chat-completions endpoint and
emits the same per-model JSON file shape consumed by the voting stage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TASK  # noqa: E402
from ensemble.json_io import parse_json_object, save_results  # noqa: E402
from ensemble.preprocess import preprocess_text  # noqa: E402
from ensemble.tabular_io import (  # noqa: E402
    load_table,
    resolve_column,
    truncate,
    try_resolve_column,
)
from ensemble.validation import needs_retry, validate_record  # noqa: E402
from models import LlamaCppModelConfig, resolve_base_url, resolve_local_model  # noqa: E402
from prompts import build_messages  # noqa: E402

# --- generation defaults (override by editing models.py / server launch flags) ---
TEMPERATURE = 0.1
TOP_P = 0.9
RETRY_TEMPERATURE = 0.2
RETRY_TOP_P = 0.8
KEEP_START: int | None = 1500            # truncate long text before sending (None = no limit)
KEEP_END: int | None = 1500
PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "50"))

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model_outputs"


def _url(config: LlamaCppModelConfig, path: str) -> str:
    base = resolve_base_url(config).rstrip("/")
    suffix = "/" + path.lstrip("/")
    if base.endswith("/v1") and suffix.startswith("/v1/"):
        suffix = suffix[3:]
    return f"{base}{suffix}"


def _request_json(method: str, url: str, *,
                  payload: dict | None = None, timeout_s: int = 120) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(
        url,
        data=body,
        method=method,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    with urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {"data": data}


def check_llamacpp(config: LlamaCppModelConfig) -> None:
    """Fail fast with a clear message if the configured llama.cpp server is unreachable."""
    last_error: Exception | None = None
    for path in ("/health", "/v1/models"):
        try:
            _request_json("GET", _url(config, path), timeout_s=min(config.timeout_s, 10))
            return
        except HTTPError as exc:
            last_error = exc
            if exc.code != 404:
                break
        except Exception as exc:
            last_error = exc
    raise RuntimeError(
        f"Cannot reach llama.cpp server for {config.name} at {resolve_base_url(config)}. "
        "Start llama-server for this model, or set its LLAMACPP_*_BASE_URL env var. "
        f"[{last_error.__class__.__name__ if last_error else 'unknown'}: {last_error}]"
    )


def _chat_completion(config: LlamaCppModelConfig, text: str, row_id: str, *,
                     temperature: float, top_p: float) -> str:
    payload = {
        "model": config.api_model,
        "messages": build_messages(text, row_id, model=config.name),
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    response = _request_json(
        "POST",
        _url(config, "/v1/chat/completions"),
        payload=payload,
        timeout_s=config.timeout_s,
    )
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"chat response has no choices: {response}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError(f"chat response has no message content: {response}")
    return content.strip()


def _call_model(config: LlamaCppModelConfig, text: str, row_id: str, *,
                temperature: float, top_p: float) -> dict:
    try:
        raw = _chat_completion(config, text, row_id, temperature=temperature, top_p=top_p)
        data = parse_json_object(raw)
        if not isinstance(data, dict):
            return {"error": "invalid JSON from model", "raw": raw}
        return data
    except Exception as exc:  # surface, don't crash the whole run
        return {"error": f"model call failed: {exc.__class__.__name__}: {exc}"}


def _enrich(record: dict, *, row_id: str, preserved: dict, text_used: str) -> dict:
    record.pop(TASK.columns.id, None)
    record[TASK.columns.id] = row_id
    for key, value in preserved.items():
        record[key] = value
    record[TASK.columns.text] = text_used
    return record


def run(model_name: str, input_path: str | Path, output_dir: str | Path,
        *, sheet: str | int = 0, retry: bool = True, base_url: str | None = None) -> Path:
    config = resolve_local_model(model_name, base_url=base_url)
    check_llamacpp(config)
    df = load_table(input_path, sheet=sheet)
    text_col = resolve_column(df, TASK.columns.text, TASK.columns.aliases.get("text", ()))
    id_col = resolve_column(df, TASK.columns.id, TASK.columns.aliases.get("id", ()))
    preserve_cols = {
        col: try_resolve_column(df, col, TASK.columns.aliases.get(col, ()))
        for col in TASK.columns.preserve
    }

    total = len(df)
    if total == 0:
        print("No rows found in the input table.")
        return save_results([], output_dir, config.result_basename)

    print(f"Processing {total} rows with {config.name} at {resolve_base_url(config)}...")
    results: list[dict] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        row_id = str(row[id_col]).strip()
        text = truncate(preprocess_text(row[text_col]), KEEP_START, KEEP_END)
        preserved = {
            col: ("" if src is None else str(row[src]).strip())
            for col, src in preserve_cols.items()
        }

        record, flags = validate_record(TASK, _call_model(
            config, text, row_id, temperature=TEMPERATURE, top_p=TOP_P))
        record = _enrich(record, row_id=row_id, preserved=preserved, text_used=text)

        if retry and needs_retry(record, flags):
            retried, retry_flags = validate_record(TASK, _call_model(
                config, text, row_id, temperature=RETRY_TEMPERATURE, top_p=RETRY_TOP_P))
            if not needs_retry(retried, retry_flags):
                record = _enrich(retried, row_id=row_id, preserved=preserved, text_used=text)

        results.append(record)
        if idx == 1 or idx == total or (PROGRESS_EVERY and idx % PROGRESS_EVERY == 0):
            print(f"PROGRESS: {idx}/{total} ({idx / total * 100:.1f}%)")

    out_file = save_results(results, output_dir, config.result_basename)
    errors = sum(1 for r in results if "error" in r)
    print(f"Done. Saved to: {out_file}")
    print(f"Rows: {len(results)} | Errors: {errors}")
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a llama.cpp-served local model over the input table.")
    ap.add_argument("--input", required=True, help="Path to the input .csv/.xlsx file")
    ap.add_argument("--model", required=True, help="Configured model name from models.py")
    ap.add_argument("--base-url", default=None, help="Override this model's llama.cpp base URL")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for JSON")
    ap.add_argument("--sheet", default=0, help="Worksheet index or name (Excel only)")
    ap.add_argument("--no-retry", action="store_true", help="Disable the single low-confidence retry")
    args = ap.parse_args()

    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    run(args.model, args.input, args.output, sheet=sheet, retry=not args.no_retry,
        base_url=args.base_url)


if __name__ == "__main__":
    main()
