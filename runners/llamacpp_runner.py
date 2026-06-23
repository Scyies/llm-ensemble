"""Run a local GGUF model through llama.cpp over every row of the input table.

The runner loads GGUF files directly via llama-cpp-python and emits the same
per-model JSON file shape consumed by the voting stage.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TASK  # noqa: E402
from ensemble.json_io import parse_json_object, save_results  # noqa: E402
from ensemble.preprocess import preprocess_text  # noqa: E402
from ensemble.tabular_io import (  # noqa: E402
    cell_to_str,
    load_table,
    resolve_column,
    truncate,
    try_resolve_column,
    validate_required_rows,
)
from ensemble.validation import needs_retry, validate_record  # noqa: E402
from models import LlamaCppModelConfig, resolve_local_model, resolve_model_path  # noqa: E402
from prompts import build_messages  # noqa: E402

# --- generation defaults (override by editing models.py / env as needed) ---
TEMPERATURE = 0.1
TOP_P = 0.9
RETRY_TEMPERATURE = 0.2
RETRY_TOP_P = 0.8
KEEP_START: int | None = 4500            # truncate long text before sending (None = no limit)
KEEP_END: int | None = 4500
PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "50"))

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model_outputs"


def _load_llama(config: LlamaCppModelConfig):
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed. Install local dependencies with "
            "`pip install -r requirements.txt` or `pip install -e .[local]`."
        ) from exc

    kwargs: dict[str, Any] = {
        "model_path": str(resolve_model_path(config)),
        "n_ctx": config.n_ctx,
        "n_gpu_layers": config.n_gpu_layers,
        "verbose": config.verbose,
    }
    if config.n_threads is not None:
        kwargs["n_threads"] = config.n_threads
    if config.chat_format:
        kwargs["chat_format"] = config.chat_format
    return Llama(**kwargs)


def check_model_path(config: LlamaCppModelConfig) -> None:
    """Fail fast with a clear message if the GGUF path is missing."""
    path = resolve_model_path(config)
    if not path.exists():
        raise RuntimeError(f"GGUF model file does not exist for {config.name}: {path}")
    if not path.is_file():
        raise RuntimeError(f"GGUF model path is not a file for {config.name}: {path}")


def _chat_completion(llm, config: LlamaCppModelConfig, text: str, row_id: str, *,
                     temperature: float, top_p: float) -> str:
    response = llm.create_chat_completion(
        messages=build_messages(text, row_id, model=config.name),
        temperature=temperature,
        top_p=top_p,
        stream=False,
        response_format={"type": "json_object"},
    )
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"chat response has no choices: {response}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError(f"chat response has no message content: {response}")
    return content.strip()


def _call_model(llm, config: LlamaCppModelConfig, text: str, row_id: str, *,
                temperature: float, top_p: float) -> dict:
    try:
        raw = _chat_completion(llm, config, text, row_id, temperature=temperature, top_p=top_p)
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
        *, sheet: str | int = 0, retry: bool = True, model_path: str | None = None) -> Path:
    config = resolve_local_model(model_name, model_path=model_path)
    check_model_path(config)
    llm = _load_llama(config)
    df = load_table(input_path, sheet=sheet)
    text_col = resolve_column(df, TASK.columns.text, TASK.columns.aliases.get("text", ()))
    id_col = resolve_column(df, TASK.columns.id, TASK.columns.aliases.get("id", ()))
    validate_required_rows(df, id_col=id_col, text_col=text_col)
    preserve_cols = {
        col: try_resolve_column(df, col, TASK.columns.aliases.get(col, ()))
        for col in TASK.columns.preserve
    }

    total = len(df)
    if total == 0:
        print("No rows found in the input table.")
        return save_results([], output_dir, config.result_basename)

    print(f"Processing {total} rows with {config.name} from {resolve_model_path(config)}...")
    results: list[dict] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        row_id = cell_to_str(row[id_col])
        text = truncate(preprocess_text(cell_to_str(row[text_col])), KEEP_START, KEEP_END)
        preserved = {
            col: ("" if src is None else cell_to_str(row[src]))
            for col, src in preserve_cols.items()
        }

        record, flags = validate_record(TASK, _call_model(
            llm, config, text, row_id, temperature=TEMPERATURE, top_p=TOP_P))
        record = _enrich(record, row_id=row_id, preserved=preserved, text_used=text)

        if retry and needs_retry(record, flags):
            retried, retry_flags = validate_record(TASK, _call_model(
                llm, config, text, row_id, temperature=RETRY_TEMPERATURE, top_p=RETRY_TOP_P))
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
    ap = argparse.ArgumentParser(description="Run a local GGUF model over the input table.")
    ap.add_argument("--input", required=True, help="Path to the input .csv/.xlsx file")
    ap.add_argument("--model", required=True, help="Configured model name from models.py")
    ap.add_argument("--model-path", default=None, help="Override this model's GGUF path")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for JSON")
    ap.add_argument("--sheet", default=0, help="Worksheet index or name (Excel only)")
    ap.add_argument("--no-retry", action="store_true", help="Disable the single low-confidence retry")
    args = ap.parse_args()

    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    run(args.model, args.input, args.output, sheet=sheet, retry=not args.no_retry,
        model_path=args.model_path)


if __name__ == "__main__":
    main()
