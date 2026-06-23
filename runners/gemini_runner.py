"""Run a hosted Google Gemini model over every row of the input table.

Mirrors the local runner's output schema so the voting stage can treat local and
hosted models identically. Reads the API key from ``GEMINI_API_KEY`` /
``GOOGLE_API_KEY`` (or a ``.env`` file at the project root).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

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
from prompts import build_messages  # noqa: E402

KEEP_START: int | None = 4500
KEEP_END: int | None = 4500
PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "50"))
MAX_RETRIES = 3
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model_outputs"


def _read_env_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def resolve_api_key(explicit: str | None) -> str | None:
    if explicit:
        return explicit.strip()
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key.strip()
    data = _read_env_file(PROJECT_ROOT / ".env")
    return data.get("GEMINI_API_KEY") or data.get("GOOGLE_API_KEY")


class GeminiRunner:
    def __init__(self, model: str, api_key: str):
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        # Build a single prompt-shaped string from the shared message builder.
        self._genai = genai
        self._model_name = model
        self._model = genai.GenerativeModel(
            model,
            generation_config={"temperature": 0.1, "response_mime_type": "application/json"},
        )

    def classify(self, text: str, row_id: str) -> dict:
        messages = build_messages(text, row_id, model=self._model_name)
        prompt = f"{messages[0]['content']}\n\n{messages[1]['content']}"
        for attempt in range(MAX_RETRIES):
            try:
                response = self._model.generate_content(prompt)
                data = parse_json_object(response.text)
                if isinstance(data, dict):
                    return data
                return {"error": "invalid JSON from model", "raw": response.text}
            except Exception as exc:
                msg = str(exc).lower()
                if any(k in msg for k in ("429", "rate", "quota", "exhausted")) and attempt < MAX_RETRIES - 1:
                    wait = min(60 * (2 ** attempt), 300)
                    print(f"Rate limited; waiting {wait}s...")
                    time.sleep(wait)
                    continue
                return {"error": f"model call failed: {exc.__class__.__name__}: {exc}"}
        return {"error": "exhausted retries"}


def _enrich(record: dict, *, row_id: str, preserved: dict, text_used: str) -> dict:
    record.pop(TASK.columns.id, None)
    record[TASK.columns.id] = row_id
    for key, value in preserved.items():
        record[key] = value
    record[TASK.columns.text] = text_used
    return record


def run(model: str, input_path: str | Path, output_dir: str | Path,
        *, api_key: str, sheet: str | int = 0, basename: str = "gemini") -> Path:
    runner = GeminiRunner(model, api_key)
    df = load_table(input_path, sheet=sheet)
    text_col = resolve_column(df, TASK.columns.text, TASK.columns.aliases.get("text", ()))
    id_col = resolve_column(df, TASK.columns.id, TASK.columns.aliases.get("id", ()))
    validate_required_rows(df, id_col=id_col, text_col=text_col)
    preserve_cols = {
        col: try_resolve_column(df, col, TASK.columns.aliases.get(col, ()))
        for col in TASK.columns.preserve
    }

    total = len(df)
    print(f"Processing {total} rows with Gemini ({model})...")
    results: list[dict] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        row_id = cell_to_str(row[id_col])
        text = truncate(preprocess_text(cell_to_str(row[text_col])), KEEP_START, KEEP_END)
        preserved = {
            col: ("" if src is None else cell_to_str(row[src]))
            for col, src in preserve_cols.items()
        }
        record, flags = validate_record(TASK, runner.classify(text, row_id))
        if needs_retry(record, flags):
            retried, retry_flags = validate_record(TASK, runner.classify(text, row_id))
            if not needs_retry(retried, retry_flags):
                record = retried
        results.append(_enrich(record, row_id=row_id, preserved=preserved, text_used=text))
        if idx == 1 or idx == total or (PROGRESS_EVERY and idx % PROGRESS_EVERY == 0):
            print(f"PROGRESS: {idx}/{total} ({idx / total * 100:.1f}%)")

    out_file = save_results(results, output_dir, basename)
    errors = sum(1 for r in results if "error" in r)
    print(f"Done. Saved to: {out_file}")
    print(f"Rows: {len(results)} | Errors: {errors}")
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a Google Gemini model over the input table.")
    ap.add_argument("--input", required=True, help="Path to the input .csv/.xlsx file")
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for JSON")
    ap.add_argument("--output-basename", default="gemini", help="Base name for the JSON file")
    ap.add_argument("--sheet", default=0, help="Worksheet index or name (Excel only)")
    ap.add_argument("--api-key", default=None, help="Overrides GEMINI_API_KEY / .env")
    args = ap.parse_args()

    api_key = resolve_api_key(args.api_key)
    if not api_key:
        print("No API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) or use --api-key.",
              file=sys.stderr)
        sys.exit(1)

    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    run(args.model, args.input, args.output, api_key=api_key, sheet=sheet,
        basename=args.output_basename)


if __name__ == "__main__":
    main()
