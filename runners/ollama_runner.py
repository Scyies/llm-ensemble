"""Run a local model (via Ollama) over every row of the input table.

Outputs one JSON file per model with the task fields plus the id, preserved
columns, and the text actually sent to the model. Designed to be called both
directly (CLI) and from the Prefect pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ollama  # noqa: E402
from ollama import ChatResponse  # noqa: E402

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
from prompts import build_messages  # noqa: E402

# --- generation defaults (override via env or CLI as needed) ---
NUM_CTX = 2048
TEMPERATURE = 0.1
TOP_P = 0.9
RETRY_TEMPERATURE = 0.2
RETRY_TOP_P = 0.8
KEEP_ALIVE = "10m"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
KEEP_START: int | None = 1500            # truncate long text before sending (None = no limit)
KEEP_END: int | None = 1500
PROGRESS_EVERY = int(os.getenv("PROGRESS_EVERY", "50"))

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "model_outputs"


def _connect_host(raw: str | None) -> str:
    """Normalize OLLAMA_HOST into a usable *connect* URL.

    OLLAMA_HOST is frequently set to ``0.0.0.0`` so the Ollama *server* listens on
    every interface — but ``0.0.0.0`` is a bind address, not something a client can
    connect to. Map it (and a missing scheme/port, or ``localhost`` which may
    resolve to IPv6 ``::1``) back to IPv4 loopback so the client works regardless
    of how the server was started.
    """
    host = (raw or "").strip() or "127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    parts = urlsplit(host)
    hostname = parts.hostname
    if hostname in (None, "0.0.0.0", "localhost"):
        hostname = "127.0.0.1"
    return f"{parts.scheme or 'http'}://{hostname}:{parts.port or 11434}"


CONNECT_HOST = _connect_host(OLLAMA_HOST)
# trust_env=False: ignore HTTP(S)_PROXY env vars so a corporate proxy can't hijack
# the loopback connection to a local Ollama server.
_client = ollama.Client(host=CONNECT_HOST, trust_env=False)


def check_ollama() -> None:
    """Fail fast with a clear message if the Ollama server is unreachable."""
    try:
        _client.list()
    except Exception as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {CONNECT_HOST}. Make sure the server is "
            f"running (`ollama serve` or the tray app). "
            f"[{exc.__class__.__name__}: {exc}]"
        ) from exc


def _is_model_on_gpu(model_name: str) -> bool:
    """Warm-load the model, then check /api/ps for non-zero VRAM usage."""
    try:
        _client.generate(model=model_name, prompt=" ", stream=False, keep_alive=KEEP_ALIVE,
                          options={"num_predict": 0})
    except Exception:
        pass
    try:
        req = Request(f"{CONNECT_HOST}/api/ps", headers={"Accept": "application/json"})
        with urlopen(req, timeout=5) as resp:
            ps = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False
    for runner in ps.get("models", []) or ps.get("processes", []):
        if int(runner.get("size_vram") or 0) > 0:
            return True
        backend = str(runner.get("backend") or runner.get("gpu") or "").lower()
        if any(x in backend for x in ("cuda", "rocm", "vulkan", "metal")):
            return True
    return False


def _call_model(model_name: str, text: str, row_id: str, *,
                temperature: float, top_p: float) -> dict:
    try:
        resp: ChatResponse = _client.chat(
            model=model_name,
            messages=build_messages(text, row_id, model=model_name),
            stream=False,
            format="json",
            options={"temperature": temperature, "top_p": top_p, "num_ctx": NUM_CTX},
            keep_alive=KEEP_ALIVE,
        )
        raw = (resp.message.content or "").strip()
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
        *, sheet: str | int = 0, retry: bool = True) -> Path:
    check_ollama()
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
        return save_results([], output_dir, model_name.split(":")[0])

    print(f"Processing {total} rows with {model_name}...")
    results: list[dict] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        row_id = str(row[id_col]).strip()
        text = truncate(preprocess_text(row[text_col]), KEEP_START, KEEP_END)
        preserved = {
            col: ("" if src is None else str(row[src]).strip())
            for col, src in preserve_cols.items()
        }

        record, flags = validate_record(TASK, _call_model(
            model_name, text, row_id, temperature=TEMPERATURE, top_p=TOP_P))
        record = _enrich(record, row_id=row_id, preserved=preserved, text_used=text)

        if retry and needs_retry(record, flags):
            retried, retry_flags = validate_record(TASK, _call_model(
                model_name, text, row_id, temperature=RETRY_TEMPERATURE, top_p=RETRY_TOP_P))
            if not needs_retry(retried, retry_flags):
                record = _enrich(retried, row_id=row_id, preserved=preserved, text_used=text)

        results.append(record)
        if idx == 1 or idx == total or (PROGRESS_EVERY and idx % PROGRESS_EVERY == 0):
            print(f"PROGRESS: {idx}/{total} ({idx / total * 100:.1f}%)")

    out_file = save_results(results, output_dir, model_name.split(":")[0])
    errors = sum(1 for r in results if "error" in r)
    print(f"Done. Saved to: {out_file}")
    print(f"Rows: {len(results)} | Errors: {errors}")
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a local Ollama model over the input table.")
    ap.add_argument("--input", required=True, help="Path to the input .csv/.xlsx file")
    ap.add_argument("--model", required=True, help="Ollama model tag, e.g. qwen2.5:7b-instruct-q4_K_M")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for JSON")
    ap.add_argument("--sheet", default=0, help="Worksheet index or name (Excel only)")
    ap.add_argument("--require-gpu", action="store_true", help="Abort if the model is not on the GPU")
    ap.add_argument("--no-retry", action="store_true", help="Disable the single low-confidence retry")
    args = ap.parse_args()

    if args.require_gpu and not _is_model_on_gpu(args.model):
        print(f"Aborting: model {args.model} is not running on the GPU "
              f"(OLLAMA_HOST={OLLAMA_HOST}).", file=sys.stderr)
        sys.exit(1)

    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    run(args.model, args.input, args.output, sheet=sheet, retry=not args.no_retry)


if __name__ == "__main__":
    main()
