"""Load a golden set: input rows plus the expected value for each vote field.

A golden set is just your input table with one extra column per voted field
holding the correct label. The runners ignore those label columns (they only
read the text/id/preserved columns), so the same file is both the model input
and the answer key.
"""

from __future__ import annotations

from pathlib import Path

from config import TaskConfig
from ensemble.tabular_io import load_table, resolve_column, try_resolve_column


def load_golden(path: str | Path, task: TaskConfig) -> dict[str, dict[str, str]]:
    """Return ``{row_id: {field_name: expected_value}}`` for each vote field."""
    df = load_table(path)
    id_col = resolve_column(df, task.columns.id, task.columns.aliases.get("id", ()))
    field_cols = {f.name: try_resolve_column(df, f.name) for f in task.vote_fields}

    missing = [name for name, col in field_cols.items() if col is None]
    if missing:
        raise ValueError(f"Golden set {path} is missing expected columns: {missing}")

    golden: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        rid = str(row[id_col]).strip()
        if not rid:
            continue
        golden[rid] = {name: str(row[col]).strip() for name, col in field_cols.items()}
    return golden
