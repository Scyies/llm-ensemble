"""Read the input table (CSV or Excel) in a header-tolerant way."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Iterable

import pandas as pd


def _norm(label: str) -> str:
    """Normalize a column label: strip accents, lowercase, collapse spaces."""
    text = unicodedata.normalize("NFKD", str(label)).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.strip().lower().split())


def load_table(path: str | Path, *, sheet: str | int = 0) -> pd.DataFrame:
    """Load a .csv, .xlsx, .xls or .xlsm file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(path, sheet_name=sheet, engine="openpyxl", dtype=str, keep_default_na=False)
    if suffix == ".xls":
        try:
            return pd.read_excel(path, sheet_name=sheet, engine="xlrd", dtype=str, keep_default_na=False)
        except ImportError as exc:
            raise ImportError("Reading legacy .xls files requires xlrd>=2.0.") from exc
    raise ValueError(
        f"Unsupported input file type {suffix or '<none>'!r}. "
        "Use .csv, .xlsx, .xlsm, or .xls."
    )


def resolve_column(df: pd.DataFrame, name: str, aliases: Iterable[str] = ()) -> str:
    """Resolve a logical column name to a real header, accent/case-insensitively.

    ``aliases`` are tried in order if the primary ``name`` is not found.
    """
    norm_map = {_norm(col): col for col in df.columns}
    for candidate in (name, *aliases):
        found = norm_map.get(_norm(candidate))
        if found is not None:
            return found
    available = ", ".join(map(str, df.columns))
    raise ValueError(f"Column {name!r} not found. Available columns: {available}")


def try_resolve_column(df: pd.DataFrame, name: str, aliases: Iterable[str] = ()) -> str | None:
    try:
        return resolve_column(df, name, aliases)
    except ValueError:
        return None


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def cell_to_str(value: object) -> str:
    """Convert a scalar table cell to clean text, treating pandas missing values as blank."""
    if _is_missing(value):
        return ""
    return str(value).strip()


def _format_rows(rows: list[int]) -> str:
    return ", ".join(str(row) for row in rows[:10]) + ("..." if len(rows) > 10 else "")


def validate_required_rows(df: pd.DataFrame, *, id_col: str, text_col: str) -> None:
    """Fail fast when required input rows cannot be safely tracked or classified."""
    missing_ids: list[int] = []
    empty_text: list[int] = []
    seen: dict[str, int] = {}
    duplicates: list[tuple[str, int, int]] = []

    for row_number, (_, row) in enumerate(df.iterrows(), start=2):
        rid = cell_to_str(row[id_col])
        if not rid:
            missing_ids.append(row_number)
        elif rid in seen:
            duplicates.append((rid, seen[rid], row_number))
        else:
            seen[rid] = row_number

        if not cell_to_str(row[text_col]):
            empty_text.append(row_number)

    errors: list[str] = []
    if missing_ids:
        errors.append(f"missing id at rows {_format_rows(missing_ids)}")
    if duplicates:
        errors.extend(
            f"duplicate id {rid!r} at rows {first} and {again}"
            for rid, first, again in duplicates[:10]
        )
        if len(duplicates) > 10:
            errors.append("additional duplicate ids omitted")
    if empty_text:
        errors.append(f"empty text at rows {_format_rows(empty_text)}")

    if errors:
        raise ValueError("Input table has invalid required fields: " + "; ".join(errors))


def truncate(text: str, keep_start: int | None, keep_end: int | None, ellipsis: str = " ... ") -> str:
    """Keep the first ``keep_start`` and last ``keep_end`` characters of long text."""
    if keep_start is None and keep_end is None:
        return text
    length = len(text)
    if keep_start is not None and keep_end is None:
        return text[:keep_start]
    if keep_start is None and keep_end is not None:
        return text[-keep_end:] if keep_end <= length else text
    assert keep_start is not None and keep_end is not None
    if length <= keep_start + keep_end:
        return text
    left = text[:keep_start] if keep_start > 0 else ""
    right = text[-keep_end:] if keep_end > 0 else ""
    return f"{left}{ellipsis}{right}"
