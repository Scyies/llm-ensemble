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
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=sheet, engine="openpyxl")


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
