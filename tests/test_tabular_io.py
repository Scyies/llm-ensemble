import math

import pandas as pd
import pytest

from ensemble.tabular_io import cell_to_str, load_table, validate_required_rows


def test_cell_to_str_treats_missing_values_as_blank():
    assert cell_to_str(None) == ""
    assert cell_to_str(math.nan) == ""
    assert cell_to_str(pd.NA) == ""
    assert cell_to_str("  row-1  ") == "row-1"


def test_validate_required_rows_rejects_missing_duplicate_ids_and_empty_text():
    df = pd.DataFrame(
        {
            "id": ["row-1", "", "row-1", "row-4"],
            "text": ["ok", "has no id", "duplicate id", ""],
        }
    )

    with pytest.raises(ValueError) as excinfo:
        validate_required_rows(df, id_col="id", text_col="text")

    message = str(excinfo.value)
    assert "missing id" in message
    assert "duplicate id 'row-1'" in message
    assert "empty text" in message


def test_load_table_rejects_unsupported_extensions(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("id,text\n1,hello\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported input file type"):
        load_table(path)


def test_load_csv_preserves_ids_and_na_like_text(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id,text\n001,NA\n002,N/A\n003,hello\n", encoding="utf-8")

    rows = load_table(path).to_dict(orient="records")

    assert rows == [
        {"id": "001", "text": "NA"},
        {"id": "002", "text": "N/A"},
        {"id": "003", "text": "hello"},
    ]


def test_load_excel_preserves_ids_and_na_like_text(tmp_path):
    path = tmp_path / "input.xlsx"
    pd.DataFrame(
        {"id": ["001", "002", "003"], "text": ["NA", "N/A", "hello"]}
    ).to_excel(path, index=False)

    rows = load_table(path).to_dict(orient="records")

    assert rows == [
        {"id": "001", "text": "NA"},
        {"id": "002", "text": "N/A"},
        {"id": "003", "text": "hello"},
    ]
