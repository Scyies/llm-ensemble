"""Small builders shared across tests."""


def make_row(row_id: str, label: str, severity: str, note: str = "n") -> dict:
    return {"row_id": row_id, "label": label, "severity": severity,
            "note": note, "source": "unit"}
