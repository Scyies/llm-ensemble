from ensemble.preprocess import preprocess_text


def test_preprocess_drops_url_only_lines_but_keeps_url_prefixed_content():
    raw = "\n".join(
        [
            "https://example.com",
            "https://example.com report says markets rallied",
            "Read https://example.com/markets for details",
        ]
    )

    assert preprocess_text(raw) == "report says markets rallied\nRead for details"
