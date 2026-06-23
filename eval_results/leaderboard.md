# Evaluation leaderboard

Illustrative checked-in example. Regenerate on your machine with `python evaluate.py`
to populate hardware/model-specific results.

| timestamp | kind | label | model | prompt_hash | n | exact_match | acc_topic | errors | coverage | agreed_accuracy | review_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-06-23T10:30:29 | single | sample | qwen2.5 | bd13c0e81d | 200 | 0.860 | 0.860 | 3 |  |  |  |
| 2026-06-23T10:30:29 | single | sample | llama3.1 | bd13c0e81d | 200 | 0.820 | 0.820 | 5 |  |  |  |
| 2026-06-23T10:30:29 | ensemble | sample | qwen2.5,llama3.1,gemma2 |  | 200 |  |  |  | 0.780 | 0.960 | 0.220 |
