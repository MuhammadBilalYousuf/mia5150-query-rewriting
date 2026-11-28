# Group 15 final code and results handoff

This package contains the reproducible experiment code, saved development run, retrieval and human-evaluation analysis, and the two completed rating files.

## Important scope

The reported experiment uses 50 MultiDoc2Dial **training-split** questions (seed 5150), with six conditions per question. It is a development result and must be labelled as such; it is not a held-out generalisation result.

## Main files

- `code/experiment.py`: experiment and export/evaluation commands.
- `code/config.json`: model, data and run configuration.
- `results/dev10_run/`: saved predictions and retrieval summary.
- `results/human_analysis.json`: aggregate metrics, agreement and paired comparisons.
- `ratings/review_items.json`: blinded human-rating items.
- `ratings/divyashilpa_ratings.csv` and `ratings/vinothini_ratings.csv`: completed ratings.
- `ratings/PRIVATE_condition_key.json`: condition mapping; keep private when sharing blinded rating files.
