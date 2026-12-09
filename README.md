# Final Project - Computational Cognitive Science

How advisor stories shape risky choice: a memo model of a listener who weighs a
story an advisor proposes against their default reading of a Polya urn record.

- `model/` the model: stories and records (`stories.py`), fit (`fit.py`), forecast
  (`forecast.py`), adoption of a story (`listener.py`), the risky choice (`decision.py`)
  and the advisor (`advisor.py`). Settings are in `config.py`.
- `workflow/pipeline.py` makes the paper's Figures 2-4 and their CSVs.

Run from the repo root:

    python -m workflow.pipeline

Outputs go to `workflow/figures/` and `workflow/results/`.
