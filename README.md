# Final Project - Computational Cognitive Science

How advisor stories shape risky choice: a memo model of a listener who weighs a
story an advisor proposes against their default reading of a Polya urn record.

- `model/` the model: stories and records (`stories.py`), fit (`fit.py`), forecast
  (`forecast.py`), adoption of a story (`listener.py`), the risky choice (`decision.py`),
  the advisor (`advisor.py`) and the advisor who knows the true story (`helper.py`).
  Settings are in `config.py`.
- `workflow/experiments/` one file per experiment, each computing its results and
  making its figures: `one_record.py` (Figure 2), `flipped.py` (Figure 3), `gap.py`
  (Figure 4) and `whitelie.py` (Figure 5). Shared helpers are in `workflow/common.py`
  and the figure style in `workflow/plotting.py`.
- `workflow/pipeline.py` runs every experiment.

Run from the repo root, everything:

    python -m workflow.pipeline

(about 4-5 minutes on a laptop), or one experiment:

    python -m workflow.experiments.gap

Checks of the model's claims (e.g. the running example's numbers, ties at the sharp
rule's thresholds):

    python -m pytest tests

Needs memo-lang, jax, numpy, pandas and matplotlib.

Outputs go to `workflow/figures/` and `workflow/results/`.
