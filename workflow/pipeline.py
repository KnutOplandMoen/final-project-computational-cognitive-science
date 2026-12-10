"""
Pipeline: runs every experiment of the paper, from the memo model (N = 6 draws, 23 stories).

    one_record   P(draw) against b on GGGGRR with the note reset(4)            (Figure 2)
    flipped      share of choices the advisor flips, against omega             (Figure 3)
    gap          share of the gap to the advisor's target closed, against omega (Figure 4)
    whitelie     how much of a helpful advisor's help needs a false story       (Figure 5)

Each lives in workflow/experiments/ and can also be run alone, e.g.
python -m workflow.experiments.gap. Shared helpers are in workflow/common.py and the
figure style in workflow/plotting.py.

Outputs: workflow/figures/*.{png,pdf} and workflow/results/*.csv

Run from the repo root:  python -m workflow.pipeline
"""
from workflow.experiments import flipped, gap, one_record, whitelie

EXPERIMENTS = [one_record, flipped, gap, whitelie]


def run_pipeline():
    paths = []
    for experiment in EXPERIMENTS:
        paths += experiment.main()
    return paths


if __name__ == "__main__":
    print(*run_pipeline(), sep="\n")
