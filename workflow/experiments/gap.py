"""
Figure 4: how close does the advisor get to its target? For a person with threshold b
and an advisor with target t (both uniform on [B_LOW, B_HIGH]), the case is off target
when b and t make different choices on the default's forecast. The share of off-target
cases the note moves to the target's choice, pooled over b, t and records, against omega.

Outputs: workflow/figures/gap.{png,pdf} and workflow/results/gap.csv

Run from the repo root:  python -m workflow.experiments.gap
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.config import B_HIGH, B_LOW, B_POP, TIE
from model.forecast import Q
from workflow.common import (MARKED, PRO_DRAW, PRO_PASS, RECORD_WEIGHT, RULES, advise_population, at_omega,
                             omega_grid, save_csv)
from workflow.plotting import DRAWSTYLE, INK, LABELS, MUTED, STYLE, omega_axis, save_figure

Q_D = np.asarray(Q[0])                                          # default's forecast of red, per record


def gap_weights():
    """Off-target weight per (b, record), b and t independent and uniform on [B_LOW, B_HIGH].

    The advisor uses t only through its aim [q_d <= t], so given the aim it acts exactly like the
    pro-draw (t = 1) or the pro-pass (t = 0) advisor, and t integrates out: a person who passes
    (q_d > b) has a target that aims at drawing with chance P(t >= q_d) = (B_HIGH - q_d)+ / width,
    and one who draws has one that aims at passing with chance (q_d - B_LOW)+ / width. The
    1 / width is the same for every case, so it cancels in gap() and is left out."""
    width = B_HIGH - B_LOW
    draws = Q_D[None] <= B_POP[:, None] + TIE                   # (b, records): the person's own choice
    to_draw = ~draws * np.clip(B_HIGH - Q_D, 0, width) * RECORD_WEIGHT
    to_pass = draws * np.clip(Q_D - B_LOW, 0, width) * RECORD_WEIGHT
    return to_draw, to_pass


def gap(omegas):
    """Per omega and listener, in %: the weight of off-target cases the note moves to the target's
    choice over the weight of all off-target cases (a pooled share, over b, t and records)."""
    to_draw, to_pass = gap_weights()
    rows = []
    for omega in omegas:
        row = dict(omega=omega)
        for rule in RULES:
            _, up = advise_population(omega, PRO_DRAW, rule)    # (b, records): P(draw), aim draw
            _, down = advise_population(omega, PRO_PASS, rule)  # aim pass
            moved = (to_draw * up).sum() + (to_pass * (1 - down)).sum()
            row[rule] = 100 * moved / (to_draw.sum() + to_pass.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvline(1, color=MUTED, lw=0.8, ls=":", zorder=0)
    for rule in RULES:
        ax.plot(df.omega, df[rule], **STYLE[rule], label=LABELS[rule], drawstyle=DRAWSTYLE[rule])
    ss = at_omega(df, 1.0).iloc[0]
    ax.plot(1, ss.sharp, "o", color="#000000", ms=5, zorder=4)
    ax.annotate(f"S&S's rule: {ss.sharp:.0f}", xy=(1, ss.sharp), xytext=(1.3, 63),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    omega_axis(ax)
    ax.set(ylim=(0, 102), yticks=[0, 25, 50, 75, 100], ylabel="gap to the target closed (%)")
    ax.legend(frameon=False, loc="upper left", handlelength=2.6)
    fig.tight_layout()
    return save_figure(fig, "gap")


def main():
    df = gap(omega_grid())
    save_csv(df, "gap")
    print("gap closed", at_omega(df, MARKED).round(2).to_string(index=False), sep="\n")
    return [plot(df)]


if __name__ == "__main__":
    print(*main(), sep="\n")
