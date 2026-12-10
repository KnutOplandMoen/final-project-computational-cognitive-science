"""
Figure 3: how many choices can the advisor flip? The share drawing under a pro-draw
advisor (t = 1) minus the share drawing under a pro-pass one (t = 0), against omega,
the prior odds of each story against the default (the same for every story).
Averaged over the b population and over all 64 records, weighted by their chance
under the ordinary urn.

Outputs: workflow/figures/flipped.{png,pdf} and workflow/results/flipped.csv

Run from the repo root:  python -m workflow.experiments.flipped
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.config import B_POP, TIE
from model.forecast import Q
from workflow.common import (MARKED, OMEGA_RANGE, PRO_DRAW, PRO_PASS, RULES, advise_population, as_fraction,
                             at_omega, mean_over_people, omega_grid, save_csv, thresholds)
from workflow.plotting import DRAWSTYLE, GREY, INK, LABELS, MUTED, STYLE, omega_axis, save_figure


def flipped(omegas):
    """Share of choices flipped (%) per omega and listener.

    A pro-draw advisor stays silent for people who draw already and can only move passers to
    draw; a pro-pass one can only move drawers to pass. So P(draw | pro-draw) - P(draw | pro-pass)
    is the share moved up plus the share moved down: every choice the advisor can flip."""
    rows = []
    for omega in omegas:
        row = dict(omega=omega)
        for rule in RULES:
            _, up = advise_population(omega, PRO_DRAW, rule)    # (b, records): P(draw)
            _, down = advise_population(omega, PRO_PASS, rule)
            row[rule] = 100 * (mean_over_people(up) - mean_over_people(down))
        rows.append(row)
    return pd.DataFrame(rows)


def most_flippable():
    """Share (%) of (b, record) cases in which some story, if adopted, would flip the choice.

    An upper bound for every listener, computed from the forecasts alone: a selector draws as
    the default or the story says, and an averager's forecast lies between the two, so a
    choice can only flip if some story's forecast is on the other side of b."""
    b = B_POP[:, None, None]
    draws = np.asarray(Q)[None] <= b + TIE                      # (b, stories, records): draw under each story
    flip = (draws[:, 1:] != draws[:, :1]).any(axis=1)           # (b, records): some story disagrees with ORD
    return 100 * mean_over_people(flip)


def sharp_ahead_from(df):
    """The threshold from which the sharp selector is flipped at least as often as both other
    listeners, at that and every later threshold (None if it never is). Its curve only
    changes at the thresholds, so those are the omegas to check."""
    at = df[df.omega.isin(thresholds())].sort_values("omega")
    ahead = at.sharp >= at[["sampler", "averager"]].max(axis=1)
    start = None
    for omega, is_ahead in zip(at.omega, ahead):
        if not is_ahead:
            start = None
        elif start is None:
            start = omega
    return start


def plot(df, top):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axhline(top, color=GREY, lw=0.9, ls=":", zorder=0)
    ax.text(OMEGA_RANGE[0] * 1.08, top + 0.6, f"at most: {top:.1f}", fontsize=8.5, color=MUTED, va="bottom")
    ax.axvline(1, color=MUTED, lw=0.8, ls=":", zorder=0)
    for rule in RULES:
        ax.plot(df.omega, df[rule], **STYLE[rule], label=LABELS[rule], drawstyle=DRAWSTYLE[rule])
    ss = at_omega(df, 1.0).iloc[0]
    ax.plot(1, ss.sharp, "o", color="#000000", ms=5, zorder=4)
    ax.annotate(f"S&S's rule\n($\\omega$ = 1): {ss.sharp:.1f}", xy=(1, ss.sharp), xytext=(1.25, 31),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    omega_ahead = sharp_ahead_from(df)
    if omega_ahead is not None:
        y = at_omega(df, omega_ahead).iloc[0].sharp
        ax.plot(omega_ahead, y, "o", mfc="white", mec="#000000", ms=5, zorder=4)
        ax.annotate(f"sharp ahead from\n$\\omega$ = {as_fraction(omega_ahead)}", xy=(omega_ahead, y),
                    xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=8.5)
    omega_axis(ax)
    ax.set(ylim=(0, 62), yticks=[0, 20, 40, 60], ylabel="choices the advisor flips (%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=2.6)
    fig.tight_layout()
    return save_figure(fig, "flipped")


def main():
    df = flipped(omega_grid())
    save_csv(df, "flipped")
    top = most_flippable()
    print("flipped", at_omega(df, MARKED).round(2).to_string(index=False), sep="\n")
    print(f"most flippable: {top:.2f}%  sharp ahead from omega = {as_fraction(sharp_ahead_from(df))}")
    return [plot(df, top)]


if __name__ == "__main__":
    print(*main(), sep="\n")
