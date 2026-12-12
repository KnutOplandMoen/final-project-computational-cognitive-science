"""
White lies: how much of a helpful advisor's help needs a false story?

Now the urn really was changed: one of the 23 stories s is true (each equally likely),
and the record h comes from it with chance FIT[s, h]. The person's right choice is the
one they would make knowing s: draw iff Q[s, h] <= b. An advisor who knows s
(model/helper.py) wants the person to make the right choice. Two such advisors:

    honest    can only tell the truth: sends the true story s
    helpful   the memo helper: any story, or silence

Shares are pooled over b, s and h, over the cases where the person would choose wrong
without a note. "Needs a lie" is (helpful - honest) / helpful: the part of the help only a
false story gives. The chance the urn was changed drops out: under the ordinary urn the
default choice is already right, so every wrong choice comes from a changed urn. The
listener's prior odds omega are still the free parameter swept, not set to match this world.

Outputs: workflow/figures/whitelie_bands.{png,pdf} and workflow/results/whitelie.csv

Run from the repo root:  python -m workflow.experiments.whitelie
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.config import B_POP, TIE
from model.decision import p_draw
from model.fit import FIT
from model.forecast import Q
from model.helper import notes
from model.prior import same_odds
from model.stories import NAMES
from workflow.common import MARKED, RULES, at_omega, omega_grid, save_csv
from workflow.plotting import DRAWSTYLE, GREY, INK, LABELS, MUTED, STYLE, omega_axis, save_figure

TRUE_STORY = np.arange(1, len(NAMES))                           # the 23 stories that can be true (not ORD)
CASE_WEIGHT = np.asarray(FIT)[TRUE_STORY] / len(TRUE_STORY)     # (s, h): chance s is true, then record h
DRAW_IS_RIGHT = np.asarray(Q)[None, TRUE_STORY] <= B_POP[:, None, None] + TIE   # (b, s, h)
N_OMEGA = 150                                                   # coarser than the other figures (600)


def right(p):
    """Chance of the right choice, (b, s, h), given the chance of drawing."""
    return np.where(DRAW_IS_RIGHT, p, 1 - p)


def outcomes(omega, rule):
    """Per (b, true story s, record h): the chance of the right choice with no note, after the
    true story and after the helpful advisor's note."""
    draws = np.asarray(p_draw(same_odds(omega), B_POP, rule))      # (b, note, h): P(draw) after each note
    sent = np.asarray(notes(same_odds(omega), B_POP, rule))[:, TRUE_STORY]   # (b, s, h, note)
    silent = right(draws[:, None, 0])                               # note 0 is silence
    honest = right(draws[:, TRUE_STORY])                            # the note is the true story
    helpful = right(np.einsum("bshm,bmh->bsh", sent, draws))        # P(draw) averaged over the notes sent
    return silent, honest, helpful


def shares(omega, rule):
    """Share (%) of the wrong choices that the honest and the helpful advisor put right."""
    silent, honest, helpful = outcomes(omega, rule)
    wrong = (1 - silent) * CASE_WEIGHT                              # weight of the choices wrong with no note
    return 100 * (wrong * honest).sum() / wrong.sum(), 100 * (wrong * helpful).sum() / wrong.sum()


def whitelie(omegas):
    """Per omega and listener, in %: wrong choices put right by the honest and the helpful
    advisor, and the share of the helpful advisor's help that needs a lie."""
    rows = []
    for omega in omegas:
        row = dict(omega=omega)
        for rule in RULES:
            honest, helpful = shares(omega, rule)
            row[f"{rule}_honest"], row[f"{rule}_helpful"] = honest, helpful
            row[f"{rule}_lie"] = 100 * (helpful - honest) / helpful if helpful > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

BANDS = [(0.8, "corrected by the true story"), (0.22, "corrected only by a white lie")]   # (opacity, label)


def plot_bands(df):
    """One panel per listener: the wrong choices split into put right by the true story,
    put right only by a false story, and not put right at all."""
    fig, axes = plt.subplots(1, len(RULES), figsize=(7.6, 3.0), sharey=True)
    for ax, rule in zip(axes, RULES):
        step = "post" if DRAWSTYLE[rule] == "steps-post" else None
        color = STYLE[rule]["color"]
        edges = [0, df[f"{rule}_honest"], df[f"{rule}_helpful"]]
        for (opacity, _), lo, hi in zip(BANDS, edges, edges[1:]):
            ax.fill_between(df.omega, lo, hi, step=step, color=color, alpha=opacity, lw=0)
        ax.plot(df.omega, edges[-1], color=color, lw=0.8, drawstyle=DRAWSTYLE[rule])
        ax.axvline(1, color=MUTED, lw=0.8, ls=":", zorder=3)
        ax.set_title(LABELS[rule], fontsize=10)
        omega_axis(ax)
        ax.set_xlabel(r"prior odds, $\omega$")
    axes[0].set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="wrong choices corrected (%)")
    patches = [plt.Rectangle((0, 0), 1, 1, color=INK, alpha=opacity, lw=0) for opacity, _ in BANDS]
    patches.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREY, lw=0.6))
    fig.legend(patches, [label for _, label in BANDS] + ["not corrected"], loc="lower center", ncol=3,
               frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_figure(fig, "whitelie_bands")


def main():
    df = whitelie(omega_grid(N_OMEGA))
    save_csv(df, "whitelie")
    print("white lies", at_omega(df, MARKED).round(1).T.to_string(), sep="\n")
    return [plot_bands(df)]


if __name__ == "__main__":
    print(*main(), sep="\n")
