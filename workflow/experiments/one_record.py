"""
Figure 2: one record, three listeners. P(draw) against b on GGGGRR with the note
reset(4), at omega = 1/5 and 1, next to the choice with no note. This is what I used as the paper's
running example (Figure 1): r = 7, q_d = 3/8, q_m = 3/4. At omega = 1/5 the three
listeners are moved over different ranges of b; at omega = 1 the averager's mixed
forecast (45/64) lies just above the population's b's, so there it acts like the sharp rule.

Outputs: workflow/figures/one_record.{png,pdf}

Run from the repo root:  python -m workflow.experiments.one_record
"""
import matplotlib.pyplot as plt
import numpy as np

from model.config import B_HIGH, B_LOW
from model.decision import p_draw
from model.prior import same_odds
from model.stories import record, story
from workflow.common import RULES, as_fraction
from workflow.plotting import GREY, SHADE, SHORT_LABELS, STYLE, save_figure


def plot(rec="GGGGRR", note="reset(4)", omegas=(1 / 5, 1)):
    """P(draw) against b with no note and for each listener after the note."""
    h, m = record(rec), story(note)
    b = np.linspace(0, 1, 2001)                                 # all of b, not just the population (shaded)
    fig, axes = plt.subplots(1, len(omegas), figsize=(5.6, 2.6), sharey=True)
    for ax, omega in zip(axes, omegas):
        ax.axvspan(B_LOW, B_HIGH, color=SHADE, lw=0, zorder=0)
        draws = {rule: np.asarray(p_draw(same_odds(omega), b, rule)) for rule in RULES}   # (b, note, record)
        none = draws["sharp"][:, 0, h]                          # note 0 is silence: the same for every rule
        ax.plot(b, none, color=GREY, lw=3.2, label="no note", zorder=1)
        for rule in RULES:
            style = dict(STYLE[rule])
            if rule == "averager":
                style["ls"] = ":"                               # dotted here, so it shows where it overlaps the sampler
            ax.plot(b, draws[rule][:, m, h], **style, label=SHORT_LABELS[rule], zorder=2)
        ax.text(0.04, 0.93, rf"$\omega = {as_fraction(omega)}$", transform=ax.transAxes, va="top")
        ax.set(xlim=(0, 1), ylim=(-0.04, 1.04), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel=r"risk threshold $b$")
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticklabels(["0", "0.5", "1"])
    axes[0].set_ylabel("chance of drawing")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06),
               handlelength=2.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_figure(fig, "one_record")


def main():
    return [plot()]


if __name__ == "__main__":
    print(*main(), sep="\n")
