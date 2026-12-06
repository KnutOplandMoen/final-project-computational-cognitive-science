"""
Pipeline: the three figures of the paper, from the memo model (N = 6 draws, 23 stories).

    one_record        P(draw) against b on GGGGRR with the note reset(4), at omega = 1/5 and 1 (Figure 1)
    flipped           share of choices the advisor flips, against omega (Figure 2)
    gap               mean share of the gap to the advisor's target closed, against omega (Figure 4)

omega is the prior odds of each story against the default, the same for every story.
Records are all 64, weighted by their chance under the ordinary urn. Listeners: the
sharp selector (S&S at omega = 1), the sampler (selector, alpha = 1) and the Bayesian
averager (averager, alpha = 1).

Outputs: workflow/figures/{one_record,flipped,gap}.{png,pdf} and workflow/results/{flipped,gap}.csv

Run from the repo root:  python -m workflow.pipeline
"""
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy
import pandas as pd
import jax.numpy as np

from model.advisor import advise
from model.config import B_HIGH, B_LOW, TIE
from model.decision import B_POP, p_take
from model.fit import FIT, WEIGHT
from model.forecast import Q
from model.stories import Story, record, story

HERE = Path(__file__).parent
RULES = ["sharp", "sampler", "averager"]
LABELS = {"sharp": "sharp selector", "sampler": "sampler", "averager": "averager"}

INK, MUTED, GREY, SHADE = "#191919", "#666666", "#b3b3b3", "#efefeb"
STYLE = {
    "sharp": dict(color="#000000", ls="-", lw=1.8),
    "sampler": dict(color="#2a7ad5", ls=(0, (5, 3)), lw=1.8),
    "averager": dict(color="#e8562a", ls="-", lw=1.5),
}
OMEGA_RANGE = (0.01, 10)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
})

Q_D = numpy.asarray(Q[0])                                       # default's forecast of red, per record
W = numpy.asarray(WEIGHT)                                       # chance of each record under the ordinary urn
R = numpy.asarray(FIT[1:] / FIT[0])                             # fit ratio r of every story on every record


def prior(omega):
    """Prior odds omega on every story against the default (1 for the default itself)."""
    return np.full(len(Story), float(omega)).at[0].set(1.0)


def thresholds():
    """Every omega = 1/r in range: where the sharp selector's adoption changes."""
    lo, hi = OMEGA_RANGE
    return numpy.unique(numpy.round(1 / R[(R > 1 / hi) & (R < 1 / lo)], 12))


def omega_grid(n=600):
    """Dense log grid over OMEGA_RANGE, with the sharp rule's thresholds and omega = 1, 1/5 added."""
    grid = numpy.geomspace(*OMEGA_RANGE, n)
    return numpy.unique(numpy.concatenate([grid, thresholds(), [1.0, 0.2]]))


def as_fraction(x):
    f = Fraction(float(x)).limit_denominator(1000)
    return str(f)


# ---------------------------------------------------------------- Figure 1: one record, three listeners

def plot_one_record(rec="GGGGRR", note="reset(4)", omegas=(1 / 5, 1)):
    """P(draw) against b with no note and for each listener after the note."""
    h, m = record(rec), story(note)
    b = numpy.linspace(0, 1, 2001)
    fig, axes = plt.subplots(1, len(omegas), figsize=(5.6, 2.6), sharey=True)
    for ax, omega in zip(axes, omegas):
        ax.axvspan(B_LOW, B_HIGH, color=SHADE, lw=0, zorder=0)
        none = numpy.asarray(p_take(prior(omega), b, "sharp")[:, 0, h])
        ax.plot(b, none, color=GREY, lw=3.2, label="no note", zorder=1)
        for rule in RULES:
            p = numpy.asarray(p_take(prior(omega), b, rule)[:, m, h])
            st = dict(STYLE[rule], ls=":" if rule == "averager" else STYLE[rule]["ls"])
            ax.plot(b, p, **st, label=LABELS[rule].split()[0], zorder=2)
        ax.text(0.04, 0.93, rf"$\omega = {as_fraction(omega)}$", transform=ax.transAxes, va="top")
        ax.set(xlim=(0, 1), ylim=(-0.04, 1.04), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel=r"risk threshold $b$")
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticklabels(["0", "0.5", "1"])
    axes[0].set_ylabel("chance of drawing")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06),
               handlelength=2.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, "one_record")


# ---------------------------------------------------------------- Figure 2: choices flipped against the prior

def mean_over_people(p):
    """Mean over the b population, then over records by their chance."""
    return float((numpy.asarray(p).mean(axis=0) * W).sum())


def flipped(omegas):
    """Share of people flipped (%): share drawing under a pro-draw advisor (t = 1) minus under a pro-pass one (t = 0)."""
    rows = []
    for omega in omegas:
        row = dict(omega=omega)
        for rule in RULES:
            up = advise(prior(omega), 1.0, B_POP, rule)[1]
            down = advise(prior(omega), 0.0, B_POP, rule)[1]
            row[rule] = 100 * (mean_over_people(up) - mean_over_people(down))
        rows.append(row)
    return pd.DataFrame(rows)


def most_flippable():
    """Share (%) of (b, record) cases in which some story, if adopted, would flip the choice."""
    b = numpy.asarray(B_POP)[:, None, None]
    q = numpy.asarray(Q)[None]                                  # (1, stories, records)
    takes = q <= b + TIE
    flip = (takes[:, 1:] != takes[:, :1]).any(axis=1)           # (b, records)
    return 100 * mean_over_people(flip)


def crossing(df):
    """First sharp-rule threshold from which the sharp selector is flipped at least as often as both others."""
    at = df[df.omega.isin(thresholds())].sort_values("omega")
    above = (at.sharp >= at[["sampler", "averager"]].max(axis=1)).to_numpy()
    first = len(above) - numpy.argmin(above[::-1]) if not above.all() else 0
    return at.iloc[first]


def plot_flipped(df):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    top = most_flippable()
    ax.axhline(top, color=GREY, lw=0.9, ls=":", zorder=0)
    ax.text(OMEGA_RANGE[0] * 1.08, top + 0.6, f"at most: {top:.1f}", fontsize=8.5, color=MUTED, va="bottom")
    ax.axvline(1, color=MUTED, lw=0.8, ls=":", zorder=0)
    for rule in RULES:
        ax.plot(df.omega, df[rule], **STYLE[rule], label=LABELS[rule],
                drawstyle="steps-post" if rule == "sharp" else "default")
    ss = df[df.omega == 1.0].iloc[0]
    ax.plot(1, ss.sharp, "o", color="#000000", ms=5, zorder=4)
    ax.annotate(f"S&S's rule\n($\\omega$ = 1): {ss.sharp:.1f}", xy=(1, ss.sharp), xytext=(1.25, 31),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    x = crossing(df)
    ax.plot(x.omega, x.sampler, "o", mfc="white", mec="#000000", ms=5, zorder=4)
    ax.text(x.omega / 1.25, x.sampler + 5, f"cross at\n$\\omega$ = {as_fraction(x.omega)}", ha="right",
            fontsize=8.5)
    omega_axis(ax)
    ax.set(ylim=(0, 62), yticks=[0, 20, 40, 60], ylabel="choices the advisor flips (%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=2.6)
    fig.tight_layout()
    return save(fig, "flipped")


# ---------------------------------------------------------------- Figure 4: gap to the target closed

GRID = numpy.round(numpy.arange(0.3, 0.71, 0.1), 2)            # b and t on 0.3, 0.4, ..., 0.7


def gap_pairs():
    """The (b, t) pairs, t != b, where some records lead the person away from the target's choice."""
    pairs = [(b, t) for b in GRID for t in GRID if t != b]
    need = lambda b, t: (Q_D <= t + TIE) != (Q_D <= b + TIE)
    pairs = [(b, t) for b, t in pairs if (need(b, t) * W).sum() > 0]
    assert len(pairs) == 18, len(pairs)
    return numpy.array(pairs)


def gap(omegas):
    """Per omega and listener: mean over the 18 pairs of the share of needed cases in which the person
    makes the target's choice after the note (records weighted by their chance), in %."""
    pairs = gap_pairs()
    b, t = pairs[:, 0], pairs[:, 1]
    aim_take = Q_D[None] <= t[:, None] + TIE                    # (pairs, records)
    need = aim_take != (Q_D[None] <= b[:, None] + TIE)
    rows = []
    for omega in omegas:
        row = dict(omega=omega)
        for rule in RULES:
            p = numpy.asarray(advise(prior(omega), t, b, rule)[1])      # (pairs, records) P(draw)
            hit = numpy.where(aim_take, p, 1 - p)
            closed = (hit * need * W).sum(axis=1) / (need * W).sum(axis=1)
            row[rule] = 100 * closed.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_gap(df):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvline(1, color=MUTED, lw=0.8, ls=":", zorder=0)
    for rule in RULES:
        ax.plot(df.omega, df[rule], **STYLE[rule], label=LABELS[rule],
                drawstyle="default" if rule == "sampler" else "steps-post")
    ss = df[df.omega == 1.0].iloc[0]
    ax.plot(1, ss.sharp, "o", color="#000000", ms=5, zorder=4)
    ax.annotate(f"S&S's rule: {ss.sharp:.0f}", xy=(1, ss.sharp), xytext=(1.3, 63),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    omega_axis(ax)
    ax.set(ylim=(0, 102), yticks=[0, 25, 50, 75, 100], ylabel="gap to the target closed (%)")
    ax.legend(frameon=False, loc="upper left", handlelength=2.6)
    fig.tight_layout()
    return save(fig, "gap")


# ---------------------------------------------------------------- shared

def omega_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(*OMEGA_RANGE)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel(r"prior odds of the story, $\omega$")


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    paths = [HERE / "figures" / f"{name}.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths[0]


def run_pipeline():
    omegas = omega_grid()
    fl, gp = flipped(omegas), gap(omegas)
    (HERE / "results").mkdir(exist_ok=True)
    fl.to_csv(HERE / "results" / "flipped.csv", index=False)
    gp.to_csv(HERE / "results" / "gap.csv", index=False)
    for name, df in [("flipped", fl), ("gap closed", gp)]:
        print(name, df[df.omega.isin([1.0, 0.2])].round(2).to_string(index=False), sep="\n")
    print(f"most flippable: {most_flippable():.2f}%  cross at omega = {as_fraction(crossing(fl).omega)}")
    return [plot_one_record(), plot_flipped(fl), plot_gap(gp)]


if __name__ == "__main__":
    print(*run_pipeline(), sep="\n")
