"""
Pipeline: how far an advisor can move a risky choice, as the number of draws grows.

    run_pipeline()                 # sweep and both figures
    simulate("sampler", 2, 10)     # one setting: share taking the risk, no advice / pro-take / pro-pass

The prior gives each story its kind's plausibility, with phi = (phi_d, 1, 1, 1): the
default is phi_d times as plausible as each story. For each number of draws N, rule
and phi_d, the model is run for the population of
thresholds b: the share taking the risk with no advice, with a pro-take advisor
(t = 1) and with a pro-pass advisor (t = 0). "Moved" is how far the advisor shifts
that share toward its aim. Records: every record while N <= MAX_ALL, weighted by how
often it occurs; above that a sample of N_SAMPLE records from the true urn.

Outputs: workflow/results/sweep.csv and omega.csv, and in workflow/figures/
    rules             the three rules at phi_d = phi_k (omega = 1, S&S's prior), moved toward taking and passing
    effect_of_phi_d   sharp (S&S at phi_d = phi_k) vs averager, one line per phi_d / phi_k
    effect_of_omega   share moved against omega (the same for every story), one line per rule, a panel per N

Run from the repo root:  python -m workflow.pipeline
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator
import pandas as pd

HERE = Path(__file__).parent
MODULES = ["stories", "fit", "forecast", "prior", "listener", "decision", "advisor"]   # dependency order
RULES = ["sharp", "sampler", "averager"]

# colours (validated with the dataviz skill's palette checker); phi_d is ordered, so one hue light -> dark
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RULE_COLOURS = {"sharp": "#257de0", "sampler": "#f47230", "averager": "#00b894"}
PHI_COLOURS = ["#9ec5f4", "#4f97e8", "#1a5fb4", "#0b3d7a"]


def load_model(n_draws, records=None, n_sample=200, n_pop=100):
    """The model modules, freshly built for n_draws draws.

    Model tables are made at import time from model.config, so config is set (never
    reloaded) and every module is reloaded in dependency order. Use only the returned
    modules: anything imported from an earlier load still refers to the old tables.
    """
    import model.config as config
    config.N_DRAWS, config.N_SAMPLE, config.N_POP = n_draws, n_sample, n_pop
    config.RECORDS = None if records is None else list(records)
    mods = {}
    for name in MODULES:
        full = "model." + name
        mods[name] = importlib.reload(sys.modules[full]) if full in sys.modules else importlib.import_module(full)
    assert mods["stories"].URN.shape[1] == n_draws
    return SimpleNamespace(**mods)


def shares(M, rule, phi_d):
    """Share taking the risk (averaged over b and records) with no advice, pro-take and pro-pass."""
    omega = M.prior.by_kind((phi_d, 1, 1, 1))
    b, weight = M.decision.B_POP, M.fit.WEIGHT
    mean = lambda p: float((p.mean(axis=0) * weight).sum())   # over b, then records by how often they occur
    out = {"none": mean(M.decision.p_take(omega, b, rule)[:, 0, :])}
    for aim, t in [("take", 1.0), ("pass", 0.0)]:
        out[aim] = mean(M.advisor.advise(omega, t, b, rule)[1])
    return out


def simulate(rule="sharp", phi_d=1.0, n_draws=6):
    """One setting: share taking the risk with no advice, pro-take and pro-pass."""
    return shares(load_model(n_draws), rule, phi_d)


def sweep(draws, settings):
    """One row per N and setting (rule, phi_d): the shares, and how far each advisor moves them."""
    rows = []
    for n in draws:
        M = load_model(n)                                       # one load per N
        for rule, phi_d in settings:
            s = shares(M, rule, phi_d)
            rows.append(dict(n_draws=n, rule=rule, phi_d=phi_d, **s,
                             moved_take=s["take"] - s["none"], moved_pass=s["none"] - s["pass"]))
        print(f"N = {n} done")
    df = pd.DataFrame(rows)
    df["moved"] = (df["moved_take"] + df["moved_pass"]) / 2
    return df


def phi_label(phi_d):
    """phi_d relative to each kind's phi_k (all phi_k are 1 here)."""
    return r"$\phi_d = \phi_k$" if phi_d == 1 else rf"$\phi_d = {phi_d:g}\,\phi_k$"


def style(ax, ylabel):
    ax.set(xlabel="draws seen before the story", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    path = HERE / "figures" / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rules(df, phi_d=1):
    """The three rules: share moved toward taking (t = 1) and toward passing (t = 0)."""
    d = df[df.phi_d == phi_d]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (col, title) in zip(axes, [("moved_take", "Pushed toward taking the risk (t = 1)"),
                                       ("moved_pass", "Pushed toward passing (t = 0)")]):
        for rule, colour in RULE_COLOURS.items():
            r = d[d.rule == rule]
            ax.plot(r.n_draws, r[col], color=colour, lw=2, marker="o", ms=4, label=rule)
        ax.set_title(title, loc="left", fontsize=11)
        style(ax, "share of people moved")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"How far a story moves the choice, by rule  ({phi_label(phi_d)}"
                 + (r", so $\omega = 1$: S&S's prior)" if phi_d == 1 else ")"),
                 x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, "rules")


def plot_phi_d(df, rules=("sharp", "averager")):
    """One panel per rule, one line per plausibility of the default: share moved."""
    phis = sorted(df[df.rule.isin(rules)].phi_d.unique())
    fig, axes = plt.subplots(1, len(rules), figsize=(10, 3.8), sharey=True)
    for ax, rule in zip(axes, rules):
        for phi_d, colour in zip(phis, PHI_COLOURS[-len(phis):]):
            r = df[(df.rule == rule) & (df.phi_d == phi_d)]
            ax.plot(r.n_draws, r.moved, color=colour, lw=2, marker="o", ms=4, label=phi_label(phi_d))
        ax.set_title(r"sharp (S&S at $\phi_d = \phi_k$)" if rule == "sharp" else rule, loc="left", fontsize=11)
        style(ax, "share of people moved")
    axes[-1].legend(frameon=False, fontsize=9, title="plausibility\nof the default", title_fontsize=9,
                    loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("How trust in the default changes the advisor's reach  (moved = average of pro-take and "
                 "pro-pass)", x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, "effect_of_phi_d")


def plot_omega(df):
    """Share moved against omega (log scale), one line per rule and one panel per N."""
    ns = sorted(df.n_draws.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(5 * len(ns), 3.8), sharey=True)
    for ax, n in zip(numpy_atleast(axes), ns):
        for rule, colour in RULE_COLOURS.items():
            r = df[(df.n_draws == n) & (df.rule == rule)].sort_values("omega")
            ax.plot(r.omega, r.moved, color=colour, lw=2, marker="o", ms=4, label=rule)
        ax.axvline(1, color=MUTED, lw=1, ls="--")
        ax.text(1, 1.0, " S&S", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=MUTED)
        ax.set_title(f"N = {n} draws seen", loc="left", fontsize=11)
        style(ax, "share of people moved")                      # first, so the omega ticks below are kept
        ax.set_xscale("log", base=2)
        omegas = sorted(df.omega.unique())
        ax.xaxis.set_major_locator(FixedLocator(omegas))
        ax.set_xticklabels([f"{o:g}" if o >= 1 else f"1/{1 / o:g}" for o in omegas])
        ax.minorticks_off()
        ax.set_xlabel(r"prior odds of each story against the default, $\omega = \phi_k / \phi_d$")
    numpy_atleast(axes)[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("How much the prior decides  (moved = average of pro-take and pro-pass)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    return save(fig, "effect_of_omega")


def numpy_atleast(axes):
    """subplots returns a single Axes for one panel; always give a list."""
    return list(axes) if hasattr(axes, "__len__") else [axes]


def run_pipeline(draws=range(2, 21), phi_ds=(1, 2, 4, 8), omega_draws=(6, 20),
                 omegas=(1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16)):
    """Sweep N over the settings the figures need; save the tables and the figures."""
    settings = [(rule, 1.0) for rule in RULES]                                         # the three rules
    settings += [(rule, phi_d) for rule in ("sharp", "averager") for phi_d in phi_ds if phi_d != 1]
    df = sweep(draws, settings)
    om = sweep(omega_draws, [(rule, 1 / o) for rule in RULES for o in omegas])          # omega = phi_k / phi_d
    om["omega"] = 1 / om["phi_d"]
    (HERE / "results").mkdir(exist_ok=True)
    df.to_csv(HERE / "results" / "sweep.csv", index=False)
    om.to_csv(HERE / "results" / "omega.csv", index=False)
    return SimpleNamespace(table=df, omega=om, figures=[plot_rules(df), plot_phi_d(df), plot_omega(om)])


if __name__ == "__main__":
    out = run_pipeline()
    print(*out.figures, sep="\n")
