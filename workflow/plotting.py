"""
Shared figure style: colours, a line style per listener, the omega axis, and saving.
"""
import matplotlib
matplotlib.use("Agg")                                           # figures are only saved, never shown
import matplotlib.pyplot as plt

from workflow.common import FIGURES, OMEGA_RANGE

INK, MUTED, GREY, SHADE = "#191919", "#666666", "#b3b3b3", "#efefeb"
LABELS = {"sharp": "sharp selector", "sampler": "sampler", "averager": "averager"}
SHORT_LABELS = {"sharp": "sharp", "sampler": "sampler", "averager": "averager"}
STYLE = {
    "sharp": dict(color="#000000", ls="-", lw=1.8),
    "sampler": dict(color="#2a7ad5", ls=(0, (5, 3)), lw=1.8),
    "averager": dict(color="#e8562a", ls="-", lw=1.5),
}
# Against omega, the sharp selector changes only at the thresholds 1/r, which are grid points
# (common.omega_grid), so it is drawn as exact steps. The others are drawn as lines.
DRAWSTYLE = {"sharp": "steps-post", "sampler": "default", "averager": "default"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
})


def omega_axis(ax):
    """Log x axis over OMEGA_RANGE for the prior odds omega."""
    ax.set_xscale("log")
    ax.set_xlim(*OMEGA_RANGE)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel(r"prior odds of the story, $\omega$")


def save_figure(fig, name):
    """Save as png and pdf in workflow/figures; returns the png's path."""
    FIGURES.mkdir(exist_ok=True)
    paths = [FIGURES / f"{name}.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths[0]
