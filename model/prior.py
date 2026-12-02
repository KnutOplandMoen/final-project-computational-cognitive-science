"""
Prior odds omega = p(m | C) / p(d | C) of each story against the default, as one
vector over stories with omega = 1 for ORD. Only ratios matter, so p(M | C) is a
plausibility that need not sum to 1. Any prior is a builder of that vector; the
listener only sees omega.

    plausibility   any p(M | C), one per story         omega = p(m) / p(d)
    structured     kind, then an equally likely version  omega = phi_k / (phi_d n_k)   (eq. 5)
    flat           every version gets its kind's phi     omega = phi_k / phi_d   (equal phi: S&S)

To vary one story: structured().at[stories.story("reset(4)")].set(0.5).
"""
import jax
import jax.numpy as np

from model.config import PHI
from model.stories import KIND, N_VERSIONS


def plausibility(p):
    """omega = p(m) / p(d) from a plausibility p(M | C) per story (p[0] is the default's)."""
    p = np.asarray(p, float)
    return p / p[0]


def flat(phi=PHI):
    """omega = phi_k / phi_d: every version gets its kind's full plausibility."""
    phi = np.asarray(phi, float)
    return phi[KIND] / phi[0]


def structured(phi=PHI):
    """omega = phi_k / (phi_d n_k): a kind's plausibility is split equally over its versions."""
    return flat(phi) / N_VERSIONS


@jax.jit
def weight(story, m, omega):
    """Prior weight of `story` for a listener sent story m: only the pair {ORD, m} counts
    (m = 0 is silence: only ORD, so the listener keeps the default)."""
    return np.where((story == 0) | (story == m), omega[story], 0.0)
