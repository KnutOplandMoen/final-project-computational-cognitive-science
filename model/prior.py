"""
Prior odds omega = p(m | C) / p(d | C) of each story against the default, as one
vector over stories with omega = 1 for ORD. Only ratios matter, so p(M | C) is a
plausibility that need not sum to 1. Any prior is a builder of that vector; the
listener only sees omega.

    plausibility   any p(M | C), one per story              omega = p(m) / p(d)
    by_kind        each story has its kind's plausibility   omega = phi_k / phi_d   (equal phi: S&S)

To vary one story: by_kind().at[stories.story("reset(4)")].set(0.5).
"""
import jax
import jax.numpy as np

from model.config import PHI
from model.stories import KIND, KIND_NAMES


def check(omega):
    """omega as an array, after checking it holds one finite value >= 0 per story."""
    omega = np.asarray(omega, float)
    if omega.shape != KIND.shape:
        raise ValueError(f"omega needs one value per story ({len(KIND)}), got shape {omega.shape}")
    if not bool(np.all(np.isfinite(omega) & (omega >= 0))):
        raise ValueError("omega must be finite and >= 0")
    return omega


def plausibility(p):
    """omega = p(m) / p(d) from a plausibility p(M | C) per story (p[0] is the default's)."""
    p = np.asarray(p, float)
    if p.shape != KIND.shape or not p[0] > 0:
        raise ValueError(f"p needs {len(KIND)} values (one per story), with the default's p[0] > 0")
    return check(p / p[0])


def by_kind(phi=PHI):
    """omega = phi_k / phi_d, with phi = (phi_d, phi_reset, phi_other, phi_pattern)."""
    phi = np.asarray(phi, float)
    if phi.shape != (len(KIND_NAMES),) or not phi[0] > 0 or bool(np.any(phi < 0)):
        raise ValueError(f"phi needs {len(KIND_NAMES)} values >= 0 with phi_d > 0 ({KIND_NAMES})")
    return check(phi[KIND] / phi[0])


Pair = np.arange(2)                                             # the listener weighs the pair: 0 = default, 1 = story sent


@jax.jit
def story_of(x, m):
    """The story on side x of the pair {default, m}."""
    return np.where(x == 1, m, 0)


@jax.jit
def pair_prior(x, m, omega):
    """Prior weight of side x of the pair: 1 for the default, omega for the story sent
    (m = 0 is silence: there is no story, so the listener keeps the default)."""
    return np.where(x == 0, 1.0, np.where(m == 0, 0.0, omega[m]))
