"""
Prior odds omega = p(m | C) / p(d | C) of each story against the default (eq. 2),
as one vector over stories with omega = 1 for ORD. Any prior is a builder of
that vector; the listener only sees omega.

    structured   omega = (phi_k / phi_d) / n_k     kind, then an equally likely version (eq. 6)
    flat         omega the same for every story     (omega = 1 is S&S)
"""
import jax
import jax.numpy as np

from model.config import OMEGA_FLAT, PHI
from model.stories import KIND, N_VERSIONS, STORIES


def structured(phi=PHI):
    """omega = phi_k / (phi_d n_k), with phi = (phi_d, phi_reset, phi_other, phi_pattern)."""
    phi = np.asarray(phi, float)
    return phi[KIND] / (phi[0] * N_VERSIONS)


def flat(omega=OMEGA_FLAT):
    """The same omega for every story (ORD stays 1)."""
    return np.full(len(STORIES), float(omega)).at[0].set(1.0)


@jax.jit
def weight(story, m, omega):
    """Prior weight of `story` for a listener sent story m: only the pair {ORD, m} counts."""
    return np.where((story == 0) | (story == m), omega[story], 0.0)
