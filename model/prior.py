"""
Prior odds omega = p(m) / p(d) of each story against the default, as one vector
over stories with omega = 1 for ORD. The listener weighs the pair {default, story sent}.
"""
import jax
import jax.numpy as np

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
