"""
Prior odds omega = p(m) / p(d) of each story against the default, as one vector
over stories with omega = 1 for ORD. The listener weighs the pair {default, story sent}.
-----------------------------
|Side of pair | Meaning     |
|-------------|-------------|
|    0        |  default    |
|-------------|-------------|
|    1        |  story sent |
|-------------|-------------|

Essentially a result of the listener in memo, who evaluates only the pair {default, story sent}.
"""
import jax
import jax.numpy as np

from model.stories import Story

Pair = np.arange(2)                                             # the listener weighs the pair: 0 = default, 1 = story sent


def same_odds(omega):
    """Prior odds omega on every story against the default (1 for the default itself).

    The dtype is given explicitly: a JAX array made from a Python float is "weakly typed",
    and memo then computes in float32 (errors near 1e-8, far above TIE)."""
    return np.full(len(Story), omega, dtype=np.float64).at[0].set(1.0)


@jax.jit
def story_of(x, m):
    """The story on side x of the pair {default, m}. 
    if x is 0 we return the default, if not we return the story m."""
    return np.where(x == 1, m, 0)


@jax.jit
def pair_prior(x, m, omega):
    """Prior weight of side x of the pair: 1 for the default, omega for the story sent
    (m = 0 is silence: there is no story, so the listener keeps the default)."""
    return np.where(x == 0, 1.0, np.where(m == 0, 0.0, omega[m]))
