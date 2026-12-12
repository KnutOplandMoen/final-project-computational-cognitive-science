"""
Fit: pi_m(h) = p(D | m), the probability of record h under story m.

Every urn starts with one red and one green ball and a drawn ball goes back with
one more of its colour (Polya rule). With the urn's red rate integrated out, the
n_u draws from urn u, s_u of them red, have probability s_u! (n_u - s_u)! / (n_u + 1)!,
and the fit is the product over the story's urns (the marginal likelihood, eq. 1).
"""
import jax
import jax.numpy as np
from jax.scipy.special import gammaln

from model.stories import REDS, URN, Record, Story


@jax.jit
def fit(m, h):
    """pi_m(h): probability of record h under story m."""
    log_pi = 0.0
    for u in (0, 1):                                            # every story uses at most two urns
        n_u, s_u = (URN[m] == u).sum(), ((URN[m] == u) * REDS[h]).sum()   # draws from urn u, reds among them
        log_pi += gammaln(s_u + 1) + gammaln(n_u - s_u + 1) - gammaln(n_u + 2)
    return np.exp(log_pi)


FIT = jax.vmap(lambda m: jax.vmap(lambda h: fit(m, h))(Record))(Story)   # (stories, records)

WEIGHT = FIT[0]                                                 # chance of each record under the truth (ORD)
