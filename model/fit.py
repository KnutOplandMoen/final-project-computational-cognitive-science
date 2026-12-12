"""
Fit: p(D | m), the probability of record h (the paper's data D) under story m.

Every urn starts with one red and one green ball and a drawn ball goes back with
one more of its colour (Polya rule). With the urn's red rate integrated out, the
N_u draws from urn u, s_u of them red, have probability s_u! (N_u - s_u)! / (N_u + 1)!,
and the fit is the product over the story's urns (the marginal likelihood, eq. 1).
"""
import jax
import jax.numpy as np
from jax.scipy.special import gammaln

from model.stories import REDS, URN, Record, Story


@jax.jit
def fit(m, h):
    """p(D | m): probability of record h under story m."""
    log_p = 0.0
    for u in (0, 1):                                            # every story uses at most two urns
        N_u, s_u = (URN[m] == u).sum(), ((URN[m] == u) * REDS[h]).sum()   # draws from urn u, reds among them
        log_p += gammaln(s_u + 1) + gammaln(N_u - s_u + 1) - gammaln(N_u + 2)
    return np.exp(log_p)


FIT = jax.vmap(lambda m: jax.vmap(lambda h: fit(m, h))(Record))(Story)   # (stories, records)

WEIGHT = FIT[0]                                                 # chance of each record under the ordinary urn (ORD)
