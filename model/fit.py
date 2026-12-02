"""
Fit: pi_m(h) = p(D | m), the probability of record h under story m.

Every urn starts with one red and one green ball and a drawn ball goes back with
one more of its colour (Polya rule). With the urn's red rate integrated out, the
t draws from an urn with s reds have probability s! (t - s)! / (t + 1)!, and the
fit is the product over the story's urns (the marginal likelihood, eq. 1).
"""
import jax
import jax.numpy as np
from jax.scipy.special import gammaln

from model.stories import ALL_RECORDS, REDS, URN, Record, Story


@jax.jit
def fit(m, h):
    """pi_m(h): probability of record h under story m."""
    log_pi = 0.0
    for u in (0, 1):                                            # every story uses at most two urns
        t, s = (URN[m] == u).sum(), ((URN[m] == u) * REDS[h]).sum()
        log_pi += gammaln(s + 1) + gammaln(t - s + 1) - gammaln(t + 2)
    return np.exp(log_pi)


FIT = jax.vmap(lambda m: jax.vmap(lambda h: fit(m, h))(Record))(Story)   # (stories, records)

# how much each record counts when averaging over records: how often it happens under
# the truth when every record is studied; equally when the records are a sample of the truth
WEIGHT = FIT[0] / FIT[0].sum() if ALL_RECORDS else np.full(len(Record), 1 / len(Record))
