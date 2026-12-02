"""
S&S fit: pi_m(h), the probability of an N_DRAWS-draw record h under story m.

A story says which urn each draw came from (urn 0 or urn 1). Every urn starts
with one red and one green ball and keeps its own balls (Polya rule), so draw i
is red with chance (1 + s) / (2 + t), where t and s count the earlier draws from
the same urn and how many of them were red. The product of these chances over
the draws is, urn by urn, a marginal likelihood with the red rate integrated out:

    pi_m(h) = prod_u s_u! (t_u - s_u)! / (t_u + 1)!

Records are integers 0 .. 2**N_DRAWS - 1: bit i is 1 if draw i+1 was red.
"""
import jax
import jax.numpy as np
from jax.scipy.special import gammaln

from model.config import N_DRAWS
from model.stories import NAMES, URN, Record, Story, record


@jax.jit
def fit(m: int, h: int):
    """pi_m(h): probability of record h under story m."""
    reds = (h >> np.arange(N_DRAWS)) & 1
    log_pi = 0.0
    for u in (0, 1):
        mine = URN[m] == u
        t, s = mine.sum(), (mine * reds).sum()
        log_pi += gammaln(s + 1) + gammaln(t - s + 1) - gammaln(t + 2)
    return np.exp(log_pi)


FIT = jax.vmap(lambda m: jax.vmap(lambda h: fit(m, h))(Record))(Story)   # (stories, records) table of pi_m(h)


@jax.jit
def fit_table(m, h):
    """pi_m(h) looked up by index, so memo models can use it."""
    return FIT[m, h]


def pi(story, rec):
    """pi_m(h) for a story name such as 'reset(4)' and a record such as 'GGGGRR'."""
    return float(FIT[NAMES.index(story), record(rec)])


if __name__ == "__main__":
    def sequential(urns, h):                                # the Polya rule draw by draw
        p = 1.0
        for i in range(N_DRAWS):
            past = [(h >> j) & 1 for j in range(i) if urns[j] == urns[i]]
            p_red = (1 + sum(past)) / (2 + len(past))
            p *= p_red if (h >> i) & 1 else 1 - p_red
        return p

    brute = np.array([[sequential(list(URN[m]), h) for h in range(2 ** N_DRAWS)] for m in range(len(NAMES))])
    print("closed form matches the Polya rule draw by draw:", bool(np.allclose(FIT, brute)))
    print("each story sums to 1 over records:", bool(np.allclose(FIT.sum(axis=1), 1)))
    if N_DRAWS == 6:
        for rec, stories in [("GGGGRR", ["ORD", "reset(4)", "other(5,6)"]),
                             ("GGGRRR", ["ORD", "reset(3)", "pattern(3)", "other(4,6)"])]:
            print(rec)
            for m in stories:
                p, r = pi(m, rec), pi(m, rec) / pi("ORD", rec)
                print(f"  {m:11s} pi = {p:.6f} = 1/{1 / p:.2f}   r = {r:.2f}")
