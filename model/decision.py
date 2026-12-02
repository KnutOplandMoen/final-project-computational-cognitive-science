"""
Decision: the chance of taking the risk (drawing ball N+1), as a (story sent, record)
table. A person takes the risk iff the forecast they act on is at most their b.

    selector   acts on the story it holds:   P = lambda [q_m <= b] + (1 - lambda) [q_d <= b]
    averager   acts on q_bar = (1 - lambda) q_d + lambda q_m                      (eq. 4)

lambda is eq. 2 with sharpness alpha. The named rules of the paper are in RULES:
the sharp rule and the sampler are selectors with alpha = inf and 1, and the
averager at alpha = 1 is the Bayesian model average (q_d + omega r q_m) / (1 + omega r).
Use them as p_take(omega, b, **RULES["sampler"]).

b is one number or an array of b's, such as the population B_POP; its axes come first.
"""
import jax.numpy as np

from model.config import ALPHA, B_HIGH, B_LOW, N_POP, TIE
from model.forecast import Q
from model.listener import adoption

RULES = {
    "sharp": dict(rule="selector", alpha=float("inf")),
    "sampler": dict(rule="selector", alpha=1.0),
    "averager": dict(rule="averager", alpha=1.0),
}
B_POP = float(B_LOW) + (np.arange(N_POP) + 0.5) * float(B_HIGH - B_LOW) / N_POP   # b uniform on [B_LOW, B_HIGH]


def p_take(omega, b, rule="selector", alpha=ALPHA):
    """P(take the risk) for each b, story sent and record."""
    b = np.asarray(b, float)[..., None, None]
    lam = adoption(omega, alpha)
    if rule == "selector":
        return lam * (Q <= b + TIE) + (1 - lam) * (Q[0] <= b + TIE)
    if rule == "averager":
        return ((1 - lam) * Q[0] + lam * Q <= b + TIE).astype(float)
    raise ValueError(rule)
