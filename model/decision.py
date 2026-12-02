"""
Decision: the chance of taking the risk (drawing ball N+1). A person takes the risk
iff the forecast they act on is at most their b. Their mind adopts a story by eq. 2
(listener.py), and then

    selector   acts on the story adopted:   P(take) = E[ [q_adopted <= b] ]
               = lambda [q_m <= b] + (1 - lambda) [q_d <= b]
    averager   acts on the mixed forecast:  take iff E[q_adopted] <= b
               q_bar = (1 - lambda) q_d + lambda q_m                         (eq. 4)

A rule is a name in RULES or a pair (kind, alpha). The sharp rule and the sampler
are selectors with alpha = inf and 1; the averager at alpha = 1 is the Bayesian
model average (q_d + omega r q_m) / (1 + omega r).
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import B_HIGH, B_LOW, N_POP, RULE, TIE
from model.forecast import forecast
from model.listener import listener
from model.prior import Pair, check, story_of
from model.stories import Record, Story

RULES = {
    "sharp": ("selector", float("inf")),
    "sampler": ("selector", 1.0),
    "averager": ("averager", 1.0),
}
B_POP = B_LOW + (np.arange(N_POP) + 0.5) * (B_HIGH - B_LOW) / N_POP   # b uniform on [B_LOW, B_HIGH]


def resolve(rule):
    """A rule name or (kind, alpha) -> (alpha, 1.0 if averager else 0.0)."""
    if isinstance(rule, str):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; use one of {list(RULES)} or (kind, alpha)")
        rule = RULES[rule]
    kind, alpha = rule
    if kind not in ("selector", "averager"):
        raise ValueError(f"unknown kind {kind!r}; use 'selector' or 'averager'")
    if not alpha >= 0:
        raise ValueError(f"alpha must be >= 0 (inf for the sharp rule), got {alpha}")
    return float(alpha), float(kind == "averager")


def finite(x, name):
    """x as a float array, after checking it has no NaN or inf."""
    x = np.asarray(x, float)
    if not bool(np.all(np.isfinite(x))):
        raise ValueError(f"{name} must be finite")
    return x


@jax.jit
def willing(q, b):
    """[q <= b]: a forecast of the loss this low is worth the risk."""
    return (q <= b + TIE) * 1.0


@jax.jit
def side(a, lam):
    """Chance of adopting side a of the pair: lambda for the story, 1 - lambda for the default."""
    return np.where(a == 1, lam, 1 - lam)


@jax.jit
def act_on(share_willing, q_bar, b, averager):
    """P(take): the selector's E[[q <= b]], or the averager's [E[q] <= b]."""
    return np.where(averager, willing(q_bar, b), share_willing)


@memo
def take[m: Story, h: Record](alpha, omega: ..., b, averager):
    """Chance that a person with threshold b who saw h and was sent story m takes the risk."""
    mind: knows(m, h)
    mind: chooses(a in Pair, wpp=side(a, listener[m, h](alpha, omega)))
    return act_on(E[willing(forecast(story_of(mind.a, m), h), b)], E[forecast(story_of(mind.a, m), h)], b, averager)


def p_take(omega, b, rule=RULE):
    """P(take the risk) for each b, story sent and record; b is a number or an array of b's."""
    alpha, averager = resolve(rule)
    omega = check(omega)
    one = lambda x: take(alpha, omega, x, averager)
    return np.vectorize(one, signature="()->(s,r)")(finite(b, "b"))
