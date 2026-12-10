"""
Decision: the chance of drawing ball N+1, the risky choice. A person draws iff the
forecast they act on is at most their b. Their mind adopts a story by eq. 4
(listener.py), and then

    selector   acts on the story adopted:   P(draw) = E[ [q_adopted <= b] ]
               = lambda [q_m <= b] + (1 - lambda) [q_d <= b]
    averager   acts on the mixed forecast:  draw iff E[q_adopted] <= b
               q_bar = (1 - lambda) q_d + lambda q_m                         (eq. 5)

A rule is a name in RULES or a pair (kind, alpha). The sharp rule and the sampler
are selectors with alpha = inf and 1; the averager at alpha = 1 is the Bayesian
model average (q_d + omega r q_m) / (1 + omega r).
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import TIE
from model.forecast import forecast
from model.listener import listener
from model.prior import Pair, story_of
from model.stories import Record, Story

RULES = {
    "sharp": ("selector", float("inf")),
    "sampler": ("selector", 1.0),
    "averager": ("averager", 1.0),
}


def resolve(rule):
    """A rule name or (kind, alpha) -> (alpha, averager), with averager 1.0 or 0.0
    (memo parameters are numbers, so the kind is passed as a flag)."""
    kind, alpha = RULES[rule] if isinstance(rule, str) else rule
    assert kind in ("selector", "averager") and alpha >= 0, rule
    return float(alpha), float(kind == "averager")


@jax.jit
def willing(q, b):
    """[q <= b]: a forecast of the loss this low is worth the risk (q = b draws)."""
    return (q <= b + TIE) * 1.0


@jax.jit
def side(a, lam):
    """Chance of adopting side a of the pair: lambda for the story, 1 - lambda for the default."""
    return np.where(a == 1, lam, 1 - lam)


@jax.jit
def act_on(share_willing, q_bar, b, averager):
    """P(draw): the selector's E[[q <= b]], or the averager's [E[q] <= b]."""
    return np.where(averager, willing(q_bar, b), share_willing)


@memo
def draw[m: Story, h: Record](alpha, omega: ..., b, averager):
    """Chance that a person with threshold b who saw h and was sent story m draws."""
    mind: knows(m, h)
    mind: chooses(a in Pair, wpp=side(a, listener[m, h](alpha, omega)))
    return act_on(E[willing(forecast(story_of(mind.a, m), h), b)], E[forecast(story_of(mind.a, m), h)], b, averager)


def p_draw(omega, b, rule):
    """P(draw) for each b, story sent and record: shape (b, stories, records); b is a number or an array."""
    alpha, averager = resolve(rule)
    omega = np.asarray(omega, float)            # a plain float64 array (see prior.same_odds)

    def for_one_b(b_i):
        return draw(alpha, omega, b_i, averager)

    return np.vectorize(for_one_b, signature="()->(s,r)")(np.asarray(b, float))   # jax vectorize: a vmap over b
