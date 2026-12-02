"""
Advisor: sees the record, knows the listener's rule, prior and b, and is given a
target t. It aims at the choice a person with threshold t makes on the default's
forecast: take the risk iff q_d <= t (t = 1 always pro-take, t = 0 always pro-pass).
Thinking about how the person responds to each story (decision.take), it sends the
one that most raises the chance the person makes the aimed choice, and stays
silent (story 0) if the person makes it already or no story raises the chance.
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import RULE, TIE
from model.prior import check
from model.decision import finite, resolve, take
from model.forecast import forecast
from model.stories import Record, Story

SILENCE_WINS = TIE                                              # bonus that makes silence win ties


@jax.jit
def aimed(p_take, h, t, m):
    """Chance of the aimed choice, given the chance the person takes the risk."""
    hit = np.where(forecast(0, h) <= t + TIE, p_take, 1 - p_take)   # q_d(h) <= t: the aim is to take
    return hit + SILENCE_WINS * (m == 0)


@memo
def advisor[h: Record, m: Story](alpha, omega: ..., b, averager, t):
    """Chance the advisor sends story m after record h (0 = silence)."""
    advisor: knows(h)
    advisor: chooses(m in Story, to_maximize=aimed(take[m, h](alpha, omega, b, averager), h, t, m))
    return Pr[advisor.m == m]


def advise(omega, t, b, rule=RULE):
    """For each person (b, t) and record: the story sent, and the chance the person then takes the risk.

    t and b are numbers or arrays that broadcast together, so a target can be set per
    person, e.g. t = B_POP + 0.1 for an advisor aiming a little above each person's b.
    Where several stories are equally good, the one with the lowest index is returned.
    """
    alpha, averager = resolve(rule)
    omega = check(omega)

    def one(x, target):
        sent = advisor(alpha, omega, x, averager, target)      # (records, stories); equally good stories share the mass
        m = sent.argmax(axis=-1)
        return m, take(alpha, omega, x, averager)[m, Record]

    return np.vectorize(one, signature="(),()->(r),(r)")(finite(b, "b"), finite(t, "t"))
