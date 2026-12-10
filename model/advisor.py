"""
Advisor: sees the record, knows the listener's rule, prior and b, and is given a
target t. It aims at the choice a person with threshold t makes on the default's
forecast: draw iff q_d <= t (t = 1 always pro-draw, t = 0 always pro-pass).
Thinking about how the person responds to each story (decision.draw), it sends the
one that most raises the chance the person makes the aimed choice, and stays
silent (story 0) if the person makes it already or no story raises the chance.
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import TIE
from model.decision import draw, resolve
from model.forecast import forecast
from model.stories import Record, Story

SILENCE_WINS = TIE                                              # bonus that makes silence win ties


@jax.jit
def aimed(p_draw, h, t, m):
    """Chance of the aimed choice, given the chance the person draws."""
    hit = np.where(forecast(0, h) <= t + TIE, p_draw, 1 - p_draw)   # q_d(h) <= t: the aim is to draw
    return hit + SILENCE_WINS * (m == 0)


@memo
def advisor[h: Record, m: Story](alpha, omega: ..., b, averager, t):
    """Chance the advisor sends story m after record h (0 = silence)."""
    advisor: knows(h)
    advisor: chooses(m in Story, to_maximize=aimed(draw[m, h](alpha, omega, b, averager), h, t, m))
    return Pr[advisor.m == m]


def advise(omega, t, b, rule):
    """For each person (b, t) and record: the story sent, and the chance the person then draws.

    t and b are numbers or arrays that broadcast together, so a target can be set per
    person, e.g. t = B_POP + 0.1 for an advisor aiming a little above each person's b.
    Where several stories are equally good, the one with the lowest index is returned.
    """
    alpha, averager = resolve(rule)
    omega = np.asarray(omega, float)            # a plain float64 array (see prior.same_odds)

    def for_one_person(b_i, t_i):
        sent = advisor(alpha, omega, b_i, averager, t_i)        # (records, stories); equally good stories share the mass
        m = sent.argmax(axis=-1)
        return m, draw(alpha, omega, b_i, averager)[m, Record]

    return np.vectorize(for_one_person, signature="(),()->(r),(r)")(np.asarray(b, float), np.asarray(t, float))
