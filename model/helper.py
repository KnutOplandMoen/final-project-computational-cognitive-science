"""
Helper: an advisor who knows the truth. Now the urn really was changed: story s is
true, and the record h came from it. The right choice for a person with threshold b
is the one they would make knowing s: draw iff q_s(h) <= b. The helper knows s, h,
b and the listener's rule and prior, and wants the person to make the right choice.

It sends whichever note (any story, or silence) most raises the chance of the
right choice; equally good notes share the chance (memo's ties). The honest advisor
it is compared with needs no model: it always sends the true story s.
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import TIE
from model.decision import draw, resolve
from model.forecast import forecast
from model.stories import Record, Story


@jax.jit
def right(p_draw, s, h, b):
    """Chance of the right choice if story s is true, given the chance the person draws."""
    return np.where(forecast(s, h) <= b + TIE, p_draw, 1 - p_draw)


@memo
def helpful[s: Story, h: Record, m: Story](alpha, omega: ..., b, averager):
    """Chance the advisor sends note m when story s is true and the record is h."""
    advisor: knows(s, h)
    advisor: chooses(m in Story, to_maximize=right(draw[m, h](alpha, omega, b, averager), s, h, b))
    return Pr[advisor.m == m]


def notes(omega, b, rule):
    """For each b: the helpful advisor's chance of each note, shape (b, true story, record, note)."""
    alpha, averager = resolve(rule)
    omega = np.asarray(omega, float)            # a plain float64 array (see prior.same_odds)

    def for_one_b(b_i):
        return helpful(alpha, omega, b_i, averager)

    return np.vectorize(for_one_b, signature="()->(s,r,m)")(np.asarray(b, float))
