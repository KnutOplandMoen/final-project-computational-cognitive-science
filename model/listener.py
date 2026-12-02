"""
Listener: saw record h and was sent story m (m = 0, ORD, is silence). It weighs
the pair {ORD, m} by prior times fit, and adopts m with chance proportional to
its posterior ** alpha (eq. 3):

    lambda_m = (omega r) ** alpha / (1 + (omega r) ** alpha)

alpha = 1 is the sampler; alpha = inf is the sharp rule (adopt iff omega r >= 1,
ties go to the story), handled in `adoption`.
"""
import jax.numpy as np
from memo import memo

from model.config import ALPHA, TIE
from model.fit import fit_table
from model.prior import weight
from model.stories import Record, Story


@memo
def listener[m: Story, h: Record](alpha, omega: ...):
    """Chance that a listener who saw h and was sent story m adopts m."""
    listener: knows(m, h)
    listener: thinks[
        world: knows(m),
        world: chooses(story in Story, wpp=weight(story, m, omega)),
        world: chooses(rec in Record, wpp=fit_table(story, rec)),
    ]
    listener: observes [world.rec] is h
    listener: chooses(adopt in Story, wpp=Pr[world.story == adopt] ** alpha)
    return Pr[listener.adopt == m]


def adoption(omega, alpha=ALPHA):
    """lambda as a (story sent, record) table; silence (row 0) keeps ORD, lambda = 1."""
    if alpha == float("inf"):                                   # posterior >= 1/2 iff omega r >= 1
        return (listener(1.0, np.asarray(omega, float)) >= 0.5 - TIE).astype(float)
    return listener(alpha, np.asarray(omega, float))
