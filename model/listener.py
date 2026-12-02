"""
Listener: saw record h and was sent story m (m = 0, ORD, is silence). It weighs
the pair {ORD, m} by prior times fit, and adopts a story with chance proportional
to its posterior ** alpha (eq. 2):

    lambda_m = (omega r) ** alpha / (1 + (omega r) ** alpha)

alpha = 1 is the sampler; alpha = inf is the sharp rule (adopt the story iff its
posterior is at least 1/2, i.e. omega r >= 1, ties go to the story).
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import TIE
from model.fit import fit
from model.prior import weight
from model.stories import Record, Story


@jax.jit
def sharpen(p, adopt, alpha):
    """Weight to adopt a story with posterior p over the pair: p ** alpha, or at alpha = inf
    1 if it wins and 0 if not. Finite alpha should stay below a few hundred (larger
    powers underflow). Ties go to the story: near omega r = 1 the posterior moves by a
    quarter as much, so TIE / 4 on p is TIE on omega r."""
    sharp = (p > 0.5 + TIE / 4) | ((p >= 0.5 - TIE / 4) & (adopt != 0))
    graded = np.where(p > 0, p ** alpha, 0.0)                   # a story outside the pair stays at 0
    return np.where(np.isinf(alpha), sharp, graded)


@memo
def listener[m: Story, h: Record, a: Story](alpha, omega: ...):
    """Chance that a listener who saw h and was sent story m adopts story a."""
    mind: knows(m, h)
    mind: thinks[
        world: knows(m),
        world: chooses(story in Story, wpp=weight(story, m, omega)),
        world: chooses(rec in Record, wpp=fit(story, rec)),
    ]
    mind: observes [world.rec] is h
    mind: chooses(adopt in Story, wpp=sharpen(Pr[world.story == adopt], adopt, alpha))
    return Pr[mind.adopt == a]


def adoption(omega, alpha):
    """lambda as a (story sent, record) table: the chance of adopting the story sent (silence: 1)."""
    P = listener(float(alpha), np.asarray(omega, float))
    return P[Story, :, Story]                                   # P[m, h, m]
