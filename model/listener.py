"""
Listener: saw record h and was sent story m (m = 0, ORD, is silence). It weighs
the pair {default, m}: the world is one side of the pair, with prior odds omega,
and the record's fit under each side is the evidence. It then adopts a side with
chance proportional to its posterior ** alpha (eq. 2):

    lambda_m = (omega r) ** alpha / (1 + (omega r) ** alpha)

alpha = 1 is the sampler; alpha = inf is the sharp rule (adopt the story iff its
posterior is at least 1/2, i.e. omega r >= 1, ties go to the story).
"""
import jax
import jax.numpy as np
from memo import memo

from model.config import TIE
from model.fit import fit
from model.prior import Pair, check, pair_prior, story_of
from model.stories import Record, Story


@jax.jit
def sharpen(p, adopt, alpha):
    """Weight to adopt a side with posterior p over the pair: p ** alpha, or at alpha = inf
    1 if it wins and 0 if not. The other side has 1 - p, so dividing by max(p, 1 - p)
    leaves the normalised chances unchanged and keeps large alpha from underflowing.
    Ties go to the story: near omega r = 1 the posterior moves by a quarter as much,
    so TIE / 4 on p is TIE on omega r."""
    sharp = (p > 0.5 + TIE / 4) | ((p >= 0.5 - TIE / 4) & (adopt == 1))
    graded = np.where(p > 0, (p / np.maximum(p, 1 - p)) ** alpha, 0.0)   # a side with no weight stays at 0
    return np.where(np.isinf(alpha), sharp, graded)


@memo
def listener[m: Story, h: Record](alpha, omega: ...):
    """lambda: chance that a listener who saw h and was sent story m adopts it (silence: 0)."""
    mind: knows(m, h)
    mind: thinks[
        world: knows(m),
        world: chooses(x in Pair, wpp=pair_prior(x, m, omega)),
    ]
    mind: observes_event(wpp=fit(story_of(world.x, m), h))
    mind: chooses(adopt in Pair, wpp=sharpen(Pr[world.x == adopt], adopt, alpha))
    return Pr[mind.adopt == 1]


def adoption(omega, alpha):
    """lambda as a (story sent, record) table."""
    if not alpha >= 0:
        raise ValueError(f"alpha must be >= 0 (inf for the sharp rule), got {alpha}")
    return listener(float(alpha), check(omega))
