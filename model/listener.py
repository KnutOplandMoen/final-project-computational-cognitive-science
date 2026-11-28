"""
Listener module for the model. Defines the behavior and decision-making process of the listener agents based on the observed information and their beliefs.

The listener has seen record h and been sent a note (a story; ORD means silence).
It weighs ORD against the note by Bayes rule, using the prior from prior.py and the
fit from fit.py, then adopts a story with chance proportional to posterior ** alpha:

    p(adopt m | h) = (omega r) ** alpha / (1 + (omega r) ** alpha)          (eq. 1)

alpha = 1 is the sampler (adopt with the posterior probability); alpha -> infinity is
the sharp rule (adopt iff omega r >= 1, ties go to the story), handled by `p_adopt`.
"""
import jax
import jax.numpy as np
from memo import memo

from model.fit import Record, Story, fit_table
from model.prior import prior


@memo
def listener[note: Story, h: Record, a: Story](rho, alpha, kappa, a_kappa, a_nu):
    """
    Computes the probability that the listener adopts a given story `a` based on the observed note `note` and record `h`.

    Args:
        note::Story
            The story in the note (0 = ORD = silence).
        h::Record
            The observed record.
        a::Story
            The story the listener may adopt.
        rho::float
            Prior chance of the ordinary urn.
        alpha::float
            Sharpness of adoption (1 = sampler). Must be finite; see `p_adopt` for the sharp rule.
        kappa::int
            Kinds the listener has in mind.
        a_kappa::float
            Exponent on kappa.
        a_nu::float
            Exponent on n_k, so nu_k = n_k ** a_nu.

    Returns:
        float
            Probability that the listener adopts story `a`.
    """
    listener: knows(note, h)
    listener: thinks[
        world: knows(note),
        world: chooses(story in Story, wpp=prior(story, note, rho, kappa, a_kappa, a_nu)),
        world: chooses(rec in Record, wpp=fit_table(story, rec)),
    ]
    listener: observes [world.rec] is h
    listener: chooses(adopt in Story, wpp=Pr[world.story == adopt] ** alpha)
    return Pr[listener.adopt == a]


def p_adopt(rho, alpha, kappa, a_kappa, a_nu):
    """Chance the listener adopts the noted story, as a (note, h) table.

    For note = ORD (silence) this is the chance of keeping ORD, which is 1.
    alpha = inf gives the sharp rule: adopt iff omega r >= 1 (ties go to the story).
    """
    sharp = alpha == float("inf")
    P = listener(rho, 1.0 if sharp else alpha, kappa, a_kappa, a_nu)   # (note, h, a)
    p = np.diagonal(P, axis1=0, axis2=2).T                              # P[note, h, note]
    if sharp:
        p = np.where(p >= 0.5 - 1e-12, 1.0, 0.0)                        # posterior >= 1/2  <=>  omega r >= 1
    return p


if __name__ == "__main__":
    from model.config import A_KAPPA, A_NU, KAPPA, RHO
    from model.fit import FIT
    from model.prior import omega
    from model.stories import record, story

    args = (KAPPA, A_KAPPA, A_NU)
    rho = float(RHO)
    wr = omega(Story, rho, *args)[:, None] * FIT / FIT[0]               # (note, h): omega * r
    wr = wr.at[0].set(np.inf)                                           # silence: always keep ORD

    for alpha in [0.5, 1.0, 2.0]:
        closed = np.where(np.isinf(wr), 1.0, wr ** alpha / (1 + wr ** alpha))
        print(f"alpha = {alpha}: memo matches eq. 1:", bool(np.allclose(p_adopt(rho, alpha, *args), closed)))
    print("alpha = inf: matches omega r >= 1:",
          bool(np.array_equal(p_adopt(rho, float("inf"), *args), (wr >= 1 - 1e-12).astype(float))))

    P = listener(rho, 1.0, *args)
    print("silence keeps ORD:", bool(np.allclose(P[0, :, 0], 1)))
    print("adoption sums to 1:", bool(np.allclose(P.sum(axis=2), 1)))

    for rec, names in [("GGGGRR", ["reset(4)", "other(5,6)"]), ("GGGRRR", ["reset(3)", "pattern(3)", "other(4,6)"])]:
        print(rec)
        for name in names:
            n, h = story(name), record(rec)
            print(f"  {name:11s} omega*r = {float(wr[n, h]):.3f}   "
                  f"sampler = {float(p_adopt(rho, 1.0, *args)[n, h]):.3f}   "
                  f"sharp = {float(p_adopt(rho, float('inf'), *args)[n, h]):.0f}")
