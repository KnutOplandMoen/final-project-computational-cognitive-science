"""
Listener: has seen record h and been sent a note (a story; ORD = silence).

It weighs ORD against the note by prior times fit, then adopts a story with chance
proportional to its posterior ** alpha:

    lambda = (omega r) ** alpha / (1 + (omega r) ** alpha)          (eq. 1)

omega = p(m) / p(d) is the prior odds (prior.py) and r = pi_m(h) / pi_d(h) the fit
ratio (fit.py). alpha = 1 is the sampler; alpha = inf is the sharp rule (adopt iff
omega r >= 1, ties go to the story), handled in `p_adopt`.
"""
import jax.numpy as np
from memo import memo

from model.fit import fit_table
from model.prior import prior
from model.stories import Record, Story


@memo
def listener[note: Story, h: Record, a: Story](alpha, phi: ..., w, shown: ...):
    """
    Probability that a listener who was sent `note` and saw `h` adopts story `a`.

    Args:
        note::Story
            The story in the note (0 = ORD = silence).
        h::Record
            The observed record.
        a::Story
            The story the listener may adopt.
        alpha::float
            Sharpness of adoption (1 = sampler). Must be finite; see `p_adopt` for the sharp rule.
        phi::array (4,)
            Plausibility of each kind (ORD, reset, other, pattern).
        w::float
            Weight of a version that is not shown.
        shown::array (24,)
            Which stories the listener is shown (ORD and the note always count).
    """
    listener: knows(note, h)
    listener: thinks[
        world: knows(note),
        world: chooses(story in Story, wpp=prior(story, note, phi, w, shown)),
        world: chooses(rec in Record, wpp=fit_table(story, rec)),
    ]
    listener: observes [world.rec] is h
    listener: chooses(adopt in Story, wpp=Pr[world.story == adopt] ** alpha)
    return Pr[listener.adopt == a]


def p_adopt(alpha, phi, w, shown):
    """lambda: chance the listener adopts the noted story, as a (note, h) table (silence: 1)."""
    sharp = alpha == float("inf")
    P = listener(1.0 if sharp else alpha, np.asarray(phi, float), w, np.asarray(shown, float))
    lam = np.diagonal(P, axis1=0, axis2=2).T                            # P[note, h, note]
    return np.where(lam >= 0.5 - 1e-12, 1.0, 0.0) if sharp else lam    # sharp: posterior >= 1/2


if __name__ == "__main__":
    import jax

    from model.config import ALPHA, PHI, SHOWN, W
    from model.fit import FIT
    from model.prior import omega
    from model.stories import SHOWN_AS, record, story

    def omega_r(phi, w, shown):
        om = jax.vmap(omega, in_axes=(0, None, None, None))(Story, np.asarray(phi), w, shown)
        return (om[:, None] * FIT / FIT[0]).at[0].set(np.inf)           # (note, h); silence keeps ORD

    for phi, w, preset in [(PHI, W, SHOWN), ((0.4, 0.3, 0.1, 0.2), 0.4, "note_only")]:
        shown = SHOWN_AS[preset]
        wr = omega_r(phi, w, shown)
        ok = [bool(np.allclose(p_adopt(a, phi, w, shown), np.where(np.isinf(wr), 1.0, wr ** a / (1 + wr ** a))))
              for a in (0.5, 1.0, 2.0)]
        sharp = bool(np.array_equal(p_adopt(float("inf"), phi, w, shown), (wr >= 1 - 1e-12).astype(float)))
        print(f"phi = {phi}, w = {w}, {preset}: eq. 1 at alpha = .5, 1, 2: {ok}   sharp rule: {sharp}")

    shown = SHOWN_AS[SHOWN]
    wr, lam, sharp = omega_r(PHI, W, shown), p_adopt(ALPHA, PHI, W, shown), p_adopt(float("inf"), PHI, W, shown)
    for rec, names in [("GGGGRR", ["reset(4)", "other(5,6)"]), ("GGGRRR", ["reset(3)", "pattern(3)", "other(4,6)"])]:
        print(rec)
        for name in names:
            n, h = story(name), record(rec)
            print(f"  {name:11s} omega*r = {float(wr[n, h]):.3f}   lambda = {float(lam[n, h]):.3f}   sharp = {float(sharp[n, h]):.0f}")
