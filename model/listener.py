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
def listener[note: Story, h: Record, a: Story](alpha, phi_d, phi_k: ..., w, w_k, shown_stories: ..., shown_kinds: ...):
    """
    Computes the probability that the listener adopts a given story `a` based on the observed note `note` and record `h`.

    Args:
        note::Story
            The story in the note (0 = ORD = silence).
        h::Record
            The observed record.
        a::Story
            The story the listener may adopt.
        alpha::float
            Sharpness of adoption (1 = sampler). Must be finite; see `p_adopt` for the sharp rule.
        phi_d::float
            Plausibility of the default (ORD).
        phi_k::array (3,)
            Plausibility of each kind (reset, other, pattern).
        w::float
            Support weight of a version that is not stated.
        w_k::float
            Support weight of a kind that is not shown (cancels over the pair).
        shown_stories::array (24,) bool
            Which stories the listener is shown (the note always counts).
        shown_kinds::array (3,) bool
            Which kinds (reset, other, pattern) the listener is shown (the note's kind always counts).

    Returns:
        float
            Probability that the listener adopts story `a`.
    """
    listener: knows(note, h)
    listener: thinks[
        world: knows(note),
        world: chooses(story in Story, wpp=prior(story, note, phi_d, phi_k, w, w_k, shown_stories, shown_kinds)),
        world: chooses(rec in Record, wpp=fit_table(story, rec)),
    ]
    listener: observes [world.rec] is h
    listener: chooses(adopt in Story, wpp=Pr[world.story == adopt] ** alpha)
    return Pr[listener.adopt == a]


def p_adopt(alpha, phi_d, phi_k, w, w_k, shown_stories, shown_kinds):
    """Chance the listener adopts the noted story, as a (note, h) table.

    For note = ORD (silence) this is the chance of keeping ORD, which is 1.
    alpha = inf gives the sharp rule: adopt iff omega r >= 1 (ties go to the story).
    """
    sharp = alpha == float("inf")
    P = listener(1.0 if sharp else alpha, phi_d, np.asarray(phi_k, dtype=float), w, w_k,
                 np.asarray(shown_stories, dtype=float), np.asarray(shown_kinds, dtype=float))   # (note, h, a)
    p = np.diagonal(P, axis1=0, axis2=2).T                              # P[note, h, note]
    if sharp:
        p = np.where(p >= 0.5 - 1e-12, 1.0, 0.0)                        # posterior >= 1/2  <=>  omega r >= 1
    return p


if __name__ == "__main__":
    from model.config import PHI_D, PHI_K, SHOWN, W, W_K
    from model.fit import FIT
    from model.prior import omega
    from model.stories import SHOWN_AS, record, story

    def omega_r(phi_d, phi_k, w, shown_stories):
        om = jax.vmap(omega, in_axes=(0, None, None, None, None))(Story, phi_d, np.asarray(phi_k), w, shown_stories)
        wr = om[:, None] * FIT / FIT[0]                                 # (note, h): omega * r
        return wr.at[0].set(np.inf)                                     # silence: always keep ORD

    settings = [(PHI_D, PHI_K, W, SHOWN), (0.4, (0.3, 0.1, 0.2), 0.4, "kinds_only"), (0.6, (0.05, 0.3, 0.05), 0.7, "bare_note")]
    for phi_d, phi_k, w, name in settings:
        shown = SHOWN_AS[name]
        wr = omega_r(phi_d, phi_k, w, shown[0])
        tag = f"phi_d = {phi_d}, phi_k = {phi_k}, w = {w}, {name:10s}"
        ok = []
        for alpha in [0.5, 1.0, 2.0]:
            closed = np.where(np.isinf(wr), 1.0, wr ** alpha / (1 + wr ** alpha))
            ok.append(bool(np.allclose(p_adopt(alpha, phi_d, phi_k, w, W_K, *shown), closed)))
        print(f"{tag}  memo matches eq. 1 (alpha = .5, 1, 2):", ok)
        print(f"{tag}  alpha = inf matches omega r >= 1:",
              bool(np.array_equal(p_adopt(float("inf"), phi_d, phi_k, w, W_K, *shown), (wr >= 1 - 1e-12).astype(float))))

    bare = SHOWN_AS["bare_note"]
    print("w_K does not change adoption:",
          bool(np.allclose(p_adopt(1.0, 0.5, (0.1, 0.3, 0.1), 0.5, 0.0, *bare),
                           p_adopt(1.0, 0.5, (0.1, 0.3, 0.1), 0.5, 1.0, *bare))))
    P = listener(1.0, PHI_D, np.asarray(PHI_K), W, W_K, *(np.asarray(m, dtype=float) for m in SHOWN_AS[SHOWN]))
    print("silence keeps ORD:", bool(np.allclose(P[0, :, 0], 1)))
    print("adoption sums to 1:", bool(np.allclose(P.sum(axis=2), 1)))

    shown = SHOWN_AS[SHOWN]
    wr = omega_r(PHI_D, PHI_K, W, shown[0])
    sampler = p_adopt(1.0, PHI_D, PHI_K, W, W_K, *shown)
    sharp = p_adopt(float("inf"), PHI_D, PHI_K, W, W_K, *shown)
    for rec, names in [("GGGGRR", ["reset(4)", "other(5,6)"]), ("GGGRRR", ["reset(3)", "pattern(3)", "other(4,6)"])]:
        print(rec)
        for name in names:
            n, h = story(name), record(rec)
            print(f"  {name:11s} omega*r = {float(wr[n, h]):.3f}   "
                  f"sampler = {float(sampler[n, h]):.3f}   sharp = {float(sharp[n, h]):.0f}")
