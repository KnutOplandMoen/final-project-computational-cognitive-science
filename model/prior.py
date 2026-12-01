"""
Prior module for the model. Defines the prior probabilities used by the agents in the model.

The listener's prior is generated in two steps, first the kind and then a version
of that kind. The default d (ORD, "nothing changed") has plausibility phi_d and
each other kind k its own phi_k (reset, other, pattern), all free parameters.

The prior depends on what the listener is shown: a mask over stories and a mask
over kinds. The noted story and its kind always count as shown.

Kinds that are shown count fully, kinds that are not shown count with weight w_K:

    Z = phi_d + sum_{k shown} phi_k + w_K sum_{k not shown} phi_k
    p(K = d) = phi_d / Z,    p(K = k) = phi_k / Z

Inside a kind the j_k shown versions count fully and the others with weight w:

    v_k = j_k + w (n_k - j_k),    p(m) = p(K = k) / v_k

The presets in stories.SHOWN_AS give the three conditions:
    full list    every story and kind shown     j_k = n_k
    kinds only   every kind, only the note      j_k = 1
    bare note    only the note and its kind     j_k = 1

Only the story held (ORD) and the story offered in the note are considered
(assumption 2), so every other story gets 0. A note of ORD means silence: the
listener then puts all its weight on ORD.

memo normalises over the pair, so Z cancels and only the prior odds matter:

    omega = p(m) / p(d) = phi_k / (phi_d v_k)
"""
import jax
import jax.numpy as np

from model.stories import KIND, N_KINDS, N_VERSIONS, Story


@jax.jit
def phi_of(note: int, phi_k):
    """phi_k of the note's kind (phi_k is ordered reset, other, pattern; ORD has no entry)."""
    return np.asarray(phi_k)[np.maximum(KIND[note] - 1, 0)]


@jax.jit
def versions_in_mind(note: int, w: float, shown_stories):
    """v_k = j_k + w (n_k - j_k) for the kind of `note`.

    Args:
        note::int
            index of the story in the note.
        w::float
            support weight of a version that is not shown.
        shown_stories::array (24,) bool
            which stories the listener is shown (the note always counts).

    Returns:
        float
            v_k, the number of versions the listener has in mind.
    """
    shown = (np.asarray(shown_stories) > 0) | (Story == note)
    j = (shown & (KIND == KIND[note])).sum()
    n = N_VERSIONS[note]
    return j + w * (n - j)


@jax.jit
def z(note: int, phi_d: float, phi_k, w_k: float, shown_kinds):
    """Z = phi_d + sum_{shown} phi_k + w_K sum_{not shown} phi_k (the note's kind always counts as shown)."""
    phi_k = np.asarray(phi_k)
    shown = (np.asarray(shown_kinds) > 0) | (np.arange(N_KINDS) == KIND[note] - 1)
    return phi_d + (phi_k * shown).sum() + w_k * (phi_k * ~shown).sum()


@jax.jit
def prior(story: int, note: int, phi_d: float, phi_k, w: float, w_k: float, shown_stories, shown_kinds):
    """Prior weight p(story) for a listener who has been sent `note`.

    Args:
        story::int
            index of the story being weighed.
        note::int
            index of the story in the note (0 = ORD = silence).
        phi_d::float
            plausibility of the default (ORD).
        phi_k::array (3,)
            plausibility of each kind (reset, other, pattern).
        w::float
            support weight of a version that is not shown.
        w_k::float
            support weight of a kind that is not shown.
        shown_stories::array (24,) bool
            which stories the listener is shown.
        shown_kinds::array (3,) bool
            which kinds (reset, other, pattern) the listener is shown.

    Returns:
        float
            phi_d / Z for ORD, phi_k / (Z v_k) for the note, else 0.
    """
    Z = z(note, phi_d, phi_k, w_k, shown_kinds)
    p_ord = phi_d / Z
    p_note = phi_of(note, phi_k) / Z / versions_in_mind(note, w, shown_stories)
    is_ord = story == 0
    is_note = (story == note) & (note != 0)
    return np.where(is_ord, p_ord, np.where(is_note, p_note, 0.0))


def omega(note, phi_d, phi_k, w, shown_stories):
    """Prior odds of the note's story against ORD, phi_k / (phi_d v_k) (closed form, for checks)."""
    return phi_of(note, phi_k) / (phi_d * versions_in_mind(note, w, shown_stories))


if __name__ == "__main__":
    from model.config import PHI_D, PHI_K, SHOWN, W, W_K
    from model.stories import NAMES, SHOWN_AS, STORIES

    def table(phi_d, phi_k, w, w_k, shown):
        phi_k = np.asarray(phi_k)
        return jax.vmap(lambda n: jax.vmap(lambda s: prior(s, n, phi_d, phi_k, w, w_k, *shown))(Story))(Story)

    omega_all = jax.vmap(omega, in_axes=(0, None, None, None, None))
    for phi_d, phi_k, w, name in [(PHI_D, PHI_K, W, SHOWN), (0.6, (0.05, 0.3, 0.05), 0.4, "bare_note")]:
        P = table(phi_d, phi_k, w, W_K, SHOWN_AS[name])
        ratio = np.diagonal(P)[1:] / P[1:, 0]
        print(f"phi_d = {phi_d}, phi_k = {phi_k}, w = {w}, {name}: prior odds match omega:",
              bool(np.allclose(ratio, omega_all(Story[1:], phi_d, np.asarray(phi_k), w, SHOWN_AS[name][0]))))
    print("only ORD and the note get weight:", bool(((P > 0).sum(axis=1)[1:] == 2).all()))
    print("silence puts all weight on ORD:", bool((P[0] > 0).sum() == 1))

    v_of = lambda w, name: jax.vmap(versions_in_mind, in_axes=(0, None, None))(Story, w, SHOWN_AS[name][0])
    print("full list: v_k = n_k:", bool(np.allclose(v_of(0.3, "full_list"), N_VERSIONS)))
    print("kinds only and bare note: v_k = 1 + w (n_k - 1):",
          all(bool(np.allclose(v_of(0.3, s), 1 + 0.3 * (N_VERSIONS - 1))) for s in ("kinds_only", "bare_note")))
    eq = np.array([0.25, 0.25, 0.25])
    print("p(d): full = 1/4:", bool(np.isclose(0.25 / z(1, 0.25, eq, 0.5, SHOWN_AS["full_list"][1]), 1 / 4)),
          "  bare = 1/(2 + 2 w_K):", bool(np.isclose(0.25 / z(1, 0.25, eq, 0.5, SHOWN_AS["bare_note"][1]), 1 / (2 + 2 * 0.5))))
    odds = [np.diagonal(T)[1:] / T[1:, 0] for T in (table(0.5, (0.1, 0.3, 0.1), 0.3, wk, SHOWN_AS["bare_note"]) for wk in (0.0, 0.5, 1.0))]
    print("w_K changes p(d) but not omega:", all(bool(np.allclose(o, odds[0])) for o in odds))

    # a custom showing: two of the five reset versions, no kinds listed
    two = np.array([name in ("reset(2)", "reset(4)") for name, _, _ in STORIES])
    print("two reset versions shown: j = 2 for reset(4), v = 2 + w * 3:",
          bool(np.isclose(versions_in_mind(NAMES.index("reset(4)"), 0.5, two), 2 + 0.5 * 3)),
          "  j = 3 for reset(3) (the note counts too):",
          bool(np.isclose(versions_in_mind(NAMES.index("reset(3)"), 0.5, two), 3 + 0.5 * 2)))

    phi_d, phi_k, w = 0.4, (0.3, 0.1, 0.2), 0.5
    print(f"example: phi_d = {phi_d}, phi_k (reset, other, pattern) = {phi_k}, w = {w}, w_K = 0.5")
    for name, (stories, kinds) in SHOWN_AS.items():
        print(f"  {name:10s} p(d) given a reset note = {float(phi_d / z(1, phi_d, np.asarray(phi_k), 0.5, kinds)):.3f}")
        for s in ["reset(4)", "other(5,6)", "pattern(3)"]:
            n = NAMES.index(s)
            print(f"    {s:11s} v = {float(versions_in_mind(n, w, stories)):5.2f}   "
                  f"omega = {float(omega(n, phi_d, np.asarray(phi_k), w, stories)):.4f}")
