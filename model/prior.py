"""
Prior over stories: the plausibility phi of the story's kind, spread over the
versions of that kind the listener has in mind.

    p(ORD) = phi_d,    p(m) = phi_k / v_k,    v_k = j_k + w (n_k - j_k)

j_k is how many versions of the kind the listener is shown (the note always
counts), and w is how much a version that is not shown counts. Only ORD and the
note get weight, so the prior odds of the note against ORD are

    omega = p(m) / p(d) = phi_k / (phi_d v_k)
"""
import jax
import jax.numpy as np

from model.stories import KIND, N_VERSIONS, Story


@jax.jit
def prior(story: int, note: int, phi, w: float, shown):
    """Prior weight p(story) for a listener who has been sent `note`.

    Args:
        story::int
            index of the story being weighed.
        note::int
            index of the story in the note (0 = ORD = silence).
        phi::array (4,)
            plausibility of each kind (ORD, reset, other, pattern).
        w::float
            weight of a version that is not shown.
        shown::array (24,) bool
            which stories the listener is shown (ORD and the note always count).

    Returns:
        float
            phi_d for ORD, phi_k / v_k for the note, else 0.
    """
    shown = (np.asarray(shown) > 0) | (Story == note) | (Story == 0)
    j = (shown & (KIND == KIND[story])).sum()
    v = j + w * (N_VERSIONS[story] - j)
    p = np.asarray(phi)[KIND[story]] / v
    return np.where((story == 0) | (story == note), p, 0.0)


@jax.jit
def omega(note: int, phi, w: float, shown):
    """Prior odds of the note against ORD, phi_k / (phi_d v_k)."""
    return prior(note, note, phi, w, shown) / prior(0, note, phi, w, shown)


if __name__ == "__main__":
    from model.stories import NAMES, SHOWN_AS

    phi = np.array([0.4, 0.3, 0.1, 0.2])
    all_notes = lambda w, shown: jax.vmap(omega, in_axes=(0, None, None, None))(Story[1:], phi, w, shown)
    phi_k = phi[KIND[1:]]
    n = N_VERSIONS[1:]

    print("full list: omega = phi_k / (phi_d n_k):",
          bool(np.allclose(all_notes(0.3, SHOWN_AS["full_list"]), phi_k / (phi[0] * n))))
    print("note only: omega = phi_k / (phi_d (1 + w (n_k - 1))):",
          bool(np.allclose(all_notes(0.3, SHOWN_AS["note_only"]), phi_k / (phi[0] * (1 + 0.3 * (n - 1))))))
    P = jax.vmap(lambda m: jax.vmap(lambda s: prior(s, m, phi, 0.3, SHOWN_AS["note_only"]))(Story))(Story)
    print("only ORD and the note get weight:", bool(((P > 0).sum(axis=1)[1:] == 2).all()))
    print("silence puts all weight on ORD:", bool((P[0] > 0).sum() == 1))

    two = np.array([name in ("reset(2)", "reset(4)") for name in NAMES])     # two of the five reset versions
    print("two reset versions shown, note reset(3): j = 3:",
          bool(np.isclose(omega(NAMES.index("reset(3)"), phi, 0.5, two), 0.3 / (0.4 * (3 + 0.5 * 2)))))

    print(f"example: phi = {phi.tolist()} (ORD, reset, other, pattern), w = 0.5")
    for preset, shown in SHOWN_AS.items():
        print(f"  {preset}")
        for name in ["reset(4)", "other(5,6)", "pattern(3)"]:
            print(f"    {name:11s} omega = {float(omega(NAMES.index(name), phi, 0.5, shown)):.4f}")
