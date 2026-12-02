"""
Forecast q_m(h): the chance that draw 7 is red under story m, given the record h.

Draw 7 comes from the urn the story says (stories.URN7). Of the six draws seen, t
came from that urn and s of them were red, so by the Polya rule

    q_m(h) = (1 + s) / (2 + t)

Under ORD every draw is from one urn, so q_ORD(h) = (1 + s) / (N_DRAWS + 2), s the reds in h.
"""
import jax
import jax.numpy as np

from model.config import N_DRAWS
from model.stories import URN, URN7, Record, Story


@jax.jit
def forecast(m: int, h: int):
    """q_m(h), the chance draw 7 is red under story m after record h."""
    reds = (h >> np.arange(N_DRAWS)) & 1
    same = URN[m] == URN7[m]                                # draws seen from draw 7's urn
    t, s = same.sum(), (same * reds).sum()
    return (1 + s) / (2 + t)


Q = jax.vmap(lambda m: jax.vmap(lambda h: forecast(m, h))(Record))(Story)   # (24 stories, 64 records)


if __name__ == "__main__":
    from model.stories import record, story

    reds = jax.vmap(lambda h: ((h >> np.arange(N_DRAWS)) & 1).sum())(Record)
    print("ORD: q = (1 + s) / (N + 2):", bool(np.allclose(Q[0], (1 + reds) / (N_DRAWS + 2))))
    print("forecasts lie in (0, 1):", bool(((Q > 0) & (Q < 1)).all()))

    from math import factorial as f
    from model.stories import STORIES

    def marginal(urns, balls):                              # prod over urns of s! (t - s)! / (t + 1)!
        out = 1.0
        for u in set(urns):
            mine = [b for v, b in zip(urns, balls) if v == u]
            t, s = len(mine), sum(mine)
            out *= f(s) * f(t - s) / f(t + 1)
        return out

    brute = np.array([[marginal(urns, [(h >> i) & 1 for i in range(N_DRAWS)] + [1])
                       / marginal(urns[:N_DRAWS], [(h >> i) & 1 for i in range(N_DRAWS)])
                       for h in range(2 ** N_DRAWS)] for _, _, urns in STORIES])
    print("q = fit(h, red 7) / fit(h) for all stories and records:", bool(np.allclose(Q, brute)))

    if N_DRAWS != 6:
        raise SystemExit
    h = record("GGGGRR")
    checks = {"ORD": 3 / 8, "reset(4)": 3 / 4, "other(5,6)": 1 / 6}  # intro: P(green) 5/8 under ORD, 1/4 after a reset
    print("GGGGRR: ORD 3/8, reset(4) 3/4, other(5,6) 1/6:",
          all(bool(np.isclose(Q[story(n), h], q)) for n, q in checks.items()))
    for rec, names in [("GGGGRR", ["ORD", "reset(4)", "other(5,6)"]),
                       ("GGGRRR", ["ORD", "reset(3)", "pattern(3)", "other(4,6)"])]:
        print(rec)
        for n in names:
            print(f"  {n:11s} q = {float(Q[story(n), record(rec)]):.3f}")
