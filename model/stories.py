"""
Stories: which urn (0 or 1) each of draws 1..N+1 came from, N = N_DRAWS.

Draws 1..N are the record the listener sees; draw N+1 is the risky one, so the
story's urn for that draw decides its forecast. The kinds, with 1 <= c < N,
2 <= j <= c <= N and 1 <= l <= 3:

    ORD           every draw from urn 0 (the default d, and the truth)
    reset(c)      a new urn after draw c; draw N+1 from the new urn
    other(j, c)   draws j..c from a second urn; draw N+1 back from urn 0
    pattern(l)    two urns in turns of l draws; draw N+1 continues the turns

With N = 6 that is 1 + 5 + 15 + 3 = 24 stories. Records are integers
0 .. 2**N - 1: bit i is 1 if draw i+1 was red.
"""
import jax.numpy as np

from model.config import N_DRAWS

KINDS = ["ORD", "reset", "other", "pattern"]


def _stories():
    """(name, kind, urn of each draw 1..N+1)."""
    draws = range(1, N_DRAWS + 2)
    out = [("ORD", "ORD", [0 for _ in draws])]
    for c in range(1, N_DRAWS):
        out.append((f"reset({c})", "reset", [0 if d <= c else 1 for d in draws]))
    for j in range(2, N_DRAWS + 1):
        for c in range(j, N_DRAWS + 1):
            out.append((f"other({j},{c})", "other", [1 if j <= d <= c else 0 for d in draws]))
    for l in range(1, min(3, N_DRAWS // 2) + 1):
        out.append((f"pattern({l})", "pattern", [((d - 1) // l) % 2 for d in draws]))
    return out


STORIES = _stories()
NAMES = [name for name, _, _ in STORIES]
KIND = np.array([KINDS.index(kind) for _, kind, _ in STORIES])   # kind of each story
N_VERSIONS = np.bincount(KIND)[KIND]                            # n_k of each story's kind
URN = np.array([urns[:N_DRAWS] for _, _, urns in STORIES])      # (stories, N) urn of draws 1..N
URN_NEXT = np.array([urns[N_DRAWS] for _, _, urns in STORIES])  # (stories,) urn of draw N+1

Story = np.arange(len(STORIES))
Record = np.arange(2 ** N_DRAWS)
REDS = (Record[:, None] >> np.arange(N_DRAWS)) & 1              # (records, N) 1 if draw i+1 was red


def story(name):
    """'reset(4)' -> story index."""
    return NAMES.index(name)


def record(s):
    """'GGGGRR' -> record index."""
    return sum(1 << i for i, c in enumerate(s) if c == "R")
