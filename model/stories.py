"""
Stories: which urn (0 or 1) each of draws 1..N+1 came from, N = N_DRAWS.

Draws 1..N are the record the listener sees; draw N+1 is the risky one, so the
story's urn for that draw decides its forecast. The kinds, with 1 <= c < N,
2 <= j <= c <= N and 1 <= l <= min(3, N/2):

    ORD           every draw from urn 0 (the default d, and the truth)
    reset(c)      a new urn after draw c; draw N+1 from the new urn
    other(j, c)   draws j..c from a second urn; draw N+1 back from urn 0
    pattern(l)    two urns in turns of l draws; draw N+1 continues the turns

With N = 6 that is 1 + 5 + 15 + 3 = 24 stories. A pattern can name the same urns as
an "other" story (at N = 6, pattern(3) and other(4,6) both put draws 4..6 in the
second urn). Such stories are kept as two, with the same fit and forecast but each
with its own kind's prior.

The records studied are every possible record when N is small (2**N of them),
or else a sample drawn from the true urn, or a list given in config.RECORDS.
"""
import jax.numpy as np
import numpy

from model.config import MAX_ALL, N_DRAWS, N_SAMPLE, RECORDS, SEED

KIND_NAMES = ["ORD", "reset", "other", "pattern"]


def _stories():
    """(name, kind, urn of each draw 1..N+1)."""
    draws = range(1, N_DRAWS + 2)
    out = [("ORD", "ORD", [0] * (N_DRAWS + 1))]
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
KIND = np.array([KIND_NAMES.index(kind) for _, kind, _ in STORIES])   # kind of each story
N_VERSIONS = np.bincount(KIND)[KIND]                                  # n_k of each story's kind
URNS = np.array([urns for _, _, urns in STORIES])                     # (stories, N+1) urn of each draw
URN, URN_NEXT = URNS[:, :N_DRAWS], URNS[:, N_DRAWS]                   # draws 1..N, and draw N+1



def check_record(s):
    """Raise unless s is a record: N_DRAWS letters, each R or G."""
    if not isinstance(s, str) or len(s) != N_DRAWS or set(s) - {"R", "G"}:
        raise ValueError(f"a record is {N_DRAWS} letters R or G, got {s!r}")


def _records():
    """The records studied, as strings such as 'GGGGRR', and whether that is every record."""
    if RECORDS is not None:
        if isinstance(RECORDS, str) or not RECORDS:
            raise ValueError("RECORDS must be a non-empty list of records, e.g. ['GGGGRR']")
        for s in RECORDS:
            check_record(s)
        return list(RECORDS), False
    if N_DRAWS <= MAX_ALL:                                    # record i has R at draw j+1 iff bit j of i is 1
        return ["".join("R" if i >> j & 1 else "G" for j in range(N_DRAWS)) for i in range(2 ** N_DRAWS)], True
    rng, out = numpy.random.default_rng(SEED), []
    for _ in range(N_SAMPLE):                                 # the Polya urn, draw by draw
        reds, s = 0, ""
        for i in range(N_DRAWS):
            red = rng.random() < (1 + reds) / (2 + i)
            reds, s = reds + red, s + ("R" if red else "G")
        out.append(s)
    return out, False


RECORD_NAMES, ALL_RECORDS = _records()
Story = np.arange(len(STORIES))
Record = np.arange(len(RECORD_NAMES))
REDS = np.array([[c == "R" for c in s] for s in RECORD_NAMES], dtype=int)   # (records, N) 1 if draw i+1 was red


def story(name):
    """'reset(4)' -> story index."""
    return NAMES.index(name)


def record(s):
    """'GGGGRR' -> its index among the records studied."""
    check_record(s)
    if s not in RECORD_NAMES:
        raise ValueError(f"{s!r} is not one of the {len(RECORD_NAMES)} records studied")
    return RECORD_NAMES.index(s)
