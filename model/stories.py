"""
Stories: which urn (0 or 1) each of draws 1..N+1 came from, N = N_DRAWS.

Draws 1..N are the record the listener sees; draw N+1 is the risky one, so the
story's urn for that draw decides its forecast. The stories, with 1 <= c < N,
2 <= j <= c <= N and 1 <= l <= min(3, N/2):

    ORD           every draw from urn 0 (the default d, and the truth)
    reset(c)      a new urn after draw c; draw N+1 from the new urn
    other(j, c)   draws j..c from a second urn; draw N+1 back from urn 0
    pattern(l)    two urns in turns of l draws; draw N+1 continues the turns

With N = 6 that is ORD and 5 + 15 + 3 = 23 stories. A pattern can name the same urns
as an "other" story (at N = 6, pattern(3) and other(4,6) both put draws 4..6 in the
second urn); such stories are kept as two, with the same fit and forecast.

The records studied are every possible record (2**N of them).
"""
import jax.numpy as np

from model.config import N_DRAWS


def _stories():
    """(name, urn of each draw 1..N+1)."""
    draws = range(1, N_DRAWS + 2)
    out = [("ORD", [0] * (N_DRAWS + 1))]
    for c in range(1, N_DRAWS): #Reset story
        out.append((f"reset({c})", [0 if d <= c else 1 for d in draws]))
    for j in range(2, N_DRAWS + 1): # Other urn between j, k story
        for c in range(j, N_DRAWS + 1):
            out.append((f"other({j},{c})", [1 if j <= d <= c else 0 for d in draws]))
    for l in range(1, min(3, N_DRAWS // 2) + 1): # Pattern story
        out.append((f"pattern({l})", [((d - 1) // l) % 2 for d in draws]))
    return out


STORIES = _stories() #Gives draws 1..N+1 for each story in (name, urns) format
NAMES = [name for name, _ in STORIES] # List of story names
URNS = np.array([urns for _, urns in STORIES]) # (stories, N+1) urn of each draw
URN, URN_NEXT = URNS[:, :N_DRAWS], URNS[:, N_DRAWS] # draws 1..N, and draw N+1

def _records(): 
    """Every record of N_DRAWS draws: record i has R at draw j+1 iff bit j of i is 1."""
    names = []
    for i in range(2 ** N_DRAWS):
        letters = []
        for j in range(N_DRAWS):
            if (i >> j) & 1:
                letters.append("R")
            else:
                letters.append("G")
        names.append("".join(letters))
    return names


RECORD_NAMES = _records() # List of all possible records of N_DRAWS draws
Story = np.arange(len(STORIES)) 
Record = np.arange(len(RECORD_NAMES))
REDS = np.array([[c == "R" for c in s] for s in RECORD_NAMES], dtype=int)   # (records, N) 1 if draw i+1 was red


def story(name):
    """'reset(4)' -> story index."""
    return NAMES.index(name)


def record(s):
    """'GGGGRR' -> record index."""
    return RECORD_NAMES.index(s)
