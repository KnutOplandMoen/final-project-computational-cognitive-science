"""
Shared by the experiments: where outputs go, the omega grid, the advisor run over
the b population, and how a result is averaged over people and records.
"""
from fractions import Fraction
from pathlib import Path

import numpy as np

from model.advisor import advise
from model.config import B_POP
from model.decision import RULES as RULE_SPECS
from model.fit import FIT, WEIGHT
from model.prior import same_odds

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

RULES = list(RULE_SPECS)                                        # the three listeners: sharp, sampler, averager
OMEGA_RANGE = (0.01, 10)
MARKED = (1.0, 0.2)                                             # the omegas to be quoted (1 and 1/5)
PRO_DRAW, PRO_PASS = 1.0, 0.0                                   # advisor targets t: aim at drawing / passing on every record

RECORD_WEIGHT = np.asarray(WEIGHT)                              # chance of each record under the ordinary urn
FIT_RATIO = np.asarray(FIT[1:] / FIT[0])                        # fit of every story on every record (excluding the ordinary story)


def thresholds():
    """Every omega = 1/r in range: where the sharp selector's adoption changes (eq. 6).

    The fits are ratios of factorials, so each r is read back as an exact fraction. Then 1/r
    is the nearest float to the true threshold (omega r = 1 to ~1e-16, well within TIE), and
    equal r's of different stories and records become one threshold."""
    lo, hi = OMEGA_RANGE
    in_range = FIT_RATIO[(FIT_RATIO > 1 / hi) & (FIT_RATIO < 1 / lo)]
    exact = {Fraction(float(r)).limit_denominator(10 ** 6) for r in in_range}
    return np.array(sorted(float(1 / r) for r in exact))


def omega_grid(n=600):
    """Dense log grid over OMEGA_RANGE, plus the sharp rule's thresholds (so its steps fall
    exactly on grid points) and the omegas in MARKED."""
    grid = np.geomspace(*OMEGA_RANGE, n)
    return np.unique(np.concatenate([grid, thresholds(), MARKED]))


def at_omega(df, omegas):
    """The rows of df at the given omegas (the closest grid point to each)."""
    return df.loc[[(df.omega - omega).abs().idxmin() for omega in np.atleast_1d(omegas)]]


def advise_population(omega, t, rule):
    """The advisor with target t, prior odds omega on every story, for each person b in B_POP:
    (story sent, P(draw)), each of shape (b, records)."""
    m, p = advise(same_odds(omega), t, B_POP, rule)
    return np.asarray(m), np.asarray(p)


def mean_over_people(p):
    """Mean over the b population, then over records by their chance under the ordinary urn."""
    return float((np.asarray(p).mean(axis=0) * RECORD_WEIGHT).sum())


def as_fraction(x):
    """0.2 -> '1/5', for labels."""
    return str(Fraction(float(x)).limit_denominator(1000))


def save_csv(df, name):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    df.to_csv(path, index=False)
    return path
