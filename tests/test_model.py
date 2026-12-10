"""
Checks of the claims the paper and the code comments make about the model.

Run from the repo root:  python -m pytest tests
"""
import numpy as np

from model.config import B_POP, TIE
from model.decision import p_draw
from model.fit import FIT
from model.forecast import Q
from model.helper import notes
from model.listener import listener
from model.prior import same_odds
from model.stories import record, story
from workflow.common import FIT_RATIO, PRO_DRAW, PRO_PASS, RULES, advise_population, thresholds

H, M = record("GGGGRR"), story("reset(4)")
B = np.linspace(0.3, 0.7, 41)


def test_running_example():
    """GGGGRR with reset(4) (paper, Figure 1): r = 7, q_d = 3/8, q_m = 3/4, and a sampler at
    omega = 1/5 adopts the story with chance 7/12, computed in float64."""
    assert np.isclose(FIT[M, H] / FIT[0, H], 7, rtol=1e-12)
    assert np.isclose(Q[0, H], 3 / 8) and np.isclose(Q[M, H], 3 / 4)
    assert abs(listener(1.0, same_odds(0.2))[M, H] - 7 / 12) < 1e-14


def test_silence_is_the_same_for_every_rule():
    """Note 0 is silence: the listener keeps the default, whatever the rule."""
    silent = [np.asarray(p_draw(same_odds(0.2), B, rule))[:, 0] for rule in RULES]
    assert all(np.array_equal(silent[0], other) for other in silent[1:])


def test_sharp_rule_adopts_at_its_thresholds():
    """At omega = 1/r the posterior odds are 1, and ties go to the story (S&S: adopt iff r >= 1)."""
    for omega in thresholds():
        adopted = np.asarray(listener(float("inf"), same_odds(omega)))[1:]
        tied = np.abs(omega * FIT_RATIO - 1) < 1e-9
        assert tied.any() and (adopted[tied] == 1).all(), omega


def test_advisor_never_pushes_the_wrong_way():
    """A pro-draw advisor never lowers P(draw) below the no-note choice; a pro-pass one never raises it."""
    silent = np.asarray(p_draw(same_odds(0.2), B_POP, "sampler"))[:, 0]
    _, up = advise_population(0.2, PRO_DRAW, "sampler")
    _, down = advise_population(0.2, PRO_PASS, "sampler")
    assert (up >= silent - 1e-12).all() and (down <= silent + 1e-12).all()


def test_helpful_advisor_sends_only_best_notes():
    """The helpful advisor's notes are best ones: its chance of the right choice is the best over
    all notes, so at least that of the true story (honest) and of silence."""
    b = 0.5
    draws = np.asarray(p_draw(same_odds(0.2), b, "sampler"))                 # (note, h)
    sent = np.asarray(notes(same_odds(0.2), b, "sampler"))                   # (s, h, note)
    draw_is_right = np.asarray(Q)[:, :, None] <= b + TIE                      # (s, h, 1)
    right_after = np.where(draw_is_right, draws.T[None], 1 - draws.T[None])  # (s, h, note)
    helped = (sent * right_after).sum(-1)
    assert np.allclose(helped, right_after.max(-1), atol=1e-12)
