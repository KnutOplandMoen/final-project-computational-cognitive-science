"""
Advisor: sees the record, knows the listener's rule, prior and b, and is given a
target t. It aims at the choice a person with threshold t makes on the default's
forecast: take the risk iff q_d <= t (t = 1 always pro-take, t = 0 always pro-pass).
It sends the story that most raises the chance the listener makes that choice, and
stays silent (story 0) if the listener makes it already or no story raises the chance.
"""
import jax.numpy as np

from model.config import ALPHA, TIE
from model.decision import p_take
from model.forecast import Q
from model.stories import Story


def advise(omega, t, b, rule="selector", alpha=ALPHA):
    """For each b and record: the story sent, and the chance the listener then takes the risk."""
    P = p_take(omega, b, rule, alpha)                           # (b's, story sent, record)
    hit = np.where(Q[0] <= t + TIE, P, 1 - P)                   # chance of the aimed choice
    m = (hit + TIE * (Story == 0)[:, None]).argmax(axis=-2)     # silence wins ties
    return m, np.take_along_axis(P, m[..., None, :], axis=-2)[..., 0, :]
