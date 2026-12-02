"""
Forecast: q_m(h), the chance that the risky draw N+1 is red (the loss) under story m.

Draw N+1 comes from the urn the story says. Of the draws seen, t came from that
urn and s of them were red, so by the Polya rule q_m(h) = (1 + s) / (2 + t).
Under ORD, q_d(h) = (1 + s) / (N + 2) with s the reds in h.
"""
import jax
import jax.numpy as np

from model.stories import REDS, URN, URN_NEXT, Record, Story


@jax.jit
def forecast(m, h):
    """q_m(h): chance draw N+1 is red under story m after record h."""
    same = URN[m] == URN_NEXT[m]
    return (1 + (same * REDS[h]).sum()) / (2 + same.sum())


Q = jax.vmap(lambda m: jax.vmap(lambda h: forecast(m, h))(Record))(Story)   # (stories, records)
