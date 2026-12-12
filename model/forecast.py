"""
Forecast: q_m(h), the chance that the risky draw N+1 is red (the loss) under story m.

Draw N+1 comes from the urn u the story says. Of the draws seen, n_u came from that
urn and s_u of them were red, so by the Polya rule q_m(h) = (1 + s_u) / (2 + n_u).
Under ORD every draw is from urn 0, so n_u = N and s_u is the number of reds in h.
"""
import jax

from model.stories import REDS, URN, URN_NEXT, Record, Story


@jax.jit
def forecast(m, h):
    """q_m(h): chance draw N+1 is red under story m after record h."""
    same = URN[m] == URN_NEXT[m]
    return (1 + (same * REDS[h]).sum()) / (2 + same.sum())


Q = jax.vmap(lambda m: jax.vmap(lambda h: forecast(m, h))(Record))(Story)   # (stories, records)
