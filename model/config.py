"""
Every setting of the model, in one place.
"""
import numpy as np

# ---------------------------------------------------------------- the urn
N_DRAWS = 6                 # draws the listener watches; draw N_DRAWS + 1 is the risky one
# every urn starts with one red and one green ball; a drawn ball goes back with one more of its colour

# ---------------------------------------------------------------- risk
B_LOW, B_HIGH = 0.3, 0.7    # population: b uniform on [B_LOW, B_HIGH]
N_POP = 400                 # grid points for that population
B_POP = B_LOW + (np.arange(N_POP) + 0.5) * (B_HIGH - B_LOW) / N_POP   # the population's b's (midpoints)

TIE = 1e-12                 # tolerance for ties: omega r = 1 adopts the story, q = b draws
