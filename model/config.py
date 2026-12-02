"""
Every setting of the model, in one place.
"""
from fractions import Fraction as F

# ---------------------------------------------------------------- the urn
N_DRAWS = 6                 # draws the listener watches; draw N_DRAWS + 1 is the risky one
# every urn starts with one red and one green ball; a drawn ball goes back with one more of its colour

# ---------------------------------------------------------------- risk
GAIN = 15                   # green ball on draw N+1 pays G
LOSS = 10                   # red ball on draw N+1 costs L
B_NEUTRAL = F(GAIN, GAIN + LOSS)    # risk-neutral threshold b = G/(G+L) = 3/5
B_LOW, B_HIGH = F(3, 10), F(7, 10)  # population: b uniform on [B_LOW, B_HIGH]
N_POP = 400                 # grid points for that population

# ---------------------------------------------------------------- prior
PHI = (1, 1, 1, 1)          # plausibility of (ORD, reset, other, pattern): phi_d, then phi_k

# ---------------------------------------------------------------- listener
ALPHA = float("inf")        # sharpness of adoption (eq. 3): inf = sharp rule (main), 1 = sampler

TIE = 1e-12                 # tolerance for ties: omega r = 1 adopts the story, q = b takes the risk
