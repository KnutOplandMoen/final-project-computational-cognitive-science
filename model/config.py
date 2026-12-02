"""
Every setting of the model, in one place.
"""
from fractions import Fraction as F

# ---------------------------------------------------------------- the urn
N_DRAWS = 6                 # draws the listener watches; draw N_DRAWS + 1 is the risky one
# every urn starts with one red and one green ball; a drawn ball goes back with one more of its colour

# ---------------------------------------------------------------- risk
GAIN = 15                   # green ball on draw 7 pays G
LOSS = 10                   # red ball on draw 7 costs L
B_NEUTRAL = F(GAIN, GAIN + LOSS)    # risk-neutral threshold b = G/(G+L) = 3/5
B_LOW, B_HIGH = F(3, 10), F(7, 10)  # b uniform on [B_LOW, B_HIGH] when averaging over listeners

# ---------------------------------------------------------------- prior
PHI = (1 / 4, 1 / 4, 1 / 4, 1 / 4)  # plausibility of each kind (ORD, reset, other, pattern): phi_d, then phi_k
W = 1                       # weight of a version that is not shown: v_k = j_k + w (n_k - j_k)
SHOWN = "full_list"         # what the listener is shown: a preset in stories.SHOWN_AS

# ---------------------------------------------------------------- listener
ALPHA = 1                   # sharpness of adoption: 1 = sampler, float("inf") = sharp rule
