"""
Every setting of the model, in one place to work from to build model
"""

from fractions import Fraction as F

# ---------------------------------------------------------------- the urn parameters
N_DRAWS = 6                 # draws the listener watches; draw N_DRAWS + 1 is the risky one
RED0, GREEN0 = 1, 1         # starting dist of every urn starts with one of each
ADD_BACK = 1                # a drawn ball goes back with this many more of its colour

# ---------------------------------------------------------------- the risk parameters
GAIN = 15                   # green ball on draw 7 pays G
LOSS = 10                   # red ball on draw 7 costs L
B_NEUTRAL = F(GAIN, GAIN + LOSS)    # risk-neutral threshold b = G/(G+L) = 3/5
B_LOW, B_HIGH = F(3, 10), F(7, 10)  # b uniform on [B_LOW, B_HIGH] when averaging over listeners

# ---------------------------------------------------------------- the prior parameters
PHI_D = 1 / 4               # phi_d: plausibility of the default "nothing changed" (ORD)
PHI_K = (1 / 4, 1 / 4, 1 / 4)   # phi_k for (reset, other, pattern); assume phi_d + sum phi_k = 1
W = 1                       # support weight w of a version that is not stated (v_k = j_k + w (n_k - j_k))
W_K = 1                     # support weight w_K of a kind that is not shown (enters Z only)
SHOWN = "full_list"         # what the listener is shown: a preset in stories.SHOWN_AS ("full_list", "kinds_only", "bare_note")

# ---------------------------------------------------------------- the listener's rule parameters
ALPHA_SAMPLER = 1               # graded rule with alpha = 1: adopt with the posterior probability
ALPHA_SHARP = float("inf")      # alpha -> infinity: adopt iff omega * r >= 1 (ties go to the story)