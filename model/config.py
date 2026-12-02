"""
Every setting of the model, in one place.
"""
# ---------------------------------------------------------------- the urn
N_DRAWS = 6                 # draws the listener watches; draw N_DRAWS + 1 is the risky one
# every urn starts with one red and one green ball; a drawn ball goes back with one more of its colour

# ---------------------------------------------------------------- records studied
RECORDS = None              # a list such as ["GGGGRR", ...], or None: every record if N_DRAWS <= MAX_ALL,
MAX_ALL = 10                #   else N_SAMPLE records drawn from the true urn (ORD) with SEED
N_SAMPLE = 30
SEED = 0

# ---------------------------------------------------------------- risk
GAIN = 15                   # green ball on draw N+1 pays G
LOSS = 10                   # red ball on draw N+1 costs L
B_NEUTRAL = GAIN / (GAIN + LOSS)    # risk-neutral threshold b = G / (G + L)
B_LOW, B_HIGH = 0.3, 0.7    # population: b uniform on [B_LOW, B_HIGH]
N_POP = 400                 # grid points for that population

# ---------------------------------------------------------------- prior
PHI = (1, 1, 1, 1)          # plausibility of each kind, in the order of stories.KIND_NAMES: phi_d, then phi_k
W = 1                       # weight of a kind's untold versions: v_k = 1 + w (n_k - 1); 1 = all, 0 = only the named one

# ---------------------------------------------------------------- listener
RULE = "sharp"              # how belief turns into a choice: "sharp" (main), "sampler" or "averager"

TIE = 1e-12                 # tolerance for ties: omega r = 1 adopts the story, q = b takes the risk
