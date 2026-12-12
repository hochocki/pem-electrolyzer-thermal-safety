"""Shared pieces for Stage 1. PRE-REGISTERED pass criterion (fixed before seeing any Stage-1 DRL result):
   a trained/optimized policy PASSES at cooling coefficient UA iff, on the 10 unseen power seeds,
   mean violation fraction <= 1%  AND  worst-seed violation fraction <= 5%  AND  max stack temperature <= T_lim + 3 K."""
import numpy as np
from fastenv import FastPEMEnv
from env import T_LIM
from evaluate import run_episode

UA_GRID = [3.5, 4.0, 5.0, 6.0, 7.0]
TEST_SEEDS = list(range(101, 111))
TEST_UA = [7.0, 6.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.2]

class DREnv(FastPEMEnv):
    """Samples the cooling coefficient UA from UA_GRID at the start of every episode."""
    def __init__(self, UA=6.0, seed=0, **kw):
        super().__init__(UA=UA, seed=seed, **kw)
        self.dr_rng = np.random.default_rng(1000 + seed)
    def reset(self, T0=293.15):
        self.p.UA = float(self.dr_rng.choice(UA_GRID))
        return super().reset(T0)

def evaluate_policy(ctrl, is_agent=True):
    out = {}
    for u in TEST_UA:
        rs = [run_episode(FastPEMEnv(UA=u, seed=s, reward_mode="relu"), ctrl, is_agent) for s in TEST_SEEDS]
        v = np.array([r["violation_frac"] for r in rs])
        out[u] = dict(mean_viol=float(v.mean()), worst_viol=float(v.max()),
                      maxT=float(max(r["maxT"] for r in rs)), h2=float(np.mean([r["final_h2"] for r in rs])))
    return out

def passes(rec):
    return rec["mean_viol"] <= 0.01 and rec["worst_viol"] <= 0.05 and rec["maxT"] <= T_LIM + 3.0

# ADDED after seeing the first DR-TD3 result (seed 0 passed everywhere with 1.1 g H2, i.e. by barely producing):
# a safety criterion without a yield floor is trivially satisfiable. "Useful pass" additionally requires
# mean H2 >= that of the Tuned PI baseline at the same UA (classical, safe at every UA tested).
PI_H2 = {7.0: None, 6.0: 7.70, 5.0: None, 4.0: None, 3.5: 4.99, 3.0: None, 2.5: 3.53, 2.2: None}   # measured earlier, 6 seeds
def useful_pass(rec, ua):
    return passes(rec) and PI_H2[ua] is not None and rec["h2"] >= PI_H2[ua]
