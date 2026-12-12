"""ABC tuning of the PI baseline with the SAME fitness (Eq. 8), ABC budget and conditions as the fuzzy controller."""
import sys, pickle, time, numpy as np
from fastenv import FastPEMEnv
from env import T_LIM
from abc_optimizer import abc_optimize
from evaluate import run_episode
from baselines import TunedPI

W, CAP, PEN = 40.0, 358.0, 200.0
COND = {"DR": [(10, 6.0), (11, 5.0), (12, 4.0), (13, 3.5), (14, 7.0)],
        "single": [(10, 6.0), (11, 6.0), (12, 6.0)]}
def decode(x):
    u = (np.clip(np.asarray(x), -3, 3) + 3.0) / 6.0
    return dict(Kp=1.0*u[0], Ki=0.1*u[1], T_setpoint=330.0 + 23.0*u[2])
def make_pi(x): return TunedPI(**decode(x))
def fitness_factory(conds):
    def f(x):
        pi = make_pi(x); ys, cs, ms = [], [], []
        for s, ua in conds:
            r = run_episode(FastPEMEnv(UA=ua, seed=s, reward_mode="relu"), pi, False)
            ys.append(r["final_h2"]); cs.append(np.mean(np.maximum(0, r["T"]-T_LIM)/10.0)); ms.append(r["maxT"])
        fit = np.mean(ys) - W*np.mean(cs)
        if max(ms) > CAP: fit -= PEN*(max(ms)-CAP)
        return fit
    return f
if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2]); iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    t0 = time.time()
    best, fit, hist, _ = abc_optimize(fitness_factory(COND[kind]), dim=3, bounds=(-3, 3), colony_size=30,
                                      limit=15, n_iter=iters, seed=seed)
    out = dict(params=best, fit=fit, hist=hist, decoded=decode(best), secs=time.time()-t0, kind=kind, seed=seed)
    pickle.dump(out, open(f"pi_abc_{kind}_s{seed}.pkl", "wb"))
    print(kind, seed, "fit", round(fit,4), decode(best), f"{time.time()-t0:.0f}s", flush=True)
