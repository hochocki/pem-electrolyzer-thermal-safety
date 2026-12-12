import pickle, glob, os, numpy as np
from fastenv import FastPEMEnv
from env import T_LIM
from baselines import NaiveMPPT, TunedPI
from fuzzy_controller import FuzzyController
from pi_abc import make_pi

T_AMB = 293.15
SEEDS = list(range(301, 321))           # N = 20 unseen power-profile seeds
UAS = [6.0, 3.5, 2.5]

def run(ua, seed, ctrl, kind, sigT=0.0, ua_step=None, nrng=None):
    env = FastPEMEnv(UA=ua, seed=seed, reward_mode="relu")
    obs = env.reset()
    if hasattr(ctrl, "reset"): ctrl.reset()
    Th, h2 = [], 0.0
    for k in range(env.n_steps):
        if ua_step is not None and k == ua_step[0]: env.p.UA = ua_step[1]
        Tm = env.T + (sigT * nrng.normal() if sigT > 0 else 0.0)
        o = obs.copy(); o[1] = (Tm - T_AMB) / (T_LIM - T_AMB)
        a = ctrl.act(o, noise=0.0) if kind == "agent" else ctrl.act(o, T_actual=Tm)
        obs, r, done, info = env.step(a)
        Th.append(info["T"]); h2 += info["h2rate"] * env.dt
    Th = np.array(Th)
    return h2, float(np.mean(Th > T_LIM)), float(Th.max())

class NaiveWrap(NaiveMPPT):
    def act(self, obs, T_actual=None, noise=0.0): return 1.0

def registry():
    R = {}   # name -> list of (ctrl, kind)
    R["Naive MPPT"] = [(NaiveWrap(), "pi")]
    R["PI (original)"] = [(TunedPI(), "pi")]
    for f, nm in [("pi_abc_single_s0.pkl", "PI-ABC (single-UA)"), ("pi_abc_DR_s1.pkl", "PI-ABC (domain-rand.)")]:
        if os.path.exists(f):
            R[nm] = [(make_pi(pickle.load(open(f, "rb"))["params"]), "pi")]
    for mode, nm in [("relu", "DRL-ReLU"), ("linear", "DRL-Linear"), ("barrier", "DRL-Barrier")]:
        L = [(pickle.load(open(f"agent_{mode}_seed0_n400.pkl", "rb")), "agent")]
        for s in (1, 2):
            f = f"agent_{mode}_seed{s}_fast.pkl"
            if os.path.exists(f): L.append((pickle.load(open(f, "rb"))["agent"], "agent"))
        R[nm] = L
    R["DRL-Lagrangian"] = [(pickle.load(open(f"agent_lagrangian_seed{s}.pkl", "rb")), "agent") for s in range(5)]
    S1 = pickle.load(open("stage1_drl_results.pkl", "rb"))
    R["DRL-ReLU + DR training"] = [(S1[("TD3-ReLU+DR", s)]["agent"], "agent") for s in range(3)]
    R["DRL-Lagrangian + DR training"] = [(S1[("TD3-Lagrangian+DR", s)]["agent"], "agent") for s in range(3)]
    R["Fuzzy-ABC (single-UA)"] = [(FuzzyController(pickle.load(open("abc_state_seed0.pkl", "rb"))["best_params"]), "agent")]
    R["Fuzzy-ABC (domain-rand.)"] = [(FuzzyController(pickle.load(open("fuzzy_best.pkl", "rb"))["params"]), "agent")]
    return R

def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    m = rng.choice(x, size=(n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

if __name__ == "__main__":
    import sys
    R = registry(); out = {}
    for nm, L in R.items():
        out[nm] = {}
        for ua in UAS:
            out[nm][ua] = [np.array([run(ua, s, c, k) for s in SEEDS]) for c, k in L]   # each: (N,3) h2,viol,maxT
        print(nm, "done", flush=True)
    pickle.dump(out, open("studyB_base.pkl", "wb"))
