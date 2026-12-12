import pickle, time, numpy as np
from studyB import *

def pick(R, names):
    return {n: R[n] for n in names}

if __name__ == "__main__":
    R = registry()
    out = {"noise": {}, "step": {}}
    names = [n for n in R if n not in ("Naive MPPT",)]
    # sensor noise on the temperature measurement (sigma in K)
    for nm in names:
        out["noise"][nm] = {}
        for sig in (0.5, 1.0, 2.0):
            for ua in UAS:
                res = []
                for ai, (c, k) in enumerate(R[nm]):
                    nr = np.random.default_rng(7000 + ai)
                    res.append(np.array([run(ua, s, c, k, sigT=sig, nrng=nr) for s in SEEDS]))
                out["noise"][nm][(sig, ua)] = res
        print("noise", nm, flush=True)
    # step change of the cooling coefficient at t = 600 s (step index 120): 6.0 -> 3.5 and 6.0 -> 2.5
    for nm in names:
        out["step"][nm] = {}
        for ua_new in (3.5, 2.5):
            out["step"][nm][ua_new] = [np.array([run(6.0, s, c, k, ua_step=(120, ua_new)) for s in SEEDS]) for c, k in R[nm]]
        print("step", nm, flush=True)
    pickle.dump(out, open("studyB_noise_step.pkl", "wb"))
    # timing of one controller decision (Python/NumPy implementation, single core)
    tim = {}
    obs = np.array([0.7, 0.8, 0.5]); 
    for nm in names:
        c, k = R[nm][0]
        f = (lambda: c.act(obs, noise=0.0)) if k == "agent" else (lambda: c.act(obs, T_actual=340.0))
        for _ in range(200): f()
        t0 = time.perf_counter()
        for _ in range(5000): f()
        tim[nm] = (time.perf_counter() - t0) / 5000 * 1e6
    pickle.dump(tim, open("studyB_timing.pkl", "wb")); print(tim)
