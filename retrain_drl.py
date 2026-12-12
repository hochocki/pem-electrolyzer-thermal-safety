import sys, pickle, time
import train
from fastenv import FastPEMEnv
train.PEMEnv = FastPEMEnv
for mode in ("relu", "linear", "barrier"):
    for seed in (1, 2):
        t0 = time.time()
        r = train.train(reward_mode=mode, UA=6.0, seed=seed, n_episodes=400, w1=1.0, w2=30.0)
        pickle.dump(dict(agent=r["agent"], ep_maxT=r["ep_maxT"], ep_violfrac=r["ep_violfrac"]), open(f"agent_{mode}_seed{seed}_fast.pkl", "wb"))
        print(mode, seed, f"{time.time()-t0:.0f}s", "lastviol_maxT", round(sum(r["ep_maxT"][-20:])/20,2), flush=True)
