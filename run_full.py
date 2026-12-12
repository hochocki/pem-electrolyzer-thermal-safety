import numpy as np, time, pickle, sys
from train import train

t0 = time.time()
N_SEEDS = 5
N_EP = 250
modes = ["relu", "linear", "barrier"]
results = {m: {} for m in modes}

for mode in modes:
    for seed in range(N_SEEDS):
        r = train(reward_mode=mode, UA=6.0, seed=seed, n_episodes=N_EP, verbose=False)
        light = {k: v for k, v in r.items() if k != "agent"}
        results[mode][seed] = light
        if seed == 0:
            with open(f"agent_{mode}_seed0.pkl", "wb") as f:
                pickle.dump(r["agent"], f)
        print(f"[{mode}] seed {seed}: converged_ep={r['converged_ep']}  "
              f"final_R={r['ep_rewards'][-1]:.2f}  final_maxT={r['ep_maxT'][-1]:.2f}  "
              f"mean_violfrac_last20={np.mean(r['ep_violfrac'][-20:]):.4f}  "
              f"t_elapsed={time.time()-t0:.1f}s", flush=True)
        with open("results_all.pkl", "wb") as f:
            pickle.dump(results, f)

print("TOTAL TIME", time.time() - t0, "s", flush=True)
