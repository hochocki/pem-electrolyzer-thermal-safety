import numpy as np, time, pickle, sys
from env import PEMEnv, T_LIM
from fuzzy_controller import FuzzyController, N_PARAMS
from abc_optimizer import abc_optimize
from evaluate import run_episode

# Training (optimization) seeds/conditions — DIFFERENT from the seed=999 held-out
# eval episode used for every other method in this study. Domain-randomized over
# UA so the controller cannot overfit to a single cooling condition (the failure
# mode found when UA_TRAIN was fixed at 6.0 only: catastrophic distribution-shift
# violations at UA=3.5/2.5). Deliberately does NOT include the harsh UA=2.5
# "severe_cooling" test condition, which stays fully held out for evaluation.
DESIGNS = {
    "DR":     [(10, 6.0), (11, 5.0), (12, 4.0), (13, 3.5), (14, 7.0)],   # domain-randomized design (stored controller fuzzy_best.pkl)
    "single": [(10, 6.0), (11, 6.0), (12, 6.0)],                          # single nominal cooling condition (stored controller abc_state_seed0.pkl)
}
TRAIN_CONDITIONS = list(DESIGNS["DR"])
def set_design(name):
    TRAIN_CONDITIONS[:] = DESIGNS[name]
COST_WEIGHT = 40.0          # weight on mean ReLU(T-Tlim)/10 cost, same units as elsewhere
HARD_CAP = 358.0            # K — any excursion above this is catastrophic, penalize hard
HARD_PENALTY = 200.0


def rollout(flc, seed, UA):
    env = PEMEnv(UA=UA, dt=5.0, episode_time=1200.0, seed=seed, reward_mode="relu")
    res = run_episode(env, flc, is_agent=True)
    mean_cost = np.mean(np.maximum(0.0, res["T"] - T_LIM) / 10.0)
    return res["final_h2"], res["maxT"], res["violation_frac"], mean_cost


def fitness(params):
    flc = FuzzyController(params)
    yields, costs, maxTs = [], [], []
    for s, UA in TRAIN_CONDITIONS:
        y, maxT, vf, c = rollout(flc, s, UA)
        yields.append(y); costs.append(c); maxTs.append(maxT)
    mean_yield = np.mean(yields)
    mean_cost = np.mean(costs)
    worst_maxT = max(maxTs)
    fit = mean_yield - COST_WEIGHT * mean_cost
    if worst_maxT > HARD_CAP:
        fit -= HARD_PENALTY * (worst_maxT - HARD_CAP)
    return fit


if __name__ == "__main__":
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    colony = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    design = sys.argv[4] if len(sys.argv) > 4 else "DR"      # usage: optimize_fuzzy.py [iters] [colony] [seed] [DR|single]
    set_design(design)

    t0 = time.time()
    best_params, best_fit, history, _ = abc_optimize(
        fitness, dim=N_PARAMS, bounds=(-3.0, 3.0), colony_size=colony, limit=15,
        n_iter=n_iter, seed=seed, verbose=True, log_every=10)
    print(f"ABC done in {time.time()-t0:.1f}s  best_fit={best_fit:.4f}")

    flc = FuzzyController(best_params)
    # written under a new name so that the stored controller fuzzy_best.pkl (used by studyB.py) is never overwritten
    with open(f"fuzzy_best_rerun_{design}.pkl", "wb") as f:
        pickle.dump({"params": best_params, "fit": best_fit, "history": history}, f)
    print(f"saved fuzzy_best_rerun_{design}.pkl")
