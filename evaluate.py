"""
Evaluate a trained TD3 agent against two honest baselines:
  - NaiveMPPT   : thermally-blind, draws 100% of available renewable power
  - TunedPI     : genuine PI controller with temperature feedback + anti-windup
Produces time-series arrays for plotting and a summary table.
"""
import numpy as np, pickle
from env import PEMEnv, T_LIM
from baselines import NaiveMPPT, TunedPI


def run_episode(env, controller, is_agent=False):
    obs = env.reset()
    if hasattr(controller, "reset"):
        controller.reset()
    T_hist, I_hist, h2_hist, Pavail_hist, action_hist = [], [], [], [], []
    t0_viol = None
    for k in range(env.n_steps):
        if is_agent:
            a = controller.act(obs, noise=0.0)
        else:
            a = controller.act(obs, T_actual=env.T)
        obs, r, done, info = env.step(a)
        T_hist.append(info["T"])
        I_hist.append(info["I"])
        h2_hist.append(info["h2rate"])
        Pavail_hist.append(info["P_avail"])
        action_hist.append(a)
        if info["violation"] and t0_viol is None:
            t0_viol = k * env.dt
    T_hist = np.array(T_hist)
    h2_cum = np.cumsum(np.array(h2_hist)) * env.dt  # g
    time_axis = np.arange(env.n_steps) * env.dt
    return {
        "time": time_axis, "T": T_hist, "I": np.array(I_hist),
        "h2_cum": h2_cum, "P_avail": np.array(Pavail_hist),
        "action": np.array(action_hist),
        "maxT": T_hist.max(), "t_first_violation": t0_viol,
        "violation_frac": np.mean(T_hist > T_LIM),
        "final_h2": h2_cum[-1],
    }


if __name__ == "__main__":
    UA_EVAL = 6.0          # same physics as training (in-distribution)
    UA_STRESS = 3.5        # harsher cooling-degradation stress test (generalization)

    with open("agent_relu_seed0.pkl", "rb") as f:
        agent = pickle.load(f)

    summary_lines = []
    all_runs = {}
    for tag, UA in [("nominal", UA_EVAL), ("restricted_cooling", UA_STRESS)]:
        env = PEMEnv(UA=UA, dt=5.0, episode_time=1200.0, seed=999, reward_mode="relu")
        res_agent = run_episode(env, agent, is_agent=True)

        env2 = PEMEnv(UA=UA, dt=5.0, episode_time=1200.0, seed=999, reward_mode="relu")
        res_naive = run_episode(env2, NaiveMPPT())

        env3 = PEMEnv(UA=UA, dt=5.0, episode_time=1200.0, seed=999, reward_mode="relu")
        res_pi = run_episode(env3, TunedPI())

        all_runs[tag] = {"agent": res_agent, "naive": res_naive, "pi": res_pi, "UA": UA}

        for name, res in [("DRL (TD3, ReLU penalty)", res_agent),
                           ("Naive MPPT (unsafe baseline)", res_naive),
                           ("Tuned PI (safety-aware baseline)", res_pi)]:
            line = (f"[{tag:20s}] {name:34s} maxT={res['maxT']:7.2f} K  "
                    f"first_violation={res['t_first_violation']}  "
                    f"viol_frac={res['violation_frac']:.4f}  "
                    f"final_H2={res['final_h2']:.3f} g")
            print(line)
            summary_lines.append(line)

    with open("eval_results.pkl", "wb") as f:
        pickle.dump(all_runs, f)
    with open("eval_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))
    print("Saved eval_results.pkl and eval_summary.txt")
