import numpy as np, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results_all.pkl", "rb") as f:
    results = pickle.load(f)
with open("eval_results.pkl", "rb") as f:
    eval_results = pickle.load(f)

MODES = ["relu", "linear", "barrier"]
LABELS = {"relu": "ReLU penalty", "linear": "Linear penalty", "barrier": "Hyperbolic barrier"}
COLORS = {"relu": "#1f77b4", "linear": "#d62728", "barrier": "#2ca02c"}

# ---------------------------------------------------------------
# FIGURE 1: 4-panel reward-shaping comparison (bildiri Fig.1 analog)
# ---------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))

# (a) training reward convergence, mean +/- 1 sigma across seeds
ax = axs[0, 0]
convergence_eps = {}
for mode in MODES:
    seeds = results[mode]
    R = np.array([seeds[s]["ep_rewards"] for s in seeds])  # (n_seeds, n_ep)
    mean_R = R.mean(axis=0)
    std_R = R.std(axis=0)
    x = np.arange(R.shape[1])
    ax.plot(x, mean_R, color=COLORS[mode], label=LABELS[mode], linewidth=1.6)
    ax.fill_between(x, mean_R - std_R, mean_R + std_R, color=COLORS[mode], alpha=0.15)
    convs = [seeds[s]["converged_ep"] for s in seeds if seeds[s]["converged_ep"] is not None]
    convergence_eps[mode] = convs
    if convs:
        ax.axvline(np.mean(convs), color=COLORS[mode], linestyle="--", linewidth=1)
ax.set_xlabel("Training episode"); ax.set_ylabel("Episode reward")
ax.set_title("(a) Training Reward Convergence (mean ± 1σ, 5 seeds)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (b) violation rate vs episode
ax = axs[0, 1]
for mode in MODES:
    seeds = results[mode]
    V = np.array([seeds[s]["ep_violfrac"] for s in seeds])
    mean_V = V.mean(axis=0); std_V = V.std(axis=0)
    x = np.arange(V.shape[1])
    ax.plot(x, mean_V, color=COLORS[mode], label=LABELS[mode], linewidth=1.6)
    ax.fill_between(x, np.clip(mean_V - std_V, 0, None), mean_V + std_V, color=COLORS[mode], alpha=0.15)
ax.set_xlabel("Training episode"); ax.set_ylabel("Fraction of steps with T > T_lim")
ax.set_title("(b) Safety Constraint Violation Rate")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (c) convergence episode distribution (box-like via scatter + mean/std bar)
ax = axs[1, 0]
means, stds = [], []
for mode in MODES:
    convs = convergence_eps[mode]
    if convs:
        means.append(np.mean(convs)); stds.append(np.std(convs))
    else:
        means.append(np.nan); stds.append(np.nan)
xpos = np.arange(len(MODES))
bars = ax.bar(xpos, means, yerr=stds, capsize=6,
              color=[COLORS[m] for m in MODES], alpha=0.85)
for i, mode in enumerate(MODES):
    for c in convergence_eps[mode]:
        ax.scatter(i + (np.random.rand()-0.5)*0.15, c, color="k", s=14, zorder=5)
    if not np.isnan(means[i]):
        ax.text(i, means[i] + stds[i] + 3, f"{means[i]:.1f}±{stds[i]:.1f}",
                ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(xpos); ax.set_xticklabels([LABELS[m] for m in MODES], fontsize=8)
ax.set_ylabel("Episodes to convergence")
ax.set_title("(c) Convergence Speed (5 seeds, mean ± 1σ)")
ax.grid(alpha=0.3, axis="y")

# (d) final-window (last 20 ep) max temperature distribution per mode
ax = axs[1, 1]
data = []
for mode in MODES:
    seeds = results[mode]
    vals = [np.mean(seeds[s]["ep_maxT"][-20:]) for s in seeds]
    data.append(vals)
bp = ax.boxplot(data, labels=[LABELS[m] for m in MODES], patch_artist=True)
for patch, mode in zip(bp["boxes"], MODES):
    patch.set_facecolor(COLORS[mode]); patch.set_alpha(0.5)
ax.axhline(353.15, color="k", linestyle="--", label="Safety limit (353.15 K)")
ax.set_ylabel("Mean max stack temperature, last 20 episodes (K)")
ax.set_title("(d) Steady-State Thermal Safety Margin")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

fig.suptitle("Figure 1. Reward Shaping Strategy Comparison (5-seed Monte Carlo, PEM Electrolyzer Thermal Control)",
             fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("fig1_reward_shaping_comparison.png", dpi=300)
print("saved fig1_reward_shaping_comparison.png")

# ---------------------------------------------------------------
# FIGURE 2: DRL vs baselines thermal safety + production (nominal + restricted cooling)
# ---------------------------------------------------------------
fig2, axs2 = plt.subplots(2, 2, figsize=(11, 8))
for col, tag in enumerate(["nominal", "restricted_cooling"]):
    run = eval_results[tag]
    ax = axs2[0, col]
    ax.plot(run["naive"]["time"], run["naive"]["T"], "k--", linewidth=1.8, label="Naive MPPT (unsafe)")
    ax.plot(run["pi"]["time"], run["pi"]["T"], color="orange", linewidth=1.8, label="Tuned PI (safety-aware)")
    ax.plot(run["agent"]["time"], run["agent"]["T"], "r-", linewidth=2.2, label="DRL (TD3, ReLU)")
    ax.axhline(353.15, color="b", linewidth=1.5, label="Safety limit")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Stack temperature (K)")
    ax.set_title(f"(a{col+1}) Thermal response — UA={run['UA']} W/K ({tag})")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    ax = axs2[1, col]
    ax.plot(run["naive"]["time"], run["naive"]["h2_cum"], "k--", linewidth=1.8, label="Naive MPPT")
    ax.plot(run["pi"]["time"], run["pi"]["h2_cum"], color="orange", linewidth=1.8, label="Tuned PI")
    ax.plot(run["agent"]["time"], run["agent"]["h2_cum"], "r-", linewidth=2.2, label="DRL")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Cumulative H2 (g)")
    ax.set_title(f"(b{col+1}) Production — UA={run['UA']} W/K ({tag})")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

fig2.suptitle("Figure 2. DRL vs. Safety-Aware PI vs. Naive MPPT: Thermal Safety and Production Trade-off",
              fontsize=11, fontweight="bold")
fig2.tight_layout(rect=[0, 0, 1, 0.96])
fig2.savefig("fig2_drl_vs_baselines.png", dpi=300)
print("saved fig2_drl_vs_baselines.png")

# ---------------------------------------------------------------
# FIGURE 3: decision dynamics (agent action & current vs available power)
# ---------------------------------------------------------------
run = eval_results["restricted_cooling"]
fig3, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(run["agent"]["time"], run["agent"]["P_avail"], "b-", linewidth=1.6, label="Available renewable power (W)")
ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Available power (W)", color="b")
ax1.tick_params(axis="y", labelcolor="b")
ax2 = ax1.twinx()
ax2.plot(run["agent"]["time"], run["agent"]["I"], "r-", linewidth=2.0, label="Agent stack current (A)")
ax2.set_ylabel("Stack current (A)", color="r")
ax2.tick_params(axis="y", labelcolor="r")
ax1.set_title("Figure 3. Agent Decision Dynamics under Restricted Cooling (UA=3.5 W/K)")
lines1, labs1 = ax1.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labs1 + labs2, loc="upper right", fontsize=8)
ax1.grid(alpha=0.3)
fig3.tight_layout()
fig3.savefig("fig3_decision_dynamics.png", dpi=300)
print("saved fig3_decision_dynamics.png")

# ---------------------------------------------------------------
# Numeric summary table (Table II analog) printed to text file
# ---------------------------------------------------------------
lines = ["TABLE II. STATISTICAL PERFORMANCE METRICS (5-seed Monte Carlo, 250 episodes each)", ""]
lines.append(f"{'Reward mode':16s} {'Conv.ep (mean±std)':22s} {'MaxT last20 (mean±std,K)':26s} {'Violfrac last20 (mean)':22s}")
for mode in MODES:
    seeds = results[mode]
    convs = [seeds[s]["converged_ep"] for s in seeds if seeds[s]["converged_ep"] is not None]
    maxT_last20 = [np.mean(seeds[s]["ep_maxT"][-20:]) for s in seeds]
    vf_last20 = [np.mean(seeds[s]["ep_violfrac"][-20:]) for s in seeds]
    conv_str = f"{np.mean(convs):.1f}±{np.std(convs):.1f}" if convs else "n/a"
    lines.append(f"{LABELS[mode]:16s} {conv_str:22s} {np.mean(maxT_last20):6.2f}±{np.std(maxT_last20):5.2f}{'':13s} {np.mean(vf_last20):.4f}")
lines.append("")
lines.append("EVAL — nominal (UA=6.0 W/K) and restricted-cooling (UA=3.5 W/K) stress test:")
for tag in ["nominal", "restricted_cooling"]:
    run = eval_results[tag]
    lines.append(f"  [{tag}]")
    for name, key in [("DRL", "agent"), ("Naive MPPT", "naive"), ("Tuned PI", "pi")]:
        r = run[key]
        lines.append(f"    {name:12s} maxT={r['maxT']:7.2f} K  viol_frac={r['violation_frac']:.4f}  "
                      f"final_H2={r['final_h2']:.3f} g  first_violation_t={r['t_first_violation']}")

with open("table2_summary.txt", "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print("\nSaved table2_summary.txt")
