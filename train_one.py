"""Train exactly ONE (reward_mode, seed) combination and merge the result into
a persistent checkpoint file. Designed to be called once per run from bash so
that a crash/freeze mid-training only loses the single in-flight run, never
anything already completed. Mirrors the checkpoint to the checkpoints/ folder
after every call so progress survives even a full container reset.
"""
import sys, pickle, time, shutil, os
from train import train

MODE = sys.argv[1]
SEED = int(sys.argv[2])
N_EP = int(sys.argv[3])
CKPT = "robustness_results.pkl"
import os as _os
OUT_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "checkpoints")  # mirror of checkpoints
_os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
if os.path.exists(CKPT):
    with open(CKPT, "rb") as f:
        results = pickle.load(f)
else:
    results = {}
results.setdefault(MODE, {})

if SEED in results[MODE] and results[MODE][SEED].get("n_episodes") == N_EP:
    print(f"[{MODE}] seed {SEED} (n_ep={N_EP}) already done — skipping (resume-safe).")
    sys.exit(0)

r = train(reward_mode=MODE, UA=6.0, seed=SEED, n_episodes=N_EP, verbose=False)
light = {k: v for k, v in r.items() if k != "agent"}
light["n_episodes"] = N_EP
results[MODE][SEED] = light

with open(CKPT, "wb") as f:
    pickle.dump(results, f)
if SEED == 0:
    with open(f"agent_{MODE}_seed0_n{N_EP}.pkl", "wb") as f:
        pickle.dump(r["agent"], f)
    shutil.copy(f"agent_{MODE}_seed0_n{N_EP}.pkl", OUT_DIR)

shutil.copy(CKPT, OUT_DIR)  # persistent mirror — survives container reset

import numpy as np
vf = light["ep_violfrac"]
last_viol = 0
for i, v in enumerate(vf):
    if v > 0.01:
        last_viol = i + 1
print(f"[{MODE}] seed {SEED} (n_ep={N_EP}): last_violation_ep={last_viol}  "
      f"final_maxT={light['ep_maxT'][-1]:.2f}  final_R={light['ep_rewards'][-1]:.2f}  "
      f"elapsed={time.time()-t0:.1f}s  [checkpoint mirrored to outputs]")
