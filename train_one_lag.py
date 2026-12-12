"""
Chunked, resume-safe trainer for the TD3-Lagrangian agent.
Usage: python3 train_one_lag.py <seed> <total_episodes> <chunk_size>
Call repeatedly with the same seed/total_episodes; each call advances by one
chunk and checkpoints (both locally and mirrored to the checkpoints/ folder)
so a freeze mid-chunk only loses that single chunk's progress.
"""
import sys, pickle, time, shutil, os
import numpy as np
from train_lagrangian import train_lagrangian

SEED = int(sys.argv[1])
TOTAL_EP = int(sys.argv[2])
CHUNK = int(sys.argv[3])
STATE_FILE = f"lag_state_seed{SEED}.pkl"
RESULTS_FILE = "robustness_results.pkl"
import os as _os
OUT_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "checkpoints")  # mirror of checkpoints
_os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()

if os.path.exists(STATE_FILE):
    with open(STATE_FILE, "rb") as f:
        resume_state = pickle.load(f)
    ep_next = resume_state["ep_next"]
else:
    resume_state = None
    ep_next = 0

if ep_next >= TOTAL_EP:
    print(f"[lagrangian] seed {SEED}: already complete ({ep_next}/{TOTAL_EP} episodes) — skipping.")
    sys.exit(0)

this_chunk = min(CHUNK, TOTAL_EP - ep_next)
state = train_lagrangian(UA=6.0, seed=SEED, n_episodes=this_chunk, verbose=False,
                          resume_state=resume_state, total_episodes_for_schedule=TOTAL_EP)

with open(STATE_FILE, "wb") as f:
    pickle.dump(state, f)
shutil.copy(STATE_FILE, OUT_DIR)

# merge a lightweight (no agent/buffer) summary into the shared results file
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE, "rb") as f:
        results = pickle.load(f)
else:
    results = {}
results.setdefault("lagrangian", {})
results["lagrangian"][SEED] = {
    "ep_rewards": state["ep_rewards"], "ep_maxT": state["ep_maxT"],
    "ep_violfrac": state["ep_violfrac"], "ep_lam": state["ep_lam"],
    "converged_ep": state["converged_ep"], "n_episodes": state["ep_next"],
}
with open(RESULTS_FILE, "wb") as f:
    pickle.dump(results, f)
shutil.copy(RESULTS_FILE, OUT_DIR)

if state["ep_next"] >= TOTAL_EP:
    with open(f"agent_lagrangian_seed{SEED}.pkl", "wb") as f:
        pickle.dump(state["agent"], f)
    shutil.copy(f"agent_lagrangian_seed{SEED}.pkl", OUT_DIR)

print(f"[lagrangian] seed {SEED}: episodes {ep_next}->{state['ep_next']}/{TOTAL_EP}  "
      f"lambda={state['ep_lam'][-1]:.2f}  final_maxT={state['ep_maxT'][-1]:.2f}  "
      f"final_violfrac={state['ep_violfrac'][-1]:.4f}  chunk_elapsed={time.time()-t0:.1f}s")
