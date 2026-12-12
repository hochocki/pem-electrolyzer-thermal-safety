"""
Usage: python3 optimize_fuzzy_chunk.py <total_iters> <chunk_iters> <colony_size> <seed> [DR|single]
Call repeatedly with the same args; each call advances by one chunk of ABC
iterations and checkpoints (mirrored to the checkpoints/ folder) so a freeze
mid-chunk only loses that chunk's progress, never the whole optimization.
"""
import sys, pickle, time, shutil, os
import numpy as np
from abc_optimizer import abc_optimize
import optimize_fuzzy
from optimize_fuzzy import fitness
from fuzzy_controller import N_PARAMS

TOTAL_ITERS = int(sys.argv[1])
CHUNK = int(sys.argv[2])
COLONY = int(sys.argv[3]) if len(sys.argv) > 3 else 30
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0

DESIGN = sys.argv[5] if len(sys.argv) > 5 else "DR"      # DR or single
optimize_fuzzy.set_design(DESIGN)
STATE_FILE = f"abc_state_{DESIGN}_seed{SEED}.pkl"   # domain-randomized design; abc_state_seed0.pkl is the stored single-condition controller and is never touched
import os as _os
OUT_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "checkpoints")  # mirror of checkpoints
_os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
if os.path.exists(STATE_FILE):
    with open(STATE_FILE, "rb") as f:
        ckpt = pickle.load(f)
    resume_state = ckpt["state"]
    iters_done = ckpt["iters_done"]
else:
    resume_state = None
    iters_done = 0

if iters_done >= TOTAL_ITERS:
    print(f"[fuzzy-ABC] seed {SEED}: already complete ({iters_done}/{TOTAL_ITERS}) — skipping.")
    sys.exit(0)

this_chunk = min(CHUNK, TOTAL_ITERS - iters_done)
best_params, best_fit, history, state = abc_optimize(
    fitness, dim=N_PARAMS, bounds=(-3.0, 3.0), colony_size=COLONY, limit=15,
    n_iter=this_chunk, seed=SEED, verbose=False, resume_state=resume_state)

iters_done += this_chunk
with open(STATE_FILE, "wb") as f:
    pickle.dump({"state": state, "iters_done": iters_done, "best_params": best_params,
                 "best_fit": best_fit, "history": history}, f)
shutil.copy(STATE_FILE, OUT_DIR)

if iters_done >= TOTAL_ITERS:
    with open(f"fuzzy_best_rerun_{DESIGN}.pkl", "wb") as f:     # the stored controller fuzzy_best.pkl is never overwritten
        pickle.dump({"params": best_params, "fit": best_fit, "history": history}, f)
    shutil.copy(f"fuzzy_best_rerun_{DESIGN}.pkl", OUT_DIR)

print(f"[fuzzy-ABC] seed {SEED}: iters {iters_done-this_chunk}->{iters_done}/{TOTAL_ITERS}  "
      f"best_fit={best_fit:.4f}  chunk_elapsed={time.time()-t0:.1f}s")
