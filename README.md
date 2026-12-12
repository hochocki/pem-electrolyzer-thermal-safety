# PEM electrolyzer thermal safety: code, tuned controllers and results

Supplementary code for the manuscript "Robust Thermal Safety of PEM Electrolyzers Under Distribution Shift:
Reinforcement Learning Versus Fuzzy Control" (Fuel Cells – From Fundamentals to Systems, FUCE-26-00480).
Pure Python 3 with NumPy (no deep-learning framework; all neural-network passes are hand-coded).
No registration, password or download tool is needed.

## 1. Quick look: use the tuned controllers (a few seconds)

    cd controllers
    python controller_demo.py

`controllers/` holds the tuned parameters of every controller as plain-text JSON files:

| File | Content |
|---|---|
| `fuzzy_psi_domain_randomized.json` | decision vector psi* (21 numbers) of the domain-randomized fuzzy controller (Eqs. 13-15, Table 2) |
| `fuzzy_psi_single_condition.json` | psi* of the fuzzy controller tuned at UA = 6.0 W/K only |
| `pi_parameters.json` | hand-tuned PI and ABC-tuned PI gains (single-condition and domain-randomized) |
| `drl_actors/*.json` | actor weights W1,b1,W2,b2,W3,b3 (4,481 numbers) of every trained DRL agent |
| `controller_demo.py` | stand-alone (NumPy only) implementation of the plant and all controller maps |

## 2. Reproduce the study (scripts expect to be run from this folder)

Plant and environments: `physics.py`, `env.py`, `fastenv.py` (table-interpolation version of the power balance, used for the revision runs).
Agents and optimizer: `nn.py`, `td3.py`, `td3_lagrangian.py`, `ddpg.py`, `abc_optimizer.py`, `fuzzy_controller.py`, `baselines.py`.

| Step | Command |
|---|---|
| Train one DRL agent (reward-penalty variants) | `python train_one.py <reward_mode> <seed> <n_episodes>` (checkpointed); `python retrain_drl.py` (additional seeds with `fastenv.py`) |
| Train a TD3-Lagrangian agent | `python train_one_lag.py <seed> <total_episodes> <chunk_size>` (resume-safe; repeat the call) |
| ABC-tuned fuzzy controller | `python optimize_fuzzy.py <iters> <colony> <seed> <DR or single>`, e.g. `python optimize_fuzzy.py 200 30 0 DR` (domain-randomized design) or `... single` (single nominal cooling condition); or the resume-safe `python optimize_fuzzy_chunk.py <total_iters> <chunk_iters> <colony_size> <seed> <DR or single>`. Reruns write `fuzzy_best_rerun_<design>.pkl` and `abc_state_<design>_seed<k>.pkl`; the stored controllers `fuzzy_best.pkl` and `abc_state_seed0.pkl` are never overwritten. The stored runs used 200 iterations and a colony of 30; a rerun from scratch has not been repeated for this release. |
| ABC-tuned PI controller | `python pi_abc.py <single or DR> <seed> [iterations]` |
| Evaluation on 20 unseen profiles at three cooling conditions | `python studyB.py` (reads the agents and tuned controllers in this folder, writes `studyB_base.pkl`) |
| Sensor-noise and cooling-step tests, timing | `python studyB2.py` |
| Boundary check of Eq. (7), Table 7 | `python inv_check.py` (completes within a few minutes; prints the UA_inv values per controller) |
| Tables and figures | `python analyze.py`, `python make_figs.py` |

`stage1_common.py` holds the shared helpers of the domain-randomized DRL variants, whose trained agents and test results are stored in `stage1_drl_results.pkl`.

Running from this folder: if Python cannot find the modules, set `PYTHONPATH` to this folder (e.g. `PYTHONPATH=. python studyB.py`).
The training scripts keep a mirror of their checkpoints in `checkpoints/`.

Reproducibility check: `python verify_reproduction.py` (about one minute on two CPU cores; works in a temporary copy) re-runs
`studyB.py`, `studyB2.py` and `inv_check.py`, compares the regenerated `studyB_base.pkl`, `studyB_noise_step.pkl` and `inv_check.pkl` with the stored files
(identical; `studyB_timing.pkl` holds machine-dependent wall-clock times), checks the controller parameter files and all 23 DRL actor JSON files against the stored agents, recomputes the design fitness of the two stored fuzzy controllers,
runs `controllers/stability_check.py` and a short end-to-end run of the fuzzy ABC optimizer, and prints PASS or FAIL. `make_figs.py` regenerates Figures 2 and 3 from the stored controllers and evaluation results.

Scope: the scripts regenerate the evaluation results (Tables 5-7) and Figures 2 and 3 from the stored agents and controllers. The DRL training
statistics (Table 4) and the stored agents come from the training scripts above, which run end to end (checked with short budgets); a full re-training
(400 episodes per agent, tens of thousands of fitness evaluations for the ABC runs) was not repeated for this release and is stored as results only.
`verify_reproduction.py` also recomputes the design fitness of both stored fuzzy controllers (domain-randomized: 8.696809; single nominal condition: 9.079751) with the conditions listed in `optimize_fuzzy.py`; both match the stored values.

Random seeds: DRL training seeds 0-4 (as in the file names `agent_<mode>_seed<k>*.pkl`); evaluation profiles are the power-profile
seeds 301-320, never used for training or tuning. All results used in the paper are stored in the `*.pkl` files
(`studyB_base.pkl`, `studyB_noise_step.pkl`, `studyB_timing.pkl`, `inv_check.pkl`, `sweep20.pkl`, ...); `logs/` holds the run logs.
`export_controllers.py` regenerates the JSON files in `controllers/` from the pickles.

Note: `.pkl` files are Python pickles; open them only from this repository's scripts.

## 3. Closed-loop stability check (Section 3.2, property (iv), of the paper)

The largest positive slope of Q(T, P) = Q_gen(Phi(pi(T, P) P)) with respect to T, evaluated over T in [293.15, 420] K and
P in [0.2, 1] P_rated, is about 0.13 W/K (a grid estimate) for the domain-randomized fuzzy controller and 0 for the ABC-tuned PI controllers; the contraction
rate of the closed loop is (UA - L)/C_th. `python controllers/stability_check.py` repeats it and also simulates two initial temperatures under the same power profile.

## 4. Requirements

Python 3.9 or later, NumPy, and Matplotlib (figures only). See `requirements.txt`.
