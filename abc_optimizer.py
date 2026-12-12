"""
Standard Artificial Bee Colony (ABC) optimizer (Karaboga, 2005).
Maximizes a user-supplied fitness(params: np.ndarray) -> float.
Generic — no problem-specific assumptions; used here to tune the FuzzyController.
"""
import numpy as np


def abc_optimize(fitness_fn, dim, bounds=(-3.0, 3.0), colony_size=30, limit=15,
                  n_iter=150, seed=0, verbose=False, log_every=10, resume_state=None):
    lo, hi = bounds
    n_sources = colony_size // 2

    if resume_state is None:
        rng = np.random.default_rng(seed)
        sources = rng.uniform(lo, hi, size=(n_sources, dim))
        fitness = np.array([fitness_fn(s) for s in sources])
        trials = np.zeros(n_sources, dtype=int)
        best_idx = int(np.argmax(fitness))
        best_params = sources[best_idx].copy()
        best_fit = fitness[best_idx]
        history = [best_fit]
    else:
        rng = resume_state["rng"]
        sources = resume_state["sources"]
        fitness = resume_state["fitness"]
        trials = resume_state["trials"]
        best_params = resume_state["best_params"]
        best_fit = resume_state["best_fit"]
        history = resume_state["history"]

    def neighbor(i):
        k = rng.integers(0, n_sources)
        while k == i:
            k = rng.integers(0, n_sources)
        j = rng.integers(0, dim)
        phi = rng.uniform(-1, 1)
        cand = sources[i].copy()
        cand[j] = np.clip(sources[i, j] + phi * (sources[i, j] - sources[k, j]), lo, hi)
        return cand

    for it in range(n_iter):
        for i in range(n_sources):
            cand = neighbor(i)
            f_cand = fitness_fn(cand)
            if f_cand > fitness[i]:
                sources[i] = cand
                fitness[i] = f_cand
                trials[i] = 0
            else:
                trials[i] += 1

        shifted = fitness - fitness.min() + 1e-6
        probs = shifted / shifted.sum()
        for _ in range(n_sources):
            i = rng.choice(n_sources, p=probs)
            cand = neighbor(i)
            f_cand = fitness_fn(cand)
            if f_cand > fitness[i]:
                sources[i] = cand
                fitness[i] = f_cand
                trials[i] = 0
            else:
                trials[i] += 1

        for i in range(n_sources):
            if trials[i] > limit:
                sources[i] = rng.uniform(lo, hi, size=dim)
                fitness[i] = fitness_fn(sources[i])
                trials[i] = 0

        cur_best_idx = int(np.argmax(fitness))
        if fitness[cur_best_idx] > best_fit:
            best_fit = fitness[cur_best_idx]
            best_params = sources[cur_best_idx].copy()
        history.append(best_fit)

        if verbose and (it % log_every == 0 or it == n_iter - 1):
            print(f"  ABC iter {it:4d}  best_fit={best_fit:10.4f}  mean_fit={fitness.mean():10.4f}")

    state = {
        "rng": rng, "sources": sources, "fitness": fitness, "trials": trials,
        "best_params": best_params, "best_fit": best_fit, "history": history,
    }
    return best_params, best_fit, history, state
