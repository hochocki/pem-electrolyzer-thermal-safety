"""
Zero-order Takagi-Sugeno Fuzzy Logic Controller (FLC) for PEM electrolyzer
thermal-safe power tracking.

Inputs (both normalized to roughly [0,1]):
  x1 = margin_norm  = (T_lim - T) / (T_lim - T_amb)   -- 1 = cold/safe, 0 = at limit
  x2 = p_norm       = P_avail / P_rated                -- 0..1 available renewable power

3 Gaussian membership functions per input (LOW/MED/HIGH) -> 3x3 = 9 rules.
Zero-order Sugeno: each rule has a single constant consequent c_ij in [0,1].
Output = weighted average of rule consequents by product-t-norm firing strength.

This is a fundamentally different, non-RL control paradigm: no neural network,
no sequential credit assignment, no replay buffer. All "learning" is a single
offline parameter search (done by Artificial Bee Colony, see abc_optimizer.py)
directly against a simulation-based fitness function. Once tuned, the
controller is a fixed, fully interpretable, closed-form rule base.

Parameter vector layout (25 numbers total):
  [0:3]   x1 centers (margin)      in [0,1]
  [3:6]   x1 widths  (margin)      in (0, 1]  (raw, passed through softplus-like clamp)
  [6:9]   x2 centers (power)       in [0,1]
  [9:12]  x2 widths  (power)       in (0, 1]
  [12:21] 9 rule consequents       raw (passed through sigmoid -> [0,1])
"""
import numpy as np

N_PARAMS = 12 + 9  # = 21


def _gauss(x, c, s):
    s = max(s, 1e-3)
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class FuzzyController:
    def __init__(self, params):
        params = np.asarray(params, dtype=np.float64)
        assert params.shape[0] == N_PARAMS
        self.c1 = params[0:3]
        self.s1 = np.abs(params[3:6]) + 0.05     # keep widths away from 0
        self.c2 = params[6:9]
        self.s2 = np.abs(params[9:12]) + 0.05
        self.rule_out = _sigmoid(params[12:21]).reshape(3, 3)  # [i (x1 mf), j (x2 mf)]

    # convenience wrapper matching the Agent.act(obs, ...) interface used elsewhere
    def act_from_obs(self, obs):
        # obs = [P_avail_norm, T_norm, h2rate_norm] as defined in env.py's _obs()
        # T_norm there is (T-T_amb)/(T_lim-T_amb); margin_norm = 1 - T_norm.
        p_norm, t_norm = obs[0], obs[1]
        margin_norm = 1.0 - t_norm
        return self.act(margin_norm, p_norm)

    def act(self, obs_or_margin, p_norm=None, noise=0.0, rng=None):
        # Dual-purpose: act(margin_norm, p_norm) for direct fuzzy calls, or
        # act(obs, noise=..., rng=...) to match evaluate.run_episode's agent interface.
        if p_norm is None:
            obs = obs_or_margin
            return self.act_from_obs(obs)
        margin_norm, p_norm = obs_or_margin, p_norm
        margin_norm = float(np.clip(margin_norm, -0.5, 1.5))
        p_norm = float(np.clip(p_norm, 0.0, 1.0))
        mu1 = np.array([_gauss(margin_norm, self.c1[i], self.s1[i]) for i in range(3)])
        mu2 = np.array([_gauss(p_norm, self.c2[j], self.s2[j]) for j in range(3)])
        w = np.outer(mu1, mu2)
        wsum = w.sum()
        if wsum < 1e-9:
            return 0.0
        a = float((w * self.rule_out).sum() / wsum)
        return float(np.clip(a, 0.0, 1.0))
