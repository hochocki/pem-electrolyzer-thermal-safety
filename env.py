"""
Gym-style environment: PEM electrolyzer under stochastic renewable power availability.
Action: a in [0,1] = fraction of currently-available renewable power the controller
        chooses to draw. Required current is solved from the polarization curve.
State: [P_avail_norm, T_norm, h2rate_norm]  (matches paper's S=[V_in, T_stack, m_H2])
"""
import numpy as np
from physics import StackParams, stack_power, heat_gen, h2_mass_rate, solve_current_for_power, step_thermal

T_LIM = 353.15          # K, safety limit (Nafion membrane)
P_RATED = 3300.0        # W, rated available power (~ stack max ~3.29 kW)


class PEMEnv:
    def __init__(self, UA, dt=5.0, substeps=5, episode_time=1200.0, seed=0,
                 reward_mode="relu", w1=1.0, w2=5.0, barrier_eps=0.5):
        self.p = StackParams(UA=UA)
        self.dt = dt
        self.substeps = substeps
        self.sub_dt = dt / substeps
        self.n_steps = int(episode_time / dt)
        self.rng = np.random.default_rng(seed)
        self.reward_mode = reward_mode
        self.w1, self.w2 = w1, w2
        self.barrier_eps = barrier_eps
        self.obs_dim = 3
        self.act_dim = 1
        self._make_power_profile()

    def _make_power_profile(self):
        # Ornstein-Uhlenbeck around a slowly varying base profile, clipped to
        # 20-100% of rated power (matches bildiri description).
        theta, sigma = 0.15, 0.06
        n = self.n_steps + 1
        base = 0.6 + 0.25 * np.sin(2 * np.pi * np.arange(n) * self.dt / 400.0)
        ou = np.zeros(n)
        for k in range(1, n):
            ou[k] = ou[k-1] + theta * (0 - ou[k-1]) * (self.dt) + sigma * self.rng.normal() * np.sqrt(self.dt)
        frac = np.clip(base + ou, 0.2, 1.0)
        self.P_avail = frac * P_RATED

    def reset(self, T0=293.15):
        self._make_power_profile()
        self.k = 0
        self.T = T0
        self.h2rate = 0.0
        self.I_prev = 0.0
        return self._obs()

    def _obs(self):
        return np.array([
            self.P_avail[self.k] / P_RATED,
            (self.T - self.p.T_amb) / (T_LIM - self.p.T_amb),
            self.h2rate / 0.016,   # normalize by ~max mg/s -> g/s
        ], dtype=np.float64)

    def _reward(self, T, h2rate):
        r_prod = self.w1 * h2rate * 100.0   # scale g/s to O(1) units (max ~1.6)
        cost = max(0.0, T - T_LIM) / 10.0   # stationary, ReLU-shaped cost signal (Lagrangian agent uses this raw)
        if self.reward_mode == "linear":
            pen = self.w2 * (T - T_LIM) / 10.0
        elif self.reward_mode == "relu":
            pen = self.w2 * max(0.0, T - T_LIM) / 10.0
        elif self.reward_mode in ("adaptive", "adaptive_v2"):
            # Same ReLU-shaped penalty; the *weight* self.w2 is mutated between
            # episodes by the training loop (PID-Lagrangian-style dual ascent
            # on the violation rate) rather than held fixed.
            pen = self.w2 * max(0.0, T - T_LIM) / 10.0
        elif self.reward_mode == "barrier":
            margin = T_LIM - T + self.barrier_eps
            margin = max(margin, self.barrier_eps)  # avoid negative/blowup once past limit
            pen = self.w2 / margin - self.w2 / (self.barrier_eps + (T_LIM - self.p.T_amb))
            if T > T_LIM:
                pen += self.w2 * 5.0 * (T - T_LIM) / 10.0  # hard extra penalty once actually violated
        elif self.reward_mode == "lagrangian":
            pen = 0.0   # unused: Lagrangian agent combines r_prod and cost itself, outside env
        else:
            raise ValueError(self.reward_mode)
        return r_prod - pen, r_prod, cost

    def step(self, action):
        a = float(np.clip(action, 0.0, 1.0))
        P_av = self.P_avail[self.k]
        P_target = a * P_av
        I = solve_current_for_power(P_target, self.p)
        T = self.T
        for _ in range(self.substeps):
            _, V = stack_power(I, self.p)
            Q = heat_gen(I, V, self.p)
            T = step_thermal(T, Q, self.p, self.sub_dt)
        h2 = h2_mass_rate(I, self.p)   # g/s
        reward, r_prod, cost = self._reward(T, h2)
        self.T = T
        self.h2rate = h2
        self.I_prev = I
        self.k += 1
        done = self.k >= self.n_steps
        info = {"I": I, "T": T, "h2rate": h2, "P_avail": P_av, "violation": T > T_LIM,
                "r_prod": r_prod, "cost": cost}
        return self._obs(), reward, done, info
