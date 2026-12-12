"""
TD3-Lagrangian: a principled constrained-RL agent (RCPO / SAC-Lagrangian family).

Key difference from the earlier "adaptive" reward-shaping approach: reward and
cost are NEVER mixed into one scalar during training. Two independent critics
learn two *stationary* targets:
  Qr(o,a)  ~ expected discounted PRODUCTION reward only
  Qc(o,a)  ~ expected discounted THERMAL-VIOLATION cost only  (cost = ReLU(T-Tlim)/10)
The actor is updated to maximize  Qr(o, actor(o)) - lambda * Qc(o, actor(o)).
Only the scalar lambda (Lagrange multiplier) moves during training, via dual
ascent on the recent-episode cost average versus a target cost limit. This
avoids the moving-target problem a single shaped scalar reward creates for
its critic when its penalty weight is itself changing episode to episode.
"""
import numpy as np
from nn import MLP


class TD3LagrangianAgent:
    def __init__(self, obs_dim=3, hidden=64, gamma=0.99, tau=0.002,
                 actor_lr=3e-5, critic_lr=1e-4, seed=0,
                 policy_noise=0.05, noise_clip=0.15,
                 lam_init=1.0, lam_ki=0.15, lam_kp=3.0, lam_max=200.0, cost_limit=0.01):
        self.actor = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed)
        self.actor_targ = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed + 1)
        self.actor_targ.copy_from(self.actor)

        # reward critics (twin, min-clipped target as in TD3 — pessimistic on reward)
        self.qr1 = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 2)
        self.qr1_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 3)
        self.qr1_targ.copy_from(self.qr1)
        self.qr2 = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 4)
        self.qr2_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 5)
        self.qr2_targ.copy_from(self.qr2)

        # cost critic (single — overestimating cost is safe/conservative, no need for min-twin)
        self.qc = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 6)
        self.qc_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 7)
        self.qc_targ.copy_from(self.qc)

        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip = policy_noise, noise_clip
        self.rng = np.random.default_rng(seed + 99)

        self.lam = lam_init
        self.I = lam_init          # slow-moving integral term (PID-Lagrangian)
        self.lam_ki = lam_ki
        self.lam_kp = lam_kp
        self.lam_max = lam_max
        self.cost_limit = cost_limit

    def act(self, obs, noise=0.0, rng=None):
        a = self.actor.forward(obs[None, :])[0, 0]
        if noise > 0:
            a += noise * (rng.normal() if rng is not None else np.random.normal())
        return float(np.clip(a, 0.0, 1.0))

    def update_lambda(self, recent_cost_ema):
        """PI-Lagrangian dual update (Stooke, Achiam & Abbeel 2020): a slow
        integral term I gives the baseline multiplier level (as before), and a
        proportional term reacts immediately to the current episode's cost
        overshoot without permanently accumulating — this damps the
        oscillation/drift a pure-integral controller shows once the policy is
        hovering near the constraint boundary."""
        e = recent_cost_ema - self.cost_limit
        self.I = float(np.clip(self.I + self.lam_ki * e, 0.0, self.lam_max))
        self.lam = float(np.clip(self.I + self.lam_kp * e, 0.0, self.lam_max))

    def update(self, batch_r, batch_c, update_actor=True, q_clip=400.0):
        """batch_r = (o,a,r,o2,d) with r = pure production reward
           batch_c = (o,a,c,o2,d) with c = pure thermal-violation cost (same o,a,o2,d)"""
        o, a, r, o2, d = batch_r
        _, _, c, _, _ = batch_c
        n = o.shape[0]

        # ---- reward critic target (twin min, as in TD3) ----
        a2 = self.actor_targ.forward(o2)
        eps = np.clip(self.rng.normal(0, self.policy_noise, size=a2.shape),
                       -self.noise_clip, self.noise_clip)
        a2n = np.clip(a2 + eps, 0.0, 1.0)
        x2 = np.concatenate([o2, a2n], axis=1)
        qr1_2 = self.qr1_targ.forward(x2)
        qr2_2 = self.qr2_targ.forward(x2)
        qr_min = np.clip(np.minimum(qr1_2, qr2_2), -q_clip, q_clip)
        yr = np.clip(r + self.gamma * (1 - d) * qr_min, -q_clip, q_clip)

        x_c = np.concatenate([o, a], axis=1)
        qr1, cache_r1 = self.qr1.forward(x_c, cache=True)
        g1, _ = self.qr1.backward(cache_r1, 2.0 * (qr1 - yr) / n)
        self.qr1.apply(g1)
        qr2, cache_r2 = self.qr2.forward(x_c, cache=True)
        g2, _ = self.qr2.backward(cache_r2, 2.0 * (qr2 - yr) / n)
        self.qr2.apply(g2)

        # ---- cost critic target (single network, standard TD target) ----
        qc2 = self.qc_targ.forward(x2)
        qc2 = np.clip(qc2, 0.0, q_clip)  # cost is non-negative
        yc = np.clip(c + self.gamma * (1 - d) * qc2, 0.0, q_clip)
        qc_pred, cache_c = self.qc.forward(x_c, cache=True)
        gc, _ = self.qc.backward(cache_c, 2.0 * (qc_pred - yc) / n)
        self.qc.apply(gc)

        closs = float(np.mean((qr1 - yr) ** 2) + np.mean((qc_pred - yc) ** 2))

        if update_actor:
            a_pred, cache_a = self.actor.forward(o, cache=True)
            x_a = np.concatenate([o, a_pred], axis=1)
            # d(-Qr)/da  (use qr1 as the actor-facing critic, standard TD3 choice)
            qra, cache_qra = self.qr1.forward(x_a, cache=True)
            _, dx_r = self.qr1.backward(cache_qra, -np.ones_like(qra) / n)
            da_r = dx_r[:, o.shape[1]:]
            # d(+lambda * Qc)/da
            qca, cache_qca = self.qc.forward(x_a, cache=True)
            _, dx_c = self.qc.backward(cache_qca, self.lam * np.ones_like(qca) / n)
            da_c = dx_c[:, o.shape[1]:]

            da_total = da_r + da_c   # d(actor_loss)/da  where actor_loss = -Qr + lambda*Qc
            grads_a, _ = self.actor.backward(cache_a, da_total)
            self.actor.apply(grads_a)

            self.actor_targ.copy_from(self.actor, tau=self.tau)
            self.qr1_targ.copy_from(self.qr1, tau=self.tau)
            self.qr2_targ.copy_from(self.qr2, tau=self.tau)
            self.qc_targ.copy_from(self.qc, tau=self.tau)

        return closs
