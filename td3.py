"""Pure-numpy TD3 (twin critics + target policy smoothing + delayed actor updates).
Fixes the Q-overestimation divergence seen with vanilla DDPG in this environment."""
import numpy as np
from nn import MLP

class TD3Agent:
    def __init__(self, obs_dim=3, hidden=64, gamma=0.99, tau=0.002,
                 actor_lr=3e-5, critic_lr=1e-4, seed=0, policy_noise=0.05, noise_clip=0.15):
        self.actor = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed)
        self.actor_targ = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed + 1)
        self.actor_targ.copy_from(self.actor)
        self.critic1 = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 2)
        self.critic1_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 3)
        self.critic1_targ.copy_from(self.critic1)
        self.critic2 = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 4)
        self.critic2_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 5)
        self.critic2_targ.copy_from(self.critic2)
        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip = policy_noise, noise_clip
        self.rng = np.random.default_rng(seed + 99)

    def act(self, obs, noise=0.0, rng=None):
        a = self.actor.forward(obs[None, :])[0, 0]
        if noise > 0:
            a += noise * (rng.normal() if rng is not None else np.random.normal())
        return float(np.clip(a, 0.0, 1.0))

    def update(self, batch, update_actor=True, q_clip=400.0):
        o, a, r, o2, d = batch
        n = o.shape[0]
        # ---- target action with smoothing noise ----
        a2 = self.actor_targ.forward(o2)
        eps = np.clip(self.rng.normal(0, self.policy_noise, size=a2.shape),
                       -self.noise_clip, self.noise_clip)
        a2n = np.clip(a2 + eps, 0.0, 1.0)
        x2 = np.concatenate([o2, a2n], axis=1)
        q1_2 = self.critic1_targ.forward(x2)
        q2_2 = self.critic2_targ.forward(x2)
        q_min = np.minimum(q1_2, q2_2)
        q_min = np.clip(q_min, -q_clip, q_clip)
        y = r + self.gamma * (1 - d) * q_min
        y = np.clip(y, -q_clip, q_clip)
        # ---- critic 1 update ----
        x_c = np.concatenate([o, a], axis=1)
        q1, cache1 = self.critic1.forward(x_c, cache=True)
        dq1 = 2.0 * (q1 - y) / n
        g1, _ = self.critic1.backward(cache1, dq1)
        self.critic1.apply(g1)
        # ---- critic 2 update ----
        q2, cache2 = self.critic2.forward(x_c, cache=True)
        dq2 = 2.0 * (q2 - y) / n
        g2, _ = self.critic2.backward(cache2, dq2)
        self.critic2.apply(g2)
        closs = float(np.mean((q1 - y) ** 2) + np.mean((q2 - y) ** 2))
        if update_actor:
            a_pred, cache_a = self.actor.forward(o, cache=True)
            x_c2 = np.concatenate([o, a_pred], axis=1)
            q_a, cache_c1b = self.critic1.forward(x_c2, cache=True)
            dq_a = -np.ones_like(q_a) / n
            _, dx = self.critic1.backward(cache_c1b, dq_a)
            da = dx[:, o.shape[1]:]
            grads_a, _ = self.actor.backward(cache_a, da)
            self.actor.apply(grads_a)
            self.actor_targ.copy_from(self.actor, tau=self.tau)
            self.critic1_targ.copy_from(self.critic1, tau=self.tau)
            self.critic2_targ.copy_from(self.critic2, tau=self.tau)
        return closs
