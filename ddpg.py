"""Pure-numpy DDPG for a 3-dim obs, 1-dim action (bounded [0,1]) environment."""
import numpy as np
from nn import MLP

class ReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim))
        self.act = np.zeros((capacity, 1))
        self.rew = np.zeros((capacity, 1))
        self.obs2 = np.zeros((capacity, obs_dim))
        self.done = np.zeros((capacity, 1))
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i] = o; self.act[i] = a; self.rew[i] = r
        self.obs2[i] = o2; self.done[i] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.obs2[idx], self.done[idx])


class OUNoise:
    def __init__(self, mu=0.0, theta=0.15, sigma=0.2, seed=0):
        self.mu, self.theta, self.sigma = mu, theta, sigma
        self.state = mu
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.state = self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * self.rng.normal()
        self.state += dx
        return self.state


class DDPGAgent:
    def __init__(self, obs_dim=3, hidden=64, gamma=0.99, tau=0.002,
                 actor_lr=3e-5, critic_lr=1e-4, seed=0):
        self.actor = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed)
        self.actor_targ = MLP(obs_dim, hidden, 1, out_act="sigmoid", lr=actor_lr, seed=seed + 1)
        self.actor_targ.copy_from(self.actor)
        self.critic = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 2)
        self.critic_targ = MLP(obs_dim + 1, hidden, 1, out_act="linear", lr=critic_lr, seed=seed + 3)
        self.critic_targ.copy_from(self.critic)
        self.gamma, self.tau = gamma, tau

    def act(self, obs, noise=0.0, rng=None):
        a = self.actor.forward(obs[None, :])[0, 0]
        if noise > 0:
            a += noise * (rng.normal() if rng is not None else np.random.normal())
        return float(np.clip(a, 0.0, 1.0))

    def update(self, batch, update_actor=True, q_clip=400.0):
        o, a, r, o2, d = batch
        # ---- critic target ----
        a2 = self.actor_targ.forward(o2)
        q2 = self.critic_targ.forward(np.concatenate([o2, a2], axis=1))
        q2 = np.clip(q2, -q_clip, q_clip)
        y = r + self.gamma * (1 - d) * q2
        y = np.clip(y, -q_clip, q_clip)
        # ---- critic loss: MSE(Q(o,a), y) ----
        x_c = np.concatenate([o, a], axis=1)
        q, cache_c = self.critic.forward(x_c, cache=True)
        dq = 2.0 * (q - y) / q.shape[0]
        grads_c, _ = self.critic.backward(cache_c, dq)
        self.critic.apply(grads_c)
        if update_actor:
            # ---- actor loss: maximize Q(o, actor(o))  => minimize -Q ----
            a_pred, cache_a = self.actor.forward(o, cache=True)
            x_c2 = np.concatenate([o, a_pred], axis=1)
            q_a, cache_c2 = self.critic.forward(x_c2, cache=True)
            dq_a = -np.ones_like(q_a) / q_a.shape[0]
            _, dx = self.critic.backward(cache_c2, dq_a)
            da = dx[:, o.shape[1]:]              # gradient w.r.t action part of critic input
            grads_a, _ = self.actor.backward(cache_a, da)
            self.actor.apply(grads_a)
            # ---- soft target updates ----
            self.actor_targ.copy_from(self.actor, tau=self.tau)
        self.critic_targ.copy_from(self.critic, tau=self.tau)
        return float(np.mean((q - y) ** 2))
