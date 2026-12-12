import numpy as np, time
from env import PEMEnv, T_LIM
from td3_lagrangian import TD3LagrangianAgent


class LagReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim))
        self.act = np.zeros((capacity, 1))
        self.r_prod = np.zeros((capacity, 1))
        self.cost = np.zeros((capacity, 1))
        self.obs2 = np.zeros((capacity, obs_dim))
        self.done = np.zeros((capacity, 1))
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r_prod, cost, o2, d):
        i = self.ptr
        self.obs[i] = o; self.act[i] = a; self.r_prod[i] = r_prod
        self.cost[i] = cost; self.obs2[i] = o2; self.done[i] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        batch_r = (self.obs[idx], self.act[idx], self.r_prod[idx], self.obs2[idx], self.done[idx])
        batch_c = (self.obs[idx], self.act[idx], self.cost[idx], self.obs2[idx], self.done[idx])
        return batch_r, batch_c


def train_lagrangian(UA=6.0, seed=0, n_episodes=250, episode_time=1200.0, dt=5.0,
                      w1=1.0, verbose=False, random_eps_floor=0.15, random_eps0=0.30,
                      random_eps_decay_ep=120,
                      lam_init=1.0, lam_ki=0.15, lam_kp=3.0, lam_max=200.0, cost_limit=0.01,
                      resume_state=None, total_episodes_for_schedule=None):
    """If resume_state is given (a dict previously returned by this function with
    include_state=True), continue training that agent/buffer/rng instead of
    starting fresh. `n_episodes` is always the number of ADDITIONAL episodes to
    run this call. `total_episodes_for_schedule` should be the final total episode
    budget (for the noise-decay schedule) even when resuming a partial run."""
    T_total = total_episodes_for_schedule or n_episodes

    if resume_state is None:
        rng = np.random.default_rng(seed)
        env = PEMEnv(UA=UA, dt=dt, episode_time=episode_time, seed=seed, reward_mode="lagrangian", w1=w1)
        agent = TD3LagrangianAgent(obs_dim=env.obs_dim, seed=seed,
                                    lam_init=lam_init, lam_ki=lam_ki, lam_kp=lam_kp,
                                    lam_max=lam_max, cost_limit=cost_limit)
        buf = LagReplayBuffer(capacity=200000, obs_dim=env.obs_dim)
        total_steps = 0
        step_count = 0
        ep_rewards, ep_maxT, ep_violfrac, ep_lam = [], [], [], []
        converged_ep = None
        window = []
        ep_start = 0
    else:
        rng = resume_state["rng"]
        env = PEMEnv(UA=UA, dt=dt, episode_time=episode_time, seed=seed, reward_mode="lagrangian", w1=w1)
        env.rng = resume_state["env_rng"]  # keep the power-profile RNG stream continuing too
        agent = resume_state["agent"]
        buf = resume_state["buf"]
        total_steps = resume_state["total_steps"]
        step_count = resume_state["step_count"]
        ep_rewards = resume_state["ep_rewards"]
        ep_maxT = resume_state["ep_maxT"]
        ep_violfrac = resume_state["ep_violfrac"]
        ep_lam = resume_state["ep_lam"]
        converged_ep = resume_state["converged_ep"]
        window = resume_state["window"]
        ep_start = resume_state["ep_next"]

    batch_size = 64
    warmup_steps = 2000
    for ep in range(ep_start, ep_start + n_episodes):
        obs = env.reset()
        ep_r_prod = 0.0
        ep_cost_sum = 0.0
        Ts = []
        viol = 0
        rand_eps = max(random_eps_floor, random_eps0 * (1 - ep / random_eps_decay_ep))
        for t in range(env.n_steps):
            if total_steps < warmup_steps:
                a = rng.uniform(0, 1)
            elif rng.uniform() < rand_eps:
                a = rng.uniform(0, 1)
            else:
                noise_std = max(0.05, 0.25 * (1 - ep / (T_total * 0.7)))
                a = agent.act(obs, noise=noise_std, rng=rng)
            obs2, _, done, info = env.step(a)
            buf.add(obs, a, info["r_prod"], info["cost"], obs2, float(done))
            obs = obs2
            ep_r_prod += info["r_prod"]
            ep_cost_sum += info["cost"]
            Ts.append(info["T"])
            viol += int(info["violation"])
            total_steps += 1
            step_count += 1
            if buf.size >= batch_size and total_steps >= warmup_steps:
                batch_r, batch_c = buf.sample(batch_size, rng)
                agent.update(batch_r, batch_c, update_actor=(step_count % 2 == 0), q_clip=2000.0)
        violfrac = viol / env.n_steps
        mean_cost = ep_cost_sum / env.n_steps
        agent.update_lambda(mean_cost)

        ep_r_report = ep_r_prod - 30.0 * ep_cost_sum
        ep_rewards.append(ep_r_report)
        ep_maxT.append(max(Ts))
        ep_violfrac.append(violfrac)
        ep_lam.append(agent.lam)
        window.append(ep_r_report)
        if len(window) > 8:
            window.pop(0)
        if converged_ep is None and len(window) == 8 and ep > random_eps_decay_ep:
            if ep_violfrac[-1] < 0.01 and (max(window) - min(window)) / (abs(np.mean(window)) + 1e-6) < 0.10:
                converged_ep = ep
        if verbose and (ep % 10 == 0 or ep == ep_start + n_episodes - 1):
            print(f"  ep {ep:3d}  R_report={ep_r_report:9.2f}  maxT={max(Ts):7.2f}  "
                  f"violfrac={violfrac:.3f}  lambda={agent.lam:.2f}")

    state = {
        "rng": rng, "env_rng": env.rng, "agent": agent, "buf": buf,
        "total_steps": total_steps, "step_count": step_count,
        "ep_rewards": ep_rewards, "ep_maxT": ep_maxT, "ep_violfrac": ep_violfrac,
        "ep_lam": ep_lam, "converged_ep": converged_ep, "window": window,
        "ep_next": ep_start + n_episodes, "seed": seed, "env_UA": UA, "w1": w1,
    }
    return state


if __name__ == "__main__":
    t0 = time.time()
    st = train_lagrangian(UA=6.0, seed=0, n_episodes=30, verbose=True)
    print("elapsed", time.time() - t0, "converged_ep=", st["converged_ep"])
