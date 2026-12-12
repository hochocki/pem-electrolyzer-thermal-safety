import numpy as np, time
from env import PEMEnv, T_LIM
from ddpg import ReplayBuffer
from td3 import TD3Agent

def train(reward_mode="relu", UA=6.0, seed=0, n_episodes=250, episode_time=1200.0, dt=5.0,
          w1=1.0, w2=30.0, verbose=False, random_eps_floor=0.15, random_eps0=0.30,
          random_eps_decay_ep=120,
          adaptive_v_target=0.005, adaptive_alpha=0.3, adaptive_eta=400.0,
          adaptive_w2_min=2.0, adaptive_w2_max=150.0, adaptive_w2_init=5.0):
    rng = np.random.default_rng(seed)
    w2_start = adaptive_w2_init if reward_mode in ("adaptive", "adaptive_v2") else w2
    env = PEMEnv(UA=UA, dt=dt, episode_time=episode_time, seed=seed, reward_mode=reward_mode,
                 w1=w1, w2=w2_start)
    agent = TD3Agent(obs_dim=env.obs_dim, seed=seed)
    buf = ReplayBuffer(capacity=200000, obs_dim=env.obs_dim)
    batch_size = 64
    warmup_steps = 2000
    total_steps = 0
    step_count = 0
    ep_rewards, ep_maxT, ep_violfrac, ep_w2 = [], [], [], []
    converged_ep = None
    window = []
    v_ema = 0.0
    for ep in range(n_episodes):
        obs = env.reset()
        ep_r = 0.0
        Ts = []
        viol = 0
        rand_eps = max(random_eps_floor, random_eps0 * (1 - ep / random_eps_decay_ep))
        for t in range(env.n_steps):
            if total_steps < warmup_steps:
                a = rng.uniform(0, 1)
            elif rng.uniform() < rand_eps:
                a = rng.uniform(0, 1)
            else:
                if reward_mode == "adaptive_v2":
                    # Exploration tied to the *current safety-dual state*, not the
                    # episode index: when w2 has relaxed (recently safe -> low
                    # penalty weight) allow more exploration noise so the actor
                    # can still search for higher-yield actions; when w2 is high
                    # (recent violations -> penalty weight rising) tighten
                    # exploration to avoid re-triggering the constraint.
                    w2_range = adaptive_w2_max - adaptive_w2_min
                    w2_norm = float(np.clip((env.w2 - adaptive_w2_min) / w2_range, 0.0, 1.0)) if w2_range > 0 else 0.0
                    noise_std = max(0.06, 0.05 + 0.18 * (1.0 - w2_norm))
                else:
                    noise_std = max(0.05, 0.25 * (1 - ep / (n_episodes * 0.7)))
                a = agent.act(obs, noise=noise_std, rng=rng)
            obs2, r, done, info = env.step(a)
            buf.add(obs, a, r, obs2, float(done))
            obs = obs2
            ep_r += r
            Ts.append(info["T"])
            viol += int(info["violation"])
            total_steps += 1
            step_count += 1
            if buf.size >= batch_size and total_steps >= warmup_steps:
                batch = buf.sample(batch_size, rng)
                agent.update(batch, update_actor=(step_count % 2 == 0), q_clip=2000.0)
        ep_rewards.append(ep_r)
        ep_maxT.append(max(Ts))
        ep_violfrac.append(viol / env.n_steps)
        ep_w2.append(env.w2)
        if reward_mode in ("adaptive", "adaptive_v2"):
            v_ema = (1 - adaptive_alpha) * v_ema + adaptive_alpha * ep_violfrac[-1]
            env.w2 = float(np.clip(env.w2 + adaptive_eta * (v_ema - adaptive_v_target),
                                    adaptive_w2_min, adaptive_w2_max))
        window.append(ep_r)
        if len(window) > 8:
            window.pop(0)
        if converged_ep is None and len(window) == 8 and ep > random_eps_decay_ep:
            if ep_violfrac[-1] < 0.01 and (max(window) - min(window)) / (abs(np.mean(window)) + 1e-6) < 0.10:
                converged_ep = ep
        if verbose and (ep % 10 == 0 or ep == n_episodes - 1):
            print(f"  ep {ep:3d}  R={ep_r:9.2f}  maxT={max(Ts):7.2f}  violfrac={viol/env.n_steps:.3f}")
    return {
        "reward_mode": reward_mode, "seed": seed,
        "ep_rewards": ep_rewards, "ep_maxT": ep_maxT, "ep_violfrac": ep_violfrac,
        "ep_w2": ep_w2,
        "converged_ep": converged_ep, "agent": agent, "env_UA": UA, "w1": w1, "w2": w2,
    }

if __name__ == "__main__":
    t0 = time.time()
    res = train(reward_mode="relu", UA=6.0, seed=0, n_episodes=250, verbose=True)
    print("elapsed", time.time() - t0, "s   converged_ep=", res["converged_ep"])
