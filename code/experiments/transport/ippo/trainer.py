# experiments/transport/ippo/trainer.py
import os
import sys
import time
import argparse
import numpy as np
from collections import deque

import torch
import torch.nn.functional as F
from torch.optim import Adam

# ------------------------------------------------
# path setup
# ------------------------------------------------
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.transport.common.env_wrapper import VMASWrapper
from experiments.transport.ippo.models import Actor, Critic


# ------------------------------------------------
# helper: agent-wise GAE (IPPO)
# ------------------------------------------------
def compute_gae_np(rewards, masks, values, gamma=0.99, lam=0.95):
    """
    rewards: (T, N, A)
    masks:   (T, N, A)
    values:  (T+1, N, A)
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards, dtype=np.float32)
    lastgaelam = np.zeros_like(rewards[0], dtype=np.float32)

    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] * masks[t] - values[t]
        lastgaelam = delta + gamma * lam * masks[t] * lastgaelam
        adv[t] = lastgaelam

    returns = adv + values[:-1]
    return adv, returns


# ------------------------------------------------
# training
# ------------------------------------------------
def train(args):
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"

    env = VMASWrapper(
        scenario="transport",
        num_envs=args.num_envs,
        device=device,
        max_steps=args.max_steps,
    )

    obs = env.reset()  # (N, A, obs_dim)
    num_envs = env.num_envs
    num_agents = env.num_agents
    obs_dim = env.obs_dim
    action_dim = env.action_dim

    print("env:", num_envs, num_agents, obs_dim, "action_dim:", action_dim)

    actor = Actor(obs_dim, action_dim).to(device)
    critic = Critic(obs_dim).to(device)

    opt_actor = Adam(actor.parameters(), lr=args.lr)
    opt_critic = Adam(critic.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    # rollout buffers
    T = args.rollout_length
    obs_buf = np.zeros((T, num_envs, num_agents, obs_dim), np.float32)
    act_buf = np.zeros((T, num_envs, num_agents, action_dim), np.float32)
    logp_buf = np.zeros((T, num_envs, num_agents), np.float32)
    rew_buf = np.zeros((T, num_envs, num_agents), np.float32)
    mask_buf = np.ones((T, num_envs, num_agents), np.float32)

    global_steps = 0
    ep_rewards = deque(maxlen=100)
    episode_returns = np.zeros((num_envs, num_agents), dtype=np.float32)

    start_time = time.time()

    while global_steps < args.total_steps:
        cur_obs = obs

        # ---------------- rollout ----------------
        for t in range(T):
            if isinstance(cur_obs, np.ndarray):
                obs_t = torch.from_numpy(
                    cur_obs.reshape(num_envs * num_agents, obs_dim)
                ).to(device)
            else:
                obs_t = cur_obs.reshape(num_envs * num_agents, obs_dim).to(device)


            with torch.no_grad():
                mean, std = actor(obs_t)
                dist = torch.distributions.Normal(mean, std)
                z = dist.rsample()
                actions = torch.tanh(z)
                logp = dist.log_prob(z) - torch.log(1 - actions.pow(2) + 1e-6)
                logp = logp.sum(-1)

            acts = actions.view(num_envs, num_agents, action_dim).cpu().numpy()
            logp = logp.view(num_envs, num_agents).cpu().numpy()

            next_obs, rewards, dones, _ = env.step(acts)

            masks = 1.0 - dones[:, None]

            if torch.is_tensor(cur_obs):
                obs_buf[t] = cur_obs.cpu().numpy()
            else:
                obs_buf[t] = cur_obs

            act_buf[t] = acts
            logp_buf[t] = logp
            rew_buf[t] = rewards[:, None]
            mask_buf[t] = masks

            episode_returns += rewards[:, None]
            for i, d in enumerate(dones):
                if d:
                    ep_rewards.append(episode_returns[i].mean())
                    episode_returns[i] = 0.0

            cur_obs = next_obs
            obs = next_obs
            global_steps += num_envs

        # ---------------- value ----------------
        values = np.zeros((T + 1, num_envs, num_agents), dtype=np.float32)
        with torch.no_grad():
            for t in range(T):
                o = torch.from_numpy(obs_buf[t]).to(device)
                v = critic(o.reshape(-1, obs_dim))
                values[t] = v.view(num_envs, num_agents).cpu().numpy()
            if torch.is_tensor(cur_obs):
                v_last = critic(cur_obs.reshape(-1, obs_dim))
            else:
                v_last = critic(torch.from_numpy(cur_obs).to(device).reshape(-1, obs_dim))

            values[T] = v_last.view(num_envs, num_agents).cpu().numpy()

        advs, returns = compute_gae_np(
            rew_buf, mask_buf, values, args.gamma, args.gae_lambda
        )

        # ---------------- flatten ----------------
        obs_t = torch.from_numpy(obs_buf.reshape(-1, obs_dim)).to(device)
        act_t = torch.from_numpy(act_buf.reshape(-1, action_dim)).to(device)
        old_logp_t = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        adv_t = torch.from_numpy(advs.reshape(-1)).to(device)
        ret_t = torch.from_numpy(returns.reshape(-1)).to(device)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # ---------------- PPO update ----------------
        data_size = obs_t.shape[0]
        inds = np.arange(data_size)

        for _ in range(args.ppo_epochs):
            np.random.shuffle(inds)
            for start in range(0, data_size, args.minibatch_size):
                mb = inds[start:start + args.minibatch_size]

                mean, std = actor(obs_t[mb])
                dist = torch.distributions.Normal(mean, std)

                z = torch.atanh(torch.clamp(act_t[mb], -0.999, 0.999))
                new_logp = dist.log_prob(z) - torch.log(1 - act_t[mb].pow(2) + 1e-6)
                new_logp = new_logp.sum(-1)

                ratio = torch.exp(new_logp - old_logp_t[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_t[mb]
                actor_loss = -torch.min(surr1, surr2).mean()

                value_pred = critic(obs_t[mb])
                critic_loss = F.mse_loss(value_pred, ret_t[mb])

                entropy = dist.entropy().sum(-1).mean()

                loss = (
                    actor_loss
                    + args.critic_coef * critic_loss
                    - args.entropy_coef * entropy
                )

                opt_actor.zero_grad()
                opt_critic.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                opt_actor.step()
                opt_critic.step()

        avg_r = float(np.mean(ep_rewards)) if len(ep_rewards) > 0 else 0.0
        print(
            f"[{global_steps}] avg_ep_reward={avg_r:.3f} "
            f"time={time.time() - start_time:.1f}s"
        )

        # ---------------- checkpoint ----------------
        if global_steps % args.save_interval < num_envs:
            ckpt_path = os.path.join(
                args.save_dir, f"ippo_step_{global_steps}.pt"
            )
            torch.save(
                {
                    "global_steps": global_steps,
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                },
                ckpt_path,
            )
            print(f"[Checkpoint saved] {ckpt_path}")

    # ---------------- final ----------------
    final_path = os.path.join(args.save_dir, "ippo_final.pt")
    torch.save(
        {
            "global_steps": global_steps,
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
        },
        final_path,
    )
    print(f"[Training finished] Final model saved to {final_path}")

    env.close()


# ------------------------------------------------
# main
# ------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--rollout_length", type=int, default=128)
    parser.add_argument("--minibatch_size", type=int, default=4096)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--total_steps", type=int, default=2_000_000)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--critic_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_steps", type=int, default=200)

    parser.add_argument("--save_dir", type=str, default="experiments/transport/ippo/checkpoints")
    parser.add_argument("--save_interval", type=int, default=200_000)

    args = parser.parse_args()
    train(args)
