# experiments/optimized/mappo_rs/trainer.py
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
from experiments.transport.mappo.models import Actor, Critic
from reward_shaping import shaped_reward  # 引入 reward shaping


# ------------------------------------------------
# helper: GAE
# ------------------------------------------------
def compute_gae_np(rewards, masks, values, gamma=0.99, lam=0.95):
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    lastgaelam = 0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] * masks[t] - values[t]
        lastgaelam = delta + gamma * lam * masks[t] * lastgaelam
        adv[t] = lastgaelam
    returns = adv + values[:-1]
    return adv, returns


# ------------------------------------------------
# rollout buffer
# ------------------------------------------------
class RolloutBuffer:
    def __init__(self, T, num_envs, num_agents, obs_dim, action_dim):
        self.T = T
        self.num_envs = num_envs
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.reset()

    def reset(self):
        self.obs = np.zeros((self.T, self.num_envs, self.num_agents, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.num_envs, self.num_agents, self.action_dim), dtype=np.float32)
        self.logp = np.zeros((self.T, self.num_envs, self.num_agents), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.num_envs), dtype=np.float32)
        self.masks = np.ones((self.T, self.num_envs), dtype=np.float32)
        self.ptr = 0

    def add(self, obs, actions, logp, rewards, masks):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.logp[self.ptr] = logp
        self.rewards[self.ptr] = rewards
        self.masks[self.ptr] = masks
        self.ptr += 1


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

    obs = env.reset()
    num_envs = env.num_envs
    num_agents = env.num_agents
    obs_dim = env.obs_dim
    action_dim = env.action_dim

    print("env:", num_envs, num_agents, obs_dim, "action_dim:", action_dim)

    actor = Actor(obs_dim, action_dim).to(device)
    critic = Critic(obs_dim * num_agents).to(device)

    opt_actor = Adam(actor.parameters(), lr=args.lr)
    opt_critic = Adam(critic.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    buffer = RolloutBuffer(args.rollout_length, num_envs, num_agents, obs_dim, action_dim)

    global_steps = 0
    ep_rewards = deque(maxlen=100)
    episode_returns = np.zeros(num_envs, dtype=np.float32)
    start_time = time.time()

    prev_obs = obs.cpu().numpy() if torch.is_tensor(obs) else obs.copy()

    while global_steps < args.total_steps:
        buffer.reset()
        cur_obs = obs

        # ---------------- rollout ----------------
        for _ in range(args.rollout_length):
            obs_flat = cur_obs.reshape(num_envs * num_agents, obs_dim)
            obs_t = torch.from_numpy(obs_flat).to(device) if not torch.is_tensor(obs_flat) else obs_flat.to(device)

            with torch.no_grad():
                mean, std = actor(obs_t)
                dist = torch.distributions.Normal(mean, std)
                z = dist.rsample()
                actions = torch.tanh(z)
                logp = dist.log_prob(z) - torch.log(1 - actions.pow(2) + 1e-6)
                logp = logp.sum(-1)

            acts_np = actions.view(num_envs, num_agents, action_dim).cpu().numpy()
            logp_np = logp.view(num_envs, num_agents).cpu().numpy()

            next_obs, rewards, dones, infos = env.step(acts_np)
            masks = 1.0 - dones.astype(np.float32)

            # ---------- Reward shaping (确保 numpy 类型) ----------
            obs_np = next_obs.cpu().numpy() if torch.is_tensor(next_obs) else next_obs
            prev_obs_np = prev_obs

            rewards_shaped = shaped_reward(
                obs=obs_np,
                prev_obs=prev_obs_np,
                reward=rewards,
                info=infos,
                cooperative_weight=args.coop_weight,
                subgoal_weight=args.subgoal_weight
            )

            episode_returns += rewards_shaped
            for i, d in enumerate(dones):
                if d:
                    ep_rewards.append(episode_returns[i])
                    episode_returns[i] = 0.0

            buffer.add(
                cur_obs.cpu().numpy() if torch.is_tensor(cur_obs) else cur_obs,
                acts_np,
                logp_np,
                rewards_shaped,
                masks,
            )

            prev_obs = obs_np
            cur_obs = next_obs
            obs = next_obs
            global_steps += num_envs

        # ---------------- centralized critic ----------------
        T = args.rollout_length
        values = np.zeros((T + 1, num_envs), dtype=np.float32)

        with torch.no_grad():
            for t in range(T):
                joint_obs = buffer.obs[t].reshape(num_envs, -1)
                joint_obs_t = torch.from_numpy(joint_obs).to(device)
                values[t] = critic(joint_obs_t).cpu().numpy()

            final_joint_obs = cur_obs.cpu().numpy().reshape(num_envs, -1) if torch.is_tensor(cur_obs) else cur_obs.reshape(num_envs, -1)
            final_joint_obs_t = torch.from_numpy(final_joint_obs).to(device)
            values[T] = critic(final_joint_obs_t).cpu().numpy()

        advs, returns = compute_gae_np(buffer.rewards, buffer.masks, values, args.gamma, args.gae_lambda)

        # ---------------- flatten ----------------
        obs_agents = buffer.obs.reshape(-1, obs_dim)
        acts_agents = buffer.actions.reshape(-1, action_dim)
        old_logp = buffer.logp.reshape(-1)
        advs_agents = np.repeat(advs.reshape(-1, 1), num_agents, axis=1).reshape(-1)

        obs_t = torch.from_numpy(obs_agents).to(device)
        acts_t = torch.from_numpy(acts_agents).to(device)
        old_logp_t = torch.from_numpy(old_logp).to(device)
        advs_t = torch.from_numpy(advs_agents).to(device)
        advs_t = (advs_t - advs_t.mean()) / (advs_t.std() + 1e-8)

        # ---------------- PPO update ----------------
        data_size = obs_t.shape[0]
        inds = np.arange(data_size)

        for _ in range(args.ppo_epochs):
            np.random.shuffle(inds)
            for start in range(0, data_size, args.minibatch_size):
                mb = inds[start:start + args.minibatch_size]

                mean, std = actor(obs_t[mb])
                dist = torch.distributions.Normal(mean, std)

                z = torch.atanh(torch.clamp(acts_t[mb], -0.999, 0.999))
                new_logp = dist.log_prob(z) - torch.log(1 - acts_t[mb].pow(2) + 1e-6)
                new_logp = new_logp.sum(-1)

                ratio = torch.exp(new_logp - old_logp_t[mb])
                surr1 = ratio * advs_t[mb]
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * advs_t[mb]
                actor_loss = -torch.min(surr1, surr2).mean()

                joint_obs_mb = buffer.obs.reshape(T * num_envs, -1)
                joint_obs_mb_t = torch.from_numpy(joint_obs_mb).to(device)

                values_pred = critic(joint_obs_mb_t).view(-1)
                returns_t = torch.from_numpy(returns.reshape(-1)).to(device)
                critic_loss = F.mse_loss(values_pred, returns_t)

                entropy = dist.entropy().sum(-1).mean()
                loss = actor_loss + args.critic_coef * critic_loss - args.entropy_coef * entropy

                opt_actor.zero_grad()
                opt_critic.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                opt_actor.step()
                opt_critic.step()

        avg_r = float(np.mean(ep_rewards)) if len(ep_rewards) > 0 else 0.0
        print(f"[{global_steps}] avg_ep_reward={avg_r:.3f} time={time.time() - start_time:.1f}s")

        # ---------------- checkpoint ----------------
        if global_steps % args.save_interval < num_envs:
            ckpt_path = os.path.join(args.save_dir, f"mappo_rs_step_{global_steps}.pt")
            torch.save({"global_steps": global_steps, "actor": actor.state_dict(), "critic": critic.state_dict()}, ckpt_path)
            print(f"[Checkpoint saved] {ckpt_path}")

    # ---------------- final ----------------
    final_path = os.path.join(args.save_dir, "mappo_rs.pt")
    torch.save({"global_steps": global_steps, "actor": actor.state_dict(), "critic": critic.state_dict()}, final_path)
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
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--critic_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--save_dir", type=str, default="experiments/optimized/mappo_rs/checkpoints")
    parser.add_argument("--save_interval", type=int, default=200_000)
    parser.add_argument("--subgoal_weight", type=float, default=0.1)
    parser.add_argument("--coop_weight", type=float, default=1.0)

    args = parser.parse_args()
    train(args)
