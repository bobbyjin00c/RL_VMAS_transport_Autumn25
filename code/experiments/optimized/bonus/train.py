import os
import sys

# =========================================================
# Ensure project root is in PYTHONPATH (robust way)
# =========================================================
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from experiments.transport.common.env_wrapper import VMASWrapper


# =========================================================
# Config
# =========================================================
NUM_AGENTS_LIST = [2, 3, 4, 6]
NUM_ENVS = 128
ROLLOUT_LENGTH = 128
TOTAL_STEPS = 2_000_000
MAX_STEPS_PER_EP = 200

LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP = 0.2
PPO_EPOCHS = 4
MINIBATCH_SIZE = 4096

ENTROPY_COEF = 0.01
CRITIC_COEF = 0.5
MAX_GRAD_NORM = 0.5

DEVICE = "cuda"
SAVE_INTERVAL = 200_000
SAVE_ROOT = "experiments/optimized/bonus/checkpoints"


# =========================================================
# MAPPO Models
# =========================================================
class Actor(nn.Module):
    """ Decentralized shared policy π(a_i | o_i) """
    def __init__(self, obs_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs):
        x = self.net(obs)
        mean = self.mean(x)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std


class Critic(nn.Module):
    """ Centralized V(s) """
    def __init__(self, joint_obs_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(joint_obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, joint_obs):
        return self.net(joint_obs).squeeze(-1)


# =========================================================
# GAE
# =========================================================
def compute_gae(rewards, masks, values):
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last = 0
    for t in reversed(range(T)):
        delta = rewards[t] + GAMMA * values[t + 1] * masks[t] - values[t]
        last = delta + GAMMA * GAE_LAMBDA * masks[t] * last
        adv[t] = last
    return adv, adv + values[:-1]


# =========================================================
# Training for one agent number
# =========================================================
def train_for_agents(num_agents):
    print("DEBUG obs shape:", cur_obs.shape)

    print(f"\n========== MAPPO | agents = {num_agents} ==========")

    device = DEVICE if torch.cuda.is_available() else "cpu"

    env = VMASWrapper(
        scenario="transport",
        num_envs=NUM_ENVS,
        num_agents=num_agents,
        device=device,
        max_steps=MAX_STEPS_PER_EP,
    )

    obs = env.reset()
    obs_dim = env.obs_dim
    action_dim = env.action_dim

    actor = Actor(obs_dim, action_dim).to(device)
    critic = Critic(obs_dim * num_agents).to(device)

    opt_actor = Adam(actor.parameters(), lr=LR)
    opt_critic = Adam(critic.parameters(), lr=LR)

    save_dir = os.path.join(SAVE_ROOT, f"agents_{num_agents}")
    os.makedirs(save_dir, exist_ok=True)

    global_steps = 0
    start_time = time.time()

    while global_steps < TOTAL_STEPS:
        # rollout buffers
        obs_buf = np.zeros((ROLLOUT_LENGTH, NUM_ENVS, num_agents, obs_dim), np.float32)
        act_buf = np.zeros((ROLLOUT_LENGTH, NUM_ENVS, num_agents, action_dim), np.float32)
        logp_buf = np.zeros((ROLLOUT_LENGTH, NUM_ENVS, num_agents), np.float32)
        rew_buf = np.zeros((ROLLOUT_LENGTH, NUM_ENVS), np.float32)
        mask_buf = np.ones((ROLLOUT_LENGTH, NUM_ENVS), np.float32)

        cur_obs = obs

        for t in range(ROLLOUT_LENGTH):
            obs_flat = cur_obs.reshape(NUM_ENVS * num_agents, obs_dim)
            obs_t = torch.from_numpy(obs_flat).to(device)

            with torch.no_grad():
                mean, std = actor(obs_t)
                dist = torch.distributions.Normal(mean, std)
                z = dist.rsample()
                actions = torch.tanh(z)
                logp = (dist.log_prob(z) - torch.log(1 - actions.pow(2) + 1e-6)).sum(-1)

            acts = actions.view(NUM_ENVS, num_agents, action_dim).cpu().numpy()
            logp = logp.view(NUM_ENVS, num_agents).cpu().numpy()

            next_obs, rewards, dones, _ = env.step(acts)

            obs_buf[t] = cur_obs
            act_buf[t] = acts
            logp_buf[t] = logp
            rew_buf[t] = rewards
            mask_buf[t] = 1.0 - dones.astype(np.float32)

            cur_obs = next_obs
            global_steps += NUM_ENVS

        # centralized critic values
        values = np.zeros((ROLLOUT_LENGTH + 1, NUM_ENVS), np.float32)
        with torch.no_grad():
            for t in range(ROLLOUT_LENGTH):
                joint = obs_buf[t].reshape(NUM_ENVS, -1)
                values[t] = critic(torch.from_numpy(joint).to(device)).cpu().numpy()
            values[-1] = critic(
                torch.from_numpy(cur_obs.reshape(NUM_ENVS, -1)).to(device)
            ).cpu().numpy()

        advs, returns = compute_gae(rew_buf, mask_buf, values)

        # flatten
        obs_a = obs_buf.reshape(-1, obs_dim)
        act_a = act_buf.reshape(-1, action_dim)
        logp_old = logp_buf.reshape(-1)
        adv_a = np.repeat(advs.reshape(-1, 1), num_agents, axis=1).reshape(-1)
        adv_a = (adv_a - adv_a.mean()) / (adv_a.std() + 1e-8)

        obs_t = torch.from_numpy(obs_a).to(device)
        act_t = torch.from_numpy(act_a).to(device)
        logp_old_t = torch.from_numpy(logp_old).to(device)
        adv_t = torch.from_numpy(adv_a).to(device)

        # PPO update
        inds = np.arange(obs_t.shape[0])
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(inds)
            for i in range(0, len(inds), MINIBATCH_SIZE):
                mb = inds[i:i + MINIBATCH_SIZE]

                mean, std = actor(obs_t[mb])
                dist = torch.distributions.Normal(mean, std)
                z = torch.atanh(torch.clamp(act_t[mb], -0.999, 0.999))
                logp = (dist.log_prob(z) - torch.log(1 - act_t[mb].pow(2) + 1e-6)).sum(-1)

                ratio = torch.exp(logp - logp_old_t[mb])
                actor_loss = -torch.min(
                    ratio * adv_t[mb],
                    torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv_t[mb]
                ).mean()

                joint_obs = obs_buf.reshape(ROLLOUT_LENGTH * NUM_ENVS, -1)
                values_pred = critic(torch.from_numpy(joint_obs).to(device))
                critic_loss = F.mse_loss(
                    values_pred,
                    torch.from_numpy(returns.reshape(-1)).to(device)
                )

                loss = actor_loss + CRITIC_COEF * critic_loss

                opt_actor.zero_grad()
                opt_critic.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), MAX_GRAD_NORM)
                nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
                opt_actor.step()
                opt_critic.step()

        if global_steps % SAVE_INTERVAL < NUM_ENVS:
            torch.save(
                {"actor": actor.state_dict(), "critic": critic.state_dict()},
                os.path.join(save_dir, f"step_{global_steps}.pt"),
            )

        print(f"[agents={num_agents}] steps={global_steps} time={time.time()-start_time:.1f}s")

    env.close()


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    for n in NUM_AGENTS_LIST:
        train_for_agents(n)
