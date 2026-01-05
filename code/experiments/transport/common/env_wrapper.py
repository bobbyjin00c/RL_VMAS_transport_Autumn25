# experiments/transport/common/env_wrapper.py
"""
VMAS 1.5.2 compatible wrapper.
Produces obs tensors shape: (num_envs, num_agents, obs_dim) as torch.FloatTensor (device optional)
Actions expected by wrapper.step: numpy array or torch tensor of shape (num_envs, num_agents, action_dim)
It will internally convert to the format expected by the vmas env.
"""

from typing import Optional, Tuple
import numpy as np
import torch

from vmas import make_env

@property
def num_agents(self):
    return self._num_agents

class VMASWrapper:
    def __init__(
        self,
        scenario: str = "transport",
        num_envs: int = 128,
        num_agents: int = 2,
        device: str = "cpu",
        max_steps: int = 200,
        continuous_actions: bool = True,
        **kwargs,
    ):
        self.device = torch.device(device)
        # make_env in vmas 1.5: scenario will be appended with .py inside function
        self.env = make_env(
            scenario,
            num_envs=num_envs,
            device=device,
            continuous_actions=continuous_actions,
            max_steps=max_steps,
            num_agents=num_agents,
            **kwargs,
        )
        # detect spaces / shapes by calling reset once
        raw_obs = self.env.reset()
        self._infer_obs_action(raw_obs)
        # keep last raw obs as torch tensor
        self._last_obs = self._to_tensor(raw_obs)

    def _infer_obs_action(self, raw_obs):
        """
        Determine:
         - is obs a tuple/list (per-agent) or a single tensor
         - num_envs, num_agents, obs_dim
         - action space type & action_dim
        """
        # raw_obs might be tuple(list of length num_agents) of tensors with shape (num_envs, feature),
        # OR a single tensor shape (num_envs, num_agents, feature)
        if isinstance(raw_obs, (tuple, list)):
            # per-agent entries
            self.obs_is_tuple = True
            # each entry could be torch tensor or numpy array
            first = raw_obs[0]
            first_np = first.detach().cpu().numpy() if hasattr(first, "detach") else np.asarray(first)
            self.num_envs = first_np.shape[0]
            # obs per agent shape: (num_envs, obs_dim)
            self.num_agents = len(raw_obs)
            self.obs_dim = first_np.shape[1]
            self._obs_format = "per_agent_tuple"
        else:
            # assume ndarray / torch tensor shape either (num_envs, num_agents, obs_dim) or (num_envs, obs_dim)
            arr = raw_obs.detach().cpu().numpy() if hasattr(raw_obs, "detach") else np.asarray(raw_obs)
            if arr.ndim == 3:
                self.num_envs, self.num_agents, self.obs_dim = arr.shape
                self._obs_format = "batch_agent_feature"
            elif arr.ndim == 2:
                # maybe flattened per env: try to get num_agents from env if available
                # fallback: treat as (num_envs, obs_dim) with num_agents=1
                self.num_envs = arr.shape[0]
                self.num_agents = getattr(self.env, "n_agents", 1)
                self.obs_dim = arr.shape[1] // self.num_agents if self.num_agents > 1 else arr.shape[1]
                self._obs_format = "batch_flat"
            else:
                raise RuntimeError(f"Unsupported obs ndim: {arr.ndim}")

            self.obs_is_tuple = False

        # action space info: ask env.action_space
        a_sp = self.env.action_space
        # new vmas action_space might be a gymnasium type. We attempt to sample to inspect.
        sample = self.env.action_space.sample()
        if isinstance(sample, (int, np.integer)):
            self.is_discrete = True
            self.action_dim = 1
            self.n_actions = int(sample)  # maybe wrong; used only if needed
        else:
            sample_arr = sample.detach().cpu().numpy() if hasattr(sample, "detach") else np.asarray(sample)
            # if sample shape is (num_envs, num_agents, dim) or (num_agents, dim)
            if sample_arr.ndim == 3:
                self.action_dim = sample_arr.shape[2]
            elif sample_arr.ndim == 2:
                # maybe per-env per-agent (num_envs, num_agents*dim) or (num_envs, action_dim)
                if sample_arr.shape[1] % self.num_agents == 0:
                    self.action_dim = sample_arr.shape[1] // self.num_agents
                else:
                    self.action_dim = sample_arr.shape[1]
            else:
                # fallback 1
                self.action_dim = 1
            self.is_discrete = False

    def reset(self) -> torch.Tensor:
        raw = self.env.reset()
        self._last_obs = self._to_tensor(raw)
        return self._last_obs

    def step(self, actions):
        # actions: (num_envs, num_agents, action_dim)
        action_tuple = tuple(
            torch.from_numpy(actions[:, i, :]).to(self.device)
            for i in range(self.num_agents)
        )

        obs, rewards, dones, infos = self.env.step(action_tuple)

        # obs: tuple[num_agents] of (num_envs, obs_dim)
        obs = torch.stack(obs, dim=1)  # (num_envs, num_agents, obs_dim)

        # rewards: list[num_agents] of (num_envs,)
        # === 核心修复在这里 ===
        rewards_tensor = torch.stack(rewards, dim=0)      # (num_agents, num_envs)
        rewards_env = rewards_tensor.mean(dim=0)           # (num_envs,)
        # ---- reward scaling (important for PPO) ----
        rewards_env = rewards_env * 10.0
        rewards_np = rewards_env.cpu().numpy()

        # dones: (num_envs,)
        dones_np = dones.cpu().numpy()

        return obs, rewards_np, dones_np, infos


    def _to_tensor(self, raw_obs):
        # produce torch.FloatTensor shape (num_envs, num_agents, obs_dim)
        if isinstance(raw_obs, (tuple, list)):
            # list of per-agent (num_envs, obs_dim)
            arrs = []
            for a in raw_obs:
                a_np = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
                arrs.append(a_np)
            stacked = np.stack(arrs, axis=1)  # (num_envs, num_agents, obs_dim)
            return torch.from_numpy(stacked).float().to(self.device)
        else:
            arr = raw_obs.detach().cpu().numpy() if hasattr(raw_obs, "detach") else np.asarray(raw_obs)
            if arr.ndim == 3:
                return torch.from_numpy(arr).float().to(self.device)
            elif arr.ndim == 2:
                # (num_envs, num_agents*obs_dim) -> reshape
                if arr.shape[1] == self.num_agents * self.obs_dim:
                    return torch.from_numpy(arr.reshape(arr.shape[0], self.num_agents, self.obs_dim)).float().to(self.device)
                else:
                    return torch.from_numpy(arr).float().to(self.device)
            else:
                raise RuntimeError("Unsupported obs shape in _to_tensor")

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

