# experiments/transport/mappo/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    Decentralized policy π(a_i | o_i)
    Shared across all agents
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs):
        x = self.net(obs)
        mean = self.mean(x)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std


class Critic(nn.Module):
    """
    Centralized value function V(s)
    Input: joint observation of all agents
    """
    def __init__(self, joint_obs_dim, hidden_dim=256):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(joint_obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, joint_obs):
        return self.net(joint_obs).squeeze(-1)
