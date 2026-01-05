# experiments/optimized/mappo_rs/reward_shaping.py
import numpy as np

def shaped_reward(obs, prev_obs, reward, info, cooperative_weight=1.0, subgoal_weight=0.1):
    """
    Reward shaping function for MAPPO_RS:
    - Adds sub-goal reward based on progress
    - Adds cooperative bonus if agents are aligned/near each other or target

    Args:
        obs: current observation (num_envs, num_agents, obs_dim)
        prev_obs: previous observation (num_envs, num_agents, obs_dim)
        reward: original environment reward (num_envs,)
        info: info dict from env.step()
        cooperative_weight: weight of cooperative bonus
        subgoal_weight: weight of progress reward
    Returns:
        shaped_reward: np.ndarray, same shape as reward
    """
    num_envs, num_agents, _ = obs.shape
    shaped = reward.copy()

    # --- Subgoal reward: measure progress toward goal ---
    # assuming obs[..., :3] contains agent position, obs[..., -3:] goal position
    for e in range(num_envs):
        for a in range(num_agents):
            agent_pos = obs[e, a, :3]
            prev_pos = prev_obs[e, a, :3]
            goal_pos = obs[e, a, -3:]  # last 3 dims as goal
            prev_dist = np.linalg.norm(prev_pos - goal_pos)
            cur_dist = np.linalg.norm(agent_pos - goal_pos)
            shaped[e] += subgoal_weight * (prev_dist - cur_dist)  # positive if closer to goal

    # --- Cooperative bonus: distance between agents ---
    for e in range(num_envs):
        agent1_pos = obs[e, 0, :3]
        agent2_pos = obs[e, 1, :3]
        dist = np.linalg.norm(agent1_pos - agent2_pos)
        shaped[e] += cooperative_weight * np.exp(-dist)  # closer -> higher reward

    return shaped
