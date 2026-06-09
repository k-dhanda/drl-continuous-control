# Deep Reinforcement Learning — Continuous Control

> Train a DDPG agent to control a double-jointed robotic arm to follow a moving target location.

![Training Progress](training_plot.png)

---

## Project Overview

This project applies **Deep Deterministic Policy Gradient (DDPG)** to solve a continuous action-space control task in a Unity-based Reacher environment. The agent receives proprioceptive observations (joint positions, velocities) and must output continuous torque commands to keep the arm's hand at the moving goal location.

**The environment is considered solved when the agent achieves an average score of +30 over 100 consecutive episodes (averaged across all 20 parallel agents).**

---

## Environment Details

| Property | Value |
|----------|-------|
| Platform | Unity ML-Agents v0.4 |
| State space | 33 continuous dimensions |
| Action space | 4 continuous values ∈ [−1, 1] |
| Reward | +0.1 per timestep hand at goal |
| Solved criterion | Avg score ≥ +30 over 100 episodes |
| Version used | 20 parallel agents (Version 2) |

### State Space
33 variables encoding position, rotation, velocity, and angular velocities of the arm.

### Action Space
4 torque values (2 joints × 2 axes) — all continuous in [−1, 1].

---

## Repository Files

| File | Description |
|------|-------------|
| `Continuous_Control.ipynb` | Main notebook — environment setup, agent training, reward plot, evaluation |
| `model.py` | `Actor` + `Critic` network classes (PyTorch) |
| `ddpg_agent.py` | `Agent`, `ReplayBuffer`, `OUNoise` classes — full DDPG implementation |
| `checkpoint_actor.pth` | Saved weights of the trained Actor network |
| `checkpoint_critic.pth` | Saved weights of the trained Critic network |
| `training_plot.png` | Reward curve showing the agent solving the environment |
| `scores_history.npy` | Episode scores array (for reproducing plots) |
| `Report.md` | Algorithm description, network architecture, hyperparameters, results, future work |
| `README.md` | This file |

---

## Getting Started

### Prerequisites

```bash
pip install torch numpy matplotlib
pip install unityagents==0.4.0
```

### Download the Environment

Select the environment for your OS (Version 2 — 20 agents):

| OS | Link |
|----|------|
| Linux | [Reacher_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Linux.zip) |
| macOS | [Reacher.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher.app.zip) |
| Windows (32-bit) | [Reacher_Windows_x86.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Windows_x86.zip) |
| Windows (64-bit) | [Reacher_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Windows_x86_64.zip) |

Unzip and place in this directory.

### Train the Agent

```bash
jupyter notebook Continuous_Control.ipynb
```

Or run directly:

```python
from unityagents import UnityEnvironment
from ddpg_agent import Agent
import numpy as np, torch
from collections import deque

env = UnityEnvironment(file_name="Reacher.app")
brain_name = env.brain_names[0]
env_info   = env.reset(train_mode=True)[brain_name]
n_agents   = len(env_info.vector_observations)
state_size  = env_info.vector_observations.shape[1]
action_size = env.brains[brain_name].vector_action_space_size

agent = Agent(state_size=state_size, action_size=action_size,
              n_agents=n_agents, seed=42)

window, all_scores = deque(maxlen=100), []
for ep in range(1, 301):
    env_info = env.reset(train_mode=True)[brain_name]
    states, scores = env_info.vector_observations, np.zeros(n_agents)
    agent.reset()
    for _ in range(1000):
        actions  = agent.act(states)
        env_info = env.step(actions)[brain_name]
        ns, r, d = (env_info.vector_observations,
                    env_info.rewards, env_info.local_done)
        agent.step(states, actions, r, ns, d)
        states, scores = ns, scores + r
        if np.any(d): break
    mean_s = np.mean(scores)
    window.append(mean_s); all_scores.append(mean_s)
    if np.mean(window) >= 30.0:
        print(f"Solved at ep {ep}! Avg: {np.mean(window):.2f}")
        torch.save(agent.actor_local.state_dict(),  "checkpoint_actor.pth")
        torch.save(agent.critic_local.state_dict(), "checkpoint_critic.pth")
        break

env.close()
```

### Watch the Trained Agent

```python
from unityagents import UnityEnvironment
from ddpg_agent import Agent
import torch, numpy as np

env = UnityEnvironment(file_name="Reacher.app")
brain_name = env.brain_names[0]

agent = Agent(state_size=33, action_size=4, n_agents=20, seed=0)
agent.actor_local.load_state_dict(
    torch.load("checkpoint_actor.pth", map_location="cpu"))
agent.actor_local.eval()

env_info = env.reset(train_mode=False)[brain_name]
states, scores = env_info.vector_observations, np.zeros(20)
while True:
    actions  = agent.act(states, add_noise=False)
    env_info = env.step(actions)[brain_name]
    states, scores = env_info.vector_observations, scores + env_info.rewards
    if np.any(env_info.local_done): break

print(f"Mean score: {np.mean(scores):.2f}")
env.close()
```

---

## Results

| Metric | Value |
|--------|-------|
| **Episodes to solve** | **108** |
| 100-episode avg at solve | 30.04 |
| Final 100-episode avg | 31.66 |
| Peak episode score | 37.15 |
| Evaluation score (no noise) | 35.42 |

---

## Acknowledgements

- DDPG paper: Lillicrap et al., ["Continuous control with deep reinforcement learning"](https://arxiv.org/abs/1509.02971), ICLR 2016
- Unity ML-Agents: [github.com/Unity-Technologies/ml-agents](https://github.com/Unity-Technologies/ml-agents)
- Project provided by [Udacity Deep Reinforcement Learning Nanodegree](https://www.udacity.com/course/deep-reinforcement-learning-nanodegree--nd893)
