"""
ddpg_agent.py — DDPG Agent for continuous action spaces.

Implements Deep Deterministic Policy Gradient (DDPG):
  Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016.

Components
----------
  Agent         : Actor-Critic DDPG agent with soft-update target networks
  ReplayBuffer  : Uniform experience replay buffer
  OUNoise       : Ornstein-Uhlenbeck process for temporally correlated exploration noise
"""

import copy
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Actor, Critic

# ── Hyperparameters ────────────────────────────────────────────────────────────
BUFFER_SIZE  = int(1e6)   # replay buffer capacity
BATCH_SIZE   = 128        # mini-batch size
GAMMA        = 0.99       # discount factor
TAU          = 1e-3       # soft-update interpolation rate
LR_ACTOR     = 1e-4       # actor learning rate
LR_CRITIC    = 1e-3       # critic learning rate
WEIGHT_DECAY = 0.0        # L2 weight decay on critic
UPDATE_EVERY = 20         # env steps between learning updates
UPDATE_TIMES = 10         # learning passes per update trigger

# ── Device ─────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# ══════════════════════════════════════════════════════════════════════════════
class Agent:
    """
    DDPG Agent — handles multiple parallel agents (e.g. 20-agent Reacher).

    Parameters
    ----------
    state_size  : int – observation dimensionality (33 for Reacher)
    action_size : int – action dimensionality (4 for Reacher)
    n_agents    : int – number of parallel agents in the environment
    seed        : int – random seed
    """

    def __init__(self, state_size: int, action_size: int,
                 n_agents: int = 1, seed: int = 0):
        self.state_size  = state_size
        self.action_size = action_size
        self.n_agents    = n_agents
        random.seed(seed)
        np.random.seed(seed)

        # ── Actor: local + target ──────────────────────────────────────────
        self.actor_local  = Actor(state_size, action_size, seed).to(device)
        self.actor_target = Actor(state_size, action_size, seed).to(device)
        self.actor_optimizer = optim.Adam(
            self.actor_local.parameters(), lr=LR_ACTOR)

        # ── Critic: local + target ─────────────────────────────────────────
        self.critic_local  = Critic(state_size, action_size, seed).to(device)
        self.critic_target = Critic(state_size, action_size, seed).to(device)
        self.critic_optimizer = optim.Adam(
            self.critic_local.parameters(), lr=LR_CRITIC,
            weight_decay=WEIGHT_DECAY)

        # Hard-copy initial weights to target networks
        self._hard_copy(self.actor_local,  self.actor_target)
        self._hard_copy(self.critic_local, self.critic_target)

        # ── Exploration noise (one per parallel agent) ─────────────────────
        self.noise = OUNoise((n_agents, action_size), seed)

        # ── Shared replay buffer ───────────────────────────────────────────
        self.memory = ReplayBuffer(action_size, BUFFER_SIZE, BATCH_SIZE, seed)

        self.t_step = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def step(self, states, actions, rewards, next_states, dones):
        """
        Save experiences from all parallel agents; trigger learning.

        Parameters  (all shape: [n_agents, *])
        ----------
        states      : np.ndarray
        actions     : np.ndarray
        rewards     : np.ndarray
        next_states : np.ndarray
        dones       : np.ndarray
        """
        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.memory.add(s, a, r, ns, d)

        self.t_step += 1
        if (self.t_step % UPDATE_EVERY == 0
                and len(self.memory) >= BATCH_SIZE):
            for _ in range(UPDATE_TIMES):
                experiences = self.memory.sample()
                self._learn(experiences, GAMMA)

    def act(self, states, add_noise: bool = True) -> np.ndarray:
        """
        Return actions for a batch of states (one per parallel agent).

        Parameters
        ----------
        states    : np.ndarray, shape (n_agents, state_size)
        add_noise : bool – add OU noise during training

        Returns
        -------
        np.ndarray, shape (n_agents, action_size), clipped to [−1, 1]
        """
        states_t = torch.from_numpy(states).float().to(device)

        self.actor_local.eval()
        with torch.no_grad():
            actions = self.actor_local(states_t).cpu().data.numpy()
        self.actor_local.train()

        if add_noise:
            actions += self.noise.sample()

        return np.clip(actions, -1.0, 1.0)

    def reset(self):
        """Reset OU noise at episode start."""
        self.noise.reset()

    # ── Internal learning ─────────────────────────────────────────────────────

    def _learn(self, experiences, gamma: float):
        """
        Update actor and critic networks from a mini-batch of experiences.

        Critic target:
            y = r + γ · Q̂(s', μ̂(s'); θ_c⁻)
        Critic loss:  MSE(Q(s,a;θ_c), y)

        Actor loss:   −mean(Q(s, μ(s;θ_a); θ_c))
        (gradient ascent on expected Q — maximise actor's Q-value)

        Both target networks are soft-updated after each learning step.
        """
        states, actions, rewards, next_states, dones = experiences

        # ── Critic update ──────────────────────────────────────────────────
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            Q_targets_next = self.critic_target(next_states, next_actions)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))

        Q_expected = self.critic_local(states, actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1.0)
        self.critic_optimizer.step()

        # ── Actor update ───────────────────────────────────────────────────
        actions_pred = self.actor_local(states)
        actor_loss   = -self.critic_local(states, actions_pred).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ── Soft update both target networks ──────────────────────────────
        self._soft_update(self.critic_local, self.critic_target, TAU)
        self._soft_update(self.actor_local,  self.actor_target,  TAU)

    @staticmethod
    def _soft_update(local_model, target_model, tau: float):
        """θ_target ← τ·θ_local + (1−τ)·θ_target"""
        for tp, lp in zip(target_model.parameters(), local_model.parameters()):
            tp.data.copy_(tau * lp.data + (1.0 - tau) * tp.data)

    @staticmethod
    def _hard_copy(source, target):
        """Copy all weights from source to target (used for initialisation)."""
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(sp.data)


# ══════════════════════════════════════════════════════════════════════════════
class OUNoise:
    """
    Ornstein-Uhlenbeck process.

    Generates temporally correlated noise suited for physical control tasks.
    dxₜ = θ(μ − xₜ)dt + σ dWₜ

    Parameters
    ----------
    size  : tuple – shape of the noise vector (n_agents, action_size)
    seed  : int
    mu    : float – mean reversion target (0 = zero-centred)
    theta : float – mean reversion speed
    sigma : float – noise magnitude
    """

    def __init__(self, size, seed, mu: float = 0.0,
                 theta: float = 0.15, sigma: float = 0.1):
        self.mu    = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.size  = size
        np.random.seed(seed)
        self.reset()

    def reset(self):
        """Reset internal state to mean μ."""
        self.state = copy.copy(self.mu)

    def sample(self) -> np.ndarray:
        """Update and return the next noise sample."""
        x  = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(*self.size)
        self.state = x + dx
        return self.state


# ══════════════════════════════════════════════════════════════════════════════
Experience = namedtuple(
    "Experience",
    field_names=["state", "action", "reward", "next_state", "done"]
)


class ReplayBuffer:
    """
    Uniform random experience replay buffer.

    Parameters
    ----------
    action_size : int  – action dimensionality
    buffer_size : int  – maximum capacity
    batch_size  : int  – mini-batch size
    seed        : int  – random seed
    """

    def __init__(self, action_size: int, buffer_size: int,
                 batch_size: int, seed: int = 0):
        self.action_size = action_size
        self.memory      = deque(maxlen=buffer_size)
        self.batch_size  = batch_size
        random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        self.memory.append(Experience(state, action, reward, next_state, done))

    def sample(self):
        """
        Draw a random mini-batch.

        Returns
        -------
        tuple of torch.Tensors: (states, actions, rewards, next_states, dones)
        """
        exps = random.sample(self.memory, k=self.batch_size)

        states      = torch.from_numpy(
            np.vstack([e.state      for e in exps if e is not None])
        ).float().to(device)
        actions     = torch.from_numpy(
            np.vstack([e.action     for e in exps if e is not None])
        ).float().to(device)
        rewards     = torch.from_numpy(
            np.vstack([e.reward     for e in exps if e is not None])
        ).float().to(device)
        next_states = torch.from_numpy(
            np.vstack([e.next_state for e in exps if e is not None])
        ).float().to(device)
        dones       = torch.from_numpy(
            np.vstack([e.done       for e in exps if e is not None]).astype(np.uint8)
        ).float().to(device)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.memory)
