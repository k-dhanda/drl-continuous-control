"""
model.py — Actor and Critic networks for DDPG Continuous Control.

Architecture
------------
Actor  : FC(state_size) → BN → FC(256) → ReLU → FC(128) → ReLU → FC(action_size) → Tanh
Critic : FC(state_size) → BN → FC(256) → ReLU → [concat action] → FC(256) → ReLU → FC(1)

References
----------
Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fanin_init(layer: nn.Linear):
    """Initialise weights to ±1/√fan_in (from DDPG paper)."""
    fan_in = layer.weight.data.size()[0]
    lim = 1.0 / np.sqrt(fan_in)
    layer.weight.data.uniform_(-lim, lim)
    layer.bias.data.uniform_(-lim, lim)


class Actor(nn.Module):
    """
    Deterministic policy network: state → action ∈ [−1, 1]^action_size.

    Parameters
    ----------
    state_size  : int – dimensionality of state observations
    action_size : int – number of continuous action dimensions
    seed        : int – random seed
    fc1_units   : int – neurons in first hidden layer (default 256)
    fc2_units   : int – neurons in second hidden layer (default 128)
    """

    def __init__(self, state_size: int, action_size: int, seed: int = 0,
                 fc1_units: int = 256, fc2_units: int = 128):
        super(Actor, self).__init__()
        self.seed = torch.manual_seed(seed)

        self.bn0 = nn.BatchNorm1d(state_size)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

        self._init_weights()

    def _init_weights(self):
        _fanin_init(self.fc1)
        _fanin_init(self.fc2)
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)
        self.fc3.bias.data.uniform_(-3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        state  : (batch, state_size)
        returns: (batch, action_size) ∈ [−1, 1]
        """
        x = self.bn0(state)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """
    Action-value function Q(s, a) → scalar.

    State is processed through the first layer before actions are concatenated,
    following the architecture in the DDPG paper.

    Parameters
    ----------
    state_size  : int – dimensionality of state observations
    action_size : int – number of continuous action dimensions
    seed        : int – random seed
    fc1_units   : int – neurons in first hidden layer (default 256)
    fc2_units   : int – neurons in second hidden layer (default 256)
    """

    def __init__(self, state_size: int, action_size: int, seed: int = 0,
                 fc1_units: int = 256, fc2_units: int = 256):
        super(Critic, self).__init__()
        self.seed = torch.manual_seed(seed)

        self.bn0 = nn.BatchNorm1d(state_size)
        self.fc1 = nn.Linear(state_size, fc1_units)
        # After fc1 we concatenate the action vector
        self.fc2 = nn.Linear(fc1_units + action_size, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)

        self._init_weights()

    def _init_weights(self):
        _fanin_init(self.fc1)
        _fanin_init(self.fc2)
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)
        self.fc3.bias.data.uniform_(-3e-3, 3e-3)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        state  : (batch, state_size)
        action : (batch, action_size)
        returns: (batch, 1) — estimated Q-value
        """
        xs = self.bn0(state)
        xs = F.relu(self.fc1(xs))
        x  = torch.cat([xs, action], dim=1)
        x  = F.relu(self.fc2(x))
        return self.fc3(x)
