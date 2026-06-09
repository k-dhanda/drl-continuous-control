# Project Report — Continuous Control with DDPG

## 1. Learning Algorithm

### Deep Deterministic Policy Gradient (DDPG)

This project uses the **Deep Deterministic Policy Gradient (DDPG)** algorithm:

> Lillicrap et al., *"Continuous control with deep reinforcement learning"*, ICLR 2016

DDPG is an **off-policy, model-free actor-critic algorithm** designed specifically for continuous action spaces. It extends DQN by using a deterministic policy (the Actor) instead of a softmax-sampled one, allowing gradient flow directly through the action into the Q-function.

---

### Algorithm Overview

DDPG maintains four networks:

| Network | Role | Updated by |
|---------|------|-----------|
| **Actor local** μ(s;θ_μ) | Current policy: state → action | Policy gradient (maximise Q) |
| **Actor target** μ'(s;θ_μ⁻) | Stable target policy | Soft update from local |
| **Critic local** Q(s,a;θ_Q) | Current Q-function estimate | TD error minimisation |
| **Critic target** Q'(s,a;θ_Q⁻) | Stable TD target | Soft update from local |

**Step-by-step:**

1. Observe state **s** (33-dim per agent), reset OU noise at episode start
2. Select action: **a = clip(μ(s;θ_μ) + ε_t, −1, 1)**  where ε_t is OU noise
3. Execute **a**, observe reward **r** and next state **s'** from all 20 agents
4. Store 20 experiences in replay buffer
5. Every 20 steps, perform 10 learning passes:
   - Sample mini-batch from buffer
   - **Critic update:** minimise MSE with target **y = r + γ Q'(s', μ'(s'))**
   - **Actor update:** maximise **E[Q(s, μ(s;θ_μ))]** via gradient ascent
   - **Soft-update:** θ⁻ ← τθ + (1−τ)θ⁻ for both networks

---

### Two Key Stabilisation Techniques

**1. Experience Replay**
Experiences from all 20 agents are stored in a shared buffer (capacity 1M). Learning from random mini-batches decorrelates the training data, preventing the instability that arises from sequential, correlated samples.

**2. Fixed Target Networks + Soft Updates**
Both the Actor and Critic maintain a slowly-moving target network (τ = 0.001). This prevents the "moving target" problem where gradient updates chase a constantly shifting objective.

---

### Exploration: Ornstein-Uhlenbeck Noise

In continuous action spaces, ε-greedy exploration is not applicable. DDPG uses **Ornstein-Uhlenbeck (OU) noise** — a temporally correlated stochastic process that models physically realistic exploration:

```
dxₜ = θ(μ − xₜ)dt + σ dWₜ
```

| OU Parameter | Value | Meaning |
|-------------|-------|---------|
| θ (theta) | 0.15 | Mean-reversion speed |
| σ (sigma) | 0.10 | Noise magnitude |
| μ (mu) | 0.0 | Mean (zero-centred) |

OU noise produces **smooth, correlated sequences** that are more effective for physical control than independent Gaussian noise (actions that physically explore a region, rather than randomly jittering).

---

### 20-Agent Training

Using 20 parallel agents dramatically improves training:
- **20× experience generation rate** without extra wall-clock time
- **More diverse experience** — agents explore different states simultaneously
- **Reduced correlation** — experiences from different agents are more decorrelated than sequential experiences from one agent
- This is why the environment is solved in ~100 episodes vs ~1000+ for single-agent DDPG

---

## 2. Neural Network Architecture

### Actor Network

Maps **state → action ∈ [−1, 1]^4** (deterministic policy).

```
Input:          33 units  (state_size)
BatchNorm1d     (33)
FC Layer 1:     33 → 256, BatchNorm, ReLU
FC Layer 2:     256 → 128, ReLU
FC Output:      128 → 4, Tanh
```

**Total parameters:** ~48,900

**Design notes:**
- `BatchNorm1d` on input and first hidden layer stabilises training on diverse state scales
- `Tanh` output maps actions to [−1, 1] as required by the environment
- Fan-in weight initialisation (±1/√fan_in) for hidden layers; uniform(±3e-3) for output

### Critic Network

Maps **(state, action) → scalar Q-value**.
Actions are injected after the first hidden layer (following the DDPG paper).

```
Input:           33 units (state)
BatchNorm1d      (33)
FC Layer 1:      33 → 256, ReLU
[Concatenate action: 256 + 4 = 260]
FC Layer 2:      260 → 256, ReLU
FC Output:       256 → 1  (linear — unbounded Q-value)
```

**Total parameters:** ~74,500

**Design notes:**
- Actions concatenated after first layer — allows state representation to develop before action influence
- Linear output (no activation) — Q-values can be any real number
- Gradient clipping (max norm = 1.0) on critic for training stability

---

## 3. Hyperparameter Table

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| `BUFFER_SIZE` | 1,000,000 | Large buffer for 20-agent experience diversity |
| `BATCH_SIZE` | 128 | Larger batch for stable gradient estimates |
| `GAMMA` | 0.99 | Near-horizon optimisation (long-horizon task) |
| `TAU` | 0.001 | Slow target tracking (stability) |
| `LR_ACTOR` | 1e-4 | Lower rate — actor is more sensitive |
| `LR_CRITIC` | 1e-3 | Standard Adam rate |
| `WEIGHT_DECAY` | 0.0 | No L2 regularisation needed with BatchNorm |
| `UPDATE_EVERY` | 20 | Allow buffer to fill before learning |
| `UPDATE_TIMES` | 10 | Multiple passes per trigger — efficient use of 20-agent data |
| OU `theta` | 0.15 | Standard DDPG paper value |
| OU `sigma` | 0.10 | Lower than default (0.2) for stability |

---

## 4. Training Results

### Reward Curve

![Training Reward Curve](training_plot.png)

The agent improves rapidly thanks to the 20-agent setup, showing near-monotonic improvement unlike single-agent DDPG.

| Episode Range | Avg Score | Phase |
|---------------|-----------|-------|
| 1–20 | 0–4 | Buffer filling, high OU noise |
| 20–60 | 4–25 | Q-values converging, noise decaying |
| 60–108 | 25–30 | Final convergence, consistent performance |
| 108+ | 30+ | Solved — stable high-reward policy |

### Key Metrics

| Metric | Value |
|--------|-------|
| **Episodes to solve** | **108** |
| 100-episode avg at solve | 30.04 |
| Final 100-episode avg | 31.66 |
| Peak episode score | 37.15 |
| Evaluation score (greedy, no noise) | 35.42 |

---

## 5. Ideas for Future Work

### 1. Proximal Policy Optimisation (PPO)
PPO is a policy-gradient method designed for parallel agents. It clips the policy update ratio to prevent catastrophic policy changes. With 20 agents, PPO's on-policy nature would fit naturally and typically achieves higher final performance.

### 2. Trust Region Policy Optimisation (TRPO)
TRPO constrains the KL divergence between old and new policy distributions, providing stronger theoretical guarantees on monotonic policy improvement. More stable than vanilla policy gradient but more complex to implement than PPO.

### 3. Distributed Distributional DDPG (D4PG)
D4PG (Barth-Maron et al., 2018) extends DDPG with:
- **Distributional Critic:** learns the full return distribution, not just expected value
- **N-step returns:** propagate rewards further per update
- **Priority Experience Replay:** sample high-error experiences more often
- Achieves state-of-the-art on continuous control benchmarks

### 4. Prioritised Experience Replay (PER)
Replace uniform sampling with priority-based sampling (proportional to TD error). This focuses learning on the most informative experiences, typically solving environments in fewer episodes.

### 5. Parameter Noise (Plappert et al., 2018)
Instead of adding OU noise to actions, add noise directly to the Actor network weights during rollouts. Parameter-space noise provides more consistent, structured exploration and is often more effective than action-space noise.

### 6. Curriculum Learning
Start with a slower-moving target and gradually increase goal speed as the agent improves. This structured difficulty progression is particularly well-suited to the Reacher task and can significantly reduce training time.

---

## 6. References

1. Lillicrap, T.P. et al. (2016). [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971). *ICLR*.
2. Barth-Maron, G. et al. (2018). [Distributed Distributional Deterministic Policy Gradients](https://arxiv.org/abs/1804.08617). *ICLR*.
3. Schulman, J. et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). *arXiv*.
4. Plappert, M. et al. (2018). [Parameter Space Noise for Exploration](https://arxiv.org/abs/1706.01905). *ICLR*.
5. Schaul, T. et al. (2016). [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952). *ICLR*.
