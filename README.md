# Reinforcement Learning — ISIS-4222 (Universidad de los Andes)

Personal coursework repository for **ISIS-4222 – Reinforcement Learning**, a graduate course in the MSc program in Systems Engineering and Computing at [Universidad de los Andes](https://uniandes.edu.co). It contains my assignment solutions, analysis notebooks, supporting Python scripts, lecture slides, and supplementary reading material.

**Instructor:** Nicolás Cardozo (`n.cardozo@uniandes.edu.co`)

## Overview

This course covers the theoretical foundations and practical implementation of reinforcement learning, from tabular methods on classic environments to deep RL on Gymnasium and MuJoCo tasks. The progression follows Sutton & Barto and deep RL practice with [Stable Baselines3](https://stable-baselines3.readthedocs.io/).

| Area | Topics covered in this repo |
|------|-----------------------------|
| Foundations | Multi-armed bandits, MDPs, GridWorld |
| Dynamic programming | Value iteration, policy iteration |
| Model-free (tabular) | Monte Carlo, TD learning, SARSA, Q-learning |
| Deep RL | DQN, Double DQN, REINFORCE, A2C, SAC, PPO, TRPO, DDPG, TD3 |
| Environments | GridWorld, CartPole, Atari (Freeway, Atlantis), MuJoCo (Hopper, Ant, Reacher, Half Cheetah) |

## Repository structure

```
.
├── Assignments/          # Jupyter notebooks (solutions + analysis)
│   ├── scripts/          # Reusable RL implementations
│   └── img/              # Environment diagrams
├── Lectures/             # Course slide decks (PDF)
├── Reading Material/     # Survey papers on advanced RL topics
├── pyproject.toml        # Project dependencies
└── uv.lock               # Locked dependency versions
```

## Assignments

| # | Notebook(s) | Topic | Key implementation |
|---|-------------|-------|-------------------|
| 1 | `Assignment 1.ipynb` | K-armed bandits | Greedy, ε-decay, non-stationary rewards |
| 2 | `Assignment 2.ipynb` | GridWorld as an MDP | Environment modeling, transitions, rewards |
| 3 | `Assignment 3 - Value Iteration.ipynb`, `Assignment 3 - Policy Iteration.ipynb` | Dynamic programming | `scripts/value_iteration.py`, `scripts/policy_iteration.py` |
| 4 | `Assignment 4.ipynb` | Monte Carlo control | First-visit MC with ε-greedy policy (`scripts/mcm.py`) |
| 5 | `Assignment 5 - TD.ipynb`, `Assignment 5 - SARSA.ipynb` | Temporal-difference learning | `scripts/td_learning.py`, `scripts/sarsa_agent.py` |
| 6 | `Assignment 6 - Q Learning.ipynb` | Q-learning (off-policy) | `scripts/q_learning.py` — Cliff Walking, Four Rooms, Locked Door, Taxi |
| 7 | `Assignment 7 - DQN.ipynb`, `Assignment 7 - DDQN.ipynb` | Function approximation & DQN | CartPole (tabular vs neural), Freeway (DQN / Double DQN via SB3) |
| 8 | `Assignment 8.ipynb` | Policy gradients | REINFORCE on Atari Atlantis |
| 9 | `Assignment 9.ipynb` | Actor-critic methods | A2C and SAC on MuJoCo Hopper & Ant |
| 10 | `Assignment 10.ipynb` | Trust-region policy optimization | PPO and TRPO on MuJoCo Hopper & Ant |
| 11 | `Assignment 11.ipynb` | Continuous control | DDPG and TD3 on MuJoCo Reacher, Ant, Half Cheetah |

## Lectures

Slide decks included under `Lectures/`:

| File | Topic |
|------|-------|
| `RL_syllabus.pdf` | Course syllabus |
| `0. Logistics.pdf` | Logistics |
| `1.1. Introduction.pdf`, `1.2. Advanced topics in RL.pdf` | Introduction |
| `2.bandits.pdf` | Multi-armed bandits |
| `3.mdps.pdf`, `4.policies.pdf`, `5.modelos.pdf` | MDPs, policies, models |
| `6.td.pdf`, `7.qlearning.pdf` | TD learning, Q-learning |
| `v8.1.options.pdf`, `9.w-learning.pdf` | Options, W-learning |
| `10.neural_networks.pdf`, `11.dqn.pdf` | Neural networks, DQN |
| `12.Policy-gradient.pdf`, `13.Actor-critic.pdf` | Policy gradients, actor-critic |
| `14.TRPO-PPO-ACER.pdf`, `15.DDPG-TD3.pdf` | TRPO/PPO, DDPG/TD3 |

## Reading material

Survey and reference papers on advanced RL topics (`Reading Material/`):

- Deep Reinforcement Learning and its Neuroscientific Implications
- Hierarchical Reinforcement Learning: A Survey
- Explainable reinforcement learning
- Inverse reinforcement learning
- Lifelong / continual reinforcement learning
- Multi-agent reinforcement learning
- Multi-objective reinforcement learning
- Transfer learning in reinforcement learning

## Getting started

### Prerequisites

- Python **3.14** (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) (recommended) or another PEP 517 installer

### Installation

```bash
git clone git@github.com:jsurrea/Reinforcement-Learning-Uniandes.git
cd Reinforcement-Learning-Uniandes

uv sync
```

### Running notebooks

```bash
uv run jupyter notebook
# or
uv run jupyter lab
```

Open notebooks from `Assignments/`. Earlier assignments use custom Python scripts in `Assignments/scripts/`; later ones rely on Gymnasium, Stable Baselines3, and (for Atari) AutoROM ROM downloads.

**Notes:**

- Atari assignments (7–8) require accepting the AutoROM license on first run.
- MuJoCo environments (assignments 9–11) need a working MuJoCo/Gymnasium setup; GPU acceleration is recommended for training.
- Some notebooks embed training outputs and rendered videos; re-running deep RL cells can take significant time and compute.

### Core dependencies

| Package | Role |
|---------|------|
| `gymnasium[classic-control]` | RL environments |
| `stable-baselines3`, `sb3-contrib` | Deep RL algorithms (DQN, PPO, TRPO, SAC, DDPG, TD3, …) |
| `ale-py`, `autorom` | Atari 2600 environments |
| `matplotlib`, `numpy` | Plotting and numerics |
| `torch` | Neural network backend (via SB3) |

## References

**Primary textbooks (course syllabus):**

1. Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.)
2. Lapan, M. *Deep Reinforcement Learning Hands-On*

Assignment notebooks draw on materials from the [MAIA4361 deep RL course repository](https://github.com/MAIA4361-Aprendizaje-refuerzo-profundo/Notebooks_Tareas).

## Disclaimer

Assignment prompts, lecture slides, and reading papers are course materials from Universidad de los Andes. Solutions and analysis in this repository are my own work, shared for study and portfolio purposes. If you are currently enrolled in the course, follow your institution's academic integrity policies.

## License

This repository is released under the [MIT License](LICENSE). Copyright (c) 2026 Sebastian Urrea.
