import random
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

try:
    from value_iteration import GridWorldMDP, plot_values_and_policy
except ImportError:
    from scripts.value_iteration import GridWorldMDP, plot_values_and_policy


# ---------------------------------------------------------------------------
# Asymmetric-noise GridWorld for TD learning
# ---------------------------------------------------------------------------


class AsymmetricGridWorld(GridWorldMDP):
    """
    GridWorld with asymmetric noise for TD learning.

    The agent does NOT know the true noise model. Internally:
      - Actions down/left succeed with probability 0.8 (noise = 0.2)
      - Actions up/right succeed with probability 0.7 (noise = 0.3)

    The remaining probability is split equally among the other 3 directions.
    If the resulting cell is a wall or out-of-bounds, the agent stays put.
    """

    _ACTION_NOISE = {
        "up": 0.3,
        "down": 0.2,
        "left": 0.2,
        "right": 0.3,
    }

    _ALL_ACTIONS = ["up", "down", "left", "right"]

    def get_transitions(self, state, action):
        """Return transitions with asymmetric noise."""
        if action == "exit":
            row, col = state
            reward = float(self.board[row][col])
            return [(1.0, state, reward)]

        noise = self._ACTION_NOISE[action]
        intended_prob = 1.0 - noise
        other_prob = noise / 3.0

        landing = {}
        for move in self._ALL_ACTIONS:
            prob = intended_prob if move == action else other_prob
            ns = self._next_state(state, move)
            landing[ns] = landing.get(ns, 0.0) + prob

        result = []
        for ns, prob in landing.items():
            r, c = ns
            cell = self.board[r][c]
            reward = (
                float(cell) if cell not in (" ", "S", "#") else self.living_reward
            )
            result.append((prob, ns, reward))
        return result


# ---------------------------------------------------------------------------
# TD(0) Learning Agent
# ---------------------------------------------------------------------------


class TDLearning:
    """
    TD(0) policy evaluation and improvement agent.

    The agent follows a given policy, samples transitions from the environment,
    updates state values using the TD(0) rule:

        V(s) <- (1 - alpha) * V(s) + alpha * [R + gamma * V(s')]

    After sufficient episodes, it derives a greedy policy from V(s) by
    one-step lookahead using sampled transitions.

    Parameters
    ----------
    env : AsymmetricGridWorld
        The environment (agent only uses env.step, env.get_actions, etc.).
    policy : dict
        Initial policy mapping state -> action.
    alpha : float
        Learning rate (default 0.7).
    discount : float
        Discount factor gamma (default 0.9).
    n_episodes : int
        Number of training episodes per policy evaluation round.
    max_steps : int
        Maximum steps per episode.
    n_policy_rounds : int
        Number of policy evaluation + improvement rounds.
    seed : int or None
        Random seed for reproducibility.
    """

    MAX_EPISODE_STEPS = 500

    def __init__(
        self,
        env,
        policy=None,
        alpha=0.7,
        discount=0.9,
        n_episodes=500,
        max_steps=500,
        n_policy_rounds=20,
        seed=None,
    ):
        self.env = env
        self.alpha = alpha
        self.discount = discount
        self.n_episodes = n_episodes
        self.max_steps = max_steps
        self.n_policy_rounds = n_policy_rounds

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        # State values
        self.values = {s: 0.0 for s in env.get_states()}

        # Policy: if none given, start with random
        if policy is not None:
            self.policy = dict(policy)
        else:
            self.policy = {}
            for s in env.get_states():
                if not env.is_terminal(s):
                    actions = env.get_actions(s)
                    if actions:
                        self.policy[s] = random.choice(actions)

        # Diagnostics
        self.delta_history = []  # max |delta V| per episode
        self.policy_history = []  # policy snapshot per round
        self.round_episodes = []  # episodes per round
        self.convergence_round = None

        self._run()

    # ------------------------------------------------------------------
    # TD(0) update
    # ------------------------------------------------------------------

    def _td_update(self, state, reward, next_state):
        """Single TD(0) update for V(state)."""
        old_v = self.values[state]
        target = reward + self.discount * self.values.get(next_state, 0.0)
        new_v = (1.0 - self.alpha) * old_v + self.alpha * target
        return new_v

    # ------------------------------------------------------------------
    # Policy evaluation via sampling
    # ------------------------------------------------------------------

    def _evaluate_policy(self, n_episodes):
        """Run n_episodes under current policy, updating V(s) with TD(0)."""
        non_terminal = [
            s for s in self.env.get_states() if not self.env.is_terminal(s)
        ]

        for _ in range(n_episodes):
            state = random.choice(non_terminal)
            max_delta = 0.0

            for _ in range(self.max_steps):
                if self.env.is_terminal(state):
                    break
                action = self.policy.get(state)
                if action is None:
                    break
                next_state, reward = self.env.step(state, action)

                old_v = self.values[state]
                self.values[state] = self._td_update(state, reward, next_state)
                max_delta = max(max_delta, abs(self.values[state] - old_v))

                state = next_state

            self.delta_history.append(max_delta)

    # ------------------------------------------------------------------
    # Policy improvement via one-step lookahead (sampled)
    # ------------------------------------------------------------------

    def _improve_policy_sampled(self, n_samples=200):
        """
        Derive greedy policy from V(s) using sampled transitions.

        For each state and action, sample n_samples transitions and estimate
        Q(s,a) = E[R + gamma * V(s')]. Then pick argmax_a Q(s,a).
        """
        new_policy = {}
        for state in self.env.get_states():
            if self.env.is_terminal(state):
                continue
            actions = self.env.get_actions(state)
            if not actions or actions == ["exit"]:
                continue

            best_action = None
            best_q = float("-inf")
            for action in actions:
                if action == "exit":
                    continue
                q_sum = 0.0
                for _ in range(n_samples):
                    ns, r = self.env.step(state, action)
                    q_sum += r + self.discount * self.values.get(ns, 0.0)
                q_est = q_sum / n_samples
                if q_est > best_q:
                    best_q = q_est
                    best_action = action
            if best_action is not None:
                new_policy[state] = best_action

        return new_policy

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def _run(self):
        """Run multiple rounds of TD policy evaluation + improvement."""
        prev_policy = None

        for round_idx in range(self.n_policy_rounds):
            self._evaluate_policy(self.n_episodes)
            self.round_episodes.append(self.n_episodes)

            new_policy = self._improve_policy_sampled()
            self.policy_history.append(dict(new_policy))

            # Check stability
            if prev_policy is not None and new_policy == prev_policy:
                if self.convergence_round is None:
                    self.convergence_round = round_idx
            else:
                self.convergence_round = None

            prev_policy = dict(new_policy)
            self.policy = new_policy

            # Stop if stable for 3 consecutive rounds
            if self.convergence_round is not None and (
                round_idx - self.convergence_round >= 2
            ):
                break

        if self.convergence_round is None:
            self.convergence_round = len(self.policy_history) - 1

    # ------------------------------------------------------------------
    # Query interface (compatible with ValueIteration / PolicyIteration)
    # ------------------------------------------------------------------

    def get_value(self, state):
        """Return V(s)."""
        return self.values.get(state, 0.0)

    def get_policy(self, state):
        """Return policy action; None for terminals."""
        if self.env.is_terminal(state):
            return None
        return self.policy.get(state)

    def get_action(self, state):
        """Return policy action."""
        return self.policy.get(state)

    @property
    def total_episodes(self):
        """Total episodes run across all rounds."""
        return sum(self.round_episodes)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


def plot_td_convergence(td_agent, title="TD(0) Convergence", ax=None):
    """Plot per-episode max |delta V| during TD learning."""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(9, 4))

    history = np.array(td_agent.delta_history)
    ax.plot(
        range(1, len(history) + 1),
        history,
        linewidth=0.4,
        color="steelblue",
        alpha=0.4,
        label="max |ΔV| per episode",
    )

    # Rolling average
    w = 50
    if len(history) >= w:
        rolling = np.convolve(history, np.ones(w) / w, mode="valid")
        ax.plot(
            range(w, len(history) + 1),
            rolling,
            linewidth=1.8,
            color="darkorange",
            label=f"rolling mean (w={w})",
        )

    # Mark round boundaries
    cum = 0
    for i, ep in enumerate(td_agent.round_episodes):
        cum += ep
        ax.axvline(cum, color="grey", linestyle=":", linewidth=0.7, alpha=0.5)

    ax.set_xlabel("Episode")
    ax.set_ylabel("max |ΔV|")
    ax.set_title(
        f"{title}\n({td_agent.total_episodes} episodes, "
        f"stabilized at round {td_agent.convergence_round})"
    )
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()


def plot_policy_evolution(td_agent, mdp, title="Policy Evolution per Round"):
    """Show how the policy changes across rounds."""
    n_rounds = len(td_agent.policy_history)
    if n_rounds == 0:
        return

    non_terminal = sorted(
        [s for s in mdp.get_states() if not mdp.is_terminal(s)]
    )

    changes = []
    for i in range(1, n_rounds):
        diff = sum(
            1
            for s in non_terminal
            if td_agent.policy_history[i].get(s) != td_agent.policy_history[i - 1].get(s)
        )
        changes.append(diff)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        range(1, len(changes) + 1),
        changes,
        color="coral",
        edgecolor="darkred",
        alpha=0.85,
    )
    ax.set_xlabel("Round")
    ax.set_ylabel("States with policy change")
    ax.set_title(title)
    ax.set_xticks(range(1, len(changes) + 1))
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()


def plot_td_path(env, agent, start_state=None, max_steps=100, title="TD Greedy Path"):
    """Visualize the greedy path taken by the TD agent from start to terminal."""
    if start_state is None:
        start_state = env.initial_state
    if start_state is None:
        non_terminal = [s for s in env.get_states() if not env.is_terminal(s)]
        start_state = non_terminal[0]

    path = [start_state]
    state = start_state
    for _ in range(max_steps):
        if env.is_terminal(state):
            break
        action = agent.get_policy(state)
        if action is None:
            break
        next_state = env._next_state(state, action)
        path.append(next_state)
        state = next_state

    fig, ax = plt.subplots(figsize=(env.ncols * 1.3, env.nrows * 1.3))
    plot_values_and_policy(env, agent, title=title, ax=ax)

    # Overlay path
    for idx, (r, c) in enumerate(path):
        y = env.nrows - 1 - r
        ax.plot(c + 0.5, y + 0.5, "o", color="magenta", markersize=10, alpha=0.6)
        if idx > 0:
            pr, pc = path[idx - 1]
            py = env.nrows - 1 - pr
            ax.annotate(
                "",
                xy=(c + 0.5, y + 0.5),
                xytext=(pc + 0.5, py + 0.5),
                arrowprops=dict(arrowstyle="->", color="magenta", lw=2),
            )

    plt.tight_layout()
    plt.show()
    return path
