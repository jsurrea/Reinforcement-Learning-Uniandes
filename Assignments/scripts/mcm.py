import random
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from value_iteration import plot_values_and_policy


# ---------------------------------------------------------------------------
# MCM – First-Visit Monte Carlo Control (ε-greedy)
# ---------------------------------------------------------------------------


class MCM:
    """
    Monte Carlo Methods agent for solving GridWorld.

    Implements First-Visit MC Control with an ε-greedy behaviour policy.
    The agent does not access the MDP transition probabilities; it only
    interacts with the environment through `env.step()`, `env.get_actions()`,
    and `env.is_terminal()`.

    Convergence criterion (no fixed episode count):
        A sliding window of the last `patience` max-|ΔQ| values is kept.
        Training stops once the average of that window falls below
        `threshold` and at least `min_episodes` episodes have been run.
        This smooths out the high variance of individual MC returns and makes
        the stopping rule adaptive to the problem.

    Parameters
    ----------
    env : GridWorldMDP
        The environment used for sampling.
    discount : float
        Discount factor gamma (default 0.9).
    epsilon : float
        epsilon for epsilon-greedy exploration (default 0.1).
    threshold : float
        Convergence threshold on windowed-average max |ΔQ| (default 5e-4).
    min_episodes : int
        Minimum episodes before convergence is checked (default 500).
    patience : int
        Window size for the rolling-average convergence check (default 100).
    max_episodes : int
        Hard safety cap on total episodes (default 200 000).
    seed : int or None
        Random seed for reproducibility.
    """

    # Maximum number of steps allowed in a single episode (safety cap).
    MAX_EPISODE_STEPS = 10_000

    def __init__(
        self,
        env,
        discount=0.9,
        epsilon=0.1,
        threshold=5e-4,
        min_episodes=500,
        patience=100,
        max_episodes=200_000,
        seed=None,
    ):
        self.env = env
        self.discount = discount
        self.epsilon = epsilon
        self.threshold = threshold
        self.min_episodes = min_episodes
        self.patience = patience
        self.max_episodes = max_episodes

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        # Q(s, a) – action-value function
        self.q_values = {}
        # Sample count per (s, a) for incremental mean
        self._n = {}
        # Greedy policy derived from Q
        self.policy = {}

        # Diagnostics
        self.episode_count = 0
        self.delta_history = []  # max |ΔQ| per episode (smoothed window available)

        # Initialise tables
        for state in env.get_states():
            if not env.is_terminal(state):
                actions = env.get_actions(state)
                if actions:
                    self.q_values[state] = {a: 0.0 for a in actions}
                    self._n[state] = {a: 0 for a in actions}
                    self.policy[state] = actions[0]

        self._run()

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------

    def _epsilon_greedy(self, state):
        """Return an epsilon-greedy action for state."""
        actions = self.env.get_actions(state)
        if not actions:
            return None
        if random.random() < self.epsilon:
            return random.choice(actions)
        return self.policy.get(state, random.choice(actions))

    def _generate_episode(self):
        """
        Roll out one full episode from a random non-terminal start state.

        Returns list of (state, action, reward) tuples.
        """
        non_terminal = [s for s in self.env.get_states() if not self.env.is_terminal(s)]
        state = random.choice(non_terminal)

        episode = []
        for _ in range(self.MAX_EPISODE_STEPS):  # safety cap on episode length
            if self.env.is_terminal(state):
                break
            action = self._epsilon_greedy(state)
            next_state, reward = self.env.step(state, action)
            episode.append((state, action, reward))
            state = next_state
        return episode

    # ------------------------------------------------------------------
    # Learning update
    # ------------------------------------------------------------------

    def _update(self, episode):
        """
        Apply first-visit MC update from episode.

        Returns
        -------
        float
            Maximum absolute Q-value change across all updated (s, a) pairs.
        """
        G = 0.0
        visited = set()
        delta = 0.0

        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = reward + self.discount * G

            if (state, action) in visited:
                continue
            visited.add((state, action))

            if state not in self.q_values or action not in self.q_values[state]:
                continue

            old_q = self.q_values[state][action]
            self._n[state][action] += 1
            n = self._n[state][action]
            # Incremental mean: Q_new = Q_old + (G - Q_old) / n
            # Equivalent to Q_new = (1/n) * sum of all observed returns
            self.q_values[state][action] += (G - old_q) / n
            delta = max(delta, abs(self.q_values[state][action] - old_q))

            # Greedy policy improvement
            self.policy[state] = max(
                self.q_values[state], key=lambda a: self.q_values[state][a]
            )

        return delta

    # ------------------------------------------------------------------
    # Main training loop (convergence-based stopping)
    # ------------------------------------------------------------------

    def _run(self):
        """Run First-Visit MC Control until convergence (adaptive stopping)."""
        window = deque(maxlen=self.patience)

        for _ in range(self.max_episodes):
            episode = self._generate_episode()
            if not episode:
                continue

            delta = self._update(episode)
            self.delta_history.append(delta)
            self.episode_count += 1
            window.append(delta)

            if self.episode_count >= self.min_episodes and len(window) == self.patience:
                if np.mean(window) < self.threshold:
                    break

    # ------------------------------------------------------------------
    # Query interface (compatible with ValueIteration / PolicyIteration)
    # ------------------------------------------------------------------

    def get_value(self, state):
        """Return V(s) = max_a Q(s, a) for non-terminal states."""
        if self.env.is_terminal(state):
            return 0.0
        q = self.q_values.get(state, {})
        return max(q.values()) if q else 0.0

    def get_policy(self, state):
        """Return the greedy policy action; None for terminal states."""
        if self.env.is_terminal(state):
            return None
        return self.policy.get(state)

    def get_qvalue(self, state, action):
        """Return Q(s, a)."""
        return self.q_values.get(state, {}).get(action, 0.0)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


def plot_delta_history(mcm_agent, title="MCM Convergence", ax=None, color="steelblue"):
    """
    Plot the per-episode max |DeltaQ| and its rolling average to illustrate
    MCM convergence.

    Parameters
    ----------
    mcm_agent : MCM
    title     : str
    ax        : matplotlib Axes (optional)
    color     : str
    """
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(8, 4))

    history = np.array(mcm_agent.delta_history)
    ax.plot(
        range(1, len(history) + 1),
        history,
        linewidth=0.5,
        color=color,
        alpha=0.4,
        label="max |ΔQ| per episode",
    )

    # Rolling average with window = patience
    w = mcm_agent.patience
    if len(history) >= w:
        rolling = np.convolve(history, np.ones(w) / w, mode="valid")
        ax.plot(
            range(w, len(history) + 1),
            rolling,
            linewidth=1.8,
            color="darkorange",
            label=f"rolling mean (w={w})",
        )

    ax.axhline(
        mcm_agent.threshold,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"threshold = {mcm_agent.threshold}",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("max |ΔQ|")
    ax.set_title(f"{title}\n(converged after {mcm_agent.episode_count} episodes)")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()


def compare_values_heatmap(
    mdp, agent_a, agent_b, label_a="MCM", label_b="Value Iteration"
):
    """
    Side-by-side heatmaps comparing the state values of two agents,
    plus a difference heatmap.

    Parameters
    ----------
    mdp     : GridWorldMDP
    agent_a : MCM (or any agent with get_value)
    agent_b : ValueIteration / PolicyIteration
    label_a : str
    label_b : str
    """
    fig, axes = plt.subplots(1, 3, figsize=(mdp.ncols * 4, mdp.nrows * 1.6))

    plot_values_and_policy(mdp, agent_a, title=label_a, ax=axes[0])
    plot_values_and_policy(mdp, agent_b, title=label_b, ax=axes[1])

    # Difference heatmap
    diff = np.full((mdp.nrows, mdp.ncols), np.nan)
    for i in range(mdp.nrows):
        for j in range(mdp.ncols):
            if mdp.board[i][j] != "#":
                diff[i][j] = agent_a.get_value((i, j)) - agent_b.get_value((i, j))

    ax = axes[2]
    vmax = np.nanmax(np.abs(diff))
    vmin = -vmax if vmax > 0 else -1
    vmax = vmax if vmax > 0 else 1
    cmap = plt.cm.RdBu_r
    norm = Normalize(vmin=vmin, vmax=vmax)

    for i in range(mdp.nrows):
        for j in range(mdp.ncols):
            cell = mdp.board[i][j]
            y = mdp.nrows - 1 - i
            if cell == "#":
                ax.add_patch(plt.Rectangle((j, y), 1, 1, color="black"))
                continue
            v = diff[i][j]
            color = cmap(norm(v)) if not np.isnan(v) else "lightgrey"
            ax.add_patch(plt.Rectangle((j, y), 1, 1, color=color, ec="grey", lw=0.8))
            ax.text(
                j + 0.5,
                y + 0.5,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )

    ax.set_xlim(0, mdp.ncols)
    ax.set_ylim(0, mdp.nrows)
    ax.set_xticks(range(mdp.ncols + 1))
    ax.set_yticks(range(mdp.nrows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(f"Difference ({label_a} - {label_b})")
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle(f"Value Comparison: {label_a} vs {label_b}", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def compare_policies_table(
    mdp, agent_a, agent_b, label_a="MCM", label_b="Policy Iteration"
):
    """
    Print a side-by-side policy comparison for every non-terminal state.

    Parameters
    ----------
    mdp     : GridWorldMDP
    agent_a : MCM
    agent_b : PolicyIteration
    label_a, label_b : str
    """
    _ARROW = {"up": "up", "down": "down", "left": "left", "right": "right", None: "-"}

    states = sorted([s for s in mdp.get_states() if not mdp.is_terminal(s)])
    print(f"{'State':<12} {label_a:<18} {label_b:<18} {'Match?'}")
    print("-" * 55)
    mismatches = 0
    for s in states:
        pa = agent_a.get_policy(s)
        pb = agent_b.get_policy(s)
        match = "YES" if pa == pb else "NO "
        if pa != pb:
            mismatches += 1
        print(
            f"{str(s):<12} {_ARROW.get(pa, str(pa)):<18}"
            f" {_ARROW.get(pb, str(pb)):<18} {match}"
        )
    print(f"\nPolicy agreement: {len(states) - mismatches}/{len(states)} states")
