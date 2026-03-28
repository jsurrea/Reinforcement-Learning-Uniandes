import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# ---------------------------------------------------------------------------
# SARSA Agent
# ---------------------------------------------------------------------------


class SARSA:
    """
    SARSA (on-policy TD control) agent.

    Learns Q(s, a) via the update rule:
        Q(s,a) <- (1-alpha)*Q(s,a) + alpha*[R + gamma*Q(s',a')]

    Attributes
    ----------
    epsilon : float
        Probability of choosing a random action (epsilon-greedy). Default 0.9.
    gamma : float
        Discount factor. Default 0.96.
    alpha : float
        Learning rate. Default 0.81.
    Q : dict
        Q-values: Q[state][action] -> float.
    env : object
        Reference to the environment.
    """

    def __init__(self, env, epsilon=0.9, gamma=0.96, alpha=0.81):
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.env = env
        self.Q = {}

        # Initialize Q-values for all state-action pairs
        for state in env.get_states():
            if not env.is_terminal(state):
                actions = env.get_actions(state)
                if actions and actions != ["exit"]:
                    self.Q[state] = {a: 0.0 for a in actions}

    def choose_action(self, state):
        """
        Choose an action for the given state using epsilon-greedy strategy.

        With probability epsilon, choose a random action.
        Otherwise, choose the action with the highest Q-value (ties broken randomly).
        """
        if state not in self.Q:
            actions = self.env.get_actions(state)
            if not actions or actions == ["exit"]:
                return None
            return random.choice(actions)

        actions = list(self.Q[state].keys())
        if not actions:
            return None

        if random.random() < self.epsilon:
            return random.choice(actions)

        # Greedy: pick best Q-value (break ties randomly)
        max_q = max(self.Q[state].values())
        best_actions = [a for a in actions if self.Q[state][a] == max_q]
        return random.choice(best_actions)

    def action_function(self, state1, action1, reward, state2, action2):
        """
        SARSA update: compute new Q(state1, action1).

        Q(s1, a1) <- (1 - alpha)*Q(s1, a1) + alpha*[R + gamma*Q(s2, a2)]
        """
        if state1 not in self.Q:
            return
        if action1 not in self.Q[state1]:
            return

        q_next = 0.0
        if state2 in self.Q and action2 is not None and action2 in self.Q[state2]:
            q_next = self.Q[state2][action2]

        old_q = self.Q[state1][action1]
        new_q = (1.0 - self.alpha) * old_q + self.alpha * (reward + self.gamma * q_next)
        self.Q[state1][action1] = new_q

    # ------------------------------------------------------------------
    # Query interface (compatible with ValueIteration / PolicyIteration)
    # ------------------------------------------------------------------

    def get_value(self, state):
        """Return V(s) = max_a Q(s, a)."""
        if self.env.is_terminal(state):
            return 0.0
        q = self.Q.get(state, {})
        return max(q.values()) if q else 0.0

    def get_policy(self, state):
        """Return greedy policy action; None for terminals."""
        if self.env.is_terminal(state):
            return None
        q = self.Q.get(state, {})
        if not q:
            return None
        max_q = max(q.values())
        best = [a for a in q if q[a] == max_q]
        return best[0]

    def get_qvalue(self, state, action):
        """Return Q(s, a)."""
        return self.Q.get(state, {}).get(action, 0.0)


# ---------------------------------------------------------------------------
# Cliff Walking Environment
# ---------------------------------------------------------------------------


class CliffWalkEnv:
    """
    Cliff Walking environment (5 rows x 12 columns).

    - Start: (4, 0), Goal: (4, 11)
    - Cliff: (4, 1) through (4, 10)
    - Cliff reward: -100 (agent teleported back to start)
    - Step reward: -1
    - Actions are deterministic.
    """

    _ACTION_DELTAS = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }

    def __init__(self, nrows=5, ncols=12):
        self.nrows = nrows
        self.ncols = ncols
        self.start = (nrows - 1, 0)
        self.goal = (nrows - 1, ncols - 1)
        self.cliff = {(nrows - 1, c) for c in range(1, ncols - 1)}

        # Build board for visualization compatibility
        self.board = []
        for i in range(nrows):
            row = []
            for j in range(ncols):
                if (i, j) == self.start:
                    row.append("S")
                elif (i, j) == self.goal:
                    row.append(
                        "0"
                    )  # terminal with reward 0 (actual reward is step-based)
                elif (i, j) in self.cliff:
                    row.append("-100")
                else:
                    row.append(" ")
            self.board.append(row)

        self.initial_state = self.start
        self.living_reward = -1

    def get_states(self):
        """Return all valid states (excludes cliff cells)."""
        states = []
        for i in range(self.nrows):
            for j in range(self.ncols):
                if (i, j) not in self.cliff:
                    states.append((i, j))
        return states

    def get_actions(self, state):
        """Return available actions."""
        if self.is_terminal(state):
            return ["exit"]
        return ["up", "down", "left", "right"]

    def is_terminal(self, state):
        """Goal state is terminal."""
        return state == self.goal

    def _next_state(self, state, action):
        """Deterministic next state (walls -> stay)."""
        row, col = state
        dr, dc = self._ACTION_DELTAS[action]
        nr, nc = row + dr, col + dc
        if 0 <= nr < self.nrows and 0 <= nc < self.ncols:
            return (nr, nc)
        return state

    def step(self, state, action):
        """
        Execute action from state. Returns (next_state, reward).

        If the agent steps onto a cliff cell, it gets -100 and is
        teleported back to start.
        """
        if action == "exit":
            return state, 0.0

        ns = self._next_state(state, action)

        if ns in self.cliff:
            return self.start, -100.0

        return ns, -1.0

    def get_transitions(self, state, action):
        """Deterministic transitions for compatibility."""
        if action == "exit":
            return [(1.0, state, 0.0)]
        ns = self._next_state(state, action)
        if ns in self.cliff:
            return [(1.0, self.start, -100.0)]
        return [(1.0, ns, -1.0)]


# ---------------------------------------------------------------------------
# SARSA Training Loop
# ---------------------------------------------------------------------------


def train_sarsa(
    env,
    agent,
    n_episodes=1000,
    max_steps=500,
    start_state=None,
    epsilon_decay=1.0,
    epsilon_min=0.01,
):
    """
    Train a SARSA agent on the given environment.

    The interaction loop follows the SARSA pattern:
    1. Choose action for current state
    2. Execute action, get next state and reward
    3. Choose action for next state
    4. Update Q-value with (s, a, r, s', a')

    Parameters
    ----------
    env : environment with step(), get_actions(), is_terminal()
    agent : SARSA agent
    n_episodes : int
    max_steps : int
    start_state : tuple or None (uses env.initial_state)
    epsilon_decay : float
        Multiplicative decay applied to agent.epsilon each episode (default 1.0 = no decay).
    epsilon_min : float
        Minimum epsilon (default 0.01).

    Returns
    -------
    dict with episode_rewards, delta_history, epsilon_history
    """
    if start_state is None:
        start_state = getattr(env, "initial_state", env.start)

    episode_rewards = []
    delta_history = []
    epsilon_history = []

    for _ in range(n_episodes):
        state = start_state
        action = agent.choose_action(state)
        total_reward = 0.0
        max_delta = 0.0

        for _ in range(max_steps):
            if env.is_terminal(state):
                break

            next_state, reward = env.step(state, action)
            total_reward += reward

            next_action = agent.choose_action(next_state)

            # Track Q change
            old_q = agent.Q.get(state, {}).get(action, 0.0)
            agent.action_function(state, action, reward, next_state, next_action)
            new_q = agent.Q.get(state, {}).get(action, 0.0)
            max_delta = max(max_delta, abs(new_q - old_q))

            state = next_state
            action = next_action

        episode_rewards.append(total_reward)
        delta_history.append(max_delta)
        epsilon_history.append(agent.epsilon)

        # Epsilon decay
        agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)

    return {
        "episode_rewards": episode_rewards,
        "delta_history": delta_history,
        "epsilon_history": epsilon_history,
    }


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


def plot_sarsa_rewards(results, title="SARSA Episode Rewards", window=50, ax=None):
    """Plot episode rewards with rolling average."""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(9, 4))

    rewards = np.array(results["episode_rewards"])
    ax.plot(
        range(1, len(rewards) + 1),
        rewards,
        linewidth=0.3,
        color="steelblue",
        alpha=0.3,
        label="Episode reward",
    )

    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            range(window, len(rewards) + 1),
            rolling,
            linewidth=1.8,
            color="darkorange",
            label=f"Rolling mean (w={window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()


def plot_sarsa_convergence(results, title="SARSA Convergence", window=50, ax=None):
    """Plot max |delta Q| per episode."""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(9, 4))

    deltas = np.array(results["delta_history"])
    ax.plot(
        range(1, len(deltas) + 1),
        deltas,
        linewidth=0.3,
        color="steelblue",
        alpha=0.3,
        label="max |ΔQ| per episode",
    )

    if len(deltas) >= window:
        rolling = np.convolve(deltas, np.ones(window) / window, mode="valid")
        ax.plot(
            range(window, len(deltas) + 1),
            rolling,
            linewidth=1.8,
            color="darkorange",
            label=f"Rolling mean (w={window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("max |ΔQ|")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    if show:
        plt.tight_layout()
        plt.show()


def plot_cliff_path(env, agent, max_steps=100, title="Greedy Path on Cliff Walk"):
    """Visualize the greedy path on the cliff-walk grid."""
    path = [env.start]
    state = env.start

    for _ in range(max_steps):
        if env.is_terminal(state):
            break
        action = agent.get_policy(state)
        if action is None:
            break
        ns = env._next_state(state, action)
        if ns in env.cliff:
            break
        path.append(ns)
        state = ns

    fig, ax = plt.subplots(figsize=(env.ncols * 0.9, env.nrows * 0.9))

    _ARROW = {
        "up": (0, 0.32),
        "down": (0, -0.32),
        "left": (-0.32, 0),
        "right": (0.32, 0),
    }

    for i in range(env.nrows):
        for j in range(env.ncols):
            y = env.nrows - 1 - i
            if (i, j) in env.cliff:
                ax.add_patch(
                    plt.Rectangle((j, y), 1, 1, color="darkred", ec="grey", lw=0.8)
                )
                ax.text(
                    j + 0.5,
                    y + 0.5,
                    "Cliff",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                    fontweight="bold",
                )
            elif (i, j) == env.start:
                ax.add_patch(
                    plt.Rectangle((j, y), 1, 1, color="lightgreen", ec="grey", lw=0.8)
                )
                ax.text(j + 0.5, y + 0.5, "S", ha="center", va="center", fontsize=10)
            elif (i, j) == env.goal:
                ax.add_patch(
                    plt.Rectangle((j, y), 1, 1, color="gold", ec="grey", lw=0.8)
                )
                ax.text(j + 0.5, y + 0.5, "G", ha="center", va="center", fontsize=10)
            else:
                ax.add_patch(
                    plt.Rectangle((j, y), 1, 1, color="white", ec="grey", lw=0.8)
                )
                # Show policy arrow
                action = agent.get_policy((i, j))
                if action and action in _ARROW:
                    dx, dy = _ARROW[action]
                    ax.annotate(
                        "",
                        xy=(j + 0.5 + dx, y + 0.5 + dy),
                        xytext=(j + 0.5, y + 0.5),
                        arrowprops=dict(arrowstyle="->", color="navy", lw=1.2),
                    )

    # Draw path
    for idx in range(len(path)):
        r, c = path[idx]
        y = env.nrows - 1 - r
        ax.plot(c + 0.5, y + 0.5, "o", color="magenta", markersize=8, alpha=0.7)
        if idx > 0:
            pr, pc = path[idx - 1]
            py = env.nrows - 1 - pr
            ax.annotate(
                "",
                xy=(c + 0.5, y + 0.5),
                xytext=(pc + 0.5, py + 0.5),
                arrowprops=dict(arrowstyle="->", color="magenta", lw=2.5),
            )

    ax.set_xlim(0, env.ncols)
    ax.set_ylim(0, env.nrows)
    ax.set_xticks(range(env.ncols + 1))
    ax.set_yticks(range(env.nrows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(title)
    plt.tight_layout()
    plt.show()

    return path


def plot_cliff_values(env, agent, title="Cliff Walk Q-Values"):
    """Heatmap of V(s) = max_a Q(s,a) for the cliff-walk grid."""
    fig, ax = plt.subplots(figsize=(env.ncols * 0.9, env.nrows * 0.9))

    _ARROW = {
        "up": (0, 0.32),
        "down": (0, -0.32),
        "left": (-0.32, 0),
        "right": (0.32, 0),
    }

    # Collect values for coloring
    vals = []
    for i in range(env.nrows):
        for j in range(env.ncols):
            if (i, j) not in env.cliff:
                vals.append(agent.get_value((i, j)))

    vmin = min(vals) if vals else -1
    vmax = max(vals) if vals else 1
    if vmin == vmax:
        vmin -= 1
        vmax += 1
    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=vmin, vmax=vmax)

    for i in range(env.nrows):
        for j in range(env.ncols):
            y = env.nrows - 1 - i
            if (i, j) in env.cliff:
                ax.add_patch(
                    plt.Rectangle((j, y), 1, 1, color="darkred", ec="grey", lw=0.8)
                )
                ax.text(
                    j + 0.5,
                    y + 0.5,
                    "Cliff",
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white",
                )
                continue

            v = agent.get_value((i, j))
            color = cmap(norm(v))
            ax.add_patch(plt.Rectangle((j, y), 1, 1, color=color, ec="grey", lw=0.8))

            brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_color = "black" if brightness > 0.5 else "white"
            ax.text(
                j + 0.5,
                y + 0.5,
                f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=6,
                color=txt_color,
            )

            if not env.is_terminal((i, j)):
                action = agent.get_policy((i, j))
                if action and action in _ARROW:
                    dx, dy = _ARROW[action]
                    ax.annotate(
                        "",
                        xy=(j + 0.5 + dx, y + 0.5 + dy),
                        xytext=(j + 0.5, y + 0.5),
                        arrowprops=dict(arrowstyle="->", color="navy", lw=1.0),
                    )

    ax.set_xlim(0, env.ncols)
    ax.set_ylim(0, env.nrows)
    ax.set_xticks(range(env.ncols + 1))
    ax.set_yticks(range(env.nrows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(title)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()
