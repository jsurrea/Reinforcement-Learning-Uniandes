"""
Q-Learning (off-policy TD control) — Assignment 6
==================================================
Implements:
  - QLearning agent  (off-policy, Bellman-max update)
  - LockedDoorEnv    (two-room environment with key, ball, door)
  - LockedDoorEnvRandomStart  (Task 3a: random agent start)
  - LockedDoorEnvMultiColor   (Task 3b: multi-color keys)
  - train_qlearning  (training loop)
  - Visualization helpers
  - Q-table save / load utilities
"""

import json
import pickle
import random
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ---------------------------------------------------------------------------
# Re-export CliffWalkEnv from sarsa_agent for convenience
# ---------------------------------------------------------------------------
try:
    from sarsa_agent import CliffWalkEnv, SARSA, train_sarsa
except ImportError:
    from scripts.sarsa_agent import CliffWalkEnv, SARSA, train_sarsa


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------


class QLearning:
    """
    Q-Learning (off-policy TD control) agent.

    Learns Q(s, a) via the Bellman-max update:
        Q(s,a) <- (1-alpha)*Q(s,a) + alpha*[R + gamma*max_{a'} Q(s',a')]

    Attributes
    ----------
    alpha : float
        Learning rate.
    gamma : float
        Discount factor.
    epsilon : float
        Probability of choosing a random action (epsilon-greedy).
    env : object
        Reference to the environment.
    qtable : dict
        Q-values: qtable[state][action] -> float.
    """

    def __init__(self, env, alpha: float = 0.5, gamma: float = 0.99, epsilon: float = 0.9):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.env = env
        self.qtable: dict = {}

        # Initialize Q-values for all non-terminal states
        for state in env.get_states():
            if not env.is_terminal(state):
                actions = env.get_actions(state)
                if actions and actions != ["exit"]:
                    self.qtable[state] = {a: 0.0 for a in actions}

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def choose_action(self, state):
        """
        Epsilon-greedy action selection.

        With probability epsilon → random action.
        Otherwise → greedy (argmax Q(s, ·)), ties broken randomly.
        """
        if state not in self.qtable:
            actions = self.env.get_actions(state)
            if not actions or actions == ["exit"]:
                return None
            return random.choice(actions)

        actions = list(self.qtable[state].keys())
        if not actions:
            return None

        if random.random() < self.epsilon:
            return random.choice(actions)

        max_q = max(self.qtable[state].values())
        best = [a for a in actions if self.qtable[state][a] == max_q]
        return random.choice(best)

    def step(self, state, action):
        """
        Execute action in the environment.

        Returns
        -------
        (next_state, reward, done, info)
        """
        next_state, reward = self.env.step(state, action)
        done = self.env.is_terminal(next_state)
        return next_state, reward, done, {}

    def get_reward(self, action, current_state, next_state):
        """Return the reward for the (state, action, next_state) transition."""
        _, reward = self.env.step(current_state, action)
        return reward

    def run(self):
        """
        Execute one full episode using epsilon-greedy exploration with
        the Q-Learning (off-policy) update rule.

        Returns
        -------
        float — total episode reward
        """
        start_state = getattr(self.env, "initial_state", None) or getattr(self.env, "start", None)
        if start_state is None:
            raise ValueError("Environment must define initial_state or start.")

        state = start_state
        total_reward = 0.0
        max_steps = getattr(self.env, "max_steps", 1000)

        for _ in range(max_steps):
            if self.env.is_terminal(state):
                break

            action = self.choose_action(state)
            if action is None:
                break

            next_state, reward, done, _ = self.step(state, action)
            total_reward += reward

            # Off-policy (max) update
            if state in self.qtable and action in self.qtable[state]:
                if next_state in self.qtable:
                    max_next_q = max(self.qtable[next_state].values())
                else:
                    max_next_q = 0.0

                old_q = self.qtable[state][action]
                self.qtable[state][action] = (
                    (1.0 - self.alpha) * old_q
                    + self.alpha * (reward + self.gamma * max_next_q)
                )

            state = next_state
            if done:
                break

        return total_reward

    def _update(self, state, action, reward, next_state):
        """Off-policy Bellman-max update (internal helper)."""
        if state not in self.qtable or action not in self.qtable.get(state, {}):
            return
        if next_state in self.qtable:
            max_next_q = max(self.qtable[next_state].values())
        else:
            max_next_q = 0.0
        old_q = self.qtable[state][action]
        self.qtable[state][action] = (
            (1.0 - self.alpha) * old_q
            + self.alpha * (reward + self.gamma * max_next_q)
        )

    # ------------------------------------------------------------------
    # Query interface (compatible with ValueIteration / SARSA)
    # ------------------------------------------------------------------

    def get_value(self, state):
        """Return V(s) = max_a Q(s, a)."""
        if self.env.is_terminal(state):
            return 0.0
        q = self.qtable.get(state, {})
        return max(q.values()) if q else 0.0

    def get_policy(self, state):
        """Return greedy policy action; None for terminals."""
        if self.env.is_terminal(state):
            return None
        q = self.qtable.get(state, {})
        if not q:
            return None
        max_q = max(q.values())
        best = [a for a in q if q[a] == max_q]
        return best[0]

    def get_qvalue(self, state, action):
        """Return Q(s, a)."""
        return self.qtable.get(state, {}).get(action, 0.0)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_qtable(self, path: str) -> None:
        """Save Q-table to a JSON file (states must be JSON-serialisable)."""
        serialisable = {
            str(state): actions
            for state, actions in self.qtable.items()
        }
        meta = {"alpha": self.alpha, "gamma": self.gamma, "epsilon": self.epsilon}
        with open(path, "w") as f:
            json.dump({"meta": meta, "qtable": serialisable}, f, indent=2)

    def load_qtable(self, path: str) -> None:
        """Load Q-table from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        meta = data.get("meta", {})
        self.alpha = meta.get("alpha", self.alpha)
        self.gamma = meta.get("gamma", self.gamma)
        self.epsilon = meta.get("epsilon", self.epsilon)
        raw = data["qtable"]
        self.qtable = {}
        for key_str, actions in raw.items():
            # Convert string key back to tuple
            try:
                state = eval(key_str)  # noqa: S307
            except Exception:
                state = key_str
            self.qtable[state] = actions

    def save_qtable_pickle(self, path: str) -> None:
        """Save Q-table using pickle (supports any state type)."""
        with open(path, "wb") as f:
            pickle.dump({"alpha": self.alpha, "gamma": self.gamma,
                         "epsilon": self.epsilon, "qtable": self.qtable}, f)

    def load_qtable_pickle(self, path: str) -> None:
        """Load Q-table from pickle."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.alpha = data.get("alpha", self.alpha)
        self.gamma = data.get("gamma", self.gamma)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.qtable = data["qtable"]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train_qlearning(
    env,
    agent,
    n_episodes: int = 2000,
    max_steps: int = 500,
    start_state=None,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.01,
) -> dict:
    """
    Train a QLearning agent.

    Parameters
    ----------
    env            : environment
    agent          : QLearning instance
    n_episodes     : number of training episodes
    max_steps      : step cap per episode
    start_state    : override initial state (None → use env default)
    epsilon_decay  : multiplicative decay per episode
    epsilon_min    : floor for epsilon

    Returns
    -------
    dict with episode_rewards, delta_history, epsilon_history
    """
    if start_state is None:
        start_state = getattr(env, "initial_state", None) or getattr(env, "start", None)

    episode_rewards = []
    delta_history = []
    epsilon_history = []

    for ep in range(n_episodes):
        # Support environments that randomise the start each episode
        if hasattr(env, "sample_start"):
            state = env.sample_start()
        else:
            state = start_state

        total_reward = 0.0
        max_delta = 0.0

        for _ in range(max_steps):
            if env.is_terminal(state):
                break

            action = agent.choose_action(state)
            if action is None:
                break

            next_state, reward = env.step(state, action)
            total_reward += reward

            # Track Q change for convergence monitoring
            old_q = agent.qtable.get(state, {}).get(action, 0.0)
            agent._update(state, action, reward, next_state)
            new_q = agent.qtable.get(state, {}).get(action, 0.0)
            max_delta = max(max_delta, abs(new_q - old_q))

            state = next_state

        episode_rewards.append(total_reward)
        delta_history.append(max_delta)
        epsilon_history.append(agent.epsilon)

        agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)

    return {
        "episode_rewards": episode_rewards,
        "delta_history": delta_history,
        "epsilon_history": epsilon_history,
    }


# ---------------------------------------------------------------------------
# Cliff Walk visualization helpers
# ---------------------------------------------------------------------------


def plot_rewards_comparison(
    sarsa_results: dict,
    ql_results: dict,
    window: int = 50,
    title: str = "SARSA vs Q-Learning — Episode Rewards",
) -> None:
    """Side-by-side reward curves for SARSA and Q-Learning."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)

    for ax, results, label, color in zip(
        axes,
        [sarsa_results, ql_results],
        ["SARSA (on-policy)", "Q-Learning (off-policy)"],
        ["steelblue", "darkorange"],
    ):
        rewards = np.array(results["episode_rewards"])
        ax.plot(rewards, linewidth=0.3, color=color, alpha=0.3)
        if len(rewards) >= window:
            rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(rewards)), rolling, linewidth=1.8,
                    color=color, label=f"Rolling mean (w={window})")
        ax.set_title(label)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_cliff_path_comparison(env, sarsa_agent, ql_agent, max_steps: int = 100) -> None:
    """Render greedy paths of SARSA and Q-Learning side by side on cliff walk."""

    def get_path(agent):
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
        return path

    _ARROW = {"up": (0, 0.3), "down": (0, -0.3), "left": (-0.3, 0), "right": (0.3, 0)}

    fig, axes = plt.subplots(1, 2, figsize=(env.ncols * 1.8, env.nrows * 1.0))

    for ax, agent, path_color, title in zip(
        axes,
        [sarsa_agent, ql_agent],
        ["magenta", "cyan"],
        ["SARSA Greedy Path (on-policy → safer route)", "Q-Learning Greedy Path (off-policy → optimal route)"],
    ):
        path = get_path(agent)

        for i in range(env.nrows):
            for j in range(env.ncols):
                y = env.nrows - 1 - i
                if (i, j) in env.cliff:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, color="darkred", ec="grey", lw=0.8))
                    ax.text(j + 0.5, y + 0.5, "C", ha="center", va="center",
                            fontsize=6, color="white", fontweight="bold")
                elif (i, j) == env.start:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, color="lightgreen", ec="grey", lw=0.8))
                    ax.text(j + 0.5, y + 0.5, "S", ha="center", va="center", fontsize=10)
                elif (i, j) == env.goal:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, color="gold", ec="grey", lw=0.8))
                    ax.text(j + 0.5, y + 0.5, "G", ha="center", va="center", fontsize=10)
                else:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, color="whitesmoke", ec="grey", lw=0.8))
                    action = agent.get_policy((i, j))
                    if action and action in _ARROW:
                        dx, dy = _ARROW[action]
                        ax.annotate("", xy=(j + 0.5 + dx, y + 0.5 + dy),
                                    xytext=(j + 0.5, y + 0.5),
                                    arrowprops=dict(arrowstyle="->", color="navy", lw=1.0))

        # Draw path
        for idx, (r, c) in enumerate(path):
            y = env.nrows - 1 - r
            ax.plot(c + 0.5, y + 0.5, "o", color=path_color, markersize=7, alpha=0.8)
            if idx > 0:
                pr, pc = path[idx - 1]
                py = env.nrows - 1 - pr
                ax.annotate("", xy=(c + 0.5, y + 0.5), xytext=(pc + 0.5, py + 0.5),
                             arrowprops=dict(arrowstyle="->", color=path_color, lw=2.0))

        ax.set_xlim(0, env.ncols)
        ax.set_ylim(0, env.nrows)
        ax.set_xticks(range(env.ncols + 1))
        ax.set_yticks(range(env.nrows + 1))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(title, fontsize=10)

    plt.suptitle("Cliff Walk: Greedy Path Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_cliff_values_comparison(env, sarsa_agent, ql_agent) -> None:
    """Heatmap of V(s) side by side for SARSA and Q-Learning."""
    _ARROW = {"up": (0, 0.28), "down": (0, -0.28), "left": (-0.28, 0), "right": (0.28, 0)}

    all_vals = []
    for i in range(env.nrows):
        for j in range(env.ncols):
            if (i, j) not in env.cliff:
                all_vals.append(sarsa_agent.get_value((i, j)))
                all_vals.append(ql_agent.get_value((i, j)))

    vmin, vmax = min(all_vals), max(all_vals)
    if vmin == vmax:
        vmin -= 1
        vmax += 1
    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(1, 2, figsize=(env.ncols * 1.8, env.nrows * 1.0))

    for ax, agent, title in zip(
        axes,
        [sarsa_agent, ql_agent],
        ["SARSA — V(s) Heatmap", "Q-Learning — V(s) Heatmap"],
    ):
        for i in range(env.nrows):
            for j in range(env.ncols):
                y = env.nrows - 1 - i
                if (i, j) in env.cliff:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, color="darkred", ec="grey", lw=0.8))
                    ax.text(j + 0.5, y + 0.5, "Cliff", ha="center", va="center",
                            fontsize=5, color="white")
                    continue
                v = agent.get_value((i, j))
                color = cmap(norm(v))
                ax.add_patch(plt.Rectangle((j, y), 1, 1, color=color, ec="grey", lw=0.8))
                brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
                tc = "black" if brightness > 0.5 else "white"
                ax.text(j + 0.5, y + 0.5, f"{v:.1f}", ha="center", va="center",
                        fontsize=5.5, color=tc)
                if not env.is_terminal((i, j)):
                    a = agent.get_policy((i, j))
                    if a and a in _ARROW:
                        dx, dy = _ARROW[a]
                        ax.annotate("", xy=(j + 0.5 + dx, y + 0.5 + dy),
                                    xytext=(j + 0.5, y + 0.5),
                                    arrowprops=dict(arrowstyle="->", color="navy", lw=0.9))
        ax.set_xlim(0, env.ncols)
        ax.set_ylim(0, env.nrows)
        ax.set_xticks(range(env.ncols + 1))
        ax.set_yticks(range(env.nrows + 1))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(title, fontsize=10)
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Cliff Walk — Value Heatmap Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Locked Door Environment
# ---------------------------------------------------------------------------


class LockedDoorEnv:
    """
    Two-room environment with a locked door.

    Layout (5 rows × 11 cols):
        Left room  : cols 0–4
        Wall       : col  5 (all rows except door at row 2)
        Door       : (2, 5) — initially locked/closed
        Right room : cols 6–10
        Key        : fixed at (3, 1)  [blue key]
        Ball       : fixed at (2, 4)  [blocking the door from left]
        Agent start: (4, 0)
        Exit       : (2, 9)

    State: (agent_row, agent_col, has_key, ball_removed, door_open)

    Actions
    -------
    up, down, left, right  — movement
    pick                   — pick up key or ball (whichever is on current cell)
    open_door              — open door (requires key + ball removed + adjacent to door)

    Rewards
    -------
    Living reward    : -1
    Pick ball        : +5
    Pick key         : +10
    Open door        : +20
    Reach exit       : +100
    Invalid action   : -2 (attempted action with no effect)
    """

    NROWS = 4
    NCOLS = 11
    WALL_COL = 5
    DOOR_POS = (3, 5)
    KEY_POS = (1, 4)
    BALL_POS = (3, 4)
    AGENT_START = (3, 0)
    EXIT_POS = (0, 7)

    ACTIONS = ["up", "down", "left", "right", "pick", "open_door"]
    _DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

    # Rewards
    R_STEP = -1
    R_PICK_BALL = 5
    R_PICK_KEY = 10
    R_OPEN_DOOR = 20
    R_EXIT = 100
    R_INVALID = -2

    def __init__(self):
        self.initial_state = (self.AGENT_START[0], self.AGENT_START[1], False, False, False)
        self.max_steps = 500

    def get_states(self):
        """Enumerate all reachable states."""
        states = []
        for r in range(self.NROWS):
            for c in range(self.NCOLS):
                if not self._is_wall(r, c, door_open=True) or (r, c) == self.DOOR_POS:
                    for has_key in [False, True]:
                        for ball_removed in [False, True]:
                            for door_open in [False, True]:
                                # Logical consistency: door can't be open without key + ball removed
                                if door_open and not (has_key and ball_removed):
                                    continue
                                # Can't be on right-room cell if door was never opened
                                if c > self.WALL_COL and not door_open:
                                    continue
                                states.append((r, c, has_key, ball_removed, door_open))
        # Add exit state
        states.append(self.EXIT_POS + (True, True, True))
        return list(set(states))

    def get_actions(self, state):
        if self.is_terminal(state):
            return ["exit"]
        return self.ACTIONS

    def is_terminal(self, state):
        r, c, has_key, ball_removed, door_open = state
        return (r, c) == self.EXIT_POS

    def _is_wall(self, r, c, door_open: bool) -> bool:
        """True if (r,c) is an impassable wall cell."""
        if c == self.WALL_COL:
            if (r, c) == self.DOOR_POS:
                return not door_open  # passable only when door is open
            return True
        return False

    def step(self, state, action):
        """
        Execute action from state.

        Returns
        -------
        (next_state, reward)
        """
        if action == "exit":
            return state, 0.0

        r, c, has_key, ball_removed, door_open = state

        if action in self._DELTAS:
            dr, dc = self._DELTAS[action]
            nr, nc = r + dr, c + dc
            # Boundary check
            if not (0 <= nr < self.NROWS and 0 <= nc < self.NCOLS):
                return state, self.R_STEP
            # Wall check
            if self._is_wall(nr, nc, door_open):
                return state, self.R_STEP
            return (nr, nc, has_key, ball_removed, door_open), self.R_STEP

        if action == "pick":
            # Pick up ball
            if (r, c) == self.BALL_POS and not ball_removed:
                return (r, c, has_key, True, door_open), self.R_PICK_BALL
            # Pick up key
            if (r, c) == self.KEY_POS and not has_key:
                return (r, c, True, ball_removed, door_open), self.R_PICK_KEY
            # Invalid pick
            return state, self.R_INVALID

        if action == "open_door":
            if has_key and ball_removed and not door_open:
                # Must be adjacent to the door or on ball cell (left side)
                adjacent = (abs(r - self.DOOR_POS[0]) + abs(c - self.DOOR_POS[1]) <= 1)
                if adjacent:
                    return (r, c, has_key, ball_removed, True), self.R_OPEN_DOOR
            return state, self.R_INVALID

        return state, self.R_INVALID


# ---------------------------------------------------------------------------
# Task 3a — Random agent start
# ---------------------------------------------------------------------------


class LockedDoorEnvRandomStart(LockedDoorEnv):
    """
    Variant of LockedDoorEnv where the agent starts at a random cell
    in the left room at the beginning of each episode.
    """

    LEFT_ROOM_CELLS = [
        (r, c)
        for r in range(LockedDoorEnv.NROWS)
        for c in range(LockedDoorEnv.WALL_COL)
        if (r, c) != LockedDoorEnv.BALL_POS and (r, c) != LockedDoorEnv.KEY_POS
    ]

    def sample_start(self):
        r, c = random.choice(self.LEFT_ROOM_CELLS)
        return (r, c, False, False, False)

    @property
    def initial_state(self):
        return self.sample_start()

    @initial_state.setter
    def initial_state(self, value):
        pass  # ignore fixed assignment from parent


# ---------------------------------------------------------------------------
# Task 3b — Multi-color keys at random positions
# ---------------------------------------------------------------------------


class LockedDoorEnvMultiColor(LockedDoorEnv):
    """
    Variant of LockedDoorEnv where multiple keys of different colors
    are spawned at random positions in the left room.

    The door is BLUE; only the blue key opens it.
    Other keys (red, green, yellow) are distractors.

    State: (agent_row, agent_col, held_key_color, ball_removed, door_open)
    where held_key_color ∈ {None, 'blue', 'red', 'green', 'yellow'}.
    """

    COLORS = ["blue", "red", "green", "yellow"]
    DOOR_COLOR = "blue"

    LEFT_CELLS = [
        (r, c)
        for r in range(LockedDoorEnv.NROWS)
        for c in range(LockedDoorEnv.WALL_COL)
        if (r, c) != LockedDoorEnv.BALL_POS
    ]

    def __init__(self, n_distractor_keys: int = 2):
        self.n_distractor_keys = n_distractor_keys
        self._reset_keys()
        # State: (r, c, held_color_str, ball_removed, door_open)
        # held_color_str is a string for JSON serialisability
        self.initial_state = (self.AGENT_START[0], self.AGENT_START[1], "none", False, False)
        self.max_steps = 600

    def _reset_keys(self):
        """Randomise key positions for this episode."""
        positions = random.sample(self.LEFT_CELLS, self.n_distractor_keys + 1)
        self.key_positions = {}  # color -> (r,c)
        distractor_colors = [c for c in self.COLORS if c != self.DOOR_COLOR]
        random.shuffle(distractor_colors)
        for i, color in enumerate([self.DOOR_COLOR] + distractor_colors[: self.n_distractor_keys]):
            self.key_positions[color] = positions[i]

    def sample_start(self):
        self._reset_keys()
        return (self.AGENT_START[0], self.AGENT_START[1], "none", False, False)

    def is_terminal(self, state):
        r, c, held, ball_removed, door_open = state
        return (r, c) == self.EXIT_POS

    def get_states(self):
        """States for multi-color variant."""
        held_options = ["none"] + self.COLORS
        states = []
        for r in range(self.NROWS):
            for c in range(self.NCOLS):
                for held in held_options:
                    for ball_removed in [False, True]:
                        for door_open in [False, True]:
                            if door_open and not (held == self.DOOR_COLOR and ball_removed):
                                continue
                            if c > self.WALL_COL and not door_open:
                                continue
                            states.append((r, c, held, ball_removed, door_open))
        return list(set(states))

    def get_actions(self, state):
        if self.is_terminal(state):
            return ["exit"]
        return self.ACTIONS

    def step(self, state, action):
        if action == "exit":
            return state, 0.0

        r, c, held, ball_removed, door_open = state

        if action in self._DELTAS:
            dr, dc = self._DELTAS[action]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.NROWS and 0 <= nc < self.NCOLS):
                return state, self.R_STEP
            if self._is_wall(nr, nc, door_open):
                return state, self.R_STEP
            return (nr, nc, held, ball_removed, door_open), self.R_STEP

        if action == "pick":
            # Pick ball
            if (r, c) == self.BALL_POS and not ball_removed:
                return (r, c, held, True, door_open), self.R_PICK_BALL
            # Pick a key (first match at current position)
            if held == "none":
                for color, pos in self.key_positions.items():
                    if pos == (r, c):
                        reward = self.R_PICK_KEY if color == self.DOOR_COLOR else self.R_STEP
                        return (r, c, color, ball_removed, door_open), reward
            return state, self.R_INVALID

        if action == "open_door":
            if held == self.DOOR_COLOR and ball_removed and not door_open:
                adjacent = (abs(r - self.DOOR_POS[0]) + abs(c - self.DOOR_POS[1]) <= 1)
                if adjacent:
                    return (r, c, held, ball_removed, True), self.R_OPEN_DOOR
            return state, self.R_INVALID

        return state, self.R_INVALID


# ---------------------------------------------------------------------------
# Locked Door visualization helpers
# ---------------------------------------------------------------------------


def render_locked_door(env, agent=None, state=None, title="Locked Door Environment") -> None:
    """
    Render the Locked Door environment grid.
    If agent provided, overlay greedy policy arrows.
    If state provided, mark agent position.
    """
    NROWS, NCOLS = env.NROWS, env.NCOLS
    WALL_COL = env.WALL_COL

    fig, ax = plt.subplots(figsize=(NCOLS * 0.9, NROWS * 0.9))

    # Determine door_open from state or default False
    door_open = False
    agent_pos = None
    if state is not None:
        agent_pos = (state[0], state[1])
        door_open = state[4] if len(state) > 4 else False

    for r in range(NROWS):
        for c in range(NCOLS):
            y = NROWS - 1 - r
            if c == WALL_COL and (r, c) != env.DOOR_POS:
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color="dimgray", ec="black", lw=1.0))
            elif (r, c) == env.DOOR_POS:
                color = "deepskyblue" if door_open else "royalblue"
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color=color, ec="black", lw=1.5))
                label = "D(open)" if door_open else "D(locked)"
                ax.text(c + 0.5, y + 0.5, label, ha="center", va="center",
                        fontsize=6, color="white", fontweight="bold")
            elif (r, c) == env.EXIT_POS:
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color="gold", ec="grey", lw=0.8))
                ax.text(c + 0.5, y + 0.5, "EXIT", ha="center", va="center",
                        fontsize=7, fontweight="bold")
            elif (r, c) == env.KEY_POS:
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color="lightyellow", ec="grey", lw=0.8))
                ax.text(c + 0.5, y + 0.5, "KEY\n🔑", ha="center", va="center", fontsize=7)
            elif (r, c) == env.BALL_POS:
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color="lightyellow", ec="grey", lw=0.8))
                ax.text(c + 0.5, y + 0.5, "BALL\n⚽", ha="center", va="center", fontsize=7)
            else:
                ax.add_patch(plt.Rectangle((c, y), 1, 1, color="whitesmoke", ec="grey", lw=0.5))

            if agent_pos == (r, c):
                ax.plot(c + 0.5, y + 0.5, "r*", markersize=18, zorder=5)

    # Room labels
    ax.text(2, NROWS - 0.05, "Left Room", ha="center", va="top",
            fontsize=9, color="navy", fontweight="bold")
    ax.text(8, NROWS - 0.05, "Right Room", ha="center", va="top",
            fontsize=9, color="navy", fontweight="bold")

    ax.set_xlim(0, NCOLS)
    ax.set_ylim(0, NROWS)
    ax.set_xticks(range(NCOLS + 1))
    ax.set_yticks(range(NROWS + 1))
    ax.set_xticklabels([str(i) for i in range(NCOLS + 1)], fontsize=6)
    ax.set_yticklabels([str(i) for i in range(NROWS + 1)], fontsize=6)
    ax.set_title(title, fontsize=11, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color="dimgray", label="Wall"),
        mpatches.Patch(color="royalblue", label="Locked door"),
        mpatches.Patch(color="gold", label="Exit"),
        mpatches.Patch(color="lightyellow", label="Key / Ball"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.show()


def plot_locked_door_rewards(results: dict, title: str = "Q-Learning — Locked Door Rewards",
                              window: int = 100) -> None:
    """Plot episode rewards for Locked Door training."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    rewards = np.array(results["episode_rewards"])
    deltas = np.array(results["delta_history"])

    # Rewards
    ax = axes[0]
    ax.plot(rewards, linewidth=0.3, color="steelblue", alpha=0.3)
    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(rewards)), rolling, linewidth=1.8,
                color="darkorange", label=f"Rolling mean (w={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Episode Rewards")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Convergence
    ax = axes[1]
    ax.plot(deltas, linewidth=0.3, color="steelblue", alpha=0.3)
    if len(deltas) >= window:
        rolling = np.convolve(deltas, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(deltas)), rolling, linewidth=1.8,
                color="darkorange", label=f"Rolling mean (w={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("max |ΔQ|")
    ax.set_title("Convergence (max |ΔQ| per episode)")
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fname = title.lower().replace(" ", "_").replace("—", "").replace("(", "").replace(")", "")
    plt.show()


def exploit_locked_door(env, agent, max_steps: int = 200, verbose: bool = True):
    """
    Run one greedy (epsilon=0) episode on the Locked Door environment.
    Returns (trajectory, total_reward).
    """
    old_eps = agent.epsilon
    agent.epsilon = 0.0  # fully greedy

    start = getattr(env, "initial_state", None)
    if start is None or callable(start):
        start = (env.AGENT_START[0], env.AGENT_START[1], False, False, False)

    state = start
    trajectory = [state]
    total_reward = 0.0

    for step in range(max_steps):
        if env.is_terminal(state):
            if verbose:
                print(f"  ✓ Reached EXIT at step {step}! Total reward: {total_reward:.1f}")
            break
        action = agent.choose_action(state)
        if action is None or action == "exit":
            break
        next_state, reward = env.step(state, action)
        total_reward += reward
        if verbose:
            r, c = state[0], state[1]
            print(f"  Step {step:3d}: pos=({r},{c})  action={action:10s}  "
                  f"reward={reward:+.0f}  state={state[2:]}")
        state = next_state
        trajectory.append(state)
    else:
        if verbose:
            print(f"  ✗ Max steps reached. Total reward: {total_reward:.1f}")

    agent.epsilon = old_eps
    return trajectory, total_reward


def plot_success_rate(results_list: list, labels: list, window: int = 200,
                      title: str = "Q-Learning Success Rate") -> None:
    """Plot rolling success rate (reached exit) across multiple runs."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for results, label in zip(results_list, labels):
        rewards = np.array(results["episode_rewards"])
        # Success = episode reward > 0 means agent reached exit
        success = (rewards > 0).astype(float)
        if len(success) >= window:
            rolling = np.convolve(success, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(success)), rolling, linewidth=1.8, label=label)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate (rolling)")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
