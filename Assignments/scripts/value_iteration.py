import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


class GridWorldMDP:
    """
    GridWorld MDP environment.

    Board cells:
        ' ' or 'S': normal (non-terminal) state
        '#':        wall/obstacle (not a valid state)
        numeric string (e.g. '+1', '-1', '-100', '+100'):
                    terminal state with that reward value

    Transition model (standard stochastic GridWorld):
        (1 - noise) probability: move in the intended direction
        noise/2 probability:     move perpendicular (left relative to action)
        noise/2 probability:     move perpendicular (right relative to action)
    If the resulting cell is a wall or out-of-bounds the agent stays put.

    Args:
        board (list[list[str]]): 2-D grid description.
        living_reward (float): reward for every non-terminal step (default 0).
        noise (float): total probability of being deflected (default 0.2).
    """

    _ACTION_DELTAS = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }
    _PERPENDICULAR = {
        "up": ("left", "right"),
        "down": ("left", "right"),
        "left": ("up", "down"),
        "right": ("up", "down"),
    }

    def __init__(self, board, living_reward=0.0, noise=0.2):
        self.board = board
        self.nrows = len(board)
        self.ncols = len(board[0]) if board else 0
        self.living_reward = living_reward
        self.noise = noise

        self.initial_state = None
        for i in range(self.nrows):
            for j in range(self.ncols):
                if board[i][j] == "S":
                    self.initial_state = (i, j)

    # ------------------------------------------------------------------
    # MDP interface
    # ------------------------------------------------------------------

    def get_states(self):
        """Return all valid (non-wall) states."""
        return [
            (i, j)
            for i in range(self.nrows)
            for j in range(self.ncols)
            if self.board[i][j] != "#"
        ]

    def get_actions(self, state):
        """Return available actions for *state*."""
        row, col = state
        cell = self.board[row][col]
        if cell == "#":
            return []
        if self.is_terminal(state):
            return ["exit"]
        return ["up", "down", "left", "right"]

    def is_terminal(self, state):
        """Return True iff *state* is a terminal (absorbing) state."""
        row, col = state
        cell = self.board[row][col]
        return cell not in (" ", "S", "#")

    def get_transitions(self, state, action):
        """
        Return list of (probability, next_state, reward) for (state, action).

        For the 'exit' action at terminal states the full terminal reward is
        returned with probability 1.
        """
        if action == "exit":
            row, col = state
            reward = float(self.board[row][col])
            return [(1.0, state, reward)]

        # Accumulate probabilities for each possible landing state
        landing = {}
        intended_prob = 1.0 - self.noise
        perp_prob = self.noise / 2.0

        for move, prob in [
            (action, intended_prob),
            (self._PERPENDICULAR[action][0], perp_prob),
            (self._PERPENDICULAR[action][1], perp_prob),
        ]:
            ns = self._next_state(state, move)
            landing[ns] = landing.get(ns, 0.0) + prob

        result = []
        for ns, prob in landing.items():
            r, c = ns
            cell = self.board[r][c]
            reward = float(cell) if cell not in (" ", "S", "#") else self.living_reward
            result.append((prob, ns, reward))
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _next_state(self, state, action):
        """Deterministic next state (walls / bounds -> stay in place)."""
        row, col = state
        dr, dc = self._ACTION_DELTAS[action]
        nr, nc = row + dr, col + dc
        if 0 <= nr < self.nrows and 0 <= nc < self.ncols and self.board[nr][nc] != "#":
            return (nr, nc)
        return state

    def step(self, state, action):
        """
        Sample a single transition (state, action) -> (next_state, reward).

        Used by model-free agents (e.g. Monte Carlo) that interact with the
        environment without accessing the underlying transition probabilities.
        """
        transitions = self.get_transitions(state, action)
        probs = [t[0] for t in transitions]
        idx = np.random.choice(len(transitions), p=probs)
        _, next_state, reward = transitions[idx]
        return next_state, reward


# ---------------------------------------------------------------------------
# ValueIteration
# ---------------------------------------------------------------------------


class ValueIteration:
    """
    Value Iteration agent for solving MDPs.

    Attributes:
        mdp        -- the MDP to solve (e.g. GridWorldMDP)
        discount   -- discount factor gamma (default 0.9)
        iterations -- number of Bellman sweeps
        values     -- dict mapping state -> V(s) after running the algorithm
    """

    def __init__(self, mdp, discount=0.9, iterations=100):
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = {s: 0.0 for s in mdp.get_states()}
        self.run_value_iteration()

    # ------------------------------------------------------------------
    # Core algorithm
    # ------------------------------------------------------------------

    def run_value_iteration(self):
        """Execute *iterations* Bellman-optimality sweeps."""
        for _ in range(self.iterations):
            new_values = {}
            for state in self.mdp.get_states():
                if self.mdp.is_terminal(state):
                    new_values[state] = 0.0
                    continue
                actions = self.mdp.get_actions(state)
                if not actions:
                    new_values[state] = 0.0
                    continue
                new_values[state] = max(
                    self.compute_qvalue_from_values(state, a) for a in actions
                )
            self.values = new_values

    # ------------------------------------------------------------------
    # Query interface
    # ------------------------------------------------------------------

    def get_value(self, state):
        """Return V(s)."""
        return self.values.get(state, 0.0)

    def compute_qvalue_from_values(self, state, action):
        """Return Q(s, a) using the current value table."""
        return sum(
            prob * (reward + self.discount * self.values.get(ns, 0.0))
            for prob, ns, reward in self.mdp.get_transitions(state, action)
        )

    def compute_action_from_values(self, state):
        """Return the greedy action with respect to the current values."""
        if self.mdp.is_terminal(state):
            return None
        actions = self.mdp.get_actions(state)
        if not actions:
            return None
        return max(actions, key=lambda a: self.compute_qvalue_from_values(state, a))

    def get_action(self, state):
        """Return the policy action (no exploration)."""
        return self.compute_action_from_values(state)

    def get_qvalue(self, state, action):
        """Return Q(s, a)."""
        return self.compute_qvalue_from_values(state, action)

    def get_policy(self, state):
        """Return policy action; None if state is terminal or has no actions."""
        if self.mdp.is_terminal(state):
            return None
        actions = self.mdp.get_actions(state)
        if not actions:
            return None
        return self.compute_action_from_values(state)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

_ARROW = {
    "up": (0, 0.32),
    "down": (0, -0.32),
    "left": (-0.32, 0),
    "right": (0.32, 0),
}


def plot_values_and_policy(mdp, agent, title="Value Iteration", ax=None):
    """
    Draw a heatmap of state values with policy arrows overlaid.

    Parameters
    ----------
    mdp   : GridWorldMDP
    agent : ValueIteration (or PolicyIteration)
    title : str
    ax    : matplotlib Axes (optional)
    """
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(mdp.ncols * 1.3, mdp.nrows * 1.3))

    values = np.full((mdp.nrows, mdp.ncols), np.nan)
    for i in range(mdp.nrows):
        for j in range(mdp.ncols):
            if mdp.board[i][j] != "#":
                values[i][j] = agent.get_value((i, j))

    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if vmin == vmax:
        vmin -= 1
        vmax += 1
    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=vmin, vmax=vmax)

    for i in range(mdp.nrows):
        for j in range(mdp.ncols):
            cell = mdp.board[i][j]
            y = mdp.nrows - 1 - i
            if cell == "#":
                ax.add_patch(plt.Rectangle((j, y), 1, 1, color="black"))
                continue
            v = values[i][j]
            color = cmap(norm(v)) if not np.isnan(v) else "lightgrey"
            ax.add_patch(plt.Rectangle((j, y), 1, 1, color=color, ec="grey", lw=0.8))
            # Value text
            brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_color = "black" if brightness > 0.5 else "white"
            ax.text(
                j + 0.5,
                y + 0.5,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=txt_color,
            )
            # Policy arrow
            if not mdp.is_terminal((i, j)):
                action = agent.get_policy((i, j))
                if action and action in _ARROW:
                    dx, dy = _ARROW[action]
                    ax.annotate(
                        "",
                        xy=(j + 0.5 + dx, y + 0.5 + dy),
                        xytext=(j + 0.5, y + 0.5),
                        arrowprops=dict(arrowstyle="->", color="navy", lw=1.5),
                    )
            else:
                ax.text(
                    j + 0.5,
                    y + 0.22,
                    f"R={cell}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="darkblue",
                    style="italic",
                )

    ax.set_xlim(0, mdp.ncols)
    ax.set_ylim(0, mdp.nrows)
    ax.set_xticks(range(mdp.ncols + 1))
    ax.set_yticks(range(mdp.nrows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title(title, fontsize=11)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)

    if show:
        plt.tight_layout()
        plt.show()


def plot_convergence(mdp, discount=0.9, max_iterations=50):
    """
    Plot the maximum |DeltaV| per iteration to illustrate convergence.

    Returns the delta series.
    """
    values = {s: 0.0 for s in mdp.get_states()}
    deltas = []

    for k in range(max_iterations):
        new_values = {}
        for state in mdp.get_states():
            if mdp.is_terminal(state):
                new_values[state] = 0.0
                continue
            actions = mdp.get_actions(state)
            if not actions:
                new_values[state] = 0.0
                continue
            best = float("-inf")
            for action in actions:
                q = sum(
                    p * (r + discount * values.get(ns, 0.0))
                    for p, ns, r in mdp.get_transitions(state, action)
                )
                best = max(best, q)
            new_values[state] = best

        delta = max(abs(new_values[s] - values[s]) for s in mdp.get_states())
        deltas.append(delta)
        values = new_values
        if delta < 1e-9:
            break

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(deltas) + 1), deltas, marker="o", linewidth=1.5)
    plt.xlabel("Iteration")
    plt.ylabel("Max |DeltaV|")
    plt.title(f"Value Iteration Convergence (gamma={discount})")
    plt.yscale("log")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()
    return deltas
