import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from value_iteration import GridWorldMDP, ValueIteration, plot_values_and_policy


# ---------------------------------------------------------------------------
# Independent functions required by the assignment
# ---------------------------------------------------------------------------

def policy_evaluation(mdp, policy, discount, theta=1e-6, max_iter=1000):
    """
    Evaluate a fixed policy by iterative policy evaluation.

    Solves the linear system V_pi(s) = sum_{s'} T(s,pi(s),s')[R + gamma*V_pi(s')]
    iteratively until convergence.

    Parameters
    ----------
    mdp      : GridWorldMDP
    policy   : dict  state (tuple) -> action (str), maps each non-terminal
               state to the action the current policy prescribes
    discount : float  gamma
    theta    : float  convergence threshold (default 1e-6)
    max_iter : int    maximum sweeps (default 1000)

    Returns
    -------
    dict  state -> V_pi(s)
    """
    values = {s: 0.0 for s in mdp.get_states()}

    for _ in range(max_iter):
        delta = 0.0
        new_values = {}
        for state in mdp.get_states():
            if mdp.is_terminal(state):
                new_values[state] = 0.0
                continue
            action = policy.get(state)
            if action is None:
                new_values[state] = 0.0
                continue
            v = sum(
                prob * (reward + discount * values.get(ns, 0.0))
                for prob, ns, reward in mdp.get_transitions(state, action)
            )
            new_values[state] = v
            delta = max(delta, abs(v - values[state]))
        values = new_values
        if delta < theta:
            break

    return values


def policy_iteration(mdp, discount, max_iter=100):
    """
    Policy Iteration algorithm.

    Alternates between policy evaluation and greedy policy improvement
    until the policy is stable (no action changes).

    Parameters
    ----------
    mdp      : GridWorldMDP
    discount : float  gamma
    max_iter : int    maximum policy-improvement iterations

    Returns
    -------
    tuple  (values dict, policy dict, iterations_to_converge int)
    """
    states = mdp.get_states()

    # Initialise with a fixed (e.g. 'up') policy for non-terminal states
    policy = {}
    for state in states:
        if not mdp.is_terminal(state):
            actions = mdp.get_actions(state)
            if actions:
                policy[state] = actions[0]

    values = {s: 0.0 for s in states}

    for iteration in range(1, max_iter + 1):
        # --- Policy evaluation ---
        values = policy_evaluation(mdp, policy, discount)

        # --- Policy improvement ---
        policy_stable = True
        for state in states:
            if mdp.is_terminal(state):
                continue
            actions = mdp.get_actions(state)
            if not actions:
                continue
            old_action = policy.get(state)
            best_action = max(
                actions,
                key=lambda a: sum(
                    prob * (reward + discount * values.get(ns, 0.0))
                    for prob, ns, reward in mdp.get_transitions(state, a)
                ),
            )
            policy[state] = best_action
            if old_action != best_action:
                policy_stable = False

        if policy_stable:
            return values, policy, iteration

    return values, policy, max_iter


# ---------------------------------------------------------------------------
# PolicyIteration agent (extends ValueIteration interface)
# ---------------------------------------------------------------------------

class PolicyIteration(ValueIteration):
    """
    Policy Iteration agent for solving MDPs.

    Extends the ValueIteration interface so helper functions such as
    plot_values_and_policy work seamlessly with both agents.

    The heavy lifting is done by the independent functions
    policy_evaluation() and policy_iteration() defined above.

    Attributes
    ----------
    mdp                   -- the MDP to solve
    discount              -- discount factor gamma
    iterations            -- maximum policy-improvement rounds
    values                -- dict  state -> V_pi*(s)
    policy                -- dict  state -> optimal action
    iterations_to_converge-- number of rounds until policy was stable
    """

    def __init__(self, mdp, discount=0.9, iterations=100):
        # Store parameters WITHOUT calling super().__init__ to avoid
        # running value_iteration prematurely
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = {s: 0.0 for s in mdp.get_states()}
        self.policy = {}
        self.iterations_to_converge = 0
        self._run_policy_iteration()

    # ------------------------------------------------------------------

    def _run_policy_iteration(self):
        """Run policy iteration using the standalone function."""
        self.values, self.policy, self.iterations_to_converge = policy_iteration(
            self.mdp, self.discount, self.iterations
        )

    # Override abstract-ish methods from ValueIteration -----------------

    def run_value_iteration(self):
        """No-op: this agent uses policy iteration instead."""
        pass

    def compute_action_from_values(self, state):
        return self.policy.get(state)

    def get_action(self, state):
        return self.policy.get(state)

    def get_policy(self, state):
        if self.mdp.is_terminal(state):
            return None
        return self.policy.get(state)
