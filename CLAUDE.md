# Reinforcement Learning - Uniandes (ISIS 4222)

## Project Structure

- `Assignments/` - Jupyter notebooks for each assignment
- `Assignments/scripts/` - Python modules (agents, environments, visualizations)
- `Assignments/img/` - Images referenced in notebooks
- Original assignment specs: https://github.com/FLAGlab/isis4222-rl

## Critical Rules from Past Grading Feedback

### 1. Analysis MUST be comprehensive and per-state/per-situation (CRITICAL)

**Problem (Assignment 3):** "Análisis superficial debió hacerse por cada situación. Faltó el Gridworld grande."

**Rule:** Every analysis section MUST include:
- A state-by-state breakdown explaining the policy/value for EACH state
- Justification of WHY each state has that value/policy (proximity to rewards, walls, noise effects)
- If multiple grid sizes exist (small + large), analyze ALL of them
- Never write a generic paragraph — always provide a detailed table or per-state explanation
- Include specific numerical values from the execution output

### 2. Implementations must follow the spec EXACTLY

**Problem (Assignment 1):** "arms no está propiamente definido", "no se implementó occurrences", "run debe retornar una lista", "Epsilon no decae en la función run"

**Rule:**
- Read the assignment specification character by character
- Every attribute mentioned must be implemented with the exact name and semantics
- Every return type mentioned must be respected
- Every behavioral requirement (e.g., "epsilon decays") must be implemented
- Test each requirement individually before moving on

### 3. Always include ALL grids/environments mentioned

**Problem (Assignment 3):** "Faltó el Gridworld grande" (repeated 6 times)

**Rule:** If the assignment mentions multiple environments, grids, or configurations:
- Implement and analyze ALL of them, not just the default/small one
- Each environment deserves its own section with full analysis
- Check the original repo (FLAGlab/isis4222-rl) for any additional environments

### 4. Support analysis with real execution outputs and visualizations

**Rule:**
- Every claim must be backed by actual code execution output
- Include convergence curves, heatmaps, policy arrow visualizations
- Use side-by-side comparisons when comparing methods
- Show the actual numerical values, not just "the values are similar"

### 5. Answer questions with structured, detailed responses

**Rule:** For each question in the assignment:
- Restate the question clearly
- Provide a direct answer first
- Then provide detailed justification with:
  - Per-state analysis where applicable
  - Comparison tables
  - Specific numbers from execution
  - Theoretical explanation of WHY

### 6. Each assignment notebook must only use its own scripts (NO cross-assignment imports)

**Rule:** Notebooks must NOT import scripts from previous assignments. Each assignment is submitted independently, so its notebook must be self-contained with only its own scripts.
- Assignment 5 (SARSA) → only use `scripts.sarsa_agent` (and `scripts.td_learning` if needed)
- Assignment 6 (Q-Learning) → only use its own Q-learning scripts
- If shared functionality is needed (e.g., GridWorldMDP, visualization helpers), duplicate or re-implement it in the assignment's own script files
- Never import from `value_iteration`, `policy_iteration`, `mcm`, etc. in later assignments

## Technical Notes

### Import Pattern for Scripts

Scripts in `Assignments/scripts/` use relative imports internally (`from value_iteration import ...`).
When called from notebooks, they need `scripts.` prefix. All scripts use try/except pattern:
```python
try:
    from value_iteration import GridWorldMDP
except ImportError:
    from scripts.value_iteration import GridWorldMDP
```

### Agent Interface Compatibility

All agents must implement these methods for visualization compatibility:
- `get_value(state)` → float
- `get_policy(state)` → str or None
- `get_qvalue(state, action)` → float (optional)

### Visualization Helpers

- `plot_values_and_policy(mdp, agent, title, ax)` — heatmap + arrows
- `compare_values_heatmap(mdp, agent_a, agent_b)` — side-by-side + diff
- `compare_policies_table(mdp, agent_a, agent_b)` — text table

### Running Notebooks

```bash
.venv/bin/jupyter nbconvert --to notebook --execute "Assignments/NOTEBOOK.ipynb" --output "NOTEBOOK.ipynb" --ExecutePreprocessor.timeout=300
```

## Assignment Status

- Assignment 1: Completed (had issues with attribute definitions and return types)
- Assignment 2: Completed (100%)
- Assignment 3: Completed (lost points on superficial analysis)
- Assignment 4: Completed (Monte Carlo Methods)
- Assignment 5: Completed (TD Learning + SARSA)
- Assignment 6: Pending (Q-Learning)
