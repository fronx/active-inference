# `aif` — Python Active Inference Toolkit

Faithful Python port of SPM12's continuous (`spm_ADEM`) and discrete (`spm_MDP_VB_X`) active inference mathematical toolkits, wrapped in a unified modeling API with ergonomic discrete and continuous adapters.

## Installation

Managed with `uv` (requires Python 3.11+):

```bash
cd python
uv sync --extra dev          # Core (NumPy + SciPy + pytest/ruff)
uv sync --extra dev --extra jax   # Optional JAX automatic differentiation backend
```

## Quick Start

### Unified `solve()` API

Both continuous and discrete models compile through their adapter and return a uniform `SimulationResult` (or `MultiTrialResult`) with `.observations`, `.beliefs`, `.actions`, `.free_energy`, `.raw`, and `.to_json_dict()`.

```python
from aif import solve
from aif.models import (
    build_cult_model,
    build_morphogenesis_model,
    build_psychology_model,
    build_tmaze_model,
    extract_cult_traces,
)

# Continuous: Psychology v2 (healthy / depressed / manic)
psych = solve(build_psychology_model("healthy"))
print(psych.observations["mobilization"].shape)  # (48,)
print(psych.beliefs["efficacy"].shape)           # (48,)
print(psych.free_energy.variational.shape)       # (48,)

# Continuous with optional JAX exact autodiff
psych_jax = solve(build_psychology_model("healthy"), diff="jax")

# Continuous: Multi-agent Morphogenesis (Friston et al. 2015)
morph = solve(build_morphogenesis_model(layout=2, timesteps=32))
print(morph.observations["position"].shape)    # (2, 8, 32)

# Continuous: Multi-agent Cult Dynamics, Murmurations & Collective Membranes
# Regimes: "murmuration" | "open_community" | "echo_chamber" | "cult" | "internalized_cult"
cult_res = solve(build_cult_model("internalized_cult", edge_role="doubter"))
traces = extract_cult_traces(cult_res, regime="internalized_cult")
print(traces["edge_preference_falsification"][-1])  # PIMO gap |expression - belief|

# Discrete: 3-arm T-Maze epistemic foraging (32 trials with Dirichlet learning)
tmaze = solve(build_tmaze_model(n_trials=32), seed=0)
print(tmaze[0].metadata["action_labels"]["position"])  # ['go_cue', 'go_right']
```

### Architecture

- `aif.math` — Low-level continuous generalized-coordinate operators (`generalized_precision`, `temporal_embed`, `local_linearize`, `spm_inv`, `spm_logdet`, `spm_svd`), discrete tensor & Dirichlet math (`tensor_dot`, `tensor_cross`, `expected_info_gain`, `kl_dirichlet`, `spm_softmax`), and differentiation backends (`FiniteDiffBackend`, `AnalyticalBackend`, `JaxAutodiffBackend`).
- `aif.solvers` — Numerical-parity ports of `spm_ADEM` (`solve_adem`) and `spm_MDP_VB_X` (`solve_mdp_vb_x`).
- `aif.core` — Shared `StateLayout` (zero-overhead named-field packer replacing `spm_vec`/`spm_unvec`), `SimulationResult`, `FreeEnergyTrace`, and unified `solve()`.
- `aif.adapters` — Declarative `ContinuousModel`/`ContinuousAdapter` (explicit time `t`, strict restriction-matrix validation, `from_spm_spec`) and `DiscreteModel`/`DiscreteAdapter` (named factors, modalities, actions, policies, multi-trial overrides).
- `aif.dsl` — High-level modeling DSL (`ContinuousSystem`, `Regime`, `Intervention`, `Population`/`by_role`, composable `Signal` streams, Markov-blanket `gate` channels, pluggable `InnerProductSpace`/`EmbeddingSubspace` type class, `OverlappingAgencySystem`, and `describe()` anatomy).
- `aif.workbench` — Compile-time physics guardrails (`diagnose()`), 1D & two-branch hysteresis phase sweeps (`sweep_1d`, `hysteresis_sweep`), and behavioral contracts (`assert_shared_physics`, `assert_bistable`, `assert_diagnostics_ok`).
- `aif.models` — Reference ports of Psychology v2, Morphogenesis, T-Maze, DSL-backed multi-agent Cult Dynamics, and 2D Overlapping-Agency Force Alignment (`aif.models.agency`).

## Verification & Parity Testing

Golden reference fixtures are generated directly from the repository's GNU Octave + SPM12 installation:

```bash
# Regenerate fixtures from Octave (from repo root)
octave-cli --eval "addpath('python/scripts'); generate_spm_fixtures()"

# Run full parity + adapter test suite
python/.venv/bin/pytest python/tests -v

# Lint
python/.venv/bin/ruff check python/src python/tests
```
