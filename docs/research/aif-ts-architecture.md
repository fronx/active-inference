# `aif-ts` Architecture: Zero-Dependency TypeScript Active Inference Toolkit

> **Companion UI Integration Spec:** See [`docs/research/ui-and-toolkit-boundary.md`](./ui-and-toolkit-boundary.md) for the three-layer boundary between `packages/aif-ts/`, thin domain model specs, and the pure view layer in `spirit-realm/` and `web/client/`.

## 1. Design Philosophy & Motivation

`packages/aif-ts/` is a **focused, mathematically rigorous, shareable TypeScript Active Inference toolkit** built directly from the repository's SPM12-verified Python implementation (`python/src/aif/`) and the causal-reduction methodology developed in Spirit Realm (`docs/research/formula-evolution.md`).

Its core design constraints are:

1. **Zero runtime dependencies (`dependencies: {}`)**: Pure ES2022 TypeScript backed by `Float64Array` typed arrays, running identically in browsers (60fps canvas / Web Workers) and Node.js without native addons, Python subprocesses, or WebAssembly glue.
2. **SPM12 / Python numerical parity**: Every low-level continuous (`spm_ADEM`) and discrete (`spm_MDP_VB_X`) mathematical primitive is regression-tested against golden JSON fixtures exported directly from GNU Octave + SPM12 (`python/fixtures/*.mat` → `packages/aif-ts/fixtures/*.json`).
3. **Single-functional exact-gradient discipline**: Every continuous variational force is derived from a single scalar Variational Free Energy $F$, verified against central finite differences (`< 1e-6` default; `< 1e-8` with `Tape`/`Var` reverse-mode AD).
4. **Provenance & causal-reduction first**: Free-energy factors carry first-class scientific provenance metadata (`T0_PURE_AIF`, `T1_WORLD_PHYSICS`, `T2_REGIME_PRIOR`, `T3_GRAFT_DEBT`, `dof`, `equation`), enabling automated Formula Ledger generation, Two-Stroke Ratchet enforcement, and Leave-One-Out (LOO) causal ablations directly from live model code.

---

## 2. Layered Package Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Core & Math - packages/aif-ts/src/core & math"]
        CORE["core/: StateLayout, SimulationResult, FreeEnergyTrace, MultiTrialResult, solve()"]
        LINALG["math/linalg.ts: Float64 Matrix/Tensor, LU, Cholesky, Jacobi Eigen & SVD, Padé-13 expm, spmInv/LogDet/Svd/Softmax"]
        GEN["math/generalized.ts: generalizedPrecision, delayOperator, temporalEmbed, localLinearize, smoothInnovations"]
        TENS["math/tensors.ts: tensorDot, tensorCross, expectedInfoGain, Lanczos gammaln, digamma, klDirichlet"]
        KAL["math/kalman.ts: bayesianInfoGain, kalmanGain, bernoulliKL, laplacePosteriorVariance, welsch, gaussianKernel2D"]
        DIFF["math/diff.ts: Tape/Var Reverse-Mode AD, FiniteDiffBackend, AnalyticalBackend, AutodiffBackend"]
    end

    subgraph L2["Layer 2: Solvers - packages/aif-ts/src/solvers"]
        ADEM["solvers/adem.ts: solveAdem (SPM12 spm_ADEM)"]
        MDP["solvers/mdpVbX.ts: solveMdpVbX (SPM12 spm_MDP_VB_X)"]
        STEP["solvers/variationalStepper.ts: VariationalStepper, naturalLogitStep, secondOrderStep"]
    end

    subgraph L3["Layer 3: Declarative DSL & Workbench - packages/aif-ts/src/dsl & workbench"]
        DSL["dsl/: EnergyTerm, CompositeFreeEnergy, ContinuousSystem, Population, SpatialGridField, CouplingChannel"]
        WB["workbench/: verifyGradients, diagnostics, sweeps, FormulaLedger, checkStrokeRatchet, runAblationMatrix"]
    end

    subgraph L4["Layer 4: Reference Models & App Consumers"]
        MODELS["models/: psychology, tmaze, SocialFieldProto"]
        SR["spirit-realm/ & web/client/: Thin domain specs + pure views"]
    end

    LINALG --> GEN
    LINALG --> TENS
    LINALG --> DIFF
    CORE --> ADEM
    CORE --> MDP
    GEN --> ADEM
    DIFF --> ADEM
    TENS --> MDP
    KAL --> STEP
    ADEM --> DSL
    MDP --> DSL
    STEP --> DSL
    DIFF --> DSL
    DSL --> WB
    DSL --> MODELS
    WB --> MODELS
    MODELS --> SR
    DSL --> SR
    STEP --> SR
```

---

## 3. Exact Correspondence: SPM12 ↔ `python/src/aif` ↔ `packages/aif-ts`

| Layer | SPM12 (Octave/MATLAB) | `python/src/aif/` | `packages/aif-ts/src/` | Verification Fixture & Tolerance |
|---|---|---|---|---|
| **State Packing** | `spm_vec`, `spm_unvec` | `core/layout.py` (`StateLayout`, `FieldSpec`) | `core/layout.ts` (`StateLayout`, `FieldSpec`, F/C order) | Exact F-order & trajectory round-trip |
| **Result Envelope** | `DEM` / `MDP` structs | `core/types.py`, `core/runner.py` (`solve`) | `core/types.ts`, `core/runner.ts` (`solve`) | Uniform `SimulationResult` + `toJson()` |
| **Stabilized Linalg** | `spm_inv`, `spm_logdet`, `spm_svd`, `spm_softmax` | `math/linalg.py` | `math/linalg.ts` (`spmInv`, `spmLogDet`, `spmSvd`, `spmSoftmax`) | `fixtures/math_continuous.json` (`< 1e-12`*) |
| **Generalized Coords** | `spm_DEM_R`, `spm_DEM_T`, `spm_DEM_embed`, `spm_dx`, `spm_DEM_z` | `math/generalized.py` | `math/generalized.ts` (`generalizedPrecision`, `delayOperator`, `temporalEmbed`, `localLinearize`, `smoothInnovations`) | `fixtures/math_continuous.json` (`< 1e-11`) |
| **Discrete Tensors** | `spm_dot`, `spm_cross`, `spm_MDP_G`, `spm_KL_dir`, `spm_psi`, `spm_betaln`, `spm_wnorm` | `math/tensors.py` | `math/tensors.ts` (`tensorDot`, `tensorCross`, `expectedInfoGain`, `klDirichlet`, `spmPsi`, `spmBetaln`, `dirichletNovelty`) | `fixtures/math_discrete.json` (`< 1e-12`) |
| **Laplace / Kalman** | *(Spirit Realm Level 1b/1c T0)* | — | `math/kalman.ts` (`bayesianInfoGain`, `kalmanGain`, `bernoulliKL`, `laplacePosteriorVariance`, `welschPotential`) | Exact analytical + central FD (`< 1e-8`) |
| **Differentiation** | `spm_diff` (forward FD, `exp(-8)`) | `math/diff.py` (`FiniteDiff`, `Analytical`, `JaxAutodiff`) | `math/diff.ts` (`FiniteDiffBackend`, `AnalyticalBackend`, `AutodiffBackend`, `Tape`/`Var`) | `< 1e-12` vs analytical, `< 1e-8` vs central FD |
| **Continuous ADEM** | `spm_ADEM`, `spm_ADEM_diff`, `spm_DEM_eval` | `solvers/adem.py` (`solve_adem`) | `solvers/adem.ts` (`solveAdem`) | `fixtures/synthetic_adem.json` (`< 1e-7`), `fixtures/psychology_regimes.json` |
| **Discrete POMDP** | `spm_MDP_VB_X`, `spm_MDP_update` | `solvers/mdp_vb_x.py` (`solve_mdp_vb_x`) | `solvers/mdpVbX.ts` (`solveMdpVbX`) | All 32 trials of `fixtures/tmaze_mdp.json` (`< 1e-10`) |
| **Real-Time Flow** | *(Spirit Realm continuous VFE loop)* | — | `solvers/variationalStepper.ts` (`VariationalStepper`, `naturalLogitStep`, `secondOrderStep`) | Monotone VFE descent & exact equilibrium |
| **DSL & Workbench** | — | `dsl/`, `workbench/` | `dsl/`, `workbench/` (`CompositeFreeEnergy`, `verifyGradients`, `FormulaLedger`, `checkStrokeRatchet`, `checkLedgerRatchet`, `runAblationMatrix`) | Negative tests + LOO ablation matrix |

*\*Numerical note on `spmLogDet(A_rankdef)`:* `A_rankdef = [[1, 2, 0], [2, 4, 0], [0, 0, 0]]` has exact singular values $\{5, 0, 0\}$. Octave/LAPACK's bidiagonal SVD leaks $\approx 1.04 \times 10^{-16} > 10^{-16}$ roundoff onto the zero singular value, shifting `spm_logdet` by $\ln(10^{-16}) \approx -36.8$. `aif-ts` uses one-sided Hestenes-Jacobi SVD, which resolves the exact zero singular value and recovers the true analytical pseudo-log-determinant $\ln(5)$ to 12+ decimal places.

---

## 4. Numerical Foundations (Zero-Dependency `Float64Array` Stack)

To achieve SPM12/SciPy parity without BLAS/LAPACK bindings:

- **Storage Conventions**:
  - Vectors are native `Float64Array`.
  - 2D `Matrix` values store row-major `{ rows, cols, data: Float64Array }` for cache-friendly inner loops and zero-copy interop with JS/WebGL/Canvas.
  - N-D `Tensor` values store C-order `{ shape: readonly number[], data: Float64Array }`.
  - `StateLayout` defaults to column-major (`order: "F"`) so flat state vectors match SPM12 Kronecker products and action restriction matrices $R$ without manual transposes; `matFlattenColMajor` handles the exact SPM `order='F'` flatten operations inside `solveAdem` and `solveMdpVbX`.
- **Linear Solvers & Decompositions (`src/math/linalg.ts`)**:
  - **LU with partial pivoting** (`luDecompose`, `solveLinear`, `solveLinearMatrix`, `matInv`): single factorization reused across multi-RHS solves.
  - **Cholesky** (`cholesky`): fast SPD path for `spmLogDet`.
  - **Cyclic Jacobi symmetric eigensolver** (`symmetricEigen`) and SPD matrix square root (`matSqrtmSpd`).
  - **One-sided Hestenes-Jacobi thin SVD** (`svd`, `pinv`, `spmSvd`): orthogonalizes columns of $A$ directly rather than forming $A^T A$, avoiding condition-number squaring and achieving `< 1e-13` accuracy on singular values.
  - **Higham (2005) scaling-and-squaring Padé `[13/13]` matrix exponential** (`matExpm`): exact 14 Padé coefficients and $\theta_{13} = 5.371920351148152$, matching `scipy.linalg.expm` to `< 1e-14` for `localLinearize` and `delayOperator`.
  - **Exact IEEE-754 `spacing(x)`**: bit-level `BigUint64Array` ULP increment matching MATLAB `eps(x)` in `spmInv`.
- **Special Functions (`src/math/tensors.ts`)**:
  - **Lanczos `gammaln`** ($g = 7, N = 9$ + Euler reflection for $z < 0.5$): `< 1e-14` accuracy.
  - **Recurrence + 7-term Bernoulli asymptotic `digamma`** (shifted to $z \ge 10$): `< 1e-14` accuracy across all $z > 0$, giving `< 1e-12` parity on `klDirichlet` and `spmPsi`.

---

## 5. Differentiation Backends & Exact Reverse-Mode AD

`src/math/diff.ts` provides a unified `DiffBackend` protocol with three concrete implementations:

| Backend | Class | Step / Mode | Typical Accuracy | Primary Use Case |
|---|---|---|---|---|
| **Forward / Central FD** | `FiniteDiffBackend` | `dx = exp(-8)` (forward) or `1e-6` (central) | `~1e-4` (fwd) / `~1e-10` (central) | Exact `spm_diff` parity (`solveAdem`); numerical verification (`verifyGradients`) |
| **Analytical** | `AnalyticalBackend` | Exact user-supplied Jacobians + FD fallback | `< 1e-14` | High-speed 60fps engines (`ReducedSoupEngine`, `MutableWorldEngine`, `EnergyTerm.grad`) |
| **Reverse-Mode AD** | `AutodiffBackend` + `Tape`/`Var` | Single-pass Wengert tape backpropagation | `< 1e-14` vs analytical; `< 1e-8` vs central FD | Zero-boilerplate exact VFE gradients (`createAutodiffEnergyTerm`), prototyping new `EnergyTerm`s before writing hand-tuned kernels |

The `Tape` / `Var` engine supports fluent arithmetic (`add`, `sub`, `mul`, `div`, `neg`, `pow`, `sq`, `sqrt`), transcendentals (`exp`, `log`, `sin`, `cos`, `tanh`, `sigmoid`, `softplus`, `logCosh`), smooth geometry (`hypot`, `abs`, `clamp`, `max`, `min`), and Active Inference primitives (`welsch`, `bernoulliKL`, `softmax`, `dot`, `squaredNorm`, `squaredDist`).

---

## 6. Three Complementary Solver Paradigms

1. **Batch Generalized Filtering — `solveAdem` (`src/solvers/adem.ts`)**:
   - Full port of SPM12 `spm_ADEM`: hierarchical generalized coordinates `(n, d)`, local linearization (`localLinearize`), action restriction matrix `R`, temporal delays (`Ta`, `Ty`), E-step parameter estimation in `spmSvd`-reduced subspaces, and M-step ReML precision hyperparameter updates.
   - Ideal for low-to-medium-dimensional continuous cognitive & morphogenesis models (Psychology v2, Friston morphogenesis, cult dynamics).
2. **Factorized Discrete POMDP — `solveMdpVbX` (`src/solvers/mdpVbX.ts`)**:
   - Full port of SPM12 `spm_MDP_VB_X`: variational message passing (VMP) over factorized hidden states, expected free energy with exact `expectedInfoGain` and Dirichlet parameter novelty (`wA`, `wD`), adaptive policy precision with simulated phasic dopamine traces (`wn`, `dn`), online Dirichlet learning (`a, b, c, d, e`), HMM mode, and multi-trial belief propagation.
   - Ideal for discrete epistemic foraging, T-maze, and hierarchical decision models.
3. **Real-Time Continuous Multi-Agent Flow — `VariationalStepper` (`src/solvers/variationalStepper.ts`)**:
   - Pre-allocated `Float64Array` gradient-flow integrator with adaptive substepping (`maxSubstepDt`), Euler and 2nd-order RK2 midpoint schemes, per-coordinate mobility/bounds/noise, `naturalLogitStep` (exact Fisher natural gradient $\dot{\ell} = -\kappa \frac{\partial F}{\partial w}$ dividing out $w(1-w)$), and `secondOrderStep` (generalized-coordinates position/velocity flow).
   - Ideal for 60fps interactive multi-agent studios like Spirit Realm.

---

## 7. Golden Fixture Pipeline

To guarantee long-term fidelity against GNU Octave + SPM12 without requiring Octave during TypeScript CI:

```
spm12/ + GNU Octave
  └─► python/scripts/generate_spm_fixtures.m
        └─► python/fixtures/*.mat
              └─► python/scripts/export_json_fixtures.py
                    └─► packages/aif-ts/fixtures/*.json
                          ├─ math_continuous.json     (30 keys, 4.1 KiB)
                          ├─ math_discrete.json       (18 keys, 1.6 KiB)
                          ├─ synthetic_adem.json      (9 keys, 2.7 KiB)
                          ├─ tmaze_mdp.json           (27 keys, 120.7 KiB)
                          ├─ psychology_regimes.json  (3 regimes + traces, 101.3 KiB)
                          └─ morphogenesis.json       (14 keys, 182.1 KiB)
```

Regenerate JSON fixtures anytime with:
```bash
python/.venv/bin/python python/scripts/export_json_fixtures.py
```

---

## 8. How Spirit Realm & Web UIs Consume `aif-ts`

Rather than duplicating Kalman/Laplace math, gradient verification, formula ledgers, or ODE steppers inside React apps, downstream applications consume `packages/aif-ts/` across three clean boundaries (detailed in [`docs/research/ui-and-toolkit-boundary.md`](./ui-and-toolkit-boundary.md)):

1. **Physics & Variational Primitives**: Import `bayesianInfoGain`, `kalmanGain`, `bernoulliKL`, `welschPotential`, `VariationalStepper`, `naturalLogitStep`, `secondOrderStep`, `SpatialGridField`, and `CouplingChannel` (with built-in `commCut` counterfactual isolation).
2. **Composable Model Introspection**: Compose each agent's VFE from tagged `EnergyTerm`s inside `CompositeFreeEnergy`, automatically deriving `describeProvenance()` (for `FormulaLedger`, `checkStrokeRatchet()`, and `checkLedgerRatchet()`), live `evalTermBreakdown()` (for hover/inspector panels), and live per-term toggle switches (for interactive LOO ablations).
3. **Browser-Native Continuous/Discrete Execution**: Run Psychology v2 (`solveAdem`) and T-Maze (`solveMdpVbX`) directly in browser tabs with zero Python server round-trips, while keeping `python/src/aif/` as the SPM12/JAX verification oracle.
