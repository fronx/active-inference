# `aif-ts` — Zero-Dependency TypeScript Active Inference Toolkit

Pure ES2022, `Float64Array`-backed TypeScript implementation of SPM12's continuous (`spm_ADEM`) and discrete (`spm_MDP_VB_X`) Active Inference solvers, real-time continuous Variational Free Energy stepping (`VariationalStepper`), exact reverse-mode automatic differentiation (`Tape` / `Var`), a provenance-tracked VFE DSL, and a scientific causal-reduction workbench.

- **Zero runtime dependencies** (`dependencies: {}`) — runs identically in browsers and Node.js.
- **SPM12 / Octave numerical parity** — verified against exported golden JSON fixtures from GNU Octave + SPM12 (`fixtures/*.json`).
- **Single-functional exact-gradient discipline** — reverse-mode AD + central finite-difference gradient verifier (`< 1e-6` default; `< 1e-8` with `Tape`/`Var`).
- **Built-in scientific governance** — live `T0`/`T1`/`T2`/`T3` provenance tracking (`CompositeFreeEnergy.describeProvenance()`), `FormulaLedger`, `checkStrokeRatchet()`, and automated leave-one-out causal ablations (`runAblationMatrix()`).

---

## Package Layout

| Subpath | Module | Highlights |
|---|---|---|
| `aif-ts/core` | `src/core/` | `StateLayout` (F/C order named-field packer), `SimulationResult`, `FreeEnergyTrace`, `MultiTrialResult`, `createRng`, unified `solve()` |
| `aif-ts/math` | `src/math/` | Pure-TS Float64 `linalg` (`matMul`, `cholesky`, `solveLinear`, `symmetricEigen`, one-sided Jacobi `svd`, Padé-13 `matExpm`, `spmInv`, `spmLogDet`, `spmSvd`, `spmSoftmax`), `generalized` (`generalizedPrecision`, `delayOperator`, `temporalEmbed`, `localLinearize`, `smoothInnovations`), `tensors` (`tensorDot`, `tensorCross`, `expectedInfoGain`, `gammaln`, `digamma`, `klDirichlet`), `kalman` (`bayesianInfoGain`, `kalmanGain`, `bernoulliKL`, `laplacePosteriorVariance`, `welschPotential`, `gaussianKernel2D`), `diff` (`Tape`, `Var`, `valueAndGrad`, `grad`, `jacobianAD`, `FiniteDiffBackend`, `AnalyticalBackend`, `AutodiffBackend`) |
| `aif-ts/solvers` | `src/solvers/` | `solveAdem` (`spm_ADEM`), `solveMdpVbX` (`spm_MDP_VB_X`), `VariationalStepper` + `naturalLogitStep` + `secondOrderStep` |
| `aif-ts/dsl` | `src/dsl/` | `EnergyTerm`, `CompositeFreeEnergy` (with `evalTermBreakdown()` & `describeProvenance()`), `createAutodiffEnergyTerm`, `ContinuousSystem`, `ContinuousModel`, `Population`, `SpatialGridField`, `CouplingChannel` (with `commCut`) |
| `aif-ts/workbench` | `src/workbench/` | `verifyGradients`, `diagnoseContinuousModel`, `assertDiagnosticsOk`, `assertSharedPhysics`, `assertBistable`, `sweep1D`, `hysteresisSweep`, `FormulaLedger`, `scoreMilestone`, `TwoStrokeRatchet`, `checkStrokeRatchet`, `checkLedgerRatchet`, `runAblationMatrix` |
| `aif-ts/models` | `src/models/` | `buildPsychologyModel`, `buildLegacyPsychologyModel`, `buildTMazeModel`, `DiscreteModel`, `SocialFieldProto` (verified against SPM12 fixtures + LOO ablation) |

---

## Quick Start

### 1. Unified `solve()` for Continuous (`solveAdem`) & Discrete (`solveMdpVbX`) Models

```ts
import { solve, solveAdem, solveMdpVbX, matZeros } from "aif-ts";

// Continuous ADEM (generalized filtering + active inference)
const ademRes = solveAdem({
  M: [
    {
      f: (x, v) => Float64Array.from([-0.5 * x[0] + 0.8 * v[0]]),
      g: (x, v) => Float64Array.from([x[0], 0.5 * x[0] + 0.5 * v[0]]),
      x: [0.1],
      v: [0.1, 0.05],
      V: Math.exp(4),
      W: Math.exp(2),
    },
    { v: [0.0], V: 1.0 },
  ],
  G: [
    {
      f: (x, _v, a) => Float64Array.from([-0.5 * x[0] + 0.6 * a[0]]),
      g: (x, _v, a) => Float64Array.from([x[0], 0.5 * x[0] + 0.3 * a[0]]),
      x: [0.1],
      v: [0.1, 0.05],
      V: Math.exp(16),
      W: Math.exp(16),
      U: Math.exp(2),
    },
    { a: [0.0], v: [0.0], V: Math.exp(16) },
  ],
  C: matZeros(1, 16),
  U: { rows: 1, cols: 16, data: new Float64Array(16).fill(1.0) },
  options: { d: 2, n: 3, s: 1.0 },
});

// Discrete POMDP (MDP_VB_X)
const hmmRes = solve({
  A: [[[0.9, 0.1], [0.1, 0.9]]],
  B: [[[0.85, 0.15], [0.15, 0.85]]],
  D: [[0.5, 0.5]],
  O: [[[0.95, 0.9, 0.1, 0.05], [0.05, 0.1, 0.9, 0.95]]],
});
```

### 2. Exact Reverse-Mode Autodiff (`Tape` / `Var`)

```ts
import { valueAndGrad } from "aif-ts/math";

const { value, grad } = valueAndGrad(
  ([b, s, w], tape) => {
    const err = b.sub(0.5).sq().mul(2.0);
    const mask = s.sub(b).sq().mul(0.5);
    const kl = tape.bernoulliKL(w, 0.25);
    return w.mul(err).add(tape.sub(1, w).mul(err.welsch())).add(mask).add(kl);
  },
  [0.1, 0.2, 0.7],
);
```

### 3. Real-Time Continuous VFE Integration (`VariationalStepper`)

```ts
import { VariationalStepper } from "aif-ts/solvers";

const stepper = new VariationalStepper({ maxSubstepDt: 0.02, integrator: "midpoint" });
const traj = stepper.run([0.0, 0.0], 80, 0.05, (q, _t, outGrad) => {
  const e0 = q[0] - 1.5;
  const e1 = q[1] + 0.8;
  outGrad[0] = 4 * e0;
  outGrad[1] = 9 * e1;
  return 0.5 * (4 * e0 * e0 + 9 * e1 * e1);
});
```

### 4. Provenance-Tracked `CompositeFreeEnergy`, Gradient Verification & LOO Ablations

```ts
import {
  CompositeFreeEnergy,
  verifyGradients,
  FormulaLedger,
  TwoStrokeRatchet,
  checkStrokeRatchet,
  runAblationMatrix,
  buildPsychologyModel,
  buildTMazeModel,
  SocialFieldProto,
} from "aif-ts";
```

See [`docs/research/aif-ts-architecture.md`](../../docs/research/aif-ts-architecture.md) for the complete architecture and SPM12 parity matrix, and [`docs/research/ui-and-toolkit-boundary.md`](../../docs/research/ui-and-toolkit-boundary.md) for how Spirit Realm and web UIs consume `aif-ts`.

---

## Verification & Golden Fixtures

Regenerate JSON fixtures from `python/fixtures/*.mat`:

```bash
python/.venv/bin/python python/scripts/export_json_fixtures.py
```

Run typecheck and the full Vitest parity suite (from repo root):

```bash
spirit-realm/node_modules/.bin/tsc -p packages/aif-ts/tsconfig.json --noEmit
spirit-realm/node_modules/.bin/vitest run --root packages/aif-ts
```
