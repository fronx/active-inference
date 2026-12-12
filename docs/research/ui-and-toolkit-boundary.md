# Web UI & Toolkit Boundary Architecture

**Status:** Implementation-Ready Architecture Specification  
**Scope:** Porting [`spirit-realm/`](../../spirit-realm/) and [`web/client/`](../../web/client/) + [`web/server/`](../../web/server/) onto the zero-dependency [`packages/aif-ts/`](../../packages/aif-ts/) toolkit  
**Companion Docs:** [aif-ts-architecture.md](aif-ts-architecture.md) · [formula-evolution.md](formula-evolution.md) · [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md) · [agency-and-mutable-world-action-space.md](agency-and-mutable-world-action-space.md)

---

## Executive Summary

Today this repository contains **two independent web UIs** (`spirit-realm/` for real-time 2D multi-agent Active Inference and `web/client/` + `web/server/` for ADEM trajectory & phase-diagram exploration) that suffer from opposite halves of the same architectural gap:

- **`spirit-realm/`** embeds ~9,900 lines of bespoke simulation engines directly inside the frontend app, duplicates Canvas/Sidebar/Inspector components per level, mixes rendering utilities (`beliefVecColor`) with physics engines, and cannot wire in the newest zero-graft-debt Level `1c` engine ([`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts)) without cloning a fourth UI stack.
- **`web/client/` + `web/server/`** delegates every slider change over HTTP/SSE to a local Express server backed by a JSON disk cache and a single serialized Python subprocess ([`web/server/src/python.ts`](../../web/server/src/python.ts)), preventing static browser deployment and blocking parameter sweeps behind a FIFO queue.

With [`packages/aif-ts/`](../../packages/aif-ts/) providing SPM12/Python-verified continuous (`solveAdem`) and discrete (`solveMdpVbX`) solvers, real-time variational stepping (`VariationalStepper`), composable provenance-tracked free energy (`CompositeFreeEnergy`, `EnergyTerm`, `evalTermBreakdown()`, `describeProvenance()`), spatial/blanket primitives (`SpatialGridField`, `CouplingChannel` with `commCut`), and scientific verification (`verifyGradients()`, `checkStrokeRatchet()`, `runAblationMatrix()`), both web UIs can converge onto **one hard three-layer architecture**:

1. **Layer 1 — Generic Toolkit (`packages/aif-ts/`):** Reusable, zero-dependency, domain-agnostic Active Inference theory, solvers, DSL, workbench, and headless session/introspection contracts. Zero React, zero DOM, zero domain concepts.
2. **Layer 2 — Thin Domain Model Specs (`spirit-realm/src/models/`, `web/client/src/models/`):** Declarative ~150–300 LOC model assemblies combining `aif-ts` `EnergyTerm`s / `ContinuousSystem`s with parameter schemas, presets, behavioral probes, and pure visual-frame adapters. Zero custom Euler/Kalman/gradient loops.
3. **Layer 3 — Pure View & Interactive Lab (`spirit-realm/src/components/`, `web/client/src/components/`):** Schema-driven parameter sidebars, live provenance & per-term force/energy inspectors with one-click term ablations and `commCut` switches, and a unified layered 60fps `WorldCanvas` driven exclusively by a normalized `WorldFrame`.

---

## 1. Current State & Pain Points

### 1.1 `spirit-realm/` Audit: Entangled Engines, Duplicated UIs, and Unwired Level `1c`

An exact line-count and import-graph audit of [`spirit-realm/src/`](../../spirit-realm/src/) exposes how tightly simulation math, integrators, and React views are currently coupled:

| Area | Files | Current LOC | Architectural Pain Point |
|---|---|---:|---|
| App orchestrator | [`App.tsx`](../../spirit-realm/src/App.tsx) | 1,189 | Directly instantiates `UnifiedFieldEngine`, `ReducedSoupEngine`, and `Level2SoupEngine`; duplicates 3 React param/snapshot state trees, 3 imperative RAF draw refs (`canvasDrawRef`, `rDrawRef`, `l2DrawRef`), and 3-way conditional JSX switching (`level === "1a" \| "1b" \| "2"`). |
| Wired engines | [`fieldEngine.ts`](../../spirit-realm/src/engine/fieldEngine.ts) (3,537), [`reducedEngine.ts`](../../spirit-realm/src/engine/reducedEngine.ts) (1,608), [`level2Engine.ts`](../../spirit-realm/src/engine/level2Engine.ts) (1,440), [`efePlanner.ts`](../../spirit-realm/src/engine/efePlanner.ts) (229) | 6,814 | Each engine re-implements PRNGs, Gaussian spatial kernels, Bernoulli KL, 2D Bayesian IG / Kalman precision, Euler / second-order / natural-logit integrators, and free-energy bookkeeping from scratch. |
| **Unwired engines** | [`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts) (2,041), [`minimalSoup.ts`](../../spirit-realm/src/engine/minimalSoup.ts) (1,049) | 3,090 | **Level `1c` (`mutableWorldEngine.ts`) is not wired into `App.tsx` at all** because adding a fourth level currently requires cloning another ~1,000+ LOC of Canvas, Sidebar, Inspector, and RAF plumbing. |
| Offline provenance ledger | [`formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) | 1,444 | Manually curated metadata disconnected from live engine code (can drift), uses legacy tier names (`T0_PURE_VFE`, `T2_EXPLICIT_PRIOR`, `EXPAND`) vs. `aif-ts` (`T0_PURE_AIF`, `T2_REGIME_PRIOR`, `EXPLORE`), and is **invisible in the UI**. |
| Duplicated Canvases | [`FieldCanvas.tsx`](../../spirit-realm/src/components/FieldCanvas.tsx) (2,748), [`Level1bCanvas.tsx`](../../spirit-realm/src/components/Level1bCanvas.tsx) (461), [`Level2Canvas.tsx`](../../spirit-realm/src/components/Level2Canvas.tsx) (396) | 3,605 | Three separate Canvas 2D pipelines re-implementing world-to-screen transforms, hit testing, belief halos, trust edges, and DPR scaling. |
| Duplicated Sidebars & Inspectors | [`LearnPanel.tsx`](../../spirit-realm/src/components/LearnPanel.tsx) (338) + [`LabSidebar.tsx`](../../spirit-realm/src/components/LabSidebar.tsx) (351) + [`RightLensDock.tsx`](../../spirit-realm/src/components/RightLensDock.tsx) (1,358) + [`SelectionDock.tsx`](../../spirit-realm/src/components/SelectionDock.tsx) (892) vs. [`Level1bSidebar.tsx`](../../spirit-realm/src/components/Level1bSidebar.tsx) (265) + [`Level1bInspector.tsx`](../../spirit-realm/src/components/Level1bInspector.tsx) (415) vs. [`Level2Sidebar.tsx`](../../spirit-realm/src/components/Level2Sidebar.tsx) (204) + [`Level2Inspector.tsx`](../../spirit-realm/src/components/Level2Inspector.tsx) (291) | 4,114 | Every level ships its own slider widgets, preset lists, mini belief-space canvas (`drawBeliefPip` in `RightLensDock.tsx` cloned verbatim as `BeliefSpaceMini` in `Level1bInspector.tsx`), and agent detail cards. |

**Concrete boundary leaks found in `spirit-realm/src/components/`** (24 direct `../engine/*` imports across 19 component files):
- **Rendering helpers trapped inside Level 1a physics:** `beliefVecColor`, `beliefVecRGB`, and `clamp` are exported from [`fieldEngine.ts`](../../spirit-realm/src/engine/fieldEngine.ts), forcing [`Level1bCanvas.tsx`](../../spirit-realm/src/components/Level1bCanvas.tsx), [`Level1bInspector.tsx`](../../spirit-realm/src/components/Level1bInspector.tsx), [`Level2Canvas.tsx`](../../spirit-realm/src/components/Level2Canvas.tsx), [`Level2Sidebar.tsx`](../../spirit-realm/src/components/Level2Sidebar.tsx), [`Level2Inspector.tsx`](../../spirit-realm/src/components/Level2Inspector.tsx), and [`SlotExplainer.tsx`](../../spirit-realm/src/components/SlotExplainer.tsx) to depend on the 3,537-line Level 1a engine.
- **Physics math running inside React render loops:** [`Level1bCanvas.tsx`](../../spirit-realm/src/components/Level1bCanvas.tsx) imports `reducedWorldField` from `reducedEngine.ts` and evaluates the world field on every paint; [`Level1bSidebar.tsx`](../../spirit-realm/src/components/Level1bSidebar.tsx) hardcodes coupled log-space parameter equations (`sigmaSocToSlider`, `sliderToDisagreement`); [`SlotExplainer.tsx`](../../spirit-realm/src/components/SlotExplainer.tsx) defines its own `sigmoid`.
- **Raw engine internals passed as React props:** [`App.tsx`](../../spirit-realm/src/App.tsx) passes `W={eng.W}` (raw mutable `Float64Array` trust matrix) directly into [`LearnPanel.tsx`](../../spirit-realm/src/components/LearnPanel.tsx) and [`RightLensDock.tsx`](../../spirit-realm/src/components/RightLensDock.tsx), where [`MathDiagrams.tsx`](../../spirit-realm/src/components/MathDiagrams.tsx) recomputes `peerMeanVec()` directly inside React view helpers.

### 1.2 `web/client/` + `web/server/` Audit: Python-Over-HTTP & Serialized Disk Cache

The Active Inference Explorer ([`web/client/src/App.tsx`](../../web/client/src/App.tsx), 698 LOC) exposes three tabs—**Hierarchy & Force Space** (`agency`), **Cults, Swarms & Membranes** (`cult`), and **Psychology (v2)** (`psychology`)—wired through a heavyweight local server stack:

- **Three duplicated client pipelines:** Each tab carries its own state hooks, `AbortController` refs, debounce timers (`120 ms` / `220 ms` / `150 ms`), URL-query serializer, API wrapper ([`api.ts`](../../web/client/src/api.ts), [`cultApi.ts`](../../web/client/src/cultApi.ts), [`agencyApi.ts`](../../web/client/src/agencyApi.ts)), preset file, type file, parameter panel ([`ParameterPanel.tsx`](../../web/client/src/components/ParameterPanel.tsx), [`CultPanel.tsx`](../../web/client/src/components/CultPanel.tsx), [`AgencyPanel.tsx`](../../web/client/src/components/AgencyPanel.tsx)), and chart view.
- **Express + Disk Cache + Single Python Subprocess:** [`web/server/src/index.ts`](../../web/server/src/index.ts) (346 LOC, port `3042`) exposes 5 POST endpoints (`/api/simulate` over SSE, `/api/cult/simulate`, `/api/cult/sweep`, `/api/agency/simulate`, `/api/agency/phase-map`), duplicates `PRESETS` and `CULT_PRESETS` from `web/client/src/`, caches JSON files by SHA-256 hash on disk in [`web/server/src/cache.ts`](../../web/server/src/cache.ts) (`web/server/.cache/`, `CACHE_VERSION = "v3"`), and queues every cache miss through [`web/server/src/python.ts`](../../web/server/src/python.ts) (207 LOC), which spawns a single persistent `python -u -m aif.workers.explorer` subprocess ([`python/src/aif/workers/explorer.py`](../../python/src/aif/workers/explorer.py), 324 LOC) reading stdin/stdout JSON lines through a serialized FIFO `queue`.
- **Consequences:**
  1. Moving any slider on a fresh parameter point requires a live Node Express server *and* a configured Python virtualenv (`python/.venv`).
  2. The explorer cannot be deployed as a static web bundle (GitHub Pages / Vite static build).
  3. Multi-point sweeps (`cult_sweep`: 9×2 branches; `agency_phase_map`: 7×7 grid) head-of-line block every other request in the single-process Python queue.
  4. Only the Cult endpoint returns `diagnostics` and `dslAnatomy`; Psychology and Agency have no provenance or live term-ablation inspection at all.

---

## 2. Hard Three-Layer Architecture

Both web apps move onto a strict, unidirectional three-layer boundary where **Layer 3 never imports physics or engines**, **Layer 2 never writes custom numerical solvers**, and **Layer 1 never imports React, DOM, or domain terminology**.

```mermaid
flowchart TB
    subgraph Oracle["Offline Verification Oracle (CI / Research)"]
        PY["python/src/aif + SPM12 MATLAB"]
        FIX["packages/aif-ts/fixtures/*.json"]
        PY -->|"export_json_fixtures.py"| FIX
    end

    subgraph L1["Layer 1: Generic Active Inference Toolkit (packages/aif-ts/ — zero deps, zero DOM)"]
        CORE["core/: StateLayout, SimulationResult, FreeEnergyTrace, ActiveInferenceAdapter"]
        MATH["math/: linalg, kalman, generalized, tensors, diff (Tape/Var/FD/AD)"]
        SOLV["solvers/: solveAdem, solveMdpVbX, VariationalStepper"]
        DSL["dsl/: CompositeFreeEnergy, EnergyTerm, SpatialGridField, CouplingChannel (commCut), Population, ContinuousSystem"]
        WB["workbench/: verifyGradients, FormulaLedger, checkStrokeRatchet, runAblationMatrix, sweep1D, hysteresisSweep"]
        RT["runtime contracts: ModelSpec, ParameterSchema, SimulationSession, ProvenanceSummary, evalTermBreakdown"]
        CORE --> SOLV
        MATH --> SOLV
        MATH --> DSL
        DSL --> WB
        DSL --> RT
        SOLV --> RT
    end

    FIX -.->|"SPM12 / Python parity tests"| SOLV
    FIX -.->|"Math parity tests"| MATH

    subgraph L2["Layer 2: Thin Domain Model Specs (~150-300 LOC each, zero custom integrators)"]
        SRM["spirit-realm/src/models/: level1cModel, level1bModel, level1aModel, level2Model"]
        WCM["web/client/src/models/: psychologyModel, cultModel, agencyModel"]
        ADAPT["Pure Frame Adapters: toWorldFrame() and toBatchTraceFrame()"]
        SRM --> ADAPT
        WCM --> ADAPT
    end

    subgraph L3["Layer 3: Pure View & Interactive Lab (React + Canvas 2D — zero physics math)"]
        SIDE["SchemaSidebar (renders ParameterSchema, presets, glides, commCut)"]
        INSP["ProvenanceInspector (T0-T3 badges, live evalTermBreakdown, one-click term ablation)"]
        CANV["Unified Layered WorldCanvas (gridField, edges, hulls, agents, forceVectors, beliefMini)"]
        CHARTS["Batch Explorer Views (Recharts traces, MembraneRing, HierarchyPhaseMap via Web Worker)"]
    end

    L1 -->|"imports solvers, DSL, math, contracts"| L2
    RT -->|"type-only session/schema/breakdown contracts"| L3
    ADAPT -->|"WorldFrame / BatchTraceFrame + SimulationSession"| L3
```

### Layer 1: Generic `packages/aif-ts/` Toolkit

**Ownership & Rules:** Pure ESM TypeScript (`"dependencies": {}`), `Float64Array`-backed, identical in browsers, Web Workers, and Node. Zero domain words ("cult", "predator", "PIMO", "spirit", "apostate") and zero React/DOM imports.

- **Core (`src/core/`):** [`StateLayout`](../../packages/aif-ts/src/core/layout.ts) (column-major `pack`/`unpack`/`unpackTrajectory`/`buildRestriction`), [`SimulationResult`](../../packages/aif-ts/src/core/types.ts), `MultiTrialResult`, `FreeEnergyTrace`, `ActiveInferenceAdapter`, `createRng`, and the unified [`solve()`](../../packages/aif-ts/src/core/runner.ts) entry point.
- **Math (`src/math/`):** [`linalg.ts`](../../packages/aif-ts/src/math/linalg.ts) (`Matrix`, `Tensor`, `cholesky`, `solveLinear`, `spmInv`, `spmLogDet`, `spmSvd`, `spmSoftmax`), [`kalman.ts`](../../packages/aif-ts/src/math/kalman.ts) (`bayesianInfoGain`, `kalmanGain`, `laplacePosteriorVariance`, `bernoulliKL`, `bernoulliKLGrad`, `welschPotential`, `welschWeight`, `gaussianKernel2D`), [`generalized.ts`](../../packages/aif-ts/src/math/generalized.ts) (`generalizedPrecision`, `temporalEmbed`, `localLinearize`), [`tensors.ts`](../../packages/aif-ts/src/math/tensors.ts) (`tensorDot`, `tensorCross`, `expectedInfoGain`, `klDirichlet`), and [`diff.ts`](../../packages/aif-ts/src/math/diff.ts) (`Tape`, `Var`, `FiniteDiffBackend`, `AnalyticalBackend`, `AutodiffBackend`).
- **Solvers (`src/solvers/`):** SPM12-verified [`solveAdem`](../../packages/aif-ts/src/solvers/adem.ts) (`ADEMProblem` -> `ADEMResult`), [`solveMdpVbX`](../../packages/aif-ts/src/solvers/mdpVbX.ts) (`MDPProblem` -> `MDPResult`), and [`VariationalStepper`](../../packages/aif-ts/src/solvers/variationalStepper.ts) (`VariationalStepperConfig`, `StepDiagnostics`, `VariationalTrajectory`, `naturalLogitStep`, `secondOrderStep`) for real-time interactive multi-agent gradient flows.
- **Declarative DSL (`src/dsl/`):**
  - [`CompositeFreeEnergy`](../../packages/aif-ts/src/dsl/energy.ts) & `EnergyTerm<S, C, G>`: every term declares `id`, `label`, `equation`, `provenance` (`"T0_PURE_AIF" | "T1_WORLD_PHYSICS" | "T2_REGIME_PRIOR" | "T3_GRAFT_DEBT"`), `dof`, `eval()`, and `grad()` (or auto-derived via `createAutodiffEnergyTerm()`). Supports live non-destructive toggling (`enable()`/`disable()`/`without()`), scalar breakdowns (`evalBreakdown()` -> `EnergyBreakdown`), full UI inspection payloads (`evalTermBreakdown()` -> `TermBreakdownReport<G>` with per-term scalar energy **and** optional isolated per-term analytical gradient `grad_k`), and live provenance export (`describeProvenance()`).
  - [`SpatialGridField`](../../packages/aif-ts/src/dsl/field.ts): pure linear `T1_WORLD_PHYSICS` mutable world PDE with exact exponential-Euler `step()`, `worldErrorAndGrad()`, `actualizationSummary()`, and `describeProvenance()`.
  - [`CouplingChannel`](../../packages/aif-ts/src/dsl/blanket.ts): directed pairwise Markov-blanket trust matrix $W_{ij}$ with exact 2D `bayesianInfoGain2D`, `bernoulliKL`, `stepTrustFromGrad()`, `mutualOthering()`, and the first-class **`commCut` counterfactual switch** (`setCommCut(true)` cleanly severs all inter-agent communication while preserving physical sensing).
  - [`Population`](../../packages/aif-ts/src/dsl/population.ts) (`byRole`, `logPrec`, `Signal`, `leaveOneOutMean`) & `ContinuousSystem` (declarative ADEM compiler matching `python/src/aif/dsl`).
- **Workbench (`src/workbench/`):** [`verifyGradients()`](../../packages/aif-ts/src/workbench/verifyGradients.ts), [`FormulaLedger` / `scoreMilestone()` / `milestoneFromComposite()`](../../packages/aif-ts/src/workbench/ledger.ts), [`checkStrokeRatchet()` / `checkLedgerRatchet()`](../../packages/aif-ts/src/workbench/ratchet.ts), [`runAblationMatrix()`](../../packages/aif-ts/src/workbench/ablation.ts), and [`sweep1D()` / `hysteresisSweep()`](../../packages/aif-ts/src/workbench/sweeps.ts).
- **Uniform Runtime & Introspection Contracts:** Headless TypeScript interfaces (`ModelSpec`, `ParameterSchema`, `SimulationSession`, `ProvenanceSummary`, live term toggles) documented in [Section 4](#4-exact-interface-contracts-between-layers).

### Layer 2: Thin Domain Model Specs (`~150–300 LOC` each)

Each simulation mode in `spirit-realm/src/models/` or `web/client/src/models/` becomes a thin, declarative specification file (see [`packages/aif-ts/src/models/socialFieldProto.ts`](../../packages/aif-ts/src/models/socialFieldProto.ts) as the concrete reference pattern):

- **Composes** domain `EnergyTerm`s (importing `bayesianInfoGain`, `kalmanGain`, `welschPotential`, `bernoulliKL`, `SpatialGridField`, `CouplingChannel` from `aif-ts`) into a `CompositeFreeEnergy`—or compiles an `ADEMProblem` / `MDPProblem` via `ContinuousSystem` / `StateLayout`.
- **Delegates** time evolution strictly to `VariationalStepper`, `solveAdem`, or `solveMdpVbX` (**zero custom Euler, RK, Kalman, or finite-difference loops**).
- **Declares** its `ParameterSchema` (min, max, step, linear vs. log scale, group/role tag, human-readable endpoint hints), named `PresetSpec`s (including warmup steps and optional smooth parameter glides), and `BehavioralProbe[]` for automated LOO ablation & ratchet CI.
- **Emits** a normalized visual snapshot via a pure adapter (`toWorldFrame(state, energy, params)` or `toBatchTraceFrame(result, params)`), keeping domain coordinates cleanly separated from Canvas pixel geometry and React component state.

### Layer 3: Pure View & Interactive Lab (`spirit-realm/src/components/`, `web/client/src/components/`)

React components become pure renderers over Layer-1 contracts and normalized frames:

1. **Schema-Driven Parameter Sidebar (`SchemaSidebar`):** Generates sliders (including declarative `scale: "log"` precision dials so components never hardcode `Math.exp` mappings), segmented regime selectors, boolean switches (including `commCut`), preset chips, and smooth glide playback purely from `ModelSpec.parameters` and `ModelSpec.presets`. Replaces `LabSidebar`, `Level1bSidebar`, `Level2Sidebar` (and `ParameterPanel`, `CultPanel`, `AgencyPanel` in `web/client`).
2. **Live Provenance & Per-Term Force/Energy Inspector (`ProvenanceInspector`):** Consumes `session.getProvenance()` and `session.getTermBreakdown(selectedAgentId)`. Renders:
   - The live model's `MilestoneScore` header (`T0 / T1 / T2 / T3` counts, `graftDebtScore`, `vfePurityRatio`, `exactGradShare`, verified `maxGradErr`).
   - One card per `TermInspectionEntry` showing its provenance tier badge, exact equation string, DoF, live scalar free energy $F_k$, live per-term force magnitude $\|\nabla F_k\|$, and an **interactive toggle switch** calling `session.setTermEnabled(term.id, enabled)`.
   - A dedicated **`commCut` Counterfactual Toggle** calling `session.setCommCut(cut)` whenever the active model exposes a `CouplingChannel`.
   - An on-demand **"Verify Gradients (FD)"** button running `verifyGradients()` in-browser on the current live state and displaying the worst coordinate error (`< 1e-6`).
3. **Unified Layered `WorldCanvas`:** One 60fps imperative Canvas 2D component driven by `WorldFrame` (reusing pre-allocated buffers for zero GC pauses, with React UI commits throttled at ~12 Hz via one shared `useSimulationSession` hook). Optional visual layers activate purely based on what `WorldFrame` populates:
   - `gridField` -> Level `1c` mutable terrain stubbornness $\lambda_g$ + sculpted vector field $z_g$ + actualization depth heatmap;
   - `edges` -> directed Markov-blanket trust matrix $W_{ij}$ (automatically vanishes visually when `commCut === true`);
   - `hulls` -> Level `2` emergent collective membranes (core $\mu^{(2)}$ vs. boundary $o^{(2)}/a^{(2)}$);
   - `agents` -> position, velocity, belief color (via Layer-3 `src/view/colorMap.ts`), speech/mask ring (`|s_i - b_i|`), certainty ring ($\sigma_i^2$), empowerment glow ($E_i$), optional horizon rays;
   - `forceVectors` -> live per-term $-\nabla_x F_k$ and $-\nabla_b F_k$ arrows colored by `EnergyTerm.id` / `ProvenanceTier` straight from `evalTermBreakdown()`;
   - `overlays` -> draggable beacons, counter-reality patches, external influences, or EFE rollout arcs;
   - `beliefMini` -> one shared 2D belief-space PiP (`(bx, by)` / `(sx, sy)`) replacing the duplicated PiPs in `RightLensDock.tsx` and `Level1bInspector.tsx`.

---

## 3. Dual-Learning-Space Payoff

Today, `spirit-realm/` teaches *social intuition* on the canvas while hiding the actual provenance and causal ablation proofs offline in [`formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) and [`formula-evolution.md`](formula-evolution.md). Exposing `CompositeFreeEnergy.describeProvenance()`, `evalTermBreakdown()`, interactive term toggles, and `commCut` directly in Layer 3 turns the exact same interactive workspace into a **Dual Learning Space**:

- **Learning Space A — Active Inference Mechanics (Theory & Mathematics):** Learners inspect the *exact* terms inside $F_i$, see which terms are textbook first-principles VFE (`T0_PURE_AIF`) vs. physical environment (`T1_WORLD_PHYSICS`) vs. explicit regime priors (`T2_REGIME_PRIOR`) vs. temporary graft debt (`T3_GRAFT_DEBT`), watch live per-term energies $F_k$ and force arrows $-\nabla F_k$ shift as an agent moves or masks its speech, click any term off to perform a live Leave-One-Out causal ablation, and verify $\max|\nabla F_{\text{analytic}} - \nabla F_{\text{FD}}| < 10^{-6}$ on the exact frame they are viewing.
- **Learning Space B — Multi-Level Social, Epistemic & Agency Dynamics:** On the same canvas, learners observe living flocks, 2D plurality, binary tribes, Bayesian Kalman hierarchies, spontaneous PIMO masking, excommunication, mutable-world crafting (solo soft-pocket migration vs. 6-team stubborn-basin sculpting vs. 20-crowd empowerment masking), and Ship-of-Theseus Level-2 collectives—knowing visually that zero scripted social rules are operating behind the curtain.

| Interactive Action in UI | Layer-1 / Layer-2 Hook | Learning Space A: Active Inference Theory | Learning Space B: Social & Agency Dynamics |
|---|---|---|---|
| Click an agent -> open `ProvenanceInspector` | `energy.evalTermBreakdown(state, ctx, { createGrad })` | See $F_i = \sum_k F_k$ and exact force decomposition $-\nabla_x F_k, -\nabla_b F_k$ per `T0`/`T1`/`T2` term in real time. | See *why* a rim agent masks (`social_conformity` vs. `authenticity_cost`) or flees (`world_likelihood` vs. `social_belief_bms`). |
| Toggle off `social_belief_bms` (`KL(W \|\| IG_2D)`) | `session.setTermEnabled("social_belief_bms", false)` | Live LOO ablation: watch natural-gradient trust inference vanish while `T1` body physics remains intact. | Hierarchy, pyramid insulation, and excommunication collapse immediately—proving they are *not* hardcoded roles. |
| Toggle off `conviction_ring` (`T2_REGIME_PRIOR`) | `session.setTermEnabled("conviction_ring", false)` | Distinguishes `T2` regime priors from `T0` inference likelihoods cleanly. | Watch belief conviction $\|b_i\|$ relax toward the ambient baseline instead of holding self-sustaining stances. |
| Flip **`commCut`** switch (Atlas Tile 01) | `session.setCommCut(true)` -> `CouplingChannel.setCommCut(true)` | Falsifiable counterfactual separating Markov-blanket inter-agent channels ($W_{ij} \equiv 0$) from physical world sensing ($z_g$). | Consensus, cults, and team synergy dissolve instantly while solo empirical world tracking and soft-pocket crafting persist. |
| Compare `T3` Graft Debt badge (`level_1a` vs. `level_1c`) | `scoreMilestone(milestoneFromComposite(energy, ...))` | Teaches scientific causal reduction: exact gradients (`< 1e-6`), `graftDebtScore = 0`, higher `vfePurityRatio`. | Shows that 13+ emergent social & world-crafting phenomena require *fewer* assumptions than early scripted models. |
| Click **"Verify Gradients"** on paused frame | `verifyGradients({ energy, state, ctx, checkPerTerm: true })` | Proves every spatial, velocity, belief, speech, gate, and trust arrow on screen is the exact derivative of one scalar $F_i$. | Builds scientific trust that observed agency/hierarchy effects are genuine variational dynamics, not visualization artifacts. |

---

## 4. Exact Interface Contracts Between Layers

All contracts below align strictly with the real types in [`packages/aif-ts/src/`](../../packages/aif-ts/src/) (`#6` and on-disk `core/`, `dsl/`, `solvers/`, `workbench/`).

### 4.1 Layer-1 Primitives Consumed Directly (Already in `packages/aif-ts/`)

| Module | Exported Symbols Used Across the Boundary |
|---|---|
| `aif-ts/core` | `StateLayout`, `FieldSpec`, `SimulationResult`, `MultiTrialResult`, `FreeEnergyTrace`, `ActiveInferenceAdapter`, `SolveOptions`, `createRng`, `solve` |
| `aif-ts/dsl` | `CompositeFreeEnergy`, `EnergyTerm`, `EnergyBreakdown`, `TermInspectionEntry`, `TermBreakdownReport`, `EvalTermBreakdownOptions`, `ProvenanceTier`, `ProvenanceTermDescriptor`, `defineEnergyTerm`, `createAutodiffEnergyTerm`, `SpatialGridField`, `CouplingChannel` (`commCut`, `setCommCut`), `Population`, `byRole`, `logPrec`, `Signal`, `ContinuousSystem` |
| `aif-ts/solvers` | `solveAdem`, `ADEMProblem`, `ADEMResult`, `solveMdpVbX`, `MDPProblem`, `MDPResult`, `VariationalStepper`, `VariationalStepperConfig`, `StepDiagnostics`, `VariationalTrajectory`, `naturalLogitStep`, `secondOrderStep` |
| `aif-ts/workbench` | `verifyGradients`, `CoordinateAccessor`, `GradientVerificationReport`, `FormulaLedger`, `MilestoneRecord`, `MilestoneScore`, `scoreMilestone`, `milestoneFromComposite`, `checkStrokeRatchet`, `checkLedgerRatchet`, `runAblationMatrix`, `BehavioralProbe`, `sweep1D`, `hysteresisSweep`, `HysteresisResult` |

Notice that [`CompositeFreeEnergy.evalTermBreakdown()`](../../packages/aif-ts/src/dsl/energy.ts#L376-L453) **already returns** `TermBreakdownReport<G>` with `totalEnergy`, `byTier`, `activeCount`, `disabledCount`, `hasGraftDebt`, and `terms: readonly TermInspectionEntry<G>[]` (each carrying `id`, `label`, `equation`, `provenance`, `dof`, `exactGrad`, `enabled`, `energy`, and optional isolated `grad?: G`). Layer 3 needs zero custom math to render a live provenance and force inspector.

### 4.2 Layer-1 Headless UI-Runtime & Introspection Contracts

Placed in `packages/aif-ts/src/core/runtime.ts` (zero DOM/React dependencies; re-exported from `aif-ts/core`):

```ts
import type {
  EnergyBreakdown,
  ProvenanceTermDescriptor,
  ProvenanceTier,
  TermBreakdownReport,
} from "../dsl/energy.js";
import type { MilestoneScore } from "../workbench/ledger.js";
import type { GradientVerificationReport } from "../workbench/verifyGradients.js";
import type { BehavioralProbe } from "../workbench/ablation.js";
import type { FreeEnergyTrace, SimulationResult } from "./types.js";

export type ModelExecutionMode = "realtime-vfe" | "continuous-adem" | "discrete-mdp";

/** Declarative parameter descriptor rendered by Layer-3 SchemaSidebar (no UI math). */
export type ParameterField<TParams> =
  | {
      readonly key: keyof TParams & string;
      readonly kind: "number";
      readonly label: string;
      readonly group: string;
      readonly min: number;
      readonly max: number;
      readonly step: number;
      /** "log" lets SchemaSidebar render log-spaced precision/variance dials declaratively */
      readonly scale?: "linear" | "log";
      readonly leftHint?: string;
      readonly rightHint?: string;
      readonly unit?: string;
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    }
  | {
      readonly key: keyof TParams & string;
      readonly kind: "boolean";
      readonly label: string;
      readonly group: string;
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    }
  | {
      readonly key: keyof TParams & string;
      readonly kind: "enum";
      readonly label: string;
      readonly group: string;
      readonly options: readonly { readonly value: string; readonly label: string }[];
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    };

export type ParameterSchema<TParams> = readonly ParameterField<TParams>[];

export interface PresetSpec<TParams> {
  readonly id: string;
  readonly label: string;
  readonly summary: string;
  readonly params: Partial<TParams>;
  readonly warmupSteps?: number;
  readonly glideDurationSec?: number;
}

/** Live provenance payload derived straight from CompositeFreeEnergy.describeProvenance(). */
export interface ProvenanceSummary {
  readonly modelId: string;
  readonly modelLabel: string;
  readonly terms: readonly ProvenanceTermDescriptor[];
  readonly score: MilestoneScore;
  readonly disabledTermIds: readonly string[];
  readonly hasCommCut: boolean;
  readonly commCutActive: boolean;
}

/** Normalized scalar/vector summary of one term for pure UI rendering (JSON-safe). */
export interface UiTermForceSummary {
  readonly id: string;
  readonly label: string;
  readonly equation: string;
  readonly provenance: ProvenanceTier;
  readonly dof: number;
  readonly exactGrad: boolean;
  readonly enabled: boolean;
  readonly energy: number;
  /** Optional 2D spatial/belief force arrows (-grad F_k) for WorldCanvas overlay */
  readonly spatialForce?: readonly [number, number];
  readonly beliefForce?: readonly [number, number];
  readonly gradNorm?: number;
}

export interface UiTermBreakdown {
  readonly targetId: number | null;
  readonly totalEnergy: number;
  readonly byTier: Record<ProvenanceTier, number>;
  readonly hasGraftDebt: boolean;
  readonly terms: readonly UiTermForceSummary[];
}

/** Semantic user interactions forwarded from Layer 3 without exposing engine methods. */
export type SessionInteraction =
  | { readonly kind: "drag_agent_pos"; readonly agentId: number | null; readonly x?: number; readonly y?: number }
  | { readonly kind: "drag_agent_belief"; readonly agentId: number | null; readonly bx?: number; readonly by?: number; readonly pin?: boolean }
  | { readonly kind: "move_overlay"; readonly overlayId: string; readonly x: number; readonly y: number }
  | { readonly kind: "agent_action"; readonly agentIds: readonly number[]; readonly action: string }
  | { readonly kind: "trigger_event"; readonly eventId: string; readonly targetId?: number };

/**
 * Uniform Layer-2 -> Layer-3 session contract.
 * Layer-3 React components hold ONLY a SimulationSession — never an engine class.
 */
export interface SimulationSession<TParams, TFrame> {
  readonly spec: ModelSpecMetadata<TParams>;
  getParams(): Readonly<TParams>;
  setParams(patch: Partial<TParams>): void;
  applyPreset(presetId: string): void;
  reset(seed?: number): void;

  /** Advance real-time VFE models by dt (seconds), or no-op for batch ADEM/MDP sessions. */
  step(dt: number): void;
  /** Execute a full trajectory solve for batch ADEM / MDP models. */
  solveBatch?(): SimulationResult;

  /** Live scientific introspection & interactive causal interventions */
  setTermEnabled(termId: string, enabled: boolean): void;
  setCommCut?(cut: boolean): void;
  getProvenance(): ProvenanceSummary;
  getEnergyBreakdown(targetId?: number | null): EnergyBreakdown;
  getRawTermBreakdown?<G = Float64Array>(targetId?: number | null): TermBreakdownReport<G>;
  getTermBreakdown(targetId?: number | null): UiTermBreakdown;
  verifyLiveGradients?(targetId?: number): GradientVerificationReport;

  /** Normalized visual output (reused buffers safe for 60fps imperative canvas draw) */
  getFrame(): TFrame;
  interact?(cmd: SessionInteraction): void;
}

export interface ModelSpecMetadata<TParams> {
  readonly id: string;
  readonly label: string;
  readonly levelBadge: string;
  readonly mode: ModelExecutionMode;
  readonly defaults: Readonly<TParams>;
  readonly parameters: ParameterSchema<TParams>;
  readonly presets: readonly PresetSpec<TParams>[];
  readonly supportedActions?: readonly { readonly id: string; readonly label: string }[];
}

/** Layer-2 declarative model registration entry (consumable by both UI and CI tests). */
export interface ModelSpec<TParams, TState, TFrame> extends ModelSpecMetadata<TParams> {
  createSession(initialParams?: Partial<TParams>, seed?: number): SimulationSession<TParams, TFrame>;
  /** Optional LOO behavioral probes wired directly into workbench `runAblationMatrix()`. */
  readonly probes?: readonly BehavioralProbe[];
  /** Internal state type anchor for CI gradient/ratchet harnesses. */
  readonly _stateType?: TState;
}
```

### 4.3 Layer-2 -> Layer-3 Normalized Visual Contracts (`WorldFrame` & `BatchTraceFrame`)

`WorldCanvas` in `spirit-realm/` renders **any** multi-agent level (`1a`, `1b`, `1c`, `2`) exclusively from one normalized `WorldFrame`:

```ts
export interface WorldGridLayer {
  readonly gridN: number;
  readonly halfExtent: number;
  /** Terrain stubbornness lambda_g (T1) */
  readonly lambda: Float64Array;
  /** Current sculpted world vector field (zx_g, zy_g) */
  readonly zx: Float64Array;
  readonly zy: Float64Array;
  /** Environmental baseline (envX_g, envY_g) for actualization displacement */
  readonly envX: Float64Array;
  readonly envY: Float64Array;
  /** Controllability alpha_g = C_g / (lambda_g + C_g) */
  readonly alpha: Float64Array;
}

export interface WorldAgentNode {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  /** Private belief vector b_i and public enacted speech s_i in R^2 */
  readonly bx: number;
  readonly by: number;
  readonly sx: number;
  readonly sy: number;
  readonly sigma2: number;
  readonly freeEnergy: number;
  readonly maskGap: number;
  readonly empowerment?: number;
  readonly gateOpenness?: number;
  readonly collectiveId?: number;
  readonly roleBadge?: string;
  readonly trail?: readonly { readonly x: number; readonly y: number }[];
}

export interface WorldEdge {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  readonly asymmetric?: boolean;
}

export interface WorldHull {
  readonly id: number;
  readonly label: string;
  readonly memberIds: readonly number[];
  readonly boundaryIds: readonly number[];
  readonly meanBx: number;
  readonly meanBy: number;
  readonly insulation: number;
  readonly turnoverRatio: number;
  readonly status: "forming" | "established" | "thriving" | "fading";
}

export interface WorldOverlayEntity {
  readonly id: string;
  readonly kind: "patch" | "beacon_reality" | "beacon_predator" | "influence" | "niche";
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly bx: number;
  readonly by: number;
  readonly draggable: boolean;
}

export interface WorldMetricSummary {
  readonly regimeLabel: string;
  readonly meanFreeEnergy: number;
  readonly beliefConsensus: number;
  readonly meanMaskGap: number;
  readonly meanTrust: number;
  readonly extra: Readonly<Record<string, number>>;
}

/** Unified 60fps visual frame passed from any Layer-2 Spirit Realm model to WorldCanvas. */
export interface WorldFrame {
  readonly t: number;
  readonly arenaRadius: number;
  readonly commCutActive: boolean;
  readonly agents: readonly WorldAgentNode[];
  readonly edges: readonly WorldEdge[];
  readonly gridField?: WorldGridLayer;
  readonly hulls?: readonly WorldHull[];
  readonly overlays?: readonly WorldOverlayEntity[];
  readonly metrics: WorldMetricSummary;
}

/** Unified batch output for web/client charts (Psychology, Cult, Agency) wrapping aif-ts results. */
export interface BatchTraceFrame<TExtra = Record<string, unknown>> {
  readonly result: SimulationResult;
  readonly freeEnergy: FreeEnergyTrace;
  readonly elapsedMs: number;
  readonly provenance: ProvenanceSummary;
  readonly series: Readonly<Record<string, Float64Array>>;
  readonly extra: TExtra;
}
```

### 4.4 Concrete Layer-2 Model Composition Sketch (`level1cModel.ts`)

This sketch shows how a ~250 LOC Layer-2 model replaces the 2,041-line monolithic [`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts) by delegating world PDEs, trust channels, stepping, provenance, and breakdowns to `packages/aif-ts/`:

```ts
import {
  CompositeFreeEnergy,
  CouplingChannel,
  SpatialGridField,
  VariationalStepper,
  defineEnergyTerm,
  type ModelSpec,
  type SimulationSession,
} from "aif-ts";
import type { WorldFrame } from "../view/worldFrame";

export interface Level1cParams {
  n: number;
  piWorld: number;
  piBms: number;
  sigmaSoc2: number;
  piConformity: number;
  etaW: number;
  terrainMode: "uniform" | "pockets_and_basins";
  commCut: boolean;
}

export const level1cModel: ModelSpec<Level1cParams, Level1cState, WorldFrame> = {
  id: "level_1c",
  label: "Level 1c · Mutable World & Exact Empowerment",
  levelBadge: "1c",
  mode: "realtime-vfe",
  defaults: {
    n: 24, piWorld: 1.2, piBms: 2.0, sigmaSoc2: 0.8,
    piConformity: 0.6, etaW: 1.5, terrainMode: "pockets_and_basins", commCut: false,
  },
  parameters: [
    { key: "sigmaSoc2", kind: "number", label: "Epistemic Skepticism (σ_soc²)", group: "Trust", min: 0.01, max: 2.5, step: 0.01, scale: "log", provenance: "T0_PURE_AIF" },
    { key: "piWorld", kind: "number", label: "World Precision (Π_w)", group: "World", min: 0, max: 4, step: 0.05, provenance: "T0_PURE_AIF" },
    { key: "etaW", kind: "number", label: "World Crafting Rate (η_w)", group: "World", min: 0, max: 4, step: 0.05, provenance: "T1_WORLD_PHYSICS" },
    { key: "terrainMode", kind: "enum", label: "Terrain Stubbornness", group: "World", options: [{ value: "uniform", label: "Uniform" }, { value: "pockets_and_basins", label: "Pockets & Basins" }], provenance: "T1_WORLD_PHYSICS" },
    { key: "commCut", kind: "boolean", label: "Cut Communication (commCut)", group: "Counterfactual", provenance: "T0_PURE_AIF" },
  ],
  presets: [/* solo_pocket, team_basin, living_flock, kalman_hierarchy, ... */],
  createSession(overrides, seed = 42): SimulationSession<Level1cParams, WorldFrame> {
    const params = { ...this.defaults, ...overrides };
    const field = new SpatialGridField({ gridN: 12, halfExtent: 1.0, lambdaFn: terrainLambda(params) });
    const channel = new CouplingChannel({ nAgents: params.n, sigmaSoc2: params.sigmaSoc2, commCut: params.commCut });
    const energy = new CompositeFreeEnergy(
      [
        defineEnergyTerm({ id: "world_likelihood", provenance: "T0_PURE_AIF", dof: 0, /* ... */ }),
        defineEnergyTerm({ id: "social_belief_bms", provenance: "T0_PURE_AIF", dof: 1, /* guards channel.commCut */ }),
        defineEnergyTerm({ id: "empowerment_agency", provenance: "T0_PURE_AIF", dof: 0, /* exact phi(lam, C) & SNR */ }),
        defineEnergyTerm({ id: "arena_and_body_bounds", provenance: "T1_WORLD_PHYSICS", dof: 3, /* ... */ }),
        defineEnergyTerm({ id: "conviction_ring", provenance: "T2_REGIME_PRIOR", dof: 1, /* ... */ }),
      ],
      [field.describeProvenance()],
      { id: "level_1c_pass1_vfe", label: "Level 1c Zero-Graft-Debt VFE" },
    );
    const stepper = new VariationalStepper({
      integrator: "euler",
      maxSubstepDt: 0.025,
      mobility: 1.0,
      seed,
    });
    // Returns SimulationSession delegating:
    //   step(dt)             -> stepper.step(...) + secondOrderStep / naturalLogitStep + field.step(dt, sources)
    //   getProvenance()      -> energy.describeProvenance() + scoreMilestone(...)
    //   getTermBreakdown(id) -> energy.evalTermBreakdown(state, { agentIndex: id }, { createGrad })
    //   verifyLiveGradients  -> verifyGradients({ energy, state, ctx, accessors, checkPerTerm: true })
    //   setTermEnabled(id,b) -> b ? energy.enable(id) : energy.disable(id)
    //   setCommCut(cut)      -> channel.setCommCut(cut)
    //   getFrame()           -> toWorldFrame(state, field, channel, params)
    return createRealtimeVfeSession({ spec: this, params, state, field, channel, energy, stepper, toFrame: toWorldFrame });
  },
};
```

---

## 5. Staged Migration Plan (Zero Big-Bang Rewrite)

Each stage lands independently behind passing Vitest, TypeScript, and ESLint gates while keeping the existing UI working at every commit.

### Stage A — Wire `packages/aif-ts` Workspace & Ship Level `1c` Greenfield

**Goal:** Prove the three-layer architecture end-to-end on the **new `"1c"` tab** without breaking existing `"1a"`, `"1b"`, or `"2"` tabs.

1. **Workspace & Bundler Wiring (Zero Network Dependencies):**
   - Point [`spirit-realm/vite.config.ts`](../../spirit-realm/vite.config.ts), [`spirit-realm/tsconfig.app.json`](../../spirit-realm/tsconfig.app.json), and [`web/client/vite.config.ts`](../../web/client/vite.config.ts) at `packages/aif-ts/src/index.ts` via Vite `resolve.alias` (`"aif-ts": path.resolve(__dirname, "../packages/aif-ts/src/index.ts")`) and TypeScript `paths` (or root npm workspaces `"packages/*"` once lockfiles are refreshed). Because `packages/aif-ts/package.json` has `"dependencies": {}`, Vite bundles it cleanly with zero external installs.
2. **Land Thin Headless Session Contracts:**
   - Add `ModelSpec`, `ParameterSchema`, `SimulationSession`, `ProvenanceSummary`, and `UiTermBreakdown` to `packages/aif-ts/src/core/runtime.ts` (re-exported via `aif-ts/core` and `aif-ts`), sitting directly on top of `CompositeFreeEnergy.evalTermBreakdown()` and `describeProvenance()`.
3. **Build `spirit-realm/src/models/level1cModel.ts` Greenfield:**
   - Compose Level `1c` Pass 1 strictly from `aif-ts` primitives (`SpatialGridField`, `CouplingChannel` with `commCut`, `CompositeFreeEnergy`, `VariationalStepper`, `aif-ts/math/kalman`).
   - Extract `beliefVecColor` / `beliefVecRGB` into `spirit-realm/src/view/colorMap.ts` (Layer 3).
4. **Build Reusable Layer-3 Lab Components for Tab `"1c"`:**
   - `SchemaSidebar.tsx`, `ProvenanceInspector.tsx` (tier badges, live `evalTermBreakdown`, one-click term ablation toggles, `commCut` switch, live `verifyGradients()` button), `WorldCanvas.tsx` (supporting `gridField` + `agents` + `edges` + `forceVectors` + `beliefMini`), and `useSimulationSession.ts` (unified 60fps imperative RAF + 12 Hz React commit loop).
   - Add `"1c"` to `SimLevel` in [`spirit-realm/src/App.tsx`](../../spirit-realm/src/App.tsx) routed cleanly to the new Layer-3 components.
5. **Stage A Exit Criteria:**
   - All 9 Pass-1 probes from [`spirit-realm/src/engine/mutableWorld.test.ts`](../../spirit-realm/src/engine/mutableWorld.test.ts) pass against `level1cModel.ts`.
   - `verifyGradients(..., { tol: 1e-6, checkPerTerm: true }).ok === true` across all 10 coordinate groups.
   - `checkStrokeRatchet(level_1b, milestoneFromComposite(level1c.energy, ...)).ok === true` with `graftDebtScore === 0.0`.
   - Existing `"1a"`, `"1b"`, `"2"` tabs and tests remain 100% green.

### Stage B — Collapse Level `1b`, Level `1a`, and Level `2` & Delete Duplication

**Goal:** Migrate the three legacy `spirit-realm/` levels onto `ModelSpec` + `aif-ts`, retire bespoke engines and duplicated React panels, and make live provenance the single source of truth.

1. **Port Legacy Engines to Thin Layer-2 `ModelSpec`s:**
   - `reducedEngine.ts` (1,608 LOC) -> `spirit-realm/src/models/level1bModel.ts` (~200 LOC), reusing `CouplingChannel`, `CompositeFreeEnergy`, `VariationalStepper`, and `aif-ts/math/kalman`.
   - `level2Engine.ts` (1,440 LOC) -> `spirit-realm/src/models/level2Model.ts` (~280 LOC), rebuilt on the zero-debt VFE spine plus collective hull tracking emitting `WorldFrame.hulls`.
   - `fieldEngine.ts` (3,537 LOC) -> `spirit-realm/src/models/level1aModel.ts` (~300 LOC) with [`efePlanner.ts`](../../spirit-realm/src/engine/efePlanner.ts) plugged in as an optional Layer-2 policy step and `WorldFrame.overlays` handling beacons/predators/influences.
2. **Collapse `App.tsx` & Delete Duplicated Views:**
   - Replace the 3-way engine/ref/JSX branches in [`spirit-realm/src/App.tsx`](../../spirit-realm/src/App.tsx) (1,189 LOC -> ~220 LOC) with a `MODEL_REGISTRY` lookup and a single `<WorldCanvas>`, `<SchemaSidebar>`, and `<ProvenanceInspector>` (retaining the `LearnPanel` / `ActiveInferenceLoop` guided narrative overlay as an optional Layer-3 mode driven by `session.applyPreset()` and `session.getTermBreakdown()`).
   - Delete `Level1bCanvas.tsx`, `Level1bSidebar.tsx`, `Level1bInspector.tsx`, `Level2Canvas.tsx`, `Level2Sidebar.tsx`, `Level2Inspector.tsx`, `LabSidebar.tsx`, and legacy duplicated engine files (`minimalSoup.ts`, `reducedEngine.ts`, `level2Engine.ts`, `fieldEngine.ts`, `mutableWorldEngine.ts`) once parity tests pass.
3. **Unify Formula Ledger:**
   - Replace hand-coded term arrays in [`spirit-realm/src/engine/formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) (1,444 LOC) with `FormulaLedger` + `milestoneFromComposite()` from `aif-ts/workbench`, adopting canonical `T0_PURE_AIF` / `T1_WORLD_PHYSICS` / `T2_REGIME_PRIOR` / `T3_GRAFT_DEBT` tiers and `EXPLORE` / `REDUCE` phases.
4. **Stage B Exit Criteria:**
   - Zero `../engine/*` imports anywhere in `spirit-realm/src/components/`.
   - Full `vitest run`, `tsc -p tsconfig.app.json --noEmit`, and `eslint .` pass cleanly.

### Stage C — Migrate `web/client/` to Pure Client-Side `aif-ts` (Python as Verification Oracle)

**Goal:** Eliminate the mandatory Node Express + Python subprocess runtime for `web/client/` while preserving `python/src/aif/` as the authoritative SPM12/JAX verification oracle.

1. **Port the Three Explorer Models to `aif-ts`:**
   - **Psychology (v2):** Consume `packages/aif-ts/src/models/psychology.ts` (`solveAdem`), already fixture-verified against `packages/aif-ts/fixtures/psychology_regimes.json`.
   - **Cults, Swarms & Membranes:** Port `python/src/aif/models/cult.py` to `web/client/src/models/cultModel.ts` using `ContinuousSystem`, `Population`, `byRole`, `logPrec`, `Signal`, `solveAdem`, and `hysteresisSweep()` (replacing `/api/cult/simulate` and `/api/cult/sweep`).
   - **Overlapping Agency Playground:** Port `python/src/aif/models/agency.py` to `web/client/src/models/agencyModel.ts` using `ContinuousSystem`, `solveAdem`, and a 2D parameter grid sweep (replacing `/api/agency/simulate` and `/api/agency/phase-map`).
2. **Execute in a Browser Web Worker (Non-Blocking & Static-Deployable):**
   - Replace [`api.ts`](../../web/client/src/api.ts), [`cultApi.ts`](../../web/client/src/cultApi.ts), and [`agencyApi.ts`](../../web/client/src/agencyApi.ts) with a single `web/client/src/worker/aifWorker.ts` + typed promise client (`solveModel`, `runHysteresisSweep`, `runPhaseMap`) with in-memory LRU caching and cancellation by request ID.
   - `cult_sweep` and `agency_phase_map` stream progressive cell updates from the worker with zero main-thread jank and zero server round-trips.
   - Remove `web/server/` (`index.ts`, `python.ts`, `cache.ts`, `.cache/`) from the required runtime path (optionally keeping a dev-only `--oracle` mode for side-by-side TS-vs-Python numerical diffing).
3. **Unify Controls & Provenance in `web/client/`:**
   - Replace duplicated `ParameterPanel`, `CultPanel`, `AgencyPanel` and duplicated server presets with `SchemaSidebar` + `ProvenanceInspector` consuming `ModelSpec` and `ContinuousSystem.describe()` / `ProvenanceSummary`.
4. **Keep `python/src/aif/` as the CI SPM12/JAX Verification Oracle:**
   - Extend `python/scripts/export_json_fixtures.py` to emit `cult_regimes.json` and `agency_regimes.json` alongside `psychology_regimes.json`, `synthetic_adem.json`, `tmaze_mdp.json`, `math_continuous.json`, and `math_discrete.json`.
   - CI runs Vitest numerical parity checks comparing `aif-ts` outputs against the Python/SPM12 golden fixtures on every PR.

### Projected Codebase Trim (Before vs. After Stages A–C)

| Subsystem | Current LOC | Post-Migration Target | What Gets Deleted / Consolidated |
|---|---:|---:|---|
| `spirit-realm` engines + offline ledger | ~11,348 | ~1,100 (4 thin `models/*.ts` + `efePlanner`) | Duplicate integrators, kernels, KL/IG math, manual ledger tables |
| `spirit-realm` `App.tsx` + Canvas/Sidebar/Inspector triads | ~8,908 | ~2,400 (1 shell + `WorldCanvas` + `SchemaSidebar` + `ProvenanceInspector` + `colorMap`) | 3-way level switches, 2 duplicate canvases, 2 duplicate sidebars/inspectors |
| `web/server/` + `web/client/` API/panel boilerplate | ~2,190 | ~650 (3 thin `models/*.ts` + 1 Web Worker + schema controls) | Express server, Python stdin/stdout queue, disk `.cache/`, duplicate server presets |
| Reusable `packages/aif-ts/` toolkit | Shared once | Shared across both UIs, Node scripts & CI | Zero-dependency, SPM12/Python-verified single mathematical core |

---

## 6. Non-Goals & Guardrails

### Explicit Non-Goals

1. **No React or UI widgets inside `packages/aif-ts/`:** `packages/aif-ts/` remains a pure headless scientific TypeScript library. It defines *data contracts* (`ParameterSchema`, `ProvenanceSummary`, `TermBreakdownReport`), never JSX, CSS, Canvas, or Recharts components.
2. **Do not retire `python/src/aif/` as a research/oracle environment:** Python + JAX + SPM12 `.mat` fixtures remain essential for high-dimensional automatic differentiation, MATLAB cross-validation, and golden fixture generation.
3. **No big-bang rewrite of pedagogical narrative views in Stage A:** Guided storytelling components (`LearnPanel`, `ActiveInferenceLoop`, `SlotExplainer`) stay functional untouched during Stage A and adapt cleanly onto `SimulationSession` during Stage B.
4. **No heavy runtime dependencies in `packages/aif-ts/`:** No `three`, `tfjs`, `mathjs`, or Node-only polyfills; every matrix/tensor/AD operation stays lean, browser-native `Float64Array` code.

### Mechanically Enforceable Guardrails

Every boundary rule is enforced in automated tooling—never left to code-review memory:

| Guardrail | Enforcement Mechanism | Exact Check |
|---|---|---|
| **No math in React components** | ESLint `no-restricted-imports` + code review | `src/components/**` cannot import `../engine/*`, `aif-ts/solvers`, or `aif-ts/math` (only `aif-ts/core` types and `../view/*`). Zero `Math.exp` / `Math.tanh` physics equations or Euler loops inside `.tsx` files. |
| **No React / DOM / Node imports in `packages/aif-ts/`** | `packages/aif-ts/tsconfig.json` (`lib: ["ES2022"]`, no `"DOM"`) + ESLint + `package.json` check | `"dependencies": {}` strictly empty; zero imports of `react`, `react-dom`, `window`, `document`, `fs`, or `child_process` under `packages/aif-ts/src/`. |
| **Every UI VFE model passes `verifyGradients()` & `checkStrokeRatchet()`** | Mandatory Vitest contract suite (`modelContracts.test.ts`) | Iterates over `ALL_UI_MODELS`: asserts `verifyGradients({ energy, ..., tol: 1e-6, checkPerTerm: true }).ok === true` and `checkStrokeRatchet(prev, milestoneFromComposite(energy, ...)).ok === true` (zero unbudgeted `T3_GRAFT_DEBT`). |
| **`commCut` counterfactual isolation** | Mandatory Vitest contract test per networked model | Asserts that when `session.setCommCut(true)`, all pairwise social energy terms return `0`, trust weights `W_ij === 0`, and `world_likelihood` gradients remain intact (Atlas Tile 01). |
| **Single source of truth for Provenance & Presets** | Type-level & CI test check | UI provenance renders solely from `session.getProvenance()` (`CompositeFreeEnergy.describeProvenance()`). Presets exist exclusively in Layer-2 `ModelSpec.presets` (zero duplicated server preset tables). |
| **SPM12 / Python numerical parity for batch explorer models** | Vitest fixture tests against `packages/aif-ts/fixtures/*.json` | Psychology, Cult, Agency, T-Maze, and synthetic ADEM solvers match Python/SPM12 golden arrays within documented tolerances on every CI run. |
| **60fps zero-churn rendering hygiene** | Shared `useSimulationSession` hook + frame-buffer reuse | `session.step(dt)` + `session.getFrame()` drive the Canvas imperatively at 60fps using pre-allocated `Float64Array` buffers, while React inspector state commits at ~12 Hz (`>= 80 ms`) and halts when paused or `document.hidden`. |

#### Example ESLint Boundary Rule (Layer 3 -> Layer 2/1 Guard)

```js
// spirit-realm/eslint.config.js (and web/client/eslint.config.js)
{
  files: ["src/components/**/*.{ts,tsx}"],
  rules: {
    "no-restricted-imports": ["error", {
      patterns: [
        { group: ["../engine/*", "**/engine/*"], message: "Layer 3 views must never import raw engines; consume SimulationSession and WorldFrame." },
        { group: ["aif-ts/solvers", "aif-ts/math", "aif-ts/dsl"], message: "Layer 3 views must not invoke solvers or physics math directly." }
      ]
    }]
  }
}
```

#### Example CI Model Contract Gate (`spirit-realm/src/models/modelContracts.test.ts`)

```ts
import { describe, expect, it } from "vitest";
import { checkStrokeRatchet, type MilestoneRecord } from "aif-ts/workbench";
import { ALL_REALTIME_MODELS, BASELINE_MILESTONE } from "./registry";

describe("UI Model Registry — Toolkit Boundary & Ratchet Contracts", () => {
  for (const model of ALL_REALTIME_MODELS) {
    it(`${model.id}: exact gradients (< 1e-6), ratchet ok, zero T3 debt, commCut isolated`, () => {
      const session = model.createSession(undefined, 42);
      session.step(0.04);

      const gradReport = session.verifyLiveGradients?.(0);
      expect(gradReport?.ok).toBe(true);
      expect(gradReport?.maxAbsErr ?? Infinity).toBeLessThan(1e-6);

      const prov = session.getProvenance();
      expect(prov.terms.length).toBeGreaterThan(0);
      expect(prov.score.graftDebtScore).toBe(0);

      const currentMilestone: MilestoneRecord = {
        id: model.id,
        label: model.label,
        phase: "REDUCE",
        maxGradErr: gradReport?.maxAbsErr ?? null,
        verifiedPhenomena: model.probes?.map((p) => p.id) ?? [],
        terms: prov.terms,
      };
      expect(checkStrokeRatchet(BASELINE_MILESTONE, currentMilestone).ok).toBe(true);

      if (prov.hasCommCut) {
        session.setCommCut?.(true);
        const breakdown = session.getTermBreakdown(0);
        const social = breakdown.terms.find((t) => t.id === "social_belief_bms");
        expect(social?.energy ?? 0).toBe(0);
      }
    });
  }
});
```
