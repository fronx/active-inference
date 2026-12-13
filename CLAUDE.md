# CLAUDE.md

Guidance for coding agents entering this repository.

## Current Project Focus

This repository is a **dual learning space and Active Inference causal-reduction lab**:
1. **Learning Active Inference itself** from minimal, transparent variational equations.
2. **Understanding multi-level agency, social cohesion, and identity** — from individual vitality and masking to craft collectives, cults, competition, specialization, and emergent higher-level agents.

The primary active work is **Spirit Realm** (`spirit-realm/`) — an interactive 60fps continuous multi-agent Active Inference studio — together with its analytical derivations, headless empirical logs, formula-space telemetry, and literature synthesis in `docs/research/`.

Earlier tracks still live in the repo as secondary/historical references:
- `psychology/` — Octave energy/self-efficacy Active Inference model (`run_psychology.m`, `psychology.md`)
- `python/` & `web/` — Python port (`aif`) of SPM12 continuous/discrete solvers + Explorer web app
- `spm12/` & `run_morphogenesis.m` — Original Friston et al. (2015) morphogenesis reproduction in GNU Octave

---

## Read These First (Active Research Direction)

Before proposing model changes or new UI controls, orient yourself with:
1. [`docs/research/minimal-soup-and-level2-emergence.md`](docs/research/minimal-soup-and-level2-emergence.md) — Scaffolding audit of Level 1, exact single-functional derivations (`Step A` & `Level 1b`), multi-pass discovery logs, and archived filmstrips.
2. [`docs/research/agency-and-mutable-world-action-space.md`](docs/research/agency-and-mutable-world-action-space.md) — **Active research direction**: *"Taking care of what you care about"* — expanding the action space from read-only locomotion/speech to a continuous mutable world field $\mathbf{z}(\mathbf{x}, t)$, active sensory gating $g_i$, and convertible minds so solo craftspeople, open craft collectives, evangelical movements, defensive bunkers, competition, and specialization emerge from one uniform equation with zero hardcoded modes.
3. [`docs/research/formula-evolution.md`](docs/research/formula-evolution.md) — **Living Formula-Space Telemetry**: Pareto trajectory (`Effective Complexity` vs. `Verified Emergent Phenomena`), Leave-One-Out ablation causality matrix, and provenance breakdown (`T0/T1/T2/T3`) across milestones.
4. [`docs/research/literature-review.md`](docs/research/literature-review.md) — Published literature positioning and reviewer guardrails (notably Bruineberg et al. 2022, Aguilera et al. 2022, and Biehl et al. 2021 on why geometric occlusion alone does not prove a Friston NESS Markov blanket).
5. [`.claude/session-logs/notes.md`](.claude/session-logs/notes.md) — Ongoing Spirit Realm UI simplification decisions and open polish threads.
6. [`docs/editing-level1c-model.md`](docs/editing-level1c-model.md) — **Developer guide & architecture map** for editing equations, constants, local/pairwise terms, uniform parameters, and presets across `LEVEL1C_TERMS`, `compileExpr.ts`, `simUniforms.ts`, CPU integrators, and WebGPU shaders (see also [`.claude/skills/edit-aif-model/SKILL.md`](.claude/skills/edit-aif-model/SKILL.md)).

---

## Guiding Research Principles (Do Not Violate)

1. **Incremental, iterative causal reduction — with multi-level readouts:**
   Whenever a slider or rule directly imposes a high-level behavior (e.g., explicit shunning thresholds, `hierFreeze`, ad-hoc certainty multiplier $\alpha$, `Outcast backlash`, or artificial Level-2 `turnoverRate`/`mutationRate`), ask *"Why does the agent do that?"* and push the cause down to a more primitive Active Inference mechanism. Keep high-level phenomena (*Living Flock*, *2D Plurality*, *Binary Tribes*, *Kalman Hierarchy*, *High-Control Cult*, *Masking / PIMO*, *Excommunication*, *Higher-Level Agent*) as **detected readouts and interpretations**, not hard-coded behavioral overrides.
2. **Exact-gradient discipline:**
   Every force in the reduced engines (`minimalSoup.ts`, `level1cModel.ts`, `mutableWorldEngine.ts`, and future reductions) MUST remain an exact analytical partial derivative of a single scalar Variational Free Energy $F_i$, verified numerically against central finite differences (`< 1e-6`) in Vitest.
3. **Zero hardcoded organizational modes:**
   Never write `if (isCult)` or `if (isCraft)` branches. Organizational forms must emerge from one uniform agent rule interacting with genuine physical asymmetries in the environment.
4. **Math + headless empirical loop first:**
   Before wiring new physics into the UI, verify gradients and run headless multi-regime sweeps (rendering filmstrips when helpful) to catch collapse, scaling, or boundary artifacts early.

---

## Engineering Principles: Minimalism & Reusability

- **Avoid code duplication:** Before adding a helper, slider, badge, diagram, math primitive, or panel layout, check whether an equivalent exists in `spirit-realm/src/ui/` or `packages/aif-ts/`. Extract shared pieces rather than copying them across levels or views.
- **Minimal implementations:** Write the smallest, clearest code that captures the phenomenon cleanly. Prefer a single parameterized component or shared mathematical operator over parallel branches and ad-hoc special cases.
- **Reusable patterns first:** Shared UI controls, canvases, explainers, color maps, and KaTeX formatters belong in `spirit-realm/src/ui/`; generic active-inference primitives belong in `packages/aif-ts/`.
- **Separate data from logic:** Store presets, initial spatial layouts, agent archetypes, scenarios, and declarative parameter schemas in pure JSON data files under `spirit-realm/src/data/`, loaded by small generic interpreters (e.g., `level1cLayoutLoader.ts`) rather than embedding data tables or hardcoded coordinate loops inside simulation logic.
- **Strict layer boundary:** Modules in `spirit-realm/src/models/`, `spirit-realm/src/gpu/`, `spirit-realm/src/ui/`, `spirit-realm/src/levels/`, and `spirit-realm/src/lab/` must NEVER import from `../engine/*` — only from `@active-inference/aif-ts`, React, or sibling shared UI modules.
- **Fail-fast diagnostic standard:** New framework guardrails, schemas, and compiler hooks must fail early (compile/import/init over silent runtime drift), name *where* + *what mismatched* (with suggestions) + *how to fix*, and include a negative test (see `.claude/skills/edit-aif-model/SKILL.md`).

---

## Spirit Realm Architecture (`spirit-realm/`)

The app exposes three views in the top bar (**`Spirit Realm | 1c · Lab | Level 2`**):

- **Shared UI & Palette (`src/ui/`):** Engine-agnostic, reusable Level-1 UI library (`RealmCanvas`, `LearnPanel`, `ComposableLoop`, `ExplainerPanel`, `MathDiagrams`, `RightLensDock`, `SelectionDock`, `EntityToolbar`, `ContextMenu`, `HoverTooltip`, `TimelineDock`, `Controls`, `colorMap`, `MathTypeset`, `mathRoles`, `ui.css`) used across `Spirit Realm` and `Level 2` (with shared `colorMap` alignment in `1c · Lab`).
- **Default Landing — `Spirit Realm` (`src/levels/SpiritRealmView.tsx` + `src/models/level1cDidacticAdapter.ts` + `src/models/level1cModel.ts` + `src/gpu/` on `packages/aif-ts/`):** Public interface built on zero-graft-debt Level `1c` physics (`Level1cModel`, `graftDebtScore === 0`), backed by single-source `Expr` specs (`LEVEL1C_TERMS`) compiled via `packages/aif-ts/src/math/compileExpr.ts` into Float64 CPU kernels (`integrators.ts`) and two WebGPU engines (`exactDenseShaders.ts` for exact-dense `<= 1k` and `level1cShaders.ts` for spatial-hash `10k–1M`), with unified constants and uniforms in `src/gpu/simUniforms.ts`.
- **Internal Research Workbench — `1c · Lab` (`src/lab/LabShell.tsx`):** Full low-level parameter sweeps, equation-formulation comparisons, live energy/gradient ratchets, and performance profiling built directly on `packages/aif-ts/`.
- **Level `2` (`src/engine/level2Engine.ts` + `Level2*.tsx` on `src/ui/`):** Higher-level collective emergence prototype (Core vs. Boundary Markov-blanket partition, Ship-of-Theseus turnover, norm inheritance, live collective roster & sparkline inspector). *Known open reduction:* `Member turnover` and `Cultural drift` are still grafted ALife dials and are slated to be replaced by emergent viable-range agency from `docs/research/agency-and-mutable-world-action-space.md`.
- **Historical Engine References (`src/engine/fieldEngine.ts`, `src/engine/minimalSoup.ts`):** Kept tested (`fieldEngine.test.ts`, `minimalAndLevel2.test.ts`) as baseline / Step-A ablation references while all public UI runs on `Level1cModel` + `src/ui/`.

---

## UI, Vocabulary & Performance Conventions (`spirit-realm/`)

- **Vocabulary:** Call entities **agents** or **individuals** (never *birds*), and call multi-cluster 2D diversity **2D Plurality** (never *Millipus*).
- **Plain language & progressive disclosure:** Keep Greek symbols and equations off primary controls and selection cards; reveal math progressively inside "How it works" explainers or dedicated research readouts.
- **Flush dark-studio geometry:** `48px` top bar (`--sr-bar-h`), `344px` left sidebar (`500px` in `Model` view), `288px` right dock (`--sr-dock-w`). Every scrollable sidebar/dock container MUST enforce `> * { flex-shrink: 0; }` to prevent flex squish.
- **60fps canvas discipline:**
  - Never use `ctx.shadowBlur` or CSS `backdrop-filter`.
  - Draw canvases imperatively from the unified `requestAnimationFrame` loop in `App.tsx`, and throttle React UI state commits (~12Hz).
  - Size full-screen canvases (`sr-l2-canvas`) from `window.innerWidth × window.innerHeight` with fixed `width: 100vw; height: 100vh` CSS so `devicePixelRatio` scaling never triggers a layout feedback loop.
- **Vite HMR gotcha:** Engine instances created inside `useState(() => new ...Engine())` survive React Fast Refresh when editing `src/engine/*.ts`. Always do a hard browser reload (`Cmd + R`) when verifying engine math changes live.

---

## Commands & Verification Gate

### Spirit Realm (Primary)
```bash
cd spirit-realm
./node_modules/.bin/tsc -p tsconfig.app.json --noEmit
./node_modules/.bin/vitest run   # full suite (engine + packages/aif-ts + models + lab + ui)
./node_modules/.bin/eslint src/ui src/models src/levels src/lab src/components src/App.tsx
./node_modules/.bin/vite build
```
*(Keep all new and modified files clean across TypeScript, Vitest, ESLint, and Vite production builds.)*

Before claiming a Spirit Realm change complete:
1. Run `tsc -b`, `vite build`, `eslint` on touched files, and the full `vitest run` suite.
2. For engine math changes, verify exact analytical gradients (`< 1e-6` vs. central finite differences).
3. For UI changes, visually verify the live app at `1440×820` with zero console errors or failed requests.

### Legacy Octave & Python Tracks
- **Morphogenesis (Octave):** `octave --gui run_morphogenesis.m` (`spm12/spm_platform.m` patched for Apple Silicon arm64)
- **Psychology (Octave):** `octave --gui run_psychology.m`
- **Python toolkit / Explorer:** `cd python && uv sync --extra dev`; web explorer runs from `web/server` and `web/client` on `http://localhost:5173`.

---

## Causal-Reduction Ratchet & Formula Ledger

**Why this ratchet exists:** Grafts and scaffolds have a legitimate first-stage use — showing that certain dynamics are expressible and observable at all. Left unreduced, however, an increasingly complex scaffold turns into a kind of movie: an animation that is *merely evidence of itself*, unable to serve as evidence for anything general or as a clear teaching tool. Causal reduction maps each demonstrated phenomenon back into a small, transparent mechanistic theory that does not need to be extended in order to reveal new possibilities within its scope — serving both scientific generality and the repository's dual learning space (Active Inference itself + multi-level agency, social cohesion, and identity).

To keep every engine milestone scientifically auditable without relying on memory:

- **Mandatory Term Provenance Accounting:** Classify every dynamical term in every engine milestone inside `spirit-realm/src/engine/formulaLedger.ts` using the four provenance tiers:
  - `T0_PURE_VFE` — Textbook Variational Free Energy, Bayesian inference, or exact natural-gradient terms.
  - `T1_WORLD_PHYSICS` — External world physics, geometry, sensor occlusion, and physical boundary constraints.
  - `T2_EXPLICIT_PRIOR` — Explicit, isolated, falsifiable generative-model priors.
  - `T3_GRAFT_DEBT` — Any heuristic weight, magic multiplier, non-variational override, or grafted ALife dial (with honest `dof` count and source `codeRef`).
- **Strict Alternating Two-Stroke Discipline:**
  1. **Bare `T0 + T1` Baseline First:** Before grafting any `T3` term for a new phenomenon, run the barest `T0 + T1` equation and record what quantitatively breaks.
  2. **Phenomenon Stroke (`EXPAND`):** Target at most one new phenomenon per stroke; tag any temporary heuristic or approximation explicitly as `T3_GRAFT_DEBT`.
  3. **Mandatory Reduction Stroke (`REDUCE`):** Before expanding to another phenomenon, eliminate or derive existing `T3_GRAFT_DEBT` (no consecutive `EXPAND` strokes carrying unresolved `T3` debt), run Leave-One-Out (LOO) ablations to purge silent dead weight, enforce `max |grad_analytic - grad_FD| < 1e-6`, and confirm zero regressions on all previously verified phenomena.
- **Continuous Ratchet & Visual Audit:** Keep `spirit-realm/src/engine/formulaRatchet.test.ts` green on every change, and regenerate `docs/research/formula-evolution.md` via the visualizer script after each milestone.

