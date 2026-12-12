# CLAUDE.md

Guidance for coding agents entering this repository.

## Current Project Focus

This repository is an **Active Inference modeling & causal-reduction research lab**. The primary active work is **Spirit Realm** (`spirit-realm/`) — an interactive 60fps continuous multi-agent Active Inference studio — together with its analytical derivations, headless empirical logs, and literature synthesis in `docs/research/`.

Earlier tracks still live in the repo as secondary/historical references:
- `psychology/` — Octave energy/self-efficacy Active Inference model (`run_psychology.m`, `psychology.md`)
- `python/` & `web/` — Python port (`aif`) of SPM12 continuous/discrete solvers + Explorer web app
- `spm12/` & `run_morphogenesis.m` — Original Friston et al. (2015) morphogenesis reproduction in GNU Octave

---

## Read These First (Active Research Direction)

Before proposing model changes or new UI controls, orient yourself with:
1. [`docs/research/minimal-soup-and-level2-emergence.md`](docs/research/minimal-soup-and-level2-emergence.md) — Scaffolding audit of Level 1, exact single-functional derivations (`Step A` & `Level 1b`), multi-pass discovery logs, and archived filmstrips.
2. [`docs/research/agency-and-mutable-world-action-space.md`](docs/research/agency-and-mutable-world-action-space.md) — **Next active research direction**: *"Taking care of what you care about"* — expanding the action space from read-only locomotion/speech to mutable world projects ($\mathbf{z}_m$) + convertible minds so craft collectives, evangelical outreach cults, and defensive bunkers emerge from one uniform equation with zero hardcoded modes.
3. [`docs/research/literature-review.md`](docs/research/literature-review.md) — Published literature positioning and reviewer guardrails (notably Bruineberg et al. 2022, Aguilera et al. 2022, and Biehl et al. 2021 on why geometric occlusion alone does not prove a Friston NESS Markov blanket).
4. [`.claude/session-logs/notes.md`](.claude/session-logs/notes.md) — Ongoing Spirit Realm UI simplification decisions and open polish threads.

---

## Guiding Research Principles (Do Not Violate)

1. **Incremental, iterative causal reduction — with multi-level readouts:**
   Whenever a slider or rule directly imposes a high-level behavior (e.g., explicit shunning thresholds, `hierFreeze`, ad-hoc certainty multiplier $\alpha$, `Outcast backlash`, or artificial Level-2 `turnoverRate`/`mutationRate`), ask *"Why does the agent do that?"* and push the cause down to a more primitive Active Inference mechanism. Keep high-level phenomena (*Living Flock*, *2D Plurality*, *Binary Tribes*, *Kalman Hierarchy*, *High-Control Cult*, *Masking / PIMO*, *Excommunication*, *Higher-Level Agent*) as **detected readouts and interpretations**, not hard-coded behavioral overrides.
2. **Exact-gradient discipline:**
   Every force in the reduced engines (`minimalSoup.ts`, `reducedEngine.ts`, and future reductions) MUST remain an exact analytical partial derivative of a single scalar Variational Free Energy $F_i$, verified numerically against central finite differences (`< 1e-6`) in Vitest.
3. **Zero hardcoded organizational modes:**
   Never write `if (isCult)` or `if (isCraft)` branches. Organizational forms must emerge from one uniform agent rule interacting with genuine physical asymmetries in the environment.
4. **Math + headless empirical loop first:**
   Before wiring new physics into the UI, verify gradients and run headless multi-regime sweeps (rendering filmstrips when helpful) to catch collapse, scaling, or boundary artifacts early.

---

## Spirit Realm Architecture (`spirit-realm/`)

The app exposes three simulation levels in the top bar (**`Level 1 | 1b | Level 2`**):

- **Level `1` (`1a` — `src/engine/fieldEngine.ts`)**: Teaching and hands-on exploration sandbox (`Flat` / `Model` views via `LabSidebar.tsx` / `LearnPanel.tsx`, progressive-disclosure `SlotExplainer.tsx`, hover decomposition tooltips via `mapHover.ts` + `MapHoverTooltip.tsx`, draggable Predator / Counter-Reality / Influence toolbar in `EntityToolbar.tsx`, live draggable/pinnable Confidence slider in `SelectionDock.tsx`).
- **Level `1b` (`src/engine/reducedEngine.ts`)**: Individual-level causal reduction of Level `1` — ONE scalar $F_i(\mathbf{b}_i, \mathbf{s}_i, \mathbf{x}_i, \mathbf{v}_i, W_{i\cdot})$ with exact 2D Bayesian Information Gain $\operatorname{IG}_{2\text{D}}$ in $\operatorname{KL}(W \| \pi_{\text{prior}})$ (zero $\alpha$ knob), symmetric-limit Kalman responsiveness, local Empowerment $E_i$ & agency-deficit breakout, generalized-coordinates flocking (zero `hierFreeze`), bounded Welsch spatial shunning (zero `if (shun)`), spatial reality field $\mathbf{y}(\mathbf{x}, t)$, and soft personal breathing space. UI: `Level1bCanvas.tsx`, `Level1bSidebar.tsx`, `Level1bInspector.tsx`.
- **Level `2` (`src/engine/level2Engine.ts`)**: Initial higher-level collective emergence prototype (Core vs. Boundary Markov-blanket partition, Ship-of-Theseus turnover, norm inheritance, live collective roster & sparkline inspector in `Level2Canvas.tsx`, `Level2Sidebar.tsx`, `Level2Inspector.tsx`). *Known open reduction:* `Member turnover` and `Cultural drift` are still grafted ALife dials and are slated to be replaced by emergent viable-range agency from `docs/research/agency-and-mutable-world-action-space.md`.
- **Step A reference (`src/engine/minimalSoup.ts`)**: Bare overdamped single-functional $F_i$ ablation reference kept alongside `reducedEngine.ts` and covered by `src/engine/minimalAndLevel2.test.ts`.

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
npm run dev      # Vite dev server on http://localhost:5174
npm run build    # tsc -b && vite build
npm test         # vitest run (fieldEngine.test.ts + minimalAndLevel2.test.ts)
npx eslint <touched-files>
```
*(Note: `App.tsx`, `FieldCanvas.tsx`, and `RightLensDock.tsx` have a few pre-existing lint errors tracked in `.claude/session-logs/notes.md`; keep all new and modified files clean.)*

Before claiming a Spirit Realm change complete:
1. Run `tsc -b`, `vite build`, `eslint` on touched files, and the full `vitest run` suite.
2. For engine math changes, verify exact analytical gradients (`< 1e-6` vs. central finite differences).
3. For UI changes, visually verify the live app at `1440×820` with zero console errors or failed requests.

### Legacy Octave & Python Tracks
- **Morphogenesis (Octave):** `octave --gui run_morphogenesis.m` (`spm12/spm_platform.m` patched for Apple Silicon arm64)
- **Psychology (Octave):** `octave --gui run_psychology.m`
- **Python toolkit / Explorer:** `cd python && uv sync --extra dev`; web explorer runs from `web/server` and `web/client` on `http://localhost:5173`.
