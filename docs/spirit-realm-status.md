# Active Inference Ecosystem & Spirit Realm 2.0 — Architecture & Seam Audit

This document captures the unified architecture of the repository after consolidating **Spirit Realm** onto a single, zero-scaffold 2D-vector Active Inference engine.

---

## 1. Repository Map

| Layer | Location | Purpose | Verification |
|---|---|---|---|
| **Python Scientific Toolkit & DSL** | `python/src/aif/` | Full SPM12-parity continuous generalized-coordinates solver (`solve_adem`), discrete POMDP variational message passing (`solve_mdp_vb_x`), JAX autodiff backend, declarative `aif.dsl` (`ContinuousSystem`, `Population`, `gate` blankets, pluggable `InnerProductSpace` including LLM `EmbeddingSubspace.from_sentences`), `aif.workbench` guardrails & hysteresis sweeps, and models (`psychology`, `morphogenesis`, `tmaze`, `cult`, `agency`). | 53 pytest tests, `ruff check` clean |
| **Scientific Web Explorer** | `web/` (Vite `:5173` + Express `:3042` + persistent Python worker) | High-precision quantitative explorer running the real Python `solve_adem` / `solve_mdp_vb_x` engine across Psychology, Cults & Membranes, and 2D Hierarchy & Force-Alignment Phase Maps. | Vitest + TypeScript + Vite build |
| **Spirit Realm 2.0 (Interactive Field Studio & AIF Intro)** | `spirit-realm/` (standalone Vite `:5174`, zero backend required) | **Single unified 2D-vector Zero-Scaffold engine** (`24` 100%-exchangeable minds in $\mathbb{R}^2$), **12 ambient everyday World Passersby**, **user-placeable External Influence diamonds (`◆`)** with exact $-\nabla_{\mathbf{x}} F$ collective epistemic avoidance, **per-node Trust in Certainty ($\alpha_i$)** overrides, **2 clean workspaces** (`Learn AIF` 10-step hands-on intro → `Full Lab`), always-live **editable `Belief Space` PiP**, read-only `Emergent Tree` PiP, multi-step **$G(\pi)$ Planner**, epistemic Predator & endogenous **PIMO → POMO → Apostate**, smooth zero-reset glides, and live Catalyst Events. | 14 unified Vitest suites, `tsc -b`, `vite build`, `eslint` clean |

---

## 2. Spirit Realm 2.0: One Engine, Two Clean Workspaces

All legacy split-brain files (`activeInference.ts`, hardcoded 3-unit `unitId` / `treeSlotX/Y` choreography, conflicting color grammars) have been retired into git history (`d3f277f`). Every phenomenon now runs on **one single 13-file codebase** (`spirit-realm/src/`):

### Core Physics (`fieldEngine.ts` + `efePlanner.ts`)
- **24 100%-Exchangeable Minds in 2D Semantic Belief Space ($\mathbf{b}_i, \mathbf{s}_i \in \mathbb{R}^2$)**:
  - **360° Hue Wheel Color Grammar (Zero Privileged Hue)**: angle $\operatorname{atan2}(b_y, b_x)$ = belief direction; magnitude $\|\mathbf{b}_i\|$ = conviction (pearl-slate at origin). Inner core = private belief $\mathbf{b}_i$; outer rim = public expression $\mathbf{s}_i$; split $\frac{1}{2}\|\mathbf{s}_i - \mathbf{b}_i\|$ = spontaneous **PIMO mask** (violet aura & branch).
  - **Emergent 2D *Millipus* Pluralism vs. Explicit *Binary Worldview* Collapse**: With `Binary Worldview = 0%`, high dissent selectivity splits the swarm into **3+ complementary 2D bundles** (*coherence without consensus*, high local coherence + low global consensus + zero hardcoded arm units). Raising `Binary Worldview → 100%` visibly flattens 360° diversity onto a 1D Us-vs-Them binary axis (`±e₁`).
  - **100%-Exchangeable Multi-Tier Pyramids & Permanent Coup Hysteresis**: Local $k=8$ channels + exact Bayes log-precision deferral $\alpha\ln(\sigma_i^2/\sigma_j^2)$ + Hamilton geometric boundary shelter (in flight) / recursive filter-bubble attenuation (in hierarchy). Different seeds spontaneously crown different random Apex IDs, and exposing the Apex produces permanent coup hysteresis even after Counter-Reality turns off.
  - **Multi-Step Expected Free Energy $G(\pi)$ Planning (`efePlanner.ts`)**: 5×5 spatial predator-intercept rollouts with imagined-future ghost arcs & `PRED t+0.6s` reticle + 4-policy social/epistemic rollouts (*Conform / Mask*, *Speak Truth*, *Explore Reality*, *Detach / Exit*) computing Pragmatic Risk minus Epistemic Information Gain $\frac{1}{2}\ln(1 + \sigma_i^2 \Pi_{\text{src}})$.
  - **Real Hunting Predator & Reciprocal Field (`predatorSusceptibility` $\chi$, `apostateDrive` $\rho$)**:
    - Exact predictive-coding BMS ($F^{\text{in}}_{i\to j} = \frac{1}{2}\Pi_{\text{BMS}}\|\mathbf{b}_i - \mathbf{s}_j\|^2$) naturally drives the **Member → PIMO → POMO** transition: under moderate intolerance a Reality-exposed leaf stays masked (`PIMO`), while under high intolerance internal trust $W_{ij}$ snaps, the mask drops, peers sever $W_{ji}$ (shunning → `POMO`), and under `apostateDrive > 0` the outcast radicalizes into an **endogenous Apostate** that banks back into the canopy radiating its counter-belief vector.
    - With `predatorSusceptibility > 0`, an external Predator receives its own 2D belief vector $(\mathbf{b}_p, \sigma_p^2)$ and hostility $h_p \in [0, 1]$; a confident group's Active Inference pull draws its hue into alignment, drains hostility, halts strikes, and converts it into a peaceful companion (`CONVERTED · JOINED`).
  - **Explicit Outside World & User-Placeable External Influences (`worldCitizens` + `influences`)**:
    - **12 Ambient Everyday World Passersby**: calm, non-extreme outsiders (`‖b‖ ≈ 0.34–0.54`, spanning 360° symmetrically) drifting independently around the outer belt (immune to cult pressure), fading in with `Reality Exposure` and emitting silver-white contact filaments when outer collective leaves brush past them.
    - **User-Placeable External Influences (`◆`) & Exact $-\nabla_{\mathbf{x}_i} F_i$ Collective Epistemic Avoidance**: click `+ Influence` or **Shift-click** empty canvas (right-click to remove) to drop draggable External Influence diamonds whose 2D belief stance `(bx, by)` can also be aimed directly in `Belief Space` (PiP or expanded main view). Precision-weighted Kalman updates let uncertain outer leaves absorb the influence while dogmatic low-$\sigma^2$ cores resist belief change and instead minimize Free Energy via **exact analytical spatial avoidance** $-\nabla_{\mathbf{x}_i} F_i = +\frac{\Pi_{\text{inf}}(d)}{2r^2}\|\mathbf{b}_i - \mathbf{b}_{\text{inf}}\|^2(\mathbf{x}_i - \mathbf{x}_{\text{inf}})$ — steering the collective safely away from conflicting influences while aligned leaves peel off and stay!
  - **Multi-Selection, Automatic Bottom Selection Dock & Per-Node Overrides**: Every mind defaults to `null` across `certaintyTrust` ($\alpha_i$), `bmsSelectivity` ($\Pi_{\text{bms},i}$), and `conformityCost` ($\lambda_i$) to preserve 100% exchangeability. Clicking any mind, **Shift/Cmd-clicking**, or **Shift+dragging** a marquee box automatically pops up a sleek bottom **`SelectionDock`** detail bar above the Timeline Dock (zero overlaps) with live per-node sliders (`αᵢ`, `Πᵢ`, `λᵢ`), instant epistemic actions (`⚡ Certainty`, `☁ Doubt`, `⇄ Flip b`, `↺ Global`), and cluster-selection shortcuts (with right-click context menus still available as a bonus power shortcut). Everyday perimeter rim dots (`worldCitizens`) are also directly draggable up to any mind to test everyday contact!
  - **Laws vs. Catalyst Events (Zero-Reset Continuity)**: Background sliders glide continuously (`~2.4s`) while shapes smoothly morph between perched orbs and swept wings (`wingMorph`). Separately, Catalyst Events (`⚡ Prophet`, `⚡ Wedge`, `⚡ Leak`, `⚡ Expose Apex`, `⚡ Predator`) inject live perturbations *without touching sliders*, rendering expanding shockwave ripples and a live 3-event causal trail on the timeline dock.

### Two Workspaces + Unified Collapsible Right Lens Dock Sharing One Live World
1. **`Learn AIF` (Default Front Door — `LearnPanel.tsx` + `LiveEquation.tsx` + `MathDiagrams.tsx` + `GlideProgressBar.tsx`)**: Starts with 4 living applications (`01`), introduces **one mathematical ingredient per step** (`02`–`09`), and finishes (`10`) with a live Equation Composer. Every step includes: (a) an interactive **color-coded `LiveEquationCard`** with hover/tap symbol explanations and a live `Symbols ↔ Numbers` substitution toggle, (b) **directly draggable SVG math diagrams**, (c) **live auto-checking `"Try It"` micro-challenges** with green checkmarks on completed steps, (d) an interactive **scrubbable `GlideProgressBar`** (auto-glides `0% → 100%`, grab-and-hold anywhere, drag back & release to watch it glide again, `⏸/▶` hold, `↺` replay, plus an expandable **`Full Lab Dials`** drawer showing the exact internal sliders moving with gold target ticks and direct tweaking), and (e) a per-step **`↺ Reset Step`** button with instant warmup.
2. **`Full Lab` (`LabSidebar.tsx` + `FieldCanvas.tsx`)**: All 5 continuous laws + compact `Pred. Suscept.` & `Apostate Drive` micro-sliders, 5 Catalyst Events, and interactive `Off | Predator | Reality` beacon running in 100% pure isotropic Free Space.
3. **Unified Collapsible Right Lens Dock (`RightLensDock.tsx`)**: Always-live top-right **`Belief Space` (`b ∈ ℝ²`)** Picture-in-Picture + collapsible **`Emergent Tree` (`Wᵢⱼ`)** PiP right underneath (both click-to-select & 1-click `⤢` expandable onto the main canvas), followed by collapsible **`Mind Inspector`**, **`Forces (−∇F)`** (toggles live canvas force arrows), **`Error Pipes (ξ)`** (toggles Predictive Silence canvas overlay), and **`Energy Bowls (F)`** — keeping the top HUD clean and zero duplicate Belief Compasses.

---

## 3. Honest Seam Ledger

| Layer | Mechanisms | Status in Spirit Realm 2.0 |
|---|---|---|
| **Pure Variational $F$** | $\dot{\mathbf{b}}_i$, $\dot{\mathbf{s}}_i$, PIMO mask split, lifted $F_{\min}$ tension floor, local $k=8$ flocking, BMS trust pruning, $G(\pi) = \text{Risk} - \text{Info Gain}$ | Always active core physics |
| **Explicit Model Priors ("The Seams")** | Local $k=8$ channels, explicit **`Binary Worldview`** 1D collapse prior, Bayesian certainty deferral $\alpha\ln(\sigma_i^2/\sigma_j^2)$, Hamilton geometric + filter-bubble exposure attenuation | Every seam is an explicit slider/toggle with a dedicated lesson in `Learn AIF` |
| **Visualization Lenses Only** | Top-center Read-Only Camera Projection: **`Interaction Space`** (default physics `(x, y)`), **`Belief Space`** (`(b_x, b_y)` + dashed violet PIMO tethers), **`Tree (Read-Only)`** (`y` = tier depth) | 100% read-only inside `FieldCanvas.tsx` — engine runs purely in isotropic Free Space with zero camera feedback |

---

## 4. Next Frontier
- **Real Sentence / LLM Embedding Projection**: Map real sentences/belief statements via `python/src/aif/dsl/spaces.py` (`EmbeddingSubspace.from_sentences`) onto Spirit Realm's $\mathbb{R}^2$ belief compass so users can type real ideas/claims and watch collectives organize around them.
