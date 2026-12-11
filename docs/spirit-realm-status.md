# Active Inference Ecosystem & Spirit Realm — Architecture, AIF Boundary Audit & Roadmap

This document captures where the repository stands, draws an explicit line between **pure variational Active Inference**, **minimal generative-model priors ("the seams")**, and **visualization lenses**, and tracks open research directions.

---

## 1. Repository Map (What Exists Today)

| Layer | Location | Purpose | Verification |
|---|---|---|---|
| **Python Scientific Toolkit & DSL** | `python/src/aif/` | Full SPM12-parity continuous generalized-coordinates solver (`solve_adem`), discrete POMDP variational message passing (`solve_mdp_vb_x`), JAX autodiff backend, declarative `aif.dsl` (`ContinuousSystem`, `Population`, `gate` blankets, pluggable `InnerProductSpace` including LLM `EmbeddingSubspace.from_sentences`), `aif.workbench` guardrails & hysteresis sweeps, and models (`psychology`, `morphogenesis`, `tmaze`, `cult`, `agency`). | 53 pytest tests, `ruff check` clean |
| **Scientific Web Explorer** | `web/` (Vite `:5173` + Express `:3042` + persistent Python worker) | High-precision quantitative explorer running the real Python `solve_adem` / `solve_mdp_vb_x` engine across Psychology, Cults & Membranes, and 2D Hierarchy & Force-Alignment Phase Maps. | Vitest + TypeScript + Vite build |
| **Spirit Realm (Interactive Field Studio)** | `spirit-realm/` (standalone Vite `:5174`, zero backend required) | Real-time 60fps Active Inference studio with four integrated workspaces: **Guided Tour** (8 chapters), **Sandbox** (Phase Compass, 4-Layer X-Ray, `Pure AIF` toggle, multi-step **$G(\pi)$ Planner**, autonomous hunting Predator), **Zero-Scaffold** (24 100%-exchangeable unlabeled minds with zero `unitId` / zero slots, smooth zero-reset dial glides, and **Catalyst Events** with live shockwave ripples & emergent event log), and **Learn AIF** (7-step interactive introduction starting from applications, adding 1 mathematical building block per step with live SVG diagrams, and finishing with a live Equation Block Composer). | 19 Vitest physics tests, `tsc -b`, `vite build`, `eslint` clean |

---

## 2. Four Workspaces Inside Spirit Realm

1. **Guided Tour** (`chapters.ts`, `TourSidebar.tsx`) — 8 interactive chapters stepping from flat Murmuration → Millipus (*Coherence Without Consensus*) → PIMO Masking → Excommunication → Branch Schism → Political Tribes.
2. **Sandbox** (`activeInference.ts`, `efePlanner.ts`, `PhaseCompass.tsx`, `NodeInspector.tsx`) — Full parameter manifold with:
   - **4-Layer X-Ray Transparency Ladder** (`0 Surface | 1 Forces | 2 Errors | 3 Landscape` with live SVG Free-Energy bowls $F(b), F(s), \dot{w}(w)$).
   - **`Pure AIF` ("Strip the Scaffolding")** top-bar toggle replacing Hill switches, heuristic policing, Gaussian echo gating, and choreography with exact Bayesian Model Selection, $-\partial F/\partial p$, Student-t precision, and Langevin noise.
   - **Multi-Step Expected Free Energy $G(\pi)$ Planner** (`efePlanner.ts`): Laplace belief variance $\sigma_i^2$, 5×6 spatial predator-intercept rollouts with imagined-future ghost arcs & `PRED t+0.6s` reticle, plus 4×5 social/epistemic policy rollouts driving curiosity vs. active ignorance and forward-looking strategic PIMO.
   - **Autonomous Hunting Predator** turning collective information architecture into a real survival test.
3. **Zero-Scaffold Lab** (`emergentEngine.ts`, `EmergentCanvas.tsx`, `EmergentLabPanel.tsx`) — Strips **every** remaining structural prior from the Studio:
   - **24 100%-exchangeable unlabeled minds**: zero `unitId`, zero `treeSlotX/Y`, zero hardcoded Crown, zero pre-assigned `ambientExposure[i]` index gradient.
   - **Belief-symmetric 1D axis**: Blue (`−1`) ↔ Red (`+1`) is strictly symmetric (inner core = private belief $b_i$, outer rim = public speech $s_i$); neither side carries a hidden stability bias.
   - **Local topological $k=8$ channels + exact Bayes log-precision ratio**: $\ell_{ij}^* = C_0 - \frac{1}{2}\Pi_{\text{bms}}(s_i - s_j)^2 + \alpha \ln(\sigma_i^2/\sigma_j^2)$. Local neighborhoods turn flat celebrity oligarchies into genuine **3–4 tier transitive self-made trees**.
   - **Geometric & Filter-Bubble Insulation**: In free flight, exposure comes purely from Hamilton boundary geometry (surrounded interior vs. exposed rim); once deference emerges, exposure attenuates recursively through incoming deference (an epistemic filter bubble). Different random seeds spontaneously crown different Apex IDs, and dethroning the Apex with the **Emerald Counter-Reality Beacon** exhibits **permanent path-dependent coup hysteresis** even after Reality turns off.
   - **Zero-reset smooth transitions + Catalyst Events**: Dial glides (`Living Flock`, `Self-Made Tribes`, `Pyramid`, `Flat (α=0)`) smoothly morph laws over `~2.5s` while shapes continuously morph between perched orbs and swept wings (`wingMorph`). Separately, **Catalyst Events** (`⚡ Prophet`, `⚡ Wedge Issue`, `⚡ Reality Leak`, `⚡ Expose Apex`, `⚡ Predator`) inject live physical/epistemic shocks *without touching sliders*, rendering expanding shockwave ripples and logging both shocks and emergent outcomes (coups, splits, shunning) onto the timeline.
4. **Learn AIF (Applications → Building Blocks → Composer)** (`LearnAifPanel.tsx`, `LearnAifDiagrams.tsx`) — 7-step interactive introduction running live on the single Zero-Scaffold `<EmergentCanvas>`: starts with the living applications (`01`), then isolates **one mathematical ingredient per step** (`02` Prediction Error & Precision bowl, `03` Competing Priors & lifted $F_{\min}$ floor, `04` Active Action & PIMO mask split, `05` Bayesian Model Selection sigmoid cliff, `06` Uncertainty $\sigma^2$ Gaussian precision bells & deferral), and finishes (`07`) with a live 5-brick Equation Block Composer + honest Pure-$F$ / Model-Priors / Visual-Lens ledger.

---

## 3. Honest Seam Audit: Pure AIF vs. Generative Model Priors vs. Visualization Lenses

### A. Pure Variational Active Inference (Falls directly out of minimizing $F$)
- Variational belief descent $\dot{b}_i = -\kappa_b \partial F_i / \partial b_i$ and active public speech / mask descent $\dot{s}_i = -\kappa_s \partial F_i / \partial s_i$.
- Spontaneous PIMO preference falsification ($b_i \ne s_i$) whenever external empirical precision and upward conformity precision compete — zero "hypocrisy rule" needed.
- Pairwise Bayesian Model Selection (BMS) pruning links when $(s_i - s_j)^2$ exceeds $C_0$, producing tribal cluster fission and spontaneous shunning/excommunication.
- Local flocking alignment & predator-avoidance waves (Heins et al. 2024).

### B. Minimal Modeling Priors ("The Seams" inside the Generative Model)
1. **Local $k=8$ topological channels**: Needed so certainty cascades into multi-tier transitive trees instead of all-to-all broadcast oligarchies.
2. **Bayesian Certainty Deferral ($\alpha \ln(\sigma_i^2/\sigma_j^2)$)**: *The Symmetry Wall.* Pairwise disagreement $(s_i - s_j)^2$ is strictly symmetric ($i \leftrightarrow j$), so BMS alone can never build a hierarchy. Adding exact Gaussian log-precision deferral breaks symmetry as soon as variance differs across minds.
3. **Symmetric 2-pole Gaussian mixture prior**: Lets a consensus flock spontaneously break symmetry into opposing camps when `Intolerance of Dissent` rises, and lets deeply sheltered ($\sigma^2 < 0.12$) minds crystallize clear conviction onto whichever pole they lean toward.
4. **Geometric + Filter-Bubble Exposure**: Connects spatial interiority (when flat) and incoming deference attenuation (when hierarchical) to ambient sensory volatility — creating spontaneous symmetry breaking and permanent coup hysteresis with zero index privilege.

### C. Visualization Lenses Only (Not Driving the Physics)
- **`Tree Layout` vertical projection** in Zero-Scaffold: fans agents vertically by their live emergent `parentId` / `tierDepth` strictly for human readability. Switching to **`Free Space`** proves `Hierarchy 100%` lives entirely inside the trust matrix $W_{ij}$.
- **Cluster hulls (`POLE + CLUSTER` / `POLE − CLUSTER`)**: read-only BFS overlay on live mutual trust $W_{ij} > 0.38$, tinted by each cluster's mean belief.

---

## 4. Performance Engineering (macOS Chrome & Parallel Workload Friendly)
- Eliminated all `backdrop-filter: blur(...)` layers and `ctx.shadowBlur` calls.
- Decoupled imperative 60fps `<canvas>` painting from 12Hz React UI state commits (`liveView()` zero-clone canvas path).
- Capped frame cadence at ~60fps on 120Hz ProMotion displays, paused `rAF` completely when paused or tab-hidden, cached static obsidian dot-grid backdrops offscreen, and reused typed scratch buffers (`Float64Array`).

---

## 5. Open Future Frontiers
1. **Embedding-Space Belief Manifold (LLM Memetic Space)**: Generalize Zero-Scaffold's 1D belief $b_i \in [-1, +1]$ to a 2D/kD semantic inner-product space (matching `aif.dsl`'s `EmbeddingSubspace.from_sentences`), letting beliefs be actual sentences/memes projected onto live 2D axes where competing inner products pull minds in multiple non-collinear directions.
2. **Multi-Step $G(\pi)$ Inside Zero-Scaffold**: Port `efePlanner.ts` rollouts into `emergentEngine.ts` so unlabeled minds can also *plan* strategic PIMO, proactive coalition building, or anticipatory predator evasion with zero seating chart.
3. **Optional Rust → WebAssembly Scaling**: Only needed if scaling from 24 to 500–2,000+ agents or depth-2+ recursive Theory-of-Mind search.
