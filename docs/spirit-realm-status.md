# Active Inference Ecosystem & Spirit Realm — Architecture, AIF Boundary Audit & Roadmap

*Snapshot commit: `66e2383` (branch `main`)*

This document captures where the repository stands, draws an explicit line between **pure variational Active Inference** and **bolted-on heuristics**, and defines the technical plan for multi-step Expected Free Energy ($G(\pi)$) planning, embedded interactive writing, and optional WebAssembly scaling.

---

## 1. Repository Map (What Exists Today)

The workspace has three complementary layers, all sharing the same underlying Active Inference concepts:

| Layer | Location | Purpose | Verification |
|---|---|---|---|
| **Python Scientific Toolkit & DSL** | `python/src/aif/` | Full SPM12-parity continuous generalized-coordinates solver (`solve_adem`), discrete POMDP variational message passing (`solve_mdp_vb_x`), JAX autodiff backend, declarative `aif.dsl` (`ContinuousSystem`, `Population`, `gate` blankets, pluggable `InnerProductSpace` including LLM `EmbeddingSubspace.from_sentences`), `aif.workbench` guardrails & hysteresis sweeps, and models (`psychology`, `morphogenesis`, `tmaze`, `cult`, `agency`). | 53 pytest tests, `ruff check` clean |
| **Scientific Web Explorer** | `web/` (Vite `:5173` + Express `:3042` + persistent Python worker) | High-precision quantitative explorer running the real Python `solve_adem` / `solve_mdp_vb_x` engine across Psychology, Cults & Membranes, and 2D Hierarchy & Force-Alignment Phase Maps. | Vitest + TypeScript + Vite build |
| **Spirit Realm (Interactive Field Studio)** | `spirit-realm/` (standalone Vite `:5174`, zero backend required) | Real-time 60fps Active Inference physics engine (`24` agents across `3` inner units + `The Whole`), 8-chapter Guided Tour, interactive **Phase Compass** with smooth continuous dial morphs, **4-Layer X-Ray Transparency Ladder**, **`Pure AIF` ("Strip the Scaffolding") toggle**, and a **real autonomous hunting Predator** with lethality & organized evasion. | 10 Vitest physics tests, `tsc -b`, `vite build`, `eslint` clean |

---

## 2. The Unified Collective Phase Continuum (Spirit Realm)

Rather than isolated "modes", Spirit Realm places five collective architectures on **one continuous parameter manifold** (`spirit-realm/src/engine/activeInference.ts`):

1. **Murmuration** — Flat topological $k=6$ alignment, zero normative dogma; fast lateral agitation waves and biological confusion effect defeat a hunting predator.
2. **Millipus (*Coherence Without Consensus*)** — Specialized complementary arms (*Consolidators*, *Builders*, *Explorers*) maintaining high local coherence while keeping global consensus intentionally low.
3. **Political Tribes (*Bipolar Echo Chambers*)** — Two competing poles + selective attention gating + a double-well free-energy landscape placing moderates (*Bridge Cell*) on an unstable central ridge; permeable soft membranes rather than total shunning.
4. **Totalizing Cult** — High internalized `normativeSpirit` + attenuated embodied self + hardened bimodal collective membrane (`policing` + `exclusivity`), producing PIMO preference falsification ($b \ne s$), bimodal hysteresis, and excommunication snap-through ($w \to 0$).
5. **Branch Schism** — Emergent unit-level detachment ($W_u \to 0$) where an entire inner unit maintains ~95% internal cohesion while breaking away from The Whole.

### Key Emergent Discovery: Path Dependence
Transitioning instantaneously from **Political Tribes** to high `exclusivity` + `policing` does **not** create a unified Cult — peer policing shears the rival tribe off into a **Branch Schism** before beliefs can convert. Reaching a unified **Totalizing Cult** from polarized tribes requires staged **ideological capture** (`normativeSpirit` rising *before* `exclusivity` hardens).

### Real Survival Stakes (Predator Test)
The autonomous hunting Predator turns information architecture into a life-or-death survival test:
- **Aligned Murmuration**: fountain-bank evasive turns + $k=6$ wave propagation + confusion effect → survives intact.
- **Open / Reality-Coupled Hierarchy** (`realityAccess = 100%`, `exclusivity = 0%`): upward alarm openness reaches ~100%, steering the entire movable morphogenetic tree frame around the diving falcon.
- **Blind Rigid Cult** (`realityAccess = 0%`, `exclusivity = 85%`, `selfAutonomy = 0%`): upward alarm openness collapses to ~2% and individual survival reflexes are suppressed → the Predator tears through the frozen tree and disintegrates it.

---

## 3. Honest Boundary Audit: Core AIF vs. Domain Priors vs. Bolted-On Heuristics

A core goal for upcoming essays and embedded UI explanations is keeping the boundary between Active Inference proper and engineering shortcuts completely transparent.

### A. Core Variational Active Inference (Follows directly from minimizing $F$)
- Perceptual belief descent $\dot{b}_i = -\kappa_b \partial F_i / \partial b_i$, precision-weighted compromise, and the lifted irreducible strain floor $F_{\min} > 0$ when competing priors disagree.
- Active preference falsification (PIMO): splitting perception ($b_i$) from social action ($s_i$) via $\dot{s}_i = -\kappa_s \partial F_i / \partial s_i$ when both reality and conformity precisions are high.
- Precision-weighted prediction error pipes ($\xi = \Pi |\varepsilon|$) and **predictive silence** (Layer 2).
- Exact 2-component Gaussian mixture free energy $F_{\text{tribes}}(b) = -\frac{1}{\gamma}\ln(e^{-\gamma E_A} + e^{-\gamma E_B})$, which mathematically generates the tribal double-well ridge without hacks.
- Local kinetic surprise minimization (murmuration flocking, Heins et al. 2024).

### B. Domain Priors (Legitimate AIF — explicit modeling choices inside $p(o, x)$)
- Shared internalized tree coordinates (`treeSlotX/Y`, Friston et al. 2015 morphogenesis).
- The $+1$ Spirit prior, unit specialization targets, embodied self life-plan targets, and membrane conformity cost $\Pi_{\text{mem}} w^2 p^2$.

### C. Bolted-On Heuristics vs. Their `Pure AIF` Replacements (Live Toggle in Top Bar)

| Mechanism | Scaffolded Mode (Default) | `Pure AIF: ON` (Stripped Scaffolding) |
|---|---|---|
| **Excommunication & Schism ($\dot{w}, \dot{W}$)** | Hand-crafted Hill switch (`dev^4 / (dev^4 + th^4)`) | **Exact Bayesian Model Selection**: $\dot{\ell} = -\kappa(\ell - (F_{\text{out}} - F_{\text{in}}))$, $w = \sigma(\ell)$ — still reproduces PIMO hysteresis, snap-through exit, and Branch Schism! |
| **Peer Policing ($\dot{p}$)** | Proportional target rule | **Action gradient descent** $-\partial F_{\text{pol}}/\partial p$ on dissent reduction minus effort prior $\frac{1}{2}\lambda p^2$ |
| **Selective Attention (Echo)** | $\exp(-\beta \varepsilon^2)$ heuristic | **Student-t variational precision** $(1 + \alpha \varepsilon^2)^{-1}$ (Gamma-Gaussian outlier down-weighting) |
| **Tribal Repulsion** | Mixture $F_{\text{tribes}}$ + Gaussian hill $V_{\text{rep}}$ | **Mixture $F_{\text{tribes}}$ only** ($V_{\text{rep}} = 0$) |
| **Spatial Framing & Symmetry** | `campTargetX`, `millipusSlot`, `outDir`, `sin(t)` swirl, `symBreak` | **Stripped** — pure local flocking + seeded **Langevin sensory noise** $\omega \sim \mathcal{N}(0, \sigma^2)$ |

---

## 4. Roadmap: Next Milestones

### Milestone 1 (Active Next): Multi-Step Expected Free Energy ($G(\pi)$) + Belief Uncertainty ($\sigma_i^2$)
Upgrade Spirit Realm's TypeScript engine (projected cost `< 0.5 ms/frame` for 24 agents — no WASM needed yet) so agents genuinely plan over future horizons:
1. **Laplace Belief Variance $\sigma_i^2$**: Every agent tracks posterior uncertainty $\sigma_i^2 = (\Pi_{\text{total},i})^{-1}$ (modulated by fresh sensory variance), distinguishing curious uncertain agents from dogmatically overconfident ($\sigma_i^2 \to 0$) ones.
2. **Spatial Policy Rollouts ($\pi_{\text{nav}}$, $H = 6$ steps)**: Predicts the Predator's future intercept via velocity extrapolation $(\hat{x}_{\text{pred}}(\tau), \hat{y}_{\text{pred}}(\tau))$ and evaluates 5 candidate trajectories by $G(\pi) = \text{Pragmatic Risk} - \text{Epistemic Info Gain}$, rendering **live imagined-future ghost arcs** on canvas.
3. **Social / Epistemic Policy Rollouts ($\pi_{\text{soc}}$, $H = 5$ steps)**: Evaluates `Conform / Mask`, `Speak Truth`, `Investigate Reality`, and `Detach / Exit` — unlocking **forward-looking strategic PIMO** and **genuine Epistemic Curiosity vs. Willful Ignorance** ($\frac{1}{2}\ln(1 + \sigma_i^2 \Pi_{\text{src}})$).

### Milestone 2 (Future): Embedded Explorable Essay UI
Weave playful, interactive narrative essay sections directly around live miniature Spirit Realm canvases — letting readers toggle `Pure AIF`, drag Predators/Reality Beacons, and watch bowls & imagined futures deform inline with the prose.

### Milestone 3 (Optional Scale): Rust → WebAssembly Engine
Only needed if scaling to 500–2,000+ agents, recursive depth-2+ Theory-of-Mind branching search (Sophisticated Inference), or running full matrix-inverted SPM12 `solve_adem` natively in-browser.
