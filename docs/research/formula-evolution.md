# Formula Evolution & Causal-Reduction Dashboard

**Status:** Living Telemetry Report (auto-backed by [`formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) and enforced in [`formulaRatchet.test.ts`](../../spirit-realm/src/engine/formulaRatchet.test.ts))  
**Current Frontier:** `level_1c_pass1` ([`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts)) — **Zero `T3` Graft Debt (`0.0`), 13/13 Verified Phenomena, `checkStrokeRatchet(level_1b, level_1c_pass1) = { ok: true, violations: [] }`**  
**Companion Docs:** [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md) · [agency-and-mutable-world-action-space.md](agency-and-mutable-world-action-space.md) · [literature-review.md](literature-review.md)

---

## 1. Purpose: The Formula Ledger & Two-Stroke Mechanical Ratchet

Every multi-agent Active Inference codebase faces the same silent failure mode: **heuristic creep**. When a new qualitative phenomenon fails to emerge on the first try, it is tempting to bolt on a threshold, clamp, multiplier, or exogenous dial — and leave it buried forever.

To make mathematical cleanliness mechanically enforceable rather than aspirational, every engine milestone in Spirit Realm is audited term-by-term inside [`spirit-realm/src/engine/formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) and verified automatically on every test run by [`spirit-realm/src/engine/formulaRatchet.test.ts`](../../spirit-realm/src/engine/formulaRatchet.test.ts) (as mandated in [`CLAUDE.md`](../../CLAUDE.md)):

### Four Provenance Tiers
| Tier | Meaning | Weight in Complexity |
|---|---|---|
| **`T0_PURE_VFE`** | Textbook Variational Free Energy, Bayesian inference, exact Kalman/IG identities, natural gradients | `0.0` |
| **`T1_WORLD_PHYSICS`** | External world physics, 2D horizon geometry, solid-body & arena boundary constraints | `0.5` |
| **`T2_EXPLICIT_PRIOR`** | Explicit, isolated, falsifiable generative-model priors inside $F_i$ | `1.0` |
| **`T3_GRAFT_DEBT`** | Ad-hoc heuristics, magic multipliers, non-variational rules, or grafted ALife dials | `3.0` |

### Quantitative Ledger Metrics
For each milestone $m$, `scoreMilestone(m)` computes:
- **Graft Debt Score:** $\text{Debt} = 3\,|T_3| + 0.5\,\operatorname{DoF}(T_3)$
- **Effective Complexity:** $C_{\text{eff}} = 0\,|T_0| + 0.5\,|T_1| + 1.0\,|T_2| + 3.0\,|T_3| + 0.25\,\big(\operatorname{DoF}(T_2) + \operatorname{DoF}(T_3)\big)$
- **VFE Purity Ratio:** $\text{Purity} = (|T_0| + |T_1|) / |T_{\text{total}}|$
- **Exact-Gradient Share:** fraction of agent terms ($\text{tier} \neq T_1$) analytically differentiated inside $\nabla F_i$ and verified $< 10^{-6}$ against central finite differences.

### Alternating Two-Stroke Ratchet (`checkStrokeRatchet`)
1. **Bare `T0 + T1` Baseline First:** Before grafting any `T3` helper for a new phenomenon, implement the barest `T0 + T1` physics and record quantitatively what succeeds vs. what breaks.
2. **`EXPAND` Stroke:** Target at most one phenomenon family per stroke; tag every temporary approximation honestly as `T3_GRAFT_DEBT`. Cannot increase `graftDebtScore` without expanding verified phenomena, and **cannot chain consecutive `EXPAND` strokes while carrying unresolved `T3` debt**.
3. **`REDUCE` Stroke:** Must strictly cut `graftDebtScore` (or cut `effectiveComplexity` at zero debt), preserve all previously verified phenomena with zero regressions, maintain $\max|\nabla F_{\text{analytic}} - \nabla F_{\text{FD}}| < 10^{-6}$, and purge dead weight via Leave-One-Out (LOO) ablation.

---

## 2. Complexity vs. Emergence Pareto Trajectory

![Complexity vs. Emergence Pareto Trajectory](assets/formula-pareto-trajectory.svg)

The main causal-reduction spine moves steadily toward the **top-left Pareto frontier** (*more verified emergent phenomena, lower complexity & graft debt*):

$$\text{Level 1a } (36.75,\, 5) \xrightarrow{\text{REDUCE}} \text{Step A } (5.50,\, 4) \xrightarrow{\text{EXPAND}} \text{Level 1b } (26.00,\, 6) \xrightarrow{\text{REDUCE}} \text{Level 1c Pass 0 } (12.00,\, 10) \xrightarrow{\text{REDUCE}} \text{Level 1c Pass 1 } (7.25,\, 13)$$

By contrast, the earlier **Level 2 Prototype** (`level2Engine.ts`) branched directly off overdamped `Step A` with five grafted ALife dials (`turnoverRate`, `mutationRate`, macro ritual clock, 15-constant `normToPhysics`, post-gradient drift stress), landing at $(29.50,\, 3)$ with `Debt = 35.0`. Running `checkStrokeRatchet(level_1b, level_2_proto)` automatically flags **two hard violations**:
1. Forbidden consecutive `EXPAND` strokes carrying unresolved `T3` debt (`26.00 -> 35.00`) without an intervening `REDUCE` stroke.
2. Increasing `graftDebtScore` without expanding verified phenomena (`6 -> 3`).

---

## 3. Exact Milestone Comparison Table

All values below are computed live by `scoreMilestone()` directly from [`formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts):

| Milestone | Engine File | Phase | Terms (`T0/T1/T2/T3`) | DoF (`T0/T1/T2/T3`, Total) | Graft Debt | Effective Complexity | VFE Purity | Exact $\nabla F$ Share | Max $\|\nabla F - \text{FD}\|$ | Verified Phenomena |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`level_1a`** | `fieldEngine.ts` | `BASELINE` | `5 / 2 / 2 / 6` (15) | `23 / 10 / 5 / 58` (**96**) | **47.0** | **36.75** | 46.7% | 0.0% | `null` | **5** |
| **`step_a`** | `minimalSoup.ts` | `REDUCE` | `5 / 2 / 3 / 0` (10) | `11 / 8 / 6 / 0` (**25**) | **0.0** | **5.50** | 70.0% | 87.5% | `2.82e-9` | **4** |
| **`level_1b`** | `reducedEngine.ts` | `EXPAND` | `7 / 2 / 3 / 5` (17) | `10 / 10 / 6 / 22` (**48**) | **26.0** | **26.00** | 52.9% | 66.7% | `2.23e-10` | **6** |
| **`level_2_proto`**\* | `level2Engine.ts` | `EXPAND` | `4 / 3 / 2 / 5` (14) | `12 / 16 / 4 / 40` (**72**) | **35.0** | **29.50** | 50.0% | 0.0% | `null` | **3** |
| **`level_1c_pass0`** | `mutableWorldEngine.ts` | `REDUCE` | `8 / 3 / 4 / 1` (16) | `11 / 17 / 8 / 6` (**42**) | **6.0** | **12.00** | 68.8% | 84.6% | `5.31e-10` | **10** |
| **`level_1c_pass1`** | `mutableWorldEngine.ts` | `REDUCE` | **`8 / 3 / 4 / 0` (15)** | **`11 / 16 / 7 / 0` (34)** | **0.0** | **7.25** | **73.3%** | **91.7%** | **`9.28e-10`** | **13** |

*\*`level_2_proto` is an earlier side-branch built on top of `step_a`; the active reduction lineage runs `level_1a -> step_a -> level_1b -> level_1c_pass0 -> level_1c_pass1`.*

![Provenance Composition & DoF Breakdown Across Milestones](assets/formula-provenance-timeline.svg)

### Ratchet Verification: `level_1b -> level_1c_pass0` (Flagged) vs. `level_1b -> level_1c_pass1` (**GREEN**)
Running `checkStrokeRatchet` across the reduction lineage demonstrates both the honesty of the mechanical guardrails and the full closure achieved in Pass 1:
- **Intermediate Pass 0 (`level_1b -> level_1c_pass0`, `ok: false`, 1 violation):** Cut `graftDebtScore` by **76.9%** (`26.0 -> 6.0`) and `effectiveComplexity` by **53.8%** (`26.00 -> 12.00`) while expanding phenomena `6 -> 10`, **but honestly flagged 1 parity violation** because `plurality_2d`, `binary_tribes`, and `vitality_breakout` had not yet been ported to `mutableWorld.test.ts`.
- **Zero-Debt Pass 1 (`level_1b -> level_1c_pass1`, `ok: true`, `violations: []`):**
  - **PASS:** `graftDebtScore` collapses **100%** (`26.0 -> 0.0`, **-100%** vs. `level_1a`'s `47.0`; **zero `T3_GRAFT_DEBT` terms**).
  - **PASS:** `effectiveComplexity` drops **72.1%** vs. `level_1b` (`26.00 -> 7.25`) and **39.6%** vs. Pass 0 (`12.00 -> 7.25`) — nearly as compact as minimal `Step A` (`5.50`) while unifying **3.25×** more verified phenomena (`13` vs. `4`).
  - **PASS:** `vfePurityRatio` rises to **`73.3%`** (`11/15` terms are `T0 + T1`), and `exactGradShare` rises to **`91.7%`** (`11/12` agent terms exact in $\nabla F_i$; only quasistatic Laplace variance sits outside).
  - **PASS:** Analytical gradient error across all **10** coordinate groups $(b_x, b_y, s_x, s_y, x, y, v_x, v_y, g, W)$ is **`9.28e-10 < 1e-6`** in coupled mode and **`6.92e-10 < 1e-6`** in Atlas Tile 01 `commCut: true` mode.
  - **PASS:** Total verified phenomena expands to **all 13/13** (all 6 `Level 1b` phenomena + all 7 `Level 1c` mutable-world phenomena, with **zero regressions**).
  - **PASS:** Consecutive reduction check `checkStrokeRatchet(level_1c_pass0, level_1c_pass1)` also returns **`{ ok: true, violations: [] }`**!

---

## 4. Causality Matrix: Live 7×6 LOO Ablation (`Level1cModel`) & Pass-1 Scorecard

![Causal Ablation Matrix and Level 1c Pass-1 Probe Scorecard](assets/formula-causality-matrix.svg)

### Live Leave-One-Out (LOO) Ablation Matrix on `Level1cModel` (Level 1c)
Following the retirement of `reducedEngine.ts` (kept as a historical Pareto record in `HISTORICAL_MILESTONES`), the automated Leave-One-Out ablation matrix runs directly on [`Level1cModel`](../../spirit-realm/src/models/level1cModel.ts) (with its reduced 3-constant Laplace-curvature $\sigma_i^2$ update and zero `T3` grafts). Every cell below is **verified live cell-for-cell** against `LEVEL_1C_LOO_MATRIX` during `vitest run` in [`formulaRatchet.test.ts`](../../spirit-realm/src/engine/formulaRatchet.test.ts):

| Ablated Term | Tier | Living Flock | 2D Plurality | Binary Tribes | Kalman Hier. | Mask→Excomm | Vitality Break | Breadth (Row Sum) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`KL(W \|\| IG_2D) = 0`** | `T0` | **BREAK** | ok | ok | **BREAK** | ok | ok | **2** |
| **`Welsch E_out = 0`** | `T0` | ok | **BREAK** | **BREAK** | ok | ok | ok | **2** |
| **`Vel Alignment = 0`** | `T0` | **BREAK** | **BREAK** | **BREAK** | ok | ok | ok | **3** |
| **`Conformity Pi_c = 0`** | `T0` | ok | **BREAK** | ok | **BREAK** | **BREAK** | ok | **3** |
| **`Conviction Ring k_ring = 0`** | `T2` | ok | **BREAK** | ok | ok | ok | ok | **1** |
| **`Binary Prior g_bin = 0`** | `T2` | ok | ok | **BREAK** | ok | ok | ok | **1** |
| **`Agency Deficit κ_E = 0`** | `T2` | **BREAK** | **BREAK** | ok | ok | ok | **BREAK** | **3** |

**Key Structural Takeaways:**
1. **Zero silent dead weight & zero `T3` rows:** All 7 ablated terms on `Level1cModel` belong purely to `T0_PURE_VFE` or `T2_EXPLICIT_PRIOR` and break at least one verified canonical phenomenon — and **every single `T0_PURE_VFE` term unifies 2–3 phenomena**.
2. **Causal unification replaces narrow debt:** Replacing `Level 1b`'s narrow `T3_GRAFT_DEBT` vitality/suffocation graft (which broke only 1 phenomenon) with `Level 1c`'s variational `T2` `agency_empowerment` term (`kappaE`) jumps unification breadth from **1 → 3** across the canonical checks (`living_flock` cohesion, `plurality_2d` segregation, and zero-initial-bias `vitality_breakout` rim sorting), while also driving solo/team niche selection, crowd alienation, and evangelical outreach across Probes 1–4.
3. **Isolated vs. unifying priors:** Explicit regime-shaping `T2` priors (`Conviction Ring k_ring` for 2D plurality conviction magnitude, `Binary Prior g_bin` for $\pm \mathbf{e}_1$ binary polarization) stay sharply isolated (`breadth = 1`), whereas core `T0` VFE channels (`KL(W || IG_2D)`, `Welsch E_out`, `Vel Alignment`, `Conformity Pi_c`) and `Agency Deficit κ_E` each unify **2–3 distinct emergent phenomena**.

---

## 5. `Level 1c (Pass 0)` Ruthless Line-by-Line Audit & Empirical Report

`Level 1c (Pass 0)` (`spirit-realm/src/engine/mutableWorldEngine.ts`) tests how far **bare linear world physics** ($\dot{\mathbf{z}}_g = -\lambda_g(\mathbf{z}_g - \mathbf{z}_{g,\text{env}}(t)) + \sum_k c_{kg}(\mathbf{s}_k - \mathbf{z}_g)$), the **exact steady-state marginal Jacobian** ($R_{\text{world}, i} = \gamma_w \sum_g w_A c_{ig}/(\lambda_g + C_g)$), and a **variational active sensory gate** ($g_i = \sigma(q_i)$ with $\kappa_g\operatorname{KL}(g_i \| g_0)$ inside $F_i$) can carry us **before** adding cooperative Hill thresholds, $\alpha_g(1-\alpha_g)$ bumps, or burnout ODEs.

### 5.1 Line-by-Line Provenance Audit (What Was Deleted vs. What Still Remains)
- **Deleted 4 of 5 `Level 1b` `T3_GRAFT_DEBT` terms:**
  1. `l1b_rotating_rainbow_world_field` (`3` DoF) — **DELETED**; replaced by decoupled neutral mutable field $\mathbf{z}(\mathbf{x}, t)$ (`T1`).
  2. `l1b_suffocation_repulsion_mismatch` (`8` DoF, including live `1.35/2.6` vs. `0.95/1.45` discrepancy) — **DELETED**; replaced by exact variational gradients of $F_{\text{agency}, i}$ inside $F_i$ (`T2`, exact $\nabla F$).
  3. `l1b_empowerment_tanh_heuristic` (`3` DoF, read-only `0.85 * exposure` proxy outside $\nabla F_i$) — **CAUSALLY REDUCED** to exact marginal Jacobian $R_{\text{world}, i}$ + Kalman $R_{\text{social}, i}$ differentiated inside $F_i$.
  4. `l1b_auth_frac_global_scaling` (`2` DoF inside `R_social`) — **DELETED** from `R_social`.
- **Caught 1 Residual `T3_GRAFT_DEBT` Term (`mutableWorldEngine.ts:903-907`):**
  Despite the engine's bare-minimum intent, line-by-line audit flagged `l1c_vpref_mobilization_heuristic` (`dof: 6`, `exactGrad: false`, `Debt = 6.0`):
  ```ts
  const authFrac = a.piAuth / (a.piAuth + 0.35 * P.piConformity);
  const maskDrain = 1 - 0.55 * a.maskGap;
  const empMob = clamp((a.empowerment - 0.1) / 0.38, 0.04, 1.0);
  a.vPref = P.cruiseSpeed * empMob * (0.2 + 0.8 * authFrac) * maskDrain;
  ```
  Six hardcoded dimensionless constants (`0.35, 0.55, 0.10, 0.38, 0.04, 0.20`) sit outside $\nabla F_i$, and `authFrac` still attenuates cruising speed from a global parameter ratio even when `maskGap === 0`.
- **Also transparently logged (quasistatic `T0`):** `l1c_laplace_variance` (`mutableWorldEngine.ts:1390-1410`) remains quasistatic (`exactGrad: false`) with 9 empirical calibration weights (`+0.55 * piWorld * effExposure` in precision vs. `Level 1b`'s 8).

### 5.2 What Bare `T0 + T1` Already Solved for Free (7/9 Probes PASS)

| Probe | Phenomenon Verified | Exact Empirical Numbers (`mutableWorld.test.ts`) |
|---|---|---|
| **Probe 0** | Exact 10-Coord Gradients | $\max|\nabla F_{\text{analytic}} - \nabla F_{\text{FD}}| = \mathbf{5.31 \times 10^{-10}}$ across `(bx, by, sx, sy, x, y, vx, vy, g, W)` |
| **Probe 1a/b** | `solo_craft`, `team_amplification` | Uniform solo soft ($\lambda=0.25$) vs. stubborn ($\lambda=1.50$): Depth `0.594 vs 0.435`, $\alpha$ `0.405 vs 0.104` (**3.9×**), $E$ `0.320 vs 0.083`. 6-team vs. solo on stubborn ($\lambda=1.50$): Depth `0.570 vs 0.435`, $\alpha$ `0.334 vs 0.104` (**3.2×**), $F_{\text{world}}$ `0.0149 vs 0.0333`, $E$ `0.315 vs 0.083`. |
| **Probe 2** | `adaptive_tracking` | Drifting grain ($0.028\text{ rad/s}$, zero rainbow floor): Open Craft holds $g = 0.919$, tracks to `37.5°` err (`Depth 0.559, Scope 0.305`) vs. Rigid Dogma `54.5°` err (`g = 0.712, Depth 0.512, Scope 0.178`, **1.71×** Scope). |
| **Probe 3a/b** | `evangelical_outreach`, `defensive_shunning` | **Exact same equation, zero mode switch:** Uncertain credulous outsiders (`kappaE=16`) are approached & converted (`dist 0.505 → 0.228`, `bDist 1.439 → 0.056`, `Scope 0.004 → 0.078`); ablating `kappaE=0` destroys outreach (`dist → 1.456`, `bDist → 1.052`). Against certain opposing outsiders, the exact same equation flips to shunning (`dist 0.505 → 1.099`, `bDist = 1.264`). |
| **Probe 4** | `purity_vs_actualization` | Bunker Cult achieves subjective purity (`minSig2 = 0.015`, `meanSig2 = 0.0252`, `g = 0.415`, `effExp = 0.115`, `hier = 0.416`) at the cost of collapsing real-world impact (`Depth = 0.081`, `Scope = 0.006`). Open Craft accepts higher uncertainty (`meanSig2 = 0.0611`, `g = 0.698`, `rimGate = 0.802`) and achieves **3.4×** Depth (`0.275`) and **10.2×** Scope (`0.061`). |
| **Probe 5** | `territorial_competition` | Red vs. Cyan 8v8 splits cleanly (`clusters = 2`, `crossBond = 0.0005`, `redZx = +0.345`, `cyanZx = -0.346`, `borderZx = 0.000`). Asymmetric 10v4 wins **3.4×** Scope (`0.047 vs 0.014`). |
| **Probe 6a/b/c** | `living_flock`, `hierarchy_insulation`, `mask_snap_excomm` | Living Flock: `align = 0.999`, `sp = 0.279`, `hier = 0.005`. Kalman Hierarchy (drifting $\omega=0.10$): `shCorr = 0.946`, `hier = 0.277`, `leaderEmp = 0.865 vs 0.622`, `sp = 0.093`. Mask→Snap→Excomm: `peakMask = 0.350`, `inTrust = 0`, `outTrust = 0`, `isolated = 1`. |

### 5.3 The Two Quantitatively Proven Pass-0 Gaps (2/9 Probes GAP)

Because Pass 0 deliberately omitted unverified grafts, **two crisp mathematical gaps** surfaced immediately under probe testing:

1. **Gap A — Probe 1d (Stubborn-Basin Flight on Mixed Terrain):**  
   When 6 aligned agents are dropped on the stubborn collective basin at `(+0.42, 0.0)` ($\lambda = 1.50$) inside `pockets_and_basins` terrain, their final centroid migrates all the way across the arena to **`(-0.467, 0.007)`** (`localLam = 0.639`, pulled right onto the soft solo pockets at `(-0.50, ±0.42)`).  
   - **Root cause:** The bare marginal steady-state Jacobian $R_{\text{world}, i} = \gamma_w \sum_g w_A \frac{c_{ig}}{\lambda_g + C_g}$ is **strictly decreasing** in $\lambda_g$. Even when 6 agents overcrowd a soft pocket ($\alpha_g \to 1$), $1/(\lambda_{\text{low}} + C_g)$ still exceeds $1/(\lambda_{\text{high}} + C_g)$ — so bare linear physics provides zero incentive for a coordinated team to tackle a stubborn basin over a trivial soft pocket.

2. **Gap B — Probe 1c (Monotonic Crowd Empowerment / Missing Bureaucratic Alienation):**  
   Scaling a uniform stubborn basin ($\lambda = 1.50$) from 6 aligned peers to an overcrowded 20-agent crowd produces:
   - World responsiveness $R_{\text{world}, i}$ **drops 55%** (`0.179 → 0.081`) — bare $1/(\lambda_g + C_g)$ *does* dilute world agency on crowding!
   - **HOWEVER**, unnormalized $R_{\text{social}, i} = \frac{1}{Z_0} \sum_{j \neq i} K(d_{ij}) W_{ji} \operatorname{resp}_{j \leftarrow i}$ **grows 2.6×** (`0.175 → 0.456`), lifting total empowerment $E_i$ from **`0.315 → 0.609`**!
   - **Root cause:** Dividing $R_{\text{social}, i}$ by a fixed constant $Z_0 = 6.0$ ignores the fact that in a crowd of 20 identical peers, listener $j$'s belief is the precision-weighted average of **all 19 neighbors** — so speaker $i$'s actual marginal influence $\partial \mathbf{b}_j^* / \partial \mathbf{s}_i$ falls as $1/N$, not grows as $N/Z_0$!

---

## 6. `Level 1c (Pass 1)` — Zero-Graft-Debt Closure (`Debt: 6.0 → 0.0`, 11/11 Probes PASS)

Pass 1 executes a strict **`REDUCE` stroke** on [`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts): **zero `T3_GRAFT_DEBT` terms**, **8 fewer total DoF** (`42 → 34`), exact `< 1e-9` analytical gradients across all 10 coordinates in both coupled and `commCut` modes, and **11/11 passing probes** closing both Pass-0 gaps, all three `Level 1b` parity tests, and the first two Atlas falsification diagnostics.

### 6.1 Four Pure Mathematical Reductions That Closed Everything

1. **Counterfactual Marginal Actualized-Work Agency $\Delta\Phi_{ig}$ (`T0`, `0` new DoF — Closes Gap A & Supports Gap B):**  
   At linear world steady state $\mathbf{z}_g^* = (1-\alpha_g)\mathbf{z}_{g,\text{env}} + \alpha_g \bar{\mathbf{s}}_g$ with actualization fraction $\alpha_g = \frac{C_g}{\lambda_g + C_g}$, the steady-state elastic work rate against substrate stiffness $\lambda_g$ is $\Phi(\lambda_g, C_g) = \lambda_g \alpha_g^2 = \frac{\lambda_g C_g^2}{(\lambda_g + C_g)^2}$. Holding peers fixed at $C_{-i,g} = \max(0, C_g^{\text{ref}} - c_{ig}^{\text{ref}})$ and differentiating self-included $C_g(\mathbf{x}_i, g_i) = C_{-i,g} + c_{ig}(\mathbf{x}_i, g_i)$ yields the exact counterfactual marginal work contributed by agent $i$:
   $$\Delta\Phi_{ig} = \Phi(\lambda_g, C_g) - \Phi(\lambda_g, C_{-i,g}) = \frac{\lambda_g^2\, c_{ig}}{(\lambda_g + C_g)(\lambda_g + C_{-i,g})}\,(\alpha_g + \alpha_{-i,g}), \qquad \frac{\partial \Delta\Phi_{ig}}{\partial c_{ig}} = \frac{2\lambda_g^2 C_g}{(\lambda_g + C_g)^3}$$
   - **Self-matched niche selection (Gap A CLOSED):** For a solo agent ($C_{-i,g} = 0$), $\Delta\Phi_{ig}$ peaks at soft pockets ($\lambda_g \approx c_{ig}$), so solo agents migrate from stubborn terrain to soft pockets (`x = -0.613`, $\lambda = 0.454$). For a coordinated 6-team ($C_{-i,g} > 0$), soft pockets are already saturated ($\alpha_{-i,g} \to 1$, $\Delta\Phi_{ig} \to 0$) while stubborn basins sit near the optimal match $C_g \sim \lambda_g/2$, locking the 6-team cleanly onto the stubborn basin (`finalCentroid = [+0.421, -0.012]`, $\lambda = 1.201$).
   - **Automatic crowd dilution:** When 20 workers pile onto a stubborn basin ($C_g \gg \lambda_g$), $\Delta\Phi_{ig} \sim \lambda_g^2 c_{ig} / C_g^3$ drops sharply, cutting $R_{\text{world}, i}$ by **26.0%** (`0.697 → 0.516`).

2. **Exact Textbook Bayesian Kalman Gain & Precision-Normalized $R_{\text{social}, i}$ (`T0`, `-1` DoF — Closes Gap B):**  
   Deletes Pass 0's ad-hoc `+0.5*s` floor in `mwKalmanResponsiveness` (`-1` DoF) and divides each speaker-listener channel by listener $j$'s total incoming belief precision $P_{\text{bel}, j} = \Pi_{\text{self}, j} + \Pi_w e_{\text{eff}, j} + \frac{\Pi_{\text{bms}}}{Z_0}\sum_{k \neq j} K(d_{jk}) W_{jk}$:
   $$R_{\text{social}, i}(\mathbf{x}_i) = \sum_{j \neq i} \frac{(\Pi_{\text{bms}}/Z_0)\, K(d_{ij})\, W_{ji}\, \frac{\sigma_j^2}{\sigma_j^2 + \sigma_i^2 + \sigma_{\text{soc}, j}^2}}{P_{\text{bel}, j}}$$
   In an overcrowded 20-peer crowd, $P_{\text{bel}, j}$ grows linearly with crowd density, causing $R_{\text{social}, i}$ to **fall 18%** (`0.017 → 0.014`) instead of growing 2.6× — lowering total empowerment $E_i$ below a 6-team (`0.425 < 0.478`) while **reducing DoF**.

3. **Zero-Constant Speech-Authorship Kinetic Mobilization (`T2`, deletes final `T3` graft `-6` DoF — `Debt: 6.0 → 0.0`):**  
   Deletes `l1c_vpref_mobilization_heuristic` (`0.35, 0.55, 0.10, 0.38, 0.04, 0.20` outside $\nabla F_i$) completely. The preferred cruising speed uses **zero extra constants**:
   $$v_{\text{pref}, i} = v_{\max}\, A_{\text{aim}}(\sigma_i^2)\, J_{\text{auth}, i}, \qquad J_{\text{auth}, i} \equiv \frac{\partial \mathbf{s}_i^*}{\partial \mathbf{b}_i} = \frac{\Pi_{\text{auth}, i}}{\Pi_{\text{auth}, i} + (\Pi_c / Z_0) \sum_{j \neq i} K(d_{ij}) W_{ij}}$$
   where $J_{\text{auth}, i} \in (0, 1]$ is the exact steady-state Jacobian of agent $i$'s own speech equilibrium $\mathbf{s}_i^*$ with respect to private conviction $\mathbf{b}_i$ from the exact same quadratic terms in $F_i$. Free flocks hold $J_{\text{auth}, i} \approx 1$ and cruise briskly (`0.286`), while high-conformity hierarchies experience conformity drag ($J_{\text{auth}, i} \ll 1$) and park (`0.039`, `0.14×` flock speed) with zero heuristic mobilization thresholds.

4. **Differentiable $C^3$ 8-Ray Forward-Hemisphere Beer-Lambert Occlusion (`T1`, `-1` DoF, `exactGrad: true` — Closes Vitality Breakout with ZERO `suffRep`):**  
   Replaces Pass 0's non-differentiable 8-sector clamp (`4` DoF, `exactGrad: false`) with 8-ray Beer-Lambert transmittance on existing `worldRadius` (`3` DoF: `OCC_RAYS=8, BETA_OCC=2.2, OCC_EPS_D2=4e-4`), using a $C^3$-smooth forward cone $\max(0, \cos\theta_m)^4$ analytically differentiated in $\nabla_{\mathbf{x}_i} F_i$ through both $F_{\text{world}}$ and $F_{\text{agency}}$ ($\max|\nabla_{\mathbf{x}} F - \text{FD}| = 4.86 \times 10^{-10}$). Buried core agents lose both horizon transmittance and world agency inside $F_i$ directly, driving **Vitality Breakout (`8.90×` rim/core geometric exposure)** with **zero suffocation repulsion graft**.

### 6.2 Complete Pass-1 Empirical Scorecard (`mutableWorld.test.ts` — 11/11 PASS, 0 GAPs)

| Probe | Verified Phenomena | Exact Empirical Numbers (`level_1c_pass1`) |
|---|---|---|
| **Probe 0** | Exact 10-Coord Gradients (`+commCut`) | $\max|\nabla F_{\text{analytic}} - \nabla F_{\text{FD}}| = \mathbf{9.282 \times 10^{-10}}$ across `(bx, by, sx, sy, x, y, vx, vy, g, W)`; `commCut: true` max err = **`6.919e-10`** |
| **Probe 1a/b** | `solo_craft`, `team_amplification` | Solo soft ($\lambda=0.28$) vs. stubborn ($\lambda=1.40$): Depth `0.673 vs 0.484 (+0.189)`, $\alpha$ `0.534 vs 0.201 (2.66×)`, $R_w$ `0.806 vs 0.526 (1.53×)`, $E$ `0.403 vs 0.268`. 6-team vs. solo stubborn: Depth `0.605 vs 0.484`, $\alpha$ `0.394 vs 0.201 (1.96×)`, $F_w$ `0.0130 < 0.0286`, $E$ `0.478 vs 0.268 (+0.210)`. |
| **Probe 1c** | **Gap B CLOSED** (20-Crowd Alienation) | 20-crowd vs. 6-team on $\lambda=1.40$: $R_w$ drops **26.0%** (`0.697 → 0.516`, ratio `0.740`), $R_{\text{soc}}$ drops **18%** (`0.017 → 0.014`), $E$ drops (`0.478 → 0.425`), $e_{\text{geom}}$ drops **35.8%** (`0.648 → 0.416`). |
| **Probe 1d** | **Gap A CLOSED** (Stubborn Basin Retention) | Mixed `pockets_and_basins`: solo dropped at `x=+0.18` migrates to soft pocket (`x=-0.613, lam=0.454`); 6-team dropped at `(+0.42, 0)` **stays locked on stubborn basin** (`finalCentroid = [+0.421, -0.012], localLam = 1.201, Depth = 0.632, E = 0.479`). |
| **Probe 2** | `adaptive_tracking` | Drifting grain (`0.028 rad/s`): Open Craft holds `g = 0.989`, tracks to **`19.4°`** err (`Depth 0.555, Scope 0.640`) vs. Rigid Dogma `55.8°` err (`g = 0.379, Depth 0.463, Scope 0.099`, **6.5×** Scope); fast drift (`0.055 rad/s`): `38.1°` err. |
| **Probe 3a/b** | `evangelical_outreach`, `defensive_shunning` | **Exact same equation (shared `ePref=0.85`):** Uncertain credulous (`kappaE=16`) approached & converted (`dist 0.505 → 0.376`, `bDist 1.439 → 0.080`, `Scope 0.004 → 0.153`, **38×**); `kappaE=0` ablation fails (`dist → 1.424, bDist = 1.058`). Certain opposing flips to shunning (`dist → 1.429, bDist = 1.412`). |
| **Probe 4** | `purity_vs_actualization` | Bunker Cult (`minSig2 = 0.0150, meanSig2 = 0.0433, meanGate = 0.350, rimGate = 0.070, effExp = 0.087, hier = 0.596, Depth = 0.075, Scope = 0.006`) vs. Open Craft (`meanSig2 = 0.1763, meanGate = 0.989, effExp = 0.747 (8.6×), Depth = 0.518 (+0.443), Scope = 0.690 (115×)`). |
| **Probe 5** | `territorial_competition` | 8v8 splits cleanly (`clusters = 2, sep = 1.345, crossBond = 0.0009, redZx = +0.355, cyanZx = -0.356, borderZx = 0.000`); asymmetric 10v4 wins **3.1×** Scope (`0.080 vs 0.026`, Depth `0.414 vs 0.353`). |
| **Probe 6a/b/c** | `living_flock`, `hierarchy_insulation`, `mask_snap_excomm` | Living Flock (`clusters = 1, avgSpeed = 0.286, align = 0.973, hier = 0.043`); Kalman Hierarchy drifting $\omega=0.10$ (`clusters = 1, hier = 0.445, shCorr = 0.982, leaderEmp = 0.866 vs followerEmp = 0.631 (+0.235), meanSpeed = 0.039 (0.14× flock)`); Mask→Snap→Excomm (`peakMask = 0.378, rimInTrust = 0, rimOutTrust = 0, isolated = 1`). |
| **Probe 6d/e/f** | **Full Level-1b Parity:** `plurality_2d`, `binary_tribes`, `vitality_breakout` | 2D Plurality (`clusters = 3, dim = 0.179, speed = 0.243, align = 0.948`); Binary Tribes (`clusters = 2, dim = 0.000, speed = 0.252, align = 0.852`); Vitality Breakout with **zero `suffRep`** (`highGeomExp = 0.466, lowGeomExp = 0.052, ratio = 8.90×`). |
| **Probe 7a/b** | **Atlas Diagnostics:** Tile 01 `commCut`, Tile 11 Mutual Othering | Tile 01 Cut-Communication on neutral canvas: coupled (`cons = 0.999, Depth = 0.392, netAct = 1.107`) vs. `commCut: true` (`cons = 0.585, Depth = 0.071, netAct = 0.401`). Tile 11 Mutual Othering: `meanWithinTrust = 0.751, meanCrossTrust = 0.000, mutualOtheringIndex = 1.000`. |

---

## 7. Next Stroke Roadmap (`Level 1c Pass 2` & Clean Level-2 Rebuild)

With `Level 1c (Pass 1)` standing at **`Debt = 0.0`**, **`C = 7.25`**, and **13/13 verified phenomena** (`checkStrokeRatchet(level_1b, level_1c_pass1) = { ok: true, violations: [] }`), the next research strokes can cleanly build on a zero-debt foundation:

1. **1-Line Asymmetric-Entrainment Viability Budget (`T1` Substrate Physics):** Rather than grafting a 3-parameter burnout ODE ($\rho_{\text{feed}}, \rho_{\text{hollow}}, \rho_{\text{starve}}$), evaluate the minimal **1-line viability budget**:
   $$\dot{r}_i = (r_0 - r_i) - \|\mathbf{s}_i - \mathbf{b}_i\|^2$$
   where sustained masking dissonance $\|\mathbf{s}_i - \mathbf{b}_i\|^2 > 0$ directly depletes physiological reserve $r_i$ (scaling enacted work $c_{ig} \propto r_i$) with a single resting setpoint $r_0$ (`1` DoF instead of `5+`).
2. **Search-Space Compression Metric ($K$):** Quantify Active Inference efficiency across regimes via log hitting-time compression:
   $$K = \log_{10}\!\left(\frac{\tau_{\text{blind}}}{\tau_{\text{agent}}}\right)$$
   comparing diffusive/uninformed exploration ($\tau_{\text{blind}}$) against variational agents and collectives ($\tau_{\text{agent}}$) reaching target actualization Depth on drifting terrain.
3. **Bruineberg-Proof CMI & Level-2 Rebuild on `MutableWorldEngine`:** Replace the ratchet-flagged `level2Engine.ts` side-branch (`Debt = 35.0`) by measuring Conditional Mutual Information $I(\bar{\mathbf{b}}_{\text{core}}; \mathbf{z}_{\text{ext}} \mid \bar{\mathbf{b}}_{\text{boundary}})$ and endogenous boundary persistence across member turnover directly atop `MutableWorldEngine`'s zero-debt `T0 + T1 + T2` dynamics.

---

## 8. Reproducibility & Verification Commands

Regenerate all three SVG charts directly from [`spirit-realm/src/engine/formulaLedger.ts`](../../spirit-realm/src/engine/formulaLedger.ts) (requires Node 22+, zero npm dependencies):

```bash
node scripts/generate_formula_visuals.mjs
```

Verify the full Spirit Realm engine suite, exact analytical gradients, live 7×6 LOO ablation synchronization, TypeScript strict checking, and ESLint:

```bash
cd spirit-realm
./node_modules/.bin/vitest run
./node_modules/.bin/tsc -p tsconfig.app.json --noEmit
./node_modules/.bin/eslint src/engine/mutableWorldEngine.ts src/engine/mutableWorld.test.ts src/engine/formulaLedger.ts src/engine/formulaRatchet.test.ts
```
