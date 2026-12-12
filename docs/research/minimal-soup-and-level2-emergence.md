# From Minimal Soup to Higher-Level Agents: Analytical & Empirical Research Log

**Date:** 2026-12-12  
**Engines:** [minimalSoup.ts](../../spirit-realm/src/engine/minimalSoup.ts) (Step A) · [level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts) (Step B) · [fieldEngine.ts](../../spirit-realm/src/engine/fieldEngine.ts) (Level 1 reference)

---

## 1. Guiding Method & Research Question

**Incremental, iterative causal reduction — with multi-level readouts:**  
Whenever a slider directly forces a high-level behavior (e.g., *Outcast backlash*, *shunning repulsion*, *hierarchy freeze*), we ask *"Why does the agent do that?"* and push the control down one causal layer toward more primitive generative-model mechanisms. Crucially, reducing the *causes* does **not** mean forcing users to talk or think only at the micro-equation level: higher-level patterns (flock, plurality, high-control cult, masking, POMI/POMO, backlash, surviving Level-2 collective) still belong in the interface — as **detected regimes, readouts, and multi-level interpretations** rather than hard-coded behavioral levers.

Spirit Realm Level 1 explores what emerges bottom-up when 24 agents interact in a 2D soup while a user "plays God" with global behavioral sliders. That works well for intuition, but raises two deeper scientific questions:

1. **Step A — Minimalism (Level 1 Ablation):** How much of Level 1's collective dynamics is genuinely implied by *one* bare Variational Free Energy functional $F_i$, and how much relied on hand-coded behavioral scaffolding (explicit shunning repulsion, hierarchy freeze, mentor orbits, authority shelter bonuses)?
2. **Step B — Scaling Up (Level 2 Emergence):** Once we stop playing God with global sliders, **how does a higher-level (Level-2) collective agent establish itself, what does it sense, and how does it act to keep itself alive** across member turnover?

We treat both as **mathematical** (exact variational derivations and gradient checks) and **empirical** (headless parameter sweeps, agent trajectories, and rendered visual filmstrips) questions.

---

## 2. Honest Scaffolding Audit of Spirit Realm Level 1

Before stripping the model down, we audited [fieldEngine.ts](../../spirit-realm/src/engine/fieldEngine.ts) line-by-line to separate first-principles variational terms from kinematic proxies:

| Phenomenon | Level 1 Implementation (`fieldEngine.ts`) | Verdict |
|---|---|---|
| Belief updating & masking | $\dot{\mathbf{b}}_i = -\nabla_{\mathbf{b}} F_i$, $\dot{\mathbf{s}}_i = -\nabla_{\mathbf{s}} F_i$ | **Pure Variational** |
| Pairwise trust gating | $W_{ij} = \sigma\big(C_0 - \tfrac{1}{2}\Pi_{\text{bms}}\|\mathbf{b}_i - \mathbf{s}_j\|^2 + \alpha\ln(\sigma_i^2/\sigma_j^2)\big)$ | **Pure Variational** |
| External influence / reality recoil | Analytical $-\nabla_{\mathbf{x}_i} F_{\text{inf}}$ | **Pure Variational** |
| Geometric shelter | Boundary vector from local neighbors | **Physical / Geometric** |
| Spatial shunning / expulsion | `if (selAmt > 0.55 && bond < 0.18)` pairwise push | **Hand-coded proxy** |
| Hierarchy shell & stillness | `hierFreeze`, `localFreeze`, fixed `rOrbit = 0.215` | **Hand-coded proxy** |
| Extra leader insulation | `-0.52 * max(0, authority - 1/N)` + `4.9 * inTrust` | **Hand-coded scaffolding** |
| Antagonist & backlash behaviors | Dedicated Predator strikes, `apostateDrive` swoops, `enclosure` readout | **Narrative / behavioral overlay** |
| Identity stability prior | `piSelf` tied to `bmsSelectivity²`, attenuated up to 72% under deference | **Conflated (missing independent identity stability)** |

**Goal of Step A:** Delete *every* hand-coded proxy above and derive perception, masking, trust, cohesion, leader clustering, shunning/excommunication, and reality avoidance as **exact partial derivatives of one scalar function $F_i$**.

---

## 3. Step A — One Single Variational Free Energy Functional

### 3.1 Final Validated Equation (Pass 5)

Each agent $i \in \{1, \dots, N\}$ holds position $\mathbf{x}_i \in \mathbb{R}^2$, private belief $\mathbf{b}_i \in \mathbb{R}^2$, slow identity anchor $\mathbf{b}_{0,i} \in \mathbb{R}^2$, public speech $\mathbf{s}_i \in \mathbb{R}^2$, posterior variance $\sigma_i^2 \in [0.015, 0.90]$, and pairwise trust posteriors $W_{ij} \in (0, 1)$.

With spatial sensing kernel $K(d_{ij}) = \exp(-d_{ij}^2 / 2 r_s^2)$ and intensive scale $Z_0 = 6$:

$$
\begin{aligned}
F_i(\mathbf{b}_i, \mathbf{s}_i, \mathbf{x}_i, W_{i\cdot})
&= \underbrace{\tfrac{1}{2}\Pi_w e_i \|\mathbf{b}_i - \mathbf{y}_{\text{amb}}\|^2 + \tfrac{1}{2}\Pi_{\text{patch}}(\mathbf{x}_i)\|\mathbf{b}_i - \mathbf{y}_{\text{patch}}\|^2}_{\text{Empirical World (2D geometric exposure } e_i\text{)}} \\
&\quad + \underbrace{\tfrac{1}{2}\Pi_{\text{self}}\|\mathbf{b}_i - \mathbf{b}_{0,i}\|^2}_{\text{Slow Identity Anchor}}
+ \underbrace{\tfrac{\kappa_{\text{ring}}}{4}(\|\mathbf{b}_i\|^2 - r_0^2)^2 + U_{\text{bin}}(\mathbf{b}_i)}_{\text{2D Stance Conviction Ring / Optional Binary Well}}
+ \underbrace{\tfrac{1}{2}\Pi_{\text{auth}}\|\mathbf{s}_i - \mathbf{b}_i\|^2}_{\text{Authenticity}} \\
&\quad + \frac{1}{Z_0}\sum_{j \neq i}\Bigg[
  K(d_{ij})\Big(W_{ij}\,E_{ij}^{\text{in}} + (1 - W_{ij})\,E_{\text{out}}\,\psi_{ij}\Big)
  + \operatorname{KL}\!\Big(W_{ij}\,\Big\|\,\pi_{\text{prior}}(\sigma_i^2, \sigma_j^2)\Big)
\Bigg] \\
&\quad + U_{\text{body}}(\mathbf{x}_i) + U_{\text{arena}}(\mathbf{x}_i)
\end{aligned}
$$

where:
- **In-group energy:** $E_{ij}^{\text{in}} = \tfrac{1}{2}\Pi_{\text{bms}}\|\mathbf{b}_i - \mathbf{s}_j\|^2 + \tfrac{1}{2}\Pi_c\|\mathbf{s}_i - \mathbf{s}_j\|^2 - C_0$
- **Bounded Welsch disagreement clash:** $\psi_{ij} = 1 - \exp\!\big(-\tfrac{1}{2}\Pi_{\text{bms}}\|\mathbf{b}_i - \mathbf{s}_j\|^2\big) \in [0, 1)$
- **Bayesian precision-ratio trust prior:** $\operatorname{logit}\big(\pi_{\text{prior}}(\sigma_i^2, \sigma_j^2)\big) = \ell_0 + \alpha\ln\!\left(\dfrac{\sigma_i^2}{\sigma_j^2}\right)$
- **Pure 2D geometric angular exposure $e_i \in [0.04, 1]$:** fraction of agent $i$'s 8 horizon sectors left un-occluded by nearby agreeing peers — **zero** authority feedback.
- **Intensive Laplace posterior variance $\sigma_i^2$:** ratio of exposure-weighted environmental + social volatility to local peer confirmation precision, relaxing at rate $\kappa_\sigma$.

### 3.2 Exact Gradients (All Dynamics from One Scalar Function)

Verified against central finite differences ($\epsilon = 10^{-6}$) across all variables $(\mathbf{b}_i, \mathbf{s}_i, \mathbf{x}_i, W_{ij})$ in [minimalSoup.ts](../../spirit-realm/src/engine/minimalSoup.ts):

$$\max_{i, \text{var}} \left|\nabla_{\text{analytic}} F_i - \nabla_{\text{FD}} F_i\right| = 2.817 \times 10^{-9}$$

Four structural consequences follow directly from differentiating $F_i$:

1. **Redescending belief inference ($-\nabla_{\mathbf{b}_i} F_i$):** Social belief pull scales with $W_{ij} + (1 - W_{ij})E_{\text{out}} e^{-\frac{1}{2}\Pi_{\text{bms}}\|\mathbf{b}_i-\mathbf{s}_j\|^2}$. Once disagreement is large and $W_{ij} \to 0$, the Gaussian factor vanishes exponentially — agents **never** average their beliefs with distrusted strangers.
2. **Automatic sign-flipping spatial force ($-\nabla_{\mathbf{x}_i} F_i$):**
   $$-\nabla_{\mathbf{x}_i} F_{ij} = \frac{K(d_{ij})}{Z_0 r_s^2}\Big[W_{ij} E_{ij}^{\text{in}} + (1 - W_{ij})E_{\text{out}}\psi_{ij}\Big](\mathbf{x}_i - \mathbf{x}_j)$$
   - **Agreeing peer** ($W_{ij} \approx 1$, $E_{ij}^{\text{in}} \approx -C_0 < 0$): **attraction / cohesion**.
   - **Disagreeing neighbor** ($W_{ij} \approx 0$, $\psi_{ij} \approx 1$, $E_{\text{out}} > 0$): **bounded spatial shunning / schism / excommunication** — with zero `if (shun)` threshold.
3. **Why $\alpha\ln(\sigma_i^2/\sigma_j^2)$ belongs inside $\operatorname{KL}(W_{ij} \| \pi_{\text{prior}})$:** Because $\operatorname{KL}$ does not depend on $\mathbf{x}_i$, a confident leader $j$ has low epistemic trust in an uncertain follower ($W_{ji} \approx 0.15$, creating strong asymmetry $W_{ij} - W_{ji} \approx 0.82$), **while** remaining gently bonded to agreeing followers ($-0.15 C_0 < 0$, $\psi_{ji} = 0$) instead of being spatially repelled by them.
4. **Spontaneous mask-snap cascade:** Conformity pull on speech $\mathbf{s}_i$ is strictly proportional to $K(d_{ij}) W_{ij} \Pi_c$. Under outside evidence, private $\mathbf{b}_i$ shifts first while $\mathbf{s}_i$ stays masked. Once $\|\mathbf{b}_i - \mathbf{s}_j\|$ crosses agent $i$'s own trust cliff, $W_{ij} \to 0$, conformity vanishes, $\mathbf{s}_i \to \mathbf{b}_i$ snaps honest, neighbors' $W_{ji} \to 0$, and $-\nabla_{\mathbf{x}} F$ flips from attraction to repulsion, physically ejecting the dissenter.

---

### 3.3 Autonomous 5-Pass Discovery Log (What Broke and Why)

Running the model headlessly with rendered filmstrips exposed **four non-obvious mathematical pitfalls** that would have been invisible from equations alone:

| Pass | Mathematical Change | Empirical Observation | Root-Cause Diagnosis |
|---|---|---|---|
| **Pass 1** | Unnormalized $\sum_j K(d_{ij})\,E_{ij}$ with linear un-gated intrusion $\epsilon_{\text{intr}}(1-W_{ij})\text{err}_B$ | Total collapse across all 6 regimes (`dAgree = 0.06 < bodyRadius`, `sig2 = 0.015`, all beliefs crushed to white `(0,0)`). | Extensive $O(N)$ attraction overwhelmed body exclusion (`288 vs 18`), `sumKW ~ 20` pinned every agent's $\sigma^2$ to the floor, and linear `epsIntrusion` averaged disagreeing beliefs even at $W_{ij} = 0$. |
| **Pass 2** | Intensive $1/Z_0$ scaling + Gaussian-mixture constant $E_{\text{out}}$ (redescending belief pull) + calibrated Laplace variance | Instant 5-cluster spatial segregation (`E2`), vivid Red/Cyan binary camps (`E3`), bare hierarchy (`hier = 0.55`), and pure $-\nabla_{\mathbf{x}} F$ excommunication (`dDis = 1.57` in `E6`). | Without a radial stance-conviction prior, isolated clusters slowly washed toward the single ambient truth; and in `E5`, collective $-\nabla_{\mathbf{x}} F$ fled the Reality Patch before a rim agent could build a mask. |
| **Pass 3** | Added isotropic 2D conviction ring $U_{\text{ring}}(\mathbf{b})$ + exposure² volatility | **4-tier bare hierarchy (`depth = 3`, `hier = 0.56`)**, vivid 5-color 2D Plurality, peak masking `0.26` in `E5`. | **Runaway leader-rocket bug:** placing symmetric $-\alpha\ln(\sigma_j^2/\sigma_i^2)$ inside $E_{ji}^{\text{in}}$ made the leader's pair energy *positive* on uncertain agreeing followers — followers chased the leader while the leader fled them into the arena wall! |
| **Pass 4** | Tested one-sided `softplus(ln(sig_i²/sig_j²))` inside $E_{ij}^{\text{in}}$ | Completely eliminated the runaway rocket (`E4` stayed dead-center with `shCorr = 0.77`). | Compressing the negative side raised the leader's trust in followers ($W_{ji} \approx 0.80$), shrinking hierarchy asymmetry from `0.56` down to `0.19`. |
| **Pass 5** | Moved $\alpha\ln(\sigma_i^2/\sigma_j^2)$ into textbook **$\operatorname{KL}(W_{ij} \| \pi_{\text{prior}})$** + bounded **Welsch clash** $E_{\text{out}}\psi_{ij}$ | **All 6 regimes emerged cleanly** from ONE exact scalar $F_i$ (`grad err = 2.8e-9`): centered hierarchy (`hier = 1.00, shCorr = 0.97, gini = 0.34`), vivid 2D Plurality, Binary Tribes, Collective Avoidance, and full Doubt → Mask (`0.37`) → Snap → Permanent Excommunication (`dGrp = 1.46`). | Resolved all prior artifacts while *increasing* mathematical purity. |

#### Pass 1 Failure Mode (Extensive Collapse) vs. Pass 5 Validated Filmstrip

*Pass 1 — Extensive unnormalized sum crushes all 6 regimes into white neutral singularities (except E5/E6 shock recoils):*

![Pass 1 extensive collapse filmstrip](assets/step-a-pass1-collapse.png)

*Pass 5 — Exact Variational Bayes $\operatorname{KL}(W \| \pi_{\text{prior}})$ + Welsch clash (rows top-to-bottom: `E1 Open Flock`, `E2 Plurality Schism`, `E3 Binary Tribes`, `E4 Bare Hierarchy`, `E5 Mask → Excommunication`, `E6 Rooted Avoidance`; columns left-to-right: progression over 16–19s; top-right inset = 2D Belief Space):*

![Pass 5 minimal soup filmstrip](assets/step-a-minimal-soup-filmstrip.png)

### 3.4 Pass 5 Quantitative Results

| Experiment | Clusters | Isolated | Global Cons. | Local Coh. | 2D Dim. | Hierarchy | Auth. Gini | $\sigma^2$ Range | Shelter–Certainty Corr. | Peak Mask | $d_{\text{agree}}$ / $d_{\text{disagree}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `E1_Open_Flock` | 1 | 0 | 1.00 | 1.00 | 0.00 | 0.00 | 0.05 | `0.015–0.019` | `+0.67` | 0.02 | `0.25 / —` |
| `E2_Plurality_Schism` | 5 | 4 | 0.68 | 1.00 | 0.41 | 0.00 | 0.21 | `0.019–0.900` | `+0.97` | 0.03 | `0.79 / 1.06` |
| `E3_Binary_Tribes` | 5 | 1 | 0.51 | 1.00 | 0.00 | 0.00 | 0.09 | `0.018–0.900` | `+0.97` | 0.04 | `0.98 / 1.15` |
| `E4_Bare_Hierarchy` | 1 | 0 | 1.00 | 1.00 | 0.00 | **1.00** | **0.34** | `0.015–0.072` | **`+0.97`** | 0.02 | `0.24 / —` |
| `E5_Mask_To_Excomm` | 1 | **1** | 0.96 | 1.00 | 0.00 | 0.85 | 0.19 | `0.015–0.585` | **`+0.97`** | **0.37** | `0.25 / —` |
| `E6_Rooted_Avoidance` | 2 | 1 | 0.84 | 0.92 | 0.68 | 0.25 | 0.11 | `0.020–0.900` | `+0.96` | 0.08 | `0.28 / 1.56` |

#### Focal Agent Trace in `E5_Mask_To_Excomm` (Agent `#6`, Reality Patch ON `7.5s–12.0s`, OFF after `12.0s`)

```text
t= 8.0s | #6 sig2=0.496 mask=0.14 outW=0.85 inW=0.32 dGrp=0.33 |b|=0.03   <- Doubting inside
t= 8.5s | #6 sig2=0.721 mask=0.20 outW=0.91 inW=0.14 dGrp=0.44 |b|=0.13   <- Masking (PIMO); peers already cutting inW!
t= 9.0s | #6 sig2=0.821 mask=0.33 outW=0.89 inW=0.10 dGrp=0.77 |b|=0.44   <- Heavy mask (0.33); still deferring (POMI phase!)
t= 9.5s | #6 sig2=0.865 mask=0.37 outW=0.00 inW=0.00 dGrp=1.21 |b|=0.73   <- MASK SNAP: outW -> 0.00, pure -grad_x F ejects #6
t=10.5s | #6 sig2=0.893 mask=0.19 outW=0.00 inW=0.00 dGrp=1.49 |b|=0.77   <- Fully excommunicated; mask decaying to honest speech
t=12.0s | #6 sig2=0.899 mask=0.07 outW=0.00 inW=0.00 dGrp=1.43 |b|=0.78   <- Reality Patch turns OFF
t=19.0s | #6 sig2=0.585 mask=0.02 outW=0.00 inW=0.00 dGrp=1.46 |b|=0.70   <- Permanently free & honest outside the cult
```

> **Unexpected Emergent Finding — Spontaneous POMI ("Physically Out, Mentally In"):**  
> Between `t = 8.5s` and `t = 9.0s`, `#6`'s incoming peer trust had already collapsed (`inW = 0.10`) and it was being pushed out (`dGrp = 0.77`), *yet* `#6` still trusted the cult strongly (`outW = 0.89`)! Why? Because `#6`'s spiked uncertainty ($\sigma_6^2 = 0.82$) vs. the cult core's certainty ($\sigma_{\text{core}}^2 = 0.02$) created a huge Bayesian prior pull $+\alpha\ln(0.82/0.02) \approx +8.2$ — making a newly shunned, self-doubting individual temporarily *believe the group is still right* until their own belief shifts far enough to snap `outW` to `0.00`.

---

## 4. Step B — Level 2: How Higher-Level Agents Establish & Survive

### 4.1 Mathematical Criteria for a Genuine Level-2 Agent

A cluster of micro-agents is merely a transient crowd unless it satisfies three measurable criteria:

1. **Structural Markov Blanket Partition:** Core agents ($\mu^{(2)}$, low exposure, high internal trust) are shielded from external reality niches ($\eta^{(2)}$) by a boundary layer ($o^{(2)}, a^{(2)}$) of rim agents.
2. **Ship-of-Theseus Persistence (Turnover Survival):** Under continuous member departure and naïve newcomer arrival, the collective preserves its identity and norms across **$\ge 100\%$ replacement of its original founders**.
3. **Internalized Control Policy ("No God Dials"):** Rather than global sliders, each agent $i$ carries an evolvable/heritable local norm vector:
   $$\theta_i = (\text{sensitivity}_i,\; \text{deference}_i,\; \text{conformity}_i,\; \text{rootedness}_i,\; \text{ritualPull}_i,\; \text{openness}_i) \in [0, 1]^6$$
   inherited slowly from trusted mentors (weighted by $K(d_{ij}) W_{ij}$ and mentor certainty). Periodic **ritual pulses** (`ritualPull`) act as a homeostatic maintenance mechanism — transiently increasing cohesion, lowering attendee $\sigma^2$, and re-anchoring slow identity priors $\mathbf{b}_{0,i}$ toward trusted core speech.

### 4.2 Preliminary Headless Evaluation (`level2Engine.ts`, Pass 1)

We ran $N = 48$ heterogeneous agents for `60s` across three environmental regimes (`turnoverRate = 0.55`, `mutationRate = 0.25`, 3 drifting empirical reality niches, continuous aging + high-$F$ stress departure, naïve uncertain newcomers entering from the perimeter):

![Level 2 Pass 1 headless filmstrip](assets/level2-turnover-filmstrip.png)
*(Rows: Calm `vol=0.12`, Balanced `vol=0.40`, Stormy `vol=0.88`; columns: `t = 0, 12, 26, 42, 60s`; gold rings = core $\mu^{(2)}$ agents; translucent envelopes = tracked Level-2 collectives; dashed circles = drifting reality niches.)*

| Regime | Total Turnovers | Active Collectives | Affiliated | Top Persistent Collectives at `t = 60s` |
|---|---:|---:|---:|---|
| **Calm (`vol=0.12`)** | 110 | 5 (3 est.) | 46 / 48 | **#10** (`n=22`, `core=12`, `ins=0.81`, `stab=0.93`, *Ritualized high-control*); **#1** (`age=59.9s`, **`founders=0/32`**, **`5.33×` turnover**, `hier=0.87`, `stab=0.93`) |
| **Balanced (`vol=0.40`)** | 125 | 5 (4 est.) | 43 / 48 | **#4** (`n=14`, `age=51.4s`, **`founders=0/4`**, **`3.43×` turnover**, `hier=1.00`); **#8** (`n=10`, `founders=0/4`, `ins=0.71`, *Sheltered orthodoxy*) |
| **Stormy (`vol=0.88`)** | 118 | 5 (5 est.) | 45 / 48 | **#2** (`n=11`, `age=59.9s`, **`founders=0/15`**, **`3.00×` turnover**, `ins=0.53`, `stab=0.93`, *Ritualized high-control*); **#1** (`age=59.9s`, `founders=0/32`, **`7.17×` turnover**) |

**What already worked on Pass 1:**
- Genuine **Ship-of-Theseus persistence**: multiple collectives lived the full 60s with **0 original founders remaining** (`0/32`, `0/15`, `0/4`) while recruiting and socializing `3×–8×` their body size in naïve newcomers and maintaining macro-identity stability `0.77–0.98`.
- Spontaneous **Core vs. Boundary blanket differentiation** (`core=12, bnd=10`, `blanketInsulation = 0.81`) emerging purely from 2D occlusion + precision deference.

### 4.3 Level 2 Pass 2 — Fixing Norm Dilution & Corner-Hugging

Applying our two Pass-1 diagnoses directly in [level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts):
1. **$\sigma_i^2$-gated cultural plasticity + veteran-weighted transmission:** Newcomers ($\sigma^2 \approx 0.75$) adopt norms rapidly ($\propto \sigma_i^{3}$), weighted by mentor precision $1 / (0.04 + \sigma_j^2)$, while entrenched low-$\sigma^2$ veterans ($\sigma^2 < 0.06$) have zero plasticity.
2. **Elliptical open habitat basin + empirical viability stress:** Eliminates the four-corner wall traps and adds a volatility-scaled reality-drift stress term so adaptive open groups and ritualized high-control groups compete in the open arena.

![Level 2 Pass 2 open-arena phenotype divergence filmstrip](assets/level2-pass2-filmstrip.png)

**Pass 2 Results (`Balanced_World`, `vol=0.40`, `t = 60s`, 139 total member turnovers):**
- **Collective #2** (*Ritualized high-control group*): `n = 21` (`11` core, `10` boundary), `age = 59.9s`, **`0/15` founders left**, **`2.67×` turnover**, `ins = 0.76`, `stab = 0.89`, `hier = 1.00` — evolved norms: **`sens 67% · def 76% · conf 66% · rit 73% · open 33%`**.
- **Collective #3** (*Adaptive open group*): `n = 12` (`3` core, `9` boundary), `age = 59.2s`, **`0/16` founders left**, **`4.58×` turnover**, `stab = 0.93` — evolved norms: **`sens 41% · def 34% · conf 38% · rit 33% · open 65%`**.

Two distinct cultural phenotypes (`30–42` percentage points apart on deference, ritual cadence, and world openness) now coexist in the open arena and **preserve their evolved cultural DNA across 267%–458% total member replacement with zero original founders left**.

### 4.4 Remaining Open Research Threads

1. **Stronger Calm vs. Stormy Extinction Asymmetry:** Even with volatility-scaled stress, high-control groups are still quite resilient in `Stormy_World` (`vol=0.88`); testing stronger ecological resource coupling (where aligning with changing empirical niches governs recruitment capacity) is a clean next experiment.
2. **Emergent Rupture-Based Backlash:** Replace Level 1's standalone `Outcast backlash` slider with accumulated masking strain + abrupt trust rupture ($\Delta\text{inTrust}$) × post-exit isolation.
3. **Statistical Conditional Mutual Information Blanket Test:** Measure empirical $I(\bar{\mathbf{b}}_{\text{core}};\, \mathbf{y}_{\text{world}} \mid \bar{\mathbf{b}}_{\text{boundary}})$ over sliding time windows alongside the geometric exposure insulation score.

---

## 5. UI & Tutorial Roadmap (When Ready)

1. **Level 1 / Level 2 Mode Switch in Spirit Realm UI:**
   - Keep Level 1 (`Flat` / `Model`) for hands-on learning with the dials (plus an opt-in "Individual variety" spread as a Stage-2 exploration control).
   - Add a **Level 2** mode with only macro-world controls (`Environmental volatility`, `Member turnover`, `Mutation`), a live **Higher-Level Agents** roster listing every establishing/thriving/fading collective, and a selectable **Collective Inspector** showing Core ($\mu^{(2)}$) vs. Boundary ($o^{(2)}, a^{(2)}$) highlights on the canvas, Ship-of-Theseus turnover counter, evolved norm profile, blanket insulation vs. member masking strain, and live history sparklines.
2. **Tutorial Arc (Later):**
   - Act I: Minimal single-equation Active Inference loop (showing how one $F_i$ produces flocking, plurality, tribes, hierarchy, masking, and excommunication).
   - Act II: Removing the "God dials" — watching collectives establish, internalize norms, and survive founder turnover in Level 2.
