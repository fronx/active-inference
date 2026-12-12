# From Minimal Soup to Higher-Level Agents: Analytical & Empirical Research Log

**Date:** 2026-12-12  
**Engines:** [minimalSoup.ts](../../spirit-realm/src/engine/minimalSoup.ts) (Step A) · [reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts) (Level `1b`) · [level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts) (Step B / Level 2) · [fieldEngine.ts](../../spirit-realm/src/engine/fieldEngine.ts) (Level `1a` reference)  
**Literature Review & Novelty Positioning:** [literature-review.md](literature-review.md)  
**Next Design Note (Mutable World & Two-Channel Agency):** [agency-and-mutable-world-action-space.md](agency-and-mutable-world-action-space.md)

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

## 4. Level `1b` — Exact Bayesian Kalman + Empowerment + Generalized-Coordinates Flocking

### 4.1 Why Step A Wasn't Enough Yet

Step A (`minimalSoup.ts`) proved that all six collective regimes live inside ONE exact scalar $F_i$, but two major causal reductions remained open:

1. **Static crystal balls instead of living flocks:** Because Step A used overdamped spatial descent ($\dot{\mathbf{v}}_i = -\nabla_{\mathbf{x}_i} F_i - \gamma\mathbf{v}_i$), $\mathbf{v}_i = 0$ was the global energy minimum. Even open egalitarian groups condensed into stationary balls rather than flying flocks.
2. **Ad-hoc certainty-deference knob $\alpha$ & missing belonging trade-off:** Step A still carried an arbitrary multiplier $\alpha$ in $\alpha\ln(\sigma_i^2/\sigma_j^2)$, and had no lower-level account of *why* individuals seek belonging out of chaos (upper entropy ceiling) yet suffer boredom, apathy, or suffocation inside an over-constrained high-control group (lower entropy / responsiveness floor).

**Level `1b`** ([reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts)) performs an individual-level causal reduction of all three pieces inside a single exact functional $F_i(\mathbf{b}_i, \mathbf{s}_i, \mathbf{x}_i, \mathbf{v}_i, W_{i\cdot})$:

### 4.2 Mathematical Formulation

1. **Exact 2D Bayesian Information Gain (Zero $\alpha$ Knob):**  
   Treating neighbor $j$'s speech as a noisy observation with total variance $\sigma_j^2 + \sigma_{\text{soc}}^2$ (where $\sigma_{\text{soc}}^2 > 0$ is agent $i$'s epistemic skepticism toward unverified social certainty), the exact 2D Gaussian mutual information / log-determinant precision gain is:
   $$\operatorname{IG}_{2\text{D}}(i \leftarrow j) = \frac{1}{2}\ln\frac{\det(\sigma_i^2 I_2)}{\det(\Sigma_{i\mid j})} = \ln\!\left(1 + \frac{\sigma_i^2}{\sigma_j^2 + \sigma_{\text{soc}}^2}\right) \ge 0$$
   The antisymmetric difference $\operatorname{IG}_{2\text{D}}(i \leftarrow j) - \operatorname{IG}_{2\text{D}}(j \leftarrow i)$ enters $\operatorname{KL}(W_{ij} \| \pi_{\text{prior}})$ with natural unit coefficient **`1.0`** (no ad-hoc $\alpha$). When $\sigma_{\text{soc}}^2$ is large (skeptical peers), $\operatorname{IG}_{2\text{D}} \to 0$ and egalitarian flocks form; as $\sigma_{\text{soc}}^2 \to 0$ (credulous peers), exact Kalman precision asymmetry spontaneously builds multi-tier hierarchies.

2. **Exact Symmetric-Limit Kalman Responsiveness & Local Empowerment ($E_i$):**  
   To measure **differential amplification** — how effectively an agent can turn its internal intention into a noticeable difference in its world — we combine **action aim** (collapsed by high-entropy chaos) with **local responsiveness** (authentic social amplification + live contact with the open world):
   $$A_{\text{aim}, i} = \frac{1}{1 + \sigma_i^2 / \sigma_{\text{ref}}^2}, \qquad \operatorname{resp}_{j \leftarrow i} = \frac{\sigma_j^2 + \tfrac{1}{2}\sigma_{\text{soc}}^2}{\sigma_j^2 + \sigma_i^2 + \sigma_{\text{soc}}^2}$$
   $$R_{\text{soc}, i} = \frac{1}{Z_0}\sum_{j \neq i} K(d_{ij})\,W_{ji}\,\operatorname{resp}_{j \leftarrow i}\,\big(0.25 + 0.75\,\text{authFrac}\big), \qquad R_i = \tanh\!\big(1.55\,R_{\text{soc}, i} + 0.85\,e_i\big)$$
   $$E_i = A_{\text{aim}, i} \cdot R_i \in [0, 1]$$
   Notice the exact limits of $\operatorname{resp}_{j \leftarrow i}$: in skeptical egalitarian flocks ($\sigma_{\text{soc}}^2 \gg \sigma^2$), every peer has symmetric `0.50` mutual responsiveness; in credulous hierarchies ($\sigma_{\text{soc}}^2 \to 0$), $\operatorname{resp}_{j \leftarrow i}$ reduces to exact Kalman gain $\frac{\sigma_j^2}{\sigma_j^2 + \sigma_i^2}$ — giving leaders high $E_i$ while draining conforming followers' $E_i$.

   This derives **both sides of the viable entropy/empowerment band** from one quantity:
   - **Upper entropy ceiling (chaos):** high $\sigma_i^2 \implies A_{\text{aim}, i} \downarrow \implies$ stronger cohesion pull $C_{0,\text{eff}}$ draws lost agents toward coherent groups.
   - **Lower responsiveness floor (boredom / suffocation):** low $R_i$ inside an over-sheltered conforming core drops $E_i$ below an agent's individualized vitality floor $E_{\min, i}$, triggering suffocation drive $\max(0, E_{\min, i} - E_i)$ that pushes curious agents toward the rim while lowering passive followers' cruise mobilization $v_{\text{pref}, i}$ (**natural cult freeze with zero `hierFreeze` rule!**).

3. **Generalized-Coordinates Kinetic Flocking inside $F_i$:**  
   Adding self-propulsion and trusted velocity alignment directly inside $F_i$:
   $$F_{\text{kin}, i} = \frac{\kappa_v}{4}\big(\|\mathbf{v}_i\|^2 - v_{\text{pref}, i}^2\big)^2 + \frac{\gamma_{\text{align}}}{2 Z_0}\sum_{j \neq i} K(d_{ij})\,W_{ij}\,\|\mathbf{v}_i - \mathbf{v}_j\|^2$$
   with $\dot{\mathbf{v}}_i = -\mu_x\nabla_{\mathbf{x}_i} F_i - 1.15\,\nabla_{\mathbf{v}_i} F_i$ turns open groups into genuine cruising flocks (`vAln = 1.00`) while rigid conforming pyramids naturally decelerate to a slow crawl.

### 4.3 Exact Gradient Verification & 3-Pass Empirical Discovery Log

Verified against central finite differences ($\epsilon = 10^{-6}$) across **all 9 variable groups** $(\mathbf{b}_i, \mathbf{s}_i, \mathbf{x}_i, \mathbf{v}_i, W_{ij})$ in [reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts):

$$\max_{i, \text{var}} \left|\nabla_{\text{analytic}} F_i - \nabla_{\text{FD}} F_i\right| = 1.972 \times 10^{-10}$$

| Pass | Adjustment | Observation | Diagnosis |
|---|---|---|---|
| **Pass 1** | Raw Kalman responsiveness $\frac{\sigma_j^2}{\sigma_j^2 + \sigma_i^2 + \sigma_{\text{soc}}^2}$ + `igWeight = 4.2` on 1D $\frac{1}{2}\ln(\dots)$ | Inverted speeds (`Flock = 0.08` slower than `Cult = 0.28`), and `P5` failed to snap `outW` (`0.96`) under reality contradiction. | Large $\sigma_{\text{soc}}^2 = 2.2$ crushed egalitarian `socialAmp` to `0.009`; `igWeight = 4.2` clamped trust prior at `+5.5`, overpowering contradiction. |
| **Pass 2** | Exact symmetric-limit $\operatorname{resp}_{j \leftarrow i}$ + `authFrac` scaling | Speeds immediately inverted to true parity (`Flock = 0.29` vs `Hierarchy = 0.06` vs `Cult = 0.02`), and `leaderE = 0.77 >> followerE = 0.52`. | `igWeight = 4.2` still held `outW = 0.94` in `P5`, preventing clean Mask Snap. |
| **Pass 3** | Replaced $0.5\ln$ + `igWeight = 4.2` with exact 2D Gaussian $\operatorname{IG}_{2\text{D}} = 1.0\ln(\dots)$ (`igWeight = 1.0`) | **Full parity across all 6 regimes (`grad err = 1.97e-10`)**: flying flocks (`0.29`), 2D plurality (`3` flying clusters), flying binary tribes, natural hierarchy freeze (`0.06`), full Doubt → Mask (`0.37`) → Snap → Permanent Excommunication + free flight (`0.46`), and spontaneous rim/core vitality sorting (`0.34 vs 0.04`). | Natural 2D information units balance hierarchy formation (`hier = 0.62`) against reality-driven rupture without any arbitrary multiplier. |

![Level 1b Pass 3 Kalman + Empowerment + Living Flocks filmstrip](assets/level1b-kalman-empowerment-filmstrip.png)
*(Rows top-to-bottom: `P1 Living Flock`, `P2 2D Plurality`, `P3 Binary Tribes`, `P4 Kalman Hierarchy`, `P5 Cult Mask → Excommunication`, `P6 Vitality Exit`; short white needles = live velocity vectors; purple ring = active PIMO mask; gold ring = emergent apex; top-right inset = 2D Belief Space.)*

### 4.4 Level `1b` Pass 3 Quantitative Parity Table

| Experiment | Speed | Vel. Align | Empowerment (Lead / Fol) | Clusters | Isolated | Global Cons. | 2D Dim. | Hierarchy | Shelter–Cert. Corr. | Peak Mask |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `P1_Living_Flock` | **0.29** | **1.00** | `0.85 / 0.84` | 1 | 0 | 1.00 | 0.00 | 0.00 | `+0.97` | 0.00 |
| `P2_2D_Plurality` | **0.17** | **0.77** | `0.81 / 0.62` | **3** | 0 | 0.66 | 0.23 | 0.02 | `+0.89` | 0.01 |
| `P3_Binary_Tribes` | **0.20** | **1.00** | `0.78 / 0.72` | **4** | 0 | 0.47 | **0.00** | 0.01 | `+0.95` | 0.01 |
| `P4_Kalman_Hierarchy` | **0.06** | 0.81 | **`0.77 / 0.52`** | 1 | 0 | 1.00 | 0.00 | **0.62** | **`+0.99`** | 0.01 |
| `P5_Cult_Mask_Excomm` | 0.06 (cult) / **0.46** (`#2`) | 0.72 | `0.58 / 0.40` | 1 | **1** | 0.92 | 0.00 | 0.36 | **`+0.98`** | **0.37** |
| `P6_Vitality_Exit` | 0.07 | 0.92 | `0.71 / 0.49` | 1 | 0 | 1.00 | 0.00 | 0.54 | `+0.98` | 0.01 |

- **P5 Focal Agent `#2` Trace (Reality Patch ON `7.5s–12.0s`, OFF after `12.0s`):** Doubts (`sig2 = 0.50`) → masks (`mask = 0.37`) while peers recoil via exact $-\nabla_{\mathbf{x}} F$ → snaps honest (`outW: 0.52 → 0.00`, `inW: 0.29 → 0.00`) → shoots into open free flight (`sp = 0.46`, `dGrp = 1.85 → 1.22` permanently after patch OFF).
- **P6 Vitality Stratification:** High-curiosity agents ($E_{\min} > 0.45$, $n=10$) naturally settle on the open outer rim (`mean exposure = 0.34`), while low-novelty lifers ($E_{\min} < 0.22$, $n=4$) anchor deep inside the sheltered core (`mean exposure = 0.04`, `8.5×` difference).

### 4.5 Pass 4 — Spatial Reality Field $\mathbf{y}(\mathbf{x}, t)$, Personal Breathing Space & Live `1b` UI Switch

Live interactive comparison of `Level 1` vs. `1b` exposed two spatial artifacts in Pass 3: (1) a spatially uniform world $\mathbf{y}(t)$ gave $\nabla_{\mathbf{x}} F_{\text{world}} = 0$, leaving nothing in the environment to pull individuals out of clumps; and (2) monotonic Gaussian attraction + an artificial `0.62` responsiveness clamp kept even open flocks packed tight (`nn = 0.12`) and prevented high-agency agents from breaking out of clumps.

Adding three exact-gradient terms to [reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts) (`max |grad_analytic - grad_FD| = 2.228e-10` across all 9 coordinate groups):
1. **Spatially structured world field** $\mathbf{y}(\mathbf{x}, t) = A_{\text{env}} R(\omega t)\,\mathbf{x}/\sqrt{\|\mathbf{x}\|^2 + r_{\text{env}}^2}$ with exact spatial Jacobian inside $-\nabla_{\mathbf{x}} F_{\text{world}}$, pulling exposed agents toward environmental regions matching their beliefs.
2. **Soft personal breathing space** ($d_{\text{space}} = 0.27$, $k_{\text{space}} = 16$) inside $F_i$, keeping open `Flock`/`Flat`/`Plurality`/`Tribes` airy (`nn = 0.21–0.24`, `spread = 0.41–0.77`) while high-cohesion `Pyramid`/`Cult` regimes still huddle tight (`nn = 0.14`, `spread = 0.25`).
3. **Uncapped agency-deficit breakout drive** when $E_i < E_{\min, i}$ inside shelter, mobilizing cruise speed so agents with strong agency needs shatter clumps and disperse into matching niches (`spread = 0.80`, `mean exposure = 0.60`).

![Level 1b Pass 4 spatial world field and agency breakout filmstrip](assets/level1b-spatial-world-filmstrip.png)
*(Rows top-to-bottom: `1_Flock`, `2_Flat_World`, `3_Plurality`, `4_Tribes`, `5_Pyramid`, `6_Cult_Expose`, `7_Vitality_Spread`, `8_Max_Agency_Need` over `t = 2, 6, 11, 16–18s`.)*

Wired live into Spirit Realm as a top-bar **`Level 1 | 1b | Level 2`** switch ([Level1bCanvas.tsx](../../spirit-realm/src/components/Level1bCanvas.tsx), [Level1bSidebar.tsx](../../spirit-realm/src/components/Level1bSidebar.tsx), [Level1bInspector.tsx](../../spirit-realm/src/components/Level1bInspector.tsx)).

---

## 5. Step B — Level 2: How Higher-Level Agents Establish & Survive (Initial Prototype)

### 5.1 Mathematical Criteria for a Genuine Level-2 Agent

A cluster of micro-agents is merely a transient crowd unless it satisfies three measurable criteria:

1. **Structural Markov Blanket Partition:** Core agents ($\mu^{(2)}$, low exposure, high internal trust) are shielded from external reality niches ($\eta^{(2)}$) by a boundary layer ($o^{(2)}, a^{(2)}$) of rim agents.
2. **Ship-of-Theseus Persistence (Turnover Survival):** Under continuous member departure and naïve newcomer arrival, the collective preserves its identity and norms across **$\ge 100\%$ replacement of its original founders**.
3. **Internalized Control Policy ("No God Dials"):** Rather than global sliders, each agent $i$ carries an evolvable/heritable local norm vector:
   $$\theta_i = (\text{sensitivity}_i,\; \text{deference}_i,\; \text{conformity}_i,\; \text{rootedness}_i,\; \text{ritualPull}_i,\; \text{openness}_i) \in [0, 1]^6$$
   inherited slowly from trusted mentors (weighted by $K(d_{ij}) W_{ij}$ and mentor certainty). Periodic **ritual pulses** (`ritualPull`) act as a homeostatic maintenance mechanism — transiently increasing cohesion, lowering attendee $\sigma^2$, and re-anchoring slow identity priors $\mathbf{b}_{0,i}$ toward trusted core speech.

### 5.2 Preliminary Headless Evaluation (`level2Engine.ts`, Pass 1)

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

### 5.3 Level 2 Pass 2 — Fixing Norm Dilution & Corner-Hugging

Applying our two Pass-1 diagnoses directly in [level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts):
1. **$\sigma_i^2$-gated cultural plasticity + veteran-weighted transmission:** Newcomers ($\sigma^2 \approx 0.75$) adopt norms rapidly ($\propto \sigma_i^{3}$), weighted by mentor precision $1 / (0.04 + \sigma_j^2)$, while entrenched low-$\sigma^2$ veterans ($\sigma^2 < 0.06$) have zero plasticity.
2. **Elliptical open habitat basin + empirical viability stress:** Eliminates the four-corner wall traps and adds a volatility-scaled reality-drift stress term so adaptive open groups and ritualized high-control groups compete in the open arena.

![Level 2 Pass 2 open-arena phenotype divergence filmstrip](assets/level2-pass2-filmstrip.png)

**Pass 2 Results (`Balanced_World`, `vol=0.40`, `t = 60s`, 139 total member turnovers):**
- **Collective #2** (*Ritualized high-control group*): `n = 21` (`11` core, `10` boundary), `age = 59.9s`, **`0/15` founders left**, **`2.67×` turnover**, `ins = 0.76`, `stab = 0.89`, `hier = 1.00` — evolved norms: **`sens 67% · def 76% · conf 66% · rit 73% · open 33%`**.
- **Collective #3** (*Adaptive open group*): `n = 12` (`3` core, `9` boundary), `age = 59.2s`, **`0/16` founders left**, **`4.58×` turnover**, `stab = 0.93` — evolved norms: **`sens 41% · def 34% · conf 38% · rit 33% · open 65%`**.

Two distinct cultural phenotypes (`30–42` percentage points apart on deference, ritual cadence, and world openness) now coexist in the open arena and **preserve their evolved cultural DNA across 267%–458% total member replacement with zero original founders left**.

### 5.4 Honest Critique & Next Causal Reduction for Level 2

1. **Drop Grafted-On ALife Dials (`Member turnover`, `Cultural drift`):** In this initial prototype, member replacement used explicit biological aging/respawn and norm evolution used random mutation. Under our causal-reduction discipline, both should instead be derived from **Level `1b`'s unified flying-flock + empowerment physics**: turnover emerging from curiosity/suffocation exits & outer-rim recruitment, and collective persistence emerging from precision-weighted niche maintenance — without artificial lifespan timers or mutation knobs.
2. **Living Flocks at Level 2:** Rebuilding Level 2 on top of `reducedEngine.ts`'s generalized-coordinates velocity kinetics ensures open egalitarian collectives fly as genuine flocks while rigid high-control groups naturally slow and crystallize.
3. **Stronger Calm vs. Stormy Extinction Asymmetry:** Coupling collective survival to empirical niche tracking and empowerment viability.
4. **Statistical Conditional Mutual Information Blanket Test:** Measure empirical $I(\bar{\mathbf{b}}_{\text{core}};\, \mathbf{y}_{\text{world}} \mid \bar{\mathbf{b}}_{\text{boundary}})$ over sliding time windows alongside geometric exposure insulation.

---

## 6. UI & Tutorial Roadmap (When Ready)

1. **Level 1 / Level 2 Mode Switch in Spirit Realm UI:**
   - Keep Level 1 (`Flat` / `Model`) for hands-on learning with the dials (plus an opt-in "Individual variety" spread as a Stage-2 exploration control).
   - Add a **Level 2** mode with only macro-world controls (`Environmental volatility`, `Member turnover`, `Mutation`), a live **Higher-Level Agents** roster listing every establishing/thriving/fading collective, and a selectable **Collective Inspector** showing Core ($\mu^{(2)}$) vs. Boundary ($o^{(2)}, a^{(2)}$) highlights on the canvas, Ship-of-Theseus turnover counter, evolved norm profile, blanket insulation vs. member masking strain, and live history sparklines.
2. **Tutorial Arc (Later):**
   - Act I: Minimal single-equation Active Inference loop (showing how one $F_i$ produces flocking, plurality, tribes, hierarchy, masking, and excommunication).
   - Act II: Removing the "God dials" — watching collectives establish, internalize norms, and survive founder turnover in Level 2.
