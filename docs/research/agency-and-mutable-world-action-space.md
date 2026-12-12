# Taking Care of What You Care About: Expanding the Action Space for Agents & Collectives

**Date:** 2026-12-12  
**Status:** Finalized Mathematical Specification (next causal reduction for Level `1b` / rebuilt Level `2`)  
**Companion Docs:** [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md) · [literature-review.md](literature-review.md)

---

## 1. The Core Bottleneck: A Read-Only World

Across Level `1a` ([fieldEngine.ts](../../spirit-realm/src/engine/fieldEngine.ts)), Level `1b` ([reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts)), and our initial Level `2` prototype ([level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts)), agents currently have only three degrees of freedom:

1. **Perception** ($\dot{\mathbf{b}}_i$): update private beliefs to match observations.
2. **Speech** ($\dot{\mathbf{s}}_i$): adjust public expression to match peers or private belief.
3. **Locomotion** ($\dot{\mathbf{x}}_i, \dot{\mathbf{v}}_i$): move toward agreeing peers / matching regions or away from contradicting signals.

**What is missing:** *No agent and no collective can actually change the external world.* The spatial reality field $\mathbf{y}(\mathbf{x}, t)$ is read-only — and Pass 4's stopgap rotating rainbow field (`reducedWorldField`) artificially glued physical compass coordinates $(x, y)$ onto belief directions $(b_x, b_y)$. That single read-only omission causes five structural limitations:

- **Organizations have nothing external to be *about*:** Aside from agreeing on an arbitrary stance and shielding themselves from change, collectives have no external stakes, projects, or shared domain to cultivate and sustain.
- **Conflated physical and belief spaces:** Interaction space $(x, y)$ should be *neutral a priori* (East does not inherently mean Red). Places should acquire belief-character organically through *who gathers there* and *what gets built there* (niche construction), not via a painted color wheel on the floor.
- **Crude empowerment trade-off:** In `1b`, individual agency came only from dominating followers' beliefs (leader $R_{\text{social}}$) or fleeing to stand alone on the rim ($e_i \to 1$). There was no account of why **autonomous solo craftspeople** can live contentedly tending small-scale personal work, *nor* why **capable, high-agency individuals willingly invest in an organization** to tackle stubborn shared problems beyond solo reach.
- **Over-simplified caricature of cults as mere "dark rooms":** Real high-control and evangelical groups rarely hold capable people purely through passive numbness. They capture agency by channeling members into an active, responsive social mission (converting uncertain outsiders, shepherding wavering insiders, expanding their "kingdom on earth") — and fail when rigid conformity forces workers to build what they no longer believe in, hollowing out their energy and effectiveness from within.
- **Grafted Level-2 dials:** In our first Level `2` prototype, member turnover and cultural evolution had to be imposed with artificial aging/respawn and mutation dials because collectives weren't actually *doing* anything to sustain themselves, leave durable stigmergic memory, or keep members within their viable agency band.

---

## 2. Core Principle: Agency as World-Making & Keeping What You Care About Viable

> **"Taking care of what you care about — that's agency."**  
> **To believe Green is to make the world in your sphere of influence more Green.**

In Active Inference (specifically variational niche construction; Constant et al. 2018), perception and action are two halves of the same variational loop: perception adjusts private belief $\mathbf{b}_i$ toward the world, while action shapes the world toward the enacted stance $\mathbf{s}_i$. Living systems do not minimize raw sensory entropy indiscriminately (the Dark Room trap); they act to **keep valued states inside their viable range**:

- **Too much entropy / unmanageable scale:** Effort dissipates; what you care about decays faster than you can steer it $\implies$ powerless alone on stubborn problems $\implies$ strong incentive to coordinate with aligned peers.
- **Too little responsiveness (over-crowded / frozen / already solved):** Your actions no longer make a marginal difference $\implies$ bureaucratic alienation or boredom $\implies$ incentive to move to an active frontier, a nimble team, or an autonomous solo niche.
- **Scale-matched autonomy vs. coordination:** Small, tractable goals should give a lone agent who values autonomy (perceiving conformity and following as costly) **full, satisfying agency on their own**. Larger, high-entropy challenges physically require coordinated teams — producing **differential amplification** that justifies modest coordination cost so long as the group stays authentic and responsive.
- **Wholeheartedness vs. hollowing out:** When conformity forces you to outwardly build what you privately no longer believe in ($\mathbf{s}_i \neq \mathbf{b}_i$), your effectiveness drops immediately (*your heart isn't in it*) and sustained inauthentic effort drains your physiological vitality (*hollowing out $\to$ depression/burnout*).

---

## 3. Mathematical Specification: One Scalar $F_i$, One Mutable World Field $\mathbf{z}(\mathbf{x}, t)$

We do **not** hardcode "solo craftspeople," "craft collectives," "evangelical movements," or "bunker cults." Every agent runs the **exact same variational + agency loop** inside an environment containing **two naturally distinct mutable substrates**: a continuous external world field $\mathbf{z}(\mathbf{x}, t)$ and other minds $\mathbf{b}_j$.

### 3.1 Textbook Markov Blanket Partition & Separation of Spaces

Physical interaction space $\mathbf{x}_i \in \mathbb{R}^2$ (proximity, neighborhoods, horizon occlusion) and semantic belief/world space $\mathbf{b}_i, \mathbf{s}_i, \mathbf{z}_g \in \mathbb{R}^2$ (origin $\mathbf{0}$ = unformed disorder/neutrality; isotropic conviction ring $\|\mathbf{b}_i\| \approx r_0 = 0.78$ = ordered stance/care with zero angular stiffness) are completely independent *a priori*.

Every agent $i \in \{1, \dots, N\}$ has a strict Markov-blanket partition:

| Blanket Layer | State Variables | Role |
|---|---|---|
| **Internal ($\mu_i$)** | Private belief/care $\mathbf{b}_i \in \mathbb{R}^2$, slow identity anchor $\mathbf{b}_{0,i} \in \mathbb{R}^2$, posterior variance $\sigma_i^2 \in [0.015, 0.90]$, physiological energy reserve $\varepsilon_i \in [0.12, 1.0]$ | What the agent privately believes/cares about, how certain it feels, and how much vitality it has available. |
| **Active Boundary ($a_i$)** | Unified outward expression/work $\mathbf{s}_i \in \mathbb{R}^2$, locomotion $(\mathbf{x}_i, \mathbf{v}_i) \in \mathbb{R}^4$, active sensory gate $g_i = \sigma(q_i) \in (0, 1)$ | What peers hear *and* what gets enacted onto the world field $\mathbf{z}$, where the agent moves, and how openly it attends to external reality. |
| **Sensory Boundary ($o_i$)** | Effective world exposure $e_{\text{eff}, i} = e_{\text{geom}, i} \cdot g_i$, pairwise trust posteriors $W_{ij} = \sigma(\ell_{ij}) \in (0, 1)$ | Gated observation of local world state $\mathbf{z}_g$ and nearby peers' public signals $\mathbf{s}_j$. |
| **External ($\eta$)** | Continuous mutable world field $\mathbf{z}(\mathbf{x}, t) \in \mathbb{R}^2$ and all other agents' internal states $\mathbf{b}_j$ | The two mutable substrates agent $i$ can sense and reshape. |

---

### 3.2 Substrate A — Continuous Mutable World Field $\mathbf{z}(\mathbf{x}, t)$

Discretize the arena (padded slightly beyond $R_{\text{arena}}$ so edge sums stay uniform) onto a lightweight spatial grid of cells $\{\mathbf{c}_g\}_{g \in \mathcal{G}}$ (e.g., $16 \times 16$ or $20 \times 20$) with cell area weight $w_A$ and smooth sphere-of-influence kernel:

$$K_w(\mathbf{x}_i - \mathbf{c}_g) = \exp\!\left(-\frac{\|\mathbf{x}_i - \mathbf{c}_g\|^2}{2 r_w^2}\right)$$

1. **Environmental baseline (Option C — Entropy + Local Grain, Decoupled from $(x, y)$):**
   Each cell $g$ decays at local stubbornness rate $\lambda_g = \lambda(\mathbf{c}_g) > 0$ toward a low-amplitude baseline $\mathbf{z}_{g,\text{env}}(t)$ with $\|\mathbf{z}_{g,\text{env}}\| \approx 0.30 \ll r_0 = 0.78$ and an arbitrary smooth local grain direction unrelated to $(x, y)$ (slowly drifting over time):
   - **No free ride:** Untended terrain always collapses back to radius `~0.30` (disordered/withered), well inside the `0.78` viable conviction ring.
   - **Real falsification & adaptation (~5× headwind):** Working *with* the local terrain grain bridges a gap of $0.78 - 0.30 = 0.48$ ($0.48^2 = 0.23$), whereas dogmatically pushing *against* it fights a gap of $0.78 + 0.30 = 1.08$ ($1.08^2 = 1.17$, $\approx 5.1\times$ the free-energy cost). When $\mathbf{z}_{g,\text{env}}(t)$ drifts, open craft collectives smoothly rotate their angle $\mathbf{b}_i$ (zero angular ring stiffness) to co-adapt, while rigid dogmatic groups slam into the headwind.
   - **Heterogeneous terrain scale $\lambda_g$:** Spatial variation across **soft personal-scale pockets** (small $\lambda_g \approx 0.25$, fully tractable by 1 autonomous agent) and **stubborn collective basins** (large $\lambda_g \approx 1.5$, requiring 5–8 coordinated exposed peers).

2. **Wholeheartedness, Energy, and Effective Work Coupling:**
   An agent acts on $\mathbf{z}_g$ in the direction of its public enacted expression $\mathbf{s}_i$, gated by both **wholeheartedness** $\text{auth}_i$ (heart in it) and **available energy** $\varepsilon_i$:
   $$\text{auth}_i = \exp\!\big(-c_{\text{mask}}\|\mathbf{s}_i - \mathbf{b}_i\|^2\big) \in (0, 1]$$
   $$c_{ig} = \eta_w\, K_w(\mathbf{x}_i - \mathbf{c}_g)\, e_{\text{eff}, i}\, A_{\text{aim}, i}\, \text{auth}_i\, \varepsilon_i$$
   Notice three immediate physical consequences:
   - **Indifference to dogma:** $\mathbf{z}_g$ ignores subjective certainty $\sigma_i^2 \to 0$; hiding inside an insulated shelter ($e_{\text{geom}, i} \to 0.04$) or closing your eyes ($g_i \to 0$) cuts physical leverage on $\mathbf{z}_g$ to zero.
   - **Half-heartedness on masking:** When $\mathbf{s}_i \neq \mathbf{b}_i$, effectiveness drops immediately via $\text{auth}_i \downarrow$.
   - **Burnout collapse:** Chronic hollowing drains $\varepsilon_i \downarrow$, eroding physical contribution further.

3. **Aligned Workforce, Cooperative Threshold, and Field Evolution:**
   Let $\hat{\mathbf{s}}_k = \mathbf{s}_k / \sqrt{\|\mathbf{s}_k\|^2 + \delta_s^2}$ be agent $k$'s smoothly normalized enacted direction, and define the **aligned local workforce** $\mathbf{J}_g$ and total work capacity $C_g$:
   $$\mathbf{J}_g = \sum_{k=1}^{N} c_{kg}\,\hat{\mathbf{s}}_k, \qquad C_g = \sum_{k=1}^{N} c_{kg}, \qquad \phi_g = \phi_{\min} + (1 - \phi_{\min})\frac{\|\mathbf{J}_g\|}{w_{0,g} + \|\mathbf{J}_g\|}$$
   with scale-matched threshold $w_{0,g} = \gamma_0\,\lambda_g$ and pioneer floor $\phi_{\min} \approx 0.15$. Then every cell evolves via:
   $$\dot{\mathbf{z}}_g = -\lambda_g\big(\mathbf{z}_g - \mathbf{z}_{g,\text{env}}(t)\big) + \phi_g \sum_{k=1}^{N} c_{kg}\big(\mathbf{s}_k - \mathbf{z}_g\big)$$
   Look at what using $\mathbf{J}_g$ achieves cleanly:
   - **Solo pocket ($\lambda_g = 0.25$):** 1 focused exposed agent already exceeds $w_{0,g}$ ($\phi_g \to 1$) and holds $\mathbf{z}_g$ vividly near $\mathbf{s}_i$.
   - **Stubborn basin ($\lambda_g = 1.5$):** 1 lone agent sits well below $w_{0,g}$ ($\phi_g \approx \phi_{\min}$) and barely dents $\mathbf{z}_g$; 5–8 aligned peers cross $w_{0,g}$ together ($\phi_g \to 1$) and hold $\mathbf{z}_g$ in their viable zone.
   - **Steady-state safe:** Once a team succeeds ($\mathbf{z}_g \approx \mathbf{s}_k$), $\mathbf{J}_g$ stays high — no collapse of $\phi_g$ upon success.
   - **Cross-purpose cancellation:** Opposing factions (Red vs. Cyan) pushing on the same cell cancel ($\|\mathbf{J}_g\| \to 0 \implies \phi_g \to \phi_{\min}$), dragging $\mathbf{z}_g$ into neutral mud.

4. **World Free Energy & Scale-Matched World Responsiveness ($\alpha_g(1 - \alpha_g)$):**
   Agent $i$'s world prediction error compares observed $\mathbf{z}_g$ against **private care** $\mathbf{b}_i$:
   $$F_{\text{world}, i} = \frac{1}{2}\Pi_w\, e_{\text{eff}, i} \sum_{g \in \mathcal{G}} w_A\, K_w(\mathbf{x}_i - \mathbf{c}_g)\,\|\mathbf{b}_i - \mathbf{z}_g\|^2$$
   Defining local controllability $\alpha_g = \dfrac{\phi_g C_g}{\lambda_g + \phi_g C_g} \in [0, 1)$ and smooth private-care alignment with the cell's net direction:
   $$u_{ig} = \frac{\langle \hat{\mathbf{b}}_i,\, \mathbf{J}_g \rangle}{\sqrt{\|\mathbf{J}_g\|^2 + \delta_J^2}}, \qquad \text{align}_{ig} = \frac{u_{ig} + \sqrt{u_{ig}^2 + \epsilon_a^2}}{2} \in (0, 1]$$
   agent $i$'s world responsiveness is:
   $$R_{\text{world}, i}(\mathbf{x}_i, g_i) = \gamma_w \sum_{g \in \mathcal{G}} w_A\, \phi_g\, c_{ig}\, \text{align}_{ig}\, \underbrace{\alpha_g(1 - \alpha_g)}_{\text{peaks at }\phi_g C_g = \lambda_g}\, \lambda_g^{\gamma_\lambda}$$
   *(with mild scale exponent $\gamma_\lambda \in [0, 0.2]$)*. Because $\alpha_g(1 - \alpha_g)$ requires *both* realized viability ($\alpha_g > 0$) *and* marginal non-redundancy ($1 - \alpha_g > 0$):
   - **1 solo agent on a small pocket** ($\lambda_g \approx 0.25$) hits the peak directly — full, satisfying solo agency with zero coordination cost.
   - **6 agents crowding a small pocket** oversaturate $\alpha_g \to 1$ ($1 - \alpha_g \downarrow$) and occlude each other ($e_{\text{geom}} \downarrow$) $\implies$ crowds naturally stay off solo niches.
   - **1 lone agent on a stubborn basin** ($\lambda_g \approx 1.5$) gets $\alpha_g \to 0, \phi_g \to \phi_{\min}$ $\implies$ powerless alone.
   - **5–8 aligned peers on a stubborn basin** hit the peak right at $\phi_g C_g \approx \lambda_g$ (**genuine differential amplification**).
   - **20 agents bloating a basin** collapse $1 - \alpha_g \to 0$ and $e_{\text{geom}} \downarrow$ (**bureaucratic alienation**), while the **unclaimed frontier edge** sits right at the peak of $\alpha_g(1 - \alpha_g)$ (**automatic frontier expansion**).
   - **Frozen / already-solved terrain ($\lambda_g \to 0$)** yields $1 - \alpha_g = 0 \implies R_{\text{world}} = 0$ (**boredom when solved**).

---

### 3.3 Substrate B — Mutable Other Minds ($\mathbf{b}_j$) & Per-Agent Skepticism

Other agents are already part of agent $i$'s mutable environment via Level `1b`'s exact 2D Gaussian Information Gain and Kalman update — upgraded so **epistemic skepticism $\sigma_{\text{soc}, j}^2$ is per-agent** (measuring how much listener $j$ trusts unverified social certainty):

$$\operatorname{IG}_{2\text{D}}(i \leftarrow j) = \ln\!\left(1 + \frac{\sigma_i^2}{\sigma_j^2 + \sigma_{\text{soc}, i}^2}\right), \qquad \operatorname{resp}_{j \leftarrow i} = \frac{\sigma_j^2 + \tfrac{1}{2}\sigma_{\text{soc}, j}^2}{\sigma_j^2 + \sigma_i^2 + \sigma_{\text{soc}, j}^2}$$

$$R_{\text{social}, i}(\mathbf{x}_i) = \frac{1}{Z_0}\sum_{j \neq i} K(d_{ij})\, W_{ji}\, \operatorname{resp}_{j \leftarrow i}\, \text{auth}_i$$

Crucially, for a sheltered rim believer ($\sigma_i^2 \approx 0.07$) looking inward at an apex core ($\sigma_k^2 \approx 0.015$), $W_{ki}\operatorname{resp}_{k \leftarrow i} \approx 0.03$; looking outward at an uncertain outsider ($\sigma_j^2 \approx 0.75$), $W_{ji}\operatorname{resp}_{j \leftarrow i} \approx 0.82$ (**~27× gradient** pulling rim believers toward uncertain seekers!). Looking at a **certain opposing outsider** ($\sigma_j^2 \approx 0.02$, opposite $\mathbf{b}_j$), $W_{ji} \to 0$, so the social-responsiveness pull vanishes and Welsch clash $(1 - W_{ij})E_{\text{out}}\psi_{ij} > 0$ flips the force to **automatic shunning**.

---

### 3.4 Complete Scalar Variational Functional $F_i$ & Active Sensory Gate $g_i$

Combining both substrates into unified responsiveness and empowerment:

$$R_i(\mathbf{x}_i, g_i) = \tanh\!\Big(R_{\text{world}, i}(\mathbf{x}_i, g_i) + w_{\text{soc}}\, R_{\text{social}, i}(\mathbf{x}_i)\Big), \qquad E_i(\mathbf{x}_i, g_i) = A_{\text{aim}, i}(\sigma_i^2) \cdot R_i(\mathbf{x}_i, g_i)$$

with $A_{\text{aim}, i} = 1 / (1 + \sigma_i^2 / \sigma_{\text{ref}}^2)$. Putting a **viable-band quadratic agency deficit** and **active sensory gate prior** directly inside $F_i$:

$$F_{\text{agency}, i} = \frac{1}{2}\kappa_E\, \big[\max\!\big(0,\, E_{\text{pref}, i} - E_i(\mathbf{x}_i, g_i)\big)\big]^2, \qquad F_{\text{gate}, i} = \kappa_g\, \operatorname{KL}\!\big(g_i \,\|\, g_0\big)$$

gives the complete scalar objective per agent:

$$
\begin{aligned}
F_i(\mathbf{x}_i, \mathbf{v}_i, \mathbf{b}_i, \mathbf{s}_i, g_i, W_{i\cdot})
&= F_{\text{world}, i}(\mathbf{x}_i, \mathbf{b}_i, g_i)
 + F_{\text{agency}, i}(\mathbf{x}_i, \mathbf{b}_i, \mathbf{s}_i, g_i)
 + F_{\text{gate}, i}(g_i) \\
&\quad + \tfrac{1}{2}\Pi_{\text{self}, i}\|\mathbf{b}_i - \mathbf{b}_{0,i}\|^2
 + U_{\text{ring}}(\mathbf{b}_i) + U_{\text{bin}}(\mathbf{b}_i)
 + \tfrac{1}{2}\Pi_{\text{auth}, i}\|\mathbf{s}_i - \mathbf{b}_i\|^2 \\
&\quad + \tfrac{\kappa_v}{4}\big(\|\mathbf{v}_i\|^2 - v_{\text{pref}, i}^2\big)^2
 + U_{\text{space}}(\mathbf{x}_i) + U_{\text{body}}(\mathbf{x}_i) + U_{\text{arena}}(\mathbf{x}_i) \\
&\quad + \frac{1}{Z_0}\sum_{j \neq i}\Bigg[
   K(d_{ij})\Big(W_{ij} E_{ij}^{\text{in}} + (1 - W_{ij}) E_{\text{out}}\psi_{ij}\Big)
   + \operatorname{KL}\!\Big(W_{ij}\,\Big\|\,\pi_{\text{prior}}(\sigma_i^2, \sigma_j^2)\Big)
 \Bigg]
\end{aligned}
$$

Two key mathematical consequences of this formulation:

1. **Contentment inside the viable band:** Once an autonomous solo craftsperson (or satisfied Apex, or aligned craft builder) reaches $E_i \ge E_{\text{pref}, i}$, $F_{\text{agency}, i} = 0$ — they feel **content** with zero artificial pressure to chase extra power or join a bigger group. Whenever $E_i < E_{\text{pref}, i}$, $-\nabla_{\mathbf{x}_i} F_{\text{agency}, i} = +\kappa_E(E_{\text{pref}, i} - E_i)\nabla_{\mathbf{x}_i} E_i$ actively pulls them toward higher world or social leverage.
2. **Active openness vs. willful blindness from $\partial F_i / \partial g_i = 0$:**
   $$\underbrace{\sum_g \tfrac{1}{2}\Pi_w e_{\text{geom}, i} w_A K_w\|\mathbf{b}_i - \mathbf{z}_g\|^2}_{\text{pain of contradicting reality (pushes } g_i \downarrow\text{)}}
   \;-\; \underbrace{\kappa_E\max(0, E_{\text{pref}, i} - E_i)\frac{\partial E_i}{\partial g_i}}_{\text{agency gained by engaging } \mathbf{z}\text{ (pushes } g_i \uparrow\text{)}}
   \;+\; \kappa_g \ln\frac{g_i(1-g_0)}{(1-g_i)g_0} = 0$$
   - Responsive terrain + open team $\implies$ $g_i \to 1$ (**active empirical openness**).
   - Stubborn contradicting reality + easy social agency $R_{\text{social}}$ already satisfying $E_i$ $\implies$ $g_i \to 0$ (**active willful blindness**).
   - Social pool dries up $\implies$ $E_i$ falls below $E_{\text{pref}, i}$ $\implies$ $\partial E_i/\partial g_i$ wakes up $\implies$ **agents spontaneously open their eyes ($g_i \uparrow$) and turn toward $\mathbf{z}$!**

**Exact-Gradient Contract (for `< 1e-6` FD verification):** Within each substep's partial-derivative evaluation of $F_i$, slow physiological/macro fields ($e_{\text{geom}, i}, \sigma_i^2, \varepsilon_i$, incoming trust $W_{ji}$, and instantaneous cell traction factors $\phi_g, \alpha_g, \tilde{\mathbf{J}}_g$) are held fixed while all explicit dependence on $(\mathbf{x}_i, \mathbf{v}_i, \mathbf{b}_i, \mathbf{s}_i, g_i, W_{i\cdot})$ — including $K_w(\mathbf{x}_i - \mathbf{c}_g)$, $K(d_{ij})$, $g_i$, and $\text{auth}_i(\mathbf{b}_i, \mathbf{s}_i)$ inside $F_{\text{agency}, i}$ — is differentiated analytically. (Notice that differentiating $\text{auth}_i$ inside $F_{\text{agency}, i}$ also supplies an exact variational authenticity pull whenever masking crushes agency!) Also fix the minor Level `1b` suffocation-coefficient mismatch (`1.35/2.6` vs `0.95/1.45` in `reducedEngine.ts`) by replacing ad-hoc `suffRep` cleanly with the exact $F_{\text{agency}, i}$ gradients.

---

### 3.5 Slow Physiological Vitality / Burnout ($\varepsilon_i$) & Posterior Variance ($\sigma_i^2$)

1. **Available Energy / Vitality Reserve ($\varepsilon_i \in [0.12, 1.0]$):**
   Bridging our individual energy/depression model ([psychology.md](../../psychology.md)) directly into collective dynamics, $\varepsilon_i$ evolves on a slow physiological timescale:
   $$\dot{\varepsilon}_i = \underbrace{\rho_{\text{feed}}\, E_i\,(1 - \varepsilon_i)}_{\text{authentic agency feeds your soul}}
   \;-\; \underbrace{\rho_{\text{hollow}}\,(1 - \text{auth}_i)\,\varepsilon_i}_{\text{working against your beliefs hollows you out}}
   \;-\; \underbrace{\rho_{\text{starve}}\,\max(0,\, E_{\text{pref}, i} - E_i)\,\varepsilon_i}_{\text{chronic purposelessness / agency starvation}}$$
   - **Active cruising mobilization** scales directly with vitality: $v_{\text{pref}, i} \propto \varepsilon_i \cdot (\text{responsiveness / breakout})$.
   - **Spatial gradient mobility** retains a recovery floor $\mu_{x, i} = \mu_x (0.40 + 0.60\,\varepsilon_i)$, so burned-out PIMOs visibly slow into lethargic depressive compliance while still remaining able to physically escape and recover once a catalyst or reality shock snaps their mask ($\mathbf{s}_i \to \mathbf{b}_i$).

2. **Laplace Posterior Variance ($\sigma_i^2 \in [0.015, 0.90]$):**
   Updated identically to Level `1b`, replacing the fake rotating field error with the actual gated local world error:
   $$\text{worldErr}_i = \sum_{g \in \mathcal{G}} w_A\, K_w(\mathbf{x}_i - \mathbf{c}_g)\,\|\mathbf{b}_i - \mathbf{z}_g\|^2$$
   $$\text{vol}_i = v_0 + c_w\,\Pi_w\, e_{\text{eff}, i}^2\,(0.45 + 0.55\,\text{worldErr}_i) + c_s\,\text{socialMeanErr}_i, \qquad \text{prec}_i = p_0 + p_1 \frac{\sum_j K W_{ij}}{Z_0} + p_2 \frac{\sum_j K W_{ji}}{Z_0}$$
   $$\sigma_{i,\text{target}}^2 = \operatorname{clamp}\!\left(\frac{\text{vol}_i}{\text{prec}_i},\, 0.015,\, 0.90\right)$$
   Preserves the **Insulation Paradox**: huddling ($e_{\text{geom}} \downarrow$) or closing the sensory gate ($g_i \downarrow$) drives $\sigma_i^2 \to 0.015$ via correlation neglect, making the most isolated minds the most subjectively certain.

---

## 4. Emergent Actualization, Archetypes, Competition & Specialization

### 4.1 Measuring Actualization: Scope & Depth ("Kingdom of the Heavens on Earth")

For any agent or collective $C$ with mean belief $\bar{\mathbf{b}}_C$ (unit direction $\hat{\mathbf{b}}_C$), its real-world actualization on $\mathbf{z}(\mathbf{x}, t)$ is directly quantified by:

- **Scope:** Fraction of the arena brought into $C$'s viable neighborhood:
  $$\text{Scope}(C) = \frac{1}{|\mathcal{G}|}\sum_{g \in \mathcal{G}} \exp\!\left(-\frac{\|\mathbf{z}_g - \bar{\mathbf{b}}_C\|^2}{2\delta^2}\right)$$
- **Depth:** Mean realized alignment on $\mathbf{z}_g$ inside $C$'s footprint (cells where $C$ exerts active work):
  $$\text{Depth}(C) = \frac{\sum_{g} \omega_{C,g}\,\langle \mathbf{z}_g,\, \hat{\mathbf{b}}_C \rangle / r_0}{\sum_g \omega_{C,g}}$$
- **Net Actualization:** Total entropy-overcoming work sustained across the field, $\sum_g w_A \max\!\big(0, \langle \mathbf{z}_g - \mathbf{z}_{g,\text{env}},\, \hat{\mathbf{b}}_C \rangle\big)$.

### 4.2 Five Organizational Modes Bifurcating Automatically (Zero Hardcoded Branches)

| Emergent Mode | Internal State ($\sigma^2, \varepsilon, g$) | Real-World Depth & Scope on $\mathbf{z}$ | Core Mechanism & Failure / Exit Mode |
|---|---|---|---|
| **Autonomous Solo Craftsperson** | Moderate $\sigma^2$, high $\varepsilon \approx 1$, open $g \approx 1$ | **Small scope, genuine depth** on a soft low-$\lambda_g$ pocket | High autonomy cost ($\Pi_{\text{auth}}, \Pi_{\text{self}}, \sigma_{\text{soc}}^2$ high, $C_0$ low) makes following costly; solo pocket hits $\alpha_g(1-\alpha_g)$ peak cleanly and satisfies $E_i \ge E_{\text{pref}, i}$. |
| **Open Craft / Mission Collective** | Moderate $\sigma^2$, high $\varepsilon \approx 1$, open $g \to 1$ | **Broad scope, deep actualization** on stubborn high-$\lambda_g$ basins | Coordinated peers overcome $\lambda_g$ together, keep high exposure to track drifting $\mathbf{z}_{\text{env}}$, and expand along the $\alpha_g(1-\alpha_g)$ frontier. Alienates capable members if bureaucracy bloats ($1-\alpha_g \to 0$). |
| **Evangelical / Kingdom-Building Movement** | Low $\sigma^2$ in core, exposed frontier | **Expanding social & spatial scope** as converts paint $\mathbf{z}$ | High-certainty rim believers feel a ~27× Kalman pull $+\nabla_{\mathbf{x}} R_{\text{social}}$ toward uncertain outsiders, converting them and expanding the kingdom — until hitting either outsider saturation or the **Purity vs. Actualization Trade-Off**. |
| **Defensive / Bunker Cult** | Extreme $\sigma^2 \to 0.015$, low $g \to 0$ | **Near-zero depth & scope** (unanimous bright minds on grey ground) | Facing certain opposing outsiders ($\sigma_j^2$ low $\implies W_{ji} \to 0$), spatial force flips to Welsch shunning; huddling + closing $g_i$ preserves subjective peace at the cost of abandoning real-world leverage. |
| **Hollowed-Out Coercive Empire** | High $\sigma^2$-split, masked PIMOs, draining $\varepsilon_i \downarrow$ | **Eroding from the edges inward** as $\lambda_g$ reclaims territory | When rigid dogma clashes with stubborn terrain $\mathbf{z}_{\text{env}}$ and conformity forces masked labor ($\mathbf{s}_i \neq \mathbf{b}_i$), $\text{auth}_i \downarrow \implies \varepsilon_i \downarrow \implies C_g$ drops below $\lambda_g$; high-autonomy members exit early while trapped PIMOs burn out into depressive lethargy. |

### 4.3 Three First-Principles Consequences That Fall Out Automatically

1. **The Purity vs. Actualization Trade-Off:** Preserving pure unfalsified dogma ($\sigma_i^2 \to 0$) demands huddling ($e_{\text{geom}} \to 0.04$) and epistemic closure ($g_i \to 0$), which collapses real-world Depth & Scope on $\mathbf{z}$. Expanding a real "kingdom on earth" demands fanning out and opening $g_i \to 1$ — exposing frontier workers to stubborn $\mathbf{z}_{\text{env}}$, which either reforms the group into an adaptive craft collective or triggers core-vs-frontier masking, burnout ($\varepsilon_i \downarrow$), and schism.
2. **Competition (Territory & Mind-Share):** When opposing collectives expand until their spheres of influence overlap at border cells $\mathbf{c}_g$, their work vectors $\mathbf{J}_g$ cancel, dragging $\mathbf{z}_g$ toward grey mud and cutting $\phi_g$ and $R_{\text{world}}$ for the weaker or burned-out side — driving competitive exclusion, border capture, and competition over drifting uncommitted outsiders.
3. **Two-Scale Specialization:**
   - *Across collectives (niche partitioning):* Conflicting visions cancel on the same patch, so groups specialize into distinct regions of physical space, stubbornness scale ($\lambda_g$), and belief space matching local grain $\mathbf{z}_{g,\text{env}}$.
   - *Within collectives (emergent division of labor):* Without any role labels, geometry + $\sigma_i^2$ + $\alpha_g(1 - \alpha_g)$ split a growing collective into **Core Anchors** (low $e_{\text{geom}}$, low $\sigma^2$, stabilizing shared conviction), **Frontier Builders** (high $e_{\text{geom}}$, open $g_i \to 1$, pushed outward by peak $\alpha_g(1-\alpha_g)$ to expand $\mathbf{z}$), and **Boundary Scouts / Missionaries** (moderate $\sigma^2 \ll \sigma_{\text{outsider}}^2$, pulled outward by $+\nabla_{\mathbf{x}} R_{\text{social}}$ toward uncertain outsiders).

---

## 5. Removing Grafted Level-2 Dials & Stigmergic Persistence

Rebuilding Level `2` on this continuous-field engine resolves our remaining open seams in [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md) and [literature-review.md](literature-review.md):

1. **Drop grafted `Member turnover` (aging/respawn):** Individuals join a collective when it amplifies their ability to keep what they care about viable (or resolves overwhelming uncertainty), and depart organically when bureaucracy crowds them out, dogma clashes with $\mathbf{z}_{\text{env}}$, or masking drains their agency/vitality. Departed agents re-enter the open arena or claim solo niches, alongside uncommitted wanderers from an open frontier pool.
2. **Drop grafted `Cultural drift` (random mutation):** Collective norms and beliefs shift organically through real error feedback from $\mathbf{z}_{g,\text{env}}(t)$, recruit intake, leadership turnover, burnout erosion, and internal splits.
3. **Stigmergic Cultural Memory (Ship-of-Theseus Persistence):** Because the built world field $\mathbf{z}(\mathbf{x}, t)$ decays over finite timescale $1/\lambda_g$, **the environment itself stores institutional memory** across 100% member replacement — continuing to attract and socialize newcomers who enter the territory even after every founder has moved on.
4. **Genuine Level-2 Purpose:** A macro collective now literally senses both its external actualized domain $\mathbf{z}(\mathbf{x}, t)$ (or believer frontier) and member alignment/vitality, acting through its members to keep its niche viable.

---

## 6. Headless Verification & Falsification Plan (Next Experiment)

Before touching the Spirit Realm UI, we will build a clean headless engine and verify **seven quantitative checks** (with rendered filmstrips showing the live mutable field $\mathbf{z}(\mathbf{x}, t)$ underneath the agents):

0. **Exact Gradient Verification (`< 1e-6`):** Central finite-difference verification of $\nabla F_i$ across all coordinate groups $(\mathbf{x}_i, \mathbf{v}_i, \mathbf{b}_i, \mathbf{s}_i, g_i, W_{i\cdot})$ under the quasistatic contract in Section 3.4.
1. **Scale-Matched Solo vs. Collective Leverage & Crowding:** Verify that (a) 1 autonomous solo agent achieves full viable Depth and $E_i \ge E_{\text{pref}, i}$ ($\varepsilon_i \approx 1$) on a soft low-$\lambda_g$ pocket, (b) the same lone agent fails to move a stubborn high-$\lambda_g$ basin ($\alpha_g < 15\%$), (c) 5–8 aligned exposed peers hold the stubborn basin stably with high $E_i$, and (d) overcrowding 20 agents onto one basin drops individual $R_{\text{world}, i}$ and drives frontier expansion.
2. **Spontaneous Open Craft Collective & Adaptive Tracking:** With skeptical peers ($\sigma_{\text{soc}}^2$ high) and drifting local grain $\mathbf{z}_{g,\text{env}}(t)$ (no rotating floor color wheel), verify that agents open $g_i \to 1$, build high Depth & Scope, and smoothly co-adapt $\mathbf{b}_i$ as the grain shifts.
3. **Spontaneous Evangelical Outreach vs. Defensive Shunning:** With credulous peers ($\sigma_{\text{soc}}^2 \to 0$) and uncertain outsiders ($\sigma_j^2$ high), verify that rim believers spontaneously approach uncertain outsiders via $+\nabla_{\mathbf{x}} R_{\text{social}}$, convert them, and expand Scope on $\mathbf{z}$ — while *shunning* equally certain opposing outsiders via Welsch repulsion.
4. **Purity vs. Actualization, Hollowing Burnout ($\varepsilon_i \downarrow$), & Saturation Exit:** Verify that (a) an insulated bunker cult achieves $\sigma^2 \to 0.015$ with near-zero real-world Depth/Scope and closed $g_i \to 0$; (b) masked workers forced against private belief suffer immediate $\text{auth}_i \downarrow$ and slow $\varepsilon_i \downarrow$ (depressive burnout) causing entropy $\lambda_g$ to reclaim their kingdom's edges while early high-autonomy exiters recover $\varepsilon_i \to 1$ on solo/craft niches; and (c) when uncertain outsiders saturate or turn skeptical, high-$E_{\text{pref}}$ missionaries open $g_i \uparrow$ and redirect toward $\mathbf{z}$.
5. **Territorial Competition & Two-Scale Specialization:** Place two opposing collectives in a shared arena and verify border cancellation on $\mathbf{J}_g$, competitive territory shift in favor of the higher-energy/authentic collective, niche partitioning across terrain grains, and within-collective differentiation into Core Anchors, Frontier Builders, and Boundary Scouts.
6. **Reviewer-Proof Level-2 Diagnostics** (from [literature-review.md](literature-review.md)): Compute empirical Conditional Mutual Information $I(\bar{\mathbf{b}}_{\text{core}}; \mathbf{z}_{\text{ext}} \mid \bar{\mathbf{b}}_{\text{boundary}})$, stigmergic Ship-of-Theseus persistence across emergent departures/recruits (zero artificial aging/mutation dials), and Cross-Scale Empowerment Alignment (comparing collective Depth & Scope against mean member empowerment $E_i$ and vitality $\varepsilon_i$).
