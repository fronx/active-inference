# Taking Care of What You Care About: Expanding the Action Space for Agents & Collectives

**Date:** 2026-12-12  
**Status:** Research Design Note (next causal reduction for Level `1b` / rebuilt Level `2`)  
**Companion Docs:** [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md) · [literature-review.md](literature-review.md)

---

## 1. The Core Bottleneck: A Read-Only World

Across Level `1a` (`fieldEngine.ts`), Level `1b` (`reducedEngine.ts`), and our initial Level `2` prototype (`level2Engine.ts`), agents currently have only three degrees of freedom:

1. **Perception** ($\dot{\mathbf{b}}_i$): update private beliefs to match observations.
2. **Speech** ($\dot{\mathbf{s}}_i$): adjust public expression to match peers or private belief.
3. **Locomotion** ($\dot{\mathbf{x}}_i, \dot{\mathbf{v}}_i$): move toward agreeing peers / matching regions or away from contradicting signals.

**What is missing:** *No agent and no collective can actually change the external world.* The spatial reality field $\mathbf{y}(\mathbf{x}, t)$ is read-only. That single omission causes four symptoms we observed directly in the simulator:

- **Organizations have nothing to be *about*:** Aside from agreeing on an arbitrary color vector and shielding themselves from change, collectives have no external stakes, projects, or shared problems to care for.
- **Crude empowerment trade-off:** In `1b`, an individual's agency could only come from either dominating followers' beliefs (leader $R_{\text{soc}}$) or leaving the group to stand alone on the rim ($e_i \to 1$). There is no mechanism explaining why **capable, high-agency individuals willingly invest their cognition in an organization** — because the organization gives them an environment to act in, influence, meaning, and hard problems worth solving together.
- **Over-simplified caricature of cults as mere "dark rooms":** Real high-control and evangelical groups rarely hold capable people solely through passive numbness. They capture agency by channeling members into an active, responsive social mission (attracting uncertain outsiders, retaining wavering insiders, climbing tiers) while keeping top-level axioms untouchable.
- **Grafted Level-2 dials:** In our first Level `2` prototype, member turnover and cultural evolution had to be imposed with artificial aging/respawn and mutation dials because collectives weren't actually *doing* anything to sustain themselves or keep members within their viable range.

---

## 2. Core Principle: Agency as Reducing Uncertainty Over What You Care About

> **"Taking care of what you care about — that's agency."**

In Active Inference, living systems do not minimize raw sensory entropy indiscriminately (which leads to the Dark Room trap). Instead, they act to **keep specific states they care about inside their viable range** — reducing expected divergence and uncertainty about the conditions that matter for their persistence and flourishing:

- **Too much entropy / chaos (alone or uncoordinated):** Effort dissipates; the things you care about drift away faster than you can steer them $\implies$ high uncertainty over viable states $\implies$ strong incentive to coordinate with others.
- **Too little responsiveness (frozen / over-constrained / solved):** Your actions no longer make a difference to anything that matters $\implies$ boredom, alienation, apathy $\implies$ incentive to seek a more responsive niche or break free.
- **The viable agency band ("differential amplification"):** Joining a coherent collective reduces the noise of your options space *and* amplifies the leverage of your actions on a stubborn world — turning personal cognitive investment into visible, sustained effect on what you care about.

To model this without hand-coding organizational types, we expand the agents' **action space** from passive locomotion/speech to **active niche construction on a mutable environment** (plus active control over sensory exposure).

---

## 3. One Uniform Loop, One Physical Asymmetry, Zero Hardcoded Modes

We do **not** hardcode "healthy craft collectives" versus "evangelical cults" versus "bunker cults." Instead, every agent runs the **exact same variational + agency loop** inside an environment containing **two naturally distinct mutable substrates**:

### Substrate A — Stubborn External World Projects / Commons ($\mathbf{z}_m$)

Place localized mutable world states $\mathbf{z}_m(t) \in \mathbb{R}^2$ (problems, commons, craft projects, material resources) at positions $\mathbf{p}_m$ in the arena (stationary or slowly drifting — eliminating the artificial rotating color wheel). Each $\mathbf{z}_m$ obeys simple entropic physics:

$$\dot{\mathbf{z}}_m = -\lambda_{\text{decay}}\big(\mathbf{z}_m - \mathbf{z}_{m,\text{env}}(t)\big) + \sum_{i=1}^{N} \eta_w\, K_m(\mathbf{x}_i)\, e_i\, A_{\text{aim}, i}\, \mathbf{u}_{i \to m}$$

where agent $i$'s world-shaping action $\mathbf{u}_{i \to m}$ pushes $\mathbf{z}_m$ toward agent $i$'s care/goal state $\mathbf{b}_i$ (or $\mathbf{g}_i$). Three physical facts immediately define non-social reality:

1. **Entropy / drift ($\lambda_{\text{decay}}$):** Left untended, $\mathbf{z}_m$ decays back toward background disorder $\mathbf{z}_{m,\text{env}}(t)$.
2. **Stubbornness against solo effort (why collectives exist):** $\lambda_{\text{decay}}$ is large enough that one lone agent pushing $\mathbf{z}_m$ barely moves it (say 10–15% against entropy), whereas 4–8 aligned, exposed agents overcome $\lambda_{\text{decay}}$ and hold $\mathbf{z}_m$ stably inside their shared preferred viable region — producing **genuine differential amplification** and a real drop in Free Energy $F_{\text{world}, i} = \frac{1}{2}\Pi_w e_i K_m(\mathbf{x}_i)\|\mathbf{b}_i - \mathbf{z}_m\|^2$.
3. **Indifference to dogma:** $\mathbf{z}_m$ does **not** respond to subjective certainty ($\sigma_i^2 \to 0$). Hiding inside an insulated shelter ($e_i \to 0.04$) cuts your physical leverage on $\mathbf{z}_m$ to zero; you can only take care of $\mathbf{z}_m$ by staying open to its real state and feedback.

### Substrate B — Mutable Other Minds ($\mathbf{b}_j$)

Other agents *are* already part of agent $i$'s mutable environment! Unlike stubborn external projects $\mathbf{z}_m$, uncertain minds **do** yield to confidence via the exact Kalman gain we already derived in Level `1b`:

$$\dot{\mathbf{b}}_j \propto K(d_{ij})\, W_{ji}\, \Pi_{\text{bms}}\, (\mathbf{s}_i - \mathbf{b}_j) \cdot \sigma_j^2, \qquad K_{j \leftarrow i} = \frac{\sigma_j^2}{\sigma_j^2 + \sigma_i^2 + \sigma_{\text{soc}}^2}$$

When agent $i$ achieves very low $\sigma_i^2$ (via sheltered peer confirmation / correlation neglect) and encounters an uncertain outsider ($\sigma_j^2 \gg \sigma_i^2$), $K_{j \leftarrow i} \to 1$: **moving an uncertain mind into agreement is far easier and faster than moving stubborn physical reality.**

### Unified Responsiveness & Active Spatial Pull ($\nabla_{\mathbf{x}} R_i$)

Every agent's experienced responsiveness $R_i$ simply combines how much **both** parts of its environment genuinely respond to its actions:

$$R_i(\mathbf{x}_i) = \tanh\!\Big(\underbrace{R_{\text{world}, i}(\mathbf{x}_i)}_{\text{actual leverage on } \mathbf{z}_m} \;+\; \underbrace{R_{\text{social}, i}(\mathbf{x}_i)}_{\text{actual leverage on other minds } \mathbf{b}_j}\Big)$$

$$E_i = A_{\text{aim}, i}(\sigma_i^2) \cdot R_i(\mathbf{x}_i)$$

Crucially, adding a **direct active-inference gradient toward higher responsiveness / viable-range control** ($-\nabla_{\mathbf{x}_i} F_{\text{agency}, i} \propto +\nabla_{\mathbf{x}_i} E_i$ when $E_i$ is below an agent's preferred agency level, or as part of Expected Free Energy $G(\pi)$) means agents don't merely drift passively: **they actively move toward places where their actions reduce uncertainty over what they care about.**

---

## 4. How Three Organizational Archetypes Bifurcate Automatically

From that single equation — with **zero** `if (cult)` or `if (craft)` branches — three completely different collective modes emerge purely from what responds in the environment:

| Emergent Organization | What It Cares About | How It Captures Capable Individuals | Failure / Exit Mode |
|---|---|---|---|
| **Craft / Mission Collective** *(world-directed niche construction)* | Keeping stubborn external projects $\mathbf{z}_m$ within a preferred viable state against entropy. | Coordinated peers overcome $\lambda_{\text{decay}}$ together, amplifying each member's real-world leverage $R_{\text{world}, i}$ while keeping exposure $e_i$ high enough to track error. | If internal conformity/bureaucracy insulates the group from $\mathbf{z}_m$ (or $\mathbf{z}_m$ becomes trivial/frozen), $R_{\text{world}, i}$ collapses and capable members leave or fork. |
| **Evangelical Cult** *(self-replicating social niche construction — special case of agency)* | **Seeing more of itself in the world:** attracting uncertain outsiders and keeping insiders from leaving. | Sheltered core drives $\sigma_i^2 \to 0$, giving huge Kalman leverage $K_{j \leftarrow i} \to 1$ over uncertain seekers. Approaching uncertain outsiders to convert them — and shepherding wavering insiders — yields immediate, intoxicating social agency $R_{\text{social}, i}$ *without* risking falsification by stubborn $\mathbf{z}_m$. | Runs hot while uncertain outsiders exist (or internal tier rungs supply local influence). Once the surrounding population saturates or grows skeptical ($\sigma_{\text{soc}}^2 \uparrow$), outreach stalls, the group collapses into internal policing, and capable members burn out or exit. |
| **Defensive / Bunker Cult** *(withdrawal & boundary defense)* | Preserving internal certainty and homogeneity against perceived hostile outsiders. | When outsiders are *equally certain* ($\sigma_j^2$ low) and opposing, convertibility $K_{j \leftarrow i} \to 0$ while Welsch disagreement clash $E_{\text{out}}\psi_{ij}$ is high — so the exact same spatial gradient flips from evangelical outreach to **shunning and physical retreat**. | Follower empowerment collapses into a true social dark room; high-agency minds escape to the rim or break out. |

Notice the key asymmetry in how **evangelical outreach** works without hardcoding:
- Certain agent $i$ + **uncertain outsider** $j$ ($\sigma_j^2 \gg \sigma_i^2$) $\implies$ high $K_{j \leftarrow i}$ $\implies$ $+\nabla_{\mathbf{x}_i} R_{\text{social}}$ **pulls $i$ toward $j$** to convert them!
- Certain agent $i$ + **certain opposing outsider** $j$ ($\sigma_j^2 \approx \sigma_i^2$, opposite $\mathbf{b}_j$) $\implies$ low $K_{j \leftarrow i}$, high $E_{\text{out}}\psi_{ij}$ $\implies$ $-\nabla_{\mathbf{x}_i} F$ **pushes $i$ away from $j$** (shunning / schism)!

---

## 5. Active Exposure & Removing Grafted Level-2 Dials

This action-space expansion also resolves our remaining open seams in both Level `1b` and Level `2`:

1. **From passive occlusion to active attention/exposure:** Alongside geometric horizon occlusion $e_{\text{geom}, i}$, each agent can hold a continuous sensory-gate action $g_i \in [0, 1]$ (opening attention to $\mathbf{z}_m$ and outsiders when pursuing epistemic/world agency, or closing attention when seeking calm/certainty) — making openness to external reality an *action* inside $F_i$ rather than purely accidental geometry.
2. **Zero grafted dials in Level 2:**
   - **Drop `Member turnover` (aging/respawn):** Individuals join a collective when it amplifies their ability to keep what they care about in its viable range, and depart when the collective stops matching their care, fails on $\mathbf{z}_m$, or crushes their agency below $E_{\min, i}$. (New uncommitted/uncertain agents can simply wander in from an open frontier pool, or departed agents re-enter the pool.)
   - **Drop `Cultural drift` (random mutation):** Collective norms and focus shift organically through real error feedback from $\mathbf{z}_m$, intake of outsiders, leadership turnover, and internal splits.
   - **Genuine Level-2 purpose:** A higher-level collective agent now *literally* senses two things — the state of the world projects $\mathbf{z}_m$ (or believer population) it cares about, and the alignment/engagement of its members — and acts through its members to keep itself and its care-targets viable.

---

## 6. Headless Verification & Falsification Plan (Next Experiment)

Before touching the Spirit Realm UI, we will build a clean headless prototype and require **five quantitative checks** (plus exact gradient verification `< 1e-6`):

1. **Solo vs. Coordinated World Leverage:** Verify that 1 solo agent barely shifts a stubborn project $\mathbf{z}_m$ against $\lambda_{\text{decay}}$, while 5–8 exposed, aligned agents stably hold $\mathbf{z}_m$ inside their viable target zone and gain higher $E_i$ than solo drifters.
2. **Spontaneous Craft Collective:** With skeptical peers ($\sigma_{\text{soc}}^2$ high) and responsive $\mathbf{z}_m$, agents organize around $\mathbf{z}_m$, keep high exposure $e_i$, and track slowly shifting $\mathbf{z}_{m,\text{env}}(t)$ — without spinning around an empty circle.
3. **Spontaneous Evangelical Outreach (Zero Hardcoded Mode):** With credulous peers ($\sigma_{\text{soc}}^2 \to 0$) and a pool of uncertain outsiders ($\sigma_j^2$ high), high-certainty rim agents spontaneously approach uncertain outsiders via $+\nabla_{\mathbf{x}} R_{\text{social}}$, flip them into the cult's belief, and sustain higher missionary empowerment — while *shunning* equally certain opposing outsiders.
4. **Saturation Burnout & Agency Exit:** When the pool of uncertain outsiders dries up (or outsiders become skeptical), verify that missionary empowerment drops, capable high-$E_{\min}$ members feel the agency collapse, and they break away toward real world projects $\mathbf{z}_m$.
5. **Reviewer-Proof Level-2 Diagnostics** (from [literature-review.md](literature-review.md)): Compute empirical Conditional Mutual Information $I(\bar{\mathbf{b}}_{\text{core}}; \mathbf{y}_{\text{world}} \mid \bar{\mathbf{b}}_{\text{boundary}})$, Ship-of-Theseus turnover across emergent departures/recruits, and Cross-Scale Empowerment Alignment (comparing collective persistence against individual member agency and empirical accuracy on $\mathbf{z}_m$).
