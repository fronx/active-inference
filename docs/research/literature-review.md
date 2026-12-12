# Literature Review & Positioning Synthesis: Level `1b` (Causal Reduction) & Level `2` (Collective Persistence)

**Date:** 2026-12-12  
**Companion Research Log:** [minimal-soup-and-level2-emergence.md](minimal-soup-and-level2-emergence.md)  
**Engines Covered:** [reducedEngine.ts](../../spirit-realm/src/engine/reducedEngine.ts) (Level `1b`) · [minimalSoup.ts](../../spirit-realm/src/engine/minimalSoup.ts) (Step A) · [level2Engine.ts](../../spirit-realm/src/engine/level2Engine.ts) (Level `2`)

---

## 1. Key Prior Work for Direction 1 (Level `1b`: Individual-Level Causal Reduction)

### 1.1 Generalized-Coordinates Active Inference Flocking & Spatial Self-Organization

- **Heins, C., Millidge, B., Da Costa, L., Mann, R. P., Friston, K., & Couzin, I. D. (2024).** *"Collective behavior from surprise minimization."* *PNAS*, 121(5), e2320239121. DOI: `10.1073/pnas.2320239121` | `arXiv:2307.14804`.
  - **Achieved:** Models continuous-space animal collectives (schools/flocks) using generalized-coordinates active inference ($\tilde{\mathbf{x}}$ tracking position, velocity, acceleration) via gradient descent on variational free energy $F_i$. Recovers classical attraction–alignment–repulsion ("social forces"), milling, schooling, and adaptive perturbation sensitivity purely from prediction-error minimization.
  - **Limitations:** Purely kinematic/spatial — agents have no separate continuous ideological/belief manifold $\mathbf{b}_i$, no private-vs-public speech split ($\mathbf{b}_i$ vs. $\mathbf{s}_i$), no epistemic trust gating ($W_{ij}$), no hierarchy/deference, and no shunning or schism into antagonistic belief camps.
- **Friston, K., & Frith, C. (2015).** *"A duet for one."* *Consciousness and Cognition*, 36, 390–405. DOI: `10.1016/j.concog.2014.12.003`.
  - **Achieved:** Foundational generalized-coordinates active inference model of dyadic communication (birdsong): generalized synchrony emerges as two agents alternate listening and speaking via sensory attenuation.
  - **Limitations:** Dyadic, assumes pre-aligned shared generative models; no spatial dynamics, no selective trust collapse, no deception/masking.
- **Friston, K., Levin, M., Sengupta, B., & Pezzulo, G. (2015).** *"Knowing one's place: a free-energy approach to pattern regulation."* *J. R. Soc. Interface*, 12(105), 20141383. DOI: `10.1098/rsif.2014.1383`.
  - **Achieved:** Multi-agent generalized-coordinates active inference in morphogenesis — identical cells self-organize into differentiated spatial morphologies by inferring their role in a shared generative model.
  - **Limitations:** Assumes cooperative, identical genetic target morphologies; no epistemic disagreement, power asymmetry, or adversarial exclusion.
- **Kaufmann, R., Gupta, P., & Taylor, J. (2021).** *"An Active Inference Model of Collective Intelligence."* *Entropy*, 23(7), 830. DOI: `10.3390/e23070830` | `arXiv:2104.01066`.
  - **Achieved:** Demonstrates how adding Theory of Mind and goal alignment to discrete active inference agents improves system-level collective performance.
  - **Limitations:** Discrete state-space; treats alignment as an exogenous architectural upgrade rather than deriving hierarchy, polarization, or exclusion from a single continuous functional.
- **Friedman, D., Tschantz, A., Ramstead, M. J. D., Friston, K., & Constant, A. (2021).** *"Active Inferants: An Active Inference Framework for Ant Colony Behavior."* *Frontiers in Behavioral Neuroscience*, 15, 647732. DOI: `10.3389/fnbeh.2021.647732`.
  - **Achieved:** Extends active inference to stigmergic pheromone-mediated swarm foraging.
  - **Limitations:** Discrete grid-world foraging; no belief heterogeneity, status asymmetry, or preference falsification.

---

### 1.2 Epistemic Communities, Echo Chambers, Confirmation Bias & Social Precision in Active Inference

- **Albarracin, M., Demekas, D., Ramstead, M. J. D., & Heins, C. (2022).** *"Epistemic Communities under Active Inference."* *Entropy*, 24(4), 476. DOI: `10.3390/e24040476`.
  - **Achieved:** Closest active-inference precedent for echo chambers and polarization. Agents modeled as discrete POMDPs (`pymdp`-style) over binary "Ideas" choose whom to sample to maximize expected epistemic value; confirmation bias naturally drives selective attention, belief entrenchment, and network polarization.
  - **Limitations:** (1) Binary discrete belief state (no continuous 2D plurality or radial conviction); (2) fixed abstract social graph — no embodied 2D spatial motion, occlusion, or physical expulsion; (3) agents express their internal belief directly (no private-vs-expressed masking); (4) no precision-asymmetric hierarchy or empowerment dynamics.
- **Constant, A., Ramstead, M. J. D., Veissière, S. P. L., & Friston, K. J. (2019).** *"Regimes of Expectations: An Active Inference Model of Social Conformity and Human Decision Making."* *Frontiers in Psychology*, 10, 679. DOI: `10.3389/fpsyg.2019.00679`.
  - **Achieved:** Formalizes social conformity and epistemic deference as precision-weighted active inference over shared cultural expectations ("regimes of expectations"). Companion works: **Constant et al. (2018)** *"A variational approach to niche construction"* (*JRSI*, DOI: `10.1098/rsif.2017.0685`) and **Veissière, Constant, Ramstead, Friston, & Kirmayer (2020)** *"Thinking through other minds"* (*Behavioral and Brain Sciences*, DOI: `10.1017/S0140525X19001213`).
  - **Limitations:** Largely conceptual or single-agent decision-making models; does not derive multi-agent spatial schism, leader-follower asymmetries, or the decoupling of private truth from public speech.
- **Kastel, N., Hesp, C., Ridderinkhof, K. R., & Friston, K. J. (2023).** *"Small steps for mankind: Modeling the emergence of cumulative culture from joint active inference communication."* *Frontiers in Neurorobotics*, 16, 944986. DOI: `10.3389/fnbot.2022.944986`.
  - **Achieved:** Multi-agent discrete active inference simulation of bidirectional communication showing spontaneous sub-group segregation and cumulative cultural evolution.
  - **Limitations:** Discrete communication game; lacks continuous spatial geometry, shunning mechanics, and preference falsification.
- **Friston, K. J., Parr, T., Heins, C., Constant, A., Friedman, D., et al. (2024).** *"Federated inference and belief sharing."* *Neuroscience & Biobehavioral Reviews*, 156, 105500. DOI: `10.1016/j.neubiorev.2023.105500`.
  - **Achieved:** Formalizes distributed Bayesian belief sharing and Bayesian model reduction across communicating agents with shared generative structure.
  - **Limitations:** Focuses on benign/cooperative epistemic pooling rather than pathological insulation, coercion, masking, or institutional exploitation.

---

### 1.3 Bayesian Information Gain, Kalman Precision Weighting, Outlier Rejection & the "Insulation Paradox"

- **Exact Gaussian Information Gain & Kalman Influence:** Under isotropic $d$-dimensional Gaussian beliefs $\mathcal{N}(\boldsymbol{\mu}_i, \sigma_i^2 I_d)$ observing a peer signal with variance $\sigma_j^2 + \sigma_{\text{soc}}^2$, the exact Bayesian expected information gain (Lindley 1956; MacKay 1992) is $\operatorname{IG}_{d\text{D}}(i \leftarrow j) = \frac{d}{2}\ln\!\big(1 + \sigma_i^2 / (\sigma_j^2 + \sigma_{\text{soc}}^2)\big)$ (giving natural coefficient $1.0$ in $d=2$ dimensions, as implemented in Level `1b`), and the posterior mean update is the Kalman gain $\frac{\sigma_i^2}{\sigma_i^2 + \sigma_j^2 + \sigma_{\text{soc}}^2}$. Crucially, while $\ln(\sigma_i^2/\sigma_j^2)$ is unbounded negative when $\sigma_i^2 \ll \sigma_j^2$, exact $\operatorname{IG}(i \leftarrow j)$ is strictly non-negative and smoothly saturates toward $0$ for confident leaders observing uncertain followers — explaining why placing $\operatorname{IG}(i \leftarrow j) - \operatorname{IG}(j \leftarrow i)$ inside $\operatorname{KL}(W_{ij} \| \pi_{\text{prior}})$ avoids artificial repulsive forces while preserving epistemic asymmetry.
- **Rational Bayesian Polarization & Echo Chambers:**
  - **Jern, A., Chang, K.-M. K., & Kemp, C. (2014).** *"Belief polarization is not always irrational."* *Psychological Review*, 121(2), 206–224. DOI: `10.1037/a0035941`. (Shows exact Bayesian updating on shared evidence can polarize agents with different prior causal structures.)
  - **Madsen, J. K., Bailey, R. M., & Pilditch, T. D. (2018).** *"Large networks of rational agents form persistent echo chambers."* *Scientific Reports*, 8, 12391. DOI: `10.1038/s41598-018-25558-7`. (Shows rational Bayesian agents pruning discrepant neighbors form persistent echo chambers more readily as network size grows.)
- **Overconfidence & the "Insulation Paradox" (Correlation Neglect / Persuasion Bias):**
  - **DeMarzo, P. M., Vayanos, D., & Zwiebel, J. (2003).** *"Persuasion Bias, Social Influence, and Unidimensional Opinions."* *Quarterly Journal of Economics*, 118(3), 909–968. DOI: `10.1162/00335530360698469`.
  - **Enke, B., & Zimmermann, F. (2019).** *"Correlation Neglect in Belief Formation."* *Review of Economic Studies*, 86(1), 313–332. DOI: `10.1093/restud/rdx081`.
  - **Significance for our model:** These two landmark papers provide the formal Bayesian microfoundation for our **Insulation Paradox**: when insular agents treat repeated, mutually correlated confirmations from sheltered peers as independent signals, their subjective variance $\sigma_i^2$ collapses toward zero (epistemic overconfidence), making them *less* receptive to external reality precisely when they are most cut off from it.
  - **Nguyen, C. T. (2020).** *"Echo Chambers and Epistemic Bubbles."* *Episteme*, 17(2), 141–161. DOI: `10.1017/epi.2018.32`. Draws the crisp philosophical distinction between **epistemic bubbles** (omission/lack of exposure $\leftrightarrow$ our 2D geometric occlusion $e_i$) and **echo chambers** (active discrediting of outsiders $\leftrightarrow$ our trust cliff $W_{ij} \to 0$ and Welsch repulsion).
- **Bayesian Outlier Rejection & Welsch Loss as Smooth Bounded Confidence:**
  - **O'Hagan, A. (1979).** *"On Outlier Rejection Phenomena in Bayes Inference."* *JRSS Series B*, 41(3), 358–367. DOI: `10.1111/j.2517-6161.1979.tb01090.x`. Proves that heavy-tailed/mixture likelihoods produce asymptotic outlier rejection (influence $\to 0$ as discrepancy $\to \infty$).
  - **Barron, J. T. (2019).** *"A General and Adaptive Robust Loss Function."* *IEEE/CVF CVPR*, 4331–4339. DOI: `10.1109/CVPR.2019.00446`. Unifies M-estimators including the bounded redescending **Welsch (Leclerc) loss** $\psi(r) = 1 - \exp(-r^2/2c^2)$ as negative log-likelihoods.
  - **Limitation in opinion-dynamics literature:** Classical bounded-confidence models (Deffuant–Weisbuch, Hegselmann–Krause) impose a hard discontinuity ($\|b_i - b_j\| < \epsilon$). Differentiating a spatially-weighted Welsch mixture free energy with respect to physical position $\mathbf{x}_i$ to derive automatic sign-flipping spatial shunning/excommunication does not appear in prior bounded-confidence or active-inference literature.

---

### 1.4 Empowerment $I(A; S')$, Expected Free Energy $G(\pi)$, the Dark Room Trap & Viable Homeostatic Bands

- **Foundations of Empowerment:**
  - **Klyubin, A. S., Polani, D., & Nehaniv, C. L. (2008).** *"Keep Your Options Open: An Information-Based Driving Principle for Sensorimotor Systems."* *PLoS ONE*, 3(12), e4018. DOI: `10.1371/journal.pone.0004018`. Defines empowerment $\mathfrak{E} = \max_{p(a)} I(A; S')$ as sensorimotor channel capacity.
  - **Salge, C., Glackin, C., & Polani, D. (2014).** *"Empowerment — An Introduction."* In *Guided Self-Organization: Inception*, Springer, pp. 67–114 (`arXiv:1310.1863`).
- **Formal Links Between Empowerment & Expected Free Energy $G(\pi)$:**
  - **Biehl, M., Guckelsberger, C., Salge, C., Smith, S. C., & Polani, D. (2018).** *"Expanding the Active Inference Landscape: More Intrinsic Motivations in the Perception-Action Loop."* *Frontiers in Neurorobotics*, 12, 45. DOI: `10.3389/fnbot.2018.00045`. Shows empowerment and other intrinsic drives can replace or complement standard EFE inside active-inference perception–action loops.
  - **Hafner, D., Ortega, P. A., Ba, J., Parr, T., Friston, K., & Heess, N. (2020).** *"Action and Perception as Divergence Minimization."* `arXiv:2009.01791`. Unifies RL, EFE, information gain, and empowerment under a single joint KL-divergence objective.
  - **Millidge, B., Tschantz, A., & Buckley, C. L. (2021).** *"Whence the Expected Free Energy?"* *Neural Computation*, 33(2), 447–482. DOI: `10.1162/neco_a_01354`. Clarifies why continuous VFE agents without an explicit epistemic/empowerment term risk collapsing into static low-entropy attractors.
- **Multi-Agent / Relational Empowerment (Directly Relevant to Leader–Follower Asymmetry):**
  - **Guckelsberger, C., Salge, C., & Colton, S. (2016).** *"Intrinsically Motivated General Companion NPCs via Coupled Empowerment Maximisation."* *IEEE CIG*.
  - **Salge, C., & Polani, D. (2017).** *"Empowerment as Replacement for the Three Laws of Robotics."* *Frontiers in Robotics and AI*, 4, 25. DOI: `10.3389/frobt.2017.00025`. Introduces **Transfer Empowerment** (control one agent exerts over another's states) and preserving another agent's empowerment as an alignment principle.
  - **Guckelsberger, C., Salge, C., & Togelius, J. (2018).** *"New and Surprising Ways to be Mean: Adversarial NPCs with Coupled Empowerment Minimisation."* *IEEE CIG*. Demonstrates that minimizing a target's empowerment yields emergent cornering, coercion, and option-restriction — the exact information-theoretic signature of a high-control cult / authoritarian leader.
  - **Du, Y., Tiomkin, S., Kıcıman, E., Polani, D., Abbeel, P., & Dragan, A. (2020).** *"AvE: Assistance via Empowerment."* *NeurIPS 2020*. Operationalizes human-empowerment maximization for task-agnostic alignment.
- **The Dark Room Problem & Viable Homeostatic Bands:**
  - **Friston, K., Thornton, C., & Clark, A. (2012).** *"Free-energy minimization and the dark-room problem."* *Frontiers in Psychology*, 3, 130. DOI: `10.3389/fpsyg.2012.00130`.
  - **Sun, Z., & Firestone, C. (2020).** *"The Dark Room Problem."* *Trends in Cognitive Sciences*, 24(5), 346–348. DOI: `10.1016/j.tics.2020.02.006` — sharpest modern critique: pure surprise minimization predicts passive withdrawal unless ad-hoc priors are smuggled in. Replies: **Seth, Millidge, Buckley, & Tschantz (2020)** (*TiCS*, DOI: `10.1016/j.tics.2020.05.011`) and **Van de Cruys, Friston, & Clark (2020)** (*TiCS*, DOI: `10.1016/j.tics.2020.05.012`).
  - **Di Paolo, E. A. (2005).** *"Autopoiesis, adaptivity, teleology, agency."* *Phenomenology and the Cognitive Sciences*, 4, 429–452. DOI: `10.1007/s11097-005-9002-y`. Formalizes **adaptivity** via continuous gradients relative to an organism's **viable homeostatic band** (neither catastrophic chaos nor dead equilibrium).
  - **Limitation:** None of these papers couple individualized empowerment/homeostatic-band drives with continuous active-inference social flocking to study **leader-vs-follower empowerment asymmetry** (where a leader's empowerment *rises* via social control while followers' empowerment *collapses* into a low-entropy "cult dark room," motivating dissent and rim/exit stratification).

---

### 1.5 Preference Falsification, Pluralistic Ignorance & Masking

- **Kuran, T. (1995).** *Private Truths, Public Lies: The Social Consequences of Preference Falsification.* Harvard University Press (and Kuran 1989/1991 on unpredictable revolutionary cascades). Foundational theory separating private preference from public expression under reputational pressure.
- **Centola, D., Willer, R., & Macy, M. (2005).** *"The Emperor's Dilemma: A Computational Model of Self-Enforcing Norms."* *American Journal of Sociology*, 110(4), 1009–1040. DOI: `10.1086/427321` (and **Willer, Kuwabara, & Macy 2009**, *AJS*). Agent-based lattice model showing how "true believers" force insincere conformists to enforce unpopular norms on others.
- **Ye, M., Qin, Y., Govaert, A., Anderson, B. D. O., & Cao, M. (2019).** *"An influence network model to study discrepancies in expressed and private opinions."* *Automatica*, 107, 371–381. DOI: `10.1016/j.automatica.2019.05.059`. Extends Friedkin–Johnsen to coupled private ($y_i$) and expressed ($\hat{y}_i$) opinions in linear control-theoretic networks.
  - **Limitations:** Linear fixed weights, no spatial embodiment, no uncertainty/precision dynamics ($\sigma_i^2$), no discontinuous trust collapse / mask-snap, and no expulsion.
- **Kaaronen, R. O. (2018).** *"A Theory of Predictive Dissonance: Predictive Processing Presents a New Take on Cognitive Dissonance."* *Frontiers in Psychology*, 9, 2218. DOI: `10.3389/fpsyg.2018.02218`. Conceptual mapping of Festinger's dissonance reduction onto predictive processing (no mathematical multi-agent simulation).
- **Key Literature Gap:** No published Active Inference paper formally derives Kuran's preference falsification ($\mathbf{s}_i \neq \mathbf{b}_i$), transient POMI/PIMO trajectories, and discontinuous mask-snap $\to$ spatial excommunication cascades from a single variational free energy functional.

---

## 2. Key Prior Work & Mathematical Critiques for Direction 2 (Level `2`: Emergence & Persistence of Higher-Level Agents)

### 2.1 Nested Markov Blankets, Renormalization Group & Multiscale Competency

- **Kirchhoff, M., Parr, T., Palacios, E., Friston, K., & Kiverstein, J. (2018).** *"The Markov blankets of life: autonomy, active inference and the free energy principle."* *J. R. Soc. Interface*, 15(138), 20170792. DOI: `10.1098/rsif.2017.0792`. Articulates nested Markov blankets ("blankets of blankets") as the structural basis of multi-scale biological autonomy.
- **Ramstead, M. J. D., Badcock, P. B., & Friston, K. J. (2018).** *"Answering Schrödinger's question: A free-energy formulation."* *Physics of Life Reviews*, 24, 1–16. DOI: `10.1016/j.plrev.2017.09.001`. Proposes multiscale variational neuroethology spanning cells, organisms, and socio-cultural ensembles.
- **Palacios, E. R., Razi, A., Parr, T., Kirchhoff, M., & Friston, K. (2020).** *"On Markov blankets and hierarchical self-organisation."* *Journal of Theoretical Biology*, 486, 110089. DOI: `10.1016/j.jtbi.2019.110089`. Simulates coupled active-inference ensembles forming hierarchical (Level-2) Markov blankets where internal/blanket differentiation emerges from identical micro-units.
  - **Limitation:** Fixed micro-agent population — does **not** test Ship-of-Theseus member turnover, cultural norm inheritance, or Level-2 vs. Level-1 conflict/exploitation.
- **Friston, K. (2019)** (`arXiv:1906.10184`), **Friston et al. (2021)** (*Entropy*, DOI: `10.3390/e23091220`), **Friston et al. (2023)** (*Physics Reports*, DOI: `10.1016/j.physrep.2023.06.001`), and **Friston et al. (2023)** (*Physics of Life Reviews*, DOI: `10.1016/j.plrev.2023.08.016`). Formulate renormalization-group (RG) coarse-graining of coupled blanket states into slow macro-scale autonomous "particles" (moving from NESS density formulations to path-integral formulations partly in response to the critiques below).
- **Heins, C., Klein, B., Demekas, D., Aguilera, M., & Buckley, C. L. (2022).** *"Spin glass systems as collective active inference."* `arXiv:2207.06970`. Shows micro-level active inference agents can collectively map onto a macro-level spin-glass stationary distribution — *but* this equivalence is fragile to small perturbations in micro-level generative models.
- **Levin, M. (2019)** (*Frontiers in Psychology*, DOI: `10.3389/fpsyg.2019.02688`), **Levin, M. (2022)** (*TAME*, *Frontiers in Systems Neuroscience*, DOI: `10.3389/fnsys.2022.768201`), and **Fields, C., Friston, K., Glazebrook, J. F., & Levin, M. (2022)** (*Prog. Biophys. Mol. Biol.*, DOI: `10.1016/j.pbiomolbio.2022.05.006`). Introduces **multiscale competency** and the **cognitive light cone** (the spatiotemporal scale of goals an agent can pursue).

---

### 2.2 Mathematical & Conceptual Critiques of Naive Markov Blanket Identification (Critical Pitfalls)

Any rigorous Level-2 paper **must** engage directly with four landmark critiques:

1. **Bruineberg, J., Dołęga, K., Dewhurst, J., & Baltieri, M. (2022).** *"The Emperor's New Markov Blankets."* *Behavioral and Brain Sciences*, 45, e258. DOI: `10.1017/S0140525X21002351`.
   - **Pitfall:** Equivocation between **Pearl blankets** (instrumental statistical conditional independencies in a Bayesian network) and **Friston blankets** (realist physical boundaries conferring mind/agency). Drawing a spatial ring around a cluster does *not* justify metaphysical claims that the cluster "is a mind."
2. **Biehl, M., Pollock, F. A., & Kanai, R. (2021).** *"A Technical Critique of Some Parts of the Free Energy Principle."* *Entropy*, 23(3), 293. DOI: `10.3390/e23030293`.
   - **Pitfall:** Disproves Lemma 2.1 in Friston's NESS formulation and shows that conditional independence across a blanket does **not** generally induce a well-defined synchronization map $\sigma(\mu)$ turning internal trajectories into variational Bayesian inference over external states.
3. **Aguilera, M., Millidge, B., Tschantz, A., & Buckley, C. L. (2022).** *"How particular is the physics of the free energy principle?"* *Physics of Life Reviews*, 40, 24–50. DOI: `10.1016/j.plrev.2021.11.001` | `arXiv:2105.11203`.
   - **Pitfall:** Proves analytically in linear stochastic systems that **sparse dynamical coupling (e.g., geometric nearest-neighbor interaction) does NOT imply a statistical Markov blanket!** Non-equilibrium **solenoidal (rotational) flows** transmit statistical correlations right through a geometric boundary unless finely tuned constraints hold.
4. **Raja, V., Valluri, D., Baggs, E., Chemero, A., & Anderson, M. L. (2021).** *"The Markov blanket trick: On the scope of the free energy principle and active inference."* *Physics of Life Reviews*, 39, 49–72. DOI: `10.1016/j.plrev.2021.09.001`.
   - **Pitfall:** Warns against circularly attributing cognitive agency to arbitrary partitions without independent operational criteria of autonomy and sensorimotor control.

> **Direct Design Implication for our Level 2 Engine:** Geometric rim/core occlusion (`blanketInsulation`) is **sparse coupling**, *not* proof of a Friston blanket. Aguilera et al. (2022) and Bruineberg et al. (2022) make our planned **empirical Conditional Mutual Information test** $I(\bar{\mathbf{b}}_{\text{core}}; \mathbf{y}_{\text{world}} \mid \bar{\mathbf{b}}_{\text{boundary}})$ (and time-lagged information flow / causal emergence metrics) *essential* rather than optional — framing Level-2 blankets explicitly as **empirical, graded Pearl-style statistical screens**, never claiming Friston's NESS Lemma 2.1 holds automatically.

---

### 2.3 Ship-of-Theseus Turnover Persistence, Causal Emergence & Level-2 vs. Level-1 Alignment/Exploitation

- **Krakauer, D., Bertschinger, N., Olbrich, E., Flack, J. C., & Ay, N. (2020).** *"The information theory of individuality."* *Theory in Biosciences*, 139(2), 209–223. DOI: `10.1007/s12064-020-00313-7`. Defines individuality continuously via temporal self-predictive mutual information — naturally handling Ship-of-Theseus component replacement and colonial/institutional entities.
- **Beer, R. D. (2015).** *"Characterizing autopoiesis in the game of life."* *Artificial Life*, 21(1), 1–19. DOI: `10.1162/ARTL_a_00143`. Classic ALife benchmark for organizational closure and identity persistence across 100% substrate turnover (the glider).
- **Hoel, E. P., Albantakis, L., & Tononi, G. (2013).** *"Quantifying causal emergence shows that macro can beat micro."* *PNAS*, 110(49), 19790–19795. DOI: `10.1073/pnas.1314922110`; and **Rosas, F. E., Mediano, P. A. M., Jensen, H. J., Seth, A. K., Barrett, A. B., Carhart-Harris, R. L., & Bor, D. (2020).** *"Reconciling emergences: An information-theoretic approach to identify causal emergence in multivariate data."* *PLoS Comput. Biol.*, 16(12), e1008289. DOI: `10.1371/journal.pcbi.1008289`. Provides computable $\Psi$ / downward-causation estimators to test whether Level-2 collective norms causally steer micro-agents beyond pairwise dynamics.
- **Carley, K. M. (1992).** *"Organizational learning and personnel turnover."* *Organization Science*, 3(1), 20–46. DOI: `10.1287/orsc.3.1.20`. Landmark organizational study showing hierarchies preserve institutional memory across personnel turnover better than flat teams, at the cost of slower adaptation — closely mirrored by our Level-2 Pass-2 coexistence of *Ritualized high-control* vs. *Adaptive open* phenotypes.
- **Levin, M. (2021).** *"Bioelectrical approaches to cancer as a problem of the scaling of the cellular self."* *Prog. Biophys. Mol. Biol.*, 165, 102–113. DOI: `10.1016/j.pbiomolbio.2021.04.007`. Frames cancer as Level-1 cells decoupling their gap-junctional blanket from the Level-2 organism — shrinking their cognitive light cone.
  - **Our Exact Social Dual:** Whereas Levin focuses on *healthy Level-2 vs. cancerous Level-1 defection*, human institutions also exhibit the **inverse pathology**: *parasitic/high-control Level-2 persistence achieved by suppressing Level-1 member empowerment and empirical truth-tracking* (connecting directly to Guckelsberger et al.'s adversarial coupled empowerment minimization and Salge & Polani's empowerment-alignment criterion).

---

## 3. Novelty & Gap Analysis

| Modeling Element | Existing Literature Overlap | Genuine Gap / Novelty of Our Synthesis |
|---|---|---|
| **Single scalar $F_i$ for continuous flocking + belief dynamics** | Heins et al. (2024) derive spatial flocking from $F_i$; Albarracin et al. (2022) & Kastel et al. (2023) derive discrete epistemic polarization from POMDP EFE. | **Unifying continuous 2D spatial embodiment AND continuous 2D ideological belief + speech + uncertainty dynamics inside ONE analytically differentiable $F_i$** (zero rule-based overrides). No prior paper produces flocking, 2D plurality, binary tribes, hierarchy, masking, and excommunication from a single continuous functional. |
| **Welsch spatial shunning ($-\nabla_{\mathbf{x}_i} F_i$)** | O'Hagan (1979) & Barron (2019) formalize redescending outlier rejection/Welsch loss in statistics; bounded-confidence models (Deffuant, HK) use hard cutoffs in belief space. | **Deriving physical spatial shunning, schism, and excommunication as an automatic sign-flip in $-\nabla_{\mathbf{x}_i} F_i$** via a spatially-kerneled Welsch mixture free energy — guaranteeing both redescending belief inference and bounded physical repulsion with zero `if (shun)` rules. |
| **$\operatorname{KL}(W_{ij} \| \pi_{\text{prior}})$ with exact 2D $\operatorname{IG}_{2\text{D}}$** | Standard variational Bayes for discrete trust variables + Lindley/Kalman information gain + DeMarzo/Enke correlation neglect. | **Structural mathematical discovery:** Placing precision deference inside spatial energy creates a leader-rocket pathology, whereas placing exact $\operatorname{IG}_{2\text{D}}(i \leftarrow j) - \operatorname{IG}_{2\text{D}}(j \leftarrow i)$ inside non-spatial $\operatorname{KL}(W \| \pi_{\text{prior}})$ simultaneously yields centered asymmetric hierarchy (zero $\alpha$ knob), grounded shelter–certainty coupling, and the emergent **POMI lag**. |
| **Preference-falsification mask-snap cascade** | Kuran (1995), Centola et al. (2005), Ye et al. (2019) EPO model, Kaaronen (2018) conceptual predictive dissonance. | **First continuous variational free-energy derivation of Kuran's preference falsification & discontinuous mask-snap:** coupling authenticity ($\Pi_{\text{auth}}\|\mathbf{s}_i-\mathbf{b}_i\|^2$) with trust-gated conformity ($K W_{ij}\Pi_c\|\mathbf{s}_i-\mathbf{s}_j\|^2$) produces a bistable fold catastrophe (Doubt $\to$ PIMO masking $\to$ POMI lag $\to$ trust-cliff snap $\to$ honest speech $\to$ physical expulsion). |
| **Empowerment leader-vs-follower asymmetry & dark-room escape** | Klyubin et al. (2008), Biehl et al. (2018), Hafner et al. (2020), Guckelsberger et al. (2016, 2018), Sun & Firestone (2020) dark-room debate. | **Bridging the dark-room debate directly to social hierarchy & cults:** Showing how a low-$\sigma^2$ high-control core is literally a *socially engineered dark room* — raising the leader's relational/transfer empowerment while crushing followers below their viable empowerment band, naturally deriving both cult freeze (zero `hierFreeze`) and curiosity-driven rim/exit stratification. |
| **Level-2 Ship-of-Theseus turnover + phenotype divergence + empowerment alignment** | Palacios et al. (2020) nested blankets (fixed agents); Carley (1992) turnover; Beer (2015) autopoiesis; Krakauer et al. (2020) ITI; Levin (2021) multiscale alignment. | **First bottom-up Active Inference ecosystem testing 100%+ founder turnover (3×–7× body replacement) with internalized norm vectors $\theta_i$,** demonstrating spontaneous coexistence of competing Level-2 cultural phenotypes evaluated against **both** Level-2 persistence (CMI blanket + ITI + turnover) and Level-1 member viability/empowerment. |

### Honest Guardrails: Where Not to Overclaim

1. Do **not** claim to have invented Active Inference flocking (credit Heins et al. 2024), Active Inference echo chambers (credit Albarracin et al. 2022; Constant et al. 2019), or Welsch/Bayesian outlier rejection (credit O'Hagan 1979; Barron 2019).
2. Do **not** claim geometric shell insulation proves a Friston NESS Markov blanket or literal Level-2 variational Bayesian mechanics (Aguilera et al. 2022, Biehl et al. 2021, and Bruineberg et al. 2022 would immediately dismantle that claim).
3. Do **not** claim our simple Laplace variance $\sigma_i^2$ is exact full-covariance Kalman filtering with correlation tracking — instead frame ignoring peer correlation in $\sigma_i^2$ as a principled model of **correlation neglect** (DeMarzo et al. 2003; Enke & Zimmermann 2019) that *causes* the insulation paradox.

---

## 4. Recommended Framing, Target Venues & Reviewer-Proofing Checklist

### Core Thesis
> **"Causal Reduction of Collective Social Pathologies and Emergent Institutional Persistence in Continuous Active Inference"**  
> A constructive, two-scale computational bridge between *Active Inference* (Heins et al., Albarracin et al., Constant et al.), *computational social science* (Kuran, Ye et al., DeMarzo et al., Carley, Nguyen), and *information-theoretic emergence & alignment* (Krakauer et al., Rosas et al., Guckelsberger/Salge/Polani empowerment).

### Target Venues
- **Journals:** *PLoS Computational Biology* / *PNAS Nexus* (strongest fit once paired with CMI/$\Psi$ tests and multi-seed sweeps), *Entropy* (Active Inference & complexity hub), or *Artificial Life* / *J. R. Soc. Interface* (strongest fit for Act II's Ship-of-Theseus turnover + multiscale competency).
- **Interactive Web Essay:** A *Distill*-style interactive research essay backed directly by the live Spirit Realm engine — letting readers toggle ablations live (Pass 1 collapse vs. Pass 3 leader-rocket vs. Level `1b` clean unification, and Level `1` God-dials vs. Level `2` emergent persistence).

### Four Reviewer-Proofing Experiments Before Writing Up
1. **Multi-seed statistical sweeps** ($n \ge 30$ seeds with confidence intervals across all 6 Level `1b` regimes and Level `2` volatility conditions).
2. **Exact empirical CMI blanket test** $I(\bar{\mathbf{b}}_{\text{core}}; \mathbf{y}_{\text{world}} \mid \bar{\mathbf{b}}_{\text{boundary}})$ and **Rosas $\Psi$ causal emergence** on Level-2 trajectories (directly answering Aguilera et al. 2022 and Bruineberg et al. 2022).
3. **Ecological selection trade-off (without grafted ALife dials):** Rebuilding Level 2 on Level `1b`'s living-flock + empowerment physics so turnover emerges from curiosity/suffocation exits & recruitment, and clearly mapping the environmental volatility regimes where *Adaptive open* vs. *Ritualized high-control* collectives win.
4. **Controlled ablations:** Comparing exact $\operatorname{IG}_{2\text{D}}$ vs. $\alpha\ln(\sigma_i^2/\sigma_j^2)$, and empowerment-on vs. empowerment-off (quantifying how empowerment asymmetry breaks dark-room lock-in and distinguishes aligned leadership from coercive control).
