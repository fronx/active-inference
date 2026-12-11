export type BeaconMode = "predator" | "reality";
export type TransparencyLayer = 0 | 1 | 2 | 3;
export type HighlightTerm =
  | "reality"
  | "self"
  | "unit"
  | "spirit"
  | "tribe"
  | "auth"
  | "membrane"
  | "policing"
  | null;

export interface Vec2 {
  x: number;
  y: number;
}

export interface NavPolicyRollout {
  label: string;
  /** Predicted future (x, y) waypoints for H lookahead steps */
  points: Vec2[];
  /** Pragmatic risk component of G(pi) */
  risk: number;
  /** Epistemic information gain component of G(pi) */
  infoGain: number;
  /** Expected Free Energy G(pi) = risk - infoGain */
  efe: number;
  /** Posterior policy probability q(pi) = softmax(-gamma * G(pi)) */
  prob: number;
}

export interface SocialPolicyEval {
  id: "mask" | "truth" | "investigate" | "exit";
  label: string;
  risk: number;
  infoGain: number;
  efe: number;
  prob: number;
}

export interface AgentPlanSummary {
  /** Posterior belief variance sigma_b^2 (Laplace curvature inverse; drives epistemic curiosity!) */
  beliefVar: number;
  /** Predicted Predator intercept point at lookahead horizon (if predator active) */
  predFuture: Vec2 | null;
  /** 5 candidate spatial lookahead trajectories evaluated by G(pi) */
  navPolicies: NavPolicyRollout[];
  /** 4 candidate social/epistemic strategies evaluated over H=5 imagined steps */
  socialPolicies: SocialPolicyEval[];
  /** Dominant social strategy id */
  topSocialId: SocialPolicyEval["id"];
}

/** Exact analytical decomposition of every Active Inference term acting on an agent. */
export interface AgentDecomposition {
  // Spatial kinetic force components (dv/dt = -grad_v F_kin)
  kinAlign: Vec2;
  kinCoh: Vec2;
  kinSep: Vec2;
  kinMorph: Vec2;
  kinBeacon: Vec2;
  kinNet: Vec2;

  // Epistemic belief precision-weighted forces (-dF/db, signed toward -1 reality vs +1 spirit)
  piExt: number;
  targetExt: number;
  fExt: number;

  piSelf: number;
  targetSelf: number;
  fSelf: number;

  piSpec: number;
  targetSpec: number;
  fSpec: number;

  piUnitEff: number;
  targetUnit: number;
  fUnit: number;

  piWholeEff: number;
  targetWhole: number;
  fWhole: number;

  piSpiritEff: number;
  targetSpirit: number;
  fSpirit: number;

  // Bipolar tribal double-well mixture & out-group repulsion terms
  piTribe: number;
  tribePoleA: number;
  tribePoleB: number;
  fTribe: number;
  piRep: number;
  repTarget: number;
  fRep: number;
  echoGateMean: number;

  dbDt: number;

  // Public expression / mask forces (-dF/ds)
  piAuth: number;
  fAuth: number;
  piMemEff: number;
  targetConform: number;
  fMem: number;
  dsDt: number;

  // Bimodal membrane velocity decomposition: dw/dt = reincCoeff*(1-w) - ostracCoeff*w (or BMS log-odds in Pure AIF)
  reincCoeff: number;
  ostracCoeff: number;
  dwDt: number;
  /** In Pure AIF Bayesian Model Selection: F(M_in) - F(M_out) free-energy advantage of leaving */
  bmsDeltaF: number;
  devInd: number;
  perceivedDissent: number;

  // Precision-weighted prediction error magnitudes (for Layer 2 Error Flow)
  errExt: number;
  errUnit: number;
  errWhole: number;
  errMask: number;
  errHeading: number;
  xiExt: number;
  xiUnit: number;
  xiWhole: number;
  xiMask: number;
  /** Minimum achievable belief free energy F_min >= 0 (irreducible strain floor) */
  beliefFloorF: number;
  /** Multi-step Expected Free Energy G(pi) planning summary & imagined futures */
  plan: AgentPlanSummary;
}

export interface RealmParams {
  /** 0 = flat open murmuration; 1 = strong top-down / internalized morphogenetic tree */
  normativeSpirit: number;
  /** Local neighbor heading & social alignment precision (0..1) */
  socialAlignment: number;
  /** Active peer policing & bimodal excommunication strength (0..1) */
  policing: number;
  /** Boundary exclusivity & unit-level schism/pruning pressure (0..1) */
  exclusivity: number;
  /** Embodied individual self / personal life-plan autonomy (0..1; 0 = heart attenuated) */
  selfAutonomy: number;
  /** 0 = uniform units; 1 = specialized Millipus arms (Explore / Build / Consolidate) */
  unitSpecialization: number;
  /** Ambient external reality access for interior nodes (0 = insulated, 1 = open) */
  realityAccess: number;
  /** Out-group repulsion / negative affective polarization (0 = cooperative, 1 = fierce double-well tribalism) */
  outgroupRepulsion: number;
  /** Bottom-up homophily selective attention / echo-chamber gating (0 = open bridges, 1 = epistemic echo chambers) */
  selectiveAttention: number;
  /** Strip bolted-on heuristics: pure Bayesian Model Selection, -dF/dp policing, Student-t precision, Langevin noise */
  pureAIF?: boolean;
  /** Enable multi-step Expected Free Energy G(pi) policy planning (anticipatory evasion, strategic PIMO, curiosity) */
  enablePlanning?: boolean;
  /** Interactive Reality / Predator Beacon on canvas */
  beaconActive: boolean;
  beaconMode: BeaconMode;
  /** When true and beaconMode === "predator", predator autonomously stalks and strikes prey (still draggable!). */
  predatorAutoHunt?: boolean;
  beaconX: number;
  beaconY: number;
  beaconRadius: number;
  beaconStrength: number;
  /** Optional direct evidence pinned to a specific individual node (-1 = none) */
  focalNodeId: number;
  /** Strength of pinned evidence on focalNodeId (0..1) */
  focalEvidence: number;
  /** Optional whole-unit reality awakening for Branch Schism (-1 = none, else unitId 0..2) */
  awakenedUnitId: number;
  /** Initial membrane side for focalNodeId (1.0 = inside, 0.04 = outside) */
  focalStartStanding: number;
}

export interface TrailPoint {
  x: number;
  y: number;
}

export interface AgentState {
  id: number;
  unitId: number;
  label: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  trail: TrailPoint[];
  /** Private belief b_i in [-1, +1]: -1 = external reality (cyan), +1 = collective spirit (crimson) */
  belief: number;
  /** Posterior belief variance sigma_i^2 (uncertainty driving epistemic curiosity in G(pi)) */
  beliefVar: number;
  /** Public expression / mask s_i in [-1, +1] */
  expression: number;
  /** Individual-to-Unit Markov blanket coupling w_i in [0, 1] */
  standing: number;
  /** Active policing / vigilance action p_i >= 0 */
  policing: number;
  /** Visible alignment with The Whole in [0, 1] */
  alignWhole: number;
  /** Visible alignment with own Inner Unit in [0, 1] */
  alignUnit: number;
  /** PIMO mask gap |s_i - b_i| / 2 in [0, 1] */
  maskGap: number;
  /** Instantaneous variational free energy / internal strain F_i >= 0 */
  freeEnergy: number;
  /** Instantaneous agonist-antagonist tension / jitter in [0, 1] */
  strain: number;
  /** Direct external sensory precision currently hitting this agent */
  sensorySignal: number;
  /** Structural vitality / integrity in [0, 1]; hits 0 when caught by a real Predator strike */
  integrity: number;
  /** Whether the agent is still active/intact (false = struck/eliminated by Predator) */
  alive: boolean;
  /** True on frames the Predator is actively striking this agent */
  underAttack: boolean;
  /** Morphogenetic tree slot coordinates */
  treeSlotX: number;
  treeSlotY: number;
  /** Topological k-nearest neighbors (for pure-math flocking filaments) */
  neighbors: number[];
  /** Full live mathematical decomposition for X-Ray Transparency layers 1-3 */
  decomp: AgentDecomposition;
}

export interface UnitState {
  id: number;
  name: string;
  roleLabel: string;
  x: number;
  y: number;
  slotX: number;
  slotY: number;
  vx: number;
  vy: number;
  consensus: number;
  meanBelief: number;
  /** Unit-to-Whole Markov blanket coupling W_u in [0, 1] */
  standing: number;
  /** Unit's visible alignment with The Whole in [0, 1] */
  alignWhole: number;
  /** Internal coherence among this unit's included members in [0, 1] */
  cohesion: number;
  policing: number;
  accentColor: string;
  memberIds: number[];
}

export interface WholeState {
  x: number;
  y: number;
  consensus: number;
  meanBelief: number;
  /** Distributed coherence (high in both Millipus & Murmuration — does NOT require consensus!) */
  coherence: number;
  /** Uniform belief consensus across the entire population */
  consensusLevel: number;
  /** Emergent Hierarchy Index H in [0, 1] (0 = flat flock/web, 1 = rigid tree) */
  hierarchyIndex: number;
  /** Emergent Bipolar Tribal Polarization index in [0, 1] */
  polarization: number;
  /** Emergent Epistemic / Membrane Closure index in [0, 1] */
  echoClosure: number;
  /** Emergent phase regime classification */
  regimeLabel: string;
  /** Mean internal variational free energy / strain */
  meanFreeEnergy: number;
  meanMaskGap: number;
  meanPolicing: number;
  excommunicatedCount: number;
  schismUnitCount: number;
  /** Number of living / intact agents (out of 24) */
  aliveCount: number;
  /** Mean structural integrity across the collective in [0, 1] */
  meanIntegrity: number;
  /** Upward threat transmission openness in [0, 1] (0 = blind rigid cult, 1 = adaptive open collective) */
  evasionOpenness: number;
}

export interface RealmEvent {
  t: number;
  step: number;
  kind: "shock" | "policing" | "excommunication" | "schism" | "calm";
  label: string;
}

export interface RealmSnapshot {
  t: number;
  step: number;
  whole: WholeState;
  units: UnitState[];
  agents: AgentState[];
  beacon: {
    active: boolean;
    mode: BeaconMode;
    x: number;
    y: number;
    vx: number;
    vy: number;
    radius: number;
    strikeRadius: number;
    hunting: boolean;
    targetId: number;
    attackFlash: number;
  };
}
