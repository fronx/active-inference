/**
 * Spirit Realm 2.0 — Unified 2D-Vector Zero-Scaffold Active Inference Engine.
 *
 * ONE engine for the entire studio. ZERO pre-assigned unitId, ZERO treeSlotX/Y,
 * ZERO hardcoded Crown, ZERO hidden index privilege, ZERO preset-specific resets.
 *
 * Every one of the 24 identical, 100%-exchangeable minds holds:
 *   - Private belief vector       b_i = (bx_i, by_i) in R^2  (angle = belief direction, |b| = conviction)
 *   - Public speech / mask vector s_i = (sx_i, sy_i) in R^2  (split |s_i - b_i| = spontaneous PIMO mask!)
 *   - Posterior variance          sigma_i^2 in [0.012, 0.92]
 *   - Live geometric / filter-bubble exposure in [0, 1]
 *   - Local k = 8 topological trust matrix W_ij = sigmoid(ell_ij)
 *
 * Explicit, honest generative-model ingredients (each toggleable / glideable continuously):
 *   1. Variational perception & flocking  : db_i/dt = -k_b * dF_i/db_i, dx_i/dt = v_i
 *   2. Active public speech (conformity)  : ds_i/dt = -k_s * dF_i/ds_i  (spontaneous PIMO when b_i != s_i)
 *   3. Local Bayesian Model Selection     : ell_ij* = C_0 - 0.5 * Pi_bms * ||s_i - s_j||^2
 *   4. Explicit Binary Worldview Prior    : collapses 360° 2D Plurality onto a 1D binary axis (+/- e_1)!
 *   5. Bayesian Certainty Deferral (alpha): + alpha * ln(sigma_i^2 / sigma_j^2)  (breaks symmetry -> N-tier tree!)
 *   6. Multi-Step Expected Free Energy    : G(pi) = Pragmatic Risk - Epistemic Info Gain (spatial & social rollouts)
 */

import { planSpatialAndSocialEFE, type AgentPlan } from "./efePlanner";

export const FIELD_N = 24;
const LOCAL_K = 8;
const TRAIL_LEN = 12;

export type FieldBeaconMode = "reality" | "predator";
export type FieldEventKind = "wedge" | "edge_leak" | "expose_apex" | "predator_raid";

export interface FieldParams {
  /** 0 = flat symmetric equals · 1 = uncertain minds defer to sharp low-sigma^2 certainty via ln(sigma_i^2/sigma_j^2) */
  certaintyFeedback: number;
  /** 0 = open trusting web · 1 = sharp disagreement severs pairwise trust W_ij (creates pluralism/tribes/shunning) */
  bmsSelectivity: number;
  /** 0 = open 360° 2D semantic space (2D Plurality) · 1 = strict either-or 2-pole axis (Binary Tribes) */
  binaryPrior: number;
  /** Social conformity cost on public speech s_i (creates spontaneous PIMO masks when reality opposes mentors) */
  conformityCost: number;
  /** Strength of unbiased noisy external world contact on exposed minds (drives the Insulation Paradox) */
  realityExposure: number;
  /** Global Active Inference master switch (false = passive Brownian drift with zero inference, zero trust & zero agency!) */
  enableAif: boolean;
  /** Multi-step Expected Free Energy G(pi) lookahead planning (anticipatory evasion + curiosity vs strategic PIMO) */
  enablePlanning: boolean;
  /** 0 = exogenous immune Predator · 1 = Predator is susceptible to the group's belief pull & can be converted! */
  predatorSusceptibility: number;
  /** 0 = humble liberator (high σ_p², frees minds into independent POMOs) · 1 = charismatic rival leader (low σ_p², recruits followers!) */
  predatorConfidence: number;
  /** 0 = shunned POMO minds drift peacefully · 1 = shunned dissenters radicalize into hunting Apostate Predators! */
  apostateDrive: number;
  /** Interactive canvas beacon: Counter-Reality or autonomous Hunting Predator */
  beaconActive: boolean;
  beaconMode: FieldBeaconMode;
  beaconX: number;
  beaconY: number;
  beaconRadius: number;
}

export interface Vec2 {
  x: number;
  y: number;
}

export interface AgentDecomposition {
  /** Precision-weighted belief gradient forces in R^2 */
  fWorld: Vec2;
  fPeers: Vec2;
  fPrior: Vec2;
  fBinary: Vec2;
  /** Precision-weighted error magnitudes xi = Pi * |eps| (for Layer 2 Error Pipes) */
  xiWorld: number;
  xiPeers: number;
  xiMask: number;
  /** Kinetic acceleration vectors in 2D interaction space (for Layer 1 Force Arrows) */
  kinFlock: Vec2;
  kinBeacon: Vec2;
  kinMentor: Vec2;
}

export interface FieldAgent {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  trail: Vec2[];
  /** Private belief vector in R^2 */
  bx: number;
  by: number;
  /** Public expression / mask vector in R^2 */
  sx: number;
  sy: number;
  /** Posterior epistemic variance sigma_i^2 in [0.012, 0.92] */
  sigma2: number;
  /** Emergent live exposure to outside world in [0, 1] (0 = sheltered interior/bubble, 1 = exposed rim) */
  exposure: number;
  /** Total external sensory precision currently hitting agent i */
  piExt: number;
  /** External empirical evidence vector y_i in R^2 */
  targetBx: number;
  targetBy: number;
  /** Instantaneous surprise & variational Free Energy F_i */
  surprise: number;
  freeEnergy: number;
  /** Sustained precision-weighted reality misalignment strain in [0, 1] (drives motor miscalibration & recoil) */
  realityStrain: number;
  /** True while the user actively pins this agent's private belief b_i (Free-Energy Bowl or Belief Space) */
  isBeliefPinned: boolean;
  /** Mean incoming & outgoing local trust */
  inTrust: number;
  outTrust: number;
  /** Directed PageRank authority score in [0, 1] */
  authority: number;
  /** Emergent primary mentor ID (-1 if root, equal peer, or shunned) — NEVER pre-assigned! */
  parentId: number;
  /** Emergent tier depth (0 = root/Apex, 1 = mid-tier, 2+ = leaves) */
  tierDepth: number;
  /** Emergent BFS cluster ID */
  clusterId: number;
  /** PIMO mask split 0.5 * ||s_i - b_i|| in [0, 1] */
  maskGap: number;
  /** Physical integrity in [0, 1] (real Predator survival stakes!) */
  integrity: number;
  alive: boolean;
  hitFlash: number;
  /** Endogenous Apostate hostility in [0, 1] (rises smoothly on PIMO -> POMO -> Apostate!) */
  hostility: number;
  /** Emergent social lifecycle stage */
  stage: "member" | "pimo" | "pomo" | "apostate";
  /** Bayesian trust W_{i -> p} in an active epistemic Predator & whether this mind defers to it as a leader! */
  predTrust: number;
  followsPredator: boolean;
  /** Optional per-node override for Trust in Certainty (alpha_i in [0, 1]; null = inherit global params.certaintyFeedback) */
  certaintyTrust: number | null;
  /** Optional per-node override for Intolerance of Dissent (Pi_bms,i in [0, 1]; null = inherit global params.bmsSelectivity) */
  bmsSelectivity: number | null;
  /** Optional per-node override for Pressure to Fit In / Mask (lambda_i in [0, 1]; null = inherit global params.conformityCost) */
  conformityCost: number | null;
  /** Optional user-pinned posterior variance sigma_i^2 in [0.012, 0.92] (null = evolves live via Active Inference) */
  pinnedSigma2: number | null;
  /** Continuous visual state derived strictly from live kinematics (zero binary mode snaps!) */
  wingMorph: number;
  heading: number;
  /** Live X-Ray force/error decomposition */
  decomp: AgentDecomposition;
  /** Multi-step Expected Free Energy G(pi) plan (when enablePlanning is ON) */
  plan: AgentPlan | null;
}

export interface FieldEdge {
  from: number;
  to: number;
  weight: number;
  asymmetry: number;
  isPrimaryBranch: boolean;
  /** Precision-weighted disagreement signal xi = W_ij * ||s_i - s_j|| (for Layer 2 Error Pipes) */
  errorFlux: number;
}

export interface FieldClusterHull {
  id: number;
  x: number;
  y: number;
  radius: number;
  meanBx: number;
  meanBy: number;
  size: number;
  /** Emergent Markov-blanket enclosure in [0, 1]: high only for a persistent, stratified cult with a sheltered core and high exit/conformity barrier */
  enclosure: number;
}

export interface FieldRipple {
  x: number;
  y: number;
  age: number;
  duration: number;
  color: string;
  label: string;
}

/** Ambient everyday outsider drifting around the perimeter — can be evangelized by a high-certainty cult OR enraged into a binary Predator! */
export interface WorldCitizen {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** 2D belief vector (moderate ||b|| ~ 0.44..0.56 when calm; crystallizes on conversion or binary outrage!) */
  bx: number;
  by: number;
  /** Posterior epistemic variance (moderate ~0.42; tightens on conversion or radicalization) */
  sigma2: number;
  /** Emergent reciprocal fate: calm citizen | evangelical convert | enraged binary counter-predator */
  stage: "citizen" | "convert" | "enraged";
  /** Evangelical recruitment bond in [0, 1] driven by exact Bayesian log-precision deferral */
  cultTrust: number;
  /** Binary polarization outrage in [0, 1] (>0.48 turns the outsider into a hunting counter-predator!) */
  outrage: number;
  heading: number;
  phase: number;
}

/** User-placeable external influence source radiating a specific 2D stance (bx, by) across a spatial radius. */
export interface ExternalInfluence {
  id: number;
  x: number;
  y: number;
  bx: number;
  by: number;
  radius: number;
  strength: number;
  label: string;
}

export interface AgentOverridePatch {
  certaintyTrust?: number | null;
  bmsSelectivity?: number | null;
  conformityCost?: number | null;
  pinnedSigma2?: number | null;
}

export type AgentContextAction = "certainty" | "doubt" | "flip_belief" | "reset_overrides";

export function hasCustomAgentOverrides(a: FieldAgent): boolean {
  return (
    a.certaintyTrust !== null ||
    a.bmsSelectivity !== null ||
    a.conformityCost !== null ||
    a.pinnedSigma2 !== null
  );
}

export interface FieldTimelineEvent {
  t: number;
  step: number;
  label: string;
  kind: "calm" | "policing" | "excommunication" | "schism";
}

export interface FieldMetrics {
  hierarchyAsymmetry: number;
  authorityGini: number;
  treeDepth: number;
  clusterCount: number;
  isolatedCount: number;
  pimoCount: number;
  apostateCount: number;
  predFollowersCount: number;
  convertCount: number;
  enragedCount: number;
  aliveCount: number;
  /** Local coherence inside trusted neighborhoods (high in Flock, Plurality, Tribes & Pyramid!) */
  localCoherence: number;
  /** Global uniformity across all 24 agents (low in Plurality & Tribes, high in Flock & Pyramid!) */
  globalConsensus: number;
  /** Angular diversity across clusters in [0, 1] (high in 2D Plurality, collapsed in Binary Tribes!) */
  dimensionality: number;
  apexId: number;
  regimeLabel: string;
}

/**
 * Plain description of what is measured right now, e.g. "1 group · 3 tiers · 2 masking".
 * Reports counts only; unlike `regimeLabel` it does not classify the state into a named story.
 */
export function describeGroupState(m: FieldMetrics, aifOn: boolean): string {
  if (!aifOn) return "Loop off · agents drifting";
  const parts: string[] = [];
  parts.push(
    m.clusterCount === 0 ? "No groups" : m.clusterCount === 1 ? "1 group" : `${m.clusterCount} groups`,
  );
  if (m.treeDepth >= 1) parts.push(`${m.treeDepth + 1} tiers`);
  if (m.pimoCount > 0) parts.push(`${m.pimoCount} masking`);
  if (m.isolatedCount > 0) parts.push(`${m.isolatedCount} isolated`);
  if (m.aliveCount < FIELD_N) parts.push(`${FIELD_N - m.aliveCount} knocked out`);
  return parts.join(" · ");
}

export interface FieldSnapshot {
  t: number;
  step: number;
  agents: FieldAgent[];
  edges: FieldEdge[];
  clusters: FieldClusterHull[];
  ripples: FieldRipple[];
  worldCitizens: WorldCitizen[];
  influences: ExternalInfluence[];
  metrics: FieldMetrics;
  beacon: {
    active: boolean;
    strength: number;
    mode: FieldBeaconMode;
    targetBx: number;
    targetBy: number;
    /** Predator's own internal belief vector & hostility (when susceptible to group pull!) */
    predBx: number;
    predBy: number;
    predSigma2: number;
    predHostility: number;
    predConverted: boolean;
    x: number;
    y: number;
    vx: number;
    vy: number;
    radius: number;
    strikes: number;
  };
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export const SIGMA2_MIN = 0.012;
export const SIGMA2_MAX = 0.92;

/** Map perceptual confidence in [0, 1] (Unsure -> Certain) to belief variance sigma^2 in [0.012, 0.92]. */
export function confidenceToSigma2(confidence: number): number {
  const c = clamp(confidence, 0, 1);
  return SIGMA2_MIN + (1 - c) * (1 - c) * (SIGMA2_MAX - SIGMA2_MIN);
}

/** Inverse map: belief variance sigma^2 in [0.012, 0.92] -> perceptual confidence in [0, 1]. */
export function sigma2ToConfidence(sigma2: number): number {
  const norm = clamp((sigma2 - SIGMA2_MIN) / (SIGMA2_MAX - SIGMA2_MIN), 0, 1);
  return clamp(1 - Math.sqrt(norm), 0, 1);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Smooth 2D belief vector (bx, by) -> luminous RGB color (360° hue wheel, pearl-slate at origin!). */
export function beliefVecRGB(bx: number, by: number): [number, number, number] {
  const mag = Math.hypot(bx, by);
  const sat = Math.pow(clamp(mag / 0.95, 0, 1), 0.68);
  // Map angle smoothly: 0 rad (+x) = Coral-Crimson (#f43f5e -> ~350°), pi (-x) = Electric Cyan (#22d3ee -> ~188°),
  // +pi/2 (+y) = Amber-Gold (#f59e0b -> ~45°), -pi/2 (-y) = Mint-Indigo (~150° / ~255°)
  // Custom perceptually vivid 360° color wheel anchored so +/-x matches iconic Coral vs Cyan while +/-y gives vibrant Emerald & Violet-Gold!
  const ang = Math.atan2(by, bx); // [-pi, pi]
  // Shift angle so 0 -> 352° (coral-red), +pi/2 -> 148° (emerald-mint), pi/-pi -> 192° (cyan), -pi/2 -> 42° (warm gold)
  let hueDeg: number;
  if (ang >= 0) {
    // 0 -> 352° down through 280°? Let's traverse smoothly: 0 -> 352° (red), pi/3 -> 48° (gold), 2pi/3 -> 150° (mint), pi -> 192° (cyan)
    const u = ang / Math.PI; // [0, 1]
    hueDeg = (352 + u * 200) % 360;
  } else {
    // 0 -> 352° (red), -pi/2 -> 274° (indigo-violet), -pi -> 192° (cyan)
    const u = -ang / Math.PI; // [0, 1]
    hueDeg = (352 - u * 160 + 360) % 360;
  }

  // HSL (hueDeg, S=86%, L=60%) -> RGB, blended from pearl-slate (148, 163, 184) by `sat`
  const h = hueDeg / 60;
  const c = 0.86 * (1 - Math.abs(2 * 0.59 - 1));
  const x = c * (1 - Math.abs((h % 2) - 1));
  const m = 0.59 - c / 2;
  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (h < 1) {
    r1 = c;
    g1 = x;
  } else if (h < 2) {
    r1 = x;
    g1 = c;
  } else if (h < 3) {
    g1 = c;
    b1 = x;
  } else if (h < 4) {
    g1 = x;
    b1 = c;
  } else if (h < 5) {
    r1 = x;
    b1 = c;
  } else {
    r1 = c;
    b1 = x;
  }
  const hr = (r1 + m) * 255;
  const hg = (g1 + m) * 255;
  const hb = (b1 + m) * 255;
  return [
    Math.round(148 + (hr - 148) * sat),
    Math.round(163 + (hg - 163) * sat),
    Math.round(184 + (hb - 184) * sat),
  ];
}

export function beliefVecColor(bx: number, by: number, alpha = 1): string {
  const [r, g, b] = beliefVecRGB(bx, by);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export interface LabDialMeta {
  key: keyof FieldParams;
  label: string;
  shortLabel: string;
  core: boolean;
}

export const LAB_DIAL_META: LabDialMeta[] = [
  { key: "certaintyFeedback", label: "Trust in confident people", shortLabel: "Trust confident", core: true },
  { key: "bmsSelectivity", label: "Sensitivity to disagreement", shortLabel: "Disagree. sens.", core: true },
  { key: "binaryPrior", label: "Black-and-white thinking", shortLabel: "Black & white", core: true },
  { key: "conformityCost", label: "Pressure to fit in", shortLabel: "Fit-in pressure", core: true },
  { key: "realityExposure", label: "Contact with outside reality", shortLabel: "Outside reality", core: true },
  { key: "predatorSusceptibility", label: "Predator Susceptibility (χ)", shortLabel: "Pred. Susc. (χ)", core: false },
  { key: "predatorConfidence", label: "Predator Confidence (1/σₚ²)", shortLabel: "Pred. Conf.", core: false },
  { key: "apostateDrive", label: "Apostate Drive (ρ)", shortLabel: "Apostate (ρ)", core: false },
];

export const DEFAULT_FIELD_PARAMS: FieldParams = {
  certaintyFeedback: 0,
  bmsSelectivity: 0.18,
  binaryPrior: 0,
  conformityCost: 0.16,
  realityExposure: 0.18,
  enableAif: true,
  enablePlanning: false,
  predatorSusceptibility: 0,
  predatorConfidence: 0.45,
  apostateDrive: 0,
  beaconActive: true,
  beaconMode: "predator",
  beaconX: 0.28,
  beaconY: 0.04,
  beaconRadius: 0.23,
};

function emptyDecomp(): AgentDecomposition {
  return {
    fWorld: { x: 0, y: 0 },
    fPeers: { x: 0, y: 0 },
    fPrior: { x: 0, y: 0 },
    fBinary: { x: 0, y: 0 },
    xiWorld: 0,
    xiPeers: 0,
    xiMask: 0,
    kinFlock: { x: 0, y: 0 },
    kinBeacon: { x: 0, y: 0 },
    kinMentor: { x: 0, y: 0 },
  };
}

export class UnifiedFieldEngine {
  public params: FieldParams;
  public t = 0;
  public stepCount = 0;
  public agents: FieldAgent[] = [];
  public ell = new Float64Array(FIELD_N * FIELD_N);
  public W = new Float64Array(FIELD_N * FIELD_N);
  public localMask = new Uint8Array(FIELD_N * FIELD_N);
  public metrics: FieldMetrics;
  public events: FieldTimelineEvent[] = [];
  public ripples: FieldRipple[] = [];
  public worldCitizens: WorldCitizen[] = [];
  public influences: ExternalInfluence[] = [];
  public predatorStrikes = 0;

  private nextInfluenceId = 1;

  private priorBx = new Float64Array(FIELD_N);
  private priorBy = new Float64Array(FIELD_N);
  private noiseRand = mulberry32(101);
  private predX = 0.28;
  private predY = 0.04;
  private predVx = -0.22;
  private predVy = 0.09;
  /** Predator's own first-class Active Inference mental state (susceptible to the group when predatorSusceptibility > 0!) */
  private predBx = -0.92;
  private predBy = 0.18;
  private predSigma2 = 0.36;
  private predHostility = 1.0;
  private predConvertedLogged = false;
  private beaconDragged = false;
  private draggedCitizenId = -1;
  private draggedBeliefs = new Map<number, { bx: number; by: number; preservePrior: boolean }>();
  private draggedSigma2 = new Map<number, number>();
  private beaconStrength = 0;
  private beaconTargetBx = -1;
  private beaconTargetBy = 0;
  private certaintyBoost = new Float64Array(FIELD_N);
  private doubtBoost = new Float64Array(FIELD_N);
  private confidenceNudgeTarget = new Float64Array(FIELD_N);
  private confidenceNudgeTimer = new Float64Array(FIELD_N);
  private predCooldown = 0;
  private apostateLogged = new Uint8Array(FIELD_N);
  private citizenStageLogged = new Uint8Array(12); // 0=citizen, 1=convert, 2=enraged
  private citizenRippleCooldown = new Float64Array(12);

  // Emergent event edge detectors
  private lastApexId = -1;
  private lastClusters = 1;
  private lastIsolated = 0;
  private lastTreeDepth = 0;
  private lastAliveCount = FIELD_N;

  // Pre-allocated typed scratch buffers (zero GC churn at 60fps!)
  private nextBx = new Float64Array(FIELD_N);
  private nextBy = new Float64Array(FIELD_N);
  private nextSx = new Float64Array(FIELD_N);
  private nextSy = new Float64Array(FIELD_N);
  private nextSig2 = new Float64Array(FIELD_N);
  private nextVx = new Float64Array(FIELD_N);
  private nextVy = new Float64Array(FIELD_N);
  private nextX = new Float64Array(FIELD_N);
  private nextY = new Float64Array(FIELD_N);
  private pageRank = new Float64Array(FIELD_N);
  private pageRankTmp = new Float64Array(FIELD_N);
  private cachedEdges: FieldEdge[] = [];
  private cachedClusters: FieldClusterHull[] = [];

  constructor(initialParams: FieldParams = DEFAULT_FIELD_PARAMS, seed = 42) {
    this.params = { ...initialParams };
    this.metrics = this.emptyMetrics();
    this.reset(initialParams, seed);
  }

  private emptyMetrics(): FieldMetrics {
    return {
      hierarchyAsymmetry: 0,
      authorityGini: 0,
      treeDepth: 0,
      clusterCount: 1,
      isolatedCount: 0,
      pimoCount: 0,
      apostateCount: 0,
      predFollowersCount: 0,
      convertCount: 0,
      enragedCount: 0,
      aliveCount: FIELD_N,
      localCoherence: 0.85,
      globalConsensus: 0.85,
      dimensionality: 0.5,
      apexId: -1,
      regimeLabel: "Living Flock",
    };
  }

  private nextGaussian(): number {
    const u1 = Math.max(1e-7, this.noiseRand());
    const u2 = this.noiseRand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  public setBeaconDragged(dragging: boolean, x?: number, y?: number): void {
    this.beaconDragged = dragging;
    if (x !== undefined && y !== undefined) {
      this.predVx = clamp((x - this.predX) * 10, -0.7, 0.7);
      this.predVy = clamp((y - this.predY) * 10, -0.7, 0.7);
      this.predX = x;
      this.predY = y;
      this.params.beaconX = x;
      this.params.beaconY = y;
    }
  }

  /**
   * Place (or reposition) the interactive Predator or Counter-Reality beacon directly onto the map
   * (used by the top-of-map drag/click Entity Toolbar).
   */
  public placeBeacon(mode: FieldBeaconMode, x?: number, y?: number): void {
    const alive = this.agents.filter((a) => a.alive);
    let cx = 0;
    let cy = 0;
    let mbx = 0;
    let mby = 0;
    for (const a of alive) {
      cx += a.x;
      cy += a.y;
      mbx += a.sx;
      mby += a.sy;
    }
    if (alive.length > 0) {
      cx /= alive.length;
      cy /= alive.length;
      mbx /= alive.length;
      mby /= alive.length;
    }
    const mMag = Math.hypot(mbx, mby);
    const antiX = mMag > 0.12 ? -mbx / mMag : -0.92;
    const antiY = mMag > 0.12 ? -mby / mMag : 0.18;

    let px = x;
    let py = y;
    if (px === undefined || py === undefined) {
      if (mode === "predator") {
        px = clamp(cx + (cx > 0 ? -0.34 : 0.34), -0.76, 0.76);
        py = clamp(cy - 0.12, -0.40, 0.40);
      } else {
        // Place Counter-Reality on an exposed outer leaf
        const outer = [...alive].sort((a, b) => b.exposure - a.exposure)[0];
        px = outer ? clamp(outer.x, -0.76, 0.76) : clamp(cx + 0.24, -0.76, 0.76);
        py = outer ? clamp(outer.y, -0.42, 0.42) : clamp(cy, -0.42, 0.42);
      }
    } else {
      px = clamp(px, -0.80, 0.80);
      py = clamp(py, -0.46, 0.46);
    }

    this.params.beaconActive = true;
    this.params.beaconMode = mode;
    this.params.beaconX = px;
    this.params.beaconY = py;
    this.params.beaconRadius = mode === "predator" ? 0.23 : 0.17;
    this.beaconStrength = Math.max(this.beaconStrength, 0.85);

    if (mode === "predator") {
      this.predX = px;
      this.predY = py;
      const dx = cx - px;
      const dy = cy - py;
      const d = Math.hypot(dx, dy) + 1e-4;
      this.predVx = (dx / d) * 0.24;
      this.predVy = (dy / d) * 0.24;
      this.predBx = clamp(antiX * 0.96, -1.04, 1.04);
      this.predBy = clamp(antiY * 0.96, -1.04, 1.04);
      this.predHostility = 1.0;
      this.predConvertedLogged = false;
      this.ripples.push({
        x: px,
        y: py,
        age: 0,
        duration: 1.5,
        color: "249, 115, 22",
        label: "PREDATOR PLACED",
      });
      this.pushEvent("Placed Predator", "excommunication");
    } else {
      this.beaconTargetBx = clamp(antiX * 0.98, -1.04, 1.04);
      this.beaconTargetBy = clamp(antiY * 0.98, -1.04, 1.04);
      this.ripples.push({
        x: px,
        y: py,
        age: 0,
        duration: 1.5,
        color: "226, 232, 240",
        label: "COUNTER-REALITY",
      });
      this.pushEvent("Placed Counter-Reality", "policing");
    }
  }

  public setBeaconTarget(bx: number, by: number): void {
    let nx = bx;
    let ny = by;
    const mag = Math.hypot(nx, ny);
    if (mag > 1.08) {
      nx = (nx / mag) * 1.08;
      ny = (ny / mag) * 1.08;
    }
    this.beaconTargetBx = nx;
    this.beaconTargetBy = ny;
  }

  public setPredatorBelief(bx: number, by: number): void {
    let nx = bx;
    let ny = by;
    const mag = Math.hypot(nx, ny);
    if (mag > 1.08) {
      nx = (nx / mag) * 1.08;
      ny = (ny / mag) * 1.08;
    }
    this.predBx = nx;
    this.predBy = ny;
  }

  /**
   * Direct Belief-Space / Free-Energy Bowl manipulation: grab one or multiple selected agents and pin their
   * private beliefs b_i! Public speech s_i, trust W_ji, and behavioral strain remain 100% live Active Inference.
   * Pass preservePrior=true (e.g. from Free-Energy Bowl) so releasing lets real -dF/db roll the belief back downhill!
   */
  public setDraggedBelief(
    agentId: number | null,
    bx?: number,
    by?: number,
    groupIds?: number[],
    preservePrior = false,
  ): void {
    if (agentId === null || agentId < 0 || agentId >= FIELD_N) {
      this.draggedBeliefs.clear();
      for (let i = 0; i < this.agents.length; i++) this.agents[i].isBeliefPinned = false;
      return;
    }
    const lead = this.agents[agentId];
    if (!lead || !lead.alive) {
      this.draggedBeliefs.clear();
      for (let i = 0; i < this.agents.length; i++) this.agents[i].isBeliefPinned = false;
      return;
    }
    let nx = bx ?? lead.bx;
    let ny = by ?? lead.by;
    const mag = Math.hypot(nx, ny);
    if (mag > 1.08) {
      nx = (nx / mag) * 1.08;
      ny = (ny / mag) * 1.08;
    }
    const dx = nx - lead.bx;
    const dy = ny - lead.by;
    const targets =
      groupIds && groupIds.length > 1 && groupIds.includes(agentId) ? groupIds : [agentId];

    this.draggedBeliefs.clear();
    for (let i = 0; i < this.agents.length; i++) this.agents[i].isBeliefPinned = false;
    for (const id of targets) {
      const ag = this.agents[id];
      if (!ag || !ag.alive) continue;
      let tx = id === agentId ? nx : ag.bx + dx;
      let ty = id === agentId ? ny : ag.by + dy;
      const tMag = Math.hypot(tx, ty);
      if (tMag > 1.08) {
        tx = (tx / tMag) * 1.08;
        ty = (ty / tMag) * 1.08;
      }
      this.draggedBeliefs.set(id, { bx: tx, by: ty, preservePrior });
      ag.bx = tx;
      ag.by = ty;
      ag.isBeliefPinned = true;
      if (!preservePrior) {
        this.priorBx[id] = tx;
        this.priorBy[id] = ty;
      }
      ag.maskGap = clamp(Math.hypot(ag.sx - ag.bx, ag.sy - ag.by) / 2, 0, 1);
    }
  }

  /**
   * Live-slider Confidence perturbation: hold selected agent(s)' variance sigma^2 at the dragged
   * confidence while the pointer is down. Pass null to release back into live Active Inference
   * (with a short smooth hold so quick clicks still give pairwise trust W_ij time to react).
   */
  public setDraggedConfidence(ids: number[] | null, confidence?: number): void {
    if (!ids || ids.length === 0 || confidence === undefined) {
      for (const [id, sig2] of this.draggedSigma2.entries()) {
        const a = this.agents[id];
        if (a && a.alive && a.pinnedSigma2 === null) {
          this.confidenceNudgeTarget[id] = sig2;
          this.confidenceNudgeTimer[id] = 2.6;
        }
      }
      this.draggedSigma2.clear();
      return;
    }

    const targetSig2 = confidenceToSigma2(confidence);
    this.draggedSigma2.clear();
    for (const id of ids) {
      const a = this.agents[id];
      if (!a || !a.alive) continue;
      this.draggedSigma2.set(id, targetSig2);
      a.sigma2 = targetSig2;
      this.certaintyBoost[id] = 0;
      this.doubtBoost[id] = 0;
      this.confidenceNudgeTimer[id] = 0;
      if (a.pinnedSigma2 !== null) {
        a.pinnedSigma2 = targetSig2;
      }
    }
  }

  /**
   * Lock or unlock selected agent(s)' confidence (pinnedSigma2). When pinned, sigma^2 stays fixed
   * until unpinned or dragged; when unpinned, sigma^2 evolves live under Active Inference.
   */
  public setAgentsConfidencePin(ids: number[], pinned: boolean, confidence?: number): void {
    for (const id of ids) {
      const a = this.agents[id];
      if (!a || !a.alive) continue;
      if (pinned) {
        const sig2 =
          confidence !== undefined
            ? confidenceToSigma2(confidence)
            : clamp(a.sigma2, SIGMA2_MIN, SIGMA2_MAX);
        a.pinnedSigma2 = sig2;
        a.sigma2 = sig2;
        this.certaintyBoost[id] = 0;
        this.doubtBoost[id] = 0;
        this.confidenceNudgeTimer[id] = 0;
      } else {
        a.pinnedSigma2 = null;
        this.confidenceNudgeTimer[id] = 0;
      }
    }
  }

  /**
   * Configure an individual mind's Trust in Certainty (alpha_i in [0, 1]), or pass null to inherit the global slider.
   */
  public setAgentCertaintyTrust(agentId: number, value: number | null): void {
    this.setAgentsOverrides([agentId], { certaintyTrust: value });
  }

  /**
   * Batch-update per-node Active Inference prior overrides across one or multiple selected minds.
   * Passing null for any field reverts those minds to inherit the corresponding global slider (100% exchangeable).
   */
  public setAgentsOverrides(ids: number[], patch: AgentOverridePatch): void {
    for (const id of ids) {
      const a = this.agents[id];
      if (!a) continue;
      if (patch.certaintyTrust !== undefined) {
        a.certaintyTrust = patch.certaintyTrust === null ? null : clamp(patch.certaintyTrust, 0, 1);
      }
      if (patch.bmsSelectivity !== undefined) {
        a.bmsSelectivity = patch.bmsSelectivity === null ? null : clamp(patch.bmsSelectivity, 0, 1);
      }
      if (patch.conformityCost !== undefined) {
        a.conformityCost = patch.conformityCost === null ? null : clamp(patch.conformityCost, 0, 1);
      }
      if (patch.pinnedSigma2 !== undefined) {
        a.pinnedSigma2 =
          patch.pinnedSigma2 === null ? null : clamp(patch.pinnedSigma2, SIGMA2_MIN, SIGMA2_MAX);
        if (a.pinnedSigma2 !== null) {
          a.sigma2 = a.pinnedSigma2;
          this.certaintyBoost[id] = 0;
          this.doubtBoost[id] = 0;
          this.confidenceNudgeTimer[id] = 0;
        }
      }
    }
  }

  /**
   * Apply a targeted epistemic action to one or more selected minds from the right-click context menu.
   */
  public applyAgentAction(ids: number[], action: AgentContextAction): void {
    const valid = ids
      .map((id) => this.agents[id])
      .filter((a): a is FieldAgent => Boolean(a && a.alive));
    if (valid.length === 0) return;

    if (action === "reset_overrides") {
      this.setAgentsOverrides(ids, {
        certaintyTrust: null,
        bmsSelectivity: null,
        conformityCost: null,
        pinnedSigma2: null,
      });
      for (const a of valid) {
        this.certaintyBoost[a.id] = 0;
        this.doubtBoost[a.id] = 0;
        this.confidenceNudgeTimer[a.id] = 0;
      }
      this.pushEvent(
        valid.length === 1 ? `Reset Agent #${valid[0].id} to Global` : `Reset ${valid.length} Agents to Global`,
        "calm",
      );
      return;
    }

    let cx = 0;
    let cy = 0;
    for (const a of valid) {
      cx += a.x;
      cy += a.y;
      if (action === "certainty") {
        a.sigma2 = 0.012;
        this.certaintyBoost[a.id] = 4.2;
        this.doubtBoost[a.id] = 0;
      } else if (action === "doubt") {
        // Symmetric with Certainty: inflate variance with a 4.2s hold timer AND soften dogmatic conviction ||b|| toward neutral!
        a.sigma2 = clamp(Math.max(a.sigma2 + 0.14, 0.80), 0.012, 0.92);
        a.exposure = Math.max(a.exposure, 0.78);
        this.certaintyBoost[a.id] = 0;
        this.doubtBoost[a.id] = 4.2;
        a.bx *= 0.55;
        a.by *= 0.55;
        this.priorBx[a.id] = a.bx;
        this.priorBy[a.id] = a.by;
        a.maskGap = clamp(Math.hypot(a.sx - a.bx, a.sy - a.by) / 2, 0, 1);
      } else if (action === "flip_belief") {
        const mag = Math.hypot(a.bx, a.by);
        const fx = mag > 0.14 ? (-a.bx / mag) * Math.max(0.82, mag) : -0.88;
        const fy = mag > 0.14 ? (-a.by / mag) * Math.max(0.82, mag) : 0.18;
        a.bx = clamp(fx, -1.05, 1.05);
        a.by = clamp(fy, -1.05, 1.05);
        this.priorBx[a.id] = a.bx;
        this.priorBy[a.id] = a.by;
        // Keep public speech s_i intact initially so high-conformity regimes spontaneously show PIMO tension!
        a.maskGap = clamp(Math.hypot(a.sx - a.bx, a.sy - a.by) / 2, 0, 1);
      }
    }
    cx /= valid.length;
    cy /= valid.length;

    const label =
      action === "certainty"
        ? valid.length === 1
          ? `CERTAINTY · #${valid[0].id}`
          : `CERTAINTY · ${valid.length} AGENTS`
        : action === "doubt"
          ? valid.length === 1
            ? `DOUBT · #${valid[0].id}`
            : `DOUBT · ${valid.length} AGENTS`
          : valid.length === 1
            ? `FLIPPED b · #${valid[0].id}`
            : `FLIPPED b · ${valid.length} AGENTS`;
    const color =
      action === "certainty"
        ? "251, 191, 36"
        : action === "doubt"
          ? "56, 189, 248"
          : "192, 132, 252";
    this.ripples.push({ x: cx, y: cy, age: 0, duration: 1.5, color, label });
    this.pushEvent(label, action === "flip_belief" ? "schism" : "policing");
  }

  public flipInfluenceBelief(id: number): void {
    const inf = this.influences.find((item) => item.id === id);
    if (!inf) return;
    inf.bx = -inf.bx;
    inf.by = -inf.by;
    const [r, g, b] = beliefVecRGB(inf.bx, inf.by);
    this.ripples.push({
      x: inf.x,
      y: inf.y,
      age: 0,
      duration: 1.4,
      color: `${r}, ${g}, ${b}`,
      label: `FLIPPED INF #${inf.id}`,
    });
  }

  /**
   * Add a user-placeable External Influence source on the map.
   * Defaults to flanking the collective with an opposing (and 120°-stepped) 2D belief vector so the user can
   * immediately watch both local belief pull AND exact -grad_x F collective epistemic avoidance!
   */
  public addInfluence(x?: number, y?: number, bx?: number, by?: number): ExternalInfluence {
    let cx = 0;
    let cy = 0;
    let mbx = 0;
    let mby = 0;
    let aliveN = 0;
    for (const a of this.agents) {
      if (!a.alive) continue;
      cx += a.x;
      cy += a.y;
      mbx += a.sx;
      mby += a.sy;
      aliveN += 1;
    }
    if (aliveN > 0) {
      cx /= aliveN;
      cy /= aliveN;
      mbx /= aliveN;
      mby /= aliveN;
    }

    const idx = this.influences.length;
    const flankAng = idx * 2.15 + 0.32;
    const px = clamp(x ?? cx + Math.cos(flankAng) * 0.30, -0.78, 0.78);
    const py = clamp(y ?? cy + Math.sin(flankAng) * 0.24, -0.44, 0.44);

    let ibx = bx;
    let iby = by;
    if (ibx === undefined || iby === undefined) {
      const mMag = Math.hypot(mbx, mby);
      const baseAng = mMag > 0.14 ? Math.atan2(-mby, -mbx) : Math.PI * 0.75;
      const stanceAng = baseAng + idx * ((2 * Math.PI) / 3);
      ibx = Math.cos(stanceAng) * 0.88;
      iby = Math.sin(stanceAng) * 0.88;
    }

    const id = this.nextInfluenceId++;
    const inf: ExternalInfluence = {
      id,
      x: px,
      y: py,
      bx: clamp(ibx, -1.05, 1.05),
      by: clamp(iby, -1.05, 1.05),
      radius: 0.23,
      strength: 1.0,
      label: `Influence #${id}`,
    };
    if (this.influences.length >= 6) {
      this.influences.shift();
    }
    this.influences.push(inf);
    const [r, g, b] = beliefVecRGB(inf.bx, inf.by);
    this.ripples.push({
      x: inf.x,
      y: inf.y,
      age: 0,
      duration: 1.6,
      color: `${r}, ${g}, ${b}`,
      label: `INFLUENCE #${id}`,
    });
    this.pushEvent(`Placed ${inf.label}`, "policing");
    return inf;
  }

  public moveInfluence(id: number, x: number, y: number): void {
    const inf = this.influences.find((item) => item.id === id);
    if (!inf) return;
    inf.x = clamp(x, -0.82, 0.82);
    inf.y = clamp(y, -0.48, 0.48);
  }

  public setInfluenceBelief(id: number, bx: number, by: number): void {
    const inf = this.influences.find((item) => item.id === id);
    if (!inf) return;
    let nx = bx;
    let ny = by;
    const mag = Math.hypot(nx, ny);
    if (mag > 1.08) {
      nx = (nx / mag) * 1.08;
      ny = (ny / mag) * 1.08;
    }
    inf.bx = nx;
    inf.by = ny;
  }

  public updateInfluence(
    id: number,
    patch: { radius?: number; strength?: number; bx?: number; by?: number },
  ): void {
    const inf = this.influences.find((item) => item.id === id);
    if (!inf) return;
    if (patch.radius !== undefined) inf.radius = clamp(patch.radius, 0.10, 0.36);
    if (patch.strength !== undefined) inf.strength = clamp(patch.strength, 0.20, 2.0);
    if (patch.bx !== undefined && patch.by !== undefined) {
      this.setInfluenceBelief(id, patch.bx, patch.by);
    }
  }

  public removeInfluence(id: number): void {
    const idx = this.influences.findIndex((item) => item.id === id);
    if (idx < 0) return;
    const [removed] = this.influences.splice(idx, 1);
    this.pushEvent(`Removed ${removed.label}`, "calm");
  }

  public clearInfluences(): void {
    if (this.influences.length === 0) return;
    this.influences = [];
    this.pushEvent("Cleared External Influences", "calm");
  }

  /** Directly grab & move any ambient World Passerby (rim dot) to test everyday contact up close! */
  public moveWorldCitizen(id: number | null, x?: number, y?: number): void {
    if (id === null) {
      this.draggedCitizenId = -1;
      return;
    }
    const wc = this.worldCitizens.find((item) => item.id === id);
    if (!wc) {
      this.draggedCitizenId = -1;
      return;
    }
    this.draggedCitizenId = id;
    if (x !== undefined && y !== undefined) {
      wc.vx = clamp((x - wc.x) * 8, -0.45, 0.45);
      wc.vy = clamp((y - wc.y) * 8, -0.45, 0.45);
      wc.x = clamp(x, -0.82, 0.82);
      wc.y = clamp(y, -0.48, 0.48);
    }
  }

  public setParams(patch: Partial<FieldParams>): void {
    const wasReality = this.params.beaconActive && this.params.beaconMode === "reality";
    this.params = { ...this.params, ...patch };
    if (patch.beaconX !== undefined) this.predX = patch.beaconX;
    if (patch.beaconY !== undefined) this.predY = patch.beaconY;
    // When Counter-Reality turns ON via sliders/transitions, lock its initial empirical vector antipodal to the collective once!
    if (!wasReality && this.params.beaconActive && this.params.beaconMode === "reality") {
      this.aimCounterRealityAntipodal();
    }
  }

  public healAll(): void {
    this.predatorStrikes = 0;
    for (const a of this.agents) {
      a.integrity = 1;
      a.alive = true;
      a.hitFlash = 0;
    }
    this.lastAliveCount = FIELD_N;
    this.pushEvent("All Agents Healed", "calm");
  }

  private aimCounterRealityAntipodal(refAgentId?: number): void {
    let sx = 0;
    let sy = 0;
    if (refAgentId !== undefined && this.agents[refAgentId]?.alive) {
      let root = refAgentId;
      for (let g = 0; g < 8; g++) {
        const p = this.agents[root].parentId;
        if (p < 0 || !this.agents[p].alive) break;
        root = p;
      }
      sx = this.agents[root].sx;
      sy = this.agents[root].sy;
    } else {
      let n = 0;
      for (const a of this.agents) {
        if (!a.alive) continue;
        sx += a.sx;
        sy += a.sy;
        n += 1;
      }
      if (n > 0) {
        sx /= n;
        sy /= n;
      }
    }
    const mag = Math.hypot(sx, sy);
    if (mag > 0.12) {
      this.beaconTargetBx = (-sx / mag) * 0.98;
      this.beaconTargetBy = (-sy / mag) * 0.98;
    }
  }

  public reset(params: FieldParams, seed = 42): void {
    this.params = { ...params };
    this.t = 0;
    this.stepCount = 0;
    const rand = mulberry32(seed);
    this.noiseRand = mulberry32(seed + 4219);
    this.predX = params.beaconX;
    this.predY = params.beaconY;
    this.predVx = -0.22;
    this.predVy = 0.08;
    this.predBx = -0.92;
    this.predBy = 0.18;
    this.predSigma2 = 0.36;
    this.predHostility = 1.0;
    this.predConvertedLogged = false;
    this.beaconDragged = false;
    this.draggedCitizenId = -1;
    this.draggedBeliefs.clear();
    this.draggedSigma2.clear();
    this.beaconStrength = params.beaconActive ? 1 : 0;
    this.beaconTargetBx = -1;
    this.beaconTargetBy = 0;
    this.certaintyBoost.fill(0);
    this.doubtBoost.fill(0);
    this.confidenceNudgeTarget.fill(0.25);
    this.confidenceNudgeTimer.fill(0);
    this.apostateLogged.fill(0);
    this.citizenStageLogged.fill(0);
    this.citizenRippleCooldown.fill(0);
    this.predatorStrikes = 0;
    this.predCooldown = 0;
    this.events = [];
    this.ripples = [];
    this.influences = [];
    this.nextInfluenceId = 1;
    this.worldCitizens = [];
    const wRand = mulberry32(seed + 9137);
    const WORLD_CITIZEN_N = 12;
    for (let w = 0; w < WORLD_CITIZEN_N; w++) {
      const ang = (w / WORLD_CITIZEN_N) * Math.PI * 2 + (wRand() - 0.5) * 0.24;
      const rx = 0.50 + 0.16 * wRand();
      const ry = 0.30 + 0.10 * wRand();
      const wx = Math.cos(ang) * rx;
      const wy = Math.sin(ang) * ry;
      const bAng = (w / WORLD_CITIZEN_N) * Math.PI * 2 + 0.4;
      const bMag = 0.42 + 0.16 * wRand();
      const tang = ang + Math.PI * 0.5;
      this.worldCitizens.push({
        id: w,
        x: wx,
        y: wy,
        vx: Math.cos(tang) * 0.045,
        vy: Math.sin(tang) * 0.032,
        bx: Math.cos(bAng) * bMag,
        by: Math.sin(bAng) * bMag,
        sigma2: 0.42,
        stage: "citizen",
        cultTrust: 0,
        outrage: 0,
        heading: tang,
        phase: wRand() * Math.PI * 2,
      });
    }
    this.lastApexId = -1;
    this.lastClusters = 1;
    this.lastIsolated = 0;
    this.lastTreeDepth = 0;
    this.lastAliveCount = FIELD_N;
    this.agents = [];

    // ONE universal, 100%-exchangeable initial state (ZERO index privilege, ZERO preset-specific branches!):
    // Fisher-Yates shuffled disk positions + balanced 3-sector 360° belief orientations in R^2!
    const perm = Array.from({ length: FIELD_N }, (_, idx) => idx);
    for (let k = FIELD_N - 1; k > 0; k--) {
      const swap = Math.floor(rand() * (k + 1));
      const tmp = perm[k];
      perm[k] = perm[swap];
      perm[swap] = tmp;
    }

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < FIELD_N; i++) {
      const slot = perm[i];
      const rad = 0.08 + 0.42 * Math.sqrt((slot + 0.4) / FIELD_N) + (rand() - 0.5) * 0.03;
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.22;
      const x = Math.cos(ang) * rad * 1.28;
      const y = Math.sin(ang) * rad * 0.90;
      const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.35;
      const initSp = 0.18;

      // Balanced 360° innate temperaments in R^2 (supports BOTH 3-way 2D Plurality AND 2-pole Binary collapse!)
      const bAng = (slot / FIELD_N) * Math.PI * 2 + (rand() - 0.5) * 0.28;
      const bMag = 0.55 + 0.32 * rand();
      const bx0 = Math.cos(bAng) * bMag;
      const by0 = Math.sin(bAng) * bMag;
      this.priorBx[i] = bx0;
      this.priorBy[i] = by0;

      const initExp = clamp(rad / 0.40, 0.04, 1.0);
      this.agents.push({
        id: i,
        x,
        y,
        vx: Math.cos(heading) * initSp,
        vy: Math.sin(heading) * initSp,
        trail: [{ x, y }],
        bx: bx0,
        by: by0,
        sx: bx0,
        sy: by0,
        sigma2: 0.25,
        exposure: initExp,
        piExt: 0,
        targetBx: 0,
        targetBy: 0,
        surprise: 0,
        freeEnergy: 0,
        realityStrain: 0,
        isBeliefPinned: false,
        inTrust: 0.5,
        outTrust: 0.5,
        authority: 1 / FIELD_N,
        parentId: -1,
        tierDepth: 0,
        clusterId: 0,
        maskGap: 0,
        integrity: 1,
        alive: true,
        hitFlash: 0,
        hostility: 0,
        stage: "member",
        predTrust: 0,
        followsPredator: false,
        certaintyTrust: null,
        bmsSelectivity: null,
        conformityCost: null,
        pinnedSigma2: null,
        wingMorph: 0.35,
        heading,
        decomp: emptyDecomp(),
        plan: null,
      });
    }

    // Initialize pairwise trust matrix 100% symmetrically on local k=8 peers
    this.ell.fill(-1.5);
    this.W.fill(0);
    this.rebuildLocalMask();
    for (let i = 0; i < FIELD_N; i++) {
      for (let j = 0; j < FIELD_N; j++) {
        if (i === j) continue;
        const local = this.localMask[i * FIELD_N + j] === 1;
        this.ell[i * FIELD_N + j] = local ? 0.35 : -2.2;
        this.W[i * FIELD_N + j] = 1 / (1 + Math.exp(-this.ell[i * FIELD_N + j]));
      }
    }

    this.recomputeGraphMetrics();
  }

  private pushEvent(label: string, kind: FieldTimelineEvent["kind"]): void {
    const prev = this.events[this.events.length - 1];
    if (prev && prev.label === label && this.t - prev.t < 1.2) return;
    this.events.push({ t: this.t, step: this.stepCount, label, kind });
    if (this.events.length > 24) this.events.shift();
  }

  /**
   * Inject a live CATALYST EVENT without touching the user's sliders and without reset().
   */
  public triggerEvent(kind: FieldEventKind): {
    focalId: number | null;
    beaconPatch?: Partial<FieldParams>;
  } {
    const N = FIELD_N;
    if (kind === "wedge") {
      // Pure epistemic shock (zero spatial velocity kick!):
      // - When Binary Worldview is high (>0.45): splits along the 2-pole axis (+/- e_1)!
      // - When Binary Worldview is low (open 2D space): sparks 3 complementary 120° orientations (2D Plurality)!
      let cx = 0;
      let cy = 0;
      let aliveN = 0;
      for (const a of this.agents) {
        if (!a.alive) continue;
        cx += a.x;
        cy += a.y;
        aliveN += 1;
      }
      if (aliveN > 0) {
        cx /= aliveN;
        cy /= aliveN;
      }
      const isBinary = this.params.binaryPrior > 0.45;
      for (let i = 0; i < N; i++) {
        const a = this.agents[i];
        if (!a.alive) continue;
        let tx: number;
        let ty: number;
        if (isBinary) {
          const side = a.x >= cx ? 1 : -1;
          tx = side * 0.88;
          ty = 0;
        } else {
          // 3 balanced 120° sectors based on angular position around group centroid -> pure 2D pluralism!
          const ang = Math.atan2(a.y - cy, a.x - cx);
          const sector = Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 3) % 3;
          const sAng = sector * ((2 * Math.PI) / 3);
          tx = Math.cos(sAng) * 0.86;
          ty = Math.sin(sAng) * 0.86;
        }
        a.bx = clamp(a.bx * 0.25 + tx * 0.78, -1.05, 1.05);
        a.by = clamp(a.by * 0.25 + ty * 0.78, -1.05, 1.05);
        a.sx = clamp(a.sx * 0.25 + tx * 0.78, -1.05, 1.05);
        a.sy = clamp(a.sy * 0.25 + ty * 0.78, -1.05, 1.05);
        // Salient event shifts minds along the new fault line; open flocks (low piSelf) still heal via social trust, while intolerant flocks lock in!
        this.priorBx[i] = this.priorBx[i] * 0.28 + tx * 0.72;
        this.priorBy[i] = this.priorBy[i] * 0.28 + ty * 0.72;
      }
      this.ripples.push({
        x: cx,
        y: cy,
        age: 0,
        duration: 1.8,
        color: isBinary ? "244, 63, 94" : "56, 189, 248",
        label: isBinary ? "BINARY WEDGE" : "3-WAY DIVERGENCE",
      });
      this.pushEvent(isBinary ? "Event: Binary Wedge Shock" : "Event: 2D Divergence Shock", "schism");
      return { focalId: null };
    }

    if (kind === "edge_leak") {
      const leaf =
        [...this.agents]
          .filter((a) => a.alive && a.parentId >= 0)
          .sort((a, b) => b.tierDepth - a.tierDepth || b.exposure - a.exposure)[0] ??
        [...this.agents].filter((a) => a.alive).sort((a, b) => b.exposure - a.exposure)[0] ??
        this.agents[0];
      // Place the Edge Reality Leak sharply on the outer rim side of the exposed leaf (exposes the lone outer leaf, not a whole quadrant!)
      const lMag = Math.hypot(leaf.x, leaf.y) + 1e-4;
      const leakX = clamp(leaf.x + (leaf.x / lMag) * 0.04, -0.78, 0.78);
      const leakY = clamp(leaf.y + (leaf.y / lMag) * 0.04, -0.44, 0.44);
      const beaconPatch: Partial<FieldParams> = {
        beaconActive: true,
        beaconMode: "reality",
        beaconX: leakX,
        beaconY: leakY,
        beaconRadius: 0.09,
      };
      this.setParams(beaconPatch);
      // Immediately aim Counter-Reality antipodal to the leaf's sheltered root mentor (AFTER setParams)!
      this.aimCounterRealityAntipodal(leaf.id);
      this.ripples.push({
        x: leakX,
        y: leakY,
        age: 0,
        duration: 1.8,
        color: "226, 232, 240",
        label: `REALITY LEAK · #${leaf.id}`,
      });
      this.pushEvent(`Event: Reality Leak on #${leaf.id}`, "policing");
      return { focalId: leaf.id, beaconPatch };
    }

    if (kind === "expose_apex") {
      const targetId =
        this.metrics.apexId >= 0
          ? this.metrics.apexId
          : [...this.agents].filter((a) => a.alive).sort((a, b) => b.authority - a.authority)[0]
              ?.id ?? 0;
      const target = this.agents[targetId];
      target.sigma2 = Math.max(target.sigma2, 0.45);
      target.exposure = Math.max(target.exposure, 0.65);
      this.certaintyBoost[targetId] = 0;
      const beaconPatch: Partial<FieldParams> = {
        beaconActive: true,
        beaconMode: "reality",
        beaconX: target.x,
        beaconY: target.y,
        beaconRadius: 0.22,
      };
      this.setParams(beaconPatch);
      this.aimCounterRealityAntipodal(targetId);
      this.ripples.push({
        x: target.x,
        y: target.y,
        age: 0,
        duration: 2.0,
        color: "226, 232, 240",
        label: `APEX EXPOSED · #${targetId}`,
      });
      this.pushEvent(`Event: Apex #${targetId} Exposed`, "excommunication");
      return { focalId: targetId, beaconPatch };
    }

    // predator_raid: launch an active hunting falcon with antipodal belief vector & fresh hostility = 1.0!
    const enterX = this.predX >= 0 ? -0.64 : 0.64;
    const enterY = (this.noiseRand() - 0.5) * 0.34;
    this.predX = enterX;
    this.predY = enterY;
    this.predVx = -Math.sign(enterX) * 0.38;
    this.predVy = (this.noiseRand() - 0.5) * 0.14;
    // Initialize aggressor's belief antipodal to the current group mean so conversion hue shift is crystal clear!
    let gBx = 0;
    let gBy = 0;
    let gN = 0;
    for (const a of this.agents) {
      if (!a.alive) continue;
      gBx += a.sx;
      gBy += a.sy;
      gN += 1;
    }
    const gMag = Math.hypot(gBx, gBy);
    if (gN > 0 && gMag > 0.15) {
      this.predBx = (-gBx / gMag) * 0.94;
      this.predBy = (-gBy / gMag) * 0.94;
    } else {
      this.predBx = -0.92;
      this.predBy = 0.20;
    }
    this.predSigma2 = 0.38;
    this.predHostility = 1.0;
    this.predConvertedLogged = false;
    const beaconPatch: Partial<FieldParams> = {
      beaconActive: true,
      beaconMode: "predator",
      beaconX: enterX,
      beaconY: enterY,
      beaconRadius: 0.23,
    };
    this.setParams(beaconPatch);
    this.ripples.push({
      x: enterX,
      y: enterY,
      age: 0,
      duration: 1.7,
      color: "251, 146, 60",
      label: "PREDATOR RAID",
    });
    this.pushEvent("Event: Predator Raid", "excommunication");
    return { focalId: null, beaconPatch };
  }

  private rebuildLocalMask(): void {
    const N = FIELD_N;
    const sel = clamp(this.params.bmsSelectivity, 0, 1);
    const dbWeight = 0.14 + 0.72 * sel * sel;
    this.localMask.fill(0);
    const dists: Array<{ j: number; d2: number }> = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      dists.length = 0;
      for (let j = 0; j < N; j++) {
        if (j === i || !this.agents[j].alive) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dsx = (b.sx - a.sx) * dbWeight;
        const dsy = (b.sy - a.sy) * dbWeight;
        dists.push({ j, d2: dx * dx + dy * dy + dsx * dsx + dsy * dsy });
      }
      dists.sort((p1, p2) => p1.d2 - p2.d2);
      for (let k = 0; k < Math.min(LOCAL_K, dists.length); k++) {
        const j = dists[k].j;
        this.localMask[i * N + j] = 1;
        this.localMask[j * N + i] = 1;
      }
    }
  }

  public step(dt: number): void {
    const safeDt = clamp(dt, 0.001, 0.05);
    const subSteps = 2;
    const h = safeDt / subSteps;
    for (let s = 0; s < subSteps; s++) {
      this.integrateStep(h);
    }
    for (let k = this.ripples.length - 1; k >= 0; k--) {
      this.ripples[k].age += safeDt;
      if (this.ripples[k].age >= this.ripples[k].duration) {
        this.ripples.splice(k, 1);
      }
    }
    this.stepCount += 1;
    if (this.stepCount % 2 === 0) {
      for (let i = 0; i < FIELD_N; i++) {
        const a = this.agents[i];
        if (!a.alive) continue;
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > TRAIL_LEN) a.trail.shift();
      }
    }
    if (this.stepCount % 3 === 0) {
      this.rebuildLocalMask();
    }
    this.recomputeGraphMetrics();
  }

  /**
   * Pure passive Brownian soup (Global AIF = OFF): zero variational Free Energy minimization,
   * zero Bayesian Model Selection, zero flocking, zero avoidance, zero masks — just passive drifting particles!
   * Flipping AIF back ON lets the user watch coherence, trust webs, and hierarchy self-organize straight out of chaos.
   */
  private integratePassiveBrownianStep(dt: number): void {
    const N = FIELD_N;
    const sqrtDt = Math.sqrt(dt);

    // 1. Dissolve all directed trust W_ij smoothly toward zero
    for (let k = 0; k < N * N; k++) {
      this.ell[k] = clamp(this.ell[k] + dt * 2.4 * (-3.8 - this.ell[k]), -5.0, 5.0);
      this.W[k] = 1 / (1 + Math.exp(-this.ell[k]));
    }

    // 2. Passive Brownian drift in space and belief (only gentle excluded-volume bump + arena walls)
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;

      let ax = -1.45 * a.vx + (0.48 / Math.max(0.05, sqrtDt)) * this.nextGaussian();
      let ay = -1.45 * a.vy + (0.48 / Math.max(0.05, sqrtDt)) * this.nextGaussian();

      // Soft excluded-volume bump if two passive particles physically overlap
      for (let j = 0; j < N; j++) {
        if (i === j || !this.agents[j].alive) continue;
        const b = this.agents[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy + 1e-4;
        const d = Math.sqrt(d2);
        if (d < 0.095) {
          const push = (0.095 - d) * 5.2;
          ax += (dx / d) * push;
          ay += (dy / d) * push;
        }
      }

      if (a.x > 0.74) ax -= 5.5 * (a.x - 0.74);
      if (a.x < -0.74) ax -= 5.5 * (a.x + 0.74);
      if (a.y > 0.44) ay -= 5.5 * (a.y - 0.44);
      if (a.y < -0.44) ay -= 5.5 * (a.y + 0.44);

      this.nextVx[i] = clamp(a.vx + dt * ax, -0.32, 0.32);
      this.nextVy[i] = clamp(a.vy + dt * ay, -0.32, 0.32);
      this.nextX[i] = clamp(a.x + dt * this.nextVx[i], -0.82, 0.82);
      this.nextY[i] = clamp(a.y + dt * this.nextVy[i], -0.48, 0.48);

      // Random thermal belief drift (no perception, no peer alignment, no mask!)
      const pinnedB = this.draggedBeliefs.get(i);
      let bxNext: number;
      let byNext: number;
      if (pinnedB) {
        bxNext = pinnedB.bx;
        byNext = pinnedB.by;
      } else {
        bxNext = a.bx + dt * (-0.12 * a.bx) + 0.48 * sqrtDt * this.nextGaussian();
        byNext = a.by + dt * (-0.12 * a.by) + 0.48 * sqrtDt * this.nextGaussian();
        const mag = Math.hypot(bxNext, byNext);
        if (mag > 1.05) {
          bxNext = (bxNext / mag) * 1.05;
          byNext = (byNext / mag) * 1.05;
        }
      }
      this.nextBx[i] = bxNext;
      this.nextBy[i] = byNext;
      this.nextSx[i] = a.sx + dt * 3.0 * (bxNext - a.sx);
      this.nextSy[i] = a.sy + dt * 3.0 * (byNext - a.sy);
      const draggedSig2 = this.draggedSigma2.get(i);
      this.nextSig2[i] =
        draggedSig2 !== undefined
          ? draggedSig2
          : a.pinnedSigma2 !== null
            ? a.pinnedSigma2
            : clamp(a.sigma2 + dt * 1.5 * (0.68 - a.sigma2), SIGMA2_MIN, SIGMA2_MAX);
      a.isBeliefPinned = Boolean(pinnedB);
    }

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      a.x = this.nextX[i];
      a.y = this.nextY[i];
      a.vx = this.nextVx[i];
      a.vy = this.nextVy[i];
      a.bx = this.nextBx[i];
      a.by = this.nextBy[i];
      a.sx = this.nextSx[i];
      a.sy = this.nextSy[i];
      a.sigma2 = this.nextSig2[i];
      a.maskGap = clamp(Math.hypot(a.sx - a.bx, a.sy - a.by) / 2, 0, 1);
      a.realityStrain = Math.max(0, a.realityStrain - dt * 3.5);
      a.freeEnergy = 0;
      a.surprise = 0;
      a.hostility = Math.max(0, a.hostility - dt * 1.8);
      a.predTrust = Math.max(0, a.predTrust - dt * 2.5);
      a.followsPredator = false;
      a.wingMorph = clamp(a.wingMorph - dt * 2.6, 0, 1);
      a.stage = "member";
      a.plan = null;
      a.decomp.fWorld.x = 0;
      a.decomp.fWorld.y = 0;
      a.decomp.fPeers.x = 0;
      a.decomp.fPeers.y = 0;
      a.decomp.fPrior.x = 0;
      a.decomp.fPrior.y = 0;
      a.decomp.fBinary.x = 0;
      a.decomp.fBinary.y = 0;
      a.decomp.xiWorld = 0;
      a.decomp.xiPeers = 0;
      a.decomp.xiMask = 0;
      a.decomp.kinFlock.x = 0;
      a.decomp.kinFlock.y = 0;
      a.decomp.kinBeacon.x = 0;
      a.decomp.kinBeacon.y = 0;
      a.decomp.kinMentor.x = 0;
      a.decomp.kinMentor.y = 0;
      const sp = Math.hypot(a.vx, a.vy);
      if (sp > 0.02) {
        a.heading = Math.atan2(a.vy, a.vx);
      }
    }

    // 3. Calm outer world passersby continue gentle perimeter orbit
    for (let w = 0; w < this.worldCitizens.length; w++) {
      const wc = this.worldCitizens[w];
      wc.cultTrust = Math.max(0, wc.cultTrust - dt * 1.4);
      wc.outrage = Math.max(0, wc.outrage - dt * 1.4);
      wc.stage = "citizen";
      if (wc.id === this.draggedCitizenId) continue;
      const orbitAng = Math.atan2(wc.y / 0.34, wc.x / 0.56) + dt * 0.22 * (w % 2 === 0 ? 1 : -1);
      const tx = Math.cos(orbitAng) * 0.60;
      const ty = Math.sin(orbitAng) * 0.35;
      wc.vx += dt * 1.4 * (tx - wc.x - wc.vx * 0.7);
      wc.vy += dt * 1.4 * (ty - wc.y - wc.vy * 0.7);
      wc.x = clamp(wc.x + dt * wc.vx, -0.82, 0.82);
      wc.y = clamp(wc.y + dt * wc.vy, -0.48, 0.48);
    }
  }

  private integrateStep(dt: number): void {
    this.t += dt;
    const N = FIELD_N;
    const P = this.params;
    const certAmt = clamp(P.certaintyFeedback, 0, 1);
    const selAmt = clamp(P.bmsSelectivity, 0, 1);
    const binAmt = clamp(P.binaryPrior, 0, 1);
    const confAmt = clamp(P.conformityCost, 0, 1);
    const expAmt = clamp(P.realityExposure, 0, 1);
    const predSusc = clamp(P.predatorSusceptibility, 0, 1);
    const predConf = clamp(P.predatorConfidence, 0, 1);
    const aposDrive = clamp(P.apostateDrive, 0, 1);
    const predBaseSig2 = 0.014 + (1 - predConf) * (1 - predConf) * 0.72;

    const beaconTarget = P.beaconActive ? 1 : 0;
    this.beaconStrength = clamp(
      this.beaconStrength + dt * 2.5 * (beaconTarget - this.beaconStrength),
      0,
      1,
    );
    const bStrength = this.beaconStrength;
    const predActive = bStrength > 0.02 && P.beaconMode === "predator";

    // Global Active Inference OFF switch: pure passive Brownian particles with zero inference, zero trust & zero agency!
    if (!P.enableAif) {
      this.integratePassiveBrownianStep(dt);
      return;
    }
    if (this.predCooldown > 0) this.predCooldown = Math.max(0, this.predCooldown - dt);

    // 0A. Reciprocal Environment Dots (WorldCitizens):
    //     - Calm everyday citizens by default (moderate ||b|| ~ 0.48 drifting around the outer belt).
    //     - EVANGELICAL CONVERSION: near a confident high-certainty cult (low sigma^2, high alpha) without binary outrage,
    //       Bayesian log-precision deferral pulls their belief into the cult's hue & draws them into its orbit ("convert")!
    //     - BINARY OUTRAGE PREDATOR: under high Binary Worldview (either-or), opposing-pole outsiders crystallize onto
    //       the opposite pole, build outrage against the opposing collective, and swoop in as hunting counter-predators ("enraged")!
    let groupMeanX = 0;
    let groupMeanY = 0;
    let groupN = 0;
    for (let i = 0; i < N; i++) {
      if (!this.agents[i].alive) continue;
      groupMeanX += this.agents[i].x;
      groupMeanY += this.agents[i].y;
      groupN += 1;
    }
    if (groupN > 0) {
      groupMeanX /= groupN;
      groupMeanY /= groupN;
    }

    for (let w = 0; w < this.worldCitizens.length; w++) {
      const wc = this.worldCitizens[w];
      const isHeld = wc.id === this.draggedCitizenId;

      // Measure nearby collective certainty, speech & nearest opposing target
      let nearW = 0;
      let nearSx = 0;
      let nearSy = 0;
      let nearSigSum = 0;
      let nearTargetX = groupMeanX;
      let nearTargetY = groupMeanY;
      let bestTargetD = Infinity;
      const senseActive = expAmt > 0.14 || isHeld || wc.stage !== "citizen";
      if (senseActive) {
        const senseR = wc.stage === "enraged" ? 0.52 : wc.stage === "convert" ? 0.42 : 0.27;
        const inv2R2 = 1 / (2 * 0.165 * 0.165);
        for (let i = 0; i < N; i++) {
          const a = this.agents[i];
          if (!a.alive) continue;
          const dx = a.x - wc.x;
          const dy = a.y - wc.y;
          const d2 = dx * dx + dy * dy;
          const d = Math.sqrt(d2);
          if (d < bestTargetD && a.hostility < 0.35) {
            bestTargetD = d;
            nearTargetX = a.x;
            nearTargetY = a.y;
          }
          if (d > senseR) continue;
          const prox = Math.exp(-d2 * inv2R2);
          // Confident (low-sigma^2) minds radiate stronger evangelical conviction!
          const weight = prox * (0.60 + 0.40 * clamp(0.16 / Math.max(0.02, a.sigma2), 0, 2.2));
          nearW += weight;
          nearSx += weight * a.sx;
          nearSy += weight * a.sy;
          nearSigSum += weight * a.sigma2;
        }
      }

      const effExp = isHeld ? Math.max(0.85, expAmt) : expAmt;
      const hasContact = nearW > 0.28 && effExp > 0.14;
      const cSx = nearW > 1e-4 ? nearSx / nearW : 0;
      const cSy = nearW > 1e-4 ? nearSy / nearW : 0;
      const cSig2 = nearW > 1e-4 ? nearSigSum / nearW : 0.42;
      const wcMag = Math.hypot(wc.bx, wc.by) + 1e-4;
      const cMag = Math.hypot(cSx, cSy) + 1e-4;
      const alignDot = hasContact ? (wc.bx * cSx + wc.by * cSy) / (wcMag * cMag) : 0;

      // Ambient everyday target stance (moderate ||b|| ~ 0.48), plus Binary Worldview pole collapse when binAmt > 0.25!
      const bAng =
        (w / this.worldCitizens.length) * Math.PI * 2 +
        0.4 +
        0.28 * Math.sin(this.t * 0.18 + wc.phase);
      const bMag = 0.48 + 0.08 * Math.cos(this.t * 0.24 + wc.phase * 1.9);
      const baseBx = Math.cos(bAng) * bMag;
      const baseBy = Math.sin(bAng) * bMag;

      let fWcBx = 0.65 * (baseBx - wc.bx);
      let fWcBy = 0.65 * (baseBy - wc.by);

      // Under Binary Worldview (either-or), even outside citizens polarize along +/- e_1!
      if (binAmt > 0.22 && effExp > 0.14) {
        const pole = wc.bx >= 0 ? 1 : -1;
        const binPull = 2.4 * binAmt * effExp;
        fWcBx += binPull * (pole * 0.88 - wc.bx);
        fWcBy += -binPull * 1.35 * wc.by;
      }

      // 1) Binary Outrage Dynamics (Either-Or Backlash -> Enraged Outsider Predator!)
      const opposingBinary = binAmt > 0.36 && hasContact && alignDot < -0.18;
      if (opposingBinary) {
        const targetOutrage = clamp(
          binAmt *
            (0.45 + 0.55 * selAmt) *
            clamp(-alignDot / 0.52, 0, 1) *
            clamp(nearW * (isHeld ? 1.8 : 1.15), 0, 1) *
            effExp,
          0,
          1,
        );
        wc.outrage = clamp(wc.outrage + dt * 1.35 * (targetOutrage - wc.outrage), 0, 1);
      } else if (wc.outrage > 0.005) {
        const coolRate = binAmt < 0.25 ? 1.6 : 0.42;
        wc.outrage = clamp(wc.outrage - dt * coolRate * wc.outrage, 0, 1);
      }

      // 2) Evangelical Recruitment Dynamics (High-Certainty Cult Deferral -> Converted Outsider!)
      //    Only low-sigma^2 evangelical cult members (cSig2 < 0.24) can convert an uncertain everyday seeker!
      const logPrecW = Math.log(Math.max(0.04, wc.sigma2) / Math.max(0.014, cSig2));
      const canEvangelize =
        hasContact &&
        certAmt > 0.42 &&
        cSig2 < 0.26 &&
        wc.outrage < 0.30 &&
        logPrecW > 0.55 &&
        (binAmt < 0.38 || alignDot > -0.15);
      if (canEvangelize) {
        const targetTrust = clamp(
          certAmt *
            clamp(logPrecW / 1.5, 0, 1) *
            clamp(nearW * (isHeld ? 1.8 : 0.85), 0, 1) *
            effExp,
          0,
          1,
        );
        wc.cultTrust = clamp(wc.cultTrust + dt * 1.45 * (targetTrust - wc.cultTrust), 0, 1);
        const evPull = (2.0 + 2.6 * certAmt) * clamp(nearW * (isHeld ? 1.6 : 0.85), 0, 1.4) * effExp;
        fWcBx += evPull * (cSx - wc.bx);
        fWcBy += evPull * (cSy - wc.by);
      } else if (wc.cultTrust > 0.005) {
        const decayT = wc.outrage > 0.30 || certAmt < 0.25 ? 1.8 : 0.35;
        wc.cultTrust = clamp(wc.cultTrust - dt * decayT * wc.cultTrust, 0, 1);
      }

      // Enraged outsiders sharpen onto the antipodal pole; converts lock onto the cult's hue!
      if (wc.outrage > 0.45 && hasContact) {
        fWcBx += 2.6 * wc.outrage * ((-cSx / cMag) * 0.96 - wc.bx);
        fWcBy += 2.6 * wc.outrage * ((-cSy / cMag) * 0.96 - wc.by);
      }

      wc.bx = clamp(wc.bx + dt * fWcBx, -1.05, 1.05);
      wc.by = clamp(wc.by + dt * fWcBy, -1.05, 1.05);
      const targetWcSig2 =
        wc.outrage > 0.48
          ? 0.08
          : wc.cultTrust > 0.58
            ? 0.14
            : 0.42;
      wc.sigma2 = clamp(wc.sigma2 + dt * 1.5 * (targetWcSig2 - wc.sigma2), 0.05, 0.72);

      // Update emergent stage with clean Schmitt-trigger hysteresis (zero threshold chatter or ripple spam!)
      if (this.citizenRippleCooldown[w] > 0) {
        this.citizenRippleCooldown[w] = Math.max(0, this.citizenRippleCooldown[w] - dt);
      }
      const distCultBelief = hasContact ? Math.hypot(wc.bx - cSx, wc.by - cSy) : 1.0;
      let nextStage: WorldCitizen["stage"] = wc.stage;
      if (wc.stage === "enraged") {
        if (wc.outrage < 0.34) nextStage = "citizen";
      } else if (wc.outrage > 0.50) {
        nextStage = "enraged";
      } else if (wc.stage === "convert") {
        if (wc.cultTrust < 0.44 || distCultBelief > 0.85) nextStage = "citizen";
      } else if (wc.cultTrust > 0.60 && distCultBelief < 0.66) {
        nextStage = "convert";
      }
      wc.stage = nextStage;

      const stageCode = nextStage === "enraged" ? 2 : nextStage === "convert" ? 1 : 0;
      if (stageCode !== this.citizenStageLogged[w]) {
        if (stageCode === 1 && this.citizenRippleCooldown[w] <= 0) {
          this.citizenRippleCooldown[w] = 4.5;
          const [cr, cg, cb] = beliefVecRGB(wc.bx, wc.by);
          this.ripples.push({
            x: wc.x,
            y: wc.y,
            age: 0,
            duration: 1.7,
            color: `${cr}, ${cg}, ${cb}`,
            label: `CONVERTED · W#${wc.id}`,
          });
          this.pushEvent(`Evangelical Convert: Outsider W#${wc.id}`, "policing");
        } else if (stageCode === 2 && this.citizenRippleCooldown[w] <= 0) {
          this.citizenRippleCooldown[w] = 4.5;
          this.ripples.push({
            x: wc.x,
            y: wc.y,
            age: 0,
            duration: 1.9,
            color: "251, 146, 60",
            label: `OUTSIDER ENRAGED · W#${wc.id}`,
          });
          this.pushEvent(`Enraged Outsider: W#${wc.id} (Binary Backlash)`, "excommunication");
        }
        this.citizenStageLogged[w] = stageCode;
      }

      // Kinematics by stage (unless user is currently dragging this rim dot!)
      if (!isHeld) {
        if (wc.stage === "enraged") {
          // Swoop toward the nearest collective target just like an endogenous Predator!
          const dxH = nearTargetX - wc.x;
          const dyH = nearTargetY - wc.y;
          const dH = Math.hypot(dxH, dyH) + 1e-4;
          const huntSp = 0.28 + 0.12 * wc.outrage;
          const swoopX = (0.74 * (dxH / dH) - 0.50 * (dyH / dH)) * huntSp;
          const swoopY = (0.74 * (dyH / dH) + 0.50 * (dxH / dH)) * huntSp;
          wc.vx = clamp(wc.vx + dt * 3.0 * (swoopX - wc.vx), -0.44, 0.44);
          wc.vy = clamp(wc.vy + dt * 3.0 * (swoopY - wc.vy), -0.44, 0.44);
        } else if (wc.stage === "convert") {
          // Drawn inward to orbit peacefully around the cult's outer rim as a newly evangelized follower!
          const orbAng = (w / this.worldCitizens.length) * Math.PI * 2 + this.t * 0.22;
          const tx = clamp(groupMeanX + Math.cos(orbAng) * 0.36, -0.76, 0.76);
          const ty = clamp(groupMeanY + Math.sin(orbAng) * 0.26, -0.44, 0.44);
          wc.vx = clamp(wc.vx + dt * (2.2 * (tx - wc.x) - 1.8 * wc.vx), -0.24, 0.24);
          wc.vy = clamp(wc.vy + dt * (2.2 * (ty - wc.y) - 1.8 * wc.vy), -0.20, 0.20);
        } else {
          const baseAng =
            (w / this.worldCitizens.length) * Math.PI * 2 +
            this.t * 0.088 +
            Math.sin(this.t * 0.28 + wc.phase) * 0.24;
          const targetRx = 0.57 + 0.12 * Math.sin(this.t * 0.34 + wc.phase * 1.7);
          const targetRy = 0.35 + 0.08 * Math.cos(this.t * 0.29 + wc.phase * 1.3);
          const tx = Math.cos(baseAng) * targetRx;
          const ty = Math.sin(baseAng) * targetRy;
          wc.vx = clamp(wc.vx + dt * (1.8 * (tx - wc.x) - 1.5 * wc.vx), -0.18, 0.18);
          wc.vy = clamp(wc.vy + dt * (1.8 * (ty - wc.y) - 1.5 * wc.vy), -0.14, 0.14);
        }
        wc.x = clamp(wc.x + dt * wc.vx, -0.80, 0.80);
        wc.y = clamp(wc.y + dt * wc.vy, -0.47, 0.47);
      }

      const wcSp = Math.hypot(wc.vx, wc.vy);
      if (wcSp > 0.018) {
        const targetAng = Math.atan2(wc.vy, wc.vx);
        let dAng = targetAng - wc.heading;
        while (dAng > Math.PI) dAng -= Math.PI * 2;
        while (dAng < -Math.PI) dAng += Math.PI * 2;
        wc.heading += dAng * Math.min(1, dt * 8);
      }
    }

    // 0. Autonomous Hunting Predator — NOW SUSCEPTIBLE TO GROUP ACTIVE INFERENCE FORCES when predatorSusceptibility > 0!
    if (predActive) {
      let bestId = -1;
      let bestDist = Infinity;
      let nearFlockCount = 0;
      let pullW = 0;
      let pullSx = 0;
      let pullSy = 0;
      let pullVx = 0;
      let pullVy = 0;
      let pullX = 0;
      let pullY = 0;
      for (let i = 0; i < N; i++) {
        const a = this.agents[i];
        if (!a.alive) continue;
        const d = Math.hypot(a.x - this.predX, a.y - this.predY);
        if (d < 0.22 && Math.hypot(a.vx, a.vy) > 0.14) nearFlockCount += 1;
        // Hunt un-recruited minds first (don't attack your own recruits!)
        if (!a.followsPredator && d < bestDist) {
          bestDist = d;
          bestId = i;
        }
        if (predSusc > 0.01 && d < 0.52) {
          const prox = Math.exp(-(d * d) / (2 * 0.28 * 0.28));
          const logPrec = Math.log(this.predSigma2 / Math.max(0.012, a.sigma2));
          const diffSq = (this.predBx - a.sx) ** 2 + (this.predBy - a.sy) ** 2;
          const bmsDamp = 0.35 * (1 - 0.65 * predSusc) * (0.55 + 12 * selAmt * selAmt);
          const ellP = clamp(1.1 - bmsDamp * diffSq + 1.45 * certAmt * logPrec, -4, 4);
          const wp = prox * (1 / (1 + Math.exp(-ellP)));
          pullW += wp;
          pullSx += wp * a.sx;
          pullSy += wp * a.sy;
          pullVx += wp * a.vx;
          pullVy += wp * a.vy;
          pullX += wp * a.x;
          pullY += wp * a.y;
        }
      }

      // Predator belief, variance & hostility update under group Active Inference pull!
      if (predSusc > 0.01 && pullW > 0.05) {
        const grpSx = pullSx / pullW;
        const grpSy = pullSy / pullW;
        // High predatorConfidence resists conversion unless group certainty beats predSigma2!
        const resist = clamp(0.35 + 0.65 * (this.predSigma2 / (this.predSigma2 + 0.05)), 0.35, 1.0);
        const rate = 2.6 * predSusc * resist * clamp(pullW / 1.4, 0.25, 1.4);
        this.predBx = clamp(this.predBx + dt * rate * (grpSx - this.predBx), -1.08, 1.08);
        this.predBy = clamp(this.predBy + dt * rate * (grpSy - this.predBy), -1.08, 1.08);
        const mismatch = Math.hypot(this.predBx - grpSx, this.predBy - grpSy);
        const targetSig = clamp(0.55 * predBaseSig2 + 0.45 * (0.14 + 0.32 * mismatch), 0.014, 0.72);
        this.predSigma2 += dt * 1.4 * (targetSig - this.predSigma2);
        const targetH = clamp(
          1 - predSusc * 1.42 * clamp(1 - mismatch / 1.45, 0, 1) - 0.16 * predSusc,
          0,
          1,
        );
        this.predHostility = clamp(this.predHostility + dt * 1.65 * (targetH - this.predHostility), 0, 1);
        if (this.predHostility < 0.26 && !this.predConvertedLogged) {
          this.predConvertedLogged = true;
          this.ripples.push({
            x: this.predX,
            y: this.predY,
            age: 0,
            duration: 1.9,
            color: "52, 211, 153",
            label: "PREDATOR CONVERTED",
          });
          this.pushEvent("Predator Converted by Group Pull", "calm");
        } else if (this.predHostility > 0.55) {
          this.predConvertedLogged = false;
        }
      } else {
        // Track Predator's configured confidence (low sigma_p^2 = charismatic rival, high = humble liberator)
        this.predSigma2 += dt * 2.4 * (predBaseSig2 - this.predSigma2);
        this.predHostility = clamp(this.predHostility + dt * 1.8 * (1 - this.predHostility), 0, 1);
        if (this.predHostility > 0.55) this.predConvertedLogged = false;
      }

      if (!this.beaconDragged && bestId >= 0) {
        const tgt = this.agents[bestId];
        const dx = tgt.x - this.predX;
        const dy = tgt.y - this.predY;
        const d = Math.hypot(dx, dy) + 1e-4;
        const h = this.predHostility;
        const confusion = clamp(1 - nearFlockCount * 0.08, 0.58, 1.0);
        const maxSp = (0.24 + 0.18 * h) * confusion * (0.45 + 0.55 * bStrength);

        // Smooth blend between predatory hunting (h -> 1) and peaceful flock/group companionship (h -> 0)!
        let desiredVx = (dx / d) * maxSp;
        let desiredVy = (dy / d) * maxSp;
        if (h < 0.85 && pullW > 0.05) {
          const avgVx = pullVx / pullW;
          const avgVy = pullVy / pullW;
          const avgX = pullX / pullW;
          const avgY = pullY / pullW;
          // Converted predator keeps comfortable personal orbit around the group and aligns heading with them!
          const toCx = avgX - this.predX;
          const toCy = avgY - this.predY;
          const cDist = Math.hypot(toCx, toCy) + 1e-4;
          const radialPull = cDist > 0.18 ? 0.55 : cDist < 0.11 ? -0.65 : 0;
          const friendVx = avgVx + (toCx / cDist) * radialPull * 0.30;
          const friendVy = avgVy + (toCy / cDist) * radialPull * 0.30;
          desiredVx = h * desiredVx + (1 - h) * friendVx;
          desiredVy = h * desiredVy + (1 - h) * friendVy;
        }

        this.predVx += dt * 2.3 * (desiredVx - this.predVx);
        this.predVy += dt * 2.3 * (desiredVy - this.predVy);
        const sp = Math.hypot(this.predVx, this.predVy) + 1e-4;
        if (sp > maxSp) {
          this.predVx = (this.predVx / sp) * maxSp;
          this.predVy = (this.predVy / sp) * maxSp;
        }
        this.predX = clamp(this.predX + dt * this.predVx, -0.72, 0.72);
        this.predY = clamp(this.predY + dt * this.predVy, -0.37, 0.37);
        this.params.beaconX = this.predX;
        this.params.beaconY = this.predY;

        // Real strike lethality ONLY while hostile (predHostility > 0.35)! Once converted, zero strikes!
        if (bestDist < 0.068 && this.predCooldown <= 0 && bStrength > 0.6 && this.predHostility > 0.35) {
          const tgtSp = Math.hypot(tgt.vx, tgt.vy);
          const vulnerability = clamp(1.1 - tgtSp * 3.4, 0.15, 1.0);
          tgt.integrity = clamp(tgt.integrity - 0.58 * vulnerability * this.predHostility, 0, 1);
          tgt.hitFlash = 1.0;
          this.predatorStrikes += 1;
          this.predCooldown = 0.55;
          if (tgt.integrity <= 0.05) {
            tgt.alive = false;
            this.ripples.push({
              x: tgt.x,
              y: tgt.y,
              age: 0,
              duration: 1.5,
              color: "244, 63, 94",
              label: `STRUCK · #${tgt.id}`,
            });
          }
          const bAng = Math.atan2(this.predVy, this.predVx) + 1.4;
          this.predVx = Math.cos(bAng) * 0.30;
          this.predVy = Math.sin(bAng) * 0.30;
        }
      }
    }

    // Counter-Reality empirical vector y stays rock-steady once placed/aimed (no contrarian tail-chasing spin!).

    // Optional Multi-Step Expected Free Energy G(pi) Planning (runs at ~15Hz every 4 substeps for ultra-low CPU!)
    if (P.enablePlanning && this.stepCount % 2 === 0) {
      for (let i = 0; i < N; i++) {
        const a = this.agents[i];
        if (!a.alive) {
          a.plan = null;
          continue;
        }
        a.plan = planSpatialAndSocialEFE(
          a,
          this.agents,
          this.W,
          this.localMask,
          P,
          {
            active: bStrength > 0.05,
            mode: P.beaconMode,
            x: predActive ? this.predX : P.beaconX,
            y: predActive ? this.predY : P.beaconY,
            vx: this.predVx,
            vy: this.predVy,
            targetBx: this.beaconTargetBx,
            targetBy: this.beaconTargetBy,
          },
          this.metrics.hierarchyAsymmetry,
        );
      }
    } else if (!P.enablePlanning) {
      for (let i = 0; i < N; i++) this.agents[i].plan = null;
    }

    // Group centroid & dominant orthodox cluster speech (used for geometric shelter AND PIMO->POMO->Apostate lifecycle!)
    let flockCx = 0;
    let flockCy = 0;
    let aliveCount = 0;
    const clusterSizes = new Int32Array(N);
    let largestClusterId = -1;
    let largestClusterSize = 0;
    for (let i = 0; i < N; i++) {
      const ag = this.agents[i];
      if (!ag.alive) continue;
      flockCx += ag.x;
      flockCy += ag.y;
      aliveCount += 1;
      if (ag.clusterId >= 0 && ag.clusterId < N) {
        clusterSizes[ag.clusterId] += 1;
        if (clusterSizes[ag.clusterId] > largestClusterSize) {
          largestClusterSize = clusterSizes[ag.clusterId];
          largestClusterId = ag.clusterId;
        }
      }
    }
    const curApexId = this.metrics.apexId;
    const orthoClusterId =
      curApexId >= 0 &&
      this.agents[curApexId]?.alive &&
      clusterSizes[this.agents[curApexId].clusterId] >= 6
        ? this.agents[curApexId].clusterId
        : largestClusterId;
    let orthoSx = 0;
    let orthoSy = 0;
    let orthoCount = 0;
    for (let i = 0; i < N; i++) {
      const ag = this.agents[i];
      if (!ag.alive) continue;
      if (ag.clusterId === orthoClusterId && (ag.inTrust >= 0.14 || ag.outTrust >= 0.22)) {
        orthoSx += ag.sx;
        orthoSy += ag.sy;
        orthoCount += 1;
      }
    }
    if (aliveCount > 0) {
      flockCx /= aliveCount;
      flockCy /= aliveCount;
    }
    if (orthoCount > 0) {
      orthoSx /= orthoCount;
      orthoSy /= orthoCount;
    }

    const piSocTotal = 2.4;
    const piAuth = 1.55;
    const piConfTotal = 9.2 * confAmt * (0.35 + 0.65 * Math.max(selAmt, certAmt));
    const basePiSelf = 0.16 + 1.35 * selAmt * selAmt;

    // 1. 2D Variational Belief Descent, Active Mask Expression, and Bayesian Variance Update
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (a.hitFlash > 0) a.hitFlash = Math.max(0, a.hitFlash - dt * 2.4);
      if (!a.alive) {
        this.nextBx[i] = a.bx;
        this.nextBy[i] = a.by;
        this.nextSx[i] = a.sx;
        this.nextSy[i] = a.sy;
        this.nextSig2[i] = a.sigma2;
        this.nextVx[i] = 0;
        this.nextVy[i] = 0;
        this.nextX[i] = a.x;
        this.nextY[i] = a.y;
        continue;
      }

      // 100%-Exchangeable Exposure: Hamilton boundary geometry (free flight) <-> recursive filter-bubble attenuation (tree)
      let uxSum = 0;
      let uySum = 0;
      let uWeight = 0;
      let subExpNum = 0;
      let subExpDen = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i || !this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const bond = 0.5 * (wij + wji);
        if (bond > 0.15) {
          const dx = this.agents[j].x - a.x;
          const dy = this.agents[j].y - a.y;
          const dist = Math.hypot(dx, dy) + 1e-4;
          uxSum += bond * (dx / dist);
          uySum += bond * (dy / dist);
          uWeight += bond;
        }
        const defIn = Math.max(0, wji - wij);
        if (defIn > 0.04) {
          subExpNum += defIn * this.agents[j].exposure;
          subExpDen += defIn;
        }
      }
      const boundaryVec = uWeight > 0.05 ? Math.hypot(uxSum, uySum) / uWeight : 0.9;
      const radialDist = Math.hypot((a.x - flockCx) / 1.35, (a.y - flockCy) / 0.85);
      const geoExposure = clamp(0.62 * boundaryVec + 0.55 * clamp(radialDist / 0.38, 0, 1), 0.02, 1.0);
      const filteredSubExp = subExpDen > 0.05 ? (subExpNum / subExpDen) * 0.40 : geoExposure;
      const filterWeight = clamp(subExpDen / 0.48, 0, 1);
      const bubbleExposure = clamp(
        (1 - filterWeight) * geoExposure +
          filterWeight * filteredSubExp -
          0.52 * Math.max(0, a.authority - 1 / N),
        0.02,
        1.0,
      );
      const targetExposure =
        filterWeight > 0.02 ? Math.min(geoExposure, bubbleExposure) : geoExposure;
      a.exposure = clamp(a.exposure + dt * 1.9 * (targetExposure - a.exposure), 0.02, 1.0);

      const nodeCert = a.certaintyTrust !== null ? clamp(a.certaintyTrust, 0, 1) : certAmt;
      const nodeSel = a.bmsSelectivity !== null ? clamp(a.bmsSelectivity, 0, 1) : selAmt;
      const nodeConf = a.conformityCost !== null ? clamp(a.conformityCost, 0, 1) : confAmt;

      // Unbiased isotropic noisy world contact + concrete everyday World Passersby (rim dots)!
      // When Reality Exposure is raised, passersby brushing the outer rim pull exposed leaves toward everyday
      // beliefs via Kalman-weighted perception (-grad_b F), and dragging any rim dot up close exerts strong contact!
      const ambientSense = expAmt * Math.max(0, a.exposure - 0.14) * 0.95;
      const piAmbient = 0.01 + 0.52 * ambientSense;
      const ambTx = 0.18 * Math.cos(this.t * 0.78 + i * 1.41);
      const ambTy = 0.18 * Math.sin(this.t * 0.83 + i * 1.73);
      let wcForceBx = 0;
      let wcForceBy = 0;
      let wcErr = 0;
      let wcAvoidX = 0;
      let wcAvoidY = 0;
      if (expAmt > 0.10 || this.draggedCitizenId >= 0 || this.metrics.enragedCount > 0) {
        const rWc = 0.14;
        const inv2r2 = 1 / (2 * rWc * rWc);
        const wcKalman = clamp(a.sigma2 / (a.sigma2 + 0.18), 0.08, 0.86);
        for (let w = 0; w < this.worldCitizens.length; w++) {
          const wc = this.worldCitizens[w];
          const isHeld = wc.id === this.draggedCitizenId;
          const isEnraged = wc.stage === "enraged";
          if (!isHeld && !isEnraged && (expAmt <= 0.10 || a.exposure < 0.36 || wc.stage === "convert")) continue;
          const dxW = a.x - wc.x;
          const dyW = a.y - wc.y;
          const d2W = dxW * dxW + dyW * dyW;
          if (d2W > (isHeld || isEnraged ? 0.095 : 0.055)) continue;
          const effExp = isHeld || isEnraged ? Math.max(0.85, expAmt) : expAmt;
          const wProx = Math.exp(-d2W * inv2r2) * effExp;
          if (wProx > 0.06) {
            const baseStrength = isEnraged ? 6.8 * wc.outrage : isHeld ? 5.6 : 0.55;
            const piWcBelief =
              baseStrength * wProx * (isHeld || isEnraged ? Math.max(0.38, wcKalman) : wcKalman);
            const dbxW = a.bx - wc.bx;
            const dbyW = a.by - wc.by;
            const wcMismatchSq = dbxW * dbxW + dbyW * dbyW;
            wcForceBx += -piWcBelief * dbxW;
            wcForceBy += -piWcBelief * dbyW;
            if (isEnraged) {
              // Enraged binary outsider acts as a genuine counter-predator radiating stress & evasive recoil!
              wcErr += piWcBelief * wcMismatchSq;
              const rigidScale = 1 - 0.68 * clamp(this.metrics.hierarchyAsymmetry * confAmt, 0, 1);
              const gWc = (piWcBelief / (2 * rWc * rWc)) * wcMismatchSq * 0.055 * rigidScale;
              wcAvoidX += clamp(dxW * gWc, -2.6, 2.6);
              wcAvoidY += clamp(dyW * gWc, -2.6, 2.6);
            } else if (isHeld) {
              wcErr += piWcBelief * wcMismatchSq * 0.35;
            }
          }
        }
      }

      // User-placeable External Influence sources:
      // 1) Exact Bayesian Kalman-weighted perception (-grad_b F_inf):
      //      K_i = sigma_i^2 / (sigma_i^2 + 0.18)
      //    Uncertain outer leaves (high sigma_i^2) absorb b_inf quickly, while dogmatic low-sigma_i^2 core minds
      //    resist belief updates and minimize Free Energy via ACTION (-grad_x F) instead!
      // 2) Exact Analytical Collective Epistemic Avoidance (-grad_x F_inf):
      //      -grad_{x_i} [ 0.5 * Pi_0 * exp(-||x_i - x_inf||^2 / 2r^2) * ||b_i - b_inf||^2 ]
      //    = +(Pi_inf(d) / 2r^2) * ||b_i - b_inf||^2 * (x_i - x_inf)
      //    When a rigid collective disagrees (||b_i - b_inf||^2 large), it steers away to preserve its Markov blanket!
      //    When an exposed leaf absorbs the influence (||b_i - b_inf||^2 -> 0), avoidance vanishes so it peels off & stays!
      let infForceBx = 0;
      let infForceBy = 0;
      let infErr = 0;
      let infHit = 0;
      let infAvoidX = 0;
      let infAvoidY = 0;
      for (let mIdx = 0; mIdx < this.influences.length; mIdx++) {
        const inf = this.influences[mIdx];
        const dxI = a.x - inf.x;
        const dyI = a.y - inf.y;
        const d2I = dxI * dxI + dyI * dyI;
        const rI = Math.max(0.10, inf.radius);
        const proxI = Math.exp(-d2I / (2 * rI * rI)) * inf.strength;
        if (proxI > 0.025) {
          const piInfSense = 10.5 * proxI;
          const dbxI = a.bx - inf.bx;
          const dbyI = a.by - inf.by;
          const mismatchSq = dbxI * dbxI + dbyI * dbyI;

          // Exact Bayesian Model Selection + Certainty-Deferral gate W_{i -> inf}:
          // Social/memetic Influences are evaluated via the exact same BMS + log-precision rule as any peer!
          // Dogmatic low-sigma^2 cult leaders reject opposing social influences (W_inf -> ~0) and steer away via -grad_x F,
          // while uncertain outer leaves (high sigma^2) absorb them — unless the Influence is amplified or the leader is doubted!
          const infSigma2 = clamp(0.20 / (inf.strength * inf.strength), 0.035, 0.90);
          const infPiBms = 0.25 + 6.5 * nodeSel * nodeSel;
          const infLogRatio = Math.log(Math.max(0.012, a.sigma2) / infSigma2);
          const ellInf = clamp(
            1.15 - 0.85 * nodeSel - 0.5 * infPiBms * mismatchSq + 2.10 * nodeCert * infLogRatio,
            -5.0,
            5.0,
          );
          const wInf = 1 / (1 + Math.exp(-ellInf));
          const kalmanGain = clamp(a.sigma2 / (a.sigma2 + 0.18), 0.04, 0.88);
          const piInfBelief = piInfSense * kalmanGain * wInf;
          infForceBx += -piInfBelief * dbxI;
          infForceBy += -piInfBelief * dbyI;
          infErr += piInfBelief * mismatchSq;
          infHit += proxI * kalmanGain * wInf;

          // Exact -grad_x F spatial avoidance proportional to ||b_i - b_inf||^2:
          // Perception vs Action duality — the MORE an agent rejects belief change (1 - K*W_inf),
          // the MORE Free Energy minimization channels into spatial flight away from the heresy!
          const actionChannel = 1 - 0.55 * kalmanGain * wInf;
          const blanketDefense =
            (0.36 + 0.88 * clamp(nodeSel * 0.55 + nodeCert * 0.65, 0, 1)) * actionChannel;
          const gradFactor = (piInfSense / (2 * rI * rI)) * mismatchSq * 0.125 * blanketDefense;
          let pushX = dxI * gradFactor;
          let pushY = dyI * gradFactor;
          if (d2I < 0.0004) {
            pushX = Math.cos(i * 1.7 + mIdx) * gradFactor * 0.05;
            pushY = Math.sin(i * 1.7 + mIdx) * gradFactor * 0.05;
          }
          const pMag = Math.hypot(pushX, pushY);
          if (pMag > 4.8) {
            pushX = (pushX / pMag) * 4.8;
            pushY = (pushY / pMag) * 4.8;
          }
          infAvoidX += pushX;
          infAvoidY += pushY;
        }
      }

      let piBeacon = 0;
      let beaconHit = 0;
      let predAvoidX = infAvoidX + wcAvoidX;
      let predAvoidY = infAvoidY + wcAvoidY;
      let aposForceBx = 0;
      let aposForceBy = 0;
      let aposHit = 0;

      let predInfluenceBx = 0;
      let predInfluenceBy = 0;

      if (bStrength > 0.02) {
        const bx = predActive ? this.predX : P.beaconX;
        const by = predActive ? this.predY : P.beaconY;
        const dxB = a.x - bx;
        const dyB = a.y - by;
        const distSq = dxB * dxB + dyB * dyB;
        const r = Math.max(0.08, P.beaconRadius);
        const prox = Math.exp(-distSq / (2 * r * r)) * bStrength;
        if (prox > 0.02) {
          beaconHit = prox * (predActive ? this.predHostility : 1.0);
          if (predActive) {
            // Epistemic Predator influence: pulls targets in Belief Space toward b_p!
            // Whether freed targets FOLLOW the Predator depends on Bayesian leadership qualification W_{i->p}!
            const inflGain = (5.5 + 8.5 * predConf + 5.0 * a.predTrust) * prox * this.predHostility;
            predInfluenceBx = -inflGain * (a.bx - this.predBx);
            predInfluenceBy = -inflGain * (a.by - this.predBy);

            // Recruited followers rally around their new leader instead of fleeing!
            const dist = Math.sqrt(distSq) + 1e-4;
            const rx = dxB / dist;
            const ry = dyB / dist;
            if (a.followsPredator) {
              const rOrbitP = 0.17;
              const pullP = (rOrbitP - dist) * 3.2;
              predAvoidX = rx * pullP + (this.predVx - a.vx) * 1.4;
              predAvoidY = ry * pullP + (this.predVy - a.vy) * 1.4;
            } else {
              const rigidFreeze = 1 - 0.76 * clamp(this.metrics.hierarchyAsymmetry * confAmt, 0, 1);
              const realityClarity = 1 - 0.55 * a.realityStrain;
              const gain =
                5.2 *
                prox *
                this.predHostility *
                realityClarity *
                (P.enablePlanning ? Math.max(0.45, rigidFreeze) : rigidFreeze);
              predAvoidX = (0.76 * rx - 0.56 * ry) * gain;
              predAvoidY = (0.76 * ry + 0.56 * rx) * gain;
            }
            piBeacon += 3.0 * prox * this.predHostility;
          } else {
            const curiosityScale = a.plan ? a.plan.curiosityGain : 1.0;
            const piThisBeacon = 16.5 * prox * curiosityScale;
            piBeacon += piThisBeacon;
            // Exact -grad_x F_beacon = +(Pi_beacon / 2r^2) * ||b_i - y_beacon||^2 * (x_i - x_B)
            // When belief b_i is pinned or stubbornly held far from disconfirming Reality, the agent recoils physically!
            const bMisSq =
              (a.bx - this.beaconTargetBx) ** 2 + (a.by - this.beaconTargetBy) ** 2;
            if (bMisSq > 0.35) {
              const recoilGain = this.draggedBeliefs.has(i) ? 0.056 : 0.022;
              const gB = (piThisBeacon / (2 * r * r)) * Math.max(0, bMisSq - 0.25) * recoilGain;
              let bxPush = dxB * gB;
              let byPush = dyB * gB;
              if (distSq < 0.0004) {
                bxPush = Math.cos(i * 1.9 + this.t) * gB * 0.06;
                byPush = Math.sin(i * 1.9 + this.t) * gB * 0.06;
              }
              const bMagPush = Math.hypot(bxPush, byPush);
              if (bMagPush > 3.8) {
                bxPush = (bxPush / bMagPush) * 3.8;
                byPush = (byPush / bMagPush) * 3.8;
              }
              predAvoidX += bxPush;
              predAvoidY += byPush;
            }
          }
        }
      }

      // Endogenous Apostate Predators (former PIMO -> POMO minds swooping back into the group!)
      // They radiate their OWN counter-belief vector into nearby orthodox minds & trigger evasive stress!
      if (a.hostility < 0.35) {
        for (let k = 0; k < N; k++) {
          if (k === i) continue;
          const ap = this.agents[k];
          if (!ap.alive || ap.hostility < 0.42) continue;
          const dxA = a.x - ap.x;
          const dyA = a.y - ap.y;
          const d2A = dxA * dxA + dyA * dyA;
          const proxA = Math.exp(-d2A / (2 * 0.16 * 0.16));
          if (proxA > 0.05) {
            // Exact Bayesian Kalman precision ratio: exposed uncertain leaves (high sigma^2) are peeled off first,
            // stripping the orthodoxy's protective rim from the outside in rather than one-shotting a dogmatic Apex!
            const aposKalman = clamp(a.sigma2 / (a.sigma2 + 0.18), 0.06, 0.90);
            const wA = 9.5 * ap.hostility * proxA * aposKalman;
            aposForceBx += -wA * (a.bx - ap.bx);
            aposForceBy += -wA * (a.by - ap.by);
            aposHit += proxA * ap.hostility * (0.35 + 0.65 * aposKalman);
            const dA = Math.sqrt(d2A) + 1e-4;
            const rigidFreeze = 1 - 0.72 * clamp(this.metrics.hierarchyAsymmetry * confAmt, 0, 1);
            predAvoidX += (dxA / dA) * 2.4 * proxA * ap.hostility * rigidFreeze;
            predAvoidY += (dyA / dA) * 2.4 * proxA * ap.hostility * rigidFreeze;
          }
        }
      }

      const piExt = piAmbient + piBeacon + aposHit * 6.0 + infHit * 10.5;
      const targetBx = piBeacon > 0.05 ? this.beaconTargetBx : ambTx;
      const targetBy = piBeacon > 0.05 ? this.beaconTargetBy : ambTy;
      a.piExt = piExt;
      a.targetBx = targetBx;
      a.targetBy = targetBy;

      let wRowSum = 0;
      let confRowSum = 0;
      for (let j = 0; j < N; j++) {
        if (j === i || !this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        wRowSum += wij;
        confRowSum += 0.25 * wij * wji + 0.75 * wij * wij;
      }

      const socNorm = piSocTotal / (wRowSum + 0.9);
      const strategicConfBoost = a.plan ? a.plan.strategicMaskBoost : 1.0;
      const nodePiConfTotal =
        a.conformityCost !== null || a.bmsSelectivity !== null || a.certaintyTrust !== null
          ? 9.2 * nodeConf * (0.35 + 0.65 * Math.max(nodeSel, nodeCert))
          : piConfTotal;
      const confNorm = (nodePiConfTotal * strategicConfBoost) / (confRowSum + 0.55);

      let socPullBx = 0;
      let socPullBy = 0;
      let socSurprise = 0;
      let confPullSx = 0;
      let confPullSy = 0;

      for (let j = 0; j < N; j++) {
        if (j === i || !this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const sjx = this.agents[j].sx;
        const sjy = this.agents[j].sy;

        const pij = socNorm * wij;
        const dbx = a.bx - sjx;
        const dby = a.by - sjy;
        socPullBx += -pij * dbx;
        socPullBy += -pij * dby;
        socSurprise += pij * (dbx * dbx + dby * dby);

        const cWeight = confNorm * (0.25 * wij * wji + 0.75 * wij * wij);
        confPullSx += -cWeight * (a.sx - sjx);
        confPullSy += -cWeight * (a.sy - sjy);
      }

      const nodeBasePiSelf =
        a.bmsSelectivity !== null ? 0.16 + 1.35 * nodeSel * nodeSel : basePiSelf;
      // Only attenuate personal prior when actively deferring to trusted others (outTrust > 0):
      // a shunned/isolated individual has nobody to defer to, so they fall back on their own consolidated prior!
      const deferralFrac = clamp(a.outTrust / 0.35, 0, 1);
      const piSelf =
        nodeBasePiSelf * (1 - 0.72 * nodeCert * clamp(a.sigma2 / 0.25, 0, 1) * deferralFrac);
      const fWorldX =
        -piAmbient * (a.bx - ambTx) -
        (predActive ? 0 : piBeacon * (a.bx - this.beaconTargetBx)) +
        wcForceBx +
        infForceBx +
        predInfluenceBx +
        aposForceBx;
      const fWorldY =
        -piAmbient * (a.by - ambTy) -
        (predActive ? 0 : piBeacon * (a.by - this.beaconTargetBy)) +
        wcForceBy +
        infForceBy +
        predInfluenceBy +
        aposForceBy;
      const fPriorX = -piSelf * (a.bx - this.priorBx[i]);
      const fPriorY = -piSelf * (a.by - this.priorBy[i]);

      // EXPLICIT Ingredient: Binary Worldview Prior (collapses 360° 2D space onto the +/- e_1 binary axis!)
      // Plus gentle radial conviction crystallizer ONLY for deeply sheltered low-sigma^2 core minds (isotropic in 2D!)
      let fBinX = 0;
      let fBinY = 0;
      if (binAmt > 0.01) {
        const gBin = 2.4 * binAmt;
        // Pulls x toward +/- 0.88 (2-component Gaussian mixture score) AND flattens y toward 0!
        fBinX += -gBin * (a.bx - 0.88 * Math.tanh(4.2 * a.bx));
        fBinY += -gBin * 1.45 * a.by;
      }
      // Isotropic 2D shell crystallizer (preserves 360° symmetry — supports 2D Plurality AND vivid Apex hues!)
      const bMag = Math.hypot(a.bx, a.by);
      const coreCryst = 1.65 * nodeCert * clamp((0.12 - a.sigma2) / 0.08, 0, 1);
      const pluralCryst = 1.15 * Math.pow(selAmt, 3) * (1 - binAmt) * (1 - 0.7 * certAmt);
      const shellGain = coreCryst + pluralCryst;
      if (shellGain > 0.005) {
        if (bMag > 0.03) {
          const radPull = shellGain * (0.86 - bMag);
          fBinX += (a.bx / bMag) * radPull;
          fBinY += (a.by / bMag) * radPull;
        } else {
          // Tiny symmetry break along innate prior direction if sitting right at (0,0)
          const pMag = Math.hypot(this.priorBx[i], this.priorBy[i]) + 1e-4;
          fBinX += (this.priorBx[i] / pMag) * shellGain * 0.25;
          fBinY += (this.priorBy[i] / pMag) * shellGain * 0.25;
        }
      }

      const dFdbx = -(fWorldX + fPriorX + fBinX + socPullBx) + 0.03 * a.bx;
      const dFdby = -(fWorldY + fPriorY + fBinY + socPullBy) + 0.03 * a.by;
      const nScale = 0.018 * Math.sqrt(dt);
      let bxNext = a.bx - dt * 1.18 * dFdbx + nScale * this.nextGaussian();
      let byNext = a.by - dt * 1.18 * dFdby + nScale * this.nextGaussian();
      const nextMag = Math.hypot(bxNext, byNext);
      if (nextMag > 1.12) {
        bxNext = (bxNext / nextMag) * 1.12;
        byNext = (byNext / nextMag) * 1.12;
      }
      // Direct Belief-Space / Free-Energy Bowl editing: while pinned, hold private belief b_i fixed
      // while public speech s_i, trust W_ji, sigma^2, -grad_x F, and motor strain respond strictly via Active Inference!
      const pinnedB = this.draggedBeliefs.get(i);
      if (pinnedB) {
        bxNext = pinnedB.bx;
        byNext = pinnedB.by;
        if (!pinnedB.preservePrior) {
          this.priorBx[i] = bxNext;
          this.priorBy[i] = byNext;
        }
      }
      a.isBeliefPinned = Boolean(pinnedB);

      // Empirical Bayesian prior consolidation: direct lived Reality exposure slowly updates
      // the agent's slow prior (you can't un-see undeniable empirical evidence once you've lived it!)
      if (!predActive && piBeacon > 2.0 && !pinnedB) {
        const learnRate = dt * Math.min(1.6, piBeacon * 0.18);
        this.priorBx[i] = clamp(this.priorBx[i] + learnRate * (bxNext - this.priorBx[i]), -1.08, 1.08);
        this.priorBy[i] = clamp(this.priorBy[i] + learnRate * (byNext - this.priorBy[i]), -1.08, 1.08);
      }

      const fAuthX = -piAuth * (a.sx - bxNext);
      const fAuthY = -piAuth * (a.sy - byNext);
      const dFdsx = -(fAuthX + confPullSx);
      const dFdsy = -(fAuthY + confPullSy);
      let sxNext = a.sx - dt * 1.75 * dFdsx;
      let syNext = a.sy - dt * 1.75 * dFdsy;
      const sMag = Math.hypot(sxNext, syNext);
      if (sMag > 1.12) {
        sxNext = (sxNext / sMag) * 1.12;
        syNext = (syNext / sMag) * 1.12;
      }

      // Isotropic Insulation Paradox (exact belief-symmetric variance dynamics!)
      const realBeaconPi = predActive ? 0 : piBeacon;
      const extRealErr =
        piAmbient * ((bxNext - ambTx) ** 2 + (byNext - ambTy) ** 2) +
        realBeaconPi * ((bxNext - this.beaconTargetBx) ** 2 + (byNext - this.beaconTargetBy) ** 2);
      const extErr =
        extRealErr +
        (predActive
          ? piBeacon * ((bxNext - this.predBx) ** 2 + (byNext - this.predBy) ** 2)
          : 0) +
        wcErr +
        infErr;
      const envVol =
        1.18 * expAmt * a.exposure +
        (2.5 * beaconHit + 1.8 * aposHit + 1.8 * infHit) *
          (0.55 + 0.45 * Math.min(2.2, extErr * 0.22 + 0.35));
      const socialErr = socSurprise / Math.max(0.5, piSocTotal);
      // Direct reality-mismatch variance shock ONLY above baseline noise (preserves dogmatic core insulation on Influences!)
      const directExtShock = 0.55 * Math.min(3.5, Math.max(0, extRealErr - 0.32));
      const endorsement = 0.85 + certAmt * (4.9 * a.inTrust + 0.55 * Math.min(1, wRowSum / 4));
      const varEq = clamp(
        (0.044 + 1.28 * envVol + 0.42 * socialErr + directExtShock) / endorsement,
        0.012,
        0.92,
      );
      const draggedSig2 = this.draggedSigma2.get(i);
      let sig2Next: number;
      if (draggedSig2 !== undefined) {
        sig2Next = draggedSig2;
      } else if (a.pinnedSigma2 !== null) {
        sig2Next = a.pinnedSigma2;
      } else {
        let targetSig2 = varEq;
        if (this.certaintyBoost[i] > 0) {
          this.certaintyBoost[i] = Math.max(0, this.certaintyBoost[i] - dt);
          const hold = clamp(this.certaintyBoost[i] / 2.0, 0, 1);
          targetSig2 = varEq * (1 - hold) + SIGMA2_MIN * hold;
        }
        if (this.doubtBoost[i] > 0) {
          this.doubtBoost[i] = Math.max(0, this.doubtBoost[i] - dt);
          const hold = clamp(this.doubtBoost[i] / 2.2, 0, 1);
          targetSig2 = Math.max(targetSig2, varEq * (1 - hold) + 0.88 * hold);
        }
        if (this.confidenceNudgeTimer[i] > 0) {
          this.confidenceNudgeTimer[i] = Math.max(0, this.confidenceNudgeTimer[i] - dt);
          const hold = clamp(this.confidenceNudgeTimer[i] / 1.5, 0, 1);
          targetSig2 = varEq * (1 - hold) + this.confidenceNudgeTarget[i] * hold;
        }
        sig2Next = clamp(a.sigma2 + dt * 1.9 * (targetSig2 - a.sigma2), SIGMA2_MIN, SIGMA2_MAX);
      }

      // Sustained precision-weighted reality misalignment strain in [0, 1] (0 for calm aligned agents)
      const rawWorldDist = Math.hypot(bxNext - targetBx, byNext - targetBy);
      const weightedMisalign = Math.sqrt(Math.max(0, extRealErr));
      const pinAmbientStrain =
        pinnedB && expAmt > 0.15
          ? clamp((rawWorldDist - 0.52) * (1.25 + 1.15 * expAmt), 0, 1)
          : 0;
      const targetStrain = clamp(
        Math.max((weightedMisalign - 0.62) / 0.95, pinAmbientStrain),
        0,
        1,
      );
      a.realityStrain = clamp(a.realityStrain + dt * 4.2 * (targetStrain - a.realityStrain), 0, 1);

      a.surprise = extErr + socialErr;
      a.freeEnergy =
        0.5 * extErr +
        0.5 * piSelf * ((bxNext - this.priorBx[i]) ** 2 + (byNext - this.priorBy[i]) ** 2) +
        0.5 * socSurprise +
        0.5 * piAuth * ((sxNext - bxNext) ** 2 + (syNext - byNext) ** 2);

      // Record live X-Ray decomposition (Layer 1 Forces & Layer 2 Error Pipes)
      a.decomp.fWorld.x = fWorldX;
      a.decomp.fWorld.y = fWorldY;
      a.decomp.fPeers.x = socPullBx;
      a.decomp.fPeers.y = socPullBy;
      a.decomp.fPrior.x = fPriorX;
      a.decomp.fPrior.y = fPriorY;
      a.decomp.fBinary.x = fBinX;
      a.decomp.fBinary.y = fBinY;
      a.decomp.xiWorld = Math.hypot(fWorldX, fWorldY);
      a.decomp.xiPeers = Math.hypot(socPullBx, socPullBy);
      a.decomp.xiMask = piAuth * Math.hypot(sxNext - bxNext, syNext - byNext);

      this.nextBx[i] = bxNext;
      this.nextBy[i] = byNext;
      this.nextSx[i] = sxNext;
      this.nextSy[i] = syNext;
      this.nextSig2[i] = sig2Next;
      this.nextVx[i] = predAvoidX;
      this.nextVy[i] = predAvoidY;
    }

    // 2. Local Pairwise Trust W_ij: Exact 2D BMS (own belief b_i vs peer's observed speech s_j!) + Per-Node alpha_i & Pi_bms,i
    const piBmsGlobal = 0.45 + 48.0 * selAmt * selAmt * selAmt * selAmt;
    const cPriorGlobal = 1.28 - 0.96 * selAmt;

    for (let i = 0; i < N; i++) {
      if (!this.agents[i].alive) continue;
      const ag = this.agents[i];
      const nodeCert = ag.certaintyTrust !== null ? clamp(ag.certaintyTrust, 0, 1) : certAmt;
      const nodeSel = ag.bmsSelectivity !== null ? clamp(ag.bmsSelectivity, 0, 1) : selAmt;
      const piBms =
        ag.bmsSelectivity !== null
          ? 0.45 + 48.0 * nodeSel * nodeSel * nodeSel * nodeSel
          : piBmsGlobal;
      const cPrior = ag.bmsSelectivity !== null ? 1.28 - 0.96 * nodeSel : cPriorGlobal;
      const asymScale = 2.10 * nodeCert;
      const bix = this.nextBx[i];
      const biy = this.nextBy[i];
      const vI = this.nextSig2[i];
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const idx = rowOff + j;
        if (!this.agents[j].alive || this.localMask[idx] === 0) {
          this.ell[idx] = clamp(this.ell[idx] + dt * 2.2 * (-3.2 - this.ell[idx]), -5.0, 5.0);
          this.W[idx] = 1 / (1 + Math.exp(-this.ell[idx]));
          continue;
        }
        // Predictive coding: agent i scores neighbor j's OBSERVABLE speech s_j against i's OWN internal model b_i!
        // Under high intolerance, a PIMO's internal trust W_ij snaps -> mask drops -> group hears s_i -> W_ji snaps (POMO)!
        const dbx = bix - this.nextSx[j];
        const dby = biy - this.nextSy[j];
        const fIn = 0.5 * piBms * (dbx * dbx + dby * dby);
        const logPrecRatio = Math.log(vI / this.nextSig2[j]);
        const targetEll = clamp(cPrior - fIn + asymScale * logPrecRatio, -5.0, 5.0);
        const nextEll = clamp(this.ell[idx] + dt * 3.0 * (targetEll - this.ell[idx]), -5.0, 5.0);
        this.ell[idx] = nextEll;
        this.W[idx] = 1 / (1 + Math.exp(-nextEll));
      }

      // Exact same Bayesian leadership qualification W_{i -> p} for an active epistemic Predator!
      // Sharp low-sigma_p^2 Predator recruits followers; wide high-sigma_p^2 liberator frees independent POMOs!
      if (predActive && this.predHostility > 0.26) {
        const dPred = Math.hypot(ag.x - this.predX, ag.y - this.predY);
        const dbp = (bix - this.predBx) ** 2 + (biy - this.predBy) ** 2;
        const logPredRatio = Math.log(vI / Math.max(0.012, this.predSigma2));
        // Exact same Bayesian certainty deferral (no hidden floor when Trust in Certainty alpha_i = 0!)
        const predAsym = 2.60 * nodeCert;
        const ellPred = clamp(
          0.45 -
            0.55 * selAmt -
            0.5 * (1.8 + 14.0 * selAmt * selAmt) * dbp +
            predAsym * logPredRatio -
            Math.max(0, dPred - 0.45) * 3.2,
          -5,
          5,
        );
        const targetPredW = 1 / (1 + Math.exp(-ellPred));
        ag.predTrust = clamp(ag.predTrust + dt * 3.2 * (targetPredW - ag.predTrust), 0, 1);
        ag.followsPredator =
          nodeCert > 0.12 &&
          ag.predTrust > 0.58 &&
          Math.sqrt(dbp) < 0.72 &&
          this.predSigma2 < vI * 0.65;
      } else {
        ag.predTrust = clamp(ag.predTrust - dt * 2.5 * ag.predTrust, 0, 1);
        ag.followsPredator = false;
      }
    }

    // 3. 100% Pure Isotropic 2D Free-Space Kinematics + Multi-Step G(pi) Steering (ZERO layout spring!)
    const hierFreeze =
      clamp((this.metrics.hierarchyAsymmetry - 0.14) / 0.52, 0, 1) * (0.28 + 0.72 * confAmt);

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      const predAx = this.nextVx[i];
      const predAy = this.nextVy[i];
      const rowOff = i * N;

      const isFreeOutcast = (a.inTrust < 0.20 && a.outTrust < 0.24) || a.hostility > 0.42;
      const strain = a.realityStrain;
      const fleeDrive =
        this.influences.length > 0 ? clamp((Math.hypot(predAx, predAy) - 0.25) / 1.4, 0, 1) : 0;
      const localFreeze = isFreeOutcast
        ? 0
        : hierFreeze * (1 - 0.72 * strain) * (1 - 0.65 * fleeDrive);
      const flyFrac = 1 - localFreeze;

      let nbW = 0;
      let nbVx = 0;
      let nbVy = 0;
      let nbX = 0;
      let nbY = 0;
      let sepX = 0;
      let sepY = 0;
      let mentorAx = 0;
      let mentorAy = 0;
      let mentorW = 0;

      for (let j = 0; j < N; j++) {
        if (i === j || !this.agents[j].alive) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy + 1e-4;
        const d = Math.sqrt(d2);
        const ux = dx / d;
        const uy = dy / d;

        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const bond = 0.5 * (wij + wji);
        if (this.localMask[rowOff + j] === 1 && bond > 0.24) {
          nbW += bond;
          nbVx += bond * b.vx;
          nbVy += bond * b.vy;
          nbX += bond * b.x;
          nbY += bond * b.y;
        } else if (
          selAmt > 0.55 &&
          bond < 0.18 &&
          d < 0.72 &&
          (this.localMask[rowOff + j] === 1 ||
            (a.sx - b.sx) * (a.sx - b.sx) + (a.sy - b.sy) * (a.sy - b.sy) > 0.25)
        ) {
          const rep = 0.36 * selAmt * (0.72 - d);
          sepX -= rep * ux;
          sepY -= rep * uy;
        }

        // Organic 2D mentor gravity (normalized so multi-mentor leaves never crush inward!)
        const deferAsym = Math.max(0, wij - wji);
        if (this.localMask[rowOff + j] === 1 && deferAsym > 0.08 && !isFreeOutcast) {
          const rOrbit = 0.215;
          const radPull = (d - rOrbit) * 2.4 * deferAsym;
          mentorAx += radPull * ux;
          mentorAy += radPull * uy;
          mentorW += deferAsym;
        }

        const rMin = 0.155 + 0.025 * localFreeze;
        if (d < rMin) {
          const push = (rMin - d) * 6.4;
          sepX -= push * ux;
          sepY -= push * uy;
        }
      }

      if (mentorW > 1.0) {
        mentorAx /= mentorW;
        mentorAy /= mentorW;
      }

      let flockAx = sepX;
      let flockAy = sepY;
      if (nbW > 0.05) {
        const avgVx = nbVx / nbW;
        const avgVy = nbVy / nbW;
        const avgX = nbX / nbW;
        const avgY = nbY / nbW;
        const alignGain = 3.4 * (0.25 + 0.75 * flyFrac) * (1 - 0.62 * strain);
        const cohGain = 0.78 * (0.45 + 0.55 * flyFrac) * (1 - 0.52 * strain);
        flockAx += alignGain * (avgVx - a.vx) + cohGain * (avgX - a.x);
        flockAy += alignGain * (avgVy - a.vy) + cohGain * (avgY - a.y);
      }

      // Gentle arena recentering (keeps core Apex centered while yielding when actively fleeing an Influence!)
      const recenterScale = this.influences.length > 0 ? 1 - 0.88 * fleeDrive : 1;
      const reunitePull =
        ((flyFrac * clamp((0.55 - selAmt) / 0.55, 0, 1) * 0.24) +
          (localFreeze > 0.12 ? 0.36 * localFreeze * (a.tierDepth === 0 ? 1.6 : 0.18) : 0)) *
        recenterScale;
      if (reunitePull > 0.01) {
        flockAx += -reunitePull * a.x;
        flockAy += -reunitePull * a.y;
      }

      // Rigid conformist orthodoxies naturally damp free flight into a calm breathing concentric shell
      if (localFreeze > 0.05) {
        mentorAx -= 3.6 * localFreeze * a.vx;
        mentorAy -= 3.6 * localFreeze * a.vy;
      }

      // Anticipatory G(pi) spatial steering (adds lookahead evasion BEFORE the falcon arrives!)
      let beaconAx = predAx;
      let beaconAy = predAy;
      if (a.plan && (a.plan.steerX !== 0 || a.plan.steerY !== 0)) {
        const steerScale = 0.35 + 0.65 * flyFrac;
        beaconAx += a.plan.steerX * steerScale;
        beaconAy += a.plan.steerY * steerScale;
      }

      // Endogenous PIMO -> POMO -> Apostate Predator pursuit!
      // When a shunned dissenter radicalizes (a.hostility > 0.42), it banks back toward the collective
      // to confront orthodox minds with its counter-belief vector!
      if (a.hostility > 0.42) {
        let tgtX = flockCx;
        let tgtY = flockCy;
        let nearD = Infinity;
        for (let j = 0; j < N; j++) {
          if (j === i || !this.agents[j].alive) continue;
          const o = this.agents[j];
          if (o.hostility > 0.35) continue;
          const dO = Math.hypot(o.x - a.x, o.y - a.y);
          if (dO < nearD) {
            nearD = dO;
            tgtX = o.x;
            tgtY = o.y;
          }
        }
        const dxH = tgtX - a.x;
        const dyH = tgtY - a.y;
        const dH = Math.hypot(dxH, dyH) + 1e-4;
        const huntSp = 0.34 * a.hostility;
        // Orbit/swoop aggressively through the canopy rather than dead-stopping on top of one node
        const swoopX = (0.72 * (dxH / dH) - 0.52 * (dyH / dH)) * huntSp;
        const swoopY = (0.72 * (dyH / dH) + 0.52 * (dxH / dH)) * huntSp;
        beaconAx += 3.2 * (swoopX - a.vx);
        beaconAy += 3.2 * (swoopY - a.vy);
      }

      let ax = flockAx + mentorAx + beaconAx;
      let ay = flockAy + mentorAy + beaconAy;

      // Active Inference motor miscalibration when held/stuck in severe misalignment with Reality:
      // opposing prediction-error corrections produce oscillatory hesitation/jitter & off-course drift!
      if (strain > 0.06) {
        const s2 = strain * strain;
        const wobPhase = this.t * (7.4 + (i % 5) * 0.65) + i * 2.13;
        const driftAng =
          Math.atan2(a.by - a.targetBy, a.bx - a.targetBx) + Math.sin(wobPhase * 0.45) * 0.85;
        const jitterMag = 1.55 * strain + 1.45 * s2;
        ax += Math.cos(wobPhase) * jitterMag * 0.72 + Math.cos(driftAng) * 0.92 * s2;
        ay += Math.sin(wobPhase * 1.17) * jitterMag * 0.72 + Math.sin(driftAng) * 0.92 * s2;
        ax -= 1.65 * strain * a.vx;
        ay -= 1.65 * strain * a.vy;
      }

      if (flyFrac > 0.16) {
        const sp = Math.hypot(a.vx, a.vy);
        const targetSp = (selAmt > 0.7 ? 0.17 : 0.30) * flyFrac;
        if (sp < 0.04) {
          const launchAng = a.heading + 0.35;
          ax += Math.cos(launchAng) * 1.1 * flyFrac;
          ay += Math.sin(launchAng) * 1.1 * flyFrac;
        } else {
          const corr = 2.8 * (targetSp - sp);
          ax += (a.vx / sp) * corr;
          ay += (a.vy / sp) * corr;
        }
        ax += 0.10 * flyFrac * this.nextGaussian();
        ay += 0.10 * flyFrac * this.nextGaussian();
      }

      // Gentle arena containment walls keeping all hulls & agents 100% unclipped
      if (a.x > 0.74) ax -= 6.5 * (a.x - 0.74);
      if (a.x < -0.74) ax -= 6.5 * (a.x + 0.74);
      if (a.y > 0.44) ay -= 6.5 * (a.y - 0.44);
      if (a.y < -0.44) ay -= 6.5 * (a.y + 0.44);

      a.decomp.kinFlock.x = flockAx;
      a.decomp.kinFlock.y = flockAy;
      a.decomp.kinBeacon.x = beaconAx;
      a.decomp.kinBeacon.y = beaconAy;
      a.decomp.kinMentor.x = mentorAx;
      a.decomp.kinMentor.y = mentorAy;

      const vxNew = clamp(a.vx + dt * ax, -0.68, 0.68);
      const vyNew = clamp(a.vy + dt * ay, -0.68, 0.68);
      this.nextVx[i] = vxNew;
      this.nextVy[i] = vyNew;
      this.nextX[i] = clamp(a.x + dt * vxNew, -0.84, 0.84);
      this.nextY[i] = clamp(a.y + dt * vyNew, -0.50, 0.50);
    }

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      a.bx = this.nextBx[i];
      a.by = this.nextBy[i];
      a.sx = this.nextSx[i];
      a.sy = this.nextSy[i];
      a.sigma2 = this.nextSig2[i];
      a.vx = this.nextVx[i];
      a.vy = this.nextVy[i];
      a.x = this.nextX[i];
      a.y = this.nextY[i];
      a.maskGap = clamp(Math.hypot(a.sx - a.bx, a.sy - a.by) / 2, 0, 1);

      const sp = Math.hypot(a.vx, a.vy);
      if (sp > 0.025) {
        const targetAng = Math.atan2(a.vy, a.vx);
        let diffAng = targetAng - a.heading;
        while (diffAng > Math.PI) diffAng -= Math.PI * 2;
        while (diffAng < -Math.PI) diffAng += Math.PI * 2;
        a.heading += diffAng * Math.min(1, dt * 10);
      }
      // POMO ("Physically Out, Mentally Out") & Apostate apply ONLY to genuinely shunned, isolated individuals
      // relative to an active orthodox hierarchy/cult — once ex-members bond into a mutual-trust community
      // (inTrust >= 0.20 or outTrust >= 0.24), alienation heals and they become a calm splinter group!
      const isIso = a.inTrust < 0.20 && a.outTrust < 0.24;
      const targetWing = clamp((sp - 0.04) / 0.11, 0, 1);
      a.wingMorph = clamp(a.wingMorph + dt * 4.5 * (targetWing - a.wingMorph), 0, 1);

      // Update endogenous PIMO -> POMO -> Apostate hostility lifecycle!
      const hasOrthodoxy =
        (this.metrics.hierarchyAsymmetry > 0.22 && orthoCount >= 6) ||
        (this.metrics.clusterCount === 1 && orthoCount >= 10);
      const orthoMismatch = orthoCount > 0 ? Math.hypot(a.bx - orthoSx, a.by - orthoSy) : 0;
      const isPomo = hasOrthodoxy && isIso && orthoMismatch > 0.38;
      if (isPomo && aposDrive > 0.05) {
        const targetHostility = clamp(
          aposDrive * clamp(orthoMismatch / 0.72, 0, 1) * (1 - 0.65 * predSusc),
          0,
          1,
        );
        a.hostility = clamp(a.hostility + dt * 1.45 * (targetHostility - a.hostility), 0, 1);
      } else if (a.hostility > 0.01) {
        // Re-assimilation / community healing when Apostate Drive drops, group pull reconnects, or ex-members find peers!
        const decayRate = isIso ? 0.45 + 1.4 * predSusc : 2.2;
        a.hostility = clamp(a.hostility - dt * decayRate * a.hostility, 0, 1);
      }
      // If predatorSusceptibility > 0, even an active Apostate feels the group's Active Inference belief pull!
      if (predSusc > 0.05 && a.hostility > 0.15 && orthoCount > 0) {
        a.bx = clamp(a.bx + dt * 1.5 * predSusc * (orthoSx - a.bx), -1.08, 1.08);
        a.by = clamp(a.by + dt * 1.5 * predSusc * (orthoSy - a.by), -1.08, 1.08);
      }

      a.stage =
        a.hostility > 0.42
          ? "apostate"
          : isPomo
            ? "pomo"
            : a.maskGap > 0.16 && !isIso
              ? "pimo"
              : "member";

      if (a.stage === "apostate" && this.apostateLogged[i] === 0) {
        this.apostateLogged[i] = 1;
        this.ripples.push({
          x: a.x,
          y: a.y,
          age: 0,
          duration: 1.9,
          color: "251, 146, 60",
          label: `APOSTATE BORN · #${a.id}`,
        });
        this.pushEvent(`Apostate Emerged: #${a.id} (PIMO→POMO→Pred)`, "excommunication");
      } else if (a.hostility < 0.20) {
        this.apostateLogged[i] = 0;
      }
    }
  }

  private recomputeGraphMetrics(): void {
    const N = FIELD_N;
    let asymSum = 0;
    let activePairs = 0;
    let meanBx = 0;
    let meanBy = 0;
    let aliveCount = 0;
    let localAlignNum = 0;
    let localAlignDen = 0;

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) {
        a.inTrust = 0;
        a.outTrust = 0;
        a.parentId = -1;
        a.tierDepth = 0;
        continue;
      }
      aliveCount += 1;
      meanBx += a.bx;
      meanBy += a.by;
      let inS = 0;
      let outS = 0;
      let deg = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j || !this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        outS += wij;
        inS += wji;
        deg += 1;
        if (j > i) {
          asymSum += Math.abs(wij - wji);
          activePairs += 1;
          const bond = 0.5 * (wij + wji);
          if (bond > 0.30) {
            const d2 = (a.bx - this.agents[j].bx) ** 2 + (a.by - this.agents[j].by) ** 2;
            localAlignNum += bond * Math.exp(-0.9 * d2);
            localAlignDen += bond;
          }
        }
      }
      a.inTrust = deg > 0 ? inS / deg : 0;
      a.outTrust = deg > 0 ? outS / deg : 0;
    }
    if (aliveCount > 0) {
      meanBx /= aliveCount;
      meanBy /= aliveCount;
    }

    // 2. Directed PageRank authority on W
    const pr = this.pageRank.fill(1 / Math.max(1, aliveCount));
    const tmp = this.pageRankTmp;
    const damp = 0.84;
    for (let iter = 0; iter < 12; iter++) {
      tmp.fill((1 - damp) / Math.max(1, aliveCount));
      for (let i = 0; i < N; i++) {
        if (!this.agents[i].alive) {
          tmp[i] = 0;
          continue;
        }
        let rowSum = 0;
        const rowOff = i * N;
        for (let j = 0; j < N; j++) {
          if (i !== j && this.agents[j].alive && this.localMask[rowOff + j] === 1) {
            rowSum += this.W[rowOff + j];
          }
        }
        if (rowSum > 1e-5) {
          const share = (damp * pr[i]) / rowSum;
          for (let j = 0; j < N; j++) {
            if (i !== j && this.agents[j].alive && this.localMask[rowOff + j] === 1) {
              tmp[j] += share * this.W[rowOff + j];
            }
          }
        } else {
          const share = (damp * pr[i]) / Math.max(1, aliveCount);
          for (let j = 0; j < N; j++) {
            if (this.agents[j].alive) tmp[j] += share;
          }
        }
      }
      for (let i = 0; i < N; i++) pr[i] = tmp[i];
    }

    let maxAuth = 0;
    let apexId = -1;
    let giniNum = 0;
    let sumAuth = 0;
    for (let i = 0; i < N; i++) {
      if (!this.agents[i].alive) {
        this.agents[i].authority = 0;
        continue;
      }
      this.agents[i].authority = pr[i];
      sumAuth += pr[i];
      if (pr[i] > maxAuth) {
        maxAuth = pr[i];
        apexId = i;
      }
      for (let j = 0; j < N; j++) {
        if (this.agents[j].alive) giniNum += Math.abs(pr[i] - pr[j]);
      }
    }
    const authorityGini = clamp(giniNum / (2 * Math.max(1, aliveCount) * Math.max(1e-5, sumAuth)), 0, 1);
    const meanAsym = asymSum / Math.max(1, activePairs);
    const dirGate = clamp(meanAsym / 0.08, 0, 1);
    const hierarchyAsymmetry = clamp(meanAsym * 1.9 + dirGate * authorityGini * 0.85, 0, 1);

    // 3. Extract EMERGENT DIRECTED SPANNING TREE purely from live W_ij (acyclic by sigma^2/authority!)
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      let bestParent = -1;
      let bestScore = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i || !this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const asym = wij - wji;
        const jHigher =
          this.agents[j].sigma2 < a.sigma2 - 0.003 ||
          (Math.abs(this.agents[j].sigma2 - a.sigma2) <= 0.003 &&
            this.agents[j].authority > a.authority);
        if (wij > 0.40 && asym > 0.06 && jHigher) {
          const score =
            wij + 0.65 * asym + 0.35 * this.agents[j].authority - 0.18 * Math.abs(a.sigma2 - this.agents[j].sigma2);
          if (score > bestScore) {
            bestScore = score;
            bestParent = j;
          }
        }
      }
      a.parentId = bestParent;
    }

    let maxDepth = 0;
    for (let i = 0; i < N; i++) {
      const ag = this.agents[i];
      if (!ag.alive) continue;
      if (ag.parentId < 0 && ((ag.inTrust < 0.20 && ag.outTrust < 0.24) || ag.hostility > 0.42)) {
        ag.tierDepth = 0;
        continue;
      }
      let depth = 0;
      let cur = ag.parentId;
      let guard = 0;
      while (cur >= 0 && guard < 8) {
        depth += 1;
        cur = this.agents[cur].parentId;
        guard += 1;
      }
      ag.tierDepth = depth;
      if (depth > maxDepth) maxDepth = depth;
    }

    // 4. Emergent Clusters purely via BFS on mutual trust W_ij > 0.38 + 2D Covariance Dimensionality
    const visited = new Uint8Array(N);
    let nextCluster = 0;
    let multiNodeClusters = 0;
    let isolatedCount = 0;
    let pimoCount = 0;
    let apostateCount = 0;
    let predFollowersCount = 0;
    let varB = 0;
    let covXX = 0;
    let covYY = 0;
    let covXY = 0;
    const hulls: FieldClusterHull[] = [];

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      const dbx = a.bx - meanBx;
      const dby = a.by - meanBy;
      varB += dbx * dbx + dby * dby;
      covXX += dbx * dbx;
      covYY += dby * dby;
      covXY += dbx * dby;
      if (a.inTrust < 0.14 && a.outTrust < 0.22) isolatedCount += 1;
      if (a.maskGap > 0.18) pimoCount += 1;
      if (a.stage === "apostate") apostateCount += 1;
      if (a.followsPredator) predFollowersCount += 1;

      if (visited[i]) continue;
      const queue = [i];
      const members: number[] = [];
      visited[i] = 1;
      while (queue.length > 0) {
        const cur = queue.pop()!;
        this.agents[cur].clusterId = nextCluster;
        members.push(cur);
        for (let nb = 0; nb < N; nb++) {
          if (visited[nb] || nb === cur || !this.agents[nb].alive || this.localMask[cur * N + nb] === 0) continue;
          const bond = Math.max(this.W[cur * N + nb], this.W[nb * N + cur]);
          if (bond > 0.38) {
            visited[nb] = 1;
            queue.push(nb);
          }
        }
      }
      if (members.length >= 2) {
        multiNodeClusters += 1;
        let cx = 0;
        let cy = 0;
        let mbx = 0;
        let mby = 0;
        for (const id of members) {
          cx += this.agents[id].x;
          cy += this.agents[id].y;
          mbx += this.agents[id].bx;
          mby += this.agents[id].by;
        }
        cx /= members.length;
        cy /= members.length;
        mbx /= members.length;
        mby /= members.length;
        let maxR = 0.09;
        let minExp = 1;
        let maxExp = 0;
        let minSig2 = 1;
        let clusterMaxTier = 0;
        let confSum = 0;
        let selSum = 0;
        for (const id of members) {
          const ag = this.agents[id];
          const d = Math.hypot(ag.x - cx, ag.y - cy);
          if (d > maxR) maxR = d;
          if (ag.exposure < minExp) minExp = ag.exposure;
          if (ag.exposure > maxExp) maxExp = ag.exposure;
          if (ag.sigma2 < minSig2) minSig2 = ag.sigma2;
          if (ag.tierDepth > clusterMaxTier) clusterMaxTier = ag.tierDepth;
          confSum += ag.conformityCost !== null ? clamp(ag.conformityCost, 0, 1) : this.params.conformityCost;
          selSum += ag.bmsSelectivity !== null ? clamp(ag.bmsSelectivity, 0, 1) : this.params.bmsSelectivity;
        }
        const meanConf = confSum / members.length;
        const meanSel = selSum / members.length;
        // True closed Markov-blanket boundary emerges ONLY when a sizable cluster has:
        // 1) a real sheltered interior vs exposed outer shell (minExp low, maxExp - minExp large),
        // 2) multi-tier hierarchy with an entrenched low-sigma^2 core, and
        // 3) a real conformity / intolerance exit barrier that makes dissent costly!
        const sizeFactor = clamp((members.length - 7) / 5, 0, 1);
        const shelteredCore = clamp((0.36 - minExp) / 0.22, 0, 1);
        const expGradient = clamp((maxExp - minExp - 0.28) / 0.38, 0, 1);
        const coreLock = clamp((0.18 - minSig2) / 0.12, 0, 1);
        const tierFactor = clamp(clusterMaxTier, 0, 1);
        const exitBarrier =
          clamp((meanConf - 0.34) / 0.40, 0, 1) * clamp(0.55 + 0.45 * meanSel, 0, 1);
        const enclosure = clamp(
          sizeFactor *
            shelteredCore *
            expGradient *
            (0.30 + 0.70 * coreLock) *
            tierFactor *
            exitBarrier,
          0,
          1,
        );
        hulls.push({
          id: nextCluster,
          x: cx,
          y: cy,
          radius: Math.min(0.28, maxR + 0.055),
          meanBx: mbx,
          meanBy: mby,
          size: members.length,
          enclosure,
        });
      }
      nextCluster += 1;
    }
    this.cachedClusters = hulls;

    // 2D Dimensionality = ratio of smaller to larger eigenvalue of belief covariance (0 = 1D binary line, 1 = full 2D Plurality circle!)
    const tr = covXX + covYY;
    const disc = Math.sqrt(Math.max(0, (covXX - covYY) ** 2 + 4 * covXY * covXY));
    const lam1 = 0.5 * (tr + disc);
    const lam2 = 0.5 * Math.max(0, tr - disc);
    const dimensionality = lam1 > 0.05 ? clamp(lam2 / lam1, 0, 1) : 0;

    // 5. Visual edge list (primary tree branches + subtle symmetric peer links + errorFlux for Layer 2!)
    const edges: FieldEdge[] = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      if (a.parentId >= 0 && this.agents[a.parentId].alive) {
        const p = a.parentId;
        const pa = this.agents[p];
        const w = this.W[i * N + p];
        edges.push({
          from: i,
          to: p,
          weight: w,
          asymmetry: w - this.W[p * N + i],
          isPrimaryBranch: true,
          errorFlux: w * Math.hypot(a.sx - pa.sx, a.sy - pa.sy),
        });
      }
      const rowOff = i * N;
      for (let j = i + 1; j < N; j++) {
        if (!this.agents[j].alive || this.localMask[rowOff + j] === 0) continue;
        if (a.parentId === j || this.agents[j].parentId === i) continue;
        const w = 0.5 * (this.W[rowOff + j] + this.W[j * N + i]);
        if (w > 0.34) {
          const b = this.agents[j];
          edges.push({
            from: i,
            to: j,
            weight: w,
            asymmetry: Math.abs(this.W[rowOff + j] - this.W[j * N + i]),
            isPrimaryBranch: false,
            errorFlux: w * Math.hypot(a.sx - b.sx, a.sy - b.sy),
          });
        }
      }
    }
    this.cachedEdges = edges;

    const globalConsensus = Math.exp(-1.2 * (varB / Math.max(1, aliveCount)));
    const localCoherence = localAlignDen > 0.05 ? clamp(localAlignNum / localAlignDen, 0, 1) : globalConsensus;

    let regimeLabel = !this.params.enableAif ? "Passive Drift (AIF OFF)" : "Living Flock";
    if (!this.params.enableAif) {
      regimeLabel = "Passive Drift (AIF OFF)";
    } else if (hierarchyAsymmetry > 0.34 && maxDepth >= 1) {
      regimeLabel = pimoCount > 0 || isolatedCount > 0 ? "Cult Pyramid" : "Self-Made Tree";
    } else if (multiNodeClusters >= 2) {
      regimeLabel =
        dimensionality > 0.28 || multiNodeClusters >= 3
          ? "2D Plurality"
          : "Binary Tribes";
    } else if (isolatedCount >= 4) {
      regimeLabel = "Fragmented / Shunned";
    }

    let rootedApex = apexId;
    if (hierarchyAsymmetry > 0.22 && maxDepth >= 1) {
      let bestRootScore = -1;
      for (let i = 0; i < N; i++) {
        if (!this.agents[i].alive || this.agents[i].tierDepth !== 0) continue;
        let childCount = 0;
        for (let k = 0; k < N; k++) {
          if (this.agents[k].alive && this.agents[k].parentId === i) childCount += 1;
        }
        const s = this.agents[i].authority * (childCount > 0 ? 2.5 : 0.6) + childCount * 0.04;
        if (s > bestRootScore) {
          bestRootScore = s;
          rootedApex = i;
        }
      }
    }

    const finalApex = hierarchyAsymmetry > 0.22 ? rootedApex : -1;
    if (this.t > 1.5) {
      if (finalApex >= 0 && this.lastApexId >= 0 && finalApex !== this.lastApexId) {
        this.pushEvent(`Coup: #${finalApex} Replaced #${this.lastApexId}`, "policing");
      } else if (this.lastTreeDepth < 2 && maxDepth >= 2 && hierarchyAsymmetry > 0.35) {
        this.pushEvent(`Pyramid Emerged (${maxDepth + 1} tiers)`, "calm");
      }
      if (this.lastClusters < 2 && multiNodeClusters >= 2 && hierarchyAsymmetry < 0.25) {
        this.pushEvent(
          dimensionality > 0.28 || multiNodeClusters >= 3
            ? `Plurality Split (${multiNodeClusters} bundles)`
            : `Binary Tribes Split (${multiNodeClusters} camps)`,
          "schism",
        );
      }
      if (isolatedCount > this.lastIsolated) {
        this.pushEvent(`Agent Shunned (${isolatedCount} out)`, "excommunication");
      }
      if (aliveCount < this.lastAliveCount) {
        this.pushEvent(`Predator Casualty (${aliveCount}/${FIELD_N} alive)`, "excommunication");
      }
    }
    this.lastApexId = finalApex;
    this.lastClusters = multiNodeClusters;
    this.lastIsolated = isolatedCount;
    this.lastTreeDepth = maxDepth;
    this.lastAliveCount = aliveCount;

    let convertCount = 0;
    let enragedCount = 0;
    for (const wc of this.worldCitizens) {
      if (wc.stage === "convert") convertCount += 1;
      else if (wc.stage === "enraged") enragedCount += 1;
    }

    this.metrics = {
      hierarchyAsymmetry,
      authorityGini,
      treeDepth: maxDepth,
      clusterCount: multiNodeClusters,
      isolatedCount,
      pimoCount,
      apostateCount,
      predFollowersCount,
      convertCount,
      enragedCount,
      aliveCount,
      localCoherence,
      globalConsensus,
      dimensionality,
      apexId: finalApex,
      regimeLabel,
    };
  }

  public liveView(): FieldSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      agents: this.agents,
      edges: this.cachedEdges,
      clusters: this.cachedClusters,
      ripples: this.ripples,
      worldCitizens: this.worldCitizens,
      influences: this.influences,
      metrics: this.metrics,
      beacon: {
        active: this.params.beaconActive || this.beaconStrength > 0.02,
        strength: this.beaconStrength,
        mode: this.params.beaconMode,
        targetBx: this.beaconTargetBx,
        targetBy: this.beaconTargetBy,
        predBx: this.predBx,
        predBy: this.predBy,
        predSigma2: this.predSigma2,
        predHostility: this.predHostility,
        predConverted: this.predHostility < 0.28 && this.params.predatorSusceptibility > 0.2,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
        strikes: this.predatorStrikes,
      },
    };
  }

  public snapshot(): FieldSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      agents: this.agents.map((a) => ({
        ...a,
        trail: [...a.trail],
        decomp: {
          fWorld: { ...a.decomp.fWorld },
          fPeers: { ...a.decomp.fPeers },
          fPrior: { ...a.decomp.fPrior },
          fBinary: { ...a.decomp.fBinary },
          xiWorld: a.decomp.xiWorld,
          xiPeers: a.decomp.xiPeers,
          xiMask: a.decomp.xiMask,
          kinFlock: { ...a.decomp.kinFlock },
          kinBeacon: { ...a.decomp.kinBeacon },
          kinMentor: { ...a.decomp.kinMentor },
        },
      })),
      edges: this.cachedEdges,
      clusters: this.cachedClusters,
      ripples: this.ripples.map((r) => ({ ...r })),
      worldCitizens: this.worldCitizens.map((wc) => ({ ...wc })),
      influences: this.influences.map((inf) => ({ ...inf })),
      metrics: { ...this.metrics },
      beacon: {
        active: this.params.beaconActive || this.beaconStrength > 0.02,
        strength: this.beaconStrength,
        mode: this.params.beaconMode,
        targetBx: this.beaconTargetBx,
        targetBy: this.beaconTargetBy,
        predBx: this.predBx,
        predBy: this.predBy,
        predSigma2: this.predSigma2,
        predHostility: this.predHostility,
        predConverted: this.predHostility < 0.28 && this.params.predatorSusceptibility > 0.2,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
        strikes: this.predatorStrikes,
      },
    };
  }
}
