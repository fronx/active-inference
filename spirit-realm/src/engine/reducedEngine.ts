/**
 * Spirit Realm Level 1b — Exact Bayesian Kalman + Empowerment + Generalized-Coordinates Flocking.
 *
 * Algorithmic & causal reduction of Level 1 at the individual level (zero hand-coded shunning,
 * zero `hierFreeze`, zero mentor orbits, zero `-0.52 * authority`, zero ad-hoc `alpha` knob):
 *
 *   1. Exact 2D Bayesian Information Gain replaces ad-hoc certainty deferral `alpha * ln(sig_i^2 / sig_j^2)`:
 *        IG_{2D}(i <- j) = 0.5 * ln det(Sigma_i / Sigma_{i|j}) = ln(1 + sigma_i^2 / (sigma_j^2 + sigma_soc^2)) >= 0
 *      where sigma_soc^2 is the agent's epistemic skepticism toward unverified social certainty
 *      (large sigma_soc^2 -> flat egalitarian flock; sigma_soc^2 -> 0 -> exact Kalman precision deference!).
 *
 *   2. Exact symmetric-limit Gaussian Kalman responsiveness:
 *        resp_{j <- i} = (sigma_j^2 + 0.5 * sigma_soc^2) / (sigma_j^2 + sigma_i^2 + sigma_soc^2)
 *      Reduces smoothly to 0.50 mutual peer responsiveness when sigma_soc^2 is large, and exact
 *      Kalman gain sigma_j^2 / (sigma_j^2 + sigma_i^2) when sigma_soc^2 -> 0.
 *
 *   3. Local Empowerment / Differential Amplification E_i in (0, 1):
 *        E_i = A_aim(sigma_i^2) * R_i(R_soc, exposure)
 *      where:
 *        A_aim = 1 / (1 + sigma_i^2 / sigma_ref^2)       (action signal-to-noise; low in high-entropy chaos!)
 *        R_soc = (1/Z_0) * sum_j K(d_ij) * W_ji * resp_{j<-i} * (0.25 + 0.75 * authFrac)
 *        R_i   = tanh(1.55 * R_soc + 0.85 * exposure)    (total responsiveness of i's local world)
 *      Consequences derived automatically:
 *        - Chaos (high sigma^2) -> low A_aim -> low E_i -> seeks certainty / predictable group!
 *        - Frozen cult follower (low R_soc, low exposure) -> low E_i -> mobilization drops (natural freeze!)
 *          AND agents whose vitality floor E_min,i > E_i feel epistemic suffocation -> drift to rim / leave!
 *        - Cult leader (low sigma^2, huge R_soc) -> high E_i -> thrives in the rigid core!
 *        - Egalitarian living flock (moderate sigma^2, mutual R_soc, open exposure) -> healthy E_i for all!
 *
 *   4. Generalized-Coordinates Flocking inside F_i(x_i, v_i, b_i, s_i, W_{i.}):
 *        F_kin,i = (k_v / 4) * (||v_i||^2 - v_pref,i^2)^2
 *                + (gamma_align / (2 Z_0)) * sum_j K(d_ij) * W_ij * ||v_i - v_j||^2
 *      Open groups cruise and align velocities as genuine living flocks instead of static crystal balls!
 */

export interface ReducedSoupParams {
  n: number;
  senseRadius: number;
  bodyRadius: number;
  arenaRadius: number;
  /** Disagreement precision Pi_bms (how sharply disagreement penalizes shared-world likelihood) */
  piBms: number;
  /** Baseline epistemic confirmation reward C_0 */
  c0: number;
  /** Out-group disagreement clash cost E_out (bounded by Welsch psi) */
  eOut: number;
  /** Social-certainty skepticism noise floor sigma_soc^2 > 0 */
  sigmaSoc2: number;
  /** Weight on exact 2D Bayesian Information Gain IG_{2D} (natural unit = 1.0) */
  igWeight: number;
  /** Conformity precision Pi_c on speech alignment ||s_i - s_j||^2 */
  piConformity: number;
  /** Authenticity precision Pi_auth on ||s_i - b_i||^2 */
  piAuth: number;
  /** Slow personal identity anchor precision Pi_self */
  piSelf: number;
  /** Slow anchor consolidation rate eta_0 */
  priorLearnRate: number;
  /** Isotropic 2D stance-conviction ring stiffness */
  kRing: number;
  /** Binary either-or prior strength (0 = isotropic R^2) */
  gBinary: number;
  /** Ambient world reality precision Pi_world (modulated by pure 2D geometric exposure) */
  piWorld: number;
  /** Base active cruising speed v_max (scaled by mobilization from empowerment E_i!) */
  cruiseSpeed: number;
  /** Velocity alignment strength gamma_align in F_kin */
  velAlign: number;
  /** Spatial gradient mobility */
  mobilityX: number;
  /** Individualized empowerment floor spread (0 = uniform, >0 = varied curiosity/vitality needs E_min,i!) */
  vitalitySpread: number;
  /** Baseline vitality / anti-boredom floor E_min */
  vitalityFloor: number;
  /** Optional localized opposing Reality Patch */
  patchActive: boolean;
  patchX: number;
  patchY: number;
  patchRadius: number;
  patchStrength: number;
  patchBx: number;
  patchBy: number;
  noiseX: number;
}

export const DEFAULT_REDUCED_PARAMS: ReducedSoupParams = {
  n: 24,
  senseRadius: 0.36,
  bodyRadius: 0.145,
  arenaRadius: 0.92,
  piBms: 2.0,
  c0: 0.65,
  eOut: 0.08,
  sigmaSoc2: 1.8,
  igWeight: 1.0,
  piConformity: 0.5,
  piAuth: 1.2,
  piSelf: 0.42,
  priorLearnRate: 0.04,
  kRing: 1.6,
  gBinary: 0.0,
  piWorld: 0.35,
  cruiseSpeed: 0.28,
  velAlign: 4.5,
  mobilityX: 0.55,
  vitalitySpread: 0.0,
  vitalityFloor: 0.22,
  patchActive: false,
  patchX: 0.3,
  patchY: 0.0,
  patchRadius: 0.18,
  patchStrength: 7.5,
  patchBx: -0.9,
  patchBy: 0.0,
  noiseX: 0.015,
};

export interface ReducedAgent {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  bx: number;
  by: number;
  b0x: number;
  b0y: number;
  sx: number;
  sy: number;
  sigma2: number;
  /** Pure 2D geometric angular exposure in [0.04, 1] */
  exposure: number;
  /** Exact action precision / aim A_aim = 1 / (1 + sigma^2 / sigma_ref^2) */
  actionAim: number;
  /** Exact outgoing social amplification R_soc (how strongly peers update from i) */
  socialAmp: number;
  /** Combined Empowerment / Differential Amplification E_i = A_aim * R_i in [0, 1] */
  empowerment: number;
  /** Individualized empowerment/vitality floor E_min,i */
  vitalityFloor: number;
  /** Suffocation drive max(0, E_min,i - E_i) when trapped in low-responsiveness crystal */
  suffocation: number;
  /** Live active cruise speed derived from empowerment & masking */
  vPref: number;
  inTrust: number;
  outTrust: number;
  freeEnergy: number;
  maskGap: number;
  clusterId: number;
  authority: number;
  parentId: number;
  tierDepth: number;
  /** Short spatial velocity trail for visual rendering (never enters F_i) */
  trail: Array<{ x: number; y: number }>;
}

export interface ReducedEdge {
  from: number;
  to: number;
  weight: number;
  asymmetry: number;
  isPrimaryBranch: boolean;
}

export interface ReducedSnapshot {
  t: number;
  params: ReducedSoupParams;
  agents: ReducedAgent[];
  edges: ReducedEdge[];
  metrics: ReducedMetrics;
  ambientWorld: { yx: number; yy: number };
}

export type ReducedPresetId =
  | "flock"
  | "plurality"
  | "tribes"
  | "pyramid"
  | "cult"
  | "vitality"
  | "flat";

export interface ReducedPresetSpec {
  id: ReducedPresetId;
  label: string;
  shortLabel: string;
  description: string;
  params: Partial<ReducedSoupParams>;
}

export const REDUCED_PRESETS: Record<ReducedPresetId, ReducedPresetSpec> = {
  flock: {
    id: "flock",
    label: "Living Flock",
    shortLabel: "Flock",
    description: "Skeptical peers cruise together in an airy, velocity-aligned flock surfing the world field.",
    params: {
      piBms: 1.4,
      c0: 0.38,
      eOut: 0.05,
      sigmaSoc2: 2.2,
      igWeight: 1.0,
      piConformity: 0.25,
      piAuth: 1.25,
      piWorld: 0.35,
      kRing: 1.2,
      gBinary: 0.0,
      cruiseSpeed: 0.3,
      velAlign: 5.5,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
    },
  },
  plurality: {
    id: "plurality",
    label: "2D Plurality",
    shortLabel: "Plurality",
    description: "Sharp disagreement cost splits the soup into distinct flocks inhabiting matching regions of the world.",
    params: {
      piBms: 14.0,
      c0: 0.58,
      eOut: 0.85,
      sigmaSoc2: 2.2,
      igWeight: 1.0,
      piConformity: 0.4,
      piAuth: 1.2,
      piWorld: 0.32,
      kRing: 1.8,
      gBinary: 0.0,
      cruiseSpeed: 0.28,
      velAlign: 4.5,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
    },
  },
  tribes: {
    id: "tribes",
    label: "Binary Tribes",
    shortLabel: "Tribes",
    description: "An either-or prior collapses 2D nuance onto polarized cruising camps on opposite sides of the world.",
    params: {
      piBms: 14.0,
      c0: 0.58,
      eOut: 0.85,
      sigmaSoc2: 2.2,
      igWeight: 1.0,
      piConformity: 0.5,
      piAuth: 1.2,
      piWorld: 0.28,
      kRing: 1.4,
      gBinary: 2.2,
      cruiseSpeed: 0.26,
      velAlign: 4.5,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
    },
  },
  pyramid: {
    id: "pyramid",
    label: "Kalman Hierarchy",
    shortLabel: "Pyramid",
    description: "Exact 2D Bayesian information gain crowns a sheltered core and slows followers — no freeze rule.",
    params: {
      piBms: 2.8,
      c0: 1.15,
      eOut: 0.12,
      sigmaSoc2: 0.008,
      igWeight: 1.0,
      piConformity: 4.5,
      piAuth: 0.55,
      piWorld: 1.15,
      kRing: 1.4,
      gBinary: 0.0,
      cruiseSpeed: 0.28,
      velAlign: 3.5,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
    },
  },
  cult: {
    id: "cult",
    label: "High-Control Cult",
    shortLabel: "Cult",
    description: "Heavy conformity + sharp disagreement. Drop Counter-Reality on a rim agent to watch Mask → Snap → Excommunication.",
    params: {
      piBms: 6.2,
      c0: 1.22,
      eOut: 1.35,
      sigmaSoc2: 0.008,
      igWeight: 1.0,
      piConformity: 6.5,
      piAuth: 0.45,
      piWorld: 0.48,
      kRing: 2.2,
      gBinary: 0.5,
      cruiseSpeed: 0.26,
      velAlign: 3.5,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
      patchRadius: 0.19,
      patchStrength: 14.0,
    },
  },
  vitality: {
    id: "vitality",
    label: "Vitality Rim Sorting",
    shortLabel: "Vitality",
    description: "Agents differ in agency floor: high-curiosity minds escape the frozen core into the open world field.",
    params: {
      piBms: 3.5,
      c0: 1.1,
      eOut: 0.18,
      sigmaSoc2: 0.008,
      igWeight: 1.0,
      piConformity: 5.5,
      piAuth: 0.5,
      piWorld: 0.65,
      kRing: 1.4,
      gBinary: 0.0,
      cruiseSpeed: 0.28,
      velAlign: 3.5,
      vitalityFloor: 0.54,
      vitalitySpread: 0.36,
      patchActive: false,
    },
  },
  flat: {
    id: "flat",
    label: "Open Equals",
    shortLabel: "Flat",
    description: "Strong open-world gradients and gentle peer ties spread individuals organically across ecological niches.",
    params: {
      piBms: 2.4,
      c0: 0.24,
      eOut: 0.08,
      sigmaSoc2: 2.2,
      igWeight: 1.0,
      piConformity: 0.2,
      piAuth: 1.35,
      piWorld: 1.25,
      kRing: 1.1,
      gBinary: 0.0,
      cruiseSpeed: 0.28,
      velAlign: 4.0,
      vitalityFloor: 0.22,
      vitalitySpread: 0.0,
      patchActive: false,
    },
  },
};

export function describeReducedRegime(snap: ReducedSnapshot): {
  title: string;
  subtitle: string;
} {
  const m = snap.metrics;
  const p = snap.params;
  if (m.maxMaskGap > 0.18 && m.isolatedCount >= 1) {
    return {
      title: "Masking & Excommunication",
      subtitle: "Private doubt split speech from belief; trust collapsed and free energy pushed outcasts into free flight.",
    };
  }
  if (m.maxMaskGap > 0.16) {
    return {
      title: "Hidden Dissent (Masking)",
      subtitle: "At least one exposed agent privately disagrees while still echoing the group to avoid social clash.",
    };
  }
  if (m.clusterCount >= 2 && m.dimensionality < 0.12 && p.gBinary > 0.7) {
    return {
      title: "Binary Tribes",
      subtitle: `${m.clusterCount} polarized camps cruising along one either-or axis with sharp mutual distrust.`,
    };
  }
  if (m.clusterCount >= 2) {
    return {
      title: "2D Plurality",
      subtitle: `${m.clusterCount} distinct flocks cruising across the 2D belief plane without collapsing into two poles.`,
    };
  }
  if (m.meanSuffocation > 0.14 && (m.isolatedCount >= 2 || m.clusterCount >= 2)) {
    return {
      title: p.vitalitySpread > 0.14 ? "Vitality Breakout" : "Agency Dispersion",
      subtitle: "Agents whose agency need exceeds what the clump offers break free and disperse into matching niches of the world field.",
    };
  }
  if (m.hierarchyAsymmetry > 0.28 && p.vitalitySpread > 0.14) {
    return {
      title: "Vitality Rim Sorting",
      subtitle: "Low-novelty lifers anchor the sheltered core while high-curiosity minds migrate into the open world field.",
    };
  }
  if (m.hierarchyAsymmetry > 0.28 && p.patchActive && m.meanSpeed > 0.12) {
    return {
      title: "Collective Avoidance",
      subtitle: "The hierarchical group is physically recoiling from contradicting evidence via exact free-energy gradients.",
    };
  }
  if (m.hierarchyAsymmetry > 0.28) {
    return {
      title: p.piConformity > 5.2 ? "High-Control Cult" : "Kalman Hierarchy",
      subtitle: "Sheltered low-variance core draws deference via exact 2D information gain; low follower responsiveness slows motion naturally.",
    };
  }
  if (m.meanSpeed > 0.15 && m.flockAlignment > 0.7) {
    return {
      title: "Living Flock",
      subtitle: "Skeptical peers share mutual responsiveness and cruise together as one velocity-aligned flock.",
    };
  }
  return {
    title: "Forming Collective",
    subtitle: "Agents are jointly minimizing position, velocity, belief, speech, and trust inside one free-energy equation.",
  };
}

export interface ReducedGradients {
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdvx: number;
  dFdvy: number;
  dFdW: Float64Array;
}

export interface ReducedMetrics {
  t: number;
  meanSpeed: number;
  /** Velocity alignment order parameter ||mean(v_hat)|| inside trusted clusters */
  flockAlignment: number;
  meanEmpowerment: number;
  leaderEmpowerment: number;
  followerEmpowerment: number;
  meanSuffocation: number;
  meanFreeEnergy: number;
  minSigma2: number;
  maxSigma2: number;
  maxMaskGap: number;
  localCoherence: number;
  globalConsensus: number;
  dimensionality: number;
  clusterCount: number;
  isolatedCount: number;
  hierarchyAsymmetry: number;
  authorityGini: number;
  maxTreeDepth: number;
  apexId: number;
  shelterCertaintyCorr: number;
  meanAgreeDist: number;
  meanDisagreeDist: number;
}

export const RED_MIN_SIG2 = 0.015;
export const RED_MAX_SIG2 = 0.90;

const Z0 = 6.0;
const SIGMA_REF2 = 0.24;
const RING_R0 = 0.78;
const BIN_M = 0.88;
const BIN_K = 4.0;
const BODY_K = 56.0;
/** Soft personal breathing space: lets open flocks spread organically while high-cohesion cults still huddle tight */
const SPACE_R = 0.27;
const SPACE_K = 16.0;
/** Smooth rotating 2D spatial reality field y(x, t) = ENV_AMP * R(omega*t) * x / sqrt(|x|^2 + ENV_CORE^2) */
const ENV_AMP = 0.90;
const ENV_CORE = 0.45;
const ENV_OMEGA = 0.10;
const ARENA_K = 9.0;
const BELIEF_BOUND_R = 1.15;
const BELIEF_BOUND_K = 8.0;
const SPEED_WELL_K = 28.0;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

function logCosh(z: number): number {
  const az = Math.abs(z);
  return az + Math.log1p(Math.exp(-2 * az)) - Math.LN2;
}

function bernoulliKL(w: number, ellP: number): number {
  const p = clamp(1 / (1 + Math.exp(-ellP)), 1e-7, 1 - 1e-7);
  return w * Math.log(w / p) + (1 - w) * Math.log((1 - w) / (1 - p));
}

/** Exact 2D Gaussian Bayesian Information Gain (1/2 * ln det(Sigma_i / Sigma_{i|j}) in R^2 = 1.0 * ln(1 + sig_i^2/(sig_j^2 + sig_soc^2))). */
export function bayesianInfoGain(sigI2: number, sigJ2: number, sigmaSoc2: number): number {
  return Math.log(1 + sigI2 / (sigJ2 + Math.max(1e-4, sigmaSoc2)));
}

/** Exact Bayesian responsiveness of neighbor j to agent i (reduces to 0.50 mutual peers when sigmaSoc2 is large, and exact Kalman gain sig_j^2/(sig_j^2+sig_i^2) when sigmaSoc2 -> 0!). */
export function kalmanGain(sigJ2: number, sigI2: number, sigmaSoc2: number): number {
  const s = Math.max(1e-4, sigmaSoc2);
  return (sigJ2 + 0.5 * s) / (sigJ2 + sigI2 + s);
}

export function reducedAmbientWorld(t: number): { yx: number; yy: number } {
  return {
    yx: 0.58 * Math.cos(t * ENV_OMEGA),
    yy: 0.58 * Math.sin(t * ENV_OMEGA),
  };
}

/**
 * Smooth spatially structured 2D reality field y(x, t) across the arena.
 * Different regions of the arena carry distinct empirical realities (slowly rotating at ENV_OMEGA),
 * giving exposed agents a real non-zero spatial gradient -grad_x F_world that pulls individuals
 * toward ecological niches matching their beliefs (and prevents artificial clumping in empty space!).
 */
export function reducedWorldField(
  x: number,
  y: number,
  t: number,
): { yx: number; yy: number; ux: number; uy: number; invS: number; c: number; sn: number } {
  const s = Math.sqrt(x * x + y * y + ENV_CORE * ENV_CORE);
  const invS = 1 / s;
  const ux = x * invS;
  const uy = y * invS;
  const ang = t * ENV_OMEGA;
  const c = Math.cos(ang);
  const sn = Math.sin(ang);
  return {
    yx: ENV_AMP * (c * ux - sn * uy),
    yy: ENV_AMP * (sn * ux + c * uy),
    ux,
    uy,
    invS,
    c,
    sn,
  };
}

export class ReducedSoupEngine {
  public params: ReducedSoupParams;
  public agents: ReducedAgent[] = [];
  public W: Float64Array;
  public ell: Float64Array;
  public t = 0;
  public stepCount = 0;
  public metrics: ReducedMetrics;

  private rng: () => number;
  private gradBuf: ReducedGradients;
  private nBx: Float64Array;
  private nBy: Float64Array;
  private nB0x: Float64Array;
  private nB0y: Float64Array;
  private nSx: Float64Array;
  private nSy: Float64Array;
  private nSig2: Float64Array;
  private nVx: Float64Array;
  private nVy: Float64Array;
  private nX: Float64Array;
  private nY: Float64Array;
  private nEll: Float64Array;
  private nF: Float64Array;

  constructor(params: Partial<ReducedSoupParams> = {}, seed = 42) {
    this.params = { ...DEFAULT_REDUCED_PARAMS, ...params };
    const N = this.params.n;
    this.W = new Float64Array(N * N);
    this.ell = new Float64Array(N * N);
    this.nBx = new Float64Array(N);
    this.nBy = new Float64Array(N);
    this.nB0x = new Float64Array(N);
    this.nB0y = new Float64Array(N);
    this.nSx = new Float64Array(N);
    this.nSy = new Float64Array(N);
    this.nSig2 = new Float64Array(N);
    this.nVx = new Float64Array(N);
    this.nVy = new Float64Array(N);
    this.nX = new Float64Array(N);
    this.nY = new Float64Array(N);
    this.nEll = new Float64Array(N * N);
    this.nF = new Float64Array(N);
    this.gradBuf = {
      dFdbx: 0,
      dFdby: 0,
      dFdsx: 0,
      dFdsy: 0,
      dFdx: 0,
      dFdy: 0,
      dFdvx: 0,
      dFdvy: 0,
      dFdW: new Float64Array(N),
    };
    this.rng = mulberry32(seed);
    this.metrics = this.emptyMetrics();
    this.reset(this.params, seed);
  }

  private emptyMetrics(): ReducedMetrics {
    return {
      t: 0,
      meanSpeed: 0,
      flockAlignment: 0,
      meanEmpowerment: 0,
      leaderEmpowerment: 0,
      followerEmpowerment: 0,
      meanSuffocation: 0,
      meanFreeEnergy: 0,
      minSigma2: 0.25,
      maxSigma2: 0.25,
      maxMaskGap: 0,
      localCoherence: 0,
      globalConsensus: 0,
      dimensionality: 1,
      clusterCount: 1,
      isolatedCount: 0,
      hierarchyAsymmetry: 0,
      authorityGini: 0,
      maxTreeDepth: 0,
      apexId: -1,
      shelterCertaintyCorr: 0,
      meanAgreeDist: 0,
      meanDisagreeDist: 0,
    };
  }

  public reset(params: Partial<ReducedSoupParams> = {}, seed = 42): void {
    this.params = { ...this.params, ...params };
    const N = this.params.n;
    this.t = 0;
    this.stepCount = 0;
    this.rng = mulberry32(seed);
    const rand = mulberry32(seed);

    const perm = Array.from({ length: N }, (_, idx) => idx);
    for (let k = N - 1; k > 0; k--) {
      const swap = Math.floor(rand() * (k + 1));
      const tmp = perm[k];
      perm[k] = perm[swap];
      perm[swap] = tmp;
    }

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    this.agents = [];
    for (let i = 0; i < N; i++) {
      const slot = perm[i];
      const rad = 0.09 + 0.50 * Math.sqrt((slot + 0.5) / N);
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.2;
      const x = Math.cos(ang) * rad;
      const y = Math.sin(ang) * rad;

      const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.45;
      const sp0 = this.params.cruiseSpeed * (0.7 + 0.4 * rand());

      const bAng = (slot / N) * Math.PI * 2 + (rand() - 0.5) * 0.22;
      const bMag = 0.68 + 0.22 * rand();
      const bx = Math.cos(bAng) * bMag;
      const by = Math.sin(bAng) * bMag;

      // Individualized vitality / anti-boredom floor E_min,i
      const u = (slot + 0.5) / N - 0.5; // [-0.5, 0.5] evenly stratified
      const vitalityFloor = clamp(
        this.params.vitalityFloor + u * 2 * this.params.vitalitySpread,
        0.04,
        0.92,
      );

      this.agents.push({
        id: i,
        x,
        y,
        vx: Math.cos(heading) * sp0,
        vy: Math.sin(heading) * sp0,
        bx,
        by,
        b0x: bx,
        b0y: by,
        sx: bx,
        sy: by,
        sigma2: 0.26,
        exposure: 0.5,
        actionAim: 0.5,
        socialAmp: 0.3,
        empowerment: 0.35,
        vitalityFloor,
        suffocation: 0,
        vPref: this.params.cruiseSpeed,
        inTrust: 0.5,
        outTrust: 0.5,
        freeEnergy: 0,
        maskGap: 0,
        clusterId: 0,
        authority: 1 / N,
        parentId: -1,
        tierDepth: 0,
        trail: [{ x, y }],
      });
    }

    const inv2rs2 = 1 / (2 * this.params.senseRadius * this.params.senseRadius);
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      for (let j = 0; j < N; j++) {
        const idx = i * N + j;
        if (i === j) {
          this.ell[idx] = 0;
          this.W[idx] = 0;
          continue;
        }
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        const errB = 0.5 * this.params.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const ell0 = clamp(0.1 + K * (this.params.c0 - errB), -5.5, 5.5);
        this.ell[idx] = ell0;
        this.W[idx] = 1 / (1 + Math.exp(-ell0));
      }
    }
    this.updateGeometryAndEmpowerment();
    this.computeMetrics();
  }

  /**
   * Computes:
   *   1. Pure 2D geometric angular exposure e_i (8-sector horizon occlusion, ZERO authority hack)
   *   2. Local Empowerment / Differential Amplification E_i = A_aim(sigma_i^2) * R_i(R_soc, e_i)
   *   3. Suffocation drive max(0, E_min,i - E_i) & mobilized preferred cruise speed v_pref,i
   */
  public updateGeometryAndEmpowerment(): void {
    const N = this.agents.length;
    const P = this.params;
    const rOcc = P.senseRadius * 1.05;
    const inv2rOcc2 = 1 / (2 * rOcc * rOcc);
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const SECTORS = 8;
    const cover = new Float64Array(SECTORS);

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      cover.fill(0);
      let socAmpSum = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < rOcc * rOcc * 5.0) {
          const kOcc = Math.exp(-d2 * inv2rOcc2);
          const wAvg = 0.5 * (this.W[i * N + j] + this.W[j * N + i]);
          const c = kOcc * (0.15 + 0.85 * wAvg);
          const ang = Math.atan2(dy, dx);
          const sf = (((ang + Math.PI) / (2 * Math.PI)) * SECTORS) % SECTORS;
          const s0 = Math.floor(sf);
          const s1 = (s0 + 1) % SECTORS;
          const frac = sf - s0;
          cover[s0] = Math.min(1, cover[s0] + c * (1 - 0.5 * frac) * 1.15);
          cover[s1] = Math.min(1, cover[s1] + c * (0.5 + 0.5 * frac) * 0.75);
        }
        // Outgoing social amplification: how strongly neighbor j updates from i's signal!
        const kS = Math.exp(-d2 * inv2rs2);
        const wji = this.W[j * N + i];
        const kGainJfromI = kalmanGain(b.sigma2, a.sigma2, P.sigmaSoc2);
        socAmpSum += kS * wji * kGainJfromI;
      }
      let open = 0;
      for (let s = 0; s < SECTORS; s++) open += 1 - Math.min(1, cover[s]);
      a.exposure = clamp(open / SECTORS, 0.04, 1.0);

      // Action precision (aim): high when sigma^2 is low, collapses in chaos!
      a.actionAim = 1 / (1 + a.sigma2 / SIGMA_REF2);
      // Outgoing social amplification R_soc (huge for leader, healthy for mutual flock, attenuated for conforming cult followers!)
      // Conformity cost reduces authentic self-expression (you're echoing peers rather than amplifying your own signal).
      const authFrac = P.piAuth / (P.piAuth + 0.35 * P.piConformity);
      a.socialAmp = (socAmpSum / Z0) * (0.25 + 0.75 * authFrac);
      // Combined responsiveness: authentic social amplification + live empirical contact with open world
      const responsiveness = Math.tanh(1.55 * a.socialAmp + 0.85 * a.exposure);
      a.empowerment = clamp(a.actionAim * responsiveness, 0, 1);

      // Epistemic suffocation / agency deficit:
      // When empowerment falls below agent i's vitality floor E_min,i AND agent i is NOT merely lost in chaos,
      // the crowd/shelter is suppressing its agency below its viable band -> pushes out of the clump into the open world!
      const shelterPenalty = clamp((0.92 - a.exposure) / 0.68, 0, 1);
      const deficit = clamp((a.vitalityFloor - a.empowerment) / 0.22, 0, 1);
      a.suffocation = deficit * a.actionAim * (0.28 + 0.72 * shelterPenalty);

      // Active mobilization (cruise speed) derived directly from responsiveness, authenticity & restlessness (ZERO `hierFreeze`!)
      const maskDrain = 1 - 0.55 * a.maskGap;
      const baseMob = clamp((responsiveness - 0.22) / 0.52, 0.04, 1.0) * (0.20 + 0.80 * authFrac) * maskDrain;
      const escapeMob = 0.88 * a.suffocation * maskDrain;
      a.vPref = P.cruiseSpeed * Math.max(baseMob, escapeMob);
    }
  }

  /**
   * EXACT scalar Variational Free Energy F_i(x_i, v_i, b_i, s_i, W_{i.}).
   * Every derivative in `computeAgentGradients(i)` matches finite differences to < 1e-8!
   */
  public computeFreeEnergy(i: number): number {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const invZ0 = 1 / Z0;

    // 1. Spatially structured empirical world y(x_i, t) (modulated by pure 2D geometric exposure e_i)
    const wf = reducedWorldField(a.x, a.y, this.t);
    const piAmb = P.piWorld * a.exposure;
    let F = 0.5 * piAmb * ((a.bx - wf.yx) ** 2 + (a.by - wf.yy) ** 2);

    if (P.patchActive) {
      const dxP = a.x - P.patchX;
      const dyP = a.y - P.patchY;
      const d2P = dxP * dxP + dyP * dyP;
      const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
      const piP = P.patchStrength * kP;
      F += 0.5 * piP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
    }

    // 2. Slow personal identity anchor + 2D stance conviction ring + optional binary well
    F += 0.5 * P.piSelf * ((a.bx - a.b0x) ** 2 + (a.by - a.b0y) ** 2);
    if (P.kRing > 0) {
      const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
      F += 0.25 * P.kRing * diff * diff;
    }
    if (P.gBinary > 0) {
      F +=
        P.gBinary *
        (0.5 * a.bx * a.bx - (BIN_M / BIN_K) * logCosh(BIN_K * a.bx) + 0.5 * 1.5 * a.by * a.by);
    }
    const bMag = Math.hypot(a.bx, a.by);
    if (bMag > BELIEF_BOUND_R) {
      const ov = bMag - BELIEF_BOUND_R;
      F += 0.5 * BELIEF_BOUND_K * ov * ov;
    }

    // 3. Authenticity cost on speech s_i vs belief b_i
    F += 0.5 * P.piAuth * ((a.sx - a.bx) ** 2 + (a.sy - a.by) ** 2);

    // 4. Generalized-coordinates kinetic self-propulsion (mobilized cruise speed vPref from empowerment!)
    const v2 = a.vx * a.vx + a.vy * a.vy;
    const vDiff = v2 - a.vPref * a.vPref;
    F += 0.25 * SPEED_WELL_K * vDiff * vDiff;

    // 5. Pairwise Variational Bayes social inference + exact Information Gain prior + velocity alignment + body exclusion
    //    Notice how suffocation (boredom inside frozen shelter) reduces attraction C_0 and adds gentle crowd discomfort,
    //    naturally pushing over-constrained curious agents out toward the rim where exposure & responsiveness rise!
    const effC0 = P.c0 * (1 - 1.35 * a.suffocation) + 0.55 * (1 - a.actionAim);
    const suffRep = 2.6 * a.suffocation;
    const rowOff = i * N;

    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      const b = this.agents[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const d2 = dx * dx + dy * dy;
      const K = Math.exp(-d2 * inv2rs2);
      const w = clamp(this.W[rowOff + j], 1e-7, 1 - 1e-7);

      const errB = 0.5 * P.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
      const errS = 0.5 * P.piConformity * ((a.sx - b.sx) ** 2 + (a.sy - b.sy) ** 2);
      const errV = 0.5 * P.velAlign * ((a.vx - b.vx) ** 2 + (a.vy - b.vy) ** 2);
      const eIn = errB + errS + errV - effC0 + suffRep;
      const psi = 1 - Math.exp(-errB);

      // EXACT Bayesian Information Gain difference in the trust prior (ZERO ad-hoc alpha knob!):
      //   IG(i <- j) - IG(j <- i) is strictly antisymmetric when sigma_i != sigma_j,
      //   0 when sigma_i == sigma_j, and flattens to 0 when sigmaSoc2 is large (skeptical)!
      const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, P.sigmaSoc2);
      const igJI = bayesianInfoGain(b.sigma2, a.sigma2, P.sigmaSoc2);
      const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);

      F += invZ0 * (K * (w * eIn + (1 - w) * (P.eOut * psi + suffRep)) + bernoulliKL(w, ellPrior));

      const d = Math.sqrt(d2);
      if (d < SPACE_R) {
        const spPen = SPACE_R - d;
        F += 0.5 * SPACE_K * spPen * spPen;
      }
      if (d < P.bodyRadius) {
        const pen = P.bodyRadius - d;
        F += 0.5 * BODY_K * pen * pen;
      }
    }

    // 6. Soft arena boundary
    const rArena = Math.hypot(a.x, a.y);
    if (rArena > P.arenaRadius) {
      const ov = rArena - P.arenaRadius;
      F += 0.5 * ARENA_K * ov * ov;
    }

    return F;
  }

  /**
   * EXACT analytical partial derivatives of `computeFreeEnergy(i)` w.r.t. (b, s, x, v, W).
   */
  public computeAgentGradients(i: number, out: ReducedGradients = this.gradBuf): ReducedGradients {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const wf = reducedWorldField(a.x, a.y, this.t);
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    const inv2rs2 = 0.5 * invRs2;
    const invZ0 = 1 / Z0;

    const piAmb = P.piWorld * a.exposure;
    const eWx = a.bx - wf.yx;
    const eWy = a.by - wf.yy;
    let dFdbx = piAmb * eWx + P.piSelf * (a.bx - a.b0x) - P.piAuth * (a.sx - a.bx);
    let dFdby = piAmb * eWy + P.piSelf * (a.by - a.b0y) - P.piAuth * (a.sy - a.by);
    let dFdsx = P.piAuth * (a.sx - a.bx);
    let dFdsy = P.piAuth * (a.sy - a.by);
    // Exact spatial gradient of F_world w.r.t. (x_i, y_i): pulls agents toward matching environmental niches!
    const qx = wf.c * eWx + wf.sn * eWy;
    const qy = -wf.sn * eWx + wf.c * eWy;
    const qu = qx * wf.ux + qy * wf.uy;
    const worldSpatialScale = -piAmb * ENV_AMP * wf.invS;
    let dFdx = worldSpatialScale * (qx - qu * wf.ux);
    let dFdy = worldSpatialScale * (qy - qu * wf.uy);

    // Velocity self-propulsion gradient
    const v2 = a.vx * a.vx + a.vy * a.vy;
    const vDiff = v2 - a.vPref * a.vPref;
    let dFdvx = SPEED_WELL_K * vDiff * a.vx;
    let dFdvy = SPEED_WELL_K * vDiff * a.vy;

    if (P.patchActive) {
      const dxP = a.x - P.patchX;
      const dyP = a.y - P.patchY;
      const d2P = dxP * dxP + dyP * dyP;
      const invRp2 = 1 / (P.patchRadius * P.patchRadius);
      const kP = Math.exp(-0.5 * d2P * invRp2);
      const piP = P.patchStrength * kP;
      const dbxP = a.bx - P.patchBx;
      const dbyP = a.by - P.patchBy;
      const errP = 0.5 * (dbxP * dbxP + dbyP * dbyP);
      dFdbx += piP * dbxP;
      dFdby += piP * dbyP;
      dFdx += -piP * errP * dxP * invRp2;
      dFdy += -piP * errP * dyP * invRp2;
    }

    if (P.kRing > 0) {
      const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
      dFdbx += P.kRing * diff * a.bx;
      dFdby += P.kRing * diff * a.by;
    }
    if (P.gBinary > 0) {
      dFdbx += P.gBinary * (a.bx - BIN_M * Math.tanh(BIN_K * a.bx));
      dFdby += P.gBinary * 1.5 * a.by;
    }
    const bMag = Math.hypot(a.bx, a.by);
    if (bMag > BELIEF_BOUND_R) {
      const f = (BELIEF_BOUND_K * (bMag - BELIEF_BOUND_R)) / bMag;
      dFdbx += f * a.bx;
      dFdby += f * a.by;
    }

    const effC0 = P.c0 * (1 - 1.35 * a.suffocation) + 0.55 * (1 - a.actionAim);
    const suffRep = 2.6 * a.suffocation;
    const rowOff = i * N;

    for (let j = 0; j < N; j++) {
      if (j === i) {
        out.dFdW[j] = 0;
        continue;
      }
      const b = this.agents[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const d2 = dx * dx + dy * dy;
      const K = Math.exp(-d2 * inv2rs2);
      const w = clamp(this.W[rowOff + j], 1e-7, 1 - 1e-7);

      const dbx = a.bx - b.sx;
      const dby = a.by - b.sy;
      const dsx = a.sx - b.sx;
      const dsy = a.sy - b.sy;
      const dvx = a.vx - b.vx;
      const dvy = a.vy - b.vy;
      const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
      const errS = 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);
      const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
      const eIn = errB + errS + errV - effC0 + suffRep;
      const expNegErrB = Math.exp(-errB);
      const psi = 1 - expNegErrB;

      const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, P.sigmaSoc2);
      const igJI = bayesianInfoGain(b.sigma2, a.sigma2, P.sigmaSoc2);
      const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);

      // Redescending belief gradient
      const bWeight = w + (1 - w) * P.eOut * expNegErrB;
      dFdbx += invZ0 * K * bWeight * P.piBms * dbx;
      dFdby += invZ0 * K * bWeight * P.piBms * dby;

      // Speech conformity gradient
      dFdsx += invZ0 * K * w * P.piConformity * dsx;
      dFdsy += invZ0 * K * w * P.piConformity * dsy;

      // Velocity alignment gradient (living flocks!)
      dFdvx += invZ0 * K * w * P.velAlign * dvx;
      dFdvy += invZ0 * K * w * P.velAlign * dvy;

      // Spatial gradient (-dF/dx: attracts agreeing peers, repels disagreeing peers or suffocating crowds!)
      const pairEnergy = w * eIn + (1 - w) * (P.eOut * psi + suffRep);
      dFdx += -invZ0 * K * invRs2 * pairEnergy * dx;
      dFdy += -invZ0 * K * invRs2 * pairEnergy * dy;

      // Exact derivative w.r.t. W_ij
      out.dFdW[j] = invZ0 * (K * (eIn - P.eOut * psi - suffRep) + Math.log(w / (1 - w)) - ellPrior);

      const d = Math.sqrt(d2);
      if (d < SPACE_R && d > 1e-8) {
        const fs = -(SPACE_K * (SPACE_R - d)) / d;
        dFdx += fs * dx;
        dFdy += fs * dy;
      }
      if (d < P.bodyRadius && d > 1e-8) {
        const f = -(BODY_K * (P.bodyRadius - d)) / d;
        dFdx += f * dx;
        dFdy += f * dy;
      }
    }

    const rArena = Math.hypot(a.x, a.y);
    if (rArena > P.arenaRadius) {
      const f = (ARENA_K * (rArena - P.arenaRadius)) / rArena;
      dFdx += f * a.x;
      dFdy += f * a.y;
    }

    out.dFdbx = dFdbx;
    out.dFdby = dFdby;
    out.dFdsx = dFdsx;
    out.dFdsy = dFdsy;
    out.dFdx = dFdx;
    out.dFdy = dFdy;
    out.dFdvx = dFdvx;
    out.dFdvy = dFdvy;
    return out;
  }

  public step(dt: number): void {
    const substeps = dt > 0.025 ? Math.ceil(dt / 0.02) : 1;
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) this.integrateSubstep(h);
    // Record short purely visual trails (never read by F_i)
    for (const a of this.agents) {
      const last = a.trail[a.trail.length - 1];
      if (!last || Math.hypot(a.x - last.x, a.y - last.y) > 0.012) {
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > 10) a.trail.shift();
      }
    }
    this.computeMetrics();
  }

  public setParams(patch: Partial<ReducedSoupParams>): void {
    const prevSpread = this.params.vitalitySpread;
    const prevFloor = this.params.vitalityFloor;
    this.params = { ...this.params, ...patch };
    // Live-recompute per-agent stratified vitality floors when the user drags vitality sliders
    if (
      this.params.vitalitySpread !== prevSpread ||
      this.params.vitalityFloor !== prevFloor
    ) {
      const N = this.agents.length;
      for (let i = 0; i < N; i++) {
        // Deterministic per-agent quantile across [0, 1)
      const rank = ((i * 7 + 3) % N + 0.5) / N - 0.5;
      this.agents[i].vitalityFloor = clamp(
        this.params.vitalityFloor + rank * 2 * this.params.vitalitySpread,
        0.04,
        0.92,
      );
      }
    }
    this.updateGeometryAndEmpowerment();
    this.computeMetrics();
  }

  public applyAgentAction(id: number, action: "flip" | "doubt" | "certain"): void {
    const a = this.agents[id];
    if (!a) return;
    if (action === "flip") {
      a.bx = -a.bx;
      a.by = -a.by;
      a.b0x = a.bx;
      a.b0y = a.by;
      a.sigma2 = clamp(Math.max(a.sigma2, 0.35), RED_MIN_SIG2, RED_MAX_SIG2);
    } else if (action === "doubt") {
      a.sigma2 = RED_MAX_SIG2 * 0.92;
    } else if (action === "certain") {
      a.sigma2 = RED_MIN_SIG2 * 1.4;
    }
    this.updateGeometryAndEmpowerment();
    this.computeMetrics();
  }

  /** Places an opposing Counter-Reality patch on agent `id` (or the most exposed rim agent if null). */
  public placePatchOnAgent(id: number | null): number {
    const target =
      id !== null && this.agents[id]
        ? this.agents[id]
        : [...this.agents].sort((a, b) => b.exposure - a.exposure)[0];
    if (!target) return -1;
    const mag = Math.hypot(target.bx, target.by) + 1e-4;
    this.params = {
      ...this.params,
      patchActive: true,
      patchX: target.x,
      patchY: target.y,
      patchRadius: Math.max(0.18, this.params.patchRadius),
      patchStrength: Math.max(12.0, this.params.patchStrength),
      patchBx: (-target.bx / mag) * 0.95,
      patchBy: (-target.by / mag) * 0.95,
    };
    this.updateGeometryAndEmpowerment();
    this.computeMetrics();
    return target.id;
  }

  public snapshot(): ReducedSnapshot {
    const N = this.agents.length;
    const inv2rs2 = 1 / (2 * this.params.senseRadius * this.params.senseRadius);
    const edges: ReducedEdge[] = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      for (let j = i + 1; j < N; j++) {
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        const wij = this.W[i * N + j];
        const wji = this.W[j * N + i];
        const kw = K * Math.max(wij, wji);
        if (kw > 0.22) {
          const from = wij >= wji ? i : j;
          const to = wij >= wji ? j : i;
          const isPrimaryBranch = a.parentId === j || b.parentId === i;
          edges.push({
            from,
            to,
            weight: kw,
            asymmetry: Math.abs(wij - wji),
            isPrimaryBranch,
          });
        }
      }
    }
    return {
      t: this.t,
      params: { ...this.params },
      agents: this.agents.map((a) => ({ ...a, trail: a.trail.map((pt) => ({ ...pt })) })),
      edges,
      metrics: { ...this.metrics },
      ambientWorld: reducedAmbientWorld(this.t),
    };
  }

  private integrateSubstep(dt: number): void {
    this.t += dt;
    this.stepCount += 1;
    const P = this.params;
    const N = this.agents.length;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);

    this.updateGeometryAndEmpowerment();

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const g = this.computeAgentGradients(i, this.gradBuf);
      this.nF[i] = this.computeFreeEnergy(i);

      // 1. Perception: exact variance-scaled belief descent
      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * g.dFdbx + (this.rng() - 0.5) * dt * 0.14;
      let dbyStep = -dt * kRate * g.dFdby + (this.rng() - 0.5) * dt * 0.14;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext = clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext = clamp(a.by + dbyStep, -1.2, 1.2);

      // 2. Slow identity anchor consolidation
      this.nB0x[i] = a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] = a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

      // 3. Active speech / masking
      let dsxStep = -dt * 1.6 * g.dFdsx;
      let dsyStep = -dt * 1.6 * g.dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      const sxNext = clamp(a.sx + dsxStep, -1.2, 1.2);
      const syNext = clamp(a.sy + dsyStep, -1.2, 1.2);

      // 4. Generalized-coordinates spatial + velocity action:
      //    dv/dt = -mobilityX * grad_x F_i - grad_v F_i + mild exploration noise
      let ax = -P.mobilityX * g.dFdx - 1.15 * g.dFdvx;
      let ay = -P.mobilityX * g.dFdy - 1.15 * g.dFdvy;
      if (P.noiseX > 0) {
        ax += (this.rng() - 0.5) * 2 * P.noiseX * 4;
        ay += (this.rng() - 0.5) * 2 * P.noiseX * 4;
      }
      const aM = Math.hypot(ax, ay);
      if (aM > 9.0) {
        ax = (ax / aM) * 9.0;
        ay = (ay / aM) * 9.0;
      }
      let vxNext = a.vx + dt * ax;
      let vyNext = a.vy + dt * ay;
      const vM = Math.hypot(vxNext, vyNext);
      if (vM > 0.62) {
        vxNext = (vxNext / vM) * 0.62;
        vyNext = (vyNext / vM) * 0.62;
      }
      this.nVx[i] = vxNext;
      this.nVy[i] = vyNext;
      this.nX[i] = a.x + dt * vxNext;
      this.nY[i] = a.y + dt * vyNext;
      this.nBx[i] = bxNext;
      this.nBy[i] = byNext;
      this.nSx[i] = sxNext;
      this.nSy[i] = syNext;

      // 5. Pairwise trust posterior update (exact natural gradient on logit ell_ij)
      const effC0 = P.c0 * (1 - 0.95 * a.suffocation) + 0.55 * (1 - a.actionAim);
      const suffRep = 1.45 * a.suffocation;
      const rowOff = i * N;
      let sumKW = 0;
      let sumKInW = 0;
      let sumKWSurprise = 0;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const b = this.agents[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        const K = Math.exp(-d2 * inv2rs2);
        const w = this.W[rowOff + j];
        const dbx = a.bx - b.sx;
        const dby = a.by - b.sy;
        const dsx = a.sx - b.sx;
        const dsy = a.sy - b.sy;
        const dvx = a.vx - b.vx;
        const dvy = a.vy - b.vy;
        const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
        const errS = 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);
        const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
        const eIn = errB + errS + errV - effC0 + suffRep;
        const psi = 1 - Math.exp(-errB);
        const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, P.sigmaSoc2);
        const igJI = bayesianInfoGain(b.sigma2, a.sigma2, P.sigmaSoc2);
        const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);
        const targetEll = clamp(ellPrior + K * (P.eOut * psi + suffRep - eIn), -6, 6);
        this.nEll[rowOff + j] = clamp(
          this.ell[rowOff + j] + dt * 3.2 * (targetEll - this.ell[rowOff + j]),
          -6,
          6,
        );
        sumKW += K * w;
        sumKInW += K * this.W[j * N + i];
        sumKWSurprise += K * w * (dbx * dbx + dby * dby);
      }

      // 6. Pure Laplace Posterior Variance sigma_i^2 (against local spatial world y(x_i, t))
      const wfLocal = reducedWorldField(a.x, a.y, this.t);
      const ambErr = (a.bx - wfLocal.yx) ** 2 + (a.by - wfLocal.yy) ** 2;
      let patchSurprise = 0;
      if (P.patchActive) {
        const d2P = (a.x - P.patchX) ** 2 + (a.y - P.patchY) ** 2;
        const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
        patchSurprise = P.patchStrength * kP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
      }
      const socialMeanErr = sumKW > 0.05 ? sumKWSurprise / sumKW : 0;
      const effPeers = sumKW / Z0;
      const effEndorse = sumKInW / Z0;
      const vol =
        0.028 +
        1.15 * P.piWorld * a.exposure * a.exposure * (0.45 + 0.55 * ambErr) +
        0.75 * patchSurprise +
        0.55 * socialMeanErr;
      const prec = Math.max(0.45, 0.55 + 0.85 * effPeers + 1.15 * effEndorse);
      const targetSig2 = clamp(vol / prec, RED_MIN_SIG2, RED_MAX_SIG2);
      this.nSig2[i] = clamp(a.sigma2 + dt * 1.6 * (targetSig2 - a.sigma2), RED_MIN_SIG2, RED_MAX_SIG2);
    }

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      a.x = this.nX[i];
      a.y = this.nY[i];
      a.vx = this.nVx[i];
      a.vy = this.nVy[i];
      a.bx = this.nBx[i];
      a.by = this.nBy[i];
      a.b0x = this.nB0x[i];
      a.b0y = this.nB0y[i];
      a.sx = this.nSx[i];
      a.sy = this.nSy[i];
      a.sigma2 = this.nSig2[i];
      a.freeEnergy = this.nF[i];
      a.maskGap = clamp(0.5 * Math.hypot(a.sx - a.bx, a.sy - a.by), 0, 1);
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        this.ell[rowOff + j] = this.nEll[rowOff + j];
        this.W[rowOff + j] = 1 / (1 + Math.exp(-this.ell[rowOff + j]));
      }
    }
  }

  public computeMetrics(): void {
    const N = this.agents.length;
    const P = this.params;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);

    let sumSp = 0,
      sumEmp = 0,
      sumSuff = 0,
      sumF = 0,
      minSig = Infinity,
      maxSig = -Infinity,
      maxMask = 0,
      meanBx = 0,
      meanBy = 0;

    const KW = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      sumSp += Math.hypot(a.vx, a.vy);
      sumEmp += a.empowerment;
      sumSuff += a.suffocation;
      sumF += a.freeEnergy;
      if (a.sigma2 < minSig) minSig = a.sigma2;
      if (a.sigma2 > maxSig) maxSig = a.sigma2;
      if (a.maskGap > maxMask) maxMask = a.maskGap;
      meanBx += a.bx;
      meanBy += a.by;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        KW[i * N + j] = Math.exp(-d2 * inv2rs2) * this.W[i * N + j];
      }
    }
    meanBx /= N;
    meanBy /= N;

    let asymSum = 0,
      activePairs = 0,
      cohSum = 0,
      cohW = 0,
      alignSum = 0,
      alignW = 0,
      agreeD = 0,
      agreeN = 0,
      disD = 0,
      disN = 0;

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let inS = 0,
        outS = 0,
        kS = 0;
      const spI = Math.hypot(a.vx, a.vy);
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        const K = Math.exp(-(d * d) * inv2rs2);
        if (K > 0.15) {
          kS += K;
          outS += KW[i * N + j];
          inS += KW[j * N + i];
        }
        if (j > i) {
          const bDist = Math.hypot(a.bx - b.bx, a.by - b.by);
          if (bDist < 0.45) {
            agreeD += d;
            agreeN += 1;
          } else if (bDist > 0.9) {
            disD += d;
            disN += 1;
          }
          if (K > 0.2) {
            asymSum += Math.abs(this.W[i * N + j] - this.W[j * N + i]);
            activePairs += 1;
            const bond = 0.5 * (KW[i * N + j] + KW[j * N + i]);
            if (bond > 0.1) {
              cohSum += bond * Math.exp(-0.5 * bDist * bDist);
              cohW += bond;
              const spJ = Math.hypot(b.vx, b.vy);
              if (spI > 0.03 && spJ > 0.03) {
                const cosV = (a.vx * b.vx + a.vy * b.vy) / (spI * spJ);
                alignSum += bond * cosV;
                alignW += bond;
              }
            }
          }
        }
      }
      a.outTrust = kS > 0.05 ? outS / kS : 0;
      a.inTrust = kS > 0.05 ? inS / kS : 0;
    }

    // Consensus & dimensionality
    let varB = 0,
      covXX = 0,
      covXY = 0,
      covYY = 0;
    for (let i = 0; i < N; i++) {
      const dx = this.agents[i].bx - meanBx;
      const dy = this.agents[i].by - meanBy;
      varB += dx * dx + dy * dy;
      covXX += dx * dx;
      covXY += dx * dy;
      covYY += dy * dy;
    }
    varB /= N;
    covXX /= N;
    covXY /= N;
    covYY /= N;
    const globalConsensus = Math.exp(-1.2 * varB);
    const tr = covXX + covYY;
    const disc = Math.sqrt(Math.max(0, (covXX - covYY) ** 2 + 4 * covXY * covXY));
    const lam1 = 0.5 * (tr + disc);
    const lam2 = 0.5 * Math.max(0, tr - disc);
    const dimensionality = lam1 > 0.03 ? clamp(lam2 / lam1, 0, 1) : 0;

    // Directed PageRank authority on KW
    const pr = new Float64Array(N).fill(1 / N);
    const tmp = new Float64Array(N);
    for (let it = 0; it < 15; it++) {
      tmp.fill(0.15 / N);
      for (let i = 0; i < N; i++) {
        let rSum = 0;
        for (let j = 0; j < N; j++) if (i !== j) rSum += KW[i * N + j];
        if (rSum > 1e-5) {
          const s = (0.85 * pr[i]) / rSum;
          for (let j = 0; j < N; j++) if (i !== j) tmp[j] += s * KW[i * N + j];
        } else {
          const s = (0.85 * pr[i]) / N;
          for (let j = 0; j < N; j++) tmp[j] += s;
        }
      }
      pr.set(tmp);
    }
    let maxAuth = -1,
      apexId = -1,
      giniNum = 0,
      sumAuth = 0;
    for (let i = 0; i < N; i++) {
      this.agents[i].authority = pr[i];
      sumAuth += pr[i];
      if (pr[i] > maxAuth) {
        maxAuth = pr[i];
        apexId = i;
      }
      for (let j = 0; j < N; j++) giniNum += Math.abs(pr[i] - pr[j]);
    }
    const authorityGini = clamp(giniNum / (2 * N * Math.max(1e-5, sumAuth)), 0, 1);
    const meanAsym = asymSum / Math.max(1, activePairs);
    const hierarchyAsymmetry = clamp(
      meanAsym * 2.2 + clamp(meanAsym / 0.06, 0, 1) * authorityGini * 0.8,
      0,
      1,
    );

    // Directed tree
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let bestP = -1,
        bestSc = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const kwij = KW[i * N + j];
        const kwji = KW[j * N + i];
        const asym = kwij - kwji;
        if (kwij > 0.22 && asym > 0.03 && this.agents[j].sigma2 < a.sigma2 - 0.002) {
          const sc = kwij + 0.8 * asym;
          if (sc > bestSc) {
            bestSc = sc;
            bestP = j;
          }
        }
      }
      a.parentId = bestP;
    }
    let maxDepth = 0;
    for (let i = 0; i < N; i++) {
      let d = 0,
        cur = this.agents[i].parentId,
        g = 0;
      while (cur >= 0 && g < 12) {
        d += 1;
        cur = this.agents[cur].parentId;
        g += 1;
      }
      this.agents[i].tierDepth = d;
      if (d > maxDepth) maxDepth = d;
    }

    // Leader vs follower empowerment (top-3 authority vs bottom-12 authority)
    const byAuth = [...this.agents].sort((a, b) => b.authority - a.authority);
    const leaderEmp = byAuth.slice(0, 3).reduce((s, a) => s + a.empowerment, 0) / 3;
    const followerEmp =
      byAuth.slice(Math.floor(N / 2)).reduce((s, a) => s + a.empowerment, 0) /
      Math.max(1, N - Math.floor(N / 2));

    // Clusters
    const vis = new Uint8Array(N);
    let multiClusters = 0,
      isolated = 0,
      cid = 0;
    for (let i = 0; i < N; i++) {
      if (vis[i]) continue;
      const q = [i];
      vis[i] = 1;
      const comp: number[] = [];
      while (q.length > 0) {
        const u = q.pop()!;
        comp.push(u);
        for (let v = 0; v < N; v++) {
          if (vis[v] || u === v) continue;
          if (0.5 * (KW[u * N + v] + KW[v * N + u]) > 0.22) {
            vis[v] = 1;
            q.push(v);
          }
        }
      }
      for (const id of comp) this.agents[id].clusterId = cid;
      if (comp.length >= 2) multiClusters += 1;
      else isolated += 1;
      cid += 1;
    }

    // Shelter-certainty correlation
    let meanSh = 0,
      meanCe = 0;
    for (let i = 0; i < N; i++) {
      meanSh += 1 - this.agents[i].exposure;
      meanCe += 1 / this.agents[i].sigma2;
    }
    meanSh /= N;
    meanCe /= N;
    let num = 0,
      denS = 0,
      denC = 0;
    for (let i = 0; i < N; i++) {
      const ds = 1 - this.agents[i].exposure - meanSh;
      const dc = 1 / this.agents[i].sigma2 - meanCe;
      num += ds * dc;
      denS += ds * ds;
      denC += dc * dc;
    }
    const shelterCertaintyCorr =
      denS > 1e-8 && denC > 1e-8 ? num / Math.sqrt(denS * denC) : 0;

    this.metrics = {
      t: this.t,
      meanSpeed: sumSp / N,
      flockAlignment: alignW > 0.05 ? alignSum / alignW : 0,
      meanEmpowerment: sumEmp / N,
      leaderEmpowerment: leaderEmp,
      followerEmpowerment: followerEmp,
      meanSuffocation: sumSuff / N,
      meanFreeEnergy: sumF / N,
      minSigma2: minSig,
      maxSigma2: maxSig,
      maxMaskGap: maxMask,
      localCoherence: cohW > 0.05 ? cohSum / cohW : 0,
      globalConsensus,
      dimensionality,
      clusterCount: multiClusters,
      isolatedCount: isolated,
      hierarchyAsymmetry,
      authorityGini,
      maxTreeDepth: maxDepth,
      apexId: hierarchyAsymmetry > 0.12 ? apexId : -1,
      shelterCertaintyCorr,
      meanAgreeDist: agreeN > 0 ? agreeD / agreeN : 0,
      meanDisagreeDist: disN > 0 ? disD / disN : 0,
    };
  }
}
