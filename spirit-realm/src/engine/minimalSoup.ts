/**
 * Minimal Active Inference Soup — Pass 5 (Exact Variational Bayes Free Energy F_i).
 *
 * Every dynamical force on agent i — perception (db_i/dt), public speech / masking (ds_i/dt),
 * pairwise trust gating (dW_ij/dt), AND spatial movement (dx_i/dt: cohesion, leader clustering,
 * shunning/excommunication, and reality avoidance) — is an EXACT analytical gradient of ONE
 * textbook Variational Free Energy functional F_i(b_i, s_i, x_i, W_{i.}):
 *
 *   F_i = F_world(b_i, x_i)
 *       + F_prior(b_i; b0_i)
 *       + F_ring(b_i) + F_binary(b_i)
 *       + F_auth(b_i, s_i)
 *       + (1 / Z_0) * sum_{j != i} [
 *             K(d_ij) * ( W_ij * E_in(i,j) + (1 - W_ij) * E_out * psi(i,j) )
 *           + KL( W_ij || pi_prior(sigma_i^2, sigma_j^2) )
 *         ]
 *       + F_body(x_i)
 *       + F_arena(x_i)
 *
 * where:
 *   E_in(i,j) = 0.5 * Pi_bms * ||b_i - s_j||^2 + 0.5 * Pi_c * ||s_i - s_j||^2 - C_0
 *   psi(i,j)  = 1 - exp(-0.5 * Pi_bms * ||b_i - s_j||^2)   (bounded Welsch disagreement clash)
 *   logit(pi_prior) = ell_0 + alpha * ln(sigma_i^2 / sigma_j^2)
 *
 * Placing precision-ratio deference inside the Bayesian prior KL(W || pi_prior) — where it
 * mathematically belongs — gives strong asymmetric deference (W_ij >> W_ji -> multi-tier trees)
 * while guaranteeing a confident leader is NEVER spatially repelled by an agreeing follower!
 */

export interface MinimalSoupParams {
  n: number;
  senseRadius: number;
  bodyRadius: number;
  arenaRadius: number;
  /** Disagreement sensitivity Pi_bms */
  piBms: number;
  /** Epistemic confirmation reward C_0 for an agreeing trusted peer */
  c0: number;
  /** Out-group proximity surprise E_out >= 0 (how uncomfortable nearby distrusted speech is) */
  eOut: number;
  /** Precision-ratio deference weight alpha on ln(sigma_i^2 / sigma_j^2) */
  alpha: number;
  /** Social conformity precision Pi_c on speech alignment ||s_i - s_j||^2 */
  piConformity: number;
  /** Authenticity precision Pi_auth on ||s_i - b_i||^2 */
  piAuth: number;
  /** Personal identity anchor precision Pi_self on ||b_i - b0_i||^2 */
  piSelf: number;
  /** Slow identity anchor consolidation rate eta_0 */
  priorLearnRate: number;
  /** Isotropic 2D stance-conviction ring potential strength (keeps beliefs vivid on ||b|| ~ 0.78 instead of decaying to 0) */
  kRing: number;
  /** Binary either-or prior strength g_bin (0 = isotropic R^2, >0 = double-well on +/- e_1) */
  gBinary: number;
  /** Ambient world reality precision Pi_world (modulated by pure 2D geometric angular exposure!) */
  piWorld: number;
  /** Spatial gradient mobility kappa_x */
  mobilityX: number;
  /** Viscous damping gamma_v on velocity */
  dampingV: number;
  /** Optional localized reality patch (empirically opposing belief y_patch at (patchX, patchY)) */
  patchActive: boolean;
  patchX: number;
  patchY: number;
  patchRadius: number;
  patchStrength: number;
  patchBx: number;
  patchBy: number;
  noiseX: number;
  sigmaRate: number;
  trustRate: number;
}

export const DEFAULT_MINIMAL_PARAMS: MinimalSoupParams = {
  n: 24,
  senseRadius: 0.34,
  bodyRadius: 0.145,
  arenaRadius: 0.90,
  piBms: 2.2,
  c0: 1.15,
  eOut: 0.08,
  alpha: 0.0,
  piConformity: 0.5,
  piAuth: 1.2,
  piSelf: 0.45,
  priorLearnRate: 0.04,
  kRing: 1.4,
  gBinary: 0.0,
  piWorld: 0.45,
  mobilityX: 0.9,
  dampingV: 3.0,
  patchActive: false,
  patchX: 0.32,
  patchY: 0.0,
  patchRadius: 0.20,
  patchStrength: 4.5,
  patchBx: -0.9,
  patchBy: 0.0,
  noiseX: 0.015,
  sigmaRate: 1.6,
  trustRate: 3.2,
};

export interface MinimalAgent {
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
  exposure: number;
  inTrust: number;
  outTrust: number;
  freeEnergy: number;
  maskGap: number;
  clusterId: number;
  authority: number;
  parentId: number;
  tierDepth: number;
}

export interface AgentGradients {
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdW: Float64Array;
}

export interface MinimalMetrics {
  t: number;
  meanFreeEnergy: number;
  meanSigma2: number;
  minSigma2: number;
  maxSigma2: number;
  meanMaskGap: number;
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

export const MIN_SIGMA2 = 0.015;
export const MAX_SIGMA2 = 0.90;

const Z0 = 6.0;
const RING_R0 = 0.78;
const BIN_M = 0.88;
const BIN_K = 4.0;
const BODY_STIFFNESS = 72.0;
const ARENA_STIFFNESS = 8.0;
const BELIEF_BOUND_R = 1.15;
const BELIEF_BOUND_K = 8.0;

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

/** Bernoulli KL divergence KL(w || p) with prior logit ellP = ln(p / (1 - p)) */
function bernoulliKL(w: number, ellP: number): number {
  const p = clamp(1 / (1 + Math.exp(-ellP)), 1e-7, 1 - 1e-7);
  return w * Math.log(w / p) + (1 - w) * Math.log((1 - w) / (1 - p));
}

/** Slowly rotating empirical world signal with realistic belief magnitude (~0.58) */
export function ambientWorldSignal(t: number): { yx: number; yy: number } {
  return {
    yx: 0.58 * Math.cos(t * 0.14),
    yy: 0.58 * Math.sin(t * 0.14),
  };
}

export class MinimalSoupEngine {
  public params: MinimalSoupParams;
  public agents: MinimalAgent[] = [];
  public W: Float64Array;
  public ell: Float64Array;
  public t = 0;
  public stepCount = 0;
  public metrics: MinimalMetrics;

  private rng: () => number;
  private gradBuf: AgentGradients;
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

  constructor(params: Partial<MinimalSoupParams> = {}, seed = 42) {
    this.params = { ...DEFAULT_MINIMAL_PARAMS, ...params };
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
      dFdW: new Float64Array(N),
    };
    this.rng = mulberry32(seed);
    this.metrics = this.emptyMetrics();
    this.reset(this.params, seed);
  }

  private emptyMetrics(): MinimalMetrics {
    return {
      t: 0,
      meanFreeEnergy: 0,
      meanSigma2: 0.25,
      minSigma2: 0.25,
      maxSigma2: 0.25,
      meanMaskGap: 0,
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

  public reset(params: Partial<MinimalSoupParams> = {}, seed = 42): void {
    this.params = { ...this.params, ...params };
    const N = this.params.n;
    if (this.W.length !== N * N) {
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
      this.gradBuf.dFdW = new Float64Array(N);
    }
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
      const rad = 0.08 + 0.48 * Math.sqrt((slot + 0.5) / N);
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.2;
      const x = Math.cos(ang) * rad;
      const y = Math.sin(ang) * rad;

      const bAng = (slot / N) * Math.PI * 2 + (rand() - 0.5) * 0.22;
      const bMag = 0.68 + 0.22 * rand();
      const bx = Math.cos(bAng) * bMag;
      const by = Math.sin(bAng) * bMag;

      this.agents.push({
        id: i,
        x,
        y,
        vx: (rand() - 0.5) * 0.04,
        vy: (rand() - 0.5) * 0.04,
        bx,
        by,
        b0x: bx,
        b0y: by,
        sx: bx,
        sy: by,
        sigma2: 0.28,
        exposure: 0.5,
        inTrust: 0.5,
        outTrust: 0.5,
        freeEnergy: 0,
        maskGap: 0,
        clusterId: 0,
        authority: 1 / N,
        parentId: -1,
        tierDepth: 0,
      });
    }

    // Initialize trust from initial belief compatibility (no artificial blind initial trust!)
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
        const ell0 = clamp(K * (this.params.c0 + this.params.eOut - errB), -6, 6);
        this.ell[idx] = ell0;
        this.W[idx] = 1 / (1 + Math.exp(-ell0));
      }
    }
    this.updateGeometricExposure();
    this.computeMetrics();
  }

  /**
   * Pure 2D geometric angular shelter (ZERO authority hack, ZERO cluster labels):
   * Measures how much of agent i's 360° horizon is occluded by nearby agreeing peers.
   */
  public updateGeometricExposure(): void {
    const N = this.agents.length;
    const rOcc = this.params.senseRadius * 1.05;
    const inv2r2 = 1 / (2 * rOcc * rOcc);
    const SECTORS = 8;
    const sectorCover = new Float64Array(SECTORS);

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      sectorCover.fill(0);
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy;
        if (d2 > rOcc * rOcc * 5.0) continue;
        const k = Math.exp(-d2 * inv2r2);
        const w = 0.5 * (this.W[i * N + j] + this.W[j * N + i]);
        const cover = k * (0.15 + 0.85 * w);
        const ang = Math.atan2(dy, dx);
        const sFloat = (((ang + Math.PI) / (2 * Math.PI)) * SECTORS) % SECTORS;
        const s0 = Math.floor(sFloat);
        const s1 = (s0 + 1) % SECTORS;
        const frac = sFloat - s0;
        sectorCover[s0] = Math.min(1, sectorCover[s0] + cover * (1 - 0.5 * frac) * 1.15);
        sectorCover[s1] = Math.min(1, sectorCover[s1] + cover * (0.5 + 0.5 * frac) * 0.75);
      }
      let openSum = 0;
      for (let s = 0; s < SECTORS; s++) {
        openSum += 1 - Math.min(1, sectorCover[s]);
      }
      a.exposure = clamp(openSum / SECTORS, 0.04, 1.0);
    }
  }

  /**
   * EXACT scalar Variational Free Energy F_i for agent i.
   */
  public computeFreeEnergy(i: number): number {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const amb = ambientWorldSignal(this.t);
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const invZ0 = 1 / Z0;

    // 1. World / reality prediction error (modulated by pure 2D geometric exposure!)
    const piAmb = P.piWorld * a.exposure;
    let F = 0.5 * piAmb * ((a.bx - amb.yx) ** 2 + (a.by - amb.yy) ** 2);

    if (P.patchActive) {
      const dxP = a.x - P.patchX;
      const dyP = a.y - P.patchY;
      const d2P = dxP * dxP + dyP * dyP;
      const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
      const piP = P.patchStrength * kP;
      F += 0.5 * piP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
    }

    // 2. Slow personal identity prior
    F += 0.5 * P.piSelf * ((a.bx - a.b0x) ** 2 + (a.by - a.b0y) ** 2);

    // 3. Isotropic 2D stance-conviction ring potential + optional binary either-or well + radial bound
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

    // 4. Authenticity cost on public speech s_i vs private belief b_i
    F += 0.5 * P.piAuth * ((a.sx - a.bx) ** 2 + (a.sy - a.by) ** 2);

    // 5. Intensive Gaussian-mixture pairwise social Free Energy + solid-body exclusion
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
      const eIn = errB + errS - P.c0;
      const psi = 1 - Math.exp(-errB);
      const ellPrior = clamp(-0.2 + P.alpha * Math.log(a.sigma2 / b.sigma2), -5.5, 5.5);

      F += invZ0 * (K * (w * eIn + (1 - w) * P.eOut * psi) + bernoulliKL(w, ellPrior));

      const d = Math.sqrt(d2);
      if (d < P.bodyRadius) {
        const pen = P.bodyRadius - d;
        F += 0.5 * BODY_STIFFNESS * pen * pen;
      }
    }

    // 6. Soft arena boundary potential
    const rArena = Math.hypot(a.x, a.y);
    if (rArena > P.arenaRadius) {
      const ov = rArena - P.arenaRadius;
      F += 0.5 * ARENA_STIFFNESS * ov * ov;
    }

    return F;
  }

  /**
   * EXACT analytical partial derivatives of `computeFreeEnergy(i)`.
   */
  public computeAgentGradients(i: number, out: AgentGradients = this.gradBuf): AgentGradients {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const amb = ambientWorldSignal(this.t);
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    const inv2rs2 = 0.5 * invRs2;
    const invZ0 = 1 / Z0;

    const piAmb = P.piWorld * a.exposure;
    let dFdbx = piAmb * (a.bx - amb.yx) + P.piSelf * (a.bx - a.b0x) - P.piAuth * (a.sx - a.bx);
    let dFdby = piAmb * (a.by - amb.yy) + P.piSelf * (a.by - a.b0y) - P.piAuth * (a.sy - a.by);
    let dFdsx = P.piAuth * (a.sx - a.bx);
    let dFdsy = P.piAuth * (a.sy - a.by);
    let dFdx = 0;
    let dFdy = 0;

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
      const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
      const errS = 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);
      const eIn = errB + errS - P.c0;
      const expNegErrB = Math.exp(-errB);
      const psi = 1 - expNegErrB;
      const ellPrior = clamp(-0.2 + P.alpha * Math.log(a.sigma2 / b.sigma2), -5.5, 5.5);

      // Exact redescending belief gradient: trusted pull + vanishing Welsch boundary derivative
      const bWeight = w + (1 - w) * P.eOut * expNegErrB;
      dFdbx += invZ0 * K * bWeight * P.piBms * dbx;
      dFdby += invZ0 * K * bWeight * P.piBms * dby;

      // Speech conformity gradient (strictly proportional to W_ij!)
      dFdsx += invZ0 * K * w * P.piConformity * dsx;
      dFdsy += invZ0 * K * w * P.piConformity * dsy;

      // Spatial gradient: agreeing peers ALWAYS attract (stronger for uncertain->certain!), disagreeing repel!
      const pairEnergy = w * eIn + (1 - w) * P.eOut * psi;
      dFdx += -invZ0 * K * invRs2 * pairEnergy * dx;
      dFdy += -invZ0 * K * invRs2 * pairEnergy * dy;

      // Exact derivative w.r.t. W_ij: d/dw [KL(w || p)] = ln(w/(1-w)) - ellPrior
      out.dFdW[j] = invZ0 * (K * (eIn - P.eOut * psi) + Math.log(w / (1 - w)) - ellPrior);

      const d = Math.sqrt(d2);
      if (d < P.bodyRadius && d > 1e-8) {
        const f = -(BODY_STIFFNESS * (P.bodyRadius - d)) / d;
        dFdx += f * dx;
        dFdy += f * dy;
      }
    }

    const rArena = Math.hypot(a.x, a.y);
    if (rArena > P.arenaRadius) {
      const f = (ARENA_STIFFNESS * (rArena - P.arenaRadius)) / rArena;
      dFdx += f * a.x;
      dFdy += f * a.y;
    }

    out.dFdbx = dFdbx;
    out.dFdby = dFdby;
    out.dFdsx = dFdsx;
    out.dFdsy = dFdsy;
    out.dFdx = dFdx;
    out.dFdy = dFdy;
    return out;
  }

  public step(dt: number): void {
    const substeps = dt > 0.025 ? Math.ceil(dt / 0.02) : 1;
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      this.integrateSubstep(h);
    }
    this.computeMetrics();
  }

  private integrateSubstep(dt: number): void {
    this.t += dt;
    this.stepCount += 1;
    const P = this.params;
    const N = this.agents.length;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const amb = ambientWorldSignal(this.t);

    this.updateGeometricExposure();

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const g = this.computeAgentGradients(i, this.gradBuf);
      this.nF[i] = this.computeFreeEnergy(i);

      // 1. Perception: natural-gradient belief update db/dt = -kalmanGain * grad_b F_i (plus tiny thermal exploration to break unstable (0,0) symmetry)
      const kalmanGain = 0.20 + 1.65 * a.sigma2;
      let dbxStep = -dt * kalmanGain * g.dFdbx + (this.rng() - 0.5) * dt * 0.14;
      let dbyStep = -dt * kalmanGain * g.dFdby + (this.rng() - 0.5) * dt * 0.14;
      const dbStepMag = Math.hypot(dbxStep, dbyStep);
      if (dbStepMag > 0.12) {
        dbxStep = (dbxStep / dbStepMag) * 0.12;
        dbyStep = (dbyStep / dbStepMag) * 0.12;
      }
      let bxNext = a.bx + dbxStep;
      let byNext = a.by + dbyStep;
      const bMag = Math.hypot(bxNext, byNext);
      if (bMag > 1.25) {
        bxNext = (bxNext / bMag) * 1.25;
        byNext = (byNext / bMag) * 1.25;
      }

      // 2. Slow identity prior consolidation
      this.nB0x[i] = a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] = a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

      // 3. Active speech / masking: ds/dt = -k_s * grad_s F_i
      let dsxStep = -dt * 1.6 * g.dFdsx;
      let dsyStep = -dt * 1.6 * g.dFdsy;
      const dsStepMag = Math.hypot(dsxStep, dsyStep);
      if (dsStepMag > 0.14) {
        dsxStep = (dsxStep / dsStepMag) * 0.14;
        dsyStep = (dsyStep / dsStepMag) * 0.14;
      }
      let sxNext = a.sx + dsxStep;
      let syNext = a.sy + dsyStep;
      const sMag = Math.hypot(sxNext, syNext);
      if (sMag > 1.25) {
        sxNext = (sxNext / sMag) * 1.25;
        syNext = (syNext / sMag) * 1.25;
      }

      // 4. Spatial action: dv/dt = -mobility * grad_x F_i - damping * v + small thermal noise
      let ax = -P.mobilityX * g.dFdx - P.dampingV * a.vx;
      let ay = -P.mobilityX * g.dFdy - P.dampingV * a.vy;
      if (P.noiseX > 0) {
        ax += (this.rng() - 0.5) * 2 * P.noiseX * 4;
        ay += (this.rng() - 0.5) * 2 * P.noiseX * 4;
      }
      const aMag = Math.hypot(ax, ay);
      if (aMag > 9.0) {
        ax = (ax / aMag) * 9.0;
        ay = (ay / aMag) * 9.0;
      }
      let vxNext = a.vx + dt * ax;
      let vyNext = a.vy + dt * ay;
      const vMag = Math.hypot(vxNext, vyNext);
      if (vMag > 0.65) {
        vxNext = (vxNext / vMag) * 0.65;
        vyNext = (vyNext / vMag) * 0.65;
      }
      this.nVx[i] = vxNext;
      this.nVy[i] = vyNext;
      this.nX[i] = a.x + dt * vxNext;
      this.nY[i] = a.y + dt * vyNext;
      this.nBx[i] = bxNext;
      this.nBy[i] = byNext;
      this.nSx[i] = sxNext;
      this.nSy[i] = syNext;

      // 5. Pairwise trust posterior update (exact natural gradient on ell_ij)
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
        const wIn = this.W[j * N + i];
        const dbx = a.bx - b.sx;
        const dby = a.by - b.sy;
        const dsx = a.sx - b.sx;
        const dsy = a.sy - b.sy;
        const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
        const errS = 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);
        const eIn = errB + errS - P.c0;
        const psi = 1 - Math.exp(-errB);
        const ellPrior = clamp(-0.2 + P.alpha * Math.log(a.sigma2 / b.sigma2), -5.5, 5.5);
        const targetEll = clamp(ellPrior + K * (P.eOut * psi - eIn), -6, 6);
        this.nEll[rowOff + j] = clamp(
          this.ell[rowOff + j] + dt * P.trustRate * (targetEll - this.ell[rowOff + j]),
          -6,
          6,
        );
        sumKW += K * w;
        sumKInW += K * wIn;
        sumKWSurprise += K * w * (dbx * dbx + dby * dby);
      }

      // 6. Intensive Laplace Posterior Variance sigma_i^2 (ZERO authority hack!):
      //    Pure geometric exposure volatility divided by local confirming-peer precision!
      const ambErr = (a.bx - amb.yx) ** 2 + (a.by - amb.yy) ** 2;
      let patchSurprise = 0;
      if (P.patchActive) {
        const d2P = (a.x - P.patchX) ** 2 + (a.y - P.patchY) ** 2;
        const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
        patchSurprise = P.patchStrength * kP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
      }
      const socialMeanErr = sumKW > 0.05 ? sumKWSurprise / sumKW : 0;
      const effPeers = sumKW / Z0;
      const effEndorse = sumKInW / Z0;
      const volatility =
        0.025 +
        1.15 * P.piWorld * a.exposure * a.exposure * (0.45 + 0.55 * ambErr) +
        0.75 * patchSurprise +
        0.55 * socialMeanErr;
      // Precision = baseline + confirming peers + incoming trust (endorsement when alpha > 0)
      const precision = Math.max(0.45, 0.55 + 0.85 * effPeers + 1.15 * effEndorse);
      const targetSig2 = clamp(volatility / precision, MIN_SIGMA2, MAX_SIGMA2);
      this.nSig2[i] = clamp(a.sigma2 + dt * P.sigmaRate * (targetSig2 - a.sigma2), MIN_SIGMA2, MAX_SIGMA2);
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

    let sumF = 0;
    let sumSig = 0;
    let minSig = Infinity;
    let maxSig = -Infinity;
    let sumMask = 0;
    let maxMask = 0;
    let meanBx = 0;
    let meanBy = 0;

    const KW = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      sumF += a.freeEnergy;
      sumSig += a.sigma2;
      if (a.sigma2 < minSig) minSig = a.sigma2;
      if (a.sigma2 > maxSig) maxSig = a.sigma2;
      sumMask += a.maskGap;
      if (a.maskGap > maxMask) maxMask = a.maskGap;
      meanBx += a.bx;
      meanBy += a.by;

      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        KW[i * N + j] = K * this.W[i * N + j];
      }
    }
    meanBx /= N;
    meanBy /= N;

    let asymSum = 0;
    let activePairs = 0;
    let cohSum = 0;
    let cohW = 0;
    let agreeDistSum = 0;
    let agreeN = 0;
    let disagreeDistSum = 0;
    let disagreeN = 0;

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let inSum = 0;
      let outSum = 0;
      let kSum = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        const K = Math.exp(-(d * d) * inv2rs2);
        if (K > 0.15) {
          kSum += K;
          outSum += KW[i * N + j];
          inSum += KW[j * N + i];
        }
        if (j > i) {
          const bDist = Math.hypot(a.bx - b.bx, a.by - b.by);
          if (bDist < 0.45) {
            agreeDistSum += d;
            agreeN += 1;
          } else if (bDist > 0.9) {
            disagreeDistSum += d;
            disagreeN += 1;
          }
          if (K > 0.2) {
            const wij = this.W[i * N + j];
            const wji = this.W[j * N + i];
            asymSum += Math.abs(wij - wji);
            activePairs += 1;
            const bond = 0.5 * (KW[i * N + j] + KW[j * N + i]);
            if (bond > 0.1) {
              const cos = Math.exp(-0.5 * bDist * bDist);
              cohSum += bond * cos;
              cohW += bond;
            }
          }
        }
      }
      a.outTrust = kSum > 0.05 ? outSum / kSum : 0;
      a.inTrust = kSum > 0.05 ? inSum / kSum : 0;
    }

    let varB = 0;
    let covXX = 0;
    let covXY = 0;
    let covYY = 0;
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
    const damp = 0.85;
    for (let it = 0; it < 15; it++) {
      tmp.fill((1 - damp) / N);
      for (let i = 0; i < N; i++) {
        let rSum = 0;
        for (let j = 0; j < N; j++) if (i !== j) rSum += KW[i * N + j];
        if (rSum > 1e-5) {
          const share = (damp * pr[i]) / rSum;
          for (let j = 0; j < N; j++) if (i !== j) tmp[j] += share * KW[i * N + j];
        } else {
          const share = (damp * pr[i]) / N;
          for (let j = 0; j < N; j++) tmp[j] += share;
        }
      }
      pr.set(tmp);
    }
    let maxAuth = -1;
    let apexId = -1;
    let giniNum = 0;
    let sumAuth = 0;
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

    // Emergent directed tree from KW asymmetry
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let bestP = -1;
      let bestScore = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const kwij = KW[i * N + j];
        const kwji = KW[j * N + i];
        const asym = kwij - kwji;
        if (kwij > 0.22 && asym > 0.03 && this.agents[j].sigma2 < a.sigma2 - 0.002) {
          const sc = kwij + 0.8 * asym;
          if (sc > bestScore) {
            bestScore = sc;
            bestP = j;
          }
        }
      }
      a.parentId = bestP;
    }
    let maxDepth = 0;
    for (let i = 0; i < N; i++) {
      let d = 0;
      let cur = this.agents[i].parentId;
      let guard = 0;
      while (cur >= 0 && guard < 12) {
        d += 1;
        cur = this.agents[cur].parentId;
        guard += 1;
      }
      this.agents[i].tierDepth = d;
      if (d > maxDepth) maxDepth = d;
    }

    // BFS clusters on mutual effective bond 0.5*(KW_ij + KW_ji) > 0.22
    const vis = new Uint8Array(N);
    let multiClusters = 0;
    let isolated = 0;
    let cid = 0;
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
          const bond = 0.5 * (KW[u * N + v] + KW[v * N + u]);
          if (bond > 0.22) {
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

    let meanSh = 0;
    let meanCe = 0;
    for (let i = 0; i < N; i++) {
      meanSh += 1 - this.agents[i].exposure;
      meanCe += 1 / this.agents[i].sigma2;
    }
    meanSh /= N;
    meanCe /= N;
    let num = 0;
    let denS = 0;
    let denC = 0;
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
      meanFreeEnergy: sumF / N,
      meanSigma2: sumSig / N,
      minSigma2: minSig,
      maxSigma2: maxSig,
      meanMaskGap: sumMask / N,
      maxMaskGap: maxMask,
      localCoherence: cohW > 0.05 ? cohSum / cohW : 0,
      globalConsensus,
      dimensionality,
      clusterCount: multiClusters,
      isolatedCount: isolated,
      hierarchyAsymmetry,
      authorityGini,
      maxTreeDepth: maxDepth,
      apexId: hierarchyAsymmetry > 0.10 ? apexId : -1,
      shelterCertaintyCorr,
      meanAgreeDist: agreeN > 0 ? agreeDistSum / agreeN : 0,
      meanDisagreeDist: disagreeN > 0 ? disagreeDistSum / disagreeN : 0,
    };
  }
}
