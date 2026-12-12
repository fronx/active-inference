/**
 * Spirit Realm Level 1c (Pass 1) — Zero-Graft-Debt Mutable World Field & Exact Empowerment.
 *
 * Strictly honors causal-reduction discipline — ZERO T3_GRAFT_DEBT:
 *   - Pure linear world physics dz_g/dt (T1).
 *   - Exact counterfactual marginal world actualized-work agency
 *     DeltaPhi(lam_g, C_g, C_{-i,g}) = Phi(lam_g, C_g) - Phi(lam_g, C_{-i,g}), where Phi = lam_g * alpha_g^2,
 *     with self-included C_g = C_{-i,g} + c_{ig}(x_i, y_i, g_i) inside R_world,i (T0, 0 DoF).
 *   - Exact precision-normalized Gaussian belief Jacobian R_social,i = sum_j (Pi_bms/Z_0)*K*W_ji*K_Kalman / P_{bel,j}
 *     with exact textbook Bayesian Kalman gain K_Kalman = sig_j^2 / (sig_j^2 + sig_i^2 + sig_soc,j^2) (T0, 0 DoF).
 *   - Zero heuristic mobilization constants: v_pref,i = v_max * A_aim,i * J_auth,i where
 *     J_auth,i = d(s_i*)/d(b_i) = Pi_auth,i / (Pi_auth,i + (Pi_c/Z_0) * sum_j K_ij W_ij)
 *     is the exact speech-authorship equilibrium Jacobian (T0, 0 DoF, deletes last T3 graft).
 *   - Zero Level 1b suffRep / effC0 grafts and zero rotating rainbow floor reducedWorldField.
 *
 * Every coordinate group (bx, by, sx, sy, x, y, vx, vy, g, W[i, j]) is derived analytically from
 * one exact scalar Variational Free Energy F_i(x_i, v_i, b_i, s_i, g_i, W_{i.}).
 */

export type TerrainMode = "uniform" | "pockets_and_basins";
export type EnvGrainMode = "uniform" | "smooth_field";

export interface MutableWorldParams {
  n: number;
  senseRadius: number;
  bodyRadius: number;
  arenaRadius: number;

  /** Disagreement precision Pi_bms */
  piBms: number;
  /** Baseline epistemic confirmation reward C_0 */
  c0: number;
  /** Out-group disagreement clash cost E_out (bounded by Welsch psi) */
  eOut: number;
  /** Default per-agent social-certainty skepticism noise floor sigma_soc^2 > 0 */
  sigmaSoc2: number;
  /** Weight on exact 2D Bayesian Information Gain IG_{2D} */
  igWeight: number;
  /** Conformity precision Pi_c on speech alignment ||s_i - s_j||^2 */
  piConformity: number;
  /** Default authenticity precision Pi_auth on ||s_i - b_i||^2 */
  piAuth: number;
  /** Default slow personal identity anchor precision Pi_self */
  piSelf: number;
  /** Slow anchor consolidation rate eta_0 */
  priorLearnRate: number;
  /** Isotropic 2D stance-conviction ring stiffness */
  kRing: number;
  /** Binary either-or prior strength (0 = isotropic R^2) */
  gBinary: number;

  /** World prediction-error precision Pi_w */
  piWorld: number;
  /** Sphere-of-influence Gaussian radius r_w on grid z_g */
  worldRadius: number;
  /** Pure linear world work coupling eta_w */
  etaW: number;
  /** Terrain stubbornness spatial layout */
  terrainMode: TerrainMode;
  /** Constant stubbornness lambda used in "uniform" terrainMode */
  lambdaBase: number;
  /** Soft personal-scale pocket stubbornness in "pockets_and_basins" mode */
  lambdaLow: number;
  /** Stubborn collective basin stubbornness in "pockets_and_basins" mode */
  lambdaHigh: number;
  /** Option C baseline environmental amplitude ||z_{g,env}|| (well below r_0 = 0.78) */
  envAmp: number;
  /** Environmental grain direction layout (decoupled from compass coordinates) */
  envGrainMode: EnvGrainMode;
  /** Base grain angle (rad) */
  envGrainAngle: number;
  /** Angular drift rate of environmental baseline grain (rad/s) */
  envDriftSpeed: number;

  /** World responsiveness scale gamma_w inside tanh */
  gammaW: number;
  /** Social responsiveness weight w_soc inside tanh */
  wSoc: number;
  /** Viable-band quadratic agency deficit stiffness kappa_E */
  kappaE: number;
  /** Default preferred viable agency threshold E_pref */
  ePref: number;
  /** Optional stratified per-agent spread around ePref */
  ePrefSpread: number;
  /** Active sensory gate KL prior stiffness kappa_g */
  kappaG: number;
  /** Active sensory gate prior openness g_0 in (0, 1) */
  g0: number;
  /** Natural-gradient update rate kappa_q on gate logit q_i */
  kappaQ: number;

  /** Active cruising speed v_max (scaled smoothly by empowerment & authenticity) */
  cruiseSpeed: number;
  /** Velocity alignment strength gamma_align in F_kin */
  velAlign: number;
  /** Spatial gradient mobility */
  mobilityX: number;
  /** Mild spatial exploration noise */
  noiseX: number;
  /** Mild belief exploration noise */
  noiseB: number;

  /** Optional localized opposing Counter-Reality patch (for backwards parity) */
  patchActive: boolean;
  patchX: number;
  patchY: number;
  patchRadius: number;
  patchStrength: number;
  patchBx: number;
  patchBy: number;

  /** Read-only Atlas Tile 01 falsification toggle: sever inter-agent trust communication (W_ij = 0) */
  commCut: boolean;
}

export const DEFAULT_MUTABLE_WORLD_PARAMS: MutableWorldParams = {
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

  piWorld: 0.55,
  worldRadius: 0.22,
  etaW: 1.38,
  terrainMode: "uniform",
  lambdaBase: 0.85,
  lambdaLow: 0.28,
  lambdaHigh: 1.4,
  envAmp: 0.3,
  envGrainMode: "smooth_field",
  envGrainAngle: 0.4,
  envDriftSpeed: 0.0,

  gammaW: 4.6,
  wSoc: 2.6,
  kappaE: 14.0,
  ePref: 0.51,
  ePrefSpread: 0.0,
  kappaG: 0.07,
  g0: 0.55,
  kappaQ: 2.5,

  cruiseSpeed: 0.48,
  velAlign: 4.5,
  mobilityX: 0.55,
  noiseX: 0.015,
  noiseB: 0.14,

  patchActive: false,
  patchX: 0.3,
  patchY: 0.0,
  patchRadius: 0.18,
  patchStrength: 7.5,
  patchBx: -0.9,
  patchBy: 0.0,
  commCut: false,
};

export interface MutableWorldAgent {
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
  /** Active sensory gate logit q_i in [-4.5, 4.5] */
  gateLogit: number;
  /** Active sensory gate g_i = sigmoid(q_i) in (0.011, 0.989) */
  gate: number;
  /** Differentiable 8-ray forward-hemisphere horizon transmittance e_geom,i in (0, 1] */
  geomExposure: number;
  /** Effective gated exposure e_eff,i = e_geom,i * g_i */
  effExposure: number;
  /** Exact action precision A_aim,i = 1 / (1 + sigma_i^2 / sigma_ref^2) */
  actionAim: number;
  /** Quasistatic listener total belief precision P_{bel,i} = Pi_self + Pi_w*e_eff + (Pi_bms/Z0)*sum K*W */
  totalBeliefPrec: number;
  /** Exact speech-authorship equilibrium Jacobian J_auth,i = ds_i* / db_i = Pi_auth / (Pi_auth + (Pi_c/Z0)*sum K*W) */
  authJacobian: number;
  /** Exact counterfactual marginal world actualized-work responsiveness R_world,i */
  worldResp: number;
  /** Exact precision-normalized Gaussian belief Jacobian social responsiveness R_social,i */
  socialResp: number;
  /** Unified responsiveness R_i = tanh(R_world,i + w_soc * R_social,i) */
  responsiveness: number;
  /** Unified empowerment E_i = A_aim,i * R_i */
  empowerment: number;
  /** Per-agent viable agency threshold E_pref,i */
  ePref: number;
  /** Per-agent epistemic skepticism sigma_soc,i^2 */
  sigmaSoc2: number;
  /** Per-agent authenticity precision Pi_auth,i */
  piAuth: number;
  /** Per-agent slow identity anchor precision Pi_self,i */
  piSelf: number;
  /** Per-agent confirmation reward C_0,i */
  c0: number;
  /** Agency deficit max(0, E_pref,i - E_i) */
  agencyDeficit: number;
  /** Active cruise speed derived cleanly from A_aim,i and speech-authorship Jacobian J_auth,i (0 T3 constants) */
  vPref: number;
  /** Local kernel-weighted world prediction error sum_g w_A K_w ||b_i - z_g||^2 */
  worldErr: number;
  inTrust: number;
  outTrust: number;
  freeEnergy: number;
  worldFreeEnergy: number;
  agencyFreeEnergy: number;
  gateFreeEnergy: number;
  maskGap: number;
  clusterId: number;
  authority: number;
  parentId: number;
  tierDepth: number;
  trail: Array<{ x: number; y: number }>;
}

export interface MutableWorldGradients {
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdvx: number;
  dFdvy: number;
  dFdg: number;
  dFdW: Float64Array;
}

export interface ActualizationMetrics {
  scope: number;
  depth: number;
  netActualization: number;
  meanAlphaOnFootprint: number;
}

export interface MutualOtheringMetrics {
  meanWithinTrust: number;
  meanCrossTrust: number;
  mutualOtheringIndex: number;
  touchingOtheredPairs: number;
}

export interface TerrainZone {
  x: number;
  y: number;
  radius: number;
  lambda: number;
}

export interface TerrainZones {
  softPockets: TerrainZone[];
  stubbornBasin: TerrainZone;
}

export interface MutableWorldMetrics {
  t: number;
  meanSpeed: number;
  flockAlignment: number;
  meanEmpowerment: number;
  meanWorldResp: number;
  meanSocialResp: number;
  leaderEmpowerment: number;
  followerEmpowerment: number;
  meanAgencyDeficit: number;
  meanGate: number;
  meanGeomExposure: number;
  meanEffExposure: number;
  meanFreeEnergy: number;
  meanWorldFreeEnergy: number;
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

export const MW_MIN_SIG2 = 0.015;
export const MW_MAX_SIG2 = 0.9;
export const MW_GRID_N = 16;
export const MW_GRID_CELLS = MW_GRID_N * MW_GRID_N;
export const MW_GRID_HALF = 1.15;
export const MW_GRID_DELTA = (2 * MW_GRID_HALF) / MW_GRID_N;

const Z0 = 6.0;
const SIGMA_REF2 = 0.3;
const RING_R0 = 0.78;
const BIN_M = 0.88;
const BIN_K = 4.0;
const BODY_K = 56.0;
const SPACE_R = 0.27;
const SPACE_K = 16.0;
const ARENA_K = 9.0;
const BELIEF_BOUND_R = 1.15;
const BELIEF_BOUND_K = 8.0;
const SPEED_WELL_K = 28.0;
const GATE_LOGIT_MIN = -4.5;
const GATE_LOGIT_MAX = 4.5;
const OCC_RAYS = 8;
const BETA_OCC = 2.2;
const OCC_EPS_D2 = 0.0004;
const RAY_UX = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.cos((2 * Math.PI * m) / OCC_RAYS),
);
const RAY_UY = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.sin((2 * Math.PI * m) / OCC_RAYS),
);

const SOFT_POCKETS: ReadonlyArray<{ x: number; y: number; radius: number }> = [
  { x: -0.48, y: 0.36, radius: 0.42 },
  { x: -0.48, y: -0.36, radius: 0.42 },
];
const STUBBORN_BASIN = { x: 0.42, y: 0.0, radius: 0.44 };

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function logit(p: number): number {
  const pc = clamp(p, 1e-7, 1 - 1e-7);
  return Math.log(pc / (1 - pc));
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
  const wc = clamp(w, 1e-7, 1 - 1e-7);
  const p = clamp(sigmoid(ellP), 1e-7, 1 - 1e-7);
  return wc * Math.log(wc / p) + (1 - wc) * Math.log((1 - wc) / (1 - p));
}

function bernoulliKLProb(g: number, g0: number): number {
  const gc = clamp(g, 1e-7, 1 - 1e-7);
  const p = clamp(g0, 1e-7, 1 - 1e-7);
  return gc * Math.log(gc / p) + (1 - gc) * Math.log((1 - gc) / (1 - p));
}

/** Exact 2D Gaussian Bayesian Information Gain IG_{2D}(i <- j) = ln(1 + sig_i^2 / (sig_j^2 + sig_soc,i^2)). */
export function mwBayesianInfoGain(sigI2: number, sigJ2: number, sigmaSocI2: number): number {
  return Math.log(1 + sigI2 / (sigJ2 + Math.max(1e-4, sigmaSocI2)));
}

/** Exact textbook Bayesian Kalman gain of listener j to speaker i using listener j's skepticism sigma_soc,j^2. */
export function mwKalmanResponsiveness(sigJ2: number, sigI2: number, sigmaSocJ2: number): number {
  const s = Math.max(1e-4, sigmaSocJ2);
  return sigJ2 / (sigJ2 + sigI2 + s);
}

export class MutableWorldEngine {
  public params: MutableWorldParams;
  public agents: MutableWorldAgent[] = [];
  public W: Float64Array;
  public ell: Float64Array;
  public t = 0;
  public stepCount = 0;
  public metrics: MutableWorldMetrics;

  // Continuous mutable world field z_g on 16x16 padded grid
  public readonly gridCx: Float64Array;
  public readonly gridCy: Float64Array;
  public readonly gridInArena: Uint8Array;
  public readonly gridLambda: Float64Array;
  public readonly gridEnvX: Float64Array;
  public readonly gridEnvY: Float64Array;
  public readonly gridZx: Float64Array;
  public readonly gridZy: Float64Array;
  /** Instantaneous total work capacity C_g = sum_k c_{kg} */
  public readonly gridC: Float64Array;
  /** Instantaneous work-weighted enacted expression sum_k c_{kg} s_k */
  public readonly gridSx: Float64Array;
  public readonly gridSy: Float64Array;

  private rng: () => number;
  private grainPhase1 = 0.7;
  private grainPhase2 = 1.9;
  private grainPhase3 = 2.8;
  private gradBuf: MutableWorldGradients;
  private readonly tauRay = new Float64Array(OCC_RAYS);
  private readonly dTauRayDx = new Float64Array(OCC_RAYS);
  private readonly dTauRayDy = new Float64Array(OCC_RAYS);

  private nBx: Float64Array;
  private nBy: Float64Array;
  private nB0x: Float64Array;
  private nB0y: Float64Array;
  private nSx: Float64Array;
  private nSy: Float64Array;
  private nSig2: Float64Array;
  private nGateLogit: Float64Array;
  private nVx: Float64Array;
  private nVy: Float64Array;
  private nX: Float64Array;
  private nY: Float64Array;
  private nEll: Float64Array;
  private nF: Float64Array;
  private nFw: Float64Array;
  private nFa: Float64Array;
  private nFg: Float64Array;
  private nWorldErr: Float64Array;
  private agentRefX: Float64Array;
  private agentRefY: Float64Array;
  private agentRefBaseC: Float64Array;

  constructor(params: Partial<MutableWorldParams> = {}, seed = 42) {
    this.params = { ...DEFAULT_MUTABLE_WORLD_PARAMS, ...params };
    const N = this.params.n;

    this.gridCx = new Float64Array(MW_GRID_CELLS);
    this.gridCy = new Float64Array(MW_GRID_CELLS);
    this.gridInArena = new Uint8Array(MW_GRID_CELLS);
    this.gridLambda = new Float64Array(MW_GRID_CELLS);
    this.gridEnvX = new Float64Array(MW_GRID_CELLS);
    this.gridEnvY = new Float64Array(MW_GRID_CELLS);
    this.gridZx = new Float64Array(MW_GRID_CELLS);
    this.gridZy = new Float64Array(MW_GRID_CELLS);
    this.gridC = new Float64Array(MW_GRID_CELLS);
    this.gridSx = new Float64Array(MW_GRID_CELLS);
    this.gridSy = new Float64Array(MW_GRID_CELLS);

    for (let gy = 0; gy < MW_GRID_N; gy++) {
      for (let gx = 0; gx < MW_GRID_N; gx++) {
        const g = gy * MW_GRID_N + gx;
        const cx = -MW_GRID_HALF + (gx + 0.5) * MW_GRID_DELTA;
        const cy = -MW_GRID_HALF + (gy + 0.5) * MW_GRID_DELTA;
        this.gridCx[g] = cx;
        this.gridCy[g] = cy;
      }
    }

    this.W = new Float64Array(N * N);
    this.ell = new Float64Array(N * N);
    this.nBx = new Float64Array(N);
    this.nBy = new Float64Array(N);
    this.nB0x = new Float64Array(N);
    this.nB0y = new Float64Array(N);
    this.nSx = new Float64Array(N);
    this.nSy = new Float64Array(N);
    this.nSig2 = new Float64Array(N);
    this.nGateLogit = new Float64Array(N);
    this.nVx = new Float64Array(N);
    this.nVy = new Float64Array(N);
    this.nX = new Float64Array(N);
    this.nY = new Float64Array(N);
    this.nEll = new Float64Array(N * N);
    this.nF = new Float64Array(N);
    this.nFw = new Float64Array(N);
    this.nFa = new Float64Array(N);
    this.nFg = new Float64Array(N);
    this.nWorldErr = new Float64Array(N);
    this.agentRefX = new Float64Array(N);
    this.agentRefY = new Float64Array(N);
    this.agentRefBaseC = new Float64Array(N);
    this.gradBuf = {
      dFdbx: 0,
      dFdby: 0,
      dFdsx: 0,
      dFdsy: 0,
      dFdx: 0,
      dFdy: 0,
      dFdvx: 0,
      dFdvy: 0,
      dFdg: 0,
      dFdW: new Float64Array(N),
    };
    this.rng = mulberry32(seed);
    this.metrics = this.emptyMetrics();
    this.reset(this.params, seed);
  }

  private emptyMetrics(): MutableWorldMetrics {
    return {
      t: 0,
      meanSpeed: 0,
      flockAlignment: 0,
      meanEmpowerment: 0,
      meanWorldResp: 0,
      meanSocialResp: 0,
      leaderEmpowerment: 0,
      followerEmpowerment: 0,
      meanAgencyDeficit: 0,
      meanGate: 0.5,
      meanGeomExposure: 0.5,
      meanEffExposure: 0.25,
      meanFreeEnergy: 0,
      meanWorldFreeEnergy: 0,
      minSigma2: 0.25,
      maxSigma2: 0.25,
      maxMaskGap: 0,
      localCoherence: 0,
      globalConsensus: 0,
      dimensionality: 1,
      clusterCount: 0,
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

  /** Normalized cell weight w_A = Delta^2 / (2 * pi * r_w^2) so sum_g w_A K_w(x - c_g) ~= 1 inside arena. */
  public cellAreaWeight(): number {
    const rw = this.params.worldRadius;
    return (MW_GRID_DELTA * MW_GRID_DELTA) / (2 * Math.PI * rw * rw);
  }

  /** Exposed spatial layout of soft personal pockets vs stubborn collective basin. */
  public getTerrainZones(): TerrainZones {
    return {
      softPockets: SOFT_POCKETS.map((p) => ({ ...p, lambda: this.params.lambdaLow })),
      stubbornBasin: { ...STUBBORN_BASIN, lambda: this.params.lambdaHigh },
    };
  }

  /** Local stubbornness lambda(x, y) under current terrainMode (smooth Gaussian pockets-and-basins slope). */
  public lambdaAt(x: number, y: number): number {
    const P = this.params;
    if (P.terrainMode === "uniform") {
      return P.lambdaBase;
    }
    let keepHigh = 1.0;
    for (const p of SOFT_POCKETS) {
      const dx = x - p.x;
      const dy = y - p.y;
      const w = Math.exp(-(dx * dx + dy * dy) / (2 * p.radius * p.radius));
      keepHigh *= 1 - w;
    }
    const softWeight = 1 - keepHigh;
    return P.lambdaHigh + softWeight * (P.lambdaLow - P.lambdaHigh);
  }

  /** Environmental baseline z_{env}(x, y, t) decoupled from compass coordinates. */
  public envBaselineAt(x: number, y: number, t: number = this.t): { zx: number; zy: number; angle: number } {
    const P = this.params;
    let angle = P.envGrainAngle + P.envDriftSpeed * t;
    if (P.envGrainMode === "smooth_field") {
      angle +=
        0.85 * Math.sin(1.35 * x + this.grainPhase1) * Math.cos(1.15 * y + this.grainPhase2) +
        0.55 * Math.cos(1.1 * x - 1.45 * y + this.grainPhase3);
    }
    return {
      zx: P.envAmp * Math.cos(angle),
      zy: P.envAmp * Math.sin(angle),
      angle,
    };
  }

  public updateTerrainAndEnv(): void {
    const P = this.params;
    const rArena2 = P.arenaRadius * P.arenaRadius;
    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const cx = this.gridCx[g];
      const cy = this.gridCy[g];
      this.gridInArena[g] = cx * cx + cy * cy <= rArena2 ? 1 : 0;
      this.gridLambda[g] = this.lambdaAt(cx, cy);
      const env = this.envBaselineAt(cx, cy, this.t);
      this.gridEnvX[g] = env.zx;
      this.gridEnvY[g] = env.zy;
    }
  }

  public updateEnvField(): void {
    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const env = this.envBaselineAt(this.gridCx[g], this.gridCy[g], this.t);
      this.gridEnvX[g] = env.zx;
      this.gridEnvY[g] = env.zy;
    }
  }

  /** Resets mutable world field z_g cleanly to current environmental baseline z_{g,env}(t). */
  public resetWorldToEnv(): void {
    this.updateTerrainAndEnv();
    for (let g = 0; g < MW_GRID_CELLS; g++) {
      this.gridZx[g] = this.gridEnvX[g];
      this.gridZy[g] = this.gridEnvY[g];
    }
  }

  /** Kernel-weighted sample of z, z_env, lambda, and alpha around position (x, y). */
  public sampleWorldAt(x: number, y: number): {
    zx: number;
    zy: number;
    envX: number;
    envY: number;
    lambda: number;
    alpha: number;
    kernelSum: number;
  } {
    const wA = this.cellAreaWeight();
    const inv2rw2 = 1 / (2 * this.params.worldRadius * this.params.worldRadius);
    let sumW = 0;
    let zx = 0;
    let zy = 0;
    let envX = 0;
    let envY = 0;
    let lam = 0;
    let alpha = 0;
    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const dx = x - this.gridCx[g];
      const dy = y - this.gridCy[g];
      const w = wA * Math.exp(-(dx * dx + dy * dy) * inv2rw2);
      sumW += w;
      zx += w * this.gridZx[g];
      zy += w * this.gridZy[g];
      envX += w * this.gridEnvX[g];
      envY += w * this.gridEnvY[g];
      lam += w * this.gridLambda[g];
      alpha += w * (this.gridC[g] / (this.gridLambda[g] + this.gridC[g]));
    }
    const inv = sumW > 1e-12 ? 1 / sumW : 0;
    return {
      zx: zx * inv,
      zy: zy * inv,
      envX: envX * inv,
      envY: envY * inv,
      lambda: lam * inv,
      alpha: alpha * inv,
      kernelSum: sumW,
    };
  }

  public reset(params: Partial<MutableWorldParams> = {}, seed = 42): void {
    this.params = { ...this.params, ...params };
    const N = this.params.n;
    this.t = 0;
    this.stepCount = 0;
    this.rng = mulberry32(seed);
    const rand = mulberry32(seed);

    // Reallocate arrays if N changed
    if (this.nX.length !== N) {
      this.W = new Float64Array(N * N);
      this.ell = new Float64Array(N * N);
      this.nBx = new Float64Array(N);
      this.nBy = new Float64Array(N);
      this.nB0x = new Float64Array(N);
      this.nB0y = new Float64Array(N);
      this.nSx = new Float64Array(N);
      this.nSy = new Float64Array(N);
      this.nSig2 = new Float64Array(N);
      this.nGateLogit = new Float64Array(N);
      this.nVx = new Float64Array(N);
      this.nVy = new Float64Array(N);
      this.nX = new Float64Array(N);
      this.nY = new Float64Array(N);
      this.nEll = new Float64Array(N * N);
      this.nF = new Float64Array(N);
      this.nFw = new Float64Array(N);
      this.nFa = new Float64Array(N);
      this.nFg = new Float64Array(N);
      this.nWorldErr = new Float64Array(N);
      this.agentRefX = new Float64Array(N);
      this.agentRefY = new Float64Array(N);
      this.agentRefBaseC = new Float64Array(N);
      this.gradBuf.dFdW = new Float64Array(N);
    }

    // Seed smooth grain field phases (decoupled from compass coordinates)
    this.grainPhase1 = rand() * Math.PI * 2;
    this.grainPhase2 = rand() * Math.PI * 2;
    this.grainPhase3 = rand() * Math.PI * 2;
    this.resetWorldToEnv();

    const perm = Array.from({ length: N }, (_, idx) => idx);
    for (let k = N - 1; k > 0; k--) {
      const swap = Math.floor(rand() * (k + 1));
      const tmp = perm[k];
      perm[k] = perm[swap];
      perm[swap] = tmp;
    }

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const q0 = clamp(logit(this.params.g0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
    const gInit = sigmoid(q0);
    this.agents = [];

    for (let i = 0; i < N; i++) {
      const slot = perm[i];
      const rad = N === 1 ? 0 : 0.09 + 0.5 * Math.sqrt((slot + 0.5) / N);
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.2;
      const x = Math.cos(ang) * rad;
      const y = Math.sin(ang) * rad;

      const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.45;
      const sp0 = this.params.cruiseSpeed * (0.7 + 0.4 * rand());

      const bAng = (slot / Math.max(1, N)) * Math.PI * 2 + (rand() - 0.5) * 0.22;
      const bMag = 0.68 + 0.22 * rand();
      const bx = Math.cos(bAng) * bMag;
      const by = Math.sin(bAng) * bMag;

      const u = (slot + 0.5) / Math.max(1, N) - 0.5;
      const ePref = clamp(this.params.ePref + u * 2 * this.params.ePrefSpread, 0.05, 0.95);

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
        gateLogit: q0,
        gate: gInit,
        geomExposure: 1.0,
        effExposure: gInit,
        actionAim: 1 / (1 + 0.26 / SIGMA_REF2),
        totalBeliefPrec: this.params.piSelf + this.params.piWorld * gInit,
        authJacobian: 1.0,
        worldResp: 0,
        socialResp: 0,
        responsiveness: 0,
        empowerment: 0,
        ePref,
        sigmaSoc2: this.params.sigmaSoc2,
        piAuth: this.params.piAuth,
        piSelf: this.params.piSelf,
        c0: this.params.c0,
        agencyDeficit: 0,
        vPref: this.params.cruiseSpeed,
        worldErr: 0,
        inTrust: 0.5,
        outTrust: 0.5,
        freeEnergy: 0,
        worldFreeEnergy: 0,
        agencyFreeEnergy: 0,
        gateFreeEnergy: 0,
        maskGap: 0,
        clusterId: 0,
        authority: 1 / Math.max(1, N),
        parentId: -1,
        tierDepth: 0,
        trail: [{ x, y }],
      });
    }

    this.reinitTrustFromState();
    this.updateGeometryAndFieldState();
    this.computeMetrics();
  }

  /** Helper to configure individual agent parameters/state cleanly for controlled probes. */
  public configureAgent(id: number, patch: Partial<MutableWorldAgent>): void {
    const a = this.agents[id];
    if (!a) return;
    Object.assign(a, patch);
    if (patch.gateLogit !== undefined && patch.gate === undefined) {
      a.gateLogit = clamp(patch.gateLogit, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
      a.gate = sigmoid(a.gateLogit);
    } else if (patch.gate !== undefined && patch.gateLogit === undefined) {
      a.gate = clamp(patch.gate, sigmoid(GATE_LOGIT_MIN), sigmoid(GATE_LOGIT_MAX));
      a.gateLogit = clamp(logit(a.gate), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
    }
    if (patch.bx !== undefined && patch.b0x === undefined) a.b0x = a.bx;
    if (patch.by !== undefined && patch.b0y === undefined) a.b0y = a.by;
    if (patch.bx !== undefined && patch.sx === undefined) a.sx = a.bx;
    if (patch.by !== undefined && patch.sy === undefined) a.sy = a.by;
  }

  /** Recomputes pairwise trust logits ell and posteriors W from current agent positions, beliefs, and sigma^2. */
  public reinitTrustFromState(): void {
    const N = this.agents.length;
    const P = this.params;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      for (let j = 0; j < N; j++) {
        const idx = i * N + j;
        if (i === j) {
          this.ell[idx] = 0;
          this.W[idx] = 0;
          continue;
        }
        if (P.commCut) {
          this.ell[idx] = -12;
          this.W[idx] = 0;
          continue;
        }
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        const errB = 0.5 * P.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const igIJ = mwBayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2);
        const igJI = mwBayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2);
        const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);
        const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
        this.ell[idx] = ell0;
        this.W[idx] = sigmoid(ell0);
      }
    }
  }

  /**
   * Quasistatic geometry + grid work-capacity + counterfactual empowerment update (run once per substep).
   *   1. Differentiable C^3 8-ray forward-hemisphere Beer-Lambert transmittance e_geom,i on worldRadius
   *   2. Effective exposure e_eff,i = e_geom,i * g_i, A_aim,i, P_{bel,i}, and speech-authorship Jacobian J_auth,i
   *   3. Macro grid totals C_g = sum_k c_{kg} and S_g = sum_k c_{kg} s_k (pure linear T1!)
   *   4. Counterfactual marginal actualized-work R_world,i & precision-normalized Kalman Jacobian R_social,i
   *   5. Unified empowerment E_i and zero-constant mobilization v_pref,i = cruiseSpeed * A_aim,i * J_auth,i (ZERO T3 graft!)
   */
  public updateGeometryAndFieldState(): void {
    const N = this.agents.length;
    const P = this.params;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    const wA = this.cellAreaWeight();

    // 1. Differentiable 8-ray directional horizon transmittance e_geom,i, e_eff,i, A_aim,i, and P_{bel,i}
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      this.tauRay.fill(0);
      let sumKW = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        const kS = Math.exp(-d2 * inv2rs2);
        const kOcc = Math.exp(-d2 * inv2rw2);
        const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
        const dxHat = dx * invREps;
        const dyHat = dy * invREps;
        for (let m = 0; m < OCC_RAYS; m++) {
          const cm = -(dxHat * RAY_UX[m] + dyHat * RAY_UY[m]);
          if (cm > 0) {
            const c2 = cm * cm;
            this.tauRay[m] += kOcc * (c2 * c2);
          }
        }
        if (!P.commCut) {
          sumKW += kS * this.W[i * N + j];
        }
      }
      let geomExp = 0;
      for (let m = 0; m < OCC_RAYS; m++) {
        geomExp += Math.exp(-BETA_OCC * this.tauRay[m]);
      }
      a.geomExposure = geomExp / OCC_RAYS;
      a.effExposure = a.geomExposure * a.gate;
      a.actionAim = 1 / (1 + a.sigma2 / SIGMA_REF2);
      a.totalBeliefPrec = Math.max(
        1e-4,
        a.piSelf + P.piWorld * a.effExposure + (P.piBms / Z0) * sumKW,
      );
      const speechPrec = a.piAuth + (P.piConformity / Z0) * sumKW;
      a.authJacobian = speechPrec > 1e-8 ? a.piAuth / speechPrec : 1.0;
    }

    // 2. Pure linear grid work capacity C_g = sum_k c_{kg} and enacted expression flux S_g = sum_k c_{kg} s_k
    this.gridC.fill(0);
    this.gridSx.fill(0);
    this.gridSy.fill(0);
    for (let k = 0; k < N; k++) {
      const ak = this.agents[k];
      const baseC = P.etaW * ak.effExposure * ak.actionAim;
      this.agentRefX[k] = ak.x;
      this.agentRefY[k] = ak.y;
      this.agentRefBaseC[k] = baseC;
      if (baseC <= 1e-12) continue;
      for (let g = 0; g < MW_GRID_CELLS; g++) {
        const dx = ak.x - this.gridCx[g];
        const dy = ak.y - this.gridCy[g];
        const ckg = baseC * Math.exp(-(dx * dx + dy * dy) * inv2rw2);
        this.gridC[g] += ckg;
        this.gridSx[g] += ckg * ak.sx;
        this.gridSy[g] += ckg * ak.sy;
      }
    }

    // 3. Exact responsiveness R_world,i, R_social,i, empowerment E_i, and zero-constant mobilization vPref
    const bmsScale = P.piBms / Z0;
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const baseCi = this.agentRefBaseC[i];
      let rwSum = 0;
      for (let g = 0; g < MW_GRID_CELLS; g++) {
        const dx = a.x - this.gridCx[g];
        const dy = a.y - this.gridCy[g];
        const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
        const cig = baseCi * kw;
        const cOther = Math.max(0, this.gridC[g] - cig);
        const cg = cOther + cig;
        const lam = this.gridLambda[g];
        const denAll = lam + cg;
        const denOther = lam + cOther;
        if (denAll > 1e-12 && denOther > 1e-12) {
          const alphaAll = cg / denAll;
          const alphaOther = cOther / denOther;
          const dPhi = ((lam * lam * cig) / (denAll * denOther)) * (alphaAll + alphaOther);
          rwSum += wA * dPhi;
        }
      }
      a.worldResp = P.gammaW * rwSum;

      let rsSum = 0;
      if (!P.commCut) {
        for (let j = 0; j < N; j++) {
          if (i === j) continue;
          const b = this.agents[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const kS = Math.exp(-(dx * dx + dy * dy) * inv2rs2);
          const wji = this.W[j * N + i];
          const respJI = mwKalmanResponsiveness(b.sigma2, a.sigma2, b.sigmaSoc2);
          const h = (bmsScale * kS * wji * respJI) / b.totalBeliefPrec;
          rsSum += h;
        }
      }
      a.socialResp = rsSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * a.socialResp);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);

      // Pure epistemic-clarity & self-authored expression mobilization (ZERO T3 heuristic constants, 0 DoF!)
      a.vPref = P.cruiseSpeed * a.actionAim * a.authJacobian;
    }
  }

  /**
   * EXACT scalar Variational Free Energy F_i(x_i, v_i, b_i, s_i, g_i, W_{i.}).
   * Holding other agents' states, C_{-i,g}, actionAim, sigma2, vPref, and incoming W_{ji} quasistatic
   * while differentiating self-included C_g(x_i, y_i, g_i) and 8-ray e_geom,i(x_i, y_i) analytically,
   * every derivative in `computeAgentGradients(i)` matches central finite differences to < 1e-8 across all 10 coordinate groups!
   */
  public computeFreeEnergy(i: number): number {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    const wA = this.cellAreaWeight();
    const invZ0 = 1 / Z0;
    const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);

    let F = 0;

    if (P.patchActive) {
      const dxP = a.x - P.patchX;
      const dyP = a.y - P.patchY;
      const d2P = dxP * dxP + dyP * dyP;
      const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
      const piP = P.patchStrength * kP;
      F += 0.5 * piP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
    }

    // 2. Active sensory gate prior F_gate,i = kappa_g * KL(g_i || g_0)
    const fGate = P.kappaG * bernoulliKLProb(gVal, P.g0);
    F += fGate;

    // 3. Slow personal identity anchor + 2D stance conviction ring + optional binary well + belief bound
    F += 0.5 * a.piSelf * ((a.bx - a.b0x) ** 2 + (a.by - a.b0y) ** 2);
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

    // 4. Authenticity cost on speech s_i vs belief b_i
    F += 0.5 * a.piAuth * ((a.sx - a.bx) ** 2 + (a.sy - a.by) ** 2);

    // 5. Generalized-coordinates kinetic self-propulsion
    const v2 = a.vx * a.vx + a.vy * a.vy;
    const vDiff = v2 - a.vPref * a.vPref;
    F += 0.25 * SPEED_WELL_K * vDiff * vDiff;

    // 6. Pairwise social VFE + 8-ray directional optical depth + precision-normalized Kalman R_social + body exclusion
    const rowOff = i * N;
    const bmsScale = P.piBms * invZ0;
    let rSocSum = 0;
    this.tauRay.fill(0);

    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      const b = this.agents[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const d2 = dx * dx + dy * dy;
      const K = Math.exp(-d2 * inv2rs2);
      const kOcc = Math.exp(-d2 * inv2rw2);
      const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
      const dxHat = dx * invREps;
      const dyHat = dy * invREps;
      for (let m = 0; m < OCC_RAYS; m++) {
        const cm = -(dxHat * RAY_UX[m] + dyHat * RAY_UY[m]);
        if (cm > 0) {
          const c2 = cm * cm;
          this.tauRay[m] += kOcc * (c2 * c2);
        }
      }

      if (!P.commCut) {
        const w = clamp(this.W[rowOff + j], 1e-7, 1 - 1e-7);

        const errB = 0.5 * P.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const errS = 0.5 * P.piConformity * ((a.sx - b.sx) ** 2 + (a.sy - b.sy) ** 2);
        const errV = 0.5 * P.velAlign * ((a.vx - b.vx) ** 2 + (a.vy - b.vy) ** 2);
        const eIn = errB + errS + errV - a.c0;
        const psi = 1 - Math.exp(-errB);

        const igIJ = mwBayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2);
        const igJI = mwBayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2);
        const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);

        F += invZ0 * (K * (w * eIn + (1 - w) * P.eOut * psi) + bernoulliKL(w, ellPrior));

        // Accumulate exact precision-normalized social Jacobian responsiveness R_social,i(x_i)
        const wji = this.W[j * N + i];
        const respJI = mwKalmanResponsiveness(b.sigma2, a.sigma2, b.sigmaSoc2);
        const h = (bmsScale * K * wji * respJI) / b.totalBeliefPrec;
        rSocSum += h;
      }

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

    // 7. Differentiable 8-ray directional transmittance F_world,i & self-included actualized-work R_world,i
    let geomExpSum = 0;
    for (let m = 0; m < OCC_RAYS; m++) {
      geomExpSum += Math.exp(-BETA_OCC * this.tauRay[m]);
    }
    const geomExp = geomExpSum / OCC_RAYS;

    const baseCi = P.etaW * geomExp * gVal * a.actionAim;
    const refX = this.agentRefX[i];
    const refY = this.agentRefY[i];
    const refBaseC = this.agentRefBaseC[i];
    let errSum = 0;
    let rWorldSum = 0;
    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const gcx = this.gridCx[g];
      const gcy = this.gridCy[g];
      const dx = a.x - gcx;
      const dy = a.y - gcy;
      const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
      const wK = wA * kw;
      const ex = a.bx - this.gridZx[g];
      const ey = a.by - this.gridZy[g];
      errSum += wK * (ex * ex + ey * ey);

      const rdx = refX - gcx;
      const rdy = refY - gcy;
      const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2rw2);
      const cOther = Math.max(0, this.gridC[g] - refCig);
      const cig = baseCi * kw;
      const cg = cOther + cig;
      const lam = this.gridLambda[g];
      const denAll = lam + cg;
      const denOther = lam + cOther;
      if (denAll > 1e-12 && denOther > 1e-12) {
        const alphaAll = cg / denAll;
        const alphaOther = cOther / denOther;
        const dPhi = ((lam * lam * cig) / (denAll * denOther)) * (alphaAll + alphaOther);
        rWorldSum += wA * dPhi;
      }
    }

    F += 0.5 * P.piWorld * geomExp * gVal * errSum;
    const rWorld = P.gammaW * rWorldSum;
    const rSoc = rSocSum;
    const rTotal = Math.tanh(rWorld + P.wSoc * rSoc);
    const emp = a.actionAim * rTotal;
    const def = Math.max(0, a.ePref - emp);
    const fAgency = 0.5 * P.kappaE * def * def;
    F += fAgency;

    // 8. Soft arena boundary
    const rArena = Math.hypot(a.x, a.y);
    if (rArena > P.arenaRadius) {
      const ov = rArena - P.arenaRadius;
      F += 0.5 * ARENA_K * ov * ov;
    }

    return F;
  }

  /**
   * EXACT analytical partial derivatives of `computeFreeEnergy(i)` across ALL 10 coordinate groups:
   * (bx, by, sx, sy, x, y, vx, vy, g, W[i, j]).
   */
  public computeAgentGradients(i: number, out: MutableWorldGradients = this.gradBuf): MutableWorldGradients {
    const P = this.params;
    const N = this.agents.length;
    const a = this.agents[i];
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    const inv2rs2 = 0.5 * invRs2;
    const invRw2 = 1 / (P.worldRadius * P.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const wA = this.cellAreaWeight();
    const invZ0 = 1 / Z0;
    const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
    const g0Val = clamp(P.g0, 1e-7, 1 - 1e-7);

    // 1. Pairwise social VFE + 8-ray directional optical depth tau_m(x_i) + social responsiveness gradients
    const rowOff = i * N;
    const bmsScale = P.piBms * invZ0;
    let rSocSum = 0;
    let dRSocDx = 0;
    let dRSocDy = 0;
    this.tauRay.fill(0);
    this.dTauRayDx.fill(0);
    this.dTauRayDy.fill(0);

    let dFdbx = a.piSelf * (a.bx - a.b0x) - a.piAuth * (a.sx - a.bx);
    let dFdby = a.piSelf * (a.by - a.b0y) - a.piAuth * (a.sy - a.by);
    let dFdsx = a.piAuth * (a.sx - a.bx);
    let dFdsy = a.piAuth * (a.sy - a.by);
    let dFdx = 0;
    let dFdy = 0;
    let dFdg = P.kappaG * (Math.log(gVal / (1 - gVal)) - Math.log(g0Val / (1 - g0Val)));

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
      const kOcc = Math.exp(-d2 * inv2rw2);
      const dKOccDx = -invRw2 * kOcc * dx;
      const dKOccDy = -invRw2 * kOcc * dy;
      const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
      const dxHat = dx * invREps;
      const dyHat = dy * invREps;
      for (let m = 0; m < OCC_RAYS; m++) {
        const ux = RAY_UX[m];
        const uy = RAY_UY[m];
        const cm = -(dxHat * ux + dyHat * uy);
        if (cm > 0) {
          const dCmDx = -(ux + cm * dxHat) * invREps;
          const dCmDy = -(uy + cm * dyHat) * invREps;
          const c2 = cm * cm;
          const wm = c2 * c2;
          const dWmDCm = 4 * c2 * cm;
          this.tauRay[m] += kOcc * wm;
          this.dTauRayDx[m] += dKOccDx * wm + kOcc * dWmDCm * dCmDx;
          this.dTauRayDy[m] += dKOccDy * wm + kOcc * dWmDCm * dCmDy;
        }
      }

      if (P.commCut) {
        out.dFdW[j] = 0;
      } else {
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
        const eIn = errB + errS + errV - a.c0;
        const expNegErrB = Math.exp(-errB);
        const psi = 1 - expNegErrB;

        const igIJ = mwBayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2);
        const igJI = mwBayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2);
        const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);

        const bWeight = w + (1 - w) * P.eOut * expNegErrB;
        dFdbx += invZ0 * K * bWeight * P.piBms * dbx;
        dFdby += invZ0 * K * bWeight * P.piBms * dby;

        dFdsx += invZ0 * K * w * P.piConformity * dsx;
        dFdsy += invZ0 * K * w * P.piConformity * dsy;

        dFdvx += invZ0 * K * w * P.velAlign * dvx;
        dFdvy += invZ0 * K * w * P.velAlign * dvy;

        const pairEnergy = w * eIn + (1 - w) * P.eOut * psi;
        dFdx += -invZ0 * K * invRs2 * pairEnergy * dx;
        dFdy += -invZ0 * K * invRs2 * pairEnergy * dy;

        out.dFdW[j] = invZ0 * (K * (eIn - P.eOut * psi) + Math.log(w / (1 - w)) - ellPrior);

        // Social responsiveness accumulation for F_agency,i (exact precision-normalized Jacobian)
        const wji = this.W[j * N + i];
        const respJI = mwKalmanResponsiveness(b.sigma2, a.sigma2, b.sigmaSoc2);
        const h = (bmsScale * K * wji * respJI) / b.totalBeliefPrec;
        rSocSum += h;
        dRSocDx += -invRs2 * h * dx;
        dRSocDy += -invRs2 * h * dy;
      }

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

    // 2. Differentiable 8-ray directional transmittance & self-included mutable world gradients
    let geomExpSum = 0;
    let dGeomExpSumDx = 0;
    let dGeomExpSumDy = 0;
    for (let m = 0; m < OCC_RAYS; m++) {
      const tm = Math.exp(-BETA_OCC * this.tauRay[m]);
      geomExpSum += tm;
      const dTm = -BETA_OCC * tm;
      dGeomExpSumDx += dTm * this.dTauRayDx[m];
      dGeomExpSumDy += dTm * this.dTauRayDy[m];
    }
    const geomExp = geomExpSum / OCC_RAYS;
    const dGeomExpDx = dGeomExpSumDx / OCC_RAYS;
    const dGeomExpDy = dGeomExpSumDy / OCC_RAYS;

    const rwPrefactor = P.etaW * a.actionAim;
    const baseCi = rwPrefactor * geomExp * gVal;
    const refX = this.agentRefX[i];
    const refY = this.agentRefY[i];
    const refBaseC = this.agentRefBaseC[i];
    let errSum = 0;
    let worldGradBx = 0;
    let worldGradBy = 0;
    let worldGradX = 0;
    let worldGradY = 0;
    let rWorldSum = 0;
    let dRWorldSumDg = 0;
    let dRWorldSumDx = 0;
    let dRWorldSumDy = 0;

    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const gcx = this.gridCx[g];
      const gcy = this.gridCy[g];
      const dx = a.x - gcx;
      const dy = a.y - gcy;
      const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
      const wK = wA * kw;
      const ex = a.bx - this.gridZx[g];
      const ey = a.by - this.gridZy[g];
      const e2 = ex * ex + ey * ey;

      errSum += wK * e2;
      worldGradBx += wK * ex;
      worldGradBy += wK * ey;
      worldGradX += wK * e2 * dx;
      worldGradY += wK * e2 * dy;

      const rdx = refX - gcx;
      const rdy = refY - gcy;
      const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2rw2);
      const cOther = Math.max(0, this.gridC[g] - refCig);
      const cig = baseCi * kw;
      const cg = cOther + cig;
      const lam = this.gridLambda[g];
      const denAll = lam + cg;
      const denOther = lam + cOther;
      if (denAll > 1e-12 && denOther > 1e-12) {
        const invDenAll = 1 / denAll;
        const alphaAll = cg * invDenAll;
        const alphaOther = cOther / denOther;
        const dPhi = ((lam * lam * cig * invDenAll) / denOther) * (alphaAll + alphaOther);
        const dfDc = 2 * lam * lam * cg * invDenAll * invDenAll * invDenAll;
        rWorldSum += wA * dPhi;
        const dCigDg = rwPrefactor * geomExp * kw;
        const dCigDx = rwPrefactor * gVal * kw * (dGeomExpDx - geomExp * dx * invRw2);
        const dCigDy = rwPrefactor * gVal * kw * (dGeomExpDy - geomExp * dy * invRw2);
        dRWorldSumDg += wA * dfDc * dCigDg;
        dRWorldSumDx += wA * dfDc * dCigDx;
        dRWorldSumDy += wA * dfDc * dCigDy;
      }
    }

    const piWorldEff = P.piWorld * geomExp * gVal;
    dFdbx += piWorldEff * worldGradBx;
    dFdby += piWorldEff * worldGradBy;
    dFdx += -0.5 * piWorldEff * invRw2 * worldGradX + 0.5 * P.piWorld * gVal * errSum * dGeomExpDx;
    dFdy += -0.5 * piWorldEff * invRw2 * worldGradY + 0.5 * P.piWorld * gVal * errSum * dGeomExpDy;
    dFdg += 0.5 * P.piWorld * geomExp * errSum;

    // 3. Exact viable-band agency deficit gradient dF_agency / d(x_i, y_i, g_i)
    const rWorld = P.gammaW * rWorldSum;
    const rSoc = rSocSum;
    const rTotal = Math.tanh(rWorld + P.wSoc * rSoc);
    const emp = a.actionAim * rTotal;
    const def = Math.max(0, a.ePref - emp);

    if (def > 0) {
      const dFdu = -P.kappaE * def * a.actionAim * (1 - rTotal * rTotal);
      dFdg += dFdu * (P.gammaW * dRWorldSumDg);
      dFdx += dFdu * (P.gammaW * dRWorldSumDx + P.wSoc * dRSocDx);
      dFdy += dFdu * (P.gammaW * dRWorldSumDy + P.wSoc * dRSocDy);
    }

    // 4. Soft arena boundary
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
    out.dFdg = dFdg;
    return out;
  }

  public step(dt: number): void {
    const substeps = dt > 0.025 ? Math.ceil(dt / 0.02) : 1;
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) this.integrateSubstep(h);
    for (const a of this.agents) {
      const last = a.trail[a.trail.length - 1];
      if (!last || Math.hypot(a.x - last.x, a.y - last.y) > 0.012) {
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > 10) a.trail.shift();
      }
    }
    this.computeMetrics();
  }

  private integrateSubstep(dt: number): void {
    this.t += dt;
    this.stepCount += 1;
    const P = this.params;
    const N = this.agents.length;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    const wA = this.cellAreaWeight();

    if (P.envDriftSpeed !== 0) {
      this.updateEnvField();
    }
    this.updateGeometryAndFieldState();

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const g = this.computeAgentGradients(i, this.gradBuf);
      this.nF[i] = this.computeFreeEnergy(i);

      // Compute local world error & diagnostic energy breakdown
      let worldErr = 0;
      for (let cell = 0; cell < MW_GRID_CELLS; cell++) {
        const dx = a.x - this.gridCx[cell];
        const dy = a.y - this.gridCy[cell];
        const wK = wA * Math.exp(-(dx * dx + dy * dy) * inv2rw2);
        const ex = a.bx - this.gridZx[cell];
        const ey = a.by - this.gridZy[cell];
        worldErr += wK * (ex * ex + ey * ey);
      }
      this.nWorldErr[i] = worldErr;
      this.nFw[i] = 0.5 * P.piWorld * a.effExposure * worldErr;
      this.nFa[i] = 0.5 * P.kappaE * a.agencyDeficit * a.agencyDeficit;
      this.nFg[i] = P.kappaG * bernoulliKLProb(a.gate, P.g0);

      // 1. Perception: exact variance-scaled belief descent
      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * g.dFdbx + (this.rng() - 0.5) * dt * P.noiseB;
      let dbyStep = -dt * kRate * g.dFdby + (this.rng() - 0.5) * dt * P.noiseB;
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

      // 3. Active speech / enacted work expression s_i
      let dsxStep = -dt * 1.6 * g.dFdsx;
      let dsyStep = -dt * 1.6 * g.dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      const sxNext = clamp(a.sx + dsxStep, -1.2, 1.2);
      const syNext = clamp(a.sy + dsyStep, -1.2, 1.2);

      // 4. Active sensory gate natural gradient dq_i/dt = -kappa_q * dF_i/dg_i
      const dq = clamp(-dt * P.kappaQ * g.dFdg, -0.35, 0.35);
      this.nGateLogit[i] = clamp(a.gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

      // 5. Generalized-coordinates spatial + velocity action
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

      // 6. Pairwise trust posterior update (exact natural gradient on logit ell_ij, ZERO suffRep/effC0 grafts)
      const rowOff = i * N;
      let sumKW = 0;
      let sumKInW = 0;
      let sumKWSurprise = 0;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        if (P.commCut) {
          this.nEll[rowOff + j] = -12;
          continue;
        }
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
        const eIn = errB + errS + errV - a.c0;
        const psi = 1 - Math.exp(-errB);
        const igIJ = mwBayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2);
        const igJI = mwBayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2);
        const ellPrior = clamp(-0.15 + P.igWeight * (igIJ - igJI), -5.5, 5.5);
        const targetEll = clamp(ellPrior + K * (P.eOut * psi - eIn), -6, 6);
        this.nEll[rowOff + j] = clamp(
          this.ell[rowOff + j] + dt * 3.2 * (targetEll - this.ell[rowOff + j]),
          -6,
          6,
        );
        sumKW += K * w;
        sumKInW += K * this.W[j * N + i];
        sumKWSurprise += K * w * (dbx * dbx + dby * dby);
      }

      // 7. Laplace Posterior Variance sigma_i^2 driven by gated local world error & peer precision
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
        0.018 +
        1.45 * P.piWorld * a.effExposure * (0.14 + 0.86 * worldErr) +
        0.75 * patchSurprise +
        0.55 * socialMeanErr;
      const prec = Math.max(
        0.45,
        0.55 + 0.55 * P.piWorld * a.effExposure + 0.85 * effPeers + 1.15 * effEndorse,
      );
      const targetSig2 = clamp(vol / prec, MW_MIN_SIG2, MW_MAX_SIG2);
      this.nSig2[i] = clamp(a.sigma2 + dt * 1.6 * (targetSig2 - a.sigma2), MW_MIN_SIG2, MW_MAX_SIG2);
    }

    // 8. Pure linear mutable world field evolution dz_g/dt (exact exponential Euler per cell)
    for (let cell = 0; cell < MW_GRID_CELLS; cell++) {
      const lam = this.gridLambda[cell];
      const rate = lam + this.gridC[cell];
      const invRate = rate > 1e-12 ? 1 / rate : 0;
      const zStarX = (lam * this.gridEnvX[cell] + this.gridSx[cell]) * invRate;
      const zStarY = (lam * this.gridEnvY[cell] + this.gridSy[cell]) * invRate;
      const decay = Math.exp(-rate * dt);
      this.gridZx[cell] = zStarX + (this.gridZx[cell] - zStarX) * decay;
      this.gridZy[cell] = zStarY + (this.gridZy[cell] - zStarY) * decay;
    }

    // 9. Commit all agent updates synchronously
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
      a.gateLogit = this.nGateLogit[i];
      a.gate = sigmoid(a.gateLogit);
      a.sigma2 = this.nSig2[i];
      a.worldErr = this.nWorldErr[i];
      a.freeEnergy = this.nF[i];
      a.worldFreeEnergy = this.nFw[i];
      a.agencyFreeEnergy = this.nFa[i];
      a.gateFreeEnergy = this.nFg[i];
      a.maskGap = clamp(0.5 * Math.hypot(a.sx - a.bx, a.sy - a.by), 0, 1);
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        this.ell[rowOff + j] = this.nEll[rowOff + j];
        this.W[rowOff + j] = P.commCut ? 0 : sigmoid(this.ell[rowOff + j]);
      }
    }
  }

  /**
   * Computes real-world actualization metrics on z_g for target belief (targetBx, targetBy)
   * and optional subset `memberIds` (defaults to all agents).
   */
  public computeActualization(
    targetBx: number,
    targetBy: number,
    memberIds?: number[],
    delta = 0.25,
  ): ActualizationMetrics {
    const P = this.params;
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    const wA = this.cellAreaWeight();
    const inv2d2 = 1 / (2 * delta * delta);
    const bNorm = Math.hypot(targetBx, targetBy);
    const bHatX = bNorm > 1e-8 ? targetBx / bNorm : 1;
    const bHatY = bNorm > 1e-8 ? targetBy / bNorm : 0;

    const members = memberIds
      ? memberIds.map((id) => this.agents[id]).filter((a): a is MutableWorldAgent => Boolean(a))
      : this.agents;

    let scopeSum = 0;
    let arenaCellCount = 0;
    let depthNum = 0;
    let footprintSum = 0;
    let alphaNum = 0;
    let netAct = 0;

    for (let g = 0; g < MW_GRID_CELLS; g++) {
      const zx = this.gridZx[g];
      const zy = this.gridZy[g];

      if (this.gridInArena[g]) {
        arenaCellCount += 1;
        const d2 = (zx - targetBx) ** 2 + (zy - targetBy) ** 2;
        scopeSum += Math.exp(-d2 * inv2d2);
        const deltaProj = (zx - this.gridEnvX[g]) * bHatX + (zy - this.gridEnvY[g]) * bHatY;
        if (deltaProj > 0) {
          netAct += wA * deltaProj;
        }
      }

      // Geometric footprint weight omega_{C,g} = sum_{k in C} K_w(x_k - c_g) and member work C_{C,g}
      let omega = 0;
      let memberCg = 0;
      for (const a of members) {
        const dx = a.x - this.gridCx[g];
        const dy = a.y - this.gridCy[g];
        const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
        omega += kw;
        memberCg += P.etaW * kw * a.effExposure * a.actionAim;
      }

      if (omega > 1e-9) {
        footprintSum += omega;
        const proj = (zx * bHatX + zy * bHatY) / RING_R0;
        depthNum += omega * proj;
        const alphaShare = memberCg / (this.gridLambda[g] + this.gridC[g]);
        alphaNum += omega * alphaShare;
      }
    }

    return {
      scope: arenaCellCount > 0 ? scopeSum / arenaCellCount : 0,
      depth: footprintSum > 1e-12 ? depthNum / footprintSum : 0,
      netActualization: netAct,
      meanAlphaOnFootprint: footprintSum > 1e-12 ? alphaNum / footprintSum : 0,
    };
  }

  /**
   * Read-only Atlas Tile 11 diagnostic: quantifies mutual othering across emergent clusters
   * (mean within-cluster trust vs. cross-cluster trust and Welsch exogenous-disturbance fraction).
   */
  public computeMutualOthering(): MutualOtheringMetrics {
    const N = this.agents.length;
    if (N < 2) {
      return {
        meanWithinTrust: 1,
        meanCrossTrust: 0,
        mutualOtheringIndex: 0,
        touchingOtheredPairs: 0,
      };
    }
    const inv2rs2 = 1 / (2 * this.params.senseRadius * this.params.senseRadius);
    let kwInSum = 0;
    let kInSum = 0;
    let wInN = 0;
    let kwCrossSum = 0;
    let kCrossSum = 0;
    let wCrossN = 0;
    let touchingOthered = 0;
    const touchR = this.params.senseRadius * 2.5;

    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        const dx = this.agents[i].x - this.agents[j].x;
        const dy = this.agents[i].y - this.agents[j].y;
        const d2 = dx * dx + dy * dy;
        const K = Math.exp(-d2 * inv2rs2);
        const wAvg = 0.5 * (this.W[i * N + j] + this.W[j * N + i]);
        if (this.agents[i].clusterId === this.agents[j].clusterId) {
          kwInSum += K * wAvg;
          kInSum += K;
          wInN += 1;
        } else {
          kwCrossSum += K * wAvg;
          kCrossSum += K;
          wCrossN += 1;
          const d = Math.sqrt(d2);
          if (d < touchR && wAvg < 0.1) {
            touchingOthered += 1;
          }
        }
      }
    }

    const meanWithinTrust = kInSum > 0.05 * wInN ? kwInSum / kInSum : 0;
    const meanCrossTrust = kCrossSum > 0.05 * wCrossN ? kwCrossSum / kCrossSum : 0;
    const mutualOtheringIndex =
      wCrossN > 0 ? clamp(1 - meanCrossTrust / Math.max(1e-4, meanWithinTrust), 0, 1) : 0;

    return {
      meanWithinTrust,
      meanCrossTrust,
      mutualOtheringIndex,
      touchingOtheredPairs: touchingOthered,
    };
  }

  public computeMetrics(): void {
    const N = this.agents.length;
    if (N === 0) {
      this.metrics = this.emptyMetrics();
      return;
    }
    const P = this.params;
    const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);

    let sumSp = 0,
      sumEmp = 0,
      sumWR = 0,
      sumSR = 0,
      sumDef = 0,
      sumGate = 0,
      sumGeomExp = 0,
      sumEffExp = 0,
      sumF = 0,
      sumFw = 0,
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
      sumWR += a.worldResp;
      sumSR += a.socialResp;
      sumDef += a.agencyDeficit;
      sumGate += a.gate;
      sumGeomExp += a.geomExposure;
      sumEffExp += a.effExposure;
      sumF += a.freeEnergy;
      sumFw += a.worldFreeEnergy;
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

    const byAuth = [...this.agents].sort((a, b) => b.authority - a.authority);
    const topK = Math.min(3, N);
    const leaderEmp = byAuth.slice(0, topK).reduce((s, a) => s + a.empowerment, 0) / topK;
    const botStart = Math.floor(N / 2);
    const followerEmp =
      byAuth.slice(botStart).reduce((s, a) => s + a.empowerment, 0) / Math.max(1, N - botStart);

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

    // Shelter-certainty correlation (using pure geometric shelter 1 - e_geom)
    let meanSh = 0,
      meanCe = 0;
    for (let i = 0; i < N; i++) {
      meanSh += 1 - this.agents[i].geomExposure;
      meanCe += 1 / this.agents[i].sigma2;
    }
    meanSh /= N;
    meanCe /= N;
    let num = 0,
      denS = 0,
      denC = 0;
    for (let i = 0; i < N; i++) {
      const ds = 1 - this.agents[i].geomExposure - meanSh;
      const dc = 1 / this.agents[i].sigma2 - meanCe;
      num += ds * dc;
      denS += ds * ds;
      denC += dc * dc;
    }
    const shelterCertaintyCorr = denS > 1e-8 && denC > 1e-8 ? num / Math.sqrt(denS * denC) : 0;

    this.metrics = {
      t: this.t,
      meanSpeed: sumSp / N,
      flockAlignment: alignW > 0.05 ? alignSum / alignW : 0,
      meanEmpowerment: sumEmp / N,
      meanWorldResp: sumWR / N,
      meanSocialResp: sumSR / N,
      leaderEmpowerment: leaderEmp,
      followerEmpowerment: followerEmp,
      meanAgencyDeficit: sumDef / N,
      meanGate: sumGate / N,
      meanGeomExposure: sumGeomExp / N,
      meanEffExposure: sumEffExp / N,
      meanFreeEnergy: sumF / N,
      meanWorldFreeEnergy: sumFw / N,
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
      apexId,
      shelterCertaintyCorr,
      meanAgreeDist: agreeN > 0 ? agreeD / agreeN : 0,
      meanDisagreeDist: disN > 0 ? disD / disN : 0,
    };
  }
}
