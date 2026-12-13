/**
 * Spirit Realm Level 1c — Zero-Graft-Debt Mutable World Field & Exact Empowerment
 * built cleanly as a Layer-2 model spec on top of `packages/aif-ts/`.
 *
 * Strictly zero imports from `../engine/*`.
 * Every variational force is composed inside a `CompositeFreeEnergy` from explicit
 * `EnergyTerm`s with ZERO `T3_GRAFT_DEBT` (`graftDebtScore === 0`):
 *
 *   - `T0_PURE_AIF`:
 *       1. `social_belief_bms`       — pairwise BMS belief/velocity VFE + Welsch clash + IG_2D Bernoulli KL
 *       2. `social_conformity`       — trusted-peer public speech conformity precision
 *       3. `sensory_gate_kl`         — active sensory gate Bernoulli KL prior `kappa_g * KL(g || g_0)`
 *       4. `authenticity_cost`       — speech-belief authenticity precision `0.5 * Pi_auth * ||s - b||^2`
 *       + auxiliary `laplace_posterior_variance` — 3-constant empirical-Bayes variance over exact curvature `P_bel,i`
 *   - `T1_WORLD_PHYSICS`:
 *       5. `world_likelihood`        — gated 8-ray C^3 `cos^4` directional horizon transmittance world error (+ direct-contact exogenous patch)
 *       6. `body_space_arena`        — solid-body exclusion, personal spacing, soft arena & belief bounds
 *       + auxiliary `SpatialGridField` pure linear substrate `dz_g/dt`
 *   - `T2_REGIME_PRIOR`:
 *       7. `agency_empowerment`      — counterfactual marginal actualized-work `DeltaPhi` + precision-normalized Kalman social responsiveness
 *       8. `kinetic_self_propulsion` — zero-constant epistemic & speech-authorship kinetic speed prior `vPref = cruiseSpeed * A_aim * J_auth`
 *       9. `identity_anchor`         — slow personal identity anchor `0.5 * Pi_self * ||b - b_0||^2`
 *      10. `conviction_ring`         — isotropic 2D stance-conviction ring `0.25 * k_ring * (||b||^2 - r_0^2)^2`
 *      11. `binary_worldview`        — optional C^inf double-well binary worldview prior
 *
 * Dual-regime execution:
 *   - `N <= 120`: exact Pass-1 dense physics via `CouplingChannel` + `SpatialGridField`.
 *   - `N >  120`: Tier-1 O(N * k) spatial-hash physics via `SpatialIndex2D` + `wendlandC2Kernel`
 *                 + `SparseCouplingChannel` (Option-A fixed active slot-set Bernoulli KL) so
 *                 the 1,000-agent WebGL2 crowd runs smoothly at 60 FPS with zero N^2 allocation.
 */

import rawLevel1cPresetsData from "../data/level1cPresets.json";
import rawLevel1cSchemaData from "../data/level1cSchema.json";
import { expandNamedLayout } from "./level1cLayoutLoader.js";
import {
  createInitialResourceSites,
  DEFAULT_INITIAL_VITALITY,
  SOLO_INITIAL_VITALITY,
  stepResourceSites,
  type ResourceSite,
  type SiteGatherSample,
} from "./level1cNeeds.js";
import {
  CouplingChannel,
  bernoulliKLProb,
  dBernoulliKLProbDw,
} from "../../../packages/aif-ts/src/dsl/blanket.js";
import {
  CompositeFreeEnergy,
  defineEnergyTerm,
  type EnergyBreakdown,
  type EnergyTerm,
  type ProvenanceTermDescriptor,
  type TermBreakdownReport,
} from "../../../packages/aif-ts/src/dsl/energy.js";
import {
  SpatialGridField,
} from "../../../packages/aif-ts/src/dsl/field.js";
import {
  bayesianInfoGain,
  bernoulliKL,
  bernoulliKLGrad,
  clamp,
  logCosh,
  logit,
  sigmoid,
  welschPotential,
  welschWeight,
} from "../../../packages/aif-ts/src/math/kalman.js";
import type {
  ModelSpecMetadata,
  ParameterSchema,
  PresetSpec,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import {
  wendlandC2Kernel,
  type CompactKernel2D,
  type KernelEvalOut,
} from "../../../packages/aif-ts/src/spatial/kernels.js";
import {
  SparseCouplingChannel,
  exactBernoulliKLLogit,
  exactBernoulliKLLogitGradW,
} from "../../../packages/aif-ts/src/spatial/sparseChannel.js";
import { SpatialIndex2D } from "../../../packages/aif-ts/src/spatial/spatialHash.js";
import {
  milestoneFromComposite,
  scoreMilestone,
  type MilestoneRecord,
  type MilestoneScore,
} from "../../../packages/aif-ts/src/workbench/ledger.js";
import {
  verifyGradients,
  type CoordinateAccessor,
  type GradientVerificationReport,
} from "../../../packages/aif-ts/src/workbench/verifyGradients.js";

// ---------------------------------------------------------------------------
// Constants (Matched 1:1 with Verified Level 1c Pass 1)
// ---------------------------------------------------------------------------

export const LEVEL1C_SPARSE_THRESHOLD = 120;
export const LEVEL1C_GRID_N = 16;
export const LEVEL1C_DEFAULT_GRID_HALF = 1.15;
export const LEVEL1C_MIN_SIG2 = 0.015;
export const LEVEL1C_MAX_SIG2 = 0.9;

const Z0 = 6.0;
const SIGMA_REF2 = 0.3;
const RING_R0 = 0.78;
const BIN_M = 0.88;
const BIN_K = 4.0;
const BODY_K = 56.0;
const BASE_BODY_R = 0.145;
const BASE_SPACE_R = 0.27;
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
const PRIOR_LOGIT_BIAS = -0.15;
const SPARSE_SLOT_CAPACITY = 32;

const RAY_UX = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.cos((2 * Math.PI * m) / OCC_RAYS),
);
const RAY_UY = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.sin((2 * Math.PI * m) / OCC_RAYS),
);

const BASE_ARENA_R: number = rawLevel1cPresetsData.terrain.baseArenaR;
const BASE_SOFT_POCKETS: ReadonlyArray<{ readonly x: number; readonly y: number; readonly radius: number }> =
  rawLevel1cPresetsData.terrain.softPockets;

// ---------------------------------------------------------------------------
// Parameters, Presets & Declarative ParameterSchema
// ---------------------------------------------------------------------------

export type Level1cTerrainMode = "uniform" | "pockets_and_basins";
export type Level1cEnvGrainMode = "uniform" | "smooth_field";
export type Level1cPresetId =
  | "craft_pockets"
  | "living_flock"
  | "kalman_hierarchy"
  | "bunker_vs_craft"
  | "evangelical_outreach"
  | "territorial_competition"
  | "cult_vs_mainstream"
  | "crowd_1000_webgl2"
  | "crowd_3000_webgl2";

export interface Level1cParams {
  readonly nAgents: number;
  readonly senseRadius: number;
  readonly bodyRadius: number;
  readonly arenaRadius: number;

  readonly piBms: number;
  readonly c0: number;
  readonly eOut: number;
  readonly sigmaSoc2: number;
  readonly igWeight: number;
  readonly piConformity: number;
  readonly piAuth: number;
  readonly piSelf: number;
  readonly priorLearnRate: number;
  readonly kRing: number;
  readonly gBinary: number;

  readonly piWorld: number;
  readonly worldRadius: number;
  readonly etaW: number;
  readonly terrainMode: Level1cTerrainMode;
  readonly lambdaBase: number;
  readonly lambdaLow: number;
  readonly lambdaHigh: number;
  readonly envAmp: number;
  readonly envGrainMode: Level1cEnvGrainMode;
  readonly envGrainAngle: number;
  readonly envDriftSpeed: number;

  readonly gammaW: number;
  readonly wSoc: number;
  readonly kappaE: number;
  readonly ePref: number;
  readonly ePrefSpread: number;
  readonly kappaG: number;
  readonly g0: number;
  readonly kappaQ: number;

  readonly cruiseSpeed: number;
  readonly velAlign: number;
  readonly mobilityX: number;
  readonly noiseX: number;
  readonly noiseB: number;

  readonly patchActive: boolean;
  readonly patchX: number;
  readonly patchY: number;
  readonly patchRadius: number;
  readonly patchStrength: number;
  readonly patchBx: number;
  readonly patchBy: number;

  /** Optional Needs layer toggle (off by default): metabolic Vitality + World Resource Sites */
  readonly needsEnabled?: boolean;
  /** Atlas Tile 01 falsification toggle: sever all inter-agent social coupling while preserving world sensing */
  readonly commCut: boolean;
  /** Optional named initial layout defined in `src/data/level1cLayouts.json` */
  readonly presetLayout?: Level1cPresetId | "cult_24" | "default";
}

/** Default Level 1c parameters — loaded from `src/data/level1cPresets.json`. */
export const DEFAULT_LEVEL1C_PARAMS: Level1cParams =
  rawLevel1cPresetsData.defaults as unknown as Level1cParams;

export const LEVEL1C_PARAMETER_SCHEMA: ParameterSchema<Level1cParams> =
  rawLevel1cSchemaData as unknown as ParameterSchema<Level1cParams>;

export const LEVEL1C_PRESETS: readonly PresetSpec<Level1cParams>[] =
  rawLevel1cPresetsData.presets.map((entry) => ({
    id: entry.id,
    label: entry.label,
    summary: entry.summary,
    params: {
      ...DEFAULT_LEVEL1C_PARAMS,
      ...(entry.params as unknown as Partial<Level1cParams>),
    },
  }));

export const LEVEL1C_MODEL_SPEC: ModelSpecMetadata<Level1cParams> = {
  id: "spirit_realm_level1c_aif_ts",
  label: "Level 1c · Zero-Debt Mutable World",
  levelBadge: "1c · aif-ts",
  mode: "realtime-vfe",
  defaults: DEFAULT_LEVEL1C_PARAMS,
  parameters: LEVEL1C_PARAMETER_SCHEMA,
  presets: LEVEL1C_PRESETS,
};

// ---------------------------------------------------------------------------
// State, Agent, Gradient & Scratch Structures
// ---------------------------------------------------------------------------

export interface Level1cAgentOverrides {
  piBms?: number;
  c0?: number;
  eOut?: number;
  igWeight?: number;
  sigmaSoc2?: number;
  piConformity?: number;
  piAuth?: number;
  g0?: number;
  ePref?: number;
  piSelf?: number;
}

export function hasCustomLevel1cOverrides(
  a: Pick<Level1cAgentState, "overrides">,
): boolean {
  const ov = a.overrides;
  return (
    ov.piBms !== undefined ||
    ov.c0 !== undefined ||
    ov.eOut !== undefined ||
    ov.igWeight !== undefined ||
    ov.sigmaSoc2 !== undefined ||
    ov.piConformity !== undefined ||
    ov.piAuth !== undefined ||
    ov.g0 !== undefined ||
    ov.ePref !== undefined ||
    ov.piSelf !== undefined
  );
}

export interface Level1cSpawnAgentSpec {
  readonly x: number;
  readonly y: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly bx: number;
  readonly by: number;
  readonly sx?: number;
  readonly sy?: number;
  readonly b0x?: number;
  readonly b0y?: number;
  readonly sigma2?: number;
  readonly gateLogit?: number;
  readonly groupTag?: string | null;
  readonly overrides?: Partial<Level1cAgentOverrides>;
}

export interface Level1cAgentState {
  readonly id: number;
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
  pinnedSigma2: number | null;
  gateLogit: number;
  gate: number;
  geomExposure: number;
  effExposure: number;
  actionAim: number;
  totalBeliefPrec: number;
  authJacobian: number;
  worldResp: number;
  socialResp: number;
  responsiveness: number;
  empowerment: number;
  agencyDeficit: number;
  vPref: number;
  worldErr: number;
  freeEnergy: number;
  maskGap: number;
  // Per-agent heterogeneous parameters (supports side-by-side Bunker vs Craft, Cult vs Mainstream, Outreach)
  piBms: number;
  eOut: number;
  piConformity: number;
  igWeight: number;
  g0: number;
  ePref: number;
  sigmaSoc2: number;
  piAuth: number;
  piSelf: number;
  c0: number;
  vitality: number;
  groupTag: string | null;
  overrides: Partial<Level1cAgentOverrides>;
}

export interface Level1cAgentGrad {
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdvx: number;
  dFdvy: number;
  dFdg: number;
  /** Length `N` in dense mode (`dF/dW[i,j]`), or `slotCapacity` in sparse mode (`dF/dW_slot[s]`). */
  dFdW: Float64Array;
}

export function createLevel1cGrad(wLen: number): Level1cAgentGrad {
  return {
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdg: 0,
    dFdW: new Float64Array(wLen),
  };
}

export function zeroLevel1cGrad(g: Level1cAgentGrad): void {
  g.dFdbx = 0;
  g.dFdby = 0;
  g.dFdsx = 0;
  g.dFdsy = 0;
  g.dFdx = 0;
  g.dFdy = 0;
  g.dFdvx = 0;
  g.dFdvy = 0;
  g.dFdg = 0;
  g.dFdW.fill(0);
}

export interface Level1cEvalCtx {
  readonly agentIndex: number;
}

export interface Level1cState {
  params: Level1cParams;
  readonly agents: Level1cAgentState[];
  field: SpatialGridField;
  /** True when `N > LEVEL1C_SPARSE_THRESHOLD` (Tier-1 SpatialIndex2D + Wendland C2 + SparseCouplingChannel). */
  readonly sparseMode: boolean;
  /** Dense `N x N` Markov-blanket trust channel (`N <= 120`, null in sparse mode). */
  channel: CouplingChannel | null;
  /** Dense `N x N` trust logits synchronized with `channel.weights` (`N <= 120`, null in sparse mode). */
  ell: Float64Array | null;
  /** Open-addressed O(N * C) Option-A sparse trust channel (`N > 120`, null in dense mode). */
  readonly sparseChannel: SparseCouplingChannel | null;
  /** Counting-sort spatial hash index (`N > 120`, null in dense mode). */
  spatialIndex: SpatialIndex2D | null;
  /** Compact C2 Wendland social kernel for sparse mode (`N > 120`). */
  socialKernel: CompactKernel2D | null;
  /** Compact C2 Wendland horizon-occlusion kernel for sparse mode (`N > 120`). */
  occKernel: CompactKernel2D | null;
  /** Reusable flat position/sigma2 views for spatial index queries. */
  posX: Float64Array;
  posY: Float64Array;
  sig2Arr: Float64Array;
  /** Snapshotted per-agent world work references for exact self-included counterfactual `DeltaPhi`. */
  agentRefX: Float64Array;
  agentRefY: Float64Array;
  agentRefBaseC: Float64Array;
  /** Reusable 8-ray optical depth scratch buffers. */
  readonly tauRay: Float64Array;
  readonly dTauRayDx: Float64Array;
  readonly dTauRayDy: Float64Array;
  /** Reusable scratch for compact kernel evaluation. */
  readonly kernelOut: KernelEvalOut;
  /** Seeded smooth grain phases (decoupled from compass coordinates). */
  grainPhase1: number;
  grainPhase2: number;
  grainPhase3: number;
  resourceSites: ResourceSite[];
  time: number;
  stepCount: number;
}

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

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

/** Exact textbook Bayesian Kalman gain of listener `j` to speaker `i` (0 DoF, Pass 1 exact). */
export function level1cKalmanGain(sigJ2: number, sigI2: number, sigmaSocJ2: number): number {
  const s = Math.max(1e-4, sigmaSocJ2);
  return sigJ2 / (sigJ2 + sigI2 + s);
}

/** Personal spacing radius: exact Pass-1 `0.27` for default `bodyRadius=0.145`, scales cleanly for crowds. */
export function effectiveSpaceRadius(bodyRadius: number): number {
  if (Math.abs(bodyRadius - BASE_BODY_R) < 1e-6) return BASE_SPACE_R;
  return Math.min(BASE_SPACE_R, bodyRadius * (BASE_SPACE_R / BASE_BODY_R));
}

/**
 * Thermodynamic / extensive arena radius scaling: keeps neighbor density roughly invariant as N grows,
 * preserving exact Pass-1 `0.92` for small teams (N <= 24).
 */
export function recommendedArenaRadius(nAgents: number, bodyRadius = BASE_BODY_R): number {
  if (nAgents <= 24) return BASE_ARENA_R;
  const bodyScale = clamp(bodyRadius / BASE_BODY_R, 0.72, 1.5);
  const raw = BASE_ARENA_R * Math.sqrt(nAgents / 24) * 1.18 * bodyScale;
  return Math.min(18.0, Math.max(BASE_ARENA_R, Math.round(raw * 20) / 20));
}

/** Resolution-matched SpatialGridField dimension for spacious arenas while keeping N<=24 at exact 16x16 parity. */
export function recommendedGridN(arenaRadius: number): number {
  if (arenaRadius <= 1.25) return LEVEL1C_GRID_N;
  if (arenaRadius <= 3.5) return 32;
  if (arenaRadius <= 8.0) return 48;
  return 64;
}

/** Normalized cell area weight `w_A = Delta^2 / (2 * pi * r_w^2)` matching Pass 1 exact normalization. */
export function level1cCellAreaWeight(field: SpatialGridField): number {
  const rw = field.worldRadius;
  return field.cellArea / (2 * Math.PI * rw * rw);
}

export function level1cLambdaAt(params: Level1cParams, x: number, y: number): number {
  if (params.terrainMode === "uniform") {
    return params.lambdaBase;
  }
  const scale = params.arenaRadius / BASE_ARENA_R;
  let keepHigh = 1.0;
  for (const p of BASE_SOFT_POCKETS) {
    const px = p.x * scale;
    const py = p.y * scale;
    const pr = p.radius * scale;
    const dx = x - px;
    const dy = y - py;
    const w = Math.exp(-(dx * dx + dy * dy) / (2 * pr * pr));
    keepHigh *= 1 - w;
  }
  const softWeight = 1 - keepHigh;
  return params.lambdaHigh + softWeight * (params.lambdaLow - params.lambdaHigh);
}

export function level1cEnvBaselineAt(
  params: Level1cParams,
  x: number,
  y: number,
  t: number,
  phase1: number,
  phase2: number,
  phase3: number,
): readonly [number, number] {
  const invScale = BASE_ARENA_R / Math.max(0.25, params.arenaRadius);
  let angle = params.envGrainAngle + params.envDriftSpeed * t;
  if (params.envGrainMode === "smooth_field") {
    const sx = x * invScale;
    const sy = y * invScale;
    angle +=
      0.85 * Math.sin(1.35 * sx + phase1) * Math.cos(1.15 * sy + phase2) +
      0.55 * Math.cos(1.1 * sx - 1.45 * sy + phase3);
  }
  return [params.envAmp * Math.cos(angle), params.envAmp * Math.sin(angle)] as const;
}

/**
 * Differentiable C^3 8-ray forward-hemisphere Beer-Lambert horizon transmittance `e_geom(x_i)`
 * and optional exact spatial derivatives `(dGeomExpDx, dGeomExpDy)`.
 * Supports both exact Pass-1 dense mode and Tier-1 `SpatialIndex2D` + Wendland C2 sparse mode.
 */
function evalHorizonTransmittance(
  state: Level1cState,
  i: number,
  computeGrad: boolean,
): { readonly geomExp: number; readonly dGeomExpDx: number; readonly dGeomExpDy: number } {
  const a = state.agents[i]!;
  const tauRay = state.tauRay;
  const dTauDx = state.dTauRayDx;
  const dTauDy = state.dTauRayDy;
  tauRay.fill(0);
  if (computeGrad) {
    dTauDx.fill(0);
    dTauDy.fill(0);
  }

  if (!state.sparseMode) {
    const invRw2 = 1 / (state.params.worldRadius * state.params.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const n = state.agents.length;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = state.agents[j]!;
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const d2 = dx * dx + dy * dy;
      const kOcc = Math.exp(-d2 * inv2rw2);
      const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
      const dxHat = dx * invREps;
      const dyHat = dy * invREps;
      if (computeGrad) {
        const dKOccDx = -invRw2 * kOcc * dx;
        const dKOccDy = -invRw2 * kOcc * dy;
        for (let m = 0; m < OCC_RAYS; m++) {
          const ux = RAY_UX[m]!;
          const uy = RAY_UY[m]!;
          const cm = -(dxHat * ux + dyHat * uy);
          if (cm > 0) {
            const dCmDx = -(ux + cm * dxHat) * invREps;
            const dCmDy = -(uy + cm * dyHat) * invREps;
            const c2 = cm * cm;
            const wm = c2 * c2;
            const dWmDCm = 4 * c2 * cm;
            tauRay[m] = tauRay[m]! + kOcc * wm;
            dTauDx[m] = dTauDx[m]! + dKOccDx * wm + kOcc * dWmDCm * dCmDx;
            dTauDy[m] = dTauDy[m]! + dKOccDy * wm + kOcc * dWmDCm * dCmDy;
          }
        }
      } else {
        for (let m = 0; m < OCC_RAYS; m++) {
          const cm = -(dxHat * RAY_UX[m]! + dyHat * RAY_UY[m]!);
          if (cm > 0) {
            const c2 = cm * cm;
            tauRay[m] = tauRay[m]! + kOcc * (c2 * c2);
          }
        }
      }
    }
  } else {
    const idx = state.spatialIndex!;
    const occK = state.occKernel!;
    const kOut = state.kernelOut;
    idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, occK.cutoffRadius, (_j, dx, dy, d2) => {
      occK.evalAndGradFactor(d2, kOut);
      const kOcc = kOut.k;
      if (kOcc <= 0) return;
      const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
      const dxHat = dx * invREps;
      const dyHat = dy * invREps;
      if (computeGrad) {
        const dKOccDx = kOut.dKFactor * dx;
        const dKOccDy = kOut.dKFactor * dy;
        for (let m = 0; m < OCC_RAYS; m++) {
          const ux = RAY_UX[m]!;
          const uy = RAY_UY[m]!;
          const cm = -(dxHat * ux + dyHat * uy);
          if (cm > 0) {
            const dCmDx = -(ux + cm * dxHat) * invREps;
            const dCmDy = -(uy + cm * dyHat) * invREps;
            const c2 = cm * cm;
            const wm = c2 * c2;
            const dWmDCm = 4 * c2 * cm;
            tauRay[m] = tauRay[m]! + kOcc * wm;
            dTauDx[m] = dTauDx[m]! + dKOccDx * wm + kOcc * dWmDCm * dCmDx;
            dTauDy[m] = dTauDy[m]! + dKOccDy * wm + kOcc * dWmDCm * dCmDy;
          }
        }
      } else {
        for (let m = 0; m < OCC_RAYS; m++) {
          const cm = -(dxHat * RAY_UX[m]! + dyHat * RAY_UY[m]!);
          if (cm > 0) {
            const c2 = cm * cm;
            tauRay[m] = tauRay[m]! + kOcc * (c2 * c2);
          }
        }
      }
    });
  }

  let geomExpSum = 0;
  let dGeomExpSumDx = 0;
  let dGeomExpSumDy = 0;
  for (let m = 0; m < OCC_RAYS; m++) {
    const tm = Math.exp(-BETA_OCC * tauRay[m]!);
    geomExpSum += tm;
    if (computeGrad) {
      const dTm = -BETA_OCC * tm;
      dGeomExpSumDx += dTm * dTauDx[m]!;
      dGeomExpSumDy += dTm * dTauDy[m]!;
    }
  }
  return {
    geomExp: geomExpSum / OCC_RAYS,
    dGeomExpDx: dGeomExpSumDx / OCC_RAYS,
    dGeomExpDy: dGeomExpSumDy / OCC_RAYS,
  };
}

// ---------------------------------------------------------------------------
// Composable Zero-Graft-Debt Variational Free Energy (`CompositeFreeEnergy`)
// ---------------------------------------------------------------------------

/**
 * Construct the exact zero-`T3_GRAFT_DEBT` `CompositeFreeEnergy` for Spirit Realm Level 1c.
 * Every term supplies both scalar `eval()` and exact analytical `grad()` verified `< 1e-6`
 * across all 10 coordinate groups (`bx, by, sx, sy, x, y, vx, vy, g, W`).
 */
export function buildLevel1cEnergy(
  field: SpatialGridField,
): CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad> {
  const terms: EnergyTerm<Level1cState, Level1cEvalCtx, Level1cAgentGrad>[] = [
    // 1. T0_PURE_AIF: Pairwise Social Belief/Velocity BMS + Welsch Out-Group Clash + IG_2D Bernoulli KL
    defineEnergyTerm({
      id: "social_belief_bms",
      label: "Markov-Blanket BMS, Velocity Alignment & IG_2D Trust KL",
      provenance: "T0_PURE_AIF",
      dof: 1,
      equation:
        "(1/Z_0) * sum_{j!=i} [K_ij * (W_ij * (E_b + E_v - C_0) + (1 - W_ij) * E_out * psi) + KL(W_ij || pi_ij)]",
      phenomena: [
        "living_flock",
        "plurality_2d",
        "binary_tribes",
        "hierarchy_insulation",
        "evangelical_outreach",
        "defensive_shunning",
        "territorial_competition",
      ],
      eval(state, ctx) {
        const P = state.params;
        if (P.commCut) return 0;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const invZ0 = 1 / Z0;
        let total = 0;

        if (!state.sparseMode) {
          const ch = state.channel!;
          const n = state.agents.length;
          const rowOff = i * n;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const K = ch.spatialKernel(a.x - b.x, a.y - b.y);
            const w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            const dvx = a.vx - b.vx;
            const dvy = a.vy - b.vy;
            const errB = 0.5 * a.piBms * (dbx * dbx + dby * dby);
            const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
            const eIn = errB + errV - a.c0;
            const psi = welschPotential(errB);
            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
            total += invZ0 * (K * (w * eIn + (1 - w) * a.eOut * psi) + bernoulliKL(w, ellPrior));
          }
          return total;
        }

        // Tier-1 Sparse Mode: Option-A Fixed Active Slot-Set KL + Wendland C2 kernel
        const sp = state.sparseChannel!;
        const kernel = state.socialKernel!;
        const cap = sp.slotCapacity;
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const idx = base + s;
          const j = peers[idx]!;
          if (j === -1) continue;
          const b = state.agents[j]!;
          const w = weights[idx]!;
          const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
          const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
          const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
          total += invZ0 * exactBernoulliKLLogit(w, ellPrior);

          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < kernel.cutoffRadius2) {
            const K = kernel.eval(d2);
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            const dvx = a.vx - b.vx;
            const dvy = a.vy - b.vy;
            const errB = 0.5 * a.piBms * (dbx * dbx + dby * dby);
            const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
            const eIn = errB + errV - a.c0;
            const psi = welschPotential(errB);
            total += invZ0 * K * (w * eIn + (1 - w) * a.eOut * psi);
          }
        }
        return total;
      },
      grad(state, ctx, out) {
        const P = state.params;
        if (P.commCut) return;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const invZ0 = 1 / Z0;

        if (!state.sparseMode) {
          const ch = state.channel!;
          const n = state.agents.length;
          const rowOff = i * n;
          const invRs2 = 1 / (P.senseRadius * P.senseRadius);
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const K = ch.spatialKernel(dx, dy);
            const w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            const dvx = a.vx - b.vx;
            const dvy = a.vy - b.vy;
            const errB = 0.5 * a.piBms * (dbx * dbx + dby * dby);
            const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
            const eIn = errB + errV - a.c0;
            const expNegErrB = welschWeight(errB);
            const psi = 1 - expNegErrB;
            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);

            const bWeight = w + (1 - w) * a.eOut * expNegErrB;
            out.dFdbx += invZ0 * K * bWeight * a.piBms * dbx;
            out.dFdby += invZ0 * K * bWeight * a.piBms * dby;
            out.dFdvx += invZ0 * K * w * P.velAlign * dvx;
            out.dFdvy += invZ0 * K * w * P.velAlign * dvy;

            const pairE = w * eIn + (1 - w) * a.eOut * psi;
            const dK = -invZ0 * K * invRs2 * pairE;
            out.dFdx += dK * dx;
            out.dFdy += dK * dy;

            out.dFdW[j] =
              out.dFdW[j]! + invZ0 * (K * (eIn - a.eOut * psi) + bernoulliKLGrad(w, ellPrior));
          }
          return;
        }

        // Tier-1 Sparse Mode
        const sp = state.sparseChannel!;
        const kernel = state.socialKernel!;
        const kOut = state.kernelOut;
        const cap = sp.slotCapacity;
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const idx = base + s;
          const j = peers[idx]!;
          if (j === -1) continue;
          const b = state.agents[j]!;
          const w = weights[idx]!;
          const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
          const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
          const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);

          let dW = exactBernoulliKLLogitGradW(w, ellPrior);
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < kernel.cutoffRadius2) {
            kernel.evalAndGradFactor(d2, kOut);
            const K = kOut.k;
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            const dvx = a.vx - b.vx;
            const dvy = a.vy - b.vy;
            const errB = 0.5 * a.piBms * (dbx * dbx + dby * dby);
            const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
            const eIn = errB + errV - a.c0;
            const expNegErrB = welschWeight(errB);
            const psi = 1 - expNegErrB;

            const bWeight = w + (1 - w) * a.eOut * expNegErrB;
            out.dFdbx += invZ0 * K * bWeight * a.piBms * dbx;
            out.dFdby += invZ0 * K * bWeight * a.piBms * dby;
            out.dFdvx += invZ0 * K * w * P.velAlign * dvx;
            out.dFdvy += invZ0 * K * w * P.velAlign * dvy;

            const pairE = w * eIn + (1 - w) * a.eOut * psi;
            const dK = invZ0 * kOut.dKFactor * pairE;
            out.dFdx += dK * dx;
            out.dFdy += dK * dy;
            dW += K * (eIn - a.eOut * psi);
          }
          out.dFdW[s] = out.dFdW[s]! + invZ0 * dW;
        }
      },
    }),

    // 2. T0_PURE_AIF: Trusted-Peer Public Speech Conformity Precision
    defineEnergyTerm({
      id: "social_conformity",
      label: "Trusted-Peer Public Speech Conformity",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "(Pi_c / 2Z_0) * sum_{j!=i} K_ij * W_ij * ||s_i - s_j||^2",
      phenomena: ["hierarchy_insulation", "mask_snap_excomm", "purity_vs_actualization"],
      eval(state, ctx) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        if (P.commCut || a.piConformity <= 0) return 0;
        const invZ0 = 1 / Z0;
        let total = 0;

        if (!state.sparseMode) {
          const ch = state.channel!;
          const n = state.agents.length;
          const rowOff = i * n;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const K = ch.spatialKernel(a.x - b.x, a.y - b.y);
            const w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
            const dsx = a.sx - b.sx;
            const dsy = a.sy - b.sy;
            total += invZ0 * K * w * 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
          }
          return total;
        }

        const sp = state.sparseChannel!;
        const kernel = state.socialKernel!;
        const cap = sp.slotCapacity;
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const idx = base + s;
          const j = peers[idx]!;
          if (j === -1) continue;
          const b = state.agents[j]!;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 >= kernel.cutoffRadius2) continue;
          const K = kernel.eval(d2);
          const w = weights[idx]!;
          const dsx = a.sx - b.sx;
          const dsy = a.sy - b.sy;
          total += invZ0 * K * w * 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
        }
        return total;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        if (P.commCut || a.piConformity <= 0) return;
        const invZ0 = 1 / Z0;

        if (!state.sparseMode) {
          const ch = state.channel!;
          const n = state.agents.length;
          const rowOff = i * n;
          const invRs2 = 1 / (P.senseRadius * P.senseRadius);
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const K = ch.spatialKernel(dx, dy);
            const w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
            const dsx = a.sx - b.sx;
            const dsy = a.sy - b.sy;
            const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
            out.dFdsx += invZ0 * K * w * a.piConformity * dsx;
            out.dFdsy += invZ0 * K * w * a.piConformity * dsy;
            const dK = -invZ0 * K * invRs2 * w * errS;
            out.dFdx += dK * dx;
            out.dFdy += dK * dy;
            out.dFdW[j] = out.dFdW[j]! + invZ0 * K * errS;
          }
          return;
        }

        const sp = state.sparseChannel!;
        const kernel = state.socialKernel!;
        const kOut = state.kernelOut;
        const cap = sp.slotCapacity;
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const idx = base + s;
          const j = peers[idx]!;
          if (j === -1) continue;
          const b = state.agents[j]!;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 >= kernel.cutoffRadius2) continue;
          kernel.evalAndGradFactor(d2, kOut);
          const K = kOut.k;
          const w = weights[idx]!;
          const dsx = a.sx - b.sx;
          const dsy = a.sy - b.sy;
          const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
          out.dFdsx += invZ0 * K * w * a.piConformity * dsx;
          out.dFdsy += invZ0 * K * w * a.piConformity * dsy;
          const dK = invZ0 * kOut.dKFactor * w * errS;
          out.dFdx += dK * dx;
          out.dFdy += dK * dy;
          out.dFdW[s] = out.dFdW[s]! + invZ0 * K * errS;
        }
      },
    }),

    // 3. T0_PURE_AIF: Active Sensory Gate Bernoulli KL Prior
    defineEnergyTerm({
      id: "sensory_gate_kl",
      label: "Active Sensory Gate Bernoulli KL Prior",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "kappa_g * KL(g_i || g_0)",
      phenomena: ["solo_craft", "team_amplification", "adaptive_tracking", "purity_vs_actualization"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const g0i = clamp(a.g0, 0.04, 0.96);
        return state.params.kappaG * bernoulliKLProb(a.gate, g0i);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const g0i = clamp(a.g0, 0.04, 0.96);
        out.dFdg += state.params.kappaG * dBernoulliKLProbDw(a.gate, g0i);
      },
    }),

    // 4. T2_REGIME_PRIOR: Counterfactual Marginal Actualized-Work + Precision-Normalized Kalman Empowerment Deficit
    defineEnergyTerm({
      id: "agency_empowerment",
      label: "Counterfactual Work & Kalman Empowerment Deficit",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation:
        "0.5 * kappa_E * [max(0, E_pref,i - A_aim,i * tanh(gamma_w * sum w_A * DeltaPhi_ig + w_soc * R_soc,i))]^2",
      phenomena: [
        "solo_craft",
        "team_amplification",
        "adaptive_tracking",
        "evangelical_outreach",
        "defensive_shunning",
        "vitality_breakout",
      ],
      eval(state, ctx) {
        const P = state.params;
        if (P.kappaE <= 0) return 0;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp } = evalHorizonTransmittance(state, i, false);

        const fld = state.field;
        const wA = level1cCellAreaWeight(fld);
        const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
        const baseCi = P.etaW * geomExp * gVal * a.actionAim;
        const refX = state.agentRefX[i]!;
        const refY = state.agentRefY[i]!;
        const refBaseC = state.agentRefBaseC[i]!;

        let rWorldSum = 0;
        const nCells = fld.cellCount;
        for (let g = 0; g < nCells; g++) {
          const gcx = fld.cellX[g]!;
          const gcy = fld.cellY[g]!;
          const dx = a.x - gcx;
          const dy = a.y - gcy;
          const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
          const rdx = refX - gcx;
          const rdy = refY - gcy;
          const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2rw2);
          const cOther = Math.max(0, fld.gridC[g]! - refCig);
          const cig = baseCi * kw;
          const cg = cOther + cig;
          const lam = fld.lambda[g]!;
          const denAll = lam + cg;
          const denOther = lam + cOther;
          if (denAll > 1e-12 && denOther > 1e-12) {
            const alphaAll = cg / denAll;
            const alphaOther = cOther / denOther;
            const dPhi = ((lam * lam * cig) / (denAll * denOther)) * (alphaAll + alphaOther);
            rWorldSum += wA * dPhi;
          }
        }

        let rSocSum = 0;
        if (!P.commCut) {
          const invZ0 = 1 / Z0;
          if (!state.sparseMode) {
            const ch = state.channel!;
            const n = state.agents.length;
            for (let j = 0; j < n; j++) {
              if (j === i) continue;
              const b = state.agents[j]!;
              const K = ch.spatialKernel(a.x - b.x, a.y - b.y);
              const wji = ch.weights[j * n + i]!;
              const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
              rSocSum += ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
            }
          } else {
            const idx = state.spatialIndex!;
            const kernel = state.socialKernel!;
            const sp = state.sparseChannel!;
            idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, kernel.cutoffRadius, (j, _dx, _dy, d2) => {
              const K = kernel.eval(d2);
              if (K <= 0) return;
              const wji = sp.lookupWeight(j, i, 0);
              if (wji <= 0) return;
              const b = state.agents[j]!;
              const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
              rSocSum += ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
            });
          }
        }

        const rTotal = Math.tanh(P.gammaW * rWorldSum + P.wSoc * rSocSum);
        const emp = a.actionAim * rTotal;
        const def = Math.max(0, a.ePref - emp);
        return 0.5 * P.kappaE * def * def;
      },
      grad(state, ctx, out) {
        const P = state.params;
        if (P.kappaE <= 0) return;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(state, i, true);

        const fld = state.field;
        const wA = level1cCellAreaWeight(fld);
        const invRw2 = 1 / (P.worldRadius * P.worldRadius);
        const inv2rw2 = 0.5 * invRw2;
        const rwPrefactor = P.etaW * a.actionAim;
        const baseCi = rwPrefactor * geomExp * gVal;
        const refX = state.agentRefX[i]!;
        const refY = state.agentRefY[i]!;
        const refBaseC = state.agentRefBaseC[i]!;

        let rWorldSum = 0;
        let dRWorldSumDg = 0;
        let dRWorldSumDx = 0;
        let dRWorldSumDy = 0;
        const nCells = fld.cellCount;
        for (let g = 0; g < nCells; g++) {
          const gcx = fld.cellX[g]!;
          const gcy = fld.cellY[g]!;
          const dx = a.x - gcx;
          const dy = a.y - gcy;
          const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
          const rdx = refX - gcx;
          const rdy = refY - gcy;
          const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2rw2);
          const cOther = Math.max(0, fld.gridC[g]! - refCig);
          const cig = baseCi * kw;
          const cg = cOther + cig;
          const lam = fld.lambda[g]!;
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

        let rSocSum = 0;
        let dRSocDx = 0;
        let dRSocDy = 0;
        if (!P.commCut) {
          const invZ0 = 1 / Z0;
          if (!state.sparseMode) {
            const ch = state.channel!;
            const n = state.agents.length;
            const invRs2 = 1 / (P.senseRadius * P.senseRadius);
            for (let j = 0; j < n; j++) {
              if (j === i) continue;
              const b = state.agents[j]!;
              const dx = a.x - b.x;
              const dy = a.y - b.y;
              const K = ch.spatialKernel(dx, dy);
              const wji = ch.weights[j * n + i]!;
              const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
              const h = ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
              rSocSum += h;
              dRSocDx += -invRs2 * h * dx;
              dRSocDy += -invRs2 * h * dy;
            }
          } else {
            const idx = state.spatialIndex!;
            const kernel = state.socialKernel!;
            const sp = state.sparseChannel!;
            const kOut = state.kernelOut;
            idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, kernel.cutoffRadius, (j, dx, dy, d2) => {
              kernel.evalAndGradFactor(d2, kOut);
              if (kOut.k <= 0) return;
              const wji = sp.lookupWeight(j, i, 0);
              if (wji <= 0) return;
              const b = state.agents[j]!;
              const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
              const coeff = ((b.piBms * invZ0) * wji * respJI) / b.totalBeliefPrec;
              rSocSum += coeff * kOut.k;
              dRSocDx += coeff * kOut.dKFactor * dx;
              dRSocDy += coeff * kOut.dKFactor * dy;
            });
          }
        }

        const rTotal = Math.tanh(P.gammaW * rWorldSum + P.wSoc * rSocSum);
        const emp = a.actionAim * rTotal;
        const def = Math.max(0, a.ePref - emp);
        if (def > 0) {
          const dFdu = -P.kappaE * def * a.actionAim * (1 - rTotal * rTotal);
          out.dFdg += dFdu * (P.gammaW * dRWorldSumDg);
          out.dFdx += dFdu * (P.gammaW * dRWorldSumDx + P.wSoc * dRSocDx);
          out.dFdy += dFdu * (P.gammaW * dRWorldSumDy + P.wSoc * dRSocDy);
        }
      },
    }),

    // 5. T2_REGIME_PRIOR: Generalized-Coordinates Zero-Constant Kinetic Self-Propulsion
    defineEnergyTerm({
      id: "kinetic_self_propulsion",
      label: "Zero-Constant Epistemic & Authorship Kinetic Speed",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * k_v * (||v_i||^2 - (v_max * A_aim,i * J_auth,i)^2)^2",
      phenomena: ["living_flock", "plurality_2d", "hierarchy_insulation", "adaptive_tracking"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const vDiff = a.vx * a.vx + a.vy * a.vy - a.vPref * a.vPref;
        return 0.25 * SPEED_WELL_K * vDiff * vDiff;
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const vDiff = a.vx * a.vx + a.vy * a.vy - a.vPref * a.vPref;
        out.dFdvx += SPEED_WELL_K * vDiff * a.vx;
        out.dFdvy += SPEED_WELL_K * vDiff * a.vy;
      },
    }),

    // 6. T0_PURE_AIF: Speech-Belief Authenticity Precision
    defineEnergyTerm({
      id: "authenticity_cost",
      label: "Speech-Belief Authenticity Precision",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * Pi_auth,i * ||s_i - b_i||^2",
      phenomena: ["mask_snap_excomm", "purity_vs_actualization"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        return 0.5 * a.piAuth * (dx * dx + dy * dy);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        out.dFdsx += a.piAuth * dx;
        out.dFdsy += a.piAuth * dy;
        out.dFdbx -= a.piAuth * dx;
        out.dFdby -= a.piAuth * dy;
      },
    }),

    // 7. T1_WORLD_PHYSICS: Gated 8-Ray Directional Horizon Transmittance World Likelihood
    defineEnergyTerm({
      id: "world_likelihood",
      label: "Gated 8-Ray Horizon Transmittance World Likelihood",
      provenance: "T1_WORLD_PHYSICS",
      dof: 3,
      equation: "0.5 * Pi_w * e_geom(x_i) * g_i * sum_g w_A * K_w(x_i, g) * ||b_i - z_g||^2",
      phenomena: [
        "living_flock",
        "hierarchy_insulation",
        "solo_craft",
        "team_amplification",
        "adaptive_tracking",
        "purity_vs_actualization",
        "territorial_competition",
      ],
      eval(state, ctx) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp } = evalHorizonTransmittance(state, i, false);
        const normArea = 2 * Math.PI * P.worldRadius * P.worldRadius;
        const wRes = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        let energy = 0.5 * P.piWorld * geomExp * gVal * (wRes.weightedSqErr / normArea);

        if (P.patchActive) {
          const dxP = a.x - P.patchX;
          const dyP = a.y - P.patchY;
          const kP = Math.exp(-(dxP * dxP + dyP * dyP) / (2 * P.patchRadius * P.patchRadius));
          const piP = P.patchStrength * kP;
          energy += 0.5 * piP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
        }
        return energy;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(state, i, true);
        const invNorm = 1 / (2 * Math.PI * P.worldRadius * P.worldRadius);
        const wRes = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        const errSum = wRes.weightedSqErr * invNorm;
        const halfPiEff = 0.5 * P.piWorld * geomExp * gVal;

        out.dFdbx += halfPiEff * (wRes.dErrDbx * invNorm);
        out.dFdby += halfPiEff * (wRes.dErrDby * invNorm);
        out.dFdx += halfPiEff * (wRes.dErrDx * invNorm) + 0.5 * P.piWorld * gVal * errSum * dGeomExpDx;
        out.dFdy += halfPiEff * (wRes.dErrDy * invNorm) + 0.5 * P.piWorld * gVal * errSum * dGeomExpDy;
        out.dFdg += 0.5 * P.piWorld * geomExp * errSum;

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
          out.dFdbx += piP * dbxP;
          out.dFdby += piP * dbyP;
          out.dFdx += -piP * errP * dxP * invRp2;
          out.dFdy += -piP * errP * dyP * invRp2;
        }
      },
    }),

    // 8. T1_WORLD_PHYSICS: Solid-Body Exclusion, Personal Spacing & Soft Arena/Belief Bounds
    defineEnergyTerm({
      id: "body_space_arena",
      label: "Solid-Body Exclusion, Personal Spacing & Arena Bounds",
      provenance: "T1_WORLD_PHYSICS",
      dof: 5,
      equation: "U_body(r_body) + U_space(r_space) + U_arena(R) + U_belief(R_b)",
      phenomena: ["living_flock", "hierarchy_insulation", "team_amplification", "territorial_competition"],
      eval(state, ctx) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const spaceR = effectiveSpaceRadius(P.bodyRadius);
        const queryR = Math.max(spaceR, P.bodyRadius);
        let energy = 0;

        if (!state.sparseMode) {
          const n = state.agents.length;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const d = Math.hypot(a.x - b.x, a.y - b.y);
            if (d < spaceR) {
              const spPen = spaceR - d;
              energy += 0.5 * SPACE_K * spPen * spPen;
            }
            if (d < P.bodyRadius) {
              const pen = P.bodyRadius - d;
              energy += 0.5 * BODY_K * pen * pen;
            }
          }
        } else {
          const idx = state.spatialIndex!;
          idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, queryR, (_j, _dx, _dy, d2) => {
            const d = Math.sqrt(d2);
            if (d < spaceR) {
              const spPen = spaceR - d;
              energy += 0.5 * SPACE_K * spPen * spPen;
            }
            if (d < P.bodyRadius) {
              const pen = P.bodyRadius - d;
              energy += 0.5 * BODY_K * pen * pen;
            }
          });
        }

        const rArena = Math.hypot(a.x, a.y);
        if (rArena > P.arenaRadius) {
          const ov = rArena - P.arenaRadius;
          energy += 0.5 * ARENA_K * ov * ov;
        }
        const bMag = Math.hypot(a.bx, a.by);
        if (bMag > BELIEF_BOUND_R) {
          const ov = bMag - BELIEF_BOUND_R;
          energy += 0.5 * BELIEF_BOUND_K * ov * ov;
        }
        return energy;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const i = ctx.agentIndex;
        const a = state.agents[i]!;
        const spaceR = effectiveSpaceRadius(P.bodyRadius);
        const queryR = Math.max(spaceR, P.bodyRadius);

        if (!state.sparseMode) {
          const n = state.agents.length;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = state.agents[j]!;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const d = Math.hypot(dx, dy);
            if (d < spaceR && d > 1e-8) {
              const fs = -(SPACE_K * (spaceR - d)) / d;
              out.dFdx += fs * dx;
              out.dFdy += fs * dy;
            }
            if (d < P.bodyRadius && d > 1e-8) {
              const fb = -(BODY_K * (P.bodyRadius - d)) / d;
              out.dFdx += fb * dx;
              out.dFdy += fb * dy;
            }
          }
        } else {
          const idx = state.spatialIndex!;
          idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, queryR, (_j, dx, dy, d2) => {
            const d = Math.sqrt(d2);
            if (d < spaceR && d > 1e-8) {
              const fs = -(SPACE_K * (spaceR - d)) / d;
              out.dFdx += fs * dx;
              out.dFdy += fs * dy;
            }
            if (d < P.bodyRadius && d > 1e-8) {
              const fb = -(BODY_K * (P.bodyRadius - d)) / d;
              out.dFdx += fb * dx;
              out.dFdy += fb * dy;
            }
          });
        }

        const rArena = Math.hypot(a.x, a.y);
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          const f = (ARENA_K * (rArena - P.arenaRadius)) / rArena;
          out.dFdx += f * a.x;
          out.dFdy += f * a.y;
        }
        const bMag = Math.hypot(a.bx, a.by);
        if (bMag > BELIEF_BOUND_R && bMag > 1e-9) {
          const f = (BELIEF_BOUND_K * (bMag - BELIEF_BOUND_R)) / bMag;
          out.dFdbx += f * a.bx;
          out.dFdby += f * a.by;
        }
      },
    }),

    // 9. T2_REGIME_PRIOR: Slow Personal Identity Anchor
    defineEnergyTerm({
      id: "identity_anchor",
      label: "Slow Personal Identity Anchor Prior",
      provenance: "T2_REGIME_PRIOR",
      dof: 0,
      equation: "0.5 * Pi_self,i * ||b_i - b0_i||^2",
      phenomena: ["mask_snap_excomm", "adaptive_tracking", "purity_vs_actualization"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.bx - a.b0x;
        const dy = a.by - a.b0y;
        return 0.5 * a.piSelf * (dx * dx + dy * dy);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        out.dFdbx += a.piSelf * (a.bx - a.b0x);
        out.dFdby += a.piSelf * (a.by - a.b0y);
      },
    }),

    // 10. T2_REGIME_PRIOR: Isotropic 2D Stance-Conviction Ring Prior
    defineEnergyTerm({
      id: "conviction_ring",
      label: "Isotropic 2D Stance-Conviction Ring Prior",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
      phenomena: ["plurality_2d", "solo_craft", "team_amplification", "adaptive_tracking"],
      eval(state, ctx) {
        const P = state.params;
        if (P.kRing <= 0) return 0;
        const a = state.agents[ctx.agentIndex]!;
        const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
        return 0.25 * P.kRing * diff * diff;
      },
      grad(state, ctx, out) {
        const P = state.params;
        if (P.kRing <= 0) return;
        const a = state.agents[ctx.agentIndex]!;
        const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
        out.dFdbx += P.kRing * diff * a.bx;
        out.dFdby += P.kRing * diff * a.by;
      },
    }),

    // 11. T2_REGIME_PRIOR: Optional Binary Either-Or Worldview Well
    defineEnergyTerm({
      id: "binary_worldview",
      label: "Optional Binary Either-Or Worldview Prior",
      provenance: "T2_REGIME_PRIOR",
      dof: 2,
      equation: "g_bin * (0.5 * b_x^2 - (m/k) * logCosh(k * b_x) + 0.75 * b_y^2)",
      phenomena: ["binary_tribes", "territorial_competition"],
      eval(state, ctx) {
        const P = state.params;
        if (P.gBinary <= 0) return 0;
        const a = state.agents[ctx.agentIndex]!;
        return (
          P.gBinary *
          (0.5 * a.bx * a.bx - (BIN_M / BIN_K) * logCosh(BIN_K * a.bx) + 0.75 * a.by * a.by)
        );
      },
      grad(state, ctx, out) {
        const P = state.params;
        if (P.gBinary <= 0) return;
        const a = state.agents[ctx.agentIndex]!;
        out.dFdbx += P.gBinary * (a.bx - BIN_M * Math.tanh(BIN_K * a.bx));
        out.dFdby += P.gBinary * 1.5 * a.by;
      },
    }),
  ];

  const laplaceVarianceAux: ProvenanceTermDescriptor = {
    id: "laplace_posterior_variance",
    label: "Laplace-Curvature Empirical-Bayes Posterior Variance",
    equation:
      "sigma_i^2 -> clamp((sigma_min^2 + pi_w*(0.19 + 2.2*err_w) + 0.75*(Pi_bms/Z_0)*sum K*W*||b_i - s_j||^2 + err_patch) / P_bel,i)",
    provenance: "T0_PURE_AIF",
    dof: 3,
    exactGrad: false,
    phenomena: [
      "hierarchy_insulation",
      "mask_snap_excomm",
      "vitality_breakout",
      "evangelical_outreach",
      "purity_vs_actualization",
    ],
  };

  return new CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>(
    terms,
    [field.describeProvenance(), laplaceVarianceAux],
    {
      id: "spirit_realm_level1c_vfe",
      label: "Level 1c Zero-Graft-Debt Variational Free Energy",
    },
  );
}

/**
 * Create coordinate accessors across ALL 10 coordinate groups (`bx, by, sx, sy, x, y, vx, vy, g, W`)
 * for exact finite-difference verification via `aif-ts` `verifyGradients()`.
 */
export function level1cAgentAccessors(
  state: Level1cState,
  agentIndex: number,
  includeTrust = true,
): CoordinateAccessor<Level1cState, Level1cAgentGrad>[] {
  const accessors: CoordinateAccessor<Level1cState, Level1cAgentGrad>[] = [
    {
      name: `a[${agentIndex}].bx`,
      get: (s) => s.agents[agentIndex]!.bx,
      set: (s, v) => {
        s.agents[agentIndex]!.bx = v;
      },
      analyticGrad: (g) => g.dFdbx,
    },
    {
      name: `a[${agentIndex}].by`,
      get: (s) => s.agents[agentIndex]!.by,
      set: (s, v) => {
        s.agents[agentIndex]!.by = v;
      },
      analyticGrad: (g) => g.dFdby,
    },
    {
      name: `a[${agentIndex}].sx`,
      get: (s) => s.agents[agentIndex]!.sx,
      set: (s, v) => {
        s.agents[agentIndex]!.sx = v;
      },
      analyticGrad: (g) => g.dFdsx,
    },
    {
      name: `a[${agentIndex}].sy`,
      get: (s) => s.agents[agentIndex]!.sy,
      set: (s, v) => {
        s.agents[agentIndex]!.sy = v;
      },
      analyticGrad: (g) => g.dFdsy,
    },
    {
      name: `a[${agentIndex}].x`,
      get: (s) => s.agents[agentIndex]!.x,
      set: (s, v) => {
        s.agents[agentIndex]!.x = v;
      },
      analyticGrad: (g) => g.dFdx,
    },
    {
      name: `a[${agentIndex}].y`,
      get: (s) => s.agents[agentIndex]!.y,
      set: (s, v) => {
        s.agents[agentIndex]!.y = v;
      },
      analyticGrad: (g) => g.dFdy,
    },
    {
      name: `a[${agentIndex}].vx`,
      get: (s) => s.agents[agentIndex]!.vx,
      set: (s, v) => {
        s.agents[agentIndex]!.vx = v;
      },
      analyticGrad: (g) => g.dFdvx,
    },
    {
      name: `a[${agentIndex}].vy`,
      get: (s) => s.agents[agentIndex]!.vy,
      set: (s, v) => {
        s.agents[agentIndex]!.vy = v;
      },
      analyticGrad: (g) => g.dFdvy,
    },
    {
      name: `a[${agentIndex}].g`,
      get: (s) => s.agents[agentIndex]!.gate,
      set: (s, v) => {
        s.agents[agentIndex]!.gate = v;
      },
      analyticGrad: (g) => g.dFdg,
    },
  ];

  if (includeTrust) {
    if (!state.sparseMode && state.channel) {
      const n = state.agents.length;
      for (let j = 0; j < n; j++) {
        if (j === agentIndex) continue;
        const peer = j;
        accessors.push({
          name: `W[${agentIndex},${peer}]`,
          get: (s) => s.channel!.weights[agentIndex * n + peer]!,
          set: (s, v) => {
            s.channel!.weights[agentIndex * n + peer] = v;
          },
          analyticGrad: (g) => g.dFdW[peer]!,
        });
      }
    } else if (state.sparseMode && state.sparseChannel) {
      const sp = state.sparseChannel;
      const base = agentIndex * sp.slotCapacity;
      for (let s = 0; s < sp.slotCapacity; s++) {
        const slotIdx = base + s;
        const peer = sp.slotPeer[slotIdx]!;
        if (peer === -1) continue;
        const localSlot = s;
        accessors.push({
          name: `W_slot[${agentIndex},${localSlot}->${peer}]`,
          get: (st) => st.sparseChannel!.slotW[slotIdx]!,
          set: (st, v) => {
            st.sparseChannel!.slotW[slotIdx] = v;
          },
          analyticGrad: (g) => g.dFdW[localSlot]!,
        });
      }
    }
  }

  return accessors;
}

// ---------------------------------------------------------------------------
// Reference Pass-0 Predecessor Milestone (for Two-Stroke Ratchet Verification)
// ---------------------------------------------------------------------------

export const LEVEL1C_VERIFIED_PHENOMENA: readonly string[] = [
  "living_flock",
  "plurality_2d",
  "binary_tribes",
  "hierarchy_insulation",
  "mask_snap_excomm",
  "vitality_breakout",
  "solo_craft",
  "team_amplification",
  "adaptive_tracking",
  "evangelical_outreach",
  "defensive_shunning",
  "purity_vs_actualization",
  "territorial_competition",
];

/**
 * Pass-0 EXPLORE predecessor milestone (carried 1 residual T3 mobilization graft),
 * used to verify that Level 1c (`aif-ts` Pass 1) strictly passes `checkStrokeRatchet()`.
 */
export const LEVEL1C_PASS0_EXPLORE_MILESTONE: MilestoneRecord = {
  id: "level_1c_pass0_explore",
  label: "Level 1c (Pass 0 EXPLORE) — Mutable World with Residual v_pref Mobilization Graft",
  phase: "EXPLORE",
  maxGradErr: null,
  verifiedPhenomena: [
    "living_flock",
    "hierarchy_insulation",
    "mask_snap_excomm",
    "solo_craft",
    "team_amplification",
    "adaptive_tracking",
    "evangelical_outreach",
    "defensive_shunning",
    "purity_vs_actualization",
    "territorial_competition",
  ],
  terms: [
    {
      id: "pass0_vpref_mobilization_graft",
      label: "Residual Piecewise Mobilization Heuristic for v_pref",
      equation: "v_pref = v_max * clamp((E - 0.1)/0.38, 0.04, 1) * (0.2 + 0.8*authFrac)",
      provenance: "T3_GRAFT_DEBT",
      dof: 6,
      exactGrad: false,
    },
  ],
};

// ---------------------------------------------------------------------------
// Playable Layer-2 Level 1c Model Class (`Level1cModel`)
// ---------------------------------------------------------------------------

export class Level1cModel {
  public readonly state: Level1cState;
  public readonly energy: CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>;

  private rng: () => number;
  private gradBuf: Level1cAgentGrad;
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
  private nVitality: Float64Array;
  private nEll: Float64Array | null;
  private siteSamples: SiteGatherSample[] = [];
  private readonly needsStepScratch = { dg: 0, dx: 0, dy: 0, vitality: DEFAULT_INITIAL_VITALITY };
  private dGeomDx: Float64Array;
  private dGeomDy: Float64Array;
  private pairK: Float64Array | null;
  private readonly gaussWx: Float64Array;
  private readonly gaussWy: Float64Array;
  private readonly gridSx: Float64Array;
  private readonly gridSy: Float64Array;
  private pinnedBeliefId: number | null = null;
  private draggedConfidence: { ids: Set<number>; sigma2: number } | null = null;
  private loopEnabled = true;

  constructor(
    overrides: Partial<Level1cParams> = {},
    seed = 42,
    disabledTerms?: Iterable<string>,
  ) {
    // If caller specifies custom nAgents without an explicit presetLayout, use general spiral layout
    const normalizedOverrides: Partial<Level1cParams> =
      overrides.nAgents !== undefined && overrides.presetLayout === undefined
        ? { ...overrides, presetLayout: "default" }
        : overrides;
    const params: Level1cParams = {
      ...DEFAULT_LEVEL1C_PARAMS,
      ...normalizedOverrides,
    };

    const n = Math.max(1, Math.round(params.nAgents));
    const finalParams: Level1cParams = { ...params, nAgents: n };
    const sparseMode = n > LEVEL1C_SPARSE_THRESHOLD;

    this.rng = mulberry32(seed);
    const rand = mulberry32(seed);
    const grainPhase1 = rand() * Math.PI * 2;
    const grainPhase2 = rand() * Math.PI * 2;
    const grainPhase3 = rand() * Math.PI * 2;

    const halfExtent =
      finalParams.arenaRadius <= 1.0
        ? LEVEL1C_DEFAULT_GRID_HALF
        : Math.max(LEVEL1C_DEFAULT_GRID_HALF, finalParams.arenaRadius * 1.12);

    const stateRef: { current: Level1cState | null } = { current: null };

    const field = new SpatialGridField({
      id: "t1_mutable_world_field",
      gridN: recommendedGridN(finalParams.arenaRadius),
      halfExtent,
      worldRadius: finalParams.worldRadius,
      lambdaFn: (cx, cy) => level1cLambdaAt(stateRef.current?.params ?? finalParams, cx, cy),
      envBaselineFn: (cx, cy, t) => {
        const st = stateRef.current;
        return level1cEnvBaselineAt(
          st?.params ?? finalParams,
          cx,
          cy,
          t,
          st?.grainPhase1 ?? grainPhase1,
          st?.grainPhase2 ?? grainPhase2,
          st?.grainPhase3 ?? grainPhase3,
        );
      },
    });

    const channel = !sparseMode
      ? new CouplingChannel({
          nAgents: n,
          senseRadius: finalParams.senseRadius,
          priorLogitBias: PRIOR_LOGIT_BIAS,
          igWeight: finalParams.igWeight,
          sigmaSoc2: finalParams.sigmaSoc2,
          initialTrust: 0.5,
          commCut: finalParams.commCut,
        })
      : null;

    const ell = !sparseMode ? new Float64Array(n * n) : null;

    const rSocialCut = Math.max(0.24, finalParams.senseRadius * 2.2);
    const rOccCut = Math.max(0.32, finalParams.worldRadius * 2.2);
    const socialKernel = sparseMode ? wendlandC2Kernel(rSocialCut) : null;
    const occKernel = sparseMode ? wendlandC2Kernel(rOccCut) : null;
    const spatialIndex = sparseMode
      ? new SpatialIndex2D({
          cellSize: Math.max(rSocialCut, rOccCut),
          initialCapacity: n,
          halfExtent: Math.max(finalParams.arenaRadius * 1.2, 1.2),
        })
      : null;
    const sparseChannel = sparseMode
      ? new SparseCouplingChannel({
          nAgents: n,
          slotCapacity: SPARSE_SLOT_CAPACITY,
          cutoffRadius: rSocialCut,
          priorLogitBias: PRIOR_LOGIT_BIAS,
          igWeight: finalParams.igWeight,
          sigmaSoc2: finalParams.sigmaSoc2,
          commCut: finalParams.commCut,
          memoryMode: "spatial_lru",
        })
      : null;

    const agents = this.createInitialAgents(finalParams, rand);

    this.state = {
      params: finalParams,
      agents,
      field,
      sparseMode,
      channel,
      ell,
      sparseChannel,
      spatialIndex,
      socialKernel,
      occKernel,
      posX: new Float64Array(n),
      posY: new Float64Array(n),
      sig2Arr: new Float64Array(n),
      agentRefX: new Float64Array(n),
      agentRefY: new Float64Array(n),
      agentRefBaseC: new Float64Array(n),
      tauRay: new Float64Array(OCC_RAYS),
      dTauRayDx: new Float64Array(OCC_RAYS),
      dTauRayDy: new Float64Array(OCC_RAYS),
      kernelOut: { k: 0, dKFactor: 0 },
      grainPhase1,
      grainPhase2,
      grainPhase3,
      resourceSites: createInitialResourceSites(finalParams.arenaRadius),
      time: 0,
      stepCount: 0,
    };
    stateRef.current = this.state;

    this.nBx = new Float64Array(n);
    this.nBy = new Float64Array(n);
    this.nB0x = new Float64Array(n);
    this.nB0y = new Float64Array(n);
    this.nSx = new Float64Array(n);
    this.nSy = new Float64Array(n);
    this.nSig2 = new Float64Array(n);
    this.nGateLogit = new Float64Array(n);
    this.nVx = new Float64Array(n);
    this.nVy = new Float64Array(n);
    this.nX = new Float64Array(n);
    this.nY = new Float64Array(n);
    this.nVitality = new Float64Array(n);
    this.nEll = !sparseMode ? new Float64Array(n * n) : null;
    this.dGeomDx = new Float64Array(n);
    this.dGeomDy = new Float64Array(n);
    this.pairK = !sparseMode ? new Float64Array(n * n) : null;
    this.gaussWx = new Float64Array(field.gridN);
    this.gaussWy = new Float64Array(field.gridN);
    this.gridSx = new Float64Array(field.cellCount);
    this.gridSy = new Float64Array(field.cellCount);
    this.gradBuf = createLevel1cGrad(sparseMode ? SPARSE_SLOT_CAPACITY : n);

    const baseEnergy = buildLevel1cEnergy(field);
    this.energy = disabledTerms ? baseEnergy.without(disabledTerms) : baseEnergy;

    this.reinitTrustFromState();
    this.updateGeometryAndFieldState();
  }

  // -------------------------------------------------------------------------
  // Initialization & Named Preset Layouts
  // -------------------------------------------------------------------------

  private createInitialAgents(P: Level1cParams, rand: () => number): Level1cAgentState[] {
    const N = P.nAgents;
    const perm = Array.from({ length: N }, (_, idx) => idx);
    for (let k = N - 1; k > 0; k--) {
      const swap = Math.floor(rand() * (k + 1));
      const tmp = perm[k]!;
      perm[k] = perm[swap]!;
      perm[swap] = tmp;
    }

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const q0 = clamp(logit(P.g0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
    const gInit = sigmoid(q0);
    const agents: Level1cAgentState[] = [];

    for (let i = 0; i < N; i++) {
      const slot = perm[i]!;
      const spreadR = P.arenaRadius > 1.2 ? P.arenaRadius * 0.88 : 0.5;
      const rad =
        N === 1
          ? 0
          : P.arenaRadius > 1.2
            ? spreadR * Math.sqrt((slot + 0.5) / N)
            : 0.09 + spreadR * Math.sqrt((slot + 0.5) / N);
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.2;
      const x = Math.cos(ang) * rad;
      const y = Math.sin(ang) * rad;
      const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.45;
      const sp0 = P.cruiseSpeed * (0.7 + 0.4 * rand());
      const bAng = (slot / Math.max(1, N)) * Math.PI * 2 + (rand() - 0.5) * 0.22;
      const bMag = 0.68 + 0.22 * rand();
      const bx = Math.cos(bAng) * bMag;
      const by = Math.sin(bAng) * bMag;
      const u = (slot + 0.5) / Math.max(1, N) - 0.5;
      const ePref = clamp(P.ePref + u * 2 * P.ePrefSpread, 0.05, 0.95);

      agents.push({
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
        pinnedSigma2: null,
        gateLogit: q0,
        gate: gInit,
        geomExposure: 1.0,
        effExposure: gInit,
        actionAim: 1 / (1 + 0.26 / SIGMA_REF2),
        totalBeliefPrec: P.piSelf + P.piWorld * gInit,
        authJacobian: 1.0,
        worldResp: 0,
        socialResp: 0,
        responsiveness: 0,
        empowerment: 0,
        agencyDeficit: 0,
        vPref: P.cruiseSpeed,
        worldErr: 0,
        freeEnergy: 0,
        maskGap: 0,
        piBms: P.piBms,
        eOut: P.eOut,
        piConformity: P.piConformity,
        igWeight: P.igWeight,
        g0: P.g0,
        ePref,
        sigmaSoc2: P.sigmaSoc2,
        piAuth: P.piAuth,
        piSelf: P.piSelf,
        c0: P.c0,
        vitality: N === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY,
        groupTag: null,
        overrides: {},
      });
    }

    this.applyPresetLayout(agents, P);
    return agents;
  }

  private applyPresetLayout(agents: Level1cAgentState[], P: Level1cParams): void {
    const placements = expandNamedLayout(P.presetLayout, agents.length);
    if (!placements) return;

    for (let i = 0; i < placements.length && i < agents.length; i++) {
      const a = agents[i]!;
      const pl = placements[i]!;
      a.x = pl.x;
      a.y = pl.y;
      a.vx = pl.vx;
      a.vy = pl.vy;
      a.bx = pl.bx;
      a.by = pl.by;
      a.b0x = pl.bx;
      a.b0y = pl.by;
      a.sx = pl.bx;
      a.sy = pl.by;
      if (pl.sigma2 !== undefined) a.sigma2 = pl.sigma2;
      if (pl.groupTag !== undefined) a.groupTag = pl.groupTag;
      if (pl.overrides) {
        Object.assign(a, pl.overrides);
        if (pl.pinOverrides) {
          a.overrides = { ...(pl.overrides as Partial<Level1cAgentOverrides>) };
        }
      }
      if (pl.syncGateFromG0 && pl.overrides?.g0 !== undefined) {
        a.gateLogit = clamp(logit(pl.overrides.g0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
        a.gate = sigmoid(a.gateLogit);
      } else if (pl.gateLogit !== undefined) {
        a.gateLogit = clamp(pl.gateLogit, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
        a.gate = sigmoid(a.gateLogit);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Live Configuration, Term Ablation & Counterfactual `commCut`
  // -------------------------------------------------------------------------

  public configureAgent(id: number, patch: Partial<Level1cAgentState>): void {
    const a = this.state.agents[id];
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

  public setCommCut(cut: boolean): void {
    const wasCut = this.state.params.commCut;
    this.state.params = { ...this.state.params, commCut: cut };
    if (this.state.channel) {
      this.state.channel.setCommCut(cut);
      if (!cut && wasCut) {
        this.reinitTrustFromState();
      }
    }
    if (this.state.sparseChannel) {
      this.state.sparseChannel.setCommCut(cut);
      if (!cut && wasCut) {
        this.reinitTrustFromState();
      }
    }
    this.updateGeometryAndFieldState();
  }

  public setTermEnabled(termId: string, enabled: boolean): void {
    if (enabled) {
      this.energy.enable(termId);
    } else {
      this.energy.disable(termId);
    }
  }

  /**
   * Apply a live in-place parameter update without resetting agent positions or beliefs
   * (except when `nAgents` changes, which callers handle via model reconstruction).
   */
  public setParamsInPlace(patch: Partial<Level1cParams>): void {
    const prev = this.state.params;
    const next: Level1cParams = { ...prev, ...patch };
    this.state.params = next;

    // Sync per-agent parameters when modified explicitly (respecting custom per-agent overrides)
    for (const a of this.state.agents) {
      if (patch.piBms !== undefined && a.overrides.piBms === undefined) a.piBms = next.piBms;
      if (patch.eOut !== undefined && a.overrides.eOut === undefined) a.eOut = next.eOut;
      if (patch.piConformity !== undefined && a.overrides.piConformity === undefined)
        a.piConformity = next.piConformity;
      if (patch.igWeight !== undefined && a.overrides.igWeight === undefined)
        a.igWeight = next.igWeight;
      if (patch.g0 !== undefined && a.overrides.g0 === undefined) a.g0 = next.g0;
      if (patch.sigmaSoc2 !== undefined && a.overrides.sigmaSoc2 === undefined)
        a.sigmaSoc2 = next.sigmaSoc2;
      if (patch.piAuth !== undefined && a.overrides.piAuth === undefined) a.piAuth = next.piAuth;
      if (patch.piSelf !== undefined && a.overrides.piSelf === undefined) a.piSelf = next.piSelf;
      if (patch.c0 !== undefined && a.overrides.c0 === undefined) a.c0 = next.c0;
      if (patch.ePref !== undefined && a.overrides.ePref === undefined) a.ePref = next.ePref;
    }

    if (this.state.channel) {
      this.state.channel.senseRadius = next.senseRadius;
      this.state.channel.igWeight = next.igWeight;
      this.state.channel.sigmaSoc2 = next.sigmaSoc2;
    }
    if (this.state.sparseChannel) {
      const rSocialCut = Math.max(0.24, next.senseRadius * 2.2);
      const rOccCut = Math.max(0.32, next.worldRadius * 2.2);
      this.state.sparseChannel.cutoffRadius = rSocialCut;
      this.state.sparseChannel.igWeight = next.igWeight;
      this.state.sparseChannel.sigmaSoc2 = next.sigmaSoc2;
      if (
        patch.senseRadius !== undefined ||
        patch.worldRadius !== undefined ||
        patch.arenaRadius !== undefined
      ) {
        this.state.socialKernel = wendlandC2Kernel(rSocialCut);
        this.state.occKernel = wendlandC2Kernel(rOccCut);
        this.state.spatialIndex = new SpatialIndex2D({
          cellSize: Math.max(rSocialCut, rOccCut),
          initialCapacity: this.state.agents.length,
          halfExtent: Math.max(next.arenaRadius * 1.2, 1.2),
        });
      }
    }

    if (
      patch.terrainMode !== undefined ||
      patch.lambdaBase !== undefined ||
      patch.lambdaLow !== undefined ||
      patch.lambdaHigh !== undefined ||
      patch.arenaRadius !== undefined ||
      patch.envAmp !== undefined ||
      patch.envGrainMode !== undefined ||
      patch.envGrainAngle !== undefined
    ) {
      this.syncFieldTerrainAndEnv();
    }

    if (patch.commCut !== undefined && patch.commCut !== prev.commCut) {
      this.setCommCut(patch.commCut);
      return;
    }

    if (patch.needsEnabled !== undefined && Boolean(patch.needsEnabled) !== Boolean(prev.needsEnabled)) {
      if (next.needsEnabled) {
        this.state.resourceSites = createInitialResourceSites(next.arenaRadius);
        const initVit =
          this.state.agents.length === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY;
        for (const a of this.state.agents) {
          a.vitality = initVit;
        }
      }
    } else if (patch.arenaRadius !== undefined && next.needsEnabled) {
      this.state.resourceSites = createInitialResourceSites(next.arenaRadius);
    }

    this.updateGeometryAndFieldState();
  }

  public syncFieldEnvOnly(): void {
    const fld = this.state.field;
    const P = this.state.params;
    const t = this.state.time;
    const invScale = BASE_ARENA_R / Math.max(0.25, P.arenaRadius);
    const baseAngle = P.envGrainAngle + P.envDriftSpeed * t;
    const amp = P.envAmp;
    const smooth = P.envGrainMode === "smooth_field";
    const p1 = this.state.grainPhase1;
    const p2 = this.state.grainPhase2;
    const p3 = this.state.grainPhase3;
    const cellX = fld.cellX;
    const cellY = fld.cellY;
    const envX = fld.envX;
    const envY = fld.envY;
    if (!smooth) {
      const ex = amp * Math.cos(baseAngle);
      const ey = amp * Math.sin(baseAngle);
      envX.fill(ex);
      envY.fill(ey);
      return;
    }
    for (let g = 0; g < fld.cellCount; g++) {
      const sx = cellX[g]! * invScale;
      const sy = cellY[g]! * invScale;
      const ang =
        baseAngle +
        0.85 * Math.sin(1.35 * sx + p1) * Math.cos(1.15 * sy + p2) +
        0.55 * Math.cos(1.1 * sx - 1.45 * sy + p3);
      envX[g] = amp * Math.cos(ang);
      envY[g] = amp * Math.sin(ang);
    }
  }

  public syncFieldTerrainAndEnv(): void {
    const fld = this.state.field;
    const P = this.state.params;
    const t = this.state.time;
    for (let g = 0; g < fld.cellCount; g++) {
      const cx = fld.cellX[g]!;
      const cy = fld.cellY[g]!;
      fld.lambda[g] = level1cLambdaAt(P, cx, cy);
      const [ex, ey] = level1cEnvBaselineAt(
        P,
        cx,
        cy,
        t,
        this.state.grainPhase1,
        this.state.grainPhase2,
        this.state.grainPhase3,
      );
      fld.envX[g] = ex;
      fld.envY[g] = ey;
    }
  }

  public reinitTrustFromState(): void {
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;

    if (!this.state.sparseMode) {
      const ch = this.state.channel!;
      const ell = this.state.ell!;
      for (let i = 0; i < n; i++) {
        const a = agents[i]!;
        for (let j = 0; j < n; j++) {
          const idx = i * n + j;
          if (i === j) {
            ell[idx] = 0;
            ch.weights[idx] = 0;
            continue;
          }
          if (P.commCut) {
            ell[idx] = -12;
            ch.weights[idx] = 0;
            continue;
          }
          const b = agents[j]!;
          const K = ch.spatialKernel(a.x - b.x, a.y - b.y);
          const errB = 0.5 * a.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
          const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
          const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
          const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
          const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
          ell[idx] = ell0;
          ch.weights[idx] = sigmoid(ell0);
        }
      }
      return;
    }

    // Sparse mode initialization
    this.syncFlatAgentArrays();
    const idx = this.state.spatialIndex!;
    const sp = this.state.sparseChannel!;
    const kernel = this.state.socialKernel!;
    idx.rebuild(this.state.posX, this.state.posY, n);
    sp.clear();
    if (P.commCut) return;

    sp.syncNeighborsFromIndex(idx, this.state.posX, this.state.posY, this.state.sig2Arr, kernel.cutoffRadius);
    const cap = sp.slotCapacity;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const base = i * cap;
      for (let s = 0; s < cap; s++) {
        const slotIdx = base + s;
        const j = sp.slotPeer[slotIdx]!;
        if (j === -1) continue;
        const b = agents[j]!;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const K = kernel.eval(dx * dx + dy * dy);
        const errB = 0.5 * a.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
        const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
        const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
        const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
        sp.setSlotLogit(slotIdx, ell0);
      }
    }
  }

  private syncFlatAgentArrays(): void {
    const agents = this.state.agents;
    const n = agents.length;
    const px = this.state.posX;
    const py = this.state.posY;
    const sg = this.state.sig2Arr;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      px[i] = a.x;
      py[i] = a.y;
      sg[i] = a.sigma2;
    }
  }

  // -------------------------------------------------------------------------
  // Quasistatic Geometry, Grid Work-Capacity & Empowerment State Update
  // -------------------------------------------------------------------------

  public updateGeometryAndFieldState(skipRespPass = false): void {
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    const fld = this.state.field;
    const wA = level1cCellAreaWeight(fld);
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    const invZ0 = 1 / Z0;

    if (this.state.sparseMode) {
      this.syncFlatAgentArrays();
      const idx = this.state.spatialIndex!;
      idx.rebuild(this.state.posX, this.state.posY, n);
      if (!P.commCut) {
        this.state.sparseChannel!.syncNeighborsFromIndex(
          idx,
          this.state.posX,
          this.state.posY,
          this.state.sig2Arr,
          this.state.socialKernel!.cutoffRadius,
        );
      }
    }

    // 1. Differentiable 8-ray horizon transmittance (+ spatial derivatives cached once per step),
    // symmetric social kernel table pairK, A_aim, P_{bel}, and zero-constant J_auth
    if (!this.state.sparseMode && this.pairK) {
      const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
      const pk = this.pairK;
      for (let i = 0; i < n; i++) {
        const ai = agents[i]!;
        const rowI = i * n;
        pk[rowI + i] = 0;
        for (let j = i + 1; j < n; j++) {
          const aj = agents[j]!;
          const dx = ai.x - aj.x;
          const dy = ai.y - aj.y;
          const k = Math.exp(-(dx * dx + dy * dy) * inv2rs2);
          pk[rowI + j] = k;
          pk[j * n + i] = k;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(
        this.state,
        i,
        true,
      );
      this.dGeomDx[i] = dGeomExpDx;
      this.dGeomDy[i] = dGeomExpDy;
      let sumKW = 0;
      if (!P.commCut) {
        if (!this.state.sparseMode) {
          const ch = this.state.channel!;
          const pk = this.pairK!;
          const rowOff = i * n;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            sumKW += pk[rowOff + j]! * ch.weights[rowOff + j]!;
          }
        } else {
          const sp = this.state.sparseChannel!;
          const kernel = this.state.socialKernel!;
          const cap = sp.slotCapacity;
          const base = i * cap;
          for (let s = 0; s < cap; s++) {
            const slotIdx = base + s;
            const j = sp.slotPeer[slotIdx]!;
            if (j === -1) continue;
            const b = agents[j]!;
            const dx = a.x - b.x;
            const dy = a.y - b.y;
            const d2 = dx * dx + dy * dy;
            if (d2 < kernel.cutoffRadius2) {
              sumKW += kernel.eval(d2) * sp.slotW[slotIdx]!;
            }
          }
        }
      }
      a.geomExposure = geomExp;
      a.effExposure = geomExp * a.gate;
      a.actionAim = 1 / (1 + a.sigma2 / SIGMA_REF2);
      a.totalBeliefPrec = Math.max(
        1e-4,
        a.piSelf + P.piWorld * a.effExposure + (a.piBms * invZ0) * sumKW,
      );
      const speechPrec = a.piAuth + (a.piConformity * invZ0) * sumKW;
      a.authJacobian = speechPrec > 1e-8 ? a.piAuth / speechPrec : 1.0;
      const needsActive = Boolean(P.needsEnabled);
      const urgency = needsActive ? clamp(1 - a.vitality, 0, 1) : 0;
      const mobLift = needsActive ? P.cruiseSpeed * a.actionAim * (0.28 + 0.72 * urgency) : 0;
      a.vPref = Math.max(P.cruiseSpeed * a.actionAim * a.authJacobian, mobLift);
    }

    // 2. Pure linear grid work capacity C_g = sum_k c_{kg} and enacted expression flux S_g
    // Uses exact separable 1D Gaussian (wx[gx] * wy[gy]) in sparse mode (6.5x fewer Math.exp calls).
    fld.gridC.fill(0);
    this.gridSx.fill(0);
    this.gridSy.fill(0);
    const nCells = fld.cellCount;
    const gridN = fld.gridN;
    const halfExt = fld.halfExtent;
    const delta = fld.delta;
    const invDelta = 1 / delta;
    const stencilCells = Math.ceil((3.2 * P.worldRadius) * invDelta);
    const gWx = this.gaussWx;
    const gWy = this.gaussWy;

    for (let k = 0; k < n; k++) {
      const ak = agents[k]!;
      const baseC = P.etaW * ak.effExposure * ak.actionAim;
      this.state.agentRefX[k] = ak.x;
      this.state.agentRefY[k] = ak.y;
      this.state.agentRefBaseC[k] = baseC;
      if (baseC <= 1e-12) continue;

      if (!this.state.sparseMode) {
        for (let g = 0; g < nCells; g++) {
          const dx = ak.x - fld.cellX[g]!;
          const dy = ak.y - fld.cellY[g]!;
          const ckg = baseC * Math.exp(-(dx * dx + dy * dy) * inv2rw2);
          fld.gridC[g] = fld.gridC[g]! + ckg;
          this.gridSx[g] = this.gridSx[g]! + ckg * ak.sx;
          this.gridSy[g] = this.gridSy[g]! + ckg * ak.sy;
        }
      } else {
        const cxIdx = Math.floor((ak.x + halfExt) * invDelta);
        const cyIdx = Math.floor((ak.y + halfExt) * invDelta);
        const x0 = Math.max(0, cxIdx - stencilCells);
        const x1 = Math.min(gridN - 1, cxIdx + stencilCells);
        const y0 = Math.max(0, cyIdx - stencilCells);
        const y1 = Math.min(gridN - 1, cyIdx + stencilCells);
        for (let gx = x0; gx <= x1; gx++) {
          const dx = ak.x - (-halfExt + (gx + 0.5) * delta);
          gWx[gx] = Math.exp(-dx * dx * inv2rw2);
        }
        for (let gy = y0; gy <= y1; gy++) {
          const dy = ak.y - (-halfExt + (gy + 0.5) * delta);
          gWy[gy] = baseC * Math.exp(-dy * dy * inv2rw2);
        }
        const sxk = ak.sx;
        const syk = ak.sy;
        for (let gy = y0; gy <= y1; gy++) {
          const row = gy * gridN;
          const wy = gWy[gy]!;
          for (let gx = x0; gx <= x1; gx++) {
            const g = row + gx;
            const ckg = wy * gWx[gx]!;
            fld.gridC[g] = fld.gridC[g]! + ckg;
            this.gridSx[g] = this.gridSx[g]! + ckg * sxk;
            this.gridSy[g] = this.gridSy[g]! + ckg * syk;
          }
        }
      }
    }

    if (skipRespPass) return;

    // 3. Exact R_world, R_social, empowerment E_i, and zero-constant mobilization vPref
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const baseCi = this.state.agentRefBaseC[i]!;
      let rwSum = 0;

      if (!this.state.sparseMode) {
        for (let g = 0; g < nCells; g++) {
          const dx = a.x - fld.cellX[g]!;
          const dy = a.y - fld.cellY[g]!;
          const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
          const cig = baseCi * kw;
          const cOther = Math.max(0, fld.gridC[g]! - cig);
          const cg = cOther + cig;
          const lam = fld.lambda[g]!;
          const denAll = lam + cg;
          const denOther = lam + cOther;
          if (denAll > 1e-12 && denOther > 1e-12) {
            const alphaAll = cg / denAll;
            const alphaOther = cOther / denOther;
            const dPhi = ((lam * lam * cig) / (denAll * denOther)) * (alphaAll + alphaOther);
            rwSum += wA * dPhi;
          }
        }
      } else {
        const cxIdx = Math.floor((a.x + halfExt) * invDelta);
        const cyIdx = Math.floor((a.y + halfExt) * invDelta);
        const x0 = Math.max(0, cxIdx - stencilCells);
        const x1 = Math.min(gridN - 1, cxIdx + stencilCells);
        const y0 = Math.max(0, cyIdx - stencilCells);
        const y1 = Math.min(gridN - 1, cyIdx + stencilCells);
        for (let gy = y0; gy <= y1; gy++) {
          const row = gy * gridN;
          for (let gx = x0; gx <= x1; gx++) {
            const g = row + gx;
            const dx = a.x - fld.cellX[g]!;
            const dy = a.y - fld.cellY[g]!;
            const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
            const cig = baseCi * kw;
            const cOther = Math.max(0, fld.gridC[g]! - cig);
            const cg = cOther + cig;
            const lam = fld.lambda[g]!;
            const denAll = lam + cg;
            const denOther = lam + cOther;
            if (denAll > 1e-12 && denOther > 1e-12) {
              const alphaAll = cg / denAll;
              const alphaOther = cOther / denOther;
              const dPhi = ((lam * lam * cig) / (denAll * denOther)) * (alphaAll + alphaOther);
              rwSum += wA * dPhi;
            }
          }
        }
      }
      a.worldResp = P.gammaW * rwSum;

      let rsSum = 0;
      if (!P.commCut) {
        if (!this.state.sparseMode) {
          const ch = this.state.channel!;
          const pk = this.pairK!;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = agents[j]!;
            const K = pk[i * n + j]!;
            const wji = ch.weights[j * n + i]!;
            const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
            rsSum += ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
          }
        } else {
          const idx = this.state.spatialIndex!;
          const kernel = this.state.socialKernel!;
          const sp = this.state.sparseChannel!;
          idx.forEachNeighbor(i, this.state.posX, this.state.posY, kernel.cutoffRadius, (j, _dx, _dy, d2) => {
            const K = kernel.eval(d2);
            if (K <= 0) return;
            const wji = sp.lookupWeight(j, i, 0);
            if (wji <= 0) return;
            const b = agents[j]!;
            const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
            rsSum += ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
          });
        }
      }

      a.socialResp = rsSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * a.socialResp);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);
      a.vPref = P.cruiseSpeed * a.actionAim * a.authJacobian;
    }
  }

  // -------------------------------------------------------------------------
  // Time Stepping (Exact Pass-1 Dense for N <= 120, Tier-1 Sparse for N > 120)
  // -------------------------------------------------------------------------

  public step(dt: number): void {
    const safeDt = Math.max(0, Math.min(dt, 0.05));
    if (safeDt <= 0) return;

    if (!this.loopEnabled) {
      this.integrateDriftSubstep(safeDt);
      return;
    }

    if (!this.state.sparseMode) {
      const substeps = safeDt > 0.025 ? Math.ceil(safeDt / 0.02) : 1;
      const h = safeDt / substeps;
      for (let s = 0; s < substeps; s++) {
        this.integrateDenseSubstep(h);
      }
    } else {
      this.integrateSparseStep(Math.min(safeDt, 0.035));
    }
  }

  private integrateDriftSubstep(dt: number): void {
    this.state.time += dt;
    this.state.stepCount += 1;
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      let vx = a.vx * 0.96 + (this.rng() - 0.5) * 0.25 * dt * 8;
      let vy = a.vy * 0.96 + (this.rng() - 0.5) * 0.25 * dt * 8;
      // Preserve T1 solid-body exclusion even when Active Inference loop is OFF
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = agents[j]!;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d = Math.hypot(dx, dy);
        if (d < P.bodyRadius && d > 1e-8) {
          const push = (BODY_K * (P.bodyRadius - d)) / d;
          vx += dt * P.mobilityX * push * dx;
          vy += dt * P.mobilityX * push * dy;
        }
      }
      a.vx = clamp(vx, -0.35, 0.35);
      a.vy = clamp(vy, -0.35, 0.35);
      a.x += dt * a.vx;
      a.y += dt * a.vy;
      const r = Math.hypot(a.x, a.y);
      if (r > P.arenaRadius && r > 1e-8) {
        const pull = (r - P.arenaRadius) / r;
        a.x -= 0.4 * pull * a.x;
        a.y -= 0.4 * pull * a.y;
      }
      if (this.draggedConfidence && this.draggedConfidence.ids.has(i)) {
        a.sigma2 = clamp(this.draggedConfidence.sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      } else if (a.pinnedSigma2 !== null) {
        a.sigma2 = clamp(a.pinnedSigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      }
    }
    this.updateGeometryAndFieldState();
  }

  private syncAndStepNeedsSites(dt: number): void {
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    while (this.siteSamples.length < n) {
      this.siteSamples.push({ x: 0, y: 0, work: 0 });
    }
    this.siteSamples.length = n;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const sample = this.siteSamples[i]!;
      sample.x = a.x;
      sample.y = a.y;
      sample.work = 0.4 + 0.6 * a.actionAim;
    }
    if (this.state.resourceSites.length === 0) {
      this.state.resourceSites = createInitialResourceSites(P.arenaRadius);
    }
    stepResourceSites(this.state.resourceSites, this.siteSamples, dt, P.etaW, P.arenaRadius);
  }

  private readonly needsScores = new Float64Array(6);

  private evalNeedsAgentStep(a: Level1cAgentState, dt: number, cruiseSpeed: number): void {
    const sites = this.state.resourceSites;
    const siteCount = Math.min(6, sites.length);
    const invArenaR = 1 / Math.max(0.6, this.state.params.arenaRadius);
    const urgency = clamp(1 - a.vitality, 0, 1);
    const dg = -(0.45 + 1.55 * urgency);
    let dxAdd = 0;
    let dyAdd = 0;
    let intake = 0;
    let maxScore = -1e9;

    // Pass 1: Expected Free Energy policy log-odds over discrete sites + site harvest
    for (let sIdx = 0; sIdx < siteCount; sIdx++) {
      const s = sites[sIdx]!;
      const dx = a.x - s.x;
      const dy = a.y - s.y;
      const d2 = dx * dx + dy * dy;
      const d = Math.sqrt(d2);
      const eFrac = clamp(s.energy / Math.max(0.1, s.maxEnergy), 0, 1);
      const feas =
        s.kind === 0 ? 1.05 : 0.25 + 1.25 * s.lastYield + 0.45 * clamp(a.socialResp, 0, 1);
      const reward = (s.kind === 0 ? 1.0 : 1.35) * eFrac * feas;
      const score = reward - 0.85 * (d * invArenaR);
      this.needsScores[sIdx] = score;
      if (score > maxScore) maxScore = score;

      if (d < s.radius && s.energy > 0.02) {
        const falloff = 1 - d / s.radius;
        const gainRate = s.kind === 0 ? 0.34 : 0.46;
        intake += gainRate * s.lastYield * (0.55 + 0.45 * falloff) * (0.4 + 0.6 * a.actionAim);
      }
    }

    // Pass 2: Log-sum-exp softmax weights and unit-normalized foraging pull
    let sumW = 0;
    let pullX = 0;
    let pullY = 0;
    for (let sIdx = 0; sIdx < siteCount; sIdx++) {
      const s = sites[sIdx]!;
      const w = Math.exp(clamp(4.5 * (this.needsScores[sIdx]! - maxScore), -20, 0));
      sumW += w;
      const dx = a.x - s.x;
      const dy = a.y - s.y;
      const invD = 1 / Math.hypot(dx, dy, 0.06);
      pullX += w * dx * invD;
      pullY += w * dy * invD;
    }
    if (sumW > 1e-6) {
      const pullMag = (0.85 + 2.5 * urgency) / sumW;
      dxAdd = pullMag * pullX;
      dyAdd = pullMag * pullY;
    }

    const speedFrac = Math.hypot(a.vx, a.vy) / Math.max(0.08, cruiseSpeed);
    const drain = 0.02 + 0.014 * Math.min(2.0, speedFrac);
    this.needsStepScratch.dg = dg;
    this.needsStepScratch.dx = dxAdd;
    this.needsStepScratch.dy = dyAdd;
    this.needsStepScratch.vitality = clamp(a.vitality + dt * (intake - drain), 0.04, 1.0);
  }

  private integrateDenseSubstep(dt: number): void {
    this.state.time += dt;
    this.state.stepCount += 1;
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    const fld = this.state.field;
    const ch = this.state.channel!;
    const ell = this.state.ell!;
    const nEll = this.nEll!;
    const pk = this.pairK!;

    if (P.envDriftSpeed !== 0) {
      this.syncFieldEnvOnly();
    }
    this.updateGeometryAndFieldState(true);
    if (P.needsEnabled) {
      this.syncAndStepNeedsSites(dt);
    }

    // Fused exact single-pass dense gradient + VFE evaluation (identical math & term toggles
    // to `this.energy.grad()` / `this.energy.eval()`, avoiding 5x redundant occlusion & grid loops).
    const useBms = !P.commCut && !this.energy.isDisabled("social_belief_bms");
    const useConf = !P.commCut && !this.energy.isDisabled("social_conformity");
    const useGateKl = !this.energy.isDisabled("sensory_gate_kl");
    const useAgency = !this.energy.isDisabled("agency_empowerment") && P.kappaE > 0;
    const useSpeed = !this.energy.isDisabled("kinetic_self_propulsion");
    const useAuth = !this.energy.isDisabled("authenticity_cost");
    const useWorld = !this.energy.isDisabled("world_likelihood");
    const useBounds = !this.energy.isDisabled("body_space_arena");
    const useIdentity = !this.energy.isDisabled("identity_anchor");
    const useRing = !this.energy.isDisabled("conviction_ring") && P.kRing > 0;
    const useBinary = !this.energy.isDisabled("binary_worldview") && P.gBinary > 0;

    const invZ0 = 1 / Z0;
    const wA = level1cCellAreaWeight(fld);
    const invRw2 = 1 / (P.worldRadius * P.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    const spaceR = effectiveSpaceRadius(P.bodyRadius);
    const nCells = fld.cellCount;
    const cellX = fld.cellX;
    const cellY = fld.cellY;
    const gridZx = fld.zx;
    const gridZy = fld.zy;
    const gridC = fld.gridC;
    const gridLam = fld.lambda;
    const dFdW = this.gradBuf.dFdW;

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      const geomExp = a.geomExposure;
      const dGeomExpDx = this.dGeomDx[i]!;
      const dGeomExpDy = this.dGeomDy[i]!;

      let totalF = 0;
      let dFdbx = 0;
      let dFdby = 0;
      let dFdsx = 0;
      let dFdsy = 0;
      let dFdx = 0;
      let dFdy = 0;
      let dFdvx = 0;
      let dFdvy = 0;
      let dFdg = 0;

      if (useIdentity) {
        const dx = a.bx - a.b0x;
        const dy = a.by - a.b0y;
        totalF += 0.5 * a.piSelf * (dx * dx + dy * dy);
        dFdbx += a.piSelf * dx;
        dFdby += a.piSelf * dy;
      }
      if (useAuth) {
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        totalF += 0.5 * a.piAuth * (dx * dx + dy * dy);
        dFdsx += a.piAuth * dx;
        dFdsy += a.piAuth * dy;
        dFdbx -= a.piAuth * dx;
        dFdby -= a.piAuth * dy;
      }
      if (useRing) {
        const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
        totalF += 0.25 * P.kRing * diff * diff;
        dFdbx += P.kRing * diff * a.bx;
        dFdby += P.kRing * diff * a.by;
      }
      if (useBinary) {
        totalF +=
          P.gBinary *
          (0.5 * a.bx * a.bx - (BIN_M / BIN_K) * logCosh(BIN_K * a.bx) + 0.75 * a.by * a.by);
        dFdbx += P.gBinary * (a.bx - BIN_M * Math.tanh(BIN_K * a.bx));
        dFdby += P.gBinary * 1.5 * a.by;
      }
      if (useSpeed) {
        const vDiff = a.vx * a.vx + a.vy * a.vy - a.vPref * a.vPref;
        totalF += 0.25 * SPEED_WELL_K * vDiff * vDiff;
        dFdvx += SPEED_WELL_K * vDiff * a.vx;
        dFdvy += SPEED_WELL_K * vDiff * a.vy;
      }
      if (useGateKl) {
        const g0i = clamp(a.g0, 0.04, 0.96);
        totalF += P.kappaG * bernoulliKLProb(gVal, g0i);
        dFdg += P.kappaG * dBernoulliKLProbDw(gVal, g0i);
      }

      // Single fused pass over all grid cells for world_likelihood + agency_empowerment + worldErr
      let worldErr = 0;
      let wGradBx = 0;
      let wGradBy = 0;
      let wGradX = 0;
      let wGradY = 0;
      let rWorldSum = 0;
      let dRWorldSumDg = 0;
      let dRWorldSumDx = 0;
      let dRWorldSumDy = 0;
      const rwPrefactor = P.etaW * a.actionAim;
      const baseCi = rwPrefactor * geomExp * gVal;
      for (let gIdx = 0; gIdx < nCells; gIdx++) {
        const dx = a.x - cellX[gIdx]!;
        const dy = a.y - cellY[gIdx]!;
        const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
        const wK = wA * kw;

        const ex = a.bx - gridZx[gIdx]!;
        const ey = a.by - gridZy[gIdx]!;
        const e2 = ex * ex + ey * ey;
        worldErr += wK * e2;
        if (useWorld) {
          wGradBx += wK * ex;
          wGradBy += wK * ey;
          wGradX += wK * e2 * dx;
          wGradY += wK * e2 * dy;
        }
        const cig = baseCi * kw;
        const cOther = Math.max(0, gridC[gIdx]! - cig);
        const cg = cOther + cig;
        const lam = gridLam[gIdx]!;
        const denAll = lam + cg;
        const denOther = lam + cOther;
        if (denAll > 1e-12 && denOther > 1e-12) {
          const invDenAll = 1 / denAll;
          const alphaAll = cg * invDenAll;
          const alphaOther = cOther / denOther;
          const dPhi = ((lam * lam * cig * invDenAll) / denOther) * (alphaAll + alphaOther);
          rWorldSum += wA * dPhi;
          if (useAgency) {
            const dfDc = 2 * lam * lam * cg * invDenAll * invDenAll * invDenAll;
            dRWorldSumDg += wA * dfDc * (rwPrefactor * geomExp * kw);
            dRWorldSumDx +=
              wA * dfDc * (rwPrefactor * gVal * kw * (dGeomExpDx - geomExp * dx * invRw2));
            dRWorldSumDy +=
              wA * dfDc * (rwPrefactor * gVal * kw * (dGeomExpDy - geomExp * dy * invRw2));
          }
        }
      }
      a.worldErr = worldErr;

      let patchSurprise = 0;
      if (P.patchActive) {
        const dxP = a.x - P.patchX;
        const dyP = a.y - P.patchY;
        const d2P = dxP * dxP + dyP * dyP;
        const invRp2 = 1 / (P.patchRadius * P.patchRadius);
        const kP = Math.exp(-0.5 * d2P * invRp2);
        const piP = P.patchStrength * kP;
        const dbxP = a.bx - P.patchBx;
        const dbyP = a.by - P.patchBy;
        const errSqP = dbxP * dbxP + dbyP * dbyP;
        patchSurprise = piP * errSqP;
        if (useWorld) {
          const errP = 0.5 * errSqP;
          totalF += piP * errP;
          dFdbx += piP * dbxP;
          dFdby += piP * dbyP;
          dFdx += -piP * errP * dxP * invRp2;
          dFdy += -piP * errP * dyP * invRp2;
        }
      }

      if (useWorld) {
        const piWorldEff = P.piWorld * geomExp * gVal;
        totalF += 0.5 * piWorldEff * worldErr;
        dFdbx += piWorldEff * wGradBx;
        dFdby += piWorldEff * wGradBy;
        dFdx += -0.5 * piWorldEff * invRw2 * wGradX + 0.5 * P.piWorld * gVal * worldErr * dGeomExpDx;
        dFdy += -0.5 * piWorldEff * invRw2 * wGradY + 0.5 * P.piWorld * gVal * worldErr * dGeomExpDy;
        dFdg += 0.5 * P.piWorld * geomExp * worldErr;
      }

      // Single fused pass over all peers for social_belief_bms + social_conformity + agency rSoc + body_space + sumKWSurprise
      const rowOff = i * n;
      const agentUseConf = useConf && a.piConformity > 0;
      let rSocSum = 0;
      let dRSocDx = 0;
      let dRSocDy = 0;
      let sumKWSurprise = 0;

      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = agents[j]!;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const K = pk[rowOff + j]!;
        let dW = 0;

        if (!P.commCut) {
          const w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
          const dbx = a.bx - b.sx;
          const dby = a.by - b.sy;
          const db2 = dbx * dbx + dby * dby;
          sumKWSurprise += K * w * db2;

          if (useBms) {
            const dvx = a.vx - b.vx;
            const dvy = a.vy - b.vy;
            const errB = 0.5 * a.piBms * db2;
            const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
            const eIn = errB + errV - a.c0;
            const expNegErrB = welschWeight(errB);
            const psi = 1 - expNegErrB;
            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);

            const pairE = w * eIn + (1 - w) * a.eOut * psi;
            totalF += invZ0 * (K * pairE + bernoulliKL(w, ellPrior));

            const bWeight = w + (1 - w) * a.eOut * expNegErrB;
            dFdbx += invZ0 * K * bWeight * a.piBms * dbx;
            dFdby += invZ0 * K * bWeight * a.piBms * dby;
            dFdvx += invZ0 * K * w * P.velAlign * dvx;
            dFdvy += invZ0 * K * w * P.velAlign * dvy;

            const dK = -invZ0 * K * invRs2 * pairE;
            dFdx += dK * dx;
            dFdy += dK * dy;
            dW += invZ0 * (K * (eIn - a.eOut * psi) + bernoulliKLGrad(w, ellPrior));
          }

          if (agentUseConf) {
            const dsx = a.sx - b.sx;
            const dsy = a.sy - b.sy;
            const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
            totalF += invZ0 * K * w * errS;
            dFdsx += invZ0 * K * w * a.piConformity * dsx;
            dFdsy += invZ0 * K * w * a.piConformity * dsy;
            const dK = -invZ0 * K * invRs2 * w * errS;
            dFdx += dK * dx;
            dFdy += dK * dy;
            dW += invZ0 * K * errS;
          }

          const wji = ch.weights[j * n + i]!;
          const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
          const h = ((b.piBms * invZ0) * K * wji * respJI) / b.totalBeliefPrec;
          rSocSum += h;
          if (useAgency) {
            dRSocDx += -invRs2 * h * dx;
            dRSocDy += -invRs2 * h * dy;
          }
        }
        dFdW[j] = dW;

        if (useBounds) {
          const d2 = dx * dx + dy * dy;
          if (d2 < spaceR * spaceR) {
            const d = Math.sqrt(d2);
            const spPen = spaceR - d;
            totalF += 0.5 * SPACE_K * spPen * spPen;
            if (d > 1e-8) {
              const fs = -(SPACE_K * spPen) / d;
              dFdx += fs * dx;
              dFdy += fs * dy;
            }
            if (d < P.bodyRadius) {
              const pen = P.bodyRadius - d;
              totalF += 0.5 * BODY_K * pen * pen;
              if (d > 1e-8) {
                const fb = -(BODY_K * pen) / d;
                dFdx += fb * dx;
                dFdy += fb * dy;
              }
            }
          }
        }
      }

      a.worldResp = P.gammaW * rWorldSum;
      a.socialResp = rSocSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * rSocSum);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);

      if (useAgency) {
        const rTotal = a.responsiveness;
        const def = a.agencyDeficit;
        totalF += 0.5 * P.kappaE * def * def;
        if (def > 0) {
          const dFdu = -P.kappaE * def * a.actionAim * (1 - rTotal * rTotal);
          dFdg += dFdu * (P.gammaW * dRWorldSumDg);
          dFdx += dFdu * (P.gammaW * dRWorldSumDx + P.wSoc * dRSocDx);
          dFdy += dFdu * (P.gammaW * dRWorldSumDy + P.wSoc * dRSocDy);
        }
      }

      if (useBounds) {
        const rArena = Math.hypot(a.x, a.y);
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          const ov = rArena - P.arenaRadius;
          totalF += 0.5 * ARENA_K * ov * ov;
          const f = (ARENA_K * ov) / rArena;
          dFdx += f * a.x;
          dFdy += f * a.y;
        }
        const bMag = Math.hypot(a.bx, a.by);
        if (bMag > BELIEF_BOUND_R && bMag > 1e-9) {
          const ov = bMag - BELIEF_BOUND_R;
          totalF += 0.5 * BELIEF_BOUND_K * ov * ov;
          const f = (BELIEF_BOUND_K * ov) / bMag;
          dFdbx += f * a.bx;
          dFdby += f * a.by;
        }
      }

      a.freeEnergy = totalF;

      if (P.needsEnabled) {
        this.evalNeedsAgentStep(a, dt, P.cruiseSpeed);
        dFdg += this.needsStepScratch.dg;
        dFdx += this.needsStepScratch.dx;
        dFdy += this.needsStepScratch.dy;
        this.nVitality[i] = this.needsStepScratch.vitality;
      }

      // 1. Perception: variance-scaled belief descent
      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * dFdbx + (this.rng() - 0.5) * dt * P.noiseB;
      let dbyStep = -dt * kRate * dFdby + (this.rng() - 0.5) * dt * P.noiseB;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext =
        this.pinnedBeliefId === i ? a.bx : clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext =
        this.pinnedBeliefId === i ? a.by : clamp(a.by + dbyStep, -1.2, 1.2);

      // 2. Slow personal identity anchor consolidation
      this.nB0x[i] =
        this.pinnedBeliefId === i ? a.b0x : a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] =
        this.pinnedBeliefId === i ? a.b0y : a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

      // 3. Active speech / enacted work expression
      let dsxStep = -dt * 1.6 * dFdsx;
      let dsyStep = -dt * 1.6 * dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      const sxNext = clamp(a.sx + dsxStep, -1.2, 1.2);
      const syNext = clamp(a.sy + dsyStep, -1.2, 1.2);

      // 4. Active sensory gate Fisher natural gradient dq_i/dt = -kappa_q * dF_i/dg_i
      const dq = clamp(-dt * P.kappaQ * dFdg, -0.35, 0.35);
      this.nGateLogit[i] = clamp(a.gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

      // 5. Generalized-coordinates spatial + velocity action
      let ax = -P.mobilityX * dFdx - 1.15 * dFdvx;
      let ay = -P.mobilityX * dFdy - 1.15 * dFdvy;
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

      // 6. Exact Fisher natural-gradient trust logit relaxation driven directly by dF/dW
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        if (P.commCut) {
          nEll[rowOff + j] = -12;
          continue;
        }
        const curEll = ell[rowOff + j]!;
        const targetEll = clamp(curEll - Z0 * dFdW[j]!, -6, 6);
        nEll[rowOff + j] = clamp(curEll + dt * 3.2 * (targetEll - curEll), -6, 6);
      }

      // 7. Reduced 3-Constant Laplace-Curvature Empirical-Bayes Posterior Variance sigma_i^2
      const piW = P.piWorld * a.effExposure;
      const socEnergy = (a.piBms / Z0) * sumKWSurprise;
      const vol =
        LEVEL1C_MIN_SIG2 + piW * (0.19 + 2.2 * worldErr) + 0.75 * socEnergy + patchSurprise;
      const targetSig2 = clamp(vol / a.totalBeliefPrec, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      if (this.draggedConfidence && this.draggedConfidence.ids.has(i)) {
        this.nSig2[i] = clamp(this.draggedConfidence.sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      } else if (a.pinnedSigma2 !== null) {
        this.nSig2[i] = clamp(a.pinnedSigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      } else {
        this.nSig2[i] = clamp(
          a.sigma2 + dt * 1.6 * (targetSig2 - a.sigma2),
          LEVEL1C_MIN_SIG2,
          LEVEL1C_MAX_SIG2,
        );
      }
    }

    // 8. Pure linear T1_WORLD_PHYSICS mutable world field step directly from already-splatted gridC/gridSx/gridSy
    for (let gIdx = 0; gIdx < nCells; gIdx++) {
      const lam = gridLam[gIdx]!;
      const rate = lam + gridC[gIdx]!;
      const invRate = rate > 1e-12 ? 1 / rate : 0;
      const eqX = (lam * fld.envX[gIdx]! + this.gridSx[gIdx]!) * invRate;
      const eqY = (lam * fld.envY[gIdx]! + this.gridSy[gIdx]!) * invRate;
      const decay = Math.exp(-rate * dt);
      gridZx[gIdx] = eqX + (gridZx[gIdx]! - eqX) * decay;
      gridZy[gIdx] = eqY + (gridZy[gIdx]! - eqY) * decay;
    }

    // 9. Commit all agent updates synchronously
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      a.x = this.nX[i]!;
      a.y = this.nY[i]!;
      a.vx = this.nVx[i]!;
      a.vy = this.nVy[i]!;
      a.bx = this.nBx[i]!;
      a.by = this.nBy[i]!;
      a.b0x = this.nB0x[i]!;
      a.b0y = this.nB0y[i]!;
      a.sx = this.nSx[i]!;
      a.sy = this.nSy[i]!;
      a.gateLogit = this.nGateLogit[i]!;
      a.gate = sigmoid(a.gateLogit);
      a.sigma2 = this.nSig2[i]!;
      a.maskGap = clamp(0.5 * Math.hypot(a.sx - a.bx, a.sy - a.by), 0, 1);
      if (P.needsEnabled) {
        a.vitality = this.nVitality[i]!;
      }

      const rowOff = i * n;
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        ell[rowOff + j] = nEll[rowOff + j]!;
        ch.weights[rowOff + j] = P.commCut ? 0 : sigmoid(ell[rowOff + j]!);
      }
    }
  }

  /**
   * Tier-1 O(N * k) spatial-hashed integration step for large interactive crowds (`N > 120`,
   * e.g. `crowd_1000_webgl2`) using `SpatialIndex2D` + `wendlandC2Kernel` + `SparseCouplingChannel`
   * while honoring live `commCut` and every live `CompositeFreeEnergy` term toggle.
   */
  private integrateSparseStep(dt: number): void {
    this.state.time += dt;
    this.state.stepCount += 1;
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    const fld = this.state.field;
    const sp = this.state.sparseChannel!;
    const idx = this.state.spatialIndex!;
    const socialK = this.state.socialKernel!;
    const kOut = this.state.kernelOut;

    if (P.envDriftSpeed !== 0) {
      this.syncFieldEnvOnly();
    }
    this.updateGeometryAndFieldState(true);
    if (P.needsEnabled) {
      this.syncAndStepNeedsSites(dt);
    }

    const useBms = !P.commCut && !this.energy.isDisabled("social_belief_bms");
    const useConf = !P.commCut && !this.energy.isDisabled("social_conformity");
    const useGateKl = !this.energy.isDisabled("sensory_gate_kl");
    const useAgency = !this.energy.isDisabled("agency_empowerment") && P.kappaE > 0;
    const useSpeed = !this.energy.isDisabled("kinetic_self_propulsion");
    const useAuth = !this.energy.isDisabled("authenticity_cost");
    const useWorld = !this.energy.isDisabled("world_likelihood");
    const useBounds = !this.energy.isDisabled("body_space_arena");
    const useIdentity = !this.energy.isDisabled("identity_anchor");
    const useRing = !this.energy.isDisabled("conviction_ring") && P.kRing > 0;
    const useBinary = !this.energy.isDisabled("binary_worldview") && P.gBinary > 0;

    const invZ0 = 1 / Z0;
    const wA = level1cCellAreaWeight(fld);
    const invRw2 = 1 / (P.worldRadius * P.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const gridN = fld.gridN;
    const halfExt = fld.halfExtent;
    const delta = fld.delta;
    const invDelta = 1 / delta;
    const stencilCells = Math.ceil((3.2 * P.worldRadius) * invDelta);
    const spaceR = effectiveSpaceRadius(P.bodyRadius);
    const boundQueryR = Math.max(spaceR, P.bodyRadius);
    const cap = sp.slotCapacity;
    const slotGradW = this.gradBuf.dFdW;
    const gWx = this.gaussWx;
    const gWy = this.gaussWy;
    const fldZx = fld.zx;
    const fldZy = fld.zy;
    const fldGridC = fld.gridC;
    const fldLam = fld.lambda;
    const posX = this.state.posX;
    const posY = this.state.posY;
    const fusedQueryR = Math.max(socialK.cutoffRadius, boundQueryR);

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);

      let dFdbx = 0;
      let dFdby = 0;
      let dFdsx = 0;
      let dFdsy = 0;
      let dFdx = 0;
      let dFdy = 0;
      let dFdvx = 0;
      let dFdvy = 0;
      let dFdg = 0;
      slotGradW.fill(0, 0, cap);

      if (useIdentity) {
        dFdbx += a.piSelf * (a.bx - a.b0x);
        dFdby += a.piSelf * (a.by - a.b0y);
      }
      if (useAuth) {
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        dFdsx += a.piAuth * dx;
        dFdsy += a.piAuth * dy;
        dFdbx -= a.piAuth * dx;
        dFdby -= a.piAuth * dy;
      }
      if (useRing) {
        const diff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
        dFdbx += P.kRing * diff * a.bx;
        dFdby += P.kRing * diff * a.by;
      }
      if (useBinary) {
        dFdbx += P.gBinary * (a.bx - BIN_M * Math.tanh(BIN_K * a.bx));
        dFdby += P.gBinary * 1.5 * a.by;
      }
      if (useSpeed) {
        const vDiff = a.vx * a.vx + a.vy * a.vy - a.vPref * a.vPref;
        dFdvx += SPEED_WELL_K * vDiff * a.vx;
        dFdvy += SPEED_WELL_K * vDiff * a.vy;
      }
      if (useGateKl) {
        const g0i = clamp(a.g0, 0.04, 0.96);
        dFdg += P.kappaG * dBernoulliKLProbDw(gVal, g0i);
      }

      // Local grid stencil for world_likelihood + agency_empowerment
      // Reuses cached horizon transmittance + derivatives from updateGeometryAndFieldState(true)
      // and exact separable 1D Gaussians (wx[gx] * wy[gy]).
      let worldErr = 0;
      let rWorldSum = 0;
      let dRWorldDg = 0;
      let dRWorldDx = 0;
      let dRWorldDy = 0;
      if (useWorld || useAgency) {
        const geomExp = a.geomExposure;
        const dGeomExpDx = this.dGeomDx[i]!;
        const dGeomExpDy = this.dGeomDy[i]!;
        const rwPrefactor = P.etaW * a.actionAim;
        const baseCi = rwPrefactor * geomExp * gVal;
        const cxIdx = Math.floor((a.x + halfExt) * invDelta);
        const cyIdx = Math.floor((a.y + halfExt) * invDelta);
        const x0 = Math.max(0, cxIdx - stencilCells);
        const x1 = Math.min(gridN - 1, cxIdx + stencilCells);
        const y0 = Math.max(0, cyIdx - stencilCells);
        const y1 = Math.min(gridN - 1, cyIdx + stencilCells);

        for (let gx = x0; gx <= x1; gx++) {
          const dx = a.x - (-halfExt + (gx + 0.5) * delta);
          gWx[gx] = Math.exp(-dx * dx * inv2rw2);
        }
        for (let gy = y0; gy <= y1; gy++) {
          const dy = a.y - (-halfExt + (gy + 0.5) * delta);
          gWy[gy] = Math.exp(-dy * dy * inv2rw2);
        }

        let wGradBx = 0;
        let wGradBy = 0;
        let wGradX = 0;
        let wGradY = 0;

        for (let gy = y0; gy <= y1; gy++) {
          const row = gy * gridN;
          const dy = a.y - (-halfExt + (gy + 0.5) * delta);
          const wy = gWy[gy]!;
          for (let gx = x0; gx <= x1; gx++) {
            const g = row + gx;
            const dx = a.x - (-halfExt + (gx + 0.5) * delta);
            const kw = wy * gWx[gx]!;
            const wK = wA * kw;

            if (useWorld) {
              const ex = a.bx - fldZx[g]!;
              const ey = a.by - fldZy[g]!;
              const e2 = ex * ex + ey * ey;
              worldErr += wK * e2;
              wGradBx += wK * ex;
              wGradBy += wK * ey;
              wGradX += wK * e2 * dx;
              wGradY += wK * e2 * dy;
            }
            if (useAgency) {
              const cig = baseCi * kw;
              const cOther = Math.max(0, fldGridC[g]! - cig);
              const cg = cOther + cig;
              const lam = fldLam[g]!;
              const denAll = lam + cg;
              const denOther = lam + cOther;
              if (denAll > 1e-12 && denOther > 1e-12) {
                const invDenAll = 1 / denAll;
                const alphaAll = cg * invDenAll;
                const alphaOther = cOther / denOther;
                const dPhi = ((lam * lam * cig * invDenAll) / denOther) * (alphaAll + alphaOther);
                const dfDc = 2 * lam * lam * cg * invDenAll * invDenAll * invDenAll;
                rWorldSum += wA * dPhi;
                dRWorldDg += wA * dfDc * (rwPrefactor * geomExp * kw);
                dRWorldDx +=
                  wA * dfDc * (rwPrefactor * gVal * kw * (dGeomExpDx - geomExp * dx * invRw2));
                dRWorldDy +=
                  wA * dfDc * (rwPrefactor * gVal * kw * (dGeomExpDy - geomExp * dy * invRw2));
              }
            }
          }
        }

        if (useWorld) {
          const piWorldEff = P.piWorld * geomExp * gVal;
          dFdbx += piWorldEff * wGradBx;
          dFdby += piWorldEff * wGradBy;
          dFdx += -0.5 * piWorldEff * invRw2 * wGradX + 0.5 * P.piWorld * gVal * worldErr * dGeomExpDx;
          dFdy += -0.5 * piWorldEff * invRw2 * wGradY + 0.5 * P.piWorld * gVal * worldErr * dGeomExpDy;
          dFdg += 0.5 * P.piWorld * geomExp * worldErr;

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
        }
      }

      // Single fused spatial-hash neighbor query for agency rSoc + physical body/space exclusion
      let rSocSum = 0;
      let dRSocDx = 0;
      let dRSocDy = 0;
      const needSocialAgency = useAgency && !P.commCut;
      if (needSocialAgency || useBounds) {
        const spaceR2 = spaceR * spaceR;
        const socialCut2 = socialK.cutoffRadius2;
        idx.forEachNeighbor(i, posX, posY, fusedQueryR, (j, dx, dy, d2) => {
          if (needSocialAgency && d2 < socialCut2) {
            socialK.evalAndGradFactor(d2, kOut);
            if (kOut.k > 0) {
              const wji = sp.lookupWeight(j, i, 0);
              if (wji > 0) {
                const b = agents[j]!;
                const coeff =
                  ((b.piBms * invZ0) * wji * level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2)) /
                  b.totalBeliefPrec;
                rSocSum += coeff * kOut.k;
                dRSocDx += coeff * kOut.dKFactor * dx;
                dRSocDy += coeff * kOut.dKFactor * dy;
              }
            }
          }
          if (useBounds && d2 < spaceR2) {
            const d = Math.sqrt(d2);
            if (d > 1e-8) {
              const fs = -(SPACE_K * (spaceR - d)) / d;
              dFdx += fs * dx;
              dFdy += fs * dy;
              if (d < P.bodyRadius) {
                const fb = -(BODY_K * (P.bodyRadius - d)) / d;
                dFdx += fb * dx;
                dFdy += fb * dy;
              }
            }
          }
        });
      }

      a.worldResp = P.gammaW * rWorldSum;
      a.socialResp = rSocSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * rSocSum);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);

      if (useAgency && a.agencyDeficit > 0) {
        const rTotal = a.responsiveness;
        const dFdu = -P.kappaE * a.agencyDeficit * a.actionAim * (1 - rTotal * rTotal);
        dFdg += dFdu * (P.gammaW * dRWorldDg);
        dFdx += dFdu * (P.gammaW * dRWorldDx + P.wSoc * dRSocDx);
        dFdy += dFdu * (P.gammaW * dRWorldDy + P.wSoc * dRSocDy);
      }

      // Sparse Option-A social BMS + speech conformity over fixed active slot set
      let sumKWSurprise = 0;
      const agentUseConf = useConf && a.piConformity > 0;
      if (useBms || agentUseConf) {
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const slotIdx = base + s;
          const j = peers[slotIdx]!;
          if (j === -1) continue;
          const b = agents[j]!;
          const w = weights[slotIdx]!;
          let dW = 0;

          if (useBms) {
            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
            dW += exactBernoulliKLLogitGradW(w, ellPrior);
          }

          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < socialK.cutoffRadius2) {
            socialK.evalAndGradFactor(d2, kOut);
            const K = kOut.k;
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            sumKWSurprise += K * w * (dbx * dbx + dby * dby);

            if (useBms) {
              const dvx = a.vx - b.vx;
              const dvy = a.vy - b.vy;
              const errB = 0.5 * a.piBms * (dbx * dbx + dby * dby);
              const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
              const eIn = errB + errV - a.c0;
              const expNegErrB = welschWeight(errB);
              const psi = 1 - expNegErrB;
              const bWeight = w + (1 - w) * a.eOut * expNegErrB;
              dFdbx += invZ0 * K * bWeight * a.piBms * dbx;
              dFdby += invZ0 * K * bWeight * a.piBms * dby;
              dFdvx += invZ0 * K * w * P.velAlign * dvx;
              dFdvy += invZ0 * K * w * P.velAlign * dvy;
              const pairE = w * eIn + (1 - w) * a.eOut * psi;
              dFdx += invZ0 * kOut.dKFactor * pairE * dx;
              dFdy += invZ0 * kOut.dKFactor * pairE * dy;
              dW += K * (eIn - a.eOut * psi);
            }
            if (agentUseConf) {
              const dsx = a.sx - b.sx;
              const dsy = a.sy - b.sy;
              const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
              dFdsx += invZ0 * K * w * a.piConformity * dsx;
              dFdsy += invZ0 * K * w * a.piConformity * dsy;
              dFdx += invZ0 * kOut.dKFactor * w * errS * dx;
              dFdy += invZ0 * kOut.dKFactor * w * errS * dy;
              dW += K * errS;
            }
          }
          slotGradW[s] = invZ0 * dW;
        }
        sp.stepTrustFromSlotGrad(i, slotGradW, dt, 3.2 * Z0, -6.0, 6.0);
        if ((this.state.stepCount & 7) === 0) {
          sp.evictRelaxedOutOfRange(i, this.state.posX, this.state.posY, this.state.sig2Arr, 1e-6);
        }
      }

      // Arena & belief bounds (pairwise body/space already fused above!)
      if (useBounds) {
        const rArena = Math.hypot(a.x, a.y);
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          const f = (ARENA_K * (rArena - P.arenaRadius)) / rArena;
          dFdx += f * a.x;
          dFdy += f * a.y;
        }
        const bMag = Math.hypot(a.bx, a.by);
        if (bMag > BELIEF_BOUND_R && bMag > 1e-9) {
          const f = (BELIEF_BOUND_K * (bMag - BELIEF_BOUND_R)) / bMag;
          dFdbx += f * a.bx;
          dFdby += f * a.by;
        }
      }

      a.worldErr = worldErr;

      if (P.needsEnabled) {
        this.evalNeedsAgentStep(a, dt, P.cruiseSpeed);
        dFdg += this.needsStepScratch.dg;
        dFdx += this.needsStepScratch.dx;
        dFdy += this.needsStepScratch.dy;
        this.nVitality[i] = this.needsStepScratch.vitality;
      }

      // Integrate agent coordinates
      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * dFdbx + (this.rng() - 0.5) * dt * P.noiseB;
      let dbyStep = -dt * kRate * dFdby + (this.rng() - 0.5) * dt * P.noiseB;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext =
        this.pinnedBeliefId === i ? a.bx : clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext =
        this.pinnedBeliefId === i ? a.by : clamp(a.by + dbyStep, -1.2, 1.2);
      this.nB0x[i] =
        this.pinnedBeliefId === i ? a.b0x : a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] =
        this.pinnedBeliefId === i ? a.b0y : a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

      let dsxStep = -dt * 1.6 * dFdsx;
      let dsyStep = -dt * 1.6 * dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      this.nSx[i] = clamp(a.sx + dsxStep, -1.2, 1.2);
      this.nSy[i] = clamp(a.sy + dsyStep, -1.2, 1.2);

      const dq = clamp(-dt * P.kappaQ * dFdg, -0.35, 0.35);
      this.nGateLogit[i] = clamp(a.gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

      let ax = -P.mobilityX * dFdx - 1.15 * dFdvx;
      let ay = -P.mobilityX * dFdy - 1.15 * dFdvy;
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

      let patchSurprise = 0;
      if (P.patchActive) {
        const d2P = (a.x - P.patchX) ** 2 + (a.y - P.patchY) ** 2;
        const kP = Math.exp(-d2P / (2 * P.patchRadius * P.patchRadius));
        patchSurprise = P.patchStrength * kP * ((a.bx - P.patchBx) ** 2 + (a.by - P.patchBy) ** 2);
      }
      const piW = P.piWorld * a.effExposure;
      const socEnergy = (a.piBms / Z0) * sumKWSurprise;
      const vol =
        LEVEL1C_MIN_SIG2 + piW * (0.19 + 2.2 * worldErr) + 0.75 * socEnergy + patchSurprise;
      const targetSig2 = clamp(vol / a.totalBeliefPrec, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      if (this.draggedConfidence && this.draggedConfidence.ids.has(i)) {
        this.nSig2[i] = clamp(this.draggedConfidence.sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      } else if (a.pinnedSigma2 !== null) {
        this.nSig2[i] = clamp(a.pinnedSigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      } else {
        this.nSig2[i] = clamp(
          a.sigma2 + dt * 1.6 * (targetSig2 - a.sigma2),
          LEVEL1C_MIN_SIG2,
          LEVEL1C_MAX_SIG2,
        );
      }
    }

    // Pure linear T1 exponential-Euler update on SpatialGridField from splatted gridC, gridSx, gridSy
    for (let g = 0; g < fld.cellCount; g++) {
      const lam = fld.lambda[g]!;
      const rate = lam + fld.gridC[g]!;
      const invRate = rate > 1e-12 ? 1 / rate : 0;
      const eqX = (lam * fld.envX[g]! + this.gridSx[g]!) * invRate;
      const eqY = (lam * fld.envY[g]! + this.gridSy[g]!) * invRate;
      const decay = Math.exp(-rate * dt);
      fld.zx[g] = eqX + (fld.zx[g]! - eqX) * decay;
      fld.zy[g] = eqY + (fld.zy[g]! - eqY) * decay;
    }

    // Commit synchronous agent updates
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      a.x = this.nX[i]!;
      a.y = this.nY[i]!;
      a.vx = this.nVx[i]!;
      a.vy = this.nVy[i]!;
      a.bx = this.nBx[i]!;
      a.by = this.nBy[i]!;
      a.b0x = this.nB0x[i]!;
      a.b0y = this.nB0y[i]!;
      a.sx = this.nSx[i]!;
      a.sy = this.nSy[i]!;
      a.gateLogit = this.nGateLogit[i]!;
      a.gate = sigmoid(a.gateLogit);
      a.sigma2 = this.nSig2[i]!;
      a.maskGap = clamp(0.5 * Math.hypot(a.sx - a.bx, a.sy - a.by), 0, 1);
      if (P.needsEnabled) {
        a.vitality = this.nVitality[i]!;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Interactive Manipulation & Multi-Group Spawning (Zero T3 Graft Debt)
  // -------------------------------------------------------------------------

  public setLoopEnabled(enabled: boolean): void {
    this.loopEnabled = enabled;
  }

  public isLoopEnabled(): boolean {
    return this.loopEnabled;
  }

  public setPinnedBelief(agentId: number | null, bx?: number, by?: number): void {
    if (agentId === null || agentId < 0 || agentId >= this.state.agents.length) {
      this.pinnedBeliefId = null;
      return;
    }
    this.pinnedBeliefId = agentId;
    if (bx !== undefined && by !== undefined) {
      const a = this.state.agents[agentId]!;
      a.bx = clamp(bx, -1.15, 1.15);
      a.by = clamp(by, -1.15, 1.15);
      this.updateGeometryAndFieldState();
    }
  }

  public getPinnedBeliefId(): number | null {
    return this.pinnedBeliefId;
  }

  public setDraggedConfidence(ids: readonly number[] | null, sigma2?: number): void {
    if (!ids || ids.length === 0 || sigma2 === undefined) {
      this.draggedConfidence = null;
      return;
    }
    const clamped = clamp(sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
    const idSet = new Set<number>();
    for (const id of ids) {
      const a = this.state.agents[id];
      if (a) {
        idSet.add(id);
        a.sigma2 = clamped;
      }
    }
    this.draggedConfidence = idSet.size > 0 ? { ids: idSet, sigma2: clamped } : null;
    this.updateGeometryAndFieldState();
  }

  public setPinnedConfidence(ids: readonly number[], pinned: boolean, sigma2?: number): void {
    for (const id of ids) {
      const a = this.state.agents[id];
      if (!a) continue;
      if (!pinned) {
        a.pinnedSigma2 = null;
      } else {
        const val = clamp(sigma2 ?? a.sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
        a.pinnedSigma2 = val;
        a.sigma2 = val;
      }
    }
    this.updateGeometryAndFieldState();
  }

  public setAgentOverrides(
    ids: readonly number[],
    patch: Partial<Record<keyof Level1cAgentOverrides, number | null>>,
  ): void {
    const P = this.state.params;
    const keys: Array<keyof Level1cAgentOverrides> = [
      "piBms",
      "c0",
      "eOut",
      "igWeight",
      "sigmaSoc2",
      "piConformity",
      "piAuth",
      "g0",
      "ePref",
      "piSelf",
    ];
    for (const id of ids) {
      const a = this.state.agents[id];
      if (!a) continue;
      for (const k of keys) {
        if (!(k in patch)) continue;
        const val = patch[k];
        if (val === null || val === undefined) {
          delete a.overrides[k];
          (a as unknown as Record<string, number>)[k] = P[k];
        } else {
          a.overrides[k] = val;
          (a as unknown as Record<string, number>)[k] = val;
        }
      }
    }
    this.updateGeometryAndFieldState();
  }

  public resetAllOverrides(): void {
    const P = this.state.params;
    for (const a of this.state.agents) {
      a.overrides = {};
      a.piBms = P.piBms;
      a.c0 = P.c0;
      a.eOut = P.eOut;
      a.igWeight = P.igWeight;
      a.sigmaSoc2 = P.sigmaSoc2;
      a.piConformity = P.piConformity;
      a.piAuth = P.piAuth;
      a.g0 = P.g0;
      a.ePref = P.ePref;
      a.piSelf = P.piSelf;
    }
    this.updateGeometryAndFieldState();
  }

  public flipAgentBeliefs(ids: readonly number[]): void {
    for (const id of ids) {
      const a = this.state.agents[id];
      if (!a) continue;
      a.bx = -a.bx;
      a.by = -a.by;
      a.b0x = -a.b0x;
      a.b0y = -a.b0y;
      a.sx = -a.sx;
      a.sy = -a.sy;
    }
    this.updateGeometryAndFieldState();
  }

  /** Directly sculpt the local mutable `SpatialGridField` substrate (pure T1_WORLD_PHYSICS state edit). */
  public paintWorldField(
    wx: number,
    wy: number,
    bx: number,
    by: number,
    radius = 0.24,
    strength = 0.45,
  ): void {
    const fld = this.state.field;
    const r = Math.max(0.06, radius);
    const inv2r2 = 1 / (2 * r * r);
    const alphaMax = clamp(strength, 0.05, 0.95);
    const tx = clamp(bx, -1.15, 1.15);
    const ty = clamp(by, -1.15, 1.15);
    for (let g = 0; g < fld.cellCount; g++) {
      const dx = fld.cellX[g]! - wx;
      const dy = fld.cellY[g]! - wy;
      const w = Math.exp(-(dx * dx + dy * dy) * inv2r2) * alphaMax;
      if (w < 0.01) continue;
      fld.zx[g] = fld.zx[g]! + w * (tx - fld.zx[g]!);
      fld.zy[g] = fld.zy[g]! + w * (ty - fld.zy[g]!);
      fld.envX[g] = fld.envX[g]! + w * 0.5 * (tx - fld.envX[g]!);
      fld.envY[g] = fld.envY[g]! + w * 0.5 * (ty - fld.envY[g]!);
    }
    this.updateGeometryAndFieldState();
  }

  /** Fast O(1) bilinear lookup on the mutable world field + active patch at `(x, y)` for 60fps UI readouts. */
  public sampleLocalWorldFast(x: number, y: number): { zx: number; zy: number } {
    const P = this.state.params;
    const fld = this.state.field;
    const gridN = fld.gridN;
    const fx = clamp((x + fld.halfExtent) / fld.delta - 0.5, 0, gridN - 1);
    const fy = clamp((y + fld.halfExtent) / fld.delta - 0.5, 0, gridN - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(gridN - 1, x0 + 1);
    const y1 = Math.min(gridN - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const i00 = y0 * gridN + x0;
    const i10 = y0 * gridN + x1;
    const i01 = y1 * gridN + x0;
    const i11 = y1 * gridN + x1;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    let zx = w00 * fld.zx[i00]! + w10 * fld.zx[i10]! + w01 * fld.zx[i01]! + w11 * fld.zx[i11]!;
    let zy = w00 * fld.zy[i00]! + w10 * fld.zy[i10]! + w01 * fld.zy[i01]! + w11 * fld.zy[i11]!;
    if (P.patchActive) {
      const dxP = x - P.patchX;
      const dyP = y - P.patchY;
      const kP = Math.exp(-(dxP * dxP + dyP * dyP) / (2 * P.patchRadius * P.patchRadius));
      const mix = clamp((P.patchStrength * kP) / (Math.max(0.2, P.piWorld) + P.patchStrength * kP), 0, 1);
      zx = zx + mix * (P.patchBx - zx);
      zy = zy + mix * (P.patchBy - zy);
    }
    return { zx, zy };
  }

  /** Sample the local Gaussian-weighted mutable world field + active patch at `(x, y)`. */
  public sampleLocalWorldAt(x: number, y: number): { zx: number; zy: number } {
    const P = this.state.params;
    const fld = this.state.field;
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
    let sx = 0;
    let sy = 0;
    let wSum = 0;
    for (let g = 0; g < fld.cellCount; g++) {
      const dx = x - fld.cellX[g]!;
      const dy = y - fld.cellY[g]!;
      const w = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
      sx += w * fld.zx[g]!;
      sy += w * fld.zy[g]!;
      wSum += w;
    }
    let zx = wSum > 1e-9 ? sx / wSum : 0;
    let zy = wSum > 1e-9 ? sy / wSum : 0;
    if (P.patchActive) {
      const dxP = x - P.patchX;
      const dyP = y - P.patchY;
      const kP = Math.exp(-(dxP * dxP + dyP * dyP) / (2 * P.patchRadius * P.patchRadius));
      const mix = clamp((P.patchStrength * kP) / (Math.max(0.2, P.piWorld) + P.patchStrength * kP), 0, 1);
      zx = zx + mix * (P.patchBx - zx);
      zy = zy + mix * (P.patchBy - zy);
    }
    return { zx, zy };
  }

  /** Append one or more real agents cleanly into dense mode while preserving existing trust weights. */
  public addAgents(specs: readonly Level1cSpawnAgentSpec[]): number[] {
    if (specs.length === 0 || this.state.sparseMode || !this.state.channel || !this.state.ell || !this.nEll) {
      return [];
    }
    const prevN = this.state.agents.length;
    const available = Math.max(0, LEVEL1C_SPARSE_THRESHOLD - prevN);
    const toAdd = specs.slice(0, available);
    if (toAdd.length === 0) return [];

    const nextN = prevN + toAdd.length;
    const P = this.state.params;
    const oldCh = this.state.channel;
    const oldEll = this.state.ell;
    const addedIds: number[] = [];

    for (let k = 0; k < toAdd.length; k++) {
      const sp = toAdd[k]!;
      const id = prevN + k;
      const ov: Partial<Level1cAgentOverrides> = sp.overrides ? { ...sp.overrides } : {};
      const g0i = clamp(ov.g0 ?? P.g0, 0.04, 0.96);
      const q0 = clamp(sp.gateLogit ?? logit(g0i), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
      const gInit = sigmoid(q0);
      const sig2 = clamp(sp.sigma2 ?? 0.22, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
      const piSelf = ov.piSelf ?? P.piSelf;
      const agent: Level1cAgentState = {
        id,
        x: sp.x,
        y: sp.y,
        vx: sp.vx ?? 0,
        vy: sp.vy ?? 0,
        bx: clamp(sp.bx, -1.15, 1.15),
        by: clamp(sp.by, -1.15, 1.15),
        b0x: clamp(sp.b0x ?? sp.bx, -1.15, 1.15),
        b0y: clamp(sp.b0y ?? sp.by, -1.15, 1.15),
        sx: clamp(sp.sx ?? sp.bx, -1.15, 1.15),
        sy: clamp(sp.sy ?? sp.by, -1.15, 1.15),
        sigma2: sig2,
        pinnedSigma2: null,
        gateLogit: q0,
        gate: gInit,
        geomExposure: 1.0,
        effExposure: gInit,
        actionAim: 1 / (1 + sig2 / SIGMA_REF2),
        totalBeliefPrec: piSelf + P.piWorld * gInit,
        authJacobian: 1.0,
        worldResp: 0,
        socialResp: 0,
        responsiveness: 0,
        empowerment: 0,
        agencyDeficit: 0,
        vPref: P.cruiseSpeed,
        worldErr: 0,
        freeEnergy: 0,
        maskGap: 0,
        piBms: ov.piBms ?? P.piBms,
        eOut: ov.eOut ?? P.eOut,
        piConformity: ov.piConformity ?? P.piConformity,
        igWeight: ov.igWeight ?? P.igWeight,
        g0: g0i,
        ePref: ov.ePref ?? P.ePref,
        sigmaSoc2: ov.sigmaSoc2 ?? P.sigmaSoc2,
        piAuth: ov.piAuth ?? P.piAuth,
        piSelf,
        c0: ov.c0 ?? P.c0,
        vitality: DEFAULT_INITIAL_VITALITY,
        groupTag: sp.groupTag ?? null,
        overrides: ov,
      };
      this.state.agents.push(agent);
      addedIds.push(id);
    }

    const nextChannel = new CouplingChannel({
      nAgents: nextN,
      senseRadius: P.senseRadius,
      priorLogitBias: PRIOR_LOGIT_BIAS,
      igWeight: P.igWeight,
      sigmaSoc2: P.sigmaSoc2,
      initialTrust: 0.5,
      commCut: P.commCut,
    });
    const nextEll = new Float64Array(nextN * nextN);
    const agents = this.state.agents;

    for (let i = 0; i < nextN; i++) {
      const a = agents[i]!;
      for (let j = 0; j < nextN; j++) {
        const nextIdx = i * nextN + j;
        if (i === j) {
          nextEll[nextIdx] = 0;
          nextChannel.weights[nextIdx] = 0;
          continue;
        }
        if (P.commCut) {
          nextEll[nextIdx] = -12;
          nextChannel.weights[nextIdx] = 0;
          continue;
        }
        if (i < prevN && j < prevN) {
          const oldIdx = i * prevN + j;
          nextEll[nextIdx] = oldEll[oldIdx]!;
          nextChannel.weights[nextIdx] = oldCh.weights[oldIdx]!;
          continue;
        }
        const b = agents[j]!;
        const K = nextChannel.spatialKernel(a.x - b.x, a.y - b.y);
        const errB = 0.5 * a.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
        const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
        const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
        const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
        nextEll[nextIdx] = ell0;
        nextChannel.weights[nextIdx] = sigmoid(ell0);
      }
    }

    this.state.channel = nextChannel;
    this.state.ell = nextEll;
    this.state.posX = new Float64Array(nextN);
    this.state.posY = new Float64Array(nextN);
    this.state.sig2Arr = new Float64Array(nextN);
    this.state.agentRefX = new Float64Array(nextN);
    this.state.agentRefY = new Float64Array(nextN);
    this.state.agentRefBaseC = new Float64Array(nextN);

    this.nBx = new Float64Array(nextN);
    this.nBy = new Float64Array(nextN);
    this.nB0x = new Float64Array(nextN);
    this.nB0y = new Float64Array(nextN);
    this.nSx = new Float64Array(nextN);
    this.nSy = new Float64Array(nextN);
    this.nSig2 = new Float64Array(nextN);
    this.nGateLogit = new Float64Array(nextN);
    this.nVx = new Float64Array(nextN);
    this.nVy = new Float64Array(nextN);
    this.nX = new Float64Array(nextN);
    this.nY = new Float64Array(nextN);
    this.nVitality = new Float64Array(nextN);
    this.nEll = new Float64Array(nextN * nextN);
    this.dGeomDx = new Float64Array(nextN);
    this.dGeomDy = new Float64Array(nextN);
    this.pairK = new Float64Array(nextN * nextN);
    this.gradBuf = createLevel1cGrad(nextN);

    const expandedArena = Math.max(P.arenaRadius, recommendedArenaRadius(nextN, P.bodyRadius));
    this.state.params = { ...P, nAgents: nextN, arenaRadius: expandedArena };
    this.updateGeometryAndFieldState();
    return addedIds;
  }

  /** Fire a one-off pedagogical shock event without mutating global sliders (except expose_apex patch). */
  public triggerDidacticEvent(
    kind: "wedge" | "expose_apex",
  ): { readonly focalId: number | null; readonly patchUpdated: boolean } {
    const agents = this.state.agents;
    const n = agents.length;
    if (n === 0) return { focalId: null, patchUpdated: false };

    if (kind === "wedge") {
      const binary = this.state.params.gBinary > 0.35;
      for (let i = 0; i < n; i++) {
        const a = agents[i]!;
        if (binary) {
          const sign = a.x >= 0 ? 1 : -1;
          a.bx = sign * 0.85;
          a.by = (this.rng() - 0.5) * 0.14;
        } else {
          const k = i % 3;
          const ang = (k * 2 * Math.PI) / 3 + 0.2;
          a.bx = Math.cos(ang) * 0.82;
          a.by = Math.sin(ang) * 0.82;
        }
        a.b0x = a.bx;
        a.b0y = a.by;
        a.sx = a.bx;
        a.sy = a.by;
      }
      this.reinitTrustFromState();
      this.updateGeometryAndFieldState();
      return { focalId: null, patchUpdated: false };
    }

    // expose_apex: find lowest-sigma2 / highest social incoming support agent, shake certainty + open Reality patch
    let focalIdx = 0;
    let bestScore = -Infinity;
    const ch = this.state.channel;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      let inTrust = 0;
      if (ch && !this.state.params.commCut) {
        for (let j = 0; j < n; j++) {
          if (j !== i) inTrust += ch.weights[j * n + i]!;
        }
      }
      const score = inTrust / Math.max(1, n - 1) + 0.6 / Math.max(0.02, a.sigma2);
      if (score > bestScore) {
        bestScore = score;
        focalIdx = i;
      }
    }

    const focal = agents[focalIdx]!;
    focal.sigma2 = clamp(Math.max(focal.sigma2 + 0.18, 0.26), LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
    focal.gateLogit = clamp(Math.max(focal.gateLogit, 1.0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
    focal.gate = sigmoid(focal.gateLogit);
    const bLen = Math.hypot(focal.bx, focal.by);
    const patchBx = bLen > 0.1 ? -(focal.bx / bLen) * 0.88 : -0.88;
    const patchBy = bLen > 0.1 ? -(focal.by / bLen) * 0.88 : 0.0;
    this.setParamsInPlace({
      patchActive: true,
      patchX: focal.x,
      patchY: focal.y,
      patchRadius: 0.22,
      patchStrength: 3.4,
      patchBx,
      patchBy,
    });
    return { focalId: focal.id, patchUpdated: true };
  }

  // -------------------------------------------------------------------------
  // Scientific Introspection: Provenance, Per-Term Breakdown & FD Verification
  // -------------------------------------------------------------------------

  public describeProvenance(): ProvenanceTermDescriptor[] {
    return this.energy.describeProvenance();
  }

  public scoreProvenance(maxGradErr: number | null = null): MilestoneScore {
    return scoreMilestone(this.buildMilestoneRecord(maxGradErr));
  }

  public buildMilestoneRecord(maxGradErr: number | null = null): MilestoneRecord {
    return milestoneFromComposite(this.energy, {
      id: "level_1c_aif_ts",
      label: "Spirit Realm Level 1c on aif-ts (Zero Graft Debt)",
      phase: "REDUCE",
      modelRef: "spirit-realm/src/models/level1cModel.ts",
      maxGradErr,
      verifiedPhenomena: LEVEL1C_VERIFIED_PHENOMENA,
    });
  }

  public evalBreakdown(agentIndex = 0): EnergyBreakdown {
    const idx = clamp(Math.floor(agentIndex), 0, Math.max(0, this.state.agents.length - 1));
    return this.energy.evalBreakdown(this.state, { agentIndex: idx });
  }

  public evalTermBreakdown(agentIndex = 0): TermBreakdownReport<Level1cAgentGrad> {
    const idx = clamp(Math.floor(agentIndex), 0, Math.max(0, this.state.agents.length - 1));
    const wLen = this.state.sparseMode ? SPARSE_SLOT_CAPACITY : this.state.agents.length;
    if (this.state.sparseMode) {
      this.syncFlatAgentArrays();
      this.state.spatialIndex!.rebuild(this.state.posX, this.state.posY, this.state.agents.length);
    }
    return this.energy.evalTermBreakdown(
      this.state,
      { agentIndex: idx },
      { createGrad: () => createLevel1cGrad(wLen) },
    );
  }

  /**
   * Verify analytical gradients against central finite differences across ALL 10 coordinate
   * groups (`bx, by, sx, sy, x, y, vx, vy, g, W`) using `aif-ts` `verifyGradients()`.
   */
  public verifyAgentGradients(
    agentIndex = 0,
    options: { eps?: number; tol?: number; checkPerTerm?: boolean; includeTrust?: boolean } = {},
  ): GradientVerificationReport {
    const idx = clamp(Math.floor(agentIndex), 0, Math.max(0, this.state.agents.length - 1));
    const wLen = this.state.sparseMode ? SPARSE_SLOT_CAPACITY : this.state.agents.length;
    if (this.state.sparseMode) {
      this.syncFlatAgentArrays();
      this.state.spatialIndex!.rebuild(this.state.posX, this.state.posY, this.state.agents.length);
    }
    return verifyGradients({
      energy: this.energy,
      state: this.state,
      ctx: { agentIndex: idx },
      createGrad: () => createLevel1cGrad(wLen),
      accessors: level1cAgentAccessors(this.state, idx, options.includeTrust ?? true),
      eps: options.eps ?? 1e-6,
      tol: options.tol ?? 1e-6,
      checkPerTerm: options.checkPerTerm ?? true,
    });
  }
}
