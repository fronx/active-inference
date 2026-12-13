/**
 * Internal Double-Buffered CPU Integrators & Quasistatic Runtime for Level 1c.
 *
 * Implements exact Pass-1 dense physics (`N <= 120`) and Tier-1 O(N * k) spatial-hashed
 * sparse physics (`N > 120`) + `Needs` foraging & exponential-Euler field relaxation
 * without polluting the declarative model specification in `level1cModel.ts`.
 *
 * Strictly zero imports from `../engine/*`.
 */

import {
  assertAllTermsHandled,
  type CompositeFreeEnergy,
} from "../../../../packages/aif-ts/src/dsl/energy.js";
import {
  compileClosedFormJS,
  compileDomainTermJS,
  decomposeDomainTerm,
  extractAggSummand,
  extractLetBinding,
  extractLetBody,
  findAggBody,
  unwrapLet,
} from "../../../../packages/aif-ts/src/math/compileExpr.js";
import { bin } from "../../../../packages/aif-ts/src/math/expr.js";
import {
  bayesianInfoGain,
  clamp,
  sigmoid,
} from "../../../../packages/aif-ts/src/math/kalman.js";
import { exactBernoulliKLLogitGradW } from "../../../../packages/aif-ts/src/spatial/sparseChannel.js";
import {
  MAX_LOCAL_RESOURCE_PIXELS,
  NEEDS_BIO_PREC,
  NEEDS_DEAD_VITALITY_EPS,
  NEEDS_MAX_INTAKE_RATE,
  NEEDS_SOFT_GAIN_RATE,
  NEEDS_STUBBORN_GAIN_RATE,
  RESOURCE_STENCIL_HALF,
  computeNeedsAgentWork,
  computeNeedsBioDrive,
  computeNeedsCellWeight,
  computeNeedsDistScale,
  computeNeedsPerchPrecision,
  computeNeedsPixelEpistemicReward,
  computeNeedsPixelPragmaticReward,
  createInitialResourceGrid,
  recommendedResourceGridDim,
  stepResourceGrid,
  type SiteGatherSample,
} from "../level1cNeeds.js";
import {
  BODY_K,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  INV_Z0,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  PRIOR_LOGIT_BIAS,
  SIGMA_REF2,
  SPARSE_SLOT_CAPACITY,
  Z0,
  computeArenaBounds,
  createLevel1cGrad,
  type Level1cAgentGrad,
  type Level1cAgentState,
  type Level1cEvalCtx,
  type Level1cParams,
  type Level1cState,
} from "./constants.js";
import { syncFlatAgentArrays } from "./topology.js";
import {
  effectiveSpaceRadius,
  evalHorizonTransmittance,
  level1cCellAreaWeight,
  level1cKalmanGain,
  syncFieldEnvOnly,
  type OccRayKernel,
} from "./worldField.js";

interface CoordGradAcc {
  totalF: number;
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdvx: number;
  dFdvy: number;
  dFdx: number;
  dFdy: number;
  dFdg: number;
}

function zeroCoordAcc(acc: CoordGradAcc): void {
  acc.totalF = 0;
  acc.dFdbx = 0;
  acc.dFdby = 0;
  acc.dFdsx = 0;
  acc.dFdsy = 0;
  acc.dFdvx = 0;
  acc.dFdvy = 0;
  acc.dFdx = 0;
  acc.dFdy = 0;
  acc.dFdg = 0;
}

function compileDualJS<TFn extends (...args: never[]) => void>(
  spec: Omit<Parameters<typeof compileClosedFormJS<TFn>>[0], "includeEnergy"> & {
    readonly context: string;
  },
): { readonly full: TFn; readonly grad: TFn } {
  return {
    full: compileClosedFormJS<TFn>({ ...spec, includeEnergy: true, context: spec.context }),
    grad: compileClosedFormJS<TFn>({ ...spec, includeEnergy: false, context: spec.context }),
  };
}

function compileDualDomainJS<TFn extends (...args: never[]) => void>(
  spec: Omit<Parameters<typeof compileDomainTermJS<TFn>>[0], "includeEnergy"> & {
    readonly context: string;
  },
): { readonly full: TFn; readonly grad: TFn } {
  return {
    full: compileDomainTermJS<TFn>({ ...spec, includeEnergy: true, context: spec.context }),
    grad: compileDomainTermJS<TFn>({ ...spec, includeEnergy: false, context: spec.context }),
  };
}

/** Shared helper computing preferred cruising speed from cognitive/authorship precision. */
export function computeAgentTargetSpeed(
  a: Level1cAgentState,
  P: Level1cParams,
): number {
  return P.cruiseSpeed * a.actionAim * a.authJacobian;
}

/**
 * Low-level runtime state machine owning double-buffered integration arrays,
 * separable Gaussian splat work buffers, and dense/sparse CPU steppers.
 */
export class Level1cRuntime {
  public nBx: Float64Array;
  public nBy: Float64Array;
  public nB0x: Float64Array;
  public nB0y: Float64Array;
  public nSx: Float64Array;
  public nSy: Float64Array;
  public nSig2: Float64Array;
  public nGateLogit: Float64Array;
  public nVx: Float64Array;
  public nVy: Float64Array;
  public nX: Float64Array;
  public nY: Float64Array;
  public nVitality: Float64Array;
  public nEll: Float64Array | null;
  public dGeomDx: Float64Array;
  public dGeomDy: Float64Array;
  public pairK: Float64Array | null;
  public readonly gaussWx: Float64Array;
  public readonly gaussWy: Float64Array;
  public readonly gridSx: Float64Array;
  public readonly gridSy: Float64Array;
  public gradBuf: Level1cAgentGrad;

  public loopEnabled = true;
  public pinnedBeliefId: number | null = null;
  public draggedConfidence: { ids: Set<number>; sigma2: number } | null = null;

  private readonly state: Level1cState;
  private readonly energy: CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>;
  private readonly rng: () => number;
  private siteSamples: SiteGatherSample[] = [];
  private readonly siteX = new Float64Array(MAX_LOCAL_RESOURCE_PIXELS);
  private readonly siteY = new Float64Array(MAX_LOCAL_RESOURCE_PIXELS);
  private readonly siteReward = new Float64Array(MAX_LOCAL_RESOURCE_PIXELS);
  private readonly siteEpistemic = new Float64Array(MAX_LOCAL_RESOURCE_PIXELS);
  private readonly needsStepScratch = {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdg: 0,
    intake: 0,
    dBio: 0,
    vitality: 0.78,
  };
  private readonly localAcc = {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdg: 0,
  };
  private readonly pairAcc = {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdg: 0,
    dFdK: 0,
    dFdW: 0,
  };
  private readonly bodyPairAcc = { totalF: 0, dFdx: 0, dFdy: 0 };
  private readonly boundsAcc = {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdg: 0,
  };
  private readonly patchAcc = { energy: 0, dFdx: 0, dFdy: 0, dFdbx: 0, dFdby: 0 };
  private readonly worldOuterAcc = { totalF: 0, dFdGeom: 0, dFdg: 0, dFdEw: 0 };
  private readonly workCellAcc = { rWorldAdd: 0, dfDcW: 0 };
  private readonly rSocAcc = { h: 0, dhDk: 0 };
  private readonly agencyAcc = { totalF: 0, dFdRw: 0, dFdRsoc: 0 };

  private readonly localKernels: ReadonlyArray<{
    readonly id: string;
    readonly full: (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      acc: Level1cRuntime["localAcc"],
    ) => void;
    readonly grad: (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      acc: Level1cRuntime["localAcc"],
    ) => void;
  }>;

  private readonly peerKernels: ReadonlyArray<{
    readonly id: string;
    readonly full: (
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      K: number,
      w: number,
      ellPrior: number,
      acc: Level1cRuntime["pairAcc"],
    ) => void;
    readonly grad: (
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      K: number,
      w: number,
      ellPrior: number,
      acc: Level1cRuntime["pairAcc"],
    ) => void;
    readonly residualFull:
      | ((
          a: Level1cAgentState,
          P: Level1cParams,
          gVal: number,
          ellG0: number,
          acc: Level1cRuntime["localAcc"],
        ) => void)
      | null;
    readonly residualGrad:
      | ((
          a: Level1cAgentState,
          P: Level1cParams,
          gVal: number,
          ellG0: number,
          acc: Level1cRuntime["localAcc"],
        ) => void)
      | null;
  }>;

  private readonly bodyKernels: ReadonlyArray<{
    readonly id: string;
    readonly pairFull: (
      dx: number,
      dy: number,
      spaceR: number,
      bodyR: number,
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      acc: Level1cRuntime["bodyPairAcc"],
    ) => void;
    readonly pairGrad: (
      dx: number,
      dy: number,
      spaceR: number,
      bodyR: number,
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      acc: Level1cRuntime["bodyPairAcc"],
    ) => void;
    readonly residualFull:
      | ((
          a: Level1cAgentState,
          P: Level1cParams,
          gVal: number,
          ellG0: number,
          acc: Level1cRuntime["boundsAcc"],
        ) => void)
      | null;
    readonly residualGrad:
      | ((
          a: Level1cAgentState,
          P: Level1cParams,
          gVal: number,
          ellG0: number,
          acc: Level1cRuntime["boundsAcc"],
        ) => void)
      | null;
  }>;

  private readonly siteKernels: ReadonlyArray<{
    readonly id: string;
    readonly full: (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      cDist: number,
      cV: number,
      lambdaBio: number,
      siteCount: number,
      siteX: Float64Array,
      siteY: Float64Array,
      siteR: Float64Array,
      siteE: Float64Array,
      acc: Level1cRuntime["needsStepScratch"],
    ) => void;
    readonly grad: (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      cDist: number,
      cV: number,
      lambdaBio: number,
      siteCount: number,
      siteX: Float64Array,
      siteY: Float64Array,
      siteR: Float64Array,
      siteE: Float64Array,
      acc: Level1cRuntime["needsStepScratch"],
    ) => void;
  }>;
  private readonly kPatchFull: (
    a: Level1cAgentState,
    P: Level1cParams,
    rPatch: number,
    acc: Level1cRuntime["patchAcc"],
  ) => void;
  private readonly kWorldOuterFull: (
    P: Level1cParams,
    geomExp: number,
    gVal: number,
    worldErr: number,
    acc: Level1cRuntime["worldOuterAcc"],
  ) => void;
  private readonly kWorldOuterGrad: (
    P: Level1cParams,
    geomExp: number,
    gVal: number,
    worldErr: number,
    acc: Level1cRuntime["worldOuterAcc"],
  ) => void;
  private readonly kOccRay: OccRayKernel;
  private readonly kWorkCell: (
    wA: number,
    cig: number,
    cOther: number,
    lam: number,
    denOther: number,
    alphaOther: number,
    acc: Level1cRuntime["workCellAcc"],
  ) => void;
  private readonly kWorkCellEnergy: (
    wA: number,
    cig: number,
    cOther: number,
    lam: number,
    denOther: number,
    alphaOther: number,
    acc: Level1cRuntime["workCellAcc"],
  ) => void;
  private readonly kRSocPeer: (
    K: number,
    b: Level1cAgentState,
    wji: number,
    gainJI: number,
    acc: Level1cRuntime["rSocAcc"],
  ) => void;
  private readonly kRSocEnergy: (
    K: number,
    b: Level1cAgentState,
    wji: number,
    gainJI: number,
    acc: Level1cRuntime["rSocAcc"],
  ) => void;
  private readonly kAgencyFull: (
    a: Level1cAgentState,
    P: Level1cParams,
    rw: number,
    rsoc: number,
    acc: Level1cRuntime["agencyAcc"],
  ) => void;
  private readonly kAgencyGrad: (
    a: Level1cAgentState,
    P: Level1cParams,
    rw: number,
    rsoc: number,
    acc: Level1cRuntime["agencyAcc"],
  ) => void;

  constructor(
    state: Level1cState,
    energy: CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>,
    rng: () => number,
  ) {
    this.state = state;
    this.energy = energy;
    this.rng = rng;

    const localGradTargets = {
      bx: "acc.dFdbx",
      by: "acc.dFdby",
      sx: "acc.dFdsx",
      sy: "acc.dFdsy",
      vx: "acc.dFdvx",
      vy: "acc.dFdvy",
      x: "acc.dFdx",
      y: "acc.dFdy",
      g_i: "acc.dFdg",
    };
    const localVectors = {
      b_i: { x: "bx", y: "by" },
      b0_i: { x: "b0x", y: "b0y" },
      s_i: { x: "sx", y: "sy" },
      v_i: { x: "vx", y: "vy" },
      x_i: { x: "x", y: "y" },
    };
    const localWrt = ["bx", "by", "sx", "sy", "vx", "vy", "x", "y", "g_i"];
    const localSymbolMap: Readonly<Record<string, string>> = {
      bx: "a.bx",
      by: "a.by",
      b0x: "a.b0x",
      b0y: "a.b0y",
      sx: "a.sx",
      sy: "a.sy",
      vx: "a.vx",
      vy: "a.vy",
      x: "a.x",
      y: "a.y",
      g_i: "gVal",
      ell_g0: "ellG0",
      pi_self: "a.piSelf",
      pi_auth: "a.piAuth",
      k_ring: "P.kRing",
      g_bin: "P.gBinary",
      v_pref: "a.vPref",
      kappa_g: "P.kappaG",
      pi_w: "P.piWorld",
      pi_c: "a.piConformity",
      pi_bms: "a.piBms",
      c_0: "a.c0",
      E_out: "a.eOut",
      A_aim: "a.actionAim",
      E_pref: "a.ePref",
      kappa_E: "P.kappaE",
      gamma_w: "P.gammaW",
      w_soc: "P.wSoc",
      R_arena: "P.arenaRadius",
      circ_arena: "(P.arenaAspect > 0 ? 0 : 1)",
      rect_arena: "(P.arenaAspect > 0 ? 1 : 0)",
      R_ax: "(P.arenaAspect > 0 ? Math.min(2.6, Math.max(0.55, P.arenaAspect)) * ((P.arenaRadius / 2) * Math.sqrt(Math.PI / Math.min(2.6, Math.max(0.55, P.arenaAspect)))) : P.arenaRadius)",
      R_ay: "(P.arenaAspect > 0 ? (P.arenaRadius / 2) * Math.sqrt(Math.PI / Math.min(2.6, Math.max(0.55, P.arenaAspect))) : P.arenaRadius)",
      r_body: "P.bodyRadius",
    };

    type LocalFn = (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      acc: Level1cRuntime["localAcc"],
    ) => void;

    this.localKernels = energy.terms
      .filter((t) => t.scope === "local")
      .map((term) => {
        if (!term.expr) {
          throw new Error(`Missing Expr AST for compiled local term "${term.id}".`);
        }
        const guard = term.zeroGuard
          ? `${localSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        return {
          id: term.id,
          ...compileDualJS<LocalFn>({
            argNames: ["a", "P", "gVal", "ellG0", "acc"],
            expr: term.expr,
            constants: term.constants,
            vectors: localVectors,
            wrt: localWrt,
            symbolMap: localSymbolMap,
            energyTarget: "acc.totalF",
            gradTargets: localGradTargets,
            guard,
            context: `integrators.ts :: local/${term.id}`,
          }),
        };
      });

    type PeerFn = (
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      K: number,
      w: number,
      ellPrior: number,
      acc: Level1cRuntime["pairAcc"],
    ) => void;

    const peerVectors = {
      ...localVectors,
      s_j: { x: "sjx", y: "sjy" },
      v_j: { x: "vjx", y: "vjy" },
      x_j: { x: "xjx", y: "xjy" },
      b_j: { x: "bjx", y: "bjy" },
    };
    const peerWrt = ["bx", "by", "sx", "sy", "vx", "vy", "x", "y", "g_i", "K_ij", "W_ij"];
    const peerSymbolMap: Readonly<Record<string, string>> = {
      ...localSymbolMap,
      vel_align: "P.velAlign",
      sjx: "b.sx",
      sjy: "b.sy",
      vjx: "b.vx",
      vjy: "b.vy",
      xjx: "b.x",
      xjy: "b.y",
      bjx: "b.bx",
      bjy: "b.by",
      K_ij: "K",
      W_ij: "w",
      ell_ij: "ellPrior",
    };
    const peerGradTargets = {
      bx: "acc.dFdbx",
      by: "acc.dFdby",
      sx: "acc.dFdsx",
      sy: "acc.dFdsy",
      vx: "acc.dFdvx",
      vy: "acc.dFdvy",
      x: "acc.dFdx",
      y: "acc.dFdy",
      g_i: "acc.dFdg",
      K_ij: "acc.dFdK",
      W_ij: "acc.dFdW",
    };

    this.peerKernels = energy.terms
      .filter((t) => t.scope === "peer")
      .map((term) => {
        if (!term.expr) {
          throw new Error(`Missing Expr AST for compiled peer term "${term.id}".`);
        }
        const decomp = decomposeDomainTerm(term.expr, "peers", `integrators.ts :: ${term.id}`);
        if (decomp.aggOp !== "sum") {
          throw new Error(
            `[integrators.ts :: ${term.id}] Peer terms must use "sum" aggregation (got "${decomp.aggOp}").`,
          );
        }
        const aggExpr = bin("*", decomp.outerFactor, decomp.aggBody);
        const peerConstants = { Z_0: Z0, ...term.constants };
        const peerGuard = term.zeroGuard
          ? `${peerSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        const localGuard = term.zeroGuard
          ? `${localSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        const resDual =
          decomp.residual !== null
            ? compileDualJS<LocalFn>({
                argNames: ["a", "P", "gVal", "ellG0", "acc"],
                expr: decomp.residual,
                constants: peerConstants,
                vectors: localVectors,
                wrt: localWrt,
                symbolMap: localSymbolMap,
                energyTarget: "acc.totalF",
                gradTargets: localGradTargets,
                guard: localGuard,
                context: `integrators.ts :: peer/${term.id} (residual)`,
              })
            : null;
        return {
          id: term.id,
          ...compileDualJS<PeerFn>({
            argNames: ["a", "b", "P", "gVal", "ellG0", "K", "w", "ellPrior", "acc"],
            expr: aggExpr,
            constants: peerConstants,
            vectors: peerVectors,
            wrt: peerWrt,
            symbolMap: peerSymbolMap,
            energyTarget: "acc.totalF",
            gradTargets: peerGradTargets,
            guard: peerGuard,
            context: `integrators.ts :: peer/${term.id}`,
          }),
          residualFull: resDual?.full ?? null,
          residualGrad: resDual?.grad ?? null,
        };
      });

    type BodyPairFn = (
      dx: number,
      dy: number,
      spaceR: number,
      bodyR: number,
      a: Level1cAgentState,
      b: Level1cAgentState,
      P: Level1cParams,
      acc: Level1cRuntime["bodyPairAcc"],
    ) => void;
    type BoundsFn = (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      ellG0: number,
      acc: Level1cRuntime["boundsAcc"],
    ) => void;

    const bodyPairVectors = {
      x_i: { x: "dx", y: "dy" },
      x_j: { x: "xj", y: "yj" },
      b_i: { x: "bx", y: "by" },
      b_j: { x: "bjx", y: "bjy" },
    };
    const bodyPairSymbolMap: Readonly<Record<string, string>> = {
      ...localSymbolMap,
      dx: "dx",
      dy: "dy",
      r_space: "spaceR",
      r_body: "bodyR",
      bjx: "b.bx",
      bjy: "b.by",
    };

    this.bodyKernels = energy.terms
      .filter((t) => t.scope === "body")
      .map((term) => {
        if (!term.expr) {
          throw new Error(`Missing Expr AST for compiled body term "${term.id}".`);
        }
        const decomp = decomposeDomainTerm(
          term.expr,
          "nearbyBodies",
          `integrators.ts :: ${term.id}`,
        );
        if (decomp.aggOp !== "sum") {
          throw new Error(
            `[integrators.ts :: ${term.id}] Body terms must use "sum" aggregation (got "${decomp.aggOp}").`,
          );
        }
        const pairExpr = bin("*", decomp.outerFactor, decomp.aggBody);
        const pairConstants = { ...term.constants, xj: 0, yj: 0 };
        const pairGuard = term.zeroGuard
          ? `${bodyPairSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        const localGuard = term.zeroGuard
          ? `${localSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        const pairDual = compileDualJS<BodyPairFn>({
          argNames: ["dx", "dy", "spaceR", "bodyR", "a", "b", "P", "acc"],
          expr: pairExpr,
          constants: pairConstants,
          vectors: bodyPairVectors,
          wrt: ["dx", "dy"],
          symbolMap: bodyPairSymbolMap,
          energyTarget: "acc.totalF",
          gradTargets: { dx: "acc.dFdx", dy: "acc.dFdy" },
          guard: pairGuard,
          context: `integrators.ts :: body/${term.id} (nearbyBodies)`,
        });
        const resDual =
          decomp.residual !== null
            ? compileDualJS<BoundsFn>({
                argNames: ["a", "P", "gVal", "ellG0", "acc"],
                expr: decomp.residual,
                constants: term.constants,
                vectors: localVectors,
                wrt: localWrt,
                symbolMap: localSymbolMap,
                energyTarget: "acc.totalF",
                gradTargets: localGradTargets,
                guard: localGuard,
                context: `integrators.ts :: body/${term.id} (residual)`,
              })
            : null;
        return {
          id: term.id,
          pairFull: pairDual.full,
          pairGrad: pairDual.grad,
          residualFull: resDual?.full ?? null,
          residualGrad: resDual?.grad ?? null,
        };
      });

    type SiteFn = (
      a: Level1cAgentState,
      P: Level1cParams,
      gVal: number,
      cDist: number,
      cV: number,
      lambdaBio: number,
      siteCount: number,
      siteX: Float64Array,
      siteY: Float64Array,
      siteR: Float64Array,
      siteE: Float64Array,
      acc: Level1cRuntime["needsStepScratch"],
    ) => void;

    const siteVectors = {
      ...localVectors,
      x_s: { x: "xs", y: "ys" },
    };
    const siteSymbolMap: Readonly<Record<string, string>> = {
      ...localSymbolMap,
      ell_g0:
        "Math.log(Math.min(0.96, Math.max(0.04, a.g0)) / (1 - Math.min(0.96, Math.max(0.04, a.g0))))",
      xs: "siteX[sIdx]",
      ys: "siteY[sIdx]",
      R_s: "siteR[sIdx]",
      E_s: "siteE[sIdx]",
      c_dist: "cDist",
      c_v: "cV",
      lambda_bio: "lambdaBio",
    };

    this.siteKernels = energy.terms
      .filter((t) => t.scope === "sites")
      .map((term) => {
        if (!term.expr) {
          throw new Error(`Missing Expr AST for compiled sites term "${term.id}".`);
        }
        const guard = term.zeroGuard
          ? `${siteSymbolMap[term.zeroGuard] ?? term.zeroGuard} > 0`
          : undefined;
        return {
          id: term.id,
          ...compileDualDomainJS<SiteFn>({
            argNames: [
              "a",
              "P",
              "gVal",
              "cDist",
              "cV",
              "lambdaBio",
              "siteCount",
              "siteX",
              "siteY",
              "siteR",
              "siteE",
              "acc",
            ],
            expr: term.expr,
            domain: "sites",
            itemCountExpr: "siteCount",
            indexVar: "sIdx",
            constants: term.constants,
            vectors: siteVectors,
            wrt: localWrt,
            symbolMap: siteSymbolMap,
            energyTarget: "acc.totalF",
            gradTargets: localGradTargets,
            guard,
            context: `integrators.ts :: sites/${term.id}`,
          }),
        };
      });

    const reqExpr = (id: string) => {
      const term = energy.getTerm(id);
      if (!term?.expr) {
        throw new Error(`Missing Expr AST for compiled term "${id}".`);
      }
      return { expr: term.expr, constants: term.constants };
    };

    const worldSpec = reqExpr("world_likelihood");
    const ePatchExpr = extractLetBinding(worldSpec.expr, "E_patch");
    this.kPatchFull = compileClosedFormJS({
      argNames: ["a", "P", "rPatch", "acc"],
      expr: ePatchExpr,
      constants: worldSpec.constants,
      vectors: {
        x_i: { x: "x", y: "y" },
        x_p: { x: "xp", y: "yp" },
        b_i: { x: "bx", y: "by" },
        b_p: { x: "bxp", y: "byp" },
      },
      wrt: ["x", "y", "bx", "by"],
      symbolMap: {
        x: "a.x",
        y: "a.y",
        xp: "P.patchX",
        yp: "P.patchY",
        bx: "a.bx",
        by: "a.by",
        bxp: "P.patchBx",
        byp: "P.patchBy",
        pi_patch: "P.patchStrength",
        r_p: "rPatch",
      },
      energyTarget: "acc.energy",
      gradTargets: { x: "acc.dFdx", y: "acc.dFdy", bx: "acc.dFdbx", by: "acc.dFdby" },
      context: "integrators.ts :: world_likelihood (E_patch)",
    });

    const worldOuterExpr = extractLetBody(worldSpec.expr);
    const worldOuterSymMap = { pi_w: "P.piWorld", e_geom: "geomExp", g_c: "gVal", E_w: "worldErr" };
    const worldOuterGradTargets = { e_geom: "acc.dFdGeom", g_c: "acc.dFdg", E_w: "acc.dFdEw" };
    const worldOuterDual = compileDualJS<Level1cRuntime["kWorldOuterFull"]>({
      argNames: ["P", "geomExp", "gVal", "worldErr", "acc"],
      expr: worldOuterExpr,
      constants: { ...worldSpec.constants, E_patch: 0 },
      wrt: ["e_geom", "g_c", "E_w"],
      symbolMap: worldOuterSymMap,
      energyTarget: "acc.totalF",
      gradTargets: worldOuterGradTargets,
      context: "integrators.ts :: world_likelihood (outer)",
    });
    this.kWorldOuterFull = worldOuterDual.full;
    this.kWorldOuterGrad = worldOuterDual.grad;

    const occRayExpr = findAggBody(extractLetBinding(worldSpec.expr, "e_geom"), "occPeers");
    this.kOccRay = compileClosedFormJS({
      argNames: ["dx", "dy", "ux", "uy", "kOcc", "acc"],
      expr: occRayExpr,
      constants: { ...worldSpec.constants, xj: 0, yj: 0 },
      vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" }, u_m: { x: "ux", y: "uy" } },
      wrt: ["dx", "dy", "K_occ"],
      symbolMap: { dx: "dx", dy: "dy", ux: "ux", uy: "uy", K_occ: "kOcc" },
      energyTarget: "acc.tau",
      gradTargets: { dx: "acc.dTauDx", dy: "acc.dTauDy", K_occ: "acc.dTauDK" },
      guard: "-(dx * ux + dy * uy) > 0",
      context: "integrators.ts :: world_likelihood (occPeers)",
    });

    const agencySpec = reqExpr("agency_empowerment");
    const workCellExpr = unwrapLet(
      extractAggSummand(extractLetBinding(agencySpec.expr, "R_w"), "workCells"),
      "c_ig",
    );
    const workSymMap = {
      w_A: "wA",
      c_ig: "cig",
      c_other: "cOther",
      lam_g: "lam",
      den_other: "denOther",
      alpha_other: "alphaOther",
    };
    this.kWorkCell = compileClosedFormJS({
      argNames: ["wA", "cig", "cOther", "lam", "denOther", "alphaOther", "acc"],
      expr: workCellExpr,
      constants: agencySpec.constants,
      wrt: ["c_ig"],
      symbolMap: workSymMap,
      energyTarget: "acc.rWorldAdd",
      gradTargets: { c_ig: "acc.dfDcW" },
      context: "integrators.ts :: agency_empowerment (workCells)",
    });
    this.kWorkCellEnergy = compileClosedFormJS({
      argNames: ["wA", "cig", "cOther", "lam", "denOther", "alphaOther", "acc"],
      expr: workCellExpr,
      constants: agencySpec.constants,
      wrt: [],
      symbolMap: workSymMap,
      energyTarget: "acc.rWorldAdd",
      gradTargets: {},
      context: "integrators.ts :: agency_empowerment (workCells)",
    });

    const rSocExpr = extractAggSummand(extractLetBinding(agencySpec.expr, "R_soc"), "influencedPeers");
    const rSocConstants = { Z_0: Z0, ...agencySpec.constants };
    const rSocSymMap = {
      K_ij: "K",
      pi_j: "b.piBms",
      w_ji: "wji",
      gain_ji: "gainJI",
      P_bel_j: "b.totalBeliefPrec",
    };
    this.kRSocPeer = compileClosedFormJS({
      argNames: ["K", "b", "wji", "gainJI", "acc"],
      expr: rSocExpr,
      constants: rSocConstants,
      wrt: ["K_ij"],
      symbolMap: rSocSymMap,
      energyTarget: "acc.h",
      gradTargets: { K_ij: "acc.dhDk" },
      context: "integrators.ts :: agency_empowerment (R_soc)",
    });
    this.kRSocEnergy = compileClosedFormJS({
      argNames: ["K", "b", "wji", "gainJI", "acc"],
      expr: rSocExpr,
      constants: rSocConstants,
      wrt: [],
      symbolMap: rSocSymMap,
      energyTarget: "acc.h",
      gradTargets: {},
      context: "integrators.ts :: agency_empowerment (R_soc)",
    });

    const agencyOuterExpr = extractLetBody(agencySpec.expr);
    const agencySymMap = {
      kappa_E: "P.kappaE",
      E_pref: "a.ePref",
      A_aim: "a.actionAim",
      gamma_w: "P.gammaW",
      w_soc: "P.wSoc",
      R_w: "rw",
      R_soc: "rsoc",
    };
    const agencyGradTargets = { R_w: "acc.dFdRw", R_soc: "acc.dFdRsoc" };
    const agencyDual = compileDualJS<Level1cRuntime["kAgencyFull"]>({
      argNames: ["a", "P", "rw", "rsoc", "acc"],
      expr: agencyOuterExpr,
      constants: agencySpec.constants,
      wrt: ["R_w", "R_soc"],
      symbolMap: agencySymMap,
      energyTarget: "acc.totalF",
      gradTargets: agencyGradTargets,
      context: "integrators.ts :: agency_empowerment (outer)",
    });
    this.kAgencyFull = agencyDual.full;
    this.kAgencyGrad = agencyDual.grad;

    assertAllTermsHandled(
      energy.termIds(),
      [
        ...this.localKernels.map((k) => k.id),
        ...this.peerKernels.map((k) => k.id),
        ...this.bodyKernels.map((k) => k.id),
        ...this.siteKernels.map((k) => k.id),
        "world_likelihood",
        "agency_empowerment",
      ],
      "integrators.ts (CPU runtime)",
    );

    const n = state.agents.length;
    const fld = state.field;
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
    this.nEll = !state.sparseMode ? new Float64Array(n * n) : null;
    this.dGeomDx = new Float64Array(n);
    this.dGeomDy = new Float64Array(n);
    this.pairK = !state.sparseMode ? new Float64Array(n * n) : null;
    this.gaussWx = new Float64Array(fld.gridN);
    this.gaussWy = new Float64Array(fld.gridN);
    this.gridSx = new Float64Array(fld.cellCount);
    this.gridSy = new Float64Array(fld.cellCount);
    this.gradBuf = createLevel1cGrad(state.sparseMode ? SPARSE_SLOT_CAPACITY : n);
  }

  public resizeDenseBuffers(nextN: number): void {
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
  }

  public updateGeometryAndFieldState(skipRespPass = false): void {
    const P = this.state.params;
    const agents = this.state.agents;
    const n = agents.length;
    const fld = this.state.field;
    const wA = level1cCellAreaWeight(fld);
    const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);

    if (this.state.sparseMode) {
      syncFlatAgentArrays(this.state);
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
    } else if (this.pairK) {
      const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
      const pk = this.pairK;
      for (let i = 0; i < n; i++) {
        const ai = agents[i]!;
        const rowI = i * n;
        pk[rowI + i] = 0;
        for (let j = i + 1; j < n; j++) {
          const aj = agents[j]!;
          const k = ai.alive && aj.alive ? Math.exp(-ai.pos.distSqTo(aj.pos) * inv2rs2) : 0;
          pk[rowI + j] = k;
          pk[j * n + i] = k;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      if (!a.alive) {
        this.dGeomDx[i] = 0;
        this.dGeomDy[i] = 0;
        a.geomExposure = 1;
        a.effExposure = 0;
        a.actionAim = 0;
        a.totalBeliefPrec = Math.max(1e-4, a.piSelf);
        a.authJacobian = 1;
        a.vPref = 0;
        continue;
      }
      const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(
        this.state,
        i,
        true,
        this.kOccRay,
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
            if (j === i || !agents[j]!.alive) continue;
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
            if (j === -1 || !agents[j]!.alive) continue;
            const d2 = a.pos.distSqTo(agents[j]!.pos);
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
        a.piSelf + P.piWorld * a.effExposure + (a.piBms * INV_Z0) * sumKW,
      );
      const speechPrec = a.piAuth + (a.piConformity * INV_Z0) * sumKW;
      a.authJacobian = speechPrec > 1e-8 ? a.piAuth / speechPrec : 1.0;
      a.vPref = computeAgentTargetSpeed(a, P);
    }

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
      if (!ak.alive) {
        this.state.agentRefX[k] = ak.x;
        this.state.agentRefY[k] = ak.y;
        this.state.agentRefBaseC[k] = 0;
        continue;
      }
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

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      if (!a.alive) {
        a.worldResp = 0;
        a.socialResp = 0;
        a.responsiveness = 0;
        a.empowerment = 0;
        a.agencyDeficit = 0;
        a.vPref = 0;
        continue;
      }
      const baseCi = this.state.agentRefBaseC[i]!;
      let rwSum = 0;

      if (!this.state.sparseMode) {
        const wkAcc = this.workCellAcc;
        for (let g = 0; g < nCells; g++) {
          const dx = a.x - fld.cellX[g]!;
          const dy = a.y - fld.cellY[g]!;
          const kw = Math.exp(-(dx * dx + dy * dy) * inv2rw2);
          const cig = baseCi * kw;
          const cOther = Math.max(0, fld.gridC[g]! - cig);
          const lam = fld.lambda[g]!;
          const denOther = lam + cOther;
          if (lam + cOther + cig > 1e-12 && denOther > 1e-12) {
            wkAcc.rWorldAdd = 0;
            this.kWorkCellEnergy(wA, cig, cOther, lam, denOther, cOther / denOther, wkAcc);
            rwSum += wkAcc.rWorldAdd;
          }
        }
      } else {
        const wkAcc = this.workCellAcc;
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
            const lam = fld.lambda[g]!;
            const denOther = lam + cOther;
            if (lam + cOther + cig > 1e-12 && denOther > 1e-12) {
              wkAcc.rWorldAdd = 0;
              this.kWorkCellEnergy(wA, cig, cOther, lam, denOther, cOther / denOther, wkAcc);
              rwSum += wkAcc.rWorldAdd;
            }
          }
        }
      }
      a.worldResp = P.gammaW * rwSum;

      let rsSum = 0;
      if (!P.commCut) {
        const rsAcc = this.rSocAcc;
        if (!this.state.sparseMode) {
          const ch = this.state.channel!;
          const pk = this.pairK!;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const b = agents[j]!;
            if (!b.alive) continue;
            const K = pk[i * n + j]!;
            const wji = ch.weights[j * n + i]!;
            const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
            rsAcc.h = 0;
            this.kRSocEnergy(K, b, wji, respJI, rsAcc);
            rsSum += rsAcc.h;
          }
        } else {
          const idx = this.state.spatialIndex!;
          const kernel = this.state.socialKernel!;
          const sp = this.state.sparseChannel!;
          idx.forEachNeighbor(i, this.state.posX, this.state.posY, kernel.cutoffRadius, (j, _dx, _dy, d2) => {
            const b = agents[j]!;
            if (!b.alive) return;
            const K = kernel.eval(d2);
            if (K <= 0) return;
            const wji = sp.lookupWeight(j, i, 0);
            if (wji <= 0) return;
            const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
            rsAcc.h = 0;
            this.kRSocEnergy(K, b, wji, respJI, rsAcc);
            rsSum += rsAcc.h;
          });
        }
      }

      a.socialResp = rsSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * a.socialResp);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);
      a.vPref = computeAgentTargetSpeed(a, P);
    }
  }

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
      const bounds = computeArenaBounds(P.arenaRadius, P.arenaAspect);
      if (bounds.isRect) {
        if (a.x > bounds.halfX) a.x -= 0.4 * (a.x - bounds.halfX);
        else if (a.x < -bounds.halfX) a.x += 0.4 * (-bounds.halfX - a.x);
        if (a.y > bounds.halfY) a.y -= 0.4 * (a.y - bounds.halfY);
        else if (a.y < -bounds.halfY) a.y += 0.4 * (-bounds.halfY - a.y);
      } else {
        const r = a.pos.norm();
        if (r > P.arenaRadius && r > 1e-8) {
          const pull = (r - P.arenaRadius) / r;
          a.x -= 0.4 * pull * a.x;
          a.y -= 0.4 * pull * a.y;
        }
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
    let aliveSamples = 0;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      if (!a.alive) continue;
      const sample = this.siteSamples[aliveSamples]!;
      sample.x = a.x;
      sample.y = a.y;
      sample.work = computeNeedsAgentWork(a.actionAim, a.gate, a.vel.norm(), P.cruiseSpeed);
      aliveSamples += 1;
    }
    this.siteSamples.length = aliveSamples;
    if (this.state.resourceGrid.dim === 0) {
      this.state.resourceGrid = createInitialResourceGrid(
        P.arenaRadius,
        42,
        P.arenaAspect,
        recommendedResourceGridDim(n, P.arenaRadius, P.arenaAspect),
      );
    }
    stepResourceGrid(this.state.resourceGrid, this.siteSamples, dt, P.etaW, P.arenaRadius);
  }

  private evalNeedsAgentStep(
    a: Level1cAgentState,
    dt: number,
    cruiseSpeed: number,
    includeEnergy: boolean,
  ): void {
    const grid = this.state.resourceGrid;
    const dim = grid.dim;
    const halfExt = Math.max(0.25, grid.halfExtent);
    const cellSize = (2 * halfExt) / dim;
    const cDist = computeNeedsDistScale(this.state.params.arenaRadius, dim);
    const { dBio, lambdaBio } = computeNeedsBioDrive(a.vitality);
    const cV = computeNeedsPerchPrecision(cruiseSpeed);
    const cellW = computeNeedsCellWeight(cellSize, cDist);
    const scratch = this.needsStepScratch;
    zeroCoordAcc(scratch);
    scratch.intake = 0;
    scratch.dBio = dBio;

    const siteKernels = this.siteKernels;
    let anySiteEnabled = false;
    for (let kIdx = 0; kIdx < siteKernels.length; kIdx++) {
      if (!this.energy.isDisabled(siteKernels[kIdx]!.id)) {
        anySiteEnabled = true;
        break;
      }
    }

    const gxC = clamp(Math.floor((a.x + halfExt) / cellSize), 0, dim - 1);
    const gyC = clamp(Math.floor((a.y + halfExt) / cellSize), 0, dim - 1);
    const minY = Math.max(0, gyC - RESOURCE_STENCIL_HALF);
    const maxY = Math.min(dim - 1, gyC + RESOURCE_STENCIL_HALF);
    const minX = Math.max(0, gxC - RESOURCE_STENCIL_HALF);
    const maxX = Math.min(dim - 1, gxC + RESOURCE_STENCIL_HALF);
    const contactR = 1.35 * cellSize;
    const speed = a.vel.norm();
    const work = computeNeedsAgentWork(a.actionAim, a.gate, speed, cruiseSpeed);

    let siteCount = 0;
    let intake = 0;

    for (let gy = minY; gy <= maxY; gy++) {
      const cy = -halfExt + (gy + 0.5) * cellSize;
      const dy = a.y - cy;
      const rowOff = gy * dim;
      for (let gx = minX; gx <= maxX; gx++) {
        const cellIdx = rowOff + gx;
        const dVal = grid.density[cellIdx]!;
        const uVal = grid.uncertainty[cellIdx] ?? 0;
        if (Math.abs(dVal) <= 0.01 && uVal <= 0.01) continue;
        const cx = -halfExt + (gx + 0.5) * cellSize;
        const dx = a.x - cx;
        const yVal = grid.yieldGrid[cellIdx]!;

        if (anySiteEnabled && siteCount < MAX_LOCAL_RESOURCE_PIXELS) {
          this.siteX[siteCount] = cx;
          this.siteY[siteCount] = cy;
          this.siteReward[siteCount] =
            cellW * computeNeedsPixelPragmaticReward(dVal, yVal, a.socialResp, this.state.params.etaW);
          this.siteEpistemic[siteCount] =
            cellW * computeNeedsPixelEpistemicReward(dVal, uVal);
          siteCount += 1;
        }

        if (Math.abs(dVal) > 0.01) {
          const dist = Math.hypot(dx, dy);
          if (dist < contactR) {
            const isStubborn = dVal < 0;
            const falloff = 1 - dist / contactR;
            const gainRate = isStubborn ? NEEDS_STUBBORN_GAIN_RATE : NEEDS_SOFT_GAIN_RATE;
            intake +=
              gainRate * yVal * Math.min(1, Math.abs(dVal) * 1.4) * (0.25 + 0.75 * falloff) * work;
          }
        }
      }
    }
    intake = Math.min(NEEDS_MAX_INTAKE_RATE, intake);

    if (anySiteEnabled) {
      const P = this.state.params;
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      for (let kIdx = 0; kIdx < siteKernels.length; kIdx++) {
        const sk = siteKernels[kIdx]!;
        if (this.energy.isDisabled(sk.id)) continue;
        if (includeEnergy) {
          sk.full(
            a,
            P,
            gVal,
            cDist,
            cV,
            lambdaBio,
            siteCount,
            this.siteX,
            this.siteY,
            this.siteReward,
            this.siteEpistemic,
            scratch,
          );
        } else {
          sk.grad(
            a,
            P,
            gVal,
            cDist,
            cV,
            lambdaBio,
            siteCount,
            this.siteX,
            this.siteY,
            this.siteReward,
            this.siteEpistemic,
            scratch,
          );
        }
      }
    }

    scratch.intake = intake;
    const speedFrac = speed / Math.max(0.08, cruiseSpeed);
    const drain = 0.02 + 0.014 * Math.min(2.0, speedFrac);
    scratch.vitality = clamp(a.vitality + dt * (intake - drain), 0, 1);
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
      syncFieldEnvOnly(this.state);
    }
    this.updateGeometryAndFieldState(true);
    if (P.needsEnabled) {
      this.syncAndStepNeedsSites(dt);
    }

    const useAgency = !this.energy.isDisabled("agency_empowerment") && P.kappaE > 0;
    const useWorld = !this.energy.isDisabled("world_likelihood");
    const peerKernels = this.peerKernels;
    let anyPeerEnabled = false;
    if (!P.commCut) {
      for (let pi = 0; pi < peerKernels.length; pi++) {
        if (!this.energy.isDisabled(peerKernels[pi]!.id)) {
          anyPeerEnabled = true;
          break;
        }
      }
    }
    const bodyKernels = this.bodyKernels;
    let anyBodyEnabled = false;
    let anyBodyResidualEnabled = false;
    for (let bi = 0; bi < bodyKernels.length; bi++) {
      const bk = bodyKernels[bi]!;
      if (!this.energy.isDisabled(bk.id)) {
        anyBodyEnabled = true;
        if (bk.residualFull) anyBodyResidualEnabled = true;
      }
    }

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

    const lAcc = this.localAcc;
    const pAcc = this.pairAcc;
    const bAcc = this.bodyPairAcc;
    const bdAcc = this.boundsAcc;
    const ptAcc = this.patchAcc;
    const woAcc = this.worldOuterAcc;
    const wkAcc = this.workCellAcc;
    const rsAcc = this.rSocAcc;
    const agAcc = this.agencyAcc;

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const rowOff = i * n;
      if (!a.alive) {
        a.freeEnergy = 0;
        this.nX[i] = a.x;
        this.nY[i] = a.y;
        this.nVx[i] = 0;
        this.nVy[i] = 0;
        this.nBx[i] = a.bx;
        this.nBy[i] = a.by;
        this.nB0x[i] = a.b0x;
        this.nB0y[i] = a.b0y;
        this.nSx[i] = a.sx;
        this.nSy[i] = a.sy;
        this.nGateLogit[i] = a.gateLogit;
        this.nSig2[i] = a.sigma2;
        this.nVitality[i] = 0;
        for (let j = 0; j < n; j++) {
          if (j !== i) nEll[rowOff + j] = -12;
        }
        continue;
      }
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      const geomExp = a.geomExposure;
      const dGeomExpDx = this.dGeomDx[i]!;
      const dGeomExpDy = this.dGeomDy[i]!;

      zeroCoordAcc(lAcc);
      const g0i = clamp(a.g0, 0.04, 0.96);
      const ellG0 = Math.log(g0i / (1 - g0i));
      const localKernels = this.localKernels;
      for (let li = 0; li < localKernels.length; li++) {
        const lk = localKernels[li]!;
        if (this.energy.isDisabled(lk.id)) continue;
        lk.full(a, P, gVal, ellG0, lAcc);
      }
      for (let pi = 0; pi < peerKernels.length; pi++) {
        const pKernel = peerKernels[pi]!;
        if (pKernel.residualFull && !this.energy.isDisabled(pKernel.id)) {
          pKernel.residualFull(a, P, gVal, ellG0, lAcc);
        }
      }

      let totalF = lAcc.totalF;
      let dFdbx = lAcc.dFdbx;
      let dFdby = lAcc.dFdby;
      let dFdsx = lAcc.dFdsx;
      let dFdsy = lAcc.dFdsy;
      let dFdx = lAcc.dFdx;
      let dFdy = lAcc.dFdy;
      let dFdvx = lAcc.dFdvx;
      let dFdvy = lAcc.dFdvy;
      let dFdg = lAcc.dFdg;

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
        const lam = gridLam[gIdx]!;
        const denAll = lam + cOther + cig;
        const denOther = lam + cOther;
        if (denAll > 1e-12 && denOther > 1e-12) {
          wkAcc.rWorldAdd = 0;
          wkAcc.dfDcW = 0;
          this.kWorkCell(wA, cig, cOther, lam, denOther, cOther / denOther, wkAcc);
          rWorldSum += wkAcc.rWorldAdd;
          if (useAgency) {
            const dfDcW = wkAcc.dfDcW;
            dRWorldSumDg += dfDcW * (rwPrefactor * geomExp * kw);
            dRWorldSumDx +=
              dfDcW * (rwPrefactor * gVal * kw * (dGeomExpDx - geomExp * dx * invRw2));
            dRWorldSumDy +=
              dfDcW * (rwPrefactor * gVal * kw * (dGeomExpDy - geomExp * dy * invRw2));
          }
        }
      }
      a.worldErr = worldErr;

      let patchSurprise = 0;
      if (P.patchActive) {
        ptAcc.energy = 0;
        ptAcc.dFdx = 0;
        ptAcc.dFdy = 0;
        ptAcc.dFdbx = 0;
        ptAcc.dFdby = 0;
        this.kPatchFull(a, P, Math.max(1e-6, P.patchRadius), ptAcc);
        patchSurprise = 2 * ptAcc.energy;
        if (useWorld) {
          totalF += ptAcc.energy;
          dFdbx += ptAcc.dFdbx;
          dFdby += ptAcc.dFdby;
          dFdx += ptAcc.dFdx;
          dFdy += ptAcc.dFdy;
        }
      }

      if (useWorld) {
        woAcc.totalF = 0;
        woAcc.dFdGeom = 0;
        woAcc.dFdg = 0;
        woAcc.dFdEw = 0;
        this.kWorldOuterFull(P, geomExp, gVal, worldErr, woAcc);
        totalF += woAcc.totalF;
        dFdbx += 2 * woAcc.dFdEw * wGradBx;
        dFdby += 2 * woAcc.dFdEw * wGradBy;
        dFdx += -woAcc.dFdEw * invRw2 * wGradX + woAcc.dFdGeom * dGeomExpDx;
        dFdy += -woAcc.dFdEw * invRw2 * wGradY + woAcc.dFdGeom * dGeomExpDy;
        dFdg += woAcc.dFdg;
      }

      let rSocSum = 0;
      let dRSocDx = 0;
      let dRSocDy = 0;
      let sumKWSurprise = 0;

      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = agents[j]!;
        if (!b.alive) {
          dFdW[j] = 0;
          continue;
        }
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

          if (anyPeerEnabled) {
            zeroCoordAcc(pAcc);
            pAcc.dFdK = 0;
            pAcc.dFdW = 0;

            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);

            for (let pi = 0; pi < peerKernels.length; pi++) {
              const pKernel = peerKernels[pi]!;
              if (this.energy.isDisabled(pKernel.id)) continue;
              pKernel.full(a, b, P, gVal, ellG0, K, w, ellPrior, pAcc);
            }

            totalF += pAcc.totalF;
            dFdbx += pAcc.dFdbx;
            dFdby += pAcc.dFdby;
            dFdsx += pAcc.dFdsx;
            dFdsy += pAcc.dFdsy;
            dFdvx += pAcc.dFdvx;
            dFdvy += pAcc.dFdvy;
            dFdg += pAcc.dFdg;
            const dK = -K * invRs2 * pAcc.dFdK;
            dFdx += dK * dx + pAcc.dFdx;
            dFdy += dK * dy + pAcc.dFdy;
            dW += pAcc.dFdW;
          }

          const wji = ch.weights[j * n + i]!;
          const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
          rsAcc.h = 0;
          rsAcc.dhDk = 0;
          this.kRSocPeer(K, b, wji, respJI, rsAcc);
          rSocSum += rsAcc.h;
          if (useAgency) {
            const dRSocDKFactor = -K * invRs2 * rsAcc.dhDk;
            dRSocDx += dRSocDKFactor * dx;
            dRSocDy += dRSocDKFactor * dy;
          }
        }
        dFdW[j] = dW;

        if (anyBodyEnabled) {
          const d2 = dx * dx + dy * dy;
          const bodyCutR = Math.max(spaceR, P.bodyRadius);
          if (d2 < bodyCutR * bodyCutR) {
            bAcc.totalF = 0;
            bAcc.dFdx = 0;
            bAcc.dFdy = 0;
            for (let bi = 0; bi < bodyKernels.length; bi++) {
              const bk = bodyKernels[bi]!;
              if (!this.energy.isDisabled(bk.id)) {
                bk.pairFull(dx, dy, spaceR, P.bodyRadius, a, b, P, bAcc);
              }
            }
            totalF += bAcc.totalF;
            dFdx += bAcc.dFdx;
            dFdy += bAcc.dFdy;
          }
        }
      }

      a.worldResp = P.gammaW * rWorldSum;
      a.socialResp = rSocSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * rSocSum);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);

      if (useAgency) {
        agAcc.totalF = 0;
        agAcc.dFdRw = 0;
        agAcc.dFdRsoc = 0;
        this.kAgencyFull(a, P, rWorldSum, rSocSum, agAcc);
        totalF += agAcc.totalF;
        dFdg += agAcc.dFdRw * dRWorldSumDg;
        dFdx += agAcc.dFdRw * dRWorldSumDx + agAcc.dFdRsoc * dRSocDx;
        dFdy += agAcc.dFdRw * dRWorldSumDy + agAcc.dFdRsoc * dRSocDy;
      }

      if (anyBodyResidualEnabled) {
        zeroCoordAcc(bdAcc);
        for (let bi = 0; bi < bodyKernels.length; bi++) {
          const bk = bodyKernels[bi]!;
          if (bk.residualFull && !this.energy.isDisabled(bk.id)) {
            bk.residualFull(a, P, gVal, ellG0, bdAcc);
          }
        }
        totalF += bdAcc.totalF;
        dFdbx += bdAcc.dFdbx;
        dFdby += bdAcc.dFdby;
        dFdsx += bdAcc.dFdsx;
        dFdsy += bdAcc.dFdsy;
        dFdvx += bdAcc.dFdvx;
        dFdvy += bdAcc.dFdvy;
        dFdx += bdAcc.dFdx;
        dFdy += bdAcc.dFdy;
        dFdg += bdAcc.dFdg;
      }

      if (P.needsEnabled) {
        this.evalNeedsAgentStep(a, dt, P.cruiseSpeed, true);
        totalF += this.needsStepScratch.totalF;
        dFdbx += this.needsStepScratch.dFdbx;
        dFdby += this.needsStepScratch.dFdby;
        dFdsx += this.needsStepScratch.dFdsx;
        dFdsy += this.needsStepScratch.dFdsy;
        dFdvx += this.needsStepScratch.dFdvx;
        dFdvy += this.needsStepScratch.dFdvy;
        dFdx += this.needsStepScratch.dFdx;
        dFdy += this.needsStepScratch.dFdy;
        dFdg += this.needsStepScratch.dFdg;
        this.nVitality[i] = this.needsStepScratch.vitality;
      }

      a.freeEnergy = totalF;

      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * dFdbx + (this.rng() - 0.5) * dt * P.noiseB;
      let dbyStep = -dt * kRate * dFdby + (this.rng() - 0.5) * dt * P.noiseB;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext = this.pinnedBeliefId === i ? a.bx : clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext = this.pinnedBeliefId === i ? a.by : clamp(a.by + dbyStep, -1.2, 1.2);

      this.nB0x[i] = this.pinnedBeliefId === i ? a.b0x : a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] = this.pinnedBeliefId === i ? a.b0y : a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

      let dsxStep = -dt * 1.6 * dFdsx;
      let dsyStep = -dt * 1.6 * dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      const sxNext = clamp(a.sx + dsxStep, -1.2, 1.2);
      const syNext = clamp(a.sy + dsyStep, -1.2, 1.2);

      const dq = clamp(-dt * P.kappaQ * dFdg, -0.35, 0.35);
      this.nGateLogit[i] = clamp(a.gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

      let ax = -P.mobilityX * dFdx - 1.15 * dFdvx;
      let ay = -P.mobilityX * dFdy - 1.15 * dFdvy;
      const effNoiseX = P.noiseX;
      if (effNoiseX > 0) {
        ax += (this.rng() - 0.5) * 2 * effNoiseX * 4;
        ay += (this.rng() - 0.5) * 2 * effNoiseX * 4;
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

      const piW = P.piWorld * a.effExposure;
      const socEnergy = (a.piBms / Z0) * sumKWSurprise;
      const errVol = P.needsEnabled ? this.needsStepScratch.dBio : 0;
      const harvestPrec = P.needsEnabled ? NEEDS_BIO_PREC * Math.max(0, this.needsStepScratch.intake) : 0;
      const vol =
        LEVEL1C_MIN_SIG2 +
        piW * (0.19 + 2.2 * worldErr) +
        0.75 * socEnergy +
        patchSurprise +
        errVol;
      const targetSig2 = clamp(
        vol / (a.totalBeliefPrec + harvestPrec),
        LEVEL1C_MIN_SIG2,
        LEVEL1C_MAX_SIG2,
      );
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

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      a.pos.set(this.nX[i]!, this.nY[i]!);
      a.vel.set(this.nVx[i]!, this.nVy[i]!);
      a.belief.set(this.nBx[i]!, this.nBy[i]!);
      a.anchor.set(this.nB0x[i]!, this.nB0y[i]!);
      a.speech.set(this.nSx[i]!, this.nSy[i]!);
      a.gateLogit = this.nGateLogit[i]!;
      a.gate = sigmoid(a.gateLogit);
      a.sigma2 = this.nSig2[i]!;
      a.maskGap = clamp(0.5 * a.speech.distTo(a.belief), 0, 1);
      if (P.needsEnabled) {
        a.vitality = this.nVitality[i]!;
        if (a.vitality <= NEEDS_DEAD_VITALITY_EPS) {
          a.alive = false;
          a.vitality = 0;
          a.vx = 0;
          a.vy = 0;
        }
      }

      const rowOff = i * n;
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        ell[rowOff + j] = nEll[rowOff + j]!;
        ch.weights[rowOff + j] = P.commCut ? 0 : sigmoid(ell[rowOff + j]!);
      }
    }
  }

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
      syncFieldEnvOnly(this.state);
    }
    this.updateGeometryAndFieldState(true);
    if (P.needsEnabled) {
      this.syncAndStepNeedsSites(dt);
    }

    const useBms =
      !P.commCut &&
      this.energy.hasTerm("social_belief_bms") &&
      !this.energy.isDisabled("social_belief_bms");
    const useAgency = !this.energy.isDisabled("agency_empowerment") && P.kappaE > 0;
    const useWorld = !this.energy.isDisabled("world_likelihood");
    const peerKernels = this.peerKernels;
    let anyPeerEnabled = false;
    if (!P.commCut) {
      for (let pi = 0; pi < peerKernels.length; pi++) {
        if (!this.energy.isDisabled(peerKernels[pi]!.id)) {
          anyPeerEnabled = true;
          break;
        }
      }
    }
    const bodyKernels = this.bodyKernels;
    let anyBodyEnabled = false;
    let anyBodyResidualEnabled = false;
    for (let bi = 0; bi < bodyKernels.length; bi++) {
      const bk = bodyKernels[bi]!;
      if (!this.energy.isDisabled(bk.id)) {
        anyBodyEnabled = true;
        if (bk.residualGrad) anyBodyResidualEnabled = true;
      }
    }

    const wA = level1cCellAreaWeight(fld);
    const invRw2 = 1 / (P.worldRadius * P.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const spaceR = effectiveSpaceRadius(P.bodyRadius);
    const fusedQueryR = Math.max(socialK.cutoffRadius, spaceR, P.bodyRadius);
    const gridN = fld.gridN;
    const halfExt = fld.halfExtent;
    const delta = fld.delta;
    const invDelta = 1 / delta;
    const stencilCells = Math.ceil((3.2 * P.worldRadius) * invDelta);
    const gWx = this.gaussWx;
    const gWy = this.gaussWy;
    const fldCellX = fld.cellX;
    const fldCellY = fld.cellY;
    const fldZx = fld.zx;
    const fldZy = fld.zy;
    const fldGridC = fld.gridC;
    const fldLam = fld.lambda;
    const posX = this.state.posX;
    const posY = this.state.posY;
    const slotGradW = this.gradBuf.dFdW;
    const cap = sp.slotCapacity;
    const needFieldLoop = useWorld || useAgency;

    const lAcc = this.localAcc;
    const pAcc = this.pairAcc;
    const bAcc = this.bodyPairAcc;
    const bdAcc = this.boundsAcc;
    const ptAcc = this.patchAcc;
    const woAcc = this.worldOuterAcc;
    const wkAcc = this.workCellAcc;
    const rsAcc = this.rSocAcc;
    const agAcc = this.agencyAcc;

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      if (!a.alive) {
        a.freeEnergy = 0;
        this.nX[i] = a.x;
        this.nY[i] = a.y;
        this.nVx[i] = 0;
        this.nVy[i] = 0;
        this.nBx[i] = a.bx;
        this.nBy[i] = a.by;
        this.nB0x[i] = a.b0x;
        this.nB0y[i] = a.b0y;
        this.nSx[i] = a.sx;
        this.nSy[i] = a.sy;
        this.nGateLogit[i] = a.gateLogit;
        this.nSig2[i] = a.sigma2;
        this.nVitality[i] = 0;
        continue;
      }
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      const geomExp = a.geomExposure;
      const dGeomExpDx = this.dGeomDx[i]!;
      const dGeomExpDy = this.dGeomDy[i]!;

      zeroCoordAcc(lAcc);
      const g0i = clamp(a.g0, 0.04, 0.96);
      const ellG0 = Math.log(g0i / (1 - g0i));
      const localKernels = this.localKernels;
      for (let li = 0; li < localKernels.length; li++) {
        const lk = localKernels[li]!;
        if (this.energy.isDisabled(lk.id)) continue;
        lk.grad(a, P, gVal, ellG0, lAcc);
      }
      for (let pi = 0; pi < peerKernels.length; pi++) {
        const pKernel = peerKernels[pi]!;
        if (pKernel.residualGrad && !this.energy.isDisabled(pKernel.id)) {
          pKernel.residualGrad(a, P, gVal, ellG0, lAcc);
        }
      }

      let dFdbx = lAcc.dFdbx;
      let dFdby = lAcc.dFdby;
      let dFdsx = lAcc.dFdsx;
      let dFdsy = lAcc.dFdsy;
      let dFdx = lAcc.dFdx;
      let dFdy = lAcc.dFdy;
      let dFdvx = lAcc.dFdvx;
      let dFdvy = lAcc.dFdvy;
      let dFdg = lAcc.dFdg;

      let worldErr = 0;
      let rWorldSum = 0;
      let dRWorldDg = 0;
      let dRWorldDx = 0;
      let dRWorldDy = 0;
      if (needFieldLoop) {
        const rwPrefactor = P.etaW * a.actionAim;
        const baseCi = rwPrefactor * geomExp * gVal;
        let wGradBx = 0;
        let wGradBy = 0;
        let wGradX = 0;
        let wGradY = 0;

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

        for (let gy = y0; gy <= y1; gy++) {
          const row = gy * gridN;
          const wy = gWy[gy]!;
          for (let gx = x0; gx <= x1; gx++) {
            const g = row + gx;
            const dx = a.x - fldCellX[g]!;
            const dy = a.y - fldCellY[g]!;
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
              const lam = fldLam[g]!;
              const denOther = lam + cOther;
              if (lam + cOther + cig > 1e-12 && denOther > 1e-12) {
                wkAcc.rWorldAdd = 0;
                wkAcc.dfDcW = 0;
                this.kWorkCell(wA, cig, cOther, lam, denOther, cOther / denOther, wkAcc);
                const dfDcW = wkAcc.dfDcW;
                rWorldSum += wkAcc.rWorldAdd;
                dRWorldDg += dfDcW * (rwPrefactor * geomExp * kw);
                dRWorldDx +=
                  dfDcW * (rwPrefactor * gVal * kw * (dGeomExpDx - geomExp * dx * invRw2));
                dRWorldDy +=
                  dfDcW * (rwPrefactor * gVal * kw * (dGeomExpDy - geomExp * dy * invRw2));
              }
            }
          }
        }

        if (useWorld) {
          woAcc.dFdGeom = 0;
          woAcc.dFdg = 0;
          woAcc.dFdEw = 0;
          this.kWorldOuterGrad(P, geomExp, gVal, worldErr, woAcc);
          dFdbx += 2 * woAcc.dFdEw * wGradBx;
          dFdby += 2 * woAcc.dFdEw * wGradBy;
          dFdx += -woAcc.dFdEw * invRw2 * wGradX + woAcc.dFdGeom * dGeomExpDx;
          dFdy += -woAcc.dFdEw * invRw2 * wGradY + woAcc.dFdGeom * dGeomExpDy;
          dFdg += woAcc.dFdg;
        }
      }

      let patchSurprise = 0;
      if (P.patchActive) {
        ptAcc.energy = 0;
        ptAcc.dFdx = 0;
        ptAcc.dFdy = 0;
        ptAcc.dFdbx = 0;
        ptAcc.dFdby = 0;
        this.kPatchFull(a, P, Math.max(1e-6, P.patchRadius), ptAcc);
        patchSurprise = 2 * ptAcc.energy;
        if (useWorld) {
          dFdbx += ptAcc.dFdbx;
          dFdby += ptAcc.dFdby;
          dFdx += ptAcc.dFdx;
          dFdy += ptAcc.dFdy;
        }
      }

      let rSocSum = 0;
      let dRSocDx = 0;
      let dRSocDy = 0;
      const needSocialAgency = useAgency && !P.commCut;
      if (needSocialAgency || anyBodyEnabled) {
        const bodyCutR = Math.max(spaceR, P.bodyRadius);
        const spaceR2 = bodyCutR * bodyCutR;
        const socialCut2 = socialK.cutoffRadius2;
        idx.forEachNeighbor(i, posX, posY, fusedQueryR, (j, dx, dy, d2) => {
          const b = agents[j]!;
          if (!b.alive) return;
          if (needSocialAgency && d2 < socialCut2) {
            socialK.evalAndGradFactor(d2, kOut);
            if (kOut.k > 0) {
              const wji = sp.lookupWeight(j, i, 0);
              if (wji > 0) {
                rsAcc.h = 0;
                rsAcc.dhDk = 0;
                this.kRSocPeer(
                  kOut.k,
                  b,
                  wji,
                  level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2),
                  rsAcc,
                );
                rSocSum += rsAcc.h;
                dRSocDx += kOut.dKFactor * rsAcc.dhDk * dx;
                dRSocDy += kOut.dKFactor * rsAcc.dhDk * dy;
              }
            }
          }
          if (anyBodyEnabled && d2 < spaceR2) {
            bAcc.dFdx = 0;
            bAcc.dFdy = 0;
            for (let bi = 0; bi < bodyKernels.length; bi++) {
              const bk = bodyKernels[bi]!;
              if (!this.energy.isDisabled(bk.id)) {
                bk.pairGrad(dx, dy, spaceR, P.bodyRadius, a, agents[j]!, P, bAcc);
              }
            }
            dFdx += bAcc.dFdx;
            dFdy += bAcc.dFdy;
          }
        });
      }

      a.worldResp = P.gammaW * rWorldSum;
      a.socialResp = rSocSum;
      a.responsiveness = Math.tanh(a.worldResp + P.wSoc * rSocSum);
      a.empowerment = clamp(a.actionAim * a.responsiveness, 0, 1);
      a.agencyDeficit = Math.max(0, a.ePref - a.empowerment);

      if (useAgency && a.agencyDeficit > 0) {
        agAcc.dFdRw = 0;
        agAcc.dFdRsoc = 0;
        this.kAgencyGrad(a, P, rWorldSum, rSocSum, agAcc);
        dFdg += agAcc.dFdRw * dRWorldDg;
        dFdx += agAcc.dFdRw * dRWorldDx + agAcc.dFdRsoc * dRSocDx;
        dFdy += agAcc.dFdRw * dRWorldDy + agAcc.dFdRsoc * dRSocDy;
      }

      let sumKWSurprise = 0;
      if (anyPeerEnabled) {
        const base = i * cap;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const slotIdx = base + s;
          const j = peers[slotIdx]!;
          if (j === -1) continue;
          const b = agents[j]!;
          if (!b.alive) {
            slotGradW[s] = 0;
            continue;
          }
          const w = weights[slotIdx]!;
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const d2 = dx * dx + dy * dy;

          if (d2 < socialK.cutoffRadius2) {
            socialK.evalAndGradFactor(d2, kOut);
            const K = kOut.k;
            const dbx = a.bx - b.sx;
            const dby = a.by - b.sy;
            sumKWSurprise += K * w * (dbx * dbx + dby * dby);

            zeroCoordAcc(pAcc);
            pAcc.dFdK = 0;
            pAcc.dFdW = 0;

            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);

            for (let pi = 0; pi < peerKernels.length; pi++) {
              const pKernel = peerKernels[pi]!;
              if (this.energy.isDisabled(pKernel.id)) continue;
              pKernel.grad(a, b, P, gVal, ellG0, K, w, ellPrior, pAcc);
            }

            dFdbx += pAcc.dFdbx;
            dFdby += pAcc.dFdby;
            dFdsx += pAcc.dFdsx;
            dFdsy += pAcc.dFdsy;
            dFdvx += pAcc.dFdvx;
            dFdvy += pAcc.dFdvy;
            dFdg += pAcc.dFdg;
            dFdx += kOut.dKFactor * pAcc.dFdK * dx + pAcc.dFdx;
            dFdy += kOut.dKFactor * pAcc.dFdK * dy + pAcc.dFdy;
            slotGradW[s] = pAcc.dFdW;
          } else if (useBms) {
            const igIJ = bayesianInfoGain(a.sigma2, b.sigma2, a.sigmaSoc2, 2);
            const igJI = bayesianInfoGain(b.sigma2, a.sigma2, a.sigmaSoc2, 2);
            const ellPrior = clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
            slotGradW[s] = INV_Z0 * exactBernoulliKLLogitGradW(w, ellPrior);
          } else {
            slotGradW[s] = 0;
          }
        }
        sp.stepTrustFromSlotGrad(i, slotGradW, dt, 3.2 * Z0, -6.0, 6.0);
        if ((this.state.stepCount & 7) === 0) {
          sp.evictRelaxedOutOfRange(i, this.state.posX, this.state.posY, this.state.sig2Arr, 1e-6);
        }
      }

      if (anyBodyResidualEnabled) {
        zeroCoordAcc(bdAcc);
        for (let bi = 0; bi < bodyKernels.length; bi++) {
          const bk = bodyKernels[bi]!;
          if (bk.residualGrad && !this.energy.isDisabled(bk.id)) {
            bk.residualGrad(a, P, gVal, ellG0, bdAcc);
          }
        }
        dFdbx += bdAcc.dFdbx;
        dFdby += bdAcc.dFdby;
        dFdsx += bdAcc.dFdsx;
        dFdsy += bdAcc.dFdsy;
        dFdvx += bdAcc.dFdvx;
        dFdvy += bdAcc.dFdvy;
        dFdx += bdAcc.dFdx;
        dFdy += bdAcc.dFdy;
        dFdg += bdAcc.dFdg;
      }

      a.worldErr = worldErr;

      if (P.needsEnabled) {
        this.evalNeedsAgentStep(a, dt, P.cruiseSpeed, false);
        dFdbx += this.needsStepScratch.dFdbx;
        dFdby += this.needsStepScratch.dFdby;
        dFdsx += this.needsStepScratch.dFdsx;
        dFdsy += this.needsStepScratch.dFdsy;
        dFdvx += this.needsStepScratch.dFdvx;
        dFdvy += this.needsStepScratch.dFdvy;
        dFdx += this.needsStepScratch.dFdx;
        dFdy += this.needsStepScratch.dFdy;
        dFdg += this.needsStepScratch.dFdg;
        this.nVitality[i] = this.needsStepScratch.vitality;
      }

      const kRate = 0.22 + 1.65 * a.sigma2;
      let dbxStep = -dt * kRate * dFdbx + (this.rng() - 0.5) * dt * P.noiseB;
      let dbyStep = -dt * kRate * dFdby + (this.rng() - 0.5) * dt * P.noiseB;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext = this.pinnedBeliefId === i ? a.bx : clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext = this.pinnedBeliefId === i ? a.by : clamp(a.by + dbyStep, -1.2, 1.2);
      this.nB0x[i] = this.pinnedBeliefId === i ? a.b0x : a.b0x + dt * P.priorLearnRate * (bxNext - a.b0x);
      this.nB0y[i] = this.pinnedBeliefId === i ? a.b0y : a.b0y + dt * P.priorLearnRate * (byNext - a.b0y);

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
      const effNoiseX = P.noiseX;
      if (effNoiseX > 0) {
        ax += (this.rng() - 0.5) * 2 * effNoiseX * 4;
        ay += (this.rng() - 0.5) * 2 * effNoiseX * 4;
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

      const piW = P.piWorld * a.effExposure;
      const socEnergy = (a.piBms / Z0) * sumKWSurprise;
      const errVol = P.needsEnabled ? this.needsStepScratch.dBio : 0;
      const harvestPrec = P.needsEnabled ? NEEDS_BIO_PREC * Math.max(0, this.needsStepScratch.intake) : 0;
      const vol =
        LEVEL1C_MIN_SIG2 +
        piW * (0.19 + 2.2 * worldErr) +
        0.75 * socEnergy +
        patchSurprise +
        errVol;
      const targetSig2 = clamp(
        vol / (a.totalBeliefPrec + harvestPrec),
        LEVEL1C_MIN_SIG2,
        LEVEL1C_MAX_SIG2,
      );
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

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      a.pos.set(this.nX[i]!, this.nY[i]!);
      a.vel.set(this.nVx[i]!, this.nVy[i]!);
      a.belief.set(this.nBx[i]!, this.nBy[i]!);
      a.anchor.set(this.nB0x[i]!, this.nB0y[i]!);
      a.speech.set(this.nSx[i]!, this.nSy[i]!);
      a.gateLogit = this.nGateLogit[i]!;
      a.gate = sigmoid(a.gateLogit);
      a.sigma2 = this.nSig2[i]!;
      a.maskGap = clamp(0.5 * a.speech.distTo(a.belief), 0, 1);
      if (P.needsEnabled) {
        a.vitality = this.nVitality[i]!;
        if (a.vitality <= NEEDS_DEAD_VITALITY_EPS) {
          a.alive = false;
          a.vitality = 0;
          a.vx = 0;
          a.vy = 0;
        }
      }
    }
  }
}
