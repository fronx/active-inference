/**
 * Internal Double-Buffered CPU Integrators & Quasistatic Runtime for Level 1c.
 *
 * Implements exact Pass-1 dense physics (`N <= 120`) and Tier-1 O(N * k) spatial-hashed
 * sparse physics (`N > 120`) + `Needs` foraging & exponential-Euler field relaxation
 * without polluting the declarative model specification in `level1cModel.ts`.
 *
 * Strictly zero imports from `../engine/*`.
 */

import type { CompositeFreeEnergy } from "../../../../packages/aif-ts/src/dsl/energy.js";
import { compileClosedFormJS } from "../../../../packages/aif-ts/src/math/compileExpr.js";
import {
  bayesianInfoGain,
  bernoulliKL,
  bernoulliKLGrad,
  clamp,
  sigmoid,
  welschWeight,
} from "../../../../packages/aif-ts/src/math/kalman.js";
import { exactBernoulliKLLogitGradW } from "../../../../packages/aif-ts/src/spatial/sparseChannel.js";
import {
  createInitialResourceSites,
  stepResourceSites,
  type SiteGatherSample,
} from "../level1cNeeds.js";
import {
  ARENA_K,
  BELIEF_BOUND_K,
  BELIEF_BOUND_R,
  BODY_K,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  INV_Z0,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  PRIOR_LOGIT_BIAS,
  SIGMA_REF2,
  SPACE_K,
  SPARSE_SLOT_CAPACITY,
  Z0,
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
} from "./worldField.js";

/** Shared helper computing target speed with optional Needs hunger mobilization lift. */
export function computeAgentTargetSpeed(a: Level1cAgentState, P: Level1cParams): number {
  const needsActive = Boolean(P.needsEnabled);
  const urgency = needsActive ? clamp(1 - a.vitality, 0, 1) : 0;
  const mobLift = needsActive ? P.cruiseSpeed * a.actionAim * (0.28 + 0.72 * urgency) : 0;
  return Math.max(P.cruiseSpeed * a.actionAim * a.authJacobian, mobLift);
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
  private readonly needsScores = new Float64Array(6);
  private readonly needsStepScratch = { dg: 0, dx: 0, dy: 0, vitality: 0.78 };
  private readonly localAcc = {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdg: 0,
  };

  private readonly kIdFull: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kIdGrad: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kAuthFull: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kAuthGrad: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kRingFull: (a: Level1cAgentState, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kRingGrad: (a: Level1cAgentState, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kBinFull: (a: Level1cAgentState, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kBinGrad: (a: Level1cAgentState, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kSpeedFull: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kSpeedGrad: (a: Level1cAgentState, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kGateFull: (gVal: number, ellG0: number, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;
  private readonly kGateGrad: (gVal: number, ellG0: number, P: Level1cParams, acc: Level1cRuntime["localAcc"]) => void;

  constructor(
    state: Level1cState,
    energy: CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>,
    rng: () => number,
  ) {
    this.state = state;
    this.energy = energy;
    this.rng = rng;

    const gradTargets = {
      bx: "acc.dFdbx",
      by: "acc.dFdby",
      sx: "acc.dFdsx",
      sy: "acc.dFdsy",
      vx: "acc.dFdvx",
      vy: "acc.dFdvy",
      g_i: "acc.dFdg",
    };

    const reqExpr = (id: string) => {
      const term = energy.getTerm(id);
      if (!term?.expr) {
        throw new Error(`Missing Expr AST for compiled local term "${id}".`);
      }
      return { expr: term.expr, constants: term.constants };
    };

    const idSpec = reqExpr("identity_anchor");
    this.kIdFull = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...idSpec,
      vectors: { b_i: { x: "bx", y: "by" }, b0_i: { x: "b0x", y: "b0y" } },
      wrt: ["bx", "by"],
      symbolMap: { pi_self: "a.piSelf", bx: "a.bx", by: "a.by", b0x: "a.b0x", b0y: "a.b0y" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kIdGrad = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...idSpec,
      vectors: { b_i: { x: "bx", y: "by" }, b0_i: { x: "b0x", y: "b0y" } },
      wrt: ["bx", "by"],
      symbolMap: { pi_self: "a.piSelf", bx: "a.bx", by: "a.by", b0x: "a.b0x", b0y: "a.b0y" },
      includeEnergy: false,
      gradTargets,
    });

    const authSpec = reqExpr("authenticity_cost");
    this.kAuthFull = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...authSpec,
      vectors: { s_i: { x: "sx", y: "sy" }, b_i: { x: "bx", y: "by" } },
      wrt: ["sx", "sy", "bx", "by"],
      symbolMap: { pi_auth: "a.piAuth", sx: "a.sx", sy: "a.sy", bx: "a.bx", by: "a.by" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kAuthGrad = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...authSpec,
      vectors: { s_i: { x: "sx", y: "sy" }, b_i: { x: "bx", y: "by" } },
      wrt: ["sx", "sy", "bx", "by"],
      symbolMap: { pi_auth: "a.piAuth", sx: "a.sx", sy: "a.sy", bx: "a.bx", by: "a.by" },
      includeEnergy: false,
      gradTargets,
    });

    const ringSpec = reqExpr("conviction_ring");
    this.kRingFull = compileClosedFormJS({
      argNames: ["a", "P", "acc"],
      ...ringSpec,
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { k_ring: "P.kRing", bx: "a.bx", by: "a.by" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kRingGrad = compileClosedFormJS({
      argNames: ["a", "P", "acc"],
      ...ringSpec,
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { k_ring: "P.kRing", bx: "a.bx", by: "a.by" },
      includeEnergy: false,
      gradTargets,
    });

    const binSpec = reqExpr("binary_worldview");
    this.kBinFull = compileClosedFormJS({
      argNames: ["a", "P", "acc"],
      ...binSpec,
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { g_bin: "P.gBinary", bx: "a.bx", by: "a.by" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kBinGrad = compileClosedFormJS({
      argNames: ["a", "P", "acc"],
      ...binSpec,
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { g_bin: "P.gBinary", bx: "a.bx", by: "a.by" },
      includeEnergy: false,
      gradTargets,
    });

    const speedSpec = reqExpr("kinetic_self_propulsion");
    this.kSpeedFull = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...speedSpec,
      vectors: { v_i: { x: "vx", y: "vy" } },
      wrt: ["vx", "vy"],
      symbolMap: { v_pref: "a.vPref", vx: "a.vx", vy: "a.vy" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kSpeedGrad = compileClosedFormJS({
      argNames: ["a", "acc"],
      ...speedSpec,
      vectors: { v_i: { x: "vx", y: "vy" } },
      wrt: ["vx", "vy"],
      symbolMap: { v_pref: "a.vPref", vx: "a.vx", vy: "a.vy" },
      includeEnergy: false,
      gradTargets,
    });

    const gateSpec = reqExpr("sensory_gate_kl");
    this.kGateFull = compileClosedFormJS({
      argNames: ["gVal", "ellG0", "P", "acc"],
      ...gateSpec,
      vectors: {},
      wrt: ["g_i"],
      symbolMap: { kappa_g: "P.kappaG", g_i: "gVal", ell_g0: "ellG0" },
      energyTarget: "acc.totalF",
      gradTargets,
    });
    this.kGateGrad = compileClosedFormJS({
      argNames: ["gVal", "ellG0", "P", "acc"],
      ...gateSpec,
      vectors: {},
      wrt: ["g_i"],
      symbolMap: { kappa_g: "P.kappaG", g_i: "gVal", ell_g0: "ellG0" },
      includeEnergy: false,
      gradTargets,
    });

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
          const k = Math.exp(-ai.pos.distSqTo(aj.pos) * inv2rs2);
          pk[rowI + j] = k;
          pk[j * n + i] = k;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(this.state, i, true);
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
            rsSum += ((b.piBms * INV_Z0) * K * wji * respJI) / b.totalBeliefPrec;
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
            rsSum += ((b.piBms * INV_Z0) * K * wji * respJI) / b.totalBeliefPrec;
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
      const r = a.pos.norm();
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

    for (let sIdx = 0; sIdx < siteCount; sIdx++) {
      const s = sites[sIdx]!;
      const dx = a.x - s.x;
      const dy = a.y - s.y;
      const d = Math.hypot(dx, dy);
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

    const speedFrac = a.vel.norm() / Math.max(0.08, cruiseSpeed);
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
      syncFieldEnvOnly(this.state);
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

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      const geomExp = a.geomExposure;
      const dGeomExpDx = this.dGeomDx[i]!;
      const dGeomExpDy = this.dGeomDy[i]!;

      lAcc.totalF = 0;
      lAcc.dFdbx = 0;
      lAcc.dFdby = 0;
      lAcc.dFdsx = 0;
      lAcc.dFdsy = 0;
      lAcc.dFdvx = 0;
      lAcc.dFdvy = 0;
      lAcc.dFdg = 0;
      if (useIdentity) this.kIdFull(a, lAcc);
      if (useAuth) this.kAuthFull(a, lAcc);
      if (useRing) this.kRingFull(a, P, lAcc);
      if (useBinary) this.kBinFull(a, P, lAcc);
      if (useSpeed) this.kSpeedFull(a, lAcc);
      if (useGateKl) {
        const g0i = clamp(a.g0, 0.04, 0.96);
        this.kGateFull(gVal, Math.log(g0i / (1 - g0i)), P, lAcc);
      }

      let totalF = lAcc.totalF;
      let dFdbx = lAcc.dFdbx;
      let dFdby = lAcc.dFdby;
      let dFdsx = lAcc.dFdsx;
      let dFdsy = lAcc.dFdsy;
      let dFdx = 0;
      let dFdy = 0;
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
            totalF += INV_Z0 * (K * pairE + bernoulliKL(w, ellPrior));

            const bWeight = w + (1 - w) * a.eOut * expNegErrB;
            dFdbx += INV_Z0 * K * bWeight * a.piBms * dbx;
            dFdby += INV_Z0 * K * bWeight * a.piBms * dby;
            dFdvx += INV_Z0 * K * w * P.velAlign * dvx;
            dFdvy += INV_Z0 * K * w * P.velAlign * dvy;

            const dK = -INV_Z0 * K * invRs2 * pairE;
            dFdx += dK * dx;
            dFdy += dK * dy;
            dW += INV_Z0 * (K * (eIn - a.eOut * psi) + bernoulliKLGrad(w, ellPrior));
          }

          if (agentUseConf) {
            const dsx = a.sx - b.sx;
            const dsy = a.sy - b.sy;
            const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
            totalF += INV_Z0 * K * w * errS;
            dFdsx += INV_Z0 * K * w * a.piConformity * dsx;
            dFdsy += INV_Z0 * K * w * a.piConformity * dsy;
            const dK = -INV_Z0 * K * invRs2 * w * errS;
            dFdx += dK * dx;
            dFdy += dK * dy;
            dW += INV_Z0 * K * errS;
          }

          const wji = ch.weights[j * n + i]!;
          const respJI = level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2);
          const h = ((b.piBms * INV_Z0) * K * wji * respJI) / b.totalBeliefPrec;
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
        const rArena = a.pos.norm();
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          const ov = rArena - P.arenaRadius;
          totalF += 0.5 * ARENA_K * ov * ov;
          const f = (ARENA_K * ov) / rArena;
          dFdx += f * a.x;
          dFdy += f * a.y;
        }
        const bMag = a.belief.norm();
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

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
      const geomExp = a.geomExposure;
      const dGeomExpDx = this.dGeomDx[i]!;
      const dGeomExpDy = this.dGeomDy[i]!;

      lAcc.dFdbx = 0;
      lAcc.dFdby = 0;
      lAcc.dFdsx = 0;
      lAcc.dFdsy = 0;
      lAcc.dFdvx = 0;
      lAcc.dFdvy = 0;
      lAcc.dFdg = 0;
      if (useIdentity) this.kIdGrad(a, lAcc);
      if (useAuth) this.kAuthGrad(a, lAcc);
      if (useRing) this.kRingGrad(a, P, lAcc);
      if (useBinary) this.kBinGrad(a, P, lAcc);
      if (useSpeed) this.kSpeedGrad(a, lAcc);
      if (useGateKl) {
        const g0i = clamp(a.g0, 0.04, 0.96);
        this.kGateGrad(gVal, Math.log(g0i / (1 - g0i)), P, lAcc);
      }

      let dFdbx = lAcc.dFdbx;
      let dFdby = lAcc.dFdby;
      let dFdsx = lAcc.dFdsx;
      let dFdsy = lAcc.dFdsy;
      let dFdx = 0;
      let dFdy = 0;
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
                  ((b.piBms * INV_Z0) * wji * level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2)) /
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
              dFdbx += INV_Z0 * K * bWeight * a.piBms * dbx;
              dFdby += INV_Z0 * K * bWeight * a.piBms * dby;
              dFdvx += INV_Z0 * K * w * P.velAlign * dvx;
              dFdvy += INV_Z0 * K * w * P.velAlign * dvy;
              const pairE = w * eIn + (1 - w) * a.eOut * psi;
              dFdx += INV_Z0 * kOut.dKFactor * pairE * dx;
              dFdy += INV_Z0 * kOut.dKFactor * pairE * dy;
              dW += K * (eIn - a.eOut * psi);
            }
            if (agentUseConf) {
              const dsx = a.sx - b.sx;
              const dsy = a.sy - b.sy;
              const errS = 0.5 * a.piConformity * (dsx * dsx + dsy * dsy);
              dFdsx += INV_Z0 * K * w * a.piConformity * dsx;
              dFdsy += INV_Z0 * K * w * a.piConformity * dsy;
              dFdx += INV_Z0 * kOut.dKFactor * w * errS * dx;
              dFdy += INV_Z0 * kOut.dKFactor * w * errS * dy;
              dW += K * errS;
            }
          }
          slotGradW[s] = INV_Z0 * dW;
        }
        sp.stepTrustFromSlotGrad(i, slotGradW, dt, 3.2 * Z0, -6.0, 6.0);
        if ((this.state.stepCount & 7) === 0) {
          sp.evictRelaxedOutOfRange(i, this.state.posX, this.state.posY, this.state.sig2Arr, 1e-6);
        }
      }

      if (useBounds) {
        const rArena = a.pos.norm();
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          const f = (ARENA_K * (rArena - P.arenaRadius)) / rArena;
          dFdx += f * a.x;
          dFdy += f * a.y;
        }
        const bMag = a.belief.norm();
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
      }
    }
  }
}
