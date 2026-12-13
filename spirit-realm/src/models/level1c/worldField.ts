/**
 * Mutable Spatial World Field & 8-Ray Horizon Transmittance Helpers for Level 1c.
 *
 * Strictly zero imports from `../engine/*`.
 */

import type { SpatialGridField } from "../../../../packages/aif-ts/src/dsl/field.js";
import { clamp } from "../../../../packages/aif-ts/src/math/kalman.js";
import { Vec2 } from "../../../../packages/aif-ts/src/math/vec2.js";
import {
  BASE_ARENA_R,
  BASE_BODY_R,
  BASE_SOFT_POCKETS,
  BASE_SPACE_R,
  BETA_OCC,
  LEVEL1C_GRID_N,
  OCC_EPS_D2,
  OCC_RAYS,
  RAY_UX,
  RAY_UY,
  type Level1cParams,
  type Level1cState,
} from "./constants.js";
import { forEachOcclusionNeighbor } from "./topology.js";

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

export interface OccRayAcc {
  tau: number;
  dTauDx: number;
  dTauDy: number;
  dTauDK: number;
}

export type OccRayKernel = (
  dx: number,
  dy: number,
  ux: number,
  uy: number,
  kOcc: number,
  acc: OccRayAcc,
) => void;

const _occRayAcc: OccRayAcc = { tau: 0, dTauDx: 0, dTauDy: 0, dTauDK: 0 };

/**
 * Differentiable C^3 8-ray forward-hemisphere Beer-Lambert horizon transmittance `e_geom(x_i)`
 * and optional exact spatial derivatives `(dGeomExpDx, dGeomExpDy)`.
 */
export function evalHorizonTransmittance(
  state: Level1cState,
  i: number,
  computeGrad: boolean,
  occRayKernel?: OccRayKernel,
): { readonly geomExp: number; readonly dGeomExpDx: number; readonly dGeomExpDy: number } {
  const tauRay = state.tauRay;
  const dTauDx = state.dTauRayDx;
  const dTauDy = state.dTauRayDy;
  tauRay.fill(0);
  if (computeGrad) {
    dTauDx.fill(0);
    dTauDy.fill(0);
  }

  forEachOcclusionNeighbor(state, i, (disp, d2, kOcc, dKOccFactor) => {
    if (occRayKernel) {
      if (computeGrad) {
        const dKOccDx = dKOccFactor * disp.x;
        const dKOccDy = dKOccFactor * disp.y;
        for (let m = 0; m < OCC_RAYS; m++) {
          _occRayAcc.tau = 0;
          _occRayAcc.dTauDx = 0;
          _occRayAcc.dTauDy = 0;
          _occRayAcc.dTauDK = 0;
          occRayKernel(disp.x, disp.y, RAY_UX[m]!, RAY_UY[m]!, kOcc, _occRayAcc);
          tauRay[m] = tauRay[m]! + _occRayAcc.tau;
          dTauDx[m] = dTauDx[m]! + _occRayAcc.dTauDK * dKOccDx + _occRayAcc.dTauDx;
          dTauDy[m] = dTauDy[m]! + _occRayAcc.dTauDK * dKOccDy + _occRayAcc.dTauDy;
        }
      } else {
        for (let m = 0; m < OCC_RAYS; m++) {
          _occRayAcc.tau = 0;
          occRayKernel(disp.x, disp.y, RAY_UX[m]!, RAY_UY[m]!, kOcc, _occRayAcc);
          tauRay[m] = tauRay[m]! + _occRayAcc.tau;
        }
      }
      return;
    }

    const invREps = 1 / Math.sqrt(d2 + OCC_EPS_D2);
    const dxHat = disp.x * invREps;
    const dyHat = disp.y * invREps;
    if (computeGrad) {
      const dKOccDx = dKOccFactor * disp.x;
      const dKOccDy = dKOccFactor * disp.y;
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

/** Counterfactual world-work sample for one cell in `SpatialGridField` relative to agent `i`. */
export interface WorldWorkCell {
  readonly disp: Vec2;
  readonly kw: number;
  readonly cig: number;
  readonly cOther: number;
  readonly cg: number;
  readonly lam: number;
  readonly denAll: number;
  readonly denOther: number;
}

const _cellSample = {
  disp: new Vec2(),
  kw: 0,
  cig: 0,
  cOther: 0,
  cg: 0,
  lam: 0,
  denAll: 0,
  denOther: 0,
};

/** Iterates all cells of `state.field` with self-vs-others work split ready for counterfactual ΔΦ. */
export function forEachWorldWorkCell(
  state: Level1cState,
  agentIndex: number,
  baseCi: number,
  cb: (cell: WorldWorkCell) => void,
): void {
  const P = state.params;
  const a = state.agents[agentIndex]!;
  const fld = state.field;
  const inv2rw2 = 1 / (2 * P.worldRadius * P.worldRadius);
  const refX = state.agentRefX[agentIndex]!;
  const refY = state.agentRefY[agentIndex]!;
  const refBaseC = state.agentRefBaseC[agentIndex]!;
  const nCells = fld.cellCount;

  for (let g = 0; g < nCells; g++) {
    const gcx = fld.cellX[g]!;
    const gcy = fld.cellY[g]!;
    _cellSample.disp.set(a.x - gcx, a.y - gcy);
    const kw = Math.exp(-_cellSample.disp.normSq() * inv2rw2);
    const rdx = refX - gcx;
    const rdy = refY - gcy;
    const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2rw2);
    const cOther = Math.max(0, fld.gridC[g]! - refCig);
    const cig = baseCi * kw;
    const cg = cOther + cig;
    const lam = fld.lambda[g]!;
    _cellSample.kw = kw;
    _cellSample.cig = cig;
    _cellSample.cOther = cOther;
    _cellSample.cg = cg;
    _cellSample.lam = lam;
    _cellSample.denAll = lam + cg;
    _cellSample.denOther = lam + cOther;
    cb(_cellSample);
  }
}

export function syncFieldEnvOnly(state: Level1cState): void {
  const fld = state.field;
  const P = state.params;
  const t = state.time;
  const invScale = BASE_ARENA_R / Math.max(0.25, P.arenaRadius);
  const baseAngle = P.envGrainAngle + P.envDriftSpeed * t;
  const amp = P.envAmp;
  const smooth = P.envGrainMode === "smooth_field";
  const p1 = state.grainPhase1;
  const p2 = state.grainPhase2;
  const p3 = state.grainPhase3;
  const cellX = fld.cellX;
  const cellY = fld.cellY;
  const envX = fld.envX;
  const envY = fld.envY;
  if (!smooth) {
    envX.fill(amp * Math.cos(baseAngle));
    envY.fill(amp * Math.sin(baseAngle));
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

export function syncFieldTerrainAndEnv(state: Level1cState): void {
  const fld = state.field;
  const P = state.params;
  const t = state.time;
  for (let g = 0; g < fld.cellCount; g++) {
    const cx = fld.cellX[g]!;
    const cy = fld.cellY[g]!;
    fld.lambda[g] = level1cLambdaAt(P, cx, cy);
    const [ex, ey] = level1cEnvBaselineAt(
      P,
      cx,
      cy,
      t,
      state.grainPhase1,
      state.grainPhase2,
      state.grainPhase3,
    );
    fld.envX[g] = ex;
    fld.envY[g] = ey;
  }
}

export function sampleLocalWorldFast(
  state: Level1cState,
  x: number,
  y: number,
): { zx: number; zy: number } {
  const P = state.params;
  const fld = state.field;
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

export function sampleLocalWorldAt(
  state: Level1cState,
  x: number,
  y: number,
): { zx: number; zy: number } {
  const P = state.params;
  const fld = state.field;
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
