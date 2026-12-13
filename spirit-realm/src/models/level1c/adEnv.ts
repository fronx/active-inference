/**
 * Reverse-Mode Autodiff Environment Adapter (`adEnv.ts`) for Spirit Realm Level 1c.
 *
 * Bridges Level 1c's dense (`N x N`) and Tier-1 sparse (`SpatialIndex2D` + `Wendland C2`
 * + `SparseCouplingChannel`) state into pure forward `Var` / `VarVec2` expressions on a
 * reverse-mode `Tape`, so `eval()` and exact `grad()` execute the exact same equations.
 *
 * Strictly zero imports from `../engine/*`.
 */

import { createExprTermFactory } from "../../../../packages/aif-ts/src/dsl/energy.js";
import type { Tape, Var } from "../../../../packages/aif-ts/src/math/diff.js";
import type { ExprEnvSchema, ExprEvalEnv } from "../../../../packages/aif-ts/src/math/expr.js";
import { clamp } from "../../../../packages/aif-ts/src/math/kalman.js";
import { VarVec2, type ReadonlyVec2 } from "../../../../packages/aif-ts/src/math/vec2.js";
import { wendlandC2Var } from "../../../../packages/aif-ts/src/spatial/kernels.js";
import {
  BETA_OCC,
  OCC_EPS_D2,
  OCC_RAYS,
  RAY_UX,
  RAY_UY,
  Z0,
  computeArenaBounds,
  type Level1cAgentGrad,
  type Level1cEvalCtx,
  type Level1cState,
} from "./constants.js";
import {
  RESOURCE_GRID_DIM,
  RESOURCE_STENCIL_HALF,
  computeNeedsBioDrive,
  computeNeedsCellWeight,
  computeNeedsDistScale,
  computeNeedsPerchPrecision,
  computeNeedsPixelEpistemicReward,
  computeNeedsPixelPragmaticReward,
} from "../level1cNeeds.js";
import { infoGainPriorLogit } from "./topology.js";
import { effectiveSpaceRadius, level1cCellAreaWeight, level1cKalmanGain } from "./worldField.js";

export interface Level1cExprEnv extends ExprEvalEnv {
  readonly agent: {
    readonly belief: VarVec2;
    readonly speech: VarVec2;
    readonly pos: VarVec2;
    readonly vel: VarVec2;
    readonly gate: Var;
  };
  readonly trustVars: Array<{ readonly gradSlot: number; readonly w: Var }>;
}

/**
 * Declarative environment schema validated statically when each `LEVEL1C_TERMS` formula is parsed
 * (catching unbound symbols or typos even inside currently empty aggregation domains).
 */
export const LEVEL1C_ENV_SCHEMA = {
  vectors: ["b_i", "s_i", "x_i", "v_i", "b0_i", "x_p", "b_p"],
  scalars: [
    "Z_0",
    "g_i",
    "ell_g0",
    "pi_bms",
    "vel_align",
    "c_0",
    "E_out",
    "pi_c",
    "kappa_g",
    "pi_auth",
    "pi_w",
    "r_w",
    "r_wf",
    "w_A",
    "w_A_field",
    "pi_patch",
    "r_p",
    "r_space",
    "r_body",
    "R_arena",
    "circ_arena",
    "rect_arena",
    "R_ax",
    "R_ay",
    "eta_w",
    "A_aim",
    "kappa_E",
    "E_pref",
    "gamma_w",
    "w_soc",
    "v_pref",
    "pi_self",
    "k_ring",
    "g_bin",
    "c_dist",
    "c_v",
    "lambda_bio",
    "e_geom",
  ],
  domains: {
    peers: { scalars: ["W_ij", "ell_ij", "K_ij"], vectors: ["s_j", "v_j"] },
    influencedPeers: { scalars: ["K_ij", "pi_j", "w_ji", "gain_ji", "P_bel_j"] },
    nearbyBodies: { vectors: ["x_j"] },
    rays: { vectors: ["u_m"] },
    occPeers: { scalars: ["K_occ"], vectors: ["x_j"] },
    cells: { vectors: ["x_g", "z_g"] },
    workCells: {
      scalars: ["c_other", "lam_g", "den_other", "alpha_other"],
      vectors: ["x_g"],
    },
    sites: { scalars: ["R_s", "E_s"], vectors: ["x_s"] },
  },
} as const satisfies ExprEnvSchema;

export type Level1cVectorSymbol = (typeof LEVEL1C_ENV_SCHEMA.vectors)[number];
export type Level1cScalarSymbol = (typeof LEVEL1C_ENV_SCHEMA.scalars)[number];
export type Level1cDomainName = keyof typeof LEVEL1C_ENV_SCHEMA.domains;

/** Construct the reverse-mode AD evaluation environment for one Level 1c agent. */
export function createLevel1cExprEnv(
  tape: Tape,
  state: Level1cState,
  ctx: Level1cEvalCtx,
  constants: Readonly<Record<string, number>> = {},
): Level1cExprEnv {
  const i = ctx.agentIndex;
    const P = state.params;
    const agents = state.agents;
    const a = agents[i]!;
    const fld = state.field;

    const belief = VarVec2.variable(tape, a.belief);
    const speech = VarVec2.variable(tape, a.speech);
    const pos = VarVec2.variable(tape, a.pos);
    const vel = VarVec2.variable(tape, a.vel);
    const gate = tape.variable(a.gate);

    const trustVars: Array<{ readonly gradSlot: number; readonly w: Var }> = [];
    let cachedPeers: ExprEvalEnv[] | null = null;
    let cachedOccPeers: ExprEvalEnv[] | null = null;
    let cachedHorizon: Var | null = null;

    const getOccPeers = (): ExprEvalEnv[] => {
      if (cachedOccPeers) return cachedOccPeers;
      const out: ExprEvalEnv[] = [];
      if (!state.sparseMode) {
        const inv2Rw2 = 0.5 / (P.worldRadius * P.worldRadius);
        const n = agents.length;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const b = agents[j]!;
          if (!b.alive) continue;
          const kOcc = pos.distSqTo(b.pos).mul(-inv2Rw2).exp();
          out.push({ scalars: { K_occ: kOcc }, vectors: { x_j: b.pos } });
        }
      } else {
        const idx = state.spatialIndex!;
        const occK = state.occKernel!;
        idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, occK.cutoffRadius, (j) => {
          const b = agents[j]!;
          if (!b.alive) return;
          const d2 = pos.distSqTo(b.pos);
          if (d2.value >= occK.cutoffRadius2) return;
          const kOcc = wendlandC2Var(tape, d2, occK.cutoffRadius);
          if (kOcc.value > 0) {
            out.push({ scalars: { K_occ: kOcc }, vectors: { x_j: b.pos } });
          }
        });
      }
      cachedOccPeers = out;
      return out;
    };

    const getHorizon = (): Var => {
      if (cachedHorizon) return cachedHorizon;
      const tauRay: Var[] = [];
      for (let m = 0; m < OCC_RAYS; m++) tauRay.push(tape.constant(0));

      for (const peerItem of getOccPeers()) {
        const kOcc = peerItem.scalars!.K_occ as Var;
        const xj = peerItem.vectors!.x_j!;
        const disp = pos.sub(xj);
        const d2 = disp.normSq();
        const invREps = tape.div(1, d2.add(OCC_EPS_D2).sqrt());
        const dxHat = disp.x.mul(invREps);
        const dyHat = disp.y.mul(invREps);
        for (let m = 0; m < OCC_RAYS; m++) {
          const cm = dxHat.mul(RAY_UX[m]!).add(dyHat.mul(RAY_UY[m]!)).neg();
          if (cm.value > 0) {
            tauRay[m] = tauRay[m]!.add(kOcc.mul(cm.sq().sq()));
          }
        }
      }

      let geomSum = tape.constant(0);
      for (let m = 0; m < OCC_RAYS; m++) {
        geomSum = geomSum.add(tauRay[m]!.mul(-BETA_OCC).exp());
      }
      cachedHorizon = geomSum.mul(1 / OCC_RAYS);
      return cachedHorizon;
    };

    const getPeers = (): ExprEvalEnv[] => {
      if (cachedPeers) return cachedPeers;
      const out: ExprEvalEnv[] = [];
      if (P.commCut) {
        cachedPeers = out;
        return out;
      }

      if (!state.sparseMode) {
        const ch = state.channel!;
        const n = agents.length;
        const rowOff = i * n;
        const inv2Rs2 = 0.5 / (P.senseRadius * P.senseRadius);
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const b = agents[j]!;
          if (!b.alive) continue;
          const wVal = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
          const w = tape.variable(wVal);
          trustVars.push({ gradSlot: j, w });
          const k = pos.distSqTo(b.pos).mul(-inv2Rs2).exp();
          out.push({
            scalars: { W_ij: w, ell_ij: infoGainPriorLogit(a, b), K_ij: k },
            vectors: { s_j: b.speech, v_j: b.vel },
          });
        }
      } else {
        const sp = state.sparseChannel!;
        const kernel = state.socialKernel!;
        const cap = sp.slotCapacity;
        const base = i * cap;
        const slotPeer = sp.slotPeer;
        const slotW = sp.slotW;
        for (let s = 0; s < cap; s++) {
          const idx = base + s;
          const j = slotPeer[idx]!;
          if (j === -1) continue;
          const b = agents[j]!;
          if (!b.alive) continue;
          const w = tape.variable(slotW[idx]!);
          trustVars.push({ gradSlot: s, w });
          const d2 = pos.distSqTo(b.pos);
          const k = d2.value < kernel.cutoffRadius2
            ? wendlandC2Var(tape, d2, kernel.cutoffRadius)
            : tape.constant(0);
          out.push({
            scalars: { W_ij: w, ell_ij: infoGainPriorLogit(a, b), K_ij: k },
            vectors: { s_j: b.speech, v_j: b.vel },
          });
        }
      }

      cachedPeers = out;
      return out;
    };

    const g0i = clamp(a.g0, 0.04, 0.96);
    const bounds = computeArenaBounds(P.arenaRadius, P.arenaAspect);
    const needsActive = Boolean(P.needsEnabled) && state.resourceGrid.dim > 0;
    const cDist = computeNeedsDistScale(
      P.arenaRadius,
      state.resourceGrid.dim || RESOURCE_GRID_DIM,
    );
    const { lambdaBio } = computeNeedsBioDrive(a.vitality);

    const vectors: Record<Level1cVectorSymbol, VarVec2 | ReadonlyVec2> = {
      b_i: belief,
      s_i: speech,
      x_i: pos,
      v_i: vel,
      b0_i: a.anchor,
      x_p: { x: P.patchX, y: P.patchY },
      b_p: { x: P.patchBx, y: P.patchBy },
    };

    const baseScalars: Record<Level1cScalarSymbol, Var | number | (() => Var)> = {
      Z_0: Z0,
      g_i: gate,
      ell_g0: Math.log(g0i / (1 - g0i)),
      pi_bms: a.piBms,
      vel_align: P.velAlign,
      c_0: a.c0,
      E_out: a.eOut,
      pi_c: P.commCut ? 0 : a.piConformity,
      kappa_g: P.kappaG,
      pi_auth: a.piAuth,
      pi_w: P.piWorld,
      r_w: P.worldRadius,
      r_wf: fld.worldRadius,
      w_A: level1cCellAreaWeight(fld),
      w_A_field: fld.cellArea / (2 * Math.PI * P.worldRadius * P.worldRadius),
      pi_patch: P.patchActive ? P.patchStrength : 0,
      r_p: Math.max(1e-6, P.patchRadius),
      r_space: effectiveSpaceRadius(P.bodyRadius),
      r_body: P.bodyRadius,
      R_arena: P.arenaRadius,
      circ_arena: bounds.isRect ? 0 : 1,
      rect_arena: bounds.isRect ? 1 : 0,
      R_ax: bounds.halfX,
      R_ay: bounds.halfY,
      eta_w: P.etaW,
      A_aim: a.actionAim,
      kappa_E: P.kappaE,
      E_pref: a.ePref,
      gamma_w: P.gammaW,
      w_soc: P.wSoc,
      v_pref: a.vPref,
      pi_self: a.piSelf,
      k_ring: P.kRing,
      g_bin: P.gBinary,
      c_dist: cDist,
      c_v: computeNeedsPerchPrecision(P.cruiseSpeed),
      lambda_bio: needsActive ? lambdaBio : 0,
      e_geom: getHorizon,
    };

    const domains: Record<Level1cDomainName, () => Iterable<ExprEvalEnv>> = {
        peers: getPeers,

        influencedPeers: () => {
          if (P.commCut) return [];
          const out: ExprEvalEnv[] = [];
          if (!state.sparseMode) {
            const ch = state.channel!;
            const n = agents.length;
            const inv2Rs2 = 0.5 / (P.senseRadius * P.senseRadius);
            for (let j = 0; j < n; j++) {
              if (j === i) continue;
              const b = agents[j]!;
              if (!b.alive) continue;
              const k = pos.distSqTo(b.pos).mul(-inv2Rs2).exp();
              out.push({
                scalars: {
                  K_ij: k,
                  pi_j: b.piBms,
                  w_ji: ch.weights[j * n + i]!,
                  gain_ji: level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2),
                  P_bel_j: b.totalBeliefPrec,
                },
              });
            }
            return out;
          }

          const idx = state.spatialIndex!;
          const kernel = state.socialKernel!;
          const sp = state.sparseChannel!;
          idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, kernel.cutoffRadius, (j) => {
            const b = agents[j]!;
            if (!b.alive) return;
            const d2 = pos.distSqTo(b.pos);
            if (d2.value >= kernel.cutoffRadius2) return;
            const wji = sp.lookupWeight(j, i, 0);
            if (wji <= 0) return;
            const k = wendlandC2Var(tape, d2, kernel.cutoffRadius);
            if (k.value > 0) {
              out.push({
                scalars: {
                  K_ij: k,
                  pi_j: b.piBms,
                  w_ji: wji,
                  gain_ji: level1cKalmanGain(b.sigma2, a.sigma2, b.sigmaSoc2),
                  P_bel_j: b.totalBeliefPrec,
                },
              });
            }
          });
          return out;
        },

        nearbyBodies: () => {
          const queryR = Math.max(effectiveSpaceRadius(P.bodyRadius), P.bodyRadius);
          const out: ExprEvalEnv[] = [];
          if (!state.sparseMode) {
            const n = agents.length;
            for (let j = 0; j < n; j++) {
              if (j === i) continue;
              const b = agents[j]!;
              if (!b.alive) continue;
              if (pos.distTo(b.pos).value < queryR) {
                out.push({ vectors: { x_j: b.pos } });
              }
            }
            return out;
          }

          const idx = state.spatialIndex!;
          idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, queryR, (j) => {
            const b = agents[j]!;
            if (!b.alive) return;
            if (pos.distTo(b.pos).value < queryR) {
              out.push({ vectors: { x_j: b.pos } });
            }
          });
          return out;
        },

        rays: () => {
          const out: ExprEvalEnv[] = [];
          for (let m = 0; m < OCC_RAYS; m++) {
            out.push({
              vectors: { u_m: { x: RAY_UX[m]!, y: RAY_UY[m]! } },
            });
          }
          return out;
        },

        occPeers: getOccPeers,

        cells: () => {
          const out: ExprEvalEnv[] = [];
          for (let g = 0; g < fld.cellCount; g++) {
            out.push({
              vectors: {
                x_g: { x: fld.cellX[g]!, y: fld.cellY[g]! },
                z_g: { x: fld.zx[g]!, y: fld.zy[g]! },
              },
            });
          }
          return out;
        },

        workCells: () => {
          const inv2Rw2 = 0.5 / (P.worldRadius * P.worldRadius);
          const refX = state.agentRefX[i]!;
          const refY = state.agentRefY[i]!;
          const refBaseC = state.agentRefBaseC[i]!;
          const out: ExprEvalEnv[] = [];
          for (let g = 0; g < fld.cellCount; g++) {
            const gcx = fld.cellX[g]!;
            const gcy = fld.cellY[g]!;
            const rdx = refX - gcx;
            const rdy = refY - gcy;
            const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2Rw2);
            const cOther = Math.max(0, fld.gridC[g]! - refCig);
            const lam = fld.lambda[g]!;
            const denOther = lam + cOther;
            if (denOther <= 1e-12) continue;
            out.push({
              scalars: {
                c_other: cOther,
                lam_g: lam,
                den_other: denOther,
                alpha_other: cOther / denOther,
              },
              vectors: { x_g: { x: gcx, y: gcy } },
            });
          }
          return out;
        },

        sites: () => {
          if (!needsActive) return [];
          const out: ExprEvalEnv[] = [];
          const grid = state.resourceGrid;
          const dim = grid.dim;
          const halfExt = Math.max(0.25, grid.halfExtent);
          const cellSize = (2 * halfExt) / dim;
          const cellW = computeNeedsCellWeight(cellSize, cDist);
          const gxC = clamp(Math.floor((a.x + halfExt) / cellSize), 0, dim - 1);
          const gyC = clamp(Math.floor((a.y + halfExt) / cellSize), 0, dim - 1);
          const minY = Math.max(0, gyC - RESOURCE_STENCIL_HALF);
          const maxY = Math.min(dim - 1, gyC + RESOURCE_STENCIL_HALF);
          const minX = Math.max(0, gxC - RESOURCE_STENCIL_HALF);
          const maxX = Math.min(dim - 1, gxC + RESOURCE_STENCIL_HALF);
          for (let gy = minY; gy <= maxY; gy++) {
            const cy = -halfExt + (gy + 0.5) * cellSize;
            const rowOff = gy * dim;
            for (let gx = minX; gx <= maxX; gx++) {
              const cellIdx = rowOff + gx;
              const d = grid.density[cellIdx]!;
              const unc = grid.uncertainty[cellIdx] ?? 0;
              if (Math.abs(d) <= 0.01 && unc <= 0.01) continue;
              const auxVal = Math.abs(d) > 0.01 ? grid.yieldGrid[cellIdx]! : unc;
              const cx = -halfExt + (gx + 0.5) * cellSize;
              out.push({
                scalars: {
                  R_s: cellW * computeNeedsPixelPragmaticReward(d, auxVal, a.socialResp, P.etaW),
                  E_s: cellW * computeNeedsPixelEpistemicReward(d, unc),
                },
                vectors: { x_s: { x: cx, y: cy } },
              });
            }
          }
          return out;
        },
    };

    return {
      agent: { belief, speech, pos, vel, gate },
      trustVars,
      vectors,
      scalars: { ...baseScalars, ...constants },
      domains,
    };
}

/**
 * Pure-math expression EnergyTerm binder (`exprTerm`) for Level 1c.
 * Evaluates declarative math formula strings over `Level1cState` on `Tape`, so
 * `eval()`, exact `grad()`, `dof`, and MathML/LaTeX/Unicode equations share one source of truth.
 */
export const exprTerm = createExprTermFactory<
  Level1cState,
  Level1cEvalCtx,
  Level1cAgentGrad,
  Level1cExprEnv,
  Level1cScalarSymbol
>({
  envLabel: "spirit-realm/src/models/level1c/adEnv.ts (createEnv)",
  envSchema: LEVEL1C_ENV_SCHEMA,
  defaultFormat: {
    domains: {
      peers: "j ≠ i",
      influencedPeers: "j : W_ji > 0",
      nearbyBodies: "j ∈ N(i)",
      cells: "g",
      workCells: "g",
      rays: "m = 1..8",
      occPeers: "j ≠ i",
      sites: "s ∈ sites",
    } satisfies Record<Level1cDomainName, string>,
  },
  createEnv: createLevel1cExprEnv,

  scatterGrad(tape: Tape, env: Level1cExprEnv, out: Level1cAgentGrad): void {
    const ag = env.agent;
    out.belief.addPairScaled(tape.grad(ag.belief.x), tape.grad(ag.belief.y), 1);
    out.speech.addPairScaled(tape.grad(ag.speech.x), tape.grad(ag.speech.y), 1);
    out.pos.addPairScaled(tape.grad(ag.pos.x), tape.grad(ag.pos.y), 1);
    out.vel.addPairScaled(tape.grad(ag.vel.x), tape.grad(ag.vel.y), 1);
    out.gate += tape.grad(ag.gate);

    const trustVars = env.trustVars;
    for (let k = 0; k < trustVars.length; k++) {
      const tv = trustVars[k]!;
      out.trust[tv.gradSlot] = out.trust[tv.gradSlot]! + tape.grad(tv.w);
    }
  },
});
