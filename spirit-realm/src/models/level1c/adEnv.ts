/**
 * Reverse-Mode Autodiff Environment Adapter (`adEnv.ts`) for Spirit Realm Level 1c.
 *
 * Bridges Level 1c's dense (`N x N`) and Tier-1 sparse (`SpatialIndex2D` + `Wendland C2`
 * + `SparseCouplingChannel`) state into pure forward `Var` / `VarVec2` expressions on a
 * reverse-mode `Tape`, so `eval()` and exact `grad()` execute the exact same equations.
 *
 * Strictly zero imports from `../engine/*`.
 */

import {
  createAutodiffTermFactory,
  createExprTermFactory,
} from "../../../../packages/aif-ts/src/dsl/energy.js";
import type { Tape, Var } from "../../../../packages/aif-ts/src/math/diff.js";
import type { ExprEvalEnv } from "../../../../packages/aif-ts/src/math/expr.js";
import { clamp } from "../../../../packages/aif-ts/src/math/kalman.js";
import { VarVec2 } from "../../../../packages/aif-ts/src/math/vec2.js";
import { wendlandC2Var } from "../../../../packages/aif-ts/src/spatial/kernels.js";
import {
  BETA_OCC,
  OCC_EPS_D2,
  OCC_RAYS,
  RAY_UX,
  RAY_UY,
  Z0,
  type Level1cAgentGrad,
  type Level1cAgentState,
  type Level1cEvalCtx,
  type Level1cParams,
  type Level1cState,
} from "./constants.js";
import { infoGainPriorLogit } from "./topology.js";
import { effectiveSpaceRadius, level1cCellAreaWeight, level1cKalmanGain } from "./worldField.js";

export interface Level1cAdAgent {
  readonly raw: Level1cAgentState;
  readonly belief: VarVec2;
  readonly speech: VarVec2;
  readonly pos: VarVec2;
  readonly vel: VarVec2;
  readonly gate: Var;
}

export interface Level1cAdPeer {
  readonly peer: Level1cAgentState;
  readonly gradSlot: number;
  readonly w: Var;
  readonly inRange: boolean;
  readonly k: Var;
  readonly ellPrior: number;
}

export interface Level1cAdInfluencedPeer {
  readonly peer: Level1cAgentState;
  readonly k: Var;
  readonly wji: number;
}

export interface Level1cAdBodyNeighbor {
  readonly peer: Level1cAgentState;
  readonly dist: Var;
}

export interface Level1cAdEnv {
  readonly tape: Tape;
  readonly state: Level1cState;
  readonly params: Level1cParams;
  readonly agentIndex: number;
  readonly agent: Level1cAdAgent;
  readonly peers: () => readonly Level1cAdPeer[];
  readonly influencedPeers: () => readonly Level1cAdInfluencedPeer[];
  readonly nearbyBodies: (radius: number) => readonly Level1cAdBodyNeighbor[];
  readonly horizon: (opts?: {
    readonly betaOcc?: number;
    readonly occEpsD2?: number;
    readonly occRays?: number;
  }) => Var;
  readonly worldFieldError: () => Var;
  readonly worldWork: (baseCi: Var) => Var;
}

interface InternalAdEnv extends Level1cAdEnv {
  readonly trustVars: Array<{ readonly gradSlot: number; readonly w: Var }>;
}

/**
 * Bound autodiff term builder for Level 1c: any Active Inference `formula(env)` written
 * cleanly in terms of `Var` / `VarVec2` gets exact `grad()` automatically via `Tape.backward()`.
 */
export const autodiffTerm = createAutodiffTermFactory<
  Level1cState,
  Level1cEvalCtx,
  Level1cAgentGrad,
  Level1cAdEnv
>({
  createEnv(tape: Tape, state: Level1cState, ctx: Level1cEvalCtx): InternalAdEnv {
    const i = ctx.agentIndex;
    const P = state.params;
    const agents = state.agents;
    const a = agents[i]!;

    const belief = VarVec2.variable(tape, a.belief);
    const speech = VarVec2.variable(tape, a.speech);
    const pos = VarVec2.variable(tape, a.pos);
    const vel = VarVec2.variable(tape, a.vel);
    const gate = tape.variable(a.gate);

    const trustVars: Array<{ readonly gradSlot: number; readonly w: Var }> = [];
    let cachedPeers: Level1cAdPeer[] | null = null;

    const peers = (): readonly Level1cAdPeer[] => {
      if (cachedPeers) return cachedPeers;
      const out: Level1cAdPeer[] = [];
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
          const wVal = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
          const w = tape.variable(wVal);
          trustVars.push({ gradSlot: j, w });
          const k = pos.distSqTo(b.pos).mul(-inv2Rs2).exp();
          out.push({
            peer: b,
            gradSlot: j,
            w,
            inRange: true,
            k,
            ellPrior: infoGainPriorLogit(a, b),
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
          const w = tape.variable(slotW[idx]!);
          trustVars.push({ gradSlot: s, w });
          const d2 = pos.distSqTo(b.pos);
          const inRange = d2.value < kernel.cutoffRadius2;
          const k = inRange ? wendlandC2Var(tape, d2, kernel.cutoffRadius) : tape.constant(0);
          out.push({
            peer: b,
            gradSlot: s,
            w,
            inRange,
            k,
            ellPrior: infoGainPriorLogit(a, b),
          });
        }
      }

      cachedPeers = out;
      return out;
    };

    const influencedPeers = (): readonly Level1cAdInfluencedPeer[] => {
      if (P.commCut) return [];
      const out: Level1cAdInfluencedPeer[] = [];

      if (!state.sparseMode) {
        const ch = state.channel!;
        const n = agents.length;
        const inv2Rs2 = 0.5 / (P.senseRadius * P.senseRadius);
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const b = agents[j]!;
          const k = pos.distSqTo(b.pos).mul(-inv2Rs2).exp();
          out.push({ peer: b, k, wji: ch.weights[j * n + i]! });
        }
        return out;
      }

      const idx = state.spatialIndex!;
      const kernel = state.socialKernel!;
      const sp = state.sparseChannel!;
      idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, kernel.cutoffRadius, (j) => {
        const b = agents[j]!;
        const d2 = pos.distSqTo(b.pos);
        if (d2.value >= kernel.cutoffRadius2) return;
        const wji = sp.lookupWeight(j, i, 0);
        if (wji <= 0) return;
        const k = wendlandC2Var(tape, d2, kernel.cutoffRadius);
        if (k.value > 0) {
          out.push({ peer: b, k, wji });
        }
      });
      return out;
    };

    const nearbyBodies = (radius: number): readonly Level1cAdBodyNeighbor[] => {
      const out: Level1cAdBodyNeighbor[] = [];
      if (!state.sparseMode) {
        const n = agents.length;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const b = agents[j]!;
          const dist = pos.distTo(b.pos);
          if (dist.value < radius) {
            out.push({ peer: b, dist });
          }
        }
        return out;
      }

      const idx = state.spatialIndex!;
      idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, radius, (j) => {
        const b = agents[j]!;
        const dist = pos.distTo(b.pos);
        if (dist.value < radius) {
          out.push({ peer: b, dist });
        }
      });
      return out;
    };

    const accumulateRayOcclusion = (
      tauRay: Var[],
      kOcc: Var,
      disp: VarVec2,
      d2: Var,
      occEpsD2: number,
      occRays: number,
    ): void => {
      const invREps = tape.div(1, d2.add(occEpsD2).sqrt());
      const dxHat = disp.x.mul(invREps);
      const dyHat = disp.y.mul(invREps);
      for (let m = 0; m < occRays; m++) {
        const cm = dxHat.mul(RAY_UX[m]!).add(dyHat.mul(RAY_UY[m]!)).neg();
        if (cm.value > 0) {
          tauRay[m] = tauRay[m]!.add(kOcc.mul(cm.sq().sq()));
        }
      }
    };

    const horizon = (opts?: {
      readonly betaOcc?: number;
      readonly occEpsD2?: number;
      readonly occRays?: number;
    }): Var => {
      const betaOcc = opts?.betaOcc ?? BETA_OCC;
      const occEpsD2 = opts?.occEpsD2 ?? OCC_EPS_D2;
      const occRays = Math.min(OCC_RAYS, opts?.occRays ?? OCC_RAYS);

      const tauRay: Var[] = [];
      for (let m = 0; m < occRays; m++) {
        tauRay.push(tape.constant(0));
      }

      if (!state.sparseMode) {
        const inv2Rw2 = 0.5 / (P.worldRadius * P.worldRadius);
        const n = agents.length;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const b = agents[j]!;
          const disp = pos.sub(b.pos);
          const d2 = disp.normSq();
          const kOcc = d2.mul(-inv2Rw2).exp();
          accumulateRayOcclusion(tauRay, kOcc, disp, d2, occEpsD2, occRays);
        }
      } else {
        const idx = state.spatialIndex!;
        const occK = state.occKernel!;
        idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, occK.cutoffRadius, (j) => {
          const b = agents[j]!;
          const disp = pos.sub(b.pos);
          const d2 = disp.normSq();
          if (d2.value >= occK.cutoffRadius2) return;
          const kOcc = wendlandC2Var(tape, d2, occK.cutoffRadius);
          if (kOcc.value > 0) {
            accumulateRayOcclusion(tauRay, kOcc, disp, d2, occEpsD2, occRays);
          }
        });
      }

      let geomSum = tape.constant(0);
      for (let m = 0; m < occRays; m++) {
        geomSum = geomSum.add(tauRay[m]!.mul(-betaOcc).exp());
      }
      return geomSum.mul(1 / occRays);
    };

    const worldFieldError = (): Var => {
      const fld = state.field;
      const inv2FieldRw2 = 0.5 / (fld.worldRadius * fld.worldRadius);
      const cellWeight = fld.cellArea / (2 * Math.PI * P.worldRadius * P.worldRadius);
      let acc = tape.constant(0);
      for (let g = 0; g < fld.cellCount; g++) {
        const kw = pos
          .distSqTo({ x: fld.cellX[g]!, y: fld.cellY[g]! })
          .mul(-inv2FieldRw2)
          .exp();
        const sqErr = belief.distSqTo({ x: fld.zx[g]!, y: fld.zy[g]! });
        acc = acc.add(kw.mul(sqErr).mul(cellWeight));
      }
      return acc;
    };

    const worldWork = (baseCi: Var): Var => {
      const fld = state.field;
      const wA = level1cCellAreaWeight(fld);
      const inv2Rw2 = 0.5 / (P.worldRadius * P.worldRadius);
      const refX = state.agentRefX[i]!;
      const refY = state.agentRefY[i]!;
      const refBaseC = state.agentRefBaseC[i]!;
      let acc = tape.constant(0);

      for (let g = 0; g < fld.cellCount; g++) {
        const gcx = fld.cellX[g]!;
        const gcy = fld.cellY[g]!;
        const kw = pos.distSqTo({ x: gcx, y: gcy }).mul(-inv2Rw2).exp();
        const rdx = refX - gcx;
        const rdy = refY - gcy;
        const refCig = refBaseC * Math.exp(-(rdx * rdx + rdy * rdy) * inv2Rw2);
        const cOther = Math.max(0, fld.gridC[g]! - refCig);
        const cig = baseCi.mul(kw);
        const cg = cig.add(cOther);
        const lam = fld.lambda[g]!;
        const denAll = cg.add(lam);
        const denOther = lam + cOther;
        if (denAll.value > 1e-12 && denOther > 1e-12) {
          const alphaAll = cg.div(denAll);
          const alphaOther = cOther / denOther;
          const dPhi = cig.mul((lam * lam) / denOther).div(denAll).mul(alphaAll.add(alphaOther));
          acc = acc.add(dPhi.mul(wA));
        }
      }
      return acc;
    };

    return {
      tape,
      state,
      params: P,
      agentIndex: i,
      agent: { raw: a, belief, speech, pos, vel, gate },
      peers,
      influencedPeers,
      nearbyBodies,
      horizon,
      worldFieldError,
      worldWork,
      trustVars,
    };
  },

  scatterGrad(tape: Tape, env: Level1cAdEnv, out: Level1cAgentGrad): void {
    const internal = env as InternalAdEnv;
    const ag = internal.agent;
    out.belief.addPairScaled(tape.grad(ag.belief.x), tape.grad(ag.belief.y), 1);
    out.speech.addPairScaled(tape.grad(ag.speech.x), tape.grad(ag.speech.y), 1);
    out.pos.addPairScaled(tape.grad(ag.pos.x), tape.grad(ag.pos.y), 1);
    out.vel.addPairScaled(tape.grad(ag.vel.x), tape.grad(ag.vel.y), 1);
    out.gate += tape.grad(ag.gate);

    const trustVars = internal.trustVars;
    for (let k = 0; k < trustVars.length; k++) {
      const tv = trustVars[k]!;
      out.trust[tv.gradSlot] = out.trust[tv.gradSlot]! + tape.grad(tv.w);
    }
  },
});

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
 * Pure-math expression EnergyTerm binder (`exprTerm`) for Level 1c.
 * Evaluates declarative math formula strings over `Level1cState` on `Tape`, so
 * `eval()`, exact `grad()`, `dof`, and MathML/LaTeX/Unicode equations share one source of truth.
 */
export const exprTerm = createExprTermFactory<
  Level1cState,
  Level1cEvalCtx,
  Level1cAgentGrad,
  Level1cExprEnv
>({
  defaultFormat: {
    domains: {
      peers: "j ≠ i",
      influencedPeers: "j : W_ji > 0",
      nearbyBodies: "j ∈ N(i)",
      cells: "g",
      workCells: "g",
      rays: "m = 1..8",
      occPeers: "j ≠ i",
    },
  },
  createEnv(
    tape: Tape,
    state: Level1cState,
    ctx: Level1cEvalCtx,
    constants: Readonly<Record<string, number>>,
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
          const kOcc = pos.distSqTo(b.pos).mul(-inv2Rw2).exp();
          out.push({ scalars: { K_occ: kOcc }, vectors: { x_j: b.pos } });
        }
      } else {
        const idx = state.spatialIndex!;
        const occK = state.occKernel!;
        idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, occK.cutoffRadius, (j) => {
          const b = agents[j]!;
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

    return {
      agent: { belief, speech, pos, vel, gate },
      trustVars,
      vectors: {
        b_i: belief,
        s_i: speech,
        x_i: pos,
        v_i: vel,
        b0_i: a.anchor,
        x_p: { x: P.patchX, y: P.patchY },
        b_p: { x: P.patchBx, y: P.patchBy },
      },
      scalars: {
        Z_0: Z0,
        ...constants,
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
        e_geom: getHorizon,
      },
      domains: {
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
              if (pos.distTo(b.pos).value < queryR) {
                out.push({ vectors: { x_j: b.pos } });
              }
            }
            return out;
          }

          const idx = state.spatialIndex!;
          idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, queryR, (j) => {
            const b = agents[j]!;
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
      },
    };
  },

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
