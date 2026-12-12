/**
 * Reference Multi-Agent Social Field Prototype (`SocialFieldProto`).
 *
 * Demonstrates how a Spirit-Realm-style multi-agent Variational Free Energy +
 * Mutable World Field (`SpatialGridField`) + Markov-Blanket Trust (`CouplingChannel`
 * with built-in `commCut` toggle) model composes cleanly from declarative {@link EnergyTerm}s:
 *
 * - Zero `T3_GRAFT_DEBT` terms (`graftDebtScore === 0.0`)
 * - Live auto-derived provenance ledger via `CompositeFreeEnergy.describeProvenance()`
 * - Exact `< 1e-8` analytical gradients verified across all `(9 + N)` agent coordinates
 *   via `verifyGradients()`
 * - Atlas Tile 01 `commCut` counterfactual toggle cleanly isolating physical vs. social channels
 * - Automated LOO causal-necessity ablation matrix via `runAblationMatrix()`
 */

import {
  CouplingChannel,
  bernoulliKLProb,
  dBernoulliKLProbDw,
} from "../dsl/blanket.js";
import {
  CompositeFreeEnergy,
  defineEnergyTerm,
  type EnergyTerm,
} from "../dsl/energy.js";
import { SpatialGridField } from "../dsl/field.js";
import { sigmoid } from "../dsl/population.js";
import {
  runAblationMatrix,
  type AblationMatrixResult,
  type BehavioralProbe,
} from "../workbench/ablation.js";
import {
  verifyGradients,
  type CoordinateAccessor,
  type GradientVerificationReport,
} from "../workbench/verifyGradients.js";

export interface SocialFieldParams {
  readonly nAgents: number;
  readonly piWorld: number;
  readonly piSelf: number;
  readonly piAuth: number;
  readonly piBms: number;
  readonly piConformity: number;
  readonly c0: number;
  readonly eOut: number;
  readonly velAlign: number;
  readonly kRing: number;
  readonly ringR0: number;
  readonly kappaG: number;
  readonly g0: number;
  readonly senseRadius: number;
  readonly bodyRadius: number;
  readonly arenaRadius: number;
  readonly kBody: number;
  readonly kArena: number;
  readonly kVelDamp: number;
  readonly etaW: number;
  readonly worldRadius: number;
  readonly lambdaBase: number;
  readonly envBx: number;
  readonly envBy: number;
  readonly sigmaSoc2: number;
  readonly igWeight: number;
  readonly priorLogitBias: number;
  /** Atlas Tile 01 falsification toggle: sever inter-agent Markov-blanket trust (`W_ij = 0`) */
  readonly commCut: boolean;
}

export const DEFAULT_SOCIAL_FIELD_PARAMS: SocialFieldParams = {
  nAgents: 6,
  piWorld: 1.2,
  piSelf: 0.25,
  piAuth: 1.4,
  piBms: 3.0,
  piConformity: 2.2,
  c0: 0.65,
  eOut: 0.12,
  velAlign: 1.2,
  kRing: 1.6,
  ringR0: 0.78,
  kappaG: 0.2,
  g0: 0.65,
  senseRadius: 0.65,
  bodyRadius: 0.14,
  arenaRadius: 0.9,
  kBody: 24.0,
  kArena: 8.0,
  kVelDamp: 1.5,
  etaW: 1.5,
  worldRadius: 0.3,
  lambdaBase: 0.6,
  envBx: 0.25,
  envBy: 0.0,
  sigmaSoc2: 0.8,
  igWeight: 1.0,
  priorLogitBias: -0.1,
  commCut: false,
};

export interface SocialAgentState {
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
  /** Active sensory gate logit `q_i`, with `g_i = sigmoid(q_i)` */
  gateLogit: number;
  /** Quasistatic posterior variance `sigma_i^2` */
  sigma2: number;
}

export interface SocialFieldState {
  readonly agents: SocialAgentState[];
  readonly field: SpatialGridField;
  readonly channel: CouplingChannel;
  readonly params: SocialFieldParams;
  time: number;
}

export interface SocialEvalCtx {
  readonly agentIndex: number;
}

export interface SocialAgentGrad {
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdvx: number;
  dFdvy: number;
  dFdq: number;
  dFdW: Float64Array;
}

export function createSocialAgentGrad(nAgents: number): SocialAgentGrad {
  return {
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdx: 0,
    dFdy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdq: 0,
    dFdW: new Float64Array(nAgents),
  };
}

const Z0 = 6.0;

/**
 * Construct the composable `CompositeFreeEnergy` for `SocialFieldProto`.
 * Contains strictly `T0_PURE_AIF`, `T1_WORLD_PHYSICS`, and `T2_REGIME_PRIOR` terms
 * (`graftDebtScore === 0.0`), plus the auxiliary `T1_WORLD_PHYSICS` linear PDE descriptor.
 */
export function buildSocialFieldEnergy(
  field: SpatialGridField,
): CompositeFreeEnergy<SocialFieldState, SocialEvalCtx, SocialAgentGrad> {
  const terms: EnergyTerm<SocialFieldState, SocialEvalCtx, SocialAgentGrad>[] = [
    defineEnergyTerm({
      id: "world_likelihood",
      label: "Gated Mutable World Field Likelihood",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * Pi_w * sig(q_i) * sum_g dA * K_w(x_i, g) * ||b_i - z_g||^2",
      phenomena: ["empirical_tracking", "world_actualization"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const g = sigmoid(a.gateLogit);
        const { weightedSqErr } = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        return 0.5 * state.params.piWorld * g * weightedSqErr;
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const g = sigmoid(a.gateLogit);
        const scale = 0.5 * state.params.piWorld * g;
        const res = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        out.dFdbx += scale * res.dErrDbx;
        out.dFdby += scale * res.dErrDby;
        out.dFdx += scale * res.dErrDx;
        out.dFdy += scale * res.dErrDy;
        out.dFdq += 0.5 * state.params.piWorld * res.weightedSqErr * g * (1.0 - g);
      },
    }),

    defineEnergyTerm({
      id: "sensory_gate_kl",
      label: "Active Sensory Gate Bernoulli KL Prior",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "kappa_g * KL(sig(q_i) || g_0)",
      phenomena: ["empirical_tracking"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        return state.params.kappaG * bernoulliKLProb(sigmoid(a.gateLogit), state.params.g0);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const g = sigmoid(a.gateLogit);
        const dKLdg = dBernoulliKLProbDw(g, state.params.g0);
        out.dFdq += state.params.kappaG * dKLdg * g * (1.0 - g);
      },
    }),

    defineEnergyTerm({
      id: "identity_anchor",
      label: "Personal Identity Anchor Prior",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * Pi_self * ||b_i - b0_i||^2",
      phenomena: ["pimo_masking"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.bx - a.b0x;
        const dy = a.by - a.b0y;
        return 0.5 * state.params.piSelf * (dx * dx + dy * dy);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        out.dFdbx += state.params.piSelf * (a.bx - a.b0x);
        out.dFdby += state.params.piSelf * (a.by - a.b0y);
      },
    }),

    defineEnergyTerm({
      id: "authenticity_cost",
      label: "Speech-Belief Authenticity Precision",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * Pi_auth * ||s_i - b_i||^2",
      phenomena: ["world_actualization", "pimo_masking"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        return 0.5 * state.params.piAuth * (dx * dx + dy * dy);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const dx = a.sx - a.bx;
        const dy = a.sy - a.by;
        out.dFdsx += state.params.piAuth * dx;
        out.dFdsy += state.params.piAuth * dy;
        out.dFdbx -= state.params.piAuth * dx;
        out.dFdby -= state.params.piAuth * dy;
      },
    }),

    defineEnergyTerm({
      id: "social_belief_bms",
      label: "Markov-Blanket BMS Belief Coupling, Velocity Alignment & IG_2D Trust KL",
      provenance: "T0_PURE_AIF",
      dof: 1,
      equation:
        "(1/Z_0) * sum_{j!=i} [K_ij * (W_ij * (E_b + E_v - C_0) + (1 - W_ij) * E_out * psi) + KL(W_ij || pi_ij)]",
      phenomena: ["social_consensus", "comm_cut_falsification"],
      eval(state, ctx) {
        if (state.channel.commCut) return 0;
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        const invZ = 1.0 / Z0;
        let total = 0;

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const dx = ai.x - aj.x;
          const dy = ai.y - aj.y;
          const k = state.channel.spatialKernel(dx, dy);
          const dbx = ai.bx - aj.sx;
          const dby = ai.by - aj.sy;
          const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
          const dvx = ai.vx - aj.vx;
          const dvy = ai.vy - aj.vy;
          const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
          const eIn = errB + errV - P.c0;
          const psi = 1.0 - Math.exp(-errB);
          const w = state.channel.effectiveWeight(i, j);
          const piPrior = state.channel.priorProb(ai.sigma2, aj.sigma2);
          total +=
            invZ *
            (k * (w * eIn + (1.0 - w) * P.eOut * psi) + bernoulliKLProb(w, piPrior));
        }
        return total;
      },
      grad(state, ctx, out) {
        if (state.channel.commCut) return;
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        const invZ = 1.0 / Z0;
        const invRs2 = 1.0 / (state.channel.senseRadius * state.channel.senseRadius);

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const dx = ai.x - aj.x;
          const dy = ai.y - aj.y;
          const k = state.channel.spatialKernel(dx, dy);
          const dbx = ai.bx - aj.sx;
          const dby = ai.by - aj.sy;
          const errB = 0.5 * P.piBms * (dbx * dbx + dby * dby);
          const expNegErrB = Math.exp(-errB);
          const psi = 1.0 - expNegErrB;
          const dvx = ai.vx - aj.vx;
          const dvy = ai.vy - aj.vy;
          const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
          const eIn = errB + errV - P.c0;
          const w = state.channel.effectiveWeight(i, j);
          const piPrior = state.channel.priorProb(ai.sigma2, aj.sigma2);

          const bWeight = w + (1.0 - w) * P.eOut * expNegErrB;
          out.dFdbx += invZ * k * bWeight * P.piBms * dbx;
          out.dFdby += invZ * k * bWeight * P.piBms * dby;
          out.dFdvx += invZ * k * w * P.velAlign * dvx;
          out.dFdvy += invZ * k * w * P.velAlign * dvy;

          const pairEnergy = w * eIn + (1.0 - w) * P.eOut * psi;
          const dKFactor = -invZ * k * invRs2 * pairEnergy;
          out.dFdx += dKFactor * dx;
          out.dFdy += dKFactor * dy;

          out.dFdW[j] =
            out.dFdW[j]! +
            invZ * (k * (eIn - P.eOut * psi) + dBernoulliKLProbDw(w, piPrior));
        }
      },
    }),

    defineEnergyTerm({
      id: "social_conformity",
      label: "Trusted-Peer Public Speech Conformity Precision",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "(Pi_c / 2Z_0) * sum_{j!=i} K_ij * W_ij * ||s_i - s_j||^2",
      phenomena: ["pimo_masking", "social_consensus"],
      eval(state, ctx) {
        if (state.channel.commCut) return 0;
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        const invZ = 1.0 / Z0;
        let total = 0;

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const k = state.channel.spatialKernel(ai.x - aj.x, ai.y - aj.y);
          const w = state.channel.effectiveWeight(i, j);
          const dsx = ai.sx - aj.sx;
          const dsy = ai.sy - aj.sy;
          total += invZ * k * w * 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);
        }
        return total;
      },
      grad(state, ctx, out) {
        if (state.channel.commCut) return;
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        const invZ = 1.0 / Z0;
        const invRs2 = 1.0 / (state.channel.senseRadius * state.channel.senseRadius);

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const dx = ai.x - aj.x;
          const dy = ai.y - aj.y;
          const k = state.channel.spatialKernel(dx, dy);
          const w = state.channel.effectiveWeight(i, j);
          const dsx = ai.sx - aj.sx;
          const dsy = ai.sy - aj.sy;
          const errS = 0.5 * P.piConformity * (dsx * dsx + dsy * dsy);

          out.dFdsx += invZ * k * w * P.piConformity * dsx;
          out.dFdsy += invZ * k * w * P.piConformity * dsy;
          const dKFactor = -invZ * k * invRs2 * w * errS;
          out.dFdx += dKFactor * dx;
          out.dFdy += dKFactor * dy;
          out.dFdW[j] = out.dFdW[j]! + invZ * k * errS;
        }
      },
    }),

    defineEnergyTerm({
      id: "arena_and_body_bounds",
      label: "Solid-Body Exclusion, Arena Boundary & Kinetic Damping",
      provenance: "T1_WORLD_PHYSICS",
      dof: 3,
      equation: "U_body(d < r_body) + U_arena(r > R) + 0.5 * k_v * ||v_i||^2",
      phenomena: ["social_consensus", "world_actualization"],
      eval(state, ctx) {
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        let energy = 0.5 * P.kVelDamp * (ai.vx * ai.vx + ai.vy * ai.vy);

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const d = Math.hypot(ai.x - aj.x, ai.y - aj.y);
          if (d < P.bodyRadius) {
            const pen = P.bodyRadius - d;
            energy += 0.5 * P.kBody * pen * pen;
          }
        }

        const r = Math.hypot(ai.x, ai.y);
        if (r > P.arenaRadius) {
          const pen = r - P.arenaRadius;
          energy += 0.5 * P.kArena * pen * pen;
        }

        return energy;
      },
      grad(state, ctx, out) {
        const i = ctx.agentIndex;
        const ai = state.agents[i]!;
        const P = state.params;
        out.dFdvx += P.kVelDamp * ai.vx;
        out.dFdvy += P.kVelDamp * ai.vy;

        for (let j = 0; j < state.agents.length; j++) {
          if (j === i) continue;
          const aj = state.agents[j]!;
          const dx = ai.x - aj.x;
          const dy = ai.y - aj.y;
          const d = Math.hypot(dx, dy);
          if (d < P.bodyRadius && d > 1e-9) {
            const pen = P.bodyRadius - d;
            const scale = -P.kBody * pen / d;
            out.dFdx += scale * dx;
            out.dFdy += scale * dy;
          }
        }

        const r = Math.hypot(ai.x, ai.y);
        if (r > P.arenaRadius && r > 1e-9) {
          const pen = r - P.arenaRadius;
          const scale = P.kArena * pen / r;
          out.dFdx += scale * ai.x;
          out.dFdy += scale * ai.y;
        }
      },
    }),

    defineEnergyTerm({
      id: "conviction_ring",
      label: "Isotropic 2D Stance-Conviction Ring Prior",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
      phenomena: ["conviction_vividity"],
      eval(state, ctx) {
        const a = state.agents[ctx.agentIndex]!;
        const P = state.params;
        const diff = a.bx * a.bx + a.by * a.by - P.ringR0 * P.ringR0;
        return 0.25 * P.kRing * diff * diff;
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const P = state.params;
        const diff = a.bx * a.bx + a.by * a.by - P.ringR0 * P.ringR0;
        out.dFdbx += P.kRing * diff * a.bx;
        out.dFdby += P.kRing * diff * a.by;
      },
    }),
  ];

  return new CompositeFreeEnergy<SocialFieldState, SocialEvalCtx, SocialAgentGrad>(
    terms,
    [field.describeProvenance()],
    {
      id: "social_field_proto_vfe",
      label: "SocialFieldProto Unified Variational Free Energy",
    },
  );
}

/**
 * Create coordinate accessors for all `9 + (N - 1)` free coordinates of agent `agentIndex`
 * for exact finite-difference verification via {@link verifyGradients}.
 */
export function socialAgentAccessors(
  agentIndex: number,
  nAgents: number,
  includeTrust = true,
): CoordinateAccessor<SocialFieldState, SocialAgentGrad>[] {
  const accessors: CoordinateAccessor<SocialFieldState, SocialAgentGrad>[] = [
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
      name: `a[${agentIndex}].gateLogit`,
      get: (s) => s.agents[agentIndex]!.gateLogit,
      set: (s, v) => {
        s.agents[agentIndex]!.gateLogit = v;
      },
      analyticGrad: (g) => g.dFdq,
    },
  ];

  if (includeTrust) {
    for (let j = 0; j < nAgents; j++) {
      if (j === agentIndex) continue;
      const peer = j;
      accessors.push({
        name: `W[${agentIndex},${peer}]`,
        get: (s) => s.channel.weights[agentIndex * nAgents + peer]!,
        set: (s, v) => {
          s.channel.weights[agentIndex * nAgents + peer] = v;
        },
        analyticGrad: (g) => g.dFdW[peer]!,
      });
    }
  }

  return accessors;
}

export interface SocialFieldSummary {
  readonly meanBeliefMag: number;
  readonly beliefConsensus: number;
  readonly meanMaskGap: number;
  readonly meanTrust: number;
  readonly worldDepth: number;
  readonly worldTrackingError: number;
  readonly meanFreeEnergy: number;
}

/**
 * Self-contained multi-agent variational prototype wired directly to
 * `CompositeFreeEnergy`, `SpatialGridField`, and `CouplingChannel`.
 */
export class SocialFieldProto {
  readonly state: SocialFieldState;
  readonly energy: CompositeFreeEnergy<SocialFieldState, SocialEvalCtx, SocialAgentGrad>;

  constructor(
    overrides: Partial<SocialFieldParams> = {},
    disabledTerms?: Iterable<string>,
  ) {
    const params: SocialFieldParams = {
      ...DEFAULT_SOCIAL_FIELD_PARAMS,
      ...overrides,
    };

    const field = new SpatialGridField({
      gridN: 10,
      halfExtent: 1.0,
      worldRadius: params.worldRadius,
      lambdaBase: params.lambdaBase,
      envBaselineFn: () => [params.envBx, params.envBy] as const,
    });

    const channel = new CouplingChannel({
      nAgents: params.nAgents,
      senseRadius: params.senseRadius,
      priorLogitBias: params.priorLogitBias,
      igWeight: params.igWeight,
      sigmaSoc2: params.sigmaSoc2,
      initialTrust: 0.55,
      commCut: params.commCut,
    });

    // Deterministic, symmetric-breaking ring initialization (zero RNG dependency)
    const agents: SocialAgentState[] = [];
    for (let i = 0; i < params.nAgents; i++) {
      const angle = (2.0 * Math.PI * i) / params.nAgents;
      const radius = 0.24;
      // Spread initial beliefs across a wedge around +e_x so consensus vs commCut is stark
      const bAngle = -0.95 + (1.9 * i) / Math.max(1, params.nAgents - 1);
      const bx = 0.55 * Math.cos(bAngle);
      const by = 0.55 * Math.sin(bAngle);
      agents.push({
        id: i,
        x: radius * Math.cos(angle),
        y: radius * Math.sin(angle),
        vx: -0.05 * Math.sin(angle),
        vy: 0.05 * Math.cos(angle),
        bx,
        by,
        b0x: bx,
        b0y: by,
        sx: bx,
        sy: by,
        gateLogit: 0.6,
        sigma2: 0.15 + 0.08 * (i % 3),
      });
    }

    this.state = {
      agents,
      field,
      channel,
      params,
      time: 0,
    };

    const baseEnergy = buildSocialFieldEnergy(field);
    this.energy = disabledTerms ? baseEnergy.without(disabledTerms) : baseEnergy;
  }

  /** Toggle Atlas Tile 01 `commCut` counterfactual on the live channel. */
  setCommCut(cut: boolean): void {
    this.state.channel.setCommCut(cut);
  }

  /** Advance all agents and the linear mutable world field by `dt` via exact gradient descent. */
  step(dt = 0.04): void {
    const { agents, field, channel, params } = this.state;
    const n = agents.length;
    const grads: SocialAgentGrad[] = new Array<SocialAgentGrad>(n);

    for (let i = 0; i < n; i++) {
      const g = createSocialAgentGrad(n);
      this.energy.grad(this.state, { agentIndex: i }, g);
      grads[i] = g;
    }

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const g = grads[i]!;

      a.bx -= dt * 0.9 * g.dFdbx;
      a.by -= dt * 0.9 * g.dFdby;
      a.sx -= dt * 1.4 * g.dFdsx;
      a.sy -= dt * 1.4 * g.dFdsy;

      a.vx -= dt * (0.45 * g.dFdx + g.dFdvx);
      a.vy -= dt * (0.45 * g.dFdy + g.dFdvy);
      a.x += dt * a.vx;
      a.y += dt * a.vy;

      a.gateLogit = Math.max(-4.0, Math.min(4.0, a.gateLogit - dt * 1.5 * g.dFdq));
      channel.stepTrustFromGrad(i, g.dFdW, dt, 2.5);
    }

    const sources = agents.map((a) => ({
      x: a.x,
      y: a.y,
      sx: a.sx,
      sy: a.sy,
      couplingWeight: params.etaW * sigmoid(a.gateLogit),
    }));
    field.step(dt, sources);
    this.state.time += dt;
  }

  /** Run `steps` gradient-flow substeps of size `dt`. */
  run(steps: number, dt = 0.04): SocialFieldSummary {
    for (let k = 0; k < steps; k++) {
      this.step(dt);
    }
    return this.summarize();
  }

  /** Compute concise behavioral summary metrics across the population and world field. */
  summarize(): SocialFieldSummary {
    const { agents, field, channel, params } = this.state;
    const n = agents.length;
    let magSum = 0;
    let uxSum = 0;
    let uySum = 0;
    let maskSum = 0;
    let trackErrSum = 0;
    let feSum = 0;

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const mag = Math.hypot(a.bx, a.by);
      magSum += mag;
      if (mag > 1e-8) {
        uxSum += a.bx / mag;
        uySum += a.by / mag;
      }
      maskSum += Math.hypot(a.sx - a.bx, a.sy - a.by);
      trackErrSum += Math.hypot(a.bx - params.envBx, a.by - params.envBy);
      feSum += this.energy.eval(this.state, { agentIndex: i });
    }

    const act = field.actualizationSummary();
    return {
      meanBeliefMag: magSum / n,
      beliefConsensus: Math.hypot(uxSum, uySum) / n,
      meanMaskGap: maskSum / n,
      meanTrust: channel.meanTrust(),
      worldDepth: act.depth,
      worldTrackingError: trackErrSum / n,
      meanFreeEnergy: feSum / n,
    };
  }

  /** Verify analytical gradients against central FD for agent `agentIndex`. */
  verifyAgentGradients(
    agentIndex = 0,
    options: { eps?: number; tol?: number; checkPerTerm?: boolean } = {},
  ): GradientVerificationReport {
    return verifyGradients({
      energy: this.energy,
      state: this.state,
      ctx: { agentIndex },
      createGrad: () => createSocialAgentGrad(this.state.agents.length),
      accessors: socialAgentAccessors(
        agentIndex,
        this.state.agents.length,
        !this.state.channel.commCut,
      ),
      eps: options.eps ?? 1e-6,
      tol: options.tol ?? 1e-8,
      checkPerTerm: options.checkPerTerm ?? true,
    });
  }
}

/**
 * Standard suite of behavioral probes for automated Leave-One-Out causal-necessity ablation
 * of `SocialFieldProto`.
 */
export function buildSocialFieldProbes(): BehavioralProbe[] {
  return [
    {
      id: "social_consensus",
      label: "Peer belief consensus under open blanket",
      run(disabled) {
        const sim = new SocialFieldProto(
          { piWorld: 0.05, piSelf: 0.05, piBms: 4.5, c0: 1.2, kRing: 1.2 },
          disabled,
        );
        const s = sim.run(90, 0.04);
        return {
          passed: s.beliefConsensus > 0.94 && s.meanTrust > 0.55,
          metric: s.beliefConsensus,
          detail: `consensus=${s.beliefConsensus.toFixed(3)} trust=${s.meanTrust.toFixed(3)}`,
        };
      },
    },
    {
      id: "empirical_tracking",
      label: "Open sensory gate + world likelihood pulls belief toward strong empirical truth",
      run(disabled) {
        const sim = new SocialFieldProto(
          {
            nAgents: 4,
            piWorld: 4.5,
            piSelf: 0.15,
            piBms: 0.0,
            piConformity: 0.0,
            kRing: 0.0,
            kappaG: 2.5,
            g0: 0.92,
            etaW: 0.0,
            envBx: -0.75,
            envBy: 0.0,
            commCut: true,
          },
          disabled,
        );
        // Start with half-closed gate so sensory_gate_kl must open the gate to track reality
        for (const a of sim.state.agents) {
          a.gateLogit = -1.2;
        }
        const s = sim.run(90, 0.04);
        return {
          passed: s.worldTrackingError < 0.28,
          metric: s.worldTrackingError,
          detail: `trackErr=${s.worldTrackingError.toFixed(3)}`,
        };
      },
    },
    {
      id: "conviction_vividity",
      label: "Conviction ring sustains vivid stances away from origin",
      run(disabled) {
        const sim = new SocialFieldProto(
          {
            nAgents: 4,
            piWorld: 0.3,
            piSelf: 0.3,
            kRing: 2.2,
            ringR0: 0.78,
            envBx: 0.0,
            envBy: 0.0,
            commCut: true,
          },
          disabled,
        );
        for (const a of sim.state.agents) {
          a.bx = 0.25;
          a.by = 0.05;
          a.b0x = 0.0;
          a.b0y = 0.0;
          a.sx = 0.25;
          a.sy = 0.05;
        }
        const s = sim.run(90, 0.04);
        return {
          passed: s.meanBeliefMag > 0.62,
          metric: s.meanBeliefMag,
          detail: `|b|=${s.meanBeliefMag.toFixed(3)}`,
        };
      },
    },
    {
      id: "pimo_masking",
      label: "Conflicting peer conformity + private anchor induces speech-belief gap",
      run(disabled) {
        const sim = new SocialFieldProto(
          {
            nAgents: 5,
            piWorld: 0.0,
            piSelf: 2.5,
            piAuth: 0.8,
            piBms: 0.5,
            piConformity: 6.0,
            c0: 1.5,
            kRing: 0.0,
          },
          disabled,
        );
        // Agent 0 privately dissents (-0.8, 0) while peers 1..4 publicly endorse (+0.8, 0)
        sim.state.agents[0]!.bx = -0.8;
        sim.state.agents[0]!.by = 0.0;
        sim.state.agents[0]!.b0x = -0.8;
        sim.state.agents[0]!.b0y = 0.0;
        sim.state.agents[0]!.sx = -0.8;
        sim.state.agents[0]!.sy = 0.0;
        for (let i = 1; i < sim.state.agents.length; i++) {
          const a = sim.state.agents[i]!;
          a.bx = 0.8;
          a.by = 0.0;
          a.b0x = 0.8;
          a.b0y = 0.0;
          a.sx = 0.8;
          a.sy = 0.0;
        }
        sim.run(70, 0.04);
        const dissenter = sim.state.agents[0]!;
        const gap = Math.hypot(dissenter.sx - dissenter.bx, dissenter.sy - dissenter.by);
        return {
          passed: gap > 0.25 && dissenter.bx < -0.25 && dissenter.sx > dissenter.bx + 0.25,
          metric: gap,
          detail: `gap=${gap.toFixed(3)} bx=${dissenter.bx.toFixed(2)} sx=${dissenter.sx.toFixed(2)}`,
        };
      },
    },
    {
      id: "world_actualization",
      label: "Authentic enacted speech sculpts mutable world field away from neutral baseline",
      run(disabled) {
        const sim = new SocialFieldProto(
          {
            nAgents: 5,
            piWorld: 0.1,
            piSelf: 2.0,
            piAuth: 2.5,
            piConformity: 0.0,
            piBms: 0.0,
            kRing: 0.0,
            etaW: 2.8,
            worldRadius: 0.45,
            lambdaBase: 0.35,
            envBx: 0.0,
            envBy: 0.0,
            commCut: true,
          },
          disabled,
        );
        for (const a of sim.state.agents) {
          a.bx = 0.8;
          a.by = 0.0;
          a.b0x = 0.8;
          a.b0y = 0.0;
          // Start public speech at 0 so authenticity_cost must drive s -> b to sculpt the field
          a.sx = 0.0;
          a.sy = 0.0;
        }
        const s = sim.run(80, 0.04);
        const center = sim.state.field.sampleField(0, 0);
        const localDepth = Math.hypot(center.zx, center.zy);
        return {
          passed: s.worldDepth > 0.25 && localDepth > 0.55,
          metric: localDepth,
          detail: `worldDepth=${s.worldDepth.toFixed(3)} local=${localDepth.toFixed(3)}`,
        };
      },
    },
  ];
}

/**
 * Run the full automated Leave-One-Out causal-necessity ablation matrix on `SocialFieldProto`.
 */
export function runSocialFieldAblation(): AblationMatrixResult {
  const proto = new SocialFieldProto();
  return runAblationMatrix({
    energy: proto.energy,
    probes: buildSocialFieldProbes(),
  });
}
