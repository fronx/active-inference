/**
 * Spirit Realm Level 1c — Zero-Graft-Debt Mutable World Field & Exact Empowerment
 * built cleanly as a Layer-2 model spec on top of `packages/aif-ts/`.
 *
 * Strictly zero imports from `../engine/*`.
 * Every variational force is composed inside a `CompositeFreeEnergy` from 11 explicit
 * `EnergyTerm`s with ZERO `T3_GRAFT_DEBT` (`graftDebtScore === 0`):
 *
 *   - `T0_PURE_AIF`:       `social_belief_bms`, `social_conformity`, `sensory_gate_kl`, `authenticity_cost`
 *   - `T1_WORLD_PHYSICS`:  `world_likelihood`, `body_space_arena` (+ linear `SpatialGridField`)
 *   - `T2_REGIME_PRIOR`:   `agency_empowerment`, `kinetic_self_propulsion`, `identity_anchor`,
 *                          `conviction_ring`, `binary_worldview`
 *
 * Low-level storage aliasing (dense `N <= 120` vs. sparse `N > 120`), 8-ray horizon transmittance,
 * double-buffered CPU integrators, and sandbox utilities live inside `./level1c/`.
 */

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
import { SpatialGridField } from "../../../packages/aif-ts/src/dsl/field.js";
import {
  clamp,
  logCosh,
  sigmoid,
  welschPotential,
  welschWeight,
} from "../../../packages/aif-ts/src/math/kalman.js";
import { Vec2, quadraticForm } from "../../../packages/aif-ts/src/math/vec2.js";
import { wendlandC2Kernel } from "../../../packages/aif-ts/src/spatial/kernels.js";
import { SparseCouplingChannel } from "../../../packages/aif-ts/src/spatial/sparseChannel.js";
import { SpatialIndex2D } from "../../../packages/aif-ts/src/spatial/spatialHash.js";
import {
  milestoneFromComposite,
  scoreMilestone,
  type MilestoneRecord,
  type MilestoneScore,
} from "../../../packages/aif-ts/src/workbench/ledger.js";
import {
  verifyGradients,
  type GradientVerificationReport,
} from "../../../packages/aif-ts/src/workbench/verifyGradients.js";
import {
  createInitialResourceSites,
  DEFAULT_INITIAL_VITALITY,
  SOLO_INITIAL_VITALITY,
} from "./level1cNeeds.js";
import {
  ARENA_K,
  BELIEF_BOUND_K,
  BELIEF_BOUND_R,
  BIN_K,
  BIN_M,
  BODY_K,
  DEFAULT_LEVEL1C_PARAMS,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  INV_Z0,
  LEVEL1C_DEFAULT_GRID_HALF,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  LEVEL1C_SPARSE_THRESHOLD,
  LEVEL1C_VERIFIED_PHENOMENA,
  OCC_RAYS,
  PRIOR_LOGIT_BIAS,
  RING_R0,
  SPACE_K,
  SPARSE_SLOT_CAPACITY,
  SPEED_WELL_K,
  createLevel1cGrad,
  type Level1cAgentGrad,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cEvalCtx,
  type Level1cParams,
  type Level1cState,
} from "./level1c/constants.js";
import { Level1cRuntime } from "./level1c/integrators.js";
import {
  addAgentsToState,
  createInitialAgents,
  level1cAgentAccessors,
  mulberry32,
  paintWorldFieldOnState,
  triggerDidacticEventOnState,
} from "./level1c/sandboxTools.js";
import {
  forEachInfluencedPeer,
  forEachNearbyBody,
  forEachTrustedPeer,
  infoGainPriorLogit,
  reinitTrustFromState,
} from "./level1c/topology.js";
import {
  effectiveSpaceRadius,
  evalHorizonTransmittance,
  forEachWorldWorkCell,
  level1cCellAreaWeight,
  level1cEnvBaselineAt,
  level1cKalmanGain,
  level1cLambdaAt,
  recommendedGridN,
  sampleLocalWorldAt,
  sampleLocalWorldFast,
  syncFieldEnvOnly,
  syncFieldTerrainAndEnv,
} from "./level1c/worldField.js";

// Re-export full public contract so consumers have a single clean import point
export {
  DEFAULT_LEVEL1C_PARAMS,
  LEVEL1C_DEFAULT_GRID_HALF,
  LEVEL1C_GRID_N,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  LEVEL1C_MODEL_SPEC,
  LEVEL1C_PARAMETER_SCHEMA,
  LEVEL1C_PASS0_EXPLORE_MILESTONE,
  LEVEL1C_PRESETS,
  LEVEL1C_SPARSE_THRESHOLD,
  LEVEL1C_VERIFIED_PHENOMENA,
  createLevel1cGrad,
  hasCustomLevel1cOverrides,
  zeroLevel1cGrad,
  type Level1cAgentGrad,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cEnvGrainMode,
  type Level1cEvalCtx,
  type Level1cParams,
  type Level1cPresetId,
  type Level1cSpawnAgentSpec,
  type Level1cState,
  type Level1cTerrainMode,
} from "./level1c/constants.js";
export {
  effectiveSpaceRadius,
  level1cCellAreaWeight,
  level1cEnvBaselineAt,
  level1cKalmanGain,
  level1cLambdaAt,
  recommendedArenaRadius,
  recommendedGridN,
} from "./level1c/worldField.js";
export { level1cAgentAccessors } from "./level1c/sandboxTools.js";

// Reused zero-allocation vector scratches for single-threaded `CompositeFreeEnergy` evaluation
const _gap = new Vec2();
const _patchBelief = new Vec2();
const _patchPos = new Vec2();

// ---------------------------------------------------------------------------
// Composable Zero-Graft-Debt Variational Free Energy (`CompositeFreeEnergy`)
// ---------------------------------------------------------------------------

/**
 * Construct the exact zero-`T3_GRAFT_DEBT` `CompositeFreeEnergy` for Spirit Realm Level 1c.
 * Every term is written cleanly over `Vec2` and topological visitors (`forEachTrustedPeer`,
 * `forEachInfluencedPeer`, `forEachNearbyBody`, `forEachWorldWorkCell`) with analytical
 * gradients verified `< 1e-6` across all 10 coordinate groups (`bx, by, sx, sy, x, y, vx, vy, g, W`).
 */
export function buildLevel1cEnergy(
  field: SpatialGridField,
): CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad> {
  const terms: EnergyTerm<Level1cState, Level1cEvalCtx, Level1cAgentGrad>[] = [
    // 1. T0_PURE_AIF: Markov-Blanket BMS, Velocity Alignment & IG_2D Trust KL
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
        const a = state.agents[ctx.agentIndex]!;
        let total = 0;

        forEachTrustedPeer(state, ctx.agentIndex, (peer, link) => {
          const ell0 = infoGainPriorLogit(a, peer);
          let term = link.kl(ell0);
          if (link.inRange) {
            const errB = quadraticForm(a.belief, peer.speech, a.piBms);
            const errV = quadraticForm(a.vel, peer.vel, P.velAlign);
            const eIn = errB + errV - a.c0;
            const psi = welschPotential(errB);
            term += link.k * (link.w * eIn + (1 - link.w) * a.eOut * psi);
          }
          total += INV_Z0 * term;
        });
        return total;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const a = state.agents[ctx.agentIndex]!;

        forEachTrustedPeer(state, ctx.agentIndex, (peer, link) => {
          let dW = link.klGradW(infoGainPriorLogit(a, peer));
          if (link.inRange) {
            _gap.subInto(a.belief, peer.speech);
            const errB = 0.5 * a.piBms * _gap.normSq();
            const errV = quadraticForm(a.vel, peer.vel, P.velAlign);
            const eIn = errB + errV - a.c0;
            const expNeg = welschWeight(errB);
            const psi = 1 - expNeg;

            const bWeight = link.w + (1 - link.w) * a.eOut * expNeg;
            out.belief.addScaled(_gap, INV_Z0 * link.k * bWeight * a.piBms);

            _gap.subInto(a.vel, peer.vel);
            out.vel.addScaled(_gap, INV_Z0 * link.k * link.w * P.velAlign);

            const pairE = link.w * eIn + (1 - link.w) * a.eOut * psi;
            out.pos.addScaled(link.disp, INV_Z0 * link.dKFactor * pairE);
            dW += link.k * (eIn - a.eOut * psi);
          }
          out.trust[link.gradSlot] = out.trust[link.gradSlot]! + INV_Z0 * dW;
        });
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
        const a = state.agents[ctx.agentIndex]!;
        if (state.params.commCut || a.piConformity <= 0) return 0;
        let total = 0;

        forEachTrustedPeer(state, ctx.agentIndex, (peer, link) => {
          if (!link.inRange) return;
          total += INV_Z0 * link.k * link.w * quadraticForm(a.speech, peer.speech, a.piConformity);
        });
        return total;
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        if (state.params.commCut || a.piConformity <= 0) return;

        forEachTrustedPeer(state, ctx.agentIndex, (peer, link) => {
          if (!link.inRange) return;
          _gap.subInto(a.speech, peer.speech);
          const errS = 0.5 * a.piConformity * _gap.normSq();
          out.speech.addScaled(_gap, INV_Z0 * link.k * link.w * a.piConformity);
          out.pos.addScaled(link.disp, INV_Z0 * link.dKFactor * link.w * errS);
          out.trust[link.gradSlot] = out.trust[link.gradSlot]! + INV_Z0 * link.k * errS;
        });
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
        return state.params.kappaG * bernoulliKLProb(a.gate, clamp(a.g0, 0.04, 0.96));
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        out.gate += state.params.kappaG * dBernoulliKLProbDw(a.gate, clamp(a.g0, 0.04, 0.96));
      },
    }),

    // 4. T2_REGIME_PRIOR: Counterfactual Work & Precision-Normalized Kalman Empowerment Deficit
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
        const wA = level1cCellAreaWeight(state.field);
        const baseCi = P.etaW * geomExp * gVal * a.actionAim;

        let rWorldSum = 0;
        forEachWorldWorkCell(state, i, baseCi, (c) => {
          if (c.denAll > 1e-12 && c.denOther > 1e-12) {
            const alphaAll = c.cg / c.denAll;
            const alphaOther = c.cOther / c.denOther;
            rWorldSum +=
              wA * (((c.lam * c.lam * c.cig) / (c.denAll * c.denOther)) * (alphaAll + alphaOther));
          }
        });

        let rSocSum = 0;
        forEachInfluencedPeer(state, i, (peer, k, _dKFactor, wji) => {
          const gain = level1cKalmanGain(peer.sigma2, a.sigma2, peer.sigmaSoc2);
          rSocSum += ((peer.piBms * INV_Z0) * k * wji * gain) / peer.totalBeliefPrec;
        });

        const emp = a.actionAim * Math.tanh(P.gammaW * rWorldSum + P.wSoc * rSocSum);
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
        const wA = level1cCellAreaWeight(state.field);
        const invRw2 = 1 / (P.worldRadius * P.worldRadius);
        const rwPrefactor = P.etaW * a.actionAim;

        let rWorldSum = 0;
        let dRWorldDg = 0;
        let dRWorldDx = 0;
        let dRWorldDy = 0;
        forEachWorldWorkCell(state, i, rwPrefactor * geomExp * gVal, (c) => {
          if (c.denAll > 1e-12 && c.denOther > 1e-12) {
            const invDenAll = 1 / c.denAll;
            const alphaAll = c.cg * invDenAll;
            const alphaOther = c.cOther / c.denOther;
            const dPhi = ((c.lam * c.lam * c.cig * invDenAll) / c.denOther) * (alphaAll + alphaOther);
            const dfDc = 2 * c.lam * c.lam * c.cg * invDenAll * invDenAll * invDenAll;
            rWorldSum += wA * dPhi;
            dRWorldDg += wA * dfDc * (rwPrefactor * geomExp * c.kw);
            dRWorldDx +=
              wA * dfDc * (rwPrefactor * gVal * c.kw * (dGeomExpDx - geomExp * c.disp.x * invRw2));
            dRWorldDy +=
              wA * dfDc * (rwPrefactor * gVal * c.kw * (dGeomExpDy - geomExp * c.disp.y * invRw2));
          }
        });

        let rSocSum = 0;
        let dRSocDx = 0;
        let dRSocDy = 0;
        forEachInfluencedPeer(state, i, (peer, k, dKFactor, wji, disp) => {
          const gain = level1cKalmanGain(peer.sigma2, a.sigma2, peer.sigmaSoc2);
          const coeff = ((peer.piBms * INV_Z0) * wji * gain) / peer.totalBeliefPrec;
          rSocSum += coeff * k;
          dRSocDx += coeff * dKFactor * disp.x;
          dRSocDy += coeff * dKFactor * disp.y;
        });

        const rTotal = Math.tanh(P.gammaW * rWorldSum + P.wSoc * rSocSum);
        const emp = a.actionAim * rTotal;
        const def = Math.max(0, a.ePref - emp);
        if (def > 0) {
          const dFdu = -P.kappaE * def * a.actionAim * (1 - rTotal * rTotal);
          out.gate += dFdu * (P.gammaW * dRWorldDg);
          out.pos.addPairScaled(
            P.gammaW * dRWorldDx + P.wSoc * dRSocDx,
            P.gammaW * dRWorldDy + P.wSoc * dRSocDy,
            dFdu,
          );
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
        const vDiff = a.vel.normSq() - a.vPref * a.vPref;
        return 0.25 * SPEED_WELL_K * vDiff * vDiff;
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        const vDiff = a.vel.normSq() - a.vPref * a.vPref;
        out.vel.addScaled(a.vel, SPEED_WELL_K * vDiff);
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
        return quadraticForm(a.speech, a.belief, a.piAuth);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        _gap.subInto(a.speech, a.belief);
        out.speech.addScaled(_gap, a.piAuth);
        out.belief.addScaled(_gap, -a.piAuth);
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
        const a = state.agents[ctx.agentIndex]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp } = evalHorizonTransmittance(state, ctx.agentIndex, false);
        const normArea = 2 * Math.PI * P.worldRadius * P.worldRadius;
        const wRes = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        let energy = 0.5 * P.piWorld * geomExp * gVal * (wRes.weightedSqErr / normArea);

        if (P.patchActive) {
          _patchPos.set(P.patchX, P.patchY);
          _patchBelief.set(P.patchBx, P.patchBy);
          const kP = Math.exp(-a.pos.distSqTo(_patchPos) / (2 * P.patchRadius * P.patchRadius));
          energy += quadraticForm(a.belief, _patchBelief, P.patchStrength * kP);
        }
        return energy;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const a = state.agents[ctx.agentIndex]!;
        const gVal = clamp(a.gate, 1e-7, 1 - 1e-7);
        const { geomExp, dGeomExpDx, dGeomExpDy } = evalHorizonTransmittance(
          state,
          ctx.agentIndex,
          true,
        );
        const invNorm = 1 / (2 * Math.PI * P.worldRadius * P.worldRadius);
        const wRes = state.field.worldErrorAndGrad(a.x, a.y, a.bx, a.by);
        const errSum = wRes.weightedSqErr * invNorm;
        const halfPiEff = 0.5 * P.piWorld * geomExp * gVal;

        out.belief.addPairScaled(wRes.dErrDbx, wRes.dErrDby, halfPiEff * invNorm);
        out.pos.addPairScaled(wRes.dErrDx, wRes.dErrDy, halfPiEff * invNorm);
        out.pos.addPairScaled(dGeomExpDx, dGeomExpDy, 0.5 * P.piWorld * gVal * errSum);
        out.gate += 0.5 * P.piWorld * geomExp * errSum;

        if (P.patchActive) {
          _patchPos.set(P.patchX, P.patchY);
          _patchBelief.set(P.patchBx, P.patchBy);
          const invRp2 = 1 / (P.patchRadius * P.patchRadius);
          const kP = Math.exp(-0.5 * a.pos.distSqTo(_patchPos) * invRp2);
          const piP = P.patchStrength * kP;
          _gap.subInto(a.belief, _patchBelief);
          const errP = 0.5 * _gap.normSq();
          out.belief.addScaled(_gap, piP);
          _gap.subInto(a.pos, _patchPos);
          out.pos.addScaled(_gap, -piP * errP * invRp2);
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
        const a = state.agents[ctx.agentIndex]!;
        const spaceR = effectiveSpaceRadius(P.bodyRadius);
        const queryR = Math.max(spaceR, P.bodyRadius);
        let energy = 0;

        forEachNearbyBody(state, ctx.agentIndex, queryR, (_peer, _disp, d) => {
          if (d < spaceR) energy += 0.5 * SPACE_K * (spaceR - d) ** 2;
          if (d < P.bodyRadius) energy += 0.5 * BODY_K * (P.bodyRadius - d) ** 2;
        });

        const rArena = a.pos.norm();
        if (rArena > P.arenaRadius) energy += 0.5 * ARENA_K * (rArena - P.arenaRadius) ** 2;
        const bMag = a.belief.norm();
        if (bMag > BELIEF_BOUND_R) energy += 0.5 * BELIEF_BOUND_K * (bMag - BELIEF_BOUND_R) ** 2;
        return energy;
      },
      grad(state, ctx, out) {
        const P = state.params;
        const a = state.agents[ctx.agentIndex]!;
        const spaceR = effectiveSpaceRadius(P.bodyRadius);
        const queryR = Math.max(spaceR, P.bodyRadius);

        forEachNearbyBody(state, ctx.agentIndex, queryR, (_peer, disp, d) => {
          if (d <= 1e-8) return;
          if (d < spaceR) out.pos.addScaled(disp, -(SPACE_K * (spaceR - d)) / d);
          if (d < P.bodyRadius) out.pos.addScaled(disp, -(BODY_K * (P.bodyRadius - d)) / d);
        });

        const rArena = a.pos.norm();
        if (rArena > P.arenaRadius && rArena > 1e-9) {
          out.pos.addScaled(a.pos, (ARENA_K * (rArena - P.arenaRadius)) / rArena);
        }
        const bMag = a.belief.norm();
        if (bMag > BELIEF_BOUND_R && bMag > 1e-9) {
          out.belief.addScaled(a.belief, (BELIEF_BOUND_K * (bMag - BELIEF_BOUND_R)) / bMag);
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
        return quadraticForm(a.belief, a.anchor, a.piSelf);
      },
      grad(state, ctx, out) {
        const a = state.agents[ctx.agentIndex]!;
        _gap.subInto(a.belief, a.anchor);
        out.belief.addScaled(_gap, a.piSelf);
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
        if (state.params.kRing <= 0) return 0;
        const a = state.agents[ctx.agentIndex]!;
        const diff = a.belief.normSq() - RING_R0 * RING_R0;
        return 0.25 * state.params.kRing * diff * diff;
      },
      grad(state, ctx, out) {
        if (state.params.kRing <= 0) return;
        const a = state.agents[ctx.agentIndex]!;
        const diff = a.belief.normSq() - RING_R0 * RING_R0;
        out.belief.addScaled(a.belief, state.params.kRing * diff);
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
        const gBin = state.params.gBinary;
        if (gBin <= 0) return 0;
        const b = state.agents[ctx.agentIndex]!.belief;
        return gBin * (0.5 * b.x * b.x - (BIN_M / BIN_K) * logCosh(BIN_K * b.x) + 0.75 * b.y * b.y);
      },
      grad(state, ctx, out) {
        const gBin = state.params.gBinary;
        if (gBin <= 0) return;
        const b = state.agents[ctx.agentIndex]!.belief;
        out.belief.addPairScaled(b.x - BIN_M * Math.tanh(BIN_K * b.x), 1.5 * b.y, gBin);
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

// ---------------------------------------------------------------------------
// Playable Layer-2 Level 1c Model Class (`Level1cModel`)
// ---------------------------------------------------------------------------

export class Level1cModel {
  public readonly state: Level1cState;
  public readonly energy: CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>;

  private readonly rng: () => number;
  private readonly runtime: Level1cRuntime;

  constructor(
    overrides: Partial<Level1cParams> = {},
    seed = 42,
    disabledTerms?: Iterable<string>,
  ) {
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

    this.state = {
      params: finalParams,
      agents: createInitialAgents(finalParams, rand),
      field,
      sparseMode,
      channel,
      ell: !sparseMode ? new Float64Array(n * n) : null,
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

    const baseEnergy = buildLevel1cEnergy(field);
    this.energy = disabledTerms ? baseEnergy.without(disabledTerms) : baseEnergy;
    this.runtime = new Level1cRuntime(this.state, this.energy, this.rng);

    this.reinitTrustFromState();
    this.updateGeometryAndFieldState();
  }

  public configureAgent(id: number, patch: Partial<Level1cAgentState>): void {
    const a = this.state.agents[id];
    if (!a) return;
    Object.assign(a, patch);
    if (patch.gateLogit !== undefined && patch.gate === undefined) {
      a.gateLogit = clamp(patch.gateLogit, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
      a.gate = sigmoid(a.gateLogit);
    } else if (patch.gate !== undefined && patch.gateLogit === undefined) {
      a.gate = clamp(patch.gate, sigmoid(GATE_LOGIT_MIN), sigmoid(GATE_LOGIT_MAX));
      a.gateLogit = clamp(Math.log(a.gate / (1 - a.gate)), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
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
      if (!cut && wasCut) this.reinitTrustFromState();
    }
    if (this.state.sparseChannel) {
      this.state.sparseChannel.setCommCut(cut);
      if (!cut && wasCut) this.reinitTrustFromState();
    }
    this.updateGeometryAndFieldState();
  }

  public setTermEnabled(termId: string, enabled: boolean): void {
    if (enabled) this.energy.enable(termId);
    else this.energy.disable(termId);
  }

  public setParamsInPlace(patch: Partial<Level1cParams>): void {
    const prev = this.state.params;
    const next: Level1cParams = { ...prev, ...patch };
    this.state.params = next;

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

    if (
      patch.needsEnabled !== undefined &&
      Boolean(patch.needsEnabled) !== Boolean(prev.needsEnabled)
    ) {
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
    syncFieldEnvOnly(this.state);
  }

  public syncFieldTerrainAndEnv(): void {
    syncFieldTerrainAndEnv(this.state);
  }

  public reinitTrustFromState(): void {
    reinitTrustFromState(this.state);
  }

  public updateGeometryAndFieldState(skipRespPass = false): void {
    this.runtime.updateGeometryAndFieldState(skipRespPass);
  }

  public step(dt: number): void {
    this.runtime.step(dt);
  }

  // Interactive Manipulation & Multi-Group Spawning
  public setLoopEnabled(enabled: boolean): void {
    this.runtime.loopEnabled = enabled;
  }

  public isLoopEnabled(): boolean {
    return this.runtime.loopEnabled;
  }

  public setPinnedBelief(agentId: number | null, bx?: number, by?: number): void {
    if (agentId === null || agentId < 0 || agentId >= this.state.agents.length) {
      this.runtime.pinnedBeliefId = null;
      return;
    }
    this.runtime.pinnedBeliefId = agentId;
    if (bx !== undefined && by !== undefined) {
      const a = this.state.agents[agentId]!;
      a.belief.set(clamp(bx, -1.15, 1.15), clamp(by, -1.15, 1.15));
      this.updateGeometryAndFieldState();
    }
  }

  public getPinnedBeliefId(): number | null {
    return this.runtime.pinnedBeliefId;
  }

  public setDraggedConfidence(ids: readonly number[] | null, sigma2?: number): void {
    if (!ids || ids.length === 0 || sigma2 === undefined) {
      this.runtime.draggedConfidence = null;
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
    this.runtime.draggedConfidence = idSet.size > 0 ? { ids: idSet, sigma2: clamped } : null;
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
      a.belief.scaleInPlace(-1);
      a.anchor.scaleInPlace(-1);
      a.speech.scaleInPlace(-1);
    }
    this.updateGeometryAndFieldState();
  }

  public paintWorldField(
    wx: number,
    wy: number,
    bx: number,
    by: number,
    radius = 0.24,
    strength = 0.45,
  ): void {
    paintWorldFieldOnState(this.state, this.runtime, wx, wy, bx, by, radius, strength);
  }

  public sampleLocalWorldFast(x: number, y: number): { zx: number; zy: number } {
    return sampleLocalWorldFast(this.state, x, y);
  }

  public sampleLocalWorldAt(x: number, y: number): { zx: number; zy: number } {
    return sampleLocalWorldAt(this.state, x, y);
  }

  public addAgents(specs: readonly Level1cSpawnAgentSpec[]): number[] {
    return addAgentsToState(this.state, this.runtime, specs);
  }

  public triggerDidacticEvent(
    kind: "wedge" | "expose_apex",
  ): { readonly focalId: number | null; readonly patchUpdated: boolean } {
    return triggerDidacticEventOnState(
      this.state,
      this.runtime,
      this.rng,
      (p) => this.setParamsInPlace(p),
      kind,
    );
  }

  // Scientific Introspection: Provenance, Per-Term Breakdown & FD Verification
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
      this.runtime.updateGeometryAndFieldState(true);
    }
    return this.energy.evalTermBreakdown(
      this.state,
      { agentIndex: idx },
      { createGrad: () => createLevel1cGrad(wLen) },
    );
  }

  public verifyAgentGradients(
    agentIndex = 0,
    options: { eps?: number; tol?: number; checkPerTerm?: boolean; includeTrust?: boolean } = {},
  ): GradientVerificationReport {
    const idx = clamp(Math.floor(agentIndex), 0, Math.max(0, this.state.agents.length - 1));
    const wLen = this.state.sparseMode ? SPARSE_SLOT_CAPACITY : this.state.agents.length;
    if (this.state.sparseMode) {
      this.runtime.updateGeometryAndFieldState(true);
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
