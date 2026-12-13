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
 * Each term's forward Free Energy equation is written directly over `Var` / `VarVec2` via
 * `autodiffTerm(...)`; both `eval()` and exact `grad()` execute the same equation through
 * `Tape.backward()`. Low-level topology, runtime integrators, and state factory helpers live
 * inside `./level1c/`.
 */

import {
  CompositeFreeEnergy,
  composeFreeEnergy,
  type EnergyBreakdown,
  type ProvenanceTermDescriptor,
  type TermBreakdownReport,
} from "../../../packages/aif-ts/src/dsl/energy.js";
import type { SpatialGridField } from "../../../packages/aif-ts/src/dsl/field.js";
import { clamp, sigmoid } from "../../../packages/aif-ts/src/math/kalman.js";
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
import { autodiffTerm } from "./level1c/adEnv.js";
import {
  ARENA_K,
  BELIEF_BOUND_K,
  BELIEF_BOUND_R,
  BETA_OCC,
  BIN_K,
  BIN_M,
  BODY_K,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  INV_Z0,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  LEVEL1C_VERIFIED_PHENOMENA,
  OCC_EPS_D2,
  OCC_RAYS,
  RING_R0,
  SPACE_K,
  SPARSE_SLOT_CAPACITY,
  SPEED_WELL_K,
  Z0,
  createLevel1cGrad,
  type Level1cAgentGrad,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cEvalCtx,
  type Level1cParams,
  type Level1cSpawnAgentSpec,
  type Level1cState,
} from "./level1c/constants.js";
import { Level1cRuntime } from "./level1c/integrators.js";
import {
  addAgentsToState,
  level1cAgentAccessors,
  paintWorldFieldOnState,
  triggerDidacticEventOnState,
} from "./level1c/sandboxTools.js";
import {
  applyAgentOverrides,
  applyCommCut,
  applyParamsInPlace,
  createLevel1cState,
  resetAllAgentOverrides,
} from "./level1c/stateFactory.js";
import { reinitTrustFromState } from "./level1c/topology.js";
import {
  effectiveSpaceRadius,
  level1cKalmanGain,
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

// ---------------------------------------------------------------------------
// Composable Zero-Graft-Debt Variational Free Energy (`CompositeFreeEnergy`)
// ---------------------------------------------------------------------------

/**
 * Construct the exact zero-`T3_GRAFT_DEBT` `CompositeFreeEnergy` for Spirit Realm Level 1c.
 * Each of the 11 terms declares only its forward Variational Free Energy equation over
 * `Var` / `VarVec2`; exact reverse-mode AD derives `grad()` automatically (< 1e-6 vs central FD
 * across all 10 coordinate groups `bx, by, sx, sy, x, y, vx, vy, g, W`).
 */
export function buildLevel1cEnergy(
  field: SpatialGridField,
): CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad> {
  const laplaceVarianceAux: ProvenanceTermDescriptor = {
    id: "laplace_posterior_variance",
    label: "Laplace-Curvature Empirical-Bayes Posterior Variance",
    equation:
      "sigma_i^2 -> clamp((sigma_min^2 + pi_w*(0.19 + 2.2*err_w) + 0.75*(Pi_bms/Z_0)*sum K*W*||b_i - s_j||^2 + err_patch) / P_bel,i)",
    provenance: "T0_PURE_AIF",
    dof: 3,
    exactGrad: false,
  };

  return composeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>({
    id: "spirit_realm_level1c_vfe",
    label: "Level 1c Zero-Graft-Debt Variational Free Energy",

    // T0_PURE_AIF: Core Variational Free Energy & Bayesian Inference
    inference: [
      autodiffTerm({
        id: "social_belief_bms",
        label: "Markov-Blanket BMS, Velocity Alignment & IG_2D Trust KL",
        constants: { z0: Z0 },
        equation:
          "(1/Z_0) * sum_{j!=i} [K_ij * (W_ij * (E_b + E_v - C_0) + (1 - W_ij) * E_out * psi) + KL(W_ij || pi_ij)]",
        formula: ({ tape, params, agent, peers }, c) => {
          const a = agent.raw;
          let total = tape.constant(0);
          for (const { peer, w, inRange, k, ellPrior } of peers()) {
            let term = tape.bernoulliKL(w, ellPrior);
            if (inRange) {
              const errB = agent.belief.quadErrorTo(peer.speech, a.piBms);
              const errV = agent.vel.quadErrorTo(peer.vel, params.velAlign);
              const eIn = errB.add(errV).sub(a.c0);
              const psi = errB.welsch();
              const pairE = w.mul(eIn).add(tape.sub(1, w).mul(a.eOut).mul(psi));
              term = term.add(k.mul(pairE));
            }
            total = total.add(term.mul(1 / c.z0));
          }
          return total;
        },
      }),

      autodiffTerm({
        id: "social_conformity",
        label: "Trusted-Peer Public Speech Conformity",
        equation: "(Pi_c / 2Z_0) * sum_{j!=i} K_ij * W_ij * ||s_i - s_j||^2",
        formula: ({ tape, params, agent, peers }) => {
          const a = agent.raw;
          if (params.commCut || a.piConformity <= 0) return tape.constant(0);
          let total = tape.constant(0);
          for (const { peer, w, inRange, k } of peers()) {
            if (!inRange) continue;
            total = total.add(
              k.mul(w).mul(agent.speech.quadErrorTo(peer.speech, a.piConformity)).mul(INV_Z0),
            );
          }
          return total;
        },
      }),

      autodiffTerm({
        id: "sensory_gate_kl",
        label: "Active Sensory Gate Bernoulli KL Prior",
        equation: "kappa_g * KL(g_i || g_0)",
        formula: ({ tape, params, agent }) => {
          const g0 = clamp(agent.raw.g0, 0.04, 0.96);
          return tape.bernoulliKL(agent.gate, Math.log(g0 / (1 - g0))).mul(params.kappaG);
        },
      }),

      autodiffTerm({
        id: "authenticity_cost",
        label: "Speech-Belief Authenticity Precision",
        equation: "0.5 * Pi_auth,i * ||s_i - b_i||^2",
        formula: ({ agent }) => agent.speech.quadErrorTo(agent.belief, agent.raw.piAuth),
      }),
    ],

    // T1_WORLD_PHYSICS: Physical World Coupling, Horizon Occlusion & Embodiment
    world: [
      autodiffTerm({
        id: "world_likelihood",
        label: "Gated 8-Ray Horizon Transmittance World Likelihood",
        constants: { betaOcc: BETA_OCC, occEpsD2: OCC_EPS_D2, occRays: OCC_RAYS },
        equation: "0.5 * Pi_w * e_geom(x_i) * g_i * sum_g w_A * K_w(x_i, g) * ||b_i - z_g||^2",
        formula: ({ params, agent, horizon, worldFieldError }, c) => {
          const gVal = agent.gate.clamp(1e-7, 1 - 1e-7);
          let energy = horizon(c).mul(gVal).mul(worldFieldError()).mul(0.5 * params.piWorld);

          if (params.patchActive) {
            const inv2Rp2 = 0.5 / (params.patchRadius * params.patchRadius);
            const kP = agent.pos.distSqTo({ x: params.patchX, y: params.patchY }).mul(-inv2Rp2).exp();
            energy = energy.add(
              agent.belief.quadErrorTo(
                { x: params.patchBx, y: params.patchBy },
                kP.mul(params.patchStrength),
              ),
            );
          }
          return energy;
        },
      }),

      autodiffTerm({
        id: "body_space_arena",
        label: "Solid-Body Exclusion, Personal Spacing & Arena Bounds",
        constants: {
          spaceK: SPACE_K,
          bodyK: BODY_K,
          arenaK: ARENA_K,
          beliefBoundK: BELIEF_BOUND_K,
          beliefBoundR: BELIEF_BOUND_R,
        },
        equation: "U_body(r_body) + U_space(r_space) + U_arena(R) + U_belief(R_b)",
        formula: ({ tape, params, agent, nearbyBodies }, c) => {
          const spaceR = effectiveSpaceRadius(params.bodyRadius);
          const queryR = Math.max(spaceR, params.bodyRadius);
          let energy = tape.constant(0);

          for (const { dist } of nearbyBodies(queryR)) {
            if (dist.value < spaceR) {
              energy = energy.add(tape.sub(spaceR, dist).sq().mul(0.5 * c.spaceK));
            }
            if (dist.value < params.bodyRadius) {
              energy = energy.add(tape.sub(params.bodyRadius, dist).sq().mul(0.5 * c.bodyK));
            }
          }

          const rArena = agent.pos.norm();
          if (rArena.value > params.arenaRadius) {
            energy = energy.add(rArena.sub(params.arenaRadius).sq().mul(0.5 * c.arenaK));
          }
          const bMag = agent.belief.norm();
          if (bMag.value > c.beliefBoundR) {
            energy = energy.add(bMag.sub(c.beliefBoundR).sq().mul(0.5 * c.beliefBoundK));
          }
          return energy;
        },
      }),
    ],

    // T2_REGIME_PRIOR: Agent Preferences, Kinetic Drive & Stance Priors
    priors: [
      autodiffTerm({
        id: "agency_empowerment",
        label: "Counterfactual Work & Kalman Empowerment Deficit",
        constants: { z0: Z0 },
        equation:
          "0.5 * kappa_E * [max(0, E_pref,i - A_aim,i * tanh(gamma_w * sum w_A * DeltaPhi_ig + w_soc * R_soc,i))]^2",
        formula: ({ tape, params, agent, horizon, worldWork, influencedPeers }, c) => {
          if (params.kappaE <= 0) return tape.constant(0);
          const a = agent.raw;
          const gVal = agent.gate.clamp(1e-7, 1 - 1e-7);
          const rWorld = worldWork(horizon().mul(gVal).mul(params.etaW * a.actionAim));

          let rSoc = tape.constant(0);
          for (const { peer, k, wji } of influencedPeers()) {
            const gain = level1cKalmanGain(peer.sigma2, a.sigma2, peer.sigmaSoc2);
            rSoc = rSoc.add(k.mul(((peer.piBms / c.z0) * wji * gain) / peer.totalBeliefPrec));
          }

          const emp = rWorld.mul(params.gammaW).add(rSoc.mul(params.wSoc)).tanh().mul(a.actionAim);
          const def = tape.max(0, tape.sub(a.ePref, emp));
          return def.sq().mul(0.5 * params.kappaE);
        },
      }),

      autodiffTerm({
        id: "kinetic_self_propulsion",
        label: "Zero-Constant Epistemic & Authorship Kinetic Speed",
        constants: { speedWellK: SPEED_WELL_K },
        equation: "0.25 * k_v * (||v_i||^2 - (v_max * A_aim,i * J_auth,i)^2)^2",
        formula: ({ agent }, c) => {
          const vp = agent.raw.vPref;
          return agent.vel.normSq().sub(vp * vp).sq().mul(0.25 * c.speedWellK);
        },
      }),

      autodiffTerm({
        id: "identity_anchor",
        label: "Slow Personal Identity Anchor Prior",
        equation: "0.5 * Pi_self,i * ||b_i - b0_i||^2",
        formula: ({ agent }) => agent.belief.quadErrorTo(agent.raw.anchor, agent.raw.piSelf),
      }),

      autodiffTerm({
        id: "conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        constants: { r0: RING_R0 },
        equation: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        formula: ({ tape, params, agent }, c) =>
          params.kRing <= 0
            ? tape.constant(0)
            : agent.belief.normSq().sub(c.r0 * c.r0).sq().mul(0.25 * params.kRing),
      }),

      autodiffTerm({
        id: "binary_worldview",
        label: "Optional Binary Either-Or Worldview Prior",
        constants: { k: BIN_K, m: BIN_M },
        equation: "g_bin * (0.5 * b_x^2 - (m/k) * logCosh(k * b_x) + 0.75 * b_y^2)",
        formula: ({ tape, params, agent }, c) => {
          if (params.gBinary <= 0) return tape.constant(0);
          const b = agent.belief;
          return b.x
            .sq()
            .mul(0.5)
            .sub(b.x.mul(c.k).logCosh().mul(c.m / c.k))
            .add(b.y.sq().mul(0.75))
            .mul(params.gBinary);
        },
      }),
    ],

    aux: [field.describeProvenance(), laplaceVarianceAux],
  });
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
    const { state, rng } = createLevel1cState(overrides, seed);
    this.state = state;
    this.rng = rng;

    const baseEnergy = buildLevel1cEnergy(state.field);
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
    applyCommCut(this.state, this.runtime, cut);
  }

  public setTermEnabled(termId: string, enabled: boolean): void {
    if (enabled) this.energy.enable(termId);
    else this.energy.disable(termId);
  }

  public setParamsInPlace(patch: Partial<Level1cParams>): void {
    applyParamsInPlace(this.state, this.runtime, patch);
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
    applyAgentOverrides(this.state, this.runtime, ids, patch);
  }

  public resetAllOverrides(): void {
    resetAllAgentOverrides(this.state, this.runtime);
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
