/**
 * Spirit Realm Level 1c — Zero-Graft-Debt Mutable World Field & Exact Empowerment
 * built cleanly as a Layer-2 model spec on top of `packages/aif-ts/`.
 *
 * Strictly zero imports from `../engine/*`.
 * Every variational force is composed inside a `CompositeFreeEnergy` from 12 explicit
 * `EnergyTerm`s with ZERO `T3_GRAFT_DEBT` (`graftDebtScore === 0`):
 *
 *   - `T0_PURE_AIF`:       `social_belief_bms`, `social_conformity`, `sensory_gate_kl`, `authenticity_cost`
 *   - `T1_WORLD_PHYSICS`:  `world_likelihood`, `body_space_arena` (+ linear `SpatialGridField`)
 *   - `T2_REGIME_PRIOR`:   `agency_empowerment`, `needs_foraging`, `kinetic_self_propulsion`,
 *                          `identity_anchor`, `conviction_ring`, `binary_worldview`
 *
 * Each term's formula is a pure mathematical expression string compiled once into an
 * `Expr` AST via `exprTerm(...)` — the single source of truth for `eval()`, exact `grad()`
 * via `Tape.backward()`, audited `dof` from declared `constants`, and auto-generated
 * MathML/LaTeX/Unicode equations. Low-level topology, runtime integrators, and state factory
 * helpers live inside `./level1c/`.
 */

import {
  CompositeFreeEnergy,
  assertAllTermsHandled,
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
import { exprTerm } from "./level1c/adEnv.js";
import {
  NEEDS_DEAD_VITALITY_EPS,
  NEEDS_PERCH_BRAKE_FRAC,
  NEEDS_SEEK_PRIOR,
} from "./level1cNeeds.js";
import {
  ARENA_K,
  BELIEF_BOUND_K,
  BELIEF_BOUND_R,
  BETA_OCC,
  BODY_K,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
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
  computeArenaBounds,
  createLevel1cGrad,
  hasCustomLevel1cOverrides,
  zeroLevel1cGrad,
  type ArenaBounds,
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
 * All 12 composable Level 1c VFE terms defined once as pure mathematical `Expr` specs.
 * Both CPU hot loops (`integrators.ts`, `worldField.ts`) and WebGPU compute shaders
 * (`exactDenseShaders.ts`, `level1cShaders.ts`) derive JS & WGSL kernels directly from these ASTs.
 */
export const LEVEL1C_TERMS = {
  social_belief_bms: exprTerm({
    id: "social_belief_bms",
    label: "Markov-Blanket BMS, Velocity Alignment & IG_2D Trust KL",
    scope: "peer",
    constants: { Z_0: Z0 },
    formula: `
      (1 / Z_0) * sum(j in peers,
        let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
        let E_v = 0.5 * vel_align * ||v_i - v_j||^2;
        kl(W_ij, ell_ij) + K_ij * (W_ij * (E_b + E_v - c_0) + (1 - W_ij) * E_out * welsch(E_b))
      )
    `,
  }),
  social_conformity: exprTerm({
    id: "social_conformity",
    label: "Trusted-Peer Public Speech Conformity",
    scope: "peer",
    zeroGuard: "pi_c",
    formula: `(pi_c / (2 * Z_0)) * sum(j in peers, K_ij * W_ij * ||s_i - s_j||^2)`,
  }),
  sensory_gate_kl: exprTerm({
    id: "sensory_gate_kl",
    label: "Active Sensory Gate Bernoulli KL Prior",
    scope: "local",
    formula: `kappa_g * kl(g_i, ell_g0)`,
  }),
  authenticity_cost: exprTerm({
    id: "authenticity_cost",
    label: "Speech-Belief Authenticity Precision",
    scope: "local",
    formula: `0.5 * pi_auth * ||s_i - b_i||^2`,
  }),
  world_likelihood: exprTerm({
    id: "world_likelihood",
    label: "Gated 8-Ray Horizon Transmittance World Likelihood",
    scope: "field",
    constants: { beta_occ: BETA_OCC, eps_occ: OCC_EPS_D2, N_rays: OCC_RAYS },
    formula: `
      let g_c = clamp(g_i, 1e-7, 1 - 1e-7);
      let e_geom = (1 / N_rays) * sum(m in rays,
        exp(-beta_occ * sum(j in occPeers,
          let d_ij = x_i - x_j;
          K_occ * [-(u_m.x * d_ij.x + u_m.y * d_ij.y) / sqrt(||d_ij||^2 + eps_occ)]_+^4
        ))
      );
      let E_w = w_A_field * sum(g in cells, exp(-||x_i - x_g||^2 / (2 * r_wf^2)) * ||b_i - z_g||^2);
      let E_patch = 0.5 * pi_patch * exp(-||x_i - x_p||^2 / (2 * r_p^2)) * ||b_i - b_p||^2;
      0.5 * pi_w * e_geom * g_c * E_w + E_patch
    `,
  }),
  body_space_arena: exprTerm({
    id: "body_space_arena",
    label: "Solid-Body Exclusion, Personal Spacing & Arena Bounds",
    scope: "body",
    constants: {
      k_space: SPACE_K,
      k_body: BODY_K,
      k_arena: ARENA_K,
      k_belief: BELIEF_BOUND_K,
      R_b: BELIEF_BOUND_R,
    },
    formula: `
      sum(j in nearbyBodies,
        0.5 * k_space * [r_space - ||x_i - x_j||]_+^2
        + 0.5 * k_body * [r_body - ||x_i - x_j||]_+^2
      )
      + 0.5 * k_arena * (circ_arena * [||x_i|| - R_arena]_+^2 + rect_arena * ([x_i.x - R_ax]_+^2 + [-x_i.x - R_ax]_+^2 + [x_i.y - R_ay]_+^2 + [-x_i.y - R_ay]_+^2))
      + 0.5 * k_belief * [||b_i|| - R_b]_+^2
    `,
  }),
  agency_empowerment: exprTerm({
    id: "agency_empowerment",
    label: "Counterfactual Work & Kalman Empowerment Deficit",
    scope: "field",
    constants: { Z_0: Z0 },
    formula: `
      let g_c = clamp(g_i, 1e-7, 1 - 1e-7);
      let base_c = eta_w * e_geom * g_c * A_aim;
      let R_w = w_A * sum(g in workCells,
        let c_ig = base_c * exp(-||x_i - x_g||^2 / (2 * r_w^2));
        let c_g = c_other + c_ig;
        let den_all = lam_g + c_g;
        c_ig * (lam_g^2 / (den_other * den_all)) * (c_g / den_all + alpha_other)
      );
      let R_soc = sum(j in influencedPeers, K_ij * (pi_j / Z_0) * w_ji * gain_ji / P_bel_j);
      0.5 * kappa_E * [E_pref - A_aim * tanh(gamma_w * R_w + w_soc * R_soc)]_+^2
    `,
  }),
  needs_foraging: exprTerm({
    id: "needs_foraging",
    label: "Interoceptive Homeostatic EFE & Solms SEEKING",
    scope: "sites",
    constants: {
      beta_perch: NEEDS_PERCH_BRAKE_FRAC,
      U_seek: NEEDS_SEEK_PRIOR,
    },
    formula: `
      -lambda_bio * g_i * (
        U_seek
        + sum(s in sites,
          ((1 / c_dist) * (R_s + E_s) + beta_perch * R_s * exp(-0.5 * c_v * c_v * ||v_i||^2))
          * exp(-0.5 * c_dist * c_dist * ||x_i - x_s||^2)
        )
      )
    `,
  }),
  kinetic_self_propulsion: exprTerm({
    id: "kinetic_self_propulsion",
    label: "Zero-Constant Epistemic & Authorship Kinetic Speed",
    scope: "local",
    constants: { k_v: SPEED_WELL_K },
    formula: `0.25 * k_v * (||v_i||^2 - v_pref^2)^2`,
  }),
  identity_anchor: exprTerm({
    id: "identity_anchor",
    label: "Slow Personal Identity Anchor Prior",
    scope: "local",
    formula: `0.5 * pi_self * ||b_i - b0_i||^2`,
  }),
  conviction_ring: exprTerm({
    id: "conviction_ring",
    label: "Isotropic 2D Stance-Conviction Ring Prior",
    scope: "local",
    zeroGuard: "k_ring",
    constants: { r_0: RING_R0 },
    formula: `0.25 * k_ring * (||b_i||^2 - r_0^2)^2`,
  }),
  binary_worldview: exprTerm({
    id: "binary_worldview",
    label: "Us-vs-Everyone-Else Binary Trust & Out-Group Rejection Prior",
    scope: "peer",
    zeroGuard: "g_bin",
    constants: { alpha_bin: 2.4, beta_out: 0.75 },
    formula: `
      (g_bin / Z_0) * sum(j in peers,
        let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
        K_ij * (alpha_bin * W_ij * (1 - W_ij) + beta_out * (1 - W_ij) * welsch(E_b))
      )
    `,
  }),
} as const;

/**
 * Construct the exact zero-`T3_GRAFT_DEBT` `CompositeFreeEnergy` for Spirit Realm Level 1c.
 * Each of the 12 terms is compiled once from its pure mathematical formula string (`exprTerm`),
 * deriving exact reverse-mode AD gradients (< 1e-6 vs central FD across all 10 coordinate
 * groups `bx, by, sx, sy, x, y, vx, vy, g, W`), audited `dof`, and MathML/LaTeX/Unicode equations.
 */
export function buildLevel1cEnergy(
  field: SpatialGridField,
): CompositeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad> {
  const laplaceVarianceAux: ProvenanceTermDescriptor = {
    id: "laplace_posterior_variance",
    label: "Laplace-Curvature Empirical-Bayes Posterior Variance",
    equation:
      "sigma_i^2 -> clamp((sigma_min^2 + pi_w*(0.19 + 2.2*err_w) + 0.75*(Pi_bms/Z_0)*sum K*W*||b_i - s_j||^2 + err_patch + err_int) / (P_bel,i + P_harv))",
    provenance: "T0_PURE_AIF",
    dof: 3,
    exactGrad: false,
  };

  const energy = composeFreeEnergy<Level1cState, Level1cEvalCtx, Level1cAgentGrad>({
    id: "spirit_realm_level1c_vfe",
    label: "Level 1c Zero-Graft-Debt Variational Free Energy",

    // T0_PURE_AIF: Core Variational Free Energy & Bayesian Inference
    inference: [
      LEVEL1C_TERMS.social_belief_bms,
      LEVEL1C_TERMS.social_conformity,
      LEVEL1C_TERMS.sensory_gate_kl,
      LEVEL1C_TERMS.authenticity_cost,
    ],

    // T1_WORLD_PHYSICS: Physical World Coupling, Horizon Occlusion & Embodiment
    world: [
      LEVEL1C_TERMS.world_likelihood,
      LEVEL1C_TERMS.body_space_arena,
    ],

    // T2_REGIME_PRIOR: Agent Preferences, Kinetic Drive & Stance Priors
    priors: [
      LEVEL1C_TERMS.agency_empowerment,
      LEVEL1C_TERMS.needs_foraging,
      LEVEL1C_TERMS.kinetic_self_propulsion,
      LEVEL1C_TERMS.identity_anchor,
      LEVEL1C_TERMS.conviction_ring,
      LEVEL1C_TERMS.binary_worldview,
    ],

    aux: [field.describeProvenance(), laplaceVarianceAux],
  });

  assertAllTermsHandled(
    Object.keys(LEVEL1C_TERMS),
    energy.termIds(),
    "level1cModel.ts :: buildLevel1cEnergy()",
    "Add every entry in LEVEL1C_TERMS to inference, world, or priors in buildLevel1cEnergy().",
  );
  return energy;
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
    if (patch.vitality !== undefined && patch.alive === undefined && patch.vitality > NEEDS_DEAD_VITALITY_EPS) {
      a.alive = true;
    }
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
