/**
 * Formula Ledger & Causal-Reduction Ratchet for the Spirit Realm Active Inference Lineage.
 *
 * Provides a ruthless, source-verified accounting of every mathematical term across milestones:
 *   - T0_PURE_VFE      : Textbook Variational Free Energy / Bayesian inference / exact natural-gradient terms
 *   - T1_WORLD_PHYSICS : External world physics, geometry, sensor occlusion, and boundary constraints
 *   - T2_EXPLICIT_PRIOR: Explicit parameterized generative-model priors (clean, isolated, falsifiable)
 *   - T3_GRAFT_DEBT    : Ad-hoc heuristics, magic multipliers, non-variational rules, or grafted ALife dials
 *
 * Every term lists its exact source reference (`codeRef`), honest count of free dimensionless
 * constants (`dof`), whether it is analytically differentiated in `∇F_i` and verified `< 1e-6`
 * against central finite differences (`exactGrad`), and the verified phenomena it causally supports.
 */

export type ProvenanceTier =
  | "T0_PURE_VFE"
  | "T1_WORLD_PHYSICS"
  | "T2_EXPLICIT_PRIOR"
  | "T3_GRAFT_DEBT";

export type StrokePhase = "EXPAND" | "REDUCE" | "BASELINE";

export type PhenomenonId =
  | "living_flock"
  | "plurality_2d"
  | "binary_tribes"
  | "hierarchy_insulation"
  | "mask_snap_excomm"
  | "vitality_breakout"
  | "ship_of_theseus"
  | "phenotype_divergence"
  | "solo_craft"
  | "team_amplification"
  | "adaptive_tracking"
  | "evangelical_outreach"
  | "defensive_shunning"
  | "purity_vs_actualization"
  | "territorial_competition"
  | "hollowing_burnout";

export const ALL_PROVENANCE_TIERS: readonly ProvenanceTier[] = [
  "T0_PURE_VFE",
  "T1_WORLD_PHYSICS",
  "T2_EXPLICIT_PRIOR",
  "T3_GRAFT_DEBT",
] as const;

export const ALL_PHENOMENON_IDS: readonly PhenomenonId[] = [
  "living_flock",
  "plurality_2d",
  "binary_tribes",
  "hierarchy_insulation",
  "mask_snap_excomm",
  "vitality_breakout",
  "ship_of_theseus",
  "phenotype_divergence",
  "solo_craft",
  "team_amplification",
  "adaptive_tracking",
  "evangelical_outreach",
  "defensive_shunning",
  "purity_vs_actualization",
  "territorial_competition",
  "hollowing_burnout",
] as const;

export interface FormulaTerm {
  id: string;
  label: string;
  /** Plain unicode/ascii math label suitable for SVG/tables, e.g. `KL(W || IG_2D)` */
  symbol: string;
  tier: ProvenanceTier;
  /** Honest count of free dimensionless tuning constants / magic numbers in this term */
  dof: number;
  /** Whether analytically differentiated in `∇F_i` and verified `< 1e-6` against central finite differences */
  exactGrad: boolean;
  /** Source file + symbol/line summary */
  codeRef: string;
  notes: string;
  /** Verified phenomena causally supported by this term */
  phenomena: PhenomenonId[];
}

export interface MilestoneEntry {
  id: string;
  label: string;
  engineFile: string;
  phase: StrokePhase;
  /** Maximum |grad_analytic - grad_FD| across all coordinates, or null if no single-scalar exact gradient */
  maxGradErr: number | null;
  verifiedPhenomena: PhenomenonId[];
  terms: FormulaTerm[];
}

export interface MilestoneScore {
  counts: Record<ProvenanceTier, number>;
  dofByTier: Record<ProvenanceTier, number>;
  totalDof: number;
  /** Weighted graft debt: `T3 count * 3 + T3 dof * 0.5` */
  graftDebtScore: number;
  /** `0*T0 + 0.5*T1 + 1.0*T2 + 3.0*T3 + 0.25*(T2 dof + T3 dof)` */
  effectiveComplexity: number;
  /** `(T0 + T1) / totalTerms` */
  vfePurityRatio: number;
  /** Fraction of agent terms (`tier !== "T1_WORLD_PHYSICS"`) with `exactGrad === true` */
  exactGradShare: number;
  phenomenaCount: number;
}

export interface RatchetCheckResult {
  ok: boolean;
  violations: string[];
}

export function scoreMilestone(m: MilestoneEntry): MilestoneScore {
  const counts: Record<ProvenanceTier, number> = {
    T0_PURE_VFE: 0,
    T1_WORLD_PHYSICS: 0,
    T2_EXPLICIT_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };
  const dofByTier: Record<ProvenanceTier, number> = {
    T0_PURE_VFE: 0,
    T1_WORLD_PHYSICS: 0,
    T2_EXPLICIT_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };

  let agentTerms = 0;
  let exactGradAgentTerms = 0;

  for (const term of m.terms) {
    counts[term.tier] += 1;
    dofByTier[term.tier] += term.dof;
    if (term.tier !== "T1_WORLD_PHYSICS") {
      agentTerms += 1;
      if (term.exactGrad) exactGradAgentTerms += 1;
    }
  }

  const totalTerms = m.terms.length;
  const totalDof =
    dofByTier.T0_PURE_VFE +
    dofByTier.T1_WORLD_PHYSICS +
    dofByTier.T2_EXPLICIT_PRIOR +
    dofByTier.T3_GRAFT_DEBT;

  const nonCoreDof = dofByTier.T2_EXPLICIT_PRIOR + dofByTier.T3_GRAFT_DEBT;
  const graftDebtScore = counts.T3_GRAFT_DEBT * 3 + dofByTier.T3_GRAFT_DEBT * 0.5;
  const effectiveComplexity =
    0 * counts.T0_PURE_VFE +
    0.5 * counts.T1_WORLD_PHYSICS +
    1.0 * counts.T2_EXPLICIT_PRIOR +
    3.0 * counts.T3_GRAFT_DEBT +
    0.25 * nonCoreDof;

  const vfePurityRatio =
    totalTerms > 0 ? (counts.T0_PURE_VFE + counts.T1_WORLD_PHYSICS) / totalTerms : 0;
  const exactGradShare = agentTerms > 0 ? exactGradAgentTerms / agentTerms : 0;
  const phenomenaCount = new Set(m.verifiedPhenomena).size;

  return {
    counts,
    dofByTier,
    totalDof,
    graftDebtScore,
    effectiveComplexity,
    vfePurityRatio,
    exactGradShare,
    phenomenaCount,
  };
}

/**
 * Enforces the Two-Stroke Causal-Reduction Ratchet between consecutive milestones:
 *
 * 1. If `next.phase === "REDUCE"`:
 *    - `graftDebtScore` must strictly decrease (or remain `0` while `effectiveComplexity` decreases).
 *    - `phenomenaCount` must not drop (`>= prev.phenomenaCount`) and no previously verified phenomenon may regress.
 *    - `next.maxGradErr` must be finite and `< 1e-6` (exact single-scalar analytical gradient contract).
 * 2. If `prev.phase === "EXPAND"` and `next.phase === "EXPAND"`:
 *    - Forbidden to chain consecutive `EXPAND` strokes while carrying or adding `T3_GRAFT_DEBT`
 *      (`prev.graftDebtScore > 0 || next.graftDebtScore > 0`); a mandatory `REDUCE` stroke must intervene.
 * 3. If `next.phase === "EXPAND"`:
 *    - Cannot increase `graftDebtScore` without adding at least one verified phenomenon.
 */
export function checkStrokeRatchet(
  prev: MilestoneEntry,
  next: MilestoneEntry,
): RatchetCheckResult {
  const prevScore = scoreMilestone(prev);
  const nextScore = scoreMilestone(next);
  const violations: string[] = [];

  if (next.phase === "REDUCE") {
    const reducedDebt = nextScore.graftDebtScore < prevScore.graftDebtScore;
    const reducedZeroDebtComplexity =
      prevScore.graftDebtScore === 0 &&
      nextScore.graftDebtScore === 0 &&
      nextScore.effectiveComplexity < prevScore.effectiveComplexity;

    if (!reducedDebt && !reducedZeroDebtComplexity) {
      violations.push(
        `REDUCE stroke "${next.id}" failed to reduce graftDebtScore (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) or zero-debt effectiveComplexity (${prevScore.effectiveComplexity.toFixed(2)} -> ${nextScore.effectiveComplexity.toFixed(2)}).`,
      );
    }

    if (nextScore.phenomenaCount < prevScore.phenomenaCount) {
      violations.push(
        `REDUCE stroke "${next.id}" dropped verified phenomena count (${prevScore.phenomenaCount} -> ${nextScore.phenomenaCount}).`,
      );
    }

    const nextPhenSet = new Set(next.verifiedPhenomena);
    const dropped = prev.verifiedPhenomena.filter((p) => !nextPhenSet.has(p));
    if (dropped.length > 0) {
      violations.push(
        `REDUCE stroke "${next.id}" regressed previously verified phenomena: [${dropped.join(", ")}].`,
      );
    }

    if (
      next.maxGradErr === null ||
      !Number.isFinite(next.maxGradErr) ||
      next.maxGradErr >= 1e-6
    ) {
      violations.push(
        `REDUCE stroke "${next.id}" violates exact-gradient contract (maxGradErr = ${String(next.maxGradErr)}, required < 1e-6).`,
      );
    }
  }

  if (prev.phase === "EXPAND" && next.phase === "EXPAND") {
    if (prevScore.graftDebtScore > 0 || nextScore.graftDebtScore > 0) {
      violations.push(
        `Consecutive EXPAND strokes ("${prev.id}" -> "${next.id}") carry unresolved T3_GRAFT_DEBT (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) without an intervening REDUCE stroke.`,
      );
    }
  }

  if (
    next.phase === "EXPAND" &&
    nextScore.graftDebtScore > prevScore.graftDebtScore &&
    nextScore.phenomenaCount <= prevScore.phenomenaCount
  ) {
    violations.push(
      `EXPAND stroke "${next.id}" increased graftDebtScore (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) without expanding verified phenomena (${prevScore.phenomenaCount} -> ${nextScore.phenomenaCount}).`,
    );
  }

  return { ok: violations.length === 0, violations };
}

export const HISTORICAL_MILESTONES: MilestoneEntry[] = [
  // =========================================================================
  // 1. Level 1a — UnifiedFieldEngine (Teaching Sandbox Baseline)
  // =========================================================================
  {
    id: "level_1a",
    label: "Level 1a — Unified Field Sandbox",
    engineFile: "spirit-realm/src/engine/fieldEngine.ts",
    phase: "BASELINE",
    maxGradErr: null,
    verifiedPhenomena: [
      "living_flock",
      "plurality_2d",
      "binary_tribes",
      "hierarchy_insulation",
      "mask_snap_excomm",
    ],
    terms: [
      {
        id: "l1a_world_perception",
        label: "Empirical World & Counter-Reality Perception",
        symbol: "0.5 * Pi_w(e) * ||b_i - y||^2",
        tier: "T0_PURE_VFE",
        dof: 5,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2230-2233, 2512-2525 (piAmbient, piBeacon, fWorldX/Y)",
        notes:
          "Gaussian world prediction error plus localized Counter-Reality beacon; summed inline with non-variational predator/apostate/citizen belief forces and +0.03*b damping.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "l1a_social_belief_pull",
        label: "Normalized Social Belief Consensus Pull",
        symbol: "(Pi_soc / (sum W + c)) * sum_j W_ij * (b_i - s_j)",
        tier: "T0_PURE_VFE",
        dof: 2,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2159, 2462-2503 (piSocTotal=2.4, socNorm, socPullBx/By)",
        notes:
          "Row-normalized social prediction error over local k=8 neighborhood; denominator (wRowSum + 0.9) breaks exact single-scalar potentiality over W_ij.",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes", "hierarchy_insulation"],
      },
      {
        id: "l1a_speech_conformity_auth",
        label: "Active Public Speech & Masking Cost",
        symbol: "0.5 * Pi_auth * ||s_i - b_i||^2 + 0.5 * Pi_c * sum_j w_c * ||s_i - s_j||^2",
        tier: "T0_PURE_VFE",
        dof: 6,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2160-2161, 2469, 2478, 2500-2502, 2588-2593 (piAuth, confNorm)",
        notes:
          "Creates spontaneous PIMO masking when reality opposes trusted peers, with heuristic 0.25*W_ij*W_ji + 0.75*W_ij^2 blend and max(sel, cert) gain scaling.",
        phenomena: ["mask_snap_excomm", "hierarchy_insulation"],
      },
      {
        id: "l1a_bms_trust_gating",
        label: "Local Pairwise Bayesian Model Selection",
        symbol: "W_ij = sig(C_prior - 0.5 * Pi_bms * ||b_i - s_j||^2 + alpha * ln(sig_i^2/sig_j^2))",
        tier: "T0_PURE_VFE",
        dof: 5,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2695-2731 (piBmsGlobal, cPriorGlobal, targetEll)",
        notes:
          "Scores neighbor public speech s_j against private model b_i with quartic Pi_bms = 0.45 + 48*sel^4 and linear cPrior = 1.28 - 0.96*sel.",
        phenomena: ["plurality_2d", "binary_tribes", "hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "l1a_influence_recoil",
        label: "External Influence & Counter-Reality Spatial Recoil",
        symbol: "-grad_x [0.5 * Pi_inf(d) * ||b_i - b_inf||^2]",
        tier: "T0_PURE_VFE",
        dof: 5,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2277-2347, 2403-2423 (infAvoidX/Y, bxPush/byPush)",
        notes:
          "Analytical form of -grad_x F_inf, but scaled by heuristic blanketDefense/actionChannel multipliers and thresholded at bMisSq > 0.35.",
        phenomena: ["mask_snap_excomm"],
      },
      {
        id: "l1a_knn_topology_walls",
        label: "k=8 Hybrid (x, s) Neighborhood & Box Walls",
        symbol: "k=8 kNN(x, s) + r_min exclusion + box walls",
        tier: "T1_WORLD_PHYSICS",
        dof: 6,
        exactGrad: false,
        codeRef: "fieldEngine.ts:26, 1466-1492, 2835-2840, 2949-2953 (LOCAL_K, rebuildLocalMask)",
        notes:
          "Discrete topological neighbor list mixing spatial and speech distance (dbWeight = 0.14 + 0.72*sel^2), plus hard-core bump and rectangular boundary springs.",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes", "hierarchy_insulation"],
      },
      {
        id: "l1a_geo_boundary_exposure",
        label: "Geometric Boundary Exposure",
        symbol: "e_geo = 0.62 * ||mean u_ij|| + 0.55 * clamp(r / 0.38)",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2182-2209 (boundaryVec, radialDist, geoExposure)",
        notes:
          "Hamilton boundary-vector plus normalized distance from group centroid estimates physical outer-rim exposure.",
        phenomena: ["hierarchy_insulation"],
      },
      {
        id: "l1a_binary_prior",
        label: "Explicit Binary Either-Or Worldview Prior",
        symbol: "U_bin(b) = g_bin * (0.5*b_x^2 - (m/k)*logCosh(k*b_x) + 0.725*b_y^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 4,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2533-2538 (gBin = 2.4*binAmt, 0.88, 4.2, 1.45)",
        notes:
          "Double-well bimodal prior collapsing 360° 2D belief space onto the +/- e_1 binary polarization axis.",
        phenomena: ["binary_tribes"],
      },
      {
        id: "l1a_certainty_deferral_alpha",
        label: "Ad-Hoc Certainty Deference Multiplier",
        symbol: "+ 2.10 * cert * ln(sig_i^2 / sig_j^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2708, 2726-2727 (asymScale = 2.10 * nodeCert)",
        notes:
          "Explicit log-precision deference bias in trust logits with arbitrary dimensionless scaling constant 2.10.",
        phenomena: ["hierarchy_insulation"],
      },
      {
        id: "l1a_conflated_self_prior_and_shell",
        label: "Conflated Identity Prior & Regime-Tuned Shell Crystallizer",
        symbol: "Pi_self(sel^2, cert) + shellGain(cert, sel^3, bin)",
        tier: "T3_GRAFT_DEBT",
        dof: 8,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2162, 2505-2511, 2540-2555 (basePiSelf, coreCryst, pluralCryst)",
        notes:
          "Conflates personal identity stability with bmsSelectivity^2 (attenuated up to 72% under deference) and injects regime-specific radial crystallization.",
        phenomena: ["plurality_2d", "hierarchy_insulation"],
      },
      {
        id: "l1a_authority_shelter_bonus",
        label: "Hand-Coded Authority Shelter Bonus & Endorsement Lock",
        symbol: "e_bub -= 0.52 * max(0, auth - 1/N); endorse += 4.9 * cert * inTrust",
        tier: "T3_GRAFT_DEBT",
        dof: 7,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2210-2221, 2612-2624 (bubbleExposure, endorsement, varEq)",
        notes:
          "Explicitly subtracts 0.52*authority from exposure and multiplies endorsement by 4.9*inTrust to manufacture strong Apex insulation.",
        phenomena: ["hierarchy_insulation"],
      },
      {
        id: "l1a_explicit_shunning_if",
        label: "Hard-Coded Spatial Shunning Threshold",
        symbol: "if (sel > 0.55 && bond < 0.18 && d < 0.72) sep -= 0.36*sel*(0.72-d)",
        tier: "T3_GRAFT_DEBT",
        dof: 5,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2813-2823 (explicit shunning push in kinematics loop)",
        notes:
          "Behavioral if-branch imposing pairwise spatial expulsion instead of deriving attraction/repulsion from -grad_x F_i.",
        phenomena: ["plurality_2d", "binary_tribes", "mask_snap_excomm"],
      },
      {
        id: "l1a_hier_freeze_and_mentor_orbit",
        label: "Global hierFreeze, Mentor Orbit Spring & Decoupled Boids",
        symbol: "hierFreeze + rOrbit=0.215 + localFreeze damping + boids",
        tier: "T3_GRAFT_DEBT",
        dof: 12,
        exactGrad: false,
        codeRef: "fieldEngine.ts:2764-2781, 2825-2876, 2933-2947 (hierFreeze, rOrbit, reunitePull)",
        notes:
          "Global hierarchy-asymmetry metric directly freezes velocity (hierFreeze), enforces a fixed 0.215 mentor orbit shell, and drives separate boids alignment.",
        phenomena: ["living_flock", "hierarchy_insulation"],
      },
      {
        id: "l1a_predator_apostate_citizen_overlays",
        label: "Predator, Apostate & WorldCitizen Behavioral Overlays",
        symbol: "Predator strikes + Apostate swoop + WorldCitizen triggers + strain jitter",
        tier: "T3_GRAFT_DEBT",
        dof: 16,
        exactGrad: false,
        codeRef: "fieldEngine.ts:1712-2075, 2428-2453, 2890-2931, 2999-3045",
        notes:
          "Narrative overlays outside exchangeable agent inference: dedicated Predator hunter/conversion script, separate WorldCitizen class with convert/enraged Schmitt triggers, apostateDrive swoops, and scripted motor jitter.",
        phenomena: ["mask_snap_excomm"],
      },
      {
        id: "l1a_efe_rollout_overlay",
        label: "Heuristic Multi-Step G(pi) Policy Overlay",
        symbol: "G(pi) = Risk(pi) - InfoGain(pi) (5 arcs + 4 weighted social policies)",
        tier: "T3_GRAFT_DEBT",
        dof: 10,
        exactGrad: false,
        codeRef: "efePlanner.ts:56-218 (planSpatialAndSocialEFE, curiosityGain, strategicMaskBoost)",
        notes:
          "Optional lookahead planner with hand-weighted policy costs and clamped modulation multipliers rather than rollouts of the unified F_i model.",
        phenomena: ["living_flock", "mask_snap_excomm"],
      },
    ],
  },

  // =========================================================================
  // 2. Step A — MinimalSoupEngine (Pass 5 Exact Single-Functional Ablation)
  // =========================================================================
  {
    id: "step_a",
    label: "Step A — Minimal Single-Functional Soup (Pass 5)",
    engineFile: "spirit-realm/src/engine/minimalSoup.ts",
    phase: "REDUCE",
    maxGradErr: 2.817e-9,
    verifiedPhenomena: [
      "plurality_2d",
      "binary_tribes",
      "hierarchy_insulation",
      "mask_snap_excomm",
    ],
    terms: [
      {
        id: "sa_world_likelihood",
        label: "Empirical World & Localized Patch Likelihood",
        symbol: "0.5 * Pi_w * e_i * ||b_i - y_amb(t)||^2 + 0.5 * Pi_p(x_i) * ||b_i - y_p||^2",
        tier: "T0_PURE_VFE",
        dof: 2,
        exactGrad: true,
        codeRef: "minimalSoup.ts:199-204, 435-446, 518-540 (ambientWorldSignal, computeFreeEnergy)",
        notes:
          "Exact Gaussian observation likelihood with pure geometric exposure e_i; rotating ambient signal has 2 constants (amp=0.58, omega=0.14).",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_identity_prior",
        label: "Slow Personal Identity Anchor Prior",
        symbol: "0.5 * Pi_self * ||b_i - b0_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "minimalSoup.ts:449, 519-520, 665-666 (piSelf, priorLearnRate)",
        notes:
          "Clean independent quadratic identity prior with slow exponential consolidation db0/dt = eta_0*(b - b0).",
        phenomena: ["plurality_2d", "binary_tribes", "mask_snap_excomm"],
      },
      {
        id: "sa_authenticity_cost",
        label: "Speech-Belief Authenticity Precision",
        symbol: "0.5 * Pi_auth * ||s_i - b_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "minimalSoup.ts:468, 519-522 (piAuth)",
        notes:
          "Exact quadratic authenticity penalty coupling private belief b_i and public speech s_i.",
        phenomena: ["mask_snap_excomm"],
      },
      {
        id: "sa_social_bms_welsch",
        label: "Intensive Gaussian-Mixture BMS + Welsch Out-Group Clash",
        symbol: "(1/Z_0) * sum_j K(d_ij) * [W_ij * E_in + (1 - W_ij) * E_out * (1 - exp(-errB))]",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "minimalSoup.ts:163, 471-487, 558-597 (Z0=6, eIn, psi, redescending bWeight)",
        notes:
          "Unifies perception, conformity masking, trust gating, cohesion, AND automatic sign-flipping spatial shunning/excommunication as exact partial derivatives of one scalar F_i.",
        phenomena: ["plurality_2d", "binary_tribes", "hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_laplace_variance",
        label: "Intensive Laplace Posterior Variance Relaxation",
        symbol: "sigma_i^2 -> clamp(vol(e_i^2, err) / prec(effPeers, effEndorse))",
        tier: "T0_PURE_VFE",
        dof: 8,
        exactGrad: false,
        codeRef: "minimalSoup.ts:160-161, 746-766 (volatility, precision, targetSig2)",
        notes:
          "Pure geometric exposure-squared volatility divided by local confirming-peer precision (zero authority hack), held quasistatic during ∇F_i evaluation; still carries 8 empirical calibration ratios.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_horizon_occlusion",
        label: "Pure 2D 8-Sector Horizon Occlusion",
        symbol: "e_i = (1/8) * sum_{s=0..7} (1 - min(1, cover_s))",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: false,
        codeRef: "minimalSoup.ts:388-422 (updateGeometricExposure)",
        notes:
          "Purely physical 2D line-of-sight shelter by nearby agreeing peers; zero authority or cluster-label feedback.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_body_arena_bounds",
        label: "Solid-Body Exclusion, Arena Wall & Overdamped Friction",
        symbol: "U_body(d < r_body) + U_arena(r > R) + U_bbound + (-gamma*v)",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: true,
        codeRef: "minimalSoup.ts:167-170, 461-465, 489-501, 599-612, 685-686",
        notes:
          "All spatial/belief boundary potentials are exact inside F_i; overdamped friction makes v=0 the global minimum (honestly losing living_flock).",
        phenomena: ["plurality_2d", "binary_tribes", "hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_kl_alpha_prior",
        label: "Bernoulli KL Trust Prior with Ad-Hoc alpha Deference",
        symbol: "(1/Z_0) * KL(W_ij || sig(ell_0 + alpha * ln(sig_i^2 / sig_j^2)))",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: true,
        codeRef: "minimalSoup.ts:193-196, 485-487, 580, 597, 734-735 (bernoulliKL, ellPrior)",
        notes:
          "Moving precision deferral into KL(W || pi_prior) fixed the Pass-3 leader-rocket bug while yielding exact gradients, but alpha remains a free dimensionless multiplier.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        symbol: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: true,
        codeRef: "minimalSoup.ts:164, 452-455, 542-546 (RING_R0=0.78)",
        notes:
          "Rotationally symmetric Mexican-hat ring keeping stances vivid at ||b|| ~ 0.78 without preferring any angle.",
        phenomena: ["plurality_2d", "binary_tribes", "hierarchy_insulation", "mask_snap_excomm"],
      },
      {
        id: "sa_binary_prior",
        label: "Optional Binary Either-Or Worldview Prior",
        symbol: "g_bin * (0.5*b_x^2 - (m/k)*logCosh(k*b_x) + 0.75*b_y^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 3,
        exactGrad: true,
        codeRef: "minimalSoup.ts:165-166, 456-460, 547-550 (BIN_M=0.88, BIN_K=4.0)",
        notes:
          "Exact C^infinity double-well prior collapsing 2D plurality onto +/- e_1 when g_bin > 0.",
        phenomena: ["binary_tribes"],
      },
    ],
  },

  // =========================================================================
  // 3. Level 1b — ReducedSoupEngine (Kalman + Empowerment + Living Flocks)
  //    [Historical Pareto record — `reducedEngine.ts` retired after Level 1c superseded it]
  // =========================================================================
  {
    id: "level_1b",
    label: "Level 1b — Kalman IG_2D + Empowerment + Living Flocks (retired)",
    engineFile: "spirit-realm/src/engine/reducedEngine.ts (retired; superseded by models/level1cModel.ts)",
    phase: "EXPAND",
    maxGradErr: 2.228e-10,
    verifiedPhenomena: [
      "living_flock",
      "plurality_2d",
      "binary_tribes",
      "hierarchy_insulation",
      "mask_snap_excomm",
      "vitality_breakout",
    ],
    terms: [
      {
        id: "l1b_world_likelihood",
        label: "Spatial World & Localized Patch Likelihood",
        symbol: "0.5 * Pi_w * e_i * ||b_i - y(x_i, t)||^2 + 0.5 * Pi_p(x_i) * ||b_i - y_p||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "reducedEngine.ts:822-833, 924-938, 945-959 (computeFreeEnergy, worldSpatialScale)",
        notes:
          "Exact Gaussian prediction error differentiated analytically w.r.t. both b_i and x_i (artificial rotating floor y(x,t) itself is audited separately as T3 debt).",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
        ],
      },
      {
        id: "l1b_identity_prior",
        label: "Slow Personal Identity Anchor Prior",
        symbol: "0.5 * Pi_self * ||b_i - b0_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "reducedEngine.ts:836, 927-928, 1206-1207 (piSelf, priorLearnRate)",
        notes: "Textbook quadratic identity prior with slow consolidation.",
        phenomena: ["plurality_2d", "binary_tribes", "mask_snap_excomm"],
      },
      {
        id: "l1b_authenticity_cost",
        label: "Speech-Belief Authenticity Precision",
        symbol: "0.5 * Pi_auth * ||s_i - b_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "reducedEngine.ts:853, 927-930 (piAuth)",
        notes: "Exact quadratic speech authenticity penalty.",
        phenomena: ["mask_snap_excomm"],
      },
      {
        id: "l1b_social_bms_welsch",
        label: "Intensive Gaussian-Mixture BMS + Welsch Out-Group Clash",
        symbol: "(1/Z_0) * sum_j K(d_ij) * [W_ij * E_in + (1 - W_ij) * E_out * (1 - exp(-errB))]",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "reducedEngine.ts:465, 873-890, 990-1030 (Z0=6, errB, errS, psi)",
        notes:
          "Redescending belief pull, conformity masking, cohesion, and automatic spatial shunning inside one exact functional.",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "mask_snap_excomm",
        ],
      },
      {
        id: "l1b_kl_ig2d_prior",
        label: "Exact 2D Bayesian Information Gain Trust Prior",
        symbol: "(1/Z_0) * KL(W_ij || sig(ell_0 + IG_2D(i<-j) - IG_2D(j<-i)))",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "reducedEngine.ts:509-511, 885-889, 1006-1008, 1029 (bayesianInfoGain, ell_0=-0.15)",
        notes:
          "Eliminates Step A's ad-hoc alpha multiplier via exact 2D Gaussian log-determinant mutual information IG_2D = ln(1 + sig_i^2 / (sig_j^2 + sig_soc^2)) with natural unit coefficient 1.0.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm", "vitality_breakout"],
      },
      {
        id: "l1b_vel_alignment",
        label: "Generalized-Coordinates Velocity Alignment",
        symbol: "(gamma_align / 2Z_0) * sum_j K(d_ij) * W_ij * ||v_i - v_j||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "reducedEngine.ts:878-879, 1001-1002, 1020-1021 (errV, dFdvx/y)",
        notes:
          "Trusted-peer velocity prediction error inside F_i restores genuine living flocks without external boids rules.",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      },
      {
        id: "l1b_laplace_variance",
        label: "Intensive Laplace Posterior Variance Relaxation",
        symbol: "sigma_i^2 -> clamp(vol(e_i^2, err) / prec(effPeers, effEndorse))",
        tier: "T0_PURE_VFE",
        dof: 8,
        exactGrad: false,
        codeRef: "reducedEngine.ts:462-463, 1289-1308 (vol, prec, targetSig2)",
        notes:
          "Pure geometric exposure-squared volatility divided by local peer precision, held quasistatic in ∇F_i.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm", "vitality_breakout"],
      },
      {
        id: "l1b_horizon_occlusion",
        label: "Pure 2D 8-Sector Horizon Occlusion",
        symbol: "e_i = (1/8) * sum_{s=0..7} (1 - min(1, cover_s))",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: false,
        codeRef: "reducedEngine.ts:747-783 (updateGeometryAndEmpowerment)",
        notes: "Pure 2D line-of-sight horizon occlusion with zero authority feedback.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm", "vitality_breakout"],
      },
      {
        id: "l1b_body_space_arena",
        label: "Solid-Body Exclusion, Personal Space & Arena Boundary",
        symbol: "U_body(r_body) + U_space(0.27) + U_arena(R) + U_bbound",
        tier: "T1_WORLD_PHYSICS",
        dof: 6,
        exactGrad: true,
        codeRef: "reducedEngine.ts:470-480, 846-850, 891-907, 1031-1049 (BODY_K, SPACE_R/K, ARENA_K)",
        notes:
          "All pairwise exclusion and boundary potentials live inside F_i with exact spatial gradients.",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "vitality_breakout",
        ],
      },
      {
        id: "l1b_conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        symbol: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: true,
        codeRef: "reducedEngine.ts:467, 837-840, 961-965 (RING_R0=0.78)",
        notes:
          "Isotropic radial conviction ring keeping stances vivid on ||b|| ~ 0.78; LOO ablation (k_ring=0) breaks plurality_2d, binary_tribes, and mask_snap_excomm.",
        phenomena: ["plurality_2d", "binary_tribes", "mask_snap_excomm"],
      },
      {
        id: "l1b_binary_prior",
        label: "Optional Binary Either-Or Worldview Prior",
        symbol: "g_bin * (0.5*b_x^2 - (m/k)*logCosh(k*b_x) + 0.75*b_y^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 3,
        exactGrad: true,
        codeRef: "reducedEngine.ts:468-469, 841-845, 966-969 (BIN_M=0.88, BIN_K=4.0)",
        notes: "Exact C^infinity double-well prior collapsing 2D plurality onto +/- e_1.",
        phenomena: ["binary_tribes"],
      },
      {
        id: "l1b_speed_well_prior",
        label: "Generalized-Coordinates Active Cruising Speed Potential",
        symbol: "0.25 * k_v * (||v_i||^2 - v_pref,i^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: true,
        codeRef: "reducedEngine.ts:481, 856-858, 940-943, 1222-1223 (SPEED_WELL_K=28, vGain=1.15)",
        notes:
          "Quartic kinetic cruising-speed prior inside F_i (the heuristic mapping that computes v_pref,i is audited separately as T3 debt).",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes", "vitality_breakout"],
      },
      {
        id: "l1b_empowerment_tanh_heuristic",
        label: "Heuristic Empowerment Blend (1.55*R_soc + 0.85*exposure)",
        symbol: "E_i = A_aim(sig_i^2) * tanh(1.55 * R_soc + 0.85 * e_i)",
        tier: "T3_GRAFT_DEBT",
        dof: 3,
        exactGrad: false,
        codeRef: "reducedEngine.ts:466, 514-517, 775-793 (SIGMA_REF2=0.24, responsiveness)",
        notes:
          "Uses hand-tuned linear weights (1.55*socialAmp + 0.85*exposure) with raw exposure as a read-only proxy for world agency, and is not differentiated inside ∇F_i.",
        phenomena: ["living_flock", "hierarchy_insulation", "vitality_breakout"],
      },
      {
        id: "l1b_auth_frac_global_scaling",
        label: "Global Parameter-Level authFrac Attenuation",
        symbol: "R_soc *= (0.25 + 0.75 * Pi_auth / (Pi_auth + 0.35 * Pi_c))",
        tier: "T3_GRAFT_DEBT",
        dof: 2,
        exactGrad: false,
        codeRef: "reducedEngine.ts:789-790 (authFrac, 0.25 + 0.75 * authFrac)",
        notes:
          "Scales outgoing social amplification by a global ratio of parameters Pi_auth/Pi_c even when an individual's actual mask gap ||s_i - b_i|| = 0.",
        phenomena: ["hierarchy_insulation", "vitality_breakout"],
      },
      {
        id: "l1b_vpref_mobilization_heuristic",
        label: "Piecewise Mobilization Heuristic for v_pref,i",
        symbol: "v_pref = v_max * max(baseMob(R_i, authFrac), 0.88 * suff) * (1 - 0.55 * mask)",
        tier: "T3_GRAFT_DEBT",
        dof: 6,
        exactGrad: false,
        codeRef: "reducedEngine.ts:803-806 (maskDrain, baseMob, escapeMob, a.vPref)",
        notes:
          "Six magic constants map empowerment/masking onto cruise speed vPref; eliminates global hierFreeze causally but remains unreduced heuristic debt.",
        phenomena: ["living_flock", "hierarchy_insulation", "vitality_breakout"],
      },
      {
        id: "l1b_suffocation_repulsion_mismatch",
        label: "Ad-Hoc Suffocation Repulsion + Coefficient Discrepancy",
        symbol: "effC0 = c0*(1 - {1.35|0.95}*suff) + 0.55*(1 - A_aim); suffRep = {2.6|1.45}*suff",
        tier: "T3_GRAFT_DEBT",
        dof: 8,
        exactGrad: false,
        codeRef: "reducedEngine.ts:798-800, 863-864, 977-978, 1250-1251 (effC0, suffRep mismatch)",
        notes:
          "Ad-hoc suffocation repulsion grafted onto eIn & out-group term, WITH a live discrepancy between computeFreeEnergy/computeAgentGradients (1.35 / 2.6) and integrateSubstep trust update (0.95 / 1.45), and suffocation is not differentiated w.r.t. x_i.",
        phenomena: ["vitality_breakout"],
      },
      {
        id: "l1b_rotating_rainbow_world_field",
        label: "Artificial Rotating Rainbow Floor y(x, t)",
        symbol: "y(x, t) = 0.90 * R(0.10*t) * x / sqrt(|x|^2 + 0.45^2)",
        tier: "T3_GRAFT_DEBT",
        dof: 3,
        exactGrad: true,
        codeRef: "reducedEngine.ts:475-477, 532-553 (ENV_AMP=0.90, ENV_CORE=0.45, ENV_OMEGA=0.10)",
        notes:
          "Stopgap read-only spatial reality field that artificially glues physical compass angle (x,y) onto belief direction (bx,by); exact Jacobian in ∇F_i, but scheduled for deletion by a neutral mutable world field z(x,t).",
        phenomena: ["living_flock", "plurality_2d", "vitality_breakout"],
      },
    ],
  },

  // =========================================================================
  // 4. Level 2 Prototype — Level2SoupEngine (Initial Collective Persistence)
  // =========================================================================
  {
    id: "level_2_proto",
    label: "Level 2 Prototype — Norm Evolution & Turnover Soup",
    engineFile: "spirit-realm/src/engine/level2Engine.ts",
    phase: "EXPAND",
    maxGradErr: null,
    verifiedPhenomena: [
      "hierarchy_insulation",
      "ship_of_theseus",
      "phenotype_divergence",
    ],
    terms: [
      {
        id: "l2_niche_world_likelihood",
        label: "Multi-Niche Empirical World Likelihood",
        symbol: "sum_k 0.5 * Pi_w,i * S_k * e_i * K_k(x_i) * ||b_i - y_k(t)||^2",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: false,
        codeRef: "level2Engine.ts:647-670 (wWorldX/Y, nicheEnergy = errN - 0.18*openness)",
        notes:
          "Inline world gradient over 3 drifting niches with an unverified -0.18*openness spatial attraction offset omitted from logged F.",
        phenomena: ["hierarchy_insulation", "phenotype_divergence"],
      },
      {
        id: "l2_identity_and_auth",
        label: "Personal Identity Anchor & Speech Authenticity",
        symbol: "0.5 * Pi_self,i * ||b_i - b0_i||^2 + 0.5 * Pi_auth,i * ||s_i - b_i||^2",
        tier: "T0_PURE_VFE",
        dof: 2,
        exactGrad: false,
        codeRef: "level2Engine.ts:674-677, 690-691, 805-807 (baseLearn = 0.04 + 0.06*(1-rootedness))",
        notes:
          "Per-agent quadratic identity and authenticity costs from Step A, without a standalone FD-verified computeFreeEnergy(i).",
        phenomena: ["ship_of_theseus", "phenotype_divergence"],
      },
      {
        id: "l2_social_bms_welsch",
        label: "Intensive Gaussian-Mixture BMS + Welsch Clash",
        symbol: "(1/Z_0) * sum_j K(d_ij) * [W_ij * E_in + (1 - W_ij) * E_out * psi]",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: false,
        codeRef: "level2Engine.ts:213, 708-738 (Z0=6, pairEnergy, inline F mismatch at line 738)",
        notes:
          "Inherited from Step A, but logged F clamps Math.max(0, pairEnergy + c0*ritualBoost) inconsistently with dFdx and has no FD gradient check.",
        phenomena: ["hierarchy_insulation", "ship_of_theseus", "phenotype_divergence"],
      },
      {
        id: "l2_laplace_variance",
        label: "Laplace Posterior Variance with Volatility & Ritual Boost",
        symbol: "sigma_i^2 -> clamp(vol(e_i^2, envVol, err) / prec(effPeers, effEndorse, ritPrec))",
        tier: "T0_PURE_VFE",
        dof: 8,
        exactGrad: false,
        codeRef: "level2Engine.ts:843-855 (vol, prec, targetSig2)",
        notes: "Calibrated exposure-squared volatility over peer endorsement precision.",
        phenomena: ["hierarchy_insulation", "ship_of_theseus"],
      },
      {
        id: "l2_orbiting_reality_niches",
        label: "3 Orbiting Empirical Reality Niches",
        symbol: "y_k(t) orbiting ellipse with driftSpeed(envVolatility)",
        tier: "T1_WORLD_PHYSICS",
        dof: 7,
        exactGrad: false,
        codeRef: "level2Engine.ts:425-429, 609-620 (this.niches, driftSpeed)",
        notes: "Exogenous moving reality patches driving environmental volatility.",
        phenomena: ["phenotype_divergence"],
      },
      {
        id: "l2_horizon_occlusion",
        label: "Pure 2D 8-Sector Horizon Occlusion",
        symbol: "e_i = (1/8) * sum_{s=0..7} (1 - min(1, cover_s))",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: false,
        codeRef: "level2Engine.ts:554-586 (updateGeometricExposure)",
        notes: "2D geometric occlusion partitioning collectives into sheltered Core vs Boundary.",
        phenomena: ["hierarchy_insulation"],
      },
      {
        id: "l2_body_elliptical_arena",
        label: "Body Exclusion, Elliptical Wall & Overdamped Friction",
        symbol: "U_body(0.115) + U_ellipse + (-2.9*v)",
        tier: "T1_WORLD_PHYSICS",
        dof: 5,
        exactGrad: false,
        codeRef: "level2Engine.ts:208-212, 741-746, 779-790, 828-829",
        notes: "Overdamped Step-A kinematics in an elliptical arena (lacks Level 1b living flocks).",
        phenomena: ["hierarchy_insulation", "ship_of_theseus"],
      },
      {
        id: "l2_kl_alpha_prior",
        label: "Bernoulli KL Trust Prior with Per-Agent alpha_i",
        symbol: "KL(W_ij || sig(-0.2 + alpha_i * ln(sig_i^2 / sig_j^2)))",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: false,
        codeRef: "level2Engine.ts:749-755 (ellPrior, targetEll)",
        notes: "Reverts to Step A's alpha*ln(sig_i^2/sig_j^2) rather than Level 1b's exact IG_2D.",
        phenomena: ["hierarchy_insulation", "phenotype_divergence"],
      },
      {
        id: "l2_conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        symbol: "0.25 * 1.45 * (||b_i||^2 - 0.78^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: false,
        codeRef: "level2Engine.ts:214, 673-675 (RING_R0=0.78, stiffness=1.45)",
        notes: "Keeps collective macro-beliefs vivid on radius 0.78.",
        phenomena: ["ship_of_theseus", "phenotype_divergence"],
      },
      {
        id: "l2_grafted_aging_turnover",
        label: "Grafted Biological Aging & Perimeter Respawn Dial",
        symbol: "age += dt * 2.2 * turnoverRate * stressFactor; respawnNewcomer()",
        tier: "T3_GRAFT_DEBT",
        dof: 7,
        exactGrad: false,
        codeRef: "level2Engine.ts:447-449, 506-552, 894, 924-931 (maxLifespan, respawnNewcomer)",
        notes:
          "Imposes Ship-of-Theseus member replacement via artificial biological lifespan timers and perimeter respawns instead of emergent join/exit mobility.",
        phenomena: ["ship_of_theseus"],
      },
      {
        id: "l2_grafted_cultural_mutation",
        label: "Grafted Cultural Mutation & sigma^2-Gated Norm Copying",
        symbol: "d(theta_i) = adopt(sig_i^2) * (theta_mentors - theta_i) + mut(mutationRate)",
        tier: "T3_GRAFT_DEBT",
        dof: 7,
        exactGrad: false,
        codeRef: "level2Engine.ts:362-398, 762-775, 860-872 (randomNorms, plasticity, adopt, mut)",
        notes:
          "Non-variational ALife trait copying with random mutation dial, power-law sigma^2 plasticity gate, and 3 hand-seeded initial norm archetypes.",
        phenomena: ["phenotype_divergence", "ship_of_theseus"],
      },
      {
        id: "l2_adhoc_ritual_pulse",
        label: "Macro-Tracked Ad-Hoc Ritual Clock Pulse",
        symbol: "ritPulse = cos^2.5(omega_r*t) -> boosts c0, b0 re-anchor, prec",
        tier: "T3_GRAFT_DEBT",
        dof: 6,
        exactGrad: false,
        codeRef: "level2Engine.ts:625-637, 723, 808-814, 852 (ritualMap, ritualBoost, ritLearn, ritPrec)",
        notes:
          "Exogenous collective phase clock owned by the macro tracker feeds downward into micro-agent c0, b0 consolidation, and variance precision.",
        phenomena: ["ship_of_theseus", "phenotype_divergence"],
      },
      {
        id: "l2_norm_to_physics_polynomials",
        label: "Hand-Fit Norm-to-Physics Polynomial Maps",
        symbol: "normToPhysics(theta_i): 8 polynomial maps [0,1]^6 -> precisions",
        tier: "T3_GRAFT_DEBT",
        dof: 15,
        exactGrad: false,
        codeRef: "level2Engine.ts:236-246 (normToPhysics)",
        notes:
          "Fifteen hand-calibrated offset/slope constants mapping 6 normalized trait dials onto Free Energy precisions.",
        phenomena: ["phenotype_divergence"],
      },
      {
        id: "l2_reality_drift_stress_and_commons_pull",
        label: "Post-Gradient Reality-Drift Stress & Central Commons Pull",
        symbol: "realityDriftStress(vol^2, nearestNicheErr) + commonsPull * x",
        tier: "T3_GRAFT_DEBT",
        dof: 5,
        exactGrad: false,
        codeRef: "level2Engine.ts:782-785, 877, 890 (commonsPull, realityDriftStress)",
        notes:
          "Adds viability stress to nF[i] after gradients are computed (never enters ∇F_i) plus ad-hoc central gravity to prevent corner-hugging.",
        phenomena: ["phenotype_divergence", "ship_of_theseus"],
      },
    ],
  },

  // =========================================================================
  // 5. Level 1c (Pass 0) — MutableWorldEngine (Bare T0+T1 World Field & Gate)
  // =========================================================================
  {
    id: "level_1c_pass0",
    label: "Level 1c (Pass 0) — Bare Mutable World & Active Sensory Gate",
    engineFile: "spirit-realm/src/engine/mutableWorldEngine.ts",
    phase: "REDUCE",
    maxGradErr: 5.31e-10,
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
        id: "l1c_world_likelihood",
        label: "Gated Mutable World Field & Patch Likelihood",
        symbol: "0.5 * Pi_w * e_geom * g_i * sum_g w_A * K_w * ||b_i - z_g||^2 + F_patch",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:928-949, 1058-1095, 1103-1117 (fWorld, worldGradBx/By/X/Y, dFdg)",
        notes:
          "Replaces Level 1b's rotating rainbow floor with exact Gaussian likelihood over a decoupled mutable world field z_g, analytically differentiated w.r.t. (b_i, x_i, g_i).",
        phenomena: [
          "living_flock",
          "hierarchy_insulation",
          "mask_snap_excomm",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_identity_prior",
        label: "Slow Personal Identity Anchor Prior",
        symbol: "0.5 * Pi_self,i * ||b_i - b0_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:956, 1089-1090, 1306-1307 (piSelf, priorLearnRate)",
        notes: "Textbook quadratic personal identity anchor with slow exponential consolidation.",
        phenomena: [
          "mask_snap_excomm",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_authenticity_cost",
        label: "Speech-Belief Authenticity Precision",
        symbol: "0.5 * Pi_auth,i * ||s_i - b_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:973, 1089-1092 (piAuth)",
        notes: "Exact quadratic authenticity cost coupling private care b_i and enacted speech/work s_i.",
        phenomena: ["mask_snap_excomm", "purity_vs_actualization"],
      },
      {
        id: "l1c_social_bms_welsch",
        label: "Intensive Gaussian-Mixture BMS + Welsch Out-Group Clash",
        symbol: "(1/Z_0) * sum_j K(d_ij) * [W_ij * E_in + (1 - W_ij) * E_out * (1 - exp(-errB))]",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:297, 984-1003, 1141-1185 (Z0=6, errB, errS, psi)",
        notes:
          "Unifies social belief pull, conformity masking, cohesion, and sign-flipping spatial shunning/excommunication with ZERO suffRep/effC0 grafts.",
        phenomena: [
          "living_flock",
          "hierarchy_insulation",
          "mask_snap_excomm",
          "team_amplification",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_kl_ig2d_prior",
        label: "Exact 2D Bayesian Information Gain Trust Prior",
        symbol: "(1/Z_0) * KL(W_ij || sig(-0.15 + IG_2D(i<-j) - IG_2D(j<-i)))",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:365-367, 999-1003, 1166-1168, 1184 (mwBayesianInfoGain, ell_0=-0.15)",
        notes:
          "Per-agent skepticism sigma_soc,i^2 inside exact 2D Gaussian log-determinant mutual information with natural unit weight.",
        phenomena: [
          "hierarchy_insulation",
          "mask_snap_excomm",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c_vel_alignment",
        label: "Generalized-Coordinates Velocity Alignment",
        symbol: "(gamma_align / 2Z_0) * sum_j K(d_ij) * W_ij * ||v_i - v_j||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:995, 1161, 1177-1178 (errV, dFdvx/y)",
        notes: "Exact trusted-peer velocity prediction error inside F_i sustaining living flocks.",
        phenomena: ["living_flock", "adaptive_tracking", "territorial_competition"],
      },
      {
        id: "l1c_active_sensory_gate_kl",
        label: "Active Sensory Gate Bernoulli KL Prior & Natural Gradient",
        symbol: "kappa_g * KL(g_i || g_0), dq_i/dt = -kappa_q * dF_i/dg_i",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:358-362, 952-953, 1095, 1320-1322 (bernoulliKLProb, fGate, dFdg)",
        notes:
          "Variational attention/openness gate g_i = sig(q_i) balancing empirical world surprise against world-agency gradient inside F_i (max |dF/dg - FD| = 4.23e-10).",
        phenomena: [
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c_laplace_variance",
        label: "Intensive Laplace Posterior Variance Relaxation",
        symbol: "sigma_i^2 -> clamp(vol(e_eff^2, worldErr) / prec(e_eff, peers, endorse))",
        tier: "T0_PURE_VFE",
        dof: 9,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:290-291, 1390-1410 (vol, prec, targetSig2)",
        notes:
          "Gated exposure-squared world volatility over world+peer precision, held quasistatic in ∇F_i; carries 9 empirical calibration weights (+0.55*piWorld*e_eff vs Level 1b's 8).",
        phenomena: [
          "hierarchy_insulation",
          "mask_snap_excomm",
          "evangelical_outreach",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c_mutable_world_field",
        label: "Pure Linear Mutable World Field Substrate dz_g/dt",
        symbol: "dz_g/dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_kg * (s_k - z_g)",
        tier: "T1_WORLD_PHYSICS",
        dof: 7,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:292-295, 535-595, 855-871, 1413-1423 (gridZx/Zy, lambdaAt, envBaselineAt)",
        notes:
          "Exact exponential-Euler linear world ODE decoupled from (x,y) with ZERO Hill cooperative threshold; 7 dof are smooth terrain-grain harmonics (6) + pocket edge width (0.045).",
        phenomena: [
          "living_flock",
          "hierarchy_insulation",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_horizon_occlusion",
        label: "Pure 2D 8-Sector Horizon Occlusion",
        symbol: "e_geom,i = (1/8) * sum_{s=0..7} (1 - min(1, cover_s))",
        tier: "T1_WORLD_PHYSICS",
        dof: 4,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:817-852 (updateGeometryAndFieldState, 8 sectors)",
        notes: "Pure 2D line-of-sight horizon occlusion with zero authority feedback.",
        phenomena: ["hierarchy_insulation", "mask_snap_excomm", "purity_vs_actualization"],
      },
      {
        id: "l1c_body_space_arena",
        label: "Solid-Body Exclusion, Personal Space & Arena Boundary",
        symbol: "U_body(r_body) + U_space(0.27) + U_arena(R) + U_bbound",
        tier: "T1_WORLD_PHYSICS",
        dof: 6,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:302-307, 966-970, 1010-1035, 1128-1231 (BODY_K, SPACE_R/K, ARENA_K)",
        notes: "Exact pairwise exclusion and boundary potentials inside F_i.",
        phenomena: [
          "living_flock",
          "hierarchy_insulation",
          "team_amplification",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        symbol: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:299, 957-960, 1119-1123 (RING_R0=0.78)",
        notes: "Rotationally symmetric conviction ring with zero angular bias.",
        phenomena: [
          "mask_snap_excomm",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c_binary_prior",
        label: "Optional Binary Either-Or Worldview Prior",
        symbol: "g_bin * (0.5*b_x^2 - (m/k)*logCosh(k*b_x) + 0.75*b_y^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 3,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:300-301, 961-965, 1124-1127 (BIN_M=0.88, BIN_K=4.0)",
        notes: "Exact C^infinity double-well prior (enabled in Probe 5 territorial competition).",
        phenomena: ["territorial_competition"],
      },
      {
        id: "l1c_speed_well_prior",
        label: "Generalized-Coordinates Active Cruising Speed Potential",
        symbol: "0.25 * k_v * (||v_i||^2 - v_pref,i^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:308, 976-978, 1098-1101, 1325-1326 (SPEED_WELL_K=28, vGain=1.15)",
        notes:
          "Quartic kinetic cruising-speed prior inside F_i (the heuristic mapping computing v_pref,i is audited separately below as remaining T3 debt).",
        phenomena: ["living_flock", "adaptive_tracking", "evangelical_outreach"],
      },
      {
        id: "l1c_viable_agency_prior",
        label: "Viable-Band Agency Deficit Prior (Exact Jacobian R_world + Kalman R_social)",
        symbol: "0.5 * kappa_E * [max(0, E_pref,i - A_aim * tanh(R_world,i + w_soc * R_social,i))]^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:298, 370-373, 874-901, 1005-1028, 1186-1223 (SIGMA_REF2=0.3, fAgency)",
        notes:
          "Replaces Level 1b's non-variational empowerment heuristic & suffRep mismatch with an exact variational prior inside F_i using exact marginal steady-state Jacobian R_world and Kalman R_social. Pass-0 audit exposes 2 honest gaps: unnormalized R_social/Z0 crowds monotonically (Gap B) and bare 1/(lambda+C) pulls teams off stubborn basins onto soft pockets (Gap A).",
        phenomena: [
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c_vpref_mobilization_heuristic",
        label: "Residual Piecewise Mobilization Heuristic for v_pref,i",
        symbol: "v_pref = v_max * clamp((E - 0.1)/0.38, 0.04, 1) * (0.2 + 0.8*authFrac) * (1 - 0.55*mask)",
        tier: "T3_GRAFT_DEBT",
        dof: 6,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:903-907 (authFrac, maskDrain, empMob, a.vPref)",
        notes:
          "Ruthless line-by-line audit finding: despite removing 4 of 5 Level 1b T3 grafts (rainbow floor, suffRep mismatch, read-only empowerment proxy, and authFrac in R_social), v_pref,i still carries 6 hardcoded heuristic constants (0.35, 0.55, 0.10, 0.38, 0.04, 0.20) outside ∇F_i, including parameter-level authFrac.",
        phenomena: ["living_flock", "hierarchy_insulation"],
      },
    ],
  },

  // =========================================================================
  // 6. Level 1c (Pass 1) — Zero-Graft-Debt Mutable World & Exact Empowerment
  // =========================================================================
  {
    id: "level_1c_pass1",
    label: "Level 1c (Pass 1) — Zero-Graft-Debt Mutable World & Counterfactual Empowerment",
    engineFile: "spirit-realm/src/engine/mutableWorldEngine.ts",
    phase: "REDUCE",
    maxGradErr: 9.282e-10,
    verifiedPhenomena: [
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
    ],
    terms: [
      {
        id: "l1c1_world_likelihood",
        label: "Gated Mutable World Field & Patch Likelihood (Exact e_geom Grad)",
        symbol: "0.5 * Pi_w * e_geom(x_i) * g_i * sum_g w_A * K_w * ||b_i - z_g||^2 + F_patch",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:1095-1135, 1317-1398 (fWorld, worldGradBx/By/X/Y, dGeomExpDx/Dy, dFdg)",
        notes:
          "Exact Gaussian likelihood over decoupled mutable world field z_g, now analytically differentiated through both K_w(x_i - c_g) and differentiable 8-ray e_geom(x_i) across (b_i, x_i, g_i).",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_identity_prior",
        label: "Slow Personal Identity Anchor Prior",
        symbol: "0.5 * Pi_self,i * ||b_i - b0_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:1012, 1180-1181, 1495-1496 (piSelf, priorLearnRate)",
        notes: "Textbook quadratic personal identity anchor with slow exponential consolidation.",
        phenomena: [
          "mask_snap_excomm",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_authenticity_cost",
        label: "Speech-Belief Authenticity Precision",
        symbol: "0.5 * Pi_auth,i * ||s_i - b_i||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:1029, 1180-1183 (piAuth)",
        notes: "Exact quadratic authenticity cost coupling private care b_i and enacted speech/work s_i.",
        phenomena: ["mask_snap_excomm", "purity_vs_actualization"],
      },
      {
        id: "l1c1_social_bms_welsch",
        label: "Intensive Gaussian-Mixture BMS + Welsch Out-Group Clash (commCut-Isolated)",
        symbol: "(1/Z_0) * sum_j K(d_ij) * [W_ij * E_in + (1 - W_ij) * E_out * (1 - exp(-errB))]",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:314, 1061-1075, 1258-1305 (Z0=6, errB, errS, psi, commCut)",
        notes:
          "Unifies social belief pull, conformity masking, cohesion, and sign-flipping spatial shunning/excommunication; cleanly severed in Atlas Tile 01 commCut mode with < 1e-9 exact gradients in both modes.",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
          "team_amplification",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_kl_ig2d_prior",
        label: "Exact 2D Bayesian Information Gain Trust Prior",
        symbol: "(1/Z_0) * KL(W_ij || sig(-0.15 + IG_2D(i<-j) - IG_2D(j<-i)))",
        tier: "T0_PURE_VFE",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:391-393, 1070-1074, 1277-1299 (mwBayesianInfoGain, ell_0=-0.15)",
        notes:
          "Per-agent skepticism sigma_soc,i^2 inside exact 2D Gaussian log-determinant mutual information with natural unit weight.",
        phenomena: [
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c1_vel_alignment",
        label: "Generalized-Coordinates Velocity Alignment",
        symbol: "(gamma_align / 2Z_0) * sum_j K(d_ij) * W_ij * ||v_i - v_j||^2",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:1066, 1272, 1291-1292 (errV, dFdvx/y)",
        notes: "Exact trusted-peer velocity prediction error inside F_i sustaining living flocks and coherent tribes.",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes", "adaptive_tracking", "territorial_competition"],
      },
      {
        id: "l1c1_active_sensory_gate_kl",
        label: "Active Sensory Gate Bernoulli KL Prior & Natural Gradient",
        symbol: "kappa_g * KL(g_i || g_0), dq_i/dt = -kappa_q * dF_i/dg_i",
        tier: "T0_PURE_VFE",
        dof: 0,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:384-388, 1007-1009, 1186, 1510-1511 (bernoulliKLProb, fGate, dFdg)",
        notes:
          "Variational attention/openness gate g_i = sig(q_i) balancing empirical world surprise against counterfactual world-agency gradient inside F_i (max |dF/dg - FD| = 9.28e-10).",
        phenomena: [
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c1_laplace_variance",
        label: "Intensive Laplace Posterior Variance Relaxation",
        symbol: "sigma_i^2 -> clamp(vol(e_eff, worldErr) / prec(e_eff, peers, endorse))",
        tier: "T0_PURE_VFE",
        dof: 9,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:307-308, 1581-1600 (vol, prec, targetSig2)",
        notes:
          "Linear-e_eff world volatility over world+peer precision (matching linear e_eff in F_world and prec), held quasistatic in ∇F_i; 9 calibration weights.",
        phenomena: [
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
          "evangelical_outreach",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c1_mutable_world_field",
        label: "Pure Linear Mutable World Field Substrate dz_g/dt",
        symbol: "dz_g/dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_kg * (s_k - z_g)",
        tier: "T1_WORLD_PHYSICS",
        dof: 7,
        exactGrad: false,
        codeRef: "mutableWorldEngine.ts:309-312, 571-630, 910-929, 1602-1615 (gridZx/Zy, lambdaAt, envBaselineAt)",
        notes:
          "Exact exponential-Euler linear world ODE decoupled from (x,y) with ZERO Hill cooperative threshold; 7 dof are smooth terrain-grain harmonics (6) + pocket edge width (0.045).",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "vitality_breakout",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_horizon_occlusion",
        label: "Differentiable C^3 8-Ray Forward-Hemisphere Beer-Lambert Occlusion",
        symbol: "e_geom,i(x_i) = (1/8) * sum_m exp(-BETA_OCC * sum_j K_w(d_ij) * max(0, cos theta_m)^4)",
        tier: "T1_WORLD_PHYSICS",
        dof: 3,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:328-336, 868-900, 1049-1100, 1236-1330 (OCC_RAYS=8, BETA_OCC=2.2, OCC_EPS_D2=4e-4)",
        notes:
          "Replaces Pass 0's non-differentiable 8-sector clamp (4 dof, exactGrad=false) with C^3-smooth 8-ray forward-hemisphere Beer-Lambert transmittance on worldRadius, analytically differentiated in ∇_x F_i (max |grad - FD| = 4.86e-10). Drives Vitality Breakout (8.90x rim/core exposure) with ZERO suffRep graft!",
        phenomena: [
          "hierarchy_insulation",
          "mask_snap_excomm",
          "vitality_breakout",
          "team_amplification",
          "purity_vs_actualization",
        ],
      },
      {
        id: "l1c1_body_space_arena",
        label: "Solid-Body Exclusion, Personal Space & Arena Boundary",
        symbol: "U_body(r_body) + U_space(0.27) + U_arena(R) + U_bbound",
        tier: "T1_WORLD_PHYSICS",
        dof: 6,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:319-324, 1020-1025, 1083-1092, 1144-1150, 1307-1315 (BODY_K, SPACE_R/K, ARENA_K)",
        notes: "Exact pairwise exclusion and boundary potentials inside F_i.",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "team_amplification",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_conviction_ring",
        label: "Isotropic 2D Stance-Conviction Ring Prior",
        symbol: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:316, 1013-1016, 1210-1214 (RING_R0=0.78)",
        notes: "Rotationally symmetric conviction ring with zero angular bias.",
        phenomena: [
          "plurality_2d",
          "binary_tribes",
          "mask_snap_excomm",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "purity_vs_actualization",
          "territorial_competition",
        ],
      },
      {
        id: "l1c1_binary_prior",
        label: "Optional Binary Either-Or Worldview Prior",
        symbol: "g_bin * (0.5*b_x^2 - (m/k)*logCosh(k*b_x) + 0.75*b_y^2)",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 3,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:317-318, 1017-1021, 1215-1218 (BIN_M=0.88, BIN_K=4.0)",
        notes: "Exact C^infinity double-well prior (enabled in Probe 5 territorial competition and Probe 6e binary tribes).",
        phenomena: ["binary_tribes", "territorial_competition"],
      },
      {
        id: "l1c1_speed_well_prior",
        label: "Zero-Constant Epistemic & Speech-Authorship Kinetic Speed Prior",
        symbol: "0.25 * k_v * (||v_i||^2 - (v_max * A_aim,i * J_auth,i)^2)^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 2,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:325, 906-907, 975-976, 1031-1034, 1189-1192, 1514-1515 (SPEED_WELL_K=28, vGain=1.15, authJacobian)",
        notes:
          "Deletes Pass 0's final T3 graft (6 heuristic mobilization constants) completely: v_pref,i = v_max * A_aim,i * J_auth,i uses 0 extra constants via exact speech-authorship equilibrium Jacobian J_auth,i = ds_i*/db_i = Pi_auth / (Pi_auth + (Pi_c/Z_0)*sum K*W). Living flocks cruise briskly (0.286) while high-conformity hierarchies park (0.039 = 0.14x).",
        phenomena: ["living_flock", "plurality_2d", "binary_tribes", "hierarchy_insulation", "adaptive_tracking", "evangelical_outreach"],
      },
      {
        id: "l1c1_viable_agency_prior",
        label: "Viable-Band Counterfactual Agency Deficit Prior (DeltaPhi World Work + Precision-Normalized Kalman R_social)",
        symbol: "0.5 * kappa_E * [max(0, E_pref,i - A_aim,i * tanh(gamma_w * sum w_A * DeltaPhi_ig + w_soc * sum_j h_{j<-i}))]^2",
        tier: "T2_EXPLICIT_PRIOR",
        dof: 1,
        exactGrad: true,
        codeRef: "mutableWorldEngine.ts:315, 395-399, 931-974, 1076-1081, 1101-1143, 1331-1413 (SIGMA_REF2=0.3, DeltaPhi, mwKalmanResponsiveness, fAgency)",
        notes:
          "Eliminates Pass 0's +0.5*s Kalman floor (-1 DoF) and closes BOTH Gap A & Gap B with 0 new constants: exact counterfactual marginal actualized-work density DeltaPhi_ig = lam_g * (alpha(C_g)^2 - alpha(C_{-i,g})^2) with self-included C_g(x_i, y_i, g_i) retains 6-teams on stubborn basins (x=+0.421, lam=1.201) while sending solo agents to soft pockets (x=-0.613), and precision-normalized textbook Kalman responsiveness R_social,i = sum_j ((Pi_bms/Z_0)*K*W_ji*K_Kalman)/P_{bel,j} dilutes 20-crowds in both R_world (-26%) and R_social (-18%), lowering empowerment below 6-teams.",
        phenomena: [
          "living_flock",
          "plurality_2d",
          "binary_tribes",
          "hierarchy_insulation",
          "vitality_breakout",
          "solo_craft",
          "team_amplification",
          "adaptive_tracking",
          "evangelical_outreach",
          "defensive_shunning",
          "purity_vs_actualization",
        ],
      },
    ],
  },
];

export type CanonicalCheckId =
  | "living_flock"
  | "plurality_2d"
  | "binary_tribes"
  | "hierarchy_insulation"
  | "mask_snap_excomm"
  | "vitality_breakout";

export interface LooAblationRow {
  id: string;
  label: string;
  tier: ProvenanceTier;
  brokenPhenomena: readonly CanonicalCheckId[];
}

/**
 * Source-verified empirical 7x6 Leave-One-Out (LOO) Ablation Matrix on `Level1cModel` (Level 1c).
 * Cell-for-cell equality against the live engine is enforced automatically in `formulaRatchet.test.ts`.
 */
export const LEVEL_1C_LOO_MATRIX: readonly LooAblationRow[] = [
  {
    id: "igWeight",
    label: "KL(W || IG_2D) = 0",
    tier: "T0_PURE_VFE",
    brokenPhenomena: ["living_flock", "hierarchy_insulation"],
  },
  {
    id: "eOut",
    label: "Welsch E_out = 0",
    tier: "T0_PURE_VFE",
    brokenPhenomena: ["plurality_2d", "binary_tribes"],
  },
  {
    id: "velAlign",
    label: "Vel Alignment = 0",
    tier: "T0_PURE_VFE",
    brokenPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
  },
  {
    id: "piConformity",
    label: "Conformity Pi_c = 0",
    tier: "T0_PURE_VFE",
    brokenPhenomena: ["plurality_2d", "hierarchy_insulation", "mask_snap_excomm"],
  },
  {
    id: "kRing",
    label: "Conviction Ring k_ring = 0",
    tier: "T2_EXPLICIT_PRIOR",
    brokenPhenomena: ["plurality_2d", "binary_tribes"],
  },
  {
    id: "gBinary",
    label: "Binary Prior g_bin = 0",
    tier: "T2_EXPLICIT_PRIOR",
    brokenPhenomena: ["binary_tribes"],
  },
  {
    id: "kappaE",
    label: "Agency Deficit κ_E = 0",
    tier: "T2_EXPLICIT_PRIOR",
    brokenPhenomena: ["living_flock", "plurality_2d", "vitality_breakout"],
  },
] as const;

export type ProbeStatus = "PASS" | "GAP";

export interface Pass0ProbeRecord {
  id: string;
  probe: string;
  title: string;
  status: ProbeStatus;
  tierSummary: string;
  metricSummary: string;
}

/**
 * Source-verified empirical scorecard from `mutableWorld.test.ts` for Level 1c (Pass 0).
 * Honestly records both phenomena solved by bare T0+T1 physics and the 2 quantitatively exposed Pass-0 gaps.
 */
export const LEVEL_1C_PASS0_PROBES: readonly Pass0ProbeRecord[] = [
  {
    id: "p0_grad",
    probe: "Probe 0",
    title: "Exact 10-Coord Gradients",
    status: "PASS",
    tierSummary: "T0 + T2",
    metricSummary: "max |grad - FD| = 5.31e-10 (< 1e-6)",
  },
  {
    id: "p1ab_scale",
    probe: "Probe 1a/b",
    title: "Solo Soft vs. 6-Team Stubborn",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "alpha 0.405/0.334 vs 0.104 (3.2-3.9x)",
  },
  {
    id: "p1c_crowd",
    probe: "Probe 1c",
    title: "20-Crowd Alienation (Gap B)",
    status: "GAP",
    tierSummary: "R_soc / Z0",
    metricSummary: "R_w falls 0.179->0.081, but R_soc lifts E->0.609",
  },
  {
    id: "p1d_basin",
    probe: "Probe 1d",
    title: "6-Team Stubborn Retention (Gap A)",
    status: "GAP",
    tierSummary: "1/(lam+C)",
    metricSummary: "Team flees (+0.42,0) -> (-0.47,0.01) soft pocket",
  },
  {
    id: "p2_track",
    probe: "Probe 2",
    title: "Drifting Grain Craft Adaptation",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "g=0.92, err 37.5° vs dogma 54.5°; scope 1.7x",
  },
  {
    id: "p3_outreach",
    probe: "Probe 3",
    title: "Outreach vs. Shunning (Same Eq)",
    status: "PASS",
    tierSummary: "T0 + T2",
    metricSummary: "Uncertain d 0.51->0.23 (bErr 0.06); Certain d->1.10",
  },
  {
    id: "p4_tradeoff",
    probe: "Probe 4",
    title: "Purity vs. Actualization Trade-Off",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "Bunker sig2=0.025/depth=0.08 vs Craft depth=0.28 (3.4x)",
  },
  {
    id: "p5_compete",
    probe: "Probe 5",
    title: "Territorial Competition & Cancel",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "8v8 border z_x=0.000; 10v4 scope 0.047 vs 0.014",
  },
  {
    id: "p6_parity",
    probe: "Probe 6",
    title: "Classic Parity (Flock/Hier/Excomm)",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "align=0.999, shCorr=0.946, peakMask=0.350 (iso=1)",
  },
] as const;

/**
 * Source-verified empirical scorecard from `mutableWorld.test.ts` for Level 1c (Pass 1).
 * Zero T3 graft debt (0.0), exact 10-coordinate analytical gradients (< 1e-9 in coupled & commCut modes),
 * Gap A & Gap B closed, full Level-1b parity closed (6d/e/f), and Atlas Tile 01/11 falsification verified.
 */
export const LEVEL_1C_PASS1_PROBES: readonly Pass0ProbeRecord[] = [
  {
    id: "p0_grad",
    probe: "Probe 0",
    title: "Exact 10-Coord Gradients (+commCut)",
    status: "PASS",
    tierSummary: "T0 + T1 + T2",
    metricSummary: "max |grad - FD| = 9.28e-10 (commCut 6.92e-10)",
  },
  {
    id: "p1ab_scale",
    probe: "Probe 1a/b",
    title: "Solo Soft vs. 6-Team Stubborn",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "R_w 0.806 vs 0.526 (1.53x); 6-team E 0.478 vs 0.268",
  },
  {
    id: "p1c_crowd",
    probe: "Probe 1c",
    title: "20-Crowd Alienation (Gap B)",
    status: "PASS",
    tierSummary: "DeltaPhi + P_bel",
    metricSummary: "R_w -26% (0.516/0.697), R_soc -18%, E 0.425 < 0.478",
  },
  {
    id: "p1d_basin",
    probe: "Probe 1d",
    title: "6-Team Basin Retention (Gap A)",
    status: "PASS",
    tierSummary: "DeltaPhi(lam,C)",
    metricSummary: "Solo -> x=-0.613 (lam=0.45); 6-Team stays x=+0.421 (lam=1.20)",
  },
  {
    id: "p2_track",
    probe: "Probe 2",
    title: "Drifting Grain Craft Adaptation",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "err 19.4° vs dogma 55.8°; depth 0.555, scope 6.5x",
  },
  {
    id: "p3_outreach",
    probe: "Probe 3",
    title: "Outreach vs. Shunning (Same Eq)",
    status: "PASS",
    tierSummary: "T0 + T2",
    metricSummary: "Uncertain d 0.51->0.38 (bErr 0.08); Certain d->1.43",
  },
  {
    id: "p4_tradeoff",
    probe: "Probe 4",
    title: "Purity vs. Actualization Trade-Off",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "Bunker sig2=0.015/d=0.075 vs Craft d=0.518, scope 115x",
  },
  {
    id: "p5_compete",
    probe: "Probe 5",
    title: "Territorial Competition & Cancel",
    status: "PASS",
    tierSummary: "T0 + T1",
    metricSummary: "8v8 border z_x=0.000; 10v4 scope 0.080 vs 0.026 (3.1x)",
  },
  {
    id: "p6abc_parity",
    probe: "Probe 6a/b/c",
    title: "Classic Parity (Flock/Hier/Excomm)",
    status: "PASS",
    tierSummary: "T0 + J_auth",
    metricSummary: "aln=0.973, shC=0.982, dE=+0.235, sp 0.14x, mask=0.378",
  },
  {
    id: "p6def_parity",
    probe: "Probe 6d/e/f",
    title: "Full Parity (Plur/Tribes/Vitality)",
    status: "PASS",
    tierSummary: "T0 + 8-Ray",
    metricSummary: "Plur c=3 (dim=0.179), Tribes c=2, Vit rim/core 8.90x",
  },
  {
    id: "p7_atlas",
    probe: "Probe 7a/b",
    title: "Atlas Tile 01 commCut & Tile 11 Othering",
    status: "PASS",
    tierSummary: "T0 + Diag",
    metricSummary: "commCut cons 0.999 vs 0.585 (d 0.39 vs 0.07); MOI=1.00",
  },
] as const;
