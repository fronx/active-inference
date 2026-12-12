import { describe, expect, it } from "vitest";
import {
  ALL_PHENOMENON_IDS,
  ALL_PROVENANCE_TIERS,
  HISTORICAL_MILESTONES,
  LEVEL_1B_LOO_MATRIX,
  LEVEL_1C_PASS0_PROBES,
  LEVEL_1C_PASS1_PROBES,
  checkStrokeRatchet,
  scoreMilestone,
  type FormulaTerm,
  type Level1bCanonicalCheckId,
  type MilestoneEntry,
} from "./formulaLedger";
import { ReducedSoupEngine, type ReducedSoupParams } from "./reducedEngine";

type CanonicalCheckId = Level1bCanonicalCheckId;

interface CheckOutcome {
  passed: boolean;
  detail: string;
}

const CANONICAL_CHECKS: readonly CanonicalCheckId[] = [
  "living_flock",
  "plurality_2d",
  "binary_tribes",
  "hierarchy_insulation",
  "mask_snap_excomm",
  "vitality_breakout",
] as const;

interface AblationSpec {
  id: string;
  label: string;
  patch: Partial<ReducedSoupParams>;
}

const ABLATIONS: readonly AblationSpec[] = [
  { id: "eOut", label: "Welsch E_out = 0", patch: { eOut: 0 } },
  { id: "igWeight", label: "KL(W || IG_2D) = 0", patch: { igWeight: 0 } },
  { id: "gBinary", label: "Binary Prior g_bin = 0", patch: { gBinary: 0 } },
  { id: "kRing", label: "Conviction Ring k_ring = 0", patch: { kRing: 0 } },
  { id: "velAlign", label: "Vel Alignment = 0", patch: { velAlign: 0 } },
  { id: "piConformity", label: "Conformity Pi_c = 0", patch: { piConformity: 0 } },
  {
    id: "vitality",
    label: "Vitality Floor/Spread = 0",
    patch: { vitalityFloor: 0, vitalitySpread: 0 },
  },
];

function runCanonicalCheck(
  checkId: CanonicalCheckId,
  ablation: Partial<ReducedSoupParams> = {},
): CheckOutcome {
  if (checkId === "living_flock") {
    const eng = new ReducedSoupEngine(
      {
        piBms: 1.8,
        c0: 0.75,
        eOut: 0.05,
        sigmaSoc2: 2.2,
        igWeight: 1.0,
        piConformity: 0.3,
        piAuth: 1.2,
        piWorld: 0.3,
        kRing: 1.4,
        gBinary: 0.0,
        cruiseSpeed: 0.3,
        velAlign: 5.5,
        vitalityFloor: 0.22,
        vitalitySpread: 0.0,
        ...ablation,
      },
      42,
    );
    let spSum = 0;
    let spN = 0;
    // 50 calls * step(0.20) = 500 exact h=0.02 substeps (10.0s)
    for (let k = 0; k < 50; k++) {
      eng.step(0.2);
      if (k >= 40) {
        spSum += eng.metrics.meanSpeed;
        spN += 1;
      }
    }
    const avgSp = spSum / spN;
    const m = eng.metrics;
    const passed =
      m.clusterCount === 1 &&
      avgSp > 0.2 &&
      m.flockAlignment > 0.85 &&
      m.hierarchyAsymmetry < 0.08;
    return {
      passed,
      detail: `c=${m.clusterCount} sp=${avgSp.toFixed(2)} aln=${m.flockAlignment.toFixed(2)} hier=${m.hierarchyAsymmetry.toFixed(2)}`,
    };
  }

  if (checkId === "plurality_2d") {
    // Low piWorld keeps the stopgap rotating floor from drowning out social 2D plurality
    const eng = new ReducedSoupEngine(
      {
        piBms: 14.0,
        c0: 0.58,
        eOut: 0.85,
        sigmaSoc2: 2.2,
        igWeight: 1.0,
        piConformity: 0.4,
        piAuth: 1.2,
        piWorld: 0.12,
        kRing: 1.8,
        gBinary: 0.0,
        cruiseSpeed: 0.28,
        velAlign: 4.5,
        vitalityFloor: 0.22,
        vitalitySpread: 0.0,
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 60; k++) eng.step(0.2); // 600 exact h=0.02 substeps (12.0s)
    const m = eng.metrics;
    const meanBMag =
      eng.agents.reduce((s, a) => s + Math.hypot(a.bx, a.by), 0) / eng.agents.length;
    const passed =
      m.clusterCount >= 3 &&
      m.dimensionality > 0.14 &&
      m.localCoherence > 0.75 &&
      m.globalConsensus < 0.8 &&
      meanBMag > 0.45 &&
      m.meanDisagreeDist > m.meanAgreeDist + 0.35;
    return {
      passed,
      detail: `c=${m.clusterCount} dim=${m.dimensionality.toFixed(2)} coh=${m.localCoherence.toFixed(2)} |b|=${meanBMag.toFixed(2)} sep=${(m.meanDisagreeDist - m.meanAgreeDist).toFixed(2)}`,
    };
  }

  if (checkId === "binary_tribes") {
    const eng = new ReducedSoupEngine(
      {
        piBms: 14.0,
        c0: 0.58,
        eOut: 0.85,
        sigmaSoc2: 2.2,
        igWeight: 1.0,
        piConformity: 0.5,
        piAuth: 1.2,
        piWorld: 0.05,
        kRing: 1.4,
        gBinary: 2.2,
        cruiseSpeed: 0.26,
        velAlign: 4.5,
        vitalityFloor: 0.22,
        vitalitySpread: 0.0,
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 65; k++) eng.step(0.2); // 650 exact h=0.02 substeps (13.0s)
    const m = eng.metrics;
    const meanAbsBy =
      eng.agents.reduce((s, a) => s + Math.abs(a.by), 0) / eng.agents.length;
    const minBx = Math.min(...eng.agents.map((a) => a.bx));
    const maxBx = Math.max(...eng.agents.map((a) => a.bx));
    // True binary tribes: polarized +/- e_1 camps (|by| collapsed, opposite x poles) with crisp spatial segregation
    const passed =
      m.clusterCount >= 2 &&
      m.dimensionality < 0.08 &&
      m.globalConsensus < 0.65 &&
      meanAbsBy < 0.1 &&
      minBx < -0.55 &&
      maxBx > 0.55 &&
      m.meanDisagreeDist > m.meanAgreeDist + 0.45 &&
      m.flockAlignment > 0.75;
    return {
      passed,
      detail: `c=${m.clusterCount} dim=${m.dimensionality.toFixed(2)} cons=${m.globalConsensus.toFixed(2)} |by|=${meanAbsBy.toFixed(2)} bx=[${minBx.toFixed(2)},${maxBx.toFixed(2)}] sep=${(m.meanDisagreeDist - m.meanAgreeDist).toFixed(2)} aln=${m.flockAlignment.toFixed(2)}`,
    };
  }

  if (checkId === "hierarchy_insulation") {
    const eng = new ReducedSoupEngine(
      {
        piBms: 2.8,
        c0: 0.95,
        eOut: 0.12,
        sigmaSoc2: 0.008,
        igWeight: 1.0,
        piConformity: 4.5,
        piAuth: 0.55,
        piWorld: 1.45,
        kRing: 1.4,
        gBinary: 0.0,
        cruiseSpeed: 0.28,
        velAlign: 3.5,
        vitalityFloor: 0.22,
        vitalitySpread: 0.0,
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 75; k++) eng.step(0.2); // 750 exact h=0.02 substeps (15.0s)
    const m = eng.metrics;
    const passed =
      m.clusterCount === 1 &&
      m.hierarchyAsymmetry > 0.45 &&
      m.shelterCertaintyCorr > 0.8 &&
      m.leaderEmpowerment > m.followerEmpowerment + 0.15 &&
      m.meanSpeed < 0.14;
    return {
      passed,
      detail: `c=${m.clusterCount} hier=${m.hierarchyAsymmetry.toFixed(2)} shCorr=${m.shelterCertaintyCorr.toFixed(2)} emp=${m.leaderEmpowerment.toFixed(2)}/${m.followerEmpowerment.toFixed(2)} sp=${m.meanSpeed.toFixed(3)}`,
    };
  }

  if (checkId === "mask_snap_excomm") {
    const eng = new ReducedSoupEngine(
      {
        piBms: 2.2,
        c0: 1.15,
        eOut: 0.12,
        sigmaSoc2: 0.008,
        igWeight: 1.0,
        piConformity: 6.5,
        piAuth: 0.9,
        piWorld: 0.45,
        kRing: 2.4,
        gBinary: 0.0,
        cruiseSpeed: 0.26,
        velAlign: 3.5,
        vitalityFloor: 0.22,
        vitalitySpread: 0.0,
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 42; k++) eng.step(0.2); // 420 exact h=0.02 substeps warmup
    const rim = [...eng.agents].sort((a, b) => b.exposure - a.exposure)[0];
    const others = eng.agents.filter((a) => a.id !== rim.id);
    const gSx = others.reduce((s, a) => s + a.sx, 0) / others.length;
    const gSy = others.reduce((s, a) => s + a.sy, 0) / others.length;
    const gMag = Math.hypot(gSx, gSy) + 1e-4;
    const ux = gSx / gMag;
    const uy = gSy / gMag;

    // Phase 2a: Sustained moderate dissonance inside group -> separates true conformity PIMO mask from impulse lag
    eng.params.patchActive = true;
    eng.params.patchRadius = 0.19;
    eng.params.patchStrength = 5.5;
    eng.params.patchBx = -ux * 0.95;
    eng.params.patchBy = -uy * 0.95;

    let sustainedMaskSum = 0;
    let sustainedMaskN = 0;
    for (let k = 0; k < 140; k++) {
      eng.params.patchX = rim.x;
      eng.params.patchY = rim.y;
      eng.step(0.02);
      if (k >= 70) {
        sustainedMaskSum += rim.maskGap;
        sustainedMaskN += 1;
      }
    }
    const sustainedMask = sustainedMaskSum / sustainedMaskN;

    // Phase 2b: Sharpen intolerance -> Mask Snap -> Permanent Excommunication after patch turns OFF
    eng.params.piBms = 16.0;
    eng.params.eOut = ablation.eOut !== undefined ? ablation.eOut : 1.45;
    eng.params.c0 = 0.8;
    eng.params.patchStrength = 14.0;
    for (let k = 0; k < 240; k++) {
      if (k < 110) {
        eng.params.patchX = rim.x;
        eng.params.patchY = rim.y;
      } else {
        eng.params.patchActive = false;
      }
      eng.step(0.02);
    }

    const cx = others.reduce((s, a) => s + a.x, 0) / others.length;
    const cy = others.reduce((s, a) => s + a.y, 0) / others.length;
    const rimDist = Math.hypot(rim.x - cx, rim.y - cy);
    const passed =
      sustainedMask > 0.22 &&
      rim.inTrust < 0.08 &&
      rim.outTrust < 0.08 &&
      eng.metrics.isolatedCount >= 1 &&
      rimDist > 0.7 &&
      eng.metrics.hierarchyAsymmetry > 0.3;
    return {
      passed,
      detail: `sustMask=${sustainedMask.toFixed(2)} inW=${rim.inTrust.toFixed(2)} outW=${rim.outTrust.toFixed(2)} iso=${eng.metrics.isolatedCount} dRim=${rimDist.toFixed(2)} hier=${eng.metrics.hierarchyAsymmetry.toFixed(2)}`,
    };
  }

  // vitality_breakout: hierarchical sheltered core + high-curiosity rim breakout
  const ref = new ReducedSoupEngine({ vitalityFloor: 0.54, vitalitySpread: 0.36 }, 42);
  const highIds = new Set(ref.agents.filter((a) => a.vitalityFloor > 0.45).map((a) => a.id));
  const lowIds = new Set(ref.agents.filter((a) => a.vitalityFloor < 0.22).map((a) => a.id));

  const eng = new ReducedSoupEngine(
    {
      piBms: 3.5,
      c0: 1.1,
      eOut: 0.18,
      sigmaSoc2: 0.008,
      igWeight: 1.0,
      piConformity: 5.5,
      piAuth: 0.5,
      piWorld: 0.65,
      kRing: 1.4,
      gBinary: 0.0,
      cruiseSpeed: 0.28,
      velAlign: 3.5,
      vitalityFloor: 0.54,
      vitalitySpread: 0.36,
      ...ablation,
    },
    42,
  );
  for (let k = 0; k < 60; k++) eng.step(0.2); // 600 exact h=0.02 substeps (12.0s)
  const highAgents = eng.agents.filter((a) => highIds.has(a.id));
  const lowAgents = eng.agents.filter((a) => lowIds.has(a.id));
  const highExp = highAgents.reduce((s, a) => s + a.exposure, 0) / highAgents.length;
  const lowExp = lowAgents.reduce((s, a) => s + a.exposure, 0) / lowAgents.length;
  const passed =
    highExp > 0.5 &&
    highExp > lowExp * 1.6 &&
    eng.metrics.hierarchyAsymmetry > 0.3 &&
    eng.metrics.meanSuffocation > 0.05;
  return {
    passed,
    detail: `hiExp=${highExp.toFixed(2)} loExp=${lowExp.toFixed(2)} ratio=${(highExp / Math.max(0.01, lowExp)).toFixed(2)}x hier=${eng.metrics.hierarchyAsymmetry.toFixed(2)} suff=${eng.metrics.meanSuffocation.toFixed(2)}`,
  };
}

function makeTerm(overrides: Partial<FormulaTerm> = {}): FormulaTerm {
  return {
    id: "t_default",
    label: "Default Term",
    symbol: "0.5 * Pi * ||b - y||^2",
    tier: "T0_PURE_VFE",
    dof: 0,
    exactGrad: true,
    codeRef: "synthetic.ts:1",
    notes: "synthetic test term",
    phenomena: ["living_flock"],
    ...overrides,
  };
}

function makeMilestone(overrides: Partial<MilestoneEntry> = {}): MilestoneEntry {
  return {
    id: "m_default",
    label: "Synthetic Milestone",
    engineFile: "synthetic.ts",
    phase: "BASELINE",
    maxGradErr: 1e-9,
    verifiedPhenomena: ["living_flock"],
    terms: [makeTerm()],
    ...overrides,
  };
}

describe("Formula Ledger Schema & Historical Consistency Ratchet", () => {
  it("All historical milestones have valid schema, non-empty terms, valid tiers/phenomena, and dof >= 0", () => {
    const validTiers = new Set<string>(ALL_PROVENANCE_TIERS);
    const validPhenomena = new Set<string>(ALL_PHENOMENON_IDS);

    expect(HISTORICAL_MILESTONES.length).toBeGreaterThanOrEqual(5);

    for (const m of HISTORICAL_MILESTONES) {
      expect(m.terms.length).toBeGreaterThan(0);
      expect(m.verifiedPhenomena.length).toBeGreaterThan(0);
      expect(new Set(m.verifiedPhenomena).size).toBe(m.verifiedPhenomena.length);

      const seenTermIds = new Set<string>();
      for (const t of m.terms) {
        expect(seenTermIds.has(t.id)).toBe(false);
        seenTermIds.add(t.id);
        expect(validTiers.has(t.tier)).toBe(true);
        expect(t.dof).toBeGreaterThanOrEqual(0);
        expect(Number.isFinite(t.dof)).toBe(true);
        expect(t.codeRef.length).toBeGreaterThan(0);
        expect(t.symbol.length).toBeGreaterThan(0);
        for (const p of t.phenomena) {
          expect(validPhenomena.has(p)).toBe(true);
        }
      }
      for (const p of m.verifiedPhenomena) {
        expect(validPhenomena.has(p)).toBe(true);
      }
    }
  });

  it("Exact-gradient milestones, Step-A debt purge, and Level-1b honest T3 accounting hold quantitatively", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const l1a = byId.get("level_1a")!;
    const stepA = byId.get("step_a")!;
    const l1b = byId.get("level_1b")!;
    const l2p = byId.get("level_2_proto")!;

    expect(l1a).toBeDefined();
    expect(stepA).toBeDefined();
    expect(l1b).toBeDefined();
    expect(l2p).toBeDefined();

    const s1a = scoreMilestone(l1a);
    const sA = scoreMilestone(stepA);
    const s1b = scoreMilestone(l1b);
    const s2p = scoreMilestone(l2p);

    // Exact-gradient discipline on Step A and Level 1b
    expect(stepA.maxGradErr).not.toBeNull();
    expect(stepA.maxGradErr!).toBeLessThan(1e-6);
    expect(l1b.maxGradErr).not.toBeNull();
    expect(l1b.maxGradErr!).toBeLessThan(1e-6);

    // Step A strictly reduces T3 graft debt and effective complexity vs Level 1a
    expect(sA.counts.T3_GRAFT_DEBT).toBe(0);
    expect(sA.graftDebtScore).toBe(0);
    expect(sA.graftDebtScore).toBeLessThan(s1a.graftDebtScore);
    expect(sA.effectiveComplexity).toBeLessThan(s1a.effectiveComplexity);

    // Level 1b expands verified phenomena vs Step A (6 > 4) while keeping T3 debt well below Level 1a
    expect(s1b.phenomenaCount).toBeGreaterThan(sA.phenomenaCount);
    expect(s1b.phenomenaCount).toBe(6);
    expect(s1b.graftDebtScore).toBeLessThan(s1a.graftDebtScore);
    expect(s1b.effectiveComplexity).toBeLessThan(s1a.effectiveComplexity);

    // Ruthless honesty: Level 1b explicitly documents its remaining T3 debt items (including suffRep mismatch & rotating floor)
    const l1bT3Ids = l1b.terms.filter((t) => t.tier === "T3_GRAFT_DEBT").map((t) => t.id);
    expect(l1bT3Ids.length).toBeGreaterThanOrEqual(4);
    expect(l1bT3Ids).toContain("l1b_suffocation_repulsion_mismatch");
    expect(l1bT3Ids).toContain("l1b_rotating_rainbow_world_field");

    // Level 2 proto explicitly documents its grafted turnover/mutation/ritual T3 debt and fails consecutive-EXPAND ratchet
    expect(s2p.counts.T3_GRAFT_DEBT).toBeGreaterThanOrEqual(3);
    const l1bToL2p = checkStrokeRatchet(l1b, l2p);
    expect(l1bToL2p.ok).toBe(false);
    expect(l1bToL2p.violations.some((v) => v.includes("Consecutive EXPAND"))).toBe(true);
  });

  it("Level 1c (Pass 0) strictly cuts T3 debt & complexity vs Level 1b, keeps < 1e-6 gradients, and honestly flags residual T3 debt + untested parity checks", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const l1b = byId.get("level_1b")!;
    const l1c = byId.get("level_1c_pass0")!;

    expect(l1b).toBeDefined();
    expect(l1c).toBeDefined();

    const s1b = scoreMilestone(l1b);
    const s1c = scoreMilestone(l1c);

    // Exact analytical gradient contract across all 10 coordinate groups
    expect(l1c.maxGradErr).not.toBeNull();
    expect(l1c.maxGradErr!).toBeLessThan(1e-6);
    expect(l1c.maxGradErr!).toBeCloseTo(5.31e-10, 14);

    // Strict reduction in graft debt & effective complexity, higher VFE purity & exactGrad share, and more verified phenomena
    expect(s1c.graftDebtScore).toBeLessThan(s1b.graftDebtScore);
    expect(s1c.effectiveComplexity).toBeLessThan(s1b.effectiveComplexity);
    expect(s1c.vfePurityRatio).toBeGreaterThan(s1b.vfePurityRatio);
    expect(s1c.exactGradShare).toBeGreaterThan(s1b.exactGradShare);
    expect(s1c.phenomenaCount).toBe(10);
    expect(s1c.phenomenaCount).toBeGreaterThan(s1b.phenomenaCount);

    // Ruthless honesty: residual vPref piecewise mobilization heuristic is still explicitly tracked as T3_GRAFT_DEBT
    const l1cT3Ids = l1c.terms.filter((t) => t.tier === "T3_GRAFT_DEBT").map((t) => t.id);
    expect(l1cT3Ids).toEqual(["l1c_vpref_mobilization_heuristic"]);
    expect(s1c.graftDebtScore).toBe(6);

    // Ratchet check from level_1b -> level_1c_pass0 passes debt/complexity/count/gradient checks,
    // and honestly flags ONLY the 3 Level-1b parity tests not yet verified in mutableWorld.test.ts
    const l1bToL1c = checkStrokeRatchet(l1b, l1c);
    expect(l1bToL1c.ok).toBe(false);
    expect(l1bToL1c.violations).toHaveLength(1);
    expect(l1bToL1c.violations[0]).toContain("plurality_2d");
    expect(l1bToL1c.violations[0]).toContain("binary_tribes");
    expect(l1bToL1c.violations[0]).toContain("vitality_breakout");

    // Pass-0 empirical probe scorecard honestly tracks both 7 PASSes and 2 exposed GAPs
    const passCount = LEVEL_1C_PASS0_PROBES.filter((p) => p.status === "PASS").length;
    const gapIds = LEVEL_1C_PASS0_PROBES.filter((p) => p.status === "GAP").map((p) => p.id);
    expect(passCount).toBe(7);
    expect(gapIds).toEqual(["p1c_crowd", "p1d_basin"]);
  });

  it("Level 1c (Pass 1) achieves ZERO T3 graft debt (0.0), closes all 13 verified phenomena & Gaps A/B, and passes the strict REDUCE ratchet from BOTH Level 1b and Pass 0", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const stepA = byId.get("step_a")!;
    const l1b = byId.get("level_1b")!;
    const p0 = byId.get("level_1c_pass0")!;
    const p1 = byId.get("level_1c_pass1")!;

    expect(p1).toBeDefined();

    const sA = scoreMilestone(stepA);
    const s1b = scoreMilestone(l1b);
    const sP0 = scoreMilestone(p0);
    const sP1 = scoreMilestone(p1);

    // Zero T3 graft debt and exact sub-nanometric analytical gradients across all 10 coordinate groups
    expect(sP1.counts.T3_GRAFT_DEBT).toBe(0);
    expect(sP1.graftDebtScore).toBe(0);
    expect(p1.maxGradErr).not.toBeNull();
    expect(p1.maxGradErr!).toBeLessThan(1e-6);
    expect(p1.maxGradErr!).toBeCloseTo(9.282e-10, 14);

    // Strict reduction in effective complexity below Pass 0 and Level 1b, with all 13 verified phenomena (>3x Step A)
    expect(sP1.effectiveComplexity).toBe(7.25);
    expect(sP1.effectiveComplexity).toBeLessThan(sP0.effectiveComplexity);
    expect(sP1.effectiveComplexity).toBeLessThan(s1b.effectiveComplexity);
    expect(sP1.vfePurityRatio).toBeGreaterThan(sP0.vfePurityRatio);
    expect(sP1.exactGradShare).toBeGreaterThan(sP0.exactGradShare);
    expect(sP1.phenomenaCount).toBe(13);
    expect(sP1.phenomenaCount).toBeGreaterThan(sA.phenomenaCount * 3);

    // Strict Two-Stroke REDUCE ratchet passes with ZERO violations from BOTH level_1b and level_1c_pass0
    const l1bToP1 = checkStrokeRatchet(l1b, p1);
    expect(l1bToP1).toEqual({ ok: true, violations: [] });
    const p0ToP1 = checkStrokeRatchet(p0, p1);
    expect(p0ToP1).toEqual({ ok: true, violations: [] });

    // Pass-1 empirical scorecard has ZERO remaining GAPs (all 11 probes PASS)
    const p1Gaps = LEVEL_1C_PASS1_PROBES.filter((p) => p.status === "GAP");
    expect(p1Gaps).toHaveLength(0);
    expect(LEVEL_1C_PASS1_PROBES).toHaveLength(11);
  });
});

describe("Two-Stroke Causal-Reduction Ratchet Unit Tests", () => {
  it("Allows a valid EXPAND -> REDUCE cycle that strictly cuts T3 debt while preserving all phenomena and < 1e-6 gradients", () => {
    const expanded = makeMilestone({
      id: "m_expand",
      phase: "EXPAND",
      maxGradErr: 3e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "graft", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });
    const reduced = makeMilestone({
      id: "m_reduce",
      phase: "REDUCE",
      maxGradErr: 2e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "derived", tier: "T0_PURE_VFE", dof: 0, exactGrad: true }),
      ],
    });

    const res = checkStrokeRatchet(expanded, reduced);
    expect(res.ok).toBe(true);
    expect(res.violations).toHaveLength(0);
  });

  it("Catches forbidden consecutive EXPAND strokes that carry unresolved T3 graft debt", () => {
    const exp1 = makeMilestone({
      id: "exp1",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 3, exactGrad: false }),
      ],
    });
    const exp2 = makeMilestone({
      id: "exp2",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "solo_craft", "team_amplification"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 3, exactGrad: false }),
        makeTerm({ id: "g2", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });

    const res = checkStrokeRatchet(exp1, exp2);
    expect(res.ok).toBe(false);
    expect(res.violations.some((v) => v.includes("Consecutive EXPAND"))).toBe(true);
  });

  it("Catches fake REDUCE strokes that drop verified phenomena, fail to cut debt, or break exact gradients", () => {
    const prev = makeMilestone({
      id: "prev",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });

    // 1. Drops a verified phenomenon
    const droppedPhen = makeMilestone({
      id: "fake_drop",
      phase: "REDUCE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [makeTerm({ id: "core", tier: "T0_PURE_VFE" })],
    });
    const resDrop = checkStrokeRatchet(prev, droppedPhen);
    expect(resDrop.ok).toBe(false);
    expect(resDrop.violations.some((v) => v.includes("binary_tribes"))).toBe(true);

    // 2. Fails to reduce T3 debt
    const noDebtCut = makeMilestone({
      id: "fake_nodebt",
      phase: "REDUCE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });
    const resNoCut = checkStrokeRatchet(prev, noDebtCut);
    expect(resNoCut.ok).toBe(false);
    expect(resNoCut.violations.some((v) => v.includes("graftDebtScore"))).toBe(true);

    // 3. Violates < 1e-6 gradient contract
    const badGrad = makeMilestone({
      id: "fake_grad",
      phase: "REDUCE",
      maxGradErr: 2e-5,
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [makeTerm({ id: "core", tier: "T0_PURE_VFE" })],
    });
    const resGrad = checkStrokeRatchet(prev, badGrad);
    expect(resGrad.ok).toBe(false);
    expect(resGrad.violations.some((v) => v.includes("maxGradErr"))).toBe(true);
  });

  it("Allows a zero-debt REDUCE stroke when graftDebtScore stays 0 and effectiveComplexity strictly decreases", () => {
    const prevZero = makeMilestone({
      id: "prev_zero",
      phase: "BASELINE",
      maxGradErr: 1e-9,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "prior", tier: "T2_EXPLICIT_PRIOR", dof: 3 }),
      ],
    });
    const nextSimpler = makeMilestone({
      id: "next_simpler",
      phase: "REDUCE",
      maxGradErr: 1e-9,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "prior", tier: "T2_EXPLICIT_PRIOR", dof: 1 }),
      ],
    });
    const res = checkStrokeRatchet(prevZero, nextSimpler);
    expect(res.ok).toBe(true);
  });
});

describe("Automated Leave-One-Out (LOO) Ablation Matrix on ReducedSoupEngine (Level 1b)", () => {
  it("Baseline passes all 6 canonical phenomena and every ablated term breaks at least one phenomenon (zero silent dead weight)", () => {
    // 1. Verify baseline passes all 6 canonical checks first
    const baseline = {} as Record<CanonicalCheckId, CheckOutcome>;
    for (const checkId of CANONICAL_CHECKS) {
      baseline[checkId] = runCanonicalCheck(checkId);
    }

    const header = [
      "Ablation".padEnd(26),
      ...CANONICAL_CHECKS.map((c) => c.slice(0, 10).padEnd(10)),
    ].join(" | ");
    const rows: string[] = [
      header,
      "-".repeat(header.length),
      [
        "BASELINE".padEnd(26),
        ...CANONICAL_CHECKS.map((c) => (baseline[c].passed ? "PASS" : "FAIL").padEnd(10)),
      ].join(" | "),
    ];

    for (const checkId of CANONICAL_CHECKS) {
      expect(
        baseline[checkId].passed,
        `Baseline failed ${checkId}: ${baseline[checkId].detail}`,
      ).toBe(true);
    }

    // 2. Run Leave-One-Out ablations
    const brokenByAblation: Record<string, CanonicalCheckId[]> = {};
    for (const abl of ABLATIONS) {
      const broken: CanonicalCheckId[] = [];
      const cells: string[] = [];
      for (const checkId of CANONICAL_CHECKS) {
        const out = runCanonicalCheck(checkId, abl.patch);
        if (!out.passed) {
          broken.push(checkId);
          cells.push("BREAK".padEnd(10));
        } else {
          cells.push("ok".padEnd(10));
        }
      }
      brokenByAblation[abl.id] = broken;
      rows.push([abl.label.padEnd(26), ...cells].join(" | "));
    }

    console.info("\n=== Level 1b Automated LOO Ablation Matrix ===\n" + rows.join("\n") + "\n");

    // 3. Assert zero silent dead weight across every ablated term
    for (const abl of ABLATIONS) {
      expect(
        brokenByAblation[abl.id].length,
        `Dead weight detected: ablation "${abl.label}" broke 0 phenomena!`,
      ).toBeGreaterThanOrEqual(1);
    }

    // 4. Verify core multi-phenomenon terms light up multiple phenomena cleanly
    expect(brokenByAblation.igWeight.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.igWeight).toContain("hierarchy_insulation");
    expect(brokenByAblation.eOut.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.eOut).toContain("plurality_2d");
    expect(brokenByAblation.eOut).toContain("binary_tribes");
    expect(brokenByAblation.gBinary).toContain("binary_tribes");
    expect(brokenByAblation.kRing.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.velAlign).toContain("living_flock");
    expect(brokenByAblation.piConformity).toContain("mask_snap_excomm");
    expect(brokenByAblation.vitality).toContain("vitality_breakout");

    // 5. Guarantee exported LEVEL_1B_LOO_MATRIX in formulaLedger.ts stays 100% synchronized with live engine telemetry
    expect(LEVEL_1B_LOO_MATRIX).toHaveLength(ABLATIONS.length);
    for (const row of LEVEL_1B_LOO_MATRIX) {
      expect(
        brokenByAblation[row.id],
        `Ledger LOO matrix drift detected on "${row.id}"`,
      ).toBeDefined();
      expect([...brokenByAblation[row.id]].sort()).toEqual([...row.brokenPhenomena].sort());
    }
  }, 15_000);
});
