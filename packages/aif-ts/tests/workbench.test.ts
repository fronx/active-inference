import { describe, expect, it } from "vitest";
import { CompositeFreeEnergy, defineEnergyTerm } from "../src/dsl/energy.js";
import { logPrec } from "../src/dsl/population.js";
import { ContinuousSystem } from "../src/dsl/system.js";
import { runAblationMatrix } from "../src/workbench/ablation.js";
import {
  assertBistable,
  assertDiagnosticsOk,
  assertSharedPhysics,
  diagnoseContinuousModel,
} from "../src/workbench/diagnostics.js";
import { FormulaLedger, scoreMilestone, type MilestoneRecord } from "../src/workbench/ledger.js";
import {
  TwoStrokeRatchet,
  checkLedgerRatchet,
  checkStrokeRatchet,
} from "../src/workbench/ratchet.js";
import { hysteresisSweep, sweep1D } from "../src/workbench/sweeps.js";
import { flatVectorAccessors, verifyGradients } from "../src/workbench/verifyGradients.js";

describe("Workbench: verifyGradients", () => {
  it("passes on exact analytical gradients and isolates offending terms on broken gradients", () => {
    const goodTerm = defineEnergyTerm<Float64Array, undefined>({
      id: "good_quad",
      label: "Good Quadratic",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * (x0^2 + 3*x1^2)",
      eval: (s) => 0.5 * (s[0]! * s[0]! + 3 * s[1]! * s[1]!),
      grad: (s, _c, out) => {
        out[0] = out[0]! + s[0]!;
        out[1] = out[1]! + 3 * s[1]!;
      },
    });

    const brokenTerm = defineEnergyTerm<Float64Array, undefined>({
      id: "broken_cubic",
      label: "Broken Cubic (wrong coefficient)",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * x0^4 + x0 * x1",
      eval: (s) => 0.25 * s[0]! ** 4 + s[0]! * s[1]!,
      grad: (s, _c, out) => {
        out[0] = out[0]! + s[0]! ** 3 + s[1]!;
        // Deliberately wrong sign on d/dx1 (should be +s[0])
        out[1] = out[1]! - s[0]!;
      },
    });

    const state = Float64Array.from([0.8, -0.4]);
    const origCopy = Float64Array.from(state);

    // Positive: goodTerm alone passes tightly
    const goodReport = verifyGradients({
      energy: new CompositeFreeEnergy([goodTerm]),
      state,
      ctx: undefined,
      createGrad: () => new Float64Array(2),
      accessors: flatVectorAccessors(2, ["x0", "x1"]),
      tol: 1e-8,
    });
    expect(goodReport.ok).toBe(true);
    expect(goodReport.maxAbsErr).toBeLessThan(1e-8);

    // Negative: composite with brokenTerm fails AND checkPerTerm isolates exact culprit
    const badReport = verifyGradients({
      energy: new CompositeFreeEnergy([goodTerm, brokenTerm]),
      state,
      ctx: undefined,
      createGrad: () => new Float64Array(2),
      accessors: flatVectorAccessors(2, ["x0", "x1"]),
      tol: 1e-6,
      checkPerTerm: true,
    });
    expect(badReport.ok).toBe(false);
    expect(badReport.worstCoord).toBe("x1");
    expect(badReport.maxAbsErr).toBeCloseTo(1.6, 5);
    expect(badReport.termReports).toHaveLength(2);
    expect(badReport.termReports![0]!.termId).toBe("good_quad");
    expect(badReport.termReports![0]!.ok).toBe(true);
    expect(badReport.termReports![1]!.termId).toBe("broken_cubic");
    expect(badReport.termReports![1]!.ok).toBe(false);

    // State must be restored cleanly after perturbations
    expect(state[0]).toBe(origCopy[0]);
    expect(state[1]).toBe(origCopy[1]);
  });

  it("catches NaN / non-finite analytical gradients", () => {
    const report = verifyGradients({
      energy: {
        eval: (s: Float64Array) => s[0]! * s[0]!,
        grad: (_s: Float64Array, _c: undefined, out: Float64Array) => {
          out[0] = Number.NaN;
        },
      },
      state: Float64Array.from([1.0]),
      ctx: undefined,
      createGrad: () => new Float64Array(1),
      accessors: flatVectorAccessors(1, ["x0"]),
    });
    expect(report.ok).toBe(false);
    expect(report.coords[0]!.passed).toBe(false);
  });
});

describe("Workbench: FormulaLedger & Two-Stroke Ratchet", () => {
  const mkBaseComposite = () =>
    new CompositeFreeEnergy([
      defineEnergyTerm<Float64Array, undefined>({
        id: "t0_like",
        label: "World Likelihood",
        provenance: "T0_PURE_AIF",
        dof: 0,
        equation: "0.5 * x^2",
        eval: (s) => 0.5 * s[0]! * s[0]!,
        grad: (s, _c, o) => {
          o[0] = o[0]! + s[0]!;
        },
      }),
      defineEnergyTerm<Float64Array, undefined>({
        id: "t2_ring",
        label: "Conviction Ring",
        provenance: "T2_REGIME_PRIOR",
        dof: 2,
        equation: "0.25 * (x^2 - r^2)^2",
        eval: (s) => 0.25 * (s[0]! * s[0]! - 0.64) ** 2,
        grad: (s, _c, o) => {
          o[0] = o[0]! + (s[0]! * s[0]! - 0.64) * s[0]!;
        },
      }),
    ]);

  it("auto-consumes CompositeFreeEnergy.describeProvenance() and approves valid EXPLORE -> REDUCE -> REDUCE sequences", () => {
    const ledger = new FormulaLedger("test_lineage");

    const m0Energy = mkBaseComposite();
    const { score: s0 } = ledger.recordFromComposite(m0Energy, {
      id: "m0_baseline",
      label: "Baseline",
      phase: "BASELINE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["p1_consensus"],
    });
    expect(s0.graftDebtScore).toBe(0);
    expect(s0.counts.T0_PURE_AIF).toBe(1);
    expect(s0.counts.T2_REGIME_PRIOR).toBe(1);

    // EXPLORE adds a T3 graft term to unlock a genuinely new phenomenon p2_breakout
    const m1Energy = mkBaseComposite().addTerm({
      id: "t3_temp_graft",
      label: "Temporary Heuristic",
      provenance: "T3_GRAFT_DEBT",
      dof: 4,
      equation: "heuristic_push(x)",
      exactGrad: false,
      eval: () => 0,
      grad: () => {},
    });
    const { score: s1 } = ledger.recordFromComposite(m1Energy, {
      id: "m1_explore",
      label: "Explore Breakout",
      phase: "EXPLORE",
      maxGradErr: null,
      verifiedPhenomena: ["p1_consensus", "p2_breakout"],
    });
    expect(s1.graftDebtScore).toBe(5.0); // 1*3 + 4*0.5

    // REDUCE replaces the T3 graft with pure T0 physics, preserves p1 & p2, achieves < 1e-6 grad
    const m2Energy = mkBaseComposite().addTerm({
      id: "t0_empowerment",
      label: "Exact Empowerment Term",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * (E_pref - E)^2",
      eval: (s) => 0.5 * s[0]! * s[0]!,
      grad: (s, _c, o) => {
        o[0] = o[0]! + s[0]!;
      },
    });
    const { score: s2 } = ledger.recordFromComposite(m2Energy, {
      id: "m2_reduce_zero_debt",
      label: "Reduce to Zero Debt",
      phase: "REDUCE",
      maxGradErr: 3.2e-10,
      verifiedPhenomena: ["p1_consensus", "p2_breakout"],
    });
    expect(s2.graftDebtScore).toBe(0);

    // Second REDUCE at zero debt cuts effectiveComplexity by removing the T2 ring prior
    const m3Energy = m2Energy.without("t2_ring");
    ledger.recordFromComposite(m3Energy, {
      id: "m3_reduce_complexity",
      label: "Reduce Zero-Debt Complexity",
      phase: "REDUCE",
      maxGradErr: 1.1e-10,
      verifiedPhenomena: ["p1_consensus", "p2_breakout"],
    });

    const report = checkLedgerRatchet(ledger, { maxExploreGraftDebt: 10.0 });
    expect(report.ok).toBe(true);
    expect(report.violations).toEqual([]);
    const ratchet = new TwoStrokeRatchet({ maxExploreGraftDebt: 10.0 });
    expect(ratchet.assertLedger(ledger).ok).toBe(true);
    expect(ledger.toMarkdownTable()).toContain("m2_reduce_zero_debt");
  });

  it("catches every Two-Stroke Ratchet violation (negative tests)", () => {
    const base: MilestoneRecord = {
      id: "b0",
      label: "Baseline",
      phase: "BASELINE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["p1", "p2"],
      terms: [
        {
          id: "t0",
          label: "VFE",
          equation: "F0",
          provenance: "T0_PURE_AIF",
          dof: 0,
          exactGrad: true,
        },
      ],
    };

    const exploreWithDebt: MilestoneRecord = {
      id: "e1",
      label: "Explore 1",
      phase: "EXPLORE",
      maxGradErr: null,
      verifiedPhenomena: ["p1", "p2", "p3"],
      terms: [
        ...base.terms,
        {
          id: "t3",
          label: "Graft",
          equation: "h",
          provenance: "T3_GRAFT_DEBT",
          dof: 2,
          exactGrad: false,
        },
      ],
    };

    // 1. Consecutive EXPLORE -> EXPLORE with unresolved T3 debt
    const explore2: MilestoneRecord = {
      ...exploreWithDebt,
      id: "e2",
      verifiedPhenomena: ["p1", "p2", "p3", "p4"],
    };
    const rConsec = checkStrokeRatchet(exploreWithDebt, explore2);
    expect(rConsec.ok).toBe(false);
    expect(rConsec.violations.some((v) => v.includes("Consecutive EXPLORE"))).toBe(true);

    // 2. EXPLORE adds T3 debt without unlocking any new phenomenon
    const pointlessExplore: MilestoneRecord = {
      ...exploreWithDebt,
      id: "e_bad",
      verifiedPhenomena: ["p1", "p2"],
    };
    const rPointless = checkStrokeRatchet(base, pointlessExplore);
    expect(rPointless.ok).toBe(false);
    expect(rPointless.violations.some((v) => v.includes("without unlocking new"))).toBe(true);

    // 3. REDUCE fails to decrease debt, drops a phenomenon, AND breaks gradient contract
    const badReduce: MilestoneRecord = {
      ...exploreWithDebt,
      id: "r_bad",
      phase: "REDUCE",
      maxGradErr: 5e-4,
      verifiedPhenomena: ["p1", "p3"], // silently dropped p2!
    };
    const rBadReduce = checkStrokeRatchet(exploreWithDebt, badReduce);
    expect(rBadReduce.ok).toBe(false);
    expect(rBadReduce.violations.length).toBeGreaterThanOrEqual(3);
    expect(rBadReduce.violations.some((v) => v.includes("failed to reduce graftDebtScore"))).toBe(true);
    expect(rBadReduce.violations.some((v) => v.includes("regressed previously verified"))).toBe(true);
    expect(rBadReduce.violations.some((v) => v.includes("exact-gradient contract"))).toBe(true);

    // 4. Graft-debt ceiling breach on EXPLORE (and TwoStrokeRatchet.assert throws)
    const rCeil = checkStrokeRatchet(base, exploreWithDebt, { maxExploreGraftDebt: 2.0 });
    expect(rCeil.ok).toBe(false);
    expect(rCeil.violations.some((v) => v.includes("exceeds graft-debt ceiling"))).toBe(true);
    expect(() =>
      new TwoStrokeRatchet({ maxExploreGraftDebt: 2.0 }).assert(base, exploreWithDebt),
    ).toThrow(/TwoStrokeRatchet violation/);

    expect(scoreMilestone(exploreWithDebt).graftDebtScore).toBe(4.0);
  });
});

describe("Workbench: runAblationMatrix", () => {
  it("distinguishes causally necessary terms, redundant grafts, and harmful grafts", () => {
    const noop = { eval: () => 0, grad: () => {} };
    const energy = new CompositeFreeEnergy<Float64Array, undefined>([
      {
        id: "term_consensus",
        label: "Social BMS",
        provenance: "T0_PURE_AIF",
        dof: 0,
        equation: "F_bms",
        ...noop,
      },
      {
        id: "term_ring",
        label: "Conviction Ring",
        provenance: "T2_REGIME_PRIOR",
        dof: 1,
        equation: "F_ring",
        ...noop,
      },
      {
        id: "term_redundant_graft",
        label: "Unused T3 Dial",
        provenance: "T3_GRAFT_DEBT",
        dof: 3,
        equation: "g_unused",
        ...noop,
      },
      {
        id: "term_harmful_graft",
        label: "Interfering T3 Hack",
        provenance: "T3_GRAFT_DEBT",
        dof: 2,
        equation: "g_bad",
        ...noop,
      },
    ]);

    const matrix = runAblationMatrix({
      energy,
      probes: [
        {
          id: "probe_consensus",
          run: (disabled) => !disabled.has("term_consensus"),
        },
        {
          id: "probe_vivid",
          run: (disabled) => !disabled.has("term_ring"),
        },
        {
          id: "probe_unblocked_by_removal",
          // Fails at baseline while term_harmful_graft is active; rescued when ablated!
          run: (disabled) => disabled.has("term_harmful_graft"),
        },
      ],
    });

    expect(matrix.allBaselinePassed).toBe(false);
    expect(matrix.necessaryTerms).toEqual(["term_consensus", "term_ring"]);
    expect(matrix.redundantTerms).toEqual(["term_redundant_graft", "term_harmful_graft"]);

    const harmfulRow = matrix.rows.find((r) => r.termId === "term_harmful_graft")!;
    expect(harmfulRow.rescuedProbes).toEqual(["probe_unblocked_by_removal"]);
    expect(matrix.toMarkdownTable()).toContain("BREAKS");
    expect(matrix.toMarkdownTable()).toContain("RESCUES");
  });
});

describe("Workbench: sweep1D & hysteresisSweep", () => {
  // Simple overdamped double-well flow: dx/dt = x - x^3 + h (bistable for |h| < 2/(3*sqrt(3)) ~= 0.385)
  function relaxDoubleWell(x0: number, h: number): number {
    let x = x0;
    for (let k = 0; k < 250; k++) {
      x += 0.04 * (x - x * x * x + h);
    }
    return x;
  }

  it("maps 1D parameter sweeps and detects genuine two-branch bistability windows", () => {
    const grid = [-0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6];

    const sw = sweep1D({
      paramName: "bias_h",
      values: grid,
      run: (h) => relaxDoubleWell(1.0, h),
      extractMetrics: (xEnd) => ({ xEnd }),
    });
    expect(sw.values).toEqual(grid);
    expect(sw.metrics.xEnd![0]!).toBeLessThan(-0.8);
    expect(sw.metrics.xEnd![6]!).toBeGreaterThan(0.8);

    const hyst = hysteresisSweep({
      paramName: "bias_h",
      values: grid,
      branchALabel: "Start High (+1)",
      branchBLabel: "Start Low (-1)",
      gapMetric: "xEnd",
      bistableThreshold: 0.5,
      runBranchA: (h) => relaxDoubleWell(1.0, h),
      runBranchB: (h) => relaxDoubleWell(-1.0, h),
      extractMetrics: (xEnd) => ({ xEnd }),
    });
    // Interior points [-0.3, -0.15, 0.0, 0.15, 0.3] should be bistable; outer +/-0.6 monostable
    expect(hyst.bistableIndices).toEqual([1, 2, 3, 4, 5]);
    expect(hyst.bistableRange).toEqual([-0.3, 0.3]);

    // Negative test: single-well linear relaxation dx/dt = -x + h has ZERO bistability
    const mono = hysteresisSweep({
      paramName: "bias_h",
      values: grid,
      gapMetric: "xEnd",
      bistableThreshold: 0.2,
      runBranchA: (h) => h,
      runBranchB: (h) => h,
      extractMetrics: (xEnd) => ({ xEnd }),
    });
    expect(mono.bistableIndices).toEqual([]);
    expect(mono.bistableRange).toBeNull();

    // Behavioral contract assertions
    expect(() => assertBistable(hyst, { minGap: 0.5, minPoints: 3 })).not.toThrow();
    expect(() => assertBistable(mono, { minGap: 0.2, minPoints: 1 })).toThrow(/Expected at least/);
  });
});

describe("Workbench: diagnostics & shared-physics guardrails", () => {
  it("passes clean motor-reflex models and catches R_MASKS_ORDER1_ACTION, MOTOR_DAMPING_SIGN_RISK, INITIAL_NONFINITE, and broken shared physics", () => {
    // 1. Clean model passes diagnostics
    const cleanSys = new ContinuousSystem("clean_reflex")
      .belief("b", { initial: 0 })
      .action("a", { initial: 0 })
      .channel("y", {
        observe: (ctx) => ctx.a.a as number,
        expect: (ctx) => ctx.b.b as number,
        controlledBy: "a",
        actionPrecision: logPrec(3.0),
      });
    const cleanModel = cleanSys.compile({ timesteps: 12 });
    const cleanReport = assertDiagnosticsOk(cleanModel);
    expect(cleanReport.ok).toBe(true);
    expect(cleanReport.checks.reachableActionGroups).toBe(1);

    // 2. Negative: R masks out pure dynamics-driven action (df/da != 0, dg/da == 0 with R != null)
    const maskedSys = new ContinuousSystem("masked_order1", {
      useRestrictionMatrix: true,
    })
      .state("x", {
        initial: 0,
        processDynamics: (ctx) => (ctx.a.drive as number) - (ctx.x.x as number) / 16.0,
        modelDynamics: (ctx) => (ctx.b.target as number) - (ctx.x.x as number),
      })
      .belief("target", { initial: 0 })
      .action("drive", { initial: 0 })
      .channel("pos", {
        observe: (ctx) => ctx.x.x as number,
        expect: (ctx) => ctx.x.x as number,
        controlledBy: "drive",
        actionPrecision: logPrec(3.0),
      });
    const maskedReport = diagnoseContinuousModel(maskedSys.compile({ timesteps: 12 }));
    expect(maskedReport.ok).toBe(false);
    expect(maskedReport.issues.some((i) => i.code === "R_MASKS_ORDER1_ACTION")).toBe(true);
    expect(() => assertDiagnosticsOk(maskedSys.compile({ timesteps: 12 }))).toThrow(
      /R_MASKS_ORDER1_ACTION/,
    );

    // 3. Negative: strong motor damping without R triggers MOTOR_DAMPING_SIGN_RISK warning
    const dampedSys = new ContinuousSystem("overdamped_motor", {
      useRestrictionMatrix: false,
      options: { d: 2, n: 3, s: 1.0 },
    })
      .state("x", {
        initial: 0,
        processDynamics: (ctx) => (ctx.a.drive as number) - 2.0 * (ctx.x.x as number),
        modelDynamics: (ctx) => (ctx.b.target as number) - (ctx.x.x as number),
      })
      .belief("target", { initial: 0 })
      .action("drive", { initial: 0 })
      .channel("pos", {
        observe: (ctx) => ctx.x.x as number,
        expect: (ctx) => ctx.x.x as number,
        actionPrecision: logPrec(3.0),
      });
    const dampedReport = diagnoseContinuousModel(dampedSys.compile({ timesteps: 12 }));
    expect(dampedReport.issues.some((i) => i.code === "MOTOR_DAMPING_SIGN_RISK")).toBe(true);

    // 4. Negative: non-finite initial evaluation triggers INITIAL_NONFINITE error
    const nanSys = new ContinuousSystem("nan_init")
      .belief("b", { initial: 0 })
      .action("a", { initial: 0 })
      .channel("y", {
        observe: () => Number.NaN,
        expect: (ctx) => ctx.b.b as number,
      });
    const nanReport = diagnoseContinuousModel(nanSys.compile({ timesteps: 8 }));
    expect(nanReport.ok).toBe(false);
    expect(nanReport.issues.some((i) => i.code === "INITIAL_NONFINITE")).toBe(true);

    // 5. Negative: assertSharedPhysics catches world-intervention split
    const splitSys = new ContinuousSystem<{ k: number }>("split", { params: { k: 1 } })
      .belief("b", { initial: 0 })
      .action("a", { initial: 0 })
      .channel("y", {
        observe: (ctx) => ctx.params.k * (ctx.a.a as number),
        expect: (ctx) => ctx.b.b as number,
      });
    const mA = splitSys.compile({ timesteps: 8 });
    const mB = splitSys.compile({
      timesteps: 8,
      intervention: { worldParams: { k: 2 } },
    });
    expect(() => assertSharedPhysics({ a: mA, b: mB })).toThrow(/different processParams/);
    expect(() => assertSharedPhysics({ b: mB })).toThrow(/breaks strict shared physics/);
  });
});
