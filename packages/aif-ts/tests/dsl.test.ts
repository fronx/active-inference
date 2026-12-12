import { describe, expect, it } from "vitest";
import {
  CompositeFreeEnergy,
  createAutodiffEnergyTerm,
  defineEnergyTerm,
} from "../src/dsl/energy.js";
import { SpatialGridField } from "../src/dsl/field.js";
import {
  CouplingChannel,
  bayesianInfoGain2D,
  bernoulliKLProb,
  dBernoulliKLProbDw,
} from "../src/dsl/blanket.js";
import { ContinuousSystem } from "../src/dsl/system.js";
import { solve } from "../src/core/runner.js";
import { assertSharedPhysics } from "../src/workbench/diagnostics.js";
import {
  ConstantSignal,
  CustomSignal,
  GaussianPulses,
  Population,
  SigmoidStep,
  byRole,
  invSigmoid,
  invSoftplus,
  leaveOneOutMean,
  logPrec,
  resolveVector,
  sigmoid,
  softplus,
  weightedMean,
  weightedRmsSpread,
} from "../src/dsl/population.js";
import { flatVectorAccessors, verifyGradients } from "../src/workbench/verifyGradients.js";

describe("DSL: CompositeFreeEnergy & EnergyTerm", () => {
  it("composes terms, evaluates breakdowns, disables non-destructively, and emits live provenance", () => {
    const quadTerm = defineEnergyTerm<Float64Array, { target: number; prec: number }>({
      id: "obs_likelihood",
      label: "Gaussian Observation Likelihood",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * pi * ((x0 - target)^2 + x1^2)",
      eval(s, ctx) {
        const d0 = s[0]! - ctx.target;
        const d1 = s[1]!;
        return 0.5 * ctx.prec * (d0 * d0 + d1 * d1);
      },
      grad(s, ctx, out) {
        out[0] = out[0]! + ctx.prec * (s[0]! - ctx.target);
        out[1] = out[1]! + ctx.prec * s[1]!;
      },
    });

    const ringTerm = defineEnergyTerm<Float64Array, { target: number; prec: number }>({
      id: "ring_prior",
      label: "Isotropic Conviction Ring Prior",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * (x0^2 + x1^2 - 0.64)^2",
      eval(s) {
        const diff = s[0]! * s[0]! + s[1]! * s[1]! - 0.64;
        return 0.25 * diff * diff;
      },
      grad(s, _ctx, out) {
        const diff = s[0]! * s[0]! + s[1]! * s[1]! - 0.64;
        out[0] = out[0]! + diff * s[0]!;
        out[1] = out[1]! + diff * s[1]!;
      },
    });

    const composite = new CompositeFreeEnergy([quadTerm, ringTerm], [], {
      id: "test_vfe",
      label: "Test VFE",
    });

    const state = Float64Array.from([0.4, -0.3]);
    const ctx = { target: 0.9, prec: 2.5 };

    const breakdown = composite.evalBreakdown(state, ctx);
    expect(breakdown.total).toBeCloseTo(
      breakdown.byTerm.obs_likelihood! + breakdown.byTerm.ring_prior!,
      12,
    );
    expect(breakdown.byTier.T0_PURE_AIF).toBeCloseTo(breakdown.byTerm.obs_likelihood!, 12);
    expect(breakdown.byTier.T2_REGIME_PRIOR).toBeCloseTo(breakdown.byTerm.ring_prior!, 12);
    expect(composite.hasGraftDebt()).toBe(false);

    // Non-destructive LOO view
    const ablated = composite.without("ring_prior");
    expect(ablated.eval(state, ctx)).toBeCloseTo(breakdown.byTerm.obs_likelihood!, 12);
    expect(composite.isDisabled("ring_prior")).toBe(false);
    expect(ablated.describeProvenance().map((d) => d.id)).toEqual(["obs_likelihood"]);
    expect(composite.describeProvenance().map((d) => d.id)).toEqual([
      "obs_likelihood",
      "ring_prior",
    ]);

    // Pure-UI inspection payload: per-term energy + isolated analytical gradients
    const uiReport = composite.evalTermBreakdown(state, ctx, {
      createGrad: () => new Float64Array(2),
    });
    expect(uiReport.compositeId).toBe("test_vfe");
    expect(uiReport.activeCount).toBe(2);
    expect(uiReport.disabledCount).toBe(0);
    expect(uiReport.hasGraftDebt).toBe(false);
    expect(uiReport.totalEnergy).toBeCloseTo(breakdown.total, 12);
    const totalGrad = composite.grad(state, ctx, new Float64Array(2));
    const sumG0 = uiReport.terms.reduce((acc, t) => acc + (t.grad?.[0] ?? 0), 0);
    const sumG1 = uiReport.terms.reduce((acc, t) => acc + (t.grad?.[1] ?? 0), 0);
    expect(sumG0).toBeCloseTo(totalGrad[0]!, 12);
    expect(sumG1).toBeCloseTo(totalGrad[1]!, 12);

    const uiAblated = composite.evalTermBreakdown(state, ctx, {
      disabled: ["ring_prior"],
    });
    expect(uiAblated.activeCount).toBe(1);
    expect(uiAblated.disabledCount).toBe(1);
    expect(uiAblated.terms.find((t) => t.id === "ring_prior")?.enabled).toBe(false);
    expect(uiAblated.terms.find((t) => t.id === "ring_prior")?.energy).toBe(0);

    // Exact analytical gradient verification
    const report = verifyGradients({
      energy: composite,
      state,
      ctx,
      createGrad: () => new Float64Array(2),
      accessors: flatVectorAccessors(2, ["x0", "x1"]),
      tol: 1e-8,
      checkPerTerm: true,
    });
    expect(report.ok).toBe(true);
    expect(report.maxAbsErr).toBeLessThan(1e-8);
  });

  it("supports exact reverse-mode autodiff EnergyTerms via Tape/Var", () => {
    const adTerm = createAutodiffEnergyTerm<{ target: number }>({
      id: "ad_welsch_kl",
      label: "Autodiff Welsch + Ring + Bernoulli KL Term",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "welsch(0.5*(x0 - target)^2) + 0.25*(x0^2 + x1^2 - 0.5)^2 + KL(x2 || sig(0.3))",
      build(x, ctx, tape) {
        const err = x[0]!.sub(ctx.target).sq().mul(0.5);
        const welsch = err.welsch();
        const ring = x[0]!.sq().add(x[1]!.sq()).sub(0.5).sq().mul(0.25);
        const kl = tape.bernoulliKL(x[2]!, 0.3);
        return welsch.add(ring).add(kl);
      },
    });

    const composite = new CompositeFreeEnergy([adTerm]);
    const state = Float64Array.from([0.65, -0.42, 0.38]);
    const report = verifyGradients({
      energy: composite,
      state,
      ctx: { target: -0.2 },
      createGrad: () => new Float64Array(3),
      accessors: flatVectorAccessors(3, ["x0", "x1", "w"]),
      tol: 1e-8,
    });
    expect(report.ok).toBe(true);
    expect(report.maxAbsErr).toBeLessThan(1e-8);
  });

  it("rejects duplicate term IDs and negative DoF, and flags T3_GRAFT_DEBT", () => {
    const base = defineEnergyTerm<Float64Array, undefined>({
      id: "dup",
      label: "T0",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "x0^2",
      eval: (s) => s[0]! * s[0]!,
      grad: (s, _c, out) => {
        out[0] = out[0]! + 2 * s[0]!;
      },
    });
    const composite = new CompositeFreeEnergy([base]);
    expect(() => composite.addTerm(base)).toThrow(/Duplicate term id/);
    expect(() =>
      composite.addTerm({ ...base, id: "bad_dof", dof: -1 }),
    ).toThrow(/invalid dof/);

    composite.addTerm({
      ...base,
      id: "graft",
      provenance: "T3_GRAFT_DEBT",
      dof: 4,
    });
    expect(composite.hasGraftDebt()).toBe(true);
    expect(composite.graftDebtTerms().map((t) => t.id)).toEqual(["graft"]);
  });
});

describe("DSL: SpatialGridField (T1 linear mutable world PDE)", () => {
  it("relaxes exponentially toward exact linear equilibrium and provides < 1e-9 exact gradients", () => {
    const field = new SpatialGridField({
      gridN: 10,
      halfExtent: 1.0,
      worldRadius: 0.3,
      lambdaBase: 0.75,
      envBaselineFn: () => [0.2, -0.1] as const,
    });

    // Step with a stationary source at (0, 0) enacting s = (-0.8, 0.7)
    const src = [{ x: 0, y: 0, sx: -0.8, sy: 0.7, couplingWeight: 2.25 }];
    for (let k = 0; k < 200; k++) {
      field.step(0.05, src);
    }

    // Check cell closest to origin against analytical steady-state z* = (lam*env + c*s)/(lam + c)
    let bestG = 0;
    let bestD2 = Infinity;
    for (let g = 0; g < field.cellCount; g++) {
      const d2 = field.cellX[g]! ** 2 + field.cellY[g]! ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestG = g;
      }
    }
    const c = 2.25 * field.kernelAt(0, 0, bestG);
    const lam = field.lambda[bestG]!;
    const expectedZx = (lam * 0.2 + c * -0.8) / (lam + c);
    const expectedZy = (lam * -0.1 + c * 0.7) / (lam + c);
    expect(field.zx[bestG]!).toBeCloseTo(expectedZx, 6);
    expect(field.zy[bestG]!).toBeCloseTo(expectedZy, 6);

    // Verify worldErrorAndGrad exact derivatives against central FD
    const state = Float64Array.from([0.18, -0.22, 0.55, -0.35]); // [x, y, bx, by]
    const report = verifyGradients({
      energy: {
        eval: (s) => field.worldErrorAndGrad(s[0]!, s[1]!, s[2]!, s[3]!).weightedSqErr,
        grad: (s, _c, out) => {
          const r = field.worldErrorAndGrad(s[0]!, s[1]!, s[2]!, s[3]!);
          out[0] = out[0]! + r.dErrDx;
          out[1] = out[1]! + r.dErrDy;
          out[2] = out[2]! + r.dErrDbx;
          out[3] = out[3]! + r.dErrDby;
        },
      },
      state,
      ctx: undefined,
      createGrad: () => new Float64Array(4),
      accessors: flatVectorAccessors(4, ["x", "y", "bx", "by"]),
      tol: 1e-9,
    });
    expect(report.ok).toBe(true);
    expect(report.maxAbsErr).toBeLessThan(1e-9);

    const prov = field.describeProvenance();
    expect(prov.provenance).toBe("T1_WORLD_PHYSICS");
    expect(prov.dof).toBe(0);
  });
});

describe("DSL: CouplingChannel (Markov-blanket trust & commCut)", () => {
  it("computes asymmetric IG_2D trust priors, exact Bernoulli KL derivatives, and enforces commCut", () => {
    const ch = new CouplingChannel({
      nAgents: 4,
      senseRadius: 0.5,
      priorLogitBias: -0.1,
      igWeight: 1.0,
      sigmaSoc2: 0.2,
    });

    // Uncertain agent (sigma2 = 0.8) gains more info from certain peer (sigma2 = 0.05) than vice versa
    const igLowToHigh = bayesianInfoGain2D(0.8, 0.05, 0.2);
    const igHighToLow = bayesianInfoGain2D(0.05, 0.8, 0.2);
    expect(igLowToHigh).toBeGreaterThan(igHighToLow * 3);
    expect(ch.priorProb(0.8, 0.05)).toBeGreaterThan(ch.priorProb(0.05, 0.8));

    // Exact Bernoulli KL derivative check via FD
    const p = 0.72;
    const state = Float64Array.from([0.33]);
    const klCheck = verifyGradients({
      energy: {
        eval: (s) => bernoulliKLProb(s[0]!, p),
        grad: (s, _c, out) => {
          out[0] = out[0]! + dBernoulliKLProbDw(s[0]!, p);
        },
      },
      state,
      ctx: undefined,
      createGrad: () => new Float64Array(1),
      accessors: flatVectorAccessors(1, ["w"]),
      tol: 1e-9,
    });
    expect(klCheck.ok).toBe(true);

    // Mutual othering metric
    ch.setWeight(0, 1, 0.9);
    ch.setWeight(1, 0, 0.9);
    ch.setWeight(2, 3, 0.85);
    ch.setWeight(3, 2, 0.85);
    ch.setWeight(0, 2, 0.08);
    ch.setWeight(0, 3, 0.08);
    ch.setWeight(1, 2, 0.08);
    ch.setWeight(1, 3, 0.08);
    ch.setWeight(2, 0, 0.08);
    ch.setWeight(2, 1, 0.08);
    ch.setWeight(3, 0, 0.08);
    ch.setWeight(3, 1, 0.08);
    const othering = ch.mutualOthering([0, 0, 1, 1]);
    expect(othering.meanWithinTrust).toBeGreaterThan(0.8);
    expect(othering.meanCrossTrust).toBeLessThan(0.1);
    expect(othering.mutualOtheringIndex).toBeGreaterThan(0.7);

    // Atlas Tile 01 commCut severs all inter-agent trust cleanly
    ch.setCommCut(true);
    expect(ch.meanTrust()).toBe(0);
    expect(ch.effectiveWeight(0, 1)).toBe(0);
    ch.stepTrustFromGrad(0, Float64Array.from([0, -10, -10, -10]), 0.1, 2.0);
    expect(ch.effectiveWeight(0, 1)).toBe(0);
  });
});

describe("DSL: Population, Signals & Topology Helpers", () => {
  it("resolves role vectors, smooth signals, and collective statistics accurately", () => {
    const pop = new Population(5, {
      leader: 0,
      followers: { start: 1, end: 5 },
      pair: [1, 3],
    });
    const prec = resolveVector(byRole(logPrec(1.0), { leader: logPrec(3.0) }), 5, {
      population: pop,
    });
    expect(prec[0]!).toBeCloseTo(Math.exp(3.0), 10);
    expect(prec[2]!).toBeCloseTo(Math.exp(1.0), 10);

    expect(invSigmoid(sigmoid(0.75))).toBeCloseTo(0.75, 6);
    expect(invSoftplus(softplus(0.6, 4.0), 4.0)).toBeCloseTo(0.6, 6);

    const vals = Float64Array.from([1.0, 2.0, 3.0]);
    const w = Float64Array.from([1.0, 1.0, 2.0]);
    expect(weightedMean(vals, w, 0)).toBeCloseTo(2.25, 10);
    const loo = leaveOneOutMean(vals, w, 0);
    expect(loo[0]!).toBeCloseTo((2 + 6) / 3, 10);
    expect(weightedRmsSpread(vals, w, 1e-6, 0)).toBeGreaterThan(0.7);

    const sig = new ConstantSignal(0.5)
      .add(new SigmoidStep(1.0, { onset: 0.5, steepness: 12 }))
      .mul(new GaussianPulses({ centers: [0.5], amplitude: 1.0, width: 0.2, baseline: 0.5 }));
    const samples = sig.evaluate(11);
    expect(samples.length).toBe(11);
    expect(samples[5]!).toBeGreaterThan(samples[0]!);

    const custom = new CustomSignal((g) => g.map((t) => 2 * t), "ramp");
    expect(custom.evaluate(5)[4]!).toBeCloseTo(2.0, 10);
  });
});

describe("DSL: ContinuousSystem, Regimes, Interventions & Gated Channels", () => {
  it("compiles shared-physics regimes with restriction matrix R, gated channels, and solves via ADEM", () => {
    const sys = new ContinuousSystem<{ gain: number }>("tracking_demo", {
      params: { gain: 1.0 },
      options: { d: 1, n: 2, s: 1.0 },
    })
      .exogenous("target", new SigmoidStep(1.0, { onset: 0.2, steepness: 10.0 }))
      .state("gate", {
        initial: 1.0,
        processDynamics: 0.0,
        modelDynamics: 0.0,
        statePrecision: logPrec(4.0),
      })
      .belief("belief", {
        initial: 0.0,
        prior: 0.0,
        priorPrecision: logPrec(-2.0),
      })
      .action("speak", { initial: 0.0 })
      .channel("gate_obs", {
        observe: (ctx) => ctx.x.gate as number,
        expect: (ctx) => ctx.x.gate as number,
        sensoryPrecision: logPrec(6.0),
      })
      .channel("world_obs", {
        observe: (ctx) => ctx.params.gain * (ctx.v.target as number),
        expect: (ctx) => ctx.b.belief as number,
        sensoryPrecision: logPrec(3.0),
        gate: "gate",
      })
      .channel("expr", {
        observe: (ctx) => ctx.a.speak as number,
        expect: (ctx) => ctx.b.belief as number,
        sensoryPrecision: logPrec(1.0),
        controlledBy: "speak",
        actionPrecision: logPrec(4.0),
      })
      .regime({
        name: "open",
        sensoryPrecisions: { world_obs: logPrec(4.0) },
      })
      .regime({
        name: "rigid",
        priorPrecisions: { belief: logPrec(5.0) },
        sensoryPrecisions: { world_obs: logPrec(0.0) },
      });

    const openModel = sys.compile({ regime: "open", timesteps: 32 });
    const rigidModel = sys.compile({ regime: "rigid", timesteps: 32 });

    // Strict shared-physics guarantee across regimes (identical closures & params)
    assertSharedPhysics({ open: openModel, rigid: rigidModel });
    expect(openModel.restrictionMatrix).not.toBeNull();
    expect(openModel.restrictionMatrix!.rows).toBe(3);
    expect(openModel.restrictionMatrix!.cols).toBe(1);
    expect(openModel.restrictionMatrix!.data[0]).toBe(0); // gate_obs not controlled by speak
    expect(openModel.restrictionMatrix!.data[1]).toBe(0); // world_obs not controlled by speak
    expect(openModel.restrictionMatrix!.data[2]).toBe(1); // expr controlled by speak

    const openRes = solve(openModel);
    const rigidRes = solve(rigidModel);
    const openBel = openRes.beliefs.belief as Float64Array;
    const rigidBel = rigidRes.beliefs.belief as Float64Array;
    const openSpeak = openRes.actions.speak as Float64Array;

    // Open regime tracks target ~1.0 and aligns speech with belief; rigid stays anchored near 0
    expect(openBel[openBel.length - 1]!).toBeGreaterThan(0.85);
    expect(openSpeak[openSpeak.length - 1]!).toBeGreaterThan(0.75);
    expect(Math.abs(rigidBel[rigidBel.length - 1]!)).toBeLessThan(0.15);

    // Intervention with worldParams cleanly splits G from M without mutating base system
    const shockModel = sys.compile({
      regime: "open",
      timesteps: 16,
      intervention: { name: "double_world", worldParams: { gain: 2.0 } },
    });
    expect((shockModel.processParams as { gain: number }).gain).toBe(2.0);
    expect((shockModel.modelParams as { gain: number }).gain).toBe(1.0);

    const anatomy = sys.describe();
    expect(anatomy.name).toBe("tracking_demo");
    expect((anatomy.channels as unknown[]).length).toBe(3);
  });
});
