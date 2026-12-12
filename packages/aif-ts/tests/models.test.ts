import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { solve } from "../src/core/runner.js";
import { MultiTrialResult, type SimulationResult } from "../src/core/types.js";
import type { Matrix } from "../src/math/linalg.js";
import {
  type PsychologyRegime,
  buildLegacyPsychologyModel,
  buildPsychologyModel,
  buildPsychologyTherapyModel,
  extractLegacyPsychologyTraces,
  extractPsychologyTraces,
} from "../src/models/psychology.js";
import {
  SocialFieldProto,
  runSocialFieldAblation,
} from "../src/models/socialFieldProto.js";
import { buildTMazeModel } from "../src/models/tmaze.js";
import type { ADEMResult } from "../src/solvers/adem.js";
import type { MDPResult } from "../src/solvers/mdpVbX.js";
import { assertDiagnosticsOk, assertSharedPhysics } from "../src/workbench/diagnostics.js";
import { FormulaLedger } from "../src/workbench/ledger.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURES_DIR = resolve(__dirname, "../fixtures");

function loadFixture<T>(filename: string): T {
  return JSON.parse(readFileSync(resolve(FIXTURES_DIR, filename), "utf8")) as T;
}

function assertMatrixAllClose(
  actual: Matrix,
  expected: readonly (readonly number[])[],
  rtol: number,
  atol: number,
  label: string,
): void {
  expect(actual.rows, `${label} rows`).toBe(expected.length);
  expect(actual.cols, `${label} cols`).toBe(expected[0]!.length);
  let maxErr = 0;
  for (let r = 0; r < actual.rows; r++) {
    for (let c = 0; c < actual.cols; c++) {
      const a = actual.data[r * actual.cols + c]!;
      const e = expected[r]![c]!;
      const err = Math.abs(a - e);
      if (err > maxErr) maxErr = err;
      const limit = atol + rtol * Math.abs(e);
      if (err > limit) {
        throw new Error(
          `${label}[${r},${c}] mismatch: actual=${a}, expected=${e}, err=${err} > limit=${limit}`,
        );
      }
    }
  }
}

function assertVecAllClose(
  actual: ArrayLike<number>,
  expected: readonly number[],
  rtol: number,
  atol: number,
  label: string,
): void {
  expect(actual.length, `${label} length`).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i]!;
    const e = expected[i]!;
    const err = Math.abs(a - e);
    const limit = atol + rtol * Math.abs(e);
    if (err > limit) {
      throw new Error(
        `${label}[${i}] mismatch: actual=${a}, expected=${e}, err=${err} > limit=${limit}`,
      );
    }
  }
}

function mean(arr: ArrayLike<number>, start = 0, end = arr.length): number {
  let s = 0;
  for (let i = start; i < end; i++) s += arr[i]!;
  return s / Math.max(1, end - start);
}

function sum(arr: ArrayLike<number>, start = 0, end = arr.length): number {
  let s = 0;
  for (let i = start; i < end; i++) s += arr[i]!;
  return s;
}

function maxVal(arr: ArrayLike<number>): number {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i]! > m) m = arr[i]!;
  return m;
}

function minVal(arr: ArrayLike<number>): number {
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i]! < m) m = arr[i]!;
  return m;
}

function pearsonCorr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const ma = mean(a);
  const mb = mean(b);
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i++) {
    const xa = a[i]! - ma;
    const xb = b[i]! - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return num / Math.sqrt(da * db);
}

// ===========================================================================
// 1. Psychology Reference Model (SPM12 Golden Parity + Psychology v2 Contracts)
// ===========================================================================

interface PsychRegimeFixture {
  N: number;
  qU_v1: number[][];
  qU_v2: number[][];
  qU_x1: number[][];
  qU_a2: number[][];
  pU_v1: number[][];
  pU_x1: number[][];
  J: number[][];
  traces: Record<string, number[][]>;
}

describe("Models: Psychology (SPM12 Golden Parity & Psychology v2 Shared-Physics)", () => {
  const psychFixture = loadFixture<Record<PsychologyRegime, PsychRegimeFixture>>(
    "psychology_regimes.json",
  );

  for (const regime of ["healthy", "depressed", "manic"] as const) {
    it(`matches SPM12/Octave psychology_regimes.json 1:1 for regime "${regime}"`, () => {
      const ref = psychFixture[regime];
      const model = buildLegacyPsychologyModel(regime);
      const res = solve(model, { diff: "finite_diff" });

      expect(res.paradigm).toBe("continuous");
      expect(res.timesteps).toBe(ref.N);

      const raw = res.raw;
      assertMatrixAllClose(raw.qU.v[0]!, ref.qU_v1, 1e-5, 1e-6, `${regime}.qU_v1`);
      assertMatrixAllClose(raw.qU.v[1]!, ref.qU_v2, 1e-5, 1e-6, `${regime}.qU_v2`);
      assertMatrixAllClose(raw.qU.x[0]!, ref.qU_x1, 1e-5, 1e-6, `${regime}.qU_x1`);
      assertMatrixAllClose(raw.qU.a[1]!, ref.qU_a2, 1e-5, 1e-6, `${regime}.qU_a2`);
      assertMatrixAllClose(raw.pU.v[0]!, ref.pU_v1, 1e-5, 1e-6, `${regime}.pU_v1`);
      assertMatrixAllClose(raw.pU.x[0]!, ref.pU_x1, 1e-5, 1e-6, `${regime}.pU_x1`);
      expect(raw.J).not.toBeNull();
      assertVecAllClose(raw.J!, ref.J[0]!, 1e-5, 1e-5, `${regime}.J`);

      const traces = extractLegacyPsychologyTraces(res);
      for (const key of [
        "energy",
        "feltEnergy",
        "reward",
        "fatigue",
        "reserves",
        "activation",
        "fatigueState",
        "capacity",
        "actionTarget",
        "opportunity",
      ] as const) {
        assertVecAllClose(
          traces[key],
          ref.traces[key]![0]!,
          1e-5,
          1e-6,
          `${regime}.traces.${key}`,
        );
      }
    });
  }

  it("verifies Psychology v2 strict shared physics, regime separation, therapy recovery, and world adaptation", () => {
    const healthyModel = buildPsychologyModel("healthy");
    const depressedModel = buildPsychologyModel("depressed");
    const manicModel = buildPsychologyModel("manic");

    assertSharedPhysics({
      healthy: healthyModel,
      depressed: depressedModel,
      manic: manicModel,
    });
    assertDiagnosticsOk(healthyModel);
    assertDiagnosticsOk(depressedModel);
    assertDiagnosticsOk(manicModel);

    const h = extractPsychologyTraces(solve(healthyModel));
    const d = extractPsychologyTraces(solve(depressedModel));
    const m = extractPsychologyTraces(solve(manicModel));

    // Numerical stability across all regimes
    for (const tr of [h, d, m]) {
      for (let i = 0; i < tr.freeEnergy.length; i++) {
        expect(Number.isFinite(tr.freeEnergy[i]!)).toBe(true);
      }
      expect(maxVal(tr.freeEnergy)).toBeLessThan(150.0);
      expect(Math.max(Math.abs(minVal(tr.efficacy)), Math.abs(maxVal(tr.efficacy)))).toBeLessThan(
        4.0,
      );
    }

    // 1. Mobilization ordering: depressed < healthy < manic
    expect(mean(d.mobilization)).toBeLessThan(0.6 * mean(h.mobilization));
    expect(mean(h.mobilization)).toBeLessThan(0.5 * mean(m.mobilization));
    expect(maxVal(d.mobilization)).toBeLessThan(maxVal(h.mobilization));
    expect(maxVal(h.mobilization)).toBeLessThan(maxVal(m.mobilization));

    // 2. Healthy locks onto opportunity peaks
    expect(pearsonCorr(h.mobilization, h.opportunity)).toBeGreaterThan(0.7);

    // 3. Healthy achieves highest total reward & sustainable physiology
    expect(sum(h.reward)).toBeGreaterThan(sum(d.reward));
    expect(sum(h.reward)).toBeGreaterThan(sum(m.reward));
    expect(minVal(h.reserves)).toBeGreaterThan(0.7);
    expect(maxVal(h.fatigue)).toBeLessThan(0.45);
    expect(h.capacity[h.capacity.length - 1]!).toBeGreaterThanOrEqual(1.0);

    // 4. Depressed suffers chronic underuse capacity atrophy without burnout
    expect(d.capacity[d.capacity.length - 1]!).toBeLessThan(0.75);
    expect(maxVal(d.fatigue)).toBeLessThan(maxVal(h.fatigue));

    // 5. Manic surges early, then depletes reserves & crashes
    expect(sum(m.reward, 0, 16)).toBeGreaterThan(sum(h.reward, 0, 16));
    expect(sum(m.reward, 32, 48)).toBeLessThan(0.6 * sum(h.reward, 32, 48));
    expect(minVal(m.reserves)).toBeLessThan(0.15);
    expect(maxVal(m.fatigue)).toBeGreaterThan(0.7);
    expect(m.capacity[m.capacity.length - 1]!).toBeLessThan(0.55);

    // 6. Therapy recovers both depressed and manic starting beliefs
    const fromDep = extractPsychologyTraces(solve(buildPsychologyTherapyModel("depressed")));
    const fromMan = extractPsychologyTraces(solve(buildPsychologyTherapyModel("manic")));
    expect(fromDep.efficacy[0]).toBeCloseTo(-2.0, 10);
    expect(fromMan.efficacy[0]).toBeCloseTo(2.0, 10);
    expect(
      Math.abs(fromDep.efficacy[fromDep.efficacy.length - 1]! - h.efficacy[h.efficacy.length - 1]!),
    ).toBeLessThan(0.15);
    expect(
      Math.abs(fromMan.efficacy[fromMan.efficacy.length - 1]! - h.efficacy[h.efficacy.length - 1]!),
    ).toBeLessThan(0.15);
    expect(sum(fromDep.reward)).toBeGreaterThan(0.9 * sum(h.reward));
    expect(sum(fromMan.reward)).toBeGreaterThan(0.9 * sum(h.reward));

    // 7. Healthy adapts monotonically across barren/normal/rich worlds
    const barren = extractPsychologyTraces(
      solve(buildPsychologyModel("healthy", { worldRewardScale: 0.5 })),
    );
    const rich = extractPsychologyTraces(
      solve(buildPsychologyModel("healthy", { worldRewardScale: 1.4 })),
    );
    expect(mean(barren.efficacy, 12)).toBeLessThan(mean(h.efficacy, 12));
    expect(mean(h.efficacy, 12)).toBeLessThan(mean(rich.efficacy, 12));
  });
});

// ===========================================================================
// 2. T-Maze Reference Model (32-Trial SPM12 Golden Parity + Closed-Loop)
// ===========================================================================

interface TMazeFixture {
  n_trials: number;
  s: number[][][];
  o: number[][][];
  u: number[][][];
  X1: number[][][];
  X2: number[][][];
  R: number[][][];
  H: number[][][];
  d2: number[][];
}

function slice3D(arr: number[][][], trialIdx: number, offset = 0): number[][] {
  return arr.map((row) => row.map((col) => col[trialIdx]! + offset));
}

describe("Models: 3-Arm T-Maze Epistemic Foraging (tmaze_mdp.json Parity)", () => {
  const tmazeFixture = loadFixture<TMazeFixture>("tmaze_mdp.json");

  it("matches SPM12/Octave tmaze_mdp.json across all 32 trials (< 1e-10) and runs closed-loop epistemic foraging", () => {
    const nTrials = tmazeFixture.n_trials;
    const overrides = Array.from({ length: nTrials }, (_, k) => ({
      states: slice3D(tmazeFixture.s, k, -1),
      outcomes: slice3D(tmazeFixture.o, k, -1),
      actions: slice3D(tmazeFixture.u, k, -1),
    }));

    const model = buildTMazeModel({ trialOverrides: overrides });
    const mt = solve(model);
    expect(mt).toBeInstanceOf(MultiTrialResult);
    const multi = mt as MultiTrialResult;
    expect(multi.length).toBe(nTrials);

    for (let k = 0; k < nTrials; k++) {
      const res = multi.at(k) as SimulationResult<MDPResult>;
      expect(res.paradigm).toBe("discrete");
      assertMatrixAllClose(
        res.beliefs.position as Matrix,
        slice3D(tmazeFixture.X1, k),
        1e-10,
        1e-10,
        `trial[${k}].X1`,
      );
      assertMatrixAllClose(
        res.beliefs.context as Matrix,
        slice3D(tmazeFixture.X2, k),
        1e-10,
        1e-10,
        `trial[${k}].X2`,
      );
      assertMatrixAllClose(
        res.metadata.policyPosteriors as Matrix,
        slice3D(tmazeFixture.R, k),
        1e-10,
        1e-10,
        `trial[${k}].R`,
      );
      assertVecAllClose(
        res.freeEnergy.variational,
        slice3D(tmazeFixture.H, k)[0]!,
        1e-10,
        1e-10,
        `trial[${k}].H`,
      );
      const learnedD = res.metadata.learnedD as Record<string, Float64Array>;
      assertVecAllClose(
        learnedD.context!,
        [tmazeFixture.d2[0]![k]!, tmazeFixture.d2[1]![k]!],
        1e-10,
        1e-10,
        `trial[${k}].d2`,
      );
    }

    // Closed-loop epistemic foraging: Trial 0 has reward_right -> visits cue first, then right arm!
    const closed = solve(buildTMazeModel({ nTrials: 8 }), { seed: 7 }) as MultiTrialResult;
    expect(closed.length).toBe(8);
    const t0Actions = (closed.at(0).metadata.actionLabels as Record<string, string[]>).position!;
    const t0Obs = (closed.at(0).metadata.observationLabels as Record<string, string[]>)
      .interoceptive!;
    expect(t0Actions).toEqual(["go_cue", "go_right"]);
    expect(t0Obs).toContain("positive");
  });
});

// ===========================================================================
// 3. SocialFieldProto (Multi-Agent VFE + Mutable Field + commCut + LOO Ablation)
// ===========================================================================

describe("Models: SocialFieldProto (VFE + SpatialGridField + CouplingChannel)", () => {
  it("auto-derives zero-graft-debt provenance ledger and passes < 1e-8 exact gradients across all coordinates", () => {
    const proto = new SocialFieldProto();
    proto.step(0.04);
    proto.step(0.04);

    const ledger = new FormulaLedger("social_field_proto");
    const gradReport = proto.verifyAgentGradients(0, { tol: 1e-8, checkPerTerm: true });
    expect(gradReport.ok).toBe(true);
    expect(gradReport.maxAbsErr).toBeLessThan(1e-8);
    expect(gradReport.termReports?.every((r) => r.ok)).toBe(true);

    const { score } = ledger.recordFromComposite(proto.energy, {
      id: "proto_v1",
      label: "SocialFieldProto Clean Composition",
      phase: "BASELINE",
      maxGradErr: gradReport.maxAbsErr,
      verifiedPhenomena: [
        "social_consensus",
        "empirical_tracking",
        "conviction_vividity",
        "pimo_masking",
        "world_actualization",
      ],
    });

    expect(score.counts.T3_GRAFT_DEBT).toBe(0);
    expect(score.graftDebtScore).toBe(0);
    expect(score.counts.T0_PURE_AIF).toBeGreaterThanOrEqual(5);
    expect(score.counts.T1_WORLD_PHYSICS).toBe(2);
    expect(score.counts.T2_REGIME_PRIOR).toBe(1);
    expect(score.exactGradShare).toBe(1);
  });

  it("enforces Atlas Tile 01 commCut falsification cleanly (open consensus vs cut independence)", () => {
    const openSim = new SocialFieldProto({
      piWorld: 0.05,
      piSelf: 0.05,
      piBms: 4.5,
      c0: 1.2,
      kRing: 1.2,
      commCut: false,
    });
    const cutSim = new SocialFieldProto({
      piWorld: 0.05,
      piSelf: 0.05,
      piBms: 4.5,
      c0: 1.2,
      kRing: 1.2,
      commCut: true,
    });

    const openSummary = openSim.run(90, 0.04);
    const cutSummary = cutSim.run(90, 0.04);

    expect(openSummary.beliefConsensus).toBeGreaterThan(0.94);
    expect(openSummary.meanTrust).toBeGreaterThan(0.55);
    expect(cutSummary.meanTrust).toBe(0);
    expect(cutSummary.beliefConsensus).toBeLessThan(openSummary.beliefConsensus - 0.1);

    const cutGrad = cutSim.verifyAgentGradients(0, { tol: 1e-8 });
    expect(cutGrad.ok).toBe(true);
    expect(cutGrad.maxAbsErr).toBeLessThan(1e-8);
  });

  it("proves causal necessity of core EnergyTerms via automated LOO runAblationMatrix()", () => {
    const matrix = runSocialFieldAblation();
    expect(matrix.allBaselinePassed).toBe(true);

    const brokenByTerm = new Map(matrix.rows.map((r) => [r.termId, r.brokenProbes]));
    expect(brokenByTerm.get("world_likelihood")).toContain("empirical_tracking");
    expect(brokenByTerm.get("sensory_gate_kl")).toContain("empirical_tracking");
    expect(brokenByTerm.get("authenticity_cost")).toContain("world_actualization");
    expect(brokenByTerm.get("social_belief_bms")).toContain("social_consensus");
    expect(brokenByTerm.get("social_conformity")).toContain("pimo_masking");
    expect(brokenByTerm.get("conviction_ring")).toContain("conviction_vividity");
    expect(brokenByTerm.get("identity_anchor")).toContain("pimo_masking");
  });
});
