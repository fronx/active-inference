import { describe, expect, it } from "vitest";
import tmazeFixture from "../fixtures/tmaze_mdp.json";
import { solve } from "../src/core/runner.js";
import { type Matrix, matFrom2D } from "../src/math/linalg.js";
import { type MDPProblem, solveMdpVbX } from "../src/solvers/mdpVbX.js";

function expectAllClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  rtol = 1e-10,
  atol = 1e-10,
): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    const a = actual[i];
    const e = expected[i];
    const tol = atol + rtol * Math.abs(e);
    if (Math.abs(a - e) > tol) {
      throw new Error(
        `Element ${i} mismatch: actual=${a}, expected=${e}, diff=${Math.abs(a - e)}, tol=${tol}`,
      );
    }
  }
}

function sliceLast3D(arr3d: number[][][], k: number): number[][] {
  return arr3d.map((r) => r.map((c) => c[k]));
}

function sliceLast2D(arr2d: number[][], k: number): number[] {
  return arr2d.map((r) => r[k]);
}

function sliceLast4D(arr4d: number[][][][], k: number): number[] {
  const out: number[] = [];
  for (const d0 of arr4d) {
    for (const d1 of d0) {
      for (const d2 of d1) {
        out.push(d2[k]);
      }
    }
  }
  return out;
}

function expectMatClose(actual: Matrix, expected2d: number[][], rtol = 1e-10, atol = 1e-10): void {
  const exp = matFrom2D(expected2d);
  expect(actual.rows).toBe(exp.rows);
  expect(actual.cols).toBe(exp.cols);
  expectAllClose(actual.data, exp.data, rtol, atol);
}

describe("MDP_VB_X Discrete Solver Parity (tmaze_mdp.json)", () => {
  it("replays all 32 T-maze trials with exact SPM12/Octave numerical parity (< 1e-10)", () => {
    const nTrials = tmazeFixture.n_trials;
    const A = [tmazeFixture.A1, tmazeFixture.A2];
    const B = [tmazeFixture.B1, tmazeFixture.B2];
    const C = [tmazeFixture.C1, tmazeFixture.C2];
    const dInit = [
      tmazeFixture.d1_init.map((r) => r[0]),
      tmazeFixture.d2_init.map((r) => r[0]),
    ];
    const V = tmazeFixture.V.map((step) => step.map((pol) => pol.map((a) => a - 1)));
    const tau = tmazeFixture.tau;

    const trials: MDPProblem[] = [];
    for (let k = 0; k < nTrials; k++) {
      trials.push({
        A,
        B,
        C,
        d: dInit.map((arr) => Float64Array.from(arr)),
        V,
        s: sliceLast3D(tmazeFixture.s, k).map((row) => row.map((v) => v - 1)),
        o: sliceLast3D(tmazeFixture.o, k).map((row) => row.map((v) => v - 1)),
        u: sliceLast3D(tmazeFixture.u, k).map((row) => row.map((v) => v - 1)),
        tau,
      });
    }

    const results = solve(trials);
    expect(results).toHaveLength(nTrials);

    for (let k = 0; k < nTrials; k++) {
      const res = results[k];
      expectMatClose(res.X[0], sliceLast3D(tmazeFixture.X1, k));
      expectMatClose(res.X[1], sliceLast3D(tmazeFixture.X2, k));
      expectMatClose(res.R, sliceLast3D(tmazeFixture.R, k));
      expectAllClose(res.P.data, sliceLast4D(tmazeFixture.P, k));
      expectMatClose(res.F, sliceLast3D(tmazeFixture.F, k));
      expectMatClose(res.G, sliceLast3D(tmazeFixture.G, k));
      expectAllClose(res.H, sliceLast3D(tmazeFixture.H, k)[0]);
      expectAllClose(res.w, sliceLast3D(tmazeFixture.w, k)[0]);
      expectAllClose(res.wn, sliceLast2D(tmazeFixture.wn, k));
      expectAllClose(res.dn, sliceLast2D(tmazeFixture.dn, k));
      expect(res.d).toBeDefined();
      expect(res.Fd).toBeDefined();
      expectAllClose(res.d![0], sliceLast2D(tmazeFixture.d1, k));
      expectAllClose(res.d![1], sliceLast2D(tmazeFixture.d2, k));
      expectAllClose(res.Fd!, sliceLast2D(tmazeFixture.Fd, k));
    }
  });

  it("exhibits closed-loop epistemic foraging (cue-seeking then context-exploitation)", () => {
    const A = [tmazeFixture.A1, tmazeFixture.A2];
    const B = [tmazeFixture.B1, tmazeFixture.B2];
    const C = [tmazeFixture.C1, tmazeFixture.C2];
    const dInit = [
      tmazeFixture.d1_init.map((r) => r[0]),
      tmazeFixture.d2_init.map((r) => r[0]),
    ];
    const V = tmazeFixture.V.map((step) => step.map((pol) => pol.map((a) => a - 1)));

    const trials: MDPProblem[] = [];
    for (let k = 0; k < 16; k++) {
      const ctx = k === 0 || k === 2 ? 1 : 0;
      trials.push({
        A,
        B,
        C,
        d: dInit.map((arr) => Float64Array.from(arr)),
        V,
        s: [0, ctx],
        tau: 12.0,
      });
    }

    const results = solveMdpVbX(trials, { seed: 42 });

    // Trial 0: uniform context prior -> agent visits cue arm (action 3), learns ctx=1, goes right (action 2)
    expect(results[0].u.data[0 * results[0].u.cols + 0]).toBe(3);
    expect(results[0].u.data[0 * results[0].u.cols + 1]).toBe(2);
    expect(results[0].X[1].data[1 * results[0].X[1].cols + 2]).toBeGreaterThan(0.95);

    // Repeated ctx=0 shifts learned Dirichlet prior d[1] toward context 0 and harvests rewards
    const lastD = results[results.length - 1].d!;
    expect(lastD[1][0]).toBeGreaterThan(lastD[1][1]);
    let positiveRewards = 0;
    for (const r of results) {
      let gotReward = false;
      for (let t = 0; t < r.o.cols; t++) {
        if (r.o.data[1 * r.o.cols + t] === 1) gotReward = true;
      }
      if (gotReward) positiveRewards++;
    }
    expect(positiveRewards).toBeGreaterThanOrEqual(14);
  });

  it("infers latent trajectory accurately in HMM filtering mode", () => {
    const res = solveMdpVbX({
      A: [
        [
          [0.9, 0.1],
          [0.1, 0.9],
        ],
      ],
      B: [
        [
          [0.85, 0.15],
          [0.15, 0.85],
        ],
      ],
      D: [[0.5, 0.5]],
      O: [
        [
          [0.95, 0.9, 0.1, 0.05],
          [0.05, 0.1, 0.9, 0.95],
        ],
      ],
    });
    expect(res.s.data.length).toBe(0);
    expect(res.X[0].data[0 * 4 + 0]).toBeGreaterThan(0.85);
    expect(res.X[0].data[0 * 4 + 1]).toBeGreaterThan(0.8);
    expect(res.X[0].data[1 * 4 + 2]).toBeGreaterThan(0.8);
    expect(res.X[0].data[1 * 4 + 3]).toBeGreaterThan(0.85);
  });
});
