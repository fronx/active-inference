import { describe, expect, it } from "vitest";
import synFixture from "../fixtures/synthetic_adem.json";
import { solve } from "../src/core/runner.js";
import { type Matrix, matFrom2D, matZeros } from "../src/math/linalg.js";
import { sigmoid } from "../src/math/kalman.js";
import {
  type ADEMProblem,
  VariationalStepper,
  naturalLogitStep,
  secondOrderStep,
  solveAdem,
} from "../src/solvers/index.js";

function expectAllClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  rtol: number,
  atol: number,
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

function expectMatClose(actual: Matrix, expected2d: number[][], rtol: number, atol: number): void {
  const exp = matFrom2D(expected2d);
  expect(actual.rows).toBe(exp.rows);
  expect(actual.cols).toBe(exp.cols);
  expectAllClose(actual.data, exp.data, rtol, atol);
}

function buildSyntheticProblem(N: number, withAnalytic = false): ADEMProblem {
  return {
    M: [
      {
        f: (x, v) => Float64Array.from([-0.5 * x[0] + 0.8 * v[0]]),
        g: (x, v) => Float64Array.from([x[0], 0.5 * x[0] + 0.5 * v[0]]),
        x: Float64Array.from([0.1]),
        v: Float64Array.from([0.1, 0.05]),
        V: Math.exp(4.0),
        W: Math.exp(2.0),
        pE: 0.0,
        pC: 0.0,
        ...(withAnalytic
          ? {
              fx: () => matFrom2D([[-0.5]]),
              fv: () => matFrom2D([[0.8]]),
              gx: () => matFrom2D([[1.0], [0.5]]),
              gv: () => matFrom2D([[0.0], [0.5]]),
            }
          : {}),
      },
      {
        v: Float64Array.from([0.0]),
        V: Math.exp(0.0),
      },
    ],
    G: [
      {
        f: (x, _v, a) => Float64Array.from([-0.5 * x[0] + 0.6 * a[0]]),
        g: (x, _v, a) => Float64Array.from([x[0], 0.5 * x[0] + 0.3 * a[0]]),
        x: Float64Array.from([0.1]),
        v: Float64Array.from([0.1, 0.05]),
        V: Math.exp(16.0),
        W: Math.exp(16.0),
        U: Math.exp(2.0),
        pE: 0.0,
        ...(withAnalytic
          ? {
              fx: () => matFrom2D([[-0.5]]),
              fv: () => matFrom2D([[0.0]]),
              fa: () => matFrom2D([[0.6]]),
              gx: () => matFrom2D([[1.0], [0.5]]),
              gv: () => matFrom2D([[0.0], [0.0]]),
              ga: () => matFrom2D([[0.0], [0.3]]),
            }
          : {}),
      },
      {
        a: Float64Array.from([0.0]),
        v: Float64Array.from([0.0]),
        V: Math.exp(16.0),
      },
    ],
    C: matZeros(1, N),
    U: { rows: 1, cols: N, data: new Float64Array(N).fill(1.0) },
    options: { d: 2, n: 3, s: 1.0 },
  };
}

describe("ADEM Continuous Solver Parity (synthetic_adem.json)", () => {
  it("matches SPM12/Octave synthetic_adem.json via finite_diff (< 1e-7)", () => {
    const N = synFixture.N;
    const res = solveAdem(buildSyntheticProblem(N), { diff: "finite_diff" });

    expectMatClose(res.qU.v[0], synFixture.qU_v1, 1e-7, 1e-8);
    expectMatClose(res.qU.v[1], synFixture.qU_v2, 1e-7, 1e-8);
    expectMatClose(res.qU.x[0], synFixture.qU_x1, 1e-7, 1e-8);
    expectMatClose(res.qU.a[1], synFixture.qU_a2, 1e-7, 1e-8);
    expectMatClose(res.pU.v[0], synFixture.pU_v1, 1e-7, 1e-8);
    expectMatClose(res.pU.x[0], synFixture.pU_x1, 1e-7, 1e-8);
    expect(res.J).not.toBeNull();
    expectAllClose(res.J!, synFixture.J[0], 1e-7, 1e-8);
    expectAllClose(res.F, [synFixture.F], 1e-7, 1e-8);
  });

  it("matches SPM12/Octave via analytical Jacobians and unified solve()", () => {
    const N = synFixture.N;
    const res = solve(buildSyntheticProblem(N, true), { diff: "analytical" });

    expectMatClose(res.qU.v[0], synFixture.qU_v1, 1e-6, 1e-7);
    expectMatClose(res.qU.v[1], synFixture.qU_v2, 1e-6, 1e-7);
    expectMatClose(res.qU.a[1], synFixture.qU_a2, 1e-6, 1e-7);
    expectMatClose(res.pU.v[0], synFixture.pU_v1, 1e-6, 1e-7);
  });

  it("enforces action restriction matrix R shapes and supports E-step/M-step learning", () => {
    const N = 12;
    const base = buildSyntheticProblem(N);
    // Valid R (ny=2, na=1) restricting action sensitivity to observation 1 only
    const withR: ADEMProblem = {
      ...base,
      G: [{ ...base.G[0], R: [[0], [1]] }, base.G[1]],
    };
    const resR = solveAdem(withR);
    expect(resR.qU.a[1].rows).toBe(1);
    expect(resR.qU.a[1].cols).toBe(N);

    // Invalid R shape throws unless spmCompatR=true
    const badR: ADEMProblem = {
      ...base,
      G: [{ ...base.G[0], R: [[1, 0]] }, base.G[1]],
    };
    expect(() => solveAdem(badR)).toThrow(/does not match/);

    // Parameter + ReML hyperparameter estimation (pC > 0, Q component)
    const learnProb: ADEMProblem = {
      M: [
        {
          f: (x, v, P) => {
            const p = P as Float64Array;
            return Float64Array.from([-0.5 * x[0] + p[0] * v[0]]);
          },
          g: (x) => Float64Array.from([x[0]]),
          x: Float64Array.from([0.0]),
          v: Float64Array.from([0.0]),
          V: 0.0,
          W: Math.exp(4.0),
          pE: Float64Array.from([0.5]),
          pC: [[1.0]],
          Q: [[[1.0]]],
          hE: [2.0],
          hC: [[0.5]],
        },
        { v: Float64Array.from([0.0]), V: Math.exp(8.0) },
      ],
      G: [
        {
          f: (x, v) => Float64Array.from([-0.5 * x[0] + 0.9 * v[0]]),
          g: (x) => Float64Array.from([x[0]]),
          x: Float64Array.from([0.0]),
          v: Float64Array.from([0.0]),
          V: Math.exp(16.0),
          W: Math.exp(16.0),
        },
        { v: Float64Array.from([0.0]), V: Math.exp(16.0) },
      ],
      C: { rows: 1, cols: N, data: Float64Array.from({ length: N }, (_, i) => Math.sin(i * 0.4)) },
      U: { rows: 1, cols: N, data: Float64Array.from({ length: N }, (_, i) => Math.sin(i * 0.4)) },
      options: { d: 1, n: 2, s: 1.0, nE: 8, nM: 4 },
    };
    const learnRes = solveAdem(learnProb);
    expect(learnRes.F.length).toBeGreaterThanOrEqual(2);
    expect(learnRes.F[learnRes.F.length - 1]).toBeGreaterThanOrEqual(learnRes.F[0] - 1e-9);
    // With known cause precision M[1].V = exp(8), E-step recovers true coupling 0.9 from prior 0.5
    expect(learnRes.qP_P[0][0]).toBeGreaterThan(0.7);
    expect(learnRes.qP_P[0][0]).toBeLessThan(1.0);
    expect(learnRes.qH_h.length).toBe(1);
  });
});

describe("VariationalStepper Real-Time Continuous Integrator", () => {
  it("monotonically minimizes quadratic VFE with Euler and RK2 midpoint + adaptive substeps", () => {
    const target = [1.5, -0.8];
    const prec = [4.0, 9.0];
    const evalVfe = (q: Float64Array, _t: number, g: Float64Array): number => {
      const e0 = q[0] - target[0];
      const e1 = q[1] - target[1];
      g[0] = prec[0] * e0;
      g[1] = prec[1] * e1;
      return 0.5 * (prec[0] * e0 * e0 + prec[1] * e1 * e1);
    };

    const eulerStepper = new VariationalStepper({ maxSubstepDt: 0.02, integrator: "euler" });
    const trajEuler = eulerStepper.run([0.0, 0.0], 40, 0.05, evalVfe);
    expect(trajEuler.freeEnergy[trajEuler.freeEnergy.length - 1]).toBeLessThan(1e-6);
    for (let i = 1; i < trajEuler.freeEnergy.length; i++) {
      expect(trajEuler.freeEnergy[i]).toBeLessThanOrEqual(trajEuler.freeEnergy[i - 1] + 1e-12);
    }
    expect(trajEuler.finalState[0]).toBeCloseTo(target[0], 3);
    expect(trajEuler.finalState[1]).toBeCloseTo(target[1], 3);

    const rk2Stepper = new VariationalStepper({ maxSubstepDt: 0.05, integrator: "midpoint" });
    const trajRk2 = rk2Stepper.run([0.0, 0.0], 80, 0.05, evalVfe);
    expect(trajRk2.finalState[0]).toBeCloseTo(target[0], 5);
    expect(trajRk2.finalState[1]).toBeCloseTo(target[1], 5);
    // At t = 2.0 (index 40), check accuracy against exact analytical flow q*(1 - exp(-pi*t))
    const exact0 = target[0] * (1 - Math.exp(-prec[0] * 2.0));
    expect(Math.abs(trajRk2.states.data[0 * 81 + 40] - exact0)).toBeLessThan(1e-4);
  });

  it("converges naturalLogitStep to exact variational Bayes Bernoulli equilibrium", () => {
    // Minimizing F(w) = w * deltaE + KL(Bern(w) || Bern(sigmoid(ell0))) => w* = sigmoid(ell0 - deltaE)
    const ell0 = 0.6;
    const deltaE = -1.1;
    const targetEll = ell0 - deltaE;
    const logits = Float64Array.from([0.0]);
    const probs = Float64Array.from([0.5]);
    const dFdW = new Float64Array(1);

    for (let s = 0; s < 320; s++) {
      const w = probs[0];
      dFdW[0] = deltaE + Math.log(w / (1 - w)) - ell0;
      naturalLogitStep(logits, probs, dFdW, 2.5, 0.02);
    }
    expect(logits[0]).toBeCloseTo(targetEll, 5);
    expect(probs[0]).toBeCloseTo(sigmoid(targetEll), 5);
  });

  it("integrates secondOrderStep generalized-coordinate position/velocity smoothly", () => {
    const pos = Float64Array.from([1.0, -1.0]);
    const vel = Float64Array.from([0.0, 0.0]);
    for (let s = 0; s < 300; s++) {
      // Harmonic well F = 0.5 * ||x||^2 + 0.5 * ||v||^2
      secondOrderStep(pos, vel, pos, vel, 0.02, { mobilityX: 2.0, mobilityV: 2.5 });
    }
    expect(Math.hypot(pos[0], pos[1])).toBeLessThan(1e-2);
    expect(Math.hypot(vel[0], vel[1])).toBeLessThan(1e-2);
  });
});
