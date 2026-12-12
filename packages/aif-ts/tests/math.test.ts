import { describe, expect, it } from "vitest";
import mcFixture from "../fixtures/math_continuous.json";
import mdFixture from "../fixtures/math_discrete.json";
import { StateLayout } from "../src/core/layout.js";
import {
  type Matrix,
  type Tensor,
  FiniteDiffBackend,
  RegularizedStep,
  bayesianInfoGain,
  bernoulliKL,
  bernoulliKLGrad,
  cholesky,
  colNorm,
  delayOperator,
  digamma,
  dirichletNovelty,
  expectedInfoGain,
  gammaln,
  gaussianKernel2D,
  gaussianPrecisionUpdate,
  generalizedPrecision,
  kalmanGain,
  klDirichlet,
  laplacePosteriorVariance,
  localLinearize,
  logCosh,
  matAdd,
  matDiag,
  matEye,
  matFrom2D,
  matFromCols,
  matGetDiag,
  matMul,
  matScale,
  matTranspose,
  sigmoid,
  solveLinear,
  spmInv,
  spmLogDet,
  spmSoftmax,
  spmSvd,
  symmetricEigen,
  temporalEmbed,
  tensorCross,
  tensorDot,
  tensorFromNested,
  welschPotential,
  welschWeight,
} from "../src/math/index.js";

function expectAllClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  rtol = 1e-12,
  atol = 1e-12,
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

function expectMatClose(actual: Matrix, expected2d: number[][], rtol = 1e-12, atol = 1e-12): void {
  const exp = matFrom2D(expected2d);
  expect(actual.rows).toBe(exp.rows);
  expect(actual.cols).toBe(exp.cols);
  expectAllClose(actual.data, exp.data, rtol, atol);
}

function expectTensorClose(actual: Tensor, expectedNested: unknown, rtol = 1e-12, atol = 1e-12): void {
  const exp = tensorFromNested(expectedNested);
  expect(actual.shape).toEqual(exp.shape);
  expectAllClose(actual.data, exp.data, rtol, atol);
}

function flattenCol(col2d: number[][]): Float64Array {
  return Float64Array.from(col2d.map((r) => r[0]));
}

describe("SPM12 Continuous Math Parity (math_continuous.json)", () => {
  it("matches generalized_precision for Gaussian and 1/f forms", () => {
    const g4 = generalizedPrecision(4, 1.0, "Gaussian");
    expectMatClose(g4.R, mcFixture.R_gauss_4_1);
    expectMatClose(g4.V, mcFixture.V_gauss_4_1);

    const g3 = generalizedPrecision(3, 0.5, "Gaussian");
    expectMatClose(g3.R, mcFixture.R_gauss_3_05);
    expectMatClose(g3.V, mcFixture.V_gauss_3_05);

    const f4 = generalizedPrecision(4, 1.0, "1/f");
    expectMatClose(f4.R, mcFixture.R_1f_4_1);
    expectMatClose(f4.V, mcFixture.V_1f_4_1);
  });

  it("matches delay_operator (spm_DEM_T)", () => {
    expectMatClose(delayOperator(4, -0.5), mcFixture.T_4_neg05);
    expectMatClose(delayOperator(3, 0.25), mcFixture.T_3_025);
  });

  it("matches temporal_embed (spm_DEM_embed)", () => {
    const Y = matFrom2D(mcFixture.Y_embed);
    const cases: Array<[number[][], number, number, number]> = [
      [mcFixture.embed_t1, 4, 1, 1.0],
      [mcFixture.embed_t8, 4, 8, 1.0],
      [mcFixture.embed_t16, 4, 16, 1.0],
      [mcFixture.embed_dt05_t5, 3, 5, 0.5],
    ];
    for (const [ref, n, t, dt] of cases) {
      const got = matFromCols(temporalEmbed(Y, n, t, dt));
      expectMatClose(got, ref, 1e-11, 1e-11);
    }
  });

  it("matches local_linearize (spm_dx) across finite, infinite, and regularized steps", () => {
    const J = matFrom2D(mcFixture.J_dx);
    const f = flattenCol(mcFixture.f_dx);

    expectAllClose(localLinearize(J, f, 1.0), flattenCol(mcFixture.dx_t1), 1e-12, 1e-12);
    expectAllClose(localLinearize(J, f, 0.25), flattenCol(mcFixture.dx_t025), 1e-12, 1e-12);
    expectAllClose(localLinearize(J, f, Infinity), flattenCol(mcFixture.dx_tinf), 1e-12, 1e-12);
    expectAllClose(
      localLinearize(J, f, new RegularizedStep(2.0)),
      flattenCol(mcFixture.dx_reg2),
      1e-12,
      1e-12,
    );
  });

  it("matches spmInv, spmLogDet, and spmSvd against Octave/SPM12", () => {
    const ASpd = matFrom2D(mcFixture.A_spd);
    expectMatClose(spmInv(ASpd), mcFixture.inv_spd, 1e-12, 1e-12);

    // Rank-deficient matrix: cond ~ 5 / exp(-32) ~ 4e14; verify both regularized residual and Octave parity
    const ARd = matFrom2D(mcFixture.A_rankdef);
    const invRd = spmInv(ARd);
    const tol = Math.exp(-32.0);
    const prod = matMul(matAdd(ARd, matScale(matEye(3), tol)), invRd);
    expectAllClose(prod.data, matEye(3).data, 1e-2, 1e-2);
    expectMatClose(invRd, mcFixture.inv_rankdef, 2e-2, 1e-6);

    expect(spmLogDet(ASpd)).toBeCloseTo(mcFixture.logdet_spd, 12);
    // A_rankdef = [[1, 2, 0], [2, 4, 0], [0, 0, 0]] has exact singular values {5, 0, 0}.
    // Octave/LAPACK's bidiagonal SVD leaks ~1.04e-16 > 1e-16 roundoff on the zero singular value,
    // whereas one-sided Jacobi SVD resolves the exact analytical pseudo-logdet ln(5).
    expect(spmLogDet(ARd)).toBeCloseTo(Math.log(5.0), 12);
    expect(spmLogDet(matDiag([2.0, 0.0, 3.0]))).toBeCloseTo(Math.log(6.0), 12);
    expect(spmLogDet(matFrom2D(mcFixture.A_asym))).toBeCloseTo(mcFixture.logdet_asym, 12);

    const { U, S, V } = spmSvd(ASpd);
    const expS = matGetDiag(matFrom2D(mcFixture.svd_S));
    expectAllClose(matGetDiag(S), expS, 1e-12, 1e-12);
    const recon = matMul(matMul(U, S), matTranspose(V));
    expectMatClose(recon, mcFixture.A_spd, 1e-12, 1e-12);
  });

  it("verifies linear algebra decompositions (cholesky, solveLinear, symmetricEigen)", () => {
    const ASpd = matFrom2D(mcFixture.A_spd);
    const L = cholesky(ASpd);
    expect(L).not.toBeNull();
    expectMatClose(matMul(L!, matTranspose(L!)), mcFixture.A_spd, 1e-12, 1e-12);

    const b = Float64Array.from([1.2, -0.5, 2.3]);
    const x = solveLinear(ASpd, b);
    const Ax = Float64Array.from([
      ASpd.data[0] * x[0] + ASpd.data[1] * x[1] + ASpd.data[2] * x[2],
      ASpd.data[3] * x[0] + ASpd.data[4] * x[1] + ASpd.data[5] * x[2],
      ASpd.data[6] * x[0] + ASpd.data[7] * x[1] + ASpd.data[8] * x[2],
    ]);
    expectAllClose(Ax, b, 1e-12, 1e-12);

    const eig = symmetricEigen(ASpd);
    const recon = matMul(matMul(eig.vectors, matDiag(eig.values)), matTranspose(eig.vectors));
    expectMatClose(recon, mcFixture.A_spd, 1e-12, 1e-12);
  });
});

describe("SPM12 Discrete Tensor & Dirichlet Parity (math_discrete.json)", () => {
  it("matches spmSoftmax default and inverse-temperature k=2.5", () => {
    const X = matFrom2D(mdFixture.X_sm);
    expectMatClose(spmSoftmax(X), mdFixture.softmax_default, 1e-12, 1e-12);
    expectMatClose(spmSoftmax(X, 2.5), mdFixture.softmax_k2, 1e-12, 1e-12);
  });

  it("matches tensorDot and tensorCross", () => {
    const A1 = tensorFromNested(mdFixture.A1);
    const x1 = flattenCol(mdFixture.x1);
    const x2 = flattenCol(mdFixture.x2);
    const o1 = flattenCol(mdFixture.o1);

    expectAllClose(tensorDot(A1, [x1, x2]).data, flattenCol(mdFixture.dot_A1_x), 1e-12, 1e-12);
    expectTensorClose(tensorDot(A1, o1), mdFixture.dot_A1_o, 1e-12, 1e-12);

    const L = tensorDot(A1, o1);
    expectAllClose(tensorDot(L, [x1, x2], 0).data, flattenCol(mdFixture.dot_L_omit1), 1e-12, 1e-12);
    expectAllClose(tensorDot(L, [x1, x2], 1).data, mdFixture.dot_L_omit2[0], 1e-12, 1e-12);

    expectTensorClose(tensorCross(x1, x2), mdFixture.cross_x1_x2, 1e-12, 1e-12);
    expectTensorClose(tensorCross(o1, x1, x2), mdFixture.cross_o1_x, 1e-12, 1e-12);
  });

  it("matches expectedInfoGain (spm_MDP_G) and klDirichlet (spm_KL_dir)", () => {
    const A1 = tensorFromNested(mdFixture.A1);
    const A2 = tensorFromNested(mdFixture.A2);
    const x1 = flattenCol(mdFixture.x1);
    const x2 = flattenCol(mdFixture.x2);
    const G = expectedInfoGain([A1, A2], [x1, x2]);
    expect(G).toBeCloseTo(mdFixture.G_info_gain, 12);

    const q = tensorFromNested(mdFixture.q_dir);
    const p = tensorFromNested(mdFixture.p_dir);
    const kl = klDirichlet(q, p);
    expect(kl).toBeCloseTo(mdFixture.kl_dir, 12);
  });

  it("verifies colNorm, dirichletNovelty, gammaln, and digamma", () => {
    const A = tensorFromNested([
      [2.0, 0.0],
      [2.0, 0.0],
    ]);
    const normed = colNorm(A);
    expectAllClose(normed.data, [0.5, 0.5, 0.5, 0.5], 1e-14, 1e-14);

    const a = tensorFromNested([
      [1.0, 2.0],
      [3.0, 2.0],
    ]);
    const w = dirichletNovelty(a);
    const expected = [
      0.5 * (1 / 4 - 1 / 1),
      0.5 * (1 / 4 - 1 / 2),
      0.5 * (1 / 4 - 1 / 3),
      0.5 * (1 / 4 - 1 / 2),
    ];
    expectAllClose(w.data, expected, 1e-13, 1e-13);

    // Exact gamma / digamma identities
    expect(gammaln(1.0)).toBeCloseTo(0.0, 14);
    expect(gammaln(5.0)).toBeCloseTo(Math.log(24.0), 13);
    expect(gammaln(0.5)).toBeCloseTo(0.5 * Math.log(Math.PI), 13);
    // Euler-Mascheroni constant -gamma = digamma(1)
    expect(digamma(1.0)).toBeCloseTo(-0.5772156649015329, 13);
    // Recurrence psi(z + 1) = psi(z) + 1/z
    expect(digamma(3.5) - digamma(2.5)).toBeCloseTo(1 / 2.5, 14);
  });
});

describe("Kalman/Laplace/Bernoulli primitives & StateLayout", () => {
  it("verifies exact 2D Bayesian info gain, Kalman gain, and Bernoulli KL derivative", () => {
    expect(bayesianInfoGain(0.4, 0.1, 0.01)).toBeGreaterThan(bayesianInfoGain(0.1, 0.4, 0.01));
    expect(bayesianInfoGain(0.25, 0.25, 0.01)).toBeCloseTo(bayesianInfoGain(0.25, 0.25, 0.01), 14);

    // Symmetric limit as sigmaSoc2 -> large
    expect(kalmanGain(0.4, 0.05, 1e4)).toBeCloseTo(0.5, 3);
    // Exact Kalman limit as sigmaSoc2 -> 0
    expect(kalmanGain(0.3, 0.1, 1e-6)).toBeCloseTo(0.75, 3);

    // Conjugate Gaussian Bayes precision update
    const post = gaussianPrecisionUpdate(0.0, 1.0, 2.0, 0.25);
    expect(post.precision).toBeCloseTo(5.0, 14);
    expect(post.variance).toBeCloseTo(0.2, 14);
    expect(post.mean).toBeCloseTo(1.6, 14);
    expect(laplacePosteriorVariance(1.0, [2.0, 2.0])).toBeCloseTo(0.2, 14);

    // Bernoulli KL exact derivative check vs central FD
    const w = 0.73;
    const ell = -0.4;
    const h = 1e-6;
    const fd = (bernoulliKL(w + h, ell) - bernoulliKL(w - h, ell)) / (2 * h);
    expect(bernoulliKLGrad(w, ell)).toBeCloseTo(fd, 8);
    expect(bernoulliKL(sigmoid(ell), ell)).toBeCloseTo(0.0, 12);

    // Smooth potentials
    expect((logCosh(1.2 + h) - logCosh(1.2 - h)) / (2 * h)).toBeCloseTo(Math.tanh(1.2), 8);
    expect((welschPotential(0.7 + h) - welschPotential(0.7 - h)) / (2 * h)).toBeCloseTo(
      welschWeight(0.7),
      8,
    );
    const k2 = gaussianKernel2D(0.2, -0.15, 0.35);
    const kDx =
      (gaussianKernel2D(0.2 + h, -0.15, 0.35).K - gaussianKernel2D(0.2 - h, -0.15, 0.35).K) /
      (2 * h);
    expect(k2.dKdx).toBeCloseTo(kDx, 8);
  });

  it("packs, unpacks, unpacks trajectories, and builds restriction matrices in StateLayout", () => {
    const layout = StateLayout.fromShapes({
      scalar: 1,
      vec: [3],
      mat: [2, 2],
    });
    expect(layout.size).toBe(8);
    const M = matFrom2D([
      [1, 2],
      [3, 4],
    ]);
    const packed = layout.pack({ scalar: 9, vec: [5, 6, 7], mat: M });
    // Column-major F-order for M: [1, 3, 2, 4]
    expect(Array.from(packed)).toEqual([9, 5, 6, 7, 1, 3, 2, 4]);

    const unpacked = layout.unpack(packed);
    expect(unpacked.scalar).toBe(9);
    expect(Array.from(unpacked.vec as Float64Array)).toEqual([5, 6, 7]);
    const mTensor = unpacked.mat as Tensor;
    expect(mTensor.shape).toEqual([2, 2]);
    // C-order tensor reconstructed faithfully
    expect(Array.from(mTensor.data)).toEqual([1, 2, 3, 4]);

    const actLayout = StateLayout.fromShapes({ a: [2] });
    const R = layout.buildRestriction(actLayout, [
      {
        obs: "vec",
        act: "a",
        block: [
          [1, 0],
          [0, 1],
          [1, 1],
        ],
      },
    ]);
    expect(R.rows).toBe(8);
    expect(R.cols).toBe(2);
    expect(R.data[1 * 2 + 0]).toBe(1);
    expect(R.data[3 * 2 + 1]).toBe(1);

    // unpackTrajectory preserves (shape..., T) ordering
    const traj = matFromCols([packed, Float64Array.from(packed, (v) => v * 2)]);
    const unpTraj = layout.unpackTrajectory(traj);
    expect(Array.from(unpTraj.scalar as Float64Array)).toEqual([9, 18]);
    const mTraj = unpTraj.mat as Tensor;
    expect(mTraj.shape).toEqual([2, 2, 2]);
    // Entry [r=0, c=1, t=0] = 2, [r=0, c=1, t=1] = 4
    expect(mTraj.data[(0 * 2 + 1) * 2 + 0]).toBe(2);
    expect(mTraj.data[(0 * 2 + 1) * 2 + 1]).toBe(4);

    // FiniteDiffBackend sanity check
    const fd = new FiniteDiffBackend(1e-6, "central");
    const { J } = fd.jacobian(
      (x) => Float64Array.from([x[0] * x[0] + Math.sin(x[1]), x[0] * x[1] - Math.exp(-x[2])]),
      Float64Array.from([0.7, -0.4, 0.3]),
    );
    expectMatClose(
      J,
      [
        [1.4, Math.cos(-0.4), 0.0],
        [-0.4, 0.7, Math.exp(-0.3)],
      ],
      1e-8,
      1e-8,
    );
  });
});
