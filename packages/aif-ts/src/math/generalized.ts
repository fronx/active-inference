/**
 * Generalized-coordinate operators and local-linearization integrator (SPM12 DEM math).
 *
 * Faithful ports of `spm_DEM_R`, `spm_DEM_T`, `spm_DEM_embed`, `spm_dx`, and `spm_DEM_z`.
 */

import { type Rng, createRng, randn } from "../core/types.js";
import {
  type Matrix,
  type MatrixLike,
  asMatrix,
  matDiag,
  matExpm,
  matEye,
  matFrobNorm,
  matGetDiag,
  matInv,
  matMul,
  matOneNorm,
  matScale,
  matSqrtmSpd,
  matTranspose,
  matVec,
  matZeros,
  pinv,
  spmLogDet,
} from "./linalg.js";

export type AutocorrelationForm = "Gaussian" | "1/f";

/** Wrapper matching SPM12's `{t}` cell-argument regularization mode in `spm_dx`. */
export class RegularizedStep {
  public readonly value: number | Float64Array;

  constructor(value: number | Float64Array) {
    this.value = value;
  }
}

export function regularizedStep(value: number | Float64Array): RegularizedStep {
  return new RegularizedStep(value);
}

function factorial(n: number): number {
  let acc = 1;
  for (let i = 2; i <= n; i++) acc *= i;
  return acc;
}

/**
 * Precision and covariance of temporal derivatives of a smooth process (port of `spm_DEM_R`).
 *
 * @param n Truncation order (number of generalized coordinates, i.e., `E.n + 1`).
 * @param s Temporal smoothness (s.d. of Gaussian kernel in time bins), or `null` for zeros.
 * @param form Autocorrelation form: `"Gaussian"` or `"1/f"`.
 * @returns `{ R, V }` of `(n, n)` precision and covariance matrices.
 */
export function generalizedPrecision(
  n: number,
  s: number | null,
  form: AutocorrelationForm = "Gaussian",
): { readonly R: Matrix; readonly V: Matrix } {
  if (n === 0) {
    return { R: matZeros(0, 0), V: matZeros(0, 0) };
  }
  if (s === null) {
    return { R: matZeros(n, n), V: matZeros(n, n) };
  }
  const sEff = s === 0.0 ? Math.exp(-8.0) : s;

  const r = new Float64Array(2 * n - 1);
  if (form === "Gaussian") {
    const x = Math.SQRT2 * sEff;
    let cum = 1.0;
    for (let k = 0; k < n; k++) {
      cum *= 1.0 - 2.0 * k;
      r[2 * k] = cum / Math.pow(x, 2 * k);
    }
  } else if (form === "1/f") {
    const x = 8.0 * sEff * sEff;
    for (let k = 0; k < n; k++) {
      const sign = k % 2 === 0 ? 1.0 : -1.0;
      // gamma(2k + 1) = (2k)!
      r[2 * k] = (sign * factorial(2 * k)) / Math.pow(x, 2 * k);
    }
  } else {
    throw new Error(`Unknown autocorrelation form: ${String(form)}`);
  }

  const V = matZeros(n, n);
  let sign = 1.0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      V.data[i * n + j] = sign * r[i + j];
    }
    sign = -sign;
  }

  const R = matInv(V);
  return { R, V };
}

/** Temporal delay operator in generalized coordinates (port of `spm_DEM_T`). */
export function delayOperator(n: number, dt: number): Matrix {
  if (n === 0) return matZeros(0, 0);
  const D = matScale(matEye(n, n, 1), dt);
  return matExpm(D);
}

/**
 * Embed time-series matrix `Y` `(q x N)` into `n` generalized derivatives at 1-based bin `t`.
 *
 * Faithful port of `spm_DEM_embed(Y, n, t, dt, d)`.
 */
export function temporalEmbed(
  YInput: MatrixLike,
  n: number,
  t: number,
  dt = 1.0,
  d: number | Float64Array = 0.0,
): Float64Array[] {
  const Y = asMatrix(YInput);
  const q = Y.rows;
  const N = Y.cols;
  const out: Float64Array[] = Array.from({ length: n }, () => new Float64Array(q));
  if (q === 0 || n === 0) return out;

  const dArr = typeof d === "number" ? Float64Array.from([d]) : d;
  const facts = new Float64Array(n);
  for (let j = 0; j < n; j++) facts[j] = factorial(j);

  for (let pIdx = 0; pIdx < dArr.length; pIdx++) {
    const delayVal = dArr[pIdx];
    const s = (t - delayVal) / dt;
    const shift = Math.trunc(s - (n + 1.0) / 2.0);
    const kMin = 1 + shift;
    const x = s - kMin + 1.0;

    const kClamped = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      let kv = i + 1 + shift;
      if (kv < 1) kv = 1;
      if (kv > N) kv = N;
      kClamped[i] = kv - 1;
    }

    const T = matZeros(n, n);
    for (let i = 0; i < n; i++) {
      const delta = (i + 1 - x) * dt;
      let pow = 1.0;
      for (let j = 0; j < n; j++) {
        T.data[i * n + j] = pow / facts[j];
        pow *= delta;
      }
    }
    const E = matInv(T);

    if (dArr.length === q) {
      const win = new Float64Array(n);
      for (let i = 0; i < n; i++) win[i] = Y.data[pIdx * N + kClamped[i]];
      const emb = matVec(E, win);
      for (let i = 0; i < n; i++) out[i][pIdx] = emb[i];
    } else {
      // window is (q x n), out[i] = window @ E[i, :]
      for (let i = 0; i < n; i++) {
        const eOff = i * n;
        for (let r = 0; r < q; r++) {
          let sum = 0;
          const yOff = r * N;
          for (let c = 0; c < n; c++) {
            sum += Y.data[yOff + kClamped[c]] * E.data[eOff + c];
          }
          out[i][r] = sum;
        }
      }
      return out;
    }
  }
  return out;
}

/**
 * Local linearization update `dx = (expm(dfdx * t) - I) @ inv(dfdx) @ f` (port of `spm_dx`).
 */
export function localLinearize(
  dfdxInput: MatrixLike,
  f: ArrayLike<number>,
  t: number | RegularizedStep | Float64Array = Infinity,
): Float64Array {
  const n = f.length;
  if (n === 0) return new Float64Array(0);
  const J = asMatrix(dfdxInput);

  let tScalar: number | null = null;
  let tVec: Float64Array | null = null;

  if (t instanceof RegularizedStep) {
    if (typeof t.value === "number") {
      tScalar = Math.exp(t.value - spmLogDet(J) / n);
    } else {
      tVec = new Float64Array(n);
      const diag = matGetDiag(J);
      for (let i = 0; i < n; i++) {
        tVec[i] = Math.exp(t.value[i] - Math.log(-diag[i]));
      }
    }
  } else if (typeof t === "number") {
    tScalar = t;
  } else {
    tVec = t;
  }

  let minT = Infinity;
  if (tScalar !== null) {
    minT = tScalar;
  } else if (tVec !== null) {
    for (let i = 0; i < tVec.length; i++) {
      if (tVec[i] < minT) minT = tVec[i];
    }
  }

  if (minT > Math.exp(16.0)) {
    const Jpinv = pinv(J);
    const res = matVec(Jpinv, f);
    for (let i = 0; i < n; i++) res[i] = -res[i];
    return res;
  }

  // Augmented (n + 1) x (n + 1) matrix exponential
  const m = n + 1;
  const aug = matZeros(m, m);
  if (tScalar !== null) {
    for (let r = 0; r < n; r++) {
      aug.data[(r + 1) * m] = tScalar * f[r];
      const dstOff = (r + 1) * m + 1;
      const srcOff = r * n;
      for (let c = 0; c < n; c++) {
        aug.data[dstOff + c] = tScalar * J.data[srcOff + c];
      }
    }
  } else if (tVec !== null) {
    for (let r = 0; r < n; r++) {
      const tr = tVec[r];
      aug.data[(r + 1) * m] = tr * f[r];
      const dstOff = (r + 1) * m + 1;
      const srcOff = r * n;
      for (let c = 0; c < n; c++) {
        aug.data[dstOff + c] = tr * J.data[srcOff + c];
      }
    }
  }

  const expAug = matExpm(aug);
  const dx = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    dx[r] = expAug.data[(r + 1) * m];
  }
  return dx;
}

/**
 * Generate temporally smooth hierarchical innovations (port of `spm_DEM_z`).
 */
export function smoothInnovations(
  levelPrecisionsV: readonly Matrix[],
  levelPrecisionsW: readonly Matrix[],
  nSteps: number,
  smoothness: number,
  dt = 1.0,
  rng: Rng = createRng(0),
): { readonly z: Matrix[]; readonly w: Matrix[] } {
  const s = smoothness + Math.exp(-16.0);
  const col0 = new Float64Array(nSteps);
  const inv2s2 = 1.0 / (2.0 * s * s);
  for (let i = 0; i < nSteps; i++) {
    const ti = i * dt;
    col0[i] = Math.exp(-ti * ti * inv2s2);
  }

  // Toeplitz matrix K with symmetric Gaussian kernel, then column-normalized by row L2 norm
  const Kraw = matZeros(nSteps, nSteps);
  for (let r = 0; r < nSteps; r++) {
    for (let c = 0; c < nSteps; c++) {
      Kraw.data[r * nSteps + c] = col0[Math.abs(r - c)];
    }
  }
  const KKT = matMul(Kraw, matTranspose(Kraw));
  const norms = new Float64Array(nSteps);
  for (let i = 0; i < nSteps; i++) norms[i] = Math.sqrt(KKT.data[i * nSteps + i]);
  const K = matZeros(nSteps, nSteps);
  for (let r = 0; r < nSteps; r++) {
    for (let c = 0; c < nSteps; c++) {
      K.data[r * nSteps + c] = Kraw.data[r * nSteps + c] / norms[c];
    }
  }

  const randomNormalMatrix = (rows: number, cols: number): Matrix => {
    const data = new Float64Array(rows * cols);
    for (let i = 0; i < data.length; i++) data[i] = randn(rng);
    return { rows, cols, data };
  };

  const highPrec = Math.exp(16.0);
  const zList: Matrix[] = [];
  const wList: Matrix[] = [];

  for (let lv = 0; lv < levelPrecisionsV.length; lv++) {
    const Pv = levelPrecisionsV[lv];
    const Pw = levelPrecisionsW[lv];

    if (Pv.rows === 0) {
      zList.push(matZeros(0, nSteps));
    } else {
      const pNorm = matOneNorm(Pv);
      if (pNorm === 0.0) {
        zList.push(matMul(randomNormalMatrix(Pv.rows, nSteps), K));
      } else if (pNorm >= highPrec) {
        zList.push(matZeros(Pv.rows, nSteps));
      } else {
        const covSqrt = matSqrtmSpd(matInv(Pv));
        zList.push(matMul(matMul(covSqrt, randomNormalMatrix(Pv.rows, nSteps)), K));
      }
    }

    if (Pw.rows === 0) {
      wList.push(matZeros(0, nSteps));
    } else {
      const pNorm = matOneNorm(Pw);
      if (pNorm === 0.0) {
        wList.push(matScale(matMul(randomNormalMatrix(Pw.rows, nSteps), K), dt));
      } else if (pNorm >= highPrec) {
        wList.push(matZeros(Pw.rows, nSteps));
      } else {
        const covSqrt = matSqrtmSpd(matInv(Pw));
        wList.push(matScale(matMul(matMul(covSqrt, randomNormalMatrix(Pw.rows, nSteps)), K), dt));
      }
    }
  }

  // Silence unused import warning if any
  void matDiag;
  void matFrobNorm;
  return { z: zList, w: wList };
}
