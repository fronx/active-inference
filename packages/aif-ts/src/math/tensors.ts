/**
 * Multidimensional tensor contractions, special functions (`gammaln`, `digamma`),
 * and Dirichlet / expected-information-gain utilities (SPM12 MDP math).
 *
 * All tensors use C-order (row-major) Float64Array storage.
 */

import { type Matrix, type Tensor, isMatrix, isTensor } from "./linalg.js";

// ---------------------------------------------------------------------------
// Tensor constructors & indexing helpers
// ---------------------------------------------------------------------------

export function tensorSize(shape: readonly number[]): number {
  let prod = 1;
  for (let i = 0; i < shape.length; i++) prod *= shape[i];
  return prod;
}

export function tensor(shape: readonly number[], data?: Float64Array | ArrayLike<number>): Tensor {
  const n = tensorSize(shape);
  if (data === undefined) return { shape: [...shape], data: new Float64Array(n) };
  if (data.length !== n) {
    throw new Error(`Tensor data length ${data.length} does not match shape (${shape.join(", ")}).`);
  }
  return {
    shape: [...shape],
    data: data instanceof Float64Array ? data : Float64Array.from(data),
  };
}

export function tensorZeros(shape: readonly number[]): Tensor {
  return { shape: [...shape], data: new Float64Array(tensorSize(shape)) };
}

export function tensorFull(shape: readonly number[], value: number): Tensor {
  const data = new Float64Array(tensorSize(shape));
  data.fill(value);
  return { shape: [...shape], data };
}

export function tensorClone(t: Tensor): Tensor {
  return { shape: [...t.shape], data: new Float64Array(t.data) };
}

export function tensorReshape(t: Tensor, shape: readonly number[]): Tensor {
  const n = tensorSize(shape);
  if (n !== t.data.length) {
    throw new Error(`Cannot reshape tensor of size ${t.data.length} to (${shape.join(", ")}).`);
  }
  return { shape: [...shape], data: new Float64Array(t.data) };
}

export function asTensor(input: Tensor | Matrix | Float64Array | number | unknown[]): Tensor {
  if (isTensor(input)) return input;
  if (isMatrix(input)) return { shape: [input.rows, input.cols], data: new Float64Array(input.data) };
  if (input instanceof Float64Array) return { shape: [input.length], data: new Float64Array(input) };
  if (typeof input === "number") return { shape: [], data: Float64Array.from([input]) };
  return tensorFromNested(input);
}

/** Convert arbitrarily nested JSON number arrays into a C-order `Tensor`. */
export function tensorFromNested(nested: unknown): Tensor {
  if (typeof nested === "number") {
    return { shape: [], data: Float64Array.from([nested]) };
  }
  if (!Array.isArray(nested)) {
    throw new Error("tensorFromNested expects a number or nested array of numbers.");
  }
  const shape: number[] = [];
  let cur: unknown = nested;
  while (Array.isArray(cur)) {
    shape.push(cur.length);
    cur = cur.length > 0 ? cur[0] : 0;
  }
  const total = tensorSize(shape);
  const data = new Float64Array(total);
  let pos = 0;
  const fill = (node: unknown, depth: number): void => {
    if (depth === shape.length) {
      data[pos++] = node as number;
      return;
    }
    const arr = node as unknown[];
    if (arr.length !== shape[depth]) {
      throw new Error(`Ragged nested array at depth ${depth}: expected ${shape[depth]}, got ${arr.length}.`);
    }
    for (let i = 0; i < arr.length; i++) fill(arr[i], depth + 1);
  };
  fill(nested, 0);
  return { shape, data };
}

export function tensorToNested(t: Tensor): unknown {
  const { shape, data } = t;
  if (shape.length === 0) return data[0] ?? 0;
  const build = (dim: number, offset: number): unknown[] => {
    const len = shape[dim];
    if (dim === shape.length - 1) {
      const out = new Array<number>(len);
      for (let i = 0; i < len; i++) out[i] = data[offset + i];
      return out;
    }
    let stride = 1;
    for (let k = dim + 1; k < shape.length; k++) stride *= shape[k];
    const out = new Array<unknown>(len);
    for (let i = 0; i < len; i++) out[i] = build(dim + 1, offset + i * stride);
    return out;
  };
  return build(0, 0);
}

export function tensorGet(t: Tensor, indices: readonly number[]): number {
  let idx = 0;
  for (let d = 0; d < t.shape.length; d++) {
    idx = idx * t.shape[d] + indices[d];
  }
  return t.data[idx];
}

export function tensorSet(t: Tensor, indices: readonly number[], value: number): void {
  let idx = 0;
  for (let d = 0; d < t.shape.length; d++) {
    idx = idx * t.shape[d] + indices[d];
  }
  t.data[idx] = value;
}

// ---------------------------------------------------------------------------
// Special functions: Lanczos gammaln & asymptotic digamma (float64 precision)
// ---------------------------------------------------------------------------

const LANCZOS_G = 7;
const LANCZOS_P = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];
const HALF_LOG_2PI = 0.5 * Math.log(2.0 * Math.PI);

/** Log-Gamma function `ln(Gamma(z))` accurate to `< 1e-14` for all `z > 0`. */
export function gammaln(z: number): number {
  if (!(z > 0)) return Number.NaN;
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - gammaln(1.0 - z);
  }
  const x = z - 1.0;
  let a = LANCZOS_P[0];
  for (let i = 1; i < LANCZOS_P.length; i++) {
    a += LANCZOS_P[i] / (x + i);
  }
  const t = x + LANCZOS_G + 0.5;
  return HALF_LOG_2PI + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Digamma function `psi(z) = d/dz ln(Gamma(z))` accurate to `< 1e-14` for all `z > 0`. */
export function digamma(zInput: number): number {
  if (!(zInput > 0)) return Number.NaN;
  let z = zInput;
  let result = 0.0;
  while (z < 10.0) {
    result -= 1.0 / z;
    z += 1.0;
  }
  const r = 1.0 / z;
  const r2 = r * r;
  // Asymptotic expansion: ln(z) - 1/(2z) - sum_{k=1}^7 (B_{2k} / (2k)) * z^{-2k}
  const poly =
    1 / 12 -
    r2 *
      (1 / 120 -
        r2 *
          (1 / 252 -
            r2 * (1 / 240 - r2 * (1 / 132 - r2 * (691 / 32760 - r2 * (1 / 12))))));
  return result + Math.log(z) - 0.5 * r - r2 * poly;
}

// ---------------------------------------------------------------------------
// SPM12 discrete MDP tensor & Dirichlet primitives
// ---------------------------------------------------------------------------

/** Elementwise log with small floor (port of `spm_log` in `spm_MDP_VB_X`). */
export function spmLog(x: Float64Array, eps?: number): Float64Array;
export function spmLog(x: Tensor, eps?: number): Tensor;
export function spmLog(x: Float64Array | Tensor, eps = 1e-16): Float64Array | Tensor {
  if (x instanceof Float64Array) {
    const out = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = Math.log(x[i] + eps);
    return out;
  }
  const out = new Float64Array(x.data.length);
  for (let i = 0; i < out.length; i++) out[i] = Math.log(x.data[i] + eps);
  return { shape: [...x.shape], data: out };
}

/** Normalize probability columns along axis 0; zero-sum columns become uniform (port of `spm_norm`). */
export function colNormVec(v: ArrayLike<number>): Float64Array {
  const n = v.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += v[i];
  if (sum === 0 || !Number.isFinite(sum)) {
    out.fill(1.0 / n);
    return out;
  }
  const inv = 1.0 / sum;
  for (let i = 0; i < n; i++) {
    const val = v[i] * inv;
    out[i] = Number.isFinite(val) ? val : 1.0 / n;
  }
  return out;
}

/** Normalize probability columns along axis 0 of a Tensor; zero-sum columns become uniform. */
export function colNorm(A: Tensor): Tensor;
export function colNorm(A: Float64Array): Float64Array;
export function colNorm(A: Tensor | Float64Array): Tensor | Float64Array {
  if (A instanceof Float64Array) return colNormVec(A);
  if (A.data.length === 0 || A.shape.length === 0) return tensorClone(A);
  const lead = A.shape[0];
  const rest = A.data.length / lead;
  const out = new Float64Array(A.data.length);
  const uniform = 1.0 / lead;
  for (let col = 0; col < rest; col++) {
    let sum = 0;
    for (let r = 0; r < lead; r++) sum += A.data[r * rest + col];
    if (sum === 0 || !Number.isFinite(sum)) {
      for (let r = 0; r < lead; r++) out[r * rest + col] = uniform;
    } else {
      const inv = 1.0 / sum;
      for (let r = 0; r < lead; r++) {
        const val = A.data[r * rest + col] * inv;
        out[r * rest + col] = Number.isFinite(val) ? val : uniform;
      }
    }
  }
  return { shape: [...A.shape], data: out };
}

/** Parameter novelty weight `0.5 * (1/sum(a, 0) - 1/a)` (port of `spm_wnorm`). */
export function dirichletNovelty(a: Float64Array): Float64Array;
export function dirichletNovelty(a: Tensor): Tensor;
export function dirichletNovelty(a: Float64Array | Tensor): Float64Array | Tensor {
  const eps = 1e-16;
  if (a instanceof Float64Array) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] + eps;
    const invSum = 1.0 / sum;
    const out = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = 0.5 * (invSum - 1.0 / (a[i] + eps));
    return out;
  }
  const lead = a.shape[0];
  const rest = a.data.length / lead;
  const out = new Float64Array(a.data.length);
  for (let col = 0; col < rest; col++) {
    let sum = 0;
    for (let r = 0; r < lead; r++) sum += a.data[r * rest + col] + eps;
    const invSum = 1.0 / sum;
    for (let r = 0; r < lead; r++) {
      out[r * rest + col] = 0.5 * (invSum - 1.0 / (a.data[r * rest + col] + eps));
    }
  }
  return { shape: [...a.shape], data: out };
}

/** Contract a single axis of a C-order Tensor against a 1D vector. */
function contractAxis(t: Tensor, axis: number, vec: ArrayLike<number>): Tensor {
  const ndim = t.shape.length;
  if (axis < 0 || axis >= ndim) {
    throw new Error(`Invalid contraction axis ${axis} for shape (${t.shape.join(", ")}).`);
  }
  const axisLen = t.shape[axis];
  if (vec.length !== axisLen) {
    throw new Error(`Contraction length mismatch on axis ${axis}: tensor=${axisLen}, vec=${vec.length}.`);
  }

  let outer = 1;
  for (let d = 0; d < axis; d++) outer *= t.shape[d];
  let inner = 1;
  for (let d = axis + 1; d < ndim; d++) inner *= t.shape[d];

  const newShape = t.shape.filter((_, d) => d !== axis);
  const out = new Float64Array(outer * inner);
  const src = t.data;

  for (let o = 0; o < outer; o++) {
    const oSrcBase = o * axisLen * inner;
    const oDstBase = o * inner;
    for (let k = 0; k < axisLen; k++) {
      const vk = vec[k];
      if (vk === 0) continue;
      const kSrcBase = oSrcBase + k * inner;
      for (let i = 0; i < inner; i++) {
        out[oDstBase + i] += src[kSrcBase + i] * vk;
      }
    }
  }
  return { shape: newShape, data: out };
}

/**
 * Multidimensional inner product over trailing (or leading) axes (port of `spm_dot`).
 *
 * - If `x` is a single `Float64Array`, contracts over axis 0 of `X`.
 * - If `x` is a list of `k` `Float64Array` vectors, contracts over the trailing `k` axes of `X`.
 * - If `omitAxis` (0-based index into `x`) is provided, skips contracting that vector.
 */
export function tensorDot(
  X: Tensor,
  x: Float64Array | readonly Float64Array[],
  omitAxis?: number,
): Tensor {
  const vecs: Float64Array[] = [];
  const dims: number[] = [];

  if (x instanceof Float64Array) {
    if (omitAxis !== 0) {
      vecs.push(x);
      dims.push(0);
    }
  } else {
    const startAxis = X.shape.length - x.length;
    for (let i = 0; i < x.length; i++) {
      if (omitAxis !== undefined && i === omitAxis) continue;
      vecs.push(x[i]);
      dims.push(startAxis + i);
    }
  }

  // Contract from highest axis downward so lower axis indices stay valid
  const pairs = dims
    .map((axis, idx) => ({ axis, vec: vecs[idx] }))
    .sort((a, b) => b.axis - a.axis);

  let res = X;
  for (const { axis, vec } of pairs) {
    res = contractAxis(res, axis, vec);
  }
  return res;
}

/** Multidimensional outer product (port of `spm_cross`). */
export function tensorCross(
  ...items: readonly (Tensor | Float64Array | readonly (Tensor | Float64Array)[])[]
): Tensor {
  const flat: Tensor[] = [];
  for (const item of items) {
    if (Array.isArray(item)) {
      for (const sub of item) {
        flat.push(sub instanceof Float64Array ? { shape: [sub.length], data: sub } : sub);
      }
    } else if (item instanceof Float64Array) {
      flat.push({ shape: [item.length], data: item });
    } else {
      flat.push(item as Tensor);
    }
  }
  if (flat.length === 0) return { shape: [], data: Float64Array.from([1.0]) };

  let res = tensorClone(flat[0]);
  for (let i = 1; i < flat.length; i++) {
    const nxt = flat[i];
    const n1 = res.data.length;
    const n2 = nxt.data.length;
    const out = new Float64Array(n1 * n2);
    for (let a = 0; a < n1; a++) {
      const av = res.data[a];
      const off = a * n2;
      for (let b = 0; b < n2; b++) {
        out[off + b] = av * nxt.data[b];
      }
    }
    res = { shape: [...res.shape, ...nxt.shape], data: out };
  }
  return res;
}

/**
 * Bayesian surprise / mutual information `I(O; S)` (port of `spm_MDP_G`).
 * Matches SPM12's `exp(-16)` log floor and active support threshold.
 */
export function expectedInfoGain(AList: readonly Tensor[], qxList: readonly Float64Array[]): number {
  const eps = Math.exp(-16.0);
  const qx = tensorCross(qxList).data;
  const nStates = qx.length;

  const active: number[] = [];
  for (let i = 0; i < nStates; i++) {
    if (qx[i] > eps) active.push(i);
  }
  if (active.length === 0) return 0.0;

  const Ng = AList.length;
  const No = AList.map((Ag) => Ag.shape[0]);
  let totalO = 1;
  for (let g = 0; g < Ng; g++) totalO *= No[g];

  let G = 0.0;
  const qo = new Float64Array(totalO);

  for (const idx of active) {
    // Build joint outcome vector po = outer(A_0[:, idx], A_1[:, idx], ...)
    let po = new Float64Array(No[0]);
    for (let o = 0; o < No[0]; o++) {
      po[o] = AList[0].data[o * nStates + idx];
    }
    for (let g = 1; g < Ng; g++) {
      const Ag = AList[g];
      const noG = No[g];
      const next = new Float64Array(po.length * noG);
      for (let a = 0; a < po.length; a++) {
        const pa = po[a];
        const off = a * noG;
        for (let b = 0; b < noG; b++) {
          next[off + b] = pa * Ag.data[b * nStates + idx];
        }
      }
      po = next;
    }

    const w = qx[idx];
    let dotLog = 0;
    for (let i = 0; i < totalO; i++) {
      const pi = po[i];
      qo[i] += w * pi;
      dotLog += pi * Math.log(pi + eps);
    }
    G += w * dotLog;
  }

  let qoLog = 0;
  for (let i = 0; i < totalO; i++) {
    qoLog += qo[i] * Math.log(qo[i] + eps);
  }
  return G - qoLog;
}

/** Log multivariate beta function over axis 0, skipping exact zeros (port of `spm_betaln`). */
export function spmBetaln(z: Tensor | Float64Array): Tensor {
  const t = z instanceof Float64Array ? { shape: [z.length], data: z } : z;
  if (t.shape.length === 1) {
    let sumG = 0;
    let sumVal = 0;
    let count = 0;
    for (let i = 0; i < t.data.length; i++) {
      const v = t.data[i];
      if (v !== 0.0) {
        sumG += gammaln(v);
        sumVal += v;
        count++;
      }
    }
    const val = count === 0 ? 0.0 : sumG - gammaln(sumVal);
    return { shape: [], data: Float64Array.from([val]) };
  }
  const lead = t.shape[0];
  const rest = t.data.length / lead;
  const out = new Float64Array(rest);
  for (let col = 0; col < rest; col++) {
    let sumG = 0;
    let sumVal = 0;
    let count = 0;
    for (let r = 0; r < lead; r++) {
      const v = t.data[r * rest + col];
      if (v !== 0.0) {
        sumG += gammaln(v);
        sumVal += v;
        count++;
      }
    }
    out[col] = count === 0 ? 0.0 : sumG - gammaln(sumVal);
  }
  return { shape: [1, ...t.shape.slice(1)], data: out };
}

/** Normalized digamma `psi(A) - psi(sum(A, axis=0))` (port of `spm_psi`). */
export function spmPsi(A: Float64Array): Float64Array;
export function spmPsi(A: Tensor): Tensor;
export function spmPsi(A: Float64Array | Tensor): Float64Array | Tensor {
  if (A instanceof Float64Array) {
    let sum = 0;
    for (let i = 0; i < A.length; i++) sum += A[i];
    const psiSum = digamma(sum);
    const out = new Float64Array(A.length);
    for (let i = 0; i < A.length; i++) out[i] = digamma(A[i]) - psiSum;
    return out;
  }
  const lead = A.shape[0];
  const rest = A.data.length / lead;
  const out = new Float64Array(A.data.length);
  for (let col = 0; col < rest; col++) {
    let sum = 0;
    for (let r = 0; r < lead; r++) sum += A.data[r * rest + col];
    const psiSum = digamma(sum);
    for (let r = 0; r < lead; r++) {
      out[r * rest + col] = digamma(A.data[r * rest + col]) - psiSum;
    }
  }
  return { shape: [...A.shape], data: out };
}

/** KL divergence `KL(Dir(q) || Dir(p))` summed over columns (port of `spm_KL_dir`). */
export function klDirichlet(q: Tensor | Float64Array, p: Tensor | Float64Array): number {
  const qt = q instanceof Float64Array ? { shape: [q.length], data: q } : q;
  const pt = p instanceof Float64Array ? { shape: [p.length], data: p } : p;

  const qShiftData = new Float64Array(qt.data.length);
  for (let i = 0; i < qt.data.length; i++) qShiftData[i] = qt.data[i] + 1.0 / 32.0;
  const qShift: Tensor = { shape: [...qt.shape], data: qShiftData };

  const bp = spmBetaln(pt).data;
  const bq = spmBetaln(qt).data;
  const psiQ = spmPsi(qShift).data;

  const lead = qt.shape[0];
  const rest = qt.data.length / lead;
  let total = 0.0;
  for (let col = 0; col < rest; col++) {
    let inner = 0.0;
    for (let r = 0; r < lead; r++) {
      const idx = r * rest + col;
      inner += (pt.data[idx] - qt.data[idx]) * psiQ[idx];
    }
    total += bp[col] - bq[col] - inner;
  }
  return total;
}
