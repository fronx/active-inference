/**
 * Pure TypeScript Float64Array linear algebra and SPM12 numerical stabilization primitives.
 *
 * Zero runtime dependencies; browser and Node compatible.
 * Matrices use row-major Float64Array storage: entry (r, c) is at `data[r * cols + c]`.
 */

export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  /** Row-major flat buffer of length `rows * cols`. */
  readonly data: Float64Array;
}

export interface Tensor {
  readonly shape: readonly number[];
  /** C-order (row-major) flat buffer of length `prod(shape)`. */
  readonly data: Float64Array;
}

export type MatrixLike = Matrix | readonly (readonly number[])[];

// ---------------------------------------------------------------------------
// IEEE-754 floating-point utilities
// ---------------------------------------------------------------------------

const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u64View = new BigUint64Array(_f64Buf);

/** Machine epsilon for IEEE-754 float64 (~2.220446049250313e-16). */
export const EPS64 = 2.220446049250313e-16;

/** Exact distance to next representable IEEE-754 float64 (matches MATLAB `eps(x)` / `np.spacing(x)`). */
export function spacing(x: number): number {
  const ax = Math.abs(x);
  if (!Number.isFinite(ax)) return Number.NaN;
  if (ax === 0) return Number.MIN_VALUE;
  _f64View[0] = ax;
  _u64View[0] = _u64View[0] + 1n;
  return _f64View[0] - ax;
}

// ---------------------------------------------------------------------------
// Matrix & vector constructors / converters
// ---------------------------------------------------------------------------

export function isMatrix(v: unknown): v is Matrix {
  return (
    typeof v === "object" &&
    v !== null &&
    "rows" in v &&
    "cols" in v &&
    "data" in v &&
    (v as Matrix).data instanceof Float64Array
  );
}

export function isTensor(v: unknown): v is Tensor {
  return (
    typeof v === "object" &&
    v !== null &&
    "shape" in v &&
    "data" in v &&
    Array.isArray((v as Tensor).shape) &&
    (v as Tensor).data instanceof Float64Array
  );
}

export function mat(rows: number, cols: number, data?: Float64Array | ArrayLike<number>): Matrix {
  const n = rows * cols;
  if (data === undefined) {
    return { rows, cols, data: new Float64Array(n) };
  }
  if (data.length !== n) {
    throw new Error(`Matrix data length ${data.length} does not match shape (${rows}, ${cols}).`);
  }
  return {
    rows,
    cols,
    data: data instanceof Float64Array ? data : Float64Array.from(data),
  };
}

export function matZeros(rows: number, cols: number): Matrix {
  return { rows, cols, data: new Float64Array(rows * cols) };
}

export function matEye(rows: number, cols: number = rows, k: number = 0): Matrix {
  const out = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const c = r + k;
    if (c >= 0 && c < cols) {
      out[r * cols + c] = 1.0;
    }
  }
  return { rows, cols, data: out };
}

export function matDiag(diag: ArrayLike<number>): Matrix {
  const n = diag.length;
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    out[i * n + i] = diag[i];
  }
  return { rows: n, cols: n, data: out };
}

export function matGetDiag(A: Matrix): Float64Array {
  const n = Math.min(A.rows, A.cols);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = A.data[i * A.cols + i];
  }
  return out;
}

export function matClone(A: Matrix): Matrix {
  return { rows: A.rows, cols: A.cols, data: new Float64Array(A.data) };
}

export function matFrom2D(rows2d: readonly (readonly number[])[]): Matrix {
  const rows = rows2d.length;
  if (rows === 0) return matZeros(0, 0);
  const cols = rows2d[0].length;
  const data = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const row = rows2d[r];
    if (row.length !== cols) {
      throw new Error(`Ragged 2D array: row ${r} has length ${row.length}, expected ${cols}.`);
    }
    const off = r * cols;
    for (let c = 0; c < cols; c++) {
      data[off + c] = row[c];
    }
  }
  return { rows, cols, data };
}

export function asMatrix(input: MatrixLike): Matrix {
  return isMatrix(input) ? input : matFrom2D(input);
}

export function matTo2D(A: Matrix): number[][] {
  const out: number[][] = new Array(A.rows);
  for (let r = 0; r < A.rows; r++) {
    const row = new Array<number>(A.cols);
    const off = r * A.cols;
    for (let c = 0; c < A.cols; c++) {
      row[c] = A.data[off + c];
    }
    out[r] = row;
  }
  return out;
}

export function matGet(A: Matrix, r: number, c: number): number {
  return A.data[r * A.cols + c];
}

export function matSet(A: Matrix, r: number, c: number, value: number): void {
  A.data[r * A.cols + c] = value;
}

export function matRow(A: Matrix, r: number): Float64Array {
  return A.data.slice(r * A.cols, (r + 1) * A.cols);
}

export function matCol(A: Matrix, c: number): Float64Array {
  const out = new Float64Array(A.rows);
  for (let r = 0; r < A.rows; r++) {
    out[r] = A.data[r * A.cols + c];
  }
  return out;
}

export function matSlice(A: Matrix, r0: number, r1: number, c0: number, c1: number): Matrix {
  const rows = Math.max(0, r1 - r0);
  const cols = Math.max(0, c1 - c0);
  const data = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const srcOff = (r0 + r) * A.cols + c0;
    const dstOff = r * cols;
    for (let c = 0; c < cols; c++) {
      data[dstOff + c] = A.data[srcOff + c];
    }
  }
  return { rows, cols, data };
}

/** Flatten matrix into column-major (`order='F'`) 1D Float64Array. */
export function matFlattenColMajor(A: Matrix): Float64Array {
  const out = new Float64Array(A.rows * A.cols);
  let k = 0;
  for (let c = 0; c < A.cols; c++) {
    for (let r = 0; r < A.rows; r++) {
      out[k++] = A.data[r * A.cols + c];
    }
  }
  return out;
}

/** Stack column vectors (each of length m) into an (m x k) Matrix. */
export function matFromCols(cols: readonly Float64Array[]): Matrix {
  const k = cols.length;
  if (k === 0) return matZeros(0, 0);
  const m = cols[0].length;
  const data = new Float64Array(m * k);
  for (let c = 0; c < k; c++) {
    const col = cols[c];
    for (let r = 0; r < m; r++) {
      data[r * k + c] = col[r];
    }
  }
  return { rows: m, cols: k, data };
}

// ---------------------------------------------------------------------------
// Basic vector & matrix arithmetic
// ---------------------------------------------------------------------------

export function vecDot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function vecAdd(a: ArrayLike<number>, b: ArrayLike<number>, out?: Float64Array): Float64Array {
  const n = a.length;
  const res = out ?? new Float64Array(n);
  for (let i = 0; i < n; i++) res[i] = a[i] + b[i];
  return res;
}

export function vecSub(a: ArrayLike<number>, b: ArrayLike<number>, out?: Float64Array): Float64Array {
  const n = a.length;
  const res = out ?? new Float64Array(n);
  for (let i = 0; i < n; i++) res[i] = a[i] - b[i];
  return res;
}

export function vecScale(a: ArrayLike<number>, s: number, out?: Float64Array): Float64Array {
  const n = a.length;
  const res = out ?? new Float64Array(n);
  for (let i = 0; i < n; i++) res[i] = a[i] * s;
  return res;
}

export function vecNorm(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

export function vecL1Norm(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i]);
  return s;
}

export function vecInfNorm(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]);
    if (v > m) m = v;
  }
  return m;
}

export function outerProduct(a: ArrayLike<number>, b: ArrayLike<number>): Matrix {
  const m = a.length;
  const n = b.length;
  const data = new Float64Array(m * n);
  for (let r = 0; r < m; r++) {
    const ar = a[r];
    const off = r * n;
    for (let c = 0; c < n; c++) {
      data[off + c] = ar * b[c];
    }
  }
  return { rows: m, cols: n, data };
}

export function matAdd(A: Matrix, B: Matrix): Matrix {
  if (A.rows !== B.rows || A.cols !== B.cols) {
    throw new Error(`matAdd shape mismatch: (${A.rows},${A.cols}) vs (${B.rows},${B.cols}).`);
  }
  const data = new Float64Array(A.data.length);
  for (let i = 0; i < data.length; i++) data[i] = A.data[i] + B.data[i];
  return { rows: A.rows, cols: A.cols, data };
}

export function matSub(A: Matrix, B: Matrix): Matrix {
  if (A.rows !== B.rows || A.cols !== B.cols) {
    throw new Error(`matSub shape mismatch: (${A.rows},${A.cols}) vs (${B.rows},${B.cols}).`);
  }
  const data = new Float64Array(A.data.length);
  for (let i = 0; i < data.length; i++) data[i] = A.data[i] - B.data[i];
  return { rows: A.rows, cols: A.cols, data };
}

export function matScale(A: Matrix, s: number): Matrix {
  const data = new Float64Array(A.data.length);
  for (let i = 0; i < data.length; i++) data[i] = A.data[i] * s;
  return { rows: A.rows, cols: A.cols, data };
}

export function matTranspose(A: Matrix): Matrix {
  const data = new Float64Array(A.rows * A.cols);
  for (let r = 0; r < A.rows; r++) {
    const off = r * A.cols;
    for (let c = 0; c < A.cols; c++) {
      data[c * A.rows + r] = A.data[off + c];
    }
  }
  return { rows: A.cols, cols: A.rows, data };
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  if (A.cols !== B.rows) {
    throw new Error(`matMul shape mismatch: (${A.rows},${A.cols}) @ (${B.rows},${B.cols}).`);
  }
  const m = A.rows;
  const k = A.cols;
  const n = B.cols;
  const out = new Float64Array(m * n);
  const ad = A.data;
  const bd = B.data;
  for (let i = 0; i < m; i++) {
    const aOff = i * k;
    const oOff = i * n;
    for (let p = 0; p < k; p++) {
      const aip = ad[aOff + p];
      if (aip === 0) continue;
      const bOff = p * n;
      for (let j = 0; j < n; j++) {
        out[oOff + j] += aip * bd[bOff + j];
      }
    }
  }
  return { rows: m, cols: n, data: out };
}

export function matVec(A: Matrix, x: ArrayLike<number>, out?: Float64Array): Float64Array {
  if (A.cols !== x.length) {
    throw new Error(`matVec shape mismatch: (${A.rows},${A.cols}) @ (${x.length},).`);
  }
  const m = A.rows;
  const n = A.cols;
  const res = out ?? new Float64Array(m);
  const ad = A.data;
  for (let i = 0; i < m; i++) {
    const off = i * n;
    let s = 0;
    for (let j = 0; j < n; j++) {
      s += ad[off + j] * x[j];
    }
    res[i] = s;
  }
  return res;
}

export function matTrace(A: Matrix): number {
  const n = Math.min(A.rows, A.cols);
  let s = 0;
  for (let i = 0; i < n; i++) s += A.data[i * A.cols + i];
  return s;
}

export function matFrobNorm(A: Matrix): number {
  let s = 0;
  for (let i = 0; i < A.data.length; i++) s += A.data[i] * A.data[i];
  return Math.sqrt(s);
}

/** Matrix infinity norm (max absolute row sum). */
export function matInfNorm(A: Matrix): number {
  let maxSum = 0;
  for (let r = 0; r < A.rows; r++) {
    let rowSum = 0;
    const off = r * A.cols;
    for (let c = 0; c < A.cols; c++) {
      rowSum += Math.abs(A.data[off + c]);
    }
    if (rowSum > maxSum) maxSum = rowSum;
  }
  return maxSum;
}

/** Matrix 1-norm (max absolute column sum). */
export function matOneNorm(A: Matrix): number {
  let maxSum = 0;
  for (let c = 0; c < A.cols; c++) {
    let colSum = 0;
    for (let r = 0; r < A.rows; r++) {
      colSum += Math.abs(A.data[r * A.cols + c]);
    }
    if (colSum > maxSum) maxSum = colSum;
  }
  return maxSum;
}

/** Kronecker product `A (x) B`. */
export function matKron(A: Matrix, B: Matrix): Matrix {
  const rows = A.rows * B.rows;
  const cols = A.cols * B.cols;
  const out = new Float64Array(rows * cols);
  if (rows === 0 || cols === 0) return { rows, cols, data: out };
  for (let ar = 0; ar < A.rows; ar++) {
    for (let ac = 0; ac < A.cols; ac++) {
      const aVal = A.data[ar * A.cols + ac];
      if (aVal === 0) continue;
      const rBase = ar * B.rows;
      const cBase = ac * B.cols;
      for (let br = 0; br < B.rows; br++) {
        const dstOff = (rBase + br) * cols + cBase;
        const srcOff = br * B.cols;
        for (let bc = 0; bc < B.cols; bc++) {
          out[dstOff + bc] = aVal * B.data[srcOff + bc];
        }
      }
    }
  }
  return { rows, cols, data: out };
}

/** Block-diagonal concatenation of matrices. */
export function matBlkDiag(blocks: readonly Matrix[]): Matrix {
  let rows = 0;
  let cols = 0;
  for (const b of blocks) {
    rows += b.rows;
    cols += b.cols;
  }
  if (rows === 0 && cols === 0) return matZeros(0, 0);
  const out = new Float64Array(rows * cols);
  let rOff = 0;
  let cOff = 0;
  for (const b of blocks) {
    for (let r = 0; r < b.rows; r++) {
      const dstOff = (rOff + r) * cols + cOff;
      const srcOff = r * b.cols;
      for (let c = 0; c < b.cols; c++) {
        out[dstOff + c] = b.data[srcOff + c];
      }
    }
    rOff += b.rows;
    cOff += b.cols;
  }
  return { rows, cols, data: out };
}

export function matVStack(blocks: readonly Matrix[]): Matrix {
  if (blocks.length === 0) return matZeros(0, 0);
  const cols = blocks[0].cols;
  let rows = 0;
  for (const b of blocks) {
    if (b.cols !== cols) {
      throw new Error(`matVStack column mismatch: expected ${cols}, got ${b.cols}.`);
    }
    rows += b.rows;
  }
  const out = new Float64Array(rows * cols);
  let rOff = 0;
  for (const b of blocks) {
    out.set(b.data, rOff * cols);
    rOff += b.rows;
  }
  return { rows, cols, data: out };
}

export function matHStack(blocks: readonly Matrix[]): Matrix {
  if (blocks.length === 0) return matZeros(0, 0);
  const rows = blocks[0].rows;
  let cols = 0;
  for (const b of blocks) {
    if (b.rows !== rows) {
      throw new Error(`matHStack row mismatch: expected ${rows}, got ${b.rows}.`);
    }
    cols += b.cols;
  }
  const out = new Float64Array(rows * cols);
  let cOff = 0;
  for (const b of blocks) {
    for (let r = 0; r < rows; r++) {
      const dstOff = r * cols + cOff;
      const srcOff = r * b.cols;
      for (let c = 0; c < b.cols; c++) {
        out[dstOff + c] = b.data[srcOff + c];
      }
    }
    cOff += b.cols;
  }
  return { rows, cols, data: out };
}

// ---------------------------------------------------------------------------
// Decompositions & linear solvers
// ---------------------------------------------------------------------------

export interface LUDecomposition {
  readonly n: number;
  readonly lu: Float64Array;
  readonly piv: Int32Array;
  readonly sign: number;
}

/** LU decomposition with partial pivoting (`P A = L U`). */
export function luDecompose(A: Matrix): LUDecomposition {
  if (A.rows !== A.cols) {
    throw new Error(`luDecompose requires a square matrix, got (${A.rows}, ${A.cols}).`);
  }
  const n = A.rows;
  const lu = new Float64Array(A.data);
  const piv = new Int32Array(n);
  for (let i = 0; i < n; i++) piv[i] = i;
  let sign = 1;

  for (let k = 0; k < n; k++) {
    let maxRow = k;
    let maxVal = Math.abs(lu[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(lu[i * n + k]);
      if (v > maxVal) {
        maxVal = v;
        maxRow = i;
      }
    }
    if (maxVal === 0 || !Number.isFinite(maxVal)) {
      throw new Error(`Matrix is singular at pivot column ${k}.`);
    }
    if (maxRow !== k) {
      const kOff = k * n;
      const mOff = maxRow * n;
      for (let j = 0; j < n; j++) {
        const tmp = lu[kOff + j];
        lu[kOff + j] = lu[mOff + j];
        lu[mOff + j] = tmp;
      }
      const tp = piv[k];
      piv[k] = piv[maxRow];
      piv[maxRow] = tp;
      sign = -sign;
    }
    const diag = lu[k * n + k];
    const kOff = k * n;
    for (let i = k + 1; i < n; i++) {
      const iOff = i * n;
      const factor = lu[iOff + k] / diag;
      lu[iOff + k] = factor;
      for (let j = k + 1; j < n; j++) {
        lu[iOff + j] -= factor * lu[kOff + j];
      }
    }
  }
  return { n, lu, piv, sign };
}

/** Solve `A x = b` given an LU decomposition. */
export function luSolveVec(decomp: LUDecomposition, b: ArrayLike<number>): Float64Array {
  const { n, lu, piv } = decomp;
  if (b.length !== n) {
    throw new Error(`luSolveVec length mismatch: expected ${n}, got ${b.length}.`);
  }
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = b[piv[i]];
  }
  // Forward substitution L y = P b
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    let s = x[i];
    for (let j = 0; j < i; j++) {
      s -= lu[iOff + j] * x[j];
    }
    x[i] = s;
  }
  // Back substitution U x = y
  for (let i = n - 1; i >= 0; i--) {
    const iOff = i * n;
    let s = x[i];
    for (let j = i + 1; j < n; j++) {
      s -= lu[iOff + j] * x[j];
    }
    x[i] = s / lu[iOff + i];
  }
  return x;
}

/** Solve `A x = b` for a square matrix `A` and vector `b`. */
export function solveLinear(A: Matrix, b: ArrayLike<number>): Float64Array {
  if (A.rows === 0) return new Float64Array(0);
  const decomp = luDecompose(A);
  return luSolveVec(decomp, b);
}

/** Solve `A X = B` for a square matrix `A` and matrix `B`. */
export function solveLinearMatrix(A: Matrix, B: Matrix): Matrix {
  if (A.rows !== A.cols || A.rows !== B.rows) {
    throw new Error(`solveLinearMatrix shape mismatch: (${A.rows},${A.cols}) and (${B.rows},${B.cols}).`);
  }
  const n = A.rows;
  const m = B.cols;
  if (n === 0 || m === 0) return matZeros(n, m);
  const decomp = luDecompose(A);
  const { lu, piv } = decomp;
  const out = new Float64Array(n * m);
  const col = new Float64Array(n);
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) {
      col[i] = B.data[piv[i] * m + c];
    }
    for (let i = 0; i < n; i++) {
      const iOff = i * n;
      let s = col[i];
      for (let j = 0; j < i; j++) s -= lu[iOff + j] * col[j];
      col[i] = s;
    }
    for (let i = n - 1; i >= 0; i--) {
      const iOff = i * n;
      let s = col[i];
      for (let j = i + 1; j < n; j++) s -= lu[iOff + j] * col[j];
      col[i] = s / lu[iOff + i];
    }
    for (let i = 0; i < n; i++) {
      out[i * m + c] = col[i];
    }
  }
  return { rows: n, cols: m, data: out };
}

/** Direct inverse of a non-singular square matrix via LU decomposition. */
export function matInv(A: Matrix): Matrix {
  if (A.rows !== A.cols) {
    throw new Error(`matInv requires a square matrix, got (${A.rows}, ${A.cols}).`);
  }
  if (A.rows === 0) return matZeros(0, 0);
  return solveLinearMatrix(A, matEye(A.rows));
}

/**
 * Lower-triangular Cholesky factor `L` such that `A = L L^T`.
 * Returns `null` if `A` is not symmetric positive definite.
 */
export function cholesky(A: Matrix): Matrix | null {
  if (A.rows !== A.cols) return null;
  const n = A.rows;
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    for (let j = 0; j <= i; j++) {
      const jOff = j * n;
      let sum = A.data[iOff + j];
      for (let k = 0; k < j; k++) {
        sum -= L[iOff + k] * L[jOff + k];
      }
      if (i === j) {
        if (!(sum > 0)) return null;
        L[iOff + j] = Math.sqrt(sum);
      } else {
        L[iOff + j] = sum / L[jOff + j];
      }
    }
  }
  return { rows: n, cols: n, data: L };
}

export interface EigenResult {
  /** Eigenvalues sorted in descending order. */
  readonly values: Float64Array;
  /** Orthonormal eigenvectors as columns matching `values`. */
  readonly vectors: Matrix;
}

/** Cyclic Jacobi eigensolver for real symmetric matrices (machine precision). */
export function symmetricEigen(A: Matrix, maxSweeps = 100): EigenResult {
  if (A.rows !== A.cols) {
    throw new Error(`symmetricEigen requires a square matrix, got (${A.rows}, ${A.cols}).`);
  }
  const n = A.rows;
  if (n === 0) return { values: new Float64Array(0), vectors: matZeros(0, 0) };
  if (n === 1) return { values: Float64Array.from([A.data[0]]), vectors: matEye(1) };

  const D = new Float64Array(n * n);
  // Symmetrize explicitly
  for (let i = 0; i < n; i++) {
    D[i * n + i] = A.data[i * n + i];
    for (let j = i + 1; j < n; j++) {
      const avg = 0.5 * (A.data[i * n + j] + A.data[j * n + i]);
      D[i * n + j] = avg;
      D[j * n + i] = avg;
    }
  }
  const V = matEye(n).data;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offNorm2 = 0;
    let diagNorm2 = 0;
    for (let i = 0; i < n; i++) {
      diagNorm2 += D[i * n + i] * D[i * n + i];
      for (let j = i + 1; j < n; j++) {
        const v = D[i * n + j];
        offNorm2 += v * v;
      }
    }
    if (offNorm2 <= 1e-30 * Math.max(diagNorm2, 1e-300)) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = D[p * n + q];
        if (Math.abs(apq) <= 1e-16 * Math.sqrt(Math.abs(D[p * n + p] * D[q * n + q]) + 1e-300)) {
          continue;
        }
        const app = D[p * n + p];
        const aqq = D[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        D[p * n + p] = app - t * apq;
        D[q * n + q] = aqq + t * apq;
        D[p * n + q] = 0;
        D[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const drp = D[r * n + p];
          const drq = D[r * n + q];
          const nrp = c * drp - s * drq;
          const nrq = s * drp + c * drq;
          D[r * n + p] = nrp;
          D[p * n + r] = nrp;
          D[r * n + q] = nrq;
          D[q * n + r] = nrq;
        }
        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => D[b * n + b] - D[a * n + a]);
  const values = new Float64Array(n);
  const vecData = new Float64Array(n * n);
  for (let col = 0; col < n; col++) {
    const src = idx[col];
    values[col] = D[src * n + src];
    for (let r = 0; r < n; r++) {
      vecData[r * n + col] = V[r * n + src];
    }
  }
  return { values, vectors: { rows: n, cols: n, data: vecData } };
}

/** Symmetric positive definite matrix square root via eigendecomposition. */
export function matSqrtmSpd(A: Matrix): Matrix {
  const { values, vectors } = symmetricEigen(A);
  const n = A.rows;
  const sqrtVals = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    sqrtVals[i] = Math.sqrt(Math.max(0, values[i]));
  }
  // V * diag(sqrtVals) * V^T
  const scaled = matClone(vectors);
  for (let r = 0; r < n; r++) {
    const off = r * n;
    for (let c = 0; c < n; c++) {
      scaled.data[off + c] *= sqrtVals[c];
    }
  }
  return matMul(scaled, matTranspose(vectors));
}

export interface SVDResult {
  /** Left singular vectors `U` of shape `(m, k)` where `k = min(m, n)`. */
  readonly U: Matrix;
  /** Singular values of length `k`, sorted descending. */
  readonly s: Float64Array;
  /** Right singular vectors `V` of shape `(n, k)` such that `A = U * diag(s) * V^T`. */
  readonly V: Matrix;
}

/**
 * Thin Singular Value Decomposition `A = U * diag(s) * V^T` via one-sided Hestenes-Jacobi.
 *
 * Avoids squaring the condition number (never forms `A^T A`), preserving high relative accuracy
 * even on ill-conditioned and rank-deficient matrices.
 */
export function svd(A: Matrix, maxSweeps = 60): SVDResult {
  const m = A.rows;
  const n = A.cols;
  if (m === 0 || n === 0) {
    return { U: matZeros(m, 0), s: new Float64Array(0), V: matZeros(n, 0) };
  }
  if (m < n) {
    const tRes = svd(matTranspose(A), maxSweeps);
    return { U: tRes.V, s: tRes.s, V: tRes.U };
  }

  // Now m >= n, k = n
  const B = new Float64Array(A.data); // m x n, row-major
  const V = matEye(n).data; // n x n, row-major

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let converged = true;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let r = 0; r < m; r++) {
          const off = r * n;
          const bp = B[off + p];
          const bq = B[off + q];
          alpha += bp * bp;
          beta += bq * bq;
          gamma += bp * bq;
        }
        const scale = Math.sqrt(alpha * beta);
        if (scale === 0 || Math.abs(gamma) <= 1e-15 * scale) continue;
        converged = false;

        const zeta = (beta - alpha) / (2 * gamma);
        const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;

        for (let r = 0; r < m; r++) {
          const off = r * n;
          const bp = B[off + p];
          const bq = B[off + q];
          B[off + p] = c * bp - s * bq;
          B[off + q] = s * bp + c * bq;
        }
        for (let r = 0; r < n; r++) {
          const off = r * n;
          const vp = V[off + p];
          const vq = V[off + q];
          V[off + p] = c * vp - s * vq;
          V[off + q] = s * vp + c * vq;
        }
      }
    }
    if (converged) break;
  }

  const norms = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let s2 = 0;
    for (let r = 0; r < m; r++) {
      const v = B[r * n + c];
      s2 += v * v;
    }
    norms[c] = Math.sqrt(s2);
  }

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => norms[b] - norms[a]);
  const sOut = new Float64Array(n);
  const UData = new Float64Array(m * n);
  const VData = new Float64Array(n * n);
  const nonzeroCols: number[] = [];

  for (let col = 0; col < n; col++) {
    const src = order[col];
    const sig = norms[src];
    sOut[col] = sig;
    for (let r = 0; r < n; r++) {
      VData[r * n + col] = V[r * n + src];
    }
    if (sig > 1e-300) {
      const invSig = 1 / sig;
      for (let r = 0; r < m; r++) {
        UData[r * n + col] = B[r * n + src] * invSig;
      }
      nonzeroCols.push(col);
    }
  }

  // Complete orthonormal basis for any zero singular columns via modified Gram-Schmidt
  if (nonzeroCols.length < n) {
    const filled: number[] = [...nonzeroCols];
    for (let col = 0; col < n; col++) {
      if (sOut[col] > 1e-300) continue;
      const cand = new Float64Array(m);
      for (let eIdx = 0; eIdx < m; eIdx++) {
        cand.fill(0);
        cand[eIdx] = 1;
        for (const prev of filled) {
          let dot = 0;
          for (let r = 0; r < m; r++) dot += cand[r] * UData[r * n + prev];
          for (let r = 0; r < m; r++) cand[r] -= dot * UData[r * n + prev];
        }
        const cn = vecNorm(cand);
        if (cn > 1e-6) {
          for (let r = 0; r < m; r++) UData[r * n + col] = cand[r] / cn;
          filled.push(col);
          break;
        }
      }
    }
  }

  return {
    U: { rows: m, cols: n, data: UData },
    s: sOut,
    V: { rows: n, cols: n, data: VData },
  };
}

/** Moore-Penrose pseudoinverse via SVD (matching `np.linalg.pinv` / MATLAB `pinv`). */
export function pinv(A: Matrix, rcond?: number): Matrix {
  if (A.rows === 0 || A.cols === 0) return matZeros(A.cols, A.rows);
  const { U, s, V } = svd(A);
  const k = s.length;
  const maxS = k > 0 ? s[0] : 0;
  const cutoff = (rcond ?? Math.max(A.rows, A.cols) * EPS64) * maxS;
  // V * diag(1/s_i) * U^T
  const Vscaled = matClone(V);
  for (let c = 0; c < k; c++) {
    const invS = s[c] > cutoff ? 1 / s[c] : 0;
    for (let r = 0; r < V.rows; r++) {
      Vscaled.data[r * k + c] *= invS;
    }
  }
  return matMul(Vscaled, matTranspose(U));
}

// Higham (2005) Padé [13/13] coefficients
const PADE13_B = [
  64764752532480000.0,
  32382376266240000.0,
  7771770303897600.0,
  1187353796428800.0,
  129060195264000.0,
  10559470521600.0,
  670442572800.0,
  33522128640.0,
  1323241920.0,
  40840800.0,
  960960.0,
  16380.0,
  182.0,
  1.0,
];
const PADE13_THETA = 5.371920351148152;

/**
 * Matrix exponential `exp(A)` via Higham (2005) scaling-and-squaring with Padé [13/13] approximant.
 */
export function matExpm(A: Matrix): Matrix {
  if (A.rows !== A.cols) {
    throw new Error(`matExpm requires a square matrix, got (${A.rows}, ${A.cols}).`);
  }
  const n = A.rows;
  if (n === 0) return matZeros(0, 0);
  if (n === 1) return mat(1, 1, [Math.exp(A.data[0])]);

  const norm1 = matOneNorm(A);
  if (norm1 === 0) return matEye(n);

  const s = Math.max(0, Math.ceil(Math.log2(norm1 / PADE13_THETA)));
  const As = s > 0 ? matScale(A, Math.pow(2, -s)) : A;

  const I = matEye(n);
  const A2 = matMul(As, As);
  const A4 = matMul(A2, A2);
  const A6 = matMul(A2, A4);

  const nn = n * n;
  const uInner = new Float64Array(nn);
  const vInner = new Float64Array(nn);
  for (let i = 0; i < nn; i++) {
    uInner[i] = PADE13_B[13] * A6.data[i] + PADE13_B[11] * A4.data[i] + PADE13_B[9] * A2.data[i];
    vInner[i] = PADE13_B[12] * A6.data[i] + PADE13_B[10] * A4.data[i] + PADE13_B[8] * A2.data[i];
  }
  const uMul = matMul(A6, { rows: n, cols: n, data: uInner });
  const vMul = matMul(A6, { rows: n, cols: n, data: vInner });

  const uSum = new Float64Array(nn);
  const VData = new Float64Array(nn);
  for (let i = 0; i < nn; i++) {
    uSum[i] =
      uMul.data[i] +
      PADE13_B[7] * A6.data[i] +
      PADE13_B[5] * A4.data[i] +
      PADE13_B[3] * A2.data[i] +
      PADE13_B[1] * I.data[i];
    VData[i] =
      vMul.data[i] +
      PADE13_B[6] * A6.data[i] +
      PADE13_B[4] * A4.data[i] +
      PADE13_B[2] * A2.data[i] +
      PADE13_B[0] * I.data[i];
  }
  const U = matMul(As, { rows: n, cols: n, data: uSum });
  const V: Matrix = { rows: n, cols: n, data: VData };

  const lhs = matSub(V, U);
  const rhs = matAdd(V, U);
  let R = solveLinearMatrix(lhs, rhs);
  for (let i = 0; i < s; i++) {
    R = matMul(R, R);
  }
  return R;
}

// ---------------------------------------------------------------------------
// SPM12 stabilized primitives
// ---------------------------------------------------------------------------

/** Stabilized inverse for ill-conditioned matrices (port of `spm_inv`). */
export function spmInv(AInput: MatrixLike, tol?: number): Matrix {
  const A = asMatrix(AInput);
  if (A.rows === 0 || A.cols === 0) {
    return matZeros(A.cols, A.rows);
  }
  const m = A.rows;
  const n = A.cols;
  const effTol =
    tol ?? Math.max(spacing(matInfNorm(A)) * Math.max(m, n), Math.exp(-32.0));
  const reg = matClone(A);
  const d = Math.min(m, n);
  for (let i = 0; i < d; i++) {
    reg.data[i * n + i] += effTol;
  }
  return matInv(reg);
}

/** Log-determinant of a positive (semi-)definite or general matrix (port of `spm_logdet`). */
export function spmLogDet(CInput: MatrixLike | Float64Array): number {
  const C: Matrix = CInput instanceof Float64Array ? matDiag(CInput) : asMatrix(CInput);
  if (C.rows === 0 || C.cols === 0) return 0.0;
  const n = Math.min(C.rows, C.cols);
  const keep: number[] = [];
  for (let i = 0; i < n; i++) {
    if (C.data[i * C.cols + i] !== 0.0) keep.push(i);
  }
  if (keep.length === 0) return 0.0;

  const k = keep.length;
  const subData = new Float64Array(k * k);
  let hasNaN = false;
  let hasOffDiag = false;
  let maxAsym = 0;
  for (let r = 0; r < k; r++) {
    const sr = keep[r];
    for (let c = 0; c < k; c++) {
      const sc = keep[c];
      const v = C.data[sr * C.cols + sc];
      if (Number.isNaN(v)) hasNaN = true;
      subData[r * k + c] = v;
      if (r !== c && v !== 0.0) hasOffDiag = true;
    }
  }
  if (hasNaN) return Number.NaN;

  const sub: Matrix = { rows: k, cols: k, data: subData };
  const tol = 1e-16;
  let s: Float64Array;

  if (hasOffDiag) {
    for (let r = 0; r < k; r++) {
      for (let c = r + 1; c < k; c++) {
        const diff = Math.abs(subData[r * k + c] - subData[c * k + r]);
        if (diff > maxAsym) maxAsym = diff;
      }
    }
    if (maxAsym > tol) {
      s = svd(sub).s;
    } else {
      const L = cholesky(sub);
      if (L !== null) {
        let sumLog = 0;
        for (let i = 0; i < k; i++) sumLog += Math.log(L.data[i * k + i]);
        return 2.0 * sumLog;
      }
      s = svd(sub).s;
    }
  } else {
    s = new Float64Array(k);
    for (let i = 0; i < k; i++) s[i] = subData[i * k + i];
  }

  let acc = 0;
  const invTol = 1.0 / tol;
  for (let i = 0; i < s.length; i++) {
    if (s[i] > tol && s[i] < invTol) {
      acc += Math.log(s[i]);
    }
  }
  return acc;
}

/** Truncated SVD dropping zero rows/cols and small normalized eigenvalues (port of `spm_svd`). */
export function spmSvd(
  XInput: MatrixLike,
  u = 1e-6,
): { readonly U: Matrix; readonly S: Matrix; readonly V: Matrix } {
  let thresh = u;
  if (thresh >= 1.0) thresh = thresh - 1e-6;
  if (thresh <= 0.0) thresh = 64.0 * EPS64;

  const X = asMatrix(XInput);
  const M = X.rows;
  const N = X.cols;

  const p: number[] = [];
  for (let r = 0; r < M; r++) {
    let nz = false;
    const off = r * N;
    for (let c = 0; c < N; c++) {
      if (X.data[off + c] !== 0.0) {
        nz = true;
        break;
      }
    }
    if (nz) p.push(r);
  }
  const q: number[] = [];
  for (let c = 0; c < N; c++) {
    let nz = false;
    for (let r = 0; r < M; r++) {
      if (X.data[r * N + c] !== 0.0) {
        nz = true;
        break;
      }
    }
    if (nz) q.push(c);
  }

  if (p.length === 0 || q.length === 0) {
    return { U: matZeros(M, 0), S: matZeros(0, 0), V: matZeros(N, 0) };
  }

  const m = p.length;
  const n = q.length;
  const subData = new Float64Array(m * n);
  let offDiagNz = m !== n;
  for (let r = 0; r < m; r++) {
    for (let c = 0; c < n; c++) {
      const v = X.data[p[r] * N + q[c]];
      subData[r * n + c] = v;
      if (r !== c && v !== 0.0) offDiagNz = true;
    }
  }
  const sub: Matrix = { rows: m, cols: n, data: subData };

  let Usub: Matrix;
  let Vsub: Matrix;
  let sVals: Float64Array;

  if (offDiagNz) {
    const res = svd(sub);
    Usub = res.U;
    sVals = res.s;
    Vsub = res.V;
  } else {
    const diagVals = matGetDiag(sub);
    const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => diagVals[b] - diagVals[a]);
    sVals = new Float64Array(m);
    const uDat = new Float64Array(m * m);
    for (let col = 0; col < m; col++) {
      const src = order[col];
      sVals[col] = diagVals[src];
      uDat[src * m + col] = 1.0;
    }
    Usub = { rows: m, cols: m, data: uDat };
    Vsub = { rows: m, cols: m, data: new Float64Array(uDat) };
  }

  let total = 0;
  for (let i = 0; i < sVals.length; i++) total += sVals[i] * sVals[i];
  const keep: number[] = [];
  if (total > 0) {
    for (let i = 0; i < sVals.length; i++) {
      if ((sVals[i] * sVals[i] * sVals.length) / total > thresh) {
        keep.push(i);
      }
    }
  }

  const k = keep.length;
  const UOut = matZeros(M, k);
  const VOut = matZeros(N, k);
  const SOut = matZeros(k, k);
  for (let col = 0; col < k; col++) {
    const src = keep[col];
    SOut.data[col * k + col] = sVals[src];
    for (let r = 0; r < m; r++) {
      UOut.data[p[r] * k + col] = Usub.data[r * Usub.cols + src];
    }
    for (let r = 0; r < n; r++) {
      VOut.data[q[r] * k + col] = Vsub.data[r * Vsub.cols + src];
    }
  }
  return { U: UOut, S: SOut, V: VOut };
}

/** Numerically stable softmax over 1D vector (port of `spm_softmax`). */
export function spmSoftmaxVec(x: ArrayLike<number>, k = 1.0): Float64Array {
  const n = x.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  if (n === 1) {
    out[0] = 1.0;
    return out;
  }
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = k !== 1.0 ? x[i] * k : x[i];
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = k !== 1.0 ? x[i] * k : x[i];
    const e = Math.exp(v - maxVal);
    out[i] = e;
    sum += e;
  }
  const invSum = 1.0 / sum;
  for (let i = 0; i < n; i++) out[i] *= invSum;
  return out;
}

/** Numerically stable column-wise softmax over axis 0 of a Matrix (port of `spm_softmax`). */
export function spmSoftmaxMat(XInput: MatrixLike, k = 1.0): Matrix {
  const X = asMatrix(XInput);
  const out = new Float64Array(X.rows * X.cols);
  if (X.rows === 0 || X.cols === 0) return { rows: X.rows, cols: X.cols, data: out };
  if (X.rows === 1) {
    out.fill(1.0);
    return { rows: X.rows, cols: X.cols, data: out };
  }
  for (let c = 0; c < X.cols; c++) {
    let maxVal = -Infinity;
    for (let r = 0; r < X.rows; r++) {
      const v = k !== 1.0 ? X.data[r * X.cols + c] * k : X.data[r * X.cols + c];
      if (v > maxVal) maxVal = v;
    }
    let sum = 0;
    for (let r = 0; r < X.rows; r++) {
      const v = k !== 1.0 ? X.data[r * X.cols + c] * k : X.data[r * X.cols + c];
      const e = Math.exp(v - maxVal);
      out[r * X.cols + c] = e;
      sum += e;
    }
    const invSum = 1.0 / sum;
    for (let r = 0; r < X.rows; r++) {
      out[r * X.cols + c] *= invSum;
    }
  }
  return { rows: X.rows, cols: X.cols, data: out };
}

/** Overloaded `spmSoftmax` supporting both 1D Float64Array and 2D Matrix (over axis 0). */
export function spmSoftmax(x: Float64Array, k?: number): Float64Array;
export function spmSoftmax(x: Matrix, k?: number): Matrix;
export function spmSoftmax(x: Float64Array | Matrix, k = 1.0): Float64Array | Matrix {
  return x instanceof Float64Array ? spmSoftmaxVec(x, k) : spmSoftmaxMat(x, k);
}
