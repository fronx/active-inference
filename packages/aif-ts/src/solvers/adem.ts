/**
 * Faithful TypeScript port of SPM12's Active Dynamic Expectation Maximization solver (`spm_ADEM`).
 *
 * Implements generalized-coordinates active variational filtering (D-step), parameter estimation
 * (E-step), and ReML precision hyperparameter estimation (M-step), mirroring `python/src/aif/solvers/adem.py`.
 */

import { type Rng, createRng } from "../core/types.js";
import { type DiffBackend, type DiffKind, resolveDiffBackend } from "../math/diff.js";
import {
  type AutocorrelationForm,
  RegularizedStep,
  delayOperator,
  generalizedPrecision,
  localLinearize,
  smoothInnovations,
  temporalEmbed,
} from "../math/generalized.js";
import {
  type Matrix,
  type MatrixLike,
  asMatrix,
  isMatrix,
  matAdd,
  matBlkDiag,
  matClone,
  matDiag,
  matEye,
  matFlattenColMajor,
  matFrobNorm,
  matFromCols,
  matHStack,
  matKron,
  matMul,
  matScale,
  matSlice,
  matSub,
  matTrace,
  matTranspose,
  matVStack,
  matVec,
  matZeros,
  outerProduct,
  spmInv,
  spmLogDet,
  spmSvd,
  vecAdd,
  vecDot,
  vecL1Norm,
  vecScale,
  vecSub,
} from "../math/linalg.js";

export type VectorInput = Float64Array | readonly number[] | number | Matrix;
export type PrecisionInput = number | Float64Array | readonly number[] | MatrixLike;

export type ProcessFn = (
  x: Float64Array,
  v: Float64Array,
  a: Float64Array,
  P: unknown,
  t: number,
) => Float64Array;

export type ProcessJacFn = (
  x: Float64Array,
  v: Float64Array,
  a: Float64Array,
  P: unknown,
  t: number,
) => Matrix;

export type ModelFn = (
  x: Float64Array,
  v: Float64Array,
  P: unknown,
  t: number,
) => Float64Array;

export type ModelJacFn = (
  x: Float64Array,
  v: Float64Array,
  P: unknown,
  t: number,
) => Matrix;

export interface ProcessLevel {
  g?: ProcessFn;
  f?: ProcessFn;
  x?: VectorInput;
  v?: VectorInput;
  a?: VectorInput;
  pE?: unknown;
  V?: PrecisionInput;
  W?: PrecisionInput;
  U?: PrecisionInput;
  R?: MatrixLike;
  aP?: number;
  gx?: ProcessJacFn;
  gv?: ProcessJacFn;
  ga?: ProcessJacFn;
  fx?: ProcessJacFn;
  fv?: ProcessJacFn;
  fa?: ProcessJacFn;
}

export interface ModelLevel {
  g?: ModelFn;
  f?: ModelFn;
  x?: VectorInput;
  v?: VectorInput;
  pE?: unknown;
  pC?: PrecisionInput;
  P?: VectorInput;
  V?: PrecisionInput;
  W?: PrecisionInput;
  xP?: PrecisionInput;
  Q?: readonly MatrixLike[];
  R?: readonly MatrixLike[];
  hE?: VectorInput;
  hC?: PrecisionInput;
  gE?: VectorInput;
  gC?: PrecisionInput;
  gx?: ModelJacFn;
  gv?: ModelJacFn;
  gp?: ModelJacFn;
  fx?: ModelJacFn;
  fv?: ModelJacFn;
  fp?: ModelJacFn;
}

export interface ADEMOptions {
  d?: number;
  n?: number;
  s?: number;
  dt?: number;
  linear?: 0 | 1 | 4;
  nE?: number;
  nM?: number;
  Ta?: number;
  Ty?: number;
  form?: AutocorrelationForm;
  spmCompatR?: boolean;
}

export interface ADEMProblem {
  M: readonly ModelLevel[];
  G: readonly ProcessLevel[];
  C: MatrixLike | Float64Array | readonly number[];
  U?: MatrixLike | Float64Array | readonly number[];
  options?: ADEMOptions;
}

export interface ADEMPosteriorStates {
  readonly v: Matrix[];
  readonly x: Matrix[];
  readonly z: Matrix[];
  readonly w: Matrix[];
  readonly a: Matrix[];
  readonly C: Matrix[];
  readonly S: Matrix[];
}

export interface ADEMProcessStates {
  readonly v: Matrix[];
  readonly x: Matrix[];
  readonly z: Matrix[];
  readonly w: Matrix[];
  readonly C: Matrix[];
  readonly S: Matrix[];
}

export interface ADEMResult {
  readonly qU: ADEMPosteriorStates;
  readonly pU: ADEMProcessStates;
  readonly Y: Matrix;
  readonly F: Float64Array;
  readonly J: Float64Array | null;
  readonly qP_P: Float64Array[];
  readonly qP_C: Matrix;
  readonly qH_h: Float64Array;
  readonly qH_C: Matrix;
}

export interface SolveAdemOptions {
  readonly diff?: DiffKind;
  readonly rng?: Rng;
  readonly seed?: number;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

function as1d(val: VectorInput | null | undefined): Float64Array {
  if (val === undefined || val === null) return new Float64Array(0);
  if (typeof val === "number") return Float64Array.from([val]);
  if (val instanceof Float64Array) return new Float64Array(val);
  if (isMatrix(val)) return matFlattenColMajor(val);
  return Float64Array.from(val);
}

function as2dTimeSeries(
  val: MatrixLike | Float64Array | readonly number[],
  expectedRows: number,
  label: string,
): Matrix {
  let M: Matrix;
  if (isMatrix(val)) {
    M = val;
  } else if (val instanceof Float64Array) {
    M = { rows: 1, cols: val.length, data: new Float64Array(val) };
  } else if (Array.isArray(val) && (val.length === 0 || typeof val[0] === "number")) {
    const arr = val as readonly number[];
    M = { rows: 1, cols: arr.length, data: Float64Array.from(arr) };
  } else {
    M = asMatrix(val as MatrixLike);
  }
  if (M.rows !== expectedRows && M.cols === expectedRows) {
    M = matTranspose(M);
  }
  if (M.rows !== expectedRows) {
    throw new Error(`${label} shape (${M.rows}, ${M.cols}) incompatible with expected rows=${expectedRows}.`);
  }
  return M;
}

function expandPrecision(
  val: PrecisionInput | null | undefined,
  dim: number,
  defaultDiag: number,
): Matrix {
  if (dim === 0) return matZeros(0, 0);
  if (val === undefined || val === null) return matScale(matEye(dim), defaultDiag);
  if (typeof val === "number") return matScale(matEye(dim), val);
  if (val instanceof Float64Array) {
    if (val.length === 0) return matScale(matEye(dim), defaultDiag);
    return val.length === dim ? matDiag(val) : matScale(matEye(dim), val[0]);
  }
  if (Array.isArray(val) && (val.length === 0 || typeof val[0] === "number")) {
    const arr = val as readonly number[];
    if (arr.length === 0) return matScale(matEye(dim), defaultDiag);
    return arr.length === dim ? matDiag(arr) : matScale(matEye(dim), arr[0]);
  }
  const M = asMatrix(val as MatrixLike);
  if (M.rows === 0 || M.cols === 0) return matScale(matEye(dim), defaultDiag);
  if (M.rows === dim && M.cols === dim) return matClone(M);
  if ((M.rows === dim && M.cols === 1) || (M.rows === 1 && M.cols === dim)) {
    return matDiag(M.data);
  }
  return matScale(matEye(dim), M.data[0]);
}

const ZERO_PROCESS_F: ProcessFn = () => new Float64Array(0);
const ZERO_MODEL_F: ModelFn = () => new Float64Array(0);

function splitVec(vec: Float64Array, sizes: readonly number[]): Float64Array[] {
  const out: Float64Array[] = new Array(sizes.length);
  let off = 0;
  for (let i = 0; i < sizes.length; i++) {
    const sz = sizes[i];
    out[i] = vec.slice(off, off + sz);
    off += sz;
  }
  return out;
}

function concatVecs(vecs: readonly Float64Array[]): Float64Array {
  let total = 0;
  for (const v of vecs) total += v.length;
  const out = new Float64Array(total);
  let off = 0;
  for (const v of vecs) {
    out.set(v, off);
    off += v.length;
  }
  return out;
}

function placeBlockGrid(
  grid: readonly (readonly (Matrix | null)[])[],
  rowSizes: readonly number[],
  colSizes: readonly number[],
): Matrix {
  let totalR = 0;
  let totalC = 0;
  for (const r of rowSizes) totalR += r;
  for (const c of colSizes) totalC += c;
  const out = matZeros(totalR, totalC);
  let rOff = 0;
  for (let i = 0; i < rowSizes.length; i++) {
    const rs = rowSizes[i];
    let cOff = 0;
    for (let j = 0; j < colSizes.length; j++) {
      const cs = colSizes[j];
      const blk = grid[i][j];
      if (blk !== null && rs > 0 && cs > 0) {
        for (let r = 0; r < rs; r++) {
          const dstOff = (rOff + r) * totalC + cOff;
          const srcOff = r * cs;
          for (let c = 0; c < cs; c++) {
            out.data[dstOff + c] = blk.data[srcOff + c];
          }
        }
      }
      cOff += cs;
    }
    rOff += rs;
  }
  return out;
}

function hadamardMul(A: Matrix, B: Matrix): Matrix {
  if (A.rows !== B.rows || A.cols !== B.cols) {
    throw new Error(`hadamardMul shape mismatch: (${A.rows},${A.cols}) vs (${B.rows},${B.cols}).`);
  }
  const out = new Float64Array(A.data.length);
  for (let i = 0; i < out.length; i++) out[i] = A.data[i] * B.data[i];
  return { rows: A.rows, cols: A.cols, data: out };
}

function setMatCol(M: Matrix, col: number, vec: Float64Array): void {
  for (let r = 0; r < M.rows; r++) {
    M.data[r * M.cols + col] = vec[r];
  }
}

// ---------------------------------------------------------------------------
// Compiled process and model levels
// ---------------------------------------------------------------------------

interface CompiledProcessLevel {
  g: ProcessFn | null;
  f: ProcessFn;
  x: Float64Array;
  v: Float64Array;
  a: Float64Array;
  pE: unknown;
  lDim: number;
  mDim: number;
  nDim: number;
  kDim: number;
  V: Matrix;
  W: Matrix;
  U: Matrix;
  R: Matrix | null;
  aP: number;
  gx: ProcessJacFn | null;
  gv: ProcessJacFn | null;
  ga: ProcessJacFn | null;
  fx: ProcessJacFn | null;
  fv: ProcessJacFn | null;
  fa: ProcessJacFn | null;
}

interface CompiledModelLevel {
  g: ModelFn | null;
  f: ModelFn;
  x: Float64Array;
  v: Float64Array;
  pE: unknown;
  pEVec: Float64Array;
  pC: Matrix;
  PInit: Float64Array | null;
  lDim: number;
  mDim: number;
  nDim: number;
  pDim: number;
  V: Matrix;
  W: Matrix;
  xP: Matrix;
  Q: Matrix[];
  R: Matrix[];
  hE: Float64Array;
  hC: Matrix;
  gE: Float64Array;
  gC: Matrix;
  gx: ModelJacFn | null;
  gv: ModelJacFn | null;
  gp: ModelJacFn | null;
  fx: ModelJacFn | null;
  fv: ModelJacFn | null;
  fp: ModelJacFn | null;
}

function compileProcess(levels: readonly ProcessLevel[]): CompiledProcessLevel[] {
  const raw: ProcessLevel[] = [...levels];
  if (raw[raw.length - 1].g !== undefined) {
    raw.push({});
  }
  const nl = raw.length;
  const vTop = as1d(raw[nl - 1].v);
  const aList = raw.map((lv) => as1d(lv.a));
  const compiled = new Array<CompiledProcessLevel>(nl);

  const top = raw[nl - 1];
  const topL = vTop.length;
  compiled[nl - 1] = {
    g: null,
    f: ZERO_PROCESS_F,
    x: new Float64Array(0),
    v: vTop,
    a: aList[nl - 1],
    pE: top.pE,
    lDim: topL,
    mDim: 0,
    nDim: 0,
    kDim: aList[nl - 1].length,
    V: expandPrecision(top.V, topL, Math.exp(32.0)),
    W: matZeros(0, 0),
    U: matZeros(0, 0),
    R: null,
    aP: top.aP ?? Math.exp(-2.0),
    gx: null,
    gv: null,
    ga: null,
    fx: null,
    fv: null,
    fa: null,
  };

  let vCurr = vTop;
  let aAbove = aList[nl - 1];
  for (let i = nl - 2; i >= 0; i--) {
    const lv = raw[i];
    if (lv.g === undefined) {
      throw new Error(`ProcessLevel[${i}] must define g(x, v, a, P, t).`);
    }
    const xI = as1d(lv.x);
    const fFn = lv.f ?? ZERO_PROCESS_F;
    const fVal = fFn(xI, vCurr, aAbove, lv.pE, 0.0);
    if (fVal.length !== xI.length) {
      throw new Error(`ProcessLevel[${i}].f returned ${fVal.length} elements, expected ${xI.length}.`);
    }
    const mI = vCurr.length;
    const vEval = lv.g(xI, vCurr, aAbove, lv.pE, 0.0);
    let vI = lv.v !== undefined ? as1d(lv.v) : new Float64Array(vEval);
    if (vI.length !== vEval.length) vI = new Float64Array(vEval);
    const lI = vI.length;
    const nI = xI.length;
    const aI = aList[i];
    const kI = aI.length;

    const UMat = i === 0 ? expandPrecision(lv.U, lI, Math.exp(2.0)) : matZeros(0, 0);
    const RMat = lv.R !== undefined ? asMatrix(lv.R) : null;

    compiled[i] = {
      g: lv.g,
      f: fFn,
      x: xI,
      v: vI,
      a: aI,
      pE: lv.pE,
      lDim: lI,
      mDim: mI,
      nDim: nI,
      kDim: kI,
      V: expandPrecision(lv.V, lI, Math.exp(32.0)),
      W: expandPrecision(lv.W, nI, Math.exp(32.0)),
      U: UMat,
      R: RMat,
      aP: lv.aP ?? Math.exp(-2.0),
      gx: lv.gx ?? null,
      gv: lv.gv ?? null,
      ga: lv.ga ?? null,
      fx: lv.fx ?? null,
      fv: lv.fv ?? null,
      fa: lv.fa ?? null,
    };
    vCurr = vI;
    aAbove = aI;
  }
  return compiled;
}

function extractPEVec(
  pE: unknown,
  pC: PrecisionInput | undefined,
): { readonly pEVec: Float64Array; readonly pCMat: Matrix } {
  if (pC === undefined) {
    return { pEVec: new Float64Array(0), pCMat: matZeros(0, 0) };
  }
  if (typeof pC === "number") {
    if (pC === 0) return { pEVec: new Float64Array(0), pCMat: matZeros(0, 0) };
    const pEVec = as1d(pE as VectorInput);
    return { pEVec, pCMat: matScale(matEye(pEVec.length), pC) };
  }
  const pEVec = as1d(pE as VectorInput);
  const npDim = pEVec.length;
  const pCMat = expandPrecision(pC, npDim, 0.0);
  let anyNz = false;
  for (let i = 0; i < pCMat.data.length; i++) {
    if (pCMat.data[i] !== 0) {
      anyNz = true;
      break;
    }
  }
  if (!anyNz || npDim === 0) {
    return { pEVec: new Float64Array(0), pCMat: matZeros(0, 0) };
  }
  if (pCMat.rows !== npDim || pCMat.cols !== npDim) {
    throw new Error(`ModelLevel.pC shape (${pCMat.rows}, ${pCMat.cols}) incompatible with pE size ${npDim}.`);
  }
  return { pEVec, pCMat };
}

function compileModel(levels: readonly ModelLevel[]): CompiledModelLevel[] {
  const raw: ModelLevel[] = [...levels];
  if (raw[raw.length - 1].g !== undefined) {
    raw.push({});
  }
  const nl = raw.length;
  const vTop = as1d(raw[nl - 1].v);
  const compiled = new Array<CompiledModelLevel>(nl);

  const buildHyper = (
    comps: readonly MatrixLike[] | undefined,
    eIn: VectorInput | undefined,
    cIn: PrecisionInput | undefined,
    dim: number,
  ): { readonly mats: Matrix[]; readonly eVec: Float64Array; readonly cMat: Matrix } => {
    let mats = (comps ?? []).map((c) => asMatrix(c));
    let eVec = as1d(eIn);
    if (eVec.length === 0 && mats.length > 0) {
      eVec = new Float64Array(mats.length);
    }
    if (mats.length > eVec.length) {
      const fillVal = eVec.length > 0 ? eVec[0] : 0;
      eVec = new Float64Array(mats.length).fill(fillVal);
    } else if (mats.length < eVec.length) {
      mats = [matEye(dim)];
      eVec = eVec.slice(0, 1);
    }
    const nH = mats.length;
    const cMat = expandPrecision(cIn, nH, 1.0);
    return { mats, eVec, cMat };
  };

  const top = raw[nl - 1];
  const topL = vTop.length;
  const topHyp = buildHyper(top.Q, top.hE, top.hC, topL);
  const topVDefault = topHyp.eVec.length === 0 ? 1.0 : 0.0;
  compiled[nl - 1] = {
    g: null,
    f: ZERO_MODEL_F,
    x: new Float64Array(0),
    v: vTop,
    pE: top.pE,
    pEVec: new Float64Array(0),
    pC: matZeros(0, 0),
    PInit: null,
    lDim: topL,
    mDim: 0,
    nDim: 0,
    pDim: 0,
    V: expandPrecision(top.V, topL, topVDefault),
    W: matZeros(0, 0),
    xP: matZeros(0, 0),
    Q: topHyp.mats,
    R: [],
    hE: topHyp.eVec,
    hC: topHyp.cMat,
    gE: new Float64Array(0),
    gC: matZeros(0, 0),
    gx: null,
    gv: null,
    gp: null,
    fx: null,
    fv: null,
    fp: null,
  };

  let vCurr = vTop;
  for (let i = nl - 2; i >= 0; i--) {
    const lv = raw[i];
    if (lv.g === undefined) {
      throw new Error(`ModelLevel[${i}] must define g(x, v, P, t).`);
    }
    const xI = as1d(lv.x);
    const fFn = lv.f ?? ZERO_MODEL_F;
    const fVal = fFn(xI, vCurr, lv.pE, 0.0);
    if (fVal.length !== xI.length) {
      throw new Error(`ModelLevel[${i}].f returned ${fVal.length} elements, expected ${xI.length}.`);
    }
    const mI = vCurr.length;
    const vEval = lv.g(xI, vCurr, lv.pE, 0.0);
    let vI = lv.v !== undefined ? as1d(lv.v) : new Float64Array(vEval);
    if (vI.length !== vEval.length) vI = new Float64Array(vEval);
    const lI = vI.length;
    const nI = xI.length;

    const { pEVec, pCMat } = extractPEVec(lv.pE, lv.pC);
    const PInit = lv.P !== undefined && pEVec.length > 0 ? as1d(lv.P) : null;

    const qHyp = buildHyper(lv.Q, lv.hE, lv.hC, lI);
    const rHyp = buildHyper(lv.R, lv.gE, lv.gC, nI);
    const vDefault = qHyp.eVec.length === 0 ? 1.0 : 0.0;
    const wDefault = rHyp.eVec.length === 0 ? 1.0 : 0.0;

    compiled[i] = {
      g: lv.g,
      f: fFn,
      x: xI,
      v: vI,
      pE: lv.pE,
      pEVec,
      pC: pCMat,
      PInit,
      lDim: lI,
      mDim: mI,
      nDim: nI,
      pDim: 0,
      V: expandPrecision(lv.V, lI, vDefault),
      W: expandPrecision(lv.W, nI, wDefault),
      xP: expandPrecision(lv.xP, nI, 0.0),
      Q: qHyp.mats,
      R: rHyp.mats,
      hE: qHyp.eVec,
      hC: qHyp.cMat,
      gE: rHyp.eVec,
      gC: rHyp.cMat,
      gx: lv.gx ?? null,
      gv: lv.gv ?? null,
      gp: lv.gp ?? null,
      fx: lv.fx ?? null,
      fv: lv.fv ?? null,
      fp: lv.fp ?? null,
    };
    vCurr = vI;
  }

  return compiled;
}

// ---------------------------------------------------------------------------
// Process & model differentiation (spm_ADEM_diff, spm_DEM_eval_diff, spm_DEM_eval)
// ---------------------------------------------------------------------------

function ademDiff(
  G: readonly CompiledProcessLevel[],
  puV: readonly Float64Array[],
  puX: readonly Float64Array[],
  puA: readonly Float64Array[],
  puZ: readonly Float64Array[],
  puW: readonly Float64Array[],
  nOrd: number,
  tNorm: number,
  diff: DiffBackend,
): {
  readonly newV: Float64Array[];
  readonly newX: Float64Array[];
  readonly dg: { readonly da: Matrix; readonly dv: Matrix; readonly dx: Matrix };
  readonly df: { readonly da: Matrix; readonly dv: Matrix; readonly dx: Matrix };
} {
  const nl = G.length;
  const lSizes = G.map((lv) => lv.lDim);
  const nSizes = G.map((lv) => lv.nDim);
  const kSizes = G.map((lv) => lv.kDim);

  const vi = splitVec(puV[0], lSizes);
  const xi = splitVec(puX[0], nSizes);
  const ai = splitVec(puA[0], kSizes);
  const zi = splitVec(puZ[0], lSizes);

  const mkGrid = () => Array.from({ length: nl }, () => new Array<Matrix | null>(nl).fill(null));
  const dgdvi = mkGrid();
  const dgdxi = mkGrid();
  const dgdai = mkGrid();
  const dfdvi = mkGrid();
  const dfdxi = mkGrid();
  const dfdai = mkGrid();

  vi[nl - 1] = new Float64Array(zi[nl - 1]);
  const fi: Float64Array[] = new Array(nl - 1);

  for (let i = nl - 2; i >= 0; i--) {
    const lv = G[i];
    const gFn = lv.g!;
    const xI = xi[i];
    const vNext = vi[i + 1];
    const aNext = ai[i + 1];
    const pI = lv.pE;

    const g0 = gFn(xI, vNext, aNext, pI, tNorm);
    const f0 = lv.f(xI, vNext, aNext, pI, tNorm);

    const dgdx =
      lv.gx !== null
        ? lv.gx(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((xv) => gFn(xv, vNext, aNext, pI, tNorm), xI, { f0: g0 }).J;
    const dfdx =
      lv.fx !== null
        ? lv.fx(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((xv) => lv.f(xv, vNext, aNext, pI, tNorm), xI, { f0 }).J;
    const dgdv =
      lv.gv !== null
        ? lv.gv(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((vv) => gFn(xI, vv, aNext, pI, tNorm), vNext, { f0: g0 }).J;
    const dfdv =
      lv.fv !== null
        ? lv.fv(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((vv) => lv.f(xI, vv, aNext, pI, tNorm), vNext, { f0 }).J;
    const dgda =
      lv.ga !== null
        ? lv.ga(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((av) => gFn(xI, vNext, av, pI, tNorm), aNext, { f0: g0 }).J;
    const dfda =
      lv.fa !== null
        ? lv.fa(xI, vNext, aNext, pI, tNorm)
        : diff.jacobian((av) => lv.f(xI, vNext, av, pI, tNorm), aNext, { f0 }).J;

    fi[i] = f0;
    vi[i] = vecAdd(g0, zi[i]);

    dgdxi[i][i] = dgdx;
    dgdvi[i][i + 1] = dgdv;
    dgdai[i][i + 1] = dgda;
    dfdxi[i][i] = dfdx;
    dfdvi[i][i + 1] = dfdv;
    dfdai[i][i + 1] = dfda;
  }

  const dg = {
    da: placeBlockGrid(dgdai, lSizes, kSizes),
    dv: placeBlockGrid(dgdvi, lSizes, lSizes),
    dx: placeBlockGrid(dgdxi, lSizes, nSizes),
  };
  const df = {
    da: placeBlockGrid(dfdai, nSizes, kSizes),
    dv: placeBlockGrid(dfdvi, nSizes, lSizes),
    dx: placeBlockGrid(dfdxi, nSizes, nSizes),
  };

  const newV: Float64Array[] = puV.map((v) => new Float64Array(v));
  const newX: Float64Array[] = puX.map((x) => new Float64Array(x));
  newV[0] = concatVecs(vi);
  if (nOrd >= 2) {
    newX[1] = vecAdd(concatVecs(fi), puW[0]);
    for (let k = 1; k < nOrd - 1; k++) {
      const vPart = vecAdd(
        vecAdd(matVec(dg.dv, newV[k]), matVec(dg.dx, newX[k])),
        vecAdd(matVec(dg.da, puA[k]), puZ[k]),
      );
      newV[k] = vPart;
      newX[k + 1] = vecAdd(
        vecAdd(matVec(df.dv, newV[k]), matVec(df.dx, newX[k])),
        vecAdd(matVec(df.da, puA[k]), puW[k]),
      );
    }
    const last = nOrd - 1;
    newV[last] = vecAdd(
      vecAdd(matVec(dg.dv, newV[last]), matVec(dg.dx, newX[last])),
      vecAdd(matVec(dg.da, puA[last]), puZ[last]),
    );
  }

  return { newV, newX, dg, df };
}

interface ModelDerivatives {
  dedy: Matrix;
  dedc: Matrix;
  dfdy: Matrix;
  dfdc: Matrix;
  dgdx: Matrix;
  dgdv: Matrix;
  dfdx: Matrix;
  dfdv: Matrix;
  dgdp: Matrix;
  dfdp: Matrix;
  dgdxp: Matrix[];
  dgdvp: Matrix[];
  dfdxp: Matrix[];
  dfdvp: Matrix[];
  xRef?: Float64Array;
  vRef?: Float64Array;
}

function demEvalDiff(
  xLevels: readonly Float64Array[],
  vLevels: readonly Float64Array[],
  qpP: readonly Float64Array[],
  qpU: readonly Matrix[],
  M: readonly CompiledModelLevel[],
  tNorm: number,
  diff: DiffBackend,
  bilinear: boolean,
): ModelDerivatives {
  const nl = M.length;
  let ne = 0;
  let nx = 0;
  let npTotal = 0;
  for (const lv of M) {
    ne += lv.lDim;
    nx += lv.nDim;
  }
  for (let i = 0; i < nl - 1; i++) npTotal += M[i].pDim;

  const ny = M[0].lDim;
  const nc = M[nl - 1].lDim;
  const lSizes = M.map((lv) => lv.lDim);
  const mSizes = M.slice(0, nl - 1).map((lv) => lv.mDim);
  const nSizes = M.slice(0, nl - 1).map((lv) => lv.nDim);
  const pSizes = M.slice(0, nl - 1).map((lv) => lv.pDim);

  const mkGrid = (rows: number, cols: number) =>
    Array.from({ length: rows }, () => new Array<Matrix | null>(cols).fill(null));
  const dgDvGrid = mkGrid(nl, nl - 1);
  const dgDxGrid = mkGrid(nl, nl - 1);
  const dgDpGrid = mkGrid(nl, nl - 1);
  const dfDvGrid = mkGrid(nl - 1, nl - 1);
  const dfDxGrid = mkGrid(nl - 1, nl - 1);
  const dfDpGrid = mkGrid(nl - 1, nl - 1);

  const dgdxpAll: Matrix[] = [];
  const dgdvpAll: Matrix[] = [];
  const dfdxpAll: Matrix[] = [];
  const dfdvpAll: Matrix[] = [];

  for (let i = 0; i < nl - 1; i++) {
    const lv = M[i];
    const gFn = lv.g!;
    const xI = xLevels[i];
    const vI = vLevels[i];
    const qI = qpP[i];
    const uI = qpU[i];
    const pCur = lv.pDim === 0 ? lv.pE : vecAdd(lv.pEVec, matVec(uI, qI));

    const gWithQ = (xv: Float64Array, vv: Float64Array, qv: Float64Array): Float64Array => {
      const pVal = lv.pDim === 0 ? lv.pE : vecAdd(lv.pEVec, matVec(uI, qv));
      return gFn(xv, vv, pVal, tNorm);
    };
    const fWithQ = (xv: Float64Array, vv: Float64Array, qv: Float64Array): Float64Array => {
      const pVal = lv.pDim === 0 ? lv.pE : vecAdd(lv.pEVec, matVec(uI, qv));
      return lv.f(xv, vv, pVal, tNorm);
    };

    const g0 = gFn(xI, vI, pCur, tNorm);
    const f0 = lv.f(xI, vI, pCur, tNorm);

    let dgdx: Matrix;
    let dgdv: Matrix;
    let dfdx: Matrix;
    let dfdv: Matrix;
    let dgdxpI: Matrix[] = [];
    let dgdvpI: Matrix[] = [];
    let dfdxpI: Matrix[] = [];
    let dfdvpI: Matrix[] = [];

    if (bilinear && npTotal > 0 && lv.pDim > 0) {
      const r1 = diff.mixedSecondDerivative((xv, qv) => gWithQ(xv, vI, qv), xI, qI);
      dgdxpI = r1.slices;
      dgdx = r1.J0;
      const r2 = diff.mixedSecondDerivative((vv, qv) => gWithQ(xI, vv, qv), vI, qI);
      dgdvpI = r2.slices;
      dgdv = r2.J0;
      const r3 = diff.mixedSecondDerivative((xv, qv) => fWithQ(xv, vI, qv), xI, qI);
      dfdxpI = r3.slices;
      dfdx = r3.J0;
      const r4 = diff.mixedSecondDerivative((vv, qv) => fWithQ(xI, vv, qv), vI, qI);
      dfdvpI = r4.slices;
      dfdv = r4.J0;
    } else {
      dgdx =
        lv.gx !== null
          ? lv.gx(xI, vI, pCur, tNorm)
          : diff.jacobian((xv) => gFn(xv, vI, pCur, tNorm), xI, { f0: g0 }).J;
      dgdv =
        lv.gv !== null
          ? lv.gv(xI, vI, pCur, tNorm)
          : diff.jacobian((vv) => gFn(xI, vv, pCur, tNorm), vI, { f0: g0 }).J;
      dfdx =
        lv.fx !== null
          ? lv.fx(xI, vI, pCur, tNorm)
          : diff.jacobian((xv) => lv.f(xv, vI, pCur, tNorm), xI, { f0 }).J;
      dfdv =
        lv.fv !== null
          ? lv.fv(xI, vI, pCur, tNorm)
          : diff.jacobian((vv) => lv.f(xI, vv, pCur, tNorm), vI, { f0 }).J;
    }

    let dgdp: Matrix;
    let dfdp: Matrix;
    if (lv.pDim > 0) {
      dgdp =
        lv.gp !== null
          ? matMul(lv.gp(xI, vI, pCur, tNorm), uI)
          : diff.jacobian((qv) => gWithQ(xI, vI, qv), qI, { f0: g0 }).J;
      dfdp =
        lv.fp !== null
          ? matMul(lv.fp(xI, vI, pCur, tNorm), uI)
          : diff.jacobian((qv) => fWithQ(xI, vI, qv), qI, { f0 }).J;
    } else {
      dgdp = matZeros(lv.lDim, 0);
      dfdp = matZeros(lv.nDim, 0);
    }

    dgDvGrid[i + 1][i] = matScale(matEye(lv.mDim), -1.0);
    dgDxGrid[i][i] = dgdx;
    dgDvGrid[i][i] = dgdv;
    dfDxGrid[i][i] = dfdx;
    dfDvGrid[i][i] = dfdv;
    dfDpGrid[i][i] = dfdp;
    dgDpGrid[i][i] = dgdp;

    if (bilinear && lv.pDim > 0) {
      for (let k = 0; k < lv.pDim; k++) {
        const gXp = mkGrid(nl, nl - 1);
        const gVp = mkGrid(nl, nl - 1);
        const fXp = mkGrid(nl - 1, nl - 1);
        const fVp = mkGrid(nl - 1, nl - 1);
        gXp[i][i] = dgdxpI[k];
        gVp[i][i] = dgdvpI[k];
        fXp[i][i] = dfdxpI[k];
        fVp[i][i] = dfdvpI[k];
        dgdxpAll.push(placeBlockGrid(gXp, lSizes, nSizes));
        dgdvpAll.push(placeBlockGrid(gVp, lSizes, mSizes));
        dfdxpAll.push(placeBlockGrid(fXp, nSizes, nSizes));
        dfdvpAll.push(placeBlockGrid(fVp, nSizes, mSizes));
      }
    }
  }

  return {
    dedy: matEye(ne, ny, 0),
    dedc: matScale(matEye(ne, nc, nc - ne), -1.0),
    dfdy: matZeros(nx, ny),
    dfdc: matZeros(nx, nc),
    dgdx: placeBlockGrid(dgDxGrid, lSizes, nSizes),
    dgdv: placeBlockGrid(dgDvGrid, lSizes, mSizes),
    dfdx: placeBlockGrid(dfDxGrid, nSizes, nSizes),
    dfdv: placeBlockGrid(dfDvGrid, nSizes, mSizes),
    dgdp: placeBlockGrid(dgDpGrid, lSizes, pSizes),
    dfdp: placeBlockGrid(dfDpGrid, nSizes, pSizes),
    dgdxp: dgdxpAll,
    dgdvp: dgdvpAll,
    dfdxp: dfdxpAll,
    dfdvp: dfdvpAll,
  };
}

interface DemEvalGrad {
  readonly dy: Matrix;
  readonly dc: Matrix;
  readonly dp: Matrix;
  readonly du: Matrix;
  readonly dup: Matrix[];
  readonly dpu: Matrix[];
}

function demEval(
  M: readonly CompiledModelLevel[],
  quX: readonly Float64Array[],
  quV: readonly Float64Array[],
  quY: readonly Float64Array[],
  quU: readonly Float64Array[],
  qpP: readonly Float64Array[],
  qpU: readonly Matrix[],
  nOrd: number,
  dOrd: number,
  linearMode: 0 | 1 | 4,
  tNorm: number,
  diff: DiffBackend,
  cache: { D?: ModelDerivatives },
): { readonly E: Float64Array; readonly dE: DemEvalGrad } {
  const nl = M.length;
  let ne = 0;
  let nx = 0;
  let npTotal = 0;
  for (const lv of M) {
    ne += lv.lDim;
    nx += lv.nDim;
  }
  for (let i = 0; i < nl - 1; i++) npTotal += M[i].pDim;

  const vLevels = splitVec(quV[0], M.slice(0, nl - 1).map((lv) => lv.mDim));
  const xLevels = splitVec(quX[0], M.slice(0, nl - 1).map((lv) => lv.nDim));

  const fVals: Float64Array[] = [];
  const gVals: Float64Array[] = [];
  for (let i = 0; i < nl - 1; i++) {
    const lv = M[i];
    const pCur = lv.pDim === 0 ? lv.pE : vecAdd(lv.pEVec, matVec(qpU[i], qpP[i]));
    fVals.push(lv.f(xLevels[i], vLevels[i], pCur, tNorm));
    gVals.push(lv.g!(xLevels[i], vLevels[i], pCur, tNorm));
  }

  let D: ModelDerivatives;
  if (linearMode === 0) {
    D = demEvalDiff(xLevels, vLevels, qpP, qpU, M, tNorm, diff, true);
  } else if (linearMode === 1) {
    if (cache.D === undefined) {
      D = demEvalDiff(xLevels, vLevels, qpP, qpU, M, tNorm, diff, true);
      D.xRef = new Float64Array(quX[0]);
      D.vRef = new Float64Array(quV[0]);
      cache.D = D;
    } else {
      const Dbase = cache.D;
      const dx = vecSub(quX[0], Dbase.xRef!);
      const dv = vecSub(quV[0], Dbase.vRef!);
      const dgdp = matClone(Dbase.dgdp);
      const dfdp = matClone(Dbase.dfdp);
      for (let pIdx = 0; pIdx < npTotal; pIdx++) {
        const gShift = vecAdd(matVec(Dbase.dgdxp[pIdx], dx), matVec(Dbase.dgdvp[pIdx], dv));
        for (let r = 0; r < dgdp.rows; r++) {
          dgdp.data[r * dgdp.cols + pIdx] = Dbase.dgdp.data[r * dgdp.cols + pIdx] + gShift[r];
        }
        if (nx > 0) {
          const fShift = vecAdd(matVec(Dbase.dfdxp[pIdx], dx), matVec(Dbase.dfdvp[pIdx], dv));
          for (let r = 0; r < dfdp.rows; r++) {
            dfdp.data[r * dfdp.cols + pIdx] = Dbase.dfdp.data[r * dfdp.cols + pIdx] + fShift[r];
          }
        }
      }
      D = { ...Dbase, dgdp, dfdp };
    }
  } else if (linearMode === 4) {
    if (cache.D === undefined) {
      D = demEvalDiff(xLevels, vLevels, qpP, qpU, M, tNorm, diff, true);
      cache.D = D;
    } else {
      const Dprev = cache.D;
      const Dnew = demEvalDiff(xLevels, vLevels, qpP, qpU, M, tNorm, diff, false);
      D = {
        ...Dnew,
        dgdxp: Dprev.dgdxp,
        dgdvp: Dprev.dgdvp,
        dfdxp: Dprev.dfdxp,
        dfdvp: Dprev.dfdvp,
      };
    }
  } else {
    throw new Error(`ADEMOptions.linear=${String(linearMode)} is not supported; use 0, 1, or 4.`);
  }

  // Generalized prediction errors Ev (length n*ne) and Ex (length n*nx)
  const Ev: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(ne));
  const Ex: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(nx));

  Ev[0] = vecSub(concatVecs([quY[0], quV[0]]), concatVecs([...gVals, quU[0]]));
  for (let i = 1; i < nOrd; i++) {
    const t1 = vecAdd(matVec(D.dedy, quY[i]), matVec(D.dedc, quU[i]));
    const t2 = vecAdd(matVec(D.dgdx, quX[i]), matVec(D.dgdv, quV[i]));
    Ev[i] = vecSub(t1, t2);
  }

  if (nOrd >= 2 && nx > 0) {
    Ex[0] = vecSub(quX[1], concatVecs(fVals));
    for (let i = 1; i < nOrd - 1; i++) {
      Ex[i] = vecSub(quX[i + 1], vecAdd(matVec(D.dfdx, quX[i]), matVec(D.dfdv, quV[i])));
    }
  }

  const E = concatVecs([...Ev, ...Ex]);

  // Parameter error derivatives across generalized orders
  const dgdpBlocks: Matrix[] = [D.dgdp];
  const dfdpBlocks: Matrix[] = [D.dfdp];
  for (let i = 1; i < nOrd; i++) {
    const gI = matZeros(D.dgdp.rows, D.dgdp.cols);
    const fI = matZeros(D.dfdp.rows, D.dfdp.cols);
    for (let pIdx = 0; pIdx < npTotal; pIdx++) {
      const gCol = vecAdd(matVec(D.dgdxp[pIdx], quX[i]), matVec(D.dgdvp[pIdx], quV[i]));
      setMatCol(gI, pIdx, gCol);
      if (nx > 0) {
        const fCol = vecAdd(matVec(D.dfdxp[pIdx], quX[i]), matVec(D.dfdvp[pIdx], quV[i]));
        setMatCol(fI, pIdx, fCol);
      }
    }
    dgdpBlocks.push(gI);
    dfdpBlocks.push(fI);
  }

  const I_nn = matEye(nOrd, nOrd, 0);
  const I_nd = matEye(nOrd, dOrd, 0);
  const I_nn_shift = matEye(nOrd, nOrd, 1);

  const dedyK = matKron(I_nn, D.dedy);
  const dedcK = matKron(I_nd, D.dedc);
  const dfdyK = matKron(I_nn, D.dfdy);
  const dfdcK = matKron(I_nd, D.dfdc);
  const dgdxK = matKron(I_nn, D.dgdx);
  const dgdvK = matKron(I_nd, D.dgdv);
  const dfdvK = matKron(I_nd, D.dfdv);
  const dfdxK = matSub(matKron(I_nn, D.dfdx), matKron(I_nn_shift, matEye(nx)));

  const dEDy = matVStack([dedyK, dfdyK]);
  const dEDc = matVStack([dedcK, dfdcK]);
  const dEDp =
    npTotal > 0
      ? matScale(matVStack([...dgdpBlocks, ...dfdpBlocks]), -1.0)
      : matZeros(nOrd * (ne + nx), 0);
  const dEDu = matScale(matVStack([matHStack([dgdxK, dgdvK]), matHStack([dfdxK, dfdvK])]), -1.0);

  const dEDup: Matrix[] = [];
  for (let pIdx = 0; pIdx < npTotal; pIdx++) {
    const gxp = matKron(I_nn, D.dgdxp[pIdx]);
    const gvp = matKron(I_nd, D.dgdvp[pIdx]);
    const fxp = matKron(I_nn, D.dfdxp[pIdx]);
    const fvp = matKron(I_nd, D.dfdvp[pIdx]);
    dEDup.push(matScale(matVStack([matHStack([gxp, gvp]), matHStack([fxp, fvp])]), -1.0));
  }

  // spm_cell_swap: dE.dpu[uIdx] has shape (nErr, npTotal) with col p = dEDup[p][:, uIdx]
  const nu = dEDu.cols;
  const nErr = E.length;
  const dEDpu: Matrix[] = [];
  if (npTotal > 0) {
    for (let uIdx = 0; uIdx < nu; uIdx++) {
      const m = matZeros(nErr, npTotal);
      for (let pIdx = 0; pIdx < npTotal; pIdx++) {
        const src = dEDup[pIdx];
        for (let r = 0; r < nErr; r++) {
          m.data[r * npTotal + pIdx] = src.data[r * nu + uIdx];
        }
      }
      dEDpu.push(m);
    }
  }

  return {
    E,
    dE: { dy: dEDy, dc: dEDc, dp: dEDp, du: dEDu, dup: dEDup, dpu: dEDpu },
  };
}

// ---------------------------------------------------------------------------
// Main solveAdem solver
// ---------------------------------------------------------------------------

interface GeneralizedStateSnapshot {
  qu_x: Float64Array[];
  qu_v: Float64Array[];
  qu_a: Float64Array[];
  qu_y: Float64Array[];
  qu_u: Float64Array[];
  pu_v: Float64Array[];
  pu_x: Float64Array[];
  pu_z: Float64Array[];
  pu_w: Float64Array[];
}

function cloneSnapshot(st: GeneralizedStateSnapshot): GeneralizedStateSnapshot {
  return {
    qu_x: st.qu_x.map((a) => new Float64Array(a)),
    qu_v: st.qu_v.map((a) => new Float64Array(a)),
    qu_a: st.qu_a.map((a) => new Float64Array(a)),
    qu_y: st.qu_y.map((a) => new Float64Array(a)),
    qu_u: st.qu_u.map((a) => new Float64Array(a)),
    pu_v: st.pu_v.map((a) => new Float64Array(a)),
    pu_x: st.pu_x.map((a) => new Float64Array(a)),
    pu_z: st.pu_z.map((a) => new Float64Array(a)),
    pu_w: st.pu_w.map((a) => new Float64Array(a)),
  };
}

/**
 * Solve a continuous active inference problem via generalized filtering (port of `spm_ADEM`).
 */
export function solveAdem(problem: ADEMProblem, options: SolveAdemOptions = {}): ADEMResult {
  const diffBackend = resolveDiffBackend(options.diff ?? "finite_diff");
  const rng = options.rng ?? createRng(options.seed ?? 0);

  const M = compileModel(problem.M);
  const G = compileProcess(problem.G);

  const nl = M.length;
  if (G.length !== nl) {
    throw new Error(`Hierarchy depth mismatch: M has ${nl} levels, G has ${G.length} levels.`);
  }

  const CArr = as2dTimeSeries(problem.C, G[nl - 1].lDim, "C");
  const nY = CArr.cols;
  const UArr =
    problem.U === undefined
      ? matZeros(M[nl - 1].lDim, nY)
      : as2dTimeSeries(problem.U, M[nl - 1].lDim, "U");
  if (UArr.cols !== nY) {
    throw new Error(`U shape (${UArr.rows}, ${UArr.cols}) incompatible with nY=${nY}.`);
  }

  let nx = 0;
  let nv = 0;
  for (const lv of M) {
    nx += lv.nDim;
    nv += lv.mDim;
  }
  const ny = M[0].lDim;
  const nc = M[nl - 1].lDim;

  let gr = 0;
  let ga = 0;
  let gx = 0;
  for (const lv of G) {
    gr += lv.lDim;
    ga += lv.kDim;
    gx += lv.nDim;
  }
  const gy = G[0].lDim;
  const na = ga;

  const opts = problem.options ?? {};
  const E_n = opts.n ?? (nx > 0 ? 6 : 0);
  const E_d = Math.min(opts.d ?? (nx > 0 ? 2 : 0), E_n);
  const E_s = opts.s ?? (nx > 0 ? 0.5 : 0.0);
  const dt = opts.dt ?? 1.0;
  const linearMode = opts.linear ?? 0;
  const form = opts.form ?? "Gaussian";

  const dOrd = E_d + 1;
  const nOrd = E_n + 1;
  const nu = nv * dOrd + nx * nOrd;

  if (nY < E_n) {
    throw new Error(`Time-series length N=${nY} must be >= embedding order E.n=${E_n}.`);
  }

  // Generalized precision (roughness)
  const { R: iV } = generalizedPrecision(nOrd, E_s, form);
  let { R: iGTime } = generalizedPrecision(nOrd, E_s, form);

  if (opts.Ta !== undefined) {
    const nG = matFrobNorm(iGTime);
    iGTime = matMul(iGTime, delayOperator(nOrd, -opts.Ta));
    iGTime = matScale(iGTime, nG / matFrobNorm(iGTime));
  }

  const TyMat =
    opts.Ty !== undefined ? matKron(delayOperator(nOrd, -opts.Ty), matEye(ny)) : null;

  // ReML precision components Q
  const q0Blocks = M.map((lv) => matZeros(lv.lDim, lv.lDim));
  const r0Blocks = M.map((lv) => matZeros(lv.nDim, lv.nDim));
  const Q0Zero = matKron(iV, matBlkDiag(q0Blocks));
  const R0Zero = matKron(iV, matBlkDiag(r0Blocks));
  const QComps: Matrix[] = [];
  for (let i = 0; i < nl; i++) {
    const lv = M[i];
    for (const qComp of lv.Q) {
      const qb = q0Blocks.map((b) => matClone(b));
      qb[i] = qComp;
      QComps.push(matBlkDiag([matKron(iV, matBlkDiag(qb)), R0Zero]));
    }
    for (const rComp of lv.R) {
      const rb = r0Blocks.map((b) => matClone(b));
      rb[i] = rComp;
      QComps.push(matBlkDiag([Q0Zero, matKron(iV, matBlkDiag(rb))]));
    }
  }

  // Fixed precisions Qp
  const Q0Fix = matKron(iV, matBlkDiag(M.map((lv) => lv.V)));
  const R0Fix = matKron(iV, matBlkDiag(M.map((lv) => lv.W)));
  const Qp = matBlkDiag([Q0Fix, R0Fix]);
  const nh = QComps.length;

  // Empirical prior mask iR
  const iRDiag = new Float64Array(ny + nv + nx);
  iRDiag.fill(1.0, ny);
  const iR = matKron(matEye(nOrd), matDiag(iRDiag));

  // Action precision gain iG
  const q0Act = q0Blocks.map((b) => matClone(b));
  q0Act[0] = G[0].U;
  const iG = matBlkDiag([
    matKron(iGTime, matBlkDiag(q0Act)),
    matKron(iGTime, matBlkDiag(r0Blocks)),
  ]);

  // Action restriction matrix R
  let RMask: Matrix | null = null;
  if (G[0].R !== null) {
    const RRaw = G[0].R;
    if (RRaw.rows === ny && RRaw.cols === na) {
      const RBase = matZeros(gr, na);
      for (let r = 0; r < ny; r++) {
        for (let c = 0; c < na; c++) {
          RBase.data[r * na + c] = RRaw.data[r * na + c];
        }
      }
      RMask = matKron(matEye(nOrd, 1, 0), RBase);
    } else if (opts.spmCompatR) {
      RMask = null;
    } else {
      throw new Error(
        `G[0].R shape (${RRaw.rows}, ${RRaw.cols}) does not match (ny=${ny}, na=${na}).`,
      );
    }
  }

  const aP = G[0].aP;
  const xP = matBlkDiag(M.map((lv) => lv.xP));
  const Px = matKron(
    matSlice(iV, 0, nOrd, 0, nOrd),
    matAdd(matScale(matEye(nx), Math.exp(-8.0)), xP),
  );
  const Pv = matKron(matSlice(iV, 0, dOrd, 0, dOrd), matScale(matEye(nv), Math.exp(-8.0)));
  const Pa = matScale(matEye(na), aP);
  const Pu = matBlkDiag([Px, Pv]);

  // Hyperpriors
  const phH = concatVecs([...M.map((lv) => lv.hE), ...M.map((lv) => lv.gE)]);
  const phC = matBlkDiag([...M.map((lv) => lv.hC), ...M.map((lv) => lv.gC)]);
  let qhH: Float64Array = new Float64Array(phH);
  let qhC = matClone(phC);
  const phIC = spmInv(phC);

  // Reduced parameter basis via spmSvd
  const qpU: Matrix[] = [];
  let qpP: Float64Array[] = [];
  const qpEList: Float64Array[] = [];
  const ppCBlocks: Matrix[] = [];
  for (let i = 0; i < nl - 1; i++) {
    const lv = M[i];
    const { U: uI } = spmSvd(lv.pC);
    lv.pDim = uI.cols;
    qpU.push(uI);
    const pZero = new Float64Array(lv.pDim);
    qpP.push(pZero);
    ppCBlocks.push(lv.pDim > 0 ? matMul(matMul(matTranspose(uI), lv.pC), uI) : matZeros(0, 0));
    if (lv.PInit !== null && lv.pDim > 0) {
      qpEList.push(vecAdd(pZero, matVec(matTranspose(uI), vecSub(lv.PInit, lv.pEVec))));
    } else {
      qpEList.push(new Float64Array(pZero));
    }
  }

  const Up = matBlkDiag(qpU);
  let npTotal = 0;
  for (let i = 0; i < nl - 1; i++) npTotal += M[i].pDim;
  const ppC = matBlkDiag(ppCBlocks);
  const ppIC = spmInv(ppC);
  let qpE = concatVecs(qpEList);
  let qpC = matZeros(npTotal, npTotal);

  // Generalized derivative shift operators
  const DxQ = matKron(matEye(nOrd, nOrd, 1), matEye(nx));
  const DvQ = matKron(matEye(dOrd, dOrd, 1), matEye(nv));
  const DcQ = matKron(matEye(dOrd, dOrd, 1), matEye(nc));
  const DaQ = matZeros(na, na);
  const Du = matBlkDiag([DxQ, DvQ]);
  const Dq = matBlkDiag([DxQ, DvQ, DcQ, DaQ]);

  const DxP = matKron(matEye(nOrd, nOrd, 1), matEye(gx));
  const DvP = matKron(matEye(nOrd, nOrd, 1), matEye(gr));
  const Dp = matBlkDiag([DvP, DxP, DvP, DxP]);
  const dfdw = matKron(matEye(nOrd), matEye(gx));
  const dydv = matKron(matEye(nOrd), matEye(gy, gr, 0));

  const dVdc = new Float64Array(dOrd * nc);
  let dWdu: Float64Array = new Float64Array(nu);
  let dWduu = matZeros(nu, nu);

  const nE = npTotal === 0 && nh === 0 ? 1 : (opts.nE ?? 16);
  const nM = opts.nM ?? 8;

  // Process innovations
  const { z: zList, w: wList } = smoothInnovations(
    G.map((lv) => lv.V),
    G.map((lv) => lv.W),
    nY,
    E_s,
    dt,
    rng,
  );
  zList[zList.length - 1] = matAdd(CArr, zList[zList.length - 1]);
  const zNonEmpty = zList.filter((z) => z.rows > 0);
  const wNonEmpty = wList.filter((w) => w.rows > 0);
  const ZMat = zNonEmpty.length > 0 ? matVStack(zNonEmpty) : matZeros(0, nY);
  const WMat = wNonEmpty.length > 0 ? matVStack(wNonEmpty) : matZeros(0, nY);
  const a0Vec = concatVecs(G.map((lv) => lv.a));

  const initStates = (): GeneralizedStateSnapshot => {
    const qu_x: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(nx));
    const qu_v: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(nv));
    const qu_a: Float64Array[] = [new Float64Array(a0Vec)];
    const qu_y: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(ny));
    const qu_u: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(nc));
    const pu_v: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(gr));
    const pu_x: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(gx));
    const pu_z: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(gr));
    const pu_w: Float64Array[] = Array.from({ length: nOrd }, () => new Float64Array(gx));

    qu_x[0] = concatVecs(M.slice(0, nl - 1).map((lv) => lv.x));
    qu_v[0] = concatVecs(M.slice(1).map((lv) => lv.v));
    pu_x[0] = concatVecs(G.map((lv) => lv.x));
    pu_v[0] = concatVecs(G.map((lv) => lv.v));
    return { qu_x, qu_v, qu_a, qu_y, qu_u, pu_v, pu_x, pu_z, pu_w };
  };

  let st = initStates();
  let te = 2.0;
  const FHist: number[] = [];
  let FBest = -Infinity;
  const JTrace = nE === 1 ? new Float64Array(nY) : null;

  let bestQU: ADEMPosteriorStates | null = null;
  let bestPU: ADEMProcessStates | null = null;
  let bestQpE = new Float64Array(qpE);
  let bestQpC = matClone(qpC);
  let bestQhH = new Float64Array(qhH);
  let bestQhC = matClone(qhC);

  let firstQuSnapshot: GeneralizedStateSnapshot | null = null;
  let prevActionsAll: Float64Array[] = [];

  const gLSizes = G.map((lv) => lv.lDim);
  const gNSizes = G.map((lv) => lv.nDim);
  const gKSizes = G.map((lv) => lv.kDim);
  const mLSizes = M.map((lv) => lv.lDim);
  const mNSizes = M.slice(0, nl - 1).map((lv) => lv.nDim);
  const mMSizes = M.slice(0, nl - 1).map((lv) => lv.mDim);

  const I_n_1_shift = matEye(nOrd, 1, 1);
  const I_n_n_shift = matEye(nOrd, nOrd, 1);
  const I_n_1_zero = matEye(nOrd, 1, 0);
  const I_n_n_zero = matEye(nOrd, nOrd, 0);

  for (let iE = 0; iE < nE; iE++) {
    const evalCache: { D?: ModelDerivatives } = {};

    let dFdp: Float64Array = new Float64Array(npTotal);
    let dFdpp = matZeros(npTotal, npTotal);
    let EE = matZeros(Qp.rows, Qp.cols);
    let ECE = matZeros(Qp.rows, Qp.cols);
    let EiSE = 0.0;
    let qpIC = matZeros(npTotal, npTotal);
    let HquC = 0.0;

    let iS = matClone(Qp);
    for (let hIdx = 0; hIdx < nh; hIdx++) {
      iS = matAdd(iS, matScale(QComps[hIdx], Math.exp(qhH[hIdx])));
    }
    const iP = matMul(matMul(iR, iS), iR);

    if (firstQuSnapshot !== null) {
      st = cloneSnapshot(firstQuSnapshot);
    }

    const stepQE: Float64Array[] = [];
    const stepQC: Matrix[] = [];
    const stepPC: Matrix[] = [];
    const stepQU: GeneralizedStateSnapshot[] = [];
    const stepPU: GeneralizedStateSnapshot[] = [];

    // D-step over nY samples
    for (let iY = 1; iY <= nY; iY++) {
      const tNorm = iY / nY;

      let AMat: Matrix;
      if (iY === 1 && prevActionsAll.length === 0) {
        AMat = na > 0 ? matFromCols([a0Vec]) : matZeros(0, 1);
      } else if (iE === 0) {
        const cols = [...stepQU.map((s) => s.qu_a[0]), st.qu_a[0]];
        AMat = na > 0 ? matFromCols(cols) : matZeros(0, cols.length);
      } else {
        const cols = [
          ...stepQU.map((s) => s.qu_a[0]),
          ...prevActionsAll.slice(stepQU.length),
          st.qu_a[0],
        ];
        AMat = na > 0 ? matFromCols(cols) : matZeros(0, cols.length);
      }

      st.pu_z = temporalEmbed(ZMat, nOrd, iY, 1.0);
      st.pu_w = temporalEmbed(WMat, nOrd, iY, 1.0);
      const puA = temporalEmbed(AMat, nOrd, iY, 1.0);
      st.qu_u = temporalEmbed(UArr, nOrd, iY, 1.0);

      // Evaluate generative process
      const procRes = ademDiff(G, st.pu_v, st.pu_x, puA, st.pu_z, st.pu_w, nOrd, tNorm, diffBackend);
      st.pu_v = procRes.newV;
      st.pu_x = procRes.newX;
      const { dg, df } = procRes;

      // Pass level-0 process response to qu.y
      for (let k = 0; k < nOrd; k++) {
        st.qu_y[k] = st.pu_v[k].slice(0, gy);
      }
      if (TyMat !== null) {
        const yFlat = matVec(TyMat, concatVecs(st.qu_y));
        for (let k = 0; k < nOrd; k++) {
          st.qu_y[k] = yFlat.slice(k * ny, (k + 1) * ny);
        }
      }

      // Evaluate generative model
      const { E: EVec, dE } = demEval(
        M,
        st.qu_x,
        st.qu_v,
        st.qu_y,
        st.qu_u,
        qpP,
        qpU,
        nOrd,
        dOrd,
        linearMode,
        tNorm,
        diffBackend,
        evalCache,
      );

      const dEDu = dE.du;
      const dEDuT = matTranspose(dEDu);
      const quC = spmInv(matAdd(matMul(matMul(dEDuT, iS), dEDu), Pu));
      const puC = spmInv(matAdd(matMul(matMul(dEDuT, iP), dEDu), Pu));
      HquC += spmLogDet(quC);

      // Save snapshot BEFORE D-step integration
      const snap = cloneSnapshot(st);
      stepQE.push(new Float64Array(EVec));
      stepQC.push(quC);
      stepPC.push(puC);
      stepQU.push(snap);
      stepPU.push(snap);
      if (iY === 1 && firstQuSnapshot === null) {
        firstQuSnapshot = cloneSnapshot(st);
      }

      if (nh > 0) {
        const ECEu = matMul(matMul(dEDu, quC), dEDuT);
        ECE = matAdd(ECE, ECEu);
        if (npTotal > 0) {
          const ECEp = matMul(matMul(dE.dp, qpC), matTranspose(dE.dp));
          ECE = matAdd(ECE, ECEp);
        }
      }

      // Parameter uncertainty correction
      if (npTotal > 0) {
        const nErr = EVec.length;
        const CJp = matZeros(npTotal * nErr, nu);
        const dEdpuMat = matZeros(npTotal * nErr, nu);
        for (let uIdx = 0; uIdx < nu; uIdx++) {
          const cjpCol = matFlattenColMajor(matMul(matMul(qpC, matTranspose(dE.dpu[uIdx])), iS));
          const dedCol = matFlattenColMajor(matTranspose(dE.dpu[uIdx]));
          setMatCol(CJp, uIdx, cjpCol);
          setMatCol(dEdpuMat, uIdx, dedCol);
        }
        const CJpT = matTranspose(CJp);
        dWdu = matVec(CJpT, matFlattenColMajor(matTranspose(dE.dp)));
        dWduu = matMul(CJpT, dEdpuMat);
      }

      // Tensor products for process Jacobian
      const Dgda = matKron(I_n_1_shift, dg.da);
      const Dgdv = matKron(I_n_n_shift, dg.dv);
      const Dgdx = matKron(I_n_n_shift, dg.dx);
      const dfdaK = matKron(I_n_1_zero, df.da);
      const dfdvK = matKron(I_n_n_zero, df.dv);
      const dfdxK = matKron(I_n_n_zero, df.dx);
      const dgdaK = matKron(I_n_1_zero, dg.da);
      const dgdxK = matKron(I_n_n_zero, dg.dx);

      let Dfdx: Matrix;
      if (gx > 0) {
        Dfdx = matZeros(nOrd * gx, nOrd * gx);
        let dfPow = matEye(gx);
        for (let kPow = 1; kPow <= nOrd; kPow++) {
          Dfdx = matAdd(Dfdx, matKron(matEye(nOrd, nOrd, -kPow), dfPow));
          dfPow = matMul(dfPow, df.dx);
        }
      } else {
        Dfdx = matZeros(0, 0);
      }

      const dEDv = matMul(dE.dy, dydv);
      let actionSens = matAdd(dgdaK, matMul(matMul(dgdxK, Dfdx), dfdaK));
      if (RMask !== null) {
        actionSens = hadamardMul(actionSens, RMask);
      }
      const dEDa = matMul(dEDv, actionSens);
      const dEDaT = matTranspose(dEDa);

      // First & second derivatives of variational free energy
      const quXv = concatVecs([...st.qu_x.slice(0, nOrd), ...st.qu_v.slice(0, dOrd)]);
      const iSE = matVec(iS, EVec);
      const iGE = matVec(iG, EVec);

      const dVdu = vecSub(
        vecSub(vecScale(matVec(dEDuT, iSE), -1.0), matVec(Pu, quXv)),
        vecScale(dWdu, 0.5),
      );
      const dVda = vecSub(vecScale(matVec(dEDaT, iGE), -1.0), matVec(Pa, st.qu_a[0]));

      const dEDuTiS = matMul(dEDuT, iS);
      const dEDaTiG = matMul(dEDaT, iG);

      const dVduu = matSub(
        matSub(matScale(matMul(dEDuTiS, dEDu), -1.0), Pu),
        matScale(dWduu, 0.5),
      );
      const dVdaa = matSub(matScale(matMul(dEDaTiG, dEDa), -1.0), Pa);
      const dVduv = matScale(matMul(dEDuTiS, dEDv), -1.0);
      const dVduc = matScale(matMul(dEDuTiS, dE.dc), -1.0);
      const dVdua = matScale(matMul(dEDuTiS, dEDa), -1.0);
      const dVdav = matScale(matMul(dEDaTiG, dEDv), -1.0);
      const dVdau = matScale(matMul(dEDaTiG, dEDu), -1.0);
      const dVdac = matScale(matMul(dEDaTiG, dE.dc), -1.0);

      // Assemble joint D-step state, gradient, and variational flow Jacobian
      const pVec = concatVecs([
        ...st.pu_v.slice(0, nOrd),
        ...st.pu_x.slice(0, nOrd),
        ...st.pu_z.slice(0, nOrd),
        ...st.pu_w.slice(0, nOrd),
      ]);
      const qVec = concatVecs([
        ...st.qu_x.slice(0, nOrd),
        ...st.qu_v.slice(0, dOrd),
        ...st.qu_u.slice(0, dOrd),
        st.qu_a[0],
      ]);
      const uVec = concatVecs([pVec, qVec]);
      const dFdu = concatVecs([
        matVec(Dp, pVec),
        vecAdd(concatVecs([dVdu, dVdc, dVda]), matVec(Dq, qVec)),
      ]);

      const blkSizes = [nOrd * gr, nOrd * gx, nOrd * gr, nOrd * gx, nu, dOrd * nc, na];
      const grid: (Matrix | null)[][] = [
        [Dgdv, Dgdx, DvP, null, null, null, Dgda],
        [dfdvK, dfdxK, null, dfdw, null, null, dfdaK],
        [null, null, DvP, null, null, null, null],
        [null, null, null, DxP, null, null, null],
        [dVduv, null, null, null, matAdd(Du, dVduu), dVduc, dVdua],
        [null, null, null, null, null, DcQ, null],
        [dVdav, null, null, null, dVdau, dVdac, dVdaa],
      ];
      const dFduu = placeBlockGrid(grid, blkSizes, blkSizes);

      const du = localLinearize(dFduu, dFdu, dt);
      const uNew = vecAdd(uVec, du);

      // Unpack updated states (preserving pu.z, pu.w, qu.u untouched)
      const parts = splitVec(uNew, blkSizes);
      st.pu_v = Array.from({ length: nOrd }, (_, k) => parts[0].slice(k * gr, (k + 1) * gr));
      st.pu_x = Array.from({ length: nOrd }, (_, k) => parts[1].slice(k * gx, (k + 1) * gx));
      const quXNew = parts[4].slice(0, nOrd * nx);
      const quVNew = parts[4].slice(nOrd * nx);
      st.qu_x = Array.from({ length: nOrd }, (_, k) => quXNew.slice(k * nx, (k + 1) * nx));
      for (let k = 0; k < dOrd; k++) {
        st.qu_v[k] = quVNew.slice(k * nv, (k + 1) * nv);
      }
      st.qu_a = [parts[6]];

      // Accumulate E-step gradients
      if (npTotal > 0) {
        const nErr = EVec.length;
        const CJu = matZeros(nu * nErr, npTotal);
        const dEdupMat = matZeros(nu * nErr, npTotal);
        for (let pIdx = 0; pIdx < npTotal; pIdx++) {
          const cjuCol = matFlattenColMajor(matMul(matMul(quC, matTranspose(dE.dup[pIdx])), iS));
          const dedCol = matFlattenColMajor(matTranspose(dE.dup[pIdx]));
          setMatCol(CJu, pIdx, cjuCol);
          setMatCol(dEdupMat, pIdx, dedCol);
        }
        const CJuT = matTranspose(CJu);
        const dWdp = matVec(CJuT, matFlattenColMajor(matTranspose(dEDu)));
        const dWdpp = matMul(CJuT, dEdupMat);
        const dEDpT = matTranspose(dE.dp);
        const dEDpTiSdEDp = matMul(matMul(dEDpT, iS), dE.dp);
        dFdp = vecSub(vecSub(dFdp, vecScale(dWdp, 0.5)), matVec(dEDpT, iSE));
        dFdpp = matSub(matSub(dFdpp, matScale(dWdpp, 0.5)), dEDpTiSdEDp);
        qpIC = matAdd(qpIC, dEDpTiSdEDp);
      }

      const eiseStep = vecDot(EVec, iSE);
      EiSE += eiseStep;
      if (nh > 0) {
        EE = matAdd(EE, outerProduct(EVec, EVec));
      }
      if (nE === 1 && JTrace !== null) {
        JTrace[iY - 1] = -0.5 * eiseStep + spmLogDet(quC) + 0.5 * spmLogDet(iS);
      }
    }

    prevActionsAll = stepQU.map((s) => new Float64Array(s.qu_a[0]));

    // E-step: parameter update
    dFdp = vecSub(dFdp, matVec(ppIC, qpE));
    dFdpp = matSub(dFdpp, ppIC);
    qpIC = matAdd(qpIC, ppIC);
    qpC = spmInv(qpIC);
    const dp =
      npTotal > 0 ? localLinearize(dFdpp, dFdp, new RegularizedStep(te)) : new Float64Array(0);
    qpE = vecAdd(qpE, dp);
    qpP = splitVec(qpE, M.slice(0, nl - 1).map((lv) => lv.pDim));

    // M-step: hyperparameter ReML updates
    let mh: Float64Array = new Float64Array(nh);
    let qhE = vecSub(qhH, phH);
    for (let mIter = 0; mIter < nM; mIter++) {
      if (nh === 0) break;
      iS = matClone(Qp);
      for (let hIdx = 0; hIdx < nh; hIdx++) {
        iS = matAdd(iS, matScale(QComps[hIdx], Math.exp(qhH[hIdx])));
      }
      const SMat = spmInv(iS);
      const dS = matSub(matAdd(ECE, EE), matScale(SMat, nY));

      const dPdh = QComps.map((Qc, hIdx) => matScale(Qc, Math.exp(qhH[hIdx])));
      let dFdh: Float64Array = new Float64Array(nh);
      for (let hIdx = 0; hIdx < nh; hIdx++) {
        dFdh[hIdx] = -0.5 * matTrace(matMul(dPdh[hIdx], dS));
      }
      let dFdhh = matZeros(nh, nh);
      for (let h1 = 0; h1 < nh; h1++) {
        const p1S = matMul(dPdh[h1], SMat);
        for (let h2 = 0; h2 < nh; h2++) {
          const p2S = matMul(dPdh[h2], SMat);
          dFdhh.data[h1 * nh + h2] = -0.5 * matTrace(matMul(p1S, p2S)) * nY;
        }
      }

      qhE = vecSub(qhH, phH);
      dFdh = vecSub(dFdh, matVec(phIC, qhE));
      dFdhh = matSub(dFdhh, phIC);

      const dh = localLinearize(dFdhh, dFdh);
      qhH = vecAdd(qhH, dh);
      mh = vecAdd(mh, dh);
      qhC = matScale(spmInv(dFdhh), -1.0);
      if (vecDot(dFdh, dh) < 1e-2 || vecL1Norm(dh) < Math.exp(-8.0)) break;
    }

    // Objective L (negative free energy)
    const L =
      -0.5 * EiSE -
      0.5 * vecDot(qpE, matVec(ppIC, qpE)) -
      0.5 * vecDot(qhE, matVec(phIC, qhE)) +
      0.5 * HquC +
      0.5 * spmLogDet(qpC) +
      0.5 * spmLogDet(qhC) -
      0.5 * spmLogDet(ppC) -
      0.5 * spmLogDet(phC) +
      0.5 * spmLogDet(iS) * nY -
      0.5 * nOrd * ny * nY * Math.log(2.0 * Math.PI);

    if (L > FBest || iE < 2) {
      const PU_v = gLSizes.map((s) => matZeros(s, nY));
      const PU_z = gLSizes.map((s) => matZeros(s, nY));
      const PU_x = gNSizes.map((s) => matZeros(s, nY));
      const PU_w = gNSizes.map((s) => matZeros(s, nY));
      const QU_a = gKSizes.map((s) => matZeros(s, nY));

      const QU_v = mLSizes.map((s) => matZeros(s, nY));
      const QU_z = mLSizes.map((s) => matZeros(s, nY));
      const QU_x = mNSizes.map((s) => matZeros(s, nY));
      const QU_w = mNSizes.map((s) => matZeros(s, nY));

      const QU_S: Matrix[] = [];
      const PU_S: Matrix[] = [];
      const QU_C: Matrix[] = [];
      const PU_C: Matrix[] = [];

      for (let tIdx = 0; tIdx < nY; tIdx++) {
        const aLv = splitVec(stepQU[tIdx].qu_a[0], gKSizes);
        const pvLv = splitVec(stepPU[tIdx].pu_v[0], gLSizes);
        const pxLv = splitVec(stepPU[tIdx].pu_x[0], gNSizes);
        const pzLv = splitVec(stepPU[tIdx].pu_z[0], gLSizes);
        const pwLv = splitVec(stepPU[tIdx].pu_w[0], gNSizes);
        for (let lvI = 0; lvI < nl; lvI++) {
          setMatCol(PU_v[lvI], tIdx, pvLv[lvI]);
          setMatCol(PU_z[lvI], tIdx, pzLv[lvI]);
          setMatCol(PU_x[lvI], tIdx, pxLv[lvI]);
          setMatCol(PU_w[lvI], tIdx, pwLv[lvI]);
          setMatCol(QU_a[lvI], tIdx, aLv[lvI]);
        }

        const qvLv = splitVec(stepQU[tIdx].qu_v[0], mMSizes);
        const qxLv = splitVec(stepQU[tIdx].qu_x[0], mNSizes);
        const qzLv = splitVec(stepQE[tIdx].slice(0, ny + nv), mLSizes);
        const qwLv = splitVec(
          stepQE[tIdx].slice((ny + nv) * nOrd, (ny + nv) * nOrd + nx),
          mNSizes,
        );
        for (let lvI = 0; lvI < nl - 1; lvI++) {
          setMatCol(QU_v[lvI + 1], tIdx, qvLv[lvI]);
          setMatCol(QU_z[lvI], tIdx, qzLv[lvI]);
          setMatCol(QU_x[lvI], tIdx, qxLv[lvI]);
          setMatCol(QU_w[lvI], tIdx, qwLv[lvI]);
        }
        setMatCol(QU_v[0], tIdx, vecSub(stepQU[tIdx].qu_y[0], qzLv[0]));
        setMatCol(QU_z[nl - 1], tIdx, qzLv[nl - 1]);

        QU_S.push(matSlice(stepQC[tIdx], 0, nx, 0, nx));
        PU_S.push(matSlice(stepPC[tIdx], 0, nx, 0, nx));
        QU_C.push(matSlice(stepQC[tIdx], nx * nOrd, nx * nOrd + nv, nx * nOrd, nx * nOrd + nv));
        PU_C.push(matSlice(stepPC[tIdx], nx * nOrd, nx * nOrd + nv, nx * nOrd, nx * nOrd + nv));
      }

      bestQU = { v: QU_v, x: QU_x, z: QU_z, w: QU_w, a: QU_a, C: QU_C, S: QU_S };
      bestPU = { v: PU_v, x: PU_x, z: PU_z, w: PU_w, C: PU_C, S: PU_S };
      bestQpE = new Float64Array(qpE);
      bestQpC = matClone(qpC);
      bestQhH = new Float64Array(qhH);
      bestQhC = matClone(qhC);

      FBest = L;
      FHist.push(L);
      te = Math.min(te + 1.0, 8.0);
    } else {
      qpE = new Float64Array(bestQpE);
      qpC = matClone(bestQpC);
      qhH = new Float64Array(bestQhH);
      qhC = matClone(bestQhC);
      FHist.push(FBest);
      te = Math.min(te - 1.0, 0.0);
    }

    if (vecL1Norm(dp) < Math.exp(-8.0) && vecL1Norm(mh) < Math.exp(-8.0)) {
      break;
    }
  }

  const pEAll = concatVecs(M.slice(0, nl - 1).map((lv) => lv.pEVec));
  const qPFlat = npTotal > 0 ? vecAdd(matVec(Up, bestQpE), pEAll) : pEAll;
  const qP_P = splitVec(qPFlat, M.slice(0, nl - 1).map((lv) => lv.pEVec.length));
  const qP_C = npTotal > 0 ? matMul(matMul(Up, bestQpC), matTranspose(Up)) : matZeros(0, 0);

  return {
    qU: bestQU!,
    pU: bestPU!,
    Y: bestPU!.v[0],
    F: Float64Array.from(FHist),
    J: JTrace,
    qP_P,
    qP_C,
    qH_h: bestQhH,
    qH_C: bestQhC,
  };
}
