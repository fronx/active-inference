/**
 * Faithful TypeScript port of SPM12's discrete active inference solver (`spm_MDP_VB_X`).
 *
 * Implements factorized POMDP variational message passing (VMP), expected free energy (EFE)
 * evaluation with epistemic & parameter-novelty terms, variational policy precision updates
 * (with simulated phasic dopamine traces), Dirichlet parameter learning (`a, b, c, d, e`),
 * HMM mode, multi-trial sequences, and hierarchical early stopping.
 *
 * Indexing convention: all state, outcome, and action indices are **0-based**, with `-1`
 * indicating an unspecified entry to be sampled by the generative process.
 */

import { type Rng, createRng } from "../core/types.js";
import {
  type Matrix,
  type Tensor,
  isMatrix,
  isTensor,
  matFrom2D,
  matZeros,
  spmSoftmaxVec,
  vecDot,
} from "../math/linalg.js";
import {
  colNorm,
  colNormVec,
  dirichletNovelty,
  expectedInfoGain,
  klDirichlet,
  spmLog,
  spmPsi,
  tensorClone,
  tensorCross,
  tensorDot,
  tensorFromNested,
  tensorFull,
  tensorSize,
  tensorZeros,
} from "../math/tensors.js";

export interface MDPOptions {
  /** Fix precision `w = 1 / beta` (`OPTIONS.gamma`). */
  readonly gammaFixed?: boolean;
  /** Post-dict initial states across trials (`OPTIONS.D`). */
  readonly updateD?: boolean | readonly boolean[];
}

export type TensorInput = Tensor | Matrix | Float64Array | readonly unknown[];
export type VecInput = Float64Array | readonly number[];
export type Int2DInput = readonly (readonly number[])[] | readonly number[] | Int32Array;
export type Int3DInput = readonly (readonly (readonly number[])[])[] | readonly (readonly number[])[];

export interface MDPProblem {
  /** Likelihood tensors `A[g]`: shape `(No_g, Ns_0, ..., Ns_{Nf-1})`. */
  readonly A: readonly TensorInput[];
  /** Transition tensors `B[f]`: shape `(Ns_f, Ns_f, Nu_f)` or `(Ns_f, Ns_f)`. */
  readonly B: readonly TensorInput[];
  /** Optional log prior preferences `C[g]`: shape `(No_g, T)` or `(No_g,)`. */
  readonly C?: readonly TensorInput[];
  /** Optional initial state priors `D[f]`: shape `(Ns_f,)`. */
  readonly D?: readonly VecInput[];
  /** Optional prior over policies `E`: shape `(Np,)`. */
  readonly E?: VecInput;
  /** Optional 0-based allowable action sequences `V`: shape `(T - 1, Np, Nf)` or `(T - 1, Np)`. */
  readonly V?: Int3DInput;
  /** Optional 0-based repeatable action policies `U`: shape `(Np, Nf)` or `(1, Np, Nf)`. */
  readonly U?: Int3DInput;
  /** Horizon `T` (required when using moving policies `U`). */
  readonly T?: number;
  // Optional Dirichlet concentration parameters
  readonly a?: readonly TensorInput[];
  readonly b?: readonly TensorInput[];
  readonly c?: readonly TensorInput[];
  readonly d?: readonly VecInput[];
  readonly e?: VecInput;
  // Optional fixed/initial trajectories (0-based; -1 = unset)
  readonly s?: Int2DInput;
  readonly o?: Int2DInput;
  readonly u?: Int2DInput;
  /** Optional probabilistic observations `O[g]`: shape `(No_g, T)` (HMM mode). */
  readonly O?: readonly TensorInput[];
  // Hyperparameters matching spm_MDP_VB_X defaults
  readonly alpha?: number;
  readonly beta?: number;
  readonly zeta?: number;
  readonly eta?: number;
  readonly tau?: number;
  readonly chi?: number;
  readonly erp?: number;
  readonly nIter?: number;
  /** Optional factors checked for hierarchical early stopping. */
  readonly factor?: readonly number[];
}

export interface MDPResult {
  readonly T: number;
  /** `(Nf, T)` 0-based states (0 cols in HMM mode). */
  readonly s: { readonly rows: number; readonly cols: number; readonly data: Int32Array };
  /** `(Ng, T)` 0-based outcomes (0 cols in HMM mode). */
  readonly o: { readonly rows: number; readonly cols: number; readonly data: Int32Array };
  /** `(Nf, T - 1)` 0-based actions (0 cols in HMM mode). */
  readonly u: { readonly rows: number; readonly cols: number; readonly data: Int32Array };
  /** `[g][t]` outcome probability vectors. */
  readonly O: Float64Array[][];
  /** `(*Nu, T - 1)` marginal action probabilities. */
  readonly P: Tensor;
  /** `(Np, T)` posterior over policies. */
  readonly R: Matrix;
  /** `[f]`: `(Ns_f, S, Np)` policy-conditioned state beliefs. */
  readonly Q: Tensor[];
  /** `[f]`: `(Ns_f, S)` BMA hidden state beliefs. */
  readonly X: Matrix[];
  /** `[g]`: `(No_g, T)` normalized log preferences. */
  readonly C: Matrix[];
  /** `(Np, T)` negative variational free energy per policy. */
  readonly F: Matrix;
  /** `(Np, T)` negative expected free energy per policy. */
  readonly G: Matrix;
  /** `(T,)` total negative free energy over time. */
  readonly H: Float64Array;
  /** `(T,)` expected policy precision. */
  readonly w: Float64Array;
  /** `(T * Ni,)` precision trajectory across iterations. */
  readonly wn: Float64Array;
  /** `(T * Ni,)` simulated phasic dopamine response. */
  readonly dn: Float64Array;
  /** `(Np, T * Ni)` policy belief trajectory. */
  readonly un: Matrix;
  /** `[f]`: `(Ni, Ns_f, S, T)` neuronal state encoding. */
  readonly xn: Tensor[];
  /** `[f]`: `(Ni, Ns_f, S, T)` neuronal prediction errors. */
  readonly vn: Tensor[];
  /** `(T,)` wall-clock inference time per step (seconds). */
  readonly rt: Float64Array;
  // Learned Dirichlet parameters & complexities
  readonly a?: Tensor[];
  readonly b?: Tensor[];
  readonly c?: Matrix[];
  readonly d?: Float64Array[];
  readonly e?: Float64Array;
  readonly Fa?: Float64Array;
  readonly Fb?: Float64Array;
  readonly Fc?: Float64Array;
  readonly Fd?: Float64Array;
  readonly Fe?: number;
}

export interface SolveMdpOptions {
  readonly options?: MDPOptions;
  readonly rng?: Rng;
  readonly seed?: number;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

function nowSeconds(): number {
  const perf = (globalThis as { performance?: { now(): number } }).performance;
  return perf !== undefined ? perf.now() * 1e-3 : Date.now() * 1e-3;
}

function toTensor(input: TensorInput): Tensor {
  if (isTensor(input)) return tensorClone(input);
  if (isMatrix(input)) return { shape: [input.rows, input.cols], data: new Float64Array(input.data) };
  if (input instanceof Float64Array) return { shape: [input.length], data: new Float64Array(input) };
  return tensorFromNested(input);
}

function toVec(input: VecInput): Float64Array {
  return input instanceof Float64Array ? new Float64Array(input) : Float64Array.from(input);
}

function sampleCategorical(probs: ArrayLike<number>, rng: Rng): number {
  const u = rng();
  let cdf = 0;
  for (let i = 0; i < probs.length; i++) {
    cdf += probs[i];
    if (u < cdf) return i;
  }
  return probs.length - 1;
}

function gradient1D(v: Float64Array): Float64Array {
  const n = v.length;
  const out = new Float64Array(n);
  if (n <= 1) return out;
  out[0] = v[1] - v[0];
  out[n - 1] = v[n - 1] - v[n - 2];
  for (let i = 1; i < n - 1; i++) {
    out[i] = 0.5 * (v[i + 1] - v[i - 1]);
  }
  return out;
}

function normalizeB(BList: readonly TensorInput[]): Tensor[] {
  return BList.map((raw) => {
    let t = toTensor(raw);
    if (t.shape.length === 2) {
      t = { shape: [t.shape[0], t.shape[1], 1], data: t.data };
    }
    if (t.shape.length !== 3 || t.shape[0] !== t.shape[1]) {
      throw new Error(`Each B[f] must have shape (Ns, Ns, Nu), got (${t.shape.join(", ")}).`);
    }
    const [ns, , nu] = t.shape;
    const out = new Float64Array(t.data.length);
    for (let u = 0; u < nu; u++) {
      for (let sPrev = 0; sPrev < ns; sPrev++) {
        let sum = 0;
        for (let sNext = 0; sNext < ns; sNext++) {
          sum += t.data[(sNext * ns + sPrev) * nu + u];
        }
        const uniform = 1.0 / ns;
        for (let sNext = 0; sNext < ns; sNext++) {
          const idx = (sNext * ns + sPrev) * nu + u;
          out[idx] = sum === 0 || !Number.isFinite(sum) ? uniform : t.data[idx] / sum;
        }
      }
    }
    return { shape: [ns, ns, nu], data: out };
  });
}

function normalizeA(AList: readonly TensorInput[], Ns: readonly number[]): Tensor[] {
  return AList.map((raw, g) => {
    const t = toTensor(raw);
    const tail = t.shape.slice(1);
    if (tail.length !== Ns.length || tail.some((d, i) => d !== Ns[i])) {
      throw new Error(
        `A[${g}] state dimensions (${tail.join(", ")}) do not match B factor sizes (${Ns.join(", ")}).`,
      );
    }
    return colNorm(t);
  });
}

interface PolicySpec {
  readonly T: number;
  /** Flat Int32Array of shape `(steps, Np, Nf)` where `steps = VRows`. */
  readonly V: Int32Array;
  readonly VRows: number;
  readonly Np: number;
  readonly isHmm: boolean;
  readonly movingU: boolean;
  readonly UBase: Int32Array | null;
}

function resolvePolicies(prob: MDPProblem, Nu: readonly number[], Nf: number): PolicySpec {
  const hasU = prob.U !== undefined;
  const hasV = prob.V !== undefined;

  if (hasU && prob.U !== undefined) {
    const t = tensorFromNested(prob.U);
    let rows2d: number;
    let data: Int32Array;
    if (t.shape.length === 3 && t.shape[0] === 1 && t.shape[2] === Nf) {
      rows2d = t.shape[1];
      data = Int32Array.from(t.data, (v) => Math.trunc(v));
    } else if (t.shape.length === 2 && t.shape[1] === Nf) {
      rows2d = t.shape[0];
      data = Int32Array.from(t.data, (v) => Math.trunc(v));
    } else if (t.shape.length === 1 && Nf === 1) {
      rows2d = t.shape[0];
      data = Int32Array.from(t.data, (v) => Math.trunc(v));
    } else {
      throw new Error(`U must have shape (Np, Nf=${Nf}), got (${t.shape.join(", ")}).`);
    }
    const isHmm = rows2d < 2 && prob.O !== undefined && prob.o === undefined;
    const T = prob.T ?? 2;
    const vRows = Math.max(T - 1, 1);
    const V = new Int32Array(vRows * rows2d * Nf);
    V.set(data, 0);
    return { T, V, VRows: vRows, Np: rows2d, isHmm, movingU: true, UBase: new Int32Array(data) };
  }

  if (hasV && prob.V !== undefined) {
    const t = tensorFromNested(prob.V);
    let vSteps: number;
    let np: number;
    let nf: number;
    if (t.shape.length === 2) {
      [vSteps, np] = t.shape;
      nf = 1;
    } else if (t.shape.length === 3) {
      [vSteps, np, nf] = t.shape;
    } else {
      throw new Error(`V must have shape (T-1, Np, Nf=${Nf}), got (${t.shape.join(", ")}).`);
    }
    if (nf !== Nf) {
      throw new Error(`V factor dim ${nf} does not match Nf=${Nf}.`);
    }
    const isHmm = np < 2 && prob.O !== undefined && prob.o === undefined;
    const T = prob.T ?? vSteps + 1;
    const useSteps = Math.min(vSteps, Math.max(T - 1, 0));
    const V = new Int32Array(useSteps * np * Nf);
    for (let i = 0; i < V.length; i++) V[i] = Math.trunc(t.data[i]);
    return { T, V, VRows: useSteps, Np: np, isHmm, movingU: false, UBase: null };
  }

  if (prob.O !== undefined && prob.o === undefined) {
    const o0 = toTensor(prob.O[0]);
    const T = o0.shape[1];
    const vRows = Math.max(T - 1, 1);
    return {
      T,
      V: new Int32Array(vRows * 1 * Nf),
      VRows: vRows,
      Np: 1,
      isHmm: true,
      movingU: false,
      UBase: null,
    };
  }

  // Default moving policy U = Cartesian product of all controls (F-order matching spm_MDP_check)
  let totalPolicies = 1;
  for (const nu of Nu) totalPolicies *= nu;
  const UBase = new Int32Array(totalPolicies * Nf);
  for (let p = 0; p < totalPolicies; p++) {
    let rem = p;
    for (let f = 0; f < Nf; f++) {
      UBase[p * Nf + f] = rem % Nu[f];
      rem = Math.floor(rem / Nu[f]);
    }
  }
  const T = prob.T ?? 2;
  const vRows = Math.max(T - 1, 1);
  const V = new Int32Array(vRows * totalPolicies * Nf);
  V.set(UBase, 0);
  return { T, V, VRows: vRows, Np: totalPolicies, isHmm: false, movingU: true, UBase };
}

function parseInt2D(
  input: Int2DInput | undefined,
  rows: number,
  cols: number,
): Int32Array {
  const out = new Int32Array(rows * cols).fill(-1);
  if (input === undefined || cols === 0) return out;
  if (input instanceof Int32Array) {
    for (let r = 0; r < Math.min(rows, input.length); r++) out[r * cols] = input[r];
    return out;
  }
  if (input.length === 0) return out;
  if (typeof input[0] === "number") {
    const arr = input as readonly number[];
    for (let r = 0; r < Math.min(rows, arr.length); r++) out[r * cols] = Math.trunc(arr[r]);
    return out;
  }
  const mat2d = input as readonly (readonly number[])[];
  const useR = Math.min(rows, mat2d.length);
  for (let r = 0; r < useR; r++) {
    const useC = Math.min(cols, mat2d[r].length);
    for (let c = 0; c < useC; c++) {
      out[r * cols + c] = Math.trunc(mat2d[r][c]);
    }
  }
  return out;
}

function softmaxColsMatrix(M: Matrix): Matrix {
  const out = matZeros(M.rows, M.cols);
  for (let c = 0; c < M.cols; c++) {
    const col = new Float64Array(M.rows);
    for (let r = 0; r < M.rows; r++) col[r] = M.data[r * M.cols + c];
    const sm = spmSoftmaxVec(col);
    for (let r = 0; r < M.rows; r++) out.data[r * M.cols + c] = sm[r];
  }
  return out;
}

function solveSingleTrial(prob: MDPProblem, options: MDPOptions, rng: Rng): MDPResult {
  const BProc = normalizeB(prob.B);
  const Nf = BProc.length;
  const Ns = BProc.map((Bf) => Bf.shape[0]);
  const Nu = BProc.map((Bf) => Bf.shape[2]);

  const AProc = normalizeA(prob.A, Ns);
  const Ng = AProc.length;
  const No = AProc.map((Ag) => Ag.shape[0]);

  const pol = resolvePolicies(prob, Nu, Nf);
  const { T, VRows, Np, isHmm, movingU, UBase } = pol;
  const VArr = new Int32Array(pol.V);
  const gammaFixed = movingU ? true : (options.gammaFixed ?? false);

  const S = VRows > 0 ? VRows + 1 : 1;
  const Ni = prob.nIter ?? 16;

  // Validate action indices
  for (let step = 0; step < VRows; step++) {
    for (let p = 0; p < Np; p++) {
      for (let f = 0; f < Nf; f++) {
        const idx = VArr[(step * Np + p) * Nf + f];
        if (idx < 0 || idx >= Nu[f]) {
          throw new Error(`Policy action index ${idx} out of bounds for factor ${f} (Nu=${Nu[f]}).`);
        }
      }
    }
  }

  // Likelihood model (A vs Dirichlet a)
  const aCur: Tensor[] | undefined = prob.a !== undefined ? prob.a.map((ag) => toTensor(ag)) : undefined;
  const pA: Tensor[] | undefined = aCur !== undefined ? aCur.map((ag) => tensorClone(ag)) : undefined;
  const wA: Tensor[] | undefined =
    aCur !== undefined
      ? aCur.map((ag) => {
          const nov = dirichletNovelty(ag);
          for (let i = 0; i < nov.data.length; i++) {
            if (!(ag.data[i] > 0)) nov.data[i] = 0;
          }
          return nov;
        })
      : undefined;
  const AMod: Tensor[] = [];
  for (let g = 0; g < Ng; g++) {
    AMod.push(aCur !== undefined ? colNorm(aCur[g]) : AProc[g]);
  }

  // Transition model (B vs Dirichlet b)
  let bCur: Tensor[] | undefined;
  let pB: Tensor[] | undefined;
  if (prob.b !== undefined) {
    bCur = prob.b.map((raw) => {
      const t = toTensor(raw);
      return t.shape.length === 2 ? { shape: [t.shape[0], t.shape[1], 1], data: t.data } : t;
    });
    pB = bCur.map((bf) => tensorClone(bf));
  }

  const sB: Tensor[] = [];
  const rB: Tensor[] = [];
  for (let f = 0; f < Nf; f++) {
    const src = bCur !== undefined && !isHmm ? bCur[f] : BProc[f];
    const ns = Ns[f];
    const nu = Nu[f];
    const sf = new Float64Array(ns * ns * nu);
    const rf = new Float64Array(ns * ns * nu);
    for (let u = 0; u < nu; u++) {
      // Forward column-norm: normalize over sNext for each sPrev
      for (let sPrev = 0; sPrev < ns; sPrev++) {
        let sum = 0;
        for (let sNext = 0; sNext < ns; sNext++) sum += src.data[(sNext * ns + sPrev) * nu + u];
        for (let sNext = 0; sNext < ns; sNext++) {
          const idx = (sNext * ns + sPrev) * nu + u;
          sf[idx] = sum === 0 || !Number.isFinite(sum) ? 1.0 / ns : src.data[idx] / sum;
        }
      }
      // Backward column-norm of transpose: normalize over sPrev for each sNext, stored as rB[sPrev, sNext, u]
      for (let sNext = 0; sNext < ns; sNext++) {
        let sum = 0;
        for (let sPrev = 0; sPrev < ns; sPrev++) sum += src.data[(sNext * ns + sPrev) * nu + u];
        for (let sPrev = 0; sPrev < ns; sPrev++) {
          const srcIdx = (sNext * ns + sPrev) * nu + u;
          const dstIdx = (sPrev * ns + sNext) * nu + u;
          rf[dstIdx] = sum === 0 || !Number.isFinite(sum) ? 1.0 / ns : src.data[srcIdx] / sum;
        }
      }
    }
    sB.push({ shape: [ns, ns, nu], data: sf });
    rB.push({ shape: [ns, ns, nu], data: rf });
  }

  // Initial state priors (D vs Dirichlet d)
  const dCur: Float64Array[] | undefined =
    prob.d !== undefined ? prob.d.map((df) => toVec(df)) : undefined;
  const pD: Float64Array[] | undefined =
    dCur !== undefined ? dCur.map((df) => new Float64Array(df)) : undefined;
  const wD: Float64Array[] | undefined =
    dCur !== undefined ? dCur.map((df) => dirichletNovelty(df)) : undefined;

  const DMod: Float64Array[] = [];
  const DProc: Float64Array[] = [];
  for (let f = 0; f < Nf; f++) {
    if (dCur !== undefined) {
      DMod.push(colNormVec(dCur[f]));
    } else if (prob.D !== undefined) {
      DMod.push(colNormVec(toVec(prob.D[f])));
    } else {
      DMod.push(new Float64Array(Ns[f]).fill(1.0 / Ns[f]));
    }
    if (prob.D !== undefined) {
      DProc.push(colNormVec(toVec(prob.D[f])));
    } else {
      DProc.push(new Float64Array(Ns[f]).fill(1.0 / Ns[f]));
    }
  }

  // Policy priors (E vs Dirichlet e)
  const eCur: Float64Array | undefined = prob.e !== undefined ? toVec(prob.e) : undefined;
  const pEPol: Float64Array | undefined = eCur !== undefined ? new Float64Array(eCur) : undefined;
  let EPol: Float64Array;
  if (eCur !== undefined) {
    EPol = colNormVec(eCur);
  } else if (prob.E !== undefined) {
    EPol = colNormVec(toVec(prob.E));
  } else {
    EPol = new Float64Array(Np).fill(1.0 / Np);
  }
  const qE = spmLog(EPol);

  // Prior preferences (C vs Dirichlet c)
  const expandTimeMat = (raw: TensorInput, noG: number): Matrix => {
    const t = toTensor(raw);
    const out = matZeros(noG, T);
    if (t.shape.length === 1 || (t.shape.length === 2 && t.shape[1] === 1)) {
      for (let r = 0; r < noG; r++) {
        for (let c = 0; c < T; c++) out.data[r * T + c] = t.data[r];
      }
    } else {
      for (let r = 0; r < noG; r++) {
        for (let c = 0; c < T; c++) out.data[r * T + c] = t.data[r * t.shape[1] + c];
      }
    }
    return out;
  };

  let cCur: Matrix[] | undefined;
  let pCPref: Matrix[] | undefined;
  if (prob.c !== undefined) {
    cCur = [];
    pCPref = [];
    for (let g = 0; g < Ng; g++) {
      const m = expandTimeMat(prob.c[g], No[g]);
      cCur.push(m);
      pCPref.push({ rows: m.rows, cols: m.cols, data: new Float64Array(m.data) });
    }
  }

  const CMod: Matrix[] = [];
  for (let g = 0; g < Ng; g++) {
    let Cg: Matrix;
    if (cCur !== undefined) {
      const shifted: Tensor = {
        shape: [No[g], T],
        data: Float64Array.from(cCur[g].data, (v) => v + 1.0 / 32.0),
      };
      const psi = spmPsi(shifted);
      Cg = { rows: No[g], cols: T, data: psi.data };
    } else if (prob.C !== undefined) {
      Cg = expandTimeMat(prob.C[g], No[g]);
    } else {
      Cg = matZeros(No[g], T);
    }
    const sm = softmaxColsMatrix(Cg);
    const logSm = spmLog(sm.data);
    CMod.push({ rows: No[g], cols: T, data: logSm });
  }

  // Initialize state/policy/precision arrays
  const xBel: Tensor[] = [];
  const XBma: Matrix[] = [];
  const xn: Tensor[] = [];
  const vn: Tensor[] = [];
  for (let f = 0; f < Nf; f++) {
    const xb = tensorFull([Ns[f], S, Np], 1.0 / Ns[f]);
    for (let sIdx = 0; sIdx < Ns[f]; sIdx++) {
      for (let k = 0; k < Np; k++) {
        xb.data[(sIdx * S + 0) * Np + k] = DMod[f][sIdx];
      }
    }
    xBel.push(xb);
    const xm = matZeros(Ns[f], S);
    for (let sIdx = 0; sIdx < Ns[f]; sIdx++) xm.data[sIdx * S + 0] = DMod[f][sIdx];
    XBma.push(xm);
    xn.push(tensorFull([Ni, Ns[f], S, T, Np], 1.0 / Ns[f]));
    vn.push(tensorZeros([Ni, Ns[f], S, T, Np]));
  }

  const pActShape = [...Nu, Math.max(T - 1, 0)];
  let PAct = tensorZeros(pActShape);
  let uPol = matZeros(Np, T);
  if (Np === 1) uPol.data.fill(1.0);
  let un = matZeros(Np, T * Ni);
  let wPrec = new Float64Array(T);
  let wn = new Float64Array(T * Ni);
  let FRec = matZeros(Np, T);
  let GRec = matZeros(Np, T);
  let HRec = new Float64Array(T);
  let rt = new Float64Array(T);

  const sTrueData = parseInt2D(prob.s, Nf, T);
  const oTrueData = parseInt2D(prob.o, Ng, T);
  const uTrueData = parseInt2D(prob.u, Nf, Math.max(T - 1, 0));

  const OObs: Float64Array[][] = Array.from({ length: Ng }, (_, g) =>
    Array.from({ length: T }, () => new Float64Array(No[g])),
  );
  const OProbIn: Tensor[] | undefined = prob.O !== undefined ? prob.O.map((og) => toTensor(og)) : undefined;
  const LLik: Tensor[] = [];

  let plausible = Array.from({ length: Np }, (_, k) => k);
  const alpha = prob.alpha ?? 512.0;
  const beta = prob.beta ?? 1.0;
  const zeta = prob.zeta ?? 3.0;
  const eta = prob.eta ?? 1.0;
  const tau = prob.tau ?? 4.0;
  const chi = prob.chi ?? 1.0 / 64.0;
  const erp = prob.erp ?? 4.0;

  let qb = beta;
  wPrec[0] = 1.0 / qb;

  const totalNu = tensorSize(Nu);
  const stateStrides = new Int32Array(Nf);
  let strideAcc = 1;
  for (let f = Nf - 1; f >= 0; f--) {
    stateStrides[f] = strideAcc;
    strideAcc *= Ns[f];
  }
  const nJointStates = strideAcc;

  let TEff = T;
  for (let t = 0; t < T; t++) {
    if (!isHmm) {
      // Sample true hidden states if unset
      for (let f = 0; f < Nf; f++) {
        if (sTrueData[f * T + t] < 0) {
          let ps: Float64Array;
          if (t > 0) {
            const sPrev = sTrueData[f * T + (t - 1)];
            const uPrev = uTrueData[f * Math.max(T - 1, 0) + (t - 1)];
            const ns = Ns[f];
            const nu = Nu[f];
            ps = new Float64Array(ns);
            for (let sn = 0; sn < ns; sn++) {
              ps[sn] = BProc[f].data[(sn * ns + sPrev) * nu + uPrev];
            }
          } else {
            ps = DProc[f];
          }
          sTrueData[f * T + t] = sampleCategorical(ps, rng);
        }
      }

      // Sample true outcomes if unset
      let stateFlatIdx = 0;
      for (let f = 0; f < Nf; f++) stateFlatIdx += sTrueData[f * T + t] * stateStrides[f];
      for (let g = 0; g < Ng; g++) {
        if (oTrueData[g * T + t] < 0) {
          const po = new Float64Array(No[g]);
          for (let oIdx = 0; oIdx < No[g]; oIdx++) {
            po[oIdx] = AProc[g].data[oIdx * nJointStates + stateFlatIdx];
          }
          oTrueData[g * T + t] = sampleCategorical(po, rng);
        }
      }
    }

    // Build outcome likelihood vectors OObs[g][t]
    for (let g = 0; g < Ng; g++) {
      if (isHmm && OProbIn !== undefined) {
        const og = OProbIn[g];
        const vec = new Float64Array(No[g]);
        for (let r = 0; r < No[g]; r++) vec[r] = og.data[r * og.shape[1] + t];
        OObs[g][t] = vec;
      } else {
        const vec = new Float64Array(No[g]);
        vec[oTrueData[g * T + t]] = 1.0;
        OObs[g][t] = vec;
      }
    }

    // Joint state likelihood across modalities
    const LT = tensorFull(Ns, 1.0);
    for (let g = 0; g < Ng; g++) {
      const dotG = tensorDot(AMod[g], OObs[g][t]);
      for (let i = 0; i < LT.data.length; i++) LT.data[i] *= dotG.data[i];
    }
    LLik.push(LT);

    // Variational updates (in HMM mode only run at final step t == TEff - 1)
    if (!isHmm || t === TEff - 1) {
      if (!movingU && t > 0) {
        const logPrev = plausible.map((k) => Math.log(uPol.data[k * T + (t - 1)]));
        let maxLog = -Infinity;
        for (const lv of logPrev) if (lv > maxLog) maxLog = lv;
        plausible = plausible.filter((_, idx) => logPrev[idx] - maxLog > -zeta);
      }

      const tStart = nowSeconds();

      // ERP smoothing across axis 0 (Ns[f]) for every (j, k)
      for (let f = 0; f < Nf; f++) {
        const ns = Ns[f];
        const xb = xBel[f];
        const col = new Float64Array(ns);
        for (let j = 0; j < S; j++) {
          for (let k = 0; k < Np; k++) {
            for (let sIdx = 0; sIdx < ns; sIdx++) {
              col[sIdx] = Math.log(xb.data[(sIdx * S + j) * Np + k] + 1e-16) / erp;
            }
            const sm = spmSoftmaxVec(col);
            for (let sIdx = 0; sIdx < ns; sIdx++) {
              xb.data[(sIdx * S + j) * Np + k] = sm[sIdx];
            }
          }
        }
      }

      const RHorizon = movingU ? t + 1 : S;
      const FCur = new Float64Array(Np);
      let GPrev = new Float64Array(Np);

      const getXSlice = (f: number, j: number, k: number): Float64Array => {
        const ns = Ns[f];
        const out = new Float64Array(ns);
        const xb = xBel[f];
        for (let sIdx = 0; sIdx < ns; sIdx++) out[sIdx] = xb.data[(sIdx * S + j) * Np + k];
        return out;
      };
      const setXSlice = (f: number, j: number, k: number, vec: Float64Array): void => {
        const ns = Ns[f];
        const xb = xBel[f];
        for (let sIdx = 0; sIdx < ns; sIdx++) xb.data[(sIdx * S + j) * Np + k] = vec[sIdx];
      };
      const matBActionVec = (Btensor: Tensor, ns: number, nu: number, act: number, vec: Float64Array): Float64Array => {
        const out = new Float64Array(ns);
        for (let r = 0; r < ns; r++) {
          let sum = 0;
          const rBase = r * ns;
          for (let c = 0; c < ns; c++) {
            sum += Btensor.data[(rBase + c) * nu + act] * vec[c];
          }
          out[r] = sum;
        }
        return out;
      };

      const expNeg8 = Math.exp(-8.0);
      for (const k of plausible) {
        let dF = 1.0;
        for (let it = 0; it < Ni; it++) {
          FCur[k] = 0.0;
          for (let j = 0; j < S; j++) {
            const xqJ: Float64Array[] | null =
              j <= t ? Array.from({ length: Nf }, (_, ff) => getXSlice(ff, j, k)) : null;
            for (let f = 0; f < Nf; f++) {
              const ns = Ns[f];
              let sx = getXSlice(f, j, k);
              let qL: Float64Array = new Float64Array(ns);
              const vGrad = new Float64Array(ns);

              if (dF > expNeg8 || it + 1 > 4) {
                if (j <= t && xqJ !== null) {
                  qL = spmLog(tensorDot(LLik[j], xqJ, f).data);
                }
                const qx = spmLog(sx);

                // Forward message
                let px: Float64Array;
                if (j === 0) {
                  px = spmLog(DMod[f]);
                } else {
                  const actPrev = VArr[((j - 1) * Np + k) * Nf + f];
                  px = spmLog(matBActionVec(sB[f], ns, Nu[f], actPrev, getXSlice(f, j - 1, k)));
                }
                for (let sIdx = 0; sIdx < ns; sIdx++) {
                  vGrad[sIdx] += px[sIdx] + qL[sIdx] - qx[sIdx];
                }

                // Backward message
                if (j < RHorizon - 1) {
                  const actCurr = VArr[(j * Np + k) * Nf + f];
                  const pxB = spmLog(matBActionVec(rB[f], ns, Nu[f], actCurr, getXSlice(f, j + 1, k)));
                  for (let sIdx = 0; sIdx < ns; sIdx++) {
                    vGrad[sIdx] += pxB[sIdx] + qL[sIdx] - qx[sIdx];
                  }
                }

                // Negative variational free energy contribution
                if (j === 0 || j === S - 1) {
                  for (let sIdx = 0; sIdx < ns; sIdx++) FCur[k] += sx[sIdx] * (0.5 * vGrad[sIdx]);
                } else {
                  const likWeight = (Nf - 1) / Nf;
                  for (let sIdx = 0; sIdx < ns; sIdx++) {
                    FCur[k] += sx[sIdx] * (0.5 * vGrad[sIdx] - likWeight * qL[sIdx]);
                  }
                }

                let meanV = 0;
                for (let sIdx = 0; sIdx < ns; sIdx++) meanV += vGrad[sIdx];
                meanV /= ns;
                const arg = new Float64Array(ns);
                for (let sIdx = 0; sIdx < ns; sIdx++) {
                  vGrad[sIdx] -= meanV;
                  arg[sIdx] = qx[sIdx] + vGrad[sIdx] / tau;
                }
                sx = spmSoftmaxVec(arg);
              } else {
                FCur[k] = GPrev[k];
              }

              setXSlice(f, j, k, sx);
              if (xqJ !== null) xqJ[f] = sx;
              // Record xn[f][it, :, j, t, k] and vn[f][it, :, j, t, k]
              const xnf = xn[f].data;
              const vnf = vn[f].data;
              for (let sIdx = 0; sIdx < ns; sIdx++) {
                const idx5 = ((((it * ns + sIdx) * S + j) * T + t) * Np) + k;
                xnf[idx5] = sx[sIdx];
                vnf[idx5] = vGrad[sIdx];
              }
            }
          }
          if (it > 0) dF = FCur[k] - GPrev[k];
          GPrev = new Float64Array(FCur);
        }
      }

      // Expected free energy Q_efe[k] for each plausible policy
      const QEfe = new Float64Array(Np);
      let qu: Float64Array = new Float64Array(plausible.length).fill(1.0);
      let pu: Float64Array = new Float64Array(plausible.length).fill(1.0);

      if (Np > 1) {
        for (const k of plausible) {
          if (wD !== undefined) {
            for (let f = 0; f < Nf; f++) {
              QEfe[k] -= vecDot(wD[f], getXSlice(f, 0, k));
            }
          }
          for (let j = t; j < S; j++) {
            const xqJK = Array.from({ length: Nf }, (_, ff) => getXSlice(ff, j, k));
            QEfe[k] += expectedInfoGain(AMod, xqJK);
            for (let g = 0; g < Ng; g++) {
              const qo = tensorDot(AMod[g], xqJK).data;
              for (let oIdx = 0; oIdx < No[g]; oIdx++) {
                QEfe[k] += qo[oIdx] * CMod[g].data[oIdx * T + j];
              }
              if (wA !== undefined) {
                QEfe[k] -= tensorDot(wA[g], [qo, ...xqJK]).data[0];
              }
            }
          }
        }

        if (t > 0) wPrec[t] = wPrec[t - 1];
        const qEPlaus = Float64Array.from(plausible, (k) => qE[k]);
        const QEfePlaus = Float64Array.from(plausible, (k) => QEfe[k]);
        const FPlaus = Float64Array.from(plausible, (k) => FCur[k]);

        for (let it = 0; it < Ni; it++) {
          const argQu = new Float64Array(plausible.length);
          const argPu = new Float64Array(plausible.length);
          for (let idx = 0; idx < plausible.length; idx++) {
            const priorTerm = qEPlaus[idx] + wPrec[t] * QEfePlaus[idx];
            argPu[idx] = priorTerm;
            argQu[idx] = priorTerm + FPlaus[idx];
          }
          qu = spmSoftmaxVec(argQu);
          pu = spmSoftmaxVec(argPu);

          if (gammaFixed) {
            wPrec[t] = 1.0 / beta;
          } else {
            let eg = 0;
            for (let idx = 0; idx < plausible.length; idx++) {
              eg += (qu[idx] - pu[idx]) * QEfePlaus[idx];
            }
            const dFdg = qb - beta + eg;
            qb = qb - 0.5 * dFdg;
            wPrec[t] = 1.0 / qb;
          }

          const nIdx = t * Ni + it;
          wn[nIdx] = wPrec[t];
          for (let idx = 0; idx < plausible.length; idx++) {
            const k = plausible[idx];
            un.data[k * (T * Ni) + nIdx] = qu[idx];
            uPol.data[k * T + t] = qu[idx];
          }
        }
      }

      // Bayesian model average of hidden states over policies
      for (let f = 0; f < Nf; f++) {
        const ns = Ns[f];
        const xb = xBel[f];
        const xm = XBma[f];
        for (let sIdx = 0; sIdx < ns; sIdx++) {
          for (let j = 0; j < S; j++) {
            let acc = 0;
            for (let k = 0; k < Np; k++) {
              acc += xb.data[(sIdx * S + j) * Np + k] * uPol.data[k * T + t];
            }
            xm.data[sIdx * S + j] = acc;
          }
        }
      }

      rt[t] = nowSeconds() - tStart;
      for (let k = 0; k < Np; k++) {
        FRec.data[k * T + t] = FCur[k];
        GRec.data[k * T + t] = QEfe[k];
      }

      // H_rec[t] = qu @ F_cur[plausible] - qu @ (spm_log(qu) - spm_log(pu))
      const logQu = spmLog(qu);
      const logPu = spmLog(pu);
      let hVal = 0;
      for (let idx = 0; idx < plausible.length; idx++) {
        hVal += qu[idx] * (FCur[plausible[idx]] - (logQu[idx] - logPu[idx]));
      }
      HRec[t] = hVal;

      // Hierarchical early stopping
      if (prob.factor !== undefined) {
        let ent = 0;
        for (const f of prob.factor) {
          const ns = Ns[f];
          const col0 = new Float64Array(ns);
          for (let sIdx = 0; sIdx < ns; sIdx++) col0[sIdx] = XBma[f].data[sIdx * S + 0];
          ent += vecDot(col0, spmLog(col0));
        }
        if (ent > -chi) TEff = t + 1;
      }

      // Action selection
      if (t < TEff - 1) {
        // Accumulate marginal action probabilities in C-order tensor of shape Nu, then ravel F-order
        const PuC = new Float64Array(totalNu);
        const nuStridesC = new Int32Array(Nf);
        let stC = 1;
        for (let f = Nf - 1; f >= 0; f--) {
          nuStridesC[f] = stC;
          stC *= Nu[f];
        }
        for (let k = 0; k < Np; k++) {
          let cIdx = 0;
          for (let f = 0; f < Nf; f++) cIdx += VArr[(t * Np + k) * Nf + f] * nuStridesC[f];
          PuC[cIdx] += uPol.data[k * T + t];
        }

        // Convert PuC to F-order flat vector (matching Pu.ravel(order="F"))
        const PuF = new Float64Array(totalNu);
        for (let fIdx = 0; fIdx < totalNu; fIdx++) {
          let rem = fIdx;
          let cIdx = 0;
          for (let f = 0; f < Nf; f++) {
            const coord = rem % Nu[f];
            rem = Math.floor(rem / Nu[f]);
            cIdx += coord * nuStridesC[f];
          }
          PuF[fIdx] = PuC[cIdx];
        }

        const logPuF = new Float64Array(totalNu);
        for (let i = 0; i < totalNu; i++) logPuF[i] = alpha * Math.log(PuF[i]);
        const PuSoftF = spmSoftmaxVec(logPuF);

        // Store into PAct[..., t] (C-order: shape [...Nu, T - 1])
        const tCols = Math.max(T - 1, 0);
        for (let fIdx = 0; fIdx < totalNu; fIdx++) {
          let rem = fIdx;
          let cIdx = 0;
          for (let f = 0; f < Nf; f++) {
            const coord = rem % Nu[f];
            rem = Math.floor(rem / Nu[f]);
            cIdx += coord * nuStridesC[f];
          }
          PAct.data[cIdx * tCols + t] = PuSoftF[fIdx];
        }

        let anyUnset = false;
        for (let f = 0; f < Nf; f++) {
          if (uTrueData[f * tCols + t] < 0) anyUnset = true;
        }
        if (anyUnset) {
          const flatIdx = sampleCategorical(PuSoftF, rng);
          let rem = flatIdx;
          for (let f = 0; f < Nf; f++) {
            uTrueData[f * tCols + t] = rem % Nu[f];
            rem = Math.floor(rem / Nu[f]);
          }
        }

        if (movingU && UBase !== null) {
          for (let f = 0; f < Nf; f++) {
            const act = uTrueData[f * tCols + t];
            for (let k = 0; k < Np; k++) VArr[(t * Np + k) * Nf + f] = act;
          }
          if (t + 1 < TEff - 1) {
            VArr.set(UBase, (t + 1) * Np * Nf);
          }
          for (let f = 0; f < Nf; f++) xBel[f].data.fill(1.0 / Ns[f]);
        }
      }
    }

    if (t === TEff - 1) break;
  }

  // Slice helper if early-stopped
  const sliceIntMat = (data: Int32Array, rows: number, oldCols: number, newCols: number) => {
    const out = new Int32Array(rows * newCols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < newCols; c++) out[r * newCols + c] = data[r * oldCols + c];
    }
    return out;
  };
  const sliceMatCols = (M: Matrix, newCols: number): Matrix => {
    const out = matZeros(M.rows, newCols);
    for (let r = 0; r < M.rows; r++) {
      for (let c = 0; c < newCols; c++) out.data[r * newCols + c] = M.data[r * M.cols + c];
    }
    return out;
  };

  let sOutData = sTrueData;
  let oOutData = oTrueData;
  let uOutData = uTrueData;
  let OOut = OObs;
  if (TEff < T) {
    sOutData = sliceIntMat(sTrueData, Nf, T, TEff);
    oOutData = sliceIntMat(oTrueData, Ng, T, TEff);
    uOutData = sliceIntMat(uTrueData, Nf, Math.max(T - 1, 0), Math.max(TEff - 1, 0));
    OOut = OObs.map((row) => row.slice(0, TEff));
    const newPCols = Math.max(TEff - 1, 0);
    const oldPCols = Math.max(T - 1, 0);
    const newP = tensorZeros([...Nu, newPCols]);
    for (let i = 0; i < totalNu; i++) {
      for (let c = 0; c < newPCols; c++) newP.data[i * newPCols + c] = PAct.data[i * oldPCols + c];
    }
    PAct = newP;
    uPol = sliceMatCols(uPol, TEff);
    FRec = sliceMatCols(FRec, TEff);
    GRec = sliceMatCols(GRec, TEff);
    HRec = HRec.slice(0, TEff);
    wPrec = wPrec.slice(0, TEff);
    wn = wn.slice(0, TEff * Ni);
    un = sliceMatCols(un, TEff * Ni);
    rt = rt.slice(0, TEff);
  }

  // Dirichlet parameter learning
  for (let t = 0; t < TEff; t++) {
    if (aCur !== undefined) {
      const bmaCols = Array.from({ length: Nf }, (_, f) => {
        const col = new Float64Array(Ns[f]);
        for (let sIdx = 0; sIdx < Ns[f]; sIdx++) col[sIdx] = XBma[f].data[sIdx * S + t];
        return col;
      });
      for (let g = 0; g < Ng; g++) {
        const da = tensorCross(OOut[g][t], ...bmaCols);
        const ag = aCur[g];
        for (let i = 0; i < ag.data.length; i++) {
          if (ag.data[i] > 0) ag.data[i] += da.data[i] * eta;
        }
      }
    }

    if (bCur !== undefined && t > 0) {
      for (let f = 0; f < Nf; f++) {
        const ns = Ns[f];
        const nu = Nu[f];
        const bf = bCur[f];
        const xb = xBel[f];
        for (let k = 0; k < Np; k++) {
          const actK = VArr[((t - 1) * Np + k) * Nf + f];
          const pk = uPol.data[k * TEff + t];
          for (let sNext = 0; sNext < ns; sNext++) {
            const xCurr = xb.data[(sNext * S + t) * Np + k];
            for (let sPrev = 0; sPrev < ns; sPrev++) {
              const xPrev = xb.data[(sPrev * S + (t - 1)) * Np + k];
              const idx = (sNext * ns + sPrev) * nu + actK;
              if (bf.data[idx] > 0) {
                bf.data[idx] += pk * xCurr * xPrev * eta;
              }
            }
          }
        }
      }
    }

    if (cCur !== undefined) {
      for (let g = 0; g < Ng; g++) {
        const cg = cCur[g];
        for (let r = 0; r < No[g]; r++) {
          const idx = r * cg.cols + t;
          if (cg.data[idx] > 0) cg.data[idx] += OOut[g][t][r] * eta;
        }
      }
    }
  }

  if (dCur !== undefined) {
    for (let f = 0; f < Nf; f++) {
      const df = dCur[f];
      for (let sIdx = 0; sIdx < Ns[f]; sIdx++) {
        if (df[sIdx] > 0) df[sIdx] += XBma[f].data[sIdx * S + 0];
      }
    }
  }

  if (eCur !== undefined) {
    for (let k = 0; k < Np; k++) {
      eCur[k] += eta * uPol.data[k * TEff + (TEff - 1)];
    }
  }

  // Parameter complexity free energies
  const Fa =
    aCur !== undefined && pA !== undefined
      ? Float64Array.from(aCur, (ag, g) => -klDirichlet(ag, pA[g]))
      : undefined;
  const Fb =
    bCur !== undefined && pB !== undefined
      ? Float64Array.from(bCur, (bf, f) => -klDirichlet(bf, pB[f]))
      : undefined;
  const Fc =
    cCur !== undefined && pCPref !== undefined
      ? Float64Array.from(cCur, (cg, g) =>
          -klDirichlet(
            { shape: [cg.rows, cg.cols], data: cg.data },
            { shape: [pCPref[g].rows, pCPref[g].cols], data: pCPref[g].data },
          ),
        )
      : undefined;
  const Fd =
    dCur !== undefined && pD !== undefined
      ? Float64Array.from(dCur, (df, f) => -klDirichlet(df, pD[f]))
      : undefined;
  const Fe = eCur !== undefined && pEPol !== undefined ? -klDirichlet(eCur, pEPol) : undefined;

  // Simulated phasic dopamine response
  let dn: Float64Array;
  if (Np > 1 && wn.length > 1) {
    const gradWn = gradient1D(wn);
    dn = new Float64Array(wn.length);
    for (let i = 0; i < wn.length; i++) dn[i] = 8.0 * gradWn[i] + wn[i] / 8.0;
  } else {
    dn = new Float64Array(0);
    wn = new Float64Array(0);
  }

  // BMA neuronal trajectories over policies: shape (Ni, Ns[f], S_out, TEff)
  const SOut = TEff < T ? TEff : S;
  const XnBma: Tensor[] = [];
  const VnBma: Tensor[] = [];
  for (let f = 0; f < Nf; f++) {
    const ns = Ns[f];
    const xOut = tensorZeros([Ni, ns, SOut, TEff]);
    const vOut = tensorZeros([Ni, ns, SOut, TEff]);
    const xSrc = xn[f].data;
    const vSrc = vn[f].data;
    for (let it = 0; it < Ni; it++) {
      for (let sIdx = 0; sIdx < ns; sIdx++) {
        for (let j = 0; j < SOut; j++) {
          for (let ti = 0; ti < TEff; ti++) {
            let xAcc = 0;
            let vAcc = 0;
            for (let k = 0; k < Np; k++) {
              const pk = uPol.data[k * TEff + ti];
              const idx5 = ((((it * ns + sIdx) * S + j) * T + ti) * Np) + k;
              xAcc += xSrc[idx5] * pk;
              vAcc += vSrc[idx5] * pk;
            }
            const dstIdx = (((it * ns + sIdx) * SOut + j) * TEff) + ti;
            xOut.data[dstIdx] = xAcc;
            vOut.data[dstIdx] = vAcc;
          }
        }
      }
    }
    XnBma.push(xOut);
    VnBma.push(vOut);
  }

  if (movingU) {
    uPol = sliceMatCols(uPol, Math.max(TEff - 1, 0));
    if (un.cols >= Ni) un = sliceMatCols(un, un.cols - Ni);
  }

  const sOut = isHmm
    ? { rows: Nf, cols: 0, data: new Int32Array(0) }
    : { rows: Nf, cols: TEff, data: sOutData };
  const oOut = isHmm
    ? { rows: Ng, cols: 0, data: new Int32Array(0) }
    : { rows: Ng, cols: TEff, data: oOutData };
  const uOut = isHmm
    ? { rows: Nf, cols: 0, data: new Int32Array(0) }
    : { rows: Nf, cols: Math.max(TEff - 1, 0), data: uOutData };

  // Silence unused helper
  void matFrom2D;

  return {
    T: TEff,
    s: sOut,
    o: oOut,
    u: uOut,
    O: OOut,
    P: PAct,
    R: uPol,
    Q: xBel,
    X: XBma,
    C: CMod,
    F: FRec,
    G: GRec,
    H: HRec,
    w: wPrec,
    wn,
    dn,
    un,
    xn: XnBma,
    vn: VnBma,
    rt,
    a: aCur,
    b: bCur,
    c: cCur,
    d: dCur,
    e: eCur,
    Fa,
    Fb,
    Fc,
    Fd,
    Fe,
  };
}

/**
 * Solve a single-trial or multi-trial discrete POMDP (port of `spm_MDP_VB_X`).
 */
export function solveMdpVbX(problem: MDPProblem, options?: SolveMdpOptions): MDPResult;
export function solveMdpVbX(problem: readonly MDPProblem[], options?: SolveMdpOptions): MDPResult[];
export function solveMdpVbX(
  problem: MDPProblem | readonly MDPProblem[],
  solveOpts: SolveMdpOptions = {},
): MDPResult | MDPResult[] {
  const opts = solveOpts.options ?? {};
  const rng = solveOpts.rng ?? createRng(solveOpts.seed ?? 0);

  if (!Array.isArray(problem)) {
    return solveSingleTrial(problem as MDPProblem, opts, rng);
  }

  const trials = problem as readonly MDPProblem[];
  const results: MDPResult[] = [];
  for (let idx = 0; idx < trials.length; idx++) {
    let cur: MDPProblem = trials[idx];
    if (idx > 0) {
      const prev = results[idx - 1];
      const patch: Partial<MDPProblem> = {};
      if (prev.a !== undefined) (patch as { a?: Tensor[] }).a = prev.a.map((arr) => tensorClone(arr));
      if (prev.b !== undefined) (patch as { b?: Tensor[] }).b = prev.b.map((arr) => tensorClone(arr));
      if (prev.c !== undefined) {
        (patch as { c?: Matrix[] }).c = prev.c.map((m) => ({
          rows: m.rows,
          cols: m.cols,
          data: new Float64Array(m.data),
        }));
      }
      if (prev.d !== undefined) {
        (patch as { d?: Float64Array[] }).d = prev.d.map((arr) => new Float64Array(arr));
      }
      if (prev.e !== undefined) (patch as { e?: Float64Array }).e = new Float64Array(prev.e);

      if (opts.updateD) {
        const Nf = cur.B.length;
        const flags =
          typeof opts.updateD === "boolean" ? new Array<boolean>(Nf).fill(opts.updateD) : [...opts.updateD];
        const baseD =
          cur.D !== undefined
            ? cur.D.map((df) => toVec(df))
            : cur.B.map((bf) => new Float64Array(toTensor(bf).shape[0]).fill(1.0));
        for (let f = 0; f < Nf; f++) {
          if (flags[f]) {
            const ns = prev.X[f].rows;
            const col0 = new Float64Array(ns);
            for (let sIdx = 0; sIdx < ns; sIdx++) col0[sIdx] = prev.X[f].data[sIdx * prev.X[f].cols + 0];
            baseD[f] = col0;
          }
        }
        (patch as { D?: Float64Array[] }).D = baseD;
      }

      cur = { ...cur, ...patch };
    }
    results.push(solveSingleTrial(cur, opts, rng));
  }
  return results;
}
