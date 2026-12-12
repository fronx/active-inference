/**
 * Differentiation backends and exact reverse-mode automatic differentiation (`Tape` / `Var`).
 *
 * Zero runtime dependencies; Float64 precision.
 * Supports:
 * - `FiniteDiffBackend`: forward FD (`dx = exp(-8)` matching `spm_diff`) or central FD
 * - `AnalyticalBackend`: exact user-supplied Jacobians with finite-difference fallback
 * - `Tape` / `Var` / `AutodiffBackend`: exact reverse-mode AD (< 1e-12 vs analytical, < 1e-8 vs central FD)
 */

import { type Matrix, matMul, matZeros } from "./linalg.js";

export type VectorFn = (x: Float64Array) => Float64Array;
export type BiVectorFn = (x: Float64Array, y: Float64Array) => Float64Array;
export type AdScalarFn = (x: readonly Var[], tape: Tape) => Var;
export type AdVectorFn = (x: readonly Var[], tape: Tape) => readonly Var[];

// ---------------------------------------------------------------------------
// Reverse-mode automatic differentiation engine (Tape + Var)
// ---------------------------------------------------------------------------

const enum Op {
  Input = 0,
  Const = 1,
  Add = 2,
  Sub = 3,
  Mul = 4,
  Div = 5,
  Neg = 6,
  PowConst = 7,
  PowVar = 8,
  Sq = 9,
  Sqrt = 10,
  Exp = 11,
  Log = 12,
  Sin = 13,
  Cos = 14,
  Tanh = 15,
  Sigmoid = 16,
  Softplus = 17,
  LogCosh = 18,
  Abs = 19,
  Clamp = 20,
  Max = 21,
  Min = 22,
  Hypot = 23,
  Welsch = 24,
  BernoulliKL = 25,
}

interface TapeNode {
  readonly op: Op;
  readonly val: number;
  readonly a: number;
  readonly b: number;
  readonly aux0: number;
  readonly aux1: number;
}

/**
 * Differentiable scalar variable tracked on a `Tape`.
 * Supports fluent operator methods (`add`, `sub`, `mul`, `div`, `sq`, `exp`, `log`, `tanh`, etc.).
 */
export class Var {
  public readonly tape: Tape;
  public readonly id: number;
  public readonly value: number;

  constructor(tape: Tape, id: number, value: number) {
    this.tape = tape;
    this.id = id;
    this.value = value;
  }

  public add(other: Var | number): Var {
    return this.tape.add(this, other);
  }
  public sub(other: Var | number): Var {
    return this.tape.sub(this, other);
  }
  public mul(other: Var | number): Var {
    return this.tape.mul(this, other);
  }
  public div(other: Var | number): Var {
    return this.tape.div(this, other);
  }
  public neg(): Var {
    return this.tape.neg(this);
  }
  public pow(exponent: Var | number): Var {
    return this.tape.pow(this, exponent);
  }
  public sq(): Var {
    return this.tape.sq(this);
  }
  public sqrt(): Var {
    return this.tape.sqrt(this);
  }
  public exp(): Var {
    return this.tape.exp(this);
  }
  public log(): Var {
    return this.tape.log(this);
  }
  public sin(): Var {
    return this.tape.sin(this);
  }
  public cos(): Var {
    return this.tape.cos(this);
  }
  public tanh(): Var {
    return this.tape.tanh(this);
  }
  public sigmoid(): Var {
    return this.tape.sigmoid(this);
  }
  public softplus(): Var {
    return this.tape.softplus(this);
  }
  public logCosh(): Var {
    return this.tape.logCosh(this);
  }
  public abs(): Var {
    return this.tape.abs(this);
  }
  public clamp(lo: number, hi: number): Var {
    return this.tape.clamp(this, lo, hi);
  }
  public welsch(): Var {
    return this.tape.welsch(this);
  }
}

/**
 * Wengert computation tape for exact reverse-mode automatic differentiation.
 */
export class Tape {
  private nodes: TapeNode[] = [];
  private adjoints: Float64Array = new Float64Array(0);

  public get size(): number {
    return this.nodes.length;
  }

  public reset(): void {
    this.nodes.length = 0;
    this.adjoints = new Float64Array(0);
  }

  private push(op: Op, val: number, a = -1, b = -1, aux0 = 0, aux1 = 0): Var {
    const id = this.nodes.length;
    this.nodes.push({ op, val, a, b, aux0, aux1 });
    return new Var(this, id, val);
  }

  private asVar(x: Var | number): Var {
    if (typeof x === "number") return this.constant(x);
    if (x.tape !== this) {
      throw new Error("Cannot combine Var instances from different Tape instances.");
    }
    return x;
  }

  public variable(value: number): Var {
    return this.push(Op.Input, value);
  }

  public variables(values: ArrayLike<number>): Var[] {
    const out = new Array<Var>(values.length);
    for (let i = 0; i < values.length; i++) {
      out[i] = this.variable(values[i]);
    }
    return out;
  }

  public constant(value: number): Var {
    return this.push(Op.Const, value);
  }

  public add(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Add, vx.value + vy.value, vx.id, vy.id);
  }

  public sub(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Sub, vx.value - vy.value, vx.id, vy.id);
  }

  public mul(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Mul, vx.value * vy.value, vx.id, vy.id);
  }

  public div(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Div, vx.value / vy.value, vx.id, vy.id);
  }

  public neg(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Neg, -vx.value, vx.id);
  }

  public pow(x: Var | number, exponent: Var | number): Var {
    const vx = this.asVar(x);
    if (typeof exponent === "number") {
      return this.push(Op.PowConst, Math.pow(vx.value, exponent), vx.id, -1, exponent);
    }
    const vy = this.asVar(exponent);
    return this.push(Op.PowVar, Math.pow(vx.value, vy.value), vx.id, vy.id);
  }

  public sq(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Sq, vx.value * vx.value, vx.id);
  }

  public sqrt(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Sqrt, Math.sqrt(vx.value), vx.id);
  }

  public exp(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Exp, Math.exp(vx.value), vx.id);
  }

  public log(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Log, Math.log(vx.value), vx.id);
  }

  public sin(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Sin, Math.sin(vx.value), vx.id);
  }

  public cos(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Cos, Math.cos(vx.value), vx.id);
  }

  public tanh(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Tanh, Math.tanh(vx.value), vx.id);
  }

  public sigmoid(x: Var | number): Var {
    const vx = this.asVar(x);
    const v = vx.value >= 0 ? 1 / (1 + Math.exp(-vx.value)) : Math.exp(vx.value) / (1 + Math.exp(vx.value));
    return this.push(Op.Sigmoid, v, vx.id);
  }

  public softplus(x: Var | number): Var {
    const vx = this.asVar(x);
    const v = vx.value > 0 ? vx.value + Math.log1p(Math.exp(-vx.value)) : Math.log1p(Math.exp(vx.value));
    return this.push(Op.Softplus, v, vx.id);
  }

  /** Overflow-safe `log(cosh(x))`, whose derivative is `tanh(x)`. */
  public logCosh(x: Var | number): Var {
    const vx = this.asVar(x);
    const ax = Math.abs(vx.value);
    const v = ax + Math.log1p(Math.exp(-2 * ax)) - Math.LN2;
    return this.push(Op.LogCosh, v, vx.id);
  }

  public abs(x: Var | number): Var {
    const vx = this.asVar(x);
    return this.push(Op.Abs, Math.abs(vx.value), vx.id);
  }

  public clamp(x: Var | number, lo: number, hi: number): Var {
    const vx = this.asVar(x);
    const v = vx.value < lo ? lo : vx.value > hi ? hi : vx.value;
    return this.push(Op.Clamp, v, vx.id, -1, lo, hi);
  }

  public max(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Max, vx.value >= vy.value ? vx.value : vy.value, vx.id, vy.id);
  }

  public min(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Min, vx.value <= vy.value ? vx.value : vy.value, vx.id, vy.id);
  }

  public hypot(x: Var | number, y: Var | number): Var {
    const vx = this.asVar(x);
    const vy = this.asVar(y);
    return this.push(Op.Hypot, Math.hypot(vx.value, vy.value), vx.id, vy.id);
  }

  /** Bounded Welsch potential `1 - exp(-err)` with derivative `exp(-err)`. */
  public welsch(err: Var | number): Var {
    const vx = this.asVar(err);
    const eNeg = Math.exp(-vx.value);
    return this.push(Op.Welsch, 1 - eNeg, vx.id, -1, eNeg);
  }

  /**
   * Exact Bernoulli KL divergence `KL(Bern(w) || Bern(sigmoid(ellPrior)))`.
   * Differentiable with respect to both `w` and `ellPrior`.
   */
  public bernoulliKL(w: Var | number, ellPrior: Var | number): Var {
    const vw = this.asVar(w);
    const ve = this.asVar(ellPrior);
    const wc = vw.value < 1e-12 ? 1e-12 : vw.value > 1 - 1e-12 ? 1 - 1e-12 : vw.value;
    const p = 1 / (1 + Math.exp(-ve.value));
    const pc = p < 1e-12 ? 1e-12 : p > 1 - 1e-12 ? 1 - 1e-12 : p;
    const val = wc * Math.log(wc / pc) + (1 - wc) * Math.log((1 - wc) / (1 - pc));
    return this.push(Op.BernoulliKL, val, vw.id, ve.id, wc, pc);
  }

  // Compound vector helpers
  public sum(vars: readonly (Var | number)[]): Var {
    if (vars.length === 0) return this.constant(0);
    let acc = this.asVar(vars[0]);
    for (let i = 1; i < vars.length; i++) {
      acc = this.add(acc, vars[i]);
    }
    return acc;
  }

  public dot(a: readonly (Var | number)[], b: readonly (Var | number)[]): Var {
    if (a.length !== b.length) {
      throw new Error(`Tape.dot length mismatch: ${a.length} vs ${b.length}.`);
    }
    if (a.length === 0) return this.constant(0);
    let acc = this.mul(a[0], b[0]);
    for (let i = 1; i < a.length; i++) {
      acc = this.add(acc, this.mul(a[i], b[i]));
    }
    return acc;
  }

  public squaredNorm(a: readonly (Var | number)[]): Var {
    if (a.length === 0) return this.constant(0);
    let acc = this.sq(a[0]);
    for (let i = 1; i < a.length; i++) {
      acc = this.add(acc, this.sq(a[i]));
    }
    return acc;
  }

  public squaredDist(a: readonly (Var | number)[], b: readonly (Var | number)[]): Var {
    if (a.length !== b.length) {
      throw new Error(`Tape.squaredDist length mismatch: ${a.length} vs ${b.length}.`);
    }
    if (a.length === 0) return this.constant(0);
    let acc = this.sq(this.sub(a[0], b[0]));
    for (let i = 1; i < a.length; i++) {
      acc = this.add(acc, this.sq(this.sub(a[i], b[i])));
    }
    return acc;
  }

  public softmax(xs: readonly (Var | number)[], k = 1.0): Var[] {
    if (xs.length === 0) return [];
    const vs = xs.map((x) => (k !== 1.0 ? this.mul(x, k) : this.asVar(x)));
    let maxVal = -Infinity;
    for (const v of vs) if (v.value > maxVal) maxVal = v.value;
    const exps = vs.map((v) => this.exp(this.sub(v, maxVal)));
    const denom = this.sum(exps);
    return exps.map((e) => this.div(e, denom));
  }

  /**
   * Run reverse-mode backpropagation from scalar `root` and return the Float64Array of adjoints.
   */
  public backward(root: Var): Float64Array {
    if (root.tape !== this) {
      throw new Error("Root Var does not belong to this Tape.");
    }
    const n = this.nodes.length;
    const adj = new Float64Array(n);
    adj[root.id] = 1.0;

    for (let i = root.id; i >= 0; i--) {
      const g = adj[i];
      if (g === 0) continue;
      const node = this.nodes[i];
      switch (node.op) {
        case Op.Input:
        case Op.Const:
          break;
        case Op.Add:
          adj[node.a] += g;
          adj[node.b] += g;
          break;
        case Op.Sub:
          adj[node.a] += g;
          adj[node.b] -= g;
          break;
        case Op.Mul:
          adj[node.a] += g * this.nodes[node.b].val;
          adj[node.b] += g * this.nodes[node.a].val;
          break;
        case Op.Div: {
          const av = this.nodes[node.a].val;
          const bv = this.nodes[node.b].val;
          adj[node.a] += g / bv;
          adj[node.b] -= (g * av) / (bv * bv);
          break;
        }
        case Op.Neg:
          adj[node.a] -= g;
          break;
        case Op.PowConst: {
          const av = this.nodes[node.a].val;
          const p = node.aux0;
          adj[node.a] += g * p * Math.pow(av, p - 1);
          break;
        }
        case Op.PowVar: {
          const av = this.nodes[node.a].val;
          const bv = this.nodes[node.b].val;
          adj[node.a] += g * bv * Math.pow(av, bv - 1);
          if (av > 0) {
            adj[node.b] += g * node.val * Math.log(av);
          }
          break;
        }
        case Op.Sq:
          adj[node.a] += g * 2 * this.nodes[node.a].val;
          break;
        case Op.Sqrt:
          if (node.val > 0) adj[node.a] += g / (2 * node.val);
          break;
        case Op.Exp:
          adj[node.a] += g * node.val;
          break;
        case Op.Log:
          adj[node.a] += g / this.nodes[node.a].val;
          break;
        case Op.Sin:
          adj[node.a] += g * Math.cos(this.nodes[node.a].val);
          break;
        case Op.Cos:
          adj[node.a] -= g * Math.sin(this.nodes[node.a].val);
          break;
        case Op.Tanh:
          adj[node.a] += g * (1 - node.val * node.val);
          break;
        case Op.Sigmoid:
          adj[node.a] += g * node.val * (1 - node.val);
          break;
        case Op.Softplus: {
          const av = this.nodes[node.a].val;
          const sig = av >= 0 ? 1 / (1 + Math.exp(-av)) : Math.exp(av) / (1 + Math.exp(av));
          adj[node.a] += g * sig;
          break;
        }
        case Op.LogCosh:
          adj[node.a] += g * Math.tanh(this.nodes[node.a].val);
          break;
        case Op.Abs: {
          const av = this.nodes[node.a].val;
          adj[node.a] += g * (av > 0 ? 1 : av < 0 ? -1 : 0);
          break;
        }
        case Op.Clamp: {
          const av = this.nodes[node.a].val;
          if (av > node.aux0 && av < node.aux1) {
            adj[node.a] += g;
          }
          break;
        }
        case Op.Max:
          if (this.nodes[node.a].val >= this.nodes[node.b].val) {
            adj[node.a] += g;
          } else {
            adj[node.b] += g;
          }
          break;
        case Op.Min:
          if (this.nodes[node.a].val <= this.nodes[node.b].val) {
            adj[node.a] += g;
          } else {
            adj[node.b] += g;
          }
          break;
        case Op.Hypot:
          if (node.val > 0) {
            adj[node.a] += (g * this.nodes[node.a].val) / node.val;
            adj[node.b] += (g * this.nodes[node.b].val) / node.val;
          }
          break;
        case Op.Welsch:
          adj[node.a] += g * node.aux0;
          break;
        case Op.BernoulliKL: {
          const wc = node.aux0;
          const pc = node.aux1;
          const ell = this.nodes[node.b].val;
          // d/dw KL(Bern(w)||Bern(p)) = ln(w/(1-w)) - ellPrior
          adj[node.a] += g * (Math.log(wc / (1 - wc)) - ell);
          // d/dell KL(Bern(w)||Bern(p)) = p - w
          adj[node.b] += g * (pc - wc);
          break;
        }
      }
    }

    this.adjoints = adj;
    return adj;
  }

  public grad(v: Var): number {
    return this.adjoints[v.id] ?? 0;
  }

  public grads(vars: readonly Var[], out?: Float64Array): Float64Array {
    const res = out ?? new Float64Array(vars.length);
    for (let i = 0; i < vars.length; i++) {
      res[i] = this.adjoints[vars[i].id] ?? 0;
    }
    return res;
  }
}

/** Evaluate scalar AD function `fn(x, tape)` and its exact gradient via reverse-mode AD. */
export function valueAndGrad(
  fn: AdScalarFn,
  x: ArrayLike<number>,
  outGrad?: Float64Array,
): { readonly value: number; readonly grad: Float64Array } {
  const tape = new Tape();
  const vars = tape.variables(x);
  const root = fn(vars, tape);
  tape.backward(root);
  const g = tape.grads(vars, outGrad);
  return { value: root.value, grad: g };
}

/** Compute exact gradient of scalar AD function `fn(x, tape)` at `x`. */
export function grad(fn: AdScalarFn, x: ArrayLike<number>, outGrad?: Float64Array): Float64Array {
  return valueAndGrad(fn, x, outGrad).grad;
}

/** Compute exact Jacobian `(m x n)` and value `(m,)` of vector AD function `fn(x, tape)`. */
export function jacobianAD(
  fn: AdVectorFn,
  x: ArrayLike<number>,
): { readonly J: Matrix; readonly value: Float64Array } {
  const tape = new Tape();
  const vars = tape.variables(x);
  const outs = fn(vars, tape);
  const m = outs.length;
  const n = x.length;
  const value = new Float64Array(m);
  const J = matZeros(m, n);
  for (let r = 0; r < m; r++) {
    value[r] = outs[r].value;
    tape.backward(outs[r]);
    const off = r * n;
    for (let c = 0; c < n; c++) {
      J.data[off + c] = tape.grad(vars[c]);
    }
  }
  return { J, value };
}

// ---------------------------------------------------------------------------
// DiffBackend interface and implementations (mirroring python aif.math.diff)
// ---------------------------------------------------------------------------

export interface JacobianOptions {
  readonly f0?: Float64Array;
  readonly basis?: Matrix;
  readonly analyticFn?: (x: Float64Array) => Matrix;
  readonly adFn?: AdVectorFn;
}

export interface MixedSecondOptions {
  readonly yBasis?: Matrix;
}

export interface DiffBackend {
  jacobian(
    fn: VectorFn,
    x: Float64Array,
    options?: JacobianOptions,
  ): { readonly J: Matrix; readonly f0: Float64Array };

  mixedSecondDerivative(
    fnXY: BiVectorFn,
    x: Float64Array,
    y: Float64Array,
    options?: MixedSecondOptions,
  ): { readonly slices: Matrix[]; readonly J0: Matrix };
}

export class FiniteDiffBackend implements DiffBackend {
  public readonly dx: number;
  public readonly mode: "forward" | "central";

  constructor(dx = Math.exp(-8.0), mode: "forward" | "central" = "forward") {
    this.dx = dx;
    this.mode = mode;
  }

  public jacobian(
    fn: VectorFn,
    x: Float64Array,
    options?: JacobianOptions,
  ): { readonly J: Matrix; readonly f0: Float64Array } {
    const base = options?.f0 ?? fn(x);
    const outDim = base.length;
    const basis = options?.basis;

    if (basis !== undefined) {
      const nCols = basis.cols;
      const J = matZeros(outDim, nCols);
      if (nCols === 0 || outDim === 0) return { J, f0: base };
      const inDim = x.length;
      const pPlus = new Float64Array(inDim);
      const pMinus = this.mode === "central" ? new Float64Array(inDim) : null;
      for (let c = 0; c < nCols; c++) {
        for (let r = 0; r < inDim; r++) {
          const step = basis.data[r * nCols + c] * this.dx;
          pPlus[r] = x[r] + step;
          if (pMinus !== null) pMinus[r] = x[r] - step;
        }
        const fPlus = fn(pPlus);
        if (pMinus !== null) {
          const fMinus = fn(pMinus);
          const inv2dx = 0.5 / this.dx;
          for (let r = 0; r < outDim; r++) {
            J.data[r * nCols + c] = (fPlus[r] - fMinus[r]) * inv2dx;
          }
        } else {
          const invDx = 1.0 / this.dx;
          for (let r = 0; r < outDim; r++) {
            J.data[r * nCols + c] = (fPlus[r] - base[r]) * invDx;
          }
        }
      }
      return { J, f0: base };
    }

    const inDim = x.length;
    const J = matZeros(outDim, inDim);
    if (inDim === 0 || outDim === 0) return { J, f0: base };

    const perturbed = new Float64Array(x);
    if (this.mode === "central") {
      const inv2dx = 0.5 / this.dx;
      for (let c = 0; c < inDim; c++) {
        const orig = perturbed[c];
        perturbed[c] = orig + this.dx;
        const fPlus = fn(perturbed);
        perturbed[c] = orig - this.dx;
        const fMinus = fn(perturbed);
        perturbed[c] = orig;
        for (let r = 0; r < outDim; r++) {
          J.data[r * inDim + c] = (fPlus[r] - fMinus[r]) * inv2dx;
        }
      }
    } else {
      const invDx = 1.0 / this.dx;
      for (let c = 0; c < inDim; c++) {
        const orig = perturbed[c];
        perturbed[c] = orig + this.dx;
        const fi = fn(perturbed);
        perturbed[c] = orig;
        for (let r = 0; r < outDim; r++) {
          J.data[r * inDim + c] = (fi[r] - base[r]) * invDx;
        }
      }
    }
    return { J, f0: base };
  }

  public mixedSecondDerivative(
    fnXY: BiVectorFn,
    x: Float64Array,
    y: Float64Array,
    options?: MixedSecondOptions,
  ): { readonly slices: Matrix[]; readonly J0: Matrix } {
    const { J: J0 } = this.jacobian((xv) => fnXY(xv, y), x);
    const yBasis = options?.yBasis;
    const slices: Matrix[] = [];
    const invDx = 1.0 / this.dx;

    if (yBasis !== undefined) {
      const nCols = yBasis.cols;
      const yk = new Float64Array(y.length);
      for (let k = 0; k < nCols; k++) {
        for (let r = 0; r < y.length; r++) {
          yk[r] = y[r] + yBasis.data[r * nCols + k] * this.dx;
        }
        const yCopy = new Float64Array(yk);
        const { J: Jk } = this.jacobian((xv) => fnXY(xv, yCopy), x);
        const diff = matZeros(J0.rows, J0.cols);
        for (let i = 0; i < diff.data.length; i++) {
          diff.data[i] = (Jk.data[i] - J0.data[i]) * invDx;
        }
        slices.push(diff);
      }
      return { slices, J0 };
    }

    const yk = new Float64Array(y);
    for (let k = 0; k < y.length; k++) {
      const orig = yk[k];
      yk[k] = orig + this.dx;
      const yPert = new Float64Array(yk);
      const { J: Jk } = this.jacobian((xv) => fnXY(xv, yPert), x);
      const diff = matZeros(J0.rows, J0.cols);
      for (let i = 0; i < diff.data.length; i++) {
        diff.data[i] = (Jk.data[i] - J0.data[i]) * invDx;
      }
      slices.push(diff);
      yk[k] = orig;
    }
    return { slices, J0 };
  }
}

export class AnalyticalBackend implements DiffBackend {
  public readonly fallback: DiffBackend;

  constructor(fallback?: DiffBackend) {
    this.fallback = fallback ?? new FiniteDiffBackend();
  }

  public jacobian(
    fn: VectorFn,
    x: Float64Array,
    options?: JacobianOptions,
  ): { readonly J: Matrix; readonly f0: Float64Array } {
    if (options?.analyticFn !== undefined) {
      const f0 = options.f0 ?? fn(x);
      let J = options.analyticFn(x);
      if (options.basis !== undefined) {
        J = matMul(J, options.basis);
      }
      return { J, f0 };
    }
    return this.fallback.jacobian(fn, x, options);
  }

  public mixedSecondDerivative(
    fnXY: BiVectorFn,
    x: Float64Array,
    y: Float64Array,
    options?: MixedSecondOptions,
  ): { readonly slices: Matrix[]; readonly J0: Matrix } {
    return this.fallback.mixedSecondDerivative(fnXY, x, y, options);
  }
}

export class AutodiffBackend implements DiffBackend {
  public readonly fallback: DiffBackend;

  constructor(fallback?: DiffBackend) {
    this.fallback = fallback ?? new FiniteDiffBackend(1e-6, "central");
  }

  public jacobian(
    fn: VectorFn,
    x: Float64Array,
    options?: JacobianOptions,
  ): { readonly J: Matrix; readonly f0: Float64Array } {
    if (options?.adFn !== undefined) {
      const { J: Jraw, value } = jacobianAD(options.adFn, x);
      const J = options.basis !== undefined ? matMul(Jraw, options.basis) : Jraw;
      return { J, f0: options.f0 ?? value };
    }
    if (options?.analyticFn !== undefined) {
      const f0 = options.f0 ?? fn(x);
      const Jraw = options.analyticFn(x);
      const J = options.basis !== undefined ? matMul(Jraw, options.basis) : Jraw;
      return { J, f0 };
    }
    return this.fallback.jacobian(fn, x, options);
  }

  public mixedSecondDerivative(
    fnXY: BiVectorFn,
    x: Float64Array,
    y: Float64Array,
    options?: MixedSecondOptions,
  ): { readonly slices: Matrix[]; readonly J0: Matrix } {
    return this.fallback.mixedSecondDerivative(fnXY, x, y, options);
  }
}

export type DiffKind = "finite_diff" | "central_diff" | "analytical" | "autodiff" | DiffBackend;

export function resolveDiffBackend(spec: DiffKind = "finite_diff"): DiffBackend {
  if (typeof spec === "string") {
    switch (spec) {
      case "finite_diff":
        return new FiniteDiffBackend();
      case "central_diff":
        return new FiniteDiffBackend(1e-6, "central");
      case "analytical":
        return new AnalyticalBackend();
      case "autodiff":
        return new AutodiffBackend();
    }
  }
  return spec;
}
