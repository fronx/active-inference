/**
 * Population roles, precision helpers, smooth exogenous signals, and collective field primitives.
 *
 * Pure TypeScript port of `python/src/aif/dsl/topology.py` and `python/src/aif/dsl/signals.py`.
 */

import { sigmoid } from "../math/kalman.js";

// ---------------------------------------------------------------------------
// Smooth scalar & collective numeric primitives (Float64Array-backed)
// ---------------------------------------------------------------------------

export { sigmoid };

/** Overflow-safe smooth softplus `log(1 + exp(scale * x)) / scale`. */
export function softplus(x: number, scale = 4.0): number {
  const sx = scale * x;
  return (Math.max(sx, 0.0) + Math.log1p(Math.exp(-Math.abs(sx)))) / scale;
}

/** Inverse logistic sigmoid clamped strictly inside `(0, 1)`. */
export function invSigmoid(y: number): number {
  const yc = Math.min(Math.max(y, 1e-4), 1.0 - 1e-4);
  return Math.log(yc / (1.0 - yc));
}

/** Inverse smooth softplus clamped strictly positive. */
export function invSoftplus(y: number, scale = 4.0): number {
  const yc = Math.max(y, Math.exp(-8.0));
  return Math.log(Math.exp(scale * yc) - 1.0) / scale;
}

/** Weighted scalar mean `sum(w_+ * v) / (sum(w_+) + eps)`. */
export function weightedMean(
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  eps = 1e-4,
): number {
  const n = values.length;
  let num = 0;
  let den = eps;
  for (let i = 0; i < n; i++) {
    const w = Math.max(weights[i]!, 0);
    num += w * values[i]!;
    den += w;
  }
  return num / den;
}

/** Per-agent leave-one-out weighted peer mean `s_bar_{-i}`. */
export function leaveOneOutMean(
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  eps = 1e-4,
): Float64Array {
  const n = values.length;
  const out = new Float64Array(n);
  let totalW = 0;
  let totalWV = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(weights[i]!, 0);
    totalW += w;
    totalWV += w * values[i]!;
  }
  for (let i = 0; i < n; i++) {
    const wi = Math.max(weights[i]!, 0);
    out[i] = (totalWV - wi * values[i]!) / (totalW - wi + eps);
  }
  return out;
}

/** Smooth weighted RMS spread around the weighted mean. */
export function weightedRmsSpread(
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  smoothEps = 0.05,
  eps = 1e-4,
): number {
  const n = values.length;
  const mean = weightedMean(values, weights, eps);
  let wSum = eps;
  let varNum = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(weights[i]!, 0);
    const d = values[i]! - mean;
    wSum += w;
    varNum += w * d * d;
  }
  return Math.sqrt(varNum / wSum + smoothEps * smoothEps) - smoothEps;
}

// ---------------------------------------------------------------------------
// Precision & Population Role Declarations
// ---------------------------------------------------------------------------

/** Explicit log-precision marker so `logPrec(3.0)` compiles cleanly to `Math.exp(3.0)`. */
export class LogPrec {
  readonly value: number;

  constructor(value: number) {
    this.value = value;
  }

  toPrecision(): number {
    return Math.exp(this.value);
  }
}

export function logPrec(value: number): LogPrec {
  return new LogPrec(value);
}

export type RoleValue = number | LogPrec;

/** Per-agent vector builder keyed by named population roles. */
export class RoleSpec {
  readonly defaultValue: RoleValue;
  readonly overrides: Readonly<Record<string, RoleValue>>;

  constructor(defaultValue: RoleValue, overrides: Readonly<Record<string, RoleValue>> = {}) {
    this.defaultValue = defaultValue;
    this.overrides = { ...overrides };
  }

  resolve(population: Population): Float64Array {
    const conv = (v: RoleValue): number => (v instanceof LogPrec ? v.toPrecision() : Number(v));
    const out = new Float64Array(population.size);
    out.fill(conv(this.defaultValue));
    for (const [role, val] of Object.entries(this.overrides)) {
      const idx = population.indices(role);
      const numeric = conv(val);
      for (let k = 0; k < idx.length; k++) {
        out[idx[k]!] = numeric;
      }
    }
    return out;
  }
}

/** Declaratively build a per-agent value/precision vector by named population role. */
export function byRole(
  defaultValue: RoleValue,
  overrides: Readonly<Record<string, RoleValue>> = {},
): RoleSpec {
  return new RoleSpec(defaultValue, overrides);
}

export type RoleSlice = {
  readonly start?: number;
  readonly end?: number;
  readonly step?: number;
};

export type RoleIndex = number | readonly number[] | RoleSlice;

export interface PopulationDescription {
  readonly size: number;
  readonly roles: Record<string, number[]>;
}

/**
 * Named multi-agent population with validated role index slices and vector materializers.
 */
export class Population {
  readonly size: number;
  private readonly _roles = new Map<string, Int32Array>();

  constructor(size: number, roles: Readonly<Record<string, RoleIndex>> = {}) {
    if (!Number.isInteger(size) || size < 1) {
      throw new Error(`Population size must be an integer >= 1, got ${size}.`);
    }
    this.size = size;
    for (const [name, spec] of Object.entries(roles)) {
      this._roles.set(name, this._normalizeIndices(name, spec));
    }
  }

  private _normalizeIndices(role: string, spec: RoleIndex): Int32Array {
    const resolveOne = (raw: number): number => {
      const idx = raw < 0 ? this.size + raw : raw;
      if (!Number.isInteger(idx) || idx < 0 || idx >= this.size) {
        throw new RangeError(
          `Role "${role}" index ${raw} out of bounds for population size ${this.size}.`,
        );
      }
      return idx;
    };

    if (typeof spec === "number") {
      return Int32Array.from([resolveOne(spec)]);
    }
    if (Array.isArray(spec)) {
      return Int32Array.from(spec.map((i) => resolveOne(i)));
    }
    const sl = spec as RoleSlice;
    const step = sl.step ?? 1;
    if (!Number.isInteger(step) || step === 0) {
      throw new Error(`Role "${role}" slice step must be a non-zero integer.`);
    }
    let start = sl.start ?? (step > 0 ? 0 : this.size - 1);
    let end = sl.end ?? (step > 0 ? this.size : -1);
    if (start < 0) start += this.size;
    if (sl.end !== undefined && end < 0) end += this.size;
    start = Math.max(0, Math.min(this.size, start));
    end = Math.max(-1, Math.min(this.size, end));

    const out: number[] = [];
    if (step > 0) {
      for (let i = start; i < end; i += step) out.push(i);
    } else {
      for (let i = start; i > end; i += step) out.push(i);
    }
    return Int32Array.from(out);
  }

  get roleNames(): string[] {
    return [...this._roles.keys()];
  }

  hasRole(role: string): boolean {
    return this._roles.has(role);
  }

  indices(role: string): Int32Array {
    const idx = this._roles.get(role);
    if (!idx) {
      throw new Error(
        `Unknown population role "${role}". Available: [${this.roleNames.join(", ")}].`,
      );
    }
    return new Int32Array(idx);
  }

  /** Materialize a 1D per-agent `Float64Array` immediately from role overrides. */
  vector(
    defaultValue: RoleValue,
    overrides: Readonly<Record<string, RoleValue>> = {},
  ): Float64Array {
    return byRole(defaultValue, overrides).resolve(this);
  }

  describe(): PopulationDescription {
    const roles: Record<string, number[]> = {};
    for (const [k, v] of this._roles.entries()) {
      roles[k] = Array.from(v);
    }
    return { size: this.size, roles };
  }
}

export type ValueOrPrec =
  | number
  | LogPrec
  | RoleSpec
  | Float64Array
  | readonly number[];

/**
 * Resolve scalar, {@link LogPrec}, {@link RoleSpec}, or numeric array into a `Float64Array`
 * of length `size`.
 */
export function resolveVector(
  spec: ValueOrPrec | null | undefined,
  size: number,
  options: { population?: Population | null; defaultValue?: number } = {},
): Float64Array {
  const defaultValue = options.defaultValue ?? 0.0;
  if (spec === null || spec === undefined) {
    return new Float64Array(size).fill(defaultValue);
  }
  if (spec instanceof LogPrec) {
    return new Float64Array(size).fill(spec.toPrecision());
  }
  if (spec instanceof RoleSpec) {
    if (!options.population) {
      throw new Error("RoleSpec requires a Population to resolve.");
    }
    const vec = spec.resolve(options.population);
    if (vec.length !== size) {
      throw new Error(`RoleSpec length ${vec.length} does not match expected size ${size}.`);
    }
    return vec;
  }
  if (typeof spec === "number") {
    return new Float64Array(size).fill(spec);
  }
  const len = spec.length;
  if (len === 1 && size > 1) {
    return new Float64Array(size).fill(spec[0]!);
  }
  if (len !== size) {
    throw new Error(`Vector length ${len} does not match expected size ${size}.`);
  }
  return Float64Array.from(spec);
}

// ---------------------------------------------------------------------------
// Composable smooth exogenous signals (for ContinuousSystem DEM.C / DEM.U)
// ---------------------------------------------------------------------------

export interface SignalDescription {
  readonly type: string;
  readonly [key: string]: unknown;
}

export abstract class Signal {
  abstract evaluate(timesteps: number): Float64Array;

  describe(): SignalDescription {
    return { type: this.constructor.name };
  }

  add(other: Signal | number): Signal {
    return new BinarySignal("add", this, asSignal(other));
  }

  sub(other: Signal | number): Signal {
    return new BinarySignal("sub", this, asSignal(other));
  }

  mul(other: Signal | number): Signal {
    return new BinarySignal("mul", this, asSignal(other));
  }
}

export class ConstantSignal extends Signal {
  readonly value: number;

  constructor(value = 0.0) {
    super();
    this.value = value;
  }

  evaluate(timesteps: number): Float64Array {
    return new Float64Array(timesteps).fill(this.value);
  }

  override describe(): SignalDescription {
    return { type: "ConstantSignal", value: this.value };
  }
}

export class SigmoidStep extends Signal {
  readonly target: number;
  readonly onset: number;
  readonly steepness: number;
  readonly baseline: number;

  constructor(
    target: number,
    options: { onset?: number; steepness?: number; baseline?: number } = {},
  ) {
    super();
    this.target = target;
    this.onset = options.onset ?? 0.25;
    this.steepness = options.steepness ?? 14.0;
    this.baseline = options.baseline ?? 0.0;
  }

  evaluate(timesteps: number): Float64Array {
    const out = new Float64Array(timesteps);
    const denom = timesteps > 1 ? timesteps - 1 : 1;
    for (let i = 0; i < timesteps; i++) {
      const t = i / denom;
      out[i] = this.baseline + this.target * sigmoid(this.steepness * (t - this.onset));
    }
    return out;
  }

  override describe(): SignalDescription {
    return {
      type: "SigmoidStep",
      target: this.target,
      onset: this.onset,
      steepness: this.steepness,
      baseline: this.baseline,
    };
  }
}

export class GaussianPulses extends Signal {
  readonly centers: readonly number[];
  readonly amplitude: number;
  readonly width: number;
  readonly baseline: number;

  constructor(
    options: {
      centers?: readonly number[];
      amplitude?: number;
      width?: number;
      baseline?: number;
    } = {},
  ) {
    super();
    this.centers = options.centers ?? [0.1, 0.3, 0.5, 0.7, 0.9];
    this.amplitude = options.amplitude ?? 1.0;
    this.width = options.width ?? 0.05;
    this.baseline = options.baseline ?? 0.0;
  }

  evaluate(timesteps: number): Float64Array {
    const out = new Float64Array(timesteps);
    const denom = timesteps > 1 ? timesteps - 1 : 1;
    const inv2w2 = 1.0 / (2.0 * this.width * this.width);
    for (let i = 0; i < timesteps; i++) {
      const t = i / denom;
      let acc = this.baseline;
      for (let c = 0; c < this.centers.length; c++) {
        const d = t - this.centers[c]!;
        acc += this.amplitude * Math.exp(-d * d * inv2w2);
      }
      out[i] = acc;
    }
    return out;
  }

  override describe(): SignalDescription {
    return {
      type: "GaussianPulses",
      centers: [...this.centers],
      amplitude: this.amplitude,
      width: this.width,
      baseline: this.baseline,
    };
  }
}

export class CustomSignal extends Signal {
  readonly label: string;
  private readonly _fn: (tGrid: Float64Array) => Float64Array | readonly number[];

  constructor(
    fn: (tGrid: Float64Array) => Float64Array | readonly number[],
    label = "custom",
  ) {
    super();
    this._fn = fn;
    this.label = label;
  }

  evaluate(timesteps: number): Float64Array {
    const grid = new Float64Array(timesteps);
    const denom = timesteps > 1 ? timesteps - 1 : 1;
    for (let i = 0; i < timesteps; i++) {
      grid[i] = i / denom;
    }
    const raw = this._fn(grid);
    if (raw.length !== timesteps) {
      throw new Error(
        `CustomSignal "${this.label}" returned ${raw.length} samples, expected ${timesteps}.`,
      );
    }
    return raw instanceof Float64Array ? new Float64Array(raw) : Float64Array.from(raw);
  }

  override describe(): SignalDescription {
    return { type: "CustomSignal", label: this.label };
  }
}

class BinarySignal extends Signal {
  private readonly _op: "add" | "sub" | "mul";
  private readonly _left: Signal;
  private readonly _right: Signal;

  constructor(op: "add" | "sub" | "mul", left: Signal, right: Signal) {
    super();
    this._op = op;
    this._left = left;
    this._right = right;
  }

  evaluate(timesteps: number): Float64Array {
    const a = this._left.evaluate(timesteps);
    const b = this._right.evaluate(timesteps);
    const out = new Float64Array(timesteps);
    for (let i = 0; i < timesteps; i++) {
      if (this._op === "add") out[i] = a[i]! + b[i]!;
      else if (this._op === "sub") out[i] = a[i]! - b[i]!;
      else out[i] = a[i]! * b[i]!;
    }
    return out;
  }

  override describe(): SignalDescription {
    return {
      type: `Signal(${this._op})`,
      left: this._left.describe(),
      right: this._right.describe(),
    };
  }
}

export function asSignal(spec: Signal | number | Float64Array | readonly number[]): Signal {
  if (spec instanceof Signal) return spec;
  if (typeof spec === "number") return new ConstantSignal(spec);
  const copy = Float64Array.from(spec);
  return new CustomSignal((grid) => {
    if (copy.length < grid.length) {
      throw new Error(`Array signal length ${copy.length} < requested timesteps ${grid.length}.`);
    }
    return copy.subarray(0, grid.length);
  }, "array");
}
