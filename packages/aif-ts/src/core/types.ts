/**
 * Unified result envelopes, deterministic PRNG utilities, and adapter protocol
 * shared across continuous and discrete active inference models.
 */

import { type Matrix, type Tensor, isMatrix, isTensor, matTo2D } from "../math/linalg.js";
import type { DiffKind } from "../math/diff.js";

export type Paradigm = "continuous" | "discrete";

/** Uniform PRNG returning values in [0, 1). */
export type Rng = () => number;

/** Deterministic Mulberry32 PRNG (zero-dependency, identical across Node and browsers). */
export function createRng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal variate N(0, 1) via Box-Muller transform. */
export function randn(rng: Rng): number {
  let u1 = rng();
  while (u1 <= 1e-15) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function tensorToNestedLocal(t: Tensor): unknown {
  const { shape, data } = t;
  if (shape.length === 0) return data[0] ?? 0;
  const build = (dim: number, offset: number): unknown[] => {
    const len = shape[dim];
    if (dim === shape.length - 1) {
      const arr = new Array<number>(len);
      for (let i = 0; i < len; i++) arr[i] = data[offset + i];
      return arr;
    }
    let stride = 1;
    for (let k = dim + 1; k < shape.length; k++) stride *= shape[k];
    const out = new Array<unknown>(len);
    for (let i = 0; i < len; i++) {
      out[i] = build(dim + 1, offset + i * stride);
    }
    return out;
  };
  return build(0, 0);
}

export function toJsonValue(obj: unknown): unknown {
  if (obj instanceof Float64Array || obj instanceof Int32Array) {
    return Array.from(obj);
  }
  if (isMatrix(obj)) {
    return matTo2D(obj);
  }
  if (isTensor(obj)) {
    return tensorToNestedLocal(obj);
  }
  if (Array.isArray(obj)) {
    return obj.map(toJsonValue);
  }
  if (obj !== null && typeof obj === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj)) {
      out[k] = toJsonValue(v);
    }
    return out;
  }
  return obj;
}

export interface FreeEnergyTrace {
  /** (T,) variational free energy trace (negative VFE: `J` for ADEM, `H` for MDP, or `-F`). */
  readonly variational: Float64Array;
  /** Aggregate free energy across the simulation. */
  readonly total: number;
  /** Optional (Np, T) negative expected free energy by policy (discrete MDP). */
  readonly expectedByPolicy?: Matrix;
  /** Optional (Np, T) negative variational free energy by policy (discrete MDP). */
  readonly variationalByPolicy?: Matrix;
}

export function freeEnergyTraceToJson(trace: FreeEnergyTrace): Record<string, unknown> {
  const out: Record<string, unknown> = {
    variational: Array.from(trace.variational),
    total: trace.total,
  };
  if (trace.expectedByPolicy !== undefined) {
    out.expectedByPolicy = matTo2D(trace.expectedByPolicy);
  }
  if (trace.variationalByPolicy !== undefined) {
    out.variationalByPolicy = matTo2D(trace.variationalByPolicy);
  }
  return out;
}

export type FieldArray = Float64Array | Int32Array | Matrix | Tensor;

export interface SimulationResult<TRaw = unknown> {
  readonly paradigm: Paradigm;
  readonly timesteps: number;
  readonly observations: Record<string, FieldArray>;
  readonly beliefs: Record<string, FieldArray>;
  readonly actions: Record<string, FieldArray>;
  readonly freeEnergy: FreeEnergyTrace;
  readonly raw: TRaw;
  readonly metadata: Record<string, unknown>;
  toJson(): Record<string, unknown>;
}

export function createSimulationResult<TRaw>(
  init: Omit<SimulationResult<TRaw>, "toJson">,
): SimulationResult<TRaw> {
  return {
    ...init,
    toJson() {
      return {
        paradigm: init.paradigm,
        timesteps: init.timesteps,
        observations: toJsonValue(init.observations),
        beliefs: toJsonValue(init.beliefs),
        actions: toJsonValue(init.actions),
        freeEnergy: freeEnergyTraceToJson(init.freeEnergy),
        metadata: toJsonValue(init.metadata),
      };
    },
  };
}

export class MultiTrialResult implements Iterable<SimulationResult> {
  public readonly trials: readonly SimulationResult[];

  constructor(trials: readonly SimulationResult[]) {
    this.trials = [...trials];
  }

  public get length(): number {
    return this.trials.length;
  }

  public at(index: number): SimulationResult {
    const idx = index < 0 ? this.trials.length + index : index;
    const item = this.trials[idx];
    if (item === undefined) {
      throw new RangeError(`Trial index ${index} out of range (length ${this.trials.length}).`);
    }
    return item;
  }

  public [Symbol.iterator](): Iterator<SimulationResult> {
    return this.trials[Symbol.iterator]();
  }

  public toJson(): { trials: Record<string, unknown>[] } {
    return { trials: this.trials.map((t) => t.toJson()) };
  }
}

export interface SolveOptions {
  readonly seed?: number;
  readonly rng?: Rng;
  readonly diff?: DiffKind;
  readonly [key: string]: unknown;
}

export interface ActiveInferenceAdapter<
  TCompiled = unknown,
  TResult = SimulationResult | MultiTrialResult,
> {
  readonly paradigm: Paradigm;
  compile(): TCompiled;
  solve(options?: SolveOptions): TResult;
}

export function isActiveInferenceAdapter(value: unknown): value is ActiveInferenceAdapter {
  return (
    typeof value === "object" &&
    value !== null &&
    "paradigm" in value &&
    typeof (value as ActiveInferenceAdapter).compile === "function" &&
    typeof (value as ActiveInferenceAdapter).solve === "function"
  );
}
