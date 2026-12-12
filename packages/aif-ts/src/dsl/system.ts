/**
 * Declarative continuous Active Inference DSL (`ContinuousSystem`, `Regime`, `Intervention`)
 * and ergonomic `ContinuousModel` adapter compiling directly to `solveAdem`.
 *
 * Pure TypeScript port of `python/src/aif/adapters/continuous.py` and `python/src/aif/dsl/system.py`.
 * Enforces strict separation between shared World/Mind physics, precision/prior regimes,
 * and counterfactual interventions.
 */

import {
  type LayoutOrder,
  type PackableValue,
  type RestrictionBlockSpec,
  StateLayout,
  type UnpackedValue,
} from "../core/layout.js";
import {
  type ActiveInferenceAdapter,
  type FieldArray,
  type SimulationResult,
  type SolveOptions,
  createRng,
  createSimulationResult,
} from "../core/types.js";
import {
  type Matrix,
  type MatrixLike,
  asMatrix,
  isMatrix,
  mat,
  matDiag,
  matEye,
  matZeros,
} from "../math/linalg.js";
import {
  type ADEMOptions,
  type ADEMProblem,
  type ADEMResult,
  type ModelFn,
  type ModelJacFn,
  type ModelLevel,
  type PrecisionInput,
  type ProcessFn,
  type ProcessJacFn,
  type ProcessLevel,
  solveAdem,
} from "../solvers/adem.js";
import {
  LogPrec,
  Population,
  Signal,
  type ValueOrPrec,
  asSignal,
  logPrec,
  resolveVector,
} from "./population.js";

// ---------------------------------------------------------------------------
// Layout & array helpers
// ---------------------------------------------------------------------------

export type LayoutInput = StateLayout | Record<string, number | readonly number[]> | null | undefined;
export type InitialValueInput =
  | Record<string, PackableValue>
  | Float64Array
  | readonly number[]
  | null
  | undefined;

function asLayout(spec: LayoutInput, order: LayoutOrder = "F"): StateLayout {
  if (spec === null || spec === undefined) return StateLayout.empty({ order });
  if (spec instanceof StateLayout) return spec;
  return StateLayout.fromShapes(spec, { order });
}

function packInitial(layout: StateLayout, init: InitialValueInput): Float64Array {
  if (layout.size === 0) return new Float64Array(0);
  if (init === null || init === undefined) return layout.defaults();
  if (init instanceof Float64Array || Array.isArray(init)) {
    if (init.length !== layout.size) {
      throw new Error(`Initial vector size ${init.length} does not match layout size ${layout.size}.`);
    }
    return Float64Array.from(init);
  }
  return layout.pack(init as Record<string, PackableValue>);
}

function asTimeSeriesMatrix(
  input: MatrixLike | Float64Array | readonly number[] | null | undefined,
  rows: number,
  timesteps: number,
): Matrix {
  if (input === null || input === undefined) {
    return matZeros(rows, timesteps);
  }
  if (isMatrix(input)) {
    return input;
  }
  if (Array.isArray(input) && input.length > 0 && Array.isArray(input[0])) {
    return asMatrix(input as readonly (readonly number[])[]);
  }
  const vec = input as Float64Array | readonly number[];
  if (vec.length !== rows) {
    throw new Error(`1D prior/exogenous input length ${vec.length} does not match rows=${rows}.`);
  }
  const out = matZeros(rows, timesteps);
  for (let r = 0; r < rows; r++) {
    const val = vec[r]!;
    const off = r * timesteps;
    for (let t = 0; t < timesteps; t++) {
      out.data[off + t] = val;
    }
  }
  return out;
}

function normalizeShape(shape: number | readonly number[] | undefined): readonly number[] {
  if (shape === undefined) return [];
  if (typeof shape === "number") return shape === 1 ? [] : [shape];
  return [...shape];
}

function shapeSize(shape: readonly number[]): number {
  let prod = 1;
  for (let i = 0; i < shape.length; i++) prod *= shape[i]!;
  return prod;
}

function nowSeconds(): number {
  const perf = (globalThis as { performance?: { now(): number } }).performance;
  return perf !== undefined ? perf.now() * 1e-3 : Date.now() * 1e-3;
}

// ---------------------------------------------------------------------------
// ContinuousModel (ergonomic continuous active inference adapter)
// ---------------------------------------------------------------------------

export type NamedProcessFn = (
  x: Record<string, UnpackedValue>,
  v: Record<string, UnpackedValue>,
  a: Record<string, UnpackedValue>,
  P: unknown,
  t: number,
) => Record<string, PackableValue> | Float64Array;

export type NamedModelFn = (
  x: Record<string, UnpackedValue>,
  v: Record<string, UnpackedValue>,
  P: unknown,
  t: number,
) => Record<string, PackableValue> | Float64Array;

export interface ContinuousModelConfig {
  readonly name?: string;
  readonly timesteps: number;
  readonly observations: LayoutInput;
  readonly beliefs: LayoutInput;
  readonly actions: LayoutInput;
  readonly processStates?: LayoutInput;
  readonly modelStates?: LayoutInput;
  readonly exogenousCauses?: LayoutInput;
  readonly observe: ProcessFn | NamedProcessFn;
  readonly expect: ModelFn | NamedModelFn;
  readonly processDynamics?: ProcessFn | NamedProcessFn | null;
  readonly modelDynamics?: ModelFn | NamedModelFn | null;
  readonly processParams?: unknown;
  readonly modelParams?: unknown;
  readonly modelParamCov?: PrecisionInput;
  readonly initialObservations?: InitialValueInput;
  readonly initialExpectedObservations?: InitialValueInput;
  readonly initialBeliefs?: InitialValueInput;
  readonly initialActions?: InitialValueInput;
  readonly initialProcessStates?: InitialValueInput;
  readonly initialModelStates?: InitialValueInput;
  readonly causePriors?: MatrixLike | Float64Array | readonly number[];
  readonly exogenousInput?: MatrixLike | Float64Array | readonly number[];
  readonly sensoryPrecision?: PrecisionInput;
  readonly statePrecision?: PrecisionInput;
  readonly priorPrecision?: PrecisionInput;
  readonly processObsPrecision?: PrecisionInput;
  readonly processStatePrecision?: PrecisionInput;
  readonly processCausePrecision?: PrecisionInput;
  readonly actionPrecision?: PrecisionInput;
  readonly actionPriorPrecision?: number;
  readonly restrictionMatrix?: MatrixLike | null;
  readonly options?: ADEMOptions;
  readonly vectorized?: boolean;
  readonly order?: LayoutOrder;
  // Optional analytical Jacobians
  readonly processGx?: ProcessJacFn;
  readonly processGv?: ProcessJacFn;
  readonly processGa?: ProcessJacFn;
  readonly processFx?: ProcessJacFn;
  readonly processFv?: ProcessJacFn;
  readonly processFa?: ProcessJacFn;
  readonly modelGx?: ModelJacFn;
  readonly modelGv?: ModelJacFn;
  readonly modelGp?: ModelJacFn;
  readonly modelFx?: ModelJacFn;
  readonly modelFv?: ModelJacFn;
  readonly modelFp?: ModelJacFn;
}

/**
 * Executable continuous Active Inference model ("World" `G` vs. "Mind" `M`) backed by `solveAdem`.
 * Implements {@link ActiveInferenceAdapter} so it plugs directly into `solve(model)`.
 */
export class ContinuousModel
  implements ActiveInferenceAdapter<ADEMProblem, SimulationResult<ADEMResult>>
{
  readonly paradigm = "continuous" as const;
  readonly name: string;
  readonly timesteps: number;
  readonly obsLayout: StateLayout;
  readonly beliefLayout: StateLayout;
  readonly actionLayout: StateLayout;
  readonly processStateLayout: StateLayout;
  readonly modelStateLayout: StateLayout;
  readonly exogLayout: StateLayout;

  readonly observe: ProcessFn | NamedProcessFn;
  readonly expect: ModelFn | NamedModelFn;
  readonly processDynamics: ProcessFn | NamedProcessFn | null;
  readonly modelDynamics: ModelFn | NamedModelFn | null;

  readonly processParams: unknown;
  readonly modelParams: unknown;
  readonly modelParamCov?: PrecisionInput;

  readonly initialObservations?: InitialValueInput;
  readonly initialExpectedObservations?: InitialValueInput;
  readonly initialBeliefs?: InitialValueInput;
  readonly initialActions?: InitialValueInput;
  readonly initialProcessStates?: InitialValueInput;
  readonly initialModelStates?: InitialValueInput;

  readonly causePriors?: MatrixLike | Float64Array | readonly number[];
  readonly exogenousInput?: MatrixLike | Float64Array | readonly number[];

  readonly sensoryPrecision: PrecisionInput;
  readonly statePrecision: PrecisionInput;
  readonly priorPrecision: PrecisionInput;
  readonly processObsPrecision: PrecisionInput;
  readonly processStatePrecision: PrecisionInput;
  readonly processCausePrecision: PrecisionInput;
  readonly actionPrecision: PrecisionInput;
  readonly actionPriorPrecision: number;
  readonly restrictionMatrix: Matrix | null;
  readonly options: ADEMOptions;
  readonly vectorized: boolean;

  private readonly _cfg: ContinuousModelConfig;

  constructor(config: ContinuousModelConfig) {
    this._cfg = config;
    const order = config.order ?? "F";
    this.name = config.name ?? "continuous_model";
    this.timesteps = Math.trunc(config.timesteps);
    this.obsLayout = asLayout(config.observations, order);
    this.beliefLayout = asLayout(config.beliefs, order);
    this.actionLayout = asLayout(config.actions, order);
    this.processStateLayout = asLayout(config.processStates, order);
    this.modelStateLayout = asLayout(config.modelStates, order);
    this.exogLayout =
      config.exogenousCauses !== undefined && config.exogenousCauses !== null
        ? asLayout(config.exogenousCauses, order)
        : StateLayout.fromNames(["c"], { order });

    this.observe = config.observe;
    this.expect = config.expect;
    this.processDynamics = config.processDynamics ?? null;
    this.modelDynamics = config.modelDynamics ?? null;

    this.processParams = config.processParams;
    this.modelParams = config.modelParams;
    this.modelParamCov = config.modelParamCov;

    this.initialObservations = config.initialObservations;
    this.initialExpectedObservations = config.initialExpectedObservations;
    this.initialBeliefs = config.initialBeliefs;
    this.initialActions = config.initialActions;
    this.initialProcessStates = config.initialProcessStates;
    this.initialModelStates = config.initialModelStates;

    this.causePriors = config.causePriors;
    this.exogenousInput = config.exogenousInput;

    this.sensoryPrecision = config.sensoryPrecision ?? Math.exp(3.0);
    this.statePrecision = config.statePrecision ?? Math.exp(1.0);
    this.priorPrecision = config.priorPrecision ?? Math.exp(-2.0);
    this.processObsPrecision = config.processObsPrecision ?? Math.exp(16.0);
    this.processStatePrecision = config.processStatePrecision ?? Math.exp(16.0);
    this.processCausePrecision = config.processCausePrecision ?? Math.exp(16.0);
    this.actionPrecision = config.actionPrecision ?? Math.exp(2.0);
    this.actionPriorPrecision = config.actionPriorPrecision ?? Math.exp(-2.0);
    this.restrictionMatrix =
      config.restrictionMatrix !== null && config.restrictionMatrix !== undefined
        ? asMatrix(config.restrictionMatrix)
        : null;
    this.options = config.options ? { ...config.options } : {};
    this.vectorized = config.vectorized ?? false;
  }

  compile(): ADEMProblem {
    const obsL = this.obsLayout;
    const belL = this.beliefLayout;
    const actL = this.actionLayout;
    const pxL = this.processStateLayout;
    const mxL = this.modelStateLayout;
    const exL = this.exogLayout;

    let gProc: ProcessFn;
    let gMod: ModelFn;
    let fProc: ProcessFn | undefined;
    let fMod: ModelFn | undefined;

    if (this.vectorized) {
      gProc = this.observe as ProcessFn;
      gMod = this.expect as ModelFn;
      fProc = (this.processDynamics as ProcessFn | null) ?? undefined;
      fMod = (this.modelDynamics as ModelFn | null) ?? undefined;
    } else {
      const obsFn = this.observe as NamedProcessFn;
      const expFn = this.expect as NamedModelFn;
      gProc = (x, v, a, P, t) => {
        const res = obsFn(pxL.unpack(x), exL.unpack(v), actL.unpack(a), P, t);
        return res instanceof Float64Array ? res : obsL.pack(res);
      };
      gMod = (x, v, P, t) => {
        const res = expFn(mxL.unpack(x), belL.unpack(v), P, t);
        return res instanceof Float64Array ? res : obsL.pack(res);
      };
      if (this.processDynamics !== null) {
        const pd = this.processDynamics as NamedProcessFn;
        fProc = (x, v, a, P, t) => {
          const res = pd(pxL.unpack(x), exL.unpack(v), actL.unpack(a), P, t);
          return res instanceof Float64Array ? res : pxL.pack(res);
        };
      }
      if (this.modelDynamics !== null) {
        const md = this.modelDynamics as NamedModelFn;
        fMod = (x, v, P, t) => {
          const res = md(mxL.unpack(x), belL.unpack(v), P, t);
          return res instanceof Float64Array ? res : mxL.pack(res);
        };
      }
    }

    const xG0 = packInitial(pxL, this.initialProcessStates);
    const xM0 = packInitial(mxL, this.initialModelStates);
    const vM0 = packInitial(belL, this.initialBeliefs);
    const aG0 = packInitial(actL, this.initialActions);
    const vGTop = exL.zeros();

    const yProc0 =
      this.initialObservations !== undefined && this.initialObservations !== null
        ? packInitial(obsL, this.initialObservations)
        : gProc(xG0, vGTop, aG0, this.processParams, 0.0);
    const yMod0 =
      this.initialExpectedObservations !== undefined && this.initialExpectedObservations !== null
        ? packInitial(obsL, this.initialExpectedObservations)
        : gMod(xM0, vM0, this.modelParams, 0.0);

    if (
      this.restrictionMatrix !== null &&
      !this.options.spmCompatR &&
      (this.restrictionMatrix.rows !== obsL.size || this.restrictionMatrix.cols !== actL.size)
    ) {
      throw new Error(
        `restrictionMatrix shape (${this.restrictionMatrix.rows}, ${this.restrictionMatrix.cols}) does not match (observations=${obsL.size}, actions=${actL.size}).`,
      );
    }

    const C = asTimeSeriesMatrix(this.exogenousInput, exL.size, this.timesteps);
    const U = asTimeSeriesMatrix(this.causePriors, belL.size, this.timesteps);

    const g0: ProcessLevel = {
      g: gProc,
      ...(fProc !== undefined ? { f: fProc } : {}),
      x: xG0,
      v: yProc0,
      V: this.processObsPrecision,
      W: this.processStatePrecision,
      U: this.actionPrecision,
      ...(this.restrictionMatrix !== null ? { R: this.restrictionMatrix } : {}),
      aP: this.actionPriorPrecision,
      pE: this.processParams,
      ...(this._cfg.processGx !== undefined ? { gx: this._cfg.processGx } : {}),
      ...(this._cfg.processGv !== undefined ? { gv: this._cfg.processGv } : {}),
      ...(this._cfg.processGa !== undefined ? { ga: this._cfg.processGa } : {}),
      ...(this._cfg.processFx !== undefined ? { fx: this._cfg.processFx } : {}),
      ...(this._cfg.processFv !== undefined ? { fv: this._cfg.processFv } : {}),
      ...(this._cfg.processFa !== undefined ? { fa: this._cfg.processFa } : {}),
    };

    const g1: ProcessLevel = {
      a: aG0,
      v: vGTop,
      V: this.processCausePrecision,
    };

    const m0: ModelLevel = {
      g: gMod,
      ...(fMod !== undefined ? { f: fMod } : {}),
      x: xM0,
      v: yMod0,
      V: this.sensoryPrecision,
      W: this.statePrecision,
      pE: this.modelParams,
      ...(this.modelParamCov !== undefined ? { pC: this.modelParamCov } : {}),
      ...(this._cfg.modelGx !== undefined ? { gx: this._cfg.modelGx } : {}),
      ...(this._cfg.modelGv !== undefined ? { gv: this._cfg.modelGv } : {}),
      ...(this._cfg.modelGp !== undefined ? { gp: this._cfg.modelGp } : {}),
      ...(this._cfg.modelFx !== undefined ? { fx: this._cfg.modelFx } : {}),
      ...(this._cfg.modelFv !== undefined ? { fv: this._cfg.modelFv } : {}),
      ...(this._cfg.modelFp !== undefined ? { fp: this._cfg.modelFp } : {}),
    };

    const m1: ModelLevel = {
      v: vM0,
      V: this.priorPrecision,
    };

    return {
      M: [m0, m1],
      G: [g0, g1],
      C,
      U,
      options: this.options,
    };
  }

  solve(options: SolveOptions = {}): SimulationResult<ADEMResult> {
    const rng =
      options.rng ?? (options.seed !== undefined ? createRng(options.seed) : undefined);
    const prob = this.compile();
    const t0 = nowSeconds();
    const res = solveAdem(prob, {
      diff: options.diff ?? "finite_diff",
      rng,
      seed: options.seed,
    });
    const elapsedSec = nowSeconds() - t0;
    return this._unpackResult(res, elapsedSec);
  }

  private _unpackResult(res: ADEMResult, elapsedSec: number): SimulationResult<ADEMResult> {
    const nSteps = res.Y.cols;
    const pV0 = res.pU.v[0]!;
    const qV0 = res.qU.v[0]!;
    const qV1 = res.qU.v[1];
    const qA1 = res.qU.a[1];

    const observations: Record<string, FieldArray> =
      this.obsLayout.size > 0 && this.obsLayout.size === pV0.rows
        ? this.obsLayout.unpackTrajectory(pV0)
        : { y: pV0 };

    const expectedObservations: Record<string, FieldArray> =
      this.obsLayout.size > 0 && this.obsLayout.size === qV0.rows
        ? this.obsLayout.unpackTrajectory(qV0)
        : { y: qV0 };

    const beliefs: Record<string, FieldArray> =
      qV1 !== undefined && this.beliefLayout.size > 0 && this.beliefLayout.size === qV1.rows
        ? this.beliefLayout.unpackTrajectory(qV1)
        : { v1: qV1 ?? qV0 };

    const actions: Record<string, FieldArray> =
      qA1 !== undefined && this.actionLayout.size > 0 && this.actionLayout.size === qA1.rows
        ? this.actionLayout.unpackTrajectory(qA1)
        : { a: res.qU.a[res.qU.a.length - 1] ?? matZeros(0, nSteps) };

    const metadata: Record<string, unknown> = {
      name: this.name,
      elapsedSec,
      expectedObservations,
    };

    if (res.pU.x.length > 0 && res.pU.x[0]!.rows > 0) {
      metadata.processStates =
        this.processStateLayout.size === res.pU.x[0]!.rows
          ? this.processStateLayout.unpackTrajectory(res.pU.x[0]!)
          : { x: res.pU.x[0]! };
    }
    if (res.qU.x.length > 0 && res.qU.x[0]!.rows > 0) {
      metadata.modelStates =
        this.modelStateLayout.size === res.qU.x[0]!.rows
          ? this.modelStateLayout.unpackTrajectory(res.qU.x[0]!)
          : { x: res.qU.x[0]! };
    }

    const totalF = res.F.length > 0 ? res.F[res.F.length - 1]! : 0;
    const variational =
      res.J !== null ? res.J : new Float64Array(nSteps).fill(totalF);

    return createSimulationResult<ADEMResult>({
      paradigm: "continuous",
      timesteps: nSteps,
      observations,
      beliefs,
      actions,
      freeEnergy: {
        variational,
        total: totalF,
      },
      raw: res,
      metadata,
    });
  }
}

// ---------------------------------------------------------------------------
// Declarative ContinuousSystem DSL
// ---------------------------------------------------------------------------

export type StateScope = "shared" | "process" | "model";

export interface EvalContext<TParams = Record<string, unknown>> {
  readonly x: Record<string, UnpackedValue>;
  readonly v: Record<string, UnpackedValue>;
  /** Alias for `v` (beliefs in M or exogenous causes in G) */
  readonly b: Record<string, UnpackedValue>;
  readonly a: Record<string, UnpackedValue>;
  readonly params: TParams;
  readonly t: number;
  readonly derived: Record<string, unknown>;
}

export type ExprFn<TParams = Record<string, unknown>> =
  | ((ctx: EvalContext<TParams>) => PackableValue)
  | number;

export interface StateDecl<TParams = Record<string, unknown>> {
  readonly shape?: number | readonly number[];
  readonly scope?: StateScope;
  readonly initial?: ValueOrPrec;
  readonly processDynamics?: ExprFn<TParams> | null;
  readonly modelDynamics?: ExprFn<TParams> | null;
  readonly statePrecision?: ValueOrPrec;
  readonly description?: string;
}

export interface BeliefDecl {
  readonly shape?: number | readonly number[];
  readonly initial?: ValueOrPrec;
  readonly prior?: Signal | ValueOrPrec;
  readonly priorPrecision?: ValueOrPrec;
  readonly description?: string;
}

export interface ActionDecl {
  readonly shape?: number | readonly number[];
  readonly initial?: ValueOrPrec;
  readonly description?: string;
}

export interface ChannelDecl<TParams = Record<string, unknown>> {
  readonly shape?: number | readonly number[];
  readonly observe: ExprFn<TParams>;
  readonly expect: ExprFn<TParams>;
  readonly sensoryPrecision?: ValueOrPrec;
  readonly controlledBy?: string | Record<string, MatrixLike> | null;
  readonly actionPrecision?: ValueOrPrec | null;
  readonly gate?: string | readonly [string | null, string | null] | null;
  readonly gateClip?: readonly [number, number] | null;
  readonly description?: string;
}

export interface Regime<TParams = Record<string, unknown>> {
  readonly name: string;
  readonly description?: string;
  readonly sensoryPrecisions?: Record<string, ValueOrPrec>;
  readonly actionPrecisions?: Record<string, ValueOrPrec | null>;
  readonly priorPrecisions?: Record<string, ValueOrPrec>;
  readonly statePrecisions?: Record<string, ValueOrPrec>;
  readonly causePriors?: Record<string, Signal | ValueOrPrec>;
  readonly initialBeliefs?: Record<string, ValueOrPrec>;
  readonly initialStates?: Record<string, ValueOrPrec>;
  readonly exogenousOverrides?: Record<string, Signal | number>;
  readonly params?: Partial<TParams>;
}

export interface Intervention<TParams = Record<string, unknown>> {
  readonly name?: string;
  readonly description?: string;
  readonly sensoryPrecisions?: Record<string, ValueOrPrec>;
  readonly actionPrecisions?: Record<string, ValueOrPrec | null>;
  readonly priorPrecisions?: Record<string, ValueOrPrec>;
  readonly statePrecisions?: Record<string, ValueOrPrec>;
  readonly causePriors?: Record<string, Signal | ValueOrPrec>;
  readonly initialBeliefs?: Record<string, ValueOrPrec>;
  readonly initialStates?: Record<string, ValueOrPrec>;
  readonly initialProcessStates?: Record<string, ValueOrPrec>;
  readonly initialModelStates?: Record<string, ValueOrPrec>;
  readonly exogenousOverrides?: Record<string, Signal | number>;
  readonly params?: Partial<TParams>;
  readonly worldParams?: Partial<TParams>;
}

interface StateSpec<TParams> {
  readonly name: string;
  readonly shape: readonly number[];
  readonly scope: StateScope;
  readonly initial: ValueOrPrec;
  readonly processDynamics: ExprFn<TParams> | null;
  readonly modelDynamics: ExprFn<TParams> | null;
  readonly statePrecision: ValueOrPrec;
  readonly description: string;
}

interface BeliefSpec {
  readonly name: string;
  readonly shape: readonly number[];
  readonly initial: ValueOrPrec;
  readonly prior: Signal | ValueOrPrec;
  readonly priorPrecision: ValueOrPrec;
  readonly description: string;
}

interface ActionSpec {
  readonly name: string;
  readonly shape: readonly number[];
  readonly initial: ValueOrPrec;
  readonly description: string;
}

interface ChannelSpec<TParams> {
  readonly name: string;
  readonly shape: readonly number[];
  readonly observe: ExprFn<TParams>;
  readonly expect: ExprFn<TParams>;
  readonly sensoryPrecision: ValueOrPrec;
  readonly actionPrecision: ValueOrPrec | null;
  readonly controlledBy: string | Record<string, MatrixLike> | null;
  readonly gate: string | readonly [string | null, string | null] | null;
  readonly gateClip: readonly [number, number] | null;
  readonly description: string;
}

export interface ContinuousSystemOptions<TParams = Record<string, unknown>> {
  readonly population?: Population | null;
  readonly params?: TParams;
  readonly options?: ADEMOptions;
  readonly actionPriorPrecision?: number | LogPrec;
  readonly processObsPrecision?: number | LogPrec;
  readonly processStatePrecision?: number | LogPrec;
  readonly processCausePrecision?: number | LogPrec;
  readonly useRestrictionMatrix?: boolean;
  readonly order?: LayoutOrder;
}

export interface CompileSystemOptions<TParams = Record<string, unknown>> {
  readonly regime?: string | Regime<TParams> | null;
  readonly intervention?: Intervention<TParams> | null;
  readonly timesteps?: number;
  readonly options?: ADEMOptions;
  readonly name?: string;
}

function toPrecisionNum(v: number | LogPrec): number {
  return v instanceof LogPrec ? v.toPrecision() : v;
}

function mergeParams<T>(base: T, overrides: Partial<T> | undefined): T {
  if (overrides === undefined) return base;
  if (base !== null && typeof base === "object") {
    return { ...(base as Record<string, unknown>), ...(overrides as Record<string, unknown>) } as T;
  }
  return overrides as T;
}

function coerceOutput(raw: PackableValue, shape: readonly number[]): PackableValue {
  const sz = shapeSize(shape);
  if (shape.length === 0) {
    if (typeof raw === "number") return raw;
    if ("data" in raw) return raw.data[0]!;
    return raw[0]!;
  }
  if (typeof raw === "number") {
    return new Float64Array(sz).fill(raw);
  }
  return raw;
}

function evalExpr<TParams>(
  expr: ExprFn<TParams> | null,
  ctx: EvalContext<TParams>,
  shape: readonly number[],
): PackableValue {
  const raw = expr === null ? 0.0 : typeof expr === "function" ? expr(ctx) : expr;
  return coerceOutput(raw, shape);
}

function applyGate<TParams>(
  val: PackableValue,
  gateState: string | null,
  ctx: EvalContext<TParams>,
  gateClip: readonly [number, number] | null,
): PackableValue {
  if (gateState === null) return val;
  const gRaw = ctx.x[gateState];
  if (gRaw === undefined) {
    throw new Error(`Gate state "${gateState}" not found in EvalContext.x.`);
  }
  const clip = (x: number): number =>
    gateClip ? Math.min(Math.max(x, gateClip[0]), gateClip[1]) : x;

  if (typeof val === "number" && typeof gRaw === "number") {
    return clip(gRaw) * val;
  }
  const valArr =
    typeof val === "number"
      ? Float64Array.from([val])
      : "data" in val
        ? val.data
        : Float64Array.from(val);
  const gArr =
    typeof gRaw === "number"
      ? new Float64Array(valArr.length).fill(gRaw)
      : "data" in gRaw
        ? gRaw.data
        : gRaw;
  const out = new Float64Array(valArr.length);
  for (let i = 0; i < valArr.length; i++) {
    out[i] = clip(gArr[i % gArr.length]!) * valArr[i]!;
  }
  return out;
}

/**
 * Declarative continuous Active Inference system builder.
 * Compiles states, beliefs, actions, gated channels, exogenous signals, and regimes
 * cleanly into executable {@link ContinuousModel}s sharing identical physics closures.
 */
export class ContinuousSystem<TParams = Record<string, unknown>> {
  readonly name: string;
  readonly population: Population | null;
  readonly params: TParams;
  readonly options: ADEMOptions;
  readonly actionPriorPrecision: number;
  readonly processObsPrecision: number;
  readonly processStatePrecision: number;
  readonly processCausePrecision: number;
  readonly useRestrictionMatrix: boolean;
  readonly order: LayoutOrder;

  private readonly _exogenous = new Map<string, Signal>();
  private readonly _states = new Map<string, StateSpec<TParams>>();
  private readonly _beliefs = new Map<string, BeliefSpec>();
  private readonly _actions = new Map<string, ActionSpec>();
  private readonly _channels = new Map<string, ChannelSpec<TParams>>();
  private readonly _regimes = new Map<string, Regime<TParams>>();
  private readonly _processDerivers: Array<(ctx: EvalContext<TParams>) => Record<string, unknown>> = [];
  private readonly _modelDerivers: Array<(ctx: EvalContext<TParams>) => Record<string, unknown>> = [];

  private _cachedCallables?: {
    key: string;
    observe: NamedProcessFn;
    expect: NamedModelFn;
    fProc: NamedProcessFn | null;
    fMod: NamedModelFn | null;
  };

  constructor(name: string, options: ContinuousSystemOptions<TParams> = {}) {
    this.name = name;
    this.population = options.population ?? null;
    this.params = (options.params ?? ({} as TParams));
    this.options = options.options ?? { d: 1, n: 2, s: 1.0 };
    this.actionPriorPrecision = toPrecisionNum(options.actionPriorPrecision ?? logPrec(-3.0));
    this.processObsPrecision = toPrecisionNum(options.processObsPrecision ?? logPrec(16.0));
    this.processStatePrecision = toPrecisionNum(options.processStatePrecision ?? logPrec(16.0));
    this.processCausePrecision = toPrecisionNum(options.processCausePrecision ?? logPrec(16.0));
    this.useRestrictionMatrix = options.useRestrictionMatrix ?? true;
    this.order = options.order ?? "C";
  }

  exogenous(name: string, signal: Signal | number = 0.0): this {
    this._exogenous.set(name, asSignal(signal));
    return this;
  }

  deriveProcess(fn: (ctx: EvalContext<TParams>) => Record<string, unknown>): this {
    this._processDerivers.push(fn);
    return this;
  }

  deriveModel(fn: (ctx: EvalContext<TParams>) => Record<string, unknown>): this {
    this._modelDerivers.push(fn);
    return this;
  }

  state(name: string, decl: StateDecl<TParams> = {}): this {
    const scope: StateScope = decl.scope ?? "shared";
    const processDynamics = decl.processDynamics !== undefined ? decl.processDynamics : 0.0;
    const modelDynamics =
      decl.modelDynamics === undefined && scope === "shared"
        ? processDynamics
        : (decl.modelDynamics ?? null);
    this._states.set(name, {
      name,
      shape: normalizeShape(decl.shape),
      scope,
      initial: decl.initial ?? 0.0,
      processDynamics,
      modelDynamics,
      statePrecision: decl.statePrecision ?? logPrec(2.0),
      description: decl.description ?? "",
    });
    return this;
  }

  belief(name: string, decl: BeliefDecl = {}): this {
    this._beliefs.set(name, {
      name,
      shape: normalizeShape(decl.shape),
      initial: decl.initial ?? 0.0,
      prior: decl.prior ?? 0.0,
      priorPrecision: decl.priorPrecision ?? logPrec(-2.0),
      description: decl.description ?? "",
    });
    return this;
  }

  action(name: string, decl: ActionDecl = {}): this {
    this._actions.set(name, {
      name,
      shape: normalizeShape(decl.shape),
      initial: decl.initial ?? 0.0,
      description: decl.description ?? "",
    });
    return this;
  }

  channel(name: string, decl: ChannelDecl<TParams>): this {
    this._channels.set(name, {
      name,
      shape: normalizeShape(decl.shape),
      observe: decl.observe,
      expect: decl.expect,
      sensoryPrecision: decl.sensoryPrecision ?? logPrec(2.0),
      actionPrecision: decl.actionPrecision ?? null,
      controlledBy: decl.controlledBy ?? null,
      gate: decl.gate ?? null,
      gateClip: decl.gateClip === undefined ? [0.0, 1.2] : decl.gateClip,
      description: decl.description ?? "",
    });
    return this;
  }

  regime(reg: Regime<TParams>): this {
    this._regimes.set(reg.name, reg);
    return this;
  }

  get regimes(): Record<string, Regime<TParams>> {
    return Object.fromEntries(this._regimes.entries());
  }

  private _buildProcessCtx(
    x: Record<string, UnpackedValue>,
    v: Record<string, UnpackedValue>,
    a: Record<string, UnpackedValue>,
    P: unknown,
    t: number,
  ): EvalContext<TParams> {
    const derived: Record<string, unknown> = {};
    const ctx: EvalContext<TParams> = { x, v, b: v, a, params: P as TParams, t, derived };
    for (const fn of this._processDerivers) {
      Object.assign(derived, fn(ctx));
    }
    return ctx;
  }

  private _buildModelCtx(
    x: Record<string, UnpackedValue>,
    b: Record<string, UnpackedValue>,
    P: unknown,
    t: number,
  ): EvalContext<TParams> {
    const derived: Record<string, unknown> = {};
    const ctx: EvalContext<TParams> = { x, v: b, b, a: {}, params: P as TParams, t, derived };
    for (const fn of this._modelDerivers) {
      Object.assign(derived, fn(ctx));
    }
    return ctx;
  }

  private _getSharedCallables(
    procStates: readonly StateSpec<TParams>[],
    modStates: readonly StateSpec<TParams>[],
    channels: readonly ChannelSpec<TParams>[],
  ): {
    observe: NamedProcessFn;
    expect: NamedModelFn;
    fProc: NamedProcessFn | null;
    fMod: NamedModelFn | null;
  } {
    const key = [
      procStates.map((s) => s.name).join(","),
      modStates.map((s) => s.name).join(","),
      channels.map((c) => c.name).join(","),
    ].join("|");

    if (this._cachedCallables && this._cachedCallables.key === key) {
      return this._cachedCallables;
    }

    const resolveGate = (
      gate: string | readonly [string | null, string | null] | null,
    ): readonly [string | null, string | null] => {
      if (gate === null) return [null, null];
      if (typeof gate === "string") return [gate, gate];
      return [gate[0], gate[1]];
    };

    const observe: NamedProcessFn = (x, v, a, P, t) => {
      const ctx = this._buildProcessCtx(x, v, a, P, t);
      const out: Record<string, PackableValue> = {};
      for (const ch of channels) {
        const val = evalExpr(ch.observe, ctx, ch.shape);
        const [gProc] = resolveGate(ch.gate);
        out[ch.name] = applyGate(val, gProc, ctx, ch.gateClip);
      }
      return out;
    };

    const expect: NamedModelFn = (x, b, P, t) => {
      const ctx = this._buildModelCtx(x, b, P, t);
      const out: Record<string, PackableValue> = {};
      for (const ch of channels) {
        const val = evalExpr(ch.expect, ctx, ch.shape);
        const [, gMod] = resolveGate(ch.gate);
        out[ch.name] = applyGate(val, gMod, ctx, null);
      }
      return out;
    };

    const fProc: NamedProcessFn | null =
      procStates.length > 0
        ? (x, v, a, P, t) => {
            const ctx = this._buildProcessCtx(x, v, a, P, t);
            const out: Record<string, PackableValue> = {};
            for (const st of procStates) {
              out[st.name] = evalExpr(st.processDynamics, ctx, st.shape);
            }
            return out;
          }
        : null;

    const fMod: NamedModelFn | null =
      modStates.length > 0
        ? (x, b, P, t) => {
            const ctx = this._buildModelCtx(x, b, P, t);
            const out: Record<string, PackableValue> = {};
            for (const st of modStates) {
              out[st.name] = evalExpr(st.modelDynamics, ctx, st.shape);
            }
            return out;
          }
        : null;

    this._cachedCallables = { key, observe, expect, fProc, fMod };
    return this._cachedCallables;
  }

  compile(compileOpts: CompileSystemOptions<TParams> = {}): ContinuousModel {
    if (this._channels.size === 0) {
      throw new Error(`ContinuousSystem "${this.name}" has no observation channels declared.`);
    }
    if (this._beliefs.size === 0) {
      throw new Error(`ContinuousSystem "${this.name}" has no beliefs declared.`);
    }

    let regObj: Regime<TParams> | null = null;
    if (typeof compileOpts.regime === "string") {
      const found = this._regimes.get(compileOpts.regime);
      if (!found) {
        throw new Error(
          `Unknown regime "${compileOpts.regime}". Registered: [${[...this._regimes.keys()].join(", ")}].`,
        );
      }
      regObj = found;
    } else if (compileOpts.regime) {
      regObj = compileOpts.regime;
    }

    const intervention = compileOpts.intervention ?? null;
    const T = Math.trunc(compileOpts.timesteps ?? 48);
    const pop = this.population;

    const procStates = [...this._states.values()].filter(
      (s) => s.scope === "shared" || s.scope === "process",
    );
    const modStates = [...this._states.values()].filter(
      (s) => s.scope === "shared" || s.scope === "model",
    );
    const beliefs = [...this._beliefs.values()];
    const actions = [...this._actions.values()];
    const channels = [...this._channels.values()];

    const obsLayout = StateLayout.fromShapes(
      Object.fromEntries(channels.map((c) => [c.name, c.shape])),
      { order: this.order },
    );
    const belLayout = StateLayout.fromShapes(
      Object.fromEntries(beliefs.map((b) => [b.name, b.shape])),
      { order: this.order },
    );
    const actLayout = StateLayout.fromShapes(
      Object.fromEntries(actions.map((a) => [a.name, a.shape])),
      { order: this.order },
    );
    const pxLayout = StateLayout.fromShapes(
      Object.fromEntries(procStates.map((s) => [s.name, s.shape])),
      { order: this.order },
    );
    const mxLayout = StateLayout.fromShapes(
      Object.fromEntries(modStates.map((s) => [s.name, s.shape])),
      { order: this.order },
    );
    const exNames = this._exogenous.size > 0 ? [...this._exogenous.keys()] : ["_zero"];
    const exLayout = StateLayout.fromShapes(
      Object.fromEntries(exNames.map((k) => [k, [] as readonly number[]])),
      { order: this.order },
    );

    const { observe, expect, fProc, fMod } = this._getSharedCallables(
      procStates,
      modStates,
      channels,
    );

    // Parameters: regime applies identically to G and M; only intervention.worldParams splits G
    let sharedP = mergeParams(this.params, regObj?.params);
    sharedP = mergeParams(sharedP, intervention?.params);
    const procP = mergeParams(sharedP, intervention?.worldParams);
    const modP = sharedP;

    const layered = <V>(
      defVal: V,
      regMap: Record<string, V> | undefined,
      intMap: Record<string, V> | undefined,
      key: string,
    ): V => {
      let val = defVal;
      if (regMap && key in regMap) val = regMap[key]!;
      if (intMap && key in intMap) val = intMap[key]!;
      return val;
    };

    // Exogenous streams C: (nEx, T)
    const C = matZeros(exLayout.size, T);
    if (this._exogenous.size > 0) {
      let row = 0;
      for (const [exName, baseSig] of this._exogenous.entries()) {
        const sigSpec = layered<Signal | number>(
          baseSig,
          regObj?.exogenousOverrides,
          intervention?.exogenousOverrides,
          exName,
        );
        const samples = asSignal(sigSpec).evaluate(T);
        C.data.set(samples, row * T);
        row += 1;
      }
    }

    // Sensory & action precisions
    const sensDict: Record<string, PackableValue> = {};
    const actPrecDict: Record<string, PackableValue> = {};
    for (const ch of channels) {
      const sz = shapeSize(ch.shape);
      const sp = layered(
        ch.sensoryPrecision,
        regObj?.sensoryPrecisions,
        intervention?.sensoryPrecisions,
        ch.name,
      );
      const spVec = resolveVector(sp, sz, { population: pop });
      sensDict[ch.name] = ch.shape.length === 0 ? spVec[0]! : spVec;

      const ap = layered(
        ch.actionPrecision,
        regObj?.actionPrecisions,
        intervention?.actionPrecisions,
        ch.name,
      );
      const apVec = resolveVector(ap, sz, { population: pop, defaultValue: 0.0 });
      actPrecDict[ch.name] = ch.shape.length === 0 ? apVec[0]! : apVec;
    }
    const sensoryPrec = matDiag(obsLayout.pack(sensDict));
    const actionPrec = matDiag(obsLayout.pack(actPrecDict));

    // State transition precisions
    let statePrec: PrecisionInput = Math.exp(1.0);
    if (modStates.length > 0) {
      const stDict: Record<string, PackableValue> = {};
      for (const st of modStates) {
        const sz = shapeSize(st.shape);
        const wp = layered(
          st.statePrecision,
          regObj?.statePrecisions,
          intervention?.statePrecisions,
          st.name,
        );
        const wpVec = resolveVector(wp, sz, { population: pop });
        stDict[st.name] = st.shape.length === 0 ? wpVec[0]! : wpVec;
      }
      statePrec = matDiag(mxLayout.pack(stDict));
    }

    // Belief prior precisions (M[1].V) & time-varying cause priors U
    const prDict: Record<string, PackableValue> = {};
    const U = matZeros(belLayout.size, T);
    for (const bel of beliefs) {
      const sz = shapeSize(bel.shape);
      const pp = layered(
        bel.priorPrecision,
        regObj?.priorPrecisions,
        intervention?.priorPrecisions,
        bel.name,
      );
      const ppVec = resolveVector(pp, sz, { population: pop });
      prDict[bel.name] = bel.shape.length === 0 ? ppVec[0]! : ppVec;

      const uSpec = layered(
        bel.prior,
        regObj?.causePriors,
        intervention?.causePriors,
        bel.name,
      );
      const [r0] = belLayout.sliceOf(bel.name);
      if (uSpec instanceof Signal) {
        const sigVals = uSpec.evaluate(T);
        for (let k = 0; k < sz; k++) {
          U.data.set(sigVals, (r0 + k) * T);
        }
      } else {
        const vec = resolveVector(uSpec, sz, { population: pop });
        for (let k = 0; k < sz; k++) {
          const val = vec[k]!;
          const off = (r0 + k) * T;
          for (let t = 0; t < T; t++) U.data[off + t] = val;
        }
      }
    }
    const priorPrec = matDiag(belLayout.pack(prDict));

    // Initial conditions
    const initPx: Record<string, PackableValue> = {};
    for (const st of procStates) {
      const sz = shapeSize(st.shape);
      let val = layered(st.initial, regObj?.initialStates, intervention?.initialStates, st.name);
      if (intervention?.initialProcessStates && st.name in intervention.initialProcessStates) {
        val = intervention.initialProcessStates[st.name]!;
      }
      const vec = resolveVector(val, sz, { population: pop });
      initPx[st.name] = st.shape.length === 0 ? vec[0]! : vec;
    }

    const initMx: Record<string, PackableValue> = {};
    for (const st of modStates) {
      const sz = shapeSize(st.shape);
      let val = layered(st.initial, regObj?.initialStates, intervention?.initialStates, st.name);
      if (intervention?.initialModelStates && st.name in intervention.initialModelStates) {
        val = intervention.initialModelStates[st.name]!;
      }
      const vec = resolveVector(val, sz, { population: pop });
      initMx[st.name] = st.shape.length === 0 ? vec[0]! : vec;
    }

    const initBel: Record<string, PackableValue> = {};
    for (const bel of beliefs) {
      const sz = shapeSize(bel.shape);
      const val = layered(
        bel.initial,
        regObj?.initialBeliefs,
        intervention?.initialBeliefs,
        bel.name,
      );
      const vec = resolveVector(val, sz, { population: pop });
      initBel[bel.name] = bel.shape.length === 0 ? vec[0]! : vec;
    }

    const initAct: Record<string, PackableValue> = {};
    for (const act of actions) {
      const sz = shapeSize(act.shape);
      const vec = resolveVector(act.initial, sz, { population: pop });
      initAct[act.name] = act.shape.length === 0 ? vec[0]! : vec;
    }

    // Build decentralized action restriction matrix R
    let RMat: Matrix | null = null;
    if (this.useRestrictionMatrix && actions.length > 0) {
      const blocks: RestrictionBlockSpec[] = [];
      for (const ch of channels) {
        if (ch.controlledBy === null) continue;
        if (typeof ch.controlledBy === "string") {
          const actName = ch.controlledBy;
          const actSpec = this._actions.get(actName);
          if (!actSpec) {
            throw new Error(
              `Channel "${ch.name}" references unknown action "${actName}". Declared: [${[...this._actions.keys()].join(", ")}].`,
            );
          }
          const chSz = shapeSize(ch.shape);
          const actSz = shapeSize(actSpec.shape);
          const block =
            chSz === actSz
              ? matEye(chSz)
              : mat(chSz, actSz, new Float64Array(chSz * actSz).fill(1.0));
          blocks.push({ obs: ch.name, act: actName, block });
        } else {
          for (const [actName, block] of Object.entries(ch.controlledBy)) {
            blocks.push({ obs: ch.name, act: actName, block });
          }
        }
      }
      if (blocks.length > 0) {
        RMat = obsLayout.buildRestriction(actLayout, blocks);
      }
    }

    const modelName =
      compileOpts.name ??
      [this.name, regObj?.name, intervention?.name].filter(Boolean).join(":");

    return new ContinuousModel({
      name: modelName,
      timesteps: T,
      observations: obsLayout,
      processStates: procStates.length > 0 ? pxLayout : null,
      modelStates: modStates.length > 0 ? mxLayout : null,
      beliefs: belLayout,
      actions: actLayout,
      exogenousCauses: exLayout,
      observe,
      expect,
      processDynamics: fProc,
      modelDynamics: fMod,
      processParams: procP,
      modelParams: modP,
      initialProcessStates: procStates.length > 0 ? initPx : null,
      initialModelStates: modStates.length > 0 ? initMx : null,
      initialBeliefs: initBel,
      initialActions: initAct,
      exogenousInput: C,
      causePriors: U,
      sensoryPrecision: sensoryPrec,
      statePrecision: statePrec,
      priorPrecision: priorPrec,
      processObsPrecision: this.processObsPrecision,
      processStatePrecision: this.processStatePrecision,
      processCausePrecision: this.processCausePrecision,
      actionPrecision: actionPrec,
      actionPriorPrecision: this.actionPriorPrecision,
      restrictionMatrix: RMat,
      options: compileOpts.options ?? this.options,
      vectorized: false,
      order: this.order,
    });
  }

  describe(): Record<string, unknown> {
    return {
      name: this.name,
      population: this.population ? this.population.describe() : null,
      exogenous: Object.fromEntries(
        [...this._exogenous.entries()].map(([k, s]) => [k, s.describe()]),
      ),
      states: [...this._states.values()].map((s) => ({
        name: s.name,
        shape: [...s.shape],
        scope: s.scope,
        description: s.description,
      })),
      beliefs: [...this._beliefs.values()].map((b) => ({
        name: b.name,
        shape: [...b.shape],
        description: b.description,
      })),
      actions: [...this._actions.values()].map((a) => ({
        name: a.name,
        shape: [...a.shape],
        description: a.description,
      })),
      channels: [...this._channels.values()].map((c) => ({
        name: c.name,
        shape: [...c.shape],
        gate: c.gate,
        controlledBy:
          c.controlledBy === null || typeof c.controlledBy === "string"
            ? c.controlledBy
            : Object.keys(c.controlledBy),
        description: c.description,
      })),
      regimes: [...this._regimes.values()].map((r) => ({
        name: r.name,
        description: r.description ?? "",
      })),
    };
  }
}
