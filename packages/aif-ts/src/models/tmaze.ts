/**
 * Discrete Factorized POMDP Adapter (`DiscreteModel`) and Reference 3-Arm T-Maze
 * Epistemic Foraging Model (`buildTMazeModel`, port of `spm12/toolbox/DEM/DEM_demo_MDP_X.m`
 * and `python/src/aif/models/tmaze.py`).
 */

import {
  type ActiveInferenceAdapter,
  type FieldArray,
  MultiTrialResult,
  type SimulationResult,
  type SolveOptions,
  createRng,
  createSimulationResult,
} from "../core/types.js";
import { type Tensor, matEye } from "../math/linalg.js";
import { tensor, tensorClone, tensorFromNested } from "../math/tensors.js";
import {
  type Int2DInput,
  type MDPOptions,
  type MDPProblem,
  type MDPResult,
  type TensorInput,
  type VecInput,
  solveMdpVbX,
} from "../solvers/mdpVbX.js";

export interface FactorSpec {
  readonly name: string;
  readonly states: readonly string[];
  readonly actions: readonly string[];
}

export interface ModalitySpec {
  readonly name: string;
  readonly outcomes: readonly string[];
}

export interface DiscreteTrialOverride {
  readonly initialState?: Record<string, string | number> | readonly number[];
  readonly states?: Int2DInput;
  readonly outcomes?: Int2DInput;
  readonly actions?: Int2DInput;
}

export interface DiscreteModelOptions {
  readonly name?: string;
  readonly alpha?: number;
  readonly beta?: number;
  readonly zeta?: number;
  readonly eta?: number;
  readonly tau?: number;
  readonly chi?: number;
  readonly erp?: number;
  readonly nIter?: number;
}

function nowSeconds(): number {
  const perf = (globalThis as { performance?: { now(): number } }).performance;
  return perf !== undefined ? perf.now() * 1e-3 : Date.now() * 1e-3;
}

function resolveIndex(
  labels: readonly string[],
  value: string | number,
  kind: string,
  owner: string,
): number {
  if (typeof value === "number") {
    const idx = Math.trunc(value);
    if (idx < 0 || idx >= labels.length) {
      throw new RangeError(`${kind} index ${idx} out of range for "${owner}" (0..${labels.length - 1}).`);
    }
    return idx;
  }
  const idx = labels.indexOf(value);
  if (idx < 0) {
    throw new Error(`Unknown ${kind} "${value}" for "${owner}"; expected one of [${labels.join(", ")}].`);
  }
  return idx;
}

function cloneTensorInput(input: TensorInput): Tensor {
  if (typeof input === "object" && input !== null && "shape" in input && "data" in input) {
    return tensorClone(input as Tensor);
  }
  if (typeof input === "object" && input !== null && "rows" in input && "cols" in input) {
    const m = input as { rows: number; cols: number; data: Float64Array };
    return { shape: [m.rows, m.cols], data: new Float64Array(m.data) };
  }
  if (input instanceof Float64Array) {
    return { shape: [input.length], data: new Float64Array(input) };
  }
  return tensorFromNested(input);
}

/**
 * Declarative factorized POMDP builder compiling to `MDPProblem`(s) and unpacking
 * named {@link SimulationResult} / {@link MultiTrialResult} outputs via `solveMdpVbX`.
 */
export class DiscreteModel
  implements
    ActiveInferenceAdapter<
      MDPProblem | MDPProblem[],
      SimulationResult<MDPResult> | MultiTrialResult
    >
{
  readonly paradigm = "discrete" as const;
  readonly name: string;
  readonly alpha: number;
  readonly beta: number;
  readonly zeta: number;
  readonly eta: number;
  readonly tau: number;
  readonly chi: number;
  readonly erp: number;
  readonly nIter: number;

  private readonly _factors: FactorSpec[] = [];
  private readonly _factorIdx = new Map<string, number>();
  private readonly _modalities: ModalitySpec[] = [];
  private readonly _modalityIdx = new Map<string, number>();

  private readonly _A = new Map<string, Tensor>();
  private readonly _a = new Map<string, Tensor>();
  private readonly _B = new Map<string, Tensor>();
  private readonly _b = new Map<string, Tensor>();
  private readonly _C = new Map<string, Tensor>();
  private readonly _c = new Map<string, Tensor>();
  private readonly _D = new Map<string, Float64Array>();
  private readonly _d = new Map<string, Float64Array>();
  private _E: Float64Array | null = null;
  private _e: Float64Array | null = null;
  private _V: number[][][] | null = null;
  private _T: number | undefined;
  private _s: Int2DInput | undefined;
  private _o: Int2DInput | undefined;
  private _u: Int2DInput | undefined;
  private _trialOverrides: DiscreteTrialOverride[] | null = null;

  constructor(options: DiscreteModelOptions = {}) {
    this.name = options.name ?? "discrete_model";
    this.alpha = options.alpha ?? 512.0;
    this.beta = options.beta ?? 1.0;
    this.zeta = options.zeta ?? 3.0;
    this.eta = options.eta ?? 1.0;
    this.tau = options.tau ?? 4.0;
    this.chi = options.chi ?? 1.0 / 64.0;
    this.erp = options.erp ?? 4.0;
    this.nIter = options.nIter ?? 16;
  }

  get factors(): readonly FactorSpec[] {
    return this._factors;
  }

  get modalities(): readonly ModalitySpec[] {
    return this._modalities;
  }

  addFactor(name: string, states: readonly string[], actions: readonly string[] = ["stay"]): this {
    if (this._factorIdx.has(name)) {
      throw new Error(`Duplicate hidden state factor: "${name}".`);
    }
    this._factorIdx.set(name, this._factors.length);
    this._factors.push({ name, states: [...states], actions: [...actions] });
    return this;
  }

  addModality(name: string, outcomes: readonly string[]): this {
    if (this._modalityIdx.has(name)) {
      throw new Error(`Duplicate outcome modality: "${name}".`);
    }
    this._modalityIdx.set(name, this._modalities.length);
    this._modalities.push({ name, outcomes: [...outcomes] });
    return this;
  }

  setLikelihood(modality: string, A: TensorInput, concentration?: TensorInput): this {
    const idx = this._modalityIdx.get(modality);
    if (idx === undefined) throw new Error(`Unknown modality "${modality}".`);
    const spec = this._modalities[idx]!;
    const expected = [spec.outcomes.length, ...this._factors.map((f) => f.states.length)];
    const arr = cloneTensorInput(A);
    if (
      arr.shape.length !== expected.length ||
      arr.shape.some((d, i) => d !== expected[i])
    ) {
      throw new Error(
        `Likelihood A["${modality}"] has shape (${arr.shape.join(", ")}), expected (${expected.join(", ")}).`,
      );
    }
    this._A.set(modality, arr);
    if (concentration !== undefined) {
      this._a.set(modality, cloneTensorInput(concentration));
    }
    return this;
  }

  setTransition(factor: string, B: TensorInput, concentration?: TensorInput): this {
    const idx = this._factorIdx.get(factor);
    if (idx === undefined) throw new Error(`Unknown factor "${factor}".`);
    const spec = this._factors[idx]!;
    let arr = cloneTensorInput(B);
    if (arr.shape.length === 2 && spec.actions.length === 1) {
      arr = { shape: [arr.shape[0]!, arr.shape[1]!, 1], data: arr.data };
    }
    const expected = [spec.states.length, spec.states.length, spec.actions.length];
    if (
      arr.shape.length !== expected.length ||
      arr.shape.some((d, i) => d !== expected[i])
    ) {
      throw new Error(
        `Transition B["${factor}"] has shape (${arr.shape.join(", ")}), expected (${expected.join(", ")}).`,
      );
    }
    this._B.set(factor, arr);
    if (concentration !== undefined) {
      this._b.set(factor, cloneTensorInput(concentration));
    }
    return this;
  }

  setPreferences(modality: string, C: TensorInput, concentration?: TensorInput): this {
    const idx = this._modalityIdx.get(modality);
    if (idx === undefined) throw new Error(`Unknown modality "${modality}".`);
    const spec = this._modalities[idx]!;
    const arr = cloneTensorInput(C);
    if (arr.shape[0] !== spec.outcomes.length) {
      throw new Error(
        `Preferences C["${modality}"] leading dim ${arr.shape[0]} != ${spec.outcomes.length}.`,
      );
    }
    this._C.set(modality, arr);
    if (concentration !== undefined) {
      this._c.set(modality, cloneTensorInput(concentration));
    }
    return this;
  }

  setPrior(
    factor: string,
    options: { readonly D?: VecInput; readonly concentration?: VecInput },
  ): this {
    const idx = this._factorIdx.get(factor);
    if (idx === undefined) throw new Error(`Unknown factor "${factor}".`);
    const spec = this._factors[idx]!;
    if (options.D !== undefined) {
      const vec = Float64Array.from(options.D);
      if (vec.length !== spec.states.length) {
        throw new Error(`Prior D["${factor}"] size ${vec.length} != ${spec.states.length}.`);
      }
      this._D.set(factor, vec);
    }
    if (options.concentration !== undefined) {
      const vec = Float64Array.from(options.concentration);
      if (vec.length !== spec.states.length) {
        throw new Error(
          `Concentration d["${factor}"] size ${vec.length} != ${spec.states.length}.`,
        );
      }
      this._d.set(factor, vec);
    }
    return this;
  }

  setPolicyPrior(options: { readonly E?: VecInput; readonly concentration?: VecInput }): this {
    if (options.E !== undefined) this._E = Float64Array.from(options.E);
    if (options.concentration !== undefined) this._e = Float64Array.from(options.concentration);
    return this;
  }

  setPolicies(
    policies: readonly Record<string, readonly (string | number)[]>[],
    horizon?: number,
  ): this {
    if (policies.length === 0) {
      throw new Error("setPolicies requires at least one policy.");
    }
    const firstSeq = Object.values(policies[0]!)[0];
    if (!firstSeq) {
      throw new Error("Policy specification must map at least one factor to an action sequence.");
    }
    const nMoves = firstSeq.length;
    const Np = policies.length;
    const Nf = this._factors.length;

    const V: number[][][] = Array.from({ length: nMoves }, () =>
      Array.from({ length: Np }, () => new Array<number>(Nf).fill(0)),
    );

    for (let p = 0; p < Np; p++) {
      const pol = policies[p]!;
      for (let f = 0; f < Nf; f++) {
        const fspec = this._factors[f]!;
        if (fspec.name in pol) {
          const seq = pol[fspec.name]!;
          if (seq.length !== nMoves) {
            throw new Error(
              `Policy ${p} factor "${fspec.name}" length ${seq.length} != ${nMoves}.`,
            );
          }
          for (let mv = 0; mv < nMoves; mv++) {
            V[mv]![p]![f] = resolveIndex(fspec.actions, seq[mv]!, "action", fspec.name);
          }
        } else if (fspec.actions.length === 1) {
          for (let mv = 0; mv < nMoves; mv++) V[mv]![p]![f] = 0;
        } else {
          throw new Error(
            `Policy ${p} missing action sequence for controllable factor "${fspec.name}".`,
          );
        }
      }
    }

    this._V = V;
    if (horizon !== undefined) this._T = Math.trunc(horizon);
    return this;
  }

  setInitialState(state: Record<string, string | number> | readonly number[]): this {
    this._s = this._encodeInitialState(state);
    return this;
  }

  withTrials(trials: readonly DiscreteTrialOverride[]): this {
    this._trialOverrides = trials.map((tr) => ({ ...tr }));
    return this;
  }

  private _encodeInitialState(
    state: Record<string, string | number> | readonly number[],
  ): number[] {
    if (Array.isArray(state)) {
      return state.map((v) => Math.trunc(v));
    }
    const rec = state as Record<string, string | number>;
    return this._factors.map((f) =>
      resolveIndex(f.states, rec[f.name]!, "state", f.name),
    );
  }

  private _compileOne(override?: DiscreteTrialOverride): MDPProblem {
    const ov = override ?? {};
    const A = this._modalities.map((m) => tensorClone(this._A.get(m.name)!));
    const B = this._factors.map((f) => tensorClone(this._B.get(f.name)!));
    const C =
      this._C.size > 0
        ? this._modalities.map((m) => tensorClone(this._C.get(m.name)!))
        : undefined;
    const D =
      this._D.size > 0
        ? this._factors.map((f) =>
            this._D.has(f.name)
              ? new Float64Array(this._D.get(f.name)!)
              : new Float64Array(f.states.length).fill(1.0),
          )
        : undefined;
    const a =
      this._a.size > 0
        ? this._modalities.map((m) => tensorClone(this._a.get(m.name)!))
        : undefined;
    const b =
      this._b.size > 0
        ? this._factors.map((f) => tensorClone(this._b.get(f.name)!))
        : undefined;
    const c =
      this._c.size > 0
        ? this._modalities.map((m) => tensorClone(this._c.get(m.name)!))
        : undefined;
    const d =
      this._d.size > 0
        ? this._factors.map((f) => new Float64Array(this._d.get(f.name)!))
        : undefined;

    let s = this._s;
    if (ov.initialState !== undefined) {
      s = this._encodeInitialState(ov.initialState);
    }
    if (ov.states !== undefined) {
      s = ov.states;
    }
    const o = ov.outcomes !== undefined ? ov.outcomes : this._o;
    const u = ov.actions !== undefined ? ov.actions : this._u;

    return {
      A,
      B,
      ...(C !== undefined ? { C } : {}),
      ...(D !== undefined ? { D } : {}),
      ...(this._E !== null ? { E: new Float64Array(this._E) } : {}),
      ...(this._V !== null ? { V: this._V } : {}),
      ...(this._T !== undefined ? { T: this._T } : {}),
      ...(a !== undefined ? { a } : {}),
      ...(b !== undefined ? { b } : {}),
      ...(c !== undefined ? { c } : {}),
      ...(d !== undefined ? { d } : {}),
      ...(this._e !== null ? { e: new Float64Array(this._e) } : {}),
      ...(s !== undefined ? { s } : {}),
      ...(o !== undefined ? { o } : {}),
      ...(u !== undefined ? { u } : {}),
      alpha: this.alpha,
      beta: this.beta,
      zeta: this.zeta,
      eta: this.eta,
      tau: this.tau,
      chi: this.chi,
      erp: this.erp,
      nIter: this.nIter,
    };
  }

  compile(): MDPProblem | MDPProblem[] {
    if (this._factors.length === 0 || this._modalities.length === 0) {
      throw new Error("DiscreteModel must define at least one factor and one modality.");
    }
    for (const mod of this._modalities) {
      if (!this._A.has(mod.name)) {
        throw new Error(`Missing likelihood A for modality "${mod.name}".`);
      }
    }
    for (const fac of this._factors) {
      if (!this._B.has(fac.name)) {
        throw new Error(`Missing transition B for factor "${fac.name}".`);
      }
    }
    if (this._trialOverrides !== null) {
      return this._trialOverrides.map((ov) => this._compileOne(ov));
    }
    return this._compileOne();
  }

  private _unpackOne(res: MDPResult, elapsedSec: number): SimulationResult<MDPResult> {
    const observations: Record<string, FieldArray> = {};
    const observationLabels: Record<string, string[]> = {};
    for (let g = 0; g < this._modalities.length; g++) {
      const mod = this._modalities[g]!;
      const row = new Int32Array(res.o.cols);
      const labels: string[] = [];
      for (let t = 0; t < res.o.cols; t++) {
        const idx = res.o.data[g * res.o.cols + t]!;
        row[t] = idx;
        labels.push(mod.outcomes[idx] ?? String(idx));
      }
      observations[mod.name] = row;
      observationLabels[mod.name] = labels;
    }

    const beliefs: Record<string, FieldArray> = {};
    const actions: Record<string, FieldArray> = {};
    const actionLabels: Record<string, string[]> = {};
    const trueStates: Record<string, Int32Array> = {};

    for (let f = 0; f < this._factors.length; f++) {
      const fac = this._factors[f]!;
      beliefs[fac.name] = res.X[f]!;

      const aRow = new Int32Array(res.u.cols);
      const aLabels: string[] = [];
      for (let t = 0; t < res.u.cols; t++) {
        const idx = res.u.data[f * res.u.cols + t]!;
        aRow[t] = idx;
        aLabels.push(fac.actions[idx] ?? String(idx));
      }
      actions[fac.name] = aRow;
      actionLabels[fac.name] = aLabels;

      const sRow = new Int32Array(res.s.cols);
      for (let t = 0; t < res.s.cols; t++) {
        sRow[t] = res.s.data[f * res.s.cols + t]!;
      }
      trueStates[fac.name] = sRow;
    }

    let totalH = 0;
    for (let i = 0; i < res.H.length; i++) totalH += res.H[i]!;

    const metadata: Record<string, unknown> = {
      name: this.name,
      elapsedSec,
      observationLabels,
      actionLabels,
      trueStates,
      policyPosteriors: res.R,
      actionProbs: res.P,
      precision: res.w,
      dopamine: res.dn,
    };

    if (res.d !== undefined) {
      metadata.learnedD = Object.fromEntries(
        this._factors.map((f, idx) => [f.name, res.d![idx]!]),
      );
    }
    if (res.a !== undefined) {
      metadata.learnedA = Object.fromEntries(
        this._modalities.map((m, idx) => [m.name, res.a![idx]!]),
      );
    }
    if (res.b !== undefined) {
      metadata.learnedB = Object.fromEntries(
        this._factors.map((f, idx) => [f.name, res.b![idx]!]),
      );
    }

    return createSimulationResult<MDPResult>({
      paradigm: "discrete",
      timesteps: res.T,
      observations,
      beliefs,
      actions,
      freeEnergy: {
        variational: res.H,
        total: totalH,
        expectedByPolicy: res.G,
        variationalByPolicy: res.F,
      },
      raw: res,
      metadata,
    });
  }

  solve(
    options: SolveOptions & { readonly mdpOptions?: MDPOptions } = {},
  ): SimulationResult<MDPResult> | MultiTrialResult {
    const rng =
      options.rng ?? (options.seed !== undefined ? createRng(options.seed) : undefined);
    const compiled = this.compile();
    const t0 = nowSeconds();
    if (Array.isArray(compiled)) {
      const rawList = solveMdpVbX(compiled, {
        options: options.mdpOptions,
        rng,
        seed: options.seed,
      });
      const elapsed = nowSeconds() - t0;
      const perTrial = elapsed / Math.max(rawList.length, 1);
      return new MultiTrialResult(rawList.map((r) => this._unpackOne(r, perTrial)));
    }
    const raw = solveMdpVbX(compiled, {
      options: options.mdpOptions,
      rng,
      seed: options.seed,
    });
    return this._unpackOne(raw, nowSeconds() - t0);
  }
}

// ===========================================================================
// Reference 3-Arm T-Maze Epistemic Foraging Model (DEM_demo_MDP_X.m)
// ===========================================================================

export interface BuildTMazeOptions {
  readonly nTrials?: number;
  readonly rewardProb?: number;
  readonly utility?: number;
  readonly tau?: number;
  readonly contextRightTrials?: readonly number[];
  readonly trialOverrides?: readonly DiscreteTrialOverride[];
}

/**
 * Build the canonical 3-arm T-Maze epistemic foraging POMDP matching
 * `spm12/toolbox/DEM/DEM_demo_MDP_X.m` and `packages/aif-ts/fixtures/tmaze_mdp.json`.
 */
export function buildTMazeModel(options: BuildTMazeOptions = {}): DiscreteModel {
  const nTrials = options.nTrials ?? 32;
  const a = options.rewardProb ?? 0.98;
  const b = 1.0 - a;
  const utility = options.utility ?? 6.0;
  const tau = options.tau ?? 12.0;
  const contextRightTrials = options.contextRightTrials ?? [0, 2];

  const m = new DiscreteModel({ name: "tmaze", tau });
  m.addFactor("position", ["start", "left", "right", "cue"], [
    "go_start",
    "go_left",
    "go_right",
    "go_cue",
  ]);
  m.addFactor("context", ["reward_left", "reward_right"], ["stay"]);

  m.addModality("exteroceptive", ["start", "left", "right", "cue_left", "cue_right"]);
  m.addModality("interoceptive", ["neutral", "positive", "negative"]);

  // A_ext: shape (5, 4, 2)
  const aExt = tensor([5, 4, 2]);
  const setA = (t: Tensor, o: number, p: number, c: number, val: number) => {
    t.data[(o * 4 + p) * 2 + c] = val;
  };
  // ctx = 0 (reward_left): start->0, left->1, right->2, cue->3 (cue_left)
  setA(aExt, 0, 0, 0, 1);
  setA(aExt, 1, 1, 0, 1);
  setA(aExt, 2, 2, 0, 1);
  setA(aExt, 3, 3, 0, 1);
  // ctx = 1 (reward_right): start->0, left->1, right->2, cue->4 (cue_right)
  setA(aExt, 0, 0, 1, 1);
  setA(aExt, 1, 1, 1, 1);
  setA(aExt, 2, 2, 1, 1);
  setA(aExt, 4, 3, 1, 1);

  // A_int: shape (3, 4, 2)
  const aInt = tensor([3, 4, 2]);
  // ctx = 0 (reward_left)
  setA(aInt, 0, 0, 0, 1);
  setA(aInt, 0, 3, 0, 1);
  setA(aInt, 1, 1, 0, a);
  setA(aInt, 2, 1, 0, b);
  setA(aInt, 1, 2, 0, b);
  setA(aInt, 2, 2, 0, a);
  // ctx = 1 (reward_right)
  setA(aInt, 0, 0, 1, 1);
  setA(aInt, 0, 3, 1, 1);
  setA(aInt, 1, 1, 1, b);
  setA(aInt, 2, 1, 1, a);
  setA(aInt, 1, 2, 1, a);
  setA(aInt, 2, 2, 1, b);

  m.setLikelihood("exteroceptive", aExt);
  m.setLikelihood("interoceptive", aInt);

  // B_pos: shape (4, 4, 4), absorbing upper arms left=1, right=2 once entered
  const bPos = tensor([4, 4, 4]);
  const bSlices = [
    // action 0: go_start
    [
      [1, 0, 0, 1],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 0],
    ],
    // action 1: go_left
    [
      [0, 0, 0, 0],
      [1, 1, 0, 1],
      [0, 0, 1, 0],
      [0, 0, 0, 0],
    ],
    // action 2: go_right
    [
      [0, 0, 0, 0],
      [0, 1, 0, 0],
      [1, 0, 1, 1],
      [0, 0, 0, 0],
    ],
    // action 3: go_cue
    [
      [0, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [1, 0, 0, 1],
    ],
  ];
  for (let u = 0; u < 4; u++) {
    const sl = bSlices[u]!;
    for (let sNext = 0; sNext < 4; sNext++) {
      for (let sCurr = 0; sCurr < 4; sCurr++) {
        bPos.data[(sNext * 4 + sCurr) * 4 + u] = sl[sNext]![sCurr]!;
      }
    }
  }
  m.setTransition("position", bPos);
  m.setTransition("context", matEye(2));

  // Preferences C
  m.setPreferences("exteroceptive", [
    [-1, -1, -1],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ]);
  m.setPreferences("interoceptive", [
    [0, 0, 0],
    [utility, utility, utility],
    [-utility, -utility, -utility],
  ]);

  // Dirichlet initial state concentration priors d
  m.setPrior("position", { concentration: [128.0, 1.0, 1.0, 1.0] });
  m.setPrior("context", { concentration: [2.0, 2.0] });

  // 10 allowable 2-step policies matching DEM_demo_MDP_X.m
  m.setPolicies([
    { position: ["go_start", "go_start"] },
    { position: ["go_start", "go_left"] },
    { position: ["go_start", "go_right"] },
    { position: ["go_start", "go_cue"] },
    { position: ["go_left", "go_left"] },
    { position: ["go_right", "go_right"] },
    { position: ["go_cue", "go_start"] },
    { position: ["go_cue", "go_left"] },
    { position: ["go_cue", "go_right"] },
    { position: ["go_cue", "go_cue"] },
  ]);

  m.setInitialState({ position: "start", context: "reward_left" });

  if (options.trialOverrides !== undefined) {
    m.withTrials(options.trialOverrides);
  } else if (nTrials > 1) {
    const rightSet = new Set(contextRightTrials);
    const trials: DiscreteTrialOverride[] = [];
    for (let k = 0; k < nTrials; k++) {
      trials.push({
        initialState: {
          position: "start",
          context: rightSet.has(k) ? "reward_right" : "reward_left",
        },
      });
    }
    m.withTrials(trials);
  }

  return m;
}
