/**
 * Real-time continuous Variational Free Energy stepper for 60fps multi-agent
 * active inference simulations (e.g. Spirit Realm and composable VFE models).
 *
 * Unlike batch generalized filtering (`solveAdem`), `VariationalStepper` operates
 * step-by-step on pre-allocated `Float64Array` buffers with adaptive substepping,
 * exact Fisher natural-gradient logit updates, and generalized-coordinates (2nd-order)
 * spatial/velocity integration.
 */

import { type Rng, createRng, randn } from "../core/types.js";
import { clamp, sigmoid } from "../math/kalman.js";
import { type Matrix, matZeros, vecNorm } from "../math/linalg.js";

export type EnergyAndGradFn = (
  state: Float64Array,
  t: number,
  outGrad: Float64Array,
) => number;

export interface VariationalStepperConfig {
  /** Maximum substep size before splitting `dt` uniformly (default: `0.025`). */
  readonly maxSubstepDt?: number;
  /** Integration scheme: `"euler"` (fast 60fps) or `"midpoint"` (2nd-order RK2). */
  readonly integrator?: "euler" | "midpoint";
  /** Scalar or per-coordinate mobility / descent rate multiplier (default: `1.0`). */
  readonly mobility?: number | Float64Array;
  /** Optional scalar or per-coordinate max |dq_i| step clamp per substep. */
  readonly maxStep?: number | Float64Array;
  /** Optional coordinate bounds applied after each substep. */
  readonly bounds?: {
    readonly min?: number | Float64Array;
    readonly max?: number | Float64Array;
  };
  /** Optional zero-mean Gaussian diffusion std `sigma` (scaled by `sqrt(h)`). */
  readonly noiseStd?: number | Float64Array;
  /** Deterministic PRNG seed for noise (default: `0`). */
  readonly seed?: number;
  /** Optional explicit RNG override. */
  readonly rng?: Rng;
}

export interface StepDiagnostics {
  readonly t: number;
  readonly substeps: number;
  readonly freeEnergyBefore: number;
  readonly freeEnergyAfter: number;
  readonly deltaF: number;
  readonly gradNorm: number;
}

export interface VariationalTrajectory {
  /** `(dim, steps + 1)` state trajectory matrix (column 0 = initial state). */
  readonly states: Matrix;
  /** `(steps + 1,)` scalar free energy at each recorded time. */
  readonly freeEnergy: Float64Array;
  /** `(steps + 1,)` Euclidean gradient norm at each recorded time. */
  readonly gradNorms: Float64Array;
  /** `(steps + 1,)` simulation timestamps. */
  readonly times: Float64Array;
  /** Copy of final state vector. */
  readonly finalState: Float64Array;
}

function coeffAt(val: number | Float64Array | undefined, i: number, fallback: number): number {
  if (val === undefined) return fallback;
  return typeof val === "number" ? val : val[i];
}

/**
 * Exact Fisher natural-gradient update for Bernoulli posterior probabilities `w = sigmoid(ell)`.
 *
 * Since `dF/dell = w(1-w) * dF/dw` and the Bernoulli Fisher information is `I(ell) = w(1-w)`,
 * the exact natural gradient divides out `w(1-w)` to give:
 *   `dell/dt = -rate * dF/dw`
 *
 * Updates `logits` and `probs` in place (zero allocations).
 */
export function naturalLogitStep(
  logits: Float64Array,
  probs: Float64Array,
  dFdW: ArrayLike<number>,
  rate: number,
  dt: number,
  logitMin = -6.0,
  logitMax = 6.0,
): void {
  const n = logits.length;
  for (let i = 0; i < n; i++) {
    const nextEll = clamp(logits[i] - dt * rate * dFdW[i], logitMin, logitMax);
    logits[i] = nextEll;
    probs[i] = sigmoid(nextEll);
  }
}

export interface SecondOrderStepOptions {
  readonly mobilityX?: number;
  readonly mobilityV?: number;
  readonly maxAccel?: number;
  readonly maxSpeed?: number;
  readonly noiseStd?: number;
  readonly rng?: Rng;
}

/**
 * Generalized-coordinates (2nd-order) spatial/velocity variational descent:
 *   `dv/dt = -mobilityX * grad_x F - mobilityV * grad_v F + noise`
 *   `dx/dt = v`
 *
 * Operates in-place on flat `pos` and `vel` vectors grouped in blocks of `dim` (default 2D).
 */
export function secondOrderStep(
  pos: Float64Array,
  vel: Float64Array,
  dFdx: ArrayLike<number>,
  dFdv: ArrayLike<number>,
  dt: number,
  options: SecondOrderStepOptions = {},
  dim = 2,
): void {
  const mobX = options.mobilityX ?? 1.0;
  const mobV = options.mobilityV ?? 1.0;
  const maxAccel = options.maxAccel ?? Infinity;
  const maxSpeed = options.maxSpeed ?? Infinity;
  const noiseStd = options.noiseStd ?? 0.0;
  const rng = options.rng;
  const sqrtDt = Math.sqrt(Math.max(dt, 0));

  const nEntities = Math.floor(pos.length / dim);
  const acc = new Float64Array(dim);
  for (let e = 0; e < nEntities; e++) {
    const base = e * dim;
    let aNorm2 = 0;
    for (let d = 0; d < dim; d++) {
      let ad = -mobX * dFdx[base + d] - mobV * dFdv[base + d];
      if (noiseStd > 0 && rng !== undefined) {
        ad += (noiseStd * randn(rng)) / Math.max(sqrtDt, 1e-6);
      }
      acc[d] = ad;
      aNorm2 += ad * ad;
    }
    const aNorm = Math.sqrt(aNorm2);
    if (aNorm > maxAccel && aNorm > 0) {
      const scale = maxAccel / aNorm;
      for (let d = 0; d < dim; d++) acc[d] *= scale;
    }

    let vNorm2 = 0;
    for (let d = 0; d < dim; d++) {
      const vn = vel[base + d] + dt * acc[d];
      vel[base + d] = vn;
      vNorm2 += vn * vn;
    }
    const vNorm = Math.sqrt(vNorm2);
    if (vNorm > maxSpeed && vNorm > 0) {
      const scale = maxSpeed / vNorm;
      for (let d = 0; d < dim; d++) vel[base + d] *= scale;
    }
    for (let d = 0; d < dim; d++) {
      pos[base + d] += dt * vel[base + d];
    }
  }
}

/**
 * Reusable real-time Variational Free Energy gradient-flow integrator.
 */
export class VariationalStepper {
  public readonly config: VariationalStepperConfig;
  public t = 0;
  public stepCount = 0;

  private readonly rng: Rng;
  private gradBuf = new Float64Array(0);
  private midStateBuf = new Float64Array(0);
  private midGradBuf = new Float64Array(0);

  constructor(config: VariationalStepperConfig = {}) {
    this.config = config;
    this.rng = config.rng ?? createRng(config.seed ?? 0);
  }

  public resetTime(t0 = 0): void {
    this.t = t0;
    this.stepCount = 0;
  }

  private ensureBuffers(dim: number): void {
    if (this.gradBuf.length !== dim) {
      this.gradBuf = new Float64Array(dim);
      this.midStateBuf = new Float64Array(dim);
      this.midGradBuf = new Float64Array(dim);
    }
  }

  private applyBounds(state: Float64Array): void {
    const bounds = this.config.bounds;
    if (bounds === undefined) return;
    for (let i = 0; i < state.length; i++) {
      let v = state[i];
      if (bounds.min !== undefined) {
        const lo = coeffAt(bounds.min, i, -Infinity);
        if (v < lo) v = lo;
      }
      if (bounds.max !== undefined) {
        const hi = coeffAt(bounds.max, i, Infinity);
        if (v > hi) v = hi;
      }
      state[i] = v;
    }
  }

  /**
   * Advance `state` in-place by `dt` seconds via adaptive-substepped variational descent.
   */
  public step(state: Float64Array, dt: number, evalEnergyAndGrad: EnergyAndGradFn): StepDiagnostics {
    const dim = state.length;
    this.ensureBuffers(dim);

    const maxSubDt = this.config.maxSubstepDt ?? 0.025;
    const substeps = dt > maxSubDt ? Math.ceil(dt / maxSubDt) : 1;
    const h = dt / substeps;
    const sqrtH = Math.sqrt(Math.max(h, 0));
    const integrator = this.config.integrator ?? "euler";

    let freeEnergyBefore = 0;
    let lastGradNorm = 0;

    for (let s = 0; s < substeps; s++) {
      this.gradBuf.fill(0);
      const F0 = evalEnergyAndGrad(state, this.t, this.gradBuf);
      if (s === 0) freeEnergyBefore = F0;

      if (integrator === "midpoint") {
        for (let i = 0; i < dim; i++) {
          const mob = coeffAt(this.config.mobility, i, 1.0);
          let halfDq = -0.5 * h * mob * this.gradBuf[i];
          if (this.config.maxStep !== undefined) {
            const cap = 0.5 * coeffAt(this.config.maxStep, i, Infinity);
            halfDq = clamp(halfDq, -cap, cap);
          }
          this.midStateBuf[i] = state[i] + halfDq;
        }
        this.applyBounds(this.midStateBuf);
        this.midGradBuf.fill(0);
        evalEnergyAndGrad(this.midStateBuf, this.t + 0.5 * h, this.midGradBuf);
        lastGradNorm = vecNorm(this.midGradBuf);

        for (let i = 0; i < dim; i++) {
          const mob = coeffAt(this.config.mobility, i, 1.0);
          const nStd = coeffAt(this.config.noiseStd, i, 0.0);
          let dq = -h * mob * this.midGradBuf[i];
          if (nStd > 0) dq += nStd * sqrtH * randn(this.rng);
          if (this.config.maxStep !== undefined) {
            const cap = coeffAt(this.config.maxStep, i, Infinity);
            dq = clamp(dq, -cap, cap);
          }
          state[i] += dq;
        }
      } else {
        lastGradNorm = vecNorm(this.gradBuf);
        for (let i = 0; i < dim; i++) {
          const mob = coeffAt(this.config.mobility, i, 1.0);
          const nStd = coeffAt(this.config.noiseStd, i, 0.0);
          let dq = -h * mob * this.gradBuf[i];
          if (nStd > 0) dq += nStd * sqrtH * randn(this.rng);
          if (this.config.maxStep !== undefined) {
            const cap = coeffAt(this.config.maxStep, i, Infinity);
            dq = clamp(dq, -cap, cap);
          }
          state[i] += dq;
        }
      }

      this.applyBounds(state);
      this.t += h;
      this.stepCount += 1;
    }

    this.gradBuf.fill(0);
    const freeEnergyAfter = evalEnergyAndGrad(state, this.t, this.gradBuf);
    lastGradNorm = vecNorm(this.gradBuf);

    return {
      t: this.t,
      substeps,
      freeEnergyBefore,
      freeEnergyAfter,
      deltaF: freeEnergyAfter - freeEnergyBefore,
      gradNorm: lastGradNorm,
    };
  }

  /**
   * Run `steps` steps of size `dt` starting from a copy of `initialState`, recording full traces.
   */
  public run(
    initialState: ArrayLike<number>,
    steps: number,
    dt: number,
    evalEnergyAndGrad: EnergyAndGradFn,
  ): VariationalTrajectory {
    const state = Float64Array.from(initialState);
    const dim = state.length;
    this.ensureBuffers(dim);

    const states = matZeros(dim, steps + 1);
    const freeEnergy = new Float64Array(steps + 1);
    const gradNorms = new Float64Array(steps + 1);
    const times = new Float64Array(steps + 1);

    this.gradBuf.fill(0);
    freeEnergy[0] = evalEnergyAndGrad(state, this.t, this.gradBuf);
    gradNorms[0] = vecNorm(this.gradBuf);
    times[0] = this.t;
    for (let r = 0; r < dim; r++) states.data[r * (steps + 1)] = state[r];

    for (let s = 1; s <= steps; s++) {
      const diag = this.step(state, dt, evalEnergyAndGrad);
      freeEnergy[s] = diag.freeEnergyAfter;
      gradNorms[s] = diag.gradNorm;
      times[s] = diag.t;
      for (let r = 0; r < dim; r++) states.data[r * (steps + 1) + s] = state[r];
    }

    return {
      states,
      freeEnergy,
      gradNorms,
      times,
      finalState: new Float64Array(state),
    };
  }
}
