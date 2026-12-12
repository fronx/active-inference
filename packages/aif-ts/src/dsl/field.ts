/**
 * Pure linear T1 Mutable World Spatial Field (`SpatialGridField`).
 *
 * Implements the exact decoupled linear world-substrate relaxation ODE:
 *   dz_g / dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_{kg} * (s_k - z_g)
 *
 * where `c_{kg} = couplingWeight_k * exp(-||x_k - x_g||^2 / (2 * worldRadius^2))`.
 *
 * Key properties:
 * - Unconditionally stable exact exponential-Euler time integration (`step`).
 * - Pure `T1_WORLD_PHYSICS` provenance (zero heuristic thresholds, zero Hill gates).
 * - Exact analytical spatial `(x, y)` and belief `(bx, by)` gradients for Gaussian
 *   prediction-error coupling `0.5 * sum_g cellArea * K_w(x, g) * ||b - z_g||^2`.
 * - Exact steady-state controllability `alpha_g = C_g / (lambda_g + C_g)` and
 *   actualized-work density metrics for multi-agent world crafting.
 */

import type { ProvenanceTermDescriptor } from "./energy.js";

export interface SpatialFieldSource {
  readonly x: number;
  readonly y: number;
  /** Enacted 2D work / speech signal imprinted onto the field */
  readonly sx: number;
  readonly sy: number;
  /** Linear coupling rate (e.g. `etaW * effExposure`) */
  readonly couplingWeight: number;
}

export interface SpatialGridFieldConfig {
  /** Number of grid cells per axis (`gridN x gridN`, default: 12) */
  readonly gridN?: number;
  /** Spatial half-extent `[-halfExtent, +halfExtent]^2` (default: 1.0) */
  readonly halfExtent?: number;
  /** Gaussian sensing & crafting kernel radius `r_w` (default: 0.25) */
  readonly worldRadius?: number;
  /** Uniform terrain stubbornness `lambda_g` (overridden by `lambdaFn` if supplied, default: 0.8) */
  readonly lambdaBase?: number;
  /** Optional spatially varying stubbornness `lambda(x, y) > 0` */
  readonly lambdaFn?: (x: number, y: number) => number;
  /** Optional environmental baseline vector `z_{env}(x, y, t) -> [zx, zy]` */
  readonly envBaselineFn?: (x: number, y: number, t: number) => readonly [number, number];
  /** Optional ledger term id (default: "t1_mutable_world_field") */
  readonly id?: string;
}

export interface FieldSample {
  readonly zx: number;
  readonly zy: number;
  readonly totalWeight: number;
  readonly meanLambda: number;
  readonly meanAlpha: number;
}

export interface WorldErrorAndGrad {
  /** `sum_g cellArea * K_w(x, g) * ||b - z_g||^2` (unscaled by `0.5 * piWorld * exposure`) */
  readonly weightedSqErr: number;
  readonly dErrDbx: number;
  readonly dErrDby: number;
  readonly dErrDx: number;
  readonly dErrDy: number;
}

export interface FieldActualizationSummary {
  /** Area-weighted mean squared displacement from environmental baseline */
  readonly depth: number;
  /** Fraction of cells shifted noticeably from baseline (`||z_g - z_env|| > 0.05`) */
  readonly scope: number;
  /** Area-weighted mean steady-state controllability `alpha_g = C_g / (lambda_g + C_g)` */
  readonly meanAlpha: number;
  /** Mean cosine alignment of field displacement `(z_g - z_env)` with target vector (if given) */
  readonly targetAlignment: number;
}

/**
 * Pure linear 2D vector field over a regular square grid with exact exponential-Euler
 * relaxation and exact analytical spatial/belief derivatives.
 */
export class SpatialGridField {
  readonly id: string;
  readonly gridN: number;
  readonly cellCount: number;
  readonly halfExtent: number;
  readonly delta: number;
  readonly cellArea: number;
  readonly worldRadius: number;

  readonly cellX: Float64Array;
  readonly cellY: Float64Array;
  readonly lambda: Float64Array;
  readonly envX: Float64Array;
  readonly envY: Float64Array;
  readonly zx: Float64Array;
  readonly zy: Float64Array;
  /** Most recent total agent coupling density `C_g = sum_k c_{kg}` */
  readonly gridC: Float64Array;

  private readonly _inv2Rw2: number;
  private readonly _invRw2: number;
  private readonly _envBaselineFn: (x: number, y: number, t: number) => readonly [number, number];
  private _time = 0;

  constructor(config: SpatialGridFieldConfig = {}) {
    this.id = config.id ?? "t1_mutable_world_field";
    this.gridN = config.gridN ?? 12;
    if (!Number.isInteger(this.gridN) || this.gridN < 2) {
      throw new Error(`SpatialGridField gridN must be an integer >= 2, got ${this.gridN}.`);
    }
    this.halfExtent = config.halfExtent ?? 1.0;
    this.worldRadius = config.worldRadius ?? 0.25;
    if (this.halfExtent <= 0 || this.worldRadius <= 0) {
      throw new Error("SpatialGridField halfExtent and worldRadius must be > 0.");
    }

    this.cellCount = this.gridN * this.gridN;
    this.delta = (2.0 * this.halfExtent) / this.gridN;
    this.cellArea = this.delta * this.delta;
    this._invRw2 = 1.0 / (this.worldRadius * this.worldRadius);
    this._inv2Rw2 = 0.5 * this._invRw2;

    this.cellX = new Float64Array(this.cellCount);
    this.cellY = new Float64Array(this.cellCount);
    this.lambda = new Float64Array(this.cellCount);
    this.envX = new Float64Array(this.cellCount);
    this.envY = new Float64Array(this.cellCount);
    this.zx = new Float64Array(this.cellCount);
    this.zy = new Float64Array(this.cellCount);
    this.gridC = new Float64Array(this.cellCount);

    const lambdaBase = config.lambdaBase ?? 0.8;
    const lambdaFn = config.lambdaFn ?? (() => lambdaBase);
    this._envBaselineFn = config.envBaselineFn ?? (() => [0.0, 0.0] as const);

    let g = 0;
    for (let gy = 0; gy < this.gridN; gy++) {
      const cy = -this.halfExtent + (gy + 0.5) * this.delta;
      for (let gx = 0; gx < this.gridN; gx++) {
        const cx = -this.halfExtent + (gx + 0.5) * this.delta;
        this.cellX[g] = cx;
        this.cellY[g] = cy;
        const lam = lambdaFn(cx, cy);
        if (!Number.isFinite(lam) || lam <= 0) {
          throw new Error(`SpatialGridField stubbornness lambda must be > 0, got ${lam}.`);
        }
        this.lambda[g] = lam;
        const [ex, ey] = this._envBaselineFn(cx, cy, 0);
        this.envX[g] = ex;
        this.envY[g] = ey;
        this.zx[g] = ex;
        this.zy[g] = ey;
        g += 1;
      }
    }
  }

  get time(): number {
    return this._time;
  }

  /** Reset field `z_g` back to its environmental baseline at `t = 0`. */
  reset(): void {
    this._time = 0;
    this.gridC.fill(0);
    for (let g = 0; g < this.cellCount; g++) {
      const [ex, ey] = this._envBaselineFn(this.cellX[g]!, this.cellY[g]!, 0);
      this.envX[g] = ex;
      this.envY[g] = ey;
      this.zx[g] = ex;
      this.zy[g] = ey;
    }
  }

  /** Evaluate Gaussian spatial kernel `K_w(x, y; g)` at cell `g`. */
  kernelAt(x: number, y: number, g: number): number {
    const dx = x - this.cellX[g]!;
    const dy = y - this.cellY[g]!;
    return Math.exp(-(dx * dx + dy * dy) * this._inv2Rw2);
  }

  /**
   * Advance the linear world PDE by `dt` via exact exponential-Euler integration:
   *   dz_g/dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_{kg} * (s_k - z_g).
   */
  step(dt: number, sources: readonly SpatialFieldSource[]): void {
    if (dt < 0 || !Number.isFinite(dt)) {
      throw new Error(`SpatialGridField.step requires finite dt >= 0, got ${dt}.`);
    }
    this._time += dt;
    const t = this._time;
    const nCells = this.cellCount;
    const nSrc = sources.length;

    for (let g = 0; g < nCells; g++) {
      const cx = this.cellX[g]!;
      const cy = this.cellY[g]!;
      const [ex, ey] = this._envBaselineFn(cx, cy, t);
      this.envX[g] = ex;
      this.envY[g] = ey;

      let cSum = 0;
      let sX = 0;
      let sY = 0;
      for (let k = 0; k < nSrc; k++) {
        const src = sources[k]!;
        if (src.couplingWeight <= 0) continue;
        const dx = src.x - cx;
        const dy = src.y - cy;
        const ckg = src.couplingWeight * Math.exp(-(dx * dx + dy * dy) * this._inv2Rw2);
        cSum += ckg;
        sX += ckg * src.sx;
        sY += ckg * src.sy;
      }

      this.gridC[g] = cSum;
      const lam = this.lambda[g]!;
      const totalRate = lam + cSum;
      const eqX = (lam * ex + sX) / totalRate;
      const eqY = (lam * ey + sY) / totalRate;
      const decay = Math.exp(-totalRate * dt);
      this.zx[g] = eqX + (this.zx[g]! - eqX) * decay;
      this.zy[g] = eqY + (this.zy[g]! - eqY) * decay;
    }
  }

  /** Kernel-weighted local sample of the field around `(x, y)`. */
  sampleField(x: number, y: number): FieldSample {
    let wSum = 0;
    let zxSum = 0;
    let zySum = 0;
    let lamSum = 0;
    let alphaSum = 0;

    for (let g = 0; g < this.cellCount; g++) {
      const dx = x - this.cellX[g]!;
      const dy = y - this.cellY[g]!;
      const w = this.cellArea * Math.exp(-(dx * dx + dy * dy) * this._inv2Rw2);
      wSum += w;
      zxSum += w * this.zx[g]!;
      zySum += w * this.zy[g]!;
      const lam = this.lambda[g]!;
      const cg = this.gridC[g]!;
      lamSum += w * lam;
      alphaSum += w * (cg / (lam + cg));
    }

    const invW = wSum > 1e-12 ? 1.0 / wSum : 0;
    return {
      zx: zxSum * invW,
      zy: zySum * invW,
      totalWeight: wSum,
      meanLambda: lamSum * invW,
      meanAlpha: alphaSum * invW,
    };
  }

  /**
   * Compute kernel-weighted squared prediction error and its exact partial derivatives
   * with respect to `(bx, by, x, y)`:
   *   E(x, b) = sum_g cellArea * K_w(x, g) * ((bx - zx[g])^2 + (by - zy[g])^2).
   */
  worldErrorAndGrad(x: number, y: number, bx: number, by: number): WorldErrorAndGrad {
    let weightedSqErr = 0;
    let dErrDbx = 0;
    let dErrDby = 0;
    let dErrDx = 0;
    let dErrDy = 0;

    for (let g = 0; g < this.cellCount; g++) {
      const dx = x - this.cellX[g]!;
      const dy = y - this.cellY[g]!;
      const w = this.cellArea * Math.exp(-(dx * dx + dy * dy) * this._inv2Rw2);
      const ex = bx - this.zx[g]!;
      const ey = by - this.zy[g]!;
      const sq = ex * ex + ey * ey;

      weightedSqErr += w * sq;
      dErrDbx += 2.0 * w * ex;
      dErrDby += 2.0 * w * ey;
      // d(w)/dx = -w * dx / r_w^2
      const factor = -w * sq * this._invRw2;
      dErrDx += factor * dx;
      dErrDy += factor * dy;
    }

    return { weightedSqErr, dErrDbx, dErrDby, dErrDx, dErrDy };
  }

  /** Measure total sculpted displacement from the environmental baseline. */
  actualizationSummary(targetBx = 0, targetBy = 0): FieldActualizationSummary {
    let sqDispSum = 0;
    let activeCells = 0;
    let alphaSum = 0;
    let alignSum = 0;
    let alignWeight = 0;
    const tNorm = Math.hypot(targetBx, targetBy);

    for (let g = 0; g < this.cellCount; g++) {
      const dzx = this.zx[g]! - this.envX[g]!;
      const dzy = this.zy[g]! - this.envY[g]!;
      const mag = Math.hypot(dzx, dzy);
      sqDispSum += mag * mag;
      if (mag > 0.05) activeCells += 1;
      const lam = this.lambda[g]!;
      const cg = this.gridC[g]!;
      alphaSum += cg / (lam + cg);

      if (tNorm > 1e-8 && mag > 1e-6) {
        alignSum += (dzx * targetBx + dzy * targetBy) / (mag * tNorm) * mag;
        alignWeight += mag;
      }
    }

    return {
      depth: Math.sqrt(sqDispSum / this.cellCount),
      scope: activeCells / this.cellCount,
      meanAlpha: alphaSum / this.cellCount,
      targetAlignment: alignWeight > 1e-12 ? alignSum / alignWeight : 0,
    };
  }

  /** Emit a `T1_WORLD_PHYSICS` provenance descriptor for automatic ledger accounting. */
  describeProvenance(notes?: string): ProvenanceTermDescriptor {
    return {
      id: this.id,
      label: "Pure Linear Mutable World Field Substrate dz_g/dt",
      equation: "dz_g/dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_{kg} * (s_k - z_g)",
      provenance: "T1_WORLD_PHYSICS",
      dof: 0,
      exactGrad: true,
      notes:
        notes ??
        "Exact exponential-Euler linear world PDE decoupled from compass coordinates with zero heuristic thresholds.",
    };
  }
}
