/**
 * Compactly supported C2 radial spatial kernels for O(N * k) spatial-hashed
 * Active Inference without boundary gradient discontinuities at `d = rCut`.
 *
 * Every kernel returns both `k = K(d)` and the singularity-free radial derivative
 * factor `dKFactor = (1 / d) * dK/dd` so that:
 *   `dK / dx_i = dKFactor * (x_i - x_j)`
 *   `dK / dy_i = dKFactor * (y_i - y_j)`
 * remains smooth and finite at `d = 0` AND vanishes to second order at `d = rCut`.
 */

import type { Tape, Var } from "../math/diff.js";

export type CompactKernelKind = "wendland_c2" | "tapered_gaussian_c2" | "gaussian";

/** Mutable scratch record for zero-allocation hot-loop kernel evaluation. */
export interface KernelEvalOut {
  /** Scalar kernel weight `K(d) in [0, 1]`. */
  k: number;
  /** Singularity-free radial factor such that `dK/dx_i = dKFactor * (x_i - x_j)`. */
  dKFactor: number;
}

export interface CompactKernel2D {
  readonly kind: CompactKernelKind;
  readonly cutoffRadius: number;
  readonly cutoffRadius2: number;
  /** Evaluate scalar kernel weight `K(d)` from squared distance `d2`. */
  eval(d2: number): number;
  /** Evaluate both `K(d)` and `dKFactor` into `out` (zero allocations). */
  evalAndGradFactor(d2: number, out: KernelEvalOut): void;
}

/**
 * Wendland C2 compactly supported radial basis kernel (strictly positive definite in R^2 and R^3):
 *   `K(u) = (1 - u)^4 * (4u + 1)` for `u = d / rCut in [0, 1)`, `0` for `u >= 1`.
 *
 * Exact gradient factor (zero `1/d` singularity at `d = 0` and `C^2` smooth at `d = rCut`):
 *   `dK/du = -20 u (1 - u)^3`
 *   `dKFactor = (1 / d) * (dK / dd) = -20 * (1 - u)^3 / rCut^2`.
 */
export function wendlandC2Kernel(rCut: number): CompactKernel2D {
  if (!Number.isFinite(rCut) || rCut <= 0) {
    throw new Error(`wendlandC2Kernel requires finite rCut > 0, got ${rCut}.`);
  }
  const rCut2 = rCut * rCut;
  const invRCut = 1.0 / rCut;
  const neg20InvRCut2 = -20.0 / rCut2;

  return {
    kind: "wendland_c2",
    cutoffRadius: rCut,
    cutoffRadius2: rCut2,

    eval(d2: number): number {
      if (d2 >= rCut2) return 0.0;
      const safeD2 = d2 > 0 ? d2 : 0.0;
      const u = Math.sqrt(safeD2) * invRCut;
      const om = 1.0 - u;
      const om2 = om * om;
      return om2 * om2 * (4.0 * u + 1.0);
    },

    evalAndGradFactor(d2: number, out: KernelEvalOut): void {
      if (d2 >= rCut2) {
        out.k = 0.0;
        out.dKFactor = 0.0;
        return;
      }
      const safeD2 = d2 > 0 ? d2 : 0.0;
      const u = Math.sqrt(safeD2) * invRCut;
      const om = 1.0 - u;
      const om2 = om * om;
      const om3 = om2 * om;
      out.k = om3 * om * (4.0 * u + 1.0);
      out.dKFactor = neg20InvRCut2 * om3;
    },
  };
}

/**
 * C2 Quintic-Tapered Gaussian kernel:
 *   `K(d) = exp(-d^2 / (2 * rSigma^2)) * S2(clamp((d - rIn) / (rCut - rIn), 0, 1))`
 * where `S2(t) = 1 - t^3 * (10 - 15t + 6t^2)` satisfies `S2(0)=1, S2(1)=0, S2'(0)=S2'(1)=S2''(0)=S2''(1)=0`.
 *
 * Bitwise identical to the standard Gaussian for `d <= rIn` (default `rIn = 2 * rSigma`,
 * `rCut = 3 * rSigma`) and globally C2 smooth across both `rIn` and `rCut`.
 */
export function quinticTaperedGaussianKernel(
  rSigma: number,
  rIn = 2.0 * rSigma,
  rCut = 3.0 * rSigma,
): CompactKernel2D {
  if (!Number.isFinite(rSigma) || rSigma <= 0) {
    throw new Error(`quinticTaperedGaussianKernel requires finite rSigma > 0, got ${rSigma}.`);
  }
  if (!Number.isFinite(rIn) || rIn < 0) {
    throw new Error(`quinticTaperedGaussianKernel requires finite rIn >= 0, got ${rIn}.`);
  }
  if (!Number.isFinite(rCut) || rCut <= rIn) {
    throw new Error(
      `quinticTaperedGaussianKernel requires finite rCut > rIn (${rIn}), got ${rCut}.`,
    );
  }

  const rIn2 = rIn * rIn;
  const rCut2 = rCut * rCut;
  const invRSigma2 = 1.0 / (rSigma * rSigma);
  const negHalfInvRSigma2 = -0.5 * invRSigma2;
  const invDelta = 1.0 / (rCut - rIn);

  return {
    kind: "tapered_gaussian_c2",
    cutoffRadius: rCut,
    cutoffRadius2: rCut2,

    eval(d2: number): number {
      if (d2 >= rCut2) return 0.0;
      const safeD2 = d2 > 0 ? d2 : 0.0;
      const g = Math.exp(safeD2 * negHalfInvRSigma2);
      if (safeD2 <= rIn2) return g;
      const d = Math.sqrt(safeD2);
      const t = (d - rIn) * invDelta;
      const t3 = t * t * t;
      const s2 = 1.0 - t3 * (10.0 + t * (-15.0 + 6.0 * t));
      return g * s2;
    },

    evalAndGradFactor(d2: number, out: KernelEvalOut): void {
      if (d2 >= rCut2) {
        out.k = 0.0;
        out.dKFactor = 0.0;
        return;
      }
      const safeD2 = d2 > 0 ? d2 : 0.0;
      const g = Math.exp(safeD2 * negHalfInvRSigma2);
      if (safeD2 <= rIn2) {
        out.k = g;
        out.dKFactor = -g * invRSigma2;
        return;
      }
      const d = Math.sqrt(safeD2);
      const t = (d - rIn) * invDelta;
      const om = 1.0 - t;
      const t2 = t * t;
      const s2 = 1.0 - t2 * t * (10.0 + t * (-15.0 + 6.0 * t));
      const ds2dt = -30.0 * t2 * om * om;
      out.k = g * s2;
      out.dKFactor = g * (-s2 * invRSigma2 + (ds2dt * invDelta) / d);
    },
  };
}

/**
 * Unbounded 2D Gaussian kernel wrapped as a {@link CompactKernel2D} for reference parity.
 */
export function unboundedGaussianKernel(rSigma: number): CompactKernel2D {
  if (!Number.isFinite(rSigma) || rSigma <= 0) {
    throw new Error(`unboundedGaussianKernel requires finite rSigma > 0, got ${rSigma}.`);
  }
  const invRSigma2 = 1.0 / (rSigma * rSigma);
  const negHalfInvRSigma2 = -0.5 * invRSigma2;
  return {
    kind: "gaussian",
    cutoffRadius: Infinity,
    cutoffRadius2: Infinity,
    eval(d2: number): number {
      return Math.exp((d2 > 0 ? d2 : 0.0) * negHalfInvRSigma2);
    },
    evalAndGradFactor(d2: number, out: KernelEvalOut): void {
      const g = Math.exp((d2 > 0 ? d2 : 0.0) * negHalfInvRSigma2);
      out.k = g;
      out.dKFactor = -g * invRSigma2;
    },
  };
}

/**
 * Differentiable Wendland C2 compactly supported radial basis kernel on a reverse-mode `Tape`:
 *   `K(u) = (1 - u)^4 * (4u + 1)` for `u = sqrt(d2) / rCut in [0, 1)`, `0` for `u >= 1`.
 */
export function wendlandC2Var(tape: Tape, d2: Var, rCut: number): Var {
  if (!Number.isFinite(rCut) || rCut <= 0) {
    throw new Error(`wendlandC2Var requires finite rCut > 0, got ${rCut}.`);
  }
  if (d2.value >= rCut * rCut) {
    return tape.constant(0);
  }
  const u = d2.sqrt().mul(1 / rCut);
  const om = tape.sub(1, u);
  return om.sq().sq().mul(u.mul(4).add(1));
}
