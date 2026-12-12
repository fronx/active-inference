/**
 * Exact Bayesian Kalman/Laplace precision, information gain, Bernoulli KL,
 * and smooth variational potentials used in continuous multi-agent active inference.
 *
 * Mirrors the exact T0_PURE_AIF primitives used in Spirit Realm Level 1b/1c.
 */

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Numerically stable logistic sigmoid `1 / (1 + exp(-x))`. */
export function sigmoid(x: number): number {
  if (x >= 0) return 1.0 / (1.0 + Math.exp(-x));
  const ex = Math.exp(x);
  return ex / (1.0 + ex);
}

/** Log-odds `ln(p / (1 - p))`, clamped away from 0 and 1. */
export function logit(p: number, eps = 1e-12): number {
  const pc = clamp(p, eps, 1 - eps);
  return Math.log(pc / (1 - pc));
}

/** Overflow-safe `ln(cosh(z))` whose exact derivative is `tanh(z)`. */
export function logCosh(z: number): number {
  const az = Math.abs(z);
  return az + Math.log1p(Math.exp(-2.0 * az)) - Math.LN2;
}

/** Bounded Welsch potential `psi(err) = 1 - exp(-err)` for outlier-robust likelihoods. */
export function welschPotential(err: number): number {
  return 1.0 - Math.exp(-err);
}

/** Redescending Welsch weight `d/d(err) psi(err) = exp(-err)`. */
export function welschWeight(err: number): number {
  return Math.exp(-err);
}

/**
 * Exact `dim`-dimensional isotropic Gaussian Bayesian Information Gain:
 * `IG_d(i <- j) = (dim / 2) * ln(1 + sigI2 / (sigJ2 + sigmaSoc2)) >= 0`.
 *
 * For `dim = 2` (default): `0.5 * ln det(Sigma_i / Sigma_{i|j}) = ln(1 + sigI2 / (sigJ2 + sigmaSoc2))`.
 */
export function bayesianInfoGain(
  sigI2: number,
  sigJ2: number,
  sigmaSoc2: number,
  dim = 2,
): number {
  const s = Math.max(1e-4, sigmaSoc2);
  return 0.5 * dim * Math.log(1.0 + sigI2 / (sigJ2 + s));
}

/**
 * Exact symmetric-limit Gaussian Kalman responsiveness of neighbor `j` to agent `i`:
 * `resp_{j <- i} = (sigJ2 + 0.5 * sigmaSoc2) / (sigJ2 + sigI2 + sigmaSoc2)`.
 *
 * Reduces to `0.5` mutual peer responsiveness as `sigmaSoc2 -> inf`, and exact Kalman gain
 * `sigJ2 / (sigJ2 + sigI2)` as `sigmaSoc2 -> 0`.
 */
export function kalmanGain(sigJ2: number, sigI2: number, sigmaSoc2: number): number {
  const s = Math.max(1e-4, sigmaSoc2);
  return (sigJ2 + 0.5 * s) / (sigJ2 + sigI2 + s);
}

/**
 * Exact conjugate Gaussian precision-weighted posterior update for scalar or isotropic belief.
 */
export function gaussianPrecisionUpdate(
  priorMean: number,
  priorVar: number,
  obsMean: number,
  obsVar: number,
): { readonly mean: number; readonly variance: number; readonly precision: number; readonly gain: number } {
  const piPrior = 1.0 / Math.max(1e-12, priorVar);
  const piObs = 1.0 / Math.max(1e-12, obsVar);
  const precision = piPrior + piObs;
  const variance = 1.0 / precision;
  const gain = piObs / precision;
  const mean = priorMean + gain * (obsMean - priorMean);
  return { mean, variance, precision, gain };
}

/**
 * Laplace posterior variance from additive Hessian precision contributions:
 * `sigma2 = clamp(1 / (priorPrecision + sum(likelihoodPrecisions)), minSig2, maxSig2)`.
 */
export function laplacePosteriorVariance(
  priorPrecision: number,
  likelihoodPrecisions: ArrayLike<number>,
  minSig2 = 1e-4,
  maxSig2 = 10.0,
): number {
  let totalPrec = priorPrecision;
  for (let i = 0; i < likelihoodPrecisions.length; i++) {
    totalPrec += likelihoodPrecisions[i];
  }
  const safePrec = Math.max(1e-12, totalPrec);
  return clamp(1.0 / safePrec, minSig2, maxSig2);
}

/** Relaxed Laplace variance integration step toward target posterior variance. */
export function laplaceVarianceStep(
  currentSig2: number,
  targetSig2: number,
  rate: number,
  dt: number,
  minSig2 = 1e-4,
  maxSig2 = 10.0,
): number {
  return clamp(currentSig2 + dt * rate * (targetSig2 - currentSig2), minSig2, maxSig2);
}

/**
 * Exact Bernoulli KL divergence `KL(Bern(w) || Bern(sigmoid(ellPrior)))`.
 */
export function bernoulliKL(w: number, ellPrior: number, eps = 1e-7): number {
  const wc = clamp(w, eps, 1 - eps);
  const p = clamp(sigmoid(ellPrior), eps, 1 - eps);
  return wc * Math.log(wc / p) + (1 - wc) * Math.log((1 - wc) / (1 - p));
}

/**
 * Exact partial derivative `d/dw KL(Bern(w) || Bern(sigmoid(ellPrior))) = ln(w / (1 - w)) - ellPrior`.
 */
export function bernoulliKLGrad(w: number, ellPrior: number, eps = 1e-7): number {
  const wc = clamp(w, eps, 1 - eps);
  return Math.log(wc / (1 - wc)) - ellPrior;
}

/**
 * Isotropic 2D Gaussian sensing kernel `K(dx, dy) = exp(-(dx^2 + dy^2) / (2 * r^2))`
 * together with its exact spatial derivatives `(dKdx, dKdy)`.
 */
export function gaussianKernel2D(
  dx: number,
  dy: number,
  radius: number,
): { readonly K: number; readonly dKdx: number; readonly dKdy: number } {
  const invR2 = 1.0 / (radius * radius);
  const K = Math.exp(-0.5 * (dx * dx + dy * dy) * invR2);
  const factor = -K * invR2;
  return { K, dKdx: factor * dx, dKdy: factor * dy };
}
