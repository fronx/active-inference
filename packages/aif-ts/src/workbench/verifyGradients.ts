/**
 * Generic central finite-difference gradient verifier for Variational Free Energy models.
 *
 * Verifies that analytical `grad(state, ctx, out)` matches central finite differences
 * `(F(x + eps) - F(x - eps)) / (2 * eps)` within `tol` (default `1e-6`) across arbitrary
 * state structures and coordinate accessors. Optionally isolates per-term mismatches when
 * checking a {@link CompositeFreeEnergy}.
 */

import type { CompositeFreeEnergy } from "../dsl/energy.js";

/**
 * Describes how to read, perturb, and read the analytical gradient of one scalar coordinate
 * inside an arbitrary model state `S` and gradient container `G`.
 */
export interface CoordinateAccessor<S, G = Float64Array> {
  readonly name: string;
  get(state: S): number;
  set(state: S, value: number): void;
  analyticGrad(grad: G): number;
}

export interface CoordGradCheck {
  readonly name: string;
  readonly analytic: number;
  readonly numeric: number;
  readonly absErr: number;
  readonly relErr: number;
  readonly passed: boolean;
}

export interface TermGradReport {
  readonly termId: string;
  readonly label: string;
  readonly ok: boolean;
  readonly maxAbsErr: number;
  readonly worstCoord: string;
}

export interface GradientVerificationReport {
  readonly ok: boolean;
  readonly maxAbsErr: number;
  readonly maxRelErr: number;
  readonly worstCoord: string;
  readonly tol: number;
  readonly relTol: number;
  readonly eps: number;
  readonly coords: readonly CoordGradCheck[];
  readonly termReports?: readonly TermGradReport[];
}

export interface DifferentiableEnergy<S, C = undefined, G = Float64Array> {
  eval(state: S, ctx: C): number;
  grad(state: S, ctx: C, out: G): unknown;
}

export interface VerifyGradientsOptions<S, C, G = Float64Array> {
  /** Either a CompositeFreeEnergy, a single EnergyTerm, or any `{ eval, grad }` object */
  readonly energy: DifferentiableEnergy<NoInfer<S>, NoInfer<C>, NoInfer<G>>;
  readonly state: S;
  readonly ctx: C;
  /** Factory returning a zeroed gradient container `G` */
  readonly createGrad: () => G;
  /** Scalar coordinates to perturb and compare */
  readonly accessors: readonly CoordinateAccessor<S, G>[];
  /** Central finite-difference step size (default: 1e-6) */
  readonly eps?: number;
  /** Absolute tolerance (default: 1e-6) */
  readonly tol?: number;
  /** Optional relative tolerance (default: 0, i.e. pure absolute check unless set) */
  readonly relTol?: number;
  /** Optional term IDs to disable when `energy` is a CompositeFreeEnergy */
  readonly disabledTerms?: ReadonlySet<string> | Iterable<string>;
  /**
   * When true and `energy` is a CompositeFreeEnergy, also verifies every active term
   * individually so failing gradients immediately pinpoint the offending term.
   */
  readonly checkPerTerm?: boolean;
}

function isComposite<S, C, G>(
  energy: VerifyGradientsOptions<S, C, G>["energy"],
): energy is CompositeFreeEnergy<S, C, G> {
  return (
    typeof energy === "object" &&
    energy !== null &&
    "terms" in energy &&
    Array.isArray((energy as CompositeFreeEnergy<S, C, G>).terms) &&
    "describeProvenance" in energy
  );
}

/**
 * Convenience builder creating {@link CoordinateAccessor}s for flat `Float64Array` states
 * and `Float64Array` gradients.
 */
export function flatVectorAccessors(
  length: number,
  names?: readonly string[],
): CoordinateAccessor<Float64Array, Float64Array>[] {
  const out: CoordinateAccessor<Float64Array, Float64Array>[] = [];
  for (let i = 0; i < length; i++) {
    const idx = i;
    out.push({
      name: names?.[idx] ?? `x[${idx}]`,
      get: (s) => s[idx]!,
      set: (s, v) => {
        s[idx] = v;
      },
      analyticGrad: (g) => g[idx]!,
    });
  }
  return out;
}

function runCheck<S, C, G>(
  evalFn: (state: S, ctx: C) => number,
  gradFn: (state: S, ctx: C, out: G) => void,
  state: S,
  ctx: C,
  createGrad: () => G,
  accessors: readonly CoordinateAccessor<S, G>[],
  eps: number,
  tol: number,
  relTol: number,
): {
  ok: boolean;
  maxAbsErr: number;
  maxRelErr: number;
  worstCoord: string;
  coords: CoordGradCheck[];
} {
  const g = createGrad();
  gradFn(state, ctx, g);

  let maxAbsErr = 0;
  let maxRelErr = 0;
  let worstCoord = accessors[0]?.name ?? "";
  let allPassed = true;
  const coords: CoordGradCheck[] = [];

  for (const acc of accessors) {
    const orig = acc.get(state);
    let fPlus = 0;
    let fMinus = 0;
    try {
      acc.set(state, orig + eps);
      fPlus = evalFn(state, ctx);
      acc.set(state, orig - eps);
      fMinus = evalFn(state, ctx);
    } finally {
      acc.set(state, orig);
    }

    const numeric = (fPlus - fMinus) / (2 * eps);
    const analytic = acc.analyticGrad(g);
    const finite = Number.isFinite(numeric) && Number.isFinite(analytic);
    const absErr = finite ? Math.abs(analytic - numeric) : Number.POSITIVE_INFINITY;
    const scale = Math.max(1.0, Math.abs(analytic), Math.abs(numeric));
    const relErr = finite ? absErr / scale : Number.POSITIVE_INFINITY;
    const threshold = tol + relTol * scale;
    const passed = finite && absErr < threshold;

    if (absErr > maxAbsErr || !Number.isFinite(absErr)) {
      maxAbsErr = absErr;
      worstCoord = acc.name;
    }
    if (relErr > maxRelErr || !Number.isFinite(relErr)) {
      maxRelErr = relErr;
    }
    if (!passed) {
      allPassed = false;
    }

    coords.push({
      name: acc.name,
      analytic,
      numeric,
      absErr,
      relErr,
      passed,
    });
  }

  return { ok: allPassed, maxAbsErr, maxRelErr, worstCoord, coords };
}

/**
 * Verify analytical gradients against central finite differences across all supplied coordinates.
 */
export function verifyGradients<S, C = undefined, G = Float64Array>(
  options: VerifyGradientsOptions<S, C, G>,
): GradientVerificationReport {
  const eps = options.eps ?? 1e-6;
  const tol = options.tol ?? 1e-6;
  const relTol = options.relTol ?? 0;
  const { energy, state, ctx, createGrad, accessors } = options;

  if (!Number.isFinite(eps) || eps <= 0) {
    throw new Error(`verifyGradients requires positive finite eps, got ${eps}.`);
  }
  if (!Number.isFinite(tol) || tol <= 0) {
    throw new Error(`verifyGradients requires positive finite tol, got ${tol}.`);
  }

  const disabledSet = options.disabledTerms ? new Set(options.disabledTerms) : undefined;

  const evalTotal = isComposite(energy)
    ? (s: S, c: C) => energy.eval(s, c, disabledSet)
    : (s: S, c: C) => energy.eval(s, c);
  const gradTotal = isComposite(energy)
    ? (s: S, c: C, out: G) => {
        energy.grad(s, c, out, disabledSet);
      }
    : (s: S, c: C, out: G) => {
        energy.grad(s, c, out);
      };

  const main = runCheck(
    evalTotal,
    gradTotal,
    state,
    ctx,
    createGrad,
    accessors,
    eps,
    tol,
    relTol,
  );

  let termReports: TermGradReport[] | undefined;
  if (options.checkPerTerm && isComposite(energy)) {
    termReports = [];
    for (const term of energy.terms) {
      if (energy.isDisabled(term.id) || disabledSet?.has(term.id)) continue;
      const tr = runCheck(
        (s, c) => term.eval(s, c),
        (s, c, out) => term.grad(s, c, out),
        state,
        ctx,
        createGrad,
        accessors,
        eps,
        tol,
        relTol,
      );
      termReports.push({
        termId: term.id,
        label: term.label,
        ok: tr.ok,
        maxAbsErr: tr.maxAbsErr,
        worstCoord: tr.worstCoord,
      });
    }
  }

  return {
    ok: main.ok,
    maxAbsErr: main.maxAbsErr,
    maxRelErr: main.maxRelErr,
    worstCoord: main.worstCoord,
    tol,
    relTol,
    eps,
    coords: main.coords,
    ...(termReports !== undefined ? { termReports } : {}),
  };
}
