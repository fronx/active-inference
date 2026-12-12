/**
 * Compile-time physics guardrails, Jacobian diagnostics, and behavioral contract assertions
 * for continuous Active Inference models.
 *
 * Pure TypeScript port of `python/src/aif/workbench/diagnostics.py` and `contracts.py`.
 * Catches classic SPM12/ADEM footguns before running a full integration:
 * - Non-finite initial process/model evaluations (`INITIAL_NONFINITE`)
 * - Action restriction matrices `R` masking pure-dynamics actions (`R_MASKS_ORDER1_ACTION`)
 * - Dead/unreachable actions (`DEAD_ACTION`) or zero action precision (`INACTIVE_ACTION_PRECISION`)
 * - Excessive motor-integrator state damping risking order-2 `dV/da` sign flips (`MOTOR_DAMPING_SIGN_RISK`)
 */

import type { ContinuousModel } from "../dsl/system.js";
import { type DiffKind, resolveDiffBackend } from "../math/diff.js";
import { type Matrix, asMatrix, isMatrix } from "../math/linalg.js";
import type { PrecisionInput, VectorInput } from "../solvers/adem.js";
import type { HysteresisResult } from "./sweeps.js";

export type DiagnosticSeverity = "info" | "warning" | "error";

export interface DiagnosticIssue {
  readonly severity: DiagnosticSeverity;
  readonly code: string;
  readonly message: string;
  readonly detail?: Record<string, unknown>;
}

export interface DiagnosticChecks {
  readonly initialFinite: boolean;
  readonly sharedPhysicsParams: boolean;
  readonly sharedInitialStates: boolean;
  readonly observationsDim: number;
  readonly beliefsDim: number;
  readonly actionsDim: number;
  readonly reachableActionGroups: number;
  readonly totalActionGroups: number;
  readonly usesRestrictionMatrix: boolean;
}

export interface DiagnosticReport {
  readonly modelName: string;
  readonly ok: boolean;
  readonly errorCount: number;
  readonly warningCount: number;
  readonly infoCount: number;
  readonly issues: readonly DiagnosticIssue[];
  readonly checks: DiagnosticChecks;
}

function toVec(v: VectorInput | undefined): Float64Array {
  if (v === undefined) return new Float64Array(0);
  if (typeof v === "number") return Float64Array.from([v]);
  if (v instanceof Float64Array) return new Float64Array(v);
  if (isMatrix(v)) return new Float64Array(v.data);
  return Float64Array.from(v);
}

function precisionDiag(p: PrecisionInput | undefined, n: number): Float64Array {
  if (p === undefined) return new Float64Array(n);
  if (typeof p === "number") return new Float64Array(n).fill(p);
  if (isMatrix(p)) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = p.data[i * p.cols + i]!;
    return out;
  }
  if (Array.isArray(p) && p.length > 0 && Array.isArray(p[0])) {
    const m = asMatrix(p as readonly (readonly number[])[]);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = m.data[i * m.cols + i]!;
    return out;
  }
  const arr = p as Float64Array | readonly number[];
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = arr[i % arr.length]!;
  return out;
}

function allFinite(arr: Float64Array): boolean {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i]!)) return false;
  }
  return true;
}

function arraysClose(a: Float64Array, b: Float64Array, tol = 1e-12): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (Math.abs(a[i]! - b[i]!) > tol) return false;
  }
  return true;
}

function deepEqualParams(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
    return false;
  }
  if (a instanceof Float64Array && b instanceof Float64Array) {
    return arraysClose(a, b, 0);
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!deepEqualParams(a[i], b[i])) return false;
    }
    return true;
  }
  const keysA = Object.keys(a as Record<string, unknown>);
  const keysB = Object.keys(b as Record<string, unknown>);
  if (keysA.length !== keysB.length) return false;
  for (const k of keysA) {
    if (!(k in (b as Record<string, unknown>))) return false;
    if (
      !deepEqualParams(
        (a as Record<string, unknown>)[k],
        (b as Record<string, unknown>)[k],
      )
    ) {
      return false;
    }
  }
  return true;
}

function firstColOfC(C: Matrix | Float64Array | readonly number[] | readonly (readonly number[])[]): Float64Array {
  if (isMatrix(C)) {
    const out = new Float64Array(C.rows);
    for (let r = 0; r < C.rows; r++) out[r] = C.data[r * C.cols]!;
    return out;
  }
  if (Array.isArray(C) && C.length > 0 && Array.isArray(C[0])) {
    const m = asMatrix(C as readonly (readonly number[])[]);
    const out = new Float64Array(m.rows);
    for (let r = 0; r < m.rows; r++) out[r] = m.data[r * m.cols]!;
    return out;
  }
  return Float64Array.from(C as Float64Array | readonly number[]);
}

/**
 * Run static and Jacobian physics guardrails on a {@link ContinuousModel}.
 */
export function diagnoseContinuousModel(
  model: ContinuousModel,
  options: { readonly diff?: DiffKind } = {},
): DiagnosticReport {
  const issues: DiagnosticIssue[] = [];
  const prob = model.compile();
  const G0 = prob.G[0]!;
  const G1 = prob.G[1]!;
  const M0 = prob.M[0]!;
  const M1 = prob.M[1]!;
  const diffBackend = resolveDiffBackend(options.diff ?? "finite_diff");

  const xG0 = toVec(G0.x);
  const xM0 = toVec(M0.x);
  const vM0 = toVec(M1.v);
  const a0 = toVec(G1.a);
  const c0 = firstColOfC(prob.C);

  const ny = toVec(G0.v).length;
  const na = a0.length;

  // 1. Shared-physics check
  const paramsShared = deepEqualParams(model.processParams, model.modelParams);
  const statesShared = arraysClose(xG0, xM0);
  if (!paramsShared) {
    issues.push({
      severity: "info",
      code: "WORLD_MODEL_PARAMS_DIFFER",
      message:
        "processParams differs from modelParams (expected only for explicit world interventions).",
    });
  }

  // 2. Initial finiteness check
  const yG = G0.g ? G0.g(xG0, c0, a0, G0.pE, 0.0) : new Float64Array(0);
  const yM = M0.g ? M0.g(xM0, vM0, M0.pE, 0.0) : new Float64Array(0);
  const fG = G0.f && xG0.length > 0 ? G0.f(xG0, c0, a0, G0.pE, 0.0) : new Float64Array(0);
  const fM = M0.f && xM0.length > 0 ? M0.f(xM0, vM0, M0.pE, 0.0) : new Float64Array(0);

  const initFinite =
    allFinite(yG) && allFinite(yM) && allFinite(fG) && allFinite(fM);
  if (!initFinite) {
    issues.push({
      severity: "error",
      code: "INITIAL_NONFINITE",
      message:
        "Non-finite values returned by initial observe/expect/dynamics evaluation at t=0.",
    });
  }

  // 3. Action reachability, R-mask order-0 guardrail, and motor-damping sign check
  const actNames = model.actionLayout.names;
  const RMat = G0.R !== undefined ? asMatrix(G0.R) : null;
  const uDiag = precisionDiag(G0.U, ny);

  let reachableActions = 0;
  if (na > 0 && initFinite && G0.g) {
    const aProbe = new Float64Array(na);
    for (let i = 0; i < na; i++) {
      aProbe[i] = a0[i]! + 0.5 + 0.35 * Math.sin(i + 1.0);
    }
    const dg0 = diffBackend.jacobian((a) => G0.g!(xG0, c0, a, G0.pE, 0.5), a0).J;
    const dgP = diffBackend.jacobian((a) => G0.g!(xG0, c0, a, G0.pE, 0.5), aProbe).J;

    let df0: Matrix | null = null;
    let dfP: Matrix | null = null;
    let dfDx: Matrix | null = null;
    if (G0.f && xG0.length > 0) {
      df0 = diffBackend.jacobian((a) => G0.f!(xG0, c0, a, G0.pE, 0.5), a0).J;
      dfP = diffBackend.jacobian((a) => G0.f!(xG0, c0, a, G0.pE, 0.5), aProbe).J;
      dfDx = diffBackend.jacobian((x) => G0.f!(x, c0, a0, G0.pE, 0.5), xG0).J;
    }

    for (const fieldName of actNames) {
      const [c0Idx, c1Idx] = model.actionLayout.sliceOf(fieldName);
      let gSensRaw = 0;
      let gSensMasked = 0;
      let fSens = 0;
      let maxU = 0;

      for (let r = 0; r < dg0.rows; r++) {
        let rowActiveInR = false;
        for (let c = c0Idx; c < c1Idx; c++) {
          const val = Math.max(
            Math.abs(dg0.data[r * dg0.cols + c]!),
            Math.abs(dgP.data[r * dgP.cols + c]!),
          );
          if (val > gSensRaw) gSensRaw = val;

          if (RMat !== null && RMat.rows === ny && RMat.cols === na) {
            const rVal = Math.abs(RMat.data[r * RMat.cols + c]!);
            if (val * rVal > gSensMasked) gSensMasked = val * rVal;
            if (rVal !== 0) rowActiveInR = true;
          } else {
            if (val > gSensMasked) gSensMasked = val;
          }
        }
        if (RMat !== null && RMat.rows === ny && RMat.cols === na) {
          if (rowActiveInR && uDiag[r]! > maxU) maxU = uDiag[r]!;
        } else if (uDiag[r]! > maxU) {
          maxU = uDiag[r]!;
        }
      }

      if (df0 !== null && dfP !== null) {
        for (let r = 0; r < df0.rows; r++) {
          for (let c = c0Idx; c < c1Idx; c++) {
            const val = Math.max(
              Math.abs(df0.data[r * df0.cols + c]!),
              Math.abs(dfP.data[r * dfP.cols + c]!),
            );
            if (val > fSens) fSens = val;
          }
        }
      }

      if (RMat !== null && gSensMasked < 1e-10 && fSens > 1e-6) {
        issues.push({
          severity: "error",
          code: "R_MASKS_ORDER1_ACTION",
          message: `Action "${fieldName}" drives hidden states (df/da=${fSens.toExponential(2)}) but has zero order-0 dg/da under restriction matrix R. Because SPM12 masks only generalized order 0, this action will stay frozen at 0.`,
          detail: { action: fieldName, dfDa: fSens, dgDaMasked: gSensMasked },
        });
      } else if (gSensMasked < 1e-10 && fSens < 1e-10) {
        issues.push({
          severity: "warning",
          code: "DEAD_ACTION",
          message: `Action "${fieldName}" has zero Jacobian sensitivity in both observe() and processDynamics().`,
          detail: { action: fieldName },
        });
      } else if (maxU <= 0) {
        issues.push({
          severity: "info",
          code: "INACTIVE_ACTION_PRECISION",
          message: `Action "${fieldName}" currently has zero action precision U (inert in this regime).`,
          detail: { action: fieldName },
        });
      } else {
        reachableActions += 1;
      }

      // Motor-integrator damping check
      const orderN = prob.options?.n ?? 2;
      if (
        RMat === null &&
        gSensRaw < 1e-10 &&
        fSens > 1e-6 &&
        df0 !== null &&
        dfP !== null &&
        dfDx !== null &&
        orderN >= 2
      ) {
        let minDamp = Infinity;
        for (let r = 0; r < df0.rows; r++) {
          let driven = false;
          for (let c = c0Idx; c < c1Idx; c++) {
            const val = Math.max(
              Math.abs(df0.data[r * df0.cols + c]!),
              Math.abs(dfP.data[r * dfP.cols + c]!),
            );
            if (val > 1e-6) {
              driven = true;
              break;
            }
          }
          if (driven) {
            const diag = dfDx.data[r * dfDx.cols + r]!;
            if (diag < minDamp) minDamp = diag;
          }
        }
        if (minDamp < -0.5) {
          issues.push({
            severity: "warning",
            code: "MOTOR_DAMPING_SIGN_RISK",
            message: `Pure state-driven action "${fieldName}" has strong state damping (min df/dx=${minDamp.toFixed(2)} < -0.5), which can flip generalized order-2 dV/da signs in spm_ADEM. Prefer weak motor-integrator damping (-x/16).`,
            detail: { action: fieldName, minDfDx: minDamp },
          });
        }
      }
    }
  }

  const errorCount = issues.filter((i) => i.severity === "error").length;
  const warningCount = issues.filter((i) => i.severity === "warning").length;
  const infoCount = issues.filter((i) => i.severity === "info").length;

  return {
    modelName: model.name,
    ok: errorCount === 0,
    errorCount,
    warningCount,
    infoCount,
    issues,
    checks: {
      initialFinite: initFinite,
      sharedPhysicsParams: paramsShared,
      sharedInitialStates: statesShared,
      observationsDim: ny,
      beliefsDim: vM0.length,
      actionsDim: na,
      reachableActionGroups: reachableActions,
      totalActionGroups: actNames.length,
      usesRestrictionMatrix: RMat !== null,
    },
  };
}

/**
 * Assert that every regime in `models` shares identical `observe`, `expect`, `processDynamics`,
 * and `modelDynamics` functions AND identical `processParams` / `modelParams` (strict shared-physics contract).
 */
export function assertSharedPhysics(models: Record<string, ContinuousModel>): void {
  const entries = Object.entries(models);
  if (entries.length === 0) {
    throw new Error("assertSharedPhysics requires at least one model.");
  }
  const [refName, ref] = entries[0]!;

  for (let i = 1; i < entries.length; i++) {
    const [name, m] = entries[i]!;
    if (m.observe !== ref.observe) {
      throw new Error(`Regime "${name}" has different observe() from "${refName}".`);
    }
    if (m.expect !== ref.expect) {
      throw new Error(`Regime "${name}" has different expect() from "${refName}".`);
    }
    if (m.processDynamics !== ref.processDynamics) {
      throw new Error(`Regime "${name}" has different processDynamics() from "${refName}".`);
    }
    if (m.modelDynamics !== ref.modelDynamics) {
      throw new Error(`Regime "${name}" has different modelDynamics() from "${refName}".`);
    }
    if (!deepEqualParams(m.processParams, ref.processParams)) {
      throw new Error(`Regime "${name}" has different processParams from "${refName}".`);
    }
    if (!deepEqualParams(m.modelParams, ref.modelParams)) {
      throw new Error(`Regime "${name}" has different modelParams from "${refName}".`);
    }
  }

  for (const [name, m] of entries) {
    if (!deepEqualParams(m.processParams, m.modelParams)) {
      throw new Error(
        `Regime "${name}" breaks strict shared physics (processParams !== modelParams).`,
      );
    }
  }
}

/**
 * Run `diagnoseContinuousModel(model)` and throw if any error-level guardrail fails.
 */
export function assertDiagnosticsOk(
  model: ContinuousModel,
  options?: { readonly diff?: DiffKind },
): DiagnosticReport {
  const report = diagnoseContinuousModel(model, options);
  if (!report.ok) {
    const msgs = report.issues
      .filter((i) => i.severity === "error")
      .map((i) => `[${i.code}] ${i.message}`);
    throw new Error(`Diagnostics failed for "${model.name}": ${msgs.join("; ")}`);
  }
  return report;
}

/**
 * Assert that a two-branch hysteresis sweep exhibits a genuine bistable window.
 */
export function assertBistable(
  hysteresis: HysteresisResult,
  options: { readonly minGap?: number; readonly minPoints?: number } = {},
): void {
  const minGap = options.minGap ?? 0.35;
  const minPoints = options.minPoints ?? 1;
  const qualifying = hysteresis.gaps.filter((g) => g >= minGap);
  if (qualifying.length < minPoints) {
    const maxGap = hysteresis.gaps.reduce((a, b) => Math.max(a, b), 0);
    throw new Error(
      `Expected at least ${minPoints} bistable point(s) with |Δ${hysteresis.gapMetric}| >= ${minGap}, found ${qualifying.length} (max gap = ${maxGap.toFixed(3)}).`,
    );
  }
}
