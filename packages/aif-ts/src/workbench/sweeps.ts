/**
 * 1D parameter sweeps and two-branch hysteresis (bimodal/bistability) phase probes.
 *
 * Domain-agnostic TypeScript port of `python/src/aif/workbench/sweeps.py`, supporting
 * any continuous, discrete, or custom multi-agent simulation runner.
 */

export interface SweepResult {
  readonly paramName: string;
  readonly values: readonly number[];
  readonly metrics: Record<string, number[]>;
  readonly elapsedMs: number;
}

export interface HysteresisResult {
  readonly paramName: string;
  readonly values: readonly number[];
  readonly branchALabel: string;
  readonly branchBLabel: string;
  readonly branchA: Record<string, number[]>;
  readonly branchB: Record<string, number[]>;
  readonly gapMetric: string;
  readonly gaps: readonly number[];
  readonly bistableIndices: readonly number[];
  readonly bistableRange: readonly [number, number] | null;
  readonly elapsedMs: number;
}

export interface Sweep1DOptions<TResult> {
  /** Ordered 1D parameter grid values */
  readonly values: readonly number[];
  /** Execute the model at parameter value `value` */
  readonly run: (value: number, index: number) => TResult;
  /** Extract scalar summary metrics from the model result */
  readonly extractMetrics: (result: TResult, value: number, index: number) => Record<string, number>;
  /** Name of the swept parameter (default: "param") */
  readonly paramName?: string;
}

export interface HysteresisSweepOptions<TResult> {
  readonly values: readonly number[];
  readonly runBranchA: (value: number, index: number) => TResult;
  readonly runBranchB: (value: number, index: number) => TResult;
  readonly extractMetrics: (result: TResult, value: number, index: number) => Record<string, number>;
  readonly paramName?: string;
  readonly branchALabel?: string;
  readonly branchBLabel?: string;
  readonly gapMetric: string;
  /** Minimum absolute branch gap |A - B| required to mark a point bistable (default: 0.35) */
  readonly bistableThreshold?: number;
}

function nowMs(): number {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

/**
 * Evaluate a 1D parameter sweep and collect scalar summary metrics at every grid point.
 */
export function sweep1D<TResult>(options: Sweep1DOptions<TResult>): SweepResult {
  const t0 = nowMs();
  const paramName = options.paramName ?? "param";
  const values = options.values.map((v) => Number(v));
  const metrics: Record<string, number[]> = {};

  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    const res = options.run(v, i);
    const row = options.extractMetrics(res, v, i);
    for (const [k, val] of Object.entries(row)) {
      if (!(k in metrics)) {
        metrics[k] = [];
      }
      metrics[k]!.push(Number(val));
    }
  }

  return {
    paramName,
    values,
    metrics,
    elapsedMs: nowMs() - t0,
  };
}

/**
 * Compare two contrasting initial-condition branches across a 1D parameter grid to
 * detect and map a bistable hysteresis window.
 */
export function hysteresisSweep<TResult>(
  options: HysteresisSweepOptions<TResult>,
): HysteresisResult {
  const t0 = nowMs();
  const paramName = options.paramName ?? "param";
  const branchALabel = options.branchALabel ?? "Branch A";
  const branchBLabel = options.branchBLabel ?? "Branch B";
  const bistableThreshold = options.bistableThreshold ?? 0.35;

  const resA = sweep1D({
    values: options.values,
    run: options.runBranchA,
    extractMetrics: options.extractMetrics,
    paramName,
  });
  const resB = sweep1D({
    values: options.values,
    run: options.runBranchB,
    extractMetrics: options.extractMetrics,
    paramName,
  });

  const arrA = resA.metrics[options.gapMetric];
  const arrB = resB.metrics[options.gapMetric];
  if (!arrA || !arrB) {
    throw new Error(
      `gapMetric "${options.gapMetric}" missing from extracted metrics (${Object.keys(resA.metrics).join(", ")}).`,
    );
  }

  const gaps: number[] = [];
  const bistableIndices: number[] = [];
  for (let i = 0; i < resA.values.length; i++) {
    const gap = Math.abs(arrA[i]! - arrB[i]!);
    gaps.push(gap);
    if (gap >= bistableThreshold) {
      bistableIndices.push(i);
    }
  }

  const bistableRange: readonly [number, number] | null =
    bistableIndices.length > 0
      ? [resA.values[bistableIndices[0]!]!, resA.values[bistableIndices[bistableIndices.length - 1]!]!]
      : null;

  return {
    paramName,
    values: resA.values,
    branchALabel,
    branchBLabel,
    branchA: resA.metrics,
    branchB: resB.metrics,
    gapMetric: options.gapMetric,
    gaps,
    bistableIndices,
    bistableRange,
    elapsedMs: nowMs() - t0,
  };
}
