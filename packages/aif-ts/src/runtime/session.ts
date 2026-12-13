/**
 * Layer-1 headless runtime helpers bridging `CompositeFreeEnergy`, `FormulaLedger`,
 * and `WorldFrameSoA` to transport-agnostic {@link SimulationSession} implementations.
 *
 * Pure ES2022, zero runtime dependencies, zero DOM/React imports.
 */

import {
  ALL_PROVENANCE_TIERS,
  type CompositeFreeEnergy,
  type DescribeProvenanceOptions,
  type ProvenanceTermDescriptor,
  type ProvenanceTier,
  type TermBreakdownReport,
} from "../dsl/energy.js";
import { scoreMilestone, type StrokePhase } from "../workbench/ledger.js";
import type {
  ProvenanceSummary,
  UiTermBreakdown,
  UiTermForceSummary,
  WorldAgentNode,
  WorldEdge,
  WorldFrameSoA,
  WorldGridFieldSoA,
  WorldMetricSummary,
} from "./protocol.js";

export interface BuildProvenanceSummaryOptions {
  readonly modelId?: string;
  readonly modelLabel?: string;
  readonly phase?: StrokePhase;
  readonly maxGradErr?: number | null;
  readonly verifiedPhenomena?: readonly string[];
  readonly extraTerms?: readonly ProvenanceTermDescriptor[];
  readonly hasCommCut?: boolean;
  readonly commCutActive?: boolean;
  readonly describeOptions?: DescribeProvenanceOptions;
}

/**
 * Derive a live, JSON-safe {@link ProvenanceSummary} directly from a {@link CompositeFreeEnergy}
 * without manual ledger duplication.
 */
export function buildProvenanceSummary<S, C, G>(
  composite: CompositeFreeEnergy<S, C, G>,
  options: BuildProvenanceSummaryOptions = {},
): ProvenanceSummary {
  const describeOpts: DescribeProvenanceOptions = {
    includeDisabled: true,
    includeAux: true,
    ...options.describeOptions,
  };
  const allTerms = [
    ...composite.describeProvenance(describeOpts),
    ...(options.extraTerms ?? []),
  ];
  const activeTerms = [
    ...composite.describeProvenance({ ...describeOpts, includeDisabled: false }),
    ...(options.extraTerms ?? []),
  ];
  const disabledTermIds: string[] = [];
  for (const term of composite.terms) {
    if (composite.isDisabled(term.id)) {
      disabledTermIds.push(term.id);
    }
  }

  const modelId = options.modelId ?? composite.id;
  const modelLabel = options.modelLabel ?? composite.label;
  const score = scoreMilestone({
    id: modelId,
    label: modelLabel,
    phase: options.phase ?? "REDUCE",
    maxGradErr: options.maxGradErr ?? null,
    verifiedPhenomena: options.verifiedPhenomena ?? [],
    terms: activeTerms,
  });

  return {
    modelId,
    modelLabel,
    terms: allTerms,
    score,
    disabledTermIds,
    hasCommCut: options.hasCommCut ?? false,
    commCutActive: options.commCutActive ?? false,
  };
}

export interface TermForceExtractor<G> {
  /** Extract optional 2D spatial force `-grad_x F_k` from a term's isolated gradient `grad`. */
  readonly spatialForce?: (grad: G) => readonly [number, number] | undefined;
  /** Extract optional 2D belief force `-grad_b F_k` from a term's isolated gradient `grad`. */
  readonly beliefForce?: (grad: G) => readonly [number, number] | undefined;
  /** Extract Euclidean norm of the term's isolated gradient `||grad_k||`. */
  readonly gradNorm?: (grad: G) => number;
}

function defaultGradNorm(grad: unknown): number | undefined {
  if (grad instanceof Float64Array || grad instanceof Float32Array) {
    let s = 0;
    for (let i = 0; i < grad.length; i++) {
      const v = grad[i]!;
      s += v * v;
    }
    return Math.sqrt(s);
  }
  return undefined;
}

/**
 * Convert a {@link CompositeFreeEnergy.evalTermBreakdown} report into a normalized,
 * JSON-serializable {@link UiTermBreakdown} payload suitable for Layer-3 UI or WS RPC.
 */
export function toUiTermBreakdown<G = Float64Array>(
  report: TermBreakdownReport<G>,
  targetId: number | null = null,
  extractor?: TermForceExtractor<G>,
): UiTermBreakdown {
  const byTier: Record<ProvenanceTier, number> = {
    T0_PURE_AIF: 0,
    T1_WORLD_PHYSICS: 0,
    T2_REGIME_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };
  for (const tier of ALL_PROVENANCE_TIERS) {
    byTier[tier] = report.byTier[tier] ?? 0;
  }

  const terms: UiTermForceSummary[] = report.terms.map((entry) => {
    const grad = entry.grad;
    const spatialForce = grad !== undefined ? extractor?.spatialForce?.(grad) : undefined;
    const beliefForce = grad !== undefined ? extractor?.beliefForce?.(grad) : undefined;
    const gradNorm =
      grad !== undefined
        ? extractor?.gradNorm
          ? extractor.gradNorm(grad)
          : defaultGradNorm(grad)
        : undefined;

    return {
      id: entry.id,
      label: entry.label,
      equation: entry.equation,
      ...(entry.equationLatex !== undefined ? { equationLatex: entry.equationLatex } : {}),
      ...(entry.equationMathML !== undefined ? { equationMathML: entry.equationMathML } : {}),
      ...(entry.equationWhereMathML !== undefined
        ? { equationWhereMathML: entry.equationWhereMathML }
        : {}),
      provenance: entry.provenance,
      dof: entry.dof,
      ...(entry.constants !== undefined ? { constants: entry.constants } : {}),
      exactGrad: entry.exactGrad,
      enabled: entry.enabled,
      energy: entry.energy,
      ...(spatialForce !== undefined ? { spatialForce } : {}),
      ...(beliefForce !== undefined ? { beliefForce } : {}),
      ...(gradNorm !== undefined ? { gradNorm } : {}),
    };
  });

  return {
    targetId,
    totalEnergy: report.totalEnergy,
    byTier,
    hasGraftDebt: report.hasGraftDebt,
    terms,
  };
}

export interface CreateWorldFrameSoAOptions {
  readonly frameId?: number;
  readonly t?: number;
  readonly gridN?: number;
  readonly gridHalfExtent?: number;
  readonly edgeCapacity?: number;
  readonly arenaRadius?: number;
  readonly commCutActive?: boolean;
}

export interface MutableWorldFrameSoA extends WorldFrameSoA {
  frameId: number;
  t: number;
  edgeCount: number;
  arenaRadius?: number;
  commCutActive?: boolean;
}

/**
 * Allocate reusable typed-array buffers for a {@link WorldFrameSoA} (zero per-frame GC).
 */
export function createWorldFrameSoA(
  count: number,
  options: CreateWorldFrameSoAOptions = {},
): MutableWorldFrameSoA {
  if (!Number.isInteger(count) || count < 0) {
    throw new Error(`createWorldFrameSoA requires integer count >= 0, got ${count}.`);
  }
  const gridN = options.gridN ?? 0;
  let grid: WorldGridFieldSoA | undefined;
  if (gridN > 0) {
    const cells = gridN * gridN;
    grid = {
      gridN,
      ...(options.gridHalfExtent !== undefined ? { halfExtent: options.gridHalfExtent } : {}),
      zx: new Float32Array(cells),
      zy: new Float32Array(cells),
      lambda: new Float32Array(cells),
      alpha: new Float32Array(cells),
    };
  }
  const edgeCap = options.edgeCapacity ?? 0;
  const edgeSrc = edgeCap > 0 ? new Uint32Array(edgeCap) : undefined;
  const edgeDst = edgeCap > 0 ? new Uint32Array(edgeCap) : undefined;
  const edgeWeight = edgeCap > 0 ? new Float32Array(edgeCap) : undefined;

  return {
    frameId: options.frameId ?? 0,
    t: options.t ?? 0,
    count,
    x: new Float32Array(count),
    y: new Float32Array(count),
    vx: new Float32Array(count),
    vy: new Float32Array(count),
    bx: new Float32Array(count),
    by: new Float32Array(count),
    sx: new Float32Array(count),
    sy: new Float32Array(count),
    sigma2: new Float32Array(count),
    empowerment: new Float32Array(count),
    maskGap: new Float32Array(count),
    gate: new Float32Array(count),
    ...(grid !== undefined ? { grid } : {}),
    edgeCount: 0,
    ...(edgeSrc !== undefined ? { edgeSrc, edgeDst, edgeWeight } : {}),
    ...(options.arenaRadius !== undefined ? { arenaRadius: options.arenaRadius } : {}),
    ...(options.commCutActive !== undefined ? { commCutActive: options.commCutActive } : {}),
  };
}

/**
 * Convert a {@link WorldFrameSoA} into an AoS {@link WorldAgentNode} array for small-N Canvas 2D
 * rendering or inspection utilities.
 */
export function worldFrameSoAToAgents(soa: WorldFrameSoA, maxAgents?: number): WorldAgentNode[] {
  const n = maxAgents !== undefined ? Math.min(soa.count, maxAgents) : soa.count;
  const out = new Array<WorldAgentNode>(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      id: i,
      x: soa.x[i]!,
      y: soa.y[i]!,
      vx: soa.vx[i]!,
      vy: soa.vy[i]!,
      bx: soa.bx[i]!,
      by: soa.by[i]!,
      sx: soa.sx[i]!,
      sy: soa.sy[i]!,
      sigma2: soa.sigma2[i]!,
      freeEnergy: 0,
      maskGap: soa.maskGap[i]!,
      empowerment: soa.empowerment[i]!,
      gateOpenness: soa.gate[i]!,
    };
  }
  return out;
}

/**
 * Convert compact top-K edges from a {@link WorldFrameSoA} into {@link WorldEdge} objects.
 */
export function worldFrameSoAToEdges(soa: WorldFrameSoA, maxEdges?: number): WorldEdge[] {
  if (
    soa.edgeCount <= 0 ||
    soa.edgeSrc === undefined ||
    soa.edgeDst === undefined ||
    soa.edgeWeight === undefined
  ) {
    return [];
  }
  const e = maxEdges !== undefined ? Math.min(soa.edgeCount, maxEdges) : soa.edgeCount;
  const out = new Array<WorldEdge>(e);
  for (let k = 0; k < e; k++) {
    out[k] = {
      from: soa.edgeSrc[k]!,
      to: soa.edgeDst[k]!,
      weight: soa.edgeWeight[k]!,
    };
  }
  return out;
}

/**
 * Compute lightweight summary metrics directly from a {@link WorldFrameSoA} in O(N + E).
 */
export function summarizeWorldFrameSoA(
  soa: WorldFrameSoA,
  regimeLabel = "streaming",
): WorldMetricSummary {
  const n = soa.count;
  if (n === 0) {
    return {
      regimeLabel,
      meanFreeEnergy: 0,
      beliefConsensus: 0,
      meanMaskGap: 0,
      meanTrust: 0,
      extra: { agentCount: 0, edgeCount: soa.edgeCount },
    };
  }
  let sumBx = 0;
  let sumBy = 0;
  let sumNormB = 0;
  let sumMask = 0;
  let sumEmp = 0;
  for (let i = 0; i < n; i++) {
    const bx = soa.bx[i]!;
    const by = soa.by[i]!;
    sumBx += bx;
    sumBy += by;
    sumNormB += Math.hypot(bx, by);
    sumMask += soa.maskGap[i]!;
    sumEmp += soa.empowerment[i]!;
  }
  const meanVecMag = Math.hypot(sumBx, sumBy);
  const beliefConsensus = sumNormB > 1e-9 ? Math.min(1, meanVecMag / sumNormB) : 0;

  let meanTrust = 0;
  if (soa.edgeCount > 0 && soa.edgeWeight !== undefined) {
    let wSum = 0;
    for (let k = 0; k < soa.edgeCount; k++) {
      wSum += soa.edgeWeight[k]!;
    }
    meanTrust = wSum / soa.edgeCount;
  }

  return {
    regimeLabel,
    meanFreeEnergy: 0,
    beliefConsensus,
    meanMaskGap: sumMask / n,
    meanTrust,
    extra: {
      agentCount: n,
      edgeCount: soa.edgeCount,
      meanEmpowerment: sumEmp / n,
    },
  };
}
