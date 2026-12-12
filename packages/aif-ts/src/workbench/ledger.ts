/**
 * Domain-agnostic Formula Provenance Ledger for Active Inference models.
 *
 * Tracks mathematical provenance across milestones using four mutually exclusive tiers:
 *   - `T0_PURE_AIF`      : First-principles VFE / EFE / Bayesian inference / natural-gradient terms
 *   - `T1_WORLD_PHYSICS` : External world physics, geometry, spatial PDEs, and boundary laws
 *   - `T2_REGIME_PRIOR`  : Explicit parameterized generative-model priors (clean, isolated, falsifiable)
 *   - `T3_GRAFT_DEBT`    : Ad-hoc heuristics, magic multipliers, non-variational rules, or grafted dials
 *
 * Consumes {@link CompositeFreeEnergy.describeProvenance} directly so ledger entries stay
 * source-synchronized with live executable models.
 */

import {
  ALL_PROVENANCE_TIERS,
  type CompositeFreeEnergy,
  type DescribeProvenanceOptions,
  type ProvenanceTermDescriptor,
  type ProvenanceTier,
} from "../dsl/energy.js";

export {
  ALL_PROVENANCE_TIERS,
  type ProvenanceTermDescriptor,
  type ProvenanceTier,
};

export type StrokePhase = "BASELINE" | "EXPLORE" | "REDUCE";

export type LedgerTerm = ProvenanceTermDescriptor;

export interface MilestoneRecord {
  readonly id: string;
  readonly label: string;
  readonly phase: StrokePhase;
  /** Optional source file or module identifier */
  readonly modelRef?: string;
  /** Maximum |grad_analytic - grad_FD| across coordinates, or null if not single-scalar exact */
  readonly maxGradErr: number | null;
  /** Verified empirical phenomena/probes passed by this milestone */
  readonly verifiedPhenomena: readonly string[];
  /** Complete accounting of mathematical terms active in this milestone */
  readonly terms: readonly LedgerTerm[];
  readonly notes?: string;
}

export interface MilestoneScore {
  readonly counts: Record<ProvenanceTier, number>;
  readonly dofByTier: Record<ProvenanceTier, number>;
  readonly totalTerms: number;
  readonly totalDof: number;
  /** Weighted graft debt: `3.0 * count(T3) + 0.5 * dof(T3)` */
  readonly graftDebtScore: number;
  /** Weighted complexity: `0*T0 + 0.5*T1 + 1.0*T2 + 3.0*T3 + 0.25*(dof(T2) + dof(T3))` */
  readonly effectiveComplexity: number;
  /** `(T0 + T1) / totalTerms` (0 if empty) */
  readonly vfePurityRatio: number;
  /** Fraction of agent terms (`provenance !== "T1_WORLD_PHYSICS"`) with `exactGrad === true` */
  readonly exactGradShare: number;
  readonly phenomenaCount: number;
}

export interface CompositeMilestoneInput {
  readonly id: string;
  readonly label: string;
  readonly phase: StrokePhase;
  readonly modelRef?: string;
  readonly maxGradErr: number | null;
  readonly verifiedPhenomena: readonly string[];
  readonly extraTerms?: readonly LedgerTerm[];
  readonly describeOptions?: DescribeProvenanceOptions;
  readonly notes?: string;
}

/**
 * Compute quantitative provenance, graft-debt, complexity, and exact-gradient scores
 * for a single {@link MilestoneRecord}.
 */
export function scoreMilestone(milestone: MilestoneRecord): MilestoneScore {
  const counts: Record<ProvenanceTier, number> = {
    T0_PURE_AIF: 0,
    T1_WORLD_PHYSICS: 0,
    T2_REGIME_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };
  const dofByTier: Record<ProvenanceTier, number> = {
    T0_PURE_AIF: 0,
    T1_WORLD_PHYSICS: 0,
    T2_REGIME_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };

  let agentTerms = 0;
  let exactGradAgentTerms = 0;

  for (const term of milestone.terms) {
    if (!Number.isFinite(term.dof) || term.dof < 0) {
      throw new Error(
        `Milestone "${milestone.id}" term "${term.id}" has invalid dof=${term.dof}.`,
      );
    }
    counts[term.provenance] += 1;
    dofByTier[term.provenance] += term.dof;
    if (term.provenance !== "T1_WORLD_PHYSICS") {
      agentTerms += 1;
      if (term.exactGrad) {
        exactGradAgentTerms += 1;
      }
    }
  }

  const totalTerms = milestone.terms.length;
  const totalDof =
    dofByTier.T0_PURE_AIF +
    dofByTier.T1_WORLD_PHYSICS +
    dofByTier.T2_REGIME_PRIOR +
    dofByTier.T3_GRAFT_DEBT;

  const nonCoreDof = dofByTier.T2_REGIME_PRIOR + dofByTier.T3_GRAFT_DEBT;
  const graftDebtScore = counts.T3_GRAFT_DEBT * 3.0 + dofByTier.T3_GRAFT_DEBT * 0.5;
  const effectiveComplexity =
    0.0 * counts.T0_PURE_AIF +
    0.5 * counts.T1_WORLD_PHYSICS +
    1.0 * counts.T2_REGIME_PRIOR +
    3.0 * counts.T3_GRAFT_DEBT +
    0.25 * nonCoreDof;

  const vfePurityRatio =
    totalTerms > 0 ? (counts.T0_PURE_AIF + counts.T1_WORLD_PHYSICS) / totalTerms : 0;
  const exactGradShare = agentTerms > 0 ? exactGradAgentTerms / agentTerms : 1;
  const phenomenaCount = new Set(milestone.verifiedPhenomena).size;

  return {
    counts,
    dofByTier,
    totalTerms,
    totalDof,
    graftDebtScore,
    effectiveComplexity,
    vfePurityRatio,
    exactGradShare,
    phenomenaCount,
  };
}

/**
 * Construct a {@link MilestoneRecord} directly from a live {@link CompositeFreeEnergy}.
 */
export function milestoneFromComposite<S, C, G>(
  energy: CompositeFreeEnergy<S, C, G>,
  input: CompositeMilestoneInput,
): MilestoneRecord {
  const liveTerms = energy.describeProvenance(input.describeOptions);
  const terms: LedgerTerm[] = input.extraTerms
    ? [...liveTerms, ...input.extraTerms]
    : liveTerms;

  return {
    id: input.id,
    label: input.label,
    phase: input.phase,
    maxGradErr: input.maxGradErr,
    verifiedPhenomena: [...new Set(input.verifiedPhenomena)],
    terms,
    ...(input.modelRef !== undefined ? { modelRef: input.modelRef } : {}),
    ...(input.notes !== undefined ? { notes: input.notes } : {}),
  };
}

export interface LedgerEntrySummary {
  readonly milestone: MilestoneRecord;
  readonly score: MilestoneScore;
}

/**
 * Stateful, append-only Formula Provenance Ledger tracking a model lineage across
 * `BASELINE`, `EXPLORE`, and `REDUCE` milestones.
 */
export class FormulaLedger {
  readonly name: string;
  private readonly _milestones: MilestoneRecord[] = [];
  private readonly _byId = new Map<string, MilestoneRecord>();

  constructor(name = "formula_ledger", initialMilestones: Iterable<MilestoneRecord> = []) {
    this.name = name;
    for (const m of initialMilestones) {
      this.record(m);
    }
  }

  /** Append a milestone record to the ledger (throws on duplicate ID). */
  record(milestone: MilestoneRecord): MilestoneScore {
    if (!milestone.id || milestone.id.trim().length === 0) {
      throw new Error("Milestone id must be non-empty.");
    }
    if (this._byId.has(milestone.id)) {
      throw new Error(`Duplicate milestone id "${milestone.id}" in FormulaLedger "${this.name}".`);
    }
    const score = scoreMilestone(milestone);
    const frozenCopy: MilestoneRecord = {
      ...milestone,
      verifiedPhenomena: [...milestone.verifiedPhenomena],
      terms: milestone.terms.map((t) => ({
        ...t,
        ...(t.phenomena !== undefined ? { phenomena: [...t.phenomena] } : {}),
      })),
    };
    this._milestones.push(frozenCopy);
    this._byId.set(milestone.id, frozenCopy);
    return score;
  }

  /** Record a milestone whose term list is auto-extracted from a live {@link CompositeFreeEnergy}. */
  recordFromComposite<S, C, G>(
    energy: CompositeFreeEnergy<S, C, G>,
    input: CompositeMilestoneInput,
  ): { milestone: MilestoneRecord; score: MilestoneScore } {
    const milestone = milestoneFromComposite(energy, input);
    const score = this.record(milestone);
    return { milestone, score };
  }

  get milestones(): readonly MilestoneRecord[] {
    return this._milestones;
  }

  get(id: string): MilestoneRecord | undefined {
    return this._byId.get(id);
  }

  latest(): MilestoneRecord | undefined {
    return this._milestones.length > 0
      ? this._milestones[this._milestones.length - 1]
      : undefined;
  }

  score(id: string): MilestoneScore {
    const m = this._byId.get(id);
    if (!m) {
      throw new Error(`Unknown milestone "${id}" in FormulaLedger "${this.name}".`);
    }
    return scoreMilestone(m);
  }

  entries(): LedgerEntrySummary[] {
    return this._milestones.map((milestone) => ({
      milestone,
      score: scoreMilestone(milestone),
    }));
  }

  /** Render a concise Markdown summary table of all milestones. */
  toMarkdownTable(): string {
    const lines = [
      "| Milestone | Phase | T0 | T1 | T2 | T3 | Debt | Complexity | Purity | ExactGrad | Phenomena | maxGradErr |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ];
    for (const m of this._milestones) {
      const s = scoreMilestone(m);
      const errStr = m.maxGradErr === null ? "n/a" : m.maxGradErr.toExponential(2);
      lines.push(
        `| ${m.id} | ${m.phase} | ${s.counts.T0_PURE_AIF} | ${s.counts.T1_WORLD_PHYSICS} | ${s.counts.T2_REGIME_PRIOR} | ${s.counts.T3_GRAFT_DEBT} | ${s.graftDebtScore.toFixed(2)} | ${s.effectiveComplexity.toFixed(2)} | ${(s.vfePurityRatio * 100).toFixed(0)}% | ${(s.exactGradShare * 100).toFixed(0)}% | ${s.phenomenaCount} | ${errStr} |`,
      );
    }
    return lines.join("\n");
  }

  toJSON(): { name: string; entries: LedgerEntrySummary[] } {
    return {
      name: this.name,
      entries: this.entries(),
    };
  }
}
