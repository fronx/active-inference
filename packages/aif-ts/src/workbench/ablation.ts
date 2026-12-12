/**
 * Automated Leave-One-Out (LOO) causal-necessity ablation runner.
 *
 * Systematically disables each active {@link EnergyTerm} of a {@link CompositeFreeEnergy}
 * one at a time, runs a suite of {@link BehavioralProbe}s, and classifies every term as
 * causally necessary (disabling breaks >= 1 baseline-passing probe) or redundant
 * (disabling breaks zero baseline-passing probes — a prime candidate for a REDUCE stroke).
 */

import type {
  CompositeFreeEnergy,
  ProvenanceTermDescriptor,
  ProvenanceTier,
} from "../dsl/energy.js";

export interface ProbeOutcome {
  readonly passed: boolean;
  readonly metric?: number;
  readonly detail?: string;
}

export interface BehavioralProbe {
  readonly id: string;
  readonly label?: string;
  /**
   * Execute this behavioral probe with the given set of disabled EnergyTerm IDs.
   * Returning a boolean is shorthand for `{ passed }`.
   */
  run(disabledTerms: ReadonlySet<string>): ProbeOutcome | boolean;
}

export interface AblationRow {
  readonly termId: string;
  readonly label: string;
  readonly provenance: ProvenanceTier;
  readonly dof: number;
  readonly outcomes: Record<string, ProbeOutcome>;
  /** Probes that passed in baseline and failed when this term was disabled */
  readonly brokenProbes: readonly string[];
  /** Probes that failed in baseline and passed when this term was disabled */
  readonly rescuedProbes: readonly string[];
  readonly isCausallyNecessary: boolean;
  readonly isRedundant: boolean;
}

export interface AblationMatrixJSON {
  readonly probes: readonly { id: string; label: string }[];
  readonly baseline: Record<string, ProbeOutcome>;
  readonly allBaselinePassed: boolean;
  readonly rows: readonly AblationRow[];
  readonly necessaryTerms: readonly string[];
  readonly redundantTerms: readonly string[];
}

export interface AblationMatrixResult {
  readonly probes: readonly { id: string; label: string }[];
  readonly baseline: Record<string, ProbeOutcome>;
  readonly allBaselinePassed: boolean;
  readonly rows: readonly AblationRow[];
  readonly necessaryTerms: readonly string[];
  readonly redundantTerms: readonly string[];
  toMarkdownTable(): string;
  toJSON(): AblationMatrixJSON;
}

export interface RunAblationMatrixOptions<S = unknown, C = unknown, G = Float64Array> {
  /** CompositeFreeEnergy whose active terms will be ablated one by one */
  readonly energy?: CompositeFreeEnergy<S, C, G>;
  /** Alternatively, explicit provenance term descriptors to ablate */
  readonly terms?: readonly ProvenanceTermDescriptor[];
  /** Suite of behavioral probes evaluated at baseline and under each LOO ablation */
  readonly probes: readonly BehavioralProbe[];
  /** Optional subset of term IDs to ablate (defaults to all active terms) */
  readonly termIds?: readonly string[];
}

function normalizeOutcome(raw: ProbeOutcome | boolean): ProbeOutcome {
  if (typeof raw === "boolean") {
    return { passed: raw };
  }
  return {
    passed: Boolean(raw.passed),
    ...(raw.metric !== undefined ? { metric: raw.metric } : {}),
    ...(raw.detail !== undefined ? { detail: raw.detail } : {}),
  };
}

/**
 * Run a full Leave-One-Out (LOO) causal-necessity ablation matrix across `probes`.
 */
export function runAblationMatrix<S = unknown, C = unknown, G = Float64Array>(
  options: RunAblationMatrixOptions<S, C, G>,
): AblationMatrixResult {
  const { energy, probes } = options;
  if (!energy && !options.terms) {
    throw new Error("runAblationMatrix requires either `energy` or `terms`.");
  }
  if (probes.length === 0) {
    throw new Error("runAblationMatrix requires at least one behavioral probe.");
  }

  const probeIdSet = new Set<string>();
  const probeMeta = probes.map((p) => {
    if (probeIdSet.has(p.id)) {
      throw new Error(`Duplicate behavioral probe id "${p.id}" in runAblationMatrix.`);
    }
    probeIdSet.add(p.id);
    return { id: p.id, label: p.label ?? p.id };
  });

  // 1. Evaluate baseline with zero disabled terms
  const emptyDisabled: ReadonlySet<string> = new Set<string>();
  const baseline: Record<string, ProbeOutcome> = {};
  let allBaselinePassed = true;
  for (const probe of probes) {
    const out = normalizeOutcome(probe.run(emptyDisabled));
    baseline[probe.id] = out;
    if (!out.passed) {
      allBaselinePassed = false;
    }
  }

  // 2. Resolve target terms to ablate
  const allTerms: readonly ProvenanceTermDescriptor[] = options.terms
    ? options.terms
    : energy!.describeProvenance({ includeDisabled: false, includeAux: false });

  const filterIds = options.termIds ? new Set(options.termIds) : null;
  const targetTerms = filterIds
    ? allTerms.filter((t) => filterIds.has(t.id))
    : allTerms;

  // 3. Evaluate each LOO ablation
  const rows: AblationRow[] = [];
  const necessaryTerms: string[] = [];
  const redundantTerms: string[] = [];

  for (const term of targetTerms) {
    const disabled: ReadonlySet<string> = new Set<string>([term.id]);
    const outcomes: Record<string, ProbeOutcome> = {};
    const brokenProbes: string[] = [];
    const rescuedProbes: string[] = [];

    for (const probe of probes) {
      const out = normalizeOutcome(probe.run(disabled));
      outcomes[probe.id] = out;
      const basePassed = baseline[probe.id]!.passed;
      if (basePassed && !out.passed) {
        brokenProbes.push(probe.id);
      } else if (!basePassed && out.passed) {
        rescuedProbes.push(probe.id);
      }
    }

    const isCausallyNecessary = brokenProbes.length > 0;
    const isRedundant = brokenProbes.length === 0;
    if (isCausallyNecessary) {
      necessaryTerms.push(term.id);
    } else {
      redundantTerms.push(term.id);
    }

    rows.push({
      termId: term.id,
      label: term.label,
      provenance: term.provenance,
      dof: term.dof,
      outcomes,
      brokenProbes,
      rescuedProbes,
      isCausallyNecessary,
      isRedundant,
    });
  }

  const toMarkdownTable = (): string => {
    const header = [
      "Term",
      "Tier",
      "DoF",
      ...probeMeta.map((p) => p.id),
      "Verdict",
    ];
    const sep = ["---", "---", "---:", ...probeMeta.map(() => ":---:"), "---"];
    const lines = [`| ${header.join(" | ")} |`, `| ${sep.join(" | ")} |`];
    lines.push(
      `| baseline | - | - | ${probeMeta.map((p) => (baseline[p.id]!.passed ? "PASS" : "FAIL")).join(" | ")} | ${allBaselinePassed ? "ALL PASS" : "PARTIAL"} |`,
    );
    for (const row of rows) {
      const cells = probeMeta.map((p) => {
        const baseOk = baseline[p.id]!.passed;
        const ablOk = row.outcomes[p.id]!.passed;
        if (baseOk && !ablOk) return "BREAKS";
        if (!baseOk && ablOk) return "RESCUES";
        return ablOk ? "pass" : "fail";
      });
      const verdict = row.isCausallyNecessary
        ? `NECESSARY (${row.brokenProbes.length})`
        : "REDUNDANT";
      lines.push(
        `| ${row.termId} | ${row.provenance} | ${row.dof} | ${cells.join(" | ")} | ${verdict} |`,
      );
    }
    return lines.join("\n");
  };

  const toJSON = (): AblationMatrixJSON => ({
    probes: probeMeta,
    baseline,
    allBaselinePassed,
    rows,
    necessaryTerms,
    redundantTerms,
  });

  return {
    probes: probeMeta,
    baseline,
    allBaselinePassed,
    rows,
    necessaryTerms,
    redundantTerms,
    toMarkdownTable,
    toJSON,
  };
}
