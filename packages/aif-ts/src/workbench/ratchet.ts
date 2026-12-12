/**
 * Two-Stroke Causal-Reduction Ratchet (`EXPLORE` / `REDUCE`).
 *
 * Enforces disciplined mathematical evolution across Active Inference milestones:
 *   1. `EXPLORE` strokes may temporarily introduce bounded `T3_GRAFT_DEBT` ONLY to unlock
 *      genuinely new verified phenomena.
 *   2. Two consecutive `EXPLORE` strokes are FORBIDDEN while carrying or adding any
 *      `T3_GRAFT_DEBT`; a `REDUCE` stroke must intervene.
 *   3. `REDUCE` strokes must strictly decrease `graftDebtScore` (or decrease
 *      `effectiveComplexity` when `graftDebtScore === 0`), preserve every previously
 *      verified phenomenon (zero silent regression), and satisfy the exact single-scalar
 *      analytical gradient contract (`maxGradErr < gradTol`, default `1e-6`).
 */

import {
  scoreMilestone,
  type FormulaLedger,
  type MilestoneRecord,
  type MilestoneScore,
} from "./ledger.js";

export interface RatchetPolicy {
  /** Maximum permitted analytic-vs-FD gradient error on REDUCE strokes (default: 1e-6) */
  readonly gradTol?: number;
  /** Optional upper bound on `graftDebtScore` permitted on any EXPLORE stroke */
  readonly maxExploreGraftDebt?: number;
  /** Optional upper bound on `graftDebtScore` permitted on any REDUCE stroke */
  readonly maxReduceGraftDebt?: number;
  /** Optional minimum fraction of agent terms with `exactGrad === true` on REDUCE strokes */
  readonly minReduceExactGradShare?: number;
}

export interface RatchetCheckResult {
  readonly ok: boolean;
  readonly prevId: string;
  readonly nextId: string;
  readonly prevScore: MilestoneScore;
  readonly nextScore: MilestoneScore;
  readonly violations: readonly string[];
}

export interface LedgerRatchetReport {
  readonly ok: boolean;
  readonly transitions: readonly RatchetCheckResult[];
  readonly violations: readonly string[];
}

const DEFAULT_GRAD_TOL = 1e-6;

/**
 * Validate a single consecutive milestone transition `prev -> next` under the
 * Two-Stroke Causal-Reduction Ratchet.
 */
export function checkStrokeRatchet(
  prev: MilestoneRecord,
  next: MilestoneRecord,
  policy: RatchetPolicy = {},
): RatchetCheckResult {
  const gradTol = policy.gradTol ?? DEFAULT_GRAD_TOL;
  const prevScore = scoreMilestone(prev);
  const nextScore = scoreMilestone(next);
  const violations: string[] = [];

  if (next.phase === "REDUCE") {
    const reducedDebt = nextScore.graftDebtScore < prevScore.graftDebtScore;
    const reducedZeroDebtComplexity =
      prevScore.graftDebtScore === 0 &&
      nextScore.graftDebtScore === 0 &&
      nextScore.effectiveComplexity < prevScore.effectiveComplexity;

    if (!reducedDebt && !reducedZeroDebtComplexity) {
      violations.push(
        `REDUCE stroke "${next.id}" failed to reduce graftDebtScore (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) or zero-debt effectiveComplexity (${prevScore.effectiveComplexity.toFixed(2)} -> ${nextScore.effectiveComplexity.toFixed(2)}).`,
      );
    }

    if (
      policy.maxReduceGraftDebt !== undefined &&
      nextScore.graftDebtScore > policy.maxReduceGraftDebt
    ) {
      violations.push(
        `REDUCE stroke "${next.id}" exceeds graft-debt ceiling (${nextScore.graftDebtScore.toFixed(2)} > ${policy.maxReduceGraftDebt.toFixed(2)}).`,
      );
    }

    if (nextScore.phenomenaCount < prevScore.phenomenaCount) {
      violations.push(
        `REDUCE stroke "${next.id}" dropped verified phenomena count (${prevScore.phenomenaCount} -> ${nextScore.phenomenaCount}).`,
      );
    }

    const nextPhenSet = new Set(next.verifiedPhenomena);
    const dropped = prev.verifiedPhenomena.filter((p) => !nextPhenSet.has(p));
    if (dropped.length > 0) {
      violations.push(
        `REDUCE stroke "${next.id}" regressed previously verified phenomena: [${dropped.join(", ")}].`,
      );
    }

    if (
      next.maxGradErr === null ||
      !Number.isFinite(next.maxGradErr) ||
      next.maxGradErr >= gradTol
    ) {
      violations.push(
        `REDUCE stroke "${next.id}" violates exact-gradient contract (maxGradErr = ${String(next.maxGradErr)}, required < ${gradTol.toExponential(1)}).`,
      );
    }

    if (
      policy.minReduceExactGradShare !== undefined &&
      nextScore.exactGradShare < policy.minReduceExactGradShare
    ) {
      violations.push(
        `REDUCE stroke "${next.id}" exactGradShare (${nextScore.exactGradShare.toFixed(3)}) is below required minimum (${policy.minReduceExactGradShare.toFixed(3)}).`,
      );
    }
  }

  if (prev.phase === "EXPLORE" && next.phase === "EXPLORE") {
    if (prevScore.graftDebtScore > 0 || nextScore.graftDebtScore > 0) {
      violations.push(
        `Consecutive EXPLORE strokes ("${prev.id}" -> "${next.id}") carry unresolved T3_GRAFT_DEBT (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) without an intervening REDUCE stroke.`,
      );
    }
  }

  if (next.phase === "EXPLORE") {
    if (
      policy.maxExploreGraftDebt !== undefined &&
      nextScore.graftDebtScore > policy.maxExploreGraftDebt
    ) {
      violations.push(
        `EXPLORE stroke "${next.id}" exceeds graft-debt ceiling (${nextScore.graftDebtScore.toFixed(2)} > ${policy.maxExploreGraftDebt.toFixed(2)}).`,
      );
    }

    if (nextScore.graftDebtScore > prevScore.graftDebtScore) {
      const prevSet = new Set(prev.verifiedPhenomena);
      const newlyUnlocked = next.verifiedPhenomena.filter((p) => !prevSet.has(p));
      if (nextScore.phenomenaCount <= prevScore.phenomenaCount || newlyUnlocked.length === 0) {
        violations.push(
          `EXPLORE stroke "${next.id}" increased graftDebtScore (${prevScore.graftDebtScore.toFixed(2)} -> ${nextScore.graftDebtScore.toFixed(2)}) without unlocking new verified phenomena (${prevScore.phenomenaCount} -> ${nextScore.phenomenaCount}).`,
        );
      }
    }
  }

  return {
    ok: violations.length === 0,
    prevId: prev.id,
    nextId: next.id,
    prevScore,
    nextScore,
    violations,
  };
}

/**
 * Validate every consecutive transition in a milestone list or {@link FormulaLedger}.
 */
export function checkLedgerRatchet(
  source: FormulaLedger | readonly MilestoneRecord[],
  policy: RatchetPolicy = {},
): LedgerRatchetReport {
  const list = Array.isArray(source) ? source : (source as FormulaLedger).milestones;
  const transitions: RatchetCheckResult[] = [];
  const violations: string[] = [];

  for (let i = 1; i < list.length; i++) {
    const res = checkStrokeRatchet(list[i - 1]!, list[i]!, policy);
    transitions.push(res);
    for (const v of res.violations) {
      violations.push(v);
    }
  }

  return {
    ok: violations.length === 0,
    transitions,
    violations,
  };
}

/**
 * Policy-bound Two-Stroke Causal-Reduction Ratchet evaluator wrapping
 * {@link checkStrokeRatchet} and {@link checkLedgerRatchet}.
 */
export class TwoStrokeRatchet {
  readonly policy: RatchetPolicy;

  constructor(policy: RatchetPolicy = {}) {
    this.policy = { ...policy };
  }

  /** Validate one milestone transition `prev -> next`. */
  check(prev: MilestoneRecord, next: MilestoneRecord): RatchetCheckResult {
    return checkStrokeRatchet(prev, next, this.policy);
  }

  /** Validate every consecutive transition in a {@link FormulaLedger} or milestone array. */
  checkLedger(source: FormulaLedger | readonly MilestoneRecord[]): LedgerRatchetReport {
    return checkLedgerRatchet(source, this.policy);
  }

  /** Throw an Error detailing all violations if `prev -> next` breaches the ratchet. */
  assert(prev: MilestoneRecord, next: MilestoneRecord): RatchetCheckResult {
    const res = this.check(prev, next);
    if (!res.ok) {
      throw new Error(
        `TwoStrokeRatchet violation (${prev.id} -> ${next.id}): ${res.violations.join(" | ")}`,
      );
    }
    return res;
  }

  /** Throw an Error if any transition in a ledger breaches the ratchet. */
  assertLedger(source: FormulaLedger | readonly MilestoneRecord[]): LedgerRatchetReport {
    const report = this.checkLedger(source);
    if (!report.ok) {
      throw new Error(`TwoStrokeRatchet ledger violation: ${report.violations.join(" | ")}`);
    }
    return report;
  }
}
