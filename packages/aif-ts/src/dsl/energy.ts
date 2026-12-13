/**
 * Composable Variational Free Energy DSL with first-class Provenance Tracking.
 *
 * Every free-energy factor is an explicit {@link EnergyTerm} declaring its mathematical
 * equation, provenance tier (`T0_PURE_AIF` .. `T3_GRAFT_DEBT`), free degrees of freedom
 * (`dof`), scalar energy `eval()`, and analytical gradient `grad()`.
 *
 * {@link CompositeFreeEnergy} sums active terms, accumulates exact gradients, supports
 * non-destructive leave-one-out term disabling for causal-necessity ablations, and
 * auto-generates {@link ProvenanceTermDescriptor} entries directly from live model code
 * so provenance ledgers never drift out of sync with the implemented equations.
 */

import { Tape, type Var } from "../math/diff.js";
import {
  evalExprOnTape,
  extractUsedConstants,
  formatLatex,
  formatMathML,
  formatUnicode,
  simplifyExpr,
  validateExprBindings,
  validateRuntimeEnvAgainstSchema,
  type Expr,
  type ExprEnvSchema,
  type ExprEvalEnv,
  type FormatExprOptions,
} from "../math/expr.js";
import { parseExpr } from "../math/parseExpr.js";

export type ProvenanceTier =
  | "T0_PURE_AIF"
  | "T1_WORLD_PHYSICS"
  | "T2_REGIME_PRIOR"
  | "T3_GRAFT_DEBT";

export const ALL_PROVENANCE_TIERS: readonly ProvenanceTier[] = [
  "T0_PURE_AIF",
  "T1_WORLD_PHYSICS",
  "T2_REGIME_PRIOR",
  "T3_GRAFT_DEBT",
] as const;

/**
 * Structured, JSON-serializable provenance record for one mathematical term.
 * Consumed directly by {@link FormulaLedger} and {@link scoreMilestone}.
 */
export interface ProvenanceTermDescriptor {
  readonly id: string;
  readonly label: string;
  /** Compact unicode/ASCII mathematical expression for reports and ledgers */
  readonly equation: string;
  readonly equationLatex?: string;
  readonly equationMathML?: string;
  readonly equationWhereMathML?: readonly { readonly name: string; readonly mathml: string }[];
  readonly provenance: ProvenanceTier;
  /** Honest count of free dimensionless tuning constants / magic numbers in this term */
  readonly dof: number;
  /** Declared fixed constants backing `dof` (auto-counted when supplied via `autodiffTerm`) */
  readonly constants?: Readonly<Record<string, number>>;
  /** Whether analytically differentiated in grad(F) and eligible for FD verification */
  readonly exactGrad: boolean;
  /** Optional source file + symbol summary */
  readonly codeRef?: string;
  /** Optional rationale or causal-reduction notes */
  readonly notes?: string;
  /** Optional list of verified phenomenon IDs causally supported by this term */
  readonly phenomena?: readonly string[];
}

export type EnergyTermScope = "local" | "peer" | "body" | "sites" | "field";

/**
 * A single composable factor F_k(state, ctx) of a Variational Free Energy functional.
 *
 * `grad(state, ctx, out)` MUST accumulate (`+=`) its contribution into `out` rather than
 * overwriting `out`, allowing {@link CompositeFreeEnergy} to sum arbitrary combinations
 * of terms cleanly in a single pass.
 */
export interface EnergyTerm<S, C = undefined, G = Float64Array> {
  readonly id: string;
  readonly label: string;
  readonly provenance: ProvenanceTier;
  readonly scope?: EnergyTermScope;
  readonly zeroGuard?: string;
  readonly dof: number;
  readonly constants?: Readonly<Record<string, number>>;
  readonly equation: string;
  readonly equationLatex?: string;
  readonly equationMathML?: string;
  readonly equationWhereMathML?: readonly { readonly name: string; readonly mathml: string }[];
  /** Optional symbolic AST when constructed via `createExprTermFactory`. */
  readonly expr?: Expr;
  /** Defaults to `true` when omitted because every EnergyTerm supplies `grad()`. */
  readonly exactGrad?: boolean;
  readonly codeRef?: string;
  readonly notes?: string;
  readonly phenomena?: readonly string[];
  eval(state: S, ctx: C): number;
  grad(state: S, ctx: C, out: G): void;
}

export interface EnergyBreakdown {
  readonly total: number;
  readonly byTerm: Record<string, number>;
  readonly byTier: Record<ProvenanceTier, number>;
}

export interface TermInspectionEntry<G = Float64Array> {
  readonly id: string;
  readonly label: string;
  readonly equation: string;
  readonly equationLatex?: string;
  readonly equationMathML?: string;
  readonly equationWhereMathML?: readonly { readonly name: string; readonly mathml: string }[];
  readonly provenance: ProvenanceTier;
  readonly dof: number;
  readonly constants?: Readonly<Record<string, number>>;
  readonly exactGrad: boolean;
  readonly enabled: boolean;
  readonly energy: number;
  readonly grad?: G;
}

export interface TermBreakdownReport<G = Float64Array> {
  readonly compositeId: string;
  readonly compositeLabel: string;
  readonly totalEnergy: number;
  readonly byTier: Record<ProvenanceTier, number>;
  readonly activeCount: number;
  readonly disabledCount: number;
  readonly hasGraftDebt: boolean;
  readonly terms: readonly TermInspectionEntry<G>[];
}

export interface EvalTermBreakdownOptions<G = Float64Array> {
  /** Additional term IDs to treat as disabled for this evaluation */
  readonly disabled?: ReadonlySet<string> | Iterable<string>;
  /**
   * Optional zeroed-gradient factory; when supplied, also evaluates each active term's
   * isolated analytical gradient `grad_k` for live force/gradient vector inspection.
   */
  readonly createGrad?: () => G;
}

export interface DescribeProvenanceOptions {
  /** Include terms currently disabled on this CompositeFreeEnergy (default: false) */
  readonly includeDisabled?: boolean;
  /** Include auxiliary non-energy provenance descriptors such as T1 world PDEs (default: true) */
  readonly includeAux?: boolean;
}

export interface CompositeEnergyOptions {
  readonly id?: string;
  readonly label?: string;
  readonly disabledIds?: Iterable<string>;
}

function emptyTierTotals(): Record<ProvenanceTier, number> {
  return {
    T0_PURE_AIF: 0,
    T1_WORLD_PHYSICS: 0,
    T2_REGIME_PRIOR: 0,
    T3_GRAFT_DEBT: 0,
  };
}

function normalizeDisabledSet(
  base: ReadonlySet<string>,
  override?: ReadonlySet<string> | Iterable<string>,
): ReadonlySet<string> {
  if (!override) return base;
  const merged = new Set<string>(base);
  for (const id of override) {
    merged.add(id);
  }
  return merged;
}

/**
 * Convert an {@link EnergyTerm} into a plain {@link ProvenanceTermDescriptor} for ledgers.
 */
export function describeEnergyTerm<S, C, G>(
  term: EnergyTerm<S, C, G>,
): ProvenanceTermDescriptor {
  return {
    id: term.id,
    label: term.label,
    equation: term.equation,
    ...(term.equationLatex !== undefined ? { equationLatex: term.equationLatex } : {}),
    ...(term.equationMathML !== undefined ? { equationMathML: term.equationMathML } : {}),
    ...(term.equationWhereMathML !== undefined
      ? { equationWhereMathML: term.equationWhereMathML }
      : {}),
    provenance: term.provenance,
    dof: term.dof,
    exactGrad: term.exactGrad ?? true,
    ...(term.constants !== undefined ? { constants: { ...term.constants } } : {}),
    ...(term.codeRef !== undefined ? { codeRef: term.codeRef } : {}),
    ...(term.notes !== undefined ? { notes: term.notes } : {}),
    ...(term.phenomena !== undefined ? { phenomena: [...term.phenomena] } : {}),
  };
}

/**
 * Composable Variational Free Energy functional:
 *   F(state, ctx) = sum_{k active} F_k(state, ctx)
 *   grad F(state, ctx) = sum_{k active} grad F_k(state, ctx)
 *
 * Supports:
 * - Strict unique-ID validation and negative-DoF rejection
 * - Non-destructive LOO ablations via `.without(ids)` or per-call `disabled` overrides
 * - Per-term and per-tier energy breakdowns via `.evalBreakdown()`
 * - Automatic live provenance ledger emission via `.describeProvenance()`
 */
export class CompositeFreeEnergy<S, C = undefined, G = Float64Array> {
  readonly id: string;
  readonly label: string;

  private readonly _terms: EnergyTerm<S, C, G>[] = [];
  private readonly _termIndex = new Map<string, number>();
  private readonly _auxTerms: ProvenanceTermDescriptor[] = [];
  private readonly _auxIds = new Set<string>();
  private readonly _disabled = new Set<string>();

  constructor(
    terms: Iterable<EnergyTerm<S, C, G>> = [],
    auxTerms: Iterable<ProvenanceTermDescriptor> = [],
    options: CompositeEnergyOptions = {},
  ) {
    this.id = options.id ?? "composite_free_energy";
    this.label = options.label ?? "Composite Variational Free Energy";
    for (const term of terms) {
      this.addTerm(term);
    }
    for (const aux of auxTerms) {
      this.addAuxTerm(aux);
    }
    if (options.disabledIds) {
      for (const id of options.disabledIds) {
        this._disabled.add(id);
      }
    }
  }

  /** Register a new energy term. Throws on duplicate term ID or negative DoF. */
  addTerm(term: EnergyTerm<S, C, G>): this {
    if (!term.id || term.id.trim().length === 0) {
      throw new Error("EnergyTerm id must be a non-empty string.");
    }
    if (this._termIndex.has(term.id) || this._auxIds.has(term.id)) {
      throw new Error(`Duplicate term id "${term.id}" in CompositeFreeEnergy "${this.id}".`);
    }
    if (!Number.isFinite(term.dof) || term.dof < 0) {
      throw new Error(`EnergyTerm "${term.id}" has invalid dof=${term.dof}; expected finite >= 0.`);
    }
    this._termIndex.set(term.id, this._terms.length);
    this._terms.push(term);
    return this;
  }

  /**
   * Register an auxiliary non-energy provenance term (for example a T1 external world PDE
   * or quasistatic Laplace variance update) so `describeProvenance()` gives an honest,
   * complete ledger of the entire model.
   */
  addAuxTerm(descriptor: ProvenanceTermDescriptor): this {
    if (!descriptor.id || descriptor.id.trim().length === 0) {
      throw new Error("Auxiliary provenance descriptor id must be a non-empty string.");
    }
    if (this._termIndex.has(descriptor.id) || this._auxIds.has(descriptor.id)) {
      throw new Error(
        `Duplicate auxiliary term id "${descriptor.id}" in CompositeFreeEnergy "${this.id}".`,
      );
    }
    if (!Number.isFinite(descriptor.dof) || descriptor.dof < 0) {
      throw new Error(
        `Auxiliary term "${descriptor.id}" has invalid dof=${descriptor.dof}; expected finite >= 0.`,
      );
    }
    this._auxIds.add(descriptor.id);
    this._auxTerms.push({
      ...descriptor,
      ...(descriptor.phenomena !== undefined ? { phenomena: [...descriptor.phenomena] } : {}),
    });
    return this;
  }

  get terms(): readonly EnergyTerm<S, C, G>[] {
    return this._terms;
  }

  get auxTerms(): readonly ProvenanceTermDescriptor[] {
    return this._auxTerms;
  }

  get disabledIds(): ReadonlySet<string> {
    return this._disabled;
  }

  termIds(): string[] {
    return this._terms.map((t) => t.id);
  }

  hasTerm(id: string): boolean {
    return this._termIndex.has(id);
  }

  getTerm(id: string): EnergyTerm<S, C, G> | undefined {
    const idx = this._termIndex.get(id);
    return idx === undefined ? undefined : this._terms[idx];
  }

  /** Disable a term in-place (for interactive exploration). Prefer `.without()` for pure ablations. */
  disable(id: string): this {
    this._disabled.add(id);
    return this;
  }

  /** Re-enable a previously disabled term in-place. */
  enable(id: string): this {
    this._disabled.delete(id);
    return this;
  }

  isDisabled(id: string): boolean {
    return this._disabled.has(id);
  }

  /**
   * Return a lightweight non-mutating view of this functional with the specified term ID(s)
   * disabled — ideal for automated Leave-One-Out (LOO) ablations.
   */
  without(ids: string | Iterable<string>): CompositeFreeEnergy<S, C, G> {
    const nextDisabled = new Set<string>(this._disabled);
    if (typeof ids === "string") {
      nextDisabled.add(ids);
    } else {
      for (const id of ids) {
        nextDisabled.add(id);
      }
    }
    return new CompositeFreeEnergy<S, C, G>(this._terms, this._auxTerms, {
      id: this.id,
      label: this.label,
      disabledIds: nextDisabled,
    });
  }

  /** Evaluate total Variational Free Energy across all active terms. */
  eval(
    state: S,
    ctx: C,
    disabled?: ReadonlySet<string> | Iterable<string>,
  ): number {
    const skip = normalizeDisabledSet(this._disabled, disabled);
    let total = 0;
    for (let i = 0; i < this._terms.length; i++) {
      const term = this._terms[i]!;
      if (skip.has(term.id)) continue;
      total += term.eval(state, ctx);
    }
    return total;
  }

  /**
   * Accumulate analytical gradients `grad F_k(state, ctx)` across all active terms into `out`.
   * Callers are responsible for zeroing `out` beforehand if a fresh gradient is desired.
   */
  grad(
    state: S,
    ctx: C,
    out: G,
    disabled?: ReadonlySet<string> | Iterable<string>,
  ): G {
    const skip = normalizeDisabledSet(this._disabled, disabled);
    for (let i = 0; i < this._terms.length; i++) {
      const term = this._terms[i]!;
      if (skip.has(term.id)) continue;
      term.grad(state, ctx, out);
    }
    return out;
  }

  /** Evaluate total energy along with per-term and per-provenance-tier decompositions. */
  evalBreakdown(
    state: S,
    ctx: C,
    disabled?: ReadonlySet<string> | Iterable<string>,
  ): EnergyBreakdown {
    const skip = normalizeDisabledSet(this._disabled, disabled);
    const byTerm: Record<string, number> = {};
    const byTier = emptyTierTotals();
    let total = 0;

    for (let i = 0; i < this._terms.length; i++) {
      const term = this._terms[i]!;
      if (skip.has(term.id)) {
        byTerm[term.id] = 0;
        continue;
      }
      const val = term.eval(state, ctx);
      byTerm[term.id] = val;
      byTier[term.provenance] += val;
      total += val;
    }

    return { total, byTerm, byTier };
  }

  /**
   * Produce a self-describing per-term energy (and optional isolated per-term gradient)
   * inspection payload suitable for pure UI provenance/force inspectors without importing
   * any engine internals.
   */
  evalTermBreakdown(
    state: S,
    ctx: C,
    options: EvalTermBreakdownOptions<G> = {},
  ): TermBreakdownReport<G> {
    const skip = normalizeDisabledSet(this._disabled, options.disabled);
    const byTier = emptyTierTotals();
    const entries: TermInspectionEntry<G>[] = [];
    let totalEnergy = 0;
    let activeCount = 0;
    let disabledCount = 0;
    let hasGraftDebt = false;

    for (let i = 0; i < this._terms.length; i++) {
      const term = this._terms[i]!;
      const enabled = !skip.has(term.id);
      if (!enabled) {
        disabledCount += 1;
        entries.push({
          id: term.id,
          label: term.label,
          equation: term.equation,
          ...(term.equationLatex !== undefined ? { equationLatex: term.equationLatex } : {}),
          ...(term.equationMathML !== undefined ? { equationMathML: term.equationMathML } : {}),
          ...(term.equationWhereMathML !== undefined
            ? { equationWhereMathML: term.equationWhereMathML }
            : {}),
          provenance: term.provenance,
          dof: term.dof,
          ...(term.constants !== undefined ? { constants: { ...term.constants } } : {}),
          exactGrad: term.exactGrad ?? true,
          enabled: false,
          energy: 0,
        });
        continue;
      }

      activeCount += 1;
      if (term.provenance === "T3_GRAFT_DEBT") {
        hasGraftDebt = true;
      }
      const energy = term.eval(state, ctx);
      totalEnergy += energy;
      byTier[term.provenance] += energy;

      let termGrad: G | undefined;
      if (options.createGrad) {
        termGrad = options.createGrad();
        term.grad(state, ctx, termGrad);
      }

      entries.push({
        id: term.id,
        label: term.label,
        equation: term.equation,
        ...(term.equationLatex !== undefined ? { equationLatex: term.equationLatex } : {}),
        ...(term.equationMathML !== undefined ? { equationMathML: term.equationMathML } : {}),
        ...(term.equationWhereMathML !== undefined
          ? { equationWhereMathML: term.equationWhereMathML }
          : {}),
        provenance: term.provenance,
        dof: term.dof,
        ...(term.constants !== undefined ? { constants: { ...term.constants } } : {}),
        exactGrad: term.exactGrad ?? true,
        enabled: true,
        energy,
        ...(termGrad !== undefined ? { grad: termGrad } : {}),
      });
    }

    if (!hasGraftDebt) {
      for (const aux of this._auxTerms) {
        if (!skip.has(aux.id) && aux.provenance === "T3_GRAFT_DEBT") {
          hasGraftDebt = true;
          break;
        }
      }
    }

    return {
      compositeId: this.id,
      compositeLabel: this.label,
      totalEnergy,
      byTier,
      activeCount,
      disabledCount,
      hasGraftDebt,
      terms: entries,
    };
  }

  /**
   * Auto-generate live provenance ledger descriptors directly from the registered terms.
   * Disabled terms are omitted by default so ablated models report their true active lineage.
   */
  describeProvenance(
    options: DescribeProvenanceOptions = {},
  ): ProvenanceTermDescriptor[] {
    const includeDisabled = options.includeDisabled ?? false;
    const includeAux = options.includeAux ?? true;
    const out: ProvenanceTermDescriptor[] = [];

    for (const term of this._terms) {
      if (!includeDisabled && this._disabled.has(term.id)) continue;
      out.push(describeEnergyTerm(term));
    }

    if (includeAux) {
      for (const aux of this._auxTerms) {
        if (!includeDisabled && this._disabled.has(aux.id)) continue;
        out.push({
          ...aux,
          ...(aux.phenomena !== undefined ? { phenomena: [...aux.phenomena] } : {}),
        });
      }
    }

    return out;
  }

  /** Return all active terms classified as `T3_GRAFT_DEBT`. */
  graftDebtTerms(): ProvenanceTermDescriptor[] {
    return this.describeProvenance().filter((t) => t.provenance === "T3_GRAFT_DEBT");
  }

  /** True if any active energy or auxiliary term carries `T3_GRAFT_DEBT`. */
  hasGraftDebt(): boolean {
    return this.graftDebtTerms().length > 0;
  }
}

/**
 * Convenience helper to define a strongly typed {@link EnergyTerm} with clean inference.
 */
export function defineEnergyTerm<S, C = undefined, G = Float64Array>(
  term: EnergyTerm<S, C, G>,
): EnergyTerm<S, C, G> {
  return term;
}

export interface AutodiffEnergyTermSpec<C = undefined> {
  readonly id: string;
  readonly label: string;
  readonly provenance: ProvenanceTier;
  readonly dof: number;
  readonly equation: string;
  readonly codeRef?: string;
  readonly notes?: string;
  readonly phenomena?: readonly string[];
  /**
   * Build the scalar Variational Free Energy expression on the reverse-mode AD `Tape`.
   * Both `eval()` and exact `grad()` are derived automatically from this single definition.
   */
  readonly build: (x: readonly Var[], ctx: C, tape: Tape) => Var;
}

/**
 * Construct an {@link EnergyTerm} over flat `Float64Array` states whose analytical gradient
 * is computed automatically via exact reverse-mode automatic differentiation (`Tape` / `Var`).
 */
export function createAutodiffEnergyTerm<C = undefined>(
  spec: AutodiffEnergyTermSpec<C>,
): EnergyTerm<Float64Array, C, Float64Array> {
  return {
    id: spec.id,
    label: spec.label,
    provenance: spec.provenance,
    dof: spec.dof,
    equation: spec.equation,
    exactGrad: true,
    ...(spec.codeRef !== undefined ? { codeRef: spec.codeRef } : {}),
    ...(spec.notes !== undefined ? { notes: spec.notes } : {}),
    ...(spec.phenomena !== undefined ? { phenomena: spec.phenomena } : {}),
    eval(state: Float64Array, ctx: C): number {
      const tape = new Tape();
      const vars = tape.variables(state);
      return spec.build(vars, ctx, tape).value;
    },
    grad(state: Float64Array, ctx: C, out: Float64Array): void {
      const tape = new Tape();
      const vars = tape.variables(state);
      const root = spec.build(vars, ctx, tape);
      tape.backward(root);
      for (let i = 0; i < vars.length; i++) {
        out[i] = out[i]! + tape.grad(vars[i]!);
      }
    },
  };
}

export type TierlessEnergyTerm<S, C = undefined, G = Float64Array> = Omit<
  EnergyTerm<S, C, G>,
  "provenance"
> & {
  readonly provenance?: ProvenanceTier;
};

export interface TieredCompositeSpec<S, C = undefined, G = Float64Array> {
  readonly id?: string;
  readonly label?: string;
  readonly disabledIds?: Iterable<string>;
  /** `T0_PURE_AIF`: Core Variational Free Energy & Bayesian inference terms */
  readonly inference?: readonly TierlessEnergyTerm<S, C, G>[];
  /** `T1_WORLD_PHYSICS`: Physical world & embodiment terms */
  readonly world?: readonly TierlessEnergyTerm<S, C, G>[];
  /** `T2_REGIME_PRIOR`: Explicit agent preferences & regime priors */
  readonly priors?: readonly TierlessEnergyTerm<S, C, G>[];
  /** `T3_GRAFT_DEBT`: Ad-hoc heuristics or grafted terms (omit when zero graft debt) */
  readonly grafts?: readonly TierlessEnergyTerm<S, C, G>[];
  /** Auxiliary non-gradient laws (world PDEs, Laplace curvature updates) */
  readonly aux?: readonly ProvenanceTermDescriptor[];
}

function assignTier<S, C, G>(
  terms: readonly TierlessEnergyTerm<S, C, G>[] | undefined,
  provenance: ProvenanceTier,
): EnergyTerm<S, C, G>[] {
  if (!terms) return [];
  return terms.map((term) => ({ ...term, provenance }));
}

/**
 * Compose a {@link CompositeFreeEnergy} by structural epistemic role rather than repeating
 * `provenance` tier strings on every term. Moving a term between buckets updates its tier cleanly.
 */
export function composeFreeEnergy<S, C = undefined, G = Float64Array>(
  spec: TieredCompositeSpec<S, C, G>,
): CompositeFreeEnergy<S, C, G> {
  const terms: EnergyTerm<S, C, G>[] = [
    ...assignTier(spec.inference, "T0_PURE_AIF"),
    ...assignTier(spec.world, "T1_WORLD_PHYSICS"),
    ...assignTier(spec.priors, "T2_REGIME_PRIOR"),
    ...assignTier(spec.grafts, "T3_GRAFT_DEBT"),
  ];
  return new CompositeFreeEnergy<S, C, G>(terms, spec.aux ?? [], {
    ...(spec.id !== undefined ? { id: spec.id } : {}),
    ...(spec.label !== undefined ? { label: spec.label } : {}),
    ...(spec.disabledIds !== undefined ? { disabledIds: spec.disabledIds } : {}),
  });
}

export interface BoundAutodiffTermSpec<
  Env,
  Consts extends Record<string, number> = Record<string, never>,
> {
  readonly id: string;
  readonly label: string;
  readonly provenance?: ProvenanceTier;
  /** Declared fixed constants; injected into `formula(env, constants)` and auto-counted as `dof`. */
  readonly constants?: Consts;
  /** Optional explicit DoF override; defaults to `Object.keys(constants ?? {}).length`. */
  readonly dof?: number;
  readonly equation: string;
  readonly codeRef?: string;
  readonly notes?: string;
  readonly phenomena?: readonly string[];
  /**
   * Forward Variational Free Energy formula evaluated on a domain-specific AD environment `Env`.
   * Both `eval()` and `grad()` execute this single expression via `Tape.backward()`.
   */
  readonly formula: (env: Env, constants: Readonly<Consts>) => Var;
}

export interface BoundAutodiffTermBuilder<S, C, G, Env> {
  <Consts extends Record<string, number> = Record<string, never>>(
    spec: BoundAutodiffTermSpec<Env, Consts> & { readonly provenance: ProvenanceTier },
  ): EnergyTerm<S, C, G>;
  <Consts extends Record<string, number> = Record<string, never>>(
    spec: BoundAutodiffTermSpec<Env, Consts> & { readonly provenance?: undefined },
  ): TierlessEnergyTerm<S, C, G>;
}

export interface AutodiffEnvAdapter<S, C, G, Env> {
  readonly createEnv: (tape: Tape, state: S, ctx: C) => Env;
  readonly scatterGrad: (tape: Tape, env: Env, out: G) => void;
}

/**
 * Create a model-specific {@link EnergyTerm} binder powered by reverse-mode autodiff (`Tape` / `Var`).
 * Unlike {@link createAutodiffEnergyTerm} (which assumes flat `Float64Array` state & gradients),
 * this adapter lifts structured model state `(S, C)` into a rich differentiable `Env`, injects
 * declared fixed `constants` (auto-counting `dof`), and scatters `Tape` adjoints back into `G`.
 */
export function createAutodiffTermFactory<S, C, G, Env>(
  adapter: AutodiffEnvAdapter<S, C, G, Env>,
): BoundAutodiffTermBuilder<S, C, G, Env> {
  return (<Consts extends Record<string, number> = Record<string, never>>(
    spec: BoundAutodiffTermSpec<Env, Consts>,
  ): TierlessEnergyTerm<S, C, G> => {
    const constants = spec.constants
      ? ({ ...spec.constants } as Readonly<Consts>)
      : ({} as Readonly<Consts>);
    const constKeys = Object.keys(constants);
    const dof = spec.dof ?? constKeys.length;

    return {
      id: spec.id,
      label: spec.label,
      ...(spec.provenance !== undefined ? { provenance: spec.provenance } : {}),
      dof,
      ...(constKeys.length > 0 ? { constants } : {}),
      equation: spec.equation,
      exactGrad: true,
      ...(spec.codeRef !== undefined ? { codeRef: spec.codeRef } : {}),
      ...(spec.notes !== undefined ? { notes: spec.notes } : {}),
      ...(spec.phenomena !== undefined ? { phenomena: spec.phenomena } : {}),
      eval(state: S, ctx: C): number {
        const tape = new Tape();
        const env = adapter.createEnv(tape, state, ctx);
        return spec.formula(env, constants).value;
      },
      grad(state: S, ctx: C, out: G): void {
        const tape = new Tape();
        const env = adapter.createEnv(tape, state, ctx);
        const root = spec.formula(env, constants);
        tape.backward(root);
        adapter.scatterGrad(tape, env, out);
      },
    };
  }) as BoundAutodiffTermBuilder<S, C, G, Env>;
}

export interface BoundExprTermSpec<TZeroGuard extends string = string> {
  readonly id: string;
  readonly label: string;
  readonly provenance?: ProvenanceTier;
  /** Structural scope used by CPU & GPU compilers to auto-dispatch `local` vs `peer`/`body`/`field` terms. */
  readonly scope?: EnergyTermScope;
  /** Optional formula symbol name whose positivity skips evaluation (`symbol > 0`). */
  readonly zeroGuard?: TZeroGuard;
  /** Pure mathematical formula parsed once into an `Expr` AST (single source of truth). */
  readonly formula: string;
  /** Declared fixed constants required by `formula`; audited and auto-counted into `dof`. */
  readonly constants?: Readonly<Record<string, number>>;
  /** Optional explicit DoF override; defaults to used constant count from `formula`. */
  readonly dof?: number;
  /** Pretty-printing options (symbol overrides, clean domain labels, `let` expansion). */
  readonly format?: FormatExprOptions;
  readonly codeRef?: string;
  readonly notes?: string;
  readonly phenomena?: readonly string[];
}

export interface BoundExprTermBuilder<S, C, G, TZeroGuard extends string = string> {
  (spec: BoundExprTermSpec<TZeroGuard> & { readonly provenance: ProvenanceTier }): EnergyTerm<
    S,
    C,
    G
  >;
  (spec: BoundExprTermSpec<TZeroGuard> & { readonly provenance?: undefined }): TierlessEnergyTerm<
    S,
    C,
    G
  >;
}

export interface ExprEnvAdapter<S, C, G, Env extends ExprEvalEnv> {
  /** Default symbol/domain formatting applied to every term created by this factory. */
  readonly defaultFormat?: FormatExprOptions;
  /** Human-readable source label shown in binding error hints (e.g. `"adEnv.ts (createEnv)"`). */
  readonly envLabel?: string;
  /** Declarative environment schema validated statically at term-definition time. */
  readonly envSchema?: ExprEnvSchema;
  readonly createEnv: (
    tape: Tape,
    state: S,
    ctx: C,
    constants: Readonly<Record<string, number>>,
  ) => Env;
  readonly scatterGrad: (tape: Tape, env: Env, out: G) => void;
}

/**
 * Create a model-specific {@link EnergyTerm} binder whose `formula` is a pure mathematical
 * expression string parsed into an {@link Expr} AST. One source yields `eval()`, exact `grad()`
 * via `Tape.backward()`, audited `dof` from used constants, and auto-generated Unicode/LaTeX/MathML.
 */
export function createExprTermFactory<
  S,
  C,
  G,
  Env extends ExprEvalEnv,
  TZeroGuard extends string = string,
>(adapter: ExprEnvAdapter<S, C, G, Env>): BoundExprTermBuilder<S, C, G, TZeroGuard> {
  let runtimeSchemaChecked = false;
  const checkRuntimeOnce = (env: Env): void => {
    if (!runtimeSchemaChecked && adapter.envSchema) {
      runtimeSchemaChecked = true;
      validateRuntimeEnvAgainstSchema(env, adapter.envSchema, adapter.envLabel);
    }
  };

  return ((spec: BoundExprTermSpec<TZeroGuard>): TierlessEnergyTerm<S, C, G> => {
    const ast = simplifyExpr(parseExpr(spec.formula));
    const constants = spec.constants ? { ...spec.constants } : {};
    const audit = extractUsedConstants(ast, constants);
    if (audit.unused.length > 0) {
      throw new Error(
        `Energy term "${spec.id}" declared unused constant(s): [${audit.unused.join(", ")}].`,
      );
    }
    if (adapter.envSchema) {
      validateExprBindings(ast, adapter.envSchema, audit.used, {
        termId: spec.id,
        envLabel: adapter.envLabel,
      });
    }
    const evalCtx = { termId: spec.id, envLabel: adapter.envLabel };
    const constKeys = Object.keys(audit.used);
    const dof = spec.dof ?? audit.dof;

    const format: FormatExprOptions | undefined =
      adapter.defaultFormat || spec.format
        ? {
            ...adapter.defaultFormat,
            ...spec.format,
            ...(adapter.defaultFormat?.symbols || spec.format?.symbols
              ? { symbols: { ...adapter.defaultFormat?.symbols, ...spec.format?.symbols } }
              : {}),
            ...(adapter.defaultFormat?.domains || spec.format?.domains
              ? { domains: { ...adapter.defaultFormat?.domains, ...spec.format?.domains } }
              : {}),
          }
        : undefined;

    const equation = formatUnicode(ast, format).full;
    const equationLatex = formatLatex(ast, format).full;
    const mml = formatMathML(ast, format);
    const equationWhereMathML =
      mml.where.length > 0 ? mml.where.map((w) => ({ name: w.name, mathml: w.mathml })) : undefined;

    return {
      id: spec.id,
      label: spec.label,
      ...(spec.provenance !== undefined ? { provenance: spec.provenance } : {}),
      ...(spec.scope !== undefined ? { scope: spec.scope } : {}),
      ...(spec.zeroGuard !== undefined ? { zeroGuard: spec.zeroGuard } : {}),
      dof,
      ...(constKeys.length > 0 ? { constants: audit.used } : {}),
      equation,
      equationLatex,
      equationMathML: mml.main,
      ...(equationWhereMathML !== undefined ? { equationWhereMathML } : {}),
      expr: ast,
      exactGrad: true,
      ...(spec.codeRef !== undefined ? { codeRef: spec.codeRef } : {}),
      ...(spec.notes !== undefined ? { notes: spec.notes } : {}),
      ...(spec.phenomena !== undefined ? { phenomena: spec.phenomena } : {}),
      eval(state: S, ctx: C): number {
        const tape = new Tape();
        const env = adapter.createEnv(tape, state, ctx, audit.used);
        checkRuntimeOnce(env);
        return evalExprOnTape(ast, tape, env, evalCtx).value;
      },
      grad(state: S, ctx: C, out: G): void {
        const tape = new Tape();
        const env = adapter.createEnv(tape, state, ctx, audit.used);
        checkRuntimeOnce(env);
        const root = evalExprOnTape(ast, tape, env, evalCtx);
        tape.backward(root);
        adapter.scatterGrad(tape, env, out);
      },
    };
  }) as BoundExprTermBuilder<S, C, G, TZeroGuard>;
}

/**
 * Exhaustiveness guard ensuring every term in `allTermIds` is wired into a backend (no silent
 * skipped terms) and flagging stale/unknown handled IDs.
 */
export function assertAllTermsHandled(
  allTermIds: readonly string[],
  handledTermIds: Iterable<string>,
  backendLabel: string,
  hint?: string,
): void {
  const allSet = new Set(allTermIds);
  const handledSet = new Set(handledTermIds);
  const missing = allTermIds.filter((id) => !handledSet.has(id));
  const extra = [...handledSet].filter((id) => !allSet.has(id));

  if (missing.length > 0 || extra.length > 0) {
    const parts: string[] = [];
    if (missing.length > 0) {
      parts.push(`unhandled term(s): [${missing.join(", ")}]`);
    }
    if (extra.length > 0) {
      parts.push(`unknown/stale term(s): [${extra.join(", ")}]`);
    }
    const defaultHint = `Either tag new single-agent terms with scope: "local" for auto-compilation or wire them explicitly in ${backendLabel}.`;
    throw new Error(
      `[${backendLabel}] Term exhaustiveness mismatch (${parts.join("; ")}). ${hint ?? defaultHint}`,
    );
  }
}

