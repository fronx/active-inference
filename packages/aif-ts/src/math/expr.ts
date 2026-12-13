/**
 * Symbolic Mathematical Expression AST (`Expr`) for Active Inference VFE Equations.
 *
 * Single source of truth for:
 * - Algebraic simplification (`simplifyExpr`)
 * - Free symbol & declared constant extraction (`collectFreeSymbols`, `extractUsedConstants`)
 * - Precedence-aware mathematical pretty-printing (`formatLatex`, `formatUnicode`, `toLatex`, `toUnicode`)
 * - Exact reverse-mode automatic differentiation on `Tape` (`evalExprOnTape`)
 *
 * Zero runtime dependencies; Float64 precision.
 */

import type { Tape, Var } from "./diff.js";
import { VarVec2, type ReadonlyVec2 } from "./vec2.js";

export type BuiltinFn =
  | "sq"
  | "sqrt"
  | "exp"
  | "log"
  | "sin"
  | "cos"
  | "tanh"
  | "sigmoid"
  | "softplus"
  | "logCosh"
  | "abs"
  | "welsch"
  | "kl"
  | "klGradW"
  | "max"
  | "min"
  | "clamp";

export type Expr =
  | { readonly kind: "lit"; readonly value: number }
  | { readonly kind: "sym"; readonly name: string }
  | { readonly kind: "neg"; readonly arg: Expr }
  | {
      readonly kind: "bin";
      readonly op: "+" | "-" | "*" | "/" | "^";
      readonly left: Expr;
      readonly right: Expr;
    }
  | { readonly kind: "comp"; readonly vec: Expr; readonly axis: "x" | "y" }
  | { readonly kind: "norm"; readonly arg: Expr }
  | { readonly kind: "posPart"; readonly arg: Expr }
  | { readonly kind: "call"; readonly fn: BuiltinFn; readonly args: readonly Expr[] }
  | { readonly kind: "let"; readonly name: string; readonly value: Expr; readonly body: Expr }
  | {
      readonly kind: "agg";
      readonly op: "sum" | "mean" | "logSumExp";
      readonly indexVar: string;
      readonly domain: string;
      readonly body: Expr;
    };

// ---------------------------------------------------------------------------
// AST Constructors
// ---------------------------------------------------------------------------

export function lit(value: number): Expr {
  return { kind: "lit", value };
}

export function sym(name: string): Expr {
  return { kind: "sym", name };
}

export function neg(arg: Expr): Expr {
  return { kind: "neg", arg };
}

export function bin(op: "+" | "-" | "*" | "/" | "^", left: Expr, right: Expr): Expr {
  return { kind: "bin", op, left, right };
}

export function comp(vec: Expr, axis: "x" | "y"): Expr {
  return { kind: "comp", vec, axis };
}

export function norm(arg: Expr): Expr {
  return { kind: "norm", arg };
}

export function posPart(arg: Expr): Expr {
  return { kind: "posPart", arg };
}

export function call(fn: BuiltinFn, args: readonly Expr[]): Expr {
  return { kind: "call", fn, args };
}

export function letExpr(name: string, value: Expr, body: Expr): Expr {
  return { kind: "let", name, value, body };
}

export function agg(
  op: "sum" | "mean" | "logSumExp",
  indexVar: string,
  domain: string,
  body: Expr,
): Expr {
  return { kind: "agg", op, indexVar, domain, body };
}

// ---------------------------------------------------------------------------
// Free Symbols & Used Constant Extraction
// ---------------------------------------------------------------------------

function walkFreeSymbols(expr: Expr, bound: Set<string>, out: Set<string>): void {
  switch (expr.kind) {
    case "lit":
      return;
    case "sym":
      if (!bound.has(expr.name)) {
        out.add(expr.name);
      }
      return;
    case "neg":
    case "norm":
    case "posPart":
      walkFreeSymbols(expr.arg, bound, out);
      return;
    case "comp":
      walkFreeSymbols(expr.vec, bound, out);
      return;
    case "bin":
      walkFreeSymbols(expr.left, bound, out);
      walkFreeSymbols(expr.right, bound, out);
      return;
    case "call":
      for (const a of expr.args) walkFreeSymbols(a, bound, out);
      return;
    case "let": {
      walkFreeSymbols(expr.value, bound, out);
      const next = new Set(bound);
      next.add(expr.name);
      walkFreeSymbols(expr.body, next, out);
      return;
    }
    case "agg": {
      const next = new Set(bound);
      next.add(expr.indexVar);
      walkFreeSymbols(expr.body, next, out);
      return;
    }
  }
}

/** Collect all free symbol names referenced in `expr` (excluding shadowed `let`/`agg` binders). */
export function collectFreeSymbols(expr: Expr): Set<string> {
  const out = new Set<string>();
  walkFreeSymbols(expr, new Set<string>(), out);
  return out;
}

// ---------------------------------------------------------------------------
// Static & Runtime Binding Validation + Symbol Suggestions
// ---------------------------------------------------------------------------

export interface ExprDomainSchema {
  readonly scalars?: readonly string[];
  readonly vectors?: readonly string[];
}

export interface ExprEnvSchema {
  readonly scalars?: readonly string[];
  readonly vectors?: readonly string[];
  readonly domains?: Readonly<Record<string, ExprDomainSchema>>;
}

export interface ExprValidationContext {
  readonly termId?: string;
  readonly envLabel?: string;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const dp: number[] = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    let prev = dp[0]!;
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = dp[j]!;
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j]! + 1, dp[j - 1]! + 1, prev + cost);
      prev = cur;
    }
  }
  return dp[n]!;
}

/** Rank candidate symbol/domain names closest to `name` for actionable error hints. */
export function suggestSimilarSymbols(
  name: string,
  candidates: Iterable<string>,
  maxResults = 3,
): string[] {
  const targetLow = name.toLowerCase();
  const targetNorm = targetLow.replaceAll("_", "");
  const targetHead = targetLow.includes("_") ? targetLow.slice(0, targetLow.indexOf("_")) : "";
  const scored: Array<{ readonly sym: string; readonly score: number }> = [];
  const seen = new Set<string>();

  for (const cand of candidates) {
    if (seen.has(cand) || cand === name) continue;
    seen.add(cand);
    const candLow = cand.toLowerCase();
    const candNorm = candLow.replaceAll("_", "");
    const candHead = candLow.includes("_") ? candLow.slice(0, candLow.indexOf("_")) : "";
    const dist = levenshtein(targetLow, candLow);
    const normDist = levenshtein(targetNorm, candNorm);
    let score = Math.min(dist, normDist + 0.25);
    if (candNorm === targetNorm) {
      score = 0;
    } else if (targetHead.length >= 2 && targetHead === candHead) {
      score = Math.min(score, 2.1 + dist * 0.05);
    } else if (
      Math.min(targetNorm.length, candNorm.length) >= 3 &&
      (candNorm.includes(targetNorm) || targetNorm.includes(candNorm))
    ) {
      score = Math.min(score, 2.3 + dist * 0.05);
    }
    if (score <= 2.6) {
      scored.push({ sym: cand, score });
    }
  }

  scored.sort((a, b) => a.score - b.score || a.sym.localeCompare(b.sym));
  return scored.slice(0, maxResults).map((s) => s.sym);
}

function formatCtxPrefix(ctx?: ExprValidationContext): string {
  return ctx?.termId ? `[${ctx.termId}] ` : "";
}

function formatUnboundSymbolMessage(
  name: string,
  candidates: Iterable<string>,
  ctx?: ExprValidationContext,
  constantsHint = true,
): string {
  const suggestions = suggestSimilarSymbols(name, candidates);
  const didYouMean =
    suggestions.length > 0 ? ` (did you mean ${suggestions.map((s) => `"${s}"`).join(" or ")}?)` : "";
  const where = ctx?.envLabel ?? "createEnv()";
  const tail = constantsHint
    ? ` Bind "${name}" in ${where} or declare it in constants: { ${name}: ... }.`
    : ` Add a symbolMap entry for "${name}" or declare it in constants.`;
  return `${formatCtxPrefix(ctx)}Unbound symbol "${name}"${didYouMean}.${tail}`;
}

function formatUnboundDomainMessage(
  domain: string,
  op: string,
  indexVar: string,
  availableDomains: Iterable<string>,
  ctx?: ExprValidationContext,
): string {
  const availList = [...availableDomains];
  const suggestions = suggestSimilarSymbols(domain, availList);
  const didYouMean =
    suggestions.length > 0 ? ` (did you mean ${suggestions.map((s) => `"${s}"`).join(" or ")}?)` : "";
  const where = ctx?.envLabel ?? "createEnv().domains";
  const availStr = availList.length > 0 ? availList.join(", ") : "<none>";
  return `${formatCtxPrefix(ctx)}Unknown domain "${domain}" in ${op}(${indexVar} in ${domain}, ...)${didYouMean}. Available domains: [${availStr}]. Bind it in ${where}.`;
}

type ExprValueType = "scalar" | "vector";

/**
 * Statically validate that every symbol, vector component, and aggregation domain referenced
 * in `expr` is declared in `constants` or `schema` (including inside currently empty domains).
 */
export function validateExprBindings(
  expr: Expr,
  schema: ExprEnvSchema,
  constants: Readonly<Record<string, number>> = {},
  ctx: ExprValidationContext = {},
): void {
  const baseScalars = new Set<string>([...Object.keys(constants), ...(schema.scalars ?? [])]);
  const baseVectors = new Set<string>(schema.vectors ?? []);
  const domains = schema.domains ?? {};
  const prefix = formatCtxPrefix(ctx);

  const check = (
    node: Expr,
    scalars: ReadonlySet<string>,
    vectors: ReadonlySet<string>,
  ): ExprValueType => {
    switch (node.kind) {
      case "lit":
        return "scalar";

      case "sym": {
        if (scalars.has(node.name)) return "scalar";
        if (vectors.has(node.name)) return "vector";
        throw new Error(formatUnboundSymbolMessage(node.name, [...scalars, ...vectors], ctx, true));
      }

      case "neg":
        return check(node.arg, scalars, vectors);

      case "comp": {
        const t = check(node.vec, scalars, vectors);
        if (t !== "vector") {
          throw new Error(`${prefix}Cannot access .${node.axis} on scalar expression.`);
        }
        return "scalar";
      }

      case "norm": {
        const t = check(node.arg, scalars, vectors);
        if (t !== "vector") {
          throw new Error(`${prefix}Norm ||...|| requires a 2D vector argument.`);
        }
        return "scalar";
      }

      case "posPart": {
        const t = check(node.arg, scalars, vectors);
        if (t !== "scalar") {
          throw new Error(`${prefix}Positive part [...]_+ requires a scalar argument.`);
        }
        return "scalar";
      }

      case "call": {
        for (const a of node.args) {
          const t = check(a, scalars, vectors);
          if (t !== "scalar") {
            throw new Error(`${prefix}Function "${node.fn}" requires scalar arguments.`);
          }
        }
        return "scalar";
      }

      case "bin": {
        if (
          node.op === "^" &&
          node.left.kind === "norm" &&
          node.right.kind === "lit" &&
          node.right.value === 2
        ) {
          const vecT = check(node.left.arg, scalars, vectors);
          if (vecT !== "vector") {
            throw new Error(`${prefix}Squared norm ||...||^2 requires a 2D vector argument.`);
          }
          return "scalar";
        }
        const lt = check(node.left, scalars, vectors);
        const rt = check(node.right, scalars, vectors);
        switch (node.op) {
          case "+":
          case "-":
            if (lt !== rt) {
              throw new Error(`${prefix}Cannot ${node.op === "+" ? "add" : "subtract"} scalar and vector in Expr.`);
            }
            return lt;
          case "*":
            if (lt === "scalar" && rt === "scalar") return "scalar";
            if (lt !== rt) return "vector";
            throw new Error(`${prefix}Cannot multiply two vectors with '*' (use dot product instead).`);
          case "/":
            if (rt !== "scalar") {
              throw new Error(`${prefix}Cannot divide by a vector in Expr.`);
            }
            return lt;
          case "^":
            if (lt !== "scalar" || rt !== "scalar") {
              throw new Error(`${prefix}Exponentiation '^' requires scalar operands (or ||vec||^p).`);
            }
            return "scalar";
        }
      }

      case "let": {
        const valT = check(node.value, scalars, vectors);
        const nextScalars = new Set(scalars);
        const nextVectors = new Set(vectors);
        if (valT === "vector") {
          nextScalars.delete(node.name);
          nextVectors.add(node.name);
        } else {
          nextVectors.delete(node.name);
          nextScalars.add(node.name);
        }
        return check(node.body, nextScalars, nextVectors);
      }

      case "agg": {
        const domSchema = domains[node.domain];
        if (!domSchema) {
          throw new Error(
            formatUnboundDomainMessage(node.domain, node.op, node.indexVar, Object.keys(domains), ctx),
          );
        }
        const nextScalars = new Set(scalars);
        const nextVectors = new Set(vectors);
        for (const s of domSchema.scalars ?? []) {
          nextVectors.delete(s);
          nextScalars.add(s);
        }
        for (const v of domSchema.vectors ?? []) {
          nextScalars.delete(v);
          nextVectors.add(v);
        }
        const bodyT = check(node.body, nextScalars, nextVectors);
        if (bodyT !== "scalar") {
          throw new Error(`${prefix}${node.op}(${node.indexVar} in ${node.domain}, ...) body must evaluate to a scalar.`);
        }
        return "scalar";
      }
    }
  };

  const rootT = check(expr, baseScalars, baseVectors);
  if (rootT !== "scalar") {
    throw new Error(`${prefix}Root Expr must evaluate to a scalar, got a 2D vector.`);
  }
}

/**
 * Verify that a runtime `ExprEvalEnv` produced by `createEnv()` supplies every scalar, vector,
 * and domain declared in `schema` (preventing schema drift).
 */
export function validateRuntimeEnvAgainstSchema(
  env: ExprEvalEnv,
  schema: ExprEnvSchema,
  envLabel = "createEnv()",
): void {
  const scalars = env.scalars ?? {};
  const vectors = env.vectors ?? {};
  const domains = env.domains ?? {};
  const missing: string[] = [];

  for (const s of schema.scalars ?? []) {
    if (!(s in scalars)) missing.push(`scalars.${s}`);
  }
  for (const v of schema.vectors ?? []) {
    if (!(v in vectors)) missing.push(`vectors.${v}`);
  }
  for (const d of Object.keys(schema.domains ?? {})) {
    if (!(d in domains)) missing.push(`domains.${d}`);
  }

  if (missing.length > 0) {
    throw new Error(
      `${envLabel} omitted key(s) declared in envSchema: [${missing.join(", ")}]. Return them from ${envLabel} or remove stale keys from envSchema.`,
    );
  }
}

/**
 * Audit a dictionary of declared fixed constants against `expr` and auto-compute `dof`
 * from only the constants actually referenced in the expression.
 */
export function extractUsedConstants(
  expr: Expr,
  declared: Readonly<Record<string, number>>,
): {
  readonly used: Readonly<Record<string, number>>;
  readonly unused: readonly string[];
  readonly dof: number;
} {
  const free = collectFreeSymbols(expr);
  const used: Record<string, number> = {};
  const unused: string[] = [];
  for (const [k, v] of Object.entries(declared)) {
    if (free.has(k)) {
      used[k] = v;
    } else {
      unused.push(k);
    }
  }
  return { used, unused, dof: Object.keys(used).length };
}

// ---------------------------------------------------------------------------
// Local Algebraic Simplifier
// ---------------------------------------------------------------------------

function collectAllSymbolsForDeadLet(expr: Expr, bound: Set<string>, out: Set<string>): void {
  walkFreeSymbols(expr, bound, out);
}

/** Apply local algebraic identity & constant-folding rules bottom-up without mutating semantics. */
export function simplifyExpr(expr: Expr): Expr {
  switch (expr.kind) {
    case "lit":
    case "sym":
      return expr;
    case "neg": {
      const arg = simplifyExpr(expr.arg);
      if (arg.kind === "lit") return lit(-arg.value);
      if (arg.kind === "neg") return arg.arg;
      return neg(arg);
    }
    case "comp":
      return comp(simplifyExpr(expr.vec), expr.axis);
    case "norm":
      return norm(simplifyExpr(expr.arg));
    case "posPart": {
      const arg = simplifyExpr(expr.arg);
      if (arg.kind === "lit") return lit(Math.max(0, arg.value));
      return posPart(arg);
    }
    case "call":
      return call(
        expr.fn,
        expr.args.map((a) => simplifyExpr(a)),
      );
    case "let": {
      const value = simplifyExpr(expr.value);
      const body = simplifyExpr(expr.body);
      const freeInBody = new Set<string>();
      collectAllSymbolsForDeadLet(body, new Set<string>(), freeInBody);
      if (!freeInBody.has(expr.name)) {
        return body;
      }
      return letExpr(expr.name, value, body);
    }
    case "agg":
      return agg(expr.op, expr.indexVar, expr.domain, simplifyExpr(expr.body));
    case "bin": {
      const left = simplifyExpr(expr.left);
      const right = simplifyExpr(expr.right);

      if (left.kind === "lit" && right.kind === "lit") {
        switch (expr.op) {
          case "+":
            return lit(left.value + right.value);
          case "-":
            return lit(left.value - right.value);
          case "*":
            return lit(left.value * right.value);
          case "/":
            if (right.value !== 0 && Number.isInteger(left.value / right.value)) {
              return lit(left.value / right.value);
            }
            break;
          case "^":
            return lit(Math.pow(left.value, right.value));
        }
      }

      switch (expr.op) {
        case "+":
          if (left.kind === "lit" && left.value === 0) return right;
          if (right.kind === "lit" && right.value === 0) return left;
          if (right.kind === "neg") return simplifyExpr(bin("-", left, right.arg));
          if (right.kind === "lit" && right.value < 0) return bin("-", left, lit(-right.value));
          return bin("+", left, right);
        case "-":
          if (right.kind === "lit" && right.value === 0) return left;
          if (left.kind === "lit" && left.value === 0) return simplifyExpr(neg(right));
          if (right.kind === "neg") return simplifyExpr(bin("+", left, right.arg));
          if (right.kind === "lit" && right.value < 0) return bin("+", left, lit(-right.value));
          return bin("-", left, right);
        case "*":
          if ((left.kind === "lit" && left.value === 0) || (right.kind === "lit" && right.value === 0)) {
            return lit(0);
          }
          if (left.kind === "lit" && left.value === 1) return right;
          if (right.kind === "lit" && right.value === 1) return left;
          if (left.kind === "lit" && left.value === -1) return simplifyExpr(neg(right));
          if (right.kind === "lit" && right.value === -1) return simplifyExpr(neg(left));
          return bin("*", left, right);
        case "/":
          if (left.kind === "lit" && left.value === 0) return lit(0);
          if (right.kind === "lit" && right.value === 1) return left;
          if (right.kind === "lit" && right.value === -1) return simplifyExpr(neg(left));
          return bin("/", left, right);
        case "^":
          if (right.kind === "lit" && right.value === 0) return lit(1);
          if (right.kind === "lit" && right.value === 1) return left;
          return bin("^", left, right);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pretty-Printing (LaTeX & Unicode)
// ---------------------------------------------------------------------------

export interface FormatExprOptions {
  readonly expand?: "none" | "all" | readonly string[];
  readonly symbols?: Readonly<Record<string, string>>;
  readonly domains?: Readonly<Record<string, string>>;
}

export interface FormattedWhereClause {
  readonly name: string;
  readonly symbol: string;
  readonly expr: string;
}

export interface FormattedExpr {
  readonly main: string;
  readonly where: readonly FormattedWhereClause[];
  readonly full: string;
}

const GREEK_LATEX: Readonly<Record<string, string>> = {
  pi: "\\pi",
  Pi: "\\Pi",
  ell: "\\ell",
  gamma: "\\gamma",
  kappa: "\\kappa",
  sigma: "\\sigma",
  beta: "\\beta",
  eta: "\\eta",
  alpha: "\\alpha",
  lambda: "\\lambda",
  tau: "\\tau",
  psi: "\\psi",
  rho: "\\rho",
  Delta: "\\Delta",
};

const GREEK_UNICODE: Readonly<Record<string, string>> = {
  pi: "π",
  Pi: "Π",
  ell: "ℓ",
  gamma: "γ",
  kappa: "κ",
  sigma: "σ",
  beta: "β",
  eta: "η",
  alpha: "α",
  lambda: "λ",
  tau: "τ",
  psi: "ψ",
  rho: "ρ",
  Delta: "Δ",
};

function formatSubscriptPartLatex(sub: string): string {
  return sub.length <= 2 ? sub : `\\mathrm{${sub}}`;
}

function formatSubscriptLatex(sub: string): string {
  const part = formatSubscriptPartLatex(sub);
  return sub.length === 1 ? part : `{${part}}`;
}

function formatHeadLatex(head: string, tail?: string): string {
  if (tail !== undefined && head === "pi" && tail !== "ij" && tail !== "w") {
    return "\\Pi";
  }
  if (GREEK_LATEX[head]) return GREEK_LATEX[head]!;
  return head.length > 1 ? `\\mathrm{${head}}` : head;
}

function formatSymbolLatex(name: string, overrides?: Readonly<Record<string, string>>): string {
  if (overrides && overrides[name] !== undefined) return overrides[name]!;
  const idx = name.indexOf("_");
  if (idx === -1) {
    return formatHeadLatex(name);
  }
  const head = name.slice(0, idx);
  const tail = name.slice(idx + 1);
  return `${formatHeadLatex(head, tail)}_${formatSubscriptLatex(tail)}`;
}

function formatDomainLabelLatex(
  raw: string | undefined,
  indexVar: string,
  domain: string,
): string {
  if (!raw) return `${indexVar} \\in \\mathrm{${domain}}`;
  return raw.replaceAll("≠", "\\neq").replaceAll("∈", "\\in");
}

function formatSymbolUnicode(name: string, overrides?: Readonly<Record<string, string>>): string {
  if (overrides && overrides[name] !== undefined) return overrides[name]!;
  const idx = name.indexOf("_");
  if (idx === -1) {
    return GREEK_UNICODE[name] ?? name;
  }
  const head = name.slice(0, idx);
  const tail = name.slice(idx + 1);
  const headUni =
    head === "pi" && tail !== "ij" && tail !== "w"
      ? "Π"
      : (GREEK_UNICODE[head] ?? head);
  return `${headUni}_${tail}`;
}

function shouldExpandLet(name: string, expand: FormatExprOptions["expand"]): boolean {
  if (expand === "all") return true;
  if (Array.isArray(expand)) return expand.includes(name);
  return false;
}

function substituteSym(expr: Expr, name: string, replacement: Expr): Expr {
  switch (expr.kind) {
    case "lit":
      return expr;
    case "sym":
      return expr.name === name ? replacement : expr;
    case "neg":
      return neg(substituteSym(expr.arg, name, replacement));
    case "bin":
      return bin(expr.op, substituteSym(expr.left, name, replacement), substituteSym(expr.right, name, replacement));
    case "comp":
      return comp(substituteSym(expr.vec, name, replacement), expr.axis);
    case "norm":
      return norm(substituteSym(expr.arg, name, replacement));
    case "posPart":
      return posPart(substituteSym(expr.arg, name, replacement));
    case "call":
      return call(
        expr.fn,
        expr.args.map((a) => substituteSym(a, name, replacement)),
      );
    case "let":
      return letExpr(
        expr.name,
        substituteSym(expr.value, name, replacement),
        expr.name === name ? expr.body : substituteSym(expr.body, name, replacement),
      );
    case "agg":
      return expr.indexVar === name
        ? expr
        : agg(expr.op, expr.indexVar, expr.domain, substituteSym(expr.body, name, replacement));
  }
}

function expandLets(expr: Expr, expand: FormatExprOptions["expand"]): Expr {
  switch (expr.kind) {
    case "lit":
    case "sym":
      return expr;
    case "neg":
      return neg(expandLets(expr.arg, expand));
    case "bin":
      return bin(expr.op, expandLets(expr.left, expand), expandLets(expr.right, expand));
    case "comp":
      return comp(expandLets(expr.vec, expand), expr.axis);
    case "norm":
      return norm(expandLets(expr.arg, expand));
    case "posPart":
      return posPart(expandLets(expr.arg, expand));
    case "call":
      return call(
        expr.fn,
        expr.args.map((a) => expandLets(a, expand)),
      );
    case "agg":
      return agg(expr.op, expr.indexVar, expr.domain, expandLets(expr.body, expand));
    case "let": {
      const val = expandLets(expr.value, expand);
      const body = expandLets(expr.body, expand);
      if (shouldExpandLet(expr.name, expand)) {
        return substituteSym(body, expr.name, val);
      }
      return letExpr(expr.name, val, body);
    }
  }
}

const PREC_ADD = 10;
const PREC_MUL = 20;
const PREC_NEG = 25;
const PREC_POW = 30;
const PREC_ATOM = 40;

function wrapIf(str: string, cond: boolean): string {
  return cond ? `\\left(${str}\\right)` : str;
}

function wrapUniIf(str: string, cond: boolean): string {
  return cond ? `(${str})` : str;
}

function formatNum(v: number): string {
  if (Object.is(v, -0)) return "0";
  return Number.isInteger(v) ? String(v) : String(v);
}

function isSimpleFractionLit(left: Expr, right: Expr): [number, number] | null {
  if (left.kind === "lit" && left.value === 0.5) return [1, 2];
  if (left.kind === "lit" && left.value === 0.25) return [1, 4];
  if (left.kind === "lit" && left.value === 0.75) return [3, 4];
  void right;
  return null;
}

interface PrecResult {
  readonly text: string;
  readonly prec: number;
}

function renderLatexNode(
  expr: Expr,
  opts: FormatExprOptions,
  whereOut: FormattedWhereClause[],
  seenWhere: Set<string>,
): PrecResult {
  switch (expr.kind) {
    case "lit":
      return { text: formatNum(expr.value), prec: PREC_ATOM };
    case "sym":
      return { text: formatSymbolLatex(expr.name, opts.symbols), prec: PREC_ATOM };
    case "neg": {
      const inner = renderLatexNode(expr.arg, opts, whereOut, seenWhere);
      const argStr = wrapIf(inner.text, inner.prec < PREC_NEG);
      return { text: `-${argStr}`, prec: PREC_NEG };
    }
    case "comp": {
      if (expr.vec.kind === "sym" && opts.symbols?.[expr.vec.name] === undefined) {
        const name = expr.vec.name;
        const idx = name.indexOf("_");
        if (idx !== -1) {
          const head = name.slice(0, idx);
          const tail = name.slice(idx + 1);
          return {
            text: `${formatHeadLatex(head, tail)}_{${formatSubscriptPartLatex(tail)},${expr.axis}}`,
            prec: PREC_ATOM,
          };
        }
        return { text: `${formatHeadLatex(name)}_${expr.axis}`, prec: PREC_ATOM };
      }
      const v = renderLatexNode(expr.vec, opts, whereOut, seenWhere);
      const base = wrapIf(v.text, v.prec < PREC_ATOM);
      return { text: `${base}_${expr.axis}`, prec: PREC_ATOM };
    }
    case "norm": {
      const inner = renderLatexNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `\\|${inner.text}\\|`, prec: PREC_ATOM };
    }
    case "posPart": {
      const inner = renderLatexNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `[${inner.text}]_+`, prec: PREC_ATOM };
    }
    case "let": {
      const valRes = renderLatexNode(expr.value, opts, whereOut, seenWhere);
      if (!seenWhere.has(expr.name)) {
        seenWhere.add(expr.name);
        whereOut.push({
          name: expr.name,
          symbol: formatSymbolLatex(expr.name, opts.symbols),
          expr: valRes.text,
        });
      }
      return renderLatexNode(expr.body, opts, whereOut, seenWhere);
    }
    case "agg": {
      const bodyRes = renderLatexNode(expr.body, opts, whereOut, seenWhere);
      const domLabel = formatDomainLabelLatex(
        opts.domains?.[expr.domain],
        expr.indexVar,
        expr.domain,
      );
      if (expr.op === "logSumExp") {
        return {
          text: `\\ln\\left(\\sum_{${domLabel}} \\exp\\!(${bodyRes.text})\\right)`,
          prec: PREC_ATOM,
        };
      }
      const bodyWrapped =
        bodyRes.prec <= PREC_ADD ? `\\left[${bodyRes.text}\\right]` : bodyRes.text;
      if (expr.op === "mean") {
        const card = opts.domains?.[expr.domain]
          ? `|\\mathrm{${expr.domain}}|`
          : `|\\mathrm{${expr.domain}}|`;
        return {
          text: `\\frac{1}{${card}} \\sum_{${domLabel}} ${bodyWrapped}`,
          prec: PREC_MUL,
        };
      }
      return { text: `\\sum_{${domLabel}} ${bodyWrapped}`, prec: PREC_MUL };
    }
    case "call": {
      const args = expr.args.map((a) => renderLatexNode(a, opts, whereOut, seenWhere).text);
      switch (expr.fn) {
        case "kl":
          return { text: `D_{\\mathrm{KL}}\\!(${args[0]} \\,\\|\\, ${args[1]})`, prec: PREC_ATOM };
        case "welsch":
          return { text: `\\psi\\!(${args[0]})`, prec: PREC_ATOM };
        case "logCosh":
          return { text: `\\ln\\cosh\\!(${args[0]})`, prec: PREC_ATOM };
        case "sigmoid":
          return { text: `\\sigma\\!(${args[0]})`, prec: PREC_ATOM };
        case "softplus":
          return { text: `\\mathrm{softplus}\\!(${args[0]})`, prec: PREC_ATOM };
        case "sqrt":
          return { text: `\\sqrt{${args[0]}}`, prec: PREC_ATOM };
        case "sq":
          return { text: `(${args[0]})^2`, prec: PREC_POW };
        case "exp":
          return { text: `\\exp\\!(${args[0]})`, prec: PREC_ATOM };
        case "log":
          return { text: `\\ln\\!(${args[0]})`, prec: PREC_ATOM };
        case "sin":
        case "cos":
        case "tanh":
          return { text: `\\${expr.fn}\\!(${args[0]})`, prec: PREC_ATOM };
        case "abs":
          return { text: `|${args[0]}|`, prec: PREC_ATOM };
        case "max":
          return { text: `\\max\\!(${args.join(", ")})`, prec: PREC_ATOM };
        case "min":
          return { text: `\\min\\!(${args.join(", ")})`, prec: PREC_ATOM };
        case "clamp":
          return { text: `\\mathrm{clamp}\\!(${args.join(", ")})`, prec: PREC_ATOM };
        case "klGradW":
          return {
            text: `\\partial_w D_{\\mathrm{KL}}\\!(${args[0]} \\,\\|\\, ${args[1]})`,
            prec: PREC_ATOM,
          };
      }
    }
    case "bin": {
      if (expr.op === "/") {
        const l = renderLatexNode(expr.left, opts, whereOut, seenWhere);
        const r = renderLatexNode(expr.right, opts, whereOut, seenWhere);
        return { text: `\\frac{${l.text}}{${r.text}}`, prec: PREC_ATOM };
      }
      if (expr.op === "^") {
        if (expr.left.kind === "norm") {
          const inner = renderLatexNode(expr.left.arg, opts, whereOut, seenWhere);
          const expRes = renderLatexNode(expr.right, opts, whereOut, seenWhere);
          return { text: `\\|${inner.text}\\|^{${expRes.text}}`, prec: PREC_POW };
        }
        if (expr.left.kind === "posPart") {
          const inner = renderLatexNode(expr.left.arg, opts, whereOut, seenWhere);
          const expRes = renderLatexNode(expr.right, opts, whereOut, seenWhere);
          return { text: `[${inner.text}]_+^{${expRes.text}}`, prec: PREC_POW };
        }
        const l = renderLatexNode(expr.left, opts, whereOut, seenWhere);
        const r = renderLatexNode(expr.right, opts, whereOut, seenWhere);
        const lStr = wrapIf(l.text, l.prec < PREC_POW);
        return { text: `${lStr}^{${r.text}}`, prec: PREC_POW };
      }
      if (expr.op === "*") {
        const frac = isSimpleFractionLit(expr.left, expr.right);
        const r = renderLatexNode(expr.right, opts, whereOut, seenWhere);
        if (frac) {
          const rStr = wrapIf(r.text, r.prec < PREC_MUL);
          return { text: `\\frac{${frac[0]}}{${frac[1]}} ${rStr}`, prec: PREC_MUL };
        }
        const l = renderLatexNode(expr.left, opts, whereOut, seenWhere);
        const lStr = wrapIf(l.text, l.prec < PREC_MUL);
        const rStr = wrapIf(r.text, r.prec < PREC_MUL);
        const sep =
          expr.right.kind === "lit"
            ? " \\cdot "
            : expr.right.kind === "sym" || expr.right.kind === "comp"
              ? " \\, "
              : " ";
        return { text: `${lStr}${sep}${rStr}`, prec: PREC_MUL };
      }
      if (expr.op === "+") {
        const l = renderLatexNode(expr.left, opts, whereOut, seenWhere);
        const r = renderLatexNode(expr.right, opts, whereOut, seenWhere);
        return { text: `${l.text} + ${r.text}`, prec: PREC_ADD };
      }
      // expr.op === "-"
      const l = renderLatexNode(expr.left, opts, whereOut, seenWhere);
      const r = renderLatexNode(expr.right, opts, whereOut, seenWhere);
      const rStr = wrapIf(r.text, r.prec <= PREC_ADD);
      return { text: `${l.text} - ${rStr}`, prec: PREC_ADD };
    }
  }
}

function toSupUnicode(exp: Expr): string | null {
  if (exp.kind === "lit" && exp.value === 2) return "²";
  if (exp.kind === "lit" && exp.value === 3) return "³";
  return null;
}

function renderUnicodeNode(
  expr: Expr,
  opts: FormatExprOptions,
  whereOut: FormattedWhereClause[],
  seenWhere: Set<string>,
): PrecResult {
  switch (expr.kind) {
    case "lit":
      return { text: formatNum(expr.value), prec: PREC_ATOM };
    case "sym":
      return { text: formatSymbolUnicode(expr.name, opts.symbols), prec: PREC_ATOM };
    case "neg": {
      const inner = renderUnicodeNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `-${wrapUniIf(inner.text, inner.prec < PREC_NEG)}`, prec: PREC_NEG };
    }
    case "comp": {
      if (expr.vec.kind === "sym" && opts.symbols?.[expr.vec.name] === undefined) {
        const name = expr.vec.name;
        const idx = name.indexOf("_");
        if (idx !== -1) {
          const head = name.slice(0, idx);
          const tail = name.slice(idx + 1);
          const headUni =
            head === "pi" && tail !== "ij" && tail !== "w"
              ? "Π"
              : (GREEK_UNICODE[head] ?? head);
          return { text: `${headUni}_{${tail},${expr.axis}}`, prec: PREC_ATOM };
        }
        return { text: `${GREEK_UNICODE[name] ?? name}_${expr.axis}`, prec: PREC_ATOM };
      }
      const v = renderUnicodeNode(expr.vec, opts, whereOut, seenWhere);
      return { text: `${wrapUniIf(v.text, v.prec < PREC_ATOM)}_${expr.axis}`, prec: PREC_ATOM };
    }
    case "norm": {
      const inner = renderUnicodeNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `‖${inner.text}‖`, prec: PREC_ATOM };
    }
    case "posPart": {
      const inner = renderUnicodeNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `[${inner.text}]₊`, prec: PREC_ATOM };
    }
    case "let": {
      const valRes = renderUnicodeNode(expr.value, opts, whereOut, seenWhere);
      if (!seenWhere.has(expr.name)) {
        seenWhere.add(expr.name);
        whereOut.push({
          name: expr.name,
          symbol: formatSymbolUnicode(expr.name, opts.symbols),
          expr: valRes.text,
        });
      }
      return renderUnicodeNode(expr.body, opts, whereOut, seenWhere);
    }
    case "agg": {
      const bodyRes = renderUnicodeNode(expr.body, opts, whereOut, seenWhere);
      const domLabel = opts.domains?.[expr.domain] ?? `${expr.indexVar}∈${expr.domain}`;
      if (expr.op === "logSumExp") {
        return {
          text: `ln(∑_{${domLabel}} exp(${bodyRes.text}))`,
          prec: PREC_ATOM,
        };
      }
      const bodyWrapped = bodyRes.prec <= PREC_ADD ? `[${bodyRes.text}]` : bodyRes.text;
      if (expr.op === "mean") {
        return { text: `(1/|${expr.domain}|) ∑_{${domLabel}} ${bodyWrapped}`, prec: PREC_MUL };
      }
      return { text: `∑_{${domLabel}} ${bodyWrapped}`, prec: PREC_MUL };
    }
    case "call": {
      const args = expr.args.map((a) => renderUnicodeNode(a, opts, whereOut, seenWhere).text);
      switch (expr.fn) {
        case "kl":
          return { text: `D_KL(${args[0]} ‖ ${args[1]})`, prec: PREC_ATOM };
        case "welsch":
          return { text: `ψ(${args[0]})`, prec: PREC_ATOM };
        case "logCosh":
          return { text: `ln cosh(${args[0]})`, prec: PREC_ATOM };
        case "sigmoid":
          return { text: `σ(${args[0]})`, prec: PREC_ATOM };
        case "sqrt":
          return { text: `√(${args[0]})`, prec: PREC_ATOM };
        case "sq":
          return { text: `(${args[0]})²`, prec: PREC_POW };
        case "abs":
          return { text: `|${args[0]}|`, prec: PREC_ATOM };
        default:
          return { text: `${expr.fn}(${args.join(", ")})`, prec: PREC_ATOM };
      }
    }
    case "bin": {
      if (expr.op === "^") {
        const sup = toSupUnicode(expr.right);
        if (expr.left.kind === "norm") {
          const inner = renderUnicodeNode(expr.left.arg, opts, whereOut, seenWhere);
          return {
            text: sup ? `‖${inner.text}‖${sup}` : `‖${inner.text}‖^${renderUnicodeNode(expr.right, opts, whereOut, seenWhere).text}`,
            prec: PREC_POW,
          };
        }
        if (expr.left.kind === "posPart") {
          const inner = renderUnicodeNode(expr.left.arg, opts, whereOut, seenWhere);
          return {
            text: sup ? `[${inner.text}]₊${sup}` : `[${inner.text}]₊^${renderUnicodeNode(expr.right, opts, whereOut, seenWhere).text}`,
            prec: PREC_POW,
          };
        }
        const l = renderUnicodeNode(expr.left, opts, whereOut, seenWhere);
        const lStr = wrapUniIf(l.text, l.prec < PREC_POW);
        if (sup) return { text: `${lStr}${sup}`, prec: PREC_POW };
        const r = renderUnicodeNode(expr.right, opts, whereOut, seenWhere);
        return { text: `${lStr}^${wrapUniIf(r.text, r.prec < PREC_POW)}`, prec: PREC_POW };
      }
      if (expr.op === "*") {
        const l = renderUnicodeNode(expr.left, opts, whereOut, seenWhere);
        const r = renderUnicodeNode(expr.right, opts, whereOut, seenWhere);
        return {
          text: `${wrapUniIf(l.text, l.prec < PREC_MUL)} · ${wrapUniIf(r.text, r.prec < PREC_MUL)}`,
          prec: PREC_MUL,
        };
      }
      if (expr.op === "/") {
        const l = renderUnicodeNode(expr.left, opts, whereOut, seenWhere);
        const r = renderUnicodeNode(expr.right, opts, whereOut, seenWhere);
        return {
          text: `${wrapUniIf(l.text, l.prec < PREC_MUL)} / ${wrapUniIf(r.text, r.prec <= PREC_MUL)}`,
          prec: PREC_MUL,
        };
      }
      if (expr.op === "+") {
        const l = renderUnicodeNode(expr.left, opts, whereOut, seenWhere);
        const r = renderUnicodeNode(expr.right, opts, whereOut, seenWhere);
        return { text: `${l.text} + ${r.text}`, prec: PREC_ADD };
      }
      const l = renderUnicodeNode(expr.left, opts, whereOut, seenWhere);
      const r = renderUnicodeNode(expr.right, opts, whereOut, seenWhere);
      return { text: `${l.text} - ${wrapUniIf(r.text, r.prec <= PREC_ADD)}`, prec: PREC_ADD };
    }
  }
}

/** Format `expr` into structured LaTeX with optional `where` definitions for local `let` bindings. */
export function formatLatex(expr: Expr, opts: FormatExprOptions = {}): FormattedExpr {
  const expanded = expandLets(expr, opts.expand);
  const where: FormattedWhereClause[] = [];
  const main = renderLatexNode(expanded, opts, where, new Set<string>()).text;
  const full =
    where.length === 0
      ? main
      : `${main}, \\quad\\text{where}\\; ${where.map((w) => `${w.symbol} = ${w.expr}`).join(",\\; ")}`;
  return { main, where, full };
}

/** Format `expr` into clean single-line Unicode math notation. */
export function formatUnicode(expr: Expr, opts: FormatExprOptions = {}): FormattedExpr {
  const expanded = expandLets(expr, opts.expand);
  const where: FormattedWhereClause[] = [];
  const main = renderUnicodeNode(expanded, opts, where, new Set<string>()).text;
  const full =
    where.length === 0
      ? main
      : `${main};  where ${where.map((w) => `${w.symbol} = ${w.expr}`).join(", ")}`;
  return { main, where, full };
}

export function toLatex(expr: Expr, opts?: FormatExprOptions): string {
  return formatLatex(expr, opts).full;
}

export function toUnicode(expr: Expr, opts?: FormatExprOptions): string {
  return formatUnicode(expr, opts).full;
}

// ---------------------------------------------------------------------------
// Native MathML Pretty-Printer (zero external rendering libraries)
// ---------------------------------------------------------------------------

export interface MathMLWhereClause {
  readonly name: string;
  readonly symbol: string;
  readonly expr: string;
  readonly mathml: string;
}

export interface FormattedMathML {
  readonly main: string;
  readonly where: readonly MathMLWhereClause[];
  readonly full: string;
}

function escapeXml(s: string): string {
  return s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function formatHeadMathML(head: string, tail?: string): string {
  if (tail !== undefined && head === "pi" && tail !== "ij" && tail !== "w") {
    return "<mi>Π</mi>";
  }
  const uni = GREEK_UNICODE[head];
  if (uni) return `<mi>${escapeXml(uni)}</mi>`;
  return head.length > 1
    ? `<mi mathvariant="normal">${escapeXml(head)}</mi>`
    : `<mi>${escapeXml(head)}</mi>`;
}

function formatSubscriptPartMathML(sub: string): string {
  return sub.length <= 2
    ? `<mi>${escapeXml(sub)}</mi>`
    : `<mi mathvariant="normal">${escapeXml(sub)}</mi>`;
}

function formatSymbolMathML(name: string, overrides?: Readonly<Record<string, string>>): string {
  if (overrides && overrides[name] !== undefined) {
    return `<mi>${escapeXml(overrides[name]!)}</mi>`;
  }
  const idx = name.indexOf("_");
  if (idx === -1) {
    return formatHeadMathML(name);
  }
  const head = name.slice(0, idx);
  const tail = name.slice(idx + 1);
  return `<msub>${formatHeadMathML(head, tail)}${formatSubscriptPartMathML(tail)}</msub>`;
}

function wrapMathMLIf(inner: string, cond: boolean): string {
  return cond ? `<mrow><mo>(</mo>${inner}<mo>)</mo></mrow>` : inner;
}

function renderDomainMathML(raw: string | undefined, indexVar: string, domain: string): string {
  if (!raw) {
    return `<mrow><mi>${escapeXml(indexVar)}</mi><mo>∈</mo><mi mathvariant="normal">${escapeXml(domain)}</mi></mrow>`;
  }
  // Tokenize lightweight domain descriptors such as "j ≠ i", "j ∈ N(i)", "m = 1..8"
  const parts = raw.match(/[A-Za-z_][A-Za-z0-9_]*|[0-9]+|≠|∈|=|>|<|\.\.|[(),:]|\S/g) ?? [raw];
  const nodes = parts.map((p) => {
    if (/^[0-9]+$/.test(p)) return `<mn>${p}</mn>`;
    if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(p)) return formatSymbolMathML(p);
    return `<mo>${escapeXml(p)}</mo>`;
  });
  return `<mrow>${nodes.join("")}</mrow>`;
}

function renderMathMLNode(
  expr: Expr,
  opts: FormatExprOptions,
  whereOut: MathMLWhereClause[],
  seenWhere: Set<string>,
): PrecResult {
  switch (expr.kind) {
    case "lit":
      return { text: `<mn>${escapeXml(formatNum(expr.value))}</mn>`, prec: PREC_ATOM };
    case "sym":
      return { text: formatSymbolMathML(expr.name, opts.symbols), prec: PREC_ATOM };
    case "neg": {
      const inner = renderMathMLNode(expr.arg, opts, whereOut, seenWhere);
      return {
        text: `<mrow><mo>−</mo>${wrapMathMLIf(inner.text, inner.prec < PREC_NEG)}</mrow>`,
        prec: PREC_NEG,
      };
    }
    case "comp": {
      if (expr.vec.kind === "sym" && opts.symbols?.[expr.vec.name] === undefined) {
        const name = expr.vec.name;
        const idx = name.indexOf("_");
        if (idx !== -1) {
          const head = name.slice(0, idx);
          const tail = name.slice(idx + 1);
          return {
            text: `<msub>${formatHeadMathML(head, tail)}<mrow>${formatSubscriptPartMathML(tail)}<mo>,</mo><mi>${expr.axis}</mi></mrow></msub>`,
            prec: PREC_ATOM,
          };
        }
        return {
          text: `<msub>${formatHeadMathML(name)}<mi>${expr.axis}</mi></msub>`,
          prec: PREC_ATOM,
        };
      }
      const v = renderMathMLNode(expr.vec, opts, whereOut, seenWhere);
      return {
        text: `<msub>${wrapMathMLIf(v.text, v.prec < PREC_ATOM)}<mi>${expr.axis}</mi></msub>`,
        prec: PREC_ATOM,
      };
    }
    case "norm": {
      const inner = renderMathMLNode(expr.arg, opts, whereOut, seenWhere);
      return { text: `<mrow><mo>‖</mo>${inner.text}<mo>‖</mo></mrow>`, prec: PREC_ATOM };
    }
    case "posPart": {
      const inner = renderMathMLNode(expr.arg, opts, whereOut, seenWhere);
      return {
        text: `<msub><mrow><mo>[</mo>${inner.text}<mo>]</mo></mrow><mo>+</mo></msub>`,
        prec: PREC_ATOM,
      };
    }
    case "let": {
      const valRes = renderMathMLNode(expr.value, opts, whereOut, seenWhere);
      if (!seenWhere.has(expr.name)) {
        seenWhere.add(expr.name);
        const symMml = formatSymbolMathML(expr.name, opts.symbols);
        const clauseMathml = `<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline"><mrow>${symMml}<mo>=</mo>${valRes.text}</mrow></math>`;
        const uniSub = formatUnicode(expr.value, opts).main;
        whereOut.push({
          name: expr.name,
          symbol: formatSymbolUnicode(expr.name, opts.symbols),
          expr: uniSub,
          mathml: clauseMathml,
        });
      }
      return renderMathMLNode(expr.body, opts, whereOut, seenWhere);
    }
    case "agg": {
      const bodyRes = renderMathMLNode(expr.body, opts, whereOut, seenWhere);
      const domMml = renderDomainMathML(opts.domains?.[expr.domain], expr.indexVar, expr.domain);
      if (expr.op === "logSumExp") {
        return {
          text: `<mrow><mi mathvariant="normal">ln</mi><mo>(</mo><msub><mo movablelimits="false">∑</mo>${domMml}</msub><msup><mi>e</mi><mrow>${bodyRes.text}</mrow></msup><mo>)</mo></mrow>`,
          prec: PREC_ATOM,
        };
      }
      const bodyWrapped =
        bodyRes.prec <= PREC_ADD ? `<mrow><mo>[</mo>${bodyRes.text}<mo>]</mo></mrow>` : bodyRes.text;
      const sumNode = `<mrow><msub><mo movablelimits="false">∑</mo>${domMml}</msub>${bodyWrapped}</mrow>`;
      if (expr.op === "mean") {
        const card = `<mrow><mo>|</mo><mi mathvariant="normal">${escapeXml(expr.domain)}</mi><mo>|</mo></mrow>`;
        return {
          text: `<mrow><mfrac><mn>1</mn>${card}</mfrac>${sumNode}</mrow>`,
          prec: PREC_MUL,
        };
      }
      return { text: sumNode, prec: PREC_MUL };
    }
    case "call": {
      const args = expr.args.map((a) => renderMathMLNode(a, opts, whereOut, seenWhere).text);
      switch (expr.fn) {
        case "kl":
          return {
            text: `<mrow><msub><mi>D</mi><mi mathvariant="normal">KL</mi></msub><mo>(</mo>${args[0]}<mo>‖</mo>${args[1]}<mo>)</mo></mrow>`,
            prec: PREC_ATOM,
          };
        case "welsch":
          return { text: `<mrow><mi>ψ</mi><mo>(</mo>${args[0]}<mo>)</mo></mrow>`, prec: PREC_ATOM };
        case "logCosh":
          return {
            text: `<mrow><mi mathvariant="normal">ln</mi><mo>&#x2061;</mo><mi mathvariant="normal">cosh</mi><mo>(</mo>${args[0]}<mo>)</mo></mrow>`,
            prec: PREC_ATOM,
          };
        case "sigmoid":
          return { text: `<mrow><mi>σ</mi><mo>(</mo>${args[0]}<mo>)</mo></mrow>`, prec: PREC_ATOM };
        case "sqrt":
          return { text: `<msqrt>${args[0]}</msqrt>`, prec: PREC_ATOM };
        case "sq":
          return { text: `<msup><mrow><mo>(</mo>${args[0]}<mo>)</mo></mrow><mn>2</mn></msup>`, prec: PREC_POW };
        case "abs":
          return { text: `<mrow><mo>|</mo>${args[0]}<mo>|</mo></mrow>`, prec: PREC_ATOM };
        case "log":
          return { text: `<mrow><mi mathvariant="normal">ln</mi><mo>(</mo>${args[0]}<mo>)</mo></mrow>`, prec: PREC_ATOM };
        default:
          return {
            text: `<mrow><mi mathvariant="normal">${escapeXml(expr.fn)}</mi><mo>(</mo>${args.join("<mo>,</mo>")}<mo>)</mo></mrow>`,
            prec: PREC_ATOM,
          };
      }
    }
    case "bin": {
      if (expr.op === "/") {
        const l = renderMathMLNode(expr.left, opts, whereOut, seenWhere);
        const r = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
        return { text: `<mfrac><mrow>${l.text}</mrow><mrow>${r.text}</mrow></mfrac>`, prec: PREC_ATOM };
      }
      if (expr.op === "^") {
        if (expr.left.kind === "norm") {
          const inner = renderMathMLNode(expr.left.arg, opts, whereOut, seenWhere);
          const expRes = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
          return {
            text: `<msup><mrow><mo>‖</mo>${inner.text}<mo>‖</mo></mrow><mrow>${expRes.text}</mrow></msup>`,
            prec: PREC_POW,
          };
        }
        if (expr.left.kind === "posPart") {
          const inner = renderMathMLNode(expr.left.arg, opts, whereOut, seenWhere);
          const expRes = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
          return {
            text: `<msubsup><mrow><mo>[</mo>${inner.text}<mo>]</mo></mrow><mo>+</mo><mrow>${expRes.text}</mrow></msubsup>`,
            prec: PREC_POW,
          };
        }
        const l = renderMathMLNode(expr.left, opts, whereOut, seenWhere);
        const r = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
        const lStr = wrapMathMLIf(l.text, l.prec < PREC_POW);
        return { text: `<msup>${lStr}<mrow>${r.text}</mrow></msup>`, prec: PREC_POW };
      }
      if (expr.op === "*") {
        const frac = isSimpleFractionLit(expr.left, expr.right);
        const r = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
        if (frac) {
          const rStr = wrapMathMLIf(r.text, r.prec < PREC_MUL);
          return {
            text: `<mrow><mfrac><mn>${frac[0]}</mn><mn>${frac[1]}</mn></mfrac>${rStr}</mrow>`,
            prec: PREC_MUL,
          };
        }
        const l = renderMathMLNode(expr.left, opts, whereOut, seenWhere);
        const lStr = wrapMathMLIf(l.text, l.prec < PREC_MUL);
        const rStr = wrapMathMLIf(r.text, r.prec < PREC_MUL);
        const op = expr.right.kind === "lit" ? "<mo>⋅</mo>" : "";
        return { text: `<mrow>${lStr}${op}${rStr}</mrow>`, prec: PREC_MUL };
      }
      if (expr.op === "+") {
        const l = renderMathMLNode(expr.left, opts, whereOut, seenWhere);
        const r = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
        return { text: `<mrow>${l.text}<mo>+</mo>${r.text}</mrow>`, prec: PREC_ADD };
      }
      const l = renderMathMLNode(expr.left, opts, whereOut, seenWhere);
      const r = renderMathMLNode(expr.right, opts, whereOut, seenWhere);
      return {
        text: `<mrow>${l.text}<mo>−</mo>${wrapMathMLIf(r.text, r.prec <= PREC_ADD)}</mrow>`,
        prec: PREC_ADD,
      };
    }
  }
}

/** Format `expr` into native browser MathML with optional expandable `where` clauses. */
export function formatMathML(expr: Expr, opts: FormatExprOptions = {}): FormattedMathML {
  const expanded = expandLets(expr, opts.expand);
  const where: MathMLWhereClause[] = [];
  const inner = renderMathMLNode(expanded, opts, where, new Set<string>()).text;
  const main = `<math xmlns="http://www.w3.org/1998/Math/MathML" display="inline">${inner}</math>`;
  const full =
    where.length === 0
      ? main
      : `${main}<div class="math-where">${where.map((w) => w.mathml).join("")}</div>`;
  return { main, where, full };
}

export function toMathML(expr: Expr, opts?: FormatExprOptions): string {
  return formatMathML(expr, opts).main;
}

// ---------------------------------------------------------------------------
// Reverse-Mode AD Evaluator onto `Tape`
// ---------------------------------------------------------------------------

export interface ExprEvalEnv {
  readonly scalars?: Readonly<Record<string, Var | number | (() => Var)>>;
  readonly vectors?: Readonly<Record<string, VarVec2 | ReadonlyVec2>>;
  readonly domains?: Readonly<Record<string, () => Iterable<ExprEvalEnv>>>;
}

type EvalVal = Var | VarVec2;

function isVarVec2(v: EvalVal): v is VarVec2 {
  return v instanceof VarVec2;
}

function asTapeVec(tape: Tape, v: VarVec2 | ReadonlyVec2): VarVec2 {
  return v instanceof VarVec2 ? v : VarVec2.constant(tape, v);
}

function evalNode(
  expr: Expr,
  tape: Tape,
  env: ExprEvalEnv,
  ctx?: ExprValidationContext,
): EvalVal {
  switch (expr.kind) {
    case "lit":
      return tape.constant(expr.value);

    case "sym": {
      if (env.scalars && expr.name in env.scalars) {
        const s = env.scalars[expr.name]!;
        if (typeof s === "number") return tape.constant(s);
        if (typeof s === "function") return s();
        return s;
      }
      if (env.vectors && expr.name in env.vectors) {
        return asTapeVec(tape, env.vectors[expr.name]!);
      }
      const avail = [
        ...Object.keys(env.scalars ?? {}),
        ...Object.keys(env.vectors ?? {}),
      ];
      throw new Error(formatUnboundSymbolMessage(expr.name, avail, ctx, true));
    }

    case "neg": {
      const a = evalNode(expr.arg, tape, env, ctx);
      return isVarVec2(a) ? a.scale(-1) : a.neg();
    }

    case "comp": {
      const v = evalNode(expr.vec, tape, env, ctx);
      if (!isVarVec2(v)) {
        throw new Error(`Cannot access .${expr.axis} on scalar expression.`);
      }
      return expr.axis === "x" ? v.x : v.y;
    }

    case "norm": {
      const v = evalNode(expr.arg, tape, env, ctx);
      if (!isVarVec2(v)) {
        throw new Error(`Norm ||...|| requires a 2D vector argument.`);
      }
      return v.norm();
    }

    case "posPart": {
      const v = evalNode(expr.arg, tape, env, ctx);
      if (isVarVec2(v)) {
        throw new Error(`Positive part [...]_+ requires a scalar argument.`);
      }
      return tape.max(0, v);
    }

    case "bin": {
      if (
        expr.op === "^" &&
        expr.left.kind === "norm" &&
        expr.right.kind === "lit" &&
        expr.right.value === 2
      ) {
        const vec = evalNode(expr.left.arg, tape, env, ctx);
        if (!isVarVec2(vec)) {
          throw new Error(`Squared norm ||...||^2 requires a 2D vector argument.`);
        }
        return vec.normSq();
      }

      const l = evalNode(expr.left, tape, env, ctx);
      const r = evalNode(expr.right, tape, env, ctx);
      const lVec = isVarVec2(l);
      const rVec = isVarVec2(r);

      switch (expr.op) {
        case "+":
          if (lVec && rVec) return l.add(r);
          if (!lVec && !rVec) return l.add(r);
          throw new Error(`Cannot add scalar and vector in Expr.`);
        case "-":
          if (lVec && rVec) return l.sub(r);
          if (!lVec && !rVec) return l.sub(r);
          throw new Error(`Cannot subtract scalar and vector in Expr.`);
        case "*":
          if (!lVec && !rVec) return l.mul(r);
          if (!lVec && rVec) return r.scale(l);
          if (lVec && !rVec) return l.scale(r);
          throw new Error(`Cannot multiply two vectors with '*' (use dot product instead).`);
        case "/":
          if (!lVec && !rVec) return l.div(r);
          if (lVec && !rVec) return l.scale(tape.div(1, r));
          throw new Error(`Cannot divide by a vector in Expr.`);
        case "^":
          if (lVec || rVec) {
            throw new Error(`Exponentiation '^' requires scalar operands (or ||vec||^p).`);
          }
          if (expr.right.kind === "lit" && expr.right.value === 2) {
            return l.sq();
          }
          return expr.right.kind === "lit" ? l.pow(expr.right.value) : l.pow(r);
      }
    }

    case "call": {
      const args = expr.args.map((a) => {
        const v = evalNode(a, tape, env, ctx);
        if (isVarVec2(v)) {
          throw new Error(`Function "${expr.fn}" requires scalar arguments.`);
        }
        return v;
      });
      switch (expr.fn) {
        case "sq":
          return args[0]!.sq();
        case "sqrt":
          return args[0]!.sqrt();
        case "exp":
          return args[0]!.exp();
        case "log":
          return args[0]!.log();
        case "sin":
          return args[0]!.sin();
        case "cos":
          return args[0]!.cos();
        case "tanh":
          return args[0]!.tanh();
        case "sigmoid":
          return args[0]!.sigmoid();
        case "softplus":
          return args[0]!.softplus();
        case "logCosh":
          return args[0]!.logCosh();
        case "abs":
          return args[0]!.abs();
        case "welsch":
          return args[0]!.welsch();
        case "kl":
          return tape.bernoulliKL(args[0]!, args[1]!);
        case "klGradW": {
          const wc = args[0]!.clamp(1e-12, 1 - 1e-12);
          return tape.sub(tape.log(tape.div(wc, tape.sub(1, wc))), args[1]!);
        }
        case "max":
          return tape.max(args[0]!, args[1]!);
        case "min":
          return tape.min(args[0]!, args[1]!);
        case "clamp":
          return args[0]!.clamp(args[1]!.value, args[2]!.value);
      }
    }

    case "let": {
      const val = evalNode(expr.value, tape, env, ctx);
      const nextEnv: ExprEvalEnv = isVarVec2(val)
        ? { ...env, vectors: { ...env.vectors, [expr.name]: val } }
        : { ...env, scalars: { ...env.scalars, [expr.name]: val } };
      return evalNode(expr.body, tape, nextEnv, ctx);
    }

    case "agg": {
      const domainFn = env.domains?.[expr.domain];
      if (!domainFn) {
        throw new Error(
          formatUnboundDomainMessage(
            expr.domain,
            expr.op,
            expr.indexVar,
            Object.keys(env.domains ?? {}),
            ctx,
          ),
        );
      }
      if (expr.op === "logSumExp") {
        const vals: Var[] = [];
        for (const item of domainFn()) {
          const itemEnv: ExprEvalEnv = {
            scalars: { ...env.scalars, ...item.scalars },
            vectors: { ...env.vectors, ...item.vectors },
            domains: { ...env.domains, ...item.domains },
          };
          const termVal = evalNode(expr.body, tape, itemEnv, ctx);
          if (isVarVec2(termVal)) {
            throw new Error(`logSumExp(...) body must evaluate to a scalar.`);
          }
          vals.push(termVal);
        }
        if (vals.length === 0) {
          return tape.constant(0);
        }
        let maxVal = -Infinity;
        for (let k = 0; k < vals.length; k++) {
          if (vals[k]!.value > maxVal) maxVal = vals[k]!.value;
        }
        let sumExp = tape.constant(0);
        for (let k = 0; k < vals.length; k++) {
          sumExp = sumExp.add(vals[k]!.sub(maxVal).exp());
        }
        return sumExp.log().add(maxVal);
      }
      let acc = tape.constant(0);
      let count = 0;
      for (const item of domainFn()) {
        const itemEnv: ExprEvalEnv = {
          scalars: { ...env.scalars, ...item.scalars },
          vectors: { ...env.vectors, ...item.vectors },
          domains: { ...env.domains, ...item.domains },
        };
        const termVal = evalNode(expr.body, tape, itemEnv, ctx);
        if (isVarVec2(termVal)) {
          throw new Error(`${expr.op}(...) body must evaluate to a scalar.`);
        }
        acc = acc.add(termVal);
        count += 1;
      }
      return expr.op === "mean" && count > 0 ? acc.mul(1 / count) : acc;
    }
  }
}

/** Evaluate `expr` on a reverse-mode AD `Tape`, returning the root scalar `Var`. */
export function evalExprOnTape(
  expr: Expr,
  tape: Tape,
  env: ExprEvalEnv,
  ctx?: ExprValidationContext,
): Var {
  const res = evalNode(expr, tape, env, ctx);
  if (isVarVec2(res)) {
    throw new Error(`${formatCtxPrefix(ctx)}Root Expr must evaluate to a scalar, got a 2D vector.`);
  }
  return res;
}
