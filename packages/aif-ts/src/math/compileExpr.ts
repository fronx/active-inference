/**
 * Symbolic Differentiation, Simplification & JS / WGSL Code Generation for Closed-Form `Expr`s.
 *
 * Compiles pure closed-form Active Inference `EnergyTerm`s (`identity_anchor`,
 * `authenticity_cost`, `conviction_ring`, `binary_worldview`, `kinetic_self_propulsion`,
 * `sensory_gate_kl`, etc.) directly into:
 * - Zero-allocation Float64 JavaScript kernels (`compileClosedFormJS`)
 * - Zero-`pow` `f32` WebGPU WGSL blocks (`emitClosedFormBlock({ target: "wgsl", ... })`)
 *
 * Zero external dependencies.
 */

import {
  bin,
  call,
  collectFreeSymbols,
  formatUnicode,
  lit,
  neg,
  posPart,
  simplifyExpr,
  suggestSimilarSymbols,
  sym,
  type BuiltinFn,
  type Expr,
} from "./expr.js";
import {
  bernoulliKL,
  bernoulliKLGrad,
  logCosh,
  sigmoid,
  welschPotential,
} from "./kalman.js";

export type VectorComponentMap = Readonly<Record<string, { readonly x: string; readonly y: string }>>;

// ---------------------------------------------------------------------------
// 1. Vector Lowering & Constant Substitution
// ---------------------------------------------------------------------------

type LoweredVal =
  | { readonly kind: "scalar"; readonly expr: Expr }
  | { readonly kind: "vec"; readonly x: Expr; readonly y: Expr };

function lowerNode(
  expr: Expr,
  vectorMap: VectorComponentMap,
  scalarLets: Readonly<Record<string, Expr>>,
  vecLets: Readonly<Record<string, { readonly x: Expr; readonly y: Expr }>>,
): LoweredVal {
  switch (expr.kind) {
    case "lit":
      return { kind: "scalar", expr };

    case "sym": {
      if (expr.name in vecLets) {
        const v = vecLets[expr.name]!;
        return { kind: "vec", x: v.x, y: v.y };
      }
      if (expr.name in scalarLets) {
        return { kind: "scalar", expr: scalarLets[expr.name]! };
      }
      if (expr.name in vectorMap) {
        const pair = vectorMap[expr.name]!;
        return { kind: "vec", x: sym(pair.x), y: sym(pair.y) };
      }
      return { kind: "scalar", expr };
    }

    case "neg": {
      const a = lowerNode(expr.arg, vectorMap, scalarLets, vecLets);
      return a.kind === "vec"
        ? { kind: "vec", x: neg(a.x), y: neg(a.y) }
        : { kind: "scalar", expr: neg(a.expr) };
    }

    case "comp": {
      const v = lowerNode(expr.vec, vectorMap, scalarLets, vecLets);
      if (v.kind !== "vec") {
        throw new Error(`Cannot access .${expr.axis} on scalar Expr during compilation.`);
      }
      return { kind: "scalar", expr: expr.axis === "x" ? v.x : v.y };
    }

    case "norm": {
      const v = lowerNode(expr.arg, vectorMap, scalarLets, vecLets);
      if (v.kind !== "vec") {
        throw new Error(`Norm ||...|| requires a vector Expr during compilation.`);
      }
      return {
        kind: "scalar",
        expr: call("sqrt", [bin("+", bin("^", v.x, lit(2)), bin("^", v.y, lit(2)))]),
      };
    }

    case "posPart": {
      const a = lowerNode(expr.arg, vectorMap, scalarLets, vecLets);
      if (a.kind !== "scalar") {
        throw new Error(`Positive part [...]_+ requires a scalar Expr.`);
      }
      return { kind: "scalar", expr: posPart(a.expr) };
    }

    case "bin": {
      if (
        expr.op === "^" &&
        expr.left.kind === "norm" &&
        expr.right.kind === "lit" &&
        expr.right.value === 2
      ) {
        const v = lowerNode(expr.left.arg, vectorMap, scalarLets, vecLets);
        if (v.kind !== "vec") {
          throw new Error(`Squared norm ||...||^2 requires a vector Expr.`);
        }
        return {
          kind: "scalar",
          expr: bin("+", bin("^", v.x, lit(2)), bin("^", v.y, lit(2))),
        };
      }

      const l = lowerNode(expr.left, vectorMap, scalarLets, vecLets);
      const r = lowerNode(expr.right, vectorMap, scalarLets, vecLets);

      switch (expr.op) {
        case "+":
        case "-":
          if (l.kind === "vec" && r.kind === "vec") {
            return { kind: "vec", x: bin(expr.op, l.x, r.x), y: bin(expr.op, l.y, r.y) };
          }
          if (l.kind === "scalar" && r.kind === "scalar") {
            return { kind: "scalar", expr: bin(expr.op, l.expr, r.expr) };
          }
          throw new Error(`Cannot mix scalar and vector with '${expr.op}'.`);
        case "*":
          if (l.kind === "scalar" && r.kind === "scalar") {
            return { kind: "scalar", expr: bin("*", l.expr, r.expr) };
          }
          if (l.kind === "scalar" && r.kind === "vec") {
            return { kind: "vec", x: bin("*", l.expr, r.x), y: bin("*", l.expr, r.y) };
          }
          if (l.kind === "vec" && r.kind === "scalar") {
            return { kind: "vec", x: bin("*", l.x, r.expr), y: bin("*", l.y, r.expr) };
          }
          throw new Error(`Cannot multiply two vectors with '*'.`);
        case "/":
          if (l.kind === "scalar" && r.kind === "scalar") {
            return { kind: "scalar", expr: bin("/", l.expr, r.expr) };
          }
          if (l.kind === "vec" && r.kind === "scalar") {
            return { kind: "vec", x: bin("/", l.x, r.expr), y: bin("/", l.y, r.expr) };
          }
          throw new Error(`Cannot divide by a vector.`);
        case "^":
          if (l.kind !== "scalar" || r.kind !== "scalar") {
            throw new Error(`Exponentiation '^' requires scalar operands (or ||vec||^2).`);
          }
          return { kind: "scalar", expr: bin("^", l.expr, r.expr) };
      }
    }

    case "call": {
      const args = expr.args.map((a) => {
        const lv = lowerNode(a, vectorMap, scalarLets, vecLets);
        if (lv.kind !== "scalar") {
          throw new Error(`Builtin "${expr.fn}" requires scalar arguments.`);
        }
        return lv.expr;
      });
      if (expr.fn === "welsch") {
        return { kind: "scalar", expr: bin("-", lit(1), call("exp", [neg(args[0]!)])) };
      }
      return { kind: "scalar", expr: call(expr.fn, args) };
    }

    case "let": {
      const val = lowerNode(expr.value, vectorMap, scalarLets, vecLets);
      if (val.kind === "vec") {
        return lowerNode(expr.body, vectorMap, scalarLets, { ...vecLets, [expr.name]: val });
      }
      return lowerNode(expr.body, vectorMap, { ...scalarLets, [expr.name]: val.expr }, vecLets);
    }

    case "agg":
      throw new Error(
        `Closed-form compiler does not support domain aggregations (${expr.op} over "${expr.domain}").`,
      );
  }
}

/** Lower a closed-form vector/scalar `Expr` (with inlined `let`s) into a scalar `Expr`. */
export function lowerVectorsToScalars(
  expr: Expr,
  vectorMap: VectorComponentMap = {},
): Expr {
  const lowered = lowerNode(expr, vectorMap, {}, {});
  if (lowered.kind !== "scalar") {
    throw new Error(`Root expression lowered to a vector instead of a scalar.`);
  }
  return simplifyScalarExpr(lowered.expr);
}

function substituteConstants(expr: Expr, constants: Readonly<Record<string, number>>): Expr {
  switch (expr.kind) {
    case "lit":
      return expr;
    case "sym":
      return constants[expr.name] !== undefined ? lit(constants[expr.name]!) : expr;
    case "neg":
      return neg(substituteConstants(expr.arg, constants));
    case "comp":
      return expr;
    case "norm":
      return expr;
    case "posPart":
      return posPart(substituteConstants(expr.arg, constants));
    case "bin":
      return bin(
        expr.op,
        substituteConstants(expr.left, constants),
        substituteConstants(expr.right, constants),
      );
    case "call":
      return call(
        expr.fn,
        expr.args.map((a) => substituteConstants(a, constants)),
      );
    case "let":
      return expr;
    case "agg":
      return expr;
  }
}

// ---------------------------------------------------------------------------
// 2. Structural Equality & Canonical Scalar Simplification
// ---------------------------------------------------------------------------

export function exprEquals(a: Expr, b: Expr): boolean {
  if (a.kind !== b.kind) return false;
  switch (a.kind) {
    case "lit":
      return a.value === (b as typeof a).value;
    case "sym":
      return a.name === (b as typeof a).name;
    case "neg":
    case "norm":
    case "posPart":
      return exprEquals(a.arg, (b as typeof a).arg);
    case "comp":
      return a.axis === (b as typeof a).axis && exprEquals(a.vec, (b as typeof a).vec);
    case "bin":
      return (
        a.op === (b as typeof a).op &&
        exprEquals(a.left, (b as typeof a).left) &&
        exprEquals(a.right, (b as typeof a).right)
      );
    case "call": {
      const bc = b as typeof a;
      if (a.fn !== bc.fn || a.args.length !== bc.args.length) return false;
      for (let i = 0; i < a.args.length; i++) {
        if (!exprEquals(a.args[i]!, bc.args[i]!)) return false;
      }
      return true;
    }
    case "let": {
      const bl = b as typeof a;
      return a.name === bl.name && exprEquals(a.value, bl.value) && exprEquals(a.body, bl.body);
    }
    case "agg": {
      const ba = b as typeof a;
      return (
        a.op === ba.op &&
        a.indexVar === ba.indexVar &&
        a.domain === ba.domain &&
        exprEquals(a.body, ba.body)
      );
    }
  }
}

function simplifyScalarStep(expr: Expr): Expr {
  const s = simplifyExpr(expr);
  switch (s.kind) {
    case "lit":
    case "sym":
      return s;
    case "neg": {
      const arg = simplifyScalarStep(s.arg);
      if (arg.kind === "bin" && arg.op === "*" && arg.left.kind === "lit") {
        return bin("*", lit(-arg.left.value), arg.right);
      }
      return simplifyExpr(neg(arg));
    }
    case "posPart":
      return simplifyExpr(posPart(simplifyScalarStep(s.arg)));
    case "call":
      return call(
        s.fn,
        s.args.map((a) => simplifyScalarStep(a)),
      );
    case "comp":
    case "norm":
    case "let":
    case "agg":
      return s;
    case "bin": {
      let left = simplifyScalarStep(s.left);
      let right = simplifyScalarStep(s.right);

      if (s.op === "*") {
        // Exact sqrt(u) * sqrt(u) -> u
        if (
          left.kind === "call" &&
          left.fn === "sqrt" &&
          right.kind === "call" &&
          right.fn === "sqrt" &&
          exprEquals(left.args[0]!, right.args[0]!)
        ) {
          return left.args[0]!;
        }
        // Pull literal factors leftward: x * c -> c * x
        if (right.kind === "lit" && left.kind !== "lit") {
          [left, right] = [right, left];
        }
        // Pull negative unary out: (-a) * b -> -(a * b), a * (-b) -> -(a * b)
        if (left.kind === "neg" && right.kind === "lit") {
          return simplifyExpr(neg(bin("*", lit(right.value), left.arg)));
        }
        // Associative constant folding: c1 * (c2 * x) -> (c1 * c2) * x
        if (
          left.kind === "lit" &&
          right.kind === "bin" &&
          right.op === "*" &&
          right.left.kind === "lit"
        ) {
          return simplifyExpr(bin("*", lit(left.value * right.left.value), right.right));
        }
        // (c1 * x) * c2 -> (c1 * c2) * x
        if (
          right.kind === "lit" &&
          left.kind === "bin" &&
          left.op === "*" &&
          left.left.kind === "lit"
        ) {
          return simplifyExpr(bin("*", lit(left.left.value * right.value), left.right));
        }
        // Pull inner literal constant left: x * (c * y) -> c * (x * y)
        if (
          left.kind !== "lit" &&
          right.kind === "bin" &&
          right.op === "*" &&
          right.left.kind === "lit"
        ) {
          return simplifyScalarStep(bin("*", right.left, bin("*", left, right.right)));
        }
        // (c * x) * y -> c * (x * y)
        if (left.kind === "bin" && left.op === "*" && left.left.kind === "lit") {
          return simplifyScalarStep(bin("*", left.left, bin("*", left.right, right)));
        }
        // Exact cancellation: (a / b) * b -> a
        if (left.kind === "bin" && left.op === "/" && exprEquals(left.right, right)) {
          return left.left;
        }
        // Exact cancellation: b * (a / b) -> a
        if (right.kind === "bin" && right.op === "/" && exprEquals(right.right, left)) {
          return right.left;
        }
        // Exact cancellation: (a / b) * (c * d) when b == c or b == d
        if (left.kind === "bin" && left.op === "/" && right.kind === "bin" && right.op === "*") {
          if (exprEquals(left.right, right.left)) return bin("*", left.left, right.right);
          if (exprEquals(left.right, right.right)) return bin("*", left.left, right.left);
        }
        // Exact cancellation: a * ((b / c) * d) or a * (d * (b / c)) when a == c
        if (right.kind === "bin" && right.op === "*") {
          if (
            right.left.kind === "bin" &&
            right.left.op === "/" &&
            exprEquals(left, right.left.right)
          ) {
            return bin("*", right.left.left, right.right);
          }
          if (
            right.right.kind === "bin" &&
            right.right.op === "/" &&
            exprEquals(left, right.right.right)
          ) {
            return bin("*", right.right.left, right.left);
          }
        }
        // Exact cancellation: (a * (b / c)) * d when c == d, or ((b / c) * a) * d when c == d
        if (left.kind === "bin" && left.op === "*") {
          if (
            left.right.kind === "bin" &&
            left.right.op === "/" &&
            exprEquals(left.right.right, right)
          ) {
            return bin("*", left.left, left.right.left);
          }
          if (
            left.left.kind === "bin" &&
            left.left.op === "/" &&
            exprEquals(left.left.right, right)
          ) {
            return bin("*", left.left.left, left.right);
          }
        }
        // Cancellation: (-1 * x) -> -x handled by simplifyExpr; also (-x) * (-y) -> x * y
        if (left.kind === "neg" && right.kind === "neg") {
          return bin("*", left.arg, right.arg);
        }
        if (left.kind === "neg") {
          return neg(bin("*", left.arg, right));
        }
        if (right.kind === "neg") {
          return neg(bin("*", left, right.arg));
        }
      }

      if (s.op === "^" && left.kind === "call" && left.fn === "sqrt" && right.kind === "lit" && right.value === 2) {
        return left.args[0]!;
      }

      if (s.op === "/") {
        if (
          left.kind === "bin" &&
          left.op === "*" &&
          left.left.kind === "lit" &&
          right.kind === "bin" &&
          right.op === "*" &&
          right.left.kind === "lit" &&
          left.left.value !== 0 &&
          right.left.value !== 0
        ) {
          const c1 = left.left.value;
          const c2 = right.left.value;
          if (c1 === c2) {
            return simplifyScalarStep(bin("/", left.right, right.right));
          }
          if (Number.isInteger(c1 / c2)) {
            return simplifyScalarStep(bin("*", lit(c1 / c2), bin("/", left.right, right.right)));
          }
          if (Number.isInteger(c2 / c1)) {
            return simplifyScalarStep(bin("/", left.right, bin("*", lit(c2 / c1), right.right)));
          }
        }
        if (left.kind === "bin" && left.op === "*") {
          if (exprEquals(left.right, right)) return left.left;
          if (exprEquals(left.left, right)) return left.right;
        }
        if (right.kind === "lit" && right.value !== 0) {
          if (left.kind === "bin" && left.op === "*" && left.left.kind === "lit") {
            const q = left.left.value / right.value;
            if (Number.isInteger(q)) {
              return simplifyExpr(bin("*", lit(q), left.right));
            }
          }
        }
      }

      return simplifyExpr(bin(s.op, left, right));
    }
  }
}

/** Iteratively simplify a lowered scalar expression (constant pulling, cancellation, folding). */
export function simplifyScalarExpr(expr: Expr): Expr {
  let cur = simplifyExpr(expr);
  for (let i = 0; i < 6; i++) {
    const next = simplifyScalarStep(cur);
    if (exprEquals(cur, next)) break;
    cur = next;
  }
  return cur;
}

// ---------------------------------------------------------------------------
// 3. Symbolic Differentiation (`diffScalarExpr`)
// ---------------------------------------------------------------------------

function derivBuiltin(fn: BuiltinFn, args: readonly Expr[], dArgs: readonly Expr[]): Expr {
  const x = args[0]!;
  const dx = dArgs[0]!;
  switch (fn) {
    case "sq":
      return bin("*", bin("*", lit(2), x), dx);
    case "sqrt":
      return bin("/", dx, bin("*", lit(2), call("sqrt", [x])));
    case "exp":
      return bin("*", call("exp", [x]), dx);
    case "log":
      return bin("/", dx, x);
    case "sin":
      return bin("*", call("cos", [x]), dx);
    case "cos":
      return neg(bin("*", call("sin", [x]), dx));
    case "tanh":
      return bin("*", bin("-", lit(1), bin("^", call("tanh", [x]), lit(2))), dx);
    case "sigmoid": {
      const s = call("sigmoid", [x]);
      return bin("*", bin("*", s, bin("-", lit(1), s)), dx);
    }
    case "softplus":
      return bin("*", call("sigmoid", [x]), dx);
    case "logCosh":
      return bin("*", call("tanh", [x]), dx);
    case "welsch":
      return bin("*", call("exp", [neg(x)]), dx);
    case "kl": {
      const w = args[0]!;
      const ell = args[1]!;
      const dw = dArgs[0]!;
      const dell = dArgs[1]!;
      const termW = bin("*", call("klGradW", [w, ell]), dw);
      const termEll = bin("*", bin("-", call("sigmoid", [ell]), w), dell);
      return bin("+", termW, termEll);
    }
    case "clamp":
      return dx;
    case "abs":
    case "max":
    case "min":
    case "klGradW":
      throw new Error(`Symbolic differentiation is not supported for "${fn}".`);
  }
}

function diffNode(expr: Expr, wrt: string): Expr {
  if (!collectFreeSymbols(expr).has(wrt)) {
    return lit(0);
  }
  switch (expr.kind) {
    case "lit":
      return lit(0);
    case "sym":
      return lit(expr.name === wrt ? 1 : 0);
    case "neg":
      return neg(diffNode(expr.arg, wrt));
    case "posPart":
      throw new Error(`Symbolic differentiation of piecewise posPart [...]_+ is not supported yet.`);
    case "bin": {
      const u = expr.left;
      const v = expr.right;
      if (expr.op === "^" && !collectFreeSymbols(v).has(wrt)) {
        if (u.kind === "posPart" && v.kind === "lit" && v.value >= 2) {
          return bin("*", bin("*", v, bin("^", u, lit(v.value - 1))), diffNode(u.arg, wrt));
        }
        const duPow = diffNode(u, wrt);
        if (v.kind === "lit") {
          if (v.value === 0) return lit(0);
          if (v.value === 1) return duPow;
          return bin("*", bin("*", v, bin("^", u, lit(v.value - 1))), duPow);
        }
        return bin("*", bin("*", v, bin("^", u, bin("-", v, lit(1)))), duPow);
      }
      const du = diffNode(u, wrt);
      const dv = diffNode(v, wrt);
      switch (expr.op) {
        case "+":
          return bin("+", du, dv);
        case "-":
          return bin("-", du, dv);
        case "*":
          return bin("+", bin("*", du, v), bin("*", u, dv));
        case "/":
          if (!collectFreeSymbols(v).has(wrt)) {
            return bin("/", du, v);
          }
          return bin("/", bin("-", bin("*", du, v), bin("*", u, dv)), bin("^", v, lit(2)));
        case "^":
          return bin(
            "*",
            bin("^", u, v),
            bin("+", bin("*", dv, call("log", [u])), bin("/", bin("*", v, du), u)),
          );
      }
    }
    case "call": {
      const dArgs = expr.args.map((a) => diffNode(a, wrt));
      return derivBuiltin(expr.fn, expr.args, dArgs);
    }
    case "let": {
      const dVal = diffNode(expr.value, wrt);
      const dBodyWrt = diffNode(expr.body, wrt);
      const dBodyVar = diffNode(expr.body, expr.name);
      return letExprIfNeeded(expr.name, expr.value, bin("+", dBodyWrt, bin("*", dBodyVar, dVal)));
    }
    case "comp":
    case "norm":
    case "agg":
      throw new Error(`Unexpected "${expr.kind}" node in diffScalarExpr (lower vectors first).`);
  }
}

function letExprIfNeeded(name: string, value: Expr, body: Expr): Expr {
  return collectFreeSymbols(body).has(name) ? { kind: "let", name, value, body } : body;
}

/** Symbolically differentiate a scalar `Expr` with respect to `wrt` and simplify. */
export function diffScalarExpr(expr: Expr, wrt: string): Expr {
  return simplifyScalarExpr(diffNode(expr, wrt));
}

// ---------------------------------------------------------------------------
// 4. Local CSE & JS / WGSL Code Emission
// ---------------------------------------------------------------------------

export type CodegenTarget = "js" | "wgsl";

export interface ClosedFormCompileSpec {
  readonly expr: Expr;
  readonly constants?: Readonly<Record<string, number>>;
  readonly vectors?: VectorComponentMap;
  readonly wrt: readonly string[];
  readonly symbolMap: Readonly<Record<string, string>>;
  readonly target: CodegenTarget;
  /** Emit `energyTarget += <energy>;` statement (default: `true`). */
  readonly includeEnergy?: boolean;
  readonly energyTarget?: string;
  /** Map from variable name in `wrt` -> target accumulator expression (e.g. `acc.dFdbx`). */
  readonly gradTargets: Readonly<Record<string, string>>;
  /** Optional runtime guard expression (e.g. `kRing > 0.0`). */
  readonly guard?: string;
  /** Optional diagnostic label (e.g. `"integrators.ts :: needs_foraging"`) shown in errors. */
  readonly context?: string;
  /** Permit WGSL `pow(...)` emission for non-integer exponents (default: `false`). */
  readonly allowWgslPow?: boolean;
  readonly indent?: string;
  readonly tempPrefix?: string;
}

function exprKey(e: Expr): string {
  switch (e.kind) {
    case "lit":
      return `#${e.value}`;
    case "sym":
      return `$${e.name}`;
    case "neg":
      return `(-${exprKey(e.arg)})`;
    case "posPart":
      return `[${exprKey(e.arg)}]_+`;
    case "bin":
      return `(${exprKey(e.left)}${e.op}${exprKey(e.right)})`;
    case "call":
      return `${e.fn}(${e.args.map(exprKey).join(",")})`;
    case "comp":
    case "norm":
    case "let":
    case "agg":
      return JSON.stringify(e);
  }
}

function isTrivialAtom(e: Expr): boolean {
  return e.kind === "lit" || e.kind === "sym" || (e.kind === "neg" && (e.arg.kind === "lit" || e.arg.kind === "sym"));
}

function countSubexprUses(e: Expr, counts: Map<string, number>, nodes: Map<string, Expr>): void {
  if (isTrivialAtom(e)) return;

  // Also hoist compound bases of small integer powers so `((a - b)^2)` computes `a - b` once!
  if (e.kind === "bin" && e.op === "^" && e.right.kind === "lit") {
    const p = e.right.value;
    if ((p === 2 || p === 3 || p === 4) && !isTrivialAtom(e.left)) {
      const baseKey = exprKey(e.left);
      counts.set(baseKey, (counts.get(baseKey) ?? 0) + 1);
    }
  }

  switch (e.kind) {
    case "neg":
    case "posPart":
      countSubexprUses(e.arg, counts, nodes);
      break;
    case "bin":
      countSubexprUses(e.left, counts, nodes);
      countSubexprUses(e.right, counts, nodes);
      break;
    case "call":
      for (const a of e.args) countSubexprUses(a, counts, nodes);
      break;
    default:
      break;
  }

  const key = exprKey(e);
  if (!nodes.has(key)) nodes.set(key, e);
  counts.set(key, (counts.get(key) ?? 0) + 1);
}

function formatFloat(val: number, target: CodegenTarget): string {
  if (Object.is(val, -0)) val = 0;
  const s = String(val);
  if (target === "js") return s;
  return s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`;
}

function formatCodeNode(
  e: Expr,
  target: CodegenTarget,
  symbolMap: Readonly<Record<string, string>>,
  hoisted: ReadonlyMap<string, string>,
  skipSelfHoist = false,
  context?: string,
  allowWgslPow = false,
): string {
  if (!skipSelfHoist && !isTrivialAtom(e)) {
    const key = exprKey(e);
    const alias = hoisted.get(key);
    if (alias !== undefined) return alias;
  }

  const fmtChild = (child: Expr): string =>
    formatCodeNode(child, target, symbolMap, hoisted, false, context, allowWgslPow);
  const ctxPrefix = context ? `[${context}] ` : "";

  switch (e.kind) {
    case "lit":
      return formatFloat(e.value, target);
    case "sym": {
      const mapped = symbolMap[e.name];
      if (mapped === undefined) {
        const mappedKeys = Object.keys(symbolMap);
        const suggestions = suggestSimilarSymbols(e.name, mappedKeys);
        const didYouMean =
          suggestions.length > 0
            ? ` (did you mean ${suggestions.map((s) => `"${s}"`).join(" or ")}?)`
            : "";
        throw new Error(
          `${ctxPrefix}Missing symbolMap entry for "${e.name}" during ${target.toUpperCase()} codegen${didYouMean}. Mapped keys: [${mappedKeys.join(", ")}].`,
        );
      }
      return mapped;
    }
    case "neg":
      return `(-${fmtChild(e.arg)})`;
    case "posPart":
      return target === "js"
        ? `Math.max(0, ${fmtChild(e.arg)})`
        : `max(0.0, ${fmtChild(e.arg)})`;
    case "bin": {
      if (e.op === "^" && e.right.kind === "lit") {
        const p = e.right.value;
        const b = fmtChild(e.left);
        if (p === 2) return `(${b} * ${b})`;
        if (p === 3) return `(${b} * ${b} * ${b})`;
        if (p === 4) return `((${b} * ${b}) * (${b} * ${b}))`;
      }
      if (e.op === "^") {
        if (target === "wgsl" && !allowWgslPow) {
          throw new Error(
            `${ctxPrefix}Unsupported non-integer WGSL exponentiation in "${formatUnicode(e).main}". Use small integer exponents (^2, ^3, ^4) so WGSL avoids pow(), or set allowWgslPow: true.`,
          );
        }
        const fn = target === "wgsl" ? "pow" : "Math.pow";
        return `${fn}(${fmtChild(e.left)}, ${fmtChild(e.right)})`;
      }
      if (e.op === "/" && e.right.kind === "call" && e.right.fn === "sqrt") {
        const eps = target === "wgsl" ? "1e-8" : "1e-12";
        const mx = target === "wgsl" ? "max" : "Math.max";
        return `(${fmtChild(e.left)} / ${mx}(${fmtChild(e.right)}, ${eps}))`;
      }
      return `(${fmtChild(e.left)} ${e.op} ${fmtChild(e.right)})`;
    }
    case "call": {
      const args = e.args.map(fmtChild);
      const a0 = args[0]!;
      switch (e.fn) {
        case "sq":
          return `(${a0} * ${a0})`;
        case "sqrt":
          return `${target === "js" ? "Math.sqrt" : "sqrt"}(${a0})`;
        case "exp":
          return `${target === "js" ? "Math.exp" : "exp"}(${a0})`;
        case "log":
          return `${target === "js" ? "Math.log" : "log"}(${a0})`;
        case "sin":
          return `${target === "js" ? "Math.sin" : "sin"}(${a0})`;
        case "cos":
          return `${target === "js" ? "Math.cos" : "cos"}(${a0})`;
        case "tanh":
          return `${target === "js" ? "Math.tanh" : "safeTanh"}(${a0})`;
        case "abs":
          return `${target === "js" ? "Math.abs" : "abs"}(${a0})`;
        case "max":
          return `${target === "js" ? "Math.max" : "max"}(${args.join(", ")})`;
        case "min":
          return `${target === "js" ? "Math.min" : "min"}(${args.join(", ")})`;
        case "clamp":
          return target === "js"
            ? `Math.min(${args[2]}, Math.max(${args[1]}, ${args[0]}))`
            : `clamp(${args.join(", ")})`;
        case "sigmoid":
          return `sigmoid(${a0})`;
        case "softplus":
          return target === "wgsl"
            ? `log(1.0 + exp(${a0}))`
            : `Math.log1p(Math.exp(${a0}))`;
        case "logCosh":
          return `logCosh(${a0})`;
        case "welsch":
          return target === "js" ? `welschPotential(${a0})` : `(1.0 - exp(-${a0}))`;
        case "kl":
          return `bernoulliKL(${args[0]}, ${args[1]})`;
        case "klGradW":
          return `bernoulliKLGrad(${args[0]}, ${args[1]})`;
      }
    }
    default:
      throw new Error(`Unsupported Expr kind "${e.kind}" in ${target.toUpperCase()} emitter.`);
  }
}

/**
 * Derive exact symbolic derivatives of a closed-form `Expr`, hoist shared sub-expressions
 * via CSE, and emit zero-allocation JavaScript or `f32` WGSL statements.
 */
export function emitClosedFormBlock(spec: ClosedFormCompileSpec): string {
  const indent = spec.indent ?? "";
  const tempPrefix = spec.tempPrefix ?? "_t";
  const includeEnergy = spec.includeEnergy ?? true;

  let primal = lowerVectorsToScalars(spec.expr, spec.vectors ?? {});
  if (spec.constants) {
    primal = simplifyScalarExpr(substituteConstants(primal, spec.constants));
  }

  const gradExprs: Array<{ readonly targetExpr: string; readonly expr: Expr }> = [];
  for (const v of spec.wrt) {
    const gradTarget = spec.gradTargets[v];
    if (!gradTarget) continue;
    const d = diffScalarExpr(primal, v);
    if (d.kind === "lit" && d.value === 0) continue;
    gradExprs.push({ targetExpr: gradTarget, expr: d });
  }

  const roots: Expr[] = [];
  if (includeEnergy) {
    if (!spec.energyTarget) {
      throw new Error(`emitClosedFormBlock requires energyTarget when includeEnergy=true.`);
    }
    roots.push(primal);
  }
  for (const g of gradExprs) roots.push(g.expr);

  // Count repeated compound subexpressions across primal + all derivatives in topological order
  const counts = new Map<string, number>();
  const nodes = new Map<string, Expr>();
  for (const r of roots) {
    countSubexprUses(r, counts, nodes);
  }

  const hoisted = new Map<string, string>();
  const lines: string[] = [];
  const innerIndent = spec.guard ? `${indent}  ` : indent;
  let tempIdx = 0;

  for (const [key, node] of nodes.entries()) {
    if ((counts.get(key) ?? 0) < 2) continue;
    const varName = `${tempPrefix}${tempIdx}`;
    tempIdx += 1;
    const rhs = formatCodeNode(
      node,
      spec.target,
      spec.symbolMap,
      hoisted,
      true,
      spec.context,
      spec.allowWgslPow,
    );
    if (spec.target === "wgsl") {
      lines.push(`${innerIndent}let ${varName}: f32 = ${rhs};`);
    } else {
      lines.push(`${innerIndent}const ${varName} = ${rhs};`);
    }
    hoisted.set(key, varName);
  }

  if (includeEnergy && spec.energyTarget) {
    const eStr = formatCodeNode(
      primal,
      spec.target,
      spec.symbolMap,
      hoisted,
      false,
      spec.context,
      spec.allowWgslPow,
    );
    lines.push(`${innerIndent}${spec.energyTarget} = ${spec.energyTarget} + ${eStr};`);
  }

  for (const g of gradExprs) {
    const gStr = formatCodeNode(
      g.expr,
      spec.target,
      spec.symbolMap,
      hoisted,
      false,
      spec.context,
      spec.allowWgslPow,
    );
    lines.push(`${innerIndent}${g.targetExpr} = ${g.targetExpr} + ${gStr};`);
  }

  if (spec.guard) {
    return `${indent}if (${spec.guard}) {\n${lines.join("\n")}\n${indent}}`;
  }
  return lines.join("\n");
}

const compiledJsCache = new Map<string, (...args: never[]) => void>();

/**
 * Compile a closed-form `Expr` into a zero-allocation Float64 JS function taking `argNames`.
 */
export function compileClosedFormJS<TFn extends (...args: never[]) => void>(
  spec: Omit<ClosedFormCompileSpec, "target" | "indent"> & { readonly argNames: readonly string[] },
): TFn {
  const body = emitClosedFormBlock({
    ...spec,
    target: "js",
    indent: "",
  });

  const cacheKey = `${spec.argNames.join(",")}\n${body}`;
  const cached = compiledJsCache.get(cacheKey);
  if (cached) return cached as TFn;

  const factory = new Function(
    "logCosh",
    "bernoulliKL",
    "bernoulliKLGrad",
    "sigmoid",
    "welschPotential",
    `return function(${spec.argNames.join(", ")}) {\n${body
      .split("\n")
      .map((l) => `  ${l}`)
      .join("\n")}\n};`,
  );

  const fn = factory(logCosh, bernoulliKL, bernoulliKLGrad, sigmoid, welschPotential) as TFn;
  compiledJsCache.set(cacheKey, fn);
  return fn;
}

// ---------------------------------------------------------------------------
// 5. AST Decomposition Helpers for Domain Sums, `let` Bindings & Residuals
// ---------------------------------------------------------------------------

function containsAggDomain(expr: Expr, domain: string): boolean {
  switch (expr.kind) {
    case "lit":
    case "sym":
      return false;
    case "neg":
    case "norm":
    case "posPart":
      return containsAggDomain(expr.arg, domain);
    case "comp":
      return containsAggDomain(expr.vec, domain);
    case "bin":
      return containsAggDomain(expr.left, domain) || containsAggDomain(expr.right, domain);
    case "call":
      return expr.args.some((a) => containsAggDomain(a, domain));
    case "let":
      return containsAggDomain(expr.value, domain) || containsAggDomain(expr.body, domain);
    case "agg":
      return expr.domain === domain || containsAggDomain(expr.body, domain);
  }
}

/**
 * Extract the summand of `sum(... in domain, body)` descending through outer `let` bindings,
 * top-level `+`/`-`, and linear `*`/`/`/`neg` prefactors (pulling those factors onto `body`).
 */
export function extractAggSummand(expr: Expr, domain: string): Expr {
  const walk = (node: Expr): Expr | null => {
    if (node.kind === "agg" && node.domain === domain) {
      return node.body;
    }
    if (node.kind === "let") {
      if (containsAggDomain(node.body, domain) && !containsAggDomain(node.value, domain)) {
        const inner = walk(node.body);
        return inner ? { kind: "let", name: node.name, value: node.value, body: inner } : null;
      }
      return null;
    }
    if (node.kind === "neg") {
      const inner = walk(node.arg);
      return inner ? neg(inner) : null;
    }
    if (node.kind === "bin") {
      const inLeft = containsAggDomain(node.left, domain);
      const inRight = containsAggDomain(node.right, domain);
      if (inLeft && inRight) return null;
      switch (node.op) {
        case "+":
          return inLeft ? walk(node.left) : inRight ? walk(node.right) : null;
        case "-":
          if (inLeft) return walk(node.left);
          if (inRight) {
            const inner = walk(node.right);
            return inner ? neg(inner) : null;
          }
          return null;
        case "*":
          if (inLeft) {
            const inner = walk(node.left);
            return inner ? bin("*", inner, node.right) : null;
          }
          if (inRight) {
            const inner = walk(node.right);
            return inner ? bin("*", node.left, inner) : null;
          }
          return null;
        case "/":
          if (inLeft) {
            const inner = walk(node.left);
            return inner ? bin("/", inner, node.right) : null;
          }
          return null;
        case "^":
          return null;
      }
    }
    return null;
  };

  const out = walk(expr);
  if (!out) {
    const found = collectAggDomains(expr);
    throw new Error(
      `Could not extract linear summand for aggregation domain "${domain}". Found domains: [${found.join(", ")}].`,
    );
  }
  return out;
}

function collectAggDomains(expr: Expr): string[] {
  const domains: string[] = [];
  const walk = (node: Expr): void => {
    switch (node.kind) {
      case "lit":
      case "sym":
        return;
      case "neg":
      case "norm":
      case "posPart":
        walk(node.arg);
        return;
      case "comp":
        walk(node.vec);
        return;
      case "bin":
        walk(node.left);
        walk(node.right);
        return;
      case "call":
        for (const a of node.args) walk(a);
        return;
      case "let":
        walk(node.value);
        walk(node.body);
        return;
      case "agg":
        domains.push(node.domain);
        walk(node.body);
        return;
    }
  };
  walk(expr);
  return domains;
}

/** Find the first `agg(..., domain, body)` anywhere inside `expr` and return its raw `body`. */
export function findAggBody(expr: Expr, domain: string): Expr {
  const walk = (node: Expr): Expr | null => {
    switch (node.kind) {
      case "lit":
      case "sym":
        return null;
      case "neg":
      case "norm":
      case "posPart":
        return walk(node.arg);
      case "comp":
        return walk(node.vec);
      case "bin":
        return walk(node.left) ?? walk(node.right);
      case "call": {
        for (const a of node.args) {
          const hit = walk(a);
          if (hit) return hit;
        }
        return null;
      }
      case "let":
        return walk(node.value) ?? walk(node.body);
      case "agg":
        return node.domain === domain ? node.body : walk(node.body);
    }
  };
  const out = walk(expr);
  if (!out) {
    const found = collectAggDomains(expr);
    throw new Error(
      `Aggregation domain "${domain}" not found in Expr. Found domains: [${found.join(", ")}].`,
    );
  }
  return out;
}

/** Replace all `agg` nodes with `0` and simplify to extract the pure local residual. */
export function extractNonAggResidual(expr: Expr): Expr {
  const strip = (node: Expr): Expr => {
    switch (node.kind) {
      case "lit":
      case "sym":
        return node;
      case "neg":
        return neg(strip(node.arg));
      case "norm":
        return { kind: "norm", arg: strip(node.arg) };
      case "posPart":
        return posPart(strip(node.arg));
      case "comp":
        return { kind: "comp", vec: strip(node.vec), axis: node.axis };
      case "bin":
        return bin(node.op, strip(node.left), strip(node.right));
      case "call":
        return call(node.fn, node.args.map(strip));
      case "let":
        return { kind: "let", name: node.name, value: strip(node.value), body: strip(node.body) };
      case "agg":
        return lit(0);
    }
  };
  return simplifyExpr(strip(expr));
}

/** Extract the RHS expression bound to `let <name> = <value>; ...`, keeping only needed prior `let`s. */
export function extractLetBinding(expr: Expr, name: string): Expr {
  const preceding: Array<{ readonly name: string; readonly value: Expr }> = [];
  let cur: Expr = expr;
  while (cur.kind === "let") {
    if (cur.name === name) {
      let out = cur.value;
      const needed = collectFreeSymbols(out);
      for (let k = preceding.length - 1; k >= 0; k--) {
        const b = preceding[k]!;
        if (needed.has(b.name)) {
          out = { kind: "let", name: b.name, value: b.value, body: out };
          for (const s of collectFreeSymbols(b.value)) {
            needed.add(s);
          }
        }
      }
      return out;
    }
    preceding.push({ name: cur.name, value: cur.value });
    cur = cur.body;
  }
  const foundNames = preceding.map((p) => p.name);
  throw new Error(
    `Let binding "${name}" not found in Expr. Available let bindings: [${foundNames.join(", ")}].`,
  );
}

/** Strip outer `let` bindings to return the final scalar/vector body expression. */
export function extractLetBody(expr: Expr): Expr {
  let cur = expr;
  while (cur.kind === "let") {
    cur = cur.body;
  }
  return cur;
}

/** Replace any `{ kind: "let", name, body }` with `body`, exposing `name` as a free symbol. */
export function unwrapLet(expr: Expr, name: string): Expr {
  switch (expr.kind) {
    case "lit":
    case "sym":
      return expr;
    case "neg":
      return neg(unwrapLet(expr.arg, name));
    case "norm":
      return { kind: "norm", arg: unwrapLet(expr.arg, name) };
    case "posPart":
      return posPart(unwrapLet(expr.arg, name));
    case "comp":
      return { kind: "comp", vec: unwrapLet(expr.vec, name), axis: expr.axis };
    case "bin":
      return bin(expr.op, unwrapLet(expr.left, name), unwrapLet(expr.right, name));
    case "call":
      return call(expr.fn, expr.args.map((a) => unwrapLet(a, name)));
    case "let":
      if (expr.name === name) {
        return unwrapLet(expr.body, name);
      }
      return {
        kind: "let",
        name: expr.name,
        value: unwrapLet(expr.value, name),
        body: unwrapLet(expr.body, name),
      };
    case "agg":
      return {
        ...expr,
        body: unwrapLet(expr.body, name),
      };
  }
}

// ---------------------------------------------------------------------------
// 6. General Single-Domain Decomposition & JS / WGSL Loop Compilation
// ---------------------------------------------------------------------------

export interface DomainTermDecomposition {
  readonly domain: string;
  readonly aggOp: "sum" | "logSumExp";
  /** Outer local factor multiplying the aggregation (`lit(1)` if unscaled). */
  readonly outerFactor: Expr;
  /** Raw body expression inside `sum(...)` / `logSumExp(...)`. */
  readonly aggBody: Expr;
  /** Local closed-form residual outside the aggregation (`null` if identically 0). */
  readonly residual: Expr | null;
}

function collectAllAggs(
  expr: Expr,
): Array<{ readonly op: "sum" | "mean" | "logSumExp"; readonly domain: string }> {
  const aggs: Array<{ readonly op: "sum" | "mean" | "logSumExp"; readonly domain: string }> = [];
  const walk = (node: Expr): void => {
    switch (node.kind) {
      case "lit":
      case "sym":
        return;
      case "neg":
      case "norm":
      case "posPart":
        walk(node.arg);
        return;
      case "comp":
        walk(node.vec);
        return;
      case "bin":
        walk(node.left);
        walk(node.right);
        return;
      case "call":
        for (const a of node.args) walk(a);
        return;
      case "let":
        walk(node.value);
        walk(node.body);
        return;
      case "agg":
        aggs.push({ op: node.op, domain: node.domain });
        walk(node.body);
        return;
    }
  };
  walk(expr);
  return aggs;
}

function hasAnyAgg(expr: Expr): boolean {
  switch (expr.kind) {
    case "lit":
    case "sym":
      return false;
    case "neg":
    case "norm":
    case "posPart":
      return hasAnyAgg(expr.arg);
    case "comp":
      return hasAnyAgg(expr.vec);
    case "bin":
      return hasAnyAgg(expr.left) || hasAnyAgg(expr.right);
    case "call":
      return expr.args.some(hasAnyAgg);
    case "let":
      return hasAnyAgg(expr.value) || hasAnyAgg(expr.body);
    case "agg":
      return true;
  }
}

function wrapLetIfUsed(name: string, value: Expr, target: Expr): Expr {
  return collectFreeSymbols(target).has(name)
    ? { kind: "let", name, value, body: target }
    : target;
}

/**
 * Decompose any single-domain affine aggregation `Expr`:
 *   `F = outerFactor(local) * Agg_{k in domain}(aggBody(local, k)) + residual(local)`
 * where `Agg` is `"sum"` or `"logSumExp"`.
 */
export function decomposeDomainTerm(
  expr: Expr,
  expectedDomain?: string,
  context?: string,
): DomainTermDecomposition {
  const ctxPrefix = context ? `[${context}] ` : "";
  const aggs = collectAllAggs(expr);
  if (aggs.length === 0) {
    const expHint = expectedDomain ? ` over domain "${expectedDomain}"` : "";
    throw new Error(
      `${ctxPrefix}Expected a single domain aggregation (sum or logSumExp)${expHint}, but found none.`,
    );
  }
  if (aggs.length > 1) {
    throw new Error(
      `${ctxPrefix}Expected a single domain aggregation, found ${aggs.length} aggregations: [${aggs
        .map((a) => `${a.op}(${a.domain})`)
        .join(", ")}].`,
    );
  }
  const aggMeta = aggs[0]!;
  if (aggMeta.op !== "sum" && aggMeta.op !== "logSumExp") {
    throw new Error(
      `${ctxPrefix}Unsupported domain aggregation op "${aggMeta.op}" over "${aggMeta.domain}". Supported ops: "sum", "logSumExp".`,
    );
  }
  if (expectedDomain !== undefined && aggMeta.domain !== expectedDomain) {
    throw new Error(
      `${ctxPrefix}Domain mismatch: expected "${expectedDomain}", found ${aggMeta.op} over "${aggMeta.domain}".`,
    );
  }

  interface WalkRes {
    readonly aggOp: "sum" | "logSumExp";
    readonly domain: string;
    readonly outerFactor: Expr;
    readonly aggBody: Expr;
    readonly residual: Expr;
  }

  const walk = (node: Expr): WalkRes => {
    switch (node.kind) {
      case "agg":
        if (node.op !== "sum" && node.op !== "logSumExp") {
          throw new Error(
            `${ctxPrefix}Unsupported domain aggregation op "${node.op}" over "${node.domain}".`,
          );
        }
        return {
          aggOp: node.op,
          domain: node.domain,
          outerFactor: lit(1),
          aggBody: node.body,
          residual: lit(0),
        };

      case "let": {
        if (hasAnyAgg(node.value)) {
          throw new Error(
            `${ctxPrefix}Cannot decompose domain term when aggregation sits inside \`let ${node.name} = ...\`.`,
          );
        }
        const inner = walk(node.body);
        return {
          aggOp: inner.aggOp,
          domain: inner.domain,
          outerFactor: wrapLetIfUsed(node.name, node.value, inner.outerFactor),
          aggBody: wrapLetIfUsed(node.name, node.value, inner.aggBody),
          residual: wrapLetIfUsed(node.name, node.value, inner.residual),
        };
      }

      case "neg": {
        const inner = walk(node.arg);
        return {
          aggOp: inner.aggOp,
          domain: inner.domain,
          outerFactor: neg(inner.outerFactor),
          aggBody: inner.aggBody,
          residual: neg(inner.residual),
        };
      }

      case "bin": {
        const inL = hasAnyAgg(node.left);
        const inR = hasAnyAgg(node.right);
        switch (node.op) {
          case "+": {
            const inner = walk(inL ? node.left : node.right);
            const other = inL ? node.right : node.left;
            return {
              ...inner,
              residual: bin("+", inner.residual, other),
            };
          }
          case "-": {
            if (inL) {
              const inner = walk(node.left);
              return {
                ...inner,
                residual: bin("-", inner.residual, node.right),
              };
            }
            const inner = walk(node.right);
            return {
              ...inner,
              outerFactor: neg(inner.outerFactor),
              residual: bin("-", node.left, inner.residual),
            };
          }
          case "*": {
            const inner = walk(inL ? node.left : node.right);
            const scale = inL ? node.right : node.left;
            return {
              ...inner,
              outerFactor: bin("*", inner.outerFactor, scale),
              residual: bin("*", inner.residual, scale),
            };
          }
          case "/": {
            if (inR) {
              throw new Error(
                `${ctxPrefix}Aggregation over "${aggMeta.domain}" cannot appear in a denominator.`,
              );
            }
            const inner = walk(node.left);
            return {
              ...inner,
              outerFactor: bin("/", inner.outerFactor, node.right),
              residual: bin("/", inner.residual, node.right),
            };
          }
          case "^":
            throw new Error(
              `${ctxPrefix}Nonlinear power '^' around aggregation over "${aggMeta.domain}" is not affine.`,
            );
        }
      }

      default:
        throw new Error(
          `${ctxPrefix}Unsupported nonlinear "${node.kind}" node wrapping aggregation over "${aggMeta.domain}".`,
        );
    }
  };

  const raw = walk(expr);
  const outerFactor = simplifyExpr(raw.outerFactor);
  const residualSimplified = simplifyExpr(raw.residual);
  const residual =
    residualSimplified.kind === "lit" && residualSimplified.value === 0 ? null : residualSimplified;

  return {
    domain: raw.domain,
    aggOp: raw.aggOp,
    outerFactor,
    aggBody: raw.aggBody,
    residual,
  };
}

export interface EmitDomainLoopSpec {
  readonly expr: Expr;
  readonly domain: string;
  readonly target: CodegenTarget;
  /** Host expression evaluating to the active domain item count (e.g. `"siteCount"`). */
  readonly itemCountExpr: string;
  /** Optional loop index identifier used in per-item `symbolMap` expressions (default `"_k"`). */
  readonly indexVar?: string;
  /** Maximum item capacity; required when `target === "wgsl"` and `aggOp === "logSumExp"`. */
  readonly maxItems?: number;
  readonly constants?: Readonly<Record<string, number>>;
  readonly vectors?: VectorComponentMap;
  readonly wrt: readonly string[];
  readonly symbolMap: Readonly<Record<string, string>>;
  readonly energyTarget?: string;
  readonly includeEnergy?: boolean;
  readonly gradTargets: Readonly<Record<string, string>>;
  readonly guard?: string;
  readonly indent?: string;
  readonly tempPrefix?: string;
  readonly allowWgslPow?: boolean;
  /** Human-readable caller site shown in diagnostics (e.g. `"integrators.ts :: needs_foraging"`). */
  readonly context: string;
}

function emitDomainLoopBlockInternal(
  spec: EmitDomainLoopSpec,
  closureDecls?: string[],
): string {
  const indent = spec.indent ?? "";
  const p = spec.tempPrefix ?? "_dom";
  const idx = spec.indexVar ?? "_k";
  const includeEnergy = spec.includeEnergy ?? true;
  const decomp = decomposeDomainTerm(spec.expr, spec.domain, spec.context);
  const isWgsl = spec.target === "wgsl";
  const bodyIndent = spec.guard ? `${indent}  ` : indent;
  const out: string[] = [];

  if (decomp.aggOp === "sum") {
    const cntVar = `${p}_cnt`;
    const loopHeader = isWgsl
      ? `${bodyIndent}let ${cntVar}: u32 = ${spec.itemCountExpr};\n${bodyIndent}for (var ${idx}: u32 = 0u; ${idx} < ${cntVar}; ${idx} = ${idx} + 1u) {`
      : `${bodyIndent}const ${cntVar} = ${spec.itemCountExpr};\n${bodyIndent}for (let ${idx} = 0; ${idx} < ${cntVar}; ${idx}++) {`;

    const loopBody = emitClosedFormBlock({
      expr: bin("*", decomp.outerFactor, decomp.aggBody),
      constants: spec.constants,
      vectors: spec.vectors,
      wrt: spec.wrt,
      symbolMap: spec.symbolMap,
      target: spec.target,
      energyTarget: spec.energyTarget,
      includeEnergy,
      gradTargets: spec.gradTargets,
      indent: `${bodyIndent}  `,
      tempPrefix: `${p}b_`,
      allowWgslPow: spec.allowWgslPow,
      context: `${spec.context} (${decomp.domain} sum)`,
    });

    out.push(loopHeader);
    if (loopBody) out.push(loopBody);
    out.push(`${bodyIndent}}`);
  } else {
    // logSumExp: exact two-pass max-shifted LSE + outer product/chain rule wrt local params
    let bodyPrimal = lowerVectorsToScalars(decomp.aggBody, spec.vectors ?? {});
    if (spec.constants) {
      bodyPrimal = simplifyScalarExpr(substituteConstants(bodyPrimal, spec.constants));
    }

    const activeBodyWrt = spec.wrt.filter((v) => {
      if (!spec.gradTargets[v]) return false;
      const d = diffScalarExpr(bodyPrimal, v);
      return !(d.kind === "lit" && d.value === 0);
    });

    const cntVar = `${p}_cnt`;
    const limitVar = `${p}_n`;
    const maxVar = `${p}_max`;
    const valsArr = `${p}_vals`;
    const gradArrs = activeBodyWrt.map((_, k) => `${p}_g${k}`);

    if (isWgsl) {
      if (!spec.maxItems || !Number.isInteger(spec.maxItems) || spec.maxItems <= 0) {
        throw new Error(
          `[${spec.context}] emitDomainLoopBlock requires a positive integer \`maxItems\` for WGSL logSumExp over "${spec.domain}".`,
        );
      }
      const cap = spec.maxItems;
      out.push(`${bodyIndent}let ${cntVar}: u32 = min(${cap}u, ${spec.itemCountExpr});`);
      out.push(`${bodyIndent}var ${maxVar}: f32 = -1e9;`);
      out.push(`${bodyIndent}var ${valsArr}: array<f32, ${cap}>;`);
      for (const gArr of gradArrs) {
        out.push(`${bodyIndent}var ${gArr}: array<f32, ${cap}>;`);
      }
      out.push(`${bodyIndent}for (var ${idx}: u32 = 0u; ${idx} < ${cntVar}; ${idx} = ${idx} + 1u) {`);
    } else {
      out.push(`${bodyIndent}const ${cntVar} = ${spec.itemCountExpr};`);
      out.push(`${bodyIndent}if (${cntVar} > 0) {`);
      const innerBlockIndent = `${bodyIndent}  `;
      out.push(`${innerBlockIndent}let ${maxVar} = -Infinity;`);
      if (closureDecls) {
        closureDecls.push(`let ${valsArr} = new Float64Array(16);`);
        out.push(`${innerBlockIndent}if (${valsArr}.length < ${cntVar}) ${valsArr} = new Float64Array(${cntVar});`);
        for (const gArr of gradArrs) {
          closureDecls.push(`let ${gArr} = new Float64Array(16);`);
          out.push(`${innerBlockIndent}if (${gArr}.length < ${cntVar}) ${gArr} = new Float64Array(${cntVar});`);
        }
      } else {
        out.push(`${innerBlockIndent}const ${valsArr} = new Float64Array(${cntVar});`);
        for (const gArr of gradArrs) {
          out.push(`${innerBlockIndent}const ${gArr} = new Float64Array(${cntVar});`);
        }
      }
      void limitVar;
    }

    const pass1Indent = isWgsl ? `${bodyIndent}  ` : `${bodyIndent}    `;
    if (!isWgsl) {
      out.push(`${bodyIndent}  for (let ${idx} = 0; ${idx} < ${cntVar}; ${idx}++) {`);
    }

    const bv = `${p}_bv`;
    const bodyGradTargets: Record<string, string> = {};
    const bgVars: string[] = [];
    if (isWgsl) {
      out.push(`${pass1Indent}var ${bv}: f32 = 0.0;`);
      activeBodyWrt.forEach((v, k) => {
        const bg = `${p}_bg${k}`;
        bgVars.push(bg);
        bodyGradTargets[v] = bg;
        out.push(`${pass1Indent}var ${bg}: f32 = 0.0;`);
      });
    } else {
      out.push(`${pass1Indent}let ${bv} = 0;`);
      activeBodyWrt.forEach((v, k) => {
        const bg = `${p}_bg${k}`;
        bgVars.push(bg);
        bodyGradTargets[v] = bg;
        out.push(`${pass1Indent}let ${bg} = 0;`);
      });
    }

    const pass1Body = emitClosedFormBlock({
      expr: decomp.aggBody,
      constants: spec.constants,
      vectors: spec.vectors,
      wrt: activeBodyWrt,
      symbolMap: spec.symbolMap,
      target: spec.target,
      energyTarget: bv,
      includeEnergy: true,
      gradTargets: bodyGradTargets,
      indent: pass1Indent,
      tempPrefix: `${p}b_`,
      allowWgslPow: spec.allowWgslPow,
      context: `${spec.context} (${decomp.domain} body)`,
    });
    if (pass1Body) out.push(pass1Body);

    out.push(`${pass1Indent}${valsArr}[${idx}] = ${bv};`);
    activeBodyWrt.forEach((_, k) => {
      out.push(`${pass1Indent}${gradArrs[k]}[${idx}] = ${bgVars[k]};`);
    });
    out.push(`${pass1Indent}if (${bv} > ${maxVar}) { ${maxVar} = ${bv}; }`);
    out.push(`${isWgsl ? bodyIndent : `${bodyIndent}  `}}`);

    // Pass 2: sum exp weights & weighted derivatives
    const p2Indent = isWgsl ? bodyIndent : `${bodyIndent}  `;
    const sumWVar = `${p}_sumW`;
    const sumGVars = activeBodyWrt.map((_, k) => `${p}_sG${k}`);
    const wVar = `${p}_w`;

    if (isWgsl) {
      out.push(`${p2Indent}var ${sumWVar}: f32 = 0.0;`);
      for (const sG of sumGVars) out.push(`${p2Indent}var ${sG}: f32 = 0.0;`);
      out.push(`${p2Indent}for (var ${idx}: u32 = 0u; ${idx} < ${cntVar}; ${idx} = ${idx} + 1u) {`);
      out.push(`${p2Indent}  let ${wVar} = exp(max(${valsArr}[${idx}] - ${maxVar}, -30.0));`);
    } else {
      out.push(`${p2Indent}let ${sumWVar} = 0;`);
      for (const sG of sumGVars) out.push(`${p2Indent}let ${sG} = 0;`);
      out.push(`${p2Indent}for (let ${idx} = 0; ${idx} < ${cntVar}; ${idx}++) {`);
      out.push(`${p2Indent}  const ${wVar} = Math.exp(${valsArr}[${idx}] - ${maxVar});`);
    }
    out.push(`${p2Indent}  ${sumWVar} = ${sumWVar} + ${wVar};`);
    for (let k = 0; k < activeBodyWrt.length; k++) {
      out.push(`${p2Indent}  ${sumGVars[k]} = ${sumGVars[k]} + ${wVar} * ${gradArrs[k]}[${idx}];`);
    }
    out.push(`${p2Indent}}`);

    // Outer combine: outerFactor * __agg_val
    const sumThresh = isWgsl ? "1e-6" : "1e-12";
    const lseVar = `${p}_lse`;
    const dOutVar = `${p}_dOut`;
    const invSumWVar = `${p}_invW`;
    out.push(`${p2Indent}if (${sumWVar} > ${sumThresh}) {`);
    const p3Indent = `${p2Indent}  `;
    if (isWgsl) {
      out.push(`${p3Indent}let ${lseVar} = ${maxVar} + log(${sumWVar});`);
      out.push(`${p3Indent}var ${dOutVar}: f32 = 0.0;`);
    } else {
      out.push(`${p3Indent}const ${lseVar} = ${maxVar} + Math.log(${sumWVar});`);
      out.push(`${p3Indent}let ${dOutVar} = 0;`);
    }

    const outerBlock = emitClosedFormBlock({
      expr: bin("*", decomp.outerFactor, sym("__agg_val")),
      constants: spec.constants,
      vectors: spec.vectors,
      wrt: [...spec.wrt, "__agg_val"],
      symbolMap: { ...spec.symbolMap, __agg_val: lseVar },
      target: spec.target,
      energyTarget: spec.energyTarget,
      includeEnergy,
      gradTargets: { ...spec.gradTargets, __agg_val: dOutVar },
      indent: p3Indent,
      tempPrefix: `${p}o_`,
      allowWgslPow: spec.allowWgslPow,
      context: `${spec.context} (${decomp.domain} outer)`,
    });
    if (outerBlock) out.push(outerBlock);

    if (activeBodyWrt.length > 0) {
      if (isWgsl) {
        out.push(`${p3Indent}let ${invSumWVar} = 1.0 / ${sumWVar};`);
      } else {
        out.push(`${p3Indent}const ${invSumWVar} = 1 / ${sumWVar};`);
      }
      activeBodyWrt.forEach((v, k) => {
        const gt = spec.gradTargets[v]!;
        out.push(`${p3Indent}${gt} = ${gt} + ${dOutVar} * (${sumGVars[k]} * ${invSumWVar});`);
      });
    }
    out.push(`${p2Indent}}`);

    if (!isWgsl) {
      out.push(`${bodyIndent}}`);
    }
  }

  if (decomp.residual !== null) {
    const resBlock = emitClosedFormBlock({
      expr: decomp.residual,
      constants: spec.constants,
      vectors: spec.vectors,
      wrt: spec.wrt,
      symbolMap: spec.symbolMap,
      target: spec.target,
      energyTarget: spec.energyTarget,
      includeEnergy,
      gradTargets: spec.gradTargets,
      indent: bodyIndent,
      tempPrefix: `${p}r_`,
      allowWgslPow: spec.allowWgslPow,
      context: `${spec.context} (${decomp.domain} residual)`,
    });
    if (resBlock) out.push(resBlock);
  }

  if (spec.guard) {
    return `${indent}if (${spec.guard}) {\n${out.join("\n")}\n${indent}}`;
  }
  return out.join("\n");
}

/**
 * Emit a complete JS or WGSL block for any single-domain `sum` or `logSumExp` `Expr`,
 * including outer prefactors (with exact chain/product rules) and local residuals.
 */
export function emitDomainLoopBlock(spec: EmitDomainLoopSpec): string {
  return emitDomainLoopBlockInternal(spec);
}

export interface CompileDomainTermJSSpec
  extends Omit<EmitDomainLoopSpec, "target" | "indent" | "maxItems" | "allowWgslPow"> {
  readonly argNames: readonly string[];
}

const compiledDomainJsCache = new Map<string, (...args: never[]) => void>();

/**
 * Compile a single-domain `sum` or `logSumExp` `Expr` into a zero-allocation Float64 JS function.
 */
export function compileDomainTermJS<TFn extends (...args: never[]) => void>(
  spec: CompileDomainTermJSSpec,
): TFn {
  const closureDecls: string[] = [];
  const body = emitDomainLoopBlockInternal(
    {
      ...spec,
      target: "js",
      indent: "",
    },
    closureDecls,
  );

  const declSrc = closureDecls.join("\n");
  const cacheKey = `${spec.argNames.join(",")}\n${declSrc}\n${body}`;
  const cached = compiledDomainJsCache.get(cacheKey);
  if (cached) return cached as TFn;

  const fnBody = `${declSrc ? `${declSrc}\n` : ""}return function(${spec.argNames.join(", ")}) {\n${body
    .split("\n")
    .map((l) => `  ${l}`)
    .join("\n")}\n};`;

  const factory = new Function(
    "logCosh",
    "bernoulliKL",
    "bernoulliKLGrad",
    "sigmoid",
    "welschPotential",
    fnBody,
  );

  const fn = factory(logCosh, bernoulliKL, bernoulliKLGrad, sigmoid, welschPotential) as TFn;
  compiledDomainJsCache.set(cacheKey, fn);
  return fn;
}
