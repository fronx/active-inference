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
  lit,
  neg,
  posPart,
  simplifyExpr,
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
      return posPart(simplifyScalarStep(s.arg));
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

      if (s.op === "/" && right.kind === "lit" && right.value !== 0) {
        if (left.kind === "bin" && left.op === "*" && left.left.kind === "lit") {
          const q = left.left.value / right.value;
          if (Number.isInteger(q)) {
            return simplifyExpr(bin("*", lit(q), left.right));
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
          if (!collectFreeSymbols(v).has(wrt)) {
            if (v.kind === "lit") {
              if (v.value === 0) return lit(0);
              if (v.value === 1) return du;
              return bin("*", bin("*", v, bin("^", u, lit(v.value - 1))), du);
            }
            return bin("*", bin("*", v, bin("^", u, bin("-", v, lit(1)))), du);
          }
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
): string {
  if (!skipSelfHoist && !isTrivialAtom(e)) {
    const key = exprKey(e);
    const alias = hoisted.get(key);
    if (alias !== undefined) return alias;
  }

  const fmtChild = (child: Expr): string =>
    formatCodeNode(child, target, symbolMap, hoisted, false);

  switch (e.kind) {
    case "lit":
      return formatFloat(e.value, target);
    case "sym": {
      const mapped = symbolMap[e.name];
      if (mapped === undefined) {
        throw new Error(`Missing symbolMap entry for "${e.name}" during ${target.toUpperCase()} codegen.`);
      }
      return mapped;
    }
    case "neg":
      return `(-${fmtChild(e.arg)})`;
    case "posPart":
      return `max(${formatFloat(0, target)}, ${fmtChild(e.arg)})`;
    case "bin": {
      if (e.op === "^" && e.right.kind === "lit") {
        const p = e.right.value;
        const b = fmtChild(e.left);
        if (p === 2) return `(${b} * ${b})`;
        if (p === 3) return `(${b} * ${b} * ${b})`;
        if (p === 4) return `((${b} * ${b}) * (${b} * ${b}))`;
      }
      if (e.op === "^") {
        const fn = target === "wgsl" ? "pow" : "Math.pow";
        return `${fn}(${fmtChild(e.left)}, ${fmtChild(e.right)})`;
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
    const rhs = formatCodeNode(node, spec.target, spec.symbolMap, hoisted, true);
    if (spec.target === "wgsl") {
      lines.push(`${innerIndent}let ${varName}: f32 = ${rhs};`);
    } else {
      lines.push(`${innerIndent}const ${varName} = ${rhs};`);
    }
    hoisted.set(key, varName);
  }

  if (includeEnergy && spec.energyTarget) {
    const eStr = formatCodeNode(primal, spec.target, spec.symbolMap, hoisted);
    lines.push(`${innerIndent}${spec.energyTarget} = ${spec.energyTarget} + ${eStr};`);
  }

  for (const g of gradExprs) {
    const gStr = formatCodeNode(g.expr, spec.target, spec.symbolMap, hoisted);
    lines.push(`${innerIndent}${g.targetExpr} = ${g.targetExpr} + ${gStr};`);
  }

  if (spec.guard) {
    return `${indent}if (${spec.guard}) {\n${lines.join("\n")}\n${indent}}`;
  }
  return lines.join("\n");
}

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

  return factory(logCosh, bernoulliKL, bernoulliKLGrad, sigmoid, welschPotential) as TFn;
}
