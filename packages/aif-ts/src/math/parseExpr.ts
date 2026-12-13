/**
 * Pure-Math Recursive-Descent Parser (`parseExpr`) for Symbolic VFE Equations.
 *
 * Parses clean mathematical text into an {@link Expr} AST supporting:
 * - Arithmetic & right-associative power: `+ - * / ^`, unary `-`, parentheses `(...)`
 * - 2D vector norms & components: `||u - v||`, `v.x`, `v.y`
 * - Positive-part brackets: `[r - d]_+`
 * - Scoped local definitions: `let E_b = 0.5 * pi_bms * ||b_i - s_j||^2; ...` (or `in`)
 * - Domain aggregations: `sum(j in peers, ...)`, `mean(m in rays, ...)`, `logSumExp(s in sites, ...)`
 * - Built-in mathematical functions: `sq`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`,
 *   `sigmoid`, `softplus`, `logCosh`, `abs`, `welsch`, `kl`, `max`, `min`, `clamp`
 *
 * Zero runtime dependencies.
 */

import {
  agg,
  bin,
  call,
  comp,
  letExpr,
  lit,
  neg,
  norm,
  posPart,
  sym,
  type BuiltinFn,
  type Expr,
} from "./expr.js";

type TokenKind =
  | "num"
  | "ident"
  | "plus"
  | "minus"
  | "star"
  | "slash"
  | "caret"
  | "lparen"
  | "rparen"
  | "lbrack"
  | "rbrack_plus"
  | "bars"
  | "comma"
  | "semi"
  | "eq"
  | "dot"
  | "eof";

interface Token {
  readonly kind: TokenKind;
  readonly text: string;
  readonly line: number;
  readonly col: number;
}

const BUILTIN_ARITIES: Readonly<Record<BuiltinFn, number>> = {
  sq: 1,
  sqrt: 1,
  exp: 1,
  log: 1,
  sin: 1,
  cos: 1,
  tanh: 1,
  sigmoid: 1,
  softplus: 1,
  logCosh: 1,
  abs: 1,
  welsch: 1,
  kl: 2,
  klGradW: 2,
  max: 2,
  min: 2,
  clamp: 3,
};

function isDigit(ch: string): boolean {
  return ch >= "0" && ch <= "9";
}

function isIdentStart(ch: string): boolean {
  return (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
}

function isIdentPart(ch: string): boolean {
  return isIdentStart(ch) || isDigit(ch);
}

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  let line = 1;
  let lineStart = 0;
  const n = source.length;

  while (i < n) {
    const ch = source[i]!;
    if (ch === " " || ch === "\t" || ch === "\r") {
      i += 1;
      continue;
    }
    if (ch === "\n") {
      i += 1;
      line += 1;
      lineStart = i;
      continue;
    }

    const col = i - lineStart + 1;

    // Numbers (integers, decimals, scientific notation)
    if (isDigit(ch) || (ch === "." && i + 1 < n && isDigit(source[i + 1]!))) {
      const start = i;
      while (i < n && isDigit(source[i]!)) i += 1;
      if (i < n && source[i] === ".") {
        i += 1;
        while (i < n && isDigit(source[i]!)) i += 1;
      }
      if (i < n && (source[i] === "e" || source[i] === "E")) {
        const expStart = i;
        i += 1;
        if (i < n && (source[i] === "+" || source[i] === "-")) i += 1;
        if (i < n && isDigit(source[i]!)) {
          while (i < n && isDigit(source[i]!)) i += 1;
        } else {
          throw new SyntaxError(
            `Malformed exponent in number "${source.slice(start, expStart + 1)}" at line ${line}, col ${col}.`,
          );
        }
      }
      tokens.push({ kind: "num", text: source.slice(start, i), line, col });
      continue;
    }

    // Identifiers & keywords
    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < n && isIdentPart(source[i]!)) i += 1;
      tokens.push({ kind: "ident", text: source.slice(start, i), line, col });
      continue;
    }

    // Multi-char delimiters: || and ]_+
    if (ch === "|" && i + 1 < n && source[i + 1] === "|") {
      tokens.push({ kind: "bars", text: "||", line, col });
      i += 2;
      continue;
    }
    if (ch === "]" && i + 2 < n && source[i + 1] === "_" && source[i + 2] === "+") {
      tokens.push({ kind: "rbrack_plus", text: "]_+", line, col });
      i += 3;
      continue;
    }

    // Single-char operators & punctuation
    switch (ch) {
      case "+":
        tokens.push({ kind: "plus", text: ch, line, col });
        i += 1;
        continue;
      case "-":
        tokens.push({ kind: "minus", text: ch, line, col });
        i += 1;
        continue;
      case "*":
        tokens.push({ kind: "star", text: ch, line, col });
        i += 1;
        continue;
      case "/":
        tokens.push({ kind: "slash", text: ch, line, col });
        i += 1;
        continue;
      case "^":
        tokens.push({ kind: "caret", text: ch, line, col });
        i += 1;
        continue;
      case "(":
        tokens.push({ kind: "lparen", text: ch, line, col });
        i += 1;
        continue;
      case ")":
        tokens.push({ kind: "rparen", text: ch, line, col });
        i += 1;
        continue;
      case "[":
        tokens.push({ kind: "lbrack", text: ch, line, col });
        i += 1;
        continue;
      case ",":
        tokens.push({ kind: "comma", text: ch, line, col });
        i += 1;
        continue;
      case ";":
        tokens.push({ kind: "semi", text: ch, line, col });
        i += 1;
        continue;
      case "=":
        tokens.push({ kind: "eq", text: ch, line, col });
        i += 1;
        continue;
      case ".":
        tokens.push({ kind: "dot", text: ch, line, col });
        i += 1;
        continue;
      default:
        throw new SyntaxError(`Unexpected character "${ch}" at line ${line}, col ${col}.`);
    }
  }

  tokens.push({ kind: "eof", text: "", line, col: Math.max(1, n - lineStart + 1) });
  return tokens;
}

class ExprParser {
  private readonly tokens: readonly Token[];
  private pos = 0;

  constructor(tokens: readonly Token[]) {
    this.tokens = tokens;
  }

  private peek(): Token {
    return this.tokens[this.pos] ?? this.tokens[this.tokens.length - 1]!;
  }

  private advance(): Token {
    const tok = this.peek();
    if (tok.kind !== "eof") this.pos += 1;
    return tok;
  }

  private expect(kind: TokenKind, expectedText: string): Token {
    const tok = this.peek();
    if (tok.kind !== kind) {
      throw new SyntaxError(
        `Expected ${expectedText}, found "${tok.text || "<eof>"}" at line ${tok.line}, col ${tok.col}.`,
      );
    }
    return this.advance();
  }

  public parseRoot(): Expr {
    const e = this.parseLetChain();
    const end = this.peek();
    if (end.kind !== "eof") {
      throw new SyntaxError(
        `Unexpected trailing token "${end.text}" at line ${end.line}, col ${end.col}.`,
      );
    }
    return e;
  }

  private parseLetChain(): Expr {
    const tok = this.peek();
    if (tok.kind === "ident" && tok.text === "let") {
      this.advance();
      const nameTok = this.expect("ident", "variable name after 'let'");
      this.expect("eq", "'='");
      const value = this.parseAddSub();
      const sep = this.peek();
      if (sep.kind === "semi") {
        this.advance();
      } else if (sep.kind === "ident" && sep.text === "in") {
        this.advance();
      } else {
        throw new SyntaxError(
          `Expected ';' or 'in' after let binding for "${nameTok.text}" at line ${sep.line}, col ${sep.col}.`,
        );
      }
      const body = this.parseLetChain();
      return letExpr(nameTok.text, value, body);
    }
    return this.parseAddSub();
  }

  private parseAddSub(): Expr {
    let left = this.parseMulDiv();
    while (true) {
      const tok = this.peek();
      if (tok.kind === "plus") {
        this.advance();
        left = bin("+", left, this.parseMulDiv());
      } else if (tok.kind === "minus") {
        this.advance();
        left = bin("-", left, this.parseMulDiv());
      } else {
        break;
      }
    }
    return left;
  }

  private parseMulDiv(): Expr {
    let left = this.parseUnary();
    while (true) {
      const tok = this.peek();
      if (tok.kind === "star") {
        this.advance();
        left = bin("*", left, this.parseUnary());
      } else if (tok.kind === "slash") {
        this.advance();
        left = bin("/", left, this.parseUnary());
      } else {
        break;
      }
    }
    return left;
  }

  private parseUnary(): Expr {
    const tok = this.peek();
    if (tok.kind === "minus") {
      this.advance();
      return neg(this.parseUnary());
    }
    return this.parsePower();
  }

  private parsePower(): Expr {
    const base = this.parsePostfix();
    if (this.peek().kind === "caret") {
      this.advance();
      // Exponent accepts unary minus (e.g. `x^-2`) while `-x^2` binds `-` outside `parsePower()`
      const exponent = this.parseUnary();
      return bin("^", base, exponent);
    }
    return base;
  }

  private parsePostfix(): Expr {
    let target = this.parsePrimary();
    while (this.peek().kind === "dot") {
      this.advance();
      const axisTok = this.expect("ident", "vector component 'x' or 'y' after '.'");
      if (axisTok.text !== "x" && axisTok.text !== "y") {
        throw new SyntaxError(
          `Expected vector component '.x' or '.y', found ".${axisTok.text}" at line ${axisTok.line}, col ${axisTok.col}.`,
        );
      }
      target = comp(target, axisTok.text);
    }
    return target;
  }

  private parsePrimary(): Expr {
    const tok = this.peek();

    if (tok.kind === "num") {
      this.advance();
      const value = Number(tok.text);
      if (!Number.isFinite(value)) {
        throw new SyntaxError(`Invalid numeric literal "${tok.text}" at line ${tok.line}, col ${tok.col}.`);
      }
      return lit(value);
    }

    if (tok.kind === "lparen") {
      this.advance();
      const inner = this.parseLetChain();
      this.expect("rparen", "')'");
      return inner;
    }

    if (tok.kind === "bars") {
      this.advance();
      const inner = this.parseAddSub();
      this.expect("bars", "closing '||'");
      return norm(inner);
    }

    if (tok.kind === "lbrack") {
      this.advance();
      const inner = this.parseAddSub();
      this.expect("rbrack_plus", "']_+'");
      return posPart(inner);
    }

    if (tok.kind === "ident") {
      this.advance();
      if (
        (tok.text === "sum" || tok.text === "mean" || tok.text === "logSumExp") &&
        this.peek().kind === "lparen"
      ) {
        this.advance();
        const indexTok = this.expect("ident", `index variable inside ${tok.text}(...)`);
        const inTok = this.expect("ident", `'in' keyword after "${indexTok.text}"`);
        if (inTok.text !== "in") {
          throw new SyntaxError(
            `Expected 'in' inside ${tok.text}(${indexTok.text} in <domain>, ...), found "${inTok.text}" at line ${inTok.line}, col ${inTok.col}.`,
          );
        }
        const domainTok = this.expect("ident", `domain name after 'in'`);
        this.expect("comma", "',' before aggregation body");
        const body = this.parseLetChain();
        this.expect("rparen", `closing ')' for ${tok.text}(...)`);
        return agg(tok.text, indexTok.text, domainTok.text, body);
      }

      if (this.peek().kind === "lparen") {
        this.advance();
        const args: Expr[] = [];
        if (this.peek().kind !== "rparen") {
          args.push(this.parseAddSub());
          while (this.peek().kind === "comma") {
            this.advance();
            args.push(this.parseAddSub());
          }
        }
        this.expect("rparen", `')' after arguments to "${tok.text}"`);

        const fnName = tok.text as BuiltinFn;
        const expectedArity = BUILTIN_ARITIES[fnName];
        if (expectedArity === undefined) {
          throw new SyntaxError(
            `Unknown function "${tok.text}" at line ${tok.line}, col ${tok.col}.`,
          );
        }
        if (args.length !== expectedArity) {
          throw new SyntaxError(
            `Function "${tok.text}" expects ${expectedArity} argument(s), got ${args.length} at line ${tok.line}, col ${tok.col}.`,
          );
        }
        return call(fnName, args);
      }

      return sym(tok.text);
    }

    throw new SyntaxError(
      `Unexpected token "${tok.text || "<eof>"}" at line ${tok.line}, col ${tok.col}.`,
    );
  }
}

/**
 * Parse a pure mathematical VFE formula string into a structured {@link Expr} AST.
 */
export function parseExpr(source: string): Expr {
  const tokens = tokenize(source);
  return new ExprParser(tokens).parseRoot();
}
