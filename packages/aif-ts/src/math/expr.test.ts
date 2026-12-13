import { describe, expect, it } from "vitest";
import { bernoulliKLProb, dBernoulliKLProbDw } from "../dsl/blanket.js";
import { Tape } from "./diff.js";
import {
  collectFreeSymbols,
  evalExprOnTape,
  extractUsedConstants,
  formatLatex,
  formatMathML,
  formatUnicode,
  simplifyExpr,
  toLatex,
  toUnicode,
  validateExprBindings,
  validateRuntimeEnvAgainstSchema,
  type ExprEnvSchema,
  type ExprEvalEnv,
} from "./expr.js";
import { logCosh, sigmoid, welschPotential, welschWeight } from "./kalman.js";
import { parseExpr } from "./parseExpr.js";
import { VarVec2, Vec2 } from "./vec2.js";

function centralFD(fn: (v: number) => number, x: number, eps = 1e-6): number {
  return (fn(x + eps) - fn(x - eps)) / (2 * eps);
}

describe("Symbolic Expr parser, simplifier, printers & AD evaluator", () => {
  it("parses operator precedence, right-assoc power, norms, positive parts, components, and let-chains", () => {
    // Unary minus binds looser than exponent: -x^2 === -(x^2)
    const eNegPow = parseExpr("-x^2");
    const t1 = new Tape();
    const x1 = t1.variable(3);
    const vNegPow = evalExprOnTape(eNegPow, t1, { scalars: { x: x1 } });
    expect(vNegPow.value).toBe(-9);

    // Right-associative power: 2^3^2 === 2^(3^2) = 512
    const ePow = parseExpr("2^3^2");
    const t2 = new Tape();
    expect(evalExprOnTape(ePow, t2, {}).value).toBe(512);

    // Left-associative sub: a - b - c === (a - b) - c
    const eSub = parseExpr("10 - 3 - 2");
    expect(evalExprOnTape(eSub, new Tape(), {}).value).toBe(5);

    // Both `let ...; ...` and `let ... in ...`
    const eLet1 = parseExpr("let u = a + 1; u * 2");
    const eLet2 = parseExpr("let u = a + 1 in u * 2");
    expect(evalExprOnTape(eLet1, new Tape(), { scalars: { a: 4 } }).value).toBe(10);
    expect(evalExprOnTape(eLet2, new Tape(), { scalars: { a: 4 } }).value).toBe(10);

    // Helpful syntax errors with line/col
    expect(() => parseExpr("unknownFn(x)")).toThrow(/Unknown function "unknownFn"/);
    expect(() => parseExpr("kl(w)")).toThrow(/expects 2 argument\(s\), got 1/);
    expect(() => parseExpr("let x = 1 + 2")).toThrow(/Expected ';' or 'in'/);
  });

  it("simplifies local algebraic identities, dead lets, and constant subexpressions cleanly", () => {
    const raw = parseExpr("let unused = 42; 0 + 1 * x - 0 + 0 * y - (-z) + (a^1) * (b^0) + (2 + 3)");
    const simp = simplifyExpr(raw);
    const uni = toUnicode(simp);
    expect(uni).not.toContain("unused");
    expect(uni).toBe("x + z + a + 5");
    expect(collectFreeSymbols(simp)).toEqual(new Set(["x", "z", "a"]));
  });

  it("evaluates binary_worldview cleanly with auto-counted constants (dof=2) and exact derivatives", () => {
    const expr = simplifyExpr(
      parseExpr("g_bin * (0.5 * b_i.x^2 - (m / k) * logCosh(k * b_i.x) + 0.75 * b_i.y^2)"),
    );

    const constAudit = extractUsedConstants(expr, { k: 3.0, m: 0.85, unusedConst: 99 });
    expect(constAudit.dof).toBe(2);
    expect(constAudit.used).toEqual({ k: 3.0, m: 0.85 });
    expect(constAudit.unused).toEqual(["unusedConst"]);

    const gBin = 1.5;
    const bxVal = 0.62;
    const byVal = -0.34;
    const evalScalar = (bx: number, by: number): { val: number; dbx: number; dby: number } => {
      const tape = new Tape();
      const b = VarVec2.variable(tape, { x: bx, y: by });
      const root = evalExprOnTape(expr, tape, {
        scalars: { g_bin: gBin, k: constAudit.used.k!, m: constAudit.used.m! },
        vectors: { b_i: b },
      });
      tape.backward(root);
      return { val: root.value, dbx: tape.grad(b.x), dby: tape.grad(b.y) };
    };

    const res = evalScalar(bxVal, byVal);
    const expVal =
      gBin * (0.5 * bxVal * bxVal - (0.85 / 3.0) * logCosh(3.0 * bxVal) + 0.75 * byVal * byVal);
    const expDbx = gBin * (bxVal - 0.85 * Math.tanh(3.0 * bxVal));
    const expDby = gBin * (1.5 * byVal);

    expect(res.val).toBeCloseTo(expVal, 12);
    expect(res.dbx).toBeCloseTo(expDbx, 12);
    expect(res.dby).toBeCloseTo(expDby, 12);
    expect(res.dbx).toBeCloseTo(centralFD((x) => evalScalar(x, byVal).val, bxVal), 8);
    expect(res.dby).toBeCloseTo(centralFD((y) => evalScalar(bxVal, y).val, byVal), 8);
  });

  it("evaluates social_belief_bms (with spatial Gaussian K_ij, W_ij, let E_b/E_v, kl & welsch) to < 1e-12 analytical & < 1e-8 FD", () => {
    const expr = simplifyExpr(
      parseExpr(`
        (1 / Z_0) * sum(j in peers,
          let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
          let E_v = 0.5 * vel_align * ||v_i - v_j||^2;
          let K_ij = exp(-||x_i - x_j||^2 / (2 * r_s^2));
          kl(W_ij, ell_ij) + K_ij * (W_ij * (E_b + E_v - c_0) + (1 - W_ij) * E_out * welsch(E_b))
        )
      `),
    );

    const constAudit = extractUsedConstants(expr, { Z_0: 8.0 });
    expect(constAudit.dof).toBe(1);

    const peersData = [
      { pos: new Vec2(0.25, -0.1), speech: new Vec2(0.7, 0.3), vel: new Vec2(-0.3, 0.4), w: 0.78, ellPrior: 0.4 },
      { pos: new Vec2(-0.2, 0.35), speech: new Vec2(-0.5, 0.6), vel: new Vec2(0.2, -0.5), w: 0.19, ellPrior: -1.1 },
    ];

    const params = {
      Z_0: 8.0,
      pi_bms: 6.5,
      vel_align: 4.5,
      r_s: 0.36,
      c_0: 0.9,
      E_out: 0.55,
    };

    const run = (
      bx: number,
      by: number,
      xi: number,
      yi: number,
      vix: number,
      viy: number,
      w0: number,
    ) => {
      const tape = new Tape();
      const b_i = VarVec2.variable(tape, { x: bx, y: by });
      const x_i = VarVec2.variable(tape, { x: xi, y: yi });
      const v_i = VarVec2.variable(tape, { x: vix, y: viy });
      const wVars = peersData.map((p, idx) => tape.variable(idx === 0 ? w0 : p.w));

      const env: ExprEvalEnv = {
        scalars: params,
        vectors: { b_i, x_i, v_i },
        domains: {
          peers: () =>
            peersData.map((p, idx) => ({
              scalars: { W_ij: wVars[idx]!, ell_ij: p.ellPrior },
              vectors: { x_j: p.pos, s_j: p.speech, v_j: p.vel },
            })),
        },
      };

      const root = evalExprOnTape(expr, tape, env);
      tape.backward(root);
      return {
        val: root.value,
        dbx: tape.grad(b_i.x),
        dby: tape.grad(b_i.y),
        dx: tape.grad(x_i.x),
        dy: tape.grad(x_i.y),
        dvx: tape.grad(v_i.x),
        dvy: tape.grad(v_i.y),
        dw0: tape.grad(wVars[0]!),
        dw1: tape.grad(wVars[1]!),
      };
    };

    const st = { bx: 0.15, by: -0.22, xi: 0.05, yi: 0.08, vix: 0.35, viy: -0.12, w0: 0.78 };
    const ad = run(st.bx, st.by, st.xi, st.yi, st.vix, st.viy, st.w0);

    // Independent analytical computation matching Level 1c equations
    const invZ0 = 1 / params.Z_0;
    const invRs2 = 1 / (params.r_s * params.r_s);
    let refE = 0;
    let refDbx = 0;
    let refDby = 0;
    let refDx = 0;
    let refDy = 0;
    let refDvx = 0;
    let refDvy = 0;
    const refDw = [0, 0];

    peersData.forEach((p, idx) => {
      const dx = st.xi - p.pos.x;
      const dy = st.yi - p.pos.y;
      const d2 = dx * dx + dy * dy;
      const k = Math.exp(-0.5 * d2 * invRs2);
      const gx = st.bx - p.speech.x;
      const gy = st.by - p.speech.y;
      const errB = 0.5 * params.pi_bms * (gx * gx + gy * gy);
      const vx = st.vix - p.vel.x;
      const vy = st.viy - p.vel.y;
      const errV = 0.5 * params.vel_align * (vx * vx + vy * vy);
      const eIn = errB + errV - params.c_0;
      const psi = welschPotential(errB);
      const expNeg = welschWeight(errB);
      const pairE = p.w * eIn + (1 - p.w) * params.E_out * psi;

      refE += invZ0 * (bernoulliKLProb(p.w, sigmoid(p.ellPrior)) + k * pairE);
      const bWeight = p.w + (1 - p.w) * params.E_out * expNeg;
      refDbx += invZ0 * k * bWeight * params.pi_bms * gx;
      refDby += invZ0 * k * bWeight * params.pi_bms * gy;
      refDvx += invZ0 * k * p.w * params.vel_align * vx;
      refDvy += invZ0 * k * p.w * params.vel_align * vy;
      refDx += invZ0 * (-k * invRs2 * dx) * pairE;
      refDy += invZ0 * (-k * invRs2 * dy) * pairE;
      refDw[idx] = invZ0 * (dBernoulliKLProbDw(p.w, sigmoid(p.ellPrior)) + k * (eIn - params.E_out * psi));
    });

    expect(ad.val).toBeCloseTo(refE, 12);
    expect(ad.dbx).toBeCloseTo(refDbx, 12);
    expect(ad.dby).toBeCloseTo(refDby, 12);
    expect(ad.dx).toBeCloseTo(refDx, 12);
    expect(ad.dy).toBeCloseTo(refDy, 12);
    expect(ad.dvx).toBeCloseTo(refDvx, 12);
    expect(ad.dvy).toBeCloseTo(refDvy, 12);
    expect(ad.dw0).toBeCloseTo(refDw[0]!, 12);
    expect(ad.dw1).toBeCloseTo(refDw[1]!, 12);

    expect(ad.dbx).toBeCloseTo(
      centralFD((v) => run(v, st.by, st.xi, st.yi, st.vix, st.viy, st.w0).val, st.bx),
      8,
    );
    expect(ad.dx).toBeCloseTo(
      centralFD((v) => run(st.bx, st.by, v, st.yi, st.vix, st.viy, st.w0).val, st.xi),
      8,
    );
    expect(ad.dw0).toBeCloseTo(
      centralFD((v) => run(st.bx, st.by, st.xi, st.yi, st.vix, st.viy, v).val, st.w0),
      8,
    );
  });

  it("evaluates body_space_arena with [r - ||x_i - x_j||]_+^2 walls, auto dof=5, and zero NaN at coincidence", () => {
    const expr = simplifyExpr(
      parseExpr(`
        sum(j in nearbyBodies,
          0.5 * k_space * [r_space - ||x_i - x_j||]_+^2
          + 0.5 * k_body * [r_body - ||x_i - x_j||]_+^2
        )
        + 0.5 * k_arena * [||x_i|| - R_arena]_+^2
        + 0.5 * k_belief * [||b_i|| - R_b]_+^2
      `),
    );

    const constAudit = extractUsedConstants(expr, {
      k_space: 1.8,
      k_body: 22.0,
      k_arena: 16.0,
      k_belief: 10.0,
      R_b: 1.15,
    });
    expect(constAudit.dof).toBe(5);

    const run = (xi: number, yi: number, bx: number, by: number, peers: Vec2[]) => {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: xi, y: yi });
      const b_i = VarVec2.variable(tape, { x: bx, y: by });
      const root = evalExprOnTape(expr, tape, {
        scalars: {
          ...constAudit.used,
          r_space: 0.27,
          r_body: 0.145,
          R_arena: 0.92,
        },
        vectors: { x_i, b_i },
        domains: {
          nearbyBodies: () => peers.map((x_j) => ({ vectors: { x_j } })),
        },
      });
      tape.backward(root);
      return { val: root.value, dx: tape.grad(x_i.x), dy: tape.grad(x_i.y), dbx: tape.grad(b_i.x), dby: tape.grad(b_i.y) };
    };

    // Active peer + active arena wall + active belief wall
    const active = run(0.85, 0.45, 1.0, 0.72, [new Vec2(0.79, 0.37), new Vec2(-0.5, -0.5)]);
    expect(active.val).toBeGreaterThan(0);
    expect(active.dx).toBeCloseTo(
      centralFD((v) => run(v, 0.45, 1.0, 0.72, [new Vec2(0.79, 0.37), new Vec2(-0.5, -0.5)]).val, 0.85),
      8,
    );
    expect(active.dy).toBeCloseTo(
      centralFD((v) => run(0.85, v, 1.0, 0.72, [new Vec2(0.79, 0.37), new Vec2(-0.5, -0.5)]).val, 0.45),
      8,
    );
    expect(active.dbx).toBeCloseTo(
      centralFD((v) => run(0.85, 0.45, v, 0.72, [new Vec2(0.79, 0.37), new Vec2(-0.5, -0.5)]).val, 1.0),
      8,
    );

    // All walls inactive -> zero energy & zero gradient
    const inactive = run(0.1, 0.2, 0.3, 0.4, [new Vec2(-0.4, -0.3)]);
    expect(inactive).toEqual({ val: 0, dx: 0, dy: 0, dbx: 0, dby: 0 });

    // Coincident peer at (0, 0) -> no NaN!
    const zero = run(0, 0, 0, 0, [new Vec2(0, 0)]);
    expect(Number.isFinite(zero.val)).toBe(true);
    expect(zero.dx).toBe(0);
    expect(zero.dy).toBe(0);
  });

  it("pretty-prints compressed LaTeX, expanded LaTeX, and Unicode math for all 3 sample terms", () => {
    const domains = { peers: "j \\neq i", nearbyBodies: "j \\in \\mathcal{N}(i)" };
    const domainsUni = { peers: "j ≠ i", nearbyBodies: "j ∈ N(i)" };

    const social = simplifyExpr(
      parseExpr(`
        (1 / Z_0) * sum(j in peers,
          let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
          let E_v = 0.5 * vel_align * ||v_i - v_j||^2;
          kl(W_ij, ell_ij) + K_ij * (W_ij * (E_b + E_v - c_0) + (1 - W_ij) * E_out * welsch(E_b))
        )
      `),
    );

    const binary = simplifyExpr(
      parseExpr("g_bin * (0.5 * b_i.x^2 - (m / k) * logCosh(k * b_i.x) + 0.75 * b_i.y^2)"),
    );

    const bodySpace = simplifyExpr(
      parseExpr(`
        sum(j in nearbyBodies,
          0.5 * k_space * [r_space - ||x_i - x_j||]_+^2
          + 0.5 * k_body * [r_body - ||x_i - x_j||]_+^2
        )
        + 0.5 * k_arena * [||x_i|| - R_arena]_+^2
        + 0.5 * k_belief * [||b_i|| - R_b]_+^2
      `),
    );

    const socialCompressed = formatLatex(social, { domains });
    const socialExpanded = formatLatex(social, { domains, expand: "all" });
    const socialUni = formatUnicode(social, { domains: domainsUni });

    expect(socialCompressed.where).toHaveLength(2);
    expect(socialExpanded.where).toHaveLength(0);
    expect(socialCompressed.main).toContain("\\sum_{j \\neq i}");
    expect(socialCompressed.main).toContain("D_{\\mathrm{KL}}");
    expect(socialExpanded.main).toContain("\\|b_i - s_j\\|^{2}");
    expect(socialUni.full).toContain("∑_{j ≠ i}");
    expect(socialUni.full).toContain("where E_b =");

    console.log("\n=== Expr Pretty-Printer Showcase ===");
    console.log("[social_belief_bms | LaTeX compressed]\n ", socialCompressed.full);
    console.log("[social_belief_bms | LaTeX expanded]\n ", socialExpanded.full);
    console.log("[social_belief_bms | Unicode]\n ", socialUni.full);
    console.log("[binary_worldview | LaTeX]\n ", toLatex(binary));
    console.log("[binary_worldview | Unicode]\n ", toUnicode(binary));
    console.log("[body_space_arena | LaTeX]\n ", toLatex(bodySpace, { domains }));
    console.log("[body_space_arena | Unicode]\n ", toUnicode(bodySpace, { domains: domainsUni }));

    expect(socialCompressed.full).toContain("\\mathrm{vel}_{\\mathrm{align}}");
    expect(socialCompressed.main).not.toContain("\\cdot");
    expect(toLatex(binary)).toContain("\\ln\\cosh");
    expect(toLatex(binary)).toContain("b_{i,x}^{2}");
    expect(toLatex(binary)).toContain("b_{i,y}^{2}");
    expect(toUnicode(binary)).toContain("b_{i,x}²");
    expect(toLatex(parseExpr("b.x"))).toBe("b_x");
    expect(toUnicode(parseExpr("b.x"))).toBe("b_x");
    expect(toLatex(bodySpace, { domains })).toContain("[r_{\\mathrm{space}} - \\|x_i - x_j\\|]_+^{2}");

    const mmlSocial = formatMathML(social, { domains: domainsUni });
    expect(mmlSocial.main).toContain('<math xmlns="http://www.w3.org/1998/Math/MathML"');
    expect(mmlSocial.main).toContain("<mfrac>");
    expect(mmlSocial.main).toContain("<mo>≠</mo>");
    expect(mmlSocial.where).toHaveLength(2);
    expect(mmlSocial.where[0]?.mathml).toContain("<mi>E</mi>");

    const mmlBody = formatMathML(bodySpace, { domains: domainsUni });
    expect(mmlBody.main).toContain("<msubsup>");
  });

  it("invokes lazy scalar resolvers only when referenced by the formula", () => {
    let called = 0;
    let skipped = 0;
    const e = parseExpr("a * 2");
    const tape = new Tape();
    const a = tape.variable(3);
    const val = evalExprOnTape(e, tape, {
      scalars: {
        a: () => {
          called += 1;
          return a;
        },
        unused_expensive: () => {
          skipped += 1;
          return tape.constant(999);
        },
      },
    });
    expect(val.value).toBe(6);
    expect(called).toBe(1);
    expect(skipped).toBe(0);
  });

  it("evaluates logSumExp safely for empty domains, extreme magnitudes, exact FD gradients, and printers", () => {
    const e = simplifyExpr(
      parseExpr(`-(kappa / beta) * logSumExp(s in sites, beta * (R_s - c_d * sqrt(||x_i - x_s||^2 + eps_s)))`),
    );

    const run = (xi: number, yi: number, sites: Array<{ x: number; y: number; R: number }>, scaleShift = 0) => {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: xi, y: yi });
      const root = evalExprOnTape(e, tape, {
        scalars: { kappa: 1.8, beta: 4.5, c_d: 0.9, eps_s: 0.0036 },
        vectors: { x_i },
        domains: {
          sites: () =>
            sites.map((s) => ({
              scalars: { R_s: s.R + scaleShift },
              vectors: { x_s: { x: s.x, y: s.y } },
            })),
        },
      });
      tape.backward(root);
      return { val: root.value, dx: tape.grad(x_i.x), dy: tape.grad(x_i.y) };
    };

    // Empty domain -> exact 0 energy and 0 grad (no -Infinity or NaN)
    const empty = run(0.2, -0.3, []);
    expect(empty.val + 0).toBe(0);
    expect(empty.dx).toBe(0);
    expect(empty.dy).toBe(0);

    const sites = [
      { x: 0.4, y: 0.25, R: 1.05 },
      { x: -0.5, y: 0.1, R: 1.35 },
      { x: 0.1, y: -0.6, R: 0.8 },
    ];
    const res = run(0.12, -0.08, sites);
    expect(Number.isFinite(res.val)).toBe(true);
    expect(res.dx).toBeCloseTo(centralFD((v) => run(v, -0.08, sites).val, 0.12), 9);
    expect(res.dy).toBeCloseTo(centralFD((v) => run(0.12, v, sites).val, -0.08), 9);

    // Extreme magnitudes (+500 / -500 shift) remain finite and preserve exact softmax gradient
    const hot = run(0.12, -0.08, sites, 500);
    const cold = run(0.12, -0.08, sites, -500);
    expect(Number.isFinite(hot.val)).toBe(true);
    expect(Number.isFinite(cold.val)).toBe(true);
    expect(hot.dx).toBeCloseTo(res.dx, 9);
    expect(cold.dx).toBeCloseTo(res.dx, 9);

    const domainOpts = { domains: { sites: "s ∈ sites" } };
    expect(toLatex(e, { domains: { sites: "s \\in \\mathrm{sites}" } })).toContain("\\ln\\left(\\sum_");
    expect(toUnicode(e, domainOpts)).toContain("ln(∑_{s ∈ sites} exp(");
    const mml = formatMathML(e, domainOpts);
    expect(mml.main).toContain('<mi mathvariant="normal">ln</mi>');
    expect(mml.main).toContain("<msup><mi>e</mi>");
  });

  it("validates Expr binding schemas at import time with suggestions, domain checks, type checks, and runtime checks", () => {
    const schema: ExprEnvSchema = {
      scalars: ["kappa_g", "kappa_E", "pi_w"],
      vectors: ["x_i", "b_i"],
      domains: {
        sites: { scalars: ["R_s"], vectors: ["x_s"] },
      },
    };

    // Unbound symbol inside an aggregation domain + "did you mean?" hint
    const astMissingSym = simplifyExpr(
      parseExpr(`-(kappa_need / beta_need) * logSumExp(s in sites, beta_need * (R_s - ||x_i - x_s||))`),
    );
    expect(() =>
      validateExprBindings(
        astMissingSym,
        schema,
        { beta_need: 4.5 },
        { termId: "needs_foraging", envLabel: "adEnv.ts (createEnv)" },
      ),
    ).toThrow(/\[needs_foraging\].*Unbound symbol "kappa_need".*did you mean.*"kappa_E".*"kappa_g".*adEnv\.ts/);

    // Unknown domain name + "did you mean?" hint
    const astBadDom = simplifyExpr(parseExpr(`sum(s in site, R_s)`));
    expect(() =>
      validateExprBindings(astBadDom, schema, {}, { termId: "bad_dom", envLabel: "adEnv.ts" }),
    ).toThrow(/\[bad_dom\].*Unknown domain "site".*did you mean "sites".*Available domains: \[sites\]/);

    // Scalar/vector misuse caught statically
    expect(() =>
      validateExprBindings(simplifyExpr(parseExpr(`||pi_w||`)), schema, {}, { termId: "bad_norm" }),
    ).toThrow(/\[bad_norm\].*2D vector argument/);
    expect(() =>
      validateExprBindings(simplifyExpr(parseExpr(`x_i + 1`)), schema, {}, { termId: "bad_add" }),
    ).toThrow(/\[bad_add\].*Cannot add scalar and vector/);

    // Runtime schema drift detection
    expect(() =>
      validateRuntimeEnvAgainstSchema(
        { scalars: { kappa_g: 1 }, vectors: { x_i: { x: 0, y: 0 } }, domains: {} },
        schema,
        "adEnv.ts",
      ),
    ).toThrow(/adEnv\.ts omitted key\(s\) declared in envSchema: \[.*scalars\.kappa_E.*vectors\.b_i.*domains\.sites.*\]/);
  });
});
