import { describe, expect, it } from "vitest";
import { Tape } from "./diff.js";
import {
  compileClosedFormJS,
  emitClosedFormBlock,
} from "./compileExpr.js";
import { evalExprOnTape, simplifyExpr } from "./expr.js";
import { parseExpr } from "./parseExpr.js";
import { VarVec2 } from "./vec2.js";

interface Acc {
  totalF: number;
  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdvx: number;
  dFdvy: number;
  dFdg: number;
}

function emptyAcc(): Acc {
  return {
    totalF: 0,
    dFdbx: 0,
    dFdby: 0,
    dFdsx: 0,
    dFdsy: 0,
    dFdvx: 0,
    dFdvy: 0,
    dFdg: 0,
  };
}

describe("compileExpr symbolic differentiation & JS / WGSL codegen", () => {
  const localTerms = [
    {
      id: "identity_anchor",
      formula: "0.5 * pi_self * ||b_i - b0_i||^2",
      constants: {},
      vectors: { b_i: { x: "bx", y: "by" }, b0_i: { x: "b0x", y: "b0y" } },
      wrt: ["bx", "by"],
      symbolMap: { pi_self: "p.piSelf", bx: "p.bx", by: "p.by", b0x: "p.b0x", b0y: "p.b0y" },
      wgslSymbolMap: { pi_self: "ap.piSelf", bx: "bx", by: "by", b0x: "b0x", b0y: "b0y" },
    },
    {
      id: "authenticity_cost",
      formula: "0.5 * pi_auth * ||s_i - b_i||^2",
      constants: {},
      vectors: { s_i: { x: "sx", y: "sy" }, b_i: { x: "bx", y: "by" } },
      wrt: ["sx", "sy", "bx", "by"],
      symbolMap: { pi_auth: "p.piAuth", sx: "p.sx", sy: "p.sy", bx: "p.bx", by: "p.by" },
      wgslSymbolMap: { pi_auth: "ap.piAuth", sx: "sx", sy: "sy", bx: "bx", by: "by" },
    },
    {
      id: "conviction_ring",
      formula: "0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
      constants: { r_0: 0.78 },
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { k_ring: "p.kRing", bx: "p.bx", by: "p.by" },
      wgslSymbolMap: { k_ring: "kRing", bx: "bx", by: "by" },
    },
    {
      id: "binary_worldview",
      formula: "g_bin * (0.5 * b_i.x^2 - (m / k) * logCosh(k * b_i.x) + 0.75 * b_i.y^2)",
      constants: { k: 4.0, m: 0.85 },
      vectors: { b_i: { x: "bx", y: "by" } },
      wrt: ["bx", "by"],
      symbolMap: { g_bin: "p.gBinary", bx: "p.bx", by: "p.by" },
      wgslSymbolMap: { g_bin: "gBinary", bx: "bx", by: "by" },
    },
    {
      id: "kinetic_self_propulsion",
      formula: "0.25 * k_v * (||v_i||^2 - v_pref^2)^2",
      constants: { k_v: 28.0 },
      vectors: { v_i: { x: "vx", y: "vy" } },
      wrt: ["vx", "vy"],
      symbolMap: { v_pref: "p.vPref", vx: "p.vx", vy: "p.vy" },
      wgslSymbolMap: { v_pref: "vPrefN", vx: "vxN", vy: "vyN" },
    },
    {
      id: "sensory_gate_kl",
      formula: "kappa_g * kl(g_i, ell_g0)",
      constants: {},
      vectors: {},
      wrt: ["g_i"],
      symbolMap: { kappa_g: "p.kappaG", g_i: "p.gVal", ell_g0: "p.ellG0" },
      wgslSymbolMap: { kappa_g: "sim.f7.w", g_i: "gate", ell_g0: "ellG0" },
    },
  ] as const;

  it("compiles all 6 closed-form Level 1c terms into JS matching Tape AD to < 1e-12", () => {
    const p = {
      bx: 0.42,
      by: -0.63,
      b0x: -0.15,
      b0y: 0.25,
      sx: 0.55,
      sy: -0.31,
      vx: 0.38,
      vy: -0.21,
      vPref: 0.48,
      gVal: 0.67,
      g0: 0.55,
      ellG0: Math.log(0.55 / 0.45),
      piSelf: 0.42,
      piAuth: 1.2,
      kRing: 1.6,
      gBinary: 1.35,
      kappaG: 0.07,
    };

    const gradTargets: Record<string, string> = {
      bx: "acc.dFdbx",
      by: "acc.dFdby",
      sx: "acc.dFdsx",
      sy: "acc.dFdsy",
      vx: "acc.dFdvx",
      vy: "acc.dFdvy",
      g_i: "acc.dFdg",
    };

    const totalJS = emptyAcc();
    const totalAD = emptyAcc();
    type ParamsRec = typeof p;

    for (const term of localTerms) {
      const ast = simplifyExpr(parseExpr(term.formula));
      const fn = compileClosedFormJS<(p: ParamsRec, acc: Acc) => void>({
        argNames: ["p", "acc"],
        expr: ast,
        constants: term.constants,
        vectors: term.vectors,
        wrt: term.wrt,
        symbolMap: term.symbolMap,
        energyTarget: "acc.totalF",
        gradTargets,
        tempPrefix: `_t`,
      });

      const oneJS = emptyAcc();
      fn(p, oneJS);
      totalJS.totalF += oneJS.totalF;
      totalJS.dFdbx += oneJS.dFdbx;
      totalJS.dFdby += oneJS.dFdby;
      totalJS.dFdsx += oneJS.dFdsx;
      totalJS.dFdsy += oneJS.dFdsy;
      totalJS.dFdvx += oneJS.dFdvx;
      totalJS.dFdvy += oneJS.dFdvy;
      totalJS.dFdg += oneJS.dFdg;

      // Reference Tape AD
      const tape = new Tape();
      const b_i = VarVec2.variable(tape, { x: p.bx, y: p.by });
      const s_i = VarVec2.variable(tape, { x: p.sx, y: p.sy });
      const v_i = VarVec2.variable(tape, { x: p.vx, y: p.vy });
      const g_i = tape.variable(p.gVal);
      const root = evalExprOnTape(ast, tape, {
        scalars: {
          ...term.constants,
          pi_self: p.piSelf,
          pi_auth: p.piAuth,
          k_ring: p.kRing,
          g_bin: p.gBinary,
          v_pref: p.vPref,
          kappa_g: p.kappaG,
          g_i,
          ell_g0: p.ellG0,
        },
        vectors: {
          b_i,
          b0_i: { x: p.b0x, y: p.b0y },
          s_i,
          v_i,
        },
      });
      tape.backward(root);

      expect(oneJS.totalF, `${term.id} energy`).toBeCloseTo(root.value, 12);
      expect(oneJS.dFdbx, `${term.id} dFdbx`).toBeCloseTo(tape.grad(b_i.x), 12);
      expect(oneJS.dFdby, `${term.id} dFdby`).toBeCloseTo(tape.grad(b_i.y), 12);
      expect(oneJS.dFdsx, `${term.id} dFdsx`).toBeCloseTo(tape.grad(s_i.x), 12);
      expect(oneJS.dFdsy, `${term.id} dFdsy`).toBeCloseTo(tape.grad(s_i.y), 12);
      expect(oneJS.dFdvx, `${term.id} dFdvx`).toBeCloseTo(tape.grad(v_i.x), 12);
      expect(oneJS.dFdvy, `${term.id} dFdvy`).toBeCloseTo(tape.grad(v_i.y), 12);
      expect(oneJS.dFdg, `${term.id} dFdg`).toBeCloseTo(tape.grad(g_i), 12);

      totalAD.totalF += root.value;
      totalAD.dFdbx += tape.grad(b_i.x);
      totalAD.dFdby += tape.grad(b_i.y);
      totalAD.dFdsx += tape.grad(s_i.x);
      totalAD.dFdsy += tape.grad(s_i.y);
      totalAD.dFdvx += tape.grad(v_i.x);
      totalAD.dFdvy += tape.grad(v_i.y);
      totalAD.dFdg += tape.grad(g_i);
    }

    expect(totalJS.totalF).toBeCloseTo(totalAD.totalF, 12);
    expect(totalJS.dFdbx).toBeCloseTo(totalAD.dFdbx, 12);
  });

  it("emits zero-pow f32 WGSL blocks with clean CSE temporaries", () => {
    const gradTargets: Record<string, string> = {
      bx: "acc.dFdbx",
      by: "acc.dFdby",
      sx: "acc.dFdsx",
      sy: "acc.dFdsy",
      vx: "acc.dFdvx",
      vy: "acc.dFdvy",
      g_i: "dFdg",
    };

    const blocks = localTerms.map((term, idx) =>
      emitClosedFormBlock({
        expr: simplifyExpr(parseExpr(term.formula)),
        constants: term.constants,
        vectors: term.vectors,
        wrt: term.wrt,
        symbolMap: term.wgslSymbolMap,
        target: "wgsl",
        energyTarget: "acc.totalF",
        gradTargets,
        tempPrefix: `_c${idx}_`,
        guard:
          term.id === "conviction_ring"
            ? "kRing > 0.0"
            : term.id === "binary_worldview"
              ? "gBinary > 0.0"
              : undefined,
        indent: "  ",
      }),
    );

    const joined = blocks.join("\n");
    expect(joined).not.toContain("pow(");
    expect(joined).toContain("safeTanh(");
    expect(joined).toContain("logCosh(");
    expect(joined).toContain("bernoulliKL(");
    expect(joined).toContain("bernoulliKLGrad(");
    expect(joined).toContain("if (kRing > 0.0) {");
    expect(joined).toContain("if (gBinary > 0.0) {");
    // Exact cancellation check: binary_worldview simplified (m / k) * k -> 0.85 without division!
    expect(joined).toContain("(0.85 * safeTanh(_c3_0))");

    console.log("\n=== Derived WGSL Local Terms Preview ===\n" + joined);
  });
});
