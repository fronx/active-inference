import { describe, expect, it } from "vitest";
import { Tape } from "./diff.js";
import {
  compileClosedFormJS,
  compileDomainTermJS,
  decomposeDomainTerm,
  emitClosedFormBlock,
  emitDomainLoopBlock,
  extractAggSummand,
  extractLetBinding,
  extractLetBody,
  extractNonAggResidual,
  findAggBody,
  unwrapLet,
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

  it("extracts and compiles the 5 pairwise & field Level 1c kernels matching Tape AD < 1e-12", () => {
    // 1. social_belief_bms pairwise summand
    const bmsAst = simplifyExpr(
      parseExpr(`
        (1 / Z_0) * sum(j in peers,
          let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
          let E_v = 0.5 * vel_align * ||v_i - v_j||^2;
          kl(W_ij, ell_ij) + K_ij * (W_ij * (E_b + E_v - c_0) + (1 - W_ij) * E_out * welsch(E_b))
        )
      `),
    );
    const bmsSummand = extractAggSummand(bmsAst, "peers");
    interface PairBmsAcc {
      totalF: number;
      dFdbx: number;
      dFdby: number;
      dFdvx: number;
      dFdvy: number;
      dFdK: number;
      dFdW: number;
    }
    const bmsP = {
      bx: 0.41,
      by: -0.29,
      sjx: -0.52,
      sjy: 0.64,
      vx: 0.19,
      vy: -0.11,
      vjx: -0.07,
      vjy: 0.14,
      K: 0.72,
      W: 0.63,
      ell: 0.35,
      piBms: 3.4,
      velAlign: 1.1,
      c0: 0.95,
      eOut: 0.32,
    };
    const bmsFn = compileClosedFormJS<(p: typeof bmsP, acc: PairBmsAcc) => void>({
      argNames: ["p", "acc"],
      expr: bmsSummand,
      constants: { Z_0: 6 },
      vectors: {
        b_i: { x: "bx", y: "by" },
        s_j: { x: "sjx", y: "sjy" },
        v_i: { x: "vx", y: "vy" },
        v_j: { x: "vjx", y: "vjy" },
      },
      wrt: ["bx", "by", "vx", "vy", "K_ij", "W_ij"],
      symbolMap: {
        bx: "p.bx",
        by: "p.by",
        sjx: "p.sjx",
        sjy: "p.sjy",
        vx: "p.vx",
        vy: "p.vy",
        vjx: "p.vjx",
        vjy: "p.vjy",
        K_ij: "p.K",
        W_ij: "p.W",
        ell_ij: "p.ell",
        pi_bms: "p.piBms",
        vel_align: "p.velAlign",
        c_0: "p.c0",
        E_out: "p.eOut",
      },
      energyTarget: "acc.totalF",
      gradTargets: {
        bx: "acc.dFdbx",
        by: "acc.dFdby",
        vx: "acc.dFdvx",
        vy: "acc.dFdvy",
        K_ij: "acc.dFdK",
        W_ij: "acc.dFdW",
      },
    });
    const bmsOut: PairBmsAcc = { totalF: 0, dFdbx: 0, dFdby: 0, dFdvx: 0, dFdvy: 0, dFdK: 0, dFdW: 0 };
    bmsFn(bmsP, bmsOut);
    {
      const tape = new Tape();
      const b_i = VarVec2.variable(tape, { x: bmsP.bx, y: bmsP.by });
      const v_i = VarVec2.variable(tape, { x: bmsP.vx, y: bmsP.vy });
      const K_ij = tape.variable(bmsP.K);
      const W_ij = tape.variable(bmsP.W);
      const root = evalExprOnTape(bmsSummand, tape, {
        scalars: {
          Z_0: 6,
          K_ij,
          W_ij,
          ell_ij: bmsP.ell,
          pi_bms: bmsP.piBms,
          vel_align: bmsP.velAlign,
          c_0: bmsP.c0,
          E_out: bmsP.eOut,
        },
        vectors: {
          b_i,
          s_j: { x: bmsP.sjx, y: bmsP.sjy },
          v_i,
          v_j: { x: bmsP.vjx, y: bmsP.vjy },
        },
      });
      tape.backward(root);
      expect(bmsOut.totalF).toBeCloseTo(root.value, 12);
      expect(bmsOut.dFdbx).toBeCloseTo(tape.grad(b_i.x), 12);
      expect(bmsOut.dFdby).toBeCloseTo(tape.grad(b_i.y), 12);
      expect(bmsOut.dFdvx).toBeCloseTo(tape.grad(v_i.x), 12);
      expect(bmsOut.dFdvy).toBeCloseTo(tape.grad(v_i.y), 12);
      expect(bmsOut.dFdK).toBeCloseTo(tape.grad(K_ij), 12);
      expect(bmsOut.dFdW).toBeCloseTo(tape.grad(W_ij), 12);
    }

    // 2. social_conformity pairwise summand
    const confAst = simplifyExpr(
      parseExpr(`(pi_c / (2 * Z_0)) * sum(j in peers, K_ij * W_ij * ||s_i - s_j||^2)`),
    );
    const confSummand = extractAggSummand(confAst, "peers");
    interface PairConfAcc {
      totalF: number;
      dFdsx: number;
      dFdsy: number;
      dFdK: number;
      dFdW: number;
    }
    const confP = { sx: 0.45, sy: -0.22, sjx: -0.3, sjy: 0.51, K: 0.81, W: 0.54, piC: 2.2 };
    const confFn = compileClosedFormJS<(p: typeof confP, acc: PairConfAcc) => void>({
      argNames: ["p", "acc"],
      expr: confSummand,
      constants: { Z_0: 6 },
      vectors: { s_i: { x: "sx", y: "sy" }, s_j: { x: "sjx", y: "sjy" } },
      wrt: ["sx", "sy", "K_ij", "W_ij"],
      symbolMap: {
        sx: "p.sx",
        sy: "p.sy",
        sjx: "p.sjx",
        sjy: "p.sjy",
        K_ij: "p.K",
        W_ij: "p.W",
        pi_c: "p.piC",
      },
      energyTarget: "acc.totalF",
      gradTargets: { sx: "acc.dFdsx", sy: "acc.dFdsy", K_ij: "acc.dFdK", W_ij: "acc.dFdW" },
    });
    const confOut: PairConfAcc = { totalF: 0, dFdsx: 0, dFdsy: 0, dFdK: 0, dFdW: 0 };
    confFn(confP, confOut);
    {
      const tape = new Tape();
      const s_i = VarVec2.variable(tape, { x: confP.sx, y: confP.sy });
      const K_ij = tape.variable(confP.K);
      const W_ij = tape.variable(confP.W);
      const root = evalExprOnTape(confSummand, tape, {
        scalars: { Z_0: 6, K_ij, W_ij, pi_c: confP.piC },
        vectors: { s_i, s_j: { x: confP.sjx, y: confP.sjy } },
      });
      tape.backward(root);
      expect(confOut.totalF).toBeCloseTo(root.value, 12);
      expect(confOut.dFdsx).toBeCloseTo(tape.grad(s_i.x), 12);
      expect(confOut.dFdsy).toBeCloseTo(tape.grad(s_i.y), 12);
      expect(confOut.dFdK).toBeCloseTo(tape.grad(K_ij), 12);
      expect(confOut.dFdW).toBeCloseTo(tape.grad(W_ij), 12);
    }

    // 3. body_space_arena pairwise & local residual
    const boundsAst = simplifyExpr(
      parseExpr(`
        sum(j in nearbyBodies,
          0.5 * k_space * [r_space - ||x_i - x_j||]_+^2
          + 0.5 * k_body * [r_body - ||x_i - x_j||]_+^2
        )
        + 0.5 * k_arena * [||x_i|| - R_arena]_+^2
        + 0.5 * k_belief * [||b_i|| - R_b]_+^2
      `),
    );
    const bodyPair = extractAggSummand(boundsAst, "nearbyBodies");
    const boundsLocal = extractNonAggResidual(boundsAst);
    const bodyFn = compileClosedFormJS<
      (
        dx: number,
        dy: number,
        rSpace: number,
        rBody: number,
        acc: { totalF: number; dFdx: number; dFdy: number },
      ) => void
    >({
      argNames: ["dx", "dy", "rSpace", "rBody", "acc"],
      expr: bodyPair,
      constants: { k_space: 16, k_body: 56, xj: 0, yj: 0 },
      vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" } },
      wrt: ["dx", "dy"],
      symbolMap: { dx: "dx", dy: "dy", r_space: "rSpace", r_body: "rBody" },
      energyTarget: "acc.totalF",
      gradTargets: { dx: "acc.dFdx", dy: "acc.dFdy" },
    });
    const bodyOut = { totalF: 0, dFdx: 0, dFdy: 0 };
    bodyFn(0.05, -0.04, 0.27, 0.11, bodyOut);
    {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: 0.05, y: -0.04 });
      const root = evalExprOnTape(bodyPair, tape, {
        scalars: { k_space: 16, k_body: 56, r_space: 0.27, r_body: 0.11 },
        vectors: { x_i, x_j: { x: 0, y: 0 } },
      });
      tape.backward(root);
      expect(bodyOut.totalF).toBeCloseTo(root.value, 12);
      expect(bodyOut.dFdx).toBeCloseTo(tape.grad(x_i.x), 12);
      expect(bodyOut.dFdy).toBeCloseTo(tape.grad(x_i.y), 12);
    }
    const zeroBodyOut = { totalF: 0, dFdx: 0, dFdy: 0 };
    bodyFn(0, 0, 0.27, 0.11, zeroBodyOut);
    expect(Number.isNaN(zeroBodyOut.dFdx)).toBe(false);
    expect(Number.isNaN(zeroBodyOut.dFdy)).toBe(false);
    expect(zeroBodyOut.dFdx).toBe(0);

    const localBoundsFn = compileClosedFormJS<
      (
        x: number,
        y: number,
        bx: number,
        by: number,
        rArena: number,
        acc: { totalF: number; dFdx: number; dFdy: number; dFdbx: number; dFdby: number },
      ) => void
    >({
      argNames: ["x", "y", "bx", "by", "rArena", "acc"],
      expr: boundsLocal,
      constants: { k_arena: 9, k_belief: 8, R_b: 1.15 },
      vectors: { x_i: { x: "x", y: "y" }, b_i: { x: "bx", y: "by" } },
      wrt: ["x", "y", "bx", "by"],
      symbolMap: { x: "x", y: "y", bx: "bx", by: "by", R_arena: "rArena" },
      energyTarget: "acc.totalF",
      gradTargets: { x: "acc.dFdx", y: "acc.dFdy", bx: "acc.dFdbx", by: "acc.dFdby" },
    });
    const lbOut = { totalF: 0, dFdx: 0, dFdy: 0, dFdbx: 0, dFdby: 0 };
    localBoundsFn(0.95, -0.6, -1.02, 0.78, 0.9, lbOut);
    {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: 0.95, y: -0.6 });
      const b_i = VarVec2.variable(tape, { x: -1.02, y: 0.78 });
      const root = evalExprOnTape(boundsLocal, tape, {
        scalars: { k_arena: 9, k_belief: 8, R_arena: 0.9, R_b: 1.15 },
        vectors: { x_i, b_i },
      });
      tape.backward(root);
      expect(lbOut.totalF).toBeCloseTo(root.value, 12);
      expect(lbOut.dFdx).toBeCloseTo(tape.grad(x_i.x), 12);
      expect(lbOut.dFdy).toBeCloseTo(tape.grad(x_i.y), 12);
      expect(lbOut.dFdbx).toBeCloseTo(tape.grad(b_i.x), 12);
      expect(lbOut.dFdby).toBeCloseTo(tape.grad(b_i.y), 12);
    }
    const zeroLbOut = { totalF: 0, dFdx: 0, dFdy: 0, dFdbx: 0, dFdby: 0 };
    localBoundsFn(0, 0, 0, 0, 0.9, zeroLbOut);
    expect(Number.isNaN(zeroLbOut.dFdx)).toBe(false);
    expect(Number.isNaN(zeroLbOut.dFdbx)).toBe(false);

    // 4. world_likelihood decomposition (E_patch, outer coupling, occPeers inner summand)
    const worldAst = simplifyExpr(
      parseExpr(`
        let g_c = clamp(g_i, 1e-7, 1 - 1e-7);
        let e_geom = (1 / N_rays) * sum(m in rays,
          exp(-beta_occ * sum(j in occPeers,
            let d_ij = x_i - x_j;
            K_occ * [-(u_m.x * d_ij.x + u_m.y * d_ij.y) / sqrt(||d_ij||^2 + eps_occ)]_+^4
          ))
        );
        let E_w = w_A_field * sum(g in cells, exp(-||x_i - x_g||^2 / (2 * r_wf^2)) * ||b_i - z_g||^2);
        let E_patch = 0.5 * pi_patch * exp(-||x_i - x_p||^2 / (2 * r_p^2)) * ||b_i - b_p||^2;
        0.5 * pi_w * e_geom * g_c * E_w + E_patch
      `),
    );
    const ePatchExpr = extractLetBinding(worldAst, "E_patch");
    const occRayExpr = findAggBody(extractLetBinding(worldAst, "e_geom"), "occPeers");
    const worldOuterExpr = extractLetBody(worldAst);

    const patchOut = { e: 0, dFdx: 0, dFdy: 0, dFdbx: 0, dFdby: 0 };
    const patchFn = compileClosedFormJS<(acc: typeof patchOut) => void>({
      argNames: ["acc"],
      expr: ePatchExpr,
      vectors: {
        x_i: { x: "x", y: "y" },
        x_p: { x: "xp", y: "yp" },
        b_i: { x: "bx", y: "by" },
        b_p: { x: "bxp", y: "byp" },
      },
      wrt: ["x", "y", "bx", "by"],
      symbolMap: {
        x: "0.21",
        y: "-0.14",
        xp: "0.1",
        yp: "-0.05",
        bx: "0.4",
        by: "-0.3",
        bxp: "-0.2",
        byp: "0.5",
        pi_patch: "3.2",
        r_p: "0.35",
      },
      energyTarget: "acc.e",
      gradTargets: { x: "acc.dFdx", y: "acc.dFdy", bx: "acc.dFdbx", by: "acc.dFdby" },
    });
    patchFn(patchOut);
    {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: 0.21, y: -0.14 });
      const b_i = VarVec2.variable(tape, { x: 0.4, y: -0.3 });
      const root = evalExprOnTape(ePatchExpr, tape, {
        scalars: { pi_patch: 3.2, r_p: 0.35 },
        vectors: { x_i, x_p: { x: 0.1, y: -0.05 }, b_i, b_p: { x: -0.2, y: 0.5 } },
      });
      tape.backward(root);
      expect(patchOut.e).toBeCloseTo(root.value, 12);
      expect(patchOut.dFdx).toBeCloseTo(tape.grad(x_i.x), 12);
      expect(patchOut.dFdy).toBeCloseTo(tape.grad(x_i.y), 12);
      expect(patchOut.dFdbx).toBeCloseTo(tape.grad(b_i.x), 12);
      expect(patchOut.dFdby).toBeCloseTo(tape.grad(b_i.y), 12);
    }

    const occOut = { tau: 0, dTauDx: 0, dTauDy: 0, dTauDK: 0 };
    const occFn = compileClosedFormJS<
      (dx: number, dy: number, ux: number, uy: number, kOcc: number, acc: typeof occOut) => void
    >({
      argNames: ["dx", "dy", "ux", "uy", "kOcc", "acc"],
      expr: occRayExpr,
      constants: { eps_occ: 0.0004, xj: 0, yj: 0 },
      vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" }, u_m: { x: "ux", y: "uy" } },
      wrt: ["dx", "dy", "K_occ"],
      symbolMap: { dx: "dx", dy: "dy", ux: "ux", uy: "uy", K_occ: "kOcc" },
      energyTarget: "acc.tau",
      gradTargets: { dx: "acc.dTauDx", dy: "acc.dTauDy", K_occ: "acc.dTauDK" },
      guard: "-(dx * ux + dy * uy) > 0",
    });
    occFn(-0.18, -0.09, Math.SQRT1_2, Math.SQRT1_2, 0.74, occOut);
    {
      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: -0.18, y: -0.09 });
      const K_occ = tape.variable(0.74);
      const root = evalExprOnTape(occRayExpr, tape, {
        scalars: { eps_occ: 0.0004, K_occ },
        vectors: { x_i, x_j: { x: 0, y: 0 }, u_m: { x: Math.SQRT1_2, y: Math.SQRT1_2 } },
      });
      tape.backward(root);
      expect(occOut.tau).toBeCloseTo(root.value, 12);
      expect(occOut.dTauDx).toBeCloseTo(tape.grad(x_i.x), 12);
      expect(occOut.dTauDy).toBeCloseTo(tape.grad(x_i.y), 12);
      expect(occOut.dTauDK).toBeCloseTo(tape.grad(K_occ), 12);
    }
    const backOccOut = { tau: 0, dTauDx: 0, dTauDy: 0, dTauDK: 0 };
    occFn(0.18, 0.09, Math.SQRT1_2, Math.SQRT1_2, 0.74, backOccOut);
    expect(backOccOut.tau).toBe(0);
    expect(backOccOut.dTauDx).toBe(0);

    const woOut = { totalF: 0, dGeom: 0, dGc: 0, dEw: 0 };
    const woFn = compileClosedFormJS<(acc: typeof woOut) => void>({
      argNames: ["acc"],
      expr: worldOuterExpr,
      constants: { E_patch: 0 },
      wrt: ["e_geom", "g_c", "E_w"],
      symbolMap: { pi_w: "1.4", e_geom: "0.82", g_c: "0.67", E_w: "0.43" },
      energyTarget: "acc.totalF",
      gradTargets: { e_geom: "acc.dGeom", g_c: "acc.dGc", E_w: "acc.dEw" },
    });
    woFn(woOut);
    expect(woOut.totalF).toBeCloseTo(0.5 * 1.4 * 0.82 * 0.67 * 0.43, 12);
    expect(woOut.dGeom).toBeCloseTo(0.5 * 1.4 * 0.67 * 0.43, 12);
    expect(woOut.dGc).toBeCloseTo(0.5 * 1.4 * 0.82 * 0.43, 12);
    expect(woOut.dEw).toBeCloseTo(0.5 * 1.4 * 0.82 * 0.67, 12);

    // 5. agency_empowerment decomposition (workCells DeltaPhi + dfDc, R_soc, outer deficit)
    const agencyAst = simplifyExpr(
      parseExpr(`
        let g_c = clamp(g_i, 1e-7, 1 - 1e-7);
        let base_c = eta_w * e_geom * g_c * A_aim;
        let R_w = w_A * sum(g in workCells,
          let c_ig = base_c * exp(-||x_i - x_g||^2 / (2 * r_w^2));
          let c_g = c_other + c_ig;
          let den_all = lam_g + c_g;
          c_ig * (lam_g^2 / (den_other * den_all)) * (c_g / den_all + alpha_other)
        );
        let R_soc = sum(j in influencedPeers, K_ij * (pi_j / Z_0) * w_ji * gain_ji / P_bel_j);
        0.5 * kappa_E * [E_pref - A_aim * tanh(gamma_w * R_w + w_soc * R_soc)]_+^2
      `),
    );
    const workCellExpr = unwrapLet(extractAggSummand(extractLetBinding(agencyAst, "R_w"), "workCells"), "c_ig");
    const rSocExpr = extractAggSummand(extractLetBinding(agencyAst, "R_soc"), "influencedPeers");
    const agencyOuterExpr = extractLetBody(agencyAst);

    const workOut = { dPhi: 0, dfDc: 0 };
    const wA = 0.045;
    const cig = 0.28;
    const cOther = 0.41;
    const lam = 0.62;
    const denOther = lam + cOther;
    const cg = cOther + cig;
    const denAll = lam + cg;
    const workFn = compileClosedFormJS<(acc: typeof workOut) => void>({
      argNames: ["acc"],
      expr: workCellExpr,
      wrt: ["c_ig"],
      symbolMap: {
        w_A: String(wA),
        c_ig: String(cig),
        c_other: String(cOther),
        lam_g: String(lam),
        den_other: String(denOther),
        alpha_other: String(cOther / denOther),
      },
      energyTarget: "acc.dPhi",
      gradTargets: { c_ig: "acc.dfDc" },
    });
    workFn(workOut);
    const expectedDPhi = wA * ((lam * lam * cig) / (denAll * denOther)) * (cg / denAll + cOther / denOther);
    const expectedDfDc = wA * ((2 * lam * lam * cg) / (denAll * denAll * denAll));
    expect(workOut.dPhi).toBeCloseTo(expectedDPhi, 12);
    expect(workOut.dfDc).toBeCloseTo(expectedDfDc, 12);

    const rsocOut = { h: 0, dhDk: 0 };
    const rsocFn = compileClosedFormJS<(acc: typeof rsocOut) => void>({
      argNames: ["acc"],
      expr: rSocExpr,
      constants: { Z_0: 6 },
      wrt: ["K_ij"],
      symbolMap: { K_ij: "0.75", pi_j: "2.4", w_ji: "0.62", gain_ji: "0.48", P_bel_j: "3.1" },
      energyTarget: "acc.h",
      gradTargets: { K_ij: "acc.dhDk" },
    });
    rsocFn(rsocOut);
    expect(rsocOut.h).toBeCloseTo((0.75 * (2.4 / 6) * 0.62 * 0.48) / 3.1, 12);
    expect(rsocOut.dhDk).toBeCloseTo(((2.4 / 6) * 0.62 * 0.48) / 3.1, 12);

    const agOut = { totalF: 0, dRw: 0, dRsoc: 0 };
    const agFn = compileClosedFormJS<(rw: number, rsoc: number, acc: typeof agOut) => void>({
      argNames: ["rw", "rsoc", "acc"],
      expr: agencyOuterExpr,
      wrt: ["R_w", "R_soc"],
      symbolMap: {
        kappa_E: "2.5",
        E_pref: "0.68",
        A_aim: "0.85",
        gamma_w: "1.4",
        w_soc: "0.9",
        R_w: "rw",
        R_soc: "rsoc",
      },
      energyTarget: "acc.totalF",
      gradTargets: { R_w: "acc.dRw", R_soc: "acc.dRsoc" },
    });
    agFn(0.22, 0.18, agOut);
    {
      const tape = new Tape();
      const R_w = tape.variable(0.22);
      const R_soc = tape.variable(0.18);
      const root = evalExprOnTape(agencyOuterExpr, tape, {
        scalars: { kappa_E: 2.5, E_pref: 0.68, A_aim: 0.85, gamma_w: 1.4, w_soc: 0.9, R_w, R_soc },
      });
      tape.backward(root);
      expect(agOut.totalF).toBeCloseTo(root.value, 12);
      expect(agOut.dRw).toBeCloseTo(tape.grad(R_w), 12);
      expect(agOut.dRsoc).toBeCloseTo(tape.grad(R_soc), 12);
    }
    const zeroAgOut = { totalF: 0, dRw: 0, dRsoc: 0 };
    agFn(2.5, 1.5, zeroAgOut);
    expect(zeroAgOut.totalF).toBe(0);
    expect(zeroAgOut.dRw).toBe(0);
    expect(zeroAgOut.dRsoc).toBe(0);

    // 6. Zero pow() check across all 5 WGSL emitted blocks
    const wgslBlocks = [
      emitClosedFormBlock({
        expr: bmsSummand,
        constants: { Z_0: 6 },
        vectors: {
          b_i: { x: "bx", y: "by" },
          s_j: { x: "sjx", y: "sjy" },
          v_i: { x: "vx", y: "vy" },
          v_j: { x: "vjx", y: "vjy" },
        },
        wrt: ["bx", "by", "vx", "vy", "K_ij", "W_ij"],
        symbolMap: {
          bx: "bx",
          by: "by",
          sjx: "b.beliefSpeech.z",
          sjy: "b.beliefSpeech.w",
          vx: "vx",
          vy: "vy",
          vjx: "b.posVel.z",
          vjy: "b.posVel.w",
          K_ij: "K",
          W_ij: "w",
          ell_ij: "ellPrior",
          pi_bms: "ap.piBms",
          vel_align: "(velAlign / (velScale * velScale))",
          c_0: "ap.c0",
          E_out: "ap.eOut",
        },
        target: "wgsl",
        energyTarget: "(*acc).totalF",
        gradTargets: {
          bx: "(*acc).dFdbx",
          by: "(*acc).dFdby",
          vx: "(*acc).dFdvx",
          vy: "(*acc).dFdvy",
          K_ij: "dFdK",
          W_ij: "dW",
        },
        tempPrefix: "_bms",
      }),
      emitClosedFormBlock({
        expr: occRayExpr,
        constants: { eps_occ: 0.0004, xj: 0, yj: 0 },
        vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" }, u_m: { x: "ux", y: "uy" } },
        wrt: ["dx", "dy", "K_occ"],
        symbolMap: { dx: "dx", dy: "dy", ux: "ux", uy: "uy", K_occ: "kOcc" },
        target: "wgsl",
        energyTarget: "(*acc).tauRay[m]",
        gradTargets: { dx: "(*acc).dTauDx[m]", dy: "(*acc).dTauDy[m]", K_occ: "dTauDK" },
        guard: "-(dx * ux + dy * uy) > 0.0",
        tempPrefix: "_oc",
      }),
      emitClosedFormBlock({
        expr: bodyPair,
        constants: { k_space: 16, k_body: 56, xj: 0, yj: 0 },
        vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" } },
        wrt: ["dx", "dy"],
        symbolMap: { dx: "dx", dy: "dy", r_space: "spaceR", r_body: "bodyR" },
        target: "wgsl",
        energyTarget: "(*acc).totalF",
        gradTargets: { dx: "(*acc).dFdx", dy: "(*acc).dFdy" },
        guard: "d2 < spaceR * spaceR",
        tempPrefix: "_bp",
      }),
      emitClosedFormBlock({
        expr: workCellExpr,
        wrt: ["c_ig"],
        symbolMap: {
          w_A: "wA",
          c_ig: "cig",
          c_other: "cOther",
          lam_g: "lam",
          den_other: "denOther",
          alpha_other: "(cOther / denOther)",
        },
        target: "wgsl",
        energyTarget: "rWorldSum",
        gradTargets: { c_ig: "dfDcW" },
        tempPrefix: "_wk",
      }),
      emitClosedFormBlock({
        expr: agencyOuterExpr,
        wrt: ["R_w", "R_soc"],
        symbolMap: {
          kappa_E: "kappaE",
          E_pref: "ap.ePref",
          A_aim: "actionAim",
          gamma_w: "sim.f6.w",
          w_soc: "sim.f7.x",
          R_w: "rWorldSum",
          R_soc: "acc.rSocSum",
        },
        target: "wgsl",
        energyTarget: "acc.totalF",
        gradTargets: { R_w: "dFdRw", R_soc: "dFdRsoc" },
        guard: "kappaE > 0.0",
        tempPrefix: "_ag",
      }),
    ].join("\n");

    expect(wgslBlocks).not.toMatch(/\bpow\(/);
    console.log("\n=== Derived WGSL Pairwise/Field Preview ===\n" + wgslBlocks);
  });

  it("emits actionable symbolMap suggestions and guards against unintended WGSL pow() emission", () => {
    const ast = simplifyExpr(parseExpr(`R_s * ||x_i - x_s||^2`));
    expect(() =>
      emitClosedFormBlock({
        expr: ast,
        vectors: { x_i: { x: "x", y: "y" }, x_s: { x: "xs", y: "ys" } },
        wrt: ["x", "y"],
        symbolMap: { x: "x", y: "y", xs: "xs", ys: "ys", Rs: "Rs" },
        target: "js",
        energyTarget: "e",
        gradTargets: { x: "gx", y: "gy" },
        context: "integrators.ts :: needs_foraging",
      }),
    ).toThrow(/\[integrators\.ts :: needs_foraging\].*Missing symbolMap entry for "R_s".*did you mean "Rs"/);

    const nonIntAst = simplifyExpr(parseExpr(`x^1.5`));
    expect(() =>
      emitClosedFormBlock({
        expr: nonIntAst,
        wrt: ["x"],
        symbolMap: { x: "x" },
        target: "wgsl",
        energyTarget: "e",
        gradTargets: { x: "gx" },
        context: "testShaders.ts :: non_int",
      }),
    ).toThrow(/\[testShaders\.ts :: non_int\].*Unsupported non-integer WGSL exponentiation.*allowWgslPow/);

    const allowedWgsl = emitClosedFormBlock({
      expr: nonIntAst,
      wrt: ["x"],
      symbolMap: { x: "x" },
      target: "wgsl",
      energyTarget: "e",
      gradTargets: { x: "gx" },
      allowWgslPow: true,
    });
    expect(allowedWgsl).toContain("pow(");
  });

  it("decomposes and compiles single-domain sum & logSumExp terms (including g_i-coupled prefactors) matching Tape AD < 1e-12", () => {
    const bmsAst = simplifyExpr(
      parseExpr(`
        (1 / Z_0) * sum(j in peers,
          let E_b = 0.5 * pi_bms * ||b_i - s_j||^2;
          kl(W_ij, ell_ij) + K_ij * (W_ij * (E_b - c_0) + (1 - W_ij) * E_out * welsch(E_b))
        )
      `),
    );
    const bmsDecomp = decomposeDomainTerm(bmsAst, "peers", "test :: bms");
    expect(bmsDecomp.aggOp).toBe("sum");
    expect(bmsDecomp.domain).toBe("peers");
    expect(bmsDecomp.residual).toBeNull();

    const bodyAst = simplifyExpr(
      parseExpr(`
        sum(j in nearbyBodies, 0.5 * k_space * [r_space - ||x_i - x_j||]_+^2)
        + 0.5 * k_arena * [||x_i|| - R_arena]_+^2
      `),
    );
    const bodyDecomp = decomposeDomainTerm(bodyAst, "nearbyBodies", "test :: body");
    expect(bodyDecomp.aggOp).toBe("sum");
    expect(bodyDecomp.residual).not.toBeNull();

    // State-dependent outerFactor * logSumExp(...) + local residual
    const coupledLseAst = simplifyExpr(
      parseExpr(`
        -(kappa_need * g_i / beta_need) * logSumExp(s in sites,
          beta_need * (R_s - c_dist * sqrt(||x_i - x_s||^2 + eps_s))
        ) - kappa_g_need * g_i
      `),
    );
    const lseDecomp = decomposeDomainTerm(coupledLseAst, "sites", "test :: lse");
    expect(lseDecomp.aggOp).toBe("logSumExp");
    expect(lseDecomp.domain).toBe("sites");
    expect(lseDecomp.residual).not.toBeNull();

    interface SiteState {
      x: number;
      y: number;
      gVal: number;
      kappaNeed: number;
      kappaGNeed: number;
      cDist: number;
      siteX: Float64Array;
      siteY: Float64Array;
      siteR: Float64Array;
    }
    const gradTargets = { x: "acc.dFdx", y: "acc.dFdy", g_i: "acc.dFdg" };
    const siteFn = compileDomainTermJS<(p: SiteState, cnt: number, acc: { totalF: number; dFdx: number; dFdy: number; dFdg: number }) => void>({
      argNames: ["p", "cnt", "acc"],
      expr: coupledLseAst,
      domain: "sites",
      itemCountExpr: "cnt",
      indexVar: "sIdx",
      constants: { beta_need: 14, eps_s: 0.04 },
      vectors: { x_i: { x: "x", y: "y" }, x_s: { x: "xs", y: "ys" } },
      wrt: ["x", "y", "g_i"],
      symbolMap: {
        x: "p.x",
        y: "p.y",
        xs: "p.siteX[sIdx]",
        ys: "p.siteY[sIdx]",
        R_s: "p.siteR[sIdx]",
        c_dist: "p.cDist",
        g_i: "p.gVal",
        kappa_need: "p.kappaNeed",
        kappa_g_need: "p.kappaGNeed",
      },
      energyTarget: "acc.totalF",
      gradTargets,
      tempPrefix: "_lse",
      context: "test :: coupled_lse",
    });

    const st: SiteState = {
      x: 0.35,
      y: -0.22,
      gVal: 0.72,
      kappaNeed: 0.45,
      kappaGNeed: 0.11,
      cDist: 0.85,
      siteX: new Float64Array([0.6, -0.4, 0.1]),
      siteY: new Float64Array([0.2, 0.5, -0.7]),
      siteR: new Float64Array([1.1, 0.85, 0.5]),
    };

    for (const cnt of [3, 0]) {
      const jsAcc = { totalF: 0, dFdx: 0, dFdy: 0, dFdg: 0 };
      siteFn(st, cnt, jsAcc);

      const tape = new Tape();
      const x_i = VarVec2.variable(tape, { x: st.x, y: st.y });
      const g_i = tape.variable(st.gVal);
      const siteItems = Array.from({ length: cnt }, (_, k) => ({
        scalars: { R_s: st.siteR[k]! },
        vectors: { x_s: { x: st.siteX[k]!, y: st.siteY[k]! } },
      }));
      const root = evalExprOnTape(coupledLseAst, tape, {
        scalars: {
          beta_need: 14,
          eps_s: 0.04,
          c_dist: st.cDist,
          g_i,
          kappa_need: st.kappaNeed,
          kappa_g_need: st.kappaGNeed,
        },
        vectors: { x_i },
        domains: { sites: () => siteItems },
      });
      tape.backward(root);

      expect(jsAcc.totalF, `cnt=${cnt} energy`).toBeCloseTo(root.value, 12);
      expect(jsAcc.dFdx, `cnt=${cnt} dFdx`).toBeCloseTo(tape.grad(x_i.x), 12);
      expect(jsAcc.dFdy, `cnt=${cnt} dFdy`).toBeCloseTo(tape.grad(x_i.y), 12);
      expect(jsAcc.dFdg, `cnt=${cnt} dFdg`).toBeCloseTo(tape.grad(g_i), 12);
    }

    const wgslLse = emitDomainLoopBlock({
      expr: coupledLseAst,
      domain: "sites",
      target: "wgsl",
      itemCountExpr: "siteCount",
      indexVar: "sIdx",
      maxItems: 6,
      constants: { beta_need: 14, eps_s: 0.04 },
      vectors: { x_i: { x: "x", y: "y" }, x_s: { x: "xs", y: "ys" } },
      wrt: ["x", "y", "g_i"],
      symbolMap: {
        x: "x",
        y: "y",
        xs: "siteX[sIdx]",
        ys: "siteY[sIdx]",
        R_s: "siteReward[sIdx]",
        c_dist: "cDist",
        g_i: "gate",
        kappa_need: "kappaNeed",
        kappa_g_need: "kappaGNeed",
      },
      energyTarget: "acc.totalF",
      gradTargets: { x: "acc.dFdx", y: "acc.dFdy", g_i: "dFdg" },
      tempPrefix: "_site0_",
      indent: "    ",
      context: "testShaders :: coupled_lse",
    });
    expect(wgslLse).not.toMatch(/\bpow\(/);
    expect(wgslLse).toContain("array<f32, 6>");
    expect(wgslLse).toContain("dFdg = dFdg +");
  });
});
