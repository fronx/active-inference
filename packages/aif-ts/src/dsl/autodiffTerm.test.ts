import { describe, expect, it } from "vitest";
import {
  CompositeFreeEnergy,
  assertAllTermsHandled,
  composeFreeEnergy,
  createAutodiffTermFactory,
  createExprTermFactory,
} from "./energy.js";
import { Tape, VarVec2, Vec2, type ExprEvalEnv } from "../math/index.js";
import { wendlandC2Kernel, wendlandC2Var } from "../spatial/kernels.js";

interface ParticleState {
  pos: Vec2;
  target: Vec2;
  precision: number;
}

interface ParticleGrad {
  pos: Vec2;
}

interface ParticleEnv {
  readonly tape: Tape;
  readonly pos: VarVec2;
  readonly target: { readonly x: number; readonly y: number };
  readonly precision: number;
}

describe("createAutodiffTermFactory & wendlandC2Var", () => {
  it("evaluates structured EnergyTerms and scatters exact central-FD-matched adjoints", () => {
    const particleTerm = createAutodiffTermFactory<
      ParticleState,
      undefined,
      ParticleGrad,
      ParticleEnv
    >({
      createEnv(tape, state) {
        return {
          tape,
          pos: VarVec2.variable(tape, state.pos),
          target: state.target,
          precision: state.precision,
        };
      },
      scatterGrad(tape, env, out) {
        out.pos.addPairScaled(tape.grad(env.pos.x), tape.grad(env.pos.y), 1);
      },
    });

    const term = particleTerm({
      id: "well_with_anchor",
      label: "Quadratic well + norm penalty",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.5 * pi * ||x - x_t||^2 + 0.25 * (||x||^2 - 1)^2",
      phenomena: ["test_phenomenon"],
      formula: ({ pos, target, precision }) =>
        pos.quadErrorTo(target, precision).add(pos.normSq().sub(1).sq().mul(0.25)),
    });

    const composite = new CompositeFreeEnergy([term], [], {
      id: "particle_test",
      label: "Particle Test VFE",
    });

    const state: ParticleState = {
      pos: new Vec2(0.85, -0.45),
      target: new Vec2(-0.2, 0.7),
      precision: 2.5,
    };
    const gradOut: ParticleGrad = { pos: new Vec2() };

    const e = composite.eval(state, undefined);
    composite.grad(state, undefined, gradOut);

    const eps = 1e-6;
    state.pos.x += eps;
    const epX = composite.eval(state, undefined);
    state.pos.x -= 2 * eps;
    const emX = composite.eval(state, undefined);
    state.pos.x += eps;

    state.pos.y += eps;
    const epY = composite.eval(state, undefined);
    state.pos.y -= 2 * eps;
    const emY = composite.eval(state, undefined);
    state.pos.y += eps;

    expect(e).toBeGreaterThan(0);
    expect(term.exactGrad).toBe(true);
    expect(gradOut.pos.x).toBeCloseTo((epX - emX) / (2 * eps), 8);
    expect(gradOut.pos.y).toBeCloseTo((epY - emY) / (2 * eps), 8);

    const prov = composite.describeProvenance();
    expect(prov).toHaveLength(1);
    expect(prov[0]?.exactGrad).toBe(true);
    expect(prov[0]?.id).toBe("well_with_anchor");
  });

  it("matches wendlandC2Kernel exactly in value and radial derivative across interior, zero, and cutoff", () => {
    const rCut = 0.8;
    const ref = wendlandC2Kernel(rCut);
    const kOut = { k: 0, dKFactor: 0 };

    const points: Array<[number, number]> = [
      [0, 0],
      [0.12, -0.18],
      [0.42, 0.31],
      [0.7, 0.5], // d > rCut
    ];

    for (const [dx, dy] of points) {
      const tape = new Tape();
      const vx = tape.variable(dx);
      const vy = tape.variable(dy);
      const d2 = vx.sq().add(vy.sq());
      const kVar = wendlandC2Var(tape, d2, rCut);
      tape.backward(kVar);

      ref.evalAndGradFactor(dx * dx + dy * dy, kOut);
      expect(kVar.value).toBeCloseTo(kOut.k, 12);
      expect(tape.grad(vx)).toBeCloseTo(kOut.dKFactor * dx, 12);
      expect(tape.grad(vy)).toBeCloseTo(kOut.dKFactor * dy, 12);
    }
  });

  it("composes structural provenance tiers via composeFreeEnergy and auto-counts declared constants into dof", () => {
    const term = createAutodiffTermFactory<ParticleState, undefined, ParticleGrad, ParticleEnv>({
      createEnv(tape, state) {
        return {
          tape,
          pos: VarVec2.variable(tape, state.pos),
          target: state.target,
          precision: state.precision,
        };
      },
      scatterGrad(tape, env, out) {
        out.pos.addPairScaled(tape.grad(env.pos.x), tape.grad(env.pos.y), 1);
      },
    });

    const composite = composeFreeEnergy({
      id: "structural_test",
      label: "Structural Test VFE",
      inference: [
        term({
          id: "quadratic_obs",
          label: "Quadratic observation error",
          equation: "0.5 * pi * ||x - target||^2",
          formula: ({ pos, target, precision }) => pos.quadErrorTo(target, precision),
        }),
      ],
      world: [
        term({
          id: "arena_wall",
          label: "Arena containment",
          equation: "0.5 * k_a * max(0, ||x|| - r_a)^2",
          constants: { k: 3.0, r: 0.85 },
          formula: ({ tape, pos }, c) => {
            const norm = pos.norm();
            return norm.value > c.r ? norm.sub(c.r).sq().mul(0.5 * c.k) : tape.constant(0);
          },
        }),
      ],
      priors: [
        term({
          id: "origin_prior",
          label: "Origin pull",
          equation: "0.5 * alpha * ||x||^2",
          constants: { alpha: 0.4 },
          formula: ({ pos }, c) => pos.normSq().mul(0.5 * c.alpha),
        }),
      ],
    });

    expect(composite.hasGraftDebt()).toBe(false);
    const prov = composite.describeProvenance();
    expect(prov.map((p) => [p.id, p.provenance, p.dof])).toEqual([
      ["quadratic_obs", "T0_PURE_AIF", 0],
      ["arena_wall", "T1_WORLD_PHYSICS", 2],
      ["origin_prior", "T2_REGIME_PRIOR", 1],
    ]);
    expect(prov[0]?.constants).toBeUndefined();
    expect(prov[1]?.constants).toEqual({ k: 3.0, r: 0.85 });

    const state: ParticleState = {
      pos: new Vec2(1.0, 0.2),
      target: new Vec2(0.1, -0.3),
      precision: 2.0,
    };
    const breakdown = composite.evalTermBreakdown(state, undefined, {
      createGrad: () => ({ pos: new Vec2() }),
    });
    expect(breakdown.terms.map((t) => [t.id, t.dof, t.constants])).toEqual([
      ["quadratic_obs", 0, undefined],
      ["arena_wall", 2, { k: 3.0, r: 0.85 }],
      ["origin_prior", 1, { alpha: 0.4 }],
    ]);
    expect(breakdown.totalEnergy).toBeGreaterThan(0);
  });

  it("creates single-source-of-truth EnergyTerms via createExprTermFactory with auto-derived MathML/LaTeX/dof & unused-constant checks", () => {
    interface ExprTestEnv extends ExprEvalEnv {
      readonly pos: VarVec2;
    }

    const exprTerm = createExprTermFactory<ParticleState, undefined, ParticleGrad, ExprTestEnv>({
      defaultFormat: { symbols: { target: "x_{\\mathrm{tar}}" } },
      createEnv(tape, state, _ctx, constants) {
        const pos = VarVec2.variable(tape, state.pos);
        return {
          pos,
          scalars: { ...constants, pi: state.precision },
          vectors: { x: pos, target: state.target },
        };
      },
      scatterGrad(tape, env, out) {
        out.pos.addPairScaled(tape.grad(env.pos.x), tape.grad(env.pos.y), 1);
      },
    });

    expect(() =>
      exprTerm({
        id: "bad_const",
        label: "Unused constant test",
        formula: "0.5 * ||x - target||^2",
        constants: { stray: 1.23 },
      }),
    ).toThrow(/unused constant.*stray/i);

    const composite = composeFreeEnergy({
      id: "expr_factory_test",
      label: "Expr Factory Test",
      inference: [
        exprTerm({
          id: "obs_fit",
          label: "Observation fit",
          formula: "let err = 0.5 * pi * ||x - target||^2; err + 0.5 * alpha * ||x||^2",
          constants: { alpha: 0.4 },
        }),
      ],
    });

    const prov = composite.describeProvenance();
    expect(prov).toHaveLength(1);
    expect(prov[0]?.dof).toBe(1);
    expect(prov[0]?.constants).toEqual({ alpha: 0.4 });
    expect(prov[0]?.equation).toContain("where err =");
    expect(prov[0]?.equationLatex).toContain("\\pi");
    expect(prov[0]?.equationLatex).toContain("x_{\\mathrm{tar}}");
    expect(prov[0]?.equationMathML).toContain("<math");
    expect(prov[0]?.equationWhereMathML).toHaveLength(1);

    const state: ParticleState = {
      pos: new Vec2(0.7, -0.5),
      target: new Vec2(-0.2, 0.3),
      precision: 3.0,
    };
    const gradOut: ParticleGrad = { pos: new Vec2() };
    composite.grad(state, undefined, gradOut);

    const eps = 1e-6;
    state.pos.x += eps;
    const epx = composite.eval(state, undefined);
    state.pos.x -= 2 * eps;
    const emx = composite.eval(state, undefined);
    state.pos.x += eps;

    expect(gradOut.pos.x).toBeCloseTo((epx - emx) / (2 * eps), 8);
  });

  it("enforces envSchema validation at term definition and assertAllTermsHandled across backends", () => {
    interface SchemaEnv extends ExprEvalEnv {
      readonly pos: VarVec2;
    }
    const termWithSchema = createExprTermFactory<ParticleState, undefined, ParticleGrad, SchemaEnv>({
      envLabel: "ParticleEnv (createEnv)",
      envSchema: { scalars: ["pi", "pi_self"], vectors: ["x", "target"] },
      createEnv(tape, state, _ctx, constants) {
        const pos = VarVec2.variable(tape, state.pos);
        return {
          pos,
          scalars: { ...constants, pi: state.precision, pi_self: 0.5 },
          vectors: { x: pos, target: state.target },
        };
      },
      scatterGrad(tape, env, out) {
        out.pos.addPairScaled(tape.grad(env.pos.x), tape.grad(env.pos.y), 1);
      },
    });

    expect(() =>
      termWithSchema({
        id: "typo_term",
        label: "Typo term",
        formula: "0.5 * pi_need * ||x - target||^2",
      }),
    ).toThrow(/\[typo_term\].*Unbound symbol "pi_need".*did you mean.*"pi_self".*ParticleEnv/);

    expect(() =>
      assertAllTermsHandled(["a", "b", "c"], ["a", "b"], "mockBackend.ts"),
    ).toThrow(/\[mockBackend\.ts\].*unhandled term\(s\): \[c\]/);

    expect(() =>
      assertAllTermsHandled(["a", "b"], ["a", "b", "stale_d"], "mockBackend.ts"),
    ).toThrow(/\[mockBackend\.ts\].*unknown\/stale term\(s\): \[stale_d\]/);
  });
});
