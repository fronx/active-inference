import { describe, expect, it } from "vitest";
import { CompositeFreeEnergy, createAutodiffTermFactory } from "./energy.js";
import { Tape, VarVec2, Vec2 } from "../math/index.js";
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
});
