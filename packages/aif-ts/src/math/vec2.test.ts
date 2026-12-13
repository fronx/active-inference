import { describe, expect, it } from "vitest";
import { Tape } from "./diff.js";
import { VarVec2, Vec2, quadraticForm, vec2 } from "./vec2.js";

describe("Vec2 (Float64 2D Vector algebra)", () => {
  it("supports non-mutating arithmetic, norms, distances, and quadraticForm", () => {
    const a = vec2(3, 4);
    const b = new Vec2(0, 0);
    expect(a.norm()).toBe(5);
    expect(a.normSq()).toBe(25);
    expect(a.distTo(b)).toBe(5);
    expect(a.distSqTo(b)).toBe(25);
    expect(a.dot(vec2(2, -1))).toBe(2);
    expect(a.add(vec2(1, -2))).toMatchObject({ x: 4, y: 2 });
    expect(a.sub(vec2(1, 1))).toMatchObject({ x: 2, y: 3 });
    expect(a.scale(0.5)).toMatchObject({ x: 1.5, y: 2 });
    expect(quadraticForm(a, vec2(1, 2), 4)).toBeCloseTo(0.5 * 4 * (4 + 4), 12);
  });

  it("supports allocation-free in-place mutation, subInto, clampNorm, and clampBox", () => {
    const out = vec2(1, 2);
    const d = vec2();
    d.subInto(vec2(4, -2), out);
    expect(d.x).toBe(3);
    expect(d.y).toBe(-4);

    out.addScaled(d, 2);
    expect(out.x).toBe(7);
    expect(out.y).toBe(-6);

    out.set(30, 40).clampNorm(5);
    expect(out.x).toBeCloseTo(3, 12);
    expect(out.y).toBeCloseTo(4, 12);

    out.set(-2.5, 3.5).clampBox(-1.2, 1.2);
    expect(out.x).toBe(-1.2);
    expect(out.y).toBe(1.2);

    out.set(0, 0).lerpToward(vec2(10, -4), 0.25);
    expect(out.x).toBe(2.5);
    expect(out.y).toBe(-1);

    out.zero();
    expect(out.x).toBe(0);
    expect(out.y).toBe(0);
  });

  it("supports differentiable VarVec2 algebra with exact reverse-mode adjoints", () => {
    const tape = new Tape();
    const a = VarVec2.variable(tape, { x: 3, y: -4 });
    const b = VarVec2.variable(tape, { x: -1, y: 2 });
    const c = VarVec2.constant(tape, { x: 0.5, y: 1.5 });

    const combined = a.add(c).sub(b).scale(2.0);
    // combined = (2*(a.x + 0.5 - b.x), 2*(a.y + 1.5 - b.y)) = (9, -9)
    expect(combined.x.value).toBeCloseTo(9, 12);
    expect(combined.y.value).toBeCloseTo(-9, 12);

    const energy = a.quadErrorTo(b, 3.0).add(a.dot(c)).add(a.distTo(b).mul(2.0)).add(b.normSq());
    tape.backward(energy);

    // Analytical checks:
    // d/da [1.5*||a-b||^2 + a.c + 2*||a-b||] = 3*(a-b) + c + 2*(a-b)/||a-b||
    const dx = 3 - -1; // 4
    const dy = -4 - 2; // -6
    const dist = Math.hypot(dx, dy);
    const expDax = 3 * dx + 0.5 + (2 * dx) / dist;
    const expDay = 3 * dy + 1.5 + (2 * dy) / dist;
    const expDbx = -3 * dx - (2 * dx) / dist + 2 * -1;
    const expDby = -3 * dy - (2 * dy) / dist + 2 * 2;

    expect(tape.grad(a.x)).toBeCloseTo(expDax, 12);
    expect(tape.grad(a.y)).toBeCloseTo(expDay, 12);
    expect(tape.grad(b.x)).toBeCloseTo(expDbx, 12);
    expect(tape.grad(b.y)).toBeCloseTo(expDby, 12);
    expect(a.norm().value).toBeCloseTo(5, 12);
    expect(a.distSqTo({ x: 3, y: -4 }).value).toBe(0);

    // Safe norm & dist at zero without NaN
    const tZero = new Tape();
    const z = VarVec2.variable(tZero, { x: 0, y: 0 });
    const nrm = z.norm().add(z.distTo({ x: 0, y: 0 }));
    tZero.backward(nrm);
    expect(nrm.value).toBe(0);
    expect(tZero.grad(z.x)).toBe(0);
    expect(tZero.grad(z.y)).toBe(0);
  });
});
