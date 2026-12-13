import { describe, expect, it } from "vitest";
import { Vec2, quadraticForm, vec2 } from "./vec2.js";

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
});
