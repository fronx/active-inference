/**
 * Lightweight IEEE-754 Float64 2D Vector (`Vec2`) for Active Inference models.
 *
 * Designed for dual clarity and performance:
 * - Clean, readable non-mutating ops (`add`, `sub`, `scale`, `dot`, `normSq`, `distSqTo`, `quadraticForm`)
 *   for declarative `EnergyTerm` definitions without scalar x/y explosion.
 * - Zero-allocation mutating accumulators (`addInPlace`, `addScaled`, `subInto`, `clampNorm`, `clampBox`)
 *   returning `this` for fluent hot-loop integration without GC churn.
 */

import type { Tape, Var } from "./diff.js";

export interface ReadonlyVec2 {
  readonly x: number;
  readonly y: number;
}

export class Vec2 implements ReadonlyVec2 {
  public x: number;
  public y: number;

  constructor(x = 0, y = 0) {
    this.x = x;
    this.y = y;
  }

  public clone(): Vec2 {
    return new Vec2(this.x, this.y);
  }

  public add(other: ReadonlyVec2): Vec2 {
    return new Vec2(this.x + other.x, this.y + other.y);
  }

  public sub(other: ReadonlyVec2): Vec2 {
    return new Vec2(this.x - other.x, this.y - other.y);
  }

  public scale(s: number): Vec2 {
    return new Vec2(this.x * s, this.y * s);
  }

  public dot(other: ReadonlyVec2): number {
    return this.x * other.x + this.y * other.y;
  }

  public normSq(): number {
    return this.x * this.x + this.y * this.y;
  }

  public norm(): number {
    return Math.hypot(this.x, this.y);
  }

  public distSqTo(other: ReadonlyVec2): number {
    const dx = this.x - other.x;
    const dy = this.y - other.y;
    return dx * dx + dy * dy;
  }

  public distTo(other: ReadonlyVec2): number {
    return Math.hypot(this.x - other.x, this.y - other.y);
  }

  // ---- Zero-allocation mutating accumulators ----

  public set(x: number, y: number): this {
    this.x = x;
    this.y = y;
    return this;
  }

  public copy(other: ReadonlyVec2): this {
    this.x = other.x;
    this.y = other.y;
    return this;
  }

  public zero(): this {
    this.x = 0;
    this.y = 0;
    return this;
  }

  public addInPlace(other: ReadonlyVec2): this {
    this.x += other.x;
    this.y += other.y;
    return this;
  }

  public subInPlace(other: ReadonlyVec2): this {
    this.x -= other.x;
    this.y -= other.y;
    return this;
  }

  public scaleInPlace(s: number): this {
    this.x *= s;
    this.y *= s;
    return this;
  }

  public addScaled(other: ReadonlyVec2, s: number): this {
    this.x += other.x * s;
    this.y += other.y * s;
    return this;
  }

  public addPairScaled(x: number, y: number, s = 1): this {
    this.x += x * s;
    this.y += y * s;
    return this;
  }

  /** Stores `a - b` into `this` without heap allocation. */
  public subInto(a: ReadonlyVec2, b: ReadonlyVec2): this {
    this.x = a.x - b.x;
    this.y = a.y - b.y;
    return this;
  }

  public clampNorm(maxNorm: number): this {
    const m = Math.hypot(this.x, this.y);
    if (m > maxNorm && m > 1e-12) {
      const s = maxNorm / m;
      this.x *= s;
      this.y *= s;
    }
    return this;
  }

  public clampBox(min: number, max: number): this {
    this.x = this.x < min ? min : this.x > max ? max : this.x;
    this.y = this.y < min ? min : this.y > max ? max : this.y;
    return this;
  }

  public lerpToward(target: ReadonlyVec2, alpha: number): this {
    this.x += alpha * (target.x - this.x);
    this.y += alpha * (target.y - this.y);
    return this;
  }
}

export function vec2(x = 0, y = 0): Vec2 {
  return new Vec2(x, y);
}

/**
 * Precision-weighted quadratic prediction error: `0.5 * precision * ||a - b||^2`.
 */
export function quadraticForm(a: ReadonlyVec2, b: ReadonlyVec2, precision: number): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return 0.5 * precision * (dx * dx + dy * dy);
}

/**
 * Differentiable 2D vector backed by a reverse-mode `Tape` (`Var` pair).
 * Enables declarative `Var` vector algebra inside `EnergyTerm` formulas so `eval()`
 * and `grad()` execute the same equation without manual x/y chain-rule wiring.
 */
export class VarVec2 {
  public readonly tape: Tape;
  public readonly x: Var;
  public readonly y: Var;

  constructor(tape: Tape, x: Var, y: Var) {
    this.tape = tape;
    this.x = x;
    this.y = y;
  }

  public static variable(tape: Tape, v: ReadonlyVec2): VarVec2 {
    return new VarVec2(tape, tape.variable(v.x), tape.variable(v.y));
  }

  public static constant(tape: Tape, v: ReadonlyVec2): VarVec2 {
    return new VarVec2(tape, tape.constant(v.x), tape.constant(v.y));
  }

  public add(other: VarVec2 | ReadonlyVec2): VarVec2 {
    return new VarVec2(this.tape, this.x.add(other.x), this.y.add(other.y));
  }

  public sub(other: VarVec2 | ReadonlyVec2): VarVec2 {
    return new VarVec2(this.tape, this.x.sub(other.x), this.y.sub(other.y));
  }

  public scale(s: Var | number): VarVec2 {
    return new VarVec2(this.tape, this.x.mul(s), this.y.mul(s));
  }

  public dot(other: VarVec2 | ReadonlyVec2): Var {
    return this.x.mul(other.x).add(this.y.mul(other.y));
  }

  public normSq(): Var {
    return this.x.sq().add(this.y.sq());
  }

  public norm(): Var {
    return this.tape.hypot(this.x, this.y);
  }

  public distSqTo(other: VarVec2 | ReadonlyVec2): Var {
    return this.x.sub(other.x).sq().add(this.y.sub(other.y).sq());
  }

  public distTo(other: VarVec2 | ReadonlyVec2): Var {
    return this.tape.hypot(this.x.sub(other.x), this.y.sub(other.y));
  }

  /** Precision-weighted quadratic prediction error: `0.5 * precision * ||this - other||^2`. */
  public quadErrorTo(other: VarVec2 | ReadonlyVec2, precision: Var | number): Var {
    return this.distSqTo(other).mul(precision).mul(0.5);
  }
}
