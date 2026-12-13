/**
 * Lightweight IEEE-754 Float64 2D Vector (`Vec2`) for Active Inference models.
 *
 * Designed for dual clarity and performance:
 * - Clean, readable non-mutating ops (`add`, `sub`, `scale`, `dot`, `normSq`, `distSqTo`, `quadraticForm`)
 *   for declarative `EnergyTerm` definitions without scalar x/y explosion.
 * - Zero-allocation mutating accumulators (`addInPlace`, `addScaled`, `subInto`, `clampNorm`, `clampBox`)
 *   returning `this` for fluent hot-loop integration without GC churn.
 */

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
