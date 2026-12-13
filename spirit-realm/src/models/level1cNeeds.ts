/**
 * Optional "Needs" layer for Spirit Realm Level 1c.
 *
 * Designed as a clean, zero-graft-debt extension (off by default):
 * - Individuals share the same single need: metabolic Vitality [0..1].
 * - World Resources live on a crisp 40x40 organic pixel grid (`ResourceGrid`)
 *   initialized naturally across the arena via multi-octave deterministic noise:
 *   - Soft meadow pixels (density > 0, emerald): threshold K = 0.42 — a single
 *     active agent biting a pixel yields ~85% and carves visible bite marks.
 *   - Stubborn vein pixels (density < 0, amber): threshold K = 2.60 — a lone
 *     agent yields < 25%, requiring 6–8+ aligned agents teaming up along the seam.
 * - No pop-up patches: depleted pixels regrow steadily at `NEEDS_REGROW_RATE`
 *   up to each fertile pixel's natural carrying `capacity`.
 */

import { computeArenaBounds } from "./level1c/constants.js";

export const RESOURCE_GRID_DIM = 40;
export const RESOURCE_GRID_CELLS = RESOURCE_GRID_DIM * RESOURCE_GRID_DIM; // 1600
export const RESOURCE_GRID_MAX_DIM = 256;
export const RESOURCE_GRID_MAX_CELLS = RESOURCE_GRID_MAX_DIM * RESOURCE_GRID_MAX_DIM; // 65536
export const RESOURCE_STENCIL_HALF = 3; // 7x7 local myopic stencil
export const MAX_LOCAL_RESOURCE_PIXELS = (RESOURCE_STENCIL_HALF * 2 + 1) ** 2; // 49

export const NEEDS_UNIFORM_FLOATS = 4 + RESOURCE_GRID_MAX_CELLS * 2; // 131076
export const NEEDS_UNIFORM_BYTES = NEEDS_UNIFORM_FLOATS * 4; // 524304 (16-byte aligned)
export const NEEDS_META_FLOATS = RESOURCE_GRID_MAX_CELLS * 2; // capacity + inArena
export const NEEDS_META_BYTES = NEEDS_META_FLOATS * 4; // 524288
export const NEEDS_ACCUM_U32S = RESOURCE_GRID_MAX_CELLS * 2; // fixed-point work + obsPresence
export const NEEDS_ACCUM_BYTES = NEEDS_ACCUM_U32S * 4; // 524288

export const RESOURCE_GRID_EXACT_MAX_DIM = 80;
export const RESOURCE_GRID_EXACT_MAX_CELLS =
  RESOURCE_GRID_EXACT_MAX_DIM * RESOURCE_GRID_EXACT_MAX_DIM; // 6400
export const RESOURCE_GRID_EXACT_VEC4S = RESOURCE_GRID_EXACT_MAX_CELLS / 4; // 1600
export const NEEDS_EXACT_UNIFORM_FLOATS = 4 + RESOURCE_GRID_EXACT_MAX_CELLS * 2; // 12804
export const NEEDS_EXACT_UNIFORM_BYTES = NEEDS_EXACT_UNIFORM_FLOATS * 4; // 51216 (< 65536 uniform limit)

export const DEFAULT_INITIAL_VITALITY = 0.78;
export const SOLO_INITIAL_VITALITY = 0.62;

export const SOFT_SITE_THRESHOLD = 0.42;
export const STUBBORN_SITE_THRESHOLD = 2.60;
export const HILL_EXPONENT = 2.4;

export const NEEDS_FORAGE_HORIZON_FRAC = 0.08;
export const NEEDS_DIST_WEIGHT = 1 / NEEDS_FORAGE_HORIZON_FRAC;
export const NEEDS_BIO_PREC = 2.6;
export const NEEDS_BIO_EPS = 0.10;
export const NEEDS_SEEK_PRIOR = 0.08;
export const NEEDS_EPISTEMIC_WEIGHT = 0.58;
export const NEEDS_OBS_CLEAR_RATE = 4.5;
export const NEEDS_UNCERTAINTY_RECOVER_RATE = 0.015;
export const NEEDS_REGROW_RATE = 0.008;
export const NEEDS_PERCH_SPEED_FRAC = 0.35;
export const NEEDS_PERCH_BRAKE_FRAC = 0.85;
export const NEEDS_SOFT_GAIN_RATE = 0.16;
export const NEEDS_STUBBORN_GAIN_RATE = 0.20;
export const NEEDS_MAX_INTAKE_RATE = 0.24;
export const NEEDS_DEAD_VITALITY_EPS = 0.001;

export type ResourceSiteKind = 0 | 1; // 0 = soft (solo), 1 = stubborn (team)

export interface ResourceGrid {
  readonly dim: number;
  halfExtent: number;
  /** Signed carrying capacity per pixel: >0 soft fertile, <0 stubborn vein, 0 barren */
  readonly capacity: Float32Array;
  /** Current resource density: >0 soft emerald (0..1), <0 stubborn amber (-1..0), 0 empty */
  readonly density: Float32Array;
  /** 0..1 active Hill harvest yield at each pixel */
  readonly yieldGrid: Float32Array;
  /** 0..1 epistemic novelty/uncertainty per pixel (1 = unexplored, 0 = recently observed) */
  readonly uncertainty: Float32Array;
  /** 1 inside active arena bounds, 0 outside */
  readonly inArena: Uint8Array;
  /** Cumulative resource mass drained */
  harvestWork: number;
}

export interface SiteGatherSample {
  /** World-space position of agent */
  x: number;
  y: number;
  /** Agent agency / work contribution scalar (0.2..1.5) */
  work: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function hash2D(ix: number, iy: number, seed: number): number {
  const s = Math.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

function smoothNoise2D(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2D(ix, iy, seed);
  const b = hash2D(ix + 1, iy, seed);
  const c = hash2D(ix, iy + 1, seed);
  const d = hash2D(ix + 1, iy + 1, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm2D(x: number, y: number, seed: number): number {
  return 0.68 * smoothNoise2D(x, y, seed) + 0.32 * smoothNoise2D(x * 2.1, y * 2.1, seed + 37);
}

/**
 * Pragmatic food utility for an individual resource pixel (`|density| > 0.01`),
 * evaluated by the world's Hill function `evalSiteYield`.
 */
export function computeNeedsPixelPragmaticReward(
  density: number,
  yieldVal: number,
  socialResp: number,
  etaWorld = 0.55,
): number {
  const mag = clamp(Math.abs(density), 0, 1);
  if (mag <= 0.01) {
    return 0;
  }
  if (density > 0) {
    return mag * evalSiteYield(1, SOFT_SITE_THRESHOLD, etaWorld);
  }
  const teamYield = evalSiteYield(1 + 3 * clamp(socialResp, 0, 1), STUBBORN_SITE_THRESHOLD, etaWorld);
  return mag * Math.max(clamp(yieldVal, 0, 1), teamYield);
}

/**
 * Pure epistemic novelty gain (`NEEDS_EPISTEMIC_WEIGHT * uncertainty`) for
 * barren/depleted resource pixels (`|density| <= 0.01`).
 */
export function computeNeedsPixelEpistemicReward(
  density: number,
  uncertainty: number,
): number {
  return Math.abs(density) <= 0.01 ? NEEDS_EPISTEMIC_WEIGHT * clamp(uncertainty, 0, 1) : 0;
}

/**
 * Expected utility / EFE reward for an individual resource pixel:
 * sum of pragmatic food utility (`computeNeedsPixelPragmaticReward`) and
 * barren epistemic novelty gain (`computeNeedsPixelEpistemicReward`).
 */
export function computeNeedsPixelReward(
  density: number,
  yieldOrUncertainty: number,
  socialResp: number,
  etaWorld = 0.55,
): number {
  return (
    computeNeedsPixelPragmaticReward(density, yieldOrUncertainty, socialResp, etaWorld) +
    computeNeedsPixelEpistemicReward(density, yieldOrUncertainty)
  );
}

/**
 * Exact 2D Gaussian integral cell normalization `(dx * cDist)^2 / (2 * pi)` so
 * edge pull & `localCue` remain invariant to grid resolution, arenaRadius, and myopia.
 */
export function computeNeedsCellWeight(cellSize: number, cDist: number): number {
  const h = cellSize * cDist;
  return (h * h) / (2 * Math.PI);
}

/**
 * Precision scale `c_v` for Gaussian perching (`v_perch = NEEDS_PERCH_SPEED_FRAC * max(0.08, cruiseSpeed)`).
 */
export function computeNeedsPerchPrecision(cruiseSpeed: number): number {
  return 1 / (NEEDS_PERCH_SPEED_FRAC * Math.max(0.08, cruiseSpeed));
}

/**
 * Smooth Gaussian perching multiplier in `(0, 1]`: 1.0 when stationary/hovering on a
 * pixel, tapering smoothly at cruise speed so agents must slow to feed effectively.
 */
export function computeNeedsPerchFactor(speed: number, cruiseSpeed: number): number {
  const cv = computeNeedsPerchPrecision(cruiseSpeed);
  const s = Math.max(0, speed);
  return Math.exp(-0.5 * cv * cv * s * s);
}

/**
 * Packs `(groupTagCode 0..3, vitality 0..1)` into a single float (`Agent.stateTag.w`)
 * matching the WGSL `packTagVitality` / `unpackGroupTag` / `unpackVitality` helpers.
 */
export function packTagVitality(tagCode: number, vitality: number): number {
  const t = Math.max(0, Math.min(3, Math.round(tagCode)));
  const v = clamp(vitality, 0, 1);
  return t * 4 + v;
}

export function unpackGroupTagCode(packed: number): number {
  const t = Math.floor(Math.max(0, packed + 1e-4) * 0.25);
  return Math.max(0, Math.min(3, t));
}

export function unpackTagVitality(packed: number): number {
  const tagBase = unpackGroupTagCode(packed) * 4;
  return clamp(packed - tagBase, 0, 1);
}

/**
 * Agent effective work contribution at a resource pixel, coupling world-openness
 * (sensory gate `g_i`), epistemic/empowerment aim (`actionAim`), and perching factor.
 */
export function computeNeedsAgentWork(
  actionAim: number,
  gate: number,
  speed = 0,
  cruiseSpeed = 0.48,
): number {
  const baseWork = (0.35 + 0.65 * clamp(gate, 0, 1)) * (0.4 + 0.6 * clamp(actionAim, 0, 1));
  return baseWork * computeNeedsPerchFactor(speed, cruiseSpeed);
}

/**
 * Recommends a `ResourceGrid` resolution (`40..256`, multiple of 4) so individual
 * resource pixels stay scaled with glider size as population grows & the view zooms out,
 * while keeping circular `N <= 24` runs fixed at `40x40` for exact baseline parity.
 */
export function recommendedResourceGridDim(
  nAgents: number,
  arenaRadius: number,
  arenaAspect = 0,
): number {
  if (nAgents <= 24 && arenaAspect <= 0) {
    return RESOURCE_GRID_DIM;
  }
  const rScale = Math.max(0.5, arenaRadius);
  const bounds = computeArenaBounds(rScale, arenaAspect);
  const baseHalf = rScale * 1.1;
  const halfExt = bounds.isRect ? Math.max(rScale, bounds.maxHalf) * 1.1 : baseHalf;
  const aspectScale = halfExt / Math.max(0.5, baseHalf);
  const raw = Math.round(
    RESOURCE_GRID_DIM * aspectScale * Math.pow(Math.max(24, nAgents) / 24, 0.23),
  );
  return clamp(Math.round(raw / 4) * 4, RESOURCE_GRID_DIM, RESOURCE_GRID_MAX_DIM);
}

/**
 * Spatial horizon precision `c_dist` scaled with arena size and resource grid resolution.
 */
export function computeNeedsDistScale(
  arenaRadius: number,
  gridDim = RESOURCE_GRID_DIM,
): number {
  const dimScale = Math.max(1, gridDim / RESOURCE_GRID_DIM);
  return (NEEDS_DIST_WEIGHT / Math.max(0.6, arenaRadius)) * dimScale;
}

/**
 * Interoceptive Exponential/Gamma KL from homeostatic viability `V* = 1`
 * with absorbing death boundary (`NEEDS_BIO_EPS`), returning homeostatic surprisal
 * `dBio` and marginal free-energy urgency `lambdaBio = -d(NEEDS_BIO_PREC * D_bio)/dV`.
 */
export function computeNeedsBioDrive(
  vitality: number,
): { readonly dBio: number; readonly lambdaBio: number } {
  const v = clamp(vitality, 0, 1);
  const denom = v + NEEDS_BIO_EPS;
  const dBio = Math.max(0, v - 1 - (1 + NEEDS_BIO_EPS) * Math.log(denom / (1 + NEEDS_BIO_EPS)));
  return {
    dBio,
    lambdaBio: NEEDS_BIO_PREC * ((1 - v) / denom),
  };
}

/**
 * Deterministic Hill-function yield in [0, 1] combining local aligned work and
 * the "Shapeable world" (etaWorld) dial.
 */
export function evalSiteYield(
  work: number,
  threshold: number,
  etaWorld: number,
): number {
  const safeWork = Math.max(0, work);
  const safeThreshold = Math.max(0.05, threshold);
  const malleability = 0.2 + 1.4 * clamp(etaWorld, 0, 1.5);
  const effWork = safeWork * malleability;
  if (effWork <= 1e-6) return 0;
  const wn = Math.pow(effWork, HILL_EXPONENT);
  const kn = Math.pow(safeThreshold, HILL_EXPONENT);
  return wn / (wn + kn);
}

/**
 * Stamps an organic, irregular resource pixel patch into `grid` (updating both
 * fertile carrying `capacity` and current `density`) without overwriting opposite-kind
 * existing pixels. Useful for constructing controlled headless/unit test landscapes.
 */
export function stampOrganicPatch(
  grid: ResourceGrid,
  cx: number,
  cy: number,
  baseR: number,
  kind: ResourceSiteKind,
  seed: number,
): void {
  const dim = grid.dim;
  const halfExt = grid.halfExtent;
  const cellSize = (2 * halfExt) / dim;
  const maxR = baseR * 1.25;
  const minX = clamp(Math.floor((cx - maxR + halfExt) / cellSize), 0, dim - 1);
  const maxX = clamp(Math.floor((cx + maxR + halfExt) / cellSize), 0, dim - 1);
  const minY = clamp(Math.floor((cy - maxR + halfExt) / cellSize), 0, dim - 1);
  const maxY = clamp(Math.floor((cy + maxR + halfExt) / cellSize), 0, dim - 1);

  const wantSoft = kind === 0;
  for (let gy = minY; gy <= maxY; gy++) {
    const py = -halfExt + (gy + 0.5) * cellSize;
    const dy = py - cy;
    const rowOff = gy * dim;
    for (let gx = minX; gx <= maxX; gx++) {
      const idx = rowOff + gx;
      const cur = grid.capacity[idx]!;
      if (cur !== 0 && (cur > 0) !== wantSoft) continue;

      const px = -halfExt + (gx + 0.5) * cellSize;
      const dx = px - cx;
      const d = Math.hypot(dx, dy);
      const ang = Math.atan2(dy, dx);
      const rOrg =
        baseR *
        (0.82 + 0.22 * Math.sin(3 * ang + seed) + 0.14 * Math.cos(5 * ang - 1.7 * seed));
      if (d <= rOrg) {
        const mag = clamp(0.55 + 0.45 * (1 - d / Math.max(1e-4, rOrg)), 0, 1);
        const curMag = Math.abs(cur);
        if (mag > curMag) {
          const signed = wantSoft ? mag : -mag;
          grid.capacity[idx] = signed;
          grid.density[idx] = signed;
        }
      }
    }
  }
}

/**
 * Creates a deterministic scattered resource landscape (`dim x dim`) using multi-octave
 * value noise across the arena (irregular soft emerald meadows + stubborn amber
 * veins separated by open barren ground for SEEKING exploration).
 */
export function createInitialResourceGrid(
  arenaRadius = 0.92,
  seed = 42,
  arenaAspect = 0,
  dim = RESOURCE_GRID_DIM,
): ResourceGrid {
  const safeDim = clamp(Math.round(dim), 8, RESOURCE_GRID_MAX_DIM);
  const totalCells = safeDim * safeDim;
  const rScale = Math.max(0.5, arenaRadius);
  const bounds = computeArenaBounds(rScale, arenaAspect);
  const halfExtent = bounds.isRect ? Math.max(rScale, bounds.maxHalf) * 1.1 : rScale * 1.1;
  const grid: ResourceGrid = {
    dim: safeDim,
    halfExtent,
    capacity: new Float32Array(totalCells),
    density: new Float32Array(totalCells),
    yieldGrid: new Float32Array(totalCells),
    uncertainty: new Float32Array(totalCells),
    inArena: new Uint8Array(totalCells),
    harvestWork: 0,
  };

  const cellSize = (2 * halfExtent) / safeDim;
  const macroBoost = rScale > 2.0 ? 1.35 : 1.0;
  const freq = 0.24 * macroBoost * (rScale / 0.92);
  const maxR = 0.88 * rScale;
  const limX = bounds.halfX * 0.94;
  const limY = bounds.halfY * 0.94;

  for (let gy = 0; gy < safeDim; gy++) {
    const py = -halfExtent + (gy + 0.5) * cellSize;
    const rowOff = gy * safeDim;
    for (let gx = 0; gx < safeDim; gx++) {
      const px = -halfExtent + (gx + 0.5) * cellSize;
      if (bounds.isRect) {
        if (Math.abs(px) > limX || Math.abs(py) > limY) continue;
      } else {
        if (Math.hypot(px, py) > maxR) continue;
      }

      const idx = rowOff + gx;
      grid.inArena[idx] = 1;
      grid.uncertainty[idx] = 1.0;
      const u = px / freq;
      const v = py / freq;
      const nSoft = fbm2D(u + 11.3, v - 7.1, seed);
      const nStub = fbm2D(u - 19.7, v + 23.4, seed + 101);

      if (nSoft > 0.56) {
        const cap = clamp(0.45 + 0.55 * ((nSoft - 0.56) / 0.44), 0.45, 1.0);
        grid.capacity[idx] = cap;
        grid.density[idx] = cap;
      } else if (nStub > 0.61) {
        const cap = clamp(0.55 + 0.45 * ((nStub - 0.61) / 0.39), 0.55, 1.0);
        grid.capacity[idx] = -cap;
        grid.density[idx] = -cap;
      }
    }
  }
  return grid;
}

const cellWorkScratch = new Float32Array(RESOURCE_GRID_MAX_CELLS);

/**
 * Unified ecological scale law for `ResourceGrid` grazing across `1..1M` agents:
 * - Preserves per-pixel Hill yield (`popNorm = 1`) whenever `count <= 2 * dim^2` so `100..100k`
 *   flocks harvest soft and stubborn veins cleanly without starving on intact green tiles.
 * - Scales macro-tile `biomassDepth` with `sqrt(densityLoad)` relative to the `24 / 40x40`
 *   baseline so regrowth (`NEEDS_REGROW_RATE`) balances consumption across `1k..1M`.
 */
export function computeNeedsGridScale(
  count: number,
  dim: number,
): { readonly popNorm: number; readonly biomassDepth: number } {
  const safeCount = Math.max(1, count);
  const cells = Math.max(1, dim * dim);
  const capAtScale = 2 * cells;
  const popNorm = safeCount > capAtScale ? Math.min(1, capAtScale / safeCount) : 1;
  const densityLoad = Math.max(1, safeCount / cells / 0.015);
  const biomassDepth = safeCount > 24 ? 1 + 5 * (Math.sqrt(densityLoad) - 1) : 1;
  return { popNorm, biomassDepth };
}

/**
 * Advances uneven pixel-by-pixel consumption and steady natural regrowth across `grid`:
 * - Soft emerald pixels are bitten only on direct beak contact (`1.25 * cellSize`).
 * - Stubborn amber pixels accumulate team work across a local cooperative radius.
 * - Untouched fertile pixels (`capacity != 0`, `rawW <= 1e-4`) gently regrow toward
 *   `capacity` at `NEEDS_REGROW_RATE` instead of spawning pop-up patches out of nowhere.
 */
export function stepResourceGrid(
  grid: ResourceGrid,
  agents: readonly SiteGatherSample[],
  dt: number,
  etaWorld: number,
  arenaRadius: number,
): void {
  const n = agents.length;
  if (dt <= 0) return;

  const dim = grid.dim;
  const totalCells = dim * dim;
  cellWorkScratch.fill(0, 0, totalCells);
  const halfExt = Math.max(0.25, grid.halfExtent);
  const cellSize = (2 * halfExt) / dim;
  const { popNorm, biomassDepth } = computeNeedsGridScale(n, dim);
  const dimScale = Math.max(1, dim / RESOURCE_GRID_DIM);

  const beakR = 1.25 * cellSize;
  const obsR = 2.0 * cellSize;
  const coopR = Math.max(3.0 * cellSize, (0.16 * (Math.max(0.5, arenaRadius) / 0.92)) / dimScale);
  const coopSpan = Math.min(6, Math.ceil(Math.max(coopR, obsR) / cellSize));

  for (let i = 0; i < n; i++) {
    const a = agents[i]!;
    if (a.work <= 1e-5) continue;
    const gxC = clamp(Math.floor((a.x + halfExt) / cellSize), 0, dim - 1);
    const gyC = clamp(Math.floor((a.y + halfExt) / cellSize), 0, dim - 1);

    const minY = Math.max(0, gyC - coopSpan);
    const maxY = Math.min(dim - 1, gyC + coopSpan);
    const minX = Math.max(0, gxC - coopSpan);
    const maxX = Math.min(dim - 1, gxC + coopSpan);

    for (let gy = minY; gy <= maxY; gy++) {
      const cy = -halfExt + (gy + 0.5) * cellSize;
      const dy = a.y - cy;
      const rowOff = gy * dim;
      for (let gx = minX; gx <= maxX; gx++) {
        const idx = rowOff + gx;
        const cx = -halfExt + (gx + 0.5) * cellSize;
        const dx = a.x - cx;
        const dist = Math.hypot(dx, dy);
        if (dist < obsR && grid.inArena[idx] === 1) {
          grid.uncertainty[idx] = Math.max(
            0,
            grid.uncertainty[idx]! - NEEDS_OBS_CLEAR_RATE * (0.35 + 0.65 * (1 - dist / obsR)) * dt,
          );
        }
        const dVal = grid.density[idx]!;
        if (Math.abs(dVal) <= 0.01) continue;
        if (dVal > 0) {
          if (dist < beakR) {
            cellWorkScratch[idx]! += a.work * (0.25 + 0.75 * (1 - dist / beakR));
          }
        } else if (dist < coopR) {
          cellWorkScratch[idx]! += a.work * (0.30 + 0.70 * (1 - dist / coopR));
        }
      }
    }
  }

  for (let idx = 0; idx < totalCells; idx++) {
    if (grid.inArena[idx] === 1 && grid.uncertainty[idx]! < 1) {
      grid.uncertainty[idx] = Math.min(1, grid.uncertainty[idx]! + NEEDS_UNCERTAINTY_RECOVER_RATE * dt);
    }
    const capVal = grid.capacity[idx]!;
    if (Math.abs(capVal) <= 0.01) {
      grid.yieldGrid[idx] = 0;
      continue;
    }
    const isStubborn = capVal < 0;
    const capMag = Math.abs(capVal);
    const mag = Math.abs(grid.density[idx]!);
    const rawW = cellWorkScratch[idx]!;

    if (mag > 0.01 && rawW > 1e-4) {
      const effW = rawW * popNorm;
      const yFrac = evalSiteYield(
        effW,
        isStubborn ? STUBBORN_SITE_THRESHOLD : SOFT_SITE_THRESHOLD,
        etaWorld,
      );
      grid.yieldGrid[idx] = yFrac;
      const drain = ((isStubborn ? 0.30 : 0.45) * yFrac * Math.min(2.2, effW) * dt) / biomassDepth;
      grid.harvestWork += Math.min(mag, drain);
      const nextMag = mag - drain;
      if (nextMag <= 0.02) {
        grid.density[idx] = 0;
        grid.yieldGrid[idx] = 0;
      } else {
        grid.density[idx] = isStubborn ? -nextMag : nextMag;
      }
    } else {
      grid.yieldGrid[idx] = 0;
      if (mag < capMag) {
        const nextMag = Math.min(capMag, mag + NEEDS_REGROW_RATE * dt);
        grid.density[idx] = isStubborn ? -nextMag : nextMag;
      }
    }
  }
}

export type PackableResourceGrid = Omit<ResourceGrid, "uncertainty" | "inArena"> & {
  readonly uncertainty?: Float32Array;
};

/**
 * Packs `NeedsUniforms` into a `Float32Array(NEEDS_UNIFORM_FLOATS)` storage buffer for GPU upload:
 * header `(enabled, dim, halfExtent, etaWorld)` + `density[MAX_CELLS]` + `yieldOrUncertainty[MAX_CELLS]`.
 */
export function packNeedsUniforms(
  out: Float32Array,
  enabled: boolean,
  grid: PackableResourceGrid | null,
  etaWorld: number,
): Float32Array {
  if (out.length < NEEDS_UNIFORM_FLOATS) {
    throw new RangeError(
      `packNeedsUniforms requires at least ${NEEDS_UNIFORM_FLOATS} floats (got ${out.length})`,
    );
  }
  out[0] = enabled && grid ? 1 : 0;
  out[1] = grid ? grid.dim : RESOURCE_GRID_DIM;
  out[2] = grid ? grid.halfExtent : 1.012;
  out[3] = etaWorld;
  if (enabled && grid) {
    out.set(grid.density, 4);
    const cells = grid.dim * grid.dim;
    const baseY = 4 + RESOURCE_GRID_MAX_CELLS;
    const unc = grid.uncertainty;
    for (let idx = 0; idx < cells; idx++) {
      out[baseY + idx] =
        Math.abs(grid.density[idx]!) > 0.01 ? grid.yieldGrid[idx]! : (unc?.[idx] ?? 0);
    }
  } else {
    out.fill(0, 4);
  }
  return out;
}

/**
 * Packs `DenseNeedsUniforms` into a <= 64 KiB (`51,216`-byte) uniform buffer for
 * Exact-Dense compute shaders (capped at `80x80` to keep storage bindings <= 8).
 */
export function packDenseNeedsUniforms(
  out: Float32Array,
  enabled: boolean,
  grid: PackableResourceGrid | null,
  etaWorld: number,
): Float32Array {
  if (out.length < NEEDS_EXACT_UNIFORM_FLOATS) {
    throw new RangeError(
      `packDenseNeedsUniforms requires at least ${NEEDS_EXACT_UNIFORM_FLOATS} floats (got ${out.length})`,
    );
  }
  const usable = enabled && grid !== null && grid.dim <= RESOURCE_GRID_EXACT_MAX_DIM;
  out[0] = usable ? 1 : 0;
  out[1] = grid ? Math.min(grid.dim, RESOURCE_GRID_EXACT_MAX_DIM) : RESOURCE_GRID_DIM;
  out[2] = grid ? grid.halfExtent : 1.012;
  out[3] = etaWorld;
  if (usable && grid) {
    out.set(grid.density, 4);
    const cells = grid.dim * grid.dim;
    const baseY = 4 + RESOURCE_GRID_EXACT_MAX_CELLS;
    const unc = grid.uncertainty;
    for (let idx = 0; idx < cells; idx++) {
      out[baseY + idx] =
        Math.abs(grid.density[idx]!) > 0.01 ? grid.yieldGrid[idx]! : (unc?.[idx] ?? 0);
    }
  } else {
    out.fill(0, 4);
  }
  return out;
}

/**
 * Packs static cell metadata (`capacity[MAX_CELLS]` + `inArena[MAX_CELLS]`) for the
 * Swarm GPU resource grid compute shader `STEP_RESOURCE_GRID_WGSL`.
 */
export function packNeedsMetaBuffer(
  out: Float32Array,
  grid: ResourceGrid | null,
): Float32Array {
  if (out.length < NEEDS_META_FLOATS) {
    throw new RangeError(
      `packNeedsMetaBuffer requires at least ${NEEDS_META_FLOATS} floats (got ${out.length})`,
    );
  }
  out.fill(0);
  if (grid) {
    out.set(grid.capacity, 0);
    const cells = grid.dim * grid.dim;
    const baseInArena = RESOURCE_GRID_MAX_CELLS;
    for (let idx = 0; idx < cells; idx++) {
      out[baseInArena + idx] = grid.inArena[idx]!;
    }
  }
  return out;
}
