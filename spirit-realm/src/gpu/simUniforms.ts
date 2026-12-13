/**
 * Declarative Single-Source GPU Simulation Uniforms & Physical Constants (`simUniforms.ts`).
 *
 * Generates BOTH:
 *   1. The 16-byte-aligned WGSL `struct SimUniforms` + named `sim.f*.*` accessors (`SIM_UNIFORM_WGSL`)
 *   2. The matching JS buffer packer (`packSimUniformFloats`) & byte-offset lookup (`SIM_UNIFORM_INDEX`)
 *   3. Single-source WGSL physical constants (`WGSL_LEVEL1C_CONSTANTS`) synced with `constants.ts`
 *
 * Adding a new uniform float parameter takes ONE entry in `SIM_UNIFORM_FLOAT_FIELDS` below —
 * 16-byte alignment, WGSL struct fields, named shader references, and JS buffer offsets update automatically.
 *
 * Strictly zero imports from `../engine/*`.
 */

import {
  BETA_OCC,
  BODY_K,
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  INV_Z0,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  OCC_EPS_D2,
  PRIOR_LOGIT_BIAS,
  SIGMA_REF2,
  SPACE_K,
  Z0,
} from "../models/level1c/constants.js";
import {
  HILL_EXPONENT,
  MAX_LOCAL_RESOURCE_PIXELS,
  NEEDS_DEAD_VITALITY_EPS,
  NEEDS_DIST_WEIGHT,
  NEEDS_EPISTEMIC_WEIGHT,
  NEEDS_GATE_BASE,
  NEEDS_GATE_URGENCY,
  NEEDS_HARVEST_PREC,
  NEEDS_INTEROCEPTIVE_ERR,
  NEEDS_OBS_CLEAR_RATE,
  NEEDS_PERCH_BRAKE_FRAC,
  NEEDS_PERCH_SPEED_FRAC,
  NEEDS_PULL_BASE,
  NEEDS_PULL_URGENCY,
  NEEDS_REGROW_RATE,
  NEEDS_STUBBORN_SOCIAL_COEF,
  NEEDS_UNCERTAINTY_RECOVER_RATE,
  RESOURCE_GRID_DIM,
  RESOURCE_GRID_MAX_CELLS,
  RESOURCE_STENCIL_HALF,
  SOFT_SITE_THRESHOLD,
  STUBBORN_SITE_THRESHOLD,
} from "../models/level1cNeeds.js";

/** Format a TypeScript number cleanly as a WGSL `f32` literal (always includes decimal/exponent). */
export function wgslF32(n: number): string {
  const clean = Object.is(n, -0) ? 0 : n;
  const s = Number.isInteger(clean) ? String(clean) : String(clean);
  return s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`;
}

/** Canonical physical & precision constants interpolated straight from `constants.ts` into WGSL. */
export const WGSL_LEVEL1C_CONSTANTS = /* wgsl */ `
const Z0: f32 = ${wgslF32(Z0)};
const INV_Z0: f32 = ${wgslF32(Number(INV_Z0.toFixed(8)))};
const SIGMA_REF2: f32 = ${wgslF32(SIGMA_REF2)};
const MIN_SIG2: f32 = ${wgslF32(LEVEL1C_MIN_SIG2)};
const MAX_SIG2: f32 = ${wgslF32(LEVEL1C_MAX_SIG2)};
const BODY_K: f32 = ${wgslF32(BODY_K)};
const SPACE_K: f32 = ${wgslF32(SPACE_K)};
const GATE_LOGIT_MIN: f32 = ${wgslF32(GATE_LOGIT_MIN)};
const GATE_LOGIT_MAX: f32 = ${wgslF32(GATE_LOGIT_MAX)};
const BETA_OCC: f32 = ${wgslF32(BETA_OCC)};
const OCC_EPS_D2: f32 = ${wgslF32(OCC_EPS_D2)};
const PRIOR_LOGIT_BIAS: f32 = ${wgslF32(PRIOR_LOGIT_BIAS)};
const RESOURCE_GRID_DIM: u32 = ${RESOURCE_GRID_DIM}u;
const RESOURCE_GRID_MAX_CELLS: u32 = ${RESOURCE_GRID_MAX_CELLS}u;
const RESOURCE_STENCIL_HALF: u32 = ${RESOURCE_STENCIL_HALF}u;
const MAX_LOCAL_RESOURCE_PIXELS: u32 = ${MAX_LOCAL_RESOURCE_PIXELS}u;
const NEEDS_DIST_WEIGHT: f32 = ${wgslF32(NEEDS_DIST_WEIGHT)};
const NEEDS_PULL_BASE: f32 = ${wgslF32(NEEDS_PULL_BASE)};
const NEEDS_PULL_URGENCY: f32 = ${wgslF32(NEEDS_PULL_URGENCY)};
const NEEDS_GATE_BASE: f32 = ${wgslF32(NEEDS_GATE_BASE)};
const NEEDS_GATE_URGENCY: f32 = ${wgslF32(NEEDS_GATE_URGENCY)};
const NEEDS_STUBBORN_SOCIAL_COEF: f32 = ${wgslF32(NEEDS_STUBBORN_SOCIAL_COEF)};
const NEEDS_INTEROCEPTIVE_ERR: f32 = ${wgslF32(NEEDS_INTEROCEPTIVE_ERR)};
const NEEDS_HARVEST_PREC: f32 = ${wgslF32(NEEDS_HARVEST_PREC)};
const NEEDS_EPISTEMIC_WEIGHT: f32 = ${wgslF32(NEEDS_EPISTEMIC_WEIGHT)};
const NEEDS_OBS_CLEAR_RATE: f32 = ${wgslF32(NEEDS_OBS_CLEAR_RATE)};
const NEEDS_UNCERTAINTY_RECOVER_RATE: f32 = ${wgslF32(NEEDS_UNCERTAINTY_RECOVER_RATE)};
const NEEDS_REGROW_RATE: f32 = ${wgslF32(NEEDS_REGROW_RATE)};
const SOFT_SITE_THRESHOLD: f32 = ${wgslF32(SOFT_SITE_THRESHOLD)};
const STUBBORN_SITE_THRESHOLD: f32 = ${wgslF32(STUBBORN_SITE_THRESHOLD)};
const HILL_EXPONENT: f32 = ${wgslF32(HILL_EXPONENT)};
const NEEDS_PERCH_SPEED_FRAC: f32 = ${wgslF32(NEEDS_PERCH_SPEED_FRAC)};
const NEEDS_PERCH_BRAKE_FRAC: f32 = ${wgslF32(NEEDS_PERCH_BRAKE_FRAC)};
const NEEDS_DEAD_VITALITY_EPS: f32 = ${wgslF32(NEEDS_DEAD_VITALITY_EPS)};
`.trim();

/**
 * Ordered list of all scalar `f32` simulation uniforms packed after `u0: vec4<u32>`.
 *
 * Order is preserved to match exact Float32Array indices `[4 .. 59]` (`f0 .. f13`).
 * Appending a new parameter automatically allocates its `vec4<f32>` slot and WGSL accessor.
 */
export const SIM_UNIFORM_FLOAT_FIELDS = [
  // f0 (indices 4..7)
  "dt",
  "time",
  "arenaRadius",
  "gridHalfExtent",
  // f1 (indices 8..11)
  "senseRadius",
  "bodyRadius",
  "spaceRadius",
  "worldRadius",
  // f2 (indices 12..15)
  "piBms",
  "c0",
  "eOut",
  "sigmaSoc2",
  // f3 (indices 16..19)
  "igWeight",
  "piConformity",
  "piAuth",
  "piSelf",
  // f4 (indices 20..23)
  "priorLearnRate",
  "kRing",
  "gBinary",
  "piWorld",
  // f5 (indices 24..27)
  "etaW",
  "lambdaBase",
  "lambdaLow",
  "lambdaHigh",
  // f6 (indices 28..31)
  "envAmp",
  "envGrainAngle",
  "envDriftSpeed",
  "gammaW",
  // f7 (indices 32..35)
  "wSoc",
  "kappaE",
  "ePref",
  "kappaG",
  // f8 (indices 36..39)
  "g0",
  "kappaQ",
  "cruiseSpeed",
  "velAlign",
  // f9 (indices 40..43)
  "mobilityX",
  "noiseX",
  "noiseB",
  "velScale",
  // f10 (indices 44..47)
  "patchX",
  "patchY",
  "patchRadius",
  "patchStrength",
  // f11 (indices 48..51)
  "patchBx",
  "patchBy",
  "fieldSplatNorm",
  "grainPhase1",
  // f12 (indices 52..55)
  "grainPhase2",
  "grainPhase3",
  "paintX",
  "paintY",
  // f13 (indices 56..59)
  "paintRadius",
  "paintStrength",
  "paintBx",
  "paintBy",
  // f14 (indices 60..63)
  "circArena",
  "rectArena",
  "arenaHalfX",
  "arenaHalfY",
] as const;

export type SimUniformFloatName = (typeof SIM_UNIFORM_FLOAT_FIELDS)[number];

export const SIM_UNIFORM_FLOAT_VEC4S = Math.ceil(SIM_UNIFORM_FLOAT_FIELDS.length / 4);
export const SIM_UNIFORM_VEC4S = 1 + SIM_UNIFORM_FLOAT_VEC4S;
export const SIM_UNIFORM_FLOATS = SIM_UNIFORM_VEC4S * 4;
export const SIM_UNIFORM_BYTES = SIM_UNIFORM_FLOATS * 4;

const VEC_LANES = ["x", "y", "z", "w"] as const;

const indexMap: Record<string, number> = {};
const wgslMap: Record<string, string> = {};
for (let i = 0; i < SIM_UNIFORM_FLOAT_FIELDS.length; i++) {
  const name = SIM_UNIFORM_FLOAT_FIELDS[i]!;
  indexMap[name] = 4 + i;
  const vecIdx = Math.floor(i / 4);
  const lane = VEC_LANES[i % 4]!;
  wgslMap[name] = `sim.f${vecIdx}.${lane}`;
}

/** Exact Float32Array index (`>= 4`) for every named float field in `SimUniforms`. */
export const SIM_UNIFORM_INDEX = indexMap as Readonly<Record<SimUniformFloatName, number>>;

/** Canonical WGSL expression (`sim.f{k}.{x|y|z|w}`) for every named float field in `SimUniforms`. */
export const SIM_UNIFORM_WGSL = wgslMap as Readonly<Record<SimUniformFloatName, string>>;

const structLines: string[] = [
  "struct SimUniforms {",
  "  u0: vec4<u32>,   // count, stepIdx, flags, (terrainMode & 0xffff) | ((hashDim|fieldDim) << 16)",
];
for (let v = 0; v < SIM_UNIFORM_FLOAT_VEC4S; v++) {
  const names: string[] = [];
  for (let l = 0; l < 4; l++) {
    const field = SIM_UNIFORM_FLOAT_FIELDS[v * 4 + l];
    names.push(field ?? "_pad");
  }
  structLines.push(`  f${v}: vec4<f32>,   // ${names.join(", ")}`);
}
structLines.push("};");

/** Auto-generated 16-byte-aligned WGSL `struct SimUniforms` derived from `SIM_UNIFORM_FLOAT_FIELDS`. */
export const WGSL_SIM_UNIFORMS_STRUCT = structLines.join("\n");

/** Pack all named float uniform fields into `outF32` starting at lane offset `4` (`f0.x`). */
export function packSimUniformFloats(
  outF32: Float32Array,
  values: Readonly<Record<SimUniformFloatName, number>>,
): void {
  for (let i = 0; i < SIM_UNIFORM_FLOAT_FIELDS.length; i++) {
    const name = SIM_UNIFORM_FLOAT_FIELDS[i]!;
    outF32[4 + i] = values[name];
  }
  const totalFloatLanes = SIM_UNIFORM_FLOAT_VEC4S * 4;
  for (let i = SIM_UNIFORM_FLOAT_FIELDS.length; i < totalFloatLanes; i++) {
    outF32[4 + i] = 0;
  }
}
