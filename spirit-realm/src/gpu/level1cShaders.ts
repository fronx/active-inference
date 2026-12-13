/**
 * WebGPU WGSL Compute & Render Shaders for Spirit Realm Level 1c (`src/gpu/level1cShaders.ts`).
 *
 * Designed for 10,000 -> 1,000,000 Active Inference agents at 60 FPS with zero CPU physics:
 *   1. `CLEAR_HASH_WGSL`        — Clear 128x128 spatial hash counts & 64x64 atomic field accumulators.
 *   2. `COUNT_SPLAT_WGSL`       — Count agents per hash cell + fixed-point atomic bilinear field splat.
 *   3. `PREFIX_SUM_LOCAL_WGSL`  — Workgroup Blelloch exclusive scan over 64 blocks x 256 cells (16,384).
 *   4. `PREFIX_SUM_BLOCKS_WGSL` — Single-workgroup Blelloch exclusive scan over 64 block sums.
 *   5. `PREFIX_SUM_ADD_WGSL`    — Combine block offsets into global cellStart/cellEnd/cellCursor.
 *   6. `SCATTER_SORT_WGSL`      — Counting-sort reorder into spatially coherent ping-pong buffer.
 *   7. `STEP_WORLD_FIELD_WGSL`  — Exponential-Euler 64x64 mutable SpatialGridField + terrain + paint brush.
 *   8. `STEP_AGENTS_WGSL`       — Full Level 1c VFE physics compute shader (1 thread/agent, 3x3 strided hash).
 *   9. `EXTRACT_SUBSAMPLE_WGSL` — 128-agent strided subsample copy for non-blocking Belief Space HUD sync.
 *  10. `RENDER_FIELD_WGSL`      — Fullscreen indigo backdrop + bilinear 64x64 mutable field + arena ring.
 *  11. `RENDER_AGENTS_WGSL`     — Single draw(4, N) instanced adaptive-LOD SDF particle shader.
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

import {
  emitClosedFormBlock,
  extractAggSummand,
  extractLetBinding,
  extractLetBody,
  findAggBody,
  unwrapLet,
} from "../../../packages/aif-ts/src/math/compileExpr.js";
import { collectFreeSymbols } from "../../../packages/aif-ts/src/math/expr.js";
import { LEVEL1C_TERMS } from "../models/level1cModel.js";
import {
  MAX_LOCAL_RESOURCE_PIXELS,
  NEEDS_DEAD_VITALITY_EPS,
  RESOURCE_GRID_DIM,
  RESOURCE_GRID_EXACT_VEC4S,
  RESOURCE_GRID_MAX_CELLS,
} from "../models/level1cNeeds.js";
import {
  emitWgslBodyPairBlocks,
  emitWgslLocalBlocks,
  emitWgslPeerBlocks,
  emitWgslSiteBlocks,
  partitionLevel1cWgslTerms,
} from "./wgslTermCompiler.js";
import {
  SIM_UNIFORM_BYTES,
  SIM_UNIFORM_FLOATS,
  SIM_UNIFORM_WGSL,
  WGSL_LEVEL1C_CONSTANTS,
  WGSL_SIM_UNIFORMS_STRUCT,
  wgslF32,
} from "./simUniforms.js";

export { SIM_UNIFORM_BYTES, SIM_UNIFORM_FLOATS };

export const HASH_DIM = 128;
export const HASH_CELLS = HASH_DIM * HASH_DIM; // 16,384
export const FIELD_DIM = 64;
export const FIELD_CELLS = FIELD_DIM * FIELD_DIM; // 4,096
export const FIELD_ATOMIC_SCALE = 1024.0;
export const WG_SIZE = 256;
export const PREFIX_BLOCKS = HASH_CELLS / WG_SIZE; // 64
export const MAX_NEIGHBORS = 36;
export const SUBSAMPLE_COUNT = 128;

/** Bytes per `Agent` struct (`4 x vec4<f32>` = 64 bytes, 16-byte aligned). */
export const AGENT_STRIDE_BYTES = 64;
export const AGENT_STRIDE_FLOATS = 16;

/** Bytes in `RenderUniforms` (`7 x vec4` = 112 bytes, 16-byte aligned). */
export const RENDER_UNIFORM_BYTES = 112;
export const RENDER_UNIFORM_FLOATS = 28;

/** Bytes in `LabelUniforms` (`meta: vec4<u32>` + `8 x vec4<u32>` slots = 144 bytes). */
export const LABEL_UNIFORM_BYTES = 144;
export const MAX_GPU_LABELS = 8;

/** Bitflags packed into `SimUniforms.u0.z`. */
export const SIM_FLAG_LOOP_ENABLED = 1 << 0;
export const SIM_FLAG_COMM_CUT = 1 << 1;
export const SIM_FLAG_PATCH_ACTIVE = 1 << 2;
export const SIM_FLAG_ENV_SMOOTH = 1 << 3;
export const SIM_FLAG_PAINT_ACTIVE = 1 << 4;
export const SIM_FLAG_EVENT_WEDGE = 1 << 5;
export const SIM_FLAG_EVENT_EXPOSE = 1 << 6;
export const SIM_FLAG_CLEAR_GROUPS = 1 << 7;
export const SIM_FLAG_RECORD_TRAIL = 1 << 8;
export const SIM_FLAG_ERRORS_ON = 1 << 9;
export const SIM_FLAG_NEEDS_ENABLED = 1 << 10;

export const WGSL_NEEDS_UNIFORMS = /* wgsl */ `
struct NeedsUniforms {
  header: vec4<f32>, // enabled (>0.5), dim, halfExtent, etaWorld
  density: array<f32, ${RESOURCE_GRID_MAX_CELLS}>,
  yieldGrid: array<f32, ${RESOURCE_GRID_MAX_CELLS}>,
};
`;

export const WGSL_NEEDS_GRID_READERS = /* wgsl */ `
fn readNeedsDensity(idx: u32) -> f32 {
  return needs.density[idx];
}

fn readNeedsYield(idx: u32) -> f32 {
  return needs.yieldGrid[idx];
}
`;

export const WGSL_DENSE_NEEDS_UNIFORMS = /* wgsl */ `
struct DenseNeedsUniforms {
  header: vec4<f32>, // enabled (>0.5), dim (<=80), halfExtent, etaWorld
  density: array<vec4<f32>, ${RESOURCE_GRID_EXACT_VEC4S}>,
  yieldGrid: array<vec4<f32>, ${RESOURCE_GRID_EXACT_VEC4S}>,
};
`;

export const WGSL_DENSE_NEEDS_GRID_READERS = /* wgsl */ `
fn readNeedsDensity(idx: u32) -> f32 {
  return needs.density[idx >> 2u][idx & 3u];
}

fn readNeedsYield(idx: u32) -> f32 {
  return needs.yieldGrid[idx >> 2u][idx & 3u];
}
`;

export const WGSL_NEEDS_STEP_HELPERS = /* wgsl */ `
struct NeedsStepMeta {
  cDist: f32,
  cV: f32,
  lambdaBio: f32,
  dBio: f32,
  siteCount: u32,
  intake: f32,
};

fn computeNeedsCellWeight(cellSize: f32, cDist: f32) -> f32 {
  let h = cellSize * cDist;
  return (h * h) * 0.15915494;
}

fn evalSiteYieldWgsl(work: f32, threshold: f32, etaWorld: f32) -> f32 {
  let safeThreshold = max(0.05, threshold);
  let malleability = 0.2 + 1.4 * clamp(etaWorld, 0.0, 1.5);
  let effWork = max(0.0, work) * malleability;
  if (effWork <= 1e-6) {
    return 0.0;
  }
  let wn = exp(HILL_EXPONENT * log(max(effWork, 1e-6)));
  let kn = exp(HILL_EXPONENT * log(safeThreshold));
  return wn / max(wn + kn, 1e-8);
}

fn computeNeedsPixelPragmatic(dVal: f32, yVal: f32, socialResp: f32, etaW: f32) -> f32 {
  let mag = clamp(abs(dVal), 0.0, 1.0);
  if (mag <= 0.01) {
    return 0.0;
  }
  if (dVal > 0.0) {
    return mag * evalSiteYieldWgsl(1.0, SOFT_SITE_THRESHOLD, etaW);
  }
  let teamYield = evalSiteYieldWgsl(1.0 + 3.0 * clamp(socialResp, 0.0, 1.0), STUBBORN_SITE_THRESHOLD, etaW);
  return mag * max(clamp(yVal, 0.0, 1.0), teamYield);
}

fn computeNeedsPixelEpistemic(dVal: f32, yVal: f32) -> f32 {
  if (abs(dVal) <= 0.01) {
    return NEEDS_EPISTEMIC_WEIGHT * clamp(yVal, 0.0, 1.0);
  }
  return 0.0;
}

fn prepareNeedsStep(
  arenaR: f32,
  prevVitality: f32,
  etaW: f32,
  x: f32,
  y: f32,
  vxN: f32,
  vyN: f32,
  cruiseSpeed: f32,
  gate: f32,
  actionAim: f32,
  socialResp: f32,
  siteX: ptr<function, array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>>,
  siteY: ptr<function, array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>>,
  siteReward: ptr<function, array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>>,
  siteEpistemic: ptr<function, array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>>,
) -> NeedsStepMeta {
  var out: NeedsStepMeta;
  let v = clamp(prevVitality, 0.0, 1.0);
  let vDen = v + NEEDS_BIO_EPS;
  let dim = max(1u, u32(round(needs.header.y)));
  let dimI = i32(dim);
  let dimScale = max(1.0, f32(dim) / f32(RESOURCE_GRID_DIM));
  out.cDist = (NEEDS_DIST_WEIGHT / max(0.6, arenaR)) * dimScale;
  out.cV = 1.0 / (NEEDS_PERCH_SPEED_FRAC * max(0.08, cruiseSpeed));
  out.dBio = max(0.0, (v - 1.0) - (1.0 + NEEDS_BIO_EPS) * log(vDen / (1.0 + NEEDS_BIO_EPS)));
  out.lambdaBio = NEEDS_BIO_PREC * ((1.0 - v) / vDen);
  out.siteCount = 0u;
  out.intake = 0.0;

  let halfExt = max(0.25, needs.header.z);
  let cellSize = (2.0 * halfExt) / f32(dim);
  let cellW = computeNeedsCellWeight(cellSize, out.cDist);
  let gxC = clamp(i32(floor((x + halfExt) / cellSize)), 0, dimI - 1);
  let gyC = clamp(i32(floor((y + halfExt) / cellSize)), 0, dimI - 1);
  let sten = i32(RESOURCE_STENCIL_HALF);
  let minY = max(0, gyC - sten);
  let maxY = min(dimI - 1, gyC + sten);
  let minX = max(0, gxC - sten);
  let maxX = min(dimI - 1, gxC + sten);
  let contactR = 1.35 * cellSize;
  let perch = exp(-clamp(0.5 * out.cV * out.cV * (vxN * vxN + vyN * vyN), 0.0, 20.0));
  let siteWork = (0.35 + 0.65 * clamp(gate, 0.0, 1.0)) * (0.4 + 0.6 * clamp(actionAim, 0.0, 1.0)) * perch;

  var intake: f32 = 0.0;

  for (var gy: i32 = minY; gy <= maxY; gy = gy + 1) {
    let cy = -halfExt + (f32(gy) + 0.5) * cellSize;
    let dy = y - cy;
    let rowOff = u32(gy) * dim;
    for (var gx: i32 = minX; gx <= maxX; gx = gx + 1) {
      let cellIdx = rowOff + u32(gx);
      let dVal = readNeedsDensity(cellIdx);
      let yVal = readNeedsYield(cellIdx);
      if (abs(dVal) <= 0.01 && yVal <= 0.01) {
        continue;
      }
      let cx = -halfExt + (f32(gx) + 0.5) * cellSize;
      let dx = x - cx;

      if (out.siteCount < MAX_LOCAL_RESOURCE_PIXELS) {
        (*siteX)[out.siteCount] = cx;
        (*siteY)[out.siteCount] = cy;
        (*siteReward)[out.siteCount] = cellW * computeNeedsPixelPragmatic(dVal, yVal, socialResp, etaW);
        (*siteEpistemic)[out.siteCount] = cellW * computeNeedsPixelEpistemic(dVal, yVal);
        out.siteCount = out.siteCount + 1u;
      }

      if (abs(dVal) > 0.01) {
        let dist = length(vec2<f32>(dx, dy));
        if (dist < contactR) {
          let isStubborn = dVal < 0.0;
          let falloff = 1.0 - dist / contactR;
          let gainRate = select(NEEDS_SOFT_GAIN_RATE, NEEDS_STUBBORN_GAIN_RATE, isStubborn);
          intake = intake + gainRate * yVal * min(1.0, abs(dVal) * 1.4) * (0.25 + 0.75 * falloff) * siteWork;
        }
      }
    }
  }

  out.intake = min(NEEDS_MAX_INTAKE_RATE, intake);
  return out;
}
`;

export const WGSL_COMMON_STRUCTS = /* wgsl */ `
const HASH_DIM: u32 = ${HASH_DIM}u;
const HASH_CELLS: u32 = ${HASH_CELLS}u;
const FIELD_DIM: u32 = ${FIELD_DIM}u;
const FIELD_CELLS: u32 = ${FIELD_CELLS}u;
const FIELD_ATOMIC_SCALE: f32 = ${FIELD_ATOMIC_SCALE}.0;

${WGSL_SIM_UNIFORMS_STRUCT}

struct Agent {
  posVel: vec4<f32>,       // x, y, vx, vy
  beliefSpeech: vec4<f32>, // bx, by, sx, sy
  anchorMeta: vec4<f32>,   // b0x, b0y, sigma2, gateLogit
  stateTag: vec4<f32>,     // empowerment, maskGap, geomExposure, packTagVitality(groupTag, vitality)
};

fn packTagVitality(tag: f32, vit: f32) -> f32 {
  let t = clamp(floor(max(0.0, tag) + 0.5), 0.0, 3.0);
  return t * 4.0 + clamp(vit, 0.0, 1.0);
}

fn unpackGroupTag(v: f32) -> f32 {
  return clamp(floor(max(0.0, v + 1e-4) * 0.25), 0.0, 3.0);
}

fn unpackVitality(v: f32) -> f32 {
  let tagBase = unpackGroupTag(v) * 4.0;
  return clamp(v - tagBase, 0.0, 1.0);
}

fn sigmoid(x: f32) -> f32 {
  let xc = clamp(x, -16.0, 16.0);
  return 1.0 / (1.0 + exp(-xc));
}

fn safeTanh(x: f32) -> f32 {
  return tanh(clamp(x, -12.0, 12.0));
}

fn activeHashDim(u0w: u32) -> u32 {
  let packed = u0w >> 16u;
  return select(HASH_DIM, clamp(packed, 16u, HASH_DIM), packed > 0u);
}

fn hashCellCoords(x: f32, y: f32, halfExt: f32, hDim: u32) -> vec2<u32> {
  let invSpan = 1.0 / max(2.0 * halfExt, 1e-4);
  let u = clamp((x + halfExt) * invSpan, 0.0, 0.999999);
  let v = clamp((y + halfExt) * invSpan, 0.0, 0.999999);
  let cx = min(u32(floor(u * f32(hDim))), hDim - 1u);
  let cy = min(u32(floor(v * f32(hDim))), hDim - 1u);
  return vec2<u32>(cx, cy);
}

fn hashCellIndex(x: f32, y: f32, halfExt: f32, hDim: u32) -> u32 {
  let c = hashCellCoords(x, y, halfExt, hDim);
  return c.y * hDim + c.x;
}
`;

// ---------------------------------------------------------------------------
// 1. Clear Spatial Hash Counts & Fixed-Point Field Accumulators
// ---------------------------------------------------------------------------
export const CLEAR_HASH_WGSL = /* wgsl */ `
const HASH_CELLS: u32 = ${HASH_CELLS}u;
const FIELD_ACCUM_LEN: u32 = ${FIELD_CELLS * 3}u;

@group(0) @binding(0) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> fieldAccum: array<atomic<i32>>;

@compute @workgroup_size(${WG_SIZE})
fn clear_hash(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < HASH_CELLS) {
    atomicStore(&cellCounts[i], 0u);
  }
  if (i < FIELD_ACCUM_LEN) {
    atomicStore(&fieldAccum[i], 0i);
  }
}
`;

// ---------------------------------------------------------------------------
// 2. Count Spatial Hash Occupancy & Bilinear Atomic World-Field Splat
// ---------------------------------------------------------------------------
export const COUNT_SPLAT_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> fieldAccum: array<atomic<i32>>;

@compute @workgroup_size(${WG_SIZE})
fn clear_and_count(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }

  let a = agentsIn[i];
  let halfExt = sim.f0.w;
  let hDim = activeHashDim(sim.u0.w);
  let c = hashCellIndex(a.posVel.x, a.posVel.y, halfExt, hDim);
  atomicAdd(&cellCounts[c], 1u);

  // Bilinear fixed-point splat of enacted work (C, Sx, Sy) onto 64x64 mutable world field
  let needsEnabled = (sim.u0.z & ${SIM_FLAG_NEEDS_ENABLED}u) != 0u;
  let isDead = needsEnabled && (unpackVitality(a.stateTag.w) <= ${wgslF32(NEEDS_DEAD_VITALITY_EPS)});
  let etaW = sim.f5.x;
  let sigma2 = clamp(a.anchorMeta.z, 0.015, 0.9);
  let gate = sigmoid(a.anchorMeta.w);
  let geomExp = clamp(a.stateTag.z, 0.05, 1.0);
  let actionAim = 1.0 / (1.0 + sigma2 / 0.3);
  let baseC = etaW * geomExp * gate * actionAim / max(sim.f11.z, 1e-4);

  if (!isDead && baseC > 1e-5) {
    let invSpan = 1.0 / max(2.0 * halfExt, 1e-4);
    let gxF = clamp((a.posVel.x + halfExt) * invSpan * f32(FIELD_DIM) - 0.5, 0.0, f32(FIELD_DIM - 1u));
    let gyF = clamp((a.posVel.y + halfExt) * invSpan * f32(FIELD_DIM) - 0.5, 0.0, f32(FIELD_DIM - 1u));
    let x0 = u32(floor(gxF));
    let y0 = u32(floor(gyF));
    let x1 = min(x0 + 1u, FIELD_DIM - 1u);
    let y1 = min(y0 + 1u, FIELD_DIM - 1u);
    let fx = gxF - f32(x0);
    let fy = gyF - f32(y0);

    let sx = a.beliefSpeech.z;
    let sy = a.beliefSpeech.w;

    let w00 = (1.0 - fx) * (1.0 - fy) * baseC;
    let w10 = fx * (1.0 - fy) * baseC;
    let w01 = (1.0 - fx) * fy * baseC;
    let w11 = fx * fy * baseC;

    let idx00 = (y0 * FIELD_DIM + x0) * 3u;
    let idx10 = (y0 * FIELD_DIM + x1) * 3u;
    let idx01 = (y1 * FIELD_DIM + x0) * 3u;
    let idx11 = (y1 * FIELD_DIM + x1) * 3u;

    atomicAdd(&fieldAccum[idx00], i32(round(clamp(w00, 0.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx00 + 1u], i32(round(clamp(w00 * sx, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx00 + 2u], i32(round(clamp(w00 * sy, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));

    atomicAdd(&fieldAccum[idx10], i32(round(clamp(w10, 0.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx10 + 1u], i32(round(clamp(w10 * sx, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx10 + 2u], i32(round(clamp(w10 * sy, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));

    atomicAdd(&fieldAccum[idx01], i32(round(clamp(w01, 0.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx01 + 1u], i32(round(clamp(w01 * sx, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx01 + 2u], i32(round(clamp(w01 * sy, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));

    atomicAdd(&fieldAccum[idx11], i32(round(clamp(w11, 0.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx11 + 1u], i32(round(clamp(w11 * sx, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));
    atomicAdd(&fieldAccum[idx11 + 2u], i32(round(clamp(w11 * sy, -2000.0, 2000.0) * FIELD_ATOMIC_SCALE)));
  }
}
`;

// ---------------------------------------------------------------------------
// 2b. Swarm GPU Resource Grid Grazing & Observation Splat + Cell Advance
// ---------------------------------------------------------------------------
export const SPLAT_NEEDS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_NEEDS_UNIFORMS}
${WGSL_LEVEL1C_CONSTANTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read> needs: NeedsUniforms;
@group(0) @binding(3) var<storage, read_write> needsAccum: array<atomic<u32>>;

@compute @workgroup_size(${WG_SIZE})
fn splat_needs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }
  if (needs.header.x <= 0.5) {
    return;
  }

  let a = agentsIn[i];
  let vit = unpackVitality(a.stateTag.w);
  if (vit <= NEEDS_DEAD_VITALITY_EPS) {
    return;
  }

  let dt = sim.f0.x;
  if (dt <= 0.0) {
    return;
  }

  let dim = max(1u, u32(round(needs.header.y)));
  let dimI = i32(dim);
  let halfExt = max(0.25, needs.header.z);
  let cellSize = (2.0 * halfExt) / f32(dim);
  let dimScale = max(1.0, f32(dim) / f32(RESOURCE_GRID_DIM));
  let arenaR = max(0.5, sim.f0.z);

  let beakR = 1.25 * cellSize;
  let obsR = 2.0 * cellSize;
  let coopR = max(3.0 * cellSize, (0.16 * (arenaR / 0.92)) / dimScale);
  let coopSpan = min(6, i32(ceil(max(coopR, obsR) / cellSize)));

  let ax = a.posVel.x;
  let ay = a.posVel.y;
  let velScale = max(0.5, sim.f9.w);
  let vxN = a.posVel.z / velScale;
  let vyN = a.posVel.w / velScale;
  let cV = 1.0 / (NEEDS_PERCH_SPEED_FRAC * max(0.08, sim.f8.z));
  let perch = exp(-clamp(0.5 * cV * cV * (vxN * vxN + vyN * vyN), 0.0, 20.0));

  let sigma2 = clamp(a.anchorMeta.z, MIN_SIG2, MAX_SIG2);
  let gate = clamp(sigmoid(a.anchorMeta.w), 1e-5, 1.0 - 1e-5);
  let actionAim = 1.0 / (1.0 + sigma2 / SIGMA_REF2);
  let work = (0.35 + 0.65 * gate) * (0.4 + 0.6 * actionAim) * perch;
  if (work <= 1e-5) {
    return;
  }

  let gxC = clamp(i32(floor((ax + halfExt) / cellSize)), 0, dimI - 1);
  let gyC = clamp(i32(floor((ay + halfExt) / cellSize)), 0, dimI - 1);
  let minY = max(0, gyC - coopSpan);
  let maxY = min(dimI - 1, gyC + coopSpan);
  let minX = max(0, gxC - coopSpan);
  let maxX = min(dimI - 1, gxC + coopSpan);

  for (var gy: i32 = minY; gy <= maxY; gy = gy + 1) {
    let cy = -halfExt + (f32(gy) + 0.5) * cellSize;
    let dy = ay - cy;
    let rowOff = u32(gy) * dim;
    for (var gx: i32 = minX; gx <= maxX; gx = gx + 1) {
      let cx = -halfExt + (f32(gx) + 0.5) * cellSize;
      let dx = ax - cx;
      let dist = length(vec2<f32>(dx, dy));
      let idx = rowOff + u32(gx);
      if (dist < obsR) {
        let obsF = 0.35 + 0.65 * (1.0 - dist / obsR);
        atomicMax(&needsAccum[idx * 2u + 1u], u32(round(clamp(obsF, 0.0, 1.0) * 1024.0)));
      }
      let dVal = needs.density[idx];
      if (abs(dVal) <= 0.01) {
        continue;
      }
      if (dVal > 0.0) {
        if (dist < beakR) {
          let w = work * (0.25 + 0.75 * (1.0 - dist / beakR));
          atomicAdd(&needsAccum[idx * 2u], u32(round(clamp(w, 0.0, 16.0) * 1024.0)));
        }
      } else if (dist < coopR) {
        let w = work * (0.30 + 0.70 * (1.0 - dist / coopR));
        atomicAdd(&needsAccum[idx * 2u], u32(round(clamp(w, 0.0, 16.0) * 1024.0)));
      }
    }
  }
}
`;

export const STEP_RESOURCE_GRID_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_NEEDS_UNIFORMS}
${WGSL_LEVEL1C_CONSTANTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read_write> needs: NeedsUniforms;
@group(0) @binding(2) var<storage, read> needsMeta: array<f32>;
@group(0) @binding(3) var<storage, read_write> needsAccum: array<u32>;

@compute @workgroup_size(${WG_SIZE})
fn step_resource_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let dim = max(1u, u32(round(needs.header.y)));
  if (idx >= dim * dim || needs.header.x <= 0.5) {
    return;
  }

  let rawWInt = needsAccum[idx * 2u];
  let obsInt = needsAccum[idx * 2u + 1u];
  needsAccum[idx * 2u] = 0u;
  needsAccum[idx * 2u + 1u] = 0u;

  let dt = sim.f0.x;
  if (dt <= 0.0) {
    return;
  }

  let inArena = needsMeta[RESOURCE_GRID_MAX_CELLS + idx] > 0.5;
  if (!inArena) {
    needs.yieldGrid[idx] = 0.0;
    return;
  }

  let capVal = needsMeta[idx];
  let obsFrac = f32(obsInt) * (1.0 / 1024.0);
  if (abs(capVal) <= 0.01) {
    var uVal = clamp(needs.yieldGrid[idx], 0.0, 1.0);
    if (obsInt > 0u) {
      uVal = max(0.0, uVal - NEEDS_OBS_CLEAR_RATE * obsFrac * dt);
    }
    if (uVal < 1.0) {
      uVal = min(1.0, uVal + NEEDS_UNCERTAINTY_RECOVER_RATE * dt);
    }
    needs.yieldGrid[idx] = uVal;
    return;
  }

  let isStubborn = capVal < 0.0;
  let capMag = abs(capVal);
  let curD = needs.density[idx];
  let mag = abs(curD);
  let rawW = f32(rawWInt) * (1.0 / 1024.0);
  let count = max(1u, sim.u0.x);
  let capAtScale = 2.0 * f32(dim * dim);
  let popNorm = select(1.0, min(1.0, capAtScale / f32(count)), f32(count) > capAtScale);

  if (mag > 0.01 && rawW > 1e-4) {
    let effW = rawW * popNorm;
    let thresh = select(SOFT_SITE_THRESHOLD, STUBBORN_SITE_THRESHOLD, isStubborn);
    let malleability = 0.2 + 1.4 * clamp(sim.f5.x, 0.0, 1.5);
    let effWork = effW * malleability;
    var yFrac: f32 = 0.0;
    if (effWork > 1e-6) {
      let wn = exp(HILL_EXPONENT * log(max(effWork, 1e-6)));
      let kn = exp(HILL_EXPONENT * log(max(thresh, 0.05)));
      yFrac = wn / max(wn + kn, 1e-8);
    }
    let densityLoad = max(1.0, (f32(count) / max(1.0, f32(dim * dim))) / 0.015);
    let biomassDepth = select(1.0, 1.0 + 5.0 * (sqrt(densityLoad) - 1.0), count > 24u);
    let drainCell = (select(0.45, 0.30, isStubborn) * yFrac * min(2.2, effW) * dt) / biomassDepth;
    let nextMag = mag - drainCell;
    if (nextMag <= 0.02) {
      needs.density[idx] = 0.0;
      needs.yieldGrid[idx] = 0.0;
    } else {
      needs.density[idx] = select(nextMag, -nextMag, isStubborn);
      needs.yieldGrid[idx] = yFrac;
    }
  } else {
    if (mag < capMag) {
      let nextMag = min(capMag, mag + NEEDS_REGROW_RATE * dt);
      needs.density[idx] = select(nextMag, -nextMag, isStubborn);
    }
    if (abs(needs.density[idx]) > 0.01) {
      needs.yieldGrid[idx] = 0.0;
    } else {
      var uVal = clamp(needs.yieldGrid[idx], 0.0, 1.0);
      if (obsInt > 0u) {
        uVal = max(0.0, uVal - NEEDS_OBS_CLEAR_RATE * obsFrac * dt);
      }
      if (uVal < 1.0) {
        uVal = min(1.0, uVal + NEEDS_UNCERTAINTY_RECOVER_RATE * dt);
      }
      needs.yieldGrid[idx] = uVal;
    }
  }
}
`;

// ---------------------------------------------------------------------------
// 3. Two-Level Parallel Blelloch Exclusive Prefix Sum (16,384 cells = 64 x 256)
// ---------------------------------------------------------------------------
export const PREFIX_SUM_LOCAL_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(1) var<storage, read_write> cellStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockSums: array<u32>;

var<workgroup> temp: array<u32, ${WG_SIZE}>;

@compute @workgroup_size(${WG_SIZE})
fn prefix_sum_local(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tid = lid.x;
  let gid = wid.x * ${WG_SIZE}u + tid;
  temp[tid] = cellCounts[gid];

  var offset: u32 = 1u;
  for (var d: u32 = ${WG_SIZE / 2}u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
  }

  workgroupBarrier();
  if (tid == 0u) {
    blockSums[wid.x] = temp[${WG_SIZE - 1}u];
    temp[${WG_SIZE - 1}u] = 0u;
  }

  for (var d: u32 = 1u; d < ${WG_SIZE}u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
  }

  workgroupBarrier();
  cellStart[gid] = temp[tid];
}
`;

export const PREFIX_SUM_BLOCKS_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> blockSums: array<u32>;

var<workgroup> btemp: array<u32, ${PREFIX_BLOCKS}>;

@compute @workgroup_size(${PREFIX_BLOCKS})
fn prefix_sum_blocks(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  btemp[tid] = blockSums[tid];

  var offset: u32 = 1u;
  for (var d: u32 = ${PREFIX_BLOCKS / 2}u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      btemp[bi] = btemp[bi] + btemp[ai];
    }
    offset = offset << 1u;
  }

  workgroupBarrier();
  if (tid == 0u) {
    btemp[${PREFIX_BLOCKS - 1}u] = 0u;
  }

  for (var d: u32 = 1u; d < ${PREFIX_BLOCKS}u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = offset * (2u * tid + 1u) - 1u;
      let bi = offset * (2u * tid + 2u) - 1u;
      let t = btemp[ai];
      btemp[ai] = btemp[bi];
      btemp[bi] = btemp[bi] + t;
    }
  }

  workgroupBarrier();
  blockSums[tid] = btemp[tid];
}
`;

export const PREFIX_SUM_ADD_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(1) var<storage, read> blockSums: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellStart: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellEnd: array<u32>;
@group(0) @binding(4) var<storage, read_write> cellCursor: array<atomic<u32>>;

@compute @workgroup_size(${WG_SIZE})
fn prefix_sum_add(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let gid = wid.x * ${WG_SIZE}u + lid.x;
  let start = cellStart[gid] + blockSums[wid.x];
  cellStart[gid] = start;
  cellEnd[gid] = start + cellCounts[gid];
  atomicStore(&cellCursor[gid], start);
}
`;

// ---------------------------------------------------------------------------
// 4. Counting-Sort Scatter & Coalesced Particle Reorder
// ---------------------------------------------------------------------------
export const SCATTER_SORT_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> agentsSorted: array<Agent>;
@group(0) @binding(3) var<storage, read_write> cellCursor: array<atomic<u32>>;

@compute @workgroup_size(${WG_SIZE})
fn scatter_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= sim.u0.x) {
    return;
  }
  let a = agentsIn[i];
  let hDim = activeHashDim(sim.u0.w);
  let c = hashCellIndex(a.posVel.x, a.posVel.y, sim.f0.w, hDim);
  let dst = atomicAdd(&cellCursor[c], 1u);
  agentsSorted[dst] = a;
}
`;

// ---------------------------------------------------------------------------
// 5. Mutable 64x64 SpatialGridField Exponential-Euler Step + Terrain + Brush
// ---------------------------------------------------------------------------
export const STEP_WORLD_FIELD_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> fieldAccum: array<i32>;
@group(0) @binding(2) var<storage, read_write> fieldState: array<vec4<f32>>; // zx, zy, lambda, alpha
@group(0) @binding(3) var<storage, read_write> fieldGridC: array<f32>;

fn evalLambda(x: f32, y: f32) -> f32 {
  if ((sim.u0.w & 0xffffu) == 0u) {
    return max(0.05, sim.f5.y);
  }
  let scale = sim.f0.z / 0.92;
  let pr = 0.42 * scale;
  let inv2pr2 = 1.0 / max(2.0 * pr * pr, 1e-4);

  let dx1 = x - (-0.48 * scale);
  let dy1 = y - (0.36 * scale);
  let w1 = exp(-(dx1 * dx1 + dy1 * dy1) * inv2pr2);

  let dx2 = x - (-0.48 * scale);
  let dy2 = y - (-0.36 * scale);
  let w2 = exp(-(dx2 * dx2 + dy2 * dy2) * inv2pr2);

  let softWeight = 1.0 - (1.0 - w1) * (1.0 - w2);
  return max(0.05, sim.f5.w + softWeight * (sim.f5.z - sim.f5.w));
}

@compute @workgroup_size(${WG_SIZE})
fn step_world_field(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= FIELD_CELLS) {
    return;
  }

  let gx = g % FIELD_DIM;
  let gy = g / FIELD_DIM;
  let halfExt = sim.f0.w;
  let delta = (2.0 * halfExt) / f32(FIELD_DIM);
  let cx = -halfExt + (f32(gx) + 0.5) * delta;
  let cy = -halfExt + (f32(gy) + 0.5) * delta;

  let lam = evalLambda(cx, cy);

  let invScale = 0.92 / max(0.25, sim.f0.z);
  var angle = sim.f6.y + sim.f6.z * sim.f0.y;
  if ((sim.u0.z & ${SIM_FLAG_ENV_SMOOTH}u) != 0u) {
    let sx = cx * invScale;
    let sy = cy * invScale;
    angle = angle
      + 0.85 * sin(1.35 * sx + sim.f11.w) * cos(1.15 * sy + sim.f12.x)
      + 0.55 * cos(1.1 * sx - 1.45 * sy + sim.f12.y);
  }
  let envX = sim.f6.x * cos(angle);
  let envY = sim.f6.x * sin(angle);

  let base = g * 3u;
  let invAtom = 1.0 / FIELD_ATOMIC_SCALE;
  let cSum = max(0.0, f32(fieldAccum[base]) * invAtom);
  let sX = f32(fieldAccum[base + 1u]) * invAtom;
  let sY = f32(fieldAccum[base + 2u]) * invAtom;

  let cur = fieldState[g];
  var zx = cur.x;
  var zy = cur.y;

  let dt = sim.f0.x;
  if (dt > 0.0) {
    let rate = lam + cSum;
    let invRate = select(0.0, 1.0 / rate, rate > 1e-6);
    let eqX = (lam * envX + sX) * invRate;
    let eqY = (lam * envY + sY) * invRate;
    let decay = exp(-clamp(rate * dt, 0.0, 20.0));
    zx = eqX + (zx - eqX) * decay;
    zy = eqY + (zy - eqY) * decay;
  }

  // Optional interactive Paint World brush stamp
  if ((sim.u0.z & ${SIM_FLAG_PAINT_ACTIVE}u) != 0u && sim.f13.y > 0.0) {
    let pdx = cx - sim.f12.z;
    let pdy = cy - sim.f12.w;
    let pRad = max(0.02, sim.f13.x);
    let w = exp(-(pdx * pdx + pdy * pdy) / (2.0 * pRad * pRad)) * clamp(sim.f13.y, 0.0, 1.0);
    zx = mix(zx, sim.f13.z, w);
    zy = mix(zy, sim.f13.w, w);
  }

  let alpha = clamp(cSum / max(lam + cSum, 1e-6), 0.0, 1.0);
  fieldState[g] = vec4<f32>(zx, zy, lam, alpha);
  fieldGridC[g] = cSum;
}
`;

// ---------------------------------------------------------------------------
// 6. Level 1c Active Inference Physics Compute Shader (1 Thread per Agent)
// ---------------------------------------------------------------------------

const U = SIM_UNIFORM_WGSL;

const BIN_ALPHA_WGSL = wgslF32(LEVEL1C_TERMS.binary_worldview.constants?.alpha_bin ?? 2.4);
const BIN_BETA_WGSL = wgslF32(LEVEL1C_TERMS.binary_worldview.constants?.beta_out ?? 0.75);

const SPARSE_GPU_LOCAL_GRAD_TARGETS: Readonly<Record<string, string>> = {
  bx: "dFdbx",
  by: "dFdby",
  sx: "dFdsx",
  sy: "dFdsy",
  vx: "dFdvx",
  vy: "dFdvy",
  x: "dFdx",
  y: "dFdy",
  g_i: "dFdg",
};

const SPARSE_GPU_TERMS = partitionLevel1cWgslTerms(
  "level1cShaders.ts",
  "level1cShaders.ts (Spatial-Hash WebGPU)",
);
const SPARSE_GPU_PRE_LOCAL = SPARSE_GPU_TERMS.local.filter(
  (t) => !collectFreeSymbols(t.expr!).has("v_pref"),
);
const SPARSE_GPU_POST_LOCAL = SPARSE_GPU_TERMS.local.filter((t) =>
  collectFreeSymbols(t.expr!).has("v_pref"),
);
const SPARSE_GPU_PEER_RESIDUALS = SPARSE_GPU_TERMS.peer
  .filter(({ decomp }) => decomp.residual !== null)
  .map(({ term: t, decomp }) => ({
    id: t.id,
    expr: decomp.residual!,
    constants: t.constants,
    zeroGuard: t.zeroGuard,
  }));
const SPARSE_GPU_PRE_PEER_RESIDUALS = SPARSE_GPU_PEER_RESIDUALS.filter(
  (entry) => !collectFreeSymbols(entry.expr).has("v_pref"),
);
const SPARSE_GPU_POST_PEER_RESIDUALS = SPARSE_GPU_PEER_RESIDUALS.filter((entry) =>
  collectFreeSymbols(entry.expr).has("v_pref"),
);

/** Auto-derived WGSL blocks for all `scope: "local"` Level 1c terms in the 1M-scale spatial-hash kernel. */
const SPARSE_GPU_LOCAL_BELIEF_WGSL = [
  "  // Auto-derived from LEVEL1C_TERMS via compileExpr.ts",
  "  let g0c = clamp(ap.g0, 0.04, 0.96);",
  "  let ellG0 = log(g0c / (1.0 - g0c));",
  ...emitWgslLocalBlocks({
    entries: SPARSE_GPU_PRE_LOCAL.map((t) => ({
      id: t.id,
      expr: t.expr!,
      constants: t.constants,
      zeroGuard: t.zeroGuard,
    })),
    includeEnergy: false,
    gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
    tempPrefix: "_loc",
    indent: "  ",
    contextTag: "level1cShaders.ts :: local",
  }),
  ...emitWgslLocalBlocks({
    entries: SPARSE_GPU_PRE_PEER_RESIDUALS,
    includeEnergy: false,
    gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
    tempPrefix: "_prr",
    indent: "  ",
    contextTag: "level1cShaders.ts :: peer-residual",
  }),
].join("\n");

const SPARSE_GPU_LOCAL_SPEED_WGSL = [
  "  let vxN = vx / velScale;",
  "  let vyN = vy / velScale;",
  "  let vPrefN = vPref / velScale;",
  ...emitWgslLocalBlocks({
    entries: SPARSE_GPU_POST_LOCAL.map((t) => ({
      id: t.id,
      expr: t.expr!,
      constants: t.constants,
      zeroGuard: t.zeroGuard,
    })),
    includeEnergy: false,
    gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
    tempPrefix: "_spd",
    indent: "  ",
    contextTag: "level1cShaders.ts :: local",
  }),
  ...emitWgslLocalBlocks({
    entries: SPARSE_GPU_POST_PEER_RESIDUALS,
    includeEnergy: false,
    gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
    tempPrefix: "_prrs",
    indent: "  ",
    contextTag: "level1cShaders.ts :: peer-residual",
  }),
].join("\n");

const SPARSE_GPU_EVAL_DELTA_PHI_BODY_WGSL = emitClosedFormBlock({
  expr: unwrapLet(
    extractAggSummand(
      extractLetBinding(LEVEL1C_TERMS.agency_empowerment.expr!, "R_w"),
      "workCells",
    ),
    "c_ig",
  ),
  constants: LEVEL1C_TERMS.agency_empowerment.constants,
  wrt: [],
  symbolMap: {
    w_A: "1.0",
    c_ig: "cig",
    c_other: "cOther",
    lam_g: "lam",
    den_other: "denOther",
    alpha_other: "(cOther / denOther)",
  },
  target: "wgsl",
  energyTarget: "out",
  gradTargets: {},
  context: "level1cShaders.ts :: evalDeltaPhi",
  indent: "  ",
  tempPrefix: "_ep",
});

const SPARSE_GPU_OCC_RAY_WGSL = [
  "          // Auto-derived from LEVEL1C_TERMS.world_likelihood (occPeers)",
  "          var dTauDK: f32 = 0.0;",
  emitClosedFormBlock({
    expr: findAggBody(
      extractLetBinding(LEVEL1C_TERMS.world_likelihood.expr!, "e_geom"),
      "occPeers",
    ),
    constants: { ...LEVEL1C_TERMS.world_likelihood.constants, xj: 0, yj: 0 },
    vectors: { x_i: { x: "dx", y: "dy" }, x_j: { x: "xj", y: "yj" }, u_m: { x: "ux", y: "uy" } },
    wrt: ["dx", "dy", "K_occ"],
    symbolMap: { dx: "dx", dy: "dy", ux: "ux", uy: "uy", K_occ: "kOcc" },
    target: "wgsl",
    energyTarget: "tauRay[m]",
    gradTargets: { dx: "dTauDx[m]", dy: "dTauDy[m]", K_occ: "dTauDK" },
    guard: "-(dx * ux + dy * uy) > 0.0",
    context: "level1cShaders.ts :: world_likelihood (occPeers)",
    indent: "          ",
    tempPrefix: "_oc",
  }),
  "          dTauDx[m] = dTauDx[m] + dTauDK * dKOccDx;",
  "          dTauDy[m] = dTauDy[m] + dTauDK * dKOccDy;",
].join("\n");

const SPARSE_GPU_BODY_PAIR_WGSL = emitWgslBodyPairBlocks({
  entries: SPARSE_GPU_TERMS.body,
  kSpaceExpr: "(effSpaceK * repDensityW)",
  kBodyExpr: "(effBodyK * repDensityW)",
  baseGuard: "d2 < max(spaceR, bodyR) * max(spaceR, bodyR) && d2 > 1e-10",
  includeEnergy: false,
  gradTargets: { dx: "dFdx", dy: "dFdy" },
  indent: "        ",
  tempPrefix: "_bdp",
  contextTag: "level1cShaders.ts",
});

const SPARSE_GPU_PEER_SOCIAL_WGSL = emitWgslPeerBlocks({
  entries: SPARSE_GPU_TERMS.peer,
  wrt: ["bx", "by", "sx", "sy", "vx", "vy", "K_ij"],
  includeEnergy: false,
  gradTargets: {
    bx: "dFdbx",
    by: "dFdby",
    sx: "dFdsx",
    sy: "dFdsy",
    vx: "dFdvx",
    vy: "dFdvy",
    K_ij: "dFdK",
  },
  indent: "        ",
  tempPrefix: "_pr",
  contextTag: "level1cShaders.ts",
});

const SPARSE_GPU_RSOC_WGSL = [
  "        // Auto-derived from LEVEL1C_TERMS.agency_empowerment (R_soc)",
  "        var hSoc: f32 = 0.0;",
  "        var dhSocDk: f32 = 0.0;",
  emitClosedFormBlock({
    expr: extractAggSummand(
      extractLetBinding(LEVEL1C_TERMS.agency_empowerment.expr!, "R_soc"),
      "influencedPeers",
    ),
    constants: { Z_0: 6.0, ...LEVEL1C_TERMS.agency_empowerment.constants },
    wrt: ["K_ij"],
    symbolMap: {
      K_ij: "K",
      pi_j: "bp.piBms",
      w_ji: "wji",
      gain_ji: "respJI",
      P_bel_j: "peerPrec",
    },
    target: "wgsl",
    energyTarget: "hSoc",
    gradTargets: { K_ij: "dhSocDk" },
    context: "level1cShaders.ts :: agency_empowerment (R_soc)",
    indent: "        ",
    tempPrefix: "_rs",
  }),
  "        rSocSum = rSocSum + hSoc;",
  "        dRSocDx = dRSocDx - invRs2 * K * dhSocDk * dx;",
  "        dRSocDy = dRSocDy - invRs2 * K * dhSocDk * dy;",
].join("\n");

const SPARSE_GPU_WORLD_OUTER_WGSL = [
  "  // Auto-derived from LEVEL1C_TERMS.world_likelihood (outer coupling)",
  "  var dFdGeom: f32 = 0.0;",
  "  var dFdEw: f32 = 0.0;",
  emitClosedFormBlock({
    expr: extractLetBody(LEVEL1C_TERMS.world_likelihood.expr!),
    constants: { ...LEVEL1C_TERMS.world_likelihood.constants, E_patch: 0 },
    wrt: ["e_geom", "g_c", "E_w"],
    symbolMap: {
      pi_w: "piWorld",
      e_geom: "geomExp",
      g_c: "gate",
      E_w: "worldErr",
    },
    target: "wgsl",
    includeEnergy: false,
    gradTargets: { e_geom: "dFdGeom", g_c: "dFdg", E_w: "dFdEw" },
    context: "level1cShaders.ts :: world_likelihood (outer)",
    indent: "  ",
    tempPrefix: "_wo",
  }),
  "  dFdbx = dFdbx + 2.0 * dFdEw * exW;",
  "  dFdby = dFdby + 2.0 * dFdEw * eyW;",
  "  dFdx = dFdx - 2.0 * dFdEw * (exW * dzxDx + eyW * dzyDx) + dFdGeom * dGeomExpDx;",
  "  dFdy = dFdy - 2.0 * dFdEw * (exW * dzxDy + eyW * dzyDy) + dFdGeom * dGeomExpDy;",
].join("\n");

const SPARSE_GPU_WORK_CELL_WGSL = emitClosedFormBlock({
  expr: unwrapLet(
    extractAggSummand(
      extractLetBinding(LEVEL1C_TERMS.agency_empowerment.expr!, "R_w"),
      "workCells",
    ),
    "c_ig",
  ),
  constants: LEVEL1C_TERMS.agency_empowerment.constants,
  wrt: ["c_ig"],
  symbolMap: {
    w_A: "1.0",
    c_ig: "cig",
    c_other: "cOther",
    lam_g: "lam",
    den_other: "denOther",
    alpha_other: "(cOther / denOther)",
  },
  target: "wgsl",
  energyTarget: "dPhi",
  gradTargets: { c_ig: "dfDc" },
  context: "level1cShaders.ts :: agency_empowerment (workCells)",
  indent: "  ",
  tempPrefix: "_wk",
});

const SPARSE_GPU_AGENCY_OUTER_WGSL = emitClosedFormBlock({
  expr: extractLetBody(LEVEL1C_TERMS.agency_empowerment.expr!),
  constants: LEVEL1C_TERMS.agency_empowerment.constants,
  wrt: ["R_w", "R_soc"],
  symbolMap: {
    kappa_E: "kappaE",
    E_pref: "ap.ePref",
    A_aim: "actionAim",
    gamma_w: "gammaW",
    w_soc: "wSoc",
    R_w: "dPhi",
    R_soc: "rSocSum",
  },
  target: "wgsl",
  includeEnergy: false,
  gradTargets: { R_w: "dFdRw", R_soc: "dFdRsoc" },
  guard: "kappaE > 0.0",
  context: "level1cShaders.ts :: agency_empowerment (outer)",
  indent: "  ",
  tempPrefix: "_ag",
});

const SPARSE_GPU_PATCH_WGSL = [
  "    // Auto-derived from LEVEL1C_TERMS.world_likelihood (E_patch)",
  "    var patchE: f32 = 0.0;",
  emitClosedFormBlock({
    expr: extractLetBinding(LEVEL1C_TERMS.world_likelihood.expr!, "E_patch"),
    constants: LEVEL1C_TERMS.world_likelihood.constants,
    vectors: {
      x_i: { x: "x", y: "y" },
      x_p: { x: "xp", y: "yp" },
      b_i: { x: "bx", y: "by" },
      b_p: { x: "bxp", y: "byp" },
    },
    wrt: ["x", "y", "bx", "by"],
    symbolMap: {
      x: "x",
      y: "y",
      xp: U.patchX,
      yp: U.patchY,
      bx: "bx",
      by: "by",
      bxp: U.patchBx,
      byp: U.patchBy,
      pi_patch: U.patchStrength,
      r_p: "pRad",
    },
    target: "wgsl",
    energyTarget: "patchE",
    gradTargets: { x: "dFdx", y: "dFdy", bx: "dFdbx", by: "dFdby" },
    context: "level1cShaders.ts :: world_likelihood (E_patch)",
    indent: "    ",
    tempPrefix: "_pt",
  }),
  "    patchSurprise = 2.0 * patchE;",
].join("\n");

const SPARSE_GPU_BOUNDS_LOCAL_WGSL = emitWgslLocalBlocks({
  entries: SPARSE_GPU_TERMS.body
    .filter(({ decomp }) => decomp.residual !== null)
    .map(({ term: t, decomp }) => ({
      id: t.id,
      expr: decomp.residual!,
      constants: t.constants,
      zeroGuard: t.zeroGuard,
    })),
  includeEnergy: false,
  gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
  tempPrefix: "_bdr",
  indent: "  ",
  contextTag: "level1cShaders.ts :: body-residual",
  commentFor: (id) => `Auto-derived from LEVEL1C_TERMS.${id} (local arena + belief bounds)`,
}).join("\n");

const SPARSE_GPU_SITE_TERMS_WGSL = emitWgslSiteBlocks({
  entries: SPARSE_GPU_TERMS.sites,
  includeEnergy: false,
  gradTargets: SPARSE_GPU_LOCAL_GRAD_TARGETS,
  tempPrefix: "_site",
  indent: "    ",
  contextTag: "level1cShaders.ts",
});

export const STEP_AGENTS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_NEEDS_UNIFORMS}

${WGSL_LEVEL1C_CONSTANTS}
const MAX_NEIGHBORS: u32 = ${MAX_NEIGHBORS}u;

var<private> RAY_UX: array<f32, 8> = array<f32, 8>(
  1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678
);
var<private> RAY_UY: array<f32, 8> = array<f32, 8>(
  0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678
);

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsSorted: array<Agent>;
@group(0) @binding(2) var<storage, read_write> agentsOut: array<Agent>;
@group(0) @binding(3) var<storage, read> cellStart: array<u32>;
@group(0) @binding(4) var<storage, read> cellEnd: array<u32>;
@group(0) @binding(5) var<storage, read> fieldState: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> fieldGridC: array<f32>;
@group(0) @binding(7) var<storage, read> needs: NeedsUniforms;

${WGSL_NEEDS_GRID_READERS}
${WGSL_NEEDS_STEP_HELPERS}

struct FieldSample {
  zx: f32,
  zy: f32,
  lam: f32,
  gridC: f32,
};

fn sampleFieldBilinear(wx: f32, wy: f32, halfExt: f32) -> FieldSample {
  let invSpan = 1.0 / max(2.0 * halfExt, 1e-4);
  let gxF = clamp((wx + halfExt) * invSpan * f32(FIELD_DIM) - 0.5, 0.0, f32(FIELD_DIM - 1u));
  let gyF = clamp((wy + halfExt) * invSpan * f32(FIELD_DIM) - 0.5, 0.0, f32(FIELD_DIM - 1u));
  let x0 = u32(floor(gxF));
  let y0 = u32(floor(gyF));
  let x1 = min(x0 + 1u, FIELD_DIM - 1u);
  let y1 = min(y0 + 1u, FIELD_DIM - 1u);
  let fx = gxF - f32(x0);
  let fy = gyF - f32(y0);

  let i00 = y0 * FIELD_DIM + x0;
  let i10 = y0 * FIELD_DIM + x1;
  let i01 = y1 * FIELD_DIM + x0;
  let i11 = y1 * FIELD_DIM + x1;

  let s00 = fieldState[i00];
  let s10 = fieldState[i10];
  let s01 = fieldState[i01];
  let s11 = fieldState[i11];
  let s = mix(mix(s00, s10, fx), mix(s01, s11, fx), fy);

  let c00 = fieldGridC[i00];
  let c10 = fieldGridC[i10];
  let c01 = fieldGridC[i01];
  let c11 = fieldGridC[i11];
  let cg = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

  return FieldSample(s.x, s.y, max(0.05, s.z), max(0.0, cg));
}

fn bayesianInfoGain2D(sigI2: f32, sigJ2: f32, sigSoc2: f32) -> f32 {
  let denom = max(sigJ2 + max(sigSoc2, 1e-4), 1e-5);
  return log(1.0 + max(sigI2, 1e-5) / denom);
}

fn kalmanGain(sigJ2: f32, sigI2: f32, sigSoc2: f32) -> f32 {
  return sigJ2 / max(sigJ2 + sigI2 + max(sigSoc2, 1e-4), 1e-5);
}

fn dBernoulliKLProb(g: f32, g0: f32) -> f32 {
  let gc = clamp(g, 1e-5, 1.0 - 1e-5);
  let g0c = clamp(g0, 0.04, 0.96);
  return log(gc / (1.0 - gc)) - log(g0c / (1.0 - g0c));
}

fn bernoulliKLGrad(w: f32, ellPrior: f32) -> f32 {
  let wc = clamp(w, 1e-7, 1.0 - 1e-7);
  return log(wc / (1.0 - wc)) - ellPrior;
}

fn evalDeltaPhi(lam: f32, gridC: f32, cig: f32) -> f32 {
  let cOther = max(0.0, gridC - cig);
  let denOther = max(lam + cOther, 1e-6);
  var out: f32 = 0.0;
${SPARSE_GPU_EVAL_DELTA_PHI_BODY_WGSL}
  return out;
}

fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = (x >> 16u) ^ x;
  return x;
}

fn randSigned(seed: u32) -> f32 {
  return (f32(hashU32(seed) & 0x00ffffffu) / 16777216.0) * 2.0 - 1.0;
}

struct AgentParams {
  piBms: f32,
  c0: f32,
  eOut: f32,
  sigmaSoc2: f32,
  igWeight: f32,
  piConformity: f32,
  piAuth: f32,
  piSelf: f32,
  g0: f32,
  ePref: f32,
};

fn resolveAgentParams(tagF: f32) -> AgentParams {
  let tag = u32(round(clamp(tagF, 0.0, 3.0)));
  if (tag == 1u) {
    // Cult archetype
    return AgentParams(7.5, 1.15, 0.62, 0.01, 1.35, 4.85, 0.42, 0.55, 0.20, 0.62);
  }
  if (tag == 2u) {
    // Mainstream archetype
    return AgentParams(2.0, 0.85, 0.10, 1.60, 0.45, 0.40, 1.25, 0.42, 0.72, 0.52);
  }
  if (tag == 3u) {
    // Outsider archetype
    return AgentParams(3.2, 0.70, 0.15, 0.80, 0.35, 0.20, 1.35, 0.85, 0.85, 0.65);
  }
  return AgentParams(
    sim.f2.x, sim.f2.y, sim.f2.z, sim.f2.w,
    sim.f3.x, sim.f3.y, sim.f3.z, sim.f3.w,
    sim.f8.x, sim.f7.z
  );
}

@compute @workgroup_size(${WG_SIZE})
fn step_agents(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }

  let a = agentsSorted[i];
  let dt = sim.f0.x;
  let flags = sim.u0.z;
  let loopEnabled = (flags & ${SIM_FLAG_LOOP_ENABLED}u) != 0u;
  let commCut = (flags & ${SIM_FLAG_COMM_CUT}u) != 0u;
  let patchActive = (flags & ${SIM_FLAG_PATCH_ACTIVE}u) != 0u;
  let needsEnabled = (flags & ${SIM_FLAG_NEEDS_ENABLED}u) != 0u && needs.header.x > 0.5;

  var x = a.posVel.x;
  var y = a.posVel.y;
  var vx = a.posVel.z;
  var vy = a.posVel.w;
  var bx = a.beliefSpeech.x;
  var by = a.beliefSpeech.y;
  var sx = a.beliefSpeech.z;
  var sy = a.beliefSpeech.w;
  var b0x = a.anchorMeta.x;
  var b0y = a.anchorMeta.y;
  var sigma2 = clamp(a.anchorMeta.z, MIN_SIG2, MAX_SIG2);
  var gateLogit = clamp(a.anchorMeta.w, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
  var groupTag = unpackGroupTag(a.stateTag.w);
  let prevVitality = select(select(0.78, 0.62, count == 1u), unpackVitality(a.stateTag.w), needsEnabled);

  // Clear cult/mainstream group tags on glide into a uniform regime (preserve user outsiders = 3.0)
  if ((flags & ${SIM_FLAG_CLEAR_GROUPS}u) != 0u && (groupTag > 0.5 && groupTag < 2.5)) {
    groupTag = 0.0;
  }

  // Metabolic death when Needs ON: dead agents stay inert with zero velocity and vitality = 0.0.
  if (needsEnabled && prevVitality <= NEEDS_DEAD_VITALITY_EPS) {
    agentsOut[i] = Agent(
      vec4<f32>(x, y, 0.0, 0.0),
      vec4<f32>(bx, by, sx, sy),
      vec4<f32>(b0x, b0y, sigma2, gateLogit),
      vec4<f32>(0.0, a.stateTag.y, a.stateTag.z, packTagVitality(groupTag, 0.0)),
    );
    return;
  }

  // One-shot didactic events (Shock / Expose leader)
  if ((flags & ${SIM_FLAG_EVENT_WEDGE}u) != 0u) {
    let kTri = f32(i % 3u);
    let angTri = (kTri * 6.2831853) / 3.0 + 0.2;
    bx = cos(angTri) * 0.82;
    by = sin(angTri) * 0.82;
    sx = bx;
    sy = by;
    b0x = bx;
    b0y = by;
  }
  if ((flags & ${SIM_FLAG_EVENT_EXPOSE}u) != 0u && sigma2 < 0.14) {
    sigma2 = 0.56;
    gateLogit = 1.6;
  }

  let gate = clamp(sigmoid(gateLogit), 1e-5, 1.0 - 1e-5);
  let ap = resolveAgentParams(groupTag);

  let arenaR = sim.f0.z;
  let halfExt = sim.f0.w;
  let senseR = max(1e-4, sim.f1.x);
  let invRs2 = 1.0 / (senseR * senseR);
  let inv2Rs2 = 0.5 * invRs2;
  let bodyR = sim.f1.y;
  let spaceR = sim.f1.z;
  let worldR = max(1e-4, sim.f1.w);
  let inv2Rw2 = 0.5 / (worldR * worldR);
  let velScale = max(0.5, sim.f9.w);

  // Locate agent's hash cell for 3x3 spatial neighbor loop
  let hDim = activeHashDim(sim.u0.w);
  let myCell = hashCellCoords(x, y, halfExt, hDim);
  let cxI = i32(myCell.x);
  let cyI = i32(myCell.y);
  let dimI = i32(hDim);

  // Scale-invariant repulsion preserves exact N=24 personal-spacing balance at all N
  let repScale = (0.27 / max(spaceR, 1e-4)) * (0.36 / max(senseR, 1e-4));
  let effSpaceK = SPACE_K * repScale;
  let effBodyK = BODY_K * repScale;

  // If Active Inference loop is OFF: free drift + solid-body exclusion only
  if (!loopEnabled) {
    let r1 = randSigned(i * 747796405u + sim.u0.y * 2891336453u + 1u);
    let r2 = randSigned(i * 277803737u + sim.u0.y * 1664525u + 9u);
    var nvx = vx * 0.96 + r1 * 0.14 * velScale * dt * 8.0;
    var nvy = vy * 0.96 + r2 * 0.14 * velScale * dt * 8.0;

    var visited: u32 = 0u;
    for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
      let ny = cyI + dyCell;
      if (ny < 0 || ny >= dimI) { continue; }
      for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
        let nx = cxI + dxCell;
        if (nx < 0 || nx >= dimI) { continue; }
        let nc = u32(ny) * hDim + u32(nx);
        let cStart = cellStart[nc];
        let cEnd = cellEnd[nc];
        let cLen = cEnd - cStart;
        if (cLen == 0u) { continue; }
        let cellBudget = select(3u, 16u, dxCell == 0 && dyCell == 0);
        let step = max(1u, (cLen + cellBudget - 1u) / cellBudget);
        let repDensityW = min(f32(step), 8.0);
        let phase = hashU32(i ^ (nc * 2654435761u)) % step;
        for (var k: u32 = phase; k < cLen && visited < MAX_NEIGHBORS; k = k + step) {
          let j = cStart + k;
          if (j == i) { continue; }
          let b = agentsSorted[j];
          if (needsEnabled && unpackVitality(b.stateTag.w) <= NEEDS_DEAD_VITALITY_EPS) {
            continue;
          }
          visited = visited + 1u;
          let dx = x - b.posVel.x;
          let dy = y - b.posVel.y;
          let d2 = dx * dx + dy * dy;
          if (d2 < bodyR * bodyR && d2 > 1e-10) {
            let d = sqrt(d2);
            let push = (effBodyK * repDensityW * (bodyR - d)) / d;
            nvx = nvx + dt * sim.f9.x * push * dx;
            nvy = nvy + dt * sim.f9.x * push * dy;
          }
        }
      }
    }

    let maxDriftV = 0.35 * velScale;
    let vm = length(vec2<f32>(nvx, nvy));
    if (vm > maxDriftV) {
      nvx = (nvx / vm) * maxDriftV;
      nvy = (nvy / vm) * maxDriftV;
    }
    x = x + dt * nvx;
    y = y + dt * nvy;
    if (${SIM_UNIFORM_WGSL.rectArena} > 0.5) {
      let axHalf = ${SIM_UNIFORM_WGSL.arenaHalfX};
      let ayHalf = ${SIM_UNIFORM_WGSL.arenaHalfY};
      if (x > axHalf) {
        x = x - 0.4 * (x - axHalf);
      } else if (x < -axHalf) {
        x = x + 0.4 * (-axHalf - x);
      }
      if (y > ayHalf) {
        y = y - 0.4 * (y - ayHalf);
      } else if (y < -ayHalf) {
        y = y + 0.4 * (-ayHalf - y);
      }
    } else {
      let rAr = length(vec2<f32>(x, y));
      if (rAr > arenaR && rAr > 1e-6) {
        let pull = (rAr - arenaR) / rAr;
        x = x - 0.4 * pull * x;
        y = y - 0.4 * pull * y;
      }
    }
    agentsOut[i] = Agent(
      vec4<f32>(x, y, nvx, nvy),
      vec4<f32>(bx, by, sx, sy),
      vec4<f32>(b0x, b0y, sigma2, gateLogit),
      vec4<f32>(a.stateTag.x, a.stateTag.y, a.stateTag.z, packTagVitality(groupTag, select(0.78, prevVitality, needsEnabled))),
    );
    return;
  }

  // ---- Active Inference VFE Gradient Accumulators ----
  var dFdbx: f32 = 0.0;
  var dFdby: f32 = 0.0;
  var dFdsx: f32 = 0.0;
  var dFdsy: f32 = 0.0;
  var dFdx: f32 = 0.0;
  var dFdy: f32 = 0.0;
  var dFdvx: f32 = 0.0;
  var dFdvy: f32 = 0.0;
  var dFdg: f32 = 0.0;

${SPARSE_GPU_LOCAL_BELIEF_WGSL}

  // 6. Single fused 3x3 spatial-hash neighbor pass:
  //    - 8-sector horizon occlusion (geomExposure + gradient)
  //    - social_belief_bms (instantaneous BMS posterior W*_ij + Welsch clash + IG_2D)
  //    - social_conformity
  //    - social responsiveness R_soc for agency_empowerment
  //    - body_space_arena (solid body + personal space)
  var tauRay = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var dTauDx = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var dTauDy = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  var sumKW: f32 = 0.0;
  var sumKWSurprise: f32 = 0.0;
  var rSocSum: f32 = 0.0;
  var dRSocDx: f32 = 0.0;
  var dRSocDy: f32 = 0.0;
  var socialDfx: f32 = 0.0;
  var socialDfy: f32 = 0.0;
  var socialCount: u32 = 0u;

  let velAlign = sim.f8.w;
  let invVelScale2 = 1.0 / (velScale * velScale);
  let piWorld = sim.f4.w;
  let occInvR2 = 1.0 / max(senseR * senseR * 2.25, 1e-4);
  let occInv2R2 = 0.5 * occInvR2;

  var visited: u32 = 0u;
  for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
    let ny = cyI + dyCell;
    if (ny < 0 || ny >= dimI) { continue; }
    for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
      let nx = cxI + dxCell;
      if (nx < 0 || nx >= dimI) { continue; }
      let nc = u32(ny) * hDim + u32(nx);
      let cStart = cellStart[nc];
      let cEnd = cellEnd[nc];
      let cLen = cEnd - cStart;
      if (cLen == 0u) { continue; }

      let cellBudget = select(3u, 16u, dxCell == 0 && dyCell == 0);
      let step = max(1u, (cLen + cellBudget - 1u) / cellBudget);
      let repDensityW = min(f32(step), 8.0);
      let phase = hashU32(i ^ (nc * 2654435761u) ^ (sim.u0.y * 1664525u)) % step;

      for (var k: u32 = phase; k < cLen && visited < MAX_NEIGHBORS; k = k + step) {
        let j = cStart + k;
        if (j == i) { continue; }
        let b = agentsSorted[j];
        if (needsEnabled && unpackVitality(b.stateTag.w) <= NEEDS_DEAD_VITALITY_EPS) {
          continue;
        }
        visited = visited + 1u;

        let dx = x - b.posVel.x;
        let dy = y - b.posVel.y;
        let d2 = dx * dx + dy * dy;

        // 8-ray horizon transmittance occlusion
        let kOcc = exp(-clamp(d2 * occInv2R2, 0.0, 20.0));
        if (kOcc > 0.01) {
          let dKOccDx = -occInvR2 * kOcc * dx;
          let dKOccDy = -occInvR2 * kOcc * dy;
          for (var m: u32 = 0u; m < 8u; m = m + 1u) {
            let ux = RAY_UX[m];
            let uy = RAY_UY[m];
${SPARSE_GPU_OCC_RAY_WGSL}
          }
        }

${SPARSE_GPU_BODY_PAIR_WGSL}

        if (commCut) {
          continue;
        }

        let K = exp(-clamp(d2 * inv2Rs2, 0.0, 20.0));
        if (K < 0.005) {
          continue;
        }
        socialCount = socialCount + 1u;

        let sigJ2 = clamp(b.anchorMeta.z, MIN_SIG2, MAX_SIG2);
        let dbx = bx - b.beliefSpeech.z;
        let dby = by - b.beliefSpeech.w;
        let db2 = dbx * dbx + dby * dby;
        let dvx = (vx - b.posVel.z) / velScale;
        let dvy = (vy - b.posVel.w) / velScale;
        let dv2 = dvx * dvx + dvy * dvy;

        let errB = 0.5 * ap.piBms * db2;
        let errV = 0.5 * velAlign * dv2;
        let eIn = errB + errV - ap.c0;
        let expNegErrB = exp(-clamp(errB, 0.0, 20.0));
        let psi = 1.0 - expNegErrB;

        // Exact 2D Kalman info gain asymmetry + instantaneous BMS posterior trust W*_ij
        let igIJ = bayesianInfoGain2D(sigma2, sigJ2, ap.sigmaSoc2);
        let igJI = bayesianInfoGain2D(sigJ2, sigma2, ap.sigmaSoc2);
        let ellPrior = clamp(PRIOR_LOGIT_BIAS + ap.igWeight * (igIJ - igJI), -5.5, 5.5);

        let dsx = sx - b.beliefSpeech.z;
        let dsy = sy - b.beliefSpeech.w;
        let errS = 0.5 * ap.piConformity * (dsx * dsx + dsy * dsy);

        // Variational fixed-point trust posterior W*_ij (including Us-vs-Everyone-Else binary sharpening)
        let gBin = ${U.gBinary};
        let effEOut = ap.eOut + gBin * ${BIN_BETA_WGSL};
        let baseEllStar = ellPrior - K * (eIn - effEOut * psi + errS);
        var w = clamp(sigmoid(clamp(baseEllStar, -6.0, 6.0)), 1e-6, 1.0 - 1e-6);
        if (gBin > 0.0) {
          for (var fp: u32 = 0u; fp < 2u; fp = fp + 1u) {
            let binShift = gBin * ${BIN_ALPHA_WGSL} * (1.0 - 2.0 * w);
            w = clamp(sigmoid(clamp(baseEllStar - K * binShift, -6.0, 6.0)), 1e-6, 1.0 - 1e-6);
          }
        }

        sumKW = sumKW + K * w;
        sumKWSurprise = sumKWSurprise + K * w * db2;

        // Auto-derived social peer gradients (scope: "peer")
        var dFdK: f32 = 0.0;
${SPARSE_GPU_PEER_SOCIAL_WGSL}
        let dKSoc = -K * invRs2 * dFdK;
        socialDfx = socialDfx + dKSoc * dx;
        socialDfy = socialDfy + dKSoc * dy;

        // Social responsiveness R_soc (how strongly peer j listens to i)
        let bp = resolveAgentParams(unpackGroupTag(b.stateTag.w));
        let dbJIx = b.beliefSpeech.x - sx;
        let dbJIy = b.beliefSpeech.y - sy;
        let errBJI = 0.5 * bp.piBms * (dbJIx * dbJIx + dbJIy * dbJIy);
        let psiJI = 1.0 - exp(-clamp(errBJI, 0.0, 20.0));
        let igJToI = bayesianInfoGain2D(sigJ2, sigma2, bp.sigmaSoc2);
        let igIToJ = bayesianInfoGain2D(sigma2, sigJ2, bp.sigmaSoc2);
        let ellPriorJI = clamp(PRIOR_LOGIT_BIAS + bp.igWeight * (igJToI - igIToJ), -5.5, 5.5);
        let wji = sigmoid(clamp(ellPriorJI - K * (errBJI + errV - bp.c0 - (bp.eOut + gBin * ${BIN_BETA_WGSL}) * psiJI), -6.0, 6.0));
        let respJI = kalmanGain(sigJ2, sigma2, bp.sigmaSoc2);
        let peerPrec = max(0.25, bp.piSelf + piWorld * clamp(b.stateTag.z, 0.1, 1.0) * sigmoid(b.anchorMeta.w) + bp.piBms * 0.45);
${SPARSE_GPU_RSOC_WGSL}
      }
    }
  }

  // Normalize dense neighborhood social attraction & precision so clumps stay spaced & mobile
  let socialNorm = min(1.0, 12.0 / max(1.0, f32(socialCount)));
  dFdx = dFdx + socialDfx * socialNorm;
  dFdy = dFdy + socialDfy * socialNorm;
  let effSumKW = sumKW * socialNorm;

  // Finalize 8-sector horizon transmittance geomExposure + spatial gradient
  var geomExpSum: f32 = 0.0;
  var dGeomDxSum: f32 = 0.0;
  var dGeomDySum: f32 = 0.0;
  for (var m: u32 = 0u; m < 8u; m = m + 1u) {
    let tm = exp(-clamp(BETA_OCC * tauRay[m], 0.0, 20.0));
    geomExpSum = geomExpSum + tm;
    let dTm = -BETA_OCC * tm;
    dGeomDxSum = dGeomDxSum + dTm * dTauDx[m];
    dGeomDySum = dGeomDySum + dTm * dTauDy[m];
  }
  let geomExp = geomExpSum * 0.125;
  let dGeomExpDx = dGeomDxSum * 0.125;
  let dGeomExpDy = dGeomDySum * 0.125;
  let effExposure = geomExp * gate;

  // Action aim, belief precision, speech authorship Jacobian & preferred cruise speed
  let actionAim = 1.0 / (1.0 + sigma2 / SIGMA_REF2);
  let totalBeliefPrec = max(1e-4, ap.piSelf + piWorld * effExposure + (ap.piBms * INV_Z0) * effSumKW);
  let speechPrec = ap.piAuth + (ap.piConformity * INV_Z0) * effSumKW;
  let authJacobian = select(1.0, ap.piAuth / speechPrec, speechPrec > 1e-6);
  let baseVPref = sim.f8.z * velScale * actionAim * authJacobian;
  let vPref = baseVPref;

  // 7. Kinetic self-propulsion speed well (auto-derived from LEVEL1C_TERMS)
${SPARSE_GPU_LOCAL_SPEED_WGSL}

  // 8. Bilinear Mutable World Field Likelihood + Counterfactual Work DeltaPhi
  let fieldCellW = (2.0 * halfExt) / f32(FIELD_DIM);
  let fc = sampleFieldBilinear(x, y, halfExt);
  let fPx = sampleFieldBilinear(x + fieldCellW, y, halfExt);
  let fMx = sampleFieldBilinear(x - fieldCellW, y, halfExt);
  let fPy = sampleFieldBilinear(x, y + fieldCellW, halfExt);
  let fMy = sampleFieldBilinear(x, y - fieldCellW, halfExt);

  let exW = bx - fc.zx;
  let eyW = by - fc.zy;
  let worldErr = exW * exW + eyW * eyW;
  let dzxDx = (fPx.zx - fMx.zx) / (2.0 * fieldCellW);
  let dzyDx = (fPx.zy - fMx.zy) / (2.0 * fieldCellW);
  let dzxDy = (fPy.zx - fMy.zx) / (2.0 * fieldCellW);
  let dzyDy = (fPy.zy - fMy.zy) / (2.0 * fieldCellW);

${SPARSE_GPU_WORLD_OUTER_WGSL}

  // Counterfactual marginal actualized work DeltaPhi + agency empowerment
  let etaW = sim.f5.x;
  let invSplatNorm = 1.0 / max(sim.f11.z, 1e-4);
  let rwPref = etaW * actionAim * invSplatNorm;
  let cig = rwPref * effExposure;
  let cOther = max(0.0, fc.gridC - cig);
  let lam = fc.lam;
  let denOther = max(lam + cOther, 1e-6);
  var dPhi: f32 = 0.0;
  var dfDc: f32 = 0.0;
${SPARSE_GPU_WORK_CELL_WGSL}

  // Terrain gradient of DeltaPhi (drives agents toward soft pockets!)
  let dPhiPx = evalDeltaPhi(fPx.lam, fPx.gridC, cig);
  let dPhiMx = evalDeltaPhi(fMx.lam, fMx.gridC, cig);
  let dPhiPy = evalDeltaPhi(fPy.lam, fPy.gridC, cig);
  let dPhiMy = evalDeltaPhi(fMy.lam, fMy.gridC, cig);

  let gammaW = sim.f6.w;
  let wSoc = sim.f7.x;
  let kappaE = sim.f7.y;
  let rTotal = safeTanh(gammaW * dPhi + wSoc * rSocSum);
  let empowerment = clamp(actionAim * rTotal, 0.0, 1.0);
  let deficit = max(0.0, ap.ePref - empowerment);
  var dFdRw: f32 = 0.0;
  var dFdRsoc: f32 = 0.0;
${SPARSE_GPU_AGENCY_OUTER_WGSL}
  if (kappaE > 0.0 && deficit > 0.0) {
    let dRWorldDg = dfDc * (rwPref * geomExp);
    let dRWorldDx = dfDc * (rwPref * gate * dGeomExpDx) + (dPhiPx - dPhiMx) / (2.0 * fieldCellW);
    let dRWorldDy = dfDc * (rwPref * gate * dGeomExpDy) + (dPhiPy - dPhiMy) / (2.0 * fieldCellW);
    dFdg = dFdg + dFdRw * dRWorldDg;
    dFdx = dFdx + dFdRw * dRWorldDx + dFdRsoc * dRSocDx;
    dFdy = dFdy + dFdRw * dRWorldDy + dFdRsoc * dRSocDy;
  }

  // 9. Direct-contact exogenous Reality Patch (un-gated)
  var patchSurprise: f32 = 0.0;
  if (patchActive) {
    let pRad = max(0.05, sim.f10.z);
${SPARSE_GPU_PATCH_WGSL}
  }

  // 10. Soft arena boundary & belief disk boundary
${SPARSE_GPU_BOUNDS_LOCAL_WGSL}

  // 10b. Opt-in Needs foraging layer (auto-derived from LEVEL1C_TERMS, scope: "sites")
  var needsIntake: f32 = 0.0;
  var needsDBio: f32 = 0.0;
  var vitalityOut: f32 = select(0.78, prevVitality, needsEnabled);
  if (needsEnabled) {
    var siteX: array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>;
    var siteY: array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>;
    var siteReward: array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>;
    var siteEpistemic: array<f32, ${MAX_LOCAL_RESOURCE_PIXELS}>;
    let prep = prepareNeedsStep(
      arenaR,
      prevVitality,
      etaW,
      x,
      y,
      vxN,
      vyN,
      sim.f8.z,
      gate,
      actionAim,
      rSocSum,
      &siteX,
      &siteY,
      &siteReward,
      &siteEpistemic,
    );
    let cDist = prep.cDist;
    let cV = prep.cV;
    let lambdaBio = prep.lambdaBio;
    let siteCount = prep.siteCount;
    needsIntake = prep.intake;
    needsDBio = prep.dBio;
${SPARSE_GPU_SITE_TERMS_WGSL}
    let cruiseDen = max(0.08, sim.f8.z);
    let speedFrac = length(vec2<f32>(vxN, vyN)) / cruiseDen;
    let drain = 0.02 + 0.014 * min(2.0, speedFrac);
    vitalityOut = clamp(prevVitality + dt * (needsIntake - drain), 0.0, 1.0);
  }

  // ---- Synchronous Gradient-Descent State Integration ----
  let noiseSeed = i * 747796405u + sim.u0.y * 2891336453u;
  let nB1 = randSigned(noiseSeed + 11u);
  let nB2 = randSigned(noiseSeed + 23u);
  let nX1 = randSigned(noiseSeed + 37u);
  let nX2 = randSigned(noiseSeed + 53u);

  // Perception: variance-scaled belief descent
  let kRate = 0.22 + 1.65 * sigma2;
  var dbxStep = -dt * kRate * dFdbx + 0.5 * nB1 * dt * sim.f9.z;
  var dbyStep = -dt * kRate * dFdby + 0.5 * nB2 * dt * sim.f9.z;
  let dbM = length(vec2<f32>(dbxStep, dbyStep));
  if (dbM > 0.12) {
    dbxStep = (dbxStep / dbM) * 0.12;
    dbyStep = (dbyStep / dbM) * 0.12;
  }
  let bxNext = clamp(bx + dbxStep, -1.2, 1.2);
  let byNext = clamp(by + dbyStep, -1.2, 1.2);

  // Identity anchor consolidation
  let b0xNext = b0x + dt * sim.f4.x * (bxNext - b0x);
  let b0yNext = b0y + dt * sim.f4.x * (byNext - b0y);

  // Active speech / enacted work expression
  var dsxStep = -dt * 1.6 * dFdsx;
  var dsyStep = -dt * 1.6 * dFdsy;
  let dsM = length(vec2<f32>(dsxStep, dsyStep));
  if (dsM > 0.14) {
    dsxStep = (dsxStep / dsM) * 0.14;
    dsyStep = (dsyStep / dsM) * 0.14;
  }
  let sxNext = clamp(sx + dsxStep, -1.2, 1.2);
  let syNext = clamp(sy + dsyStep, -1.2, 1.2);

  // Active sensory gate Fisher natural gradient
  let dq = clamp(-dt * sim.f8.y * dFdg, -0.35, 0.35);
  let gateLogitNext = clamp(gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

  // Spatial + velocity action
  let effNoiseX = sim.f9.y;
  var ax = -sim.f9.x * dFdx * velScale - 1.15 * dFdvx * velScale + nX1 * effNoiseX * 4.0 * velScale;
  var ay = -sim.f9.x * dFdy * velScale - 1.15 * dFdvy * velScale + nX2 * effNoiseX * 4.0 * velScale;
  let maxAcc = 9.0 * velScale;
  let aM = length(vec2<f32>(ax, ay));
  if (aM > maxAcc) {
    ax = (ax / aM) * maxAcc;
    ay = (ay / aM) * maxAcc;
  }
  var vxNext = vx + dt * ax;
  var vyNext = vy + dt * ay;
  let maxVel = 0.62 * velScale;
  let vM = length(vec2<f32>(vxNext, vyNext));
  if (vM > maxVel) {
    vxNext = (vxNext / vM) * maxVel;
    vyNext = (vyNext / vM) * maxVel;
  }
  let xNext = clamp(x + dt * vxNext, -halfExt * 0.99, halfExt * 0.99);
  let yNext = clamp(y + dt * vyNext, -halfExt * 0.99, halfExt * 0.99);

  // 3-Constant Laplace-Curvature Empirical-Bayes Posterior Variance sigma2
  let piW = piWorld * effExposure;
  let socEnergy = (ap.piBms * INV_Z0) * (sumKWSurprise * socialNorm);
  let needsErrVol = select(0.0, needsDBio, needsEnabled);
  let needsHarvPrec = select(0.0, NEEDS_BIO_PREC * needsIntake, needsEnabled);
  let vol = MIN_SIG2 + piW * (0.19 + 2.2 * worldErr) + 0.75 * socEnergy + patchSurprise + needsErrVol;
  let targetSig2 = clamp(vol / (totalBeliefPrec + needsHarvPrec), MIN_SIG2, MAX_SIG2);
  let sig2Next = clamp(sigma2 + dt * 1.6 * (targetSig2 - sigma2), MIN_SIG2, MAX_SIG2);

  let maskGapNext = clamp(0.5 * length(vec2<f32>(sxNext - bxNext, syNext - byNext)), 0.0, 1.0);

  // Keep inv2Rw2 referenced cleanly to avoid unused-variable warnings
  let _unused = inv2Rw2;

  agentsOut[i] = Agent(
    vec4<f32>(xNext, yNext, vxNext, vyNext),
    vec4<f32>(bxNext, byNext, sxNext, syNext),
    vec4<f32>(b0xNext, b0yNext, sig2Next, gateLogitNext),
    vec4<f32>(empowerment, maskGapNext, geomExp, packTagVitality(groupTag, vitalityOut)),
  );
}
`;

// ---------------------------------------------------------------------------
// 7. Non-Blocking 128-Agent Strided Subsample Extraction for Belief Space HUD
// ---------------------------------------------------------------------------
export const EXTRACT_SUBSAMPLE_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}

const SUBSAMPLE_N: u32 = ${SUBSAMPLE_COUNT}u;

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> subsampleOut: array<Agent>;

@compute @workgroup_size(${SUBSAMPLE_COUNT})
fn extract_subsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tid = gid.x;
  if (tid >= SUBSAMPLE_N) {
    return;
  }
  let count = max(sim.u0.x, 1u);
  let idx = min((tid * count) / SUBSAMPLE_N, count - 1u);
  subsampleOut[tid] = agentsIn[idx];
}
`;

// ---------------------------------------------------------------------------
// 8. Shared WGSL Perceptual Belief-Hue Color Palette (Exact Spirit Realm Match)
// ---------------------------------------------------------------------------
export const WGSL_COLOR_HELPERS = /* wgsl */ `
fn hsl2rgb(hIn: f32, s: f32, l: f32) -> vec3<f32> {
  let hue = hIn - 360.0 * floor(hIn / 360.0);
  let c = (1.0 - abs(2.0 * l - 1.0)) * s;
  let h60 = hue / 60.0;
  let x = c * (1.0 - abs((h60 - 2.0 * floor(h60 * 0.5)) - 1.0));
  let m = l - 0.5 * c;
  var rgb = vec3<f32>(0.0);
  if (hue < 60.0) {
    rgb = vec3<f32>(c, x, 0.0);
  } else if (hue < 120.0) {
    rgb = vec3<f32>(x, c, 0.0);
  } else if (hue < 180.0) {
    rgb = vec3<f32>(0.0, c, x);
  } else if (hue < 240.0) {
    rgb = vec3<f32>(0.0, x, c);
  } else if (hue < 300.0) {
    rgb = vec3<f32>(x, 0.0, c);
  } else {
    rgb = vec3<f32>(c, 0.0, x);
  }
  return rgb + vec3<f32>(m);
}

fn beliefColor(b: vec2<f32>) -> vec3<f32> {
  let mag = length(b);
  let t = clamp(mag / 0.9, 0.0, 1.0);
  let ang = select(0.0, atan2(b.y, b.x), mag > 1e-6);
  let hue = ang * 57.2957795 + 195.0 + 360.0;
  let sat = 0.12 + 0.78 * t;
  let lig = 0.44 + 0.18 * t;
  return hsl2rgb(hue, sat, lig);
}
`;

const WGSL_RENDER_UNIFORMS = /* wgsl */ `
struct RenderUniforms {
  r0: vec4<f32>, // viewportW, viewportH, vpCx, vpCy (CSS px)
  r1: vec4<f32>, // worldScale (CSS px/world), dpr, arenaRadius, gridHalfExtent
  r2: vec4<f32>, // baseRadiusPx, agentCountF, terrainModeF, time
  r3: vec4<f32>, // padLeft, padTop, baseCx, baseCy (CSS px)
  r4: vec4<f32>, // fieldDimF, exactModeF, apexIdF, hierarchyAsymF
  r5: vec4<f32>, // patchState (0=off, 1=active, 2=selected), patchX, patchY, patchRadius
  r6: vec4<f32>, // patchBx, patchBy, arenaHalfX (0 = circular), arenaHalfY (0 = circular)
};
`;

// ---------------------------------------------------------------------------
// 9. Render Pass A: Fullscreen Mutable World Field + Spirit Realm Backdrop
// ---------------------------------------------------------------------------
export const RENDER_FIELD_WGSL = /* wgsl */ `
const FIELD_DIM: u32 = ${FIELD_DIM}u;
const RESOURCE_GRID_DIM: u32 = ${RESOURCE_GRID_DIM}u;
${WGSL_RENDER_UNIFORMS}
${WGSL_NEEDS_UNIFORMS}
${WGSL_COLOR_HELPERS}

@group(0) @binding(0) var<uniform> ren: RenderUniforms;
@group(0) @binding(1) var<storage, read> fieldState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> needs: NeedsUniforms;

${WGSL_NEEDS_GRID_READERS}

struct VsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_field(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0),
  );
  var vOut: VsOut;
  vOut.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  return vOut;
}

fn sampleFieldRender(uv: vec2<f32>, fDim: u32) -> vec4<f32> {
  let pos = uv * f32(fDim) - 0.5;
  let f = fract(pos);
  let x0 = u32(clamp(floor(pos.x), 0.0, f32(fDim - 1u)));
  let y0 = u32(clamp(floor(pos.y), 0.0, f32(fDim - 1u)));
  let x1 = min(x0 + 1u, fDim - 1u);
  let y1 = min(y0 + 1u, fDim - 1u);
  let c00 = fieldState[y0 * fDim + x0];
  let c10 = fieldState[y0 * fDim + x1];
  let c01 = fieldState[y1 * fDim + x0];
  let c11 = fieldState[y1 * fDim + x1];
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn moteHashU32(xIn: u32) -> u32 {
  var x = xIn;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = (x >> 16u) ^ x;
  return x;
}

fn moteHashF(cx: i32, cy: i32, salt: u32) -> f32 {
  let h = moteHashU32(
    bitcast<u32>(cx) * 374761393u +
    bitcast<u32>(cy) * 668265263u +
    salt * 1442695041u
  );
  return f32(h & 0x00ffffffu) / 16777216.0;
}

fn sdRoundedRect(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
  let q = abs(p) - b + vec2<f32>(r);
  return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_field(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dpr = max(ren.r1.y, 1.0);
  let sx = fragPos.x / dpr;
  let sy = fragPos.y / dpr;

  // Deep-indigo Spirit Realm radial backdrop
  let vw = max(ren.r0.x, 1.0);
  let vh = max(ren.r0.y, 1.0);
  let baseCx = ren.r3.z;
  let baseCy = ren.r3.w;
  let gradR = max(vw, vh) * 0.78;
  let dGrad = clamp(length(vec2<f32>(sx - baseCx, sy - (baseCy - 26.0))) / max(gradR, 1.0), 0.0, 1.0);
  let cCenter = vec3<f32>(0.090, 0.133, 0.290); // #17224a
  let cMid    = vec3<f32>(0.055, 0.082, 0.188); // #0e1530
  let cEdge   = vec3<f32>(0.027, 0.043, 0.094); // #070b18
  var col = select(
    mix(cMid, cEdge, clamp((dGrad - 0.48) / 0.52, 0.0, 1.0)),
    mix(cCenter, cMid, clamp(dGrad / 0.48, 0.0, 1.0)),
    dGrad < 0.48
  );

  // Subtle 44px micro-dot grid
  let gx = abs(((sx - baseCx) - 44.0 * floor((sx - baseCx) / 44.0)) - 22.0);
  let gy = abs(((sy - baseCy) - 44.0 * floor((sy - baseCy) / 44.0)) - 22.0);
  if (gx < 0.75 && gy < 0.75) {
    col = mix(col, vec3<f32>(0.647, 0.765, 1.0), 0.065);
  }

  // Procedural drifting bioluminescent micro-motes (O(1) tiled hash per pixel)
  if (sx >= ren.r3.x && sy >= ren.r3.y) {
    let time = ren.r2.w;
    let mxCell = i32(floor((sx - baseCx) / 140.0));
    let myCell = i32(floor((sy - baseCy) / 140.0));
    let h0 = moteHashF(mxCell, myCell, 1u);
    let h1 = moteHashF(mxCell, myCell, 2u);
    let h2 = moteHashF(mxCell, myCell, 3u);
    let h3 = moteHashF(mxCell, myCell, 4u);
    let h4 = moteHashF(mxCell, myCell, 5u);
    let h5 = moteHashF(mxCell, myCell, 6u);
    let h6 = moteHashF(mxCell, myCell, 7u);
    let mPosX = baseCx + f32(mxCell) * 140.0 + 20.0 + h0 * 100.0 + sin(time * 0.14 + h2 * 6.2831853) * 14.0;
    let mPosY = baseCy + f32(myCell) * 140.0 + 20.0 + h1 * 100.0 + cos(time * 0.11 + h3 * 6.2831853) * 11.0;
    let mRad = 0.9 + h4 * 0.9;
    let mAlpha = 0.04 + (0.5 + 0.5 * sin(time * 0.55 + h5 * 6.2831853)) * 0.07;
    let mDist = length(vec2<f32>(sx - mPosX, sy - mPosY));
    let mGlow = (1.0 - smoothstep(0.0, mRad + 1.2, mDist)) * mAlpha;
    let mCol = mix(vec3<f32>(0.78, 0.824, 0.996), vec3<f32>(0.647, 0.953, 0.988), step(0.8, h6));
    col = col + mCol * mGlow;
  }

  // Draw mutable spatial field, optional pocket/basin rings, and arena ring in space view
  if (ren.r2.z >= -0.5) {
    // Exact 1:1 world coordinate matching RealmCanvas toWorld()
    let worldScale = max(ren.r1.x, 1e-4);
    let wx = (sx - ren.r0.z) / worldScale;
    let wy = (sy - ren.r0.w) / worldScale;
    let arenaHalfX = ren.r6.z;
    let arenaHalfY = ren.r6.w;
    let isRect = arenaHalfX > 0.0 && arenaHalfY > 0.0;
    let rectCornerR = select(0.0, min(arenaHalfX, arenaHalfY) * 0.06, isRect);
    let rectSd = select(
      0.0,
      sdRoundedRect(vec2<f32>(wx, wy), vec2<f32>(arenaHalfX, arenaHalfY), rectCornerR),
      isRect
    );
    let insideArena = !isRect || rectSd <= 0.0;

    let halfExt = ren.r1.w;
    let uv = (vec2<f32>(wx, wy) + vec2<f32>(halfExt)) / max(2.0 * halfExt, 1e-4);
    if (insideArena && uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
      let fDim = u32(select(f32(FIELD_DIM), clamp(round(ren.r4.x), 8.0, f32(FIELD_DIM)), ren.r4.x > 0.5));
      let cell = sampleFieldRender(uv, fDim);
      let z = cell.xy;
      let lam = cell.z;
      let alpha = clamp(cell.w, 0.0, 1.0);
      let zMag = length(z);
      let fieldCol = beliefColor(z);
      let tint = clamp(0.03 + zMag * 0.14 + alpha * 0.24, 0.0, 0.42);
      col = mix(col, fieldCol, tint);

      let stub = clamp((lam - 0.7) / 2.0, 0.0, 1.0);
      col = mix(col, vec3<f32>(0.020, 0.031, 0.070), stub * 0.32);
    }

    // Optional dashed terrain pocket/basin rings when terrainMode == pockets_and_basins
    let arenaR = ren.r1.z;
    if (ren.r2.z > 0.5 && insideArena) {
      let sc = arenaR / 0.92;
      let p1 = vec2<f32>(-0.48 * sc, 0.36 * sc);
      let p2 = vec2<f32>(-0.48 * sc, -0.36 * sc);
      let b0 = vec2<f32>(0.42 * sc, 0.0);
      let dP1 = abs(length(vec2<f32>(wx, wy) - p1) - 0.42 * sc) * worldScale;
      let dP2 = abs(length(vec2<f32>(wx, wy) - p2) - 0.42 * sc) * worldScale;
      let dB0 = abs(length(vec2<f32>(wx, wy) - b0) - 0.44 * sc) * worldScale;
      let ang1 = atan2(wy - p1.y, wx - p1.x);
      let ang2 = atan2(wy - p2.y, wx - p2.x);
      let angB = atan2(wy - b0.y, wx - b0.x);
      let dash1 = step(0.0, sin(ang1 * 28.0));
      let dash2 = step(0.0, sin(ang2 * 28.0));
      let dashB = step(0.0, sin(angB * 28.0));
      let aP1 = (1.0 - smoothstep(0.5, 1.6, dP1)) * dash1 * 0.24;
      let aP2 = (1.0 - smoothstep(0.5, 1.6, dP2)) * dash2 * 0.24;
      let aB0 = (1.0 - smoothstep(0.5, 1.6, dB0)) * dashB * 0.24;
      col = mix(col, vec3<f32>(0.431, 0.906, 0.718), max(aP1, aP2));
      col = mix(col, vec3<f32>(0.973, 0.443, 0.443), aB0);
    }

    // Crisp antialiased arena boundary (circle or rounded rectangle)
    let rDist = select(
      abs(length(vec2<f32>(wx, wy)) - arenaR) * worldScale,
      abs(rectSd) * worldScale,
      isRect
    );
    let ringAlpha = 1.0 - smoothstep(0.4, 1.6, rDist);
    col = mix(col, vec3<f32>(0.580, 0.639, 0.722), ringAlpha * 0.24);

    // GPU Reality Evidence Patch
    if (ren.r5.x > 0.5) {
      let pPos = ren.r5.yz;
      let pRad = max(0.05, ren.r5.w);
      let pCol = beliefColor(ren.r6.xy);
      let dPatchW = length(vec2<f32>(wx, wy) - pPos);
      let dPatchPx = dPatchW * worldScale;

      let washR = max(170.0, pRad * worldScale * 2.2);
      let tWash = clamp(1.0 - dPatchPx / washR, 0.0, 1.0);
      col = col + mix(vec3<f32>(0.886, 0.910, 0.941) * 0.05, pCol * 0.14, tWash * tWash) * tWash;

      let ringD = abs(dPatchPx - pRad * worldScale);
      let pAng = atan2(wy - pPos.y, wx - pPos.x);
      let dash = step(0.0, sin(pAng * max(12.0, floor(pRad * worldScale * 0.38))));
      let isPatchSel = ren.r5.x > 1.5;
      let reachW = select(1.2, 1.8, isPatchSel);
      let reachA = (1.0 - smoothstep(0.0, reachW + 0.8, ringD)) * dash * select(0.52, 0.95, isPatchSel);
      let reachCol = select(vec3<f32>(0.886, 0.910, 0.941), vec3<f32>(1.0, 1.0, 1.0), isPatchSel);
      col = mix(col, reachCol, reachA);

      let orbA = 1.0 - smoothstep(8.0, 9.2, dPatchPx);
      let borderA = 1.0 - smoothstep(0.4, 1.8, abs(dPatchPx - 8.5));
      col = mix(col, pCol, orbA);
      col = mix(col, vec3<f32>(0.973, 0.980, 0.988), borderA);
    }

    // Opt-in Needs layer: dynamic NxN Resource Pixel Grid (emerald soft + amber stubborn)
    if (needs.header.x > 0.5 && insideArena) {
      let rDim = max(1u, u32(round(needs.header.y)));
      let rDimF = f32(rDim);
      let rHalfExt = max(0.25, needs.header.z);
      let spanInv = 1.0 / (2.0 * rHalfExt);
      let uCell = (wx + rHalfExt) * spanInv * rDimF;
      let vCell = (wy + rHalfExt) * spanInv * rDimF;
      if (uCell >= 0.0 && uCell < rDimF && vCell >= 0.0 && vCell < rDimF) {
        let gx = u32(floor(uCell));
        let gy = u32(floor(vCell));
        let cellIdx = gy * rDim + gx;
        let dVal = readNeedsDensity(cellIdx);
        if (abs(dVal) > 0.01) {
          let isStubborn = dVal < 0.0;
          let mag = clamp(abs(dVal), 0.0, 1.0);
          let yVal = clamp(readNeedsYield(cellIdx), 0.0, 1.0);
          let sCol = select(
            vec3<f32>(0.204, 0.827, 0.600),
            vec3<f32>(0.961, 0.620, 0.043),
            isStubborn
          );
          let fx = fract(uCell);
          let fy = fract(vCell);
          let edge = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy));
          let activeLift = select(1.0 + 0.25 * yVal, 0.45 + 0.75 * yVal, isStubborn);
          let alpha = clamp((0.18 + 0.68 * mag) * activeLift, 0.10, 0.90);
          let tileCol = mix(sCol, vec3<f32>(0.94, 0.99, 0.96), 0.22 * mag * yVal);
          let framedCol = select(tileCol, tileCol * 0.68, edge < 0.08);
          col = mix(col, framedCol, alpha);
        }
      }
    }
  }

  return vec4<f32>(col, 1.0);
}
`;

// ---------------------------------------------------------------------------
// 9b. Render Pass A.5: Line Edges & Motion Trails Underneath Minds
// ---------------------------------------------------------------------------
export const RENDER_EDGES_WGSL = /* wgsl */ `
${WGSL_RENDER_UNIFORMS}

struct EdgeVertex {
  pos: vec2<f32>,
  pad: vec2<f32>,
  color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ren: RenderUniforms;
@group(0) @binding(1) var<storage, read> edgeVerts: array<EdgeVertex>;

struct EdgeVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs_edges(@builtin(vertex_index) vid: u32) -> EdgeVsOut {
  let ev = edgeVerts[vid];
  let vw = max(ren.r0.x, 1.0);
  let vh = max(ren.r0.y, 1.0);
  let worldScale = max(ren.r1.x, 1e-4);
  let sx = ren.r0.z + ev.pos.x * worldScale;
  let sy = ren.r0.w + ev.pos.y * worldScale;
  let ndcX = (sx / vw) * 2.0 - 1.0;
  let ndcY = 1.0 - (sy / vh) * 2.0;

  var vOut: EdgeVsOut;
  vOut.pos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
  vOut.color = ev.color;
  return vOut;
}

fn sdRoundedRect(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
  let q = abs(p) - b + vec2<f32>(r);
  return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_edges(vIn: EdgeVsOut) -> @location(0) vec4<f32> {
  if (vIn.color.a <= 0.004) {
    discard;
  }
  return vIn.color;
}
`;

// ---------------------------------------------------------------------------
// 10. Render Pass B: Unified Morphing-Mind + Micro-LOD SDF Agent Shader
// ---------------------------------------------------------------------------
export const RENDER_AGENTS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_RENDER_UNIFORMS}
${WGSL_COLOR_HELPERS}

@group(0) @binding(0) var<uniform> ren: RenderUniforms;
@group(0) @binding(1) var<storage, read> agents: array<Agent>;
@group(0) @binding(2) var<storage, read> ringMeta: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) belief: vec2<f32>,
  @location(2) speech: vec2<f32>,
  @location(3) agentMeta: vec4<f32>,     // sigma2, emp, maskGap, gate
  @location(4) radiusPx: f32,
  @location(5) headingMorph: vec4<f32>,  // cosH, sinH, wingMorph, groupTag
  @location(6) ringInfo: vec4<f32>,      // strain, selApexBits, isCustom, isPinned
};

@vertex
fn vs_agents(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  var quad = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0),
  );

  let a = agents[iid];
  let q = quad[vid];

  let vw = max(ren.r0.x, 1.0);
  let vh = max(ren.r0.y, 1.0);
  let vpCx = ren.r0.z;
  let vpCy = ren.r0.w;
  let worldScale = max(ren.r1.x, 1e-4);

  let emp = clamp(a.stateTag.x, 0.0, 1.0);
  let agentTag = unpackGroupTag(a.stateTag.w);
  let agentVit = unpackVitality(a.stateTag.w);
  let isDead = agentVit <= ${wgslF32(NEEDS_DEAD_VITALITY_EPS)};
  let baseR = ren.r2.x;
  let vx = a.posVel.z;
  let vy = a.posVel.w;
  let speed = length(vec2<f32>(vx, vy));
  let invSp = select(1.0, 1.0 / speed, speed > 1e-4);
  let cosH = select(1.0, vx * invSp, speed > 1e-4);
  let sinH = select(0.0, vy * invSp, speed > 1e-4);

  // GPU mode passes geomExposure <= 1.0; external CPU mode passes 2.0/4.0/6.0 + morph
  let tagZ = a.stateTag.z;
  let renderVelScale = exp(0.55 * log(max(1.0, ren.r1.z)));
  let speedN = speed / renderVelScale;
  var wingMorph = smoothstep(0.05, 0.24, speedN);
  var corePx = baseR * (0.88 + 0.30 * emp);
  var ringOut = vec4<f32>(0.0, 0.0, -1.0, agentVit);
  if (tagZ > 1.5) {
    let rem = tagZ - 2.0;
    if (rem >= 3.5) {
      wingMorph = clamp(rem - 4.0, 0.0, 1.0);
      corePx = baseR * (12.5 / 9.4);
    } else if (rem >= 1.5) {
      wingMorph = clamp(rem - 2.0, 0.0, 1.0);
      corePx = baseR * (11.2 / 9.4);
    } else {
      wingMorph = clamp(rem, 0.0, 1.0);
      corePx = baseR;
    }
  } else if (ren.r4.y > 0.5) {
    let rm = ringMeta[iid];
    let metaBits = u32(round(max(0.0, rm.y)));
    let isSel = (metaBits & 1u) != 0u;
    let isApex = (ren.r4.w > 0.19) && (i32(iid) == i32(round(ren.r4.z)));
    if (isApex) {
      corePx = baseR * (12.5 / 9.4);
    } else if (isSel) {
      corePx = baseR * (11.2 / 9.4);
    } else {
      corePx = baseR * (0.94 + 0.16 * emp);
    }
    ringOut = vec4<f32>(rm.x, f32(metaBits | select(0u, 2u, isApex)), rm.z, agentVit);
  }

  let haloMult = select(2.08, 1.65, corePx < 2.6);
  let quadHalfPx = max(1.35, corePx * haloMult + 1.2);

  // Screen CSS pixel coordinates matching RealmCanvas toScreen()
  let cx = vpCx + a.posVel.x * worldScale;
  let cy = vpCy + a.posVel.y * worldScale;

  // Frustum cull offscreen or dead instances by collapsing degenerate quad
  let offscreen = isDead ||
                  (cx + quadHalfPx < 0.0) || (cx - quadHalfPx > vw) ||
                  (cy + quadHalfPx < 0.0) || (cy - quadHalfPx > vh);

  var vOut: VsOut;
  if (offscreen) {
    vOut.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
  } else {
    let px = cx + q.x * quadHalfPx;
    let py = cy + q.y * quadHalfPx;
    let ndcX = (px / vw) * 2.0 - 1.0;
    let ndcY = 1.0 - (py / vh) * 2.0;
    vOut.pos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
  }

  vOut.local = q * (quadHalfPx / max(corePx, 0.5));
  vOut.belief = a.beliefSpeech.xy;
  vOut.speech = a.beliefSpeech.zw;
  vOut.agentMeta = vec4<f32>(
    clamp(a.anchorMeta.z, 0.015, 0.9),
    emp,
    clamp(a.stateTag.y, 0.0, 1.0),
    sigmoid(a.anchorMeta.w)
  );
  vOut.radiusPx = corePx;
  vOut.headingMorph = vec4<f32>(cosH, sinH, wingMorph, agentTag);
  vOut.ringInfo = ringOut;
  return vOut;
}

fn segDistSq(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let denom = max(dot(ba, ba), 1e-8);
  let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
  let d = pa - ba * h;
  return dot(d, d);
}

// Signed distance to exact 12-vertex circle <-> winged-chevron mind silhouette
fn sdMorphMind(p: vec2<f32>, smoothM: f32) -> f32 {
  if (smoothM < 0.03) {
    return length(p) - 1.0;
  }
  let q = vec2<f32>(p.x, max(abs(p.y), 1e-5));
  var pts = array<vec2<f32>, 7>(
    mix(vec2<f32>( 1.0000000, 0.0000000), vec2<f32>( 1.30, 0.00), smoothM),
    mix(vec2<f32>( 0.8660254, 0.5000000), vec2<f32>( 0.62, 0.24), smoothM),
    mix(vec2<f32>( 0.5000000, 0.8660254), vec2<f32>(-0.12, 0.50), smoothM),
    mix(vec2<f32>( 0.0000000, 1.0000000), vec2<f32>(-0.86, 0.76), smoothM),
    mix(vec2<f32>(-0.5000000, 0.8660254), vec2<f32>(-0.62, 0.38), smoothM),
    mix(vec2<f32>(-0.8660254, 0.5000000), vec2<f32>(-0.46, 0.16), smoothM),
    mix(vec2<f32>(-1.0000000, 0.0000000), vec2<f32>(-0.36, 0.00), smoothM),
  );
  var d2: f32 = 1e6;
  var s: f32 = 1.0;
  for (var k: u32 = 0u; k < 6u; k = k + 1u) {
    let a = pts[k];
    let b = pts[k + 1u];
    d2 = min(d2, segDistSq(q, a, b));
    let cond = (a.y > q.y) != (b.y > q.y);
    if (cond) {
      let xCross = a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y);
      if (q.x < xCross) {
        s = -s;
      }
    }
  }
  return s * sqrt(d2);
}

fn sdRoundedRect(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
  let q = abs(p) - b + vec2<f32>(r);
  return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_agents(vIn: VsOut) -> @location(0) vec4<f32> {
  let d = length(vIn.local);
  let rPx = vIn.radiusPx;
  let aa = max(0.055, 1.15 / max(rPx, 0.8));

  let beliefCol = beliefColor(vIn.belief);
  let speechCol = beliefColor(vIn.speech);
  let sigma2 = vIn.agentMeta.x;
  let emp = vIn.agentMeta.y;
  let maskGap = vIn.agentMeta.z;
  let gate = vIn.agentMeta.w;

  // Micro-dot LOD when zoomed far out on 100k-1M crowds (maintains 80+ FPS)
  let vitFade = clamp(0.32 + 0.68 * clamp(vIn.ringInfo.w / 0.35, 0.0, 1.0), 0.32, 1.0);
  let detailT = clamp((rPx - 2.2) / 3.2, 0.0, 1.0);
  if (detailT < 0.02) {
    let softGlow = exp(-d * d * 1.9);
    let coreDot = 1.0 - smoothstep(0.65, 1.15, d);
    let densityFade = clamp(0.88 - 0.14 * log(max(ren.r2.y / 10000.0, 1.0)), 0.42, 0.92);
    let maskTint = mix(beliefCol, vec3<f32>(0.753, 0.518, 0.988), smoothstep(0.16, 0.48, maskGap) * 0.45);
    let col = mix(maskTint * (0.92 + 0.25 * emp), vec3<f32>(1.0), coreDot * 0.14) * vitFade;
    let alpha = clamp((coreDot * 0.88 + softGlow * 0.28 * (0.7 + 0.6 * emp)) * densityFade * vitFade, 0.0, 0.96);
    if (alpha < 0.015) { discard; }
    return vec4<f32>(col, alpha);
  }

  let cosH = vIn.headingMorph.x;
  let sinH = vIn.headingMorph.y;
  let m = clamp(vIn.headingMorph.z, 0.0, 1.0);
  let smoothM = m * m * (3.0 - 2.0 * m);
  let groupTag = vIn.headingMorph.w;

  // Rotate fragment local coordinate into agent heading frame (+X = forward)
  let p = vec2<f32>(
    vIn.local.x * cosH + vIn.local.y * sinH,
    -vIn.local.x * sinH + vIn.local.y * cosH,
  );
  let sd = sdMorphMind(p, smoothM);

  // Cumulative premultiplied-style composition matching drawMorphingMind
  var col = vec3<f32>(0.0);
  var alpha: f32 = 0.0;

  // 1. Two-ring bioluminescent optical halation
  let outerHaloA = (1.0 - smoothstep(1.95 - aa, 1.95 + aa, d)) * (0.11 + 0.05 * emp) * detailT;
  if (outerHaloA > 0.004) {
    col = speechCol;
    alpha = outerHaloA;
  }
  let innerHaloA = (1.0 - smoothstep(1.38 - aa, 1.38 + aa, d)) * 0.15 * detailT;
  if (innerHaloA > 0.004) {
    col = mix(col, beliefCol, clamp(innerHaloA / max(alpha + innerHaloA, 1e-4), 0.0, 1.0));
    alpha = max(alpha, innerHaloA);
  }

  // 2. Semantic rings (masking violet glow, uncertain dashed slate, outsider dashed teal-slate)
  let ang = atan2(vIn.local.y, vIn.local.x);
  if (maskGap > 0.16 && ren.r2.y <= 2500.0) {
    let mRing = (1.0 - smoothstep(0.0, 0.16 + aa, abs(d - 1.32))) * 0.85 * detailT;
    if (mRing > 0.005) {
      col = mix(col, vec3<f32>(0.753, 0.518, 0.988), clamp(mRing / max(alpha + mRing, 1e-4), 0.0, 1.0));
      alpha = max(alpha, mRing);
    }
  }
  if (sigma2 > 0.38 && ren.r2.y <= 2500.0) {
    let dash = step(0.0, sin(ang * 14.0));
    let uRing = (1.0 - smoothstep(0.0, 0.13 + aa, abs(d - 1.46))) * 0.72 * dash * detailT;
    if (uRing > 0.005) {
      col = mix(col, vec3<f32>(0.580, 0.639, 0.722), clamp(uRing / max(alpha + uRing, 1e-4), 0.0, 1.0));
      alpha = max(alpha, uRing);
    }
  }
  if (groupTag > 2.5 && ren.r2.y <= 2500.0) {
    let dashO = step(0.0, sin(ang * 10.0 + 0.5));
    let oRing = (1.0 - smoothstep(0.0, 0.15 + aa, abs(d - 1.56))) * 0.70 * dashO * detailT;
    if (oRing > 0.005) {
      col = mix(col, vec3<f32>(0.48, 0.78, 0.92), clamp(oRing / max(alpha + oRing, 1e-4), 0.0, 1.0));
      alpha = max(alpha, oRing);
    }
  }

  // GPU interactive & epistemic-strain rings in Exact-Dense mode (zero 2D canvas stroke overhead)
  if (ren.r4.y > 0.5) {
    let strain = vIn.ringInfo.x;
    let selApexBits = u32(round(max(0.0, vIn.ringInfo.y)));
    let isSel = (selApexBits & 1u) != 0u;
    let isApex = (selApexBits & 2u) != 0u;
    let isCustom = (selApexBits & 4u) != 0u;
    let isPinned = (selApexBits & 8u) != 0u;
    let vitality = vIn.ringInfo.z;
    let pulse = 0.5 + 0.5 * sin(ren.r2.w * 5.2);
    let rW = max(0.055, 0.85 / max(rPx, 2.5)) + aa * 0.6;

    // Optional Vitality gauge arc when Needs ON (clockwise from top, green >= 45%, amber < 45%)
    if (vitality >= 0.0 && ren.r2.y <= 2500.0) {
      let clockFrac = fract((ang + 1.5707963) / 6.2831853);
      let onArc = clockFrac <= clamp(vitality, 0.0, 1.0);
      let vBaseCol = select(
        vec3<f32>(0.961, 0.620, 0.043),
        vec3<f32>(0.204, 0.827, 0.600),
        vitality >= 0.45
      );
      let vRingCol = select(vec3<f32>(0.580, 0.639, 0.722), vBaseCol, onArc);
      let vRingAlpha = select(0.20, 0.88, onArc) * detailT;
      let vArc = (1.0 - smoothstep(0.0, rW * 1.15, abs(d - 1.24))) * vRingAlpha;
      if (vArc > 0.005) {
        col = mix(col, vRingCol, clamp(vArc / max(alpha + vArc, 1e-4), 0.0, 1.0));
        alpha = max(alpha, vArc);
      }
      if (vitality < 0.25) {
        let lowA = (1.0 - smoothstep(0.0, rW * 1.4, abs(d - 1.38))) * (0.32 + 0.36 * pulse) * detailT;
        if (lowA > 0.005) {
          col = mix(col, vec3<f32>(0.984, 0.443, 0.522), clamp(lowA / max(alpha + lowA, 1e-4), 0.0, 1.0));
          alpha = max(alpha, lowA);
        }
      }
    }

    if (isPinned) {
      let dashP = step(0.0, sin(ang * 12.0));
      let pRing = (1.0 - smoothstep(0.0, rW, abs(d - 1.68))) * (0.55 + 0.45 * pulse) * dashP * detailT;
      if (pRing > 0.005) {
        col = mix(col, vec3<f32>(0.984, 0.749, 0.141), clamp(pRing / max(alpha + pRing, 1e-4), 0.0, 1.0));
        alpha = max(alpha, pRing);
      }
    } else if (strain > 0.18) {
      let strongS = strain > 0.45;
      let sCol = select(vec3<f32>(0.984, 0.749, 0.141), vec3<f32>(0.984, 0.443, 0.522), strongS);
      let sBaseA = select(0.42 + 0.42 * pulse, 0.45 + 0.45 * pulse, strongS);
      let crowdScale = select(1.0, 0.55, ren.r2.y > 200.0);
      let dashS = step(0.0, sin(ang * 12.0));
      let sRing = (1.0 - smoothstep(0.0, rW, abs(d - 1.64))) * sBaseA * crowdScale * dashS * detailT;
      if (sRing > 0.005) {
        col = mix(col, sCol, clamp(sRing / max(alpha + sRing, 1e-4), 0.0, 1.0));
        alpha = max(alpha, sRing);
      }
    }
    if (isCustom) {
      let dashC = step(0.0, sin(ang * 16.0));
      let cRing = (1.0 - smoothstep(0.0, rW * 0.9, abs(d - 1.78))) * 0.80 * dashC * detailT;
      if (cRing > 0.005) {
        col = mix(col, vec3<f32>(0.220, 0.741, 0.973), clamp(cRing / max(alpha + cRing, 1e-4), 0.0, 1.0));
        alpha = max(alpha, cRing);
      }
    }
    if (isApex) {
      let aRing = (1.0 - smoothstep(0.0, rW * 1.15, abs(d - 1.40))) * 0.94 * detailT;
      if (aRing > 0.005) {
        col = mix(col, vec3<f32>(0.984, 0.749, 0.141), clamp(aRing / max(alpha + aRing, 1e-4), 0.0, 1.0));
        alpha = max(alpha, aRing);
      }
    }
    if (isSel) {
      let selRing = (1.0 - smoothstep(0.0, rW * 1.2, abs(d - 1.54))) * 0.95 * detailT;
      if (selRing > 0.005) {
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), clamp(selRing / max(alpha + selRing, 1e-4), 0.0, 1.0));
        alpha = max(alpha, selRing);
      }
    }
  }

  // 3. Morphed core fill (private belief) + enacted speech rim
  let pxW = select(2.3, 4.4, maskGap > 0.16);
  let rimBase = select(pxW / max(rPx, 3.0), (pxW * 0.68) / max(rPx, 3.0), smoothM > 0.25);
  let rimW = clamp(rimBase * detailT, 0.08, 0.42);
  let rimHalf = 0.5 * rimW;

  let bodyA = 1.0 - smoothstep(-aa, aa, sd - rimHalf);
  let rimA = 1.0 - smoothstep(-aa, aa, abs(sd) - rimHalf);

  if (bodyA > 0.004) {
    var coreC = beliefCol;
    // Cellular nucleus sheen (circle top-left sheen morphs to forward sheen on wings)
    let specCenterScreen = vIn.local - vec2<f32>(-0.24, -0.24);
    let specCenterWing = p - vec2<f32>(0.22 * smoothM, 0.0);
    let specDist = mix(length(specCenterScreen), length(specCenterWing), smoothM);
    let spec = (1.0 - smoothstep(0.10, 0.30, specDist)) * 0.30 * detailT;
    coreC = mix(coreC, vec3<f32>(1.0), spec);

    // Veiled sensory curtain when active gate is largely closed
    if (gate < 0.35 && smoothM < 0.25 && vIn.local.y > 0.12 && sd < -0.1) {
      let curtainA = (0.35 - gate) * 1.45 * (1.0 - smoothM * 4.0) * detailT;
      coreC = mix(coreC, vec3<f32>(0.059, 0.090, 0.165), clamp(curtainA, 0.0, 0.65));
    }

    col = mix(col, coreC, bodyA);
    alpha = max(alpha, bodyA * 0.95);
  }

  if (rimA > 0.004) {
    col = mix(col, speechCol, rimA * detailT);
    alpha = max(alpha, rimA * 0.99 * detailT);
  }

  if (alpha < 0.015) {
    discard;
  }
  return vec4<f32>(col, alpha);
}
`;

// ---------------------------------------------------------------------------
// 11. Render Pass C: Crisp WebGPU Bitmap `#id` Labels (0 DOM layers, 1 storage)
// ---------------------------------------------------------------------------
export const RENDER_LABELS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_RENDER_UNIFORMS}

struct LabelUniforms {
  header: vec4<u32>,              // labelCount, pad, pad, pad
  slots: array<vec4<u32>, ${MAX_GPU_LABELS}>, // agentId, isApex, pad, pad
};

@group(0) @binding(0) var<uniform> ren: RenderUniforms;
@group(0) @binding(1) var<storage, read> agents: array<Agent>;
@group(0) @binding(2) var<uniform> labels: LabelUniforms;

struct LabelVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uvPx: vec2<f32>,
  @location(1) @interpolate(flat) info: vec4<u32>, // agentId, nDigits, isApex, pad
};

@vertex
fn vs_labels(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> LabelVsOut {
  var corners = array<vec2<f32>, 4>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
  );

  var out: LabelVsOut;
  let labelCount = min(labels.header.x, ${MAX_GPU_LABELS}u);
  let totalAgents = u32(max(ren.r2.y, 0.0));
  if (iid >= labelCount) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uvPx = vec2<f32>(0.0, 0.0);
    out.info = vec4<u32>(0u, 1u, 0u, 0u);
    return out;
  }

  let slot = labels.slots[iid];
  let agentId = slot.x;
  let isApex = slot.y != 0u;
  if (agentId >= totalAgents) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uvPx = vec2<f32>(0.0, 0.0);
    out.info = vec4<u32>(0u, 1u, 0u, 0u);
    return out;
  }

  let a = agents[agentId];
  let vw = max(ren.r0.x, 1.0);
  let vh = max(ren.r0.y, 1.0);
  let vpCx = ren.r0.z;
  let vpCy = ren.r0.w;
  let worldScale = max(ren.r1.x, 1e-4);

  let cx = vpCx + a.posVel.x * worldScale;
  let cy = vpCy + a.posVel.y * worldScale;
  let baseR = ren.r2.x;
  let corePx = baseR * select(11.2 / 9.4, 12.5 / 9.4, isApex);

  var nDigits: u32 = 1u;
  if (agentId >= 1000u) {
    nDigits = 4u;
  } else if (agentId >= 100u) {
    nDigits = 3u;
  } else if (agentId >= 10u) {
    nDigits = 2u;
  }

  let charStep = 6.2;
  let quadW = f32(1u + nDigits) * charStep + 3.0;
  let quadH = 11.0;
  let leftPx = cx - quadW * 0.5;
  let topPx = cy + corePx + 4.5;

  let uv = corners[vid] * vec2<f32>(quadW, quadH);
  let sx = leftPx + uv.x;
  let sy = topPx + uv.y;
  let ndcX = (sx / vw) * 2.0 - 1.0;
  let ndcY = 1.0 - (sy / vh) * 2.0;

  out.pos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
  out.uvPx = uv;
  out.info = vec4<u32>(agentId, nDigits, select(0u, 1u, isApex), 0u);
  return out;
}

// 5x7 monospace bitmap font: .x = rows 0..3 (5 bits/row), .y = rows 4..6 (5 bits/row), bit (4 - col)
fn glyphMask5x7(ch: u32) -> vec2<u32> {
  switch (ch) {
    case 0u: { return vec2<u32>(14u | (17u << 5u) | (19u << 10u) | (21u << 15u), 25u | (17u << 5u) | (14u << 10u)); }
    case 1u: { return vec2<u32>(4u  | (12u << 5u) | (4u  << 10u) | (4u  << 15u), 4u  | (4u  << 5u) | (14u << 10u)); }
    case 2u: { return vec2<u32>(14u | (17u << 5u) | (1u  << 10u) | (6u  << 15u), 8u  | (16u << 5u) | (31u << 10u)); }
    case 3u: { return vec2<u32>(14u | (17u << 5u) | (1u  << 10u) | (6u  << 15u), 1u  | (17u << 5u) | (14u << 10u)); }
    case 4u: { return vec2<u32>(2u  | (6u  << 5u) | (10u << 10u) | (18u << 15u), 31u | (2u  << 5u) | (2u  << 10u)); }
    case 5u: { return vec2<u32>(31u | (16u << 5u) | (30u << 10u) | (1u  << 15u), 1u  | (17u << 5u) | (14u << 10u)); }
    case 6u: { return vec2<u32>(6u  | (8u  << 5u) | (16u << 10u) | (30u << 15u), 17u | (17u << 5u) | (14u << 10u)); }
    case 7u: { return vec2<u32>(31u | (1u  << 5u) | (2u  << 10u) | (4u  << 15u), 8u  | (8u  << 5u) | (8u  << 10u)); }
    case 8u: { return vec2<u32>(14u | (17u << 5u) | (17u << 10u) | (14u << 15u), 17u | (17u << 5u) | (14u << 10u)); }
    case 9u: { return vec2<u32>(14u | (17u << 5u) | (17u << 10u) | (15u << 15u), 1u  | (2u  << 5u) | (12u << 10u)); }
    case 10u: { return vec2<u32>(10u | (10u << 5u) | (31u << 10u) | (10u << 15u), 31u | (10u << 5u) | (10u << 10u)); }
    default: { return vec2<u32>(0u, 0u); }
  }
}

fn pow10u(exp: u32) -> u32 {
  switch (exp) {
    case 0u: { return 1u; }
    case 1u: { return 10u; }
    case 2u: { return 100u; }
    case 3u: { return 1000u; }
    default: { return 10000u; }
  }
}

fn sampleLabelBit(px: f32, py: f32, agentId: u32, nDigits: u32) -> f32 {
  let ly = py - 2.0;
  let lx = px - 2.0;
  if (lx < 0.0 || ly < 0.0 || ly >= 7.0) {
    return 0.0;
  }
  let cIdx = i32(floor(lx / 6.2));
  if (cIdx < 0 || cIdx >= i32(1u + nDigits)) {
    return 0.0;
  }
  let localX = lx - f32(cIdx) * 6.2;
  if (localX < 0.0 || localX >= 5.0) {
    return 0.0;
  }
  let gx = u32(floor(localX));
  let gy = u32(floor(ly));
  var ch: u32 = 10u;
  if (cIdx > 0) {
    let dExp = nDigits - u32(cIdx);
    ch = (agentId / pow10u(dExp)) % 10u;
  }
  let mask = glyphMask5x7(ch);
  let bitPos = select((gy - 4u) * 5u + (4u - gx), gy * 5u + (4u - gx), gy < 4u);
  let word = select(mask.y, mask.x, gy < 4u);
  return select(0.0, 1.0, ((word >> bitPos) & 1u) != 0u);
}

fn sdRoundedRect(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
  let q = abs(p) - b + vec2<f32>(r);
  return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_labels(in: LabelVsOut) -> @location(0) vec4<f32> {
  let id = in.info.x;
  let nDigits = in.info.y;
  let fg = sampleLabelBit(in.uvPx.x, in.uvPx.y, id, nDigits);
  if (fg > 0.5) {
    let a = 0.92;
    return vec4<f32>(0.945 * a, 0.961 * a, 0.976 * a, a);
  }
  let bg = max(
    max(
      sampleLabelBit(in.uvPx.x - 1.0, in.uvPx.y, id, nDigits),
      sampleLabelBit(in.uvPx.x + 1.0, in.uvPx.y, id, nDigits),
    ),
    max(
      sampleLabelBit(in.uvPx.x, in.uvPx.y - 1.0, id, nDigits),
      sampleLabelBit(in.uvPx.x, in.uvPx.y + 1.0, id, nDigits),
    ),
  );
  if (bg <= 0.5) {
    discard;
  }
  let aBg = 0.72;
  return vec4<f32>(0.008 * aBg, 0.016 * aBg, 0.047 * aBg, aBg);
}
`;

export const LEVEL1C_WGSL_SHADERS = {
  clearHash: CLEAR_HASH_WGSL,
  countSplat: COUNT_SPLAT_WGSL,
  splatNeeds: SPLAT_NEEDS_WGSL,
  stepResourceGrid: STEP_RESOURCE_GRID_WGSL,
  prefixSumLocal: PREFIX_SUM_LOCAL_WGSL,
  prefixSumBlocks: PREFIX_SUM_BLOCKS_WGSL,
  prefixSumAdd: PREFIX_SUM_ADD_WGSL,
  scatterSort: SCATTER_SORT_WGSL,
  stepWorldField: STEP_WORLD_FIELD_WGSL,
  stepAgents: STEP_AGENTS_WGSL,
  extractSubsample: EXTRACT_SUBSAMPLE_WGSL,
  renderField: RENDER_FIELD_WGSL,
  renderEdges: RENDER_EDGES_WGSL,
  renderAgents: RENDER_AGENTS_WGSL,
  renderLabels: RENDER_LABELS_WGSL,
} as const;
