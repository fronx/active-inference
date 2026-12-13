/**
 * Exact-Dense WebGPU WGSL Compute Shaders for Spirit Realm Level 1c
 * (`src/gpu/exactDenseShaders.ts`).
 *
 * Designed for 1:1 mathematical parity with `level1cModel.ts` (`N = 24 .. 1280` agents)
 * completely on the GPU, staying strictly within WebGPU's baseline
 * `maxStorageBuffersPerShaderStage = 8` limit:
 *   0a-0d. `DENSE_HASH_{CLEAR,COUNT,SCAN,SCATTER}_WGSL` — Non-reordering 10x10 GPU spatial hash (`N > 160`).
 *   1. `DENSE_PREPASS_WGSL`       — (5 storage) Exact 8-ray horizon transmittance + `sumKW` + `totalBeliefPrec` + `vPref` + `baseC`.
 *   2. `DENSE_SPLAT_FIELD_WGSL`   — (5 storage) Exact `16x16` / `32x32` Gaussian field splat (`fieldState.w = cSum`) + `evalLambda` + `envBaseline`.
 *   3. `DENSE_STEP_AGENTS_WGSL`   — (8 storage) Full 1:1 VFE gradient descent + `N x N` trust logit relaxation (or sparse delta for `N > 160`) + Laplace `sigma2` + telemetry.
 *   3b. `DENSE_SCATTER_ELL_WGSL`  — (2 storage) Sparse `ell` delta scatter into `ellABuf` (`N > 160`).
 *   4. `DENSE_ADVANCE_FIELD_WGSL` — (2 storage) Exponential-Euler field relaxation + Paint World brush + restores `fieldState.w = alpha`.
 *   5. `DENSE_BUILD_EDGES_WGSL`   — (7 storage) Trail ring-buffer update + GPU-side peer/branch edges + motion trail `EdgeVertex` builder.
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

import { assertAllTermsHandled } from "../../../packages/aif-ts/src/dsl/energy.js";
import {
  decomposeDomainTerm,
  emitClosedFormBlock,
  emitDomainLoopBlock,
  extractAggSummand,
  extractLetBinding,
  extractLetBody,
  findAggBody,
  unwrapLet,
} from "../../../packages/aif-ts/src/math/compileExpr.js";
import { bin } from "../../../packages/aif-ts/src/math/expr.js";
import { LEVEL1C_TERMS } from "../models/level1cModel.js";
import { SIM_UNIFORM_WGSL, WGSL_LEVEL1C_CONSTANTS } from "./simUniforms.js";
import {
  AGENT_STRIDE_BYTES,
  FIELD_CELLS,
  FIELD_DIM,
  SIM_FLAG_CLEAR_GROUPS,
  SIM_FLAG_COMM_CUT,
  SIM_FLAG_ENV_SMOOTH,
  SIM_FLAG_ERRORS_ON,
  SIM_FLAG_EVENT_EXPOSE,
  SIM_FLAG_EVENT_WEDGE,
  SIM_FLAG_LOOP_ENABLED,
  SIM_FLAG_NEEDS_ENABLED,
  SIM_FLAG_PAINT_ACTIVE,
  SIM_FLAG_PATCH_ACTIVE,
  SIM_FLAG_RECORD_TRAIL,
  WGSL_COLOR_HELPERS,
  WGSL_COMMON_STRUCTS,
  WGSL_NEEDS_UNIFORMS,
} from "./level1cShaders.js";

export { AGENT_STRIDE_BYTES, FIELD_CELLS, FIELD_DIM };

export const MAX_EXACT_AGENTS = 1280;
export const DENSE_WG_SIZE = 64;
export const OVERRIDE_UNSET = -999999.0;

/** Per-agent override struct (`4 x vec4<f32>` = 64 bytes). */
export const EXACT_OVERRIDE_FLOATS = 16;
export const EXACT_OVERRIDE_BYTES = 64;

/** Per-agent prepass struct (`2 x vec4<f32>` = 32 bytes). */
export const EXACT_PRE_FLOATS = 8;
export const EXACT_PRE_BYTES = 32;

/** Top-4 peer slots folded into `AgentTelem.t4` / `t5`. */
export const EXACT_TOP_PEERS = 4;

/** Per-agent telemetry struct (`6 x vec4<f32>` = 96 bytes, including top-4 peer slots in `t4..t5`). */
export const EXACT_TELEM_FLOATS = 24;
export const EXACT_TELEM_BYTES = 96;

/** Motion trail ring buffer (`1` header vec2 + `18` coordinate vec2s = 19 vec2s per agent). */
export const EXACT_TRAIL_LEN = 18;
export const EXACT_TRAIL_STRIDE_VEC2 = EXACT_TRAIL_LEN + 1;

/** Edge + trail line segments emitted per agent (`7` peer/branch + `17` trail = 24 segs = 48 vertices). */
export const EXACT_EDGE_SEGS_PER_AGENT = 24;

/** Compact edge + trail line segments emitted per agent for `N > 160` (`1` parent + `2` peer + `6` trail + `1` spare = 10 segs). */
export const EXACT_LARGE_EDGE_SEGS_PER_AGENT = 10;

/** Non-reordering GPU spatial hash constants for `N > 160` (`10 x 10 = 100` cells, 128-slot Blelloch scan). */
export const EXACT_HASH_DIM = 10;
export const EXACT_HASH_SLOTS = 128;
export const EXACT_HASH_META_U32S = 512;
export const EXACT_HASH_BUF_U32S = EXACT_HASH_META_U32S + MAX_EXACT_AGENTS;

/** Unified `preTelem` (`array<vec4<f32>>`) region layout constants. */
export const EXACT_PRETELEM_PRE_OFFSET_VEC4 = 0;
export const EXACT_PRETELEM_VEC4S_PRE = 2;
export const EXACT_PRETELEM_VEC4S_TELEM = 6;

/** Sparse `ell` delta buffer stride (`count, pad, (j, nextEll) x EXACT_ELL_MAX_UPDATES`). */
export const EXACT_ELL_MAX_UPDATES = 96;
export const EXACT_ELL_DELTA_STRIDE_FLOATS = 2 + EXACT_ELL_MAX_UPDATES * 2;

const WGSL_EXACT_STRUCTS = /* wgsl */ `
const EXACT_HASH_DIM: u32 = ${EXACT_HASH_DIM}u;
const EXACT_HASH_SLOTS: u32 = ${EXACT_HASH_SLOTS}u;
const EXACT_HASH_META_U32S: u32 = ${EXACT_HASH_META_U32S}u;
const EXACT_ELL_MAX_UPDATES: u32 = ${EXACT_ELL_MAX_UPDATES}u;
const EXACT_ELL_DELTA_STRIDE_FLOATS: u32 = ${EXACT_ELL_DELTA_STRIDE_FLOATS}u;

struct AgentOverride {
  ov0: vec4<f32>, // piBms, c0, eOut, sigmaSoc2
  ov1: vec4<f32>, // igWeight, piConformity, piAuth, piSelf
  ov2: vec4<f32>, // g0, ePref, pinnedSigma2, flagsF32
  ov3: vec4<f32>, // pinnedBx, pinnedBy, pad, pad
};

struct AgentPre {
  p0: vec4<f32>, // geomExp, dGeomExpDx, dGeomExpDy, totalBeliefPrec
  p1: vec4<f32>, // vPref, actionAim, baseC, sumKW
};

struct AgentTelem {
  t0: vec4<f32>, // worldResp, socialResp, freeEnergy, totalBeliefPrec
  t1: vec4<f32>, // worldErr, inTrust, outTrust, parentIdF32
  t2: vec4<f32>, // localWorldBx, localWorldBy, parentW, parentEffW
  t3: vec4<f32>, // netFx, netFy, xiPeers, xiWorld
  t4: vec4<f32>, // peer0IdF32, peer0W, peer1IdF32, peer1W
  t5: vec4<f32>, // peer2IdF32, peer2W, peer3IdF32, peer3W
};

struct ExactParams {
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

fn exactHashCoords(x: f32, y: f32, halfExt: f32) -> vec2<u32> {
  let invSpan = 1.0 / max(2.0 * halfExt, 1e-4);
  let u = clamp((x + halfExt) * invSpan, 0.0, 0.999999);
  let v = clamp((y + halfExt) * invSpan, 0.0, 0.999999);
  let cx = min(u32(floor(u * f32(EXACT_HASH_DIM))), EXACT_HASH_DIM - 1u);
  let cy = min(u32(floor(v * f32(EXACT_HASH_DIM))), EXACT_HASH_DIM - 1u);
  return vec2<u32>(cx, cy);
}

fn exactHashIndex(x: f32, y: f32, halfExt: f32) -> u32 {
  let c = exactHashCoords(x, y, halfExt);
  return c.y * EXACT_HASH_DIM + c.x;
}

fn pickParam(ovVal: f32, simVal: f32) -> f32 {
  return select(ovVal, simVal, ovVal < -500000.0);
}

fn resolveExactParams(ov: AgentOverride, sim: SimUniforms) -> ExactParams {
  return ExactParams(
    pickParam(ov.ov0.x, sim.f2.x),
    pickParam(ov.ov0.y, sim.f2.y),
    pickParam(ov.ov0.z, sim.f2.z),
    max(1e-4, pickParam(ov.ov0.w, sim.f2.w)),
    pickParam(ov.ov1.x, sim.f3.x),
    pickParam(ov.ov1.y, sim.f3.y),
    max(0.0, pickParam(ov.ov1.z, sim.f3.z)),
    pickParam(ov.ov1.w, sim.f3.w),
    clamp(pickParam(ov.ov2.x, sim.f8.x), 0.04, 0.96),
    pickParam(ov.ov2.y, sim.f7.z),
  );
}
`;

// ---------------------------------------------------------------------------
// 0a-0d. Non-Reordering GPU Spatial Hash Passes (for N > 160)
// ---------------------------------------------------------------------------
export const DENSE_HASH_CLEAR_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> hashBuf: array<atomic<u32>>;

@compute @workgroup_size(${EXACT_HASH_SLOTS})
fn dense_hash_clear(@builtin(local_invocation_id) lid: vec3<u32>) {
  let base = lid.x * 4u;
  atomicStore(&hashBuf[base], 0u);
  atomicStore(&hashBuf[base + 1u], 0u);
  atomicStore(&hashBuf[base + 2u], 0u);
  atomicStore(&hashBuf[base + 3u], 0u);
}
`;

export const DENSE_HASH_COUNT_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> hashBuf: array<atomic<u32>>;

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_hash_count(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= sim.u0.x) {
    return;
  }
  let a = agentsIn[i];
  let c = exactHashIndex(a.posVel.x, a.posVel.y, sim.f0.w);
  atomicAdd(&hashBuf[c], 1u);
}
`;

export const DENSE_HASH_SCAN_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> hashBuf: array<u32>;

var<workgroup> temp: array<u32, ${EXACT_HASH_SLOTS}>;

@compute @workgroup_size(${EXACT_HASH_SLOTS})
fn dense_hash_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let cnt = hashBuf[tid];
  temp[tid] = cnt;

  var offset: u32 = 1u;
  for (var d: u32 = ${EXACT_HASH_SLOTS / 2}u; d > 0u; d = d >> 1u) {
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
    temp[${EXACT_HASH_SLOTS - 1}u] = 0u;
  }

  for (var d: u32 = 1u; d < ${EXACT_HASH_SLOTS}u; d = d << 1u) {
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
  let start = temp[tid];
  hashBuf[${EXACT_HASH_SLOTS}u + tid] = start;
  hashBuf[${EXACT_HASH_SLOTS * 2}u + tid] = start + cnt;
  hashBuf[${EXACT_HASH_SLOTS * 3}u + tid] = start;
}
`;

export const DENSE_HASH_SCATTER_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> hashBuf: array<atomic<u32>>;

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= sim.u0.x) {
    return;
  }
  let a = agentsIn[i];
  let c = exactHashIndex(a.posVel.x, a.posVel.y, sim.f0.w);
  let dst = atomicAdd(&hashBuf[${EXACT_HASH_SLOTS * 3}u + c], 1u);
  atomicStore(&hashBuf[${EXACT_HASH_META_U32S}u + dst], i);
}
`;

export const DENSE_SCATTER_ELL_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> ellDelta: array<f32>;
@group(0) @binding(2) var<storage, read_write> ellMain: array<f32>;

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_scatter_ell(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }
  let ellStride = max(1u, (sim.u0.w >> 16u) & 0xffffu);
  let deltaBase = i * EXACT_ELL_DELTA_STRIDE_FLOATS;
  let rawN = u32(max(0.0, round(ellDelta[deltaBase])));
  let nUp = min(rawN, EXACT_ELL_MAX_UPDATES);
  let rowOff = i * ellStride;
  for (var k: u32 = 0u; k < nUp; k = k + 1u) {
    let pairOff = deltaBase + 2u + k * 2u;
    let j = u32(max(0.0, round(ellDelta[pairOff])));
    if (j < count && j != i) {
      ellMain[rowOff + j] = ellDelta[pairOff + 1u];
    }
  }
}
`;

// ---------------------------------------------------------------------------
// 1. Exact-Dense Prepass: 8-Ray Horizon Transmittance & Precision Setup (5 storage)
// ---------------------------------------------------------------------------
/** Auto-derived WGSL inner 8-ray occlusion summand for `DENSE_PREPASS_WGSL`. */
const EXACT_DENSE_OCC_RAY_WGSL = [
  "      // Auto-derived from LEVEL1C_TERMS.world_likelihood (occPeers)",
  "      var dTauDK: f32 = 0.0;",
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
    energyTarget: "(*acc).tauRay[m]",
    gradTargets: { dx: "(*acc).dTauDx[m]", dy: "(*acc).dTauDy[m]", K_occ: "dTauDK" },
    guard: "-(dx * ux + dy * uy) > 0.0",
    context: "exactDenseShaders.ts :: world_likelihood (occPeers)",
    indent: "      ",
    tempPrefix: "_oc",
  }),
  "      (*acc).dTauDx[m] = (*acc).dTauDx[m] + dTauDK * dKOccDx;",
  "      (*acc).dTauDy[m] = (*acc).dTauDy[m] + dTauDK * dKOccDy;",
].join("\n");

export const DENSE_PREPASS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

${WGSL_LEVEL1C_CONSTANTS}

var<private> RAY_UX: array<f32, 8> = array<f32, 8>(
  1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678
);
var<private> RAY_UY: array<f32, 8> = array<f32, 8>(
  0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678
);

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read> ellIn: array<f32>;
@group(0) @binding(3) var<storage, read> overrides: array<AgentOverride>;
@group(0) @binding(4) var<storage, read_write> preTelem: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> hashBuf: array<u32>;

struct PreAccum {
  tauRay: array<f32, 8>,
  dTauDx: array<f32, 8>,
  dTauDy: array<f32, 8>,
  sumKW: f32,
  nearPeers: u32,
};

fn writePre(idx: u32, pre: AgentPre) {
  let base = idx * ${EXACT_PRETELEM_VEC4S_PRE}u;
  preTelem[base] = pre.p0;
  preTelem[base + 1u] = pre.p1;
}

fn evalPrepassPeer(
  j: u32,
  x: f32,
  y: f32,
  rowOff: u32,
  commCut: bool,
  occCut2: f32,
  invRw2: f32,
  inv2rw2: f32,
  senseCut2: f32,
  inv2Rs2: f32,
  acc: ptr<function, PreAccum>,
) {
  let b = agentsIn[j];
  let dx = x - b.posVel.x;
  let dy = y - b.posVel.y;
  let d2 = dx * dx + dy * dy;

  if (d2 < occCut2) {
    let kOcc = exp(-clamp(d2 * inv2rw2, 0.0, 30.0));
    let dKOccDx = -invRw2 * kOcc * dx;
    let dKOccDy = -invRw2 * kOcc * dy;

    for (var m: u32 = 0u; m < 8u; m = m + 1u) {
      let ux = RAY_UX[m];
      let uy = RAY_UY[m];
${EXACT_DENSE_OCC_RAY_WGSL}
    }
  }

  if (!commCut && d2 < senseCut2) {
    let K = exp(-clamp(d2 * inv2Rs2, 0.0, 30.0));
    if (K > 0.005) {
      (*acc).nearPeers = (*acc).nearPeers + 1u;
    }
    let w = clamp(sigmoid(ellIn[rowOff + j]), 1e-7, 1.0 - 1e-7);
    (*acc).sumKW = (*acc).sumKW + K * w;
  }
}

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_prepass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }

  let ellStride = max(1u, (sim.u0.w >> 16u) & 0xffffu);
  let commCut = (sim.u0.z & ${SIM_FLAG_COMM_CUT}u) != 0u;

  let a = agentsIn[i];
  let ov = overrides[i];
  let ap = resolveExactParams(ov, sim);

  let x = a.posVel.x;
  let y = a.posVel.y;
  var sigma2 = clamp(a.anchorMeta.z, MIN_SIG2, MAX_SIG2);
  if (ov.ov2.z > 0.0) {
    sigma2 = clamp(ov.ov2.z, MIN_SIG2, MAX_SIG2);
  }
  let gateLogit = clamp(a.anchorMeta.w, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
  let gate = clamp(sigmoid(gateLogit), 1e-7, 1.0 - 1e-7);

  let senseR = max(1e-4, sim.f1.x);
  let inv2Rs2 = 0.5 / (senseR * senseR);
  let senseCut2 = 16.0 * senseR * senseR;
  let worldR = max(1e-4, sim.f1.w);
  let invRw2 = 1.0 / (worldR * worldR);
  let inv2rw2 = 0.5 * invRw2;
  let occCut2 = 16.0 * worldR * worldR;
  let velScale = max(0.5, sim.f9.w);

  var acc: PreAccum;
  for (var m: u32 = 0u; m < 8u; m = m + 1u) {
    acc.tauRay[m] = 0.0;
    acc.dTauDx[m] = 0.0;
    acc.dTauDy[m] = 0.0;
  }
  acc.sumKW = 0.0;
  acc.nearPeers = 0u;
  let rowOff = i * ellStride;

  if (count <= 160u) {
    for (var j: u32 = 0u; j < count; j = j + 1u) {
      if (j == i) {
        continue;
      }
      evalPrepassPeer(
        j, x, y, rowOff, commCut, occCut2, invRw2, inv2rw2, senseCut2, inv2Rs2, &acc,
      );
    }
  } else {
    let myCell = exactHashCoords(x, y, sim.f0.w);
    let cxI = i32(myCell.x);
    let cyI = i32(myCell.y);
    let dimI = i32(EXACT_HASH_DIM);
    for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
      let ny = cyI + dyCell;
      if (ny < 0 || ny >= dimI) { continue; }
      for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
        let nx = cxI + dxCell;
        if (nx < 0 || nx >= dimI) { continue; }
        let nc = u32(ny) * EXACT_HASH_DIM + u32(nx);
        let cStart = hashBuf[${EXACT_HASH_SLOTS}u + nc];
        let cEnd = hashBuf[${EXACT_HASH_SLOTS * 2}u + nc];
        for (var slot: u32 = cStart; slot < cEnd; slot = slot + 1u) {
          let j = hashBuf[${EXACT_HASH_META_U32S}u + slot];
          if (j == i) { continue; }
          evalPrepassPeer(
            j, x, y, rowOff, commCut, occCut2, invRw2, inv2rw2, senseCut2, inv2Rs2, &acc,
          );
        }
      }
    }
  }

  var geomExpSum: f32 = 0.0;
  var dGeomDxSum: f32 = 0.0;
  var dGeomDySum: f32 = 0.0;
  for (var m: u32 = 0u; m < 8u; m = m + 1u) {
    let tm = exp(-clamp(BETA_OCC * acc.tauRay[m], 0.0, 20.0));
    geomExpSum = geomExpSum + tm;
    let dTm = -BETA_OCC * tm;
    dGeomDxSum = dGeomDxSum + dTm * acc.dTauDx[m];
    dGeomDySum = dGeomDySum + dTm * acc.dTauDy[m];
  }
  let geomExp = geomExpSum * 0.125;
  let dGeomExpDx = dGeomDxSum * 0.125;
  let dGeomExpDy = dGeomDySum * 0.125;

  let socialNorm = select(1.0, min(1.0, 14.0 / max(1.0, f32(acc.nearPeers))), count > 150u);
  let effSumKW = acc.sumKW * socialNorm;
  let effExposure = geomExp * gate;

  let piWorld = sim.f4.w;
  let etaW = sim.f5.x;
  let actionAim = 1.0 / (1.0 + sigma2 / SIGMA_REF2);
  let totalBeliefPrec = max(1e-4, ap.piSelf + piWorld * effExposure + (ap.piBms * INV_Z0) * effSumKW);
  let speechPrec = ap.piAuth + (ap.piConformity * INV_Z0) * effSumKW;
  let authJacobian = select(1.0, ap.piAuth / speechPrec, speechPrec > 1e-8);
  let vPref = sim.f8.z * velScale * actionAim * authJacobian;
  let baseC = etaW * actionAim * effExposure;

  writePre(
    i,
    AgentPre(
      vec4<f32>(geomExp, dGeomExpDx, dGeomExpDy, totalBeliefPrec),
      vec4<f32>(vPref, actionAim, baseC, acc.sumKW),
    ),
  );
}
`;

// ---------------------------------------------------------------------------
// 2. Exact-Dense Field Splat + Terrain Lambda & Env Baseline (5 storage)
// ---------------------------------------------------------------------------
export const DENSE_SPLAT_FIELD_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read> preTelem: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> fieldState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fieldWork: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> hashBuf: array<u32>;

struct SplatAccum {
  cSum: f32,
  sX: f32,
  sY: f32,
};

fn readPre(idx: u32) -> AgentPre {
  let base = idx * ${EXACT_PRETELEM_VEC4S_PRE}u;
  return AgentPre(preTelem[base], preTelem[base + 1u]);
}

fn evalSplatPeer(
  j: u32,
  cx: f32,
  cy: f32,
  splatCut2: f32,
  inv2rw2: f32,
  acc: ptr<function, SplatAccum>,
) {
  let baseCj = readPre(j).p1.z;
  if (baseCj <= 1e-12) {
    return;
  }
  let aj = agentsIn[j];
  let dx = aj.posVel.x - cx;
  let dy = aj.posVel.y - cy;
  let d2 = dx * dx + dy * dy;
  if (d2 >= splatCut2) {
    return;
  }
  let ckg = baseCj * exp(-clamp(d2 * inv2rw2, 0.0, 30.0));
  (*acc).cSum = (*acc).cSum + ckg;
  (*acc).sX = (*acc).sX + ckg * aj.beliefSpeech.z;
  (*acc).sY = (*acc).sY + ckg * aj.beliefSpeech.w;
}

fn evalLambda(x: f32, y: f32) -> f32 {
  if ((sim.u0.w & 0xffu) == 0u) {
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

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_splat_field(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let fieldDim = max(8u, (sim.u0.w >> 8u) & 0xffu);
  let nCells = fieldDim * fieldDim;
  if (g >= nCells) {
    return;
  }

  let gx = g % fieldDim;
  let gy = g / fieldDim;
  let halfExt = sim.f0.w;
  let delta = (2.0 * halfExt) / f32(fieldDim);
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

  let worldR = max(1e-4, sim.f1.w);
  let inv2rw2 = 0.5 / (worldR * worldR);
  let splatCut2 = 16.0 * worldR * worldR;
  let count = sim.u0.x;

  var acc = SplatAccum(0.0, 0.0, 0.0);

  if (count <= 160u) {
    for (var j: u32 = 0u; j < count; j = j + 1u) {
      evalSplatPeer(j, cx, cy, splatCut2, inv2rw2, &acc);
    }
  } else {
    let fHash = exactHashCoords(cx, cy, halfExt);
    let hxI = i32(fHash.x);
    let hyI = i32(fHash.y);
    let dimI = i32(EXACT_HASH_DIM);
    for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
      let ny = hyI + dyCell;
      if (ny < 0 || ny >= dimI) { continue; }
      for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
        let nx = hxI + dxCell;
        if (nx < 0 || nx >= dimI) { continue; }
        let nc = u32(ny) * EXACT_HASH_DIM + u32(nx);
        let cStart = hashBuf[${EXACT_HASH_SLOTS}u + nc];
        let cEnd = hashBuf[${EXACT_HASH_SLOTS * 2}u + nc];
        for (var slot: u32 = cStart; slot < cEnd; slot = slot + 1u) {
          let j = hashBuf[${EXACT_HASH_META_U32S}u + slot];
          evalSplatPeer(j, cx, cy, splatCut2, inv2rw2, &acc);
        }
      }
    }
  }

  // Temporarily pack cSum in fieldState[g].w for dense_step_agents;
  // dense_advance_field restores .w = alpha before rendering.
  let cur = fieldState[g];
  fieldState[g] = vec4<f32>(cur.x, cur.y, lam, acc.cSum);
  fieldWork[g] = vec4<f32>(envX, envY, acc.sX, acc.sY);
}
`;

// ---------------------------------------------------------------------------
// 3. Exact-Dense Level 1c VFE Agent Physics + Trust + Telemetry (8 storage)
// ---------------------------------------------------------------------------

const U = SIM_UNIFORM_WGSL;

const EXACT_DENSE_LOCAL_VECTORS = {
  b_i: { x: "bx", y: "by" },
  b0_i: { x: "b0x", y: "b0y" },
  s_i: { x: "sx", y: "sy" },
  v_i: { x: "vx", y: "vy" },
  x_i: { x: "x", y: "y" },
} as const;

const EXACT_DENSE_LOCAL_WRT = ["bx", "by", "sx", "sy", "vx", "vy", "x", "y", "g_i"] as const;

const EXACT_DENSE_LOCAL_SYMBOL_MAP: Readonly<Record<string, string>> = {
  bx: "bx",
  by: "by",
  b0x: "b0x",
  b0y: "b0y",
  sx: "sx",
  sy: "sy",
  vx: "vxN",
  vy: "vyN",
  x: "x",
  y: "y",
  g_i: "gate",
  ell_g0: "ellG0",
  pi_self: "ap.piSelf",
  pi_auth: "ap.piAuth",
  k_ring: U.kRing,
  g_bin: U.gBinary,
  v_pref: "vPrefN",
  kappa_g: U.kappaG,
  pi_w: U.piWorld,
  pi_c: "ap.piConformity",
  pi_bms: "ap.piBms",
  c_0: "ap.c0",
  E_out: "ap.eOut",
  A_aim: "actionAim",
  E_pref: "ap.ePref",
  kappa_E: U.kappaE,
  gamma_w: U.gammaW,
  w_soc: U.wSoc,
  R_arena: "arenaR",
  r_body: "bodyR",
};

const EXACT_DENSE_LOCAL_GRAD_TARGETS: Readonly<Record<string, string>> = {
  bx: "acc.dFdbx",
  by: "acc.dFdby",
  sx: "acc.dFdsx",
  sy: "acc.dFdsy",
  vx: "acc.dFdvx",
  vy: "acc.dFdvy",
  x: "acc.dFdx",
  y: "acc.dFdy",
  g_i: "dFdg",
};

function filterConstants(
  constants: Readonly<Record<string, number>> | undefined,
  symbolMap: Readonly<Record<string, string>>,
): Readonly<Record<string, number>> | undefined {
  if (!constants) return undefined;
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(constants)) {
    if (!(k in symbolMap)) {
      out[k] = v;
    }
  }
  return out;
}

function resolveGuard(
  zeroGuard: string | undefined,
  symbolMap: Readonly<Record<string, string>>,
  context: string,
): string | undefined {
  if (!zeroGuard) return undefined;
  const mapped = symbolMap[zeroGuard];
  if (!mapped) {
    throw new Error(`[${context}] Missing symbolMap entry for zeroGuard "${zeroGuard}".`);
  }
  return `${mapped} > 0.0`;
}

/** Auto-derived WGSL code for all `scope: "local"`, `"peer"`, `"body"`, and `"sites"` Level 1c VFE terms. */
const EXACT_DENSE_LOCAL_TERMS = Object.values(LEVEL1C_TERMS).filter((t) => t.scope === "local");
const EXACT_DENSE_PEER_TERMS = Object.values(LEVEL1C_TERMS).filter((t) => t.scope === "peer");
const EXACT_DENSE_BODY_TERMS = Object.values(LEVEL1C_TERMS).filter((t) => t.scope === "body");
const EXACT_DENSE_SITE_TERMS = Object.values(LEVEL1C_TERMS).filter((t) => t.scope === "sites");

assertAllTermsHandled(
  Object.keys(LEVEL1C_TERMS),
  [
    ...EXACT_DENSE_LOCAL_TERMS.map((t) => t.id),
    ...EXACT_DENSE_PEER_TERMS.map((t) => t.id),
    ...EXACT_DENSE_BODY_TERMS.map((t) => t.id),
    ...EXACT_DENSE_SITE_TERMS.map((t) => t.id),
    "world_likelihood",
    "agency_empowerment",
  ],
  "exactDenseShaders.ts (Exact-Dense WebGPU)",
);

const EXACT_DENSE_PEER_VECTORS = {
  b_i: { x: "bx", y: "by" },
  s_i: { x: "sx", y: "sy" },
  v_i: { x: "vx", y: "vy" },
  x_i: { x: "x", y: "y" },
  b0_i: { x: "b0x", y: "b0y" },
  s_j: { x: "sjx", y: "sjy" },
  v_j: { x: "vjx", y: "vjy" },
  x_j: { x: "xjx", y: "xjy" },
} as const;

const EXACT_DENSE_PEER_WRT = ["bx", "by", "sx", "sy", "vx", "vy", "K_ij", "W_ij"] as const;

const EXACT_DENSE_PEER_SYMBOL_MAP: Readonly<Record<string, string>> = {
  ...EXACT_DENSE_LOCAL_SYMBOL_MAP,
  vx: "vx",
  vy: "vy",
  sjx: "b.beliefSpeech.z",
  sjy: "b.beliefSpeech.w",
  vjx: "b.posVel.z",
  vjy: "b.posVel.w",
  xjx: "b.posVel.x",
  xjy: "b.posVel.y",
  K_ij: "K",
  W_ij: "w",
  ell_ij: "ellPrior",
  vel_align: "(velAlign * invVelScale2)",
  Z_0: "6.0",
};

const EXACT_DENSE_PEER_GRAD_TARGETS: Readonly<Record<string, string>> = {
  bx: "(*acc).dFdbx",
  by: "(*acc).dFdby",
  sx: "(*acc).dFdsx",
  sy: "(*acc).dFdsy",
  vx: "(*acc).dFdvx",
  vy: "(*acc).dFdvy",
  K_ij: "dFdK",
  W_ij: "dW",
};

const EXACT_DENSE_PEER_DECOMPS = EXACT_DENSE_PEER_TERMS.map((t) => {
  const decomp = decomposeDomainTerm(t.expr!, "peers", `exactDenseShaders.ts :: peer/${t.id}`);
  if (decomp.aggOp !== "sum") {
    throw new Error(
      `[exactDenseShaders.ts :: peer/${t.id}] Expected aggOp "sum", got "${decomp.aggOp}".`,
    );
  }
  return { term: t, decomp };
});

export const EXACT_DENSE_LOCAL_TERMS_WGSL = [
  "  // Auto-derived from LEVEL1C_TERMS via compileExpr.ts",
  "  let vxN = vx / velScale;",
  "  let vyN = vy / velScale;",
  "  let vPrefN = vPref / velScale;",
  "  let g0c = clamp(ap.g0, 0.04, 0.96);",
  "  let ellG0 = log(g0c / (1.0 - g0c));",
  ...EXACT_DENSE_LOCAL_TERMS.map((t, idx) =>
    emitClosedFormBlock({
      expr: t.expr!,
      constants: t.constants,
      vectors: EXACT_DENSE_LOCAL_VECTORS,
      wrt: EXACT_DENSE_LOCAL_WRT,
      symbolMap: EXACT_DENSE_LOCAL_SYMBOL_MAP,
      target: "wgsl",
      energyTarget: "acc.totalF",
      gradTargets: EXACT_DENSE_LOCAL_GRAD_TARGETS,
      guard: resolveGuard(
        t.zeroGuard,
        EXACT_DENSE_LOCAL_SYMBOL_MAP,
        `exactDenseShaders.ts :: local/${t.id}`,
      ),
      context: `exactDenseShaders.ts :: local/${t.id}`,
      indent: "  ",
      tempPrefix: `_loc${idx}_`,
    }),
  ),
  ...EXACT_DENSE_PEER_DECOMPS.filter(({ decomp }) => decomp.residual !== null).map(
    ({ term: t, decomp }, idx) =>
      emitClosedFormBlock({
        expr: decomp.residual!,
        constants: t.constants,
        vectors: EXACT_DENSE_LOCAL_VECTORS,
        wrt: EXACT_DENSE_LOCAL_WRT,
        symbolMap: EXACT_DENSE_LOCAL_SYMBOL_MAP,
        target: "wgsl",
        energyTarget: "acc.totalF",
        gradTargets: EXACT_DENSE_LOCAL_GRAD_TARGETS,
        guard: resolveGuard(
          t.zeroGuard,
          EXACT_DENSE_LOCAL_SYMBOL_MAP,
          `exactDenseShaders.ts :: peer/${t.id} (residual)`,
        ),
        context: `exactDenseShaders.ts :: peer/${t.id} (residual)`,
        indent: "  ",
        tempPrefix: `_prr${idx}_`,
      }),
  ),
].join("\n");

/** Auto-derived WGSL blocks for pairwise & field terms in `DENSE_STEP_AGENTS_WGSL`. */
const EXACT_DENSE_PEER_SOCIAL_WGSL = [
  "    let invVelScale2 = 1.0 / (velScale * velScale);",
  "    var dFdK: f32 = 0.0;",
  "    var dW: f32 = 0.0;",
  ...EXACT_DENSE_PEER_DECOMPS.map(({ term: t, decomp }, idx) =>
    [
      `    // Auto-derived from LEVEL1C_TERMS.${t.id}`,
      emitClosedFormBlock({
        expr: bin("*", decomp.outerFactor, decomp.aggBody),
        constants: filterConstants(t.constants, EXACT_DENSE_PEER_SYMBOL_MAP),
        vectors: EXACT_DENSE_PEER_VECTORS,
        wrt: EXACT_DENSE_PEER_WRT,
        symbolMap: EXACT_DENSE_PEER_SYMBOL_MAP,
        target: "wgsl",
        energyTarget: "(*acc).totalF",
        gradTargets: EXACT_DENSE_PEER_GRAD_TARGETS,
        guard: resolveGuard(
          t.zeroGuard,
          EXACT_DENSE_PEER_SYMBOL_MAP,
          `exactDenseShaders.ts :: peer/${t.id}`,
        ),
        context: `exactDenseShaders.ts :: peer/${t.id}`,
        indent: "    ",
        tempPrefix: `_pr${idx}_`,
      }),
    ].join("\n"),
  ),
  "    let dK = -K * invRs2 * dFdK;",
  "    (*acc).socialDfx = (*acc).socialDfx + dK * dx;",
  "    (*acc).socialDfy = (*acc).socialDfy + dK * dy;",
].join("\n");

const EXACT_DENSE_RSOC_WGSL = [
  "    // Auto-derived from LEVEL1C_TERMS.agency_empowerment (R_soc)",
  "    var hSoc: f32 = 0.0;",
  "    var dhSocDk: f32 = 0.0;",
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
    context: "exactDenseShaders.ts :: agency_empowerment (R_soc)",
    indent: "    ",
    tempPrefix: "_rs",
  }),
  "    (*acc).rSocSum = (*acc).rSocSum + hSoc;",
  "    (*acc).dRSocDx = (*acc).dRSocDx - invRs2 * K * dhSocDk * dx;",
  "    (*acc).dRSocDy = (*acc).dRSocDy - invRs2 * K * dhSocDk * dy;",
].join("\n");

const EXACT_DENSE_BODY_PAIR_VECTORS = {
  x_i: { x: "dx", y: "dy" },
  x_j: { x: "xj", y: "yj" },
} as const;

const EXACT_DENSE_BODY_PAIR_WRT = ["dx", "dy"] as const;

const EXACT_DENSE_BODY_PAIR_SYMBOL_MAP: Readonly<Record<string, string>> = {
  ...EXACT_DENSE_LOCAL_SYMBOL_MAP,
  vx: "vx",
  vy: "vy",
  dx: "dx",
  dy: "dy",
  r_space: "spaceR",
  r_body: "bodyR",
  k_space: "effSpaceK",
  k_body: "effBodyK",
};

const EXACT_DENSE_BODY_PAIR_GRAD_TARGETS: Readonly<Record<string, string>> = {
  dx: "(*acc).dFdx",
  dy: "(*acc).dFdy",
};

const EXACT_DENSE_BODY_DECOMPS = EXACT_DENSE_BODY_TERMS.map((t) => {
  const decomp = decomposeDomainTerm(
    t.expr!,
    "nearbyBodies",
    `exactDenseShaders.ts :: body/${t.id}`,
  );
  if (decomp.aggOp !== "sum") {
    throw new Error(
      `[exactDenseShaders.ts :: body/${t.id}] Expected aggOp "sum", got "${decomp.aggOp}".`,
    );
  }
  return { term: t, decomp };
});

const EXACT_DENSE_BODY_PAIR_WGSL = EXACT_DENSE_BODY_DECOMPS.map(({ term: t, decomp }, idx) => {
  const distGuard = "d2 < max(spaceR, bodyR) * max(spaceR, bodyR)";
  const zeroGuard = resolveGuard(
    t.zeroGuard,
    EXACT_DENSE_BODY_PAIR_SYMBOL_MAP,
    `exactDenseShaders.ts :: body/${t.id} (pair)`,
  );
  return [
    `  // Auto-derived from LEVEL1C_TERMS.${t.id} (nearbyBodies)`,
    emitClosedFormBlock({
      expr: bin("*", decomp.outerFactor, decomp.aggBody),
      constants: {
        ...filterConstants(t.constants, EXACT_DENSE_BODY_PAIR_SYMBOL_MAP),
        xj: 0,
        yj: 0,
      },
      vectors: EXACT_DENSE_BODY_PAIR_VECTORS,
      wrt: EXACT_DENSE_BODY_PAIR_WRT,
      symbolMap: EXACT_DENSE_BODY_PAIR_SYMBOL_MAP,
      target: "wgsl",
      energyTarget: "(*acc).totalF",
      gradTargets: EXACT_DENSE_BODY_PAIR_GRAD_TARGETS,
      guard: zeroGuard ? `${zeroGuard} && (${distGuard})` : distGuard,
      context: `exactDenseShaders.ts :: body/${t.id} (pair)`,
      indent: "  ",
      tempPrefix: `_bdp${idx}_`,
    }),
  ].join("\n");
}).join("\n");

const EXACT_DENSE_WORK_CELL_WGSL = [
  "      // Auto-derived from LEVEL1C_TERMS.agency_empowerment (workCells)",
  "      var dfDcW: f32 = 0.0;",
  emitClosedFormBlock({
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
    context: "exactDenseShaders.ts :: agency_empowerment (workCells)",
    indent: "      ",
    tempPrefix: "_wk",
  }),
  "      dRWorldSumDg = dRWorldSumDg + dfDcW * (rwPrefactor * geomExp * kw);",
  "      dRWorldSumDx = dRWorldSumDx + dfDcW * (rwPrefactor * gate * kw * (dGeomExpDx - geomExp * dx * invRw2));",
  "      dRWorldSumDy = dRWorldSumDy + dfDcW * (rwPrefactor * gate * kw * (dGeomExpDy - geomExp * dy * invRw2));",
].join("\n");

const EXACT_DENSE_PATCH_WGSL = [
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
    gradTargets: { x: "acc.dFdx", y: "acc.dFdy", bx: "acc.dFdbx", by: "acc.dFdby" },
    context: "exactDenseShaders.ts :: world_likelihood (E_patch)",
    indent: "    ",
    tempPrefix: "_pt",
  }),
  "    patchSurprise = 2.0 * patchE;",
  "    acc.totalF = acc.totalF + patchE;",
].join("\n");

const EXACT_DENSE_WORLD_OUTER_WGSL = [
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
    energyTarget: "acc.totalF",
    gradTargets: { e_geom: "dFdGeom", g_c: "dFdg", E_w: "dFdEw" },
    context: "exactDenseShaders.ts :: world_likelihood (outer)",
    indent: "  ",
    tempPrefix: "_wo",
  }),
  "  acc.dFdbx = acc.dFdbx + 2.0 * dFdEw * wGradBx;",
  "  acc.dFdby = acc.dFdby + 2.0 * dFdEw * wGradBy;",
  "  acc.dFdx = acc.dFdx - dFdEw * invRw2 * wGradX + dFdGeom * dGeomExpDx;",
  "  acc.dFdy = acc.dFdy - dFdEw * invRw2 * wGradY + dFdGeom * dGeomExpDy;",
].join("\n");

const EXACT_DENSE_AGENCY_OUTER_WGSL = [
  "  // Auto-derived from LEVEL1C_TERMS.agency_empowerment (outer deficit)",
  "  var dFdRw: f32 = 0.0;",
  "  var dFdRsoc: f32 = 0.0;",
  emitClosedFormBlock({
    expr: extractLetBody(LEVEL1C_TERMS.agency_empowerment.expr!),
    constants: LEVEL1C_TERMS.agency_empowerment.constants,
    wrt: ["R_w", "R_soc"],
    symbolMap: {
      kappa_E: "kappaE",
      E_pref: "ap.ePref",
      A_aim: "actionAim",
      gamma_w: U.gammaW,
      w_soc: U.wSoc,
      R_w: "rWorldSum",
      R_soc: "acc.rSocSum",
    },
    target: "wgsl",
    energyTarget: "acc.totalF",
    gradTargets: { R_w: "dFdRw", R_soc: "dFdRsoc" },
    guard: "kappaE > 0.0",
    context: "exactDenseShaders.ts :: agency_empowerment (outer)",
    indent: "  ",
    tempPrefix: "_ag",
  }),
  "  dFdg = dFdg + dFdRw * dRWorldSumDg;",
  "  acc.dFdx = acc.dFdx + dFdRw * dRWorldSumDx + dFdRsoc * acc.dRSocDx;",
  "  acc.dFdy = acc.dFdy + dFdRw * dRWorldSumDy + dFdRsoc * acc.dRSocDy;",
].join("\n");

const EXACT_DENSE_BOUNDS_LOCAL_WGSL = EXACT_DENSE_BODY_DECOMPS.filter(
  ({ decomp }) => decomp.residual !== null,
)
  .map(({ term: t, decomp }, idx) =>
    [
      `  // Auto-derived from LEVEL1C_TERMS.${t.id} (local arena + belief bounds)`,
      emitClosedFormBlock({
        expr: decomp.residual!,
        constants: t.constants,
        vectors: EXACT_DENSE_LOCAL_VECTORS,
        wrt: EXACT_DENSE_LOCAL_WRT,
        symbolMap: EXACT_DENSE_LOCAL_SYMBOL_MAP,
        target: "wgsl",
        energyTarget: "acc.totalF",
        gradTargets: EXACT_DENSE_LOCAL_GRAD_TARGETS,
        guard: resolveGuard(
          t.zeroGuard,
          EXACT_DENSE_LOCAL_SYMBOL_MAP,
          `exactDenseShaders.ts :: body/${t.id} (residual)`,
        ),
        context: `exactDenseShaders.ts :: body/${t.id} (residual)`,
        indent: "  ",
        tempPrefix: `_bdr${idx}_`,
      }),
    ].join("\n"),
  )
  .join("\n");

const EXACT_DENSE_SITE_VECTORS = {
  ...EXACT_DENSE_LOCAL_VECTORS,
  x_s: { x: "xs", y: "ys" },
} as const;

const EXACT_DENSE_SITE_SYMBOL_MAP: Readonly<Record<string, string>> = {
  ...EXACT_DENSE_LOCAL_SYMBOL_MAP,
  xs: "siteX[sIdx]",
  ys: "siteY[sIdx]",
  R_s: "siteReward[sIdx]",
  c_dist: "cDist",
  kappa_need: "kappaNeed",
  kappa_g_need: "kappaGNeed",
};

const EXACT_DENSE_SITE_TERMS_WGSL = EXACT_DENSE_SITE_TERMS.map((t, idx) =>
  [
    `    // Auto-derived from LEVEL1C_TERMS.${t.id} (sites)`,
    emitDomainLoopBlock({
      expr: t.expr!,
      domain: "sites",
      target: "wgsl",
      itemCountExpr: "siteCount",
      indexVar: "sIdx",
      maxItems: 6,
      constants: t.constants,
      vectors: EXACT_DENSE_SITE_VECTORS,
      wrt: EXACT_DENSE_LOCAL_WRT,
      symbolMap: EXACT_DENSE_SITE_SYMBOL_MAP,
      energyTarget: "acc.totalF",
      gradTargets: EXACT_DENSE_LOCAL_GRAD_TARGETS,
      guard: resolveGuard(
        t.zeroGuard,
        EXACT_DENSE_SITE_SYMBOL_MAP,
        `exactDenseShaders.ts :: sites/${t.id}`,
      ),
      indent: "    ",
      tempPrefix: `_site${idx}_`,
      allowWgslPow: false,
      context: `exactDenseShaders.ts :: sites/${t.id}`,
    }),
  ].join("\n"),
).join("\n");

export const DENSE_STEP_AGENTS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}
${WGSL_NEEDS_UNIFORMS}

${WGSL_LEVEL1C_CONSTANTS}
const PI_VAL: f32 = 3.14159265359;

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> agentsOut: array<Agent>;
@group(0) @binding(3) var<storage, read> ellIn: array<f32>;
@group(0) @binding(4) var<storage, read_write> ellOut: array<f32>;
@group(0) @binding(5) var<storage, read> overrides: array<AgentOverride>;
@group(0) @binding(6) var<storage, read_write> preTelem: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> fieldState: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> hashBuf: array<u32>;
@group(0) @binding(9) var<uniform> needs: NeedsUniforms;

fn readPre(idx: u32) -> AgentPre {
  let base = idx * ${EXACT_PRETELEM_VEC4S_PRE}u;
  return AgentPre(preTelem[base], preTelem[base + 1u]);
}

fn readPrevVitality(idx: u32, ellStride: u32) -> f32 {
  let base = ellStride * ${EXACT_PRETELEM_VEC4S_PRE}u + idx * ${EXACT_PRETELEM_VEC4S_TELEM}u;
  return preTelem[base + 3u].w;
}

fn writeTelem(idx: u32, ellStride: u32, tm: AgentTelem) {
  let base = ellStride * ${EXACT_PRETELEM_VEC4S_PRE}u + idx * ${EXACT_PRETELEM_VEC4S_TELEM}u;
  preTelem[base] = tm.t0;
  preTelem[base + 1u] = tm.t1;
  preTelem[base + 2u] = tm.t2;
  preTelem[base + 3u] = tm.t3;
  preTelem[base + 4u] = tm.t4;
  preTelem[base + 5u] = tm.t5;
}

fn logCosh(z: f32) -> f32 {
  let az = abs(z);
  return az + log(1.0 + exp(-2.0 * az)) - 0.69314718;
}

fn bayesianInfoGain2D(sigI2: f32, sigJ2: f32, sigSoc2: f32) -> f32 {
  let denom = max(sigJ2 + max(sigSoc2, 1e-4), 1e-5);
  return log(1.0 + max(sigI2, 1e-5) / denom);
}

fn kalmanGain(sigJ2: f32, sigI2: f32, sigSoc2: f32) -> f32 {
  return sigJ2 / max(sigJ2 + sigI2 + max(sigSoc2, 1e-4), 1e-5);
}

fn bernoulliKLProb(g: f32, g0: f32) -> f32 {
  let gc = clamp(g, 1e-7, 1.0 - 1e-7);
  let g0c = clamp(g0, 0.04, 0.96);
  return gc * log(gc / g0c) + (1.0 - gc) * log((1.0 - gc) / (1.0 - g0c));
}

fn dBernoulliKLProb(g: f32, g0: f32) -> f32 {
  let gc = clamp(g, 1e-5, 1.0 - 1e-5);
  let g0c = clamp(g0, 0.04, 0.96);
  return log(gc / (1.0 - gc)) - log(g0c / (1.0 - g0c));
}

fn bernoulliKL(w: f32, ellPrior: f32) -> f32 {
  let wc = clamp(w, 1e-7, 1.0 - 1e-7);
  let p = clamp(sigmoid(ellPrior), 1e-7, 1.0 - 1e-7);
  return wc * log(wc / p) + (1.0 - wc) * log((1.0 - wc) / (1.0 - p));
}

fn bernoulliKLGrad(w: f32, ellPrior: f32) -> f32 {
  let wc = clamp(w, 1e-7, 1.0 - 1e-7);
  return log(wc / (1.0 - wc)) - ellPrior;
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

struct StepPeerAcc {
  totalF: f32,
  dFdbx: f32,
  dFdby: f32,
  dFdsx: f32,
  dFdsy: f32,
  dFdx: f32,
  dFdy: f32,
  dFdvx: f32,
  dFdvy: f32,
  rSocSum: f32,
  dRSocDx: f32,
  dRSocDy: f32,
  sumKWSurprise: f32,
  socialDfx: f32,
  socialDfy: f32,
  nearPeers: u32,
  inTrustSum: f32,
  outTrustSum: f32,
  kSum: f32,
  peerGapNum: f32,
  peerGapDen: f32,
  parentId: i32,
  bestParentW: f32,
  bestParentEffW: f32,
  topIds: array<f32, 4>,
  topWs: array<f32, 4>,
  topEffs: array<f32, 4>,
  nUp: u32,
};

fn evalDriftBodyExclusion(
  j: u32,
  x: f32,
  y: f32,
  dt: f32,
  bodyR: f32,
  effBodyK: f32,
  mob: f32,
  nvx: ptr<function, f32>,
  nvy: ptr<function, f32>,
) {
  let b = agentsIn[j];
  let dx = x - b.posVel.x;
  let dy = y - b.posVel.y;
  let d2 = dx * dx + dy * dy;
  if (d2 < bodyR * bodyR && d2 > 1e-10) {
    let d = sqrt(d2);
    let push = (effBodyK * (bodyR - d)) / d;
    *nvx = *nvx + dt * mob * push * dx;
    *nvy = *nvy + dt * mob * push * dy;
  }
}

fn evalStepPeer(
  i: u32,
  j: u32,
  sparseMode: bool,
  ellStride: u32,
  rowOff: u32,
  deltaBase: u32,
  dt: f32,
  commCut: bool,
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  bx: f32,
  by: f32,
  sx: f32,
  sy: f32,
  sigma2: f32,
  velScale: f32,
  senseCut2: f32,
  invRs2: f32,
  inv2Rs2: f32,
  spaceR: f32,
  bodyR: f32,
  effSpaceK: f32,
  effBodyK: f32,
  velAlign: f32,
  ap: ExactParams,
  acc: ptr<function, StepPeerAcc>,
) {
  let b = agentsIn[j];
  let dx = x - b.posVel.x;
  let dy = y - b.posVel.y;
  let d2 = dx * dx + dy * dy;

  if (!commCut && (!sparseMode || d2 < senseCut2)) {
    let K = exp(-clamp(d2 * inv2Rs2, 0.0, 30.0));
    if (K > 0.005) {
      (*acc).nearPeers = (*acc).nearPeers + 1u;
    }

    let ovJ = overrides[j];
    let bp = resolveExactParams(ovJ, sim);
    var sigJ2 = clamp(b.anchorMeta.z, MIN_SIG2, MAX_SIG2);
    if (ovJ.ov2.z > 0.0) {
      sigJ2 = clamp(ovJ.ov2.z, MIN_SIG2, MAX_SIG2);
    }

    let curEll = ellIn[rowOff + j];
    let w = clamp(sigmoid(curEll), 1e-7, 1.0 - 1e-7);
    let dbx = bx - b.beliefSpeech.z;
    let dby = by - b.beliefSpeech.w;
    let db2 = dbx * dbx + dby * dby;
    (*acc).sumKWSurprise = (*acc).sumKWSurprise + K * w * db2;

    if (K >= 0.135) {
      (*acc).peerGapNum = (*acc).peerGapNum + K * sqrt(db2);
      (*acc).peerGapDen = (*acc).peerGapDen + K;
    }

    let igIJ = bayesianInfoGain2D(sigma2, sigJ2, ap.sigmaSoc2);
    let igJI = bayesianInfoGain2D(sigJ2, sigma2, ap.sigmaSoc2);
    let ellPrior = clamp(PRIOR_LOGIT_BIAS + ap.igWeight * (igIJ - igJI), -5.5, 5.5);

${EXACT_DENSE_PEER_SOCIAL_WGSL}

    let wji = clamp(sigmoid(ellIn[j * ellStride + i]), 1e-7, 1.0 - 1e-7);
    let respJI = kalmanGain(sigJ2, sigma2, bp.sigmaSoc2);
    let peerPrec = max(1e-4, readPre(j).p0.w);
${EXACT_DENSE_RSOC_WGSL}

    // Fisher natural-gradient trust logit update
    let targetEll = clamp(curEll - Z0 * dW, -6.0, 6.0);
    let nextEll = clamp(curEll + dt * 3.2 * (targetEll - curEll), -6.0, 6.0);
    if (sparseMode) {
      if ((*acc).nUp < EXACT_ELL_MAX_UPDATES) {
        let pOff = deltaBase + 2u + (*acc).nUp * 2u;
        ellOut[pOff] = f32(j);
        ellOut[pOff + 1u] = nextEll;
        (*acc).nUp = (*acc).nUp + 1u;
      }
    } else {
      ellOut[rowOff + j] = nextEll;
    }

    // Telemetry & hierarchy parent + top-4 peers
    (*acc).inTrustSum = (*acc).inTrustSum + wji * K;
    (*acc).outTrustSum = (*acc).outTrustSum + w * K;
    (*acc).kSum = (*acc).kSum + K;

    if (w > (*acc).bestParentW && sigJ2 < sigma2 * 0.94) {
      (*acc).bestParentW = w;
      (*acc).bestParentEffW = w * K;
      (*acc).parentId = i32(j);
    }

    let effW = w * K;
    if (w >= 0.14 && effW > (*acc).topEffs[3]) {
      var insId = f32(j);
      var insW = w;
      var insEff = effW;
      for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        if (insEff > (*acc).topEffs[s]) {
          let tmpId = (*acc).topIds[s];
          let tmpW = (*acc).topWs[s];
          let tmpEff = (*acc).topEffs[s];
          (*acc).topIds[s] = insId;
          (*acc).topWs[s] = insW;
          (*acc).topEffs[s] = insEff;
          insId = tmpId;
          insW = tmpW;
          insEff = tmpEff;
        }
      }
    }
  } else if (!sparseMode && commCut) {
    ellOut[rowOff + j] = -12.0;
  }

${EXACT_DENSE_BODY_PAIR_WGSL}
}

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_step_agents(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }

  let fieldDim = max(8u, (sim.u0.w >> 8u) & 0xffu);
  let ellStride = max(1u, (sim.u0.w >> 16u) & 0xffffu);
  let dt = sim.f0.x;
  let flags = sim.u0.z;
  let loopEnabled = (flags & ${SIM_FLAG_LOOP_ENABLED}u) != 0u;
  let commCut = (flags & ${SIM_FLAG_COMM_CUT}u) != 0u;
  let patchActive = (flags & ${SIM_FLAG_PATCH_ACTIVE}u) != 0u;
  let sparseMode = count > 160u;

  let a = agentsIn[i];
  let ov = overrides[i];
  let ap = resolveExactParams(ov, sim);
  let pre = readPre(i);

  let ovFlags = u32(round(max(0.0, ov.ov2.w)));
  let beliefPinned = (ovFlags & 1u) != 0u;
  let pinnedSig2 = ov.ov2.z;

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
  var groupTag = a.stateTag.w;

  if (beliefPinned) {
    bx = clamp(ov.ov3.x, -1.2, 1.2);
    by = clamp(ov.ov3.y, -1.2, 1.2);
  }
  if (pinnedSig2 > 0.0) {
    sigma2 = clamp(pinnedSig2, MIN_SIG2, MAX_SIG2);
  }

  if ((flags & ${SIM_FLAG_CLEAR_GROUPS}u) != 0u && (groupTag > 0.5 && groupTag < 2.5)) {
    groupTag = 0.0;
  }

  if ((flags & ${SIM_FLAG_EVENT_WEDGE}u) != 0u) {
    if (sim.f4.z > 0.35) {
      let dir = select(-1.0, 1.0, x >= 0.0);
      bx = clamp(dir * 0.85, -1.1, 1.1);
      by = clamp(0.07 * randSigned(i * 29u + sim.u0.y * 13u + 7u), -1.1, 1.1);
    } else {
      let kTri = f32(i % 3u);
      let angTri = (kTri * 2.0 * PI_VAL) / 3.0 + 0.2;
      bx = cos(angTri) * 0.82;
      by = sin(angTri) * 0.82;
    }
    sx = bx;
    sy = by;
    b0x = bx;
    b0y = by;
  }

  if ((flags & ${SIM_FLAG_EVENT_EXPOSE}u) != 0u && sigma2 < 0.14 && pinnedSig2 <= 0.0) {
    sigma2 = 0.56;
    gateLogit = 1.6;
  }

  let gate = clamp(sigmoid(gateLogit), 1e-7, 1.0 - 1e-7);

  let arenaR = sim.f0.z;
  let halfExt = sim.f0.w;
  let senseR = max(1e-4, sim.f1.x);
  let invRs2 = 1.0 / (senseR * senseR);
  let inv2Rs2 = 0.5 * invRs2;
  let bodyR = sim.f1.y;
  let spaceR = sim.f1.z;
  let worldR = max(1e-4, sim.f1.w);
  let invRw2 = 1.0 / (worldR * worldR);
  let inv2rw2 = 0.5 * invRw2;
  let velScale = max(0.5, sim.f9.w);
  let invVelScale2 = 1.0 / (velScale * velScale);

  let repScale = (0.27 / max(spaceR, 1e-4)) * (0.36 / max(senseR, 1e-4));
  let effSpaceK = SPACE_K * repScale;
  let effBodyK = BODY_K * repScale;

  let rowOff = i * ellStride;
  let deltaBase = i * EXACT_ELL_DELTA_STRIDE_FLOATS;
  let noiseSeed = i * 747796405u + sim.u0.y * 2891336453u;

  // Drift mode when Active Inference loop is OFF
  if (!loopEnabled) {
    let r1 = randSigned(noiseSeed + 1u);
    let r2 = randSigned(noiseSeed + 9u);
    var nvx = vx * 0.96 + r1 * 0.125 * velScale * dt * 8.0;
    var nvy = vy * 0.96 + r2 * 0.125 * velScale * dt * 8.0;

    if (!sparseMode) {
      for (var j: u32 = 0u; j < count; j = j + 1u) {
        if (j == i) {
          ellOut[rowOff + j] = 0.0;
          continue;
        }
        ellOut[rowOff + j] = ellIn[rowOff + j];
        evalDriftBodyExclusion(j, x, y, dt, bodyR, effBodyK, sim.f9.x, &nvx, &nvy);
      }
    } else {
      let myCell = exactHashCoords(x, y, halfExt);
      let cxI = i32(myCell.x);
      let cyI = i32(myCell.y);
      let dimI = i32(EXACT_HASH_DIM);
      for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
        let ny = cyI + dyCell;
        if (ny < 0 || ny >= dimI) { continue; }
        for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
          let nx = cxI + dxCell;
          if (nx < 0 || nx >= dimI) { continue; }
          let nc = u32(ny) * EXACT_HASH_DIM + u32(nx);
          let cStart = hashBuf[${EXACT_HASH_SLOTS}u + nc];
          let cEnd = hashBuf[${EXACT_HASH_SLOTS * 2}u + nc];
          for (var slot: u32 = cStart; slot < cEnd; slot = slot + 1u) {
            let j = hashBuf[${EXACT_HASH_META_U32S}u + slot];
            if (j == i) { continue; }
            evalDriftBodyExclusion(j, x, y, dt, bodyR, effBodyK, sim.f9.x, &nvx, &nvy);
          }
        }
      }
      ellOut[deltaBase] = 0.0;
    }

    let maxDriftV = 0.35 * velScale;
    nvx = clamp(nvx, -maxDriftV, maxDriftV);
    nvy = clamp(nvy, -maxDriftV, maxDriftV);
    var xDrift = x + dt * nvx;
    var yDrift = y + dt * nvy;
    let rAr = length(vec2<f32>(xDrift, yDrift));
    if (rAr > arenaR && rAr > 1e-8) {
      let pull = (rAr - arenaR) / rAr;
      xDrift = xDrift - 0.4 * pull * xDrift;
      yDrift = yDrift - 0.4 * pull * yDrift;
    }

    let maskGapDrift = clamp(0.5 * length(vec2<f32>(sx - bx, sy - by)), 0.0, 1.0);
    let driftNeeds = (flags & ${SIM_FLAG_NEEDS_ENABLED}u) != 0u && needs.header.x > 0.5;
    let rawDriftVit = readPrevVitality(i, ellStride);
    let driftVitSeed = select(0.78, 0.62, count == 1u);
    let driftVitOut = select(0.0, select(driftVitSeed, clamp(rawDriftVit, 0.04, 1.0), rawDriftVit > 0.01), driftNeeds);
    agentsOut[i] = Agent(
      vec4<f32>(xDrift, yDrift, nvx, nvy),
      vec4<f32>(bx, by, sx, sy),
      vec4<f32>(b0x, b0y, sigma2, gateLogit),
      vec4<f32>(a.stateTag.x, maskGapDrift, pre.p0.x, groupTag),
    );
    writeTelem(
      i,
      ellStride,
      AgentTelem(
        vec4<f32>(0.0, 0.0, 0.0, pre.p0.w),
        vec4<f32>(0.0, 0.0, 0.0, -1.0),
        vec4<f32>(bx, by, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, driftVitOut),
        vec4<f32>(-1.0, 0.0, -1.0, 0.0),
        vec4<f32>(-1.0, 0.0, -1.0, 0.0),
      ),
    );
    return;
  }

  // ---- Active Inference VFE Gradient Accumulators ----
  let needsEnabled = (flags & ${SIM_FLAG_NEEDS_ENABLED}u) != 0u && needs.header.x > 0.5;
  let rawPrevVit = readPrevVitality(i, ellStride);
  let vitSeed = select(0.78, 0.62, count == 1u);
  let prevVitality = select(vitSeed, clamp(rawPrevVit, 0.04, 1.0), rawPrevVit > 0.01);
  let urgency = select(0.0, clamp(1.0 - prevVitality, 0.0, 1.0), needsEnabled);

  let geomExp = pre.p0.x;
  let dGeomExpDx = pre.p0.y;
  let dGeomExpDy = pre.p0.z;
  let totalBeliefPrec = pre.p0.w;
  let actionAim = pre.p1.y;
  let vPrefMob = select(0.0, sim.f8.z * velScale * actionAim * (0.28 + 0.72 * urgency), needsEnabled);
  let vPref = max(pre.p1.x, vPrefMob);
  let baseCi = pre.p1.z;
  let effExposure = geomExp * gate;

  var acc: StepPeerAcc;
  acc.totalF = 0.0;
  acc.dFdbx = 0.0;
  acc.dFdby = 0.0;
  acc.dFdsx = 0.0;
  acc.dFdsy = 0.0;
  acc.dFdx = 0.0;
  acc.dFdy = 0.0;
  acc.dFdvx = 0.0;
  acc.dFdvy = 0.0;
  acc.rSocSum = 0.0;
  acc.dRSocDx = 0.0;
  acc.dRSocDy = 0.0;
  acc.sumKWSurprise = 0.0;
  acc.socialDfx = 0.0;
  acc.socialDfy = 0.0;
  acc.nearPeers = 0u;
  acc.inTrustSum = 0.0;
  acc.outTrustSum = 0.0;
  acc.kSum = 0.0;
  acc.peerGapNum = 0.0;
  acc.peerGapDen = 0.0;
  acc.parentId = -1;
  acc.bestParentW = 0.24;
  acc.bestParentEffW = 0.0;
  for (var s: u32 = 0u; s < 4u; s = s + 1u) {
    acc.topIds[s] = -1.0;
    acc.topWs[s] = 0.0;
    acc.topEffs[s] = 0.0;
  }
  acc.nUp = 0u;

  var dFdg: f32 = 0.0;

${EXACT_DENSE_LOCAL_TERMS_WGSL}

  // 7. world_likelihood + counterfactual DeltaPhi + localWorldBx/By
  let delta = (2.0 * halfExt) / f32(fieldDim);
  let invDelta = 1.0 / max(delta, 1e-5);
  let stencil = i32(ceil((3.2 * worldR) * invDelta));
  let cxCell = i32(floor((x + halfExt) * invDelta));
  let cyCell = i32(floor((y + halfExt) * invDelta));
  let gx0 = max(0, cxCell - stencil);
  let gx1 = min(i32(fieldDim) - 1, cxCell + stencil);
  let gy0 = max(0, cyCell - stencil);
  let gy1 = min(i32(fieldDim) - 1, cyCell + stencil);
  let wA = (delta * delta) / (2.0 * PI_VAL * worldR * worldR);
  let rwPrefactor = sim.f5.x * actionAim;

  var worldErr: f32 = 0.0;
  var wGradBx: f32 = 0.0;
  var wGradBy: f32 = 0.0;
  var wGradX: f32 = 0.0;
  var wGradY: f32 = 0.0;
  var rWorldSum: f32 = 0.0;
  var dRWorldSumDg: f32 = 0.0;
  var dRWorldSumDx: f32 = 0.0;
  var dRWorldSumDy: f32 = 0.0;
  var localWorldNumX: f32 = 0.0;
  var localWorldNumY: f32 = 0.0;
  var localWorldDen: f32 = 0.0;

  for (var gy: i32 = gy0; gy <= gy1; gy = gy + 1) {
    let rowG = u32(gy) * fieldDim;
    let cellY = -halfExt + (f32(gy) + 0.5) * delta;
    let dy = y - cellY;
    for (var gx: i32 = gx0; gx <= gx1; gx = gx + 1) {
      let gIdx = rowG + u32(gx);
      let cellX = -halfExt + (f32(gx) + 0.5) * delta;
      let dx = x - cellX;
      let kw = exp(-clamp((dx * dx + dy * dy) * inv2rw2, 0.0, 30.0));
      let wK = wA * kw;

      let fs = fieldState[gIdx];
      let ex = bx - fs.x;
      let ey = by - fs.y;
      let e2 = ex * ex + ey * ey;

      worldErr = worldErr + wK * e2;
      wGradBx = wGradBx + wK * ex;
      wGradBy = wGradBy + wK * ey;
      wGradX = wGradX + wK * e2 * dx;
      wGradY = wGradY + wK * e2 * dy;
      localWorldNumX = localWorldNumX + kw * fs.x;
      localWorldNumY = localWorldNumY + kw * fs.y;
      localWorldDen = localWorldDen + kw;

      let cig = baseCi * kw;
      let cellC = max(0.0, fs.w);
      let cOther = max(0.0, cellC - cig);
      let cg = cOther + cig;
      let lam = max(0.05, fs.z);
      let denAll = lam + cg;
      let denOther = lam + cOther;
      if (denAll > 1e-8 && denOther > 1e-8) {
${EXACT_DENSE_WORK_CELL_WGSL}
      }
    }
  }

  let piWorld = sim.f4.w;
  var localWorldBx = select(bx, localWorldNumX / max(localWorldDen, 1e-8), localWorldDen > 1e-8);
  var localWorldBy = select(by, localWorldNumY / max(localWorldDen, 1e-8), localWorldDen > 1e-8);

  var patchSurprise: f32 = 0.0;
  if (patchActive) {
    let dxP = x - sim.f10.x;
    let dyP = y - sim.f10.y;
    let d2P = dxP * dxP + dyP * dyP;
    let pRad = max(0.05, sim.f10.z);
    let invRp2 = 1.0 / (pRad * pRad);
    let kP = exp(-clamp(0.5 * d2P * invRp2, 0.0, 30.0));
    let piP = sim.f10.w * kP;
${EXACT_DENSE_PATCH_WGSL}

    let mixP = clamp(piP / (max(0.2, piWorld) + piP), 0.0, 1.0);
    localWorldBx = mix(localWorldBx, sim.f11.x, mixP);
    localWorldBy = mix(localWorldBy, sim.f11.y, mixP);
  }

${EXACT_DENSE_WORLD_OUTER_WGSL}

  // 8. Peer loop: exact for count <= 160, 3x3 spatial-hash + sparse ell delta for count > 160
  let velAlign = sim.f8.w;
  let senseCut2 = 16.0 * senseR * senseR;

  if (!sparseMode) {
    for (var j: u32 = 0u; j < count; j = j + 1u) {
      if (j == i) {
        ellOut[rowOff + j] = 0.0;
        continue;
      }
      evalStepPeer(
        i, j, false, ellStride, rowOff, deltaBase, dt, commCut,
        x, y, vx, vy, bx, by, sx, sy, sigma2, velScale, senseCut2,
        invRs2, inv2Rs2, spaceR, bodyR, effSpaceK, effBodyK, velAlign, ap, &acc,
      );
    }
  } else {
    let myCell = exactHashCoords(x, y, halfExt);
    let cxI = i32(myCell.x);
    let cyI = i32(myCell.y);
    let dimI = i32(EXACT_HASH_DIM);
    for (var dyCell: i32 = -1; dyCell <= 1; dyCell = dyCell + 1) {
      let ny = cyI + dyCell;
      if (ny < 0 || ny >= dimI) { continue; }
      for (var dxCell: i32 = -1; dxCell <= 1; dxCell = dxCell + 1) {
        let nx = cxI + dxCell;
        if (nx < 0 || nx >= dimI) { continue; }
        let nc = u32(ny) * EXACT_HASH_DIM + u32(nx);
        let cStart = hashBuf[${EXACT_HASH_SLOTS}u + nc];
        let cEnd = hashBuf[${EXACT_HASH_SLOTS * 2}u + nc];
        for (var slot: u32 = cStart; slot < cEnd; slot = slot + 1u) {
          let j = hashBuf[${EXACT_HASH_META_U32S}u + slot];
          if (j == i) { continue; }
          evalStepPeer(
            i, j, true, ellStride, rowOff, deltaBase, dt, commCut,
            x, y, vx, vy, bx, by, sx, sy, sigma2, velScale, senseCut2,
            invRs2, inv2Rs2, spaceR, bodyR, effSpaceK, effBodyK, velAlign, ap, &acc,
          );
        }
      }
    }
    ellOut[deltaBase] = f32(acc.nUp);
  }

  let socialNorm = select(1.0, min(1.0, 14.0 / max(1.0, f32(acc.nearPeers))), count > 150u);
  acc.dFdx = acc.dFdx + acc.socialDfx * socialNorm;
  acc.dFdy = acc.dFdy + acc.socialDfy * socialNorm;

  // 9. agency_empowerment
  let worldResp = sim.f6.w * rWorldSum;
  let socialResp = acc.rSocSum;
  let responsiveness = safeTanh(worldResp + sim.f7.x * socialResp);
  let empowerment = clamp(actionAim * responsiveness, 0.0, 1.0);
  let agencyDeficit = max(0.0, ap.ePref - empowerment);
  let kappaE = sim.f7.y;
${EXACT_DENSE_AGENCY_OUTER_WGSL}

  // 10. Arena & belief disk bounds
${EXACT_DENSE_BOUNDS_LOCAL_WGSL}

  // 10b. Opt-in Needs layer (auto-derived from LEVEL1C_TERMS.needs_foraging)
  var vitalityOut: f32 = 0.0;
  if (needsEnabled) {
    let cDist = NEEDS_DIST_WEIGHT / max(0.6, arenaR);
    let kappaNeed = (NEEDS_PULL_BASE + NEEDS_PULL_URGENCY * urgency) / cDist;
    let kappaGNeed = NEEDS_GATE_BASE + NEEDS_GATE_URGENCY * urgency;

    let siteCount = min(6u, u32(round(max(0.0, needs.header.y))));
    var intake: f32 = 0.0;
    var siteX: array<f32, 6>;
    var siteY: array<f32, 6>;
    var siteReward: array<f32, 6>;

    for (var sIdx: u32 = 0u; sIdx < siteCount; sIdx = sIdx + 1u) {
      let prt = needs.sites[sIdx].posRadThresh;
      let em = needs.sites[sIdx].energyMeta;
      let sRad = max(0.05, prt.z);
      let dxS = x - prt.x;
      let dyS = y - prt.y;
      let dS = sqrt(dxS * dxS + dyS * dyS);
      let eFrac = clamp(em.x / max(em.y, 0.1), 0.0, 1.0);
      let lastYield = clamp(em.z, 0.0, 1.0);
      let isStubborn = em.w >= 0.5;
      let feas = select(
        1.05,
        0.25 + 1.25 * lastYield + NEEDS_STUBBORN_SOCIAL_COEF * clamp(socialResp, 0.0, 1.0),
        isStubborn,
      );
      let reward = select(1.0, 1.35, isStubborn) * eFrac * feas;
      siteX[sIdx] = prt.x;
      siteY[sIdx] = prt.y;
      siteReward[sIdx] = reward;

      if (dS < sRad && em.x > 0.02) {
        let falloff = 1.0 - dS / sRad;
        let gainRate = select(0.34, 0.46, isStubborn);
        let siteWork = (0.35 + 0.65 * gate) * (0.4 + 0.6 * actionAim);
        intake = intake + gainRate * lastYield * (0.55 + 0.45 * falloff) * siteWork;
      }
    }

${EXACT_DENSE_SITE_TERMS_WGSL}

    let cruiseDen = max(0.08, sim.f8.z * velScale);
    let speedFrac = length(vec2<f32>(vx, vy)) / cruiseDen;
    let drain = 0.02 + 0.014 * min(2.0, speedFrac);
    vitalityOut = clamp(prevVitality + dt * (intake - drain), 0.04, 1.0);
  }

  // ---- Telemetry Output (includes top-4 peers in t4/t5; t3.w stores Vitality when Needs ON) ----
  let inTrust = select(0.0, acc.inTrustSum / acc.kSum, acc.kSum > 0.05);
  let outTrust = select(0.0, acc.outTrustSum / acc.kSum, acc.kSum > 0.05);
  let xiPeers = select(0.0, clamp(acc.peerGapNum / acc.peerGapDen, 0.0, 1.5), acc.peerGapDen > 1e-6);
  let netFx = -sim.f9.x * acc.dFdx;
  let netFy = -sim.f9.x * acc.dFdy;

  writeTelem(
    i,
    ellStride,
    AgentTelem(
      vec4<f32>(worldResp, socialResp, acc.totalF, totalBeliefPrec),
      vec4<f32>(worldErr, inTrust, outTrust, f32(acc.parentId)),
      vec4<f32>(localWorldBx, localWorldBy, select(0.0, acc.bestParentW, acc.parentId >= 0), acc.bestParentEffW),
      vec4<f32>(netFx, netFy, xiPeers, vitalityOut),
      vec4<f32>(acc.topIds[0], acc.topWs[0], acc.topIds[1], acc.topWs[1]),
      vec4<f32>(acc.topIds[2], acc.topWs[2], acc.topIds[3], acc.topWs[3]),
    ),
  );

  // ---- Synchronous Gradient-Descent State Integration ----
  let nB1 = randSigned(noiseSeed + 11u);
  let nB2 = randSigned(noiseSeed + 23u);
  let nX1 = randSigned(noiseSeed + 37u);
  let nX2 = randSigned(noiseSeed + 53u);

  let kRate = 0.22 + 1.65 * sigma2;
  var dbxStep = -dt * kRate * acc.dFdbx + 0.5 * nB1 * dt * sim.f9.z;
  var dbyStep = -dt * kRate * acc.dFdby + 0.5 * nB2 * dt * sim.f9.z;
  let dbM = length(vec2<f32>(dbxStep, dbyStep));
  if (dbM > 0.12) {
    dbxStep = (dbxStep / dbM) * 0.12;
    dbyStep = (dbyStep / dbM) * 0.12;
  }
  let bxNext = select(clamp(bx + dbxStep, -1.2, 1.2), bx, beliefPinned);
  let byNext = select(clamp(by + dbyStep, -1.2, 1.2), by, beliefPinned);

  let b0xNext = select(b0x + dt * sim.f4.x * (bxNext - b0x), b0x, beliefPinned);
  let b0yNext = select(b0y + dt * sim.f4.x * (byNext - b0y), b0y, beliefPinned);

  var dsxStep = -dt * 1.6 * acc.dFdsx;
  var dsyStep = -dt * 1.6 * acc.dFdsy;
  let dsM = length(vec2<f32>(dsxStep, dsyStep));
  if (dsM > 0.14) {
    dsxStep = (dsxStep / dsM) * 0.14;
    dsyStep = (dsyStep / dsM) * 0.14;
  }
  let sxNext = clamp(sx + dsxStep, -1.2, 1.2);
  let syNext = clamp(sy + dsyStep, -1.2, 1.2);

  let dq = clamp(-dt * sim.f8.y * dFdg, -0.35, 0.35);
  let gateLogitNext = clamp(gateLogit + dq, GATE_LOGIT_MIN, GATE_LOGIT_MAX);

  var ax = -sim.f9.x * acc.dFdx * velScale - 1.15 * acc.dFdvx * velScale + nX1 * sim.f9.y * 4.0 * velScale;
  var ay = -sim.f9.x * acc.dFdy * velScale - 1.15 * acc.dFdvy * velScale + nX2 * sim.f9.y * 4.0 * velScale;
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

  let piW = piWorld * effExposure;
  let socEnergy = (ap.piBms * INV_Z0) * (acc.sumKWSurprise * socialNorm);
  let vol = MIN_SIG2 + piW * (0.19 + 2.2 * worldErr) + 0.75 * socEnergy + patchSurprise;
  let targetSig2 = clamp(vol / totalBeliefPrec, MIN_SIG2, MAX_SIG2);
  let sig2Next = select(
    clamp(sigma2 + dt * 1.6 * (targetSig2 - sigma2), MIN_SIG2, MAX_SIG2),
    clamp(pinnedSig2, MIN_SIG2, MAX_SIG2),
    pinnedSig2 > 0.0,
  );

  let maskGapNext = clamp(0.5 * length(vec2<f32>(sxNext - bxNext, syNext - byNext)), 0.0, 1.0);

  agentsOut[i] = Agent(
    vec4<f32>(xNext, yNext, vxNext, vyNext),
    vec4<f32>(bxNext, byNext, sxNext, syNext),
    vec4<f32>(b0xNext, b0yNext, sig2Next, gateLogitNext),
    vec4<f32>(empowerment, maskGapNext, geomExp, groupTag),
  );
}
`;

// ---------------------------------------------------------------------------
// 4. Exact-Dense Field Advance: Exponential-Euler Relaxation + Paint (2 storage)
// ---------------------------------------------------------------------------
export const DENSE_ADVANCE_FIELD_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read_write> fieldState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fieldWork: array<vec4<f32>>;

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_advance_field(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let fieldDim = max(8u, (sim.u0.w >> 8u) & 0xffu);
  if (g >= fieldDim * fieldDim) {
    return;
  }

  let gx = g % fieldDim;
  let gy = g / fieldDim;
  let halfExt = sim.f0.w;
  let delta = (2.0 * halfExt) / f32(fieldDim);
  let cx = -halfExt + (f32(gx) + 0.5) * delta;
  let cy = -halfExt + (f32(gy) + 0.5) * delta;

  let cur = fieldState[g];
  var zx = cur.x;
  var zy = cur.y;
  let lam = max(0.05, cur.z);
  let cSum = max(0.0, cur.w);
  let fw = fieldWork[g];

  let dt = sim.f0.x;
  if (dt > 0.0) {
    let rate = lam + cSum;
    let invRate = select(0.0, 1.0 / rate, rate > 1e-6);
    let eqX = (lam * fw.x + fw.z) * invRate;
    let eqY = (lam * fw.y + fw.w) * invRate;
    let decay = exp(-clamp(rate * dt, 0.0, 20.0));
    zx = eqX + (zx - eqX) * decay;
    zy = eqY + (zy - eqY) * decay;
  }

  if ((sim.u0.z & ${SIM_FLAG_PAINT_ACTIVE}u) != 0u && sim.f13.y > 0.0) {
    let pdx = cx - sim.f12.z;
    let pdy = cy - sim.f12.w;
    let pRad = max(0.02, sim.f13.x);
    let w = exp(-clamp((pdx * pdx + pdy * pdy) / (2.0 * pRad * pRad), 0.0, 30.0)) * clamp(sim.f13.y, 0.0, 1.0);
    zx = mix(zx, sim.f13.z, w);
    zy = mix(zy, sim.f13.w, w);
  }

  let alpha = clamp(cSum / max(lam + cSum, 1e-6), 0.0, 1.0);
  fieldState[g] = vec4<f32>(zx, zy, lam, alpha);
}
`;

// ---------------------------------------------------------------------------
// 5. Exact-Dense GPU Trail Update + Edge & Motion Trail Vertex Builder (7 storage)
// ---------------------------------------------------------------------------
export const DENSE_BUILD_EDGES_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}
${WGSL_COLOR_HELPERS}

struct EdgeVertex {
  pos: vec2<f32>,
  pad: vec2<f32>,
  color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agents: array<Agent>;
@group(0) @binding(2) var<storage, read> preTelem: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> selMask: array<u32>;
@group(0) @binding(4) var<storage, read_write> trails: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> edgeVerts: array<EdgeVertex>;
@group(0) @binding(6) var<storage, read> overrides: array<AgentOverride>;
@group(0) @binding(7) var<storage, read_write> ringMeta: array<vec4<f32>>;

fn readTelem(idx: u32, ellStride: u32) -> AgentTelem {
  let base = ellStride * ${EXACT_PRETELEM_VEC4S_PRE}u + idx * ${EXACT_PRETELEM_VEC4S_TELEM}u;
  return AgentTelem(
    preTelem[base],
    preTelem[base + 1u],
    preTelem[base + 2u],
    preTelem[base + 3u],
    preTelem[base + 4u],
    preTelem[base + 5u],
  );
}

fn appendTrail(i: u32, px: f32, py: f32, stepIdx: u32) {
  let base = i * ${EXACT_TRAIL_STRIDE_VEC2}u;
  var tCount = u32(clamp(round(trails[base].x), 0.0, f32(${EXACT_TRAIL_LEN}u)));
  if (trails[base].x < 0.5 || (stepIdx == 1u && tCount == 0u)) {
    trails[base] = vec2<f32>(1.0, 0.0);
    trails[base + 1u] = vec2<f32>(px, py);
    return;
  }
  if (tCount < ${EXACT_TRAIL_LEN}u) {
    tCount = tCount + 1u;
    trails[base + tCount] = vec2<f32>(px, py);
    trails[base] = vec2<f32>(f32(tCount), 0.0);
  } else {
    for (var k: u32 = 1u; k < ${EXACT_TRAIL_LEN}u; k = k + 1u) {
      trails[base + k] = trails[base + k + 1u];
    }
    trails[base + ${EXACT_TRAIL_LEN}u] = vec2<f32>(px, py);
    trails[base] = vec2<f32>(f32(${EXACT_TRAIL_LEN}u), 0.0);
  }
}

fn writeSeg(
  baseV: u32,
  segIdx: u32,
  p0: vec2<f32>,
  p1: vec2<f32>,
  col: vec4<f32>,
) {
  let v0 = baseV + segIdx * 2u;
  edgeVerts[v0] = EdgeVertex(p0, vec2<f32>(0.0, 0.0), col);
  edgeVerts[v0 + 1u] = EdgeVertex(p1, vec2<f32>(0.0, 0.0), col);
}

@compute @workgroup_size(${DENSE_WG_SIZE})
fn dense_build_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let count = sim.u0.x;
  if (i >= count) {
    return;
  }

  let ellStride = max(1u, (sim.u0.w >> 16u) & 0xffffu);
  let segStride = select(${EXACT_EDGE_SEGS_PER_AGENT}u, ${EXACT_LARGE_EDGE_SEGS_PER_AGENT}u, count > 160u);
  let baseV = i * segStride * 2u;
  let zeroV = EdgeVertex(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 0.0));
  for (var v: u32 = 0u; v < segStride * 2u; v = v + 1u) {
    edgeVerts[baseV + v] = zeroV;
  }

  let a = agents[i];
  let tm = readTelem(i, ellStride);
  let flags = sim.u0.z;
  let commCut = (flags & ${SIM_FLAG_COMM_CUT}u) != 0u;
  let errorsOn = (flags & ${SIM_FLAG_ERRORS_ON}u) != 0u;
  let recordTrail = (flags & ${SIM_FLAG_RECORD_TRAIL}u) != 0u;
  let senseR = max(1e-4, sim.f1.x);
  let inv2Rs2 = 0.5 / (senseR * senseR);
  let posA = a.posVel.xy;
  let selI = selMask[i] > 0u;
  let effCutoff = select(0.08, 0.12, count > 32u);

  let strain = clamp(tm.t1.x * 0.65 + clamp(a.stateTag.y, 0.0, 1.5) * 0.45, 0.0, 1.0);
  let ovFlags = u32(round(max(0.0, overrides[i].ov2.w)));
  let needsOn = (flags & ${SIM_FLAG_NEEDS_ENABLED}u) != 0u;
  let metaBits = select(0u, 1u, selI) | select(0u, 4u, (ovFlags & 2u) != 0u) | select(0u, 8u, (ovFlags & 1u) != 0u);
  let vitalityOut = select(-1.0, clamp(tm.t3.w, 0.0, 1.0), needsOn);
  ringMeta[i] = vec4<f32>(strain, f32(metaBits), vitalityOut, 0.0);

  if (recordTrail) {
    appendTrail(i, posA.x, posA.y, sim.u0.y);
  }

  var segIdx: u32 = 0u;

  if (!commCut) {
    let parentId = i32(round(tm.t1.w));
    if (parentId >= 0 && u32(parentId) < count && u32(parentId) != i) {
      let pIdx = u32(parentId);
      let b = agents[pIdx];
      let effW = tm.t2.w;
      let isSel = selI || (selMask[pIdx] > 0u);

      if (errorsOn) {
        let dbx = a.beliefSpeech.x - b.beliefSpeech.z;
        let dby = a.beliefSpeech.y - b.beliefSpeech.w;
        let err = clamp((0.5 * (dbx * dbx + dby * dby)) / 1.1, 0.0, 1.0);
        if (err >= 0.14 || isSel) {
          let col = vec4<f32>(251.0 / 255.0, 146.0 / 255.0, 60.0 / 255.0, 0.08 + 0.65 * err * effW);
          writeSeg(baseV, segIdx, posA, b.posVel.xy, col);
          segIdx = segIdx + 1u;
        }
      } else {
        let alpha = select(
          clamp(0.16 + 0.45 * effW, 0.14, 0.56),
          clamp(0.18 + 0.55 * effW, 0.18, 0.72),
          isSel,
        );
        var rgb = vec3<f32>(0.0);
        if (a.stateTag.y > 0.16) {
          rgb = vec3<f32>(192.0 / 255.0, 132.0 / 255.0, 252.0 / 255.0);
        } else {
          rgb = beliefColor(0.5 * (a.beliefSpeech.zw + b.beliefSpeech.zw));
        }
        writeSeg(baseV, segIdx, posA, b.posVel.xy, vec4<f32>(rgb, alpha));
        segIdx = segIdx + 1u;
      }
    }

    var topPeers = array<vec2<f32>, 4>(tm.t4.xy, tm.t4.zw, tm.t5.xy, tm.t5.zw);
    let maxPeers = select(4u, 2u, count > 160u);
    for (var slot: u32 = 0u; slot < maxPeers; slot = slot + 1u) {
      if (segIdx >= segStride) {
        break;
      }
      let tp = topPeers[slot];
      let peerId = i32(round(tp.x));
      if (tp.x < -0.5 || peerId < 0 || u32(peerId) >= count || u32(peerId) == i || peerId == parentId) {
        continue;
      }
      let j = u32(peerId);
      let w = tp.y;
      let b = agents[j];
      let dx = posA.x - b.posVel.x;
      let dy = posA.y - b.posVel.y;
      let K = exp(-clamp((dx * dx + dy * dy) * inv2Rs2, 0.0, 30.0));
      let effW = w * K;
      if (w < 0.14 || effW < effCutoff) {
        continue;
      }
      let isSel = selI || (selMask[j] > 0u);

      if (errorsOn) {
        let dbx = a.beliefSpeech.x - b.beliefSpeech.z;
        let dby = a.beliefSpeech.y - b.beliefSpeech.w;
        let err = clamp((0.5 * (dbx * dbx + dby * dby)) / 1.1, 0.0, 1.0);
        if (err >= 0.14 || isSel) {
          let col = vec4<f32>(251.0 / 255.0, 146.0 / 255.0, 60.0 / 255.0, 0.08 + 0.65 * err * effW);
          writeSeg(baseV, segIdx, posA, b.posVel.xy, col);
          segIdx = segIdx + 1u;
        }
      } else {
        let alpha = select(
          clamp(0.05 + 0.24 * effW, 0.04, 0.28),
          clamp(0.18 + 0.55 * effW, 0.18, 0.72),
          isSel,
        );
        let rgb = beliefColor(0.5 * (a.beliefSpeech.zw + b.beliefSpeech.zw));
        writeSeg(baseV, segIdx, posA, b.posVel.xy, vec4<f32>(rgb, alpha));
        segIdx = segIdx + 1u;
      }
    }
  }

  // Motion trail segments
  let tBase = i * ${EXACT_TRAIL_STRIDE_VEC2}u;
  let tCount = u32(clamp(round(trails[tBase].x), 0.0, f32(${EXACT_TRAIL_LEN}u)));
  if (tCount >= 2u) {
    let maxTrailSegs = select(tCount - 1u, min(tCount - 1u, 6u), count > 160u);
    let startK = tCount - maxTrailSegs;
    let trailRgb = beliefColor(a.beliefSpeech.xy);
    let baseAlpha = select(0.22, 0.14, count > 160u);
    for (var k: u32 = startK; k < tCount && segIdx < segStride; k = k + 1u) {
      let p0 = trails[tBase + k];
      let p1 = trails[tBase + k + 1u];
      let fade = f32(k - startK + 1u) / f32(maxTrailSegs);
      let tAlpha = select(baseAlpha, baseAlpha * (0.35 + 0.65 * fade), count > 160u);
      writeSeg(baseV, segIdx, p0, p1, vec4<f32>(trailRgb, tAlpha));
      segIdx = segIdx + 1u;
    }
  }
}
`;

export const EXACT_DENSE_WGSL_SHADERS = {
  denseHashClear: DENSE_HASH_CLEAR_WGSL,
  denseHashCount: DENSE_HASH_COUNT_WGSL,
  denseHashScan: DENSE_HASH_SCAN_WGSL,
  denseHashScatter: DENSE_HASH_SCATTER_WGSL,
  denseScatterEll: DENSE_SCATTER_ELL_WGSL,
  densePrepass: DENSE_PREPASS_WGSL,
  denseSplatField: DENSE_SPLAT_FIELD_WGSL,
  denseStepAgents: DENSE_STEP_AGENTS_WGSL,
  denseAdvanceField: DENSE_ADVANCE_FIELD_WGSL,
  denseBuildEdges: DENSE_BUILD_EDGES_WGSL,
} as const;
