/**
 * Exact-Dense WebGPU WGSL Compute Shaders for Spirit Realm Level 1c
 * (`src/gpu/exactDenseShaders.ts`).
 *
 * Designed for 1:1 mathematical parity with `level1cModel.ts` (`N = 24 .. 1280` agents)
 * completely on the GPU, staying strictly within WebGPU's baseline
 * `maxStorageBuffersPerShaderStage = 8` limit:
 *   1. `DENSE_PREPASS_WGSL`       — (4 storage) Exact 8-ray horizon transmittance + `sumKW` + `totalBeliefPrec` + `vPref` + `baseC`.
 *   2. `DENSE_SPLAT_FIELD_WGSL`   — (4 storage) Exact `16x16` / `32x32` Gaussian field splat (`fieldState.w = cSum`) + `evalLambda` + `envBaseline`.
 *   3. `DENSE_STEP_AGENTS_WGSL`   — (8 storage) Full 1:1 VFE gradient descent + `N x N` trust logit relaxation + Laplace `sigma2` + telemetry (w/ top-4 peers).
 *   4. `DENSE_ADVANCE_FIELD_WGSL` — (2 storage) Exponential-Euler field relaxation + Paint World brush + restores `fieldState.w = alpha`.
 *   5. `DENSE_BUILD_EDGES_WGSL`   — (5 storage) Trail ring-buffer update + GPU-side peer/branch edges + motion trail `EdgeVertex` builder.
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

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
  SIM_FLAG_PAINT_ACTIVE,
  SIM_FLAG_PATCH_ACTIVE,
  SIM_FLAG_RECORD_TRAIL,
  WGSL_COLOR_HELPERS,
  WGSL_COMMON_STRUCTS,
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

const WGSL_EXACT_STRUCTS = /* wgsl */ `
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
// 1. Exact-Dense Prepass: 8-Ray Horizon Transmittance & Precision Setup
// ---------------------------------------------------------------------------
export const DENSE_PREPASS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

const INV_Z0: f32 = 0.16666667;
const SIGMA_REF2: f32 = 0.3;
const MIN_SIG2: f32 = 0.015;
const MAX_SIG2: f32 = 0.9;
const GATE_LOGIT_MIN: f32 = -4.5;
const GATE_LOGIT_MAX: f32 = 4.5;
const BETA_OCC: f32 = 2.2;
const OCC_EPS_D2: f32 = 0.0004;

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
@group(0) @binding(4) var<storage, read_write> preOut: array<AgentPre>;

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

  var tauRay = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var dTauDx = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var dTauDy = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

  var sumKW: f32 = 0.0;
  var nearPeers: u32 = 0u;
  let rowOff = i * ellStride;

  for (var j: u32 = 0u; j < count; j = j + 1u) {
    if (j == i) {
      continue;
    }
    let b = agentsIn[j];
    let dx = x - b.posVel.x;
    let dy = y - b.posVel.y;
    let d2 = dx * dx + dy * dy;

    if (d2 < occCut2) {
      let kOcc = exp(-clamp(d2 * inv2rw2, 0.0, 30.0));
      let invREps = 1.0 / sqrt(d2 + OCC_EPS_D2);
      let dxHat = dx * invREps;
      let dyHat = dy * invREps;
      let dKOccDx = -invRw2 * kOcc * dx;
      let dKOccDy = -invRw2 * kOcc * dy;

      for (var m: u32 = 0u; m < 8u; m = m + 1u) {
        let ux = RAY_UX[m];
        let uy = RAY_UY[m];
        let cm = -(dxHat * ux + dyHat * uy);
        if (cm > 0.0) {
          let dCmDx = -(ux + cm * dxHat) * invREps;
          let dCmDy = -(uy + cm * dyHat) * invREps;
          let c2 = cm * cm;
          let wm = c2 * c2;
          let dWm = 4.0 * c2 * cm;
          tauRay[m] = tauRay[m] + kOcc * wm;
          dTauDx[m] = dTauDx[m] + dKOccDx * wm + kOcc * dWm * dCmDx;
          dTauDy[m] = dTauDy[m] + dKOccDy * wm + kOcc * dWm * dCmDy;
        }
      }
    }

    if (!commCut && d2 < senseCut2) {
      let K = exp(-clamp(d2 * inv2Rs2, 0.0, 30.0));
      if (K > 0.005) {
        nearPeers = nearPeers + 1u;
      }
      let w = clamp(sigmoid(ellIn[rowOff + j]), 1e-7, 1.0 - 1e-7);
      sumKW = sumKW + K * w;
    }
  }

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

  let socialNorm = select(1.0, min(1.0, 14.0 / max(1.0, f32(nearPeers))), count > 150u);
  let effSumKW = sumKW * socialNorm;
  let effExposure = geomExp * gate;

  let piWorld = sim.f4.w;
  let etaW = sim.f5.x;
  let actionAim = 1.0 / (1.0 + sigma2 / SIGMA_REF2);
  let totalBeliefPrec = max(1e-4, ap.piSelf + piWorld * effExposure + (ap.piBms * INV_Z0) * effSumKW);
  let speechPrec = ap.piAuth + (ap.piConformity * INV_Z0) * effSumKW;
  let authJacobian = select(1.0, ap.piAuth / speechPrec, speechPrec > 1e-8);
  let vPref = sim.f8.z * velScale * actionAim * authJacobian;
  let baseC = etaW * actionAim * effExposure;

  preOut[i] = AgentPre(
    vec4<f32>(geomExp, dGeomExpDx, dGeomExpDy, totalBeliefPrec),
    vec4<f32>(vPref, actionAim, baseC, sumKW),
  );
}
`;

// ---------------------------------------------------------------------------
// 2. Exact-Dense Field Splat + Terrain Lambda & Env Baseline (4 storage)
// ---------------------------------------------------------------------------
export const DENSE_SPLAT_FIELD_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read> preIn: array<AgentPre>;
@group(0) @binding(3) var<storage, read_write> fieldState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fieldWork: array<vec4<f32>>;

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

  var cSum: f32 = 0.0;
  var sX: f32 = 0.0;
  var sY: f32 = 0.0;

  for (var j: u32 = 0u; j < count; j = j + 1u) {
    let baseCj = preIn[j].p1.z;
    if (baseCj <= 1e-12) {
      continue;
    }
    let aj = agentsIn[j];
    let dx = aj.posVel.x - cx;
    let dy = aj.posVel.y - cy;
    let d2 = dx * dx + dy * dy;
    if (d2 >= splatCut2) {
      continue;
    }
    let ckg = baseCj * exp(-clamp(d2 * inv2rw2, 0.0, 30.0));
    cSum = cSum + ckg;
    sX = sX + ckg * aj.beliefSpeech.z;
    sY = sY + ckg * aj.beliefSpeech.w;
  }

  // Temporarily pack cSum in fieldState[g].w for dense_step_agents;
  // dense_advance_field restores .w = alpha before rendering.
  let cur = fieldState[g];
  fieldState[g] = vec4<f32>(cur.x, cur.y, lam, cSum);
  fieldWork[g] = vec4<f32>(envX, envY, sX, sY);
}
`;

// ---------------------------------------------------------------------------
// 3. Exact-Dense Level 1c VFE Agent Physics + Trust + Telemetry (8 storage)
// ---------------------------------------------------------------------------
export const DENSE_STEP_AGENTS_WGSL = /* wgsl */ `
${WGSL_COMMON_STRUCTS}
${WGSL_EXACT_STRUCTS}

const Z0: f32 = 6.0;
const INV_Z0: f32 = 0.16666667;
const MIN_SIG2: f32 = 0.015;
const MAX_SIG2: f32 = 0.9;
const RING_R0: f32 = 0.78;
const BIN_M: f32 = 0.88;
const BIN_K: f32 = 4.0;
const BODY_K: f32 = 56.0;
const SPACE_K: f32 = 16.0;
const ARENA_K: f32 = 9.0;
const BELIEF_BOUND_R: f32 = 1.15;
const BELIEF_BOUND_K: f32 = 8.0;
const SPEED_WELL_K: f32 = 28.0;
const GATE_LOGIT_MIN: f32 = -4.5;
const GATE_LOGIT_MAX: f32 = 4.5;
const PRIOR_LOGIT_BIAS: f32 = -0.15;
const PI_VAL: f32 = 3.14159265359;

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read> agentsIn: array<Agent>;
@group(0) @binding(2) var<storage, read_write> agentsOut: array<Agent>;
@group(0) @binding(3) var<storage, read> ellIn: array<f32>;
@group(0) @binding(4) var<storage, read_write> ellOut: array<f32>;
@group(0) @binding(5) var<storage, read> overrides: array<AgentOverride>;
@group(0) @binding(6) var<storage, read> preIn: array<AgentPre>;
@group(0) @binding(7) var<storage, read> fieldState: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> telemOut: array<AgentTelem>;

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

  let a = agentsIn[i];
  let ov = overrides[i];
  let ap = resolveExactParams(ov, sim);
  let pre = preIn[i];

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
  let noiseSeed = i * 747796405u + sim.u0.y * 2891336453u;

  // Drift mode when Active Inference loop is OFF
  if (!loopEnabled) {
    let r1 = randSigned(noiseSeed + 1u);
    let r2 = randSigned(noiseSeed + 9u);
    var nvx = vx * 0.96 + r1 * 0.125 * velScale * dt * 8.0;
    var nvy = vy * 0.96 + r2 * 0.125 * velScale * dt * 8.0;

    for (var j: u32 = 0u; j < count; j = j + 1u) {
      if (j == i) {
        ellOut[rowOff + j] = 0.0;
        continue;
      }
      ellOut[rowOff + j] = ellIn[rowOff + j];
      let b = agentsIn[j];
      let dx = x - b.posVel.x;
      let dy = y - b.posVel.y;
      let d2 = dx * dx + dy * dy;
      if (d2 < bodyR * bodyR && d2 > 1e-10) {
        let d = sqrt(d2);
        let push = (effBodyK * (bodyR - d)) / d;
        nvx = nvx + dt * sim.f9.x * push * dx;
        nvy = nvy + dt * sim.f9.x * push * dy;
      }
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
    agentsOut[i] = Agent(
      vec4<f32>(xDrift, yDrift, nvx, nvy),
      vec4<f32>(bx, by, sx, sy),
      vec4<f32>(b0x, b0y, sigma2, gateLogit),
      vec4<f32>(a.stateTag.x, maskGapDrift, pre.p0.x, groupTag),
    );
    telemOut[i] = AgentTelem(
      vec4<f32>(0.0, 0.0, 0.0, pre.p0.w),
      vec4<f32>(0.0, 0.0, 0.0, -1.0),
      vec4<f32>(bx, by, 0.0, 0.0),
      vec4<f32>(0.0, 0.0, 0.0, 0.0),
      vec4<f32>(-1.0, 0.0, -1.0, 0.0),
      vec4<f32>(-1.0, 0.0, -1.0, 0.0),
    );
    return;
  }

  // ---- Active Inference VFE Gradient Accumulators ----
  let geomExp = pre.p0.x;
  let dGeomExpDx = pre.p0.y;
  let dGeomExpDy = pre.p0.z;
  let totalBeliefPrec = pre.p0.w;
  let vPref = pre.p1.x;
  let actionAim = pre.p1.y;
  let baseCi = pre.p1.z;
  let effExposure = geomExp * gate;

  var totalF: f32 = 0.0;
  var dFdbx: f32 = 0.0;
  var dFdby: f32 = 0.0;
  var dFdsx: f32 = 0.0;
  var dFdsy: f32 = 0.0;
  var dFdx: f32 = 0.0;
  var dFdy: f32 = 0.0;
  var dFdvx: f32 = 0.0;
  var dFdvy: f32 = 0.0;
  var dFdg: f32 = 0.0;

  // 1. identity_anchor
  let dxId = bx - b0x;
  let dyId = by - b0y;
  totalF = totalF + 0.5 * ap.piSelf * (dxId * dxId + dyId * dyId);
  dFdbx = dFdbx + ap.piSelf * dxId;
  dFdby = dFdby + ap.piSelf * dyId;

  // 2. authenticity_cost
  let sMinusBx = sx - bx;
  let sMinusBy = sy - by;
  totalF = totalF + 0.5 * ap.piAuth * (sMinusBx * sMinusBx + sMinusBy * sMinusBy);
  dFdsx = dFdsx + ap.piAuth * sMinusBx;
  dFdsy = dFdsy + ap.piAuth * sMinusBy;
  dFdbx = dFdbx - ap.piAuth * sMinusBx;
  dFdby = dFdby - ap.piAuth * sMinusBy;

  // 3. conviction_ring
  let kRing = sim.f4.y;
  if (kRing > 0.0) {
    let diff = bx * bx + by * by - RING_R0 * RING_R0;
    totalF = totalF + 0.25 * kRing * diff * diff;
    dFdbx = dFdbx + kRing * diff * bx;
    dFdby = dFdby + kRing * diff * by;
  }

  // 4. binary_worldview
  let gBinary = sim.f4.z;
  if (gBinary > 0.0) {
    totalF = totalF + gBinary * (0.5 * bx * bx - (BIN_M / BIN_K) * logCosh(BIN_K * bx) + 0.75 * by * by);
    dFdbx = dFdbx + gBinary * (bx - BIN_M * safeTanh(BIN_K * bx));
    dFdby = dFdby + gBinary * 1.5 * by;
  }

  // 5. kinetic_self_propulsion
  let vNorm2 = (vx * vx + vy * vy) * invVelScale2;
  let vPrefNorm2 = (vPref * vPref) * invVelScale2;
  let vDiff = vNorm2 - vPrefNorm2;
  totalF = totalF + 0.25 * SPEED_WELL_K * vDiff * vDiff;
  dFdvx = dFdvx + SPEED_WELL_K * vDiff * (vx / velScale);
  dFdvy = dFdvy + SPEED_WELL_K * vDiff * (vy / velScale);

  // 6. sensory_gate_kl
  totalF = totalF + sim.f7.w * bernoulliKLProb(gate, ap.g0);
  dFdg = dFdg + sim.f7.w * dBernoulliKLProb(gate, ap.g0);

  // 7. world_likelihood + counterfactual DeltaPhi + localWorldBx/By
  //    (reads cSum directly from fieldState[gIdx].w written by dense_splat_field)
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
        let invDenAll = 1.0 / denAll;
        let alphaAll = cg * invDenAll;
        let alphaOther = cOther / denOther;
        let dPhi = ((lam * lam * cig * invDenAll) / denOther) * (alphaAll + alphaOther);
        rWorldSum = rWorldSum + wA * dPhi;
        let dfDc = 2.0 * lam * lam * cg * invDenAll * invDenAll * invDenAll;
        dRWorldSumDg = dRWorldSumDg + wA * dfDc * (rwPrefactor * geomExp * kw);
        dRWorldSumDx = dRWorldSumDx + wA * dfDc * (rwPrefactor * gate * kw * (dGeomExpDx - geomExp * dx * invRw2));
        dRWorldSumDy = dRWorldSumDy + wA * dfDc * (rwPrefactor * gate * kw * (dGeomExpDy - geomExp * dy * invRw2));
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
    let dbxP = bx - sim.f11.x;
    let dbyP = by - sim.f11.y;
    let errSqP = dbxP * dbxP + dbyP * dbyP;
    patchSurprise = piP * errSqP;
    let errP = 0.5 * errSqP;
    totalF = totalF + piP * errP;
    dFdbx = dFdbx + piP * dbxP;
    dFdby = dFdby + piP * dbyP;
    dFdx = dFdx - piP * errP * dxP * invRp2;
    dFdy = dFdy - piP * errP * dyP * invRp2;

    let mixP = clamp(piP / (max(0.2, piWorld) + piP), 0.0, 1.0);
    localWorldBx = mix(localWorldBx, sim.f11.x, mixP);
    localWorldBy = mix(localWorldBy, sim.f11.y, mixP);
  }

  let piWorldEff = piWorld * effExposure;
  totalF = totalF + 0.5 * piWorldEff * worldErr;
  dFdbx = dFdbx + piWorldEff * wGradBx;
  dFdby = dFdby + piWorldEff * wGradBy;
  dFdx = dFdx - 0.5 * piWorldEff * invRw2 * wGradX + 0.5 * piWorld * gate * worldErr * dGeomExpDx;
  dFdy = dFdy - 0.5 * piWorldEff * invRw2 * wGradY + 0.5 * piWorld * gate * worldErr * dGeomExpDy;
  dFdg = dFdg + 0.5 * piWorld * geomExp * worldErr;

  // 8. Exact peer loop: social_belief_bms + social_conformity + rSoc + body_space + trust + telemetry
  let velAlign = sim.f8.w;
  var rSocSum: f32 = 0.0;
  var dRSocDx: f32 = 0.0;
  var dRSocDy: f32 = 0.0;
  var sumKWSurprise: f32 = 0.0;
  var socialDfx: f32 = 0.0;
  var socialDfy: f32 = 0.0;
  var nearPeers: u32 = 0u;

  var inTrustSum: f32 = 0.0;
  var outTrustSum: f32 = 0.0;
  var kSum: f32 = 0.0;
  var peerGapNum: f32 = 0.0;
  var peerGapDen: f32 = 0.0;

  var parentId: i32 = -1;
  var bestParentW: f32 = 0.24;
  var bestParentEffW: f32 = 0.0;

  var topIds = array<f32, 4>(-1.0, -1.0, -1.0, -1.0);
  var topWs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var topEffs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  let senseCut2 = 16.0 * senseR * senseR;

  for (var j: u32 = 0u; j < count; j = j + 1u) {
    if (j == i) {
      ellOut[rowOff + j] = 0.0;
      continue;
    }

    let b = agentsIn[j];
    let dx = x - b.posVel.x;
    let dy = y - b.posVel.y;
    let d2 = dx * dx + dy * dy;

    if (count > 160u && d2 >= senseCut2) {
      if (commCut) {
        ellOut[rowOff + j] = -12.0;
      } else {
        var sigJ2 = clamp(b.anchorMeta.z, MIN_SIG2, MAX_SIG2);
        var ellPrior = PRIOR_LOGIT_BIAS;
        if (abs(ap.igWeight) > 1e-4) {
          let igIJ = bayesianInfoGain2D(sigma2, sigJ2, ap.sigmaSoc2);
          let igJI = bayesianInfoGain2D(sigJ2, sigma2, ap.sigmaSoc2);
          ellPrior = clamp(PRIOR_LOGIT_BIAS + ap.igWeight * (igIJ - igJI), -5.5, 5.5);
        }
        let curEll = ellIn[rowOff + j];
        ellOut[rowOff + j] = clamp(curEll + dt * 3.2 * (ellPrior - curEll), -6.0, 6.0);
      }
      continue;
    }

    let K = exp(-clamp(d2 * inv2Rs2, 0.0, 30.0));

    if (commCut) {
      ellOut[rowOff + j] = -12.0;
    } else {
      if (K > 0.005) {
        nearPeers = nearPeers + 1u;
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
      sumKWSurprise = sumKWSurprise + K * w * db2;

      if (K >= 0.135) {
        peerGapNum = peerGapNum + K * sqrt(db2);
        peerGapDen = peerGapDen + K;
      }

      let dvx = (vx - b.posVel.z) / velScale;
      let dvy = (vy - b.posVel.w) / velScale;
      let errB = 0.5 * ap.piBms * db2;
      let errV = 0.5 * velAlign * (dvx * dvx + dvy * dvy);
      let eIn = errB + errV - ap.c0;
      let expNegErrB = exp(-clamp(errB, 0.0, 20.0));
      let psi = 1.0 - expNegErrB;

      let igIJ = bayesianInfoGain2D(sigma2, sigJ2, ap.sigmaSoc2);
      let igJI = bayesianInfoGain2D(sigJ2, sigma2, ap.sigmaSoc2);
      let ellPrior = clamp(PRIOR_LOGIT_BIAS + ap.igWeight * (igIJ - igJI), -5.5, 5.5);

      let pairE = w * eIn + (1.0 - w) * ap.eOut * psi;
      totalF = totalF + INV_Z0 * (K * pairE + bernoulliKL(w, ellPrior));

      let bWeight = w + (1.0 - w) * ap.eOut * expNegErrB;
      dFdbx = dFdbx + INV_Z0 * K * bWeight * ap.piBms * dbx;
      dFdby = dFdby + INV_Z0 * K * bWeight * ap.piBms * dby;
      dFdvx = dFdvx + INV_Z0 * K * w * velAlign * dvx / velScale;
      dFdvy = dFdvy + INV_Z0 * K * w * velAlign * dvy / velScale;

      let dK = -INV_Z0 * K * invRs2 * pairE;
      socialDfx = socialDfx + dK * dx;
      socialDfy = socialDfy + dK * dy;
      var dW: f32 = INV_Z0 * (K * (eIn - ap.eOut * psi) + bernoulliKLGrad(w, ellPrior));

      if (ap.piConformity > 0.0) {
        let dsx = sx - b.beliefSpeech.z;
        let dsy = sy - b.beliefSpeech.w;
        let errS = 0.5 * ap.piConformity * (dsx * dsx + dsy * dsy);
        totalF = totalF + INV_Z0 * K * w * errS;
        dFdsx = dFdsx + INV_Z0 * K * w * ap.piConformity * dsx;
        dFdsy = dFdsy + INV_Z0 * K * w * ap.piConformity * dsy;
        let dKS = -INV_Z0 * K * invRs2 * w * errS;
        socialDfx = socialDfx + dKS * dx;
        socialDfy = socialDfy + dKS * dy;
        dW = dW + INV_Z0 * K * errS;
      }

      let wji = clamp(sigmoid(ellIn[j * ellStride + i]), 1e-7, 1.0 - 1e-7);
      let respJI = kalmanGain(sigJ2, sigma2, bp.sigmaSoc2);
      let peerPrec = max(1e-4, preIn[j].p0.w);
      let hSoc = ((bp.piBms * INV_Z0) * K * wji * respJI) / peerPrec;
      rSocSum = rSocSum + hSoc;
      dRSocDx = dRSocDx - invRs2 * hSoc * dx;
      dRSocDy = dRSocDy - invRs2 * hSoc * dy;

      // Fisher natural-gradient trust logit update
      let targetEll = clamp(curEll - Z0 * dW, -6.0, 6.0);
      ellOut[rowOff + j] = clamp(curEll + dt * 3.2 * (targetEll - curEll), -6.0, 6.0);

      // Telemetry & hierarchy parent + top-4 peers
      inTrustSum = inTrustSum + wji * K;
      outTrustSum = outTrustSum + w * K;
      kSum = kSum + K;

      if (w > bestParentW && sigJ2 < sigma2 * 0.94) {
        bestParentW = w;
        bestParentEffW = w * K;
        parentId = i32(j);
      }

      let effW = w * K;
      if (w >= 0.14 && effW > topEffs[3]) {
        var insId = f32(j);
        var insW = w;
        var insEff = effW;
        for (var s: u32 = 0u; s < 4u; s = s + 1u) {
          if (insEff > topEffs[s]) {
            let tmpId = topIds[s];
            let tmpW = topWs[s];
            let tmpEff = topEffs[s];
            topIds[s] = insId;
            topWs[s] = insW;
            topEffs[s] = insEff;
            insId = tmpId;
            insW = tmpW;
            insEff = tmpEff;
          }
        }
      }
    }

    // body_space_arena
    if (d2 < spaceR * spaceR) {
      let d = sqrt(d2);
      let spPen = spaceR - d;
      totalF = totalF + 0.5 * effSpaceK * spPen * spPen;
      if (d > 1e-8) {
        let fs = -(effSpaceK * spPen) / d;
        dFdx = dFdx + fs * dx;
        dFdy = dFdy + fs * dy;
      }
      if (d < bodyR) {
        let pen = bodyR - d;
        totalF = totalF + 0.5 * effBodyK * pen * pen;
        if (d > 1e-8) {
          let fb = -(effBodyK * pen) / d;
          dFdx = dFdx + fb * dx;
          dFdy = dFdy + fb * dy;
        }
      }
    }
  }

  let socialNorm = select(1.0, min(1.0, 14.0 / max(1.0, f32(nearPeers))), count > 150u);
  dFdx = dFdx + socialDfx * socialNorm;
  dFdy = dFdy + socialDfy * socialNorm;

  // 9. agency_empowerment
  let worldResp = sim.f6.w * rWorldSum;
  let socialResp = rSocSum;
  let responsiveness = safeTanh(worldResp + sim.f7.x * socialResp);
  let empowerment = clamp(actionAim * responsiveness, 0.0, 1.0);
  let agencyDeficit = max(0.0, ap.ePref - empowerment);
  let kappaE = sim.f7.y;
  if (kappaE > 0.0) {
    totalF = totalF + 0.5 * kappaE * agencyDeficit * agencyDeficit;
    if (agencyDeficit > 0.0) {
      let dFdu = -kappaE * agencyDeficit * actionAim * (1.0 - responsiveness * responsiveness);
      dFdg = dFdg + dFdu * (sim.f6.w * dRWorldSumDg);
      dFdx = dFdx + dFdu * (sim.f6.w * dRWorldSumDx + sim.f7.x * dRSocDx);
      dFdy = dFdy + dFdu * (sim.f6.w * dRWorldSumDy + sim.f7.x * dRSocDy);
    }
  }

  // 10. Arena & belief disk bounds
  let rArena = length(vec2<f32>(x, y));
  if (rArena > arenaR && rArena > 1e-9) {
    let ovA = rArena - arenaR;
    totalF = totalF + 0.5 * ARENA_K * ovA * ovA;
    let fA = (ARENA_K * ovA) / rArena;
    dFdx = dFdx + fA * x;
    dFdy = dFdy + fA * y;
  }
  let bMag = length(vec2<f32>(bx, by));
  if (bMag > BELIEF_BOUND_R && bMag > 1e-9) {
    let ovB = bMag - BELIEF_BOUND_R;
    totalF = totalF + 0.5 * BELIEF_BOUND_K * ovB * ovB;
    let fB = (BELIEF_BOUND_K * ovB) / bMag;
    dFdbx = dFdbx + fB * bx;
    dFdby = dFdby + fB * by;
  }

  // ---- Telemetry Output (includes top-4 peers in t4/t5) ----
  let inTrust = select(0.0, inTrustSum / kSum, kSum > 0.05);
  let outTrust = select(0.0, outTrustSum / kSum, kSum > 0.05);
  let xiPeers = select(0.0, clamp(peerGapNum / peerGapDen, 0.0, 1.5), peerGapDen > 1e-6);
  let xiWorld = length(vec2<f32>(localWorldBx - bx, localWorldBy - by));
  let netFx = -sim.f9.x * dFdx;
  let netFy = -sim.f9.x * dFdy;

  telemOut[i] = AgentTelem(
    vec4<f32>(worldResp, socialResp, totalF, totalBeliefPrec),
    vec4<f32>(worldErr, inTrust, outTrust, f32(parentId)),
    vec4<f32>(localWorldBx, localWorldBy, select(0.0, bestParentW, parentId >= 0), bestParentEffW),
    vec4<f32>(netFx, netFy, xiPeers, xiWorld),
    vec4<f32>(topIds[0], topWs[0], topIds[1], topWs[1]),
    vec4<f32>(topIds[2], topWs[2], topIds[3], topWs[3]),
  );

  // ---- Synchronous Gradient-Descent State Integration ----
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
  let bxNext = select(clamp(bx + dbxStep, -1.2, 1.2), bx, beliefPinned);
  let byNext = select(clamp(by + dbyStep, -1.2, 1.2), by, beliefPinned);

  // Identity anchor consolidation
  let b0xNext = select(b0x + dt * sim.f4.x * (bxNext - b0x), b0x, beliefPinned);
  let b0yNext = select(b0y + dt * sim.f4.x * (byNext - b0y), b0y, beliefPinned);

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
  var ax = -sim.f9.x * dFdx * velScale - 1.15 * dFdvx * velScale + nX1 * sim.f9.y * 4.0 * velScale;
  var ay = -sim.f9.x * dFdy * velScale - 1.15 * dFdvy * velScale + nX2 * sim.f9.y * 4.0 * velScale;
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
// 5. Exact-Dense GPU Trail Update + Edge & Motion Trail Vertex Builder (5 storage)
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
@group(0) @binding(2) var<storage, read> telem: array<AgentTelem>;
@group(0) @binding(3) var<storage, read> selMask: array<u32>;
@group(0) @binding(4) var<storage, read_write> trails: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> edgeVerts: array<EdgeVertex>;
@group(0) @binding(6) var<storage, read> overrides: array<AgentOverride>;
@group(0) @binding(7) var<storage, read_write> ringMeta: array<vec4<f32>>;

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

  let baseV = i * ${EXACT_EDGE_SEGS_PER_AGENT * 2}u;
  let zeroV = EdgeVertex(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 0.0));
  for (var v: u32 = 0u; v < ${EXACT_EDGE_SEGS_PER_AGENT * 2}u; v = v + 1u) {
    edgeVerts[baseV + v] = zeroV;
  }

  let a = agents[i];
  let tm = telem[i];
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
  let isPinned = select(0.0, 1.0, (ovFlags & 1u) != 0u);
  let isCustom = select(0.0, 1.0, (ovFlags & 2u) != 0u);
  ringMeta[i] = vec4<f32>(strain, select(0.0, 1.0, selI), isCustom, isPinned);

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
      if (segIdx >= ${EXACT_EDGE_SEGS_PER_AGENT}u) {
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
    for (var k: u32 = startK; k < tCount && segIdx < ${EXACT_EDGE_SEGS_PER_AGENT}u; k = k + 1u) {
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
  densePrepass: DENSE_PREPASS_WGSL,
  denseSplatField: DENSE_SPLAT_FIELD_WGSL,
  denseStepAgents: DENSE_STEP_AGENTS_WGSL,
  denseAdvanceField: DENSE_ADVANCE_FIELD_WGSL,
  denseBuildEdges: DENSE_BUILD_EDGES_WGSL,
} as const;
