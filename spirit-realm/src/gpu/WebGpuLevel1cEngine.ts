/**
 * Production WebGPU Compute + Instanced Render Engine for Spirit Realm Level 1c
 * (`src/gpu/WebGpuLevel1cEngine.ts`).
 *
 * Simulates and renders 10,000, 100,000, and 1,000,000 Active Inference agents at 60 FPS
 * completely on the GPU with zero CPU physics per frame:
 *   - Ping-pong storage buffers (`agentsA`, `agentsB`, 64 B/agent)
 *   - 128x128 spatial hash + 2-level Blelloch GPU exclusive prefix sum + counting-sort scatter
 *   - 64x64 mutable `SpatialGridField` with fixed-point atomic splat + exponential-Euler relaxation
 *   - Full Level 1c VFE physics compute shader (3x3 strided neighbor loop, max 28 neighbors)
 *   - Single `draw(4, N)` instanced adaptive-LOD SDF particle render pass
 *   - Non-blocking throttled 128-agent async subsample readback (every ~15 frames) for the Belief Space HUD
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

import type { DidacticPresetId } from "../models/level1cDidacticAdapter.js";
import type { Level1cParams } from "../models/level1cModel.js";
import { clamp } from "../ui/colorMap.js";
import type { RealmAgent, RealmSnapshot } from "../ui/realmTypes.js";
import {
  AGENT_STRIDE_BYTES,
  AGENT_STRIDE_FLOATS,
  CLEAR_HASH_WGSL,
  COUNT_SPLAT_WGSL,
  EXTRACT_SUBSAMPLE_WGSL,
  FIELD_CELLS,
  FIELD_DIM,
  HASH_CELLS,
  HASH_DIM,
  PREFIX_BLOCKS,
  PREFIX_SUM_ADD_WGSL,
  PREFIX_SUM_BLOCKS_WGSL,
  PREFIX_SUM_LOCAL_WGSL,
  RENDER_AGENTS_WGSL,
  RENDER_EDGES_WGSL,
  RENDER_FIELD_WGSL,
  RENDER_UNIFORM_BYTES,
  RENDER_UNIFORM_FLOATS,
  SCATTER_SORT_WGSL,
  SIM_FLAG_CLEAR_GROUPS,
  SIM_FLAG_COMM_CUT,
  SIM_FLAG_ENV_SMOOTH,
  SIM_FLAG_EVENT_EXPOSE,
  SIM_FLAG_EVENT_WEDGE,
  SIM_FLAG_LOOP_ENABLED,
  SIM_FLAG_PAINT_ACTIVE,
  SIM_FLAG_PATCH_ACTIVE,
  SIM_UNIFORM_BYTES,
  STEP_AGENTS_WGSL,
  STEP_WORLD_FIELD_WGSL,
  SUBSAMPLE_COUNT,
  WG_SIZE,
} from "./level1cShaders.js";
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  getNavigatorGpu,
  type GPUBindGroup,
  type GPUBuffer,
  type GPUCanvasContext,
  type GPUComputePipeline,
  type GPUDevice,
  type GPURenderPipeline,
  type GPUShaderModule,
} from "./webgpuTypes.js";

export interface GpuScaleGeometry {
  readonly count: number;
  readonly hashDim: number;
  readonly arenaRadius: number;
  readonly gridHalfExtent: number;
  readonly hashCellWidth: number;
  readonly meanSpacing: number;
  readonly bodyRadius: number;
  readonly spaceRadius: number;
  readonly senseRadius: number;
  readonly worldRadius: number;
  readonly velScale: number;
  readonly fieldSplatNorm: number;
  readonly avgAgentsPerHashCell: number;
}

export interface GpuCameraParams {
  readonly viewportW: number;
  readonly viewportH: number;
  readonly vpCx: number;
  readonly vpCy: number;
  readonly worldScale: number;
  readonly dpr: number;
  readonly padLeft: number;
  readonly padTop: number;
  readonly baseCx: number;
  readonly baseCy: number;
}

export interface GpuPaintStamp {
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly bx: number;
  readonly by: number;
  readonly strength: number;
}

export interface GpuExternalFrameInput {
  readonly camera: GpuCameraParams;
  readonly count: number;
  readonly agentsData: Float32Array;
  readonly edgeVertsData: Float32Array;
  readonly edgeVertCount: number;
  readonly arenaRadius: number;
  readonly terrainMode: "uniform" | "pockets_and_basins";
  readonly showField: boolean;
  readonly grid: {
    readonly gridN: number;
    readonly halfExtent: number;
    readonly zx: Float32Array | Float64Array;
    readonly zy: Float32Array | Float64Array;
    readonly lambda: Float32Array | Float64Array;
    readonly alpha: Float32Array | Float64Array;
  };
  readonly time: number;
}

export const MAX_EXTERNAL_GPU_AGENTS = 512;
export const MAX_EXTERNAL_GPU_EDGE_VERTS = 16_384;
export const EDGE_VERT_FLOATS = 8;

export interface GpuTelemetry {
  readonly count: number;
  readonly fps: number;
  readonly stepMs: number;
  readonly vramMb: number;
  readonly lost: boolean;
  readonly arenaRadius: number;
}

export interface PackSimUniformsInput {
  readonly params: Level1cParams;
  readonly geom: GpuScaleGeometry;
  readonly count: number;
  readonly stepIdx: number;
  readonly dt: number;
  readonly time: number;
  readonly loopEnabled: boolean;
  readonly grainPhase1: number;
  readonly grainPhase2: number;
  readonly grainPhase3: number;
  readonly paint?: GpuPaintStamp | null;
  readonly eventWedge?: boolean;
  readonly eventExpose?: boolean;
  readonly clearGroups?: boolean;
}

function safeNum(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

/**
 * Compute density-balanced arena, spatial-hash, and interaction radii for 10k-1M GPU crowds.
 * Keeps `senseRadius` and `bodyRadius` properly resolved inside the `128x128` hash grid
 * while scaling velocity and field splat normalization smoothly with population.
 */
export function computeGpuScaleGeometry(count: number): GpuScaleGeometry {
  const n = Math.max(256, Math.min(2_000_000, Math.round(count)));
  const hashDim = n <= 2500 ? 16 : n <= 25_000 ? 48 : n <= 250_000 ? 96 : HASH_DIM;
  const arenaRadius = Number((1.0 * Math.pow(n / 24, 0.35)).toFixed(3));
  const gridHalfExtent = arenaRadius * 1.15;
  const hashCellWidth = (2.0 * gridHalfExtent) / hashDim;
  const meanSpacing = arenaRadius * Math.sqrt(Math.PI / n);
  const bodyRadius = clamp(meanSpacing * 0.44, hashCellWidth * 0.04, hashCellWidth * 0.42);
  const spaceRadius = Math.min(hashCellWidth * 0.88, bodyRadius * (0.27 / 0.145));
  const senseRadius = clamp(meanSpacing * 2.35, hashCellWidth * 0.36, hashCellWidth * 0.92);
  const worldRadius = ((2.0 * gridHalfExtent) / FIELD_DIM) * 1.15;
  const velScale = Math.pow(Math.max(1.0, arenaRadius), 0.55);
  const baseDensity = 24.0 / (0.98 * 0.98);
  const density = n / (arenaRadius * arenaRadius);
  const fieldSplatNorm = Math.max(1.0, density / baseDensity);
  const occupiedHashCells = Math.PI * Math.pow(arenaRadius / hashCellWidth, 2);
  const avgAgentsPerHashCell = n / Math.max(1, occupiedHashCells);

  return {
    count: n,
    hashDim,
    arenaRadius,
    gridHalfExtent,
    hashCellWidth,
    meanSpacing,
    bodyRadius,
    spaceRadius,
    senseRadius,
    worldRadius,
    velScale,
    fieldSplatNorm,
    avgAgentsPerHashCell,
  };
}

/**
 * Pack `SimUniforms` (exact 240 bytes = 15 x vec4, 16-byte aligned) with zero NaN leakage.
 */
export function packSimUniforms(
  outF32: Float32Array,
  outU32: Uint32Array,
  input: PackSimUniformsInput,
): void {
  const P = input.params;
  const G = input.geom;

  let flags = 0;
  if (input.loopEnabled) flags |= SIM_FLAG_LOOP_ENABLED;
  if (P.commCut) flags |= SIM_FLAG_COMM_CUT;
  if (P.patchActive) flags |= SIM_FLAG_PATCH_ACTIVE;
  if (P.envGrainMode === "smooth_field") flags |= SIM_FLAG_ENV_SMOOTH;
  if (input.paint && input.paint.strength > 0) flags |= SIM_FLAG_PAINT_ACTIVE;
  if (input.eventWedge) flags |= SIM_FLAG_EVENT_WEDGE;
  if (input.eventExpose) flags |= SIM_FLAG_EVENT_EXPOSE;
  if (input.clearGroups) flags |= SIM_FLAG_CLEAR_GROUPS;

  // Slot 0 (u0: vec4<u32>) — pack terrainMode in low 16 bits and active hashDim in high 16 bits
  const terrainCode = P.terrainMode === "pockets_and_basins" ? 1 : 0;
  const hDim = clamp(Math.round(G.hashDim || HASH_DIM), 16, HASH_DIM);
  outU32[0] = input.count >>> 0;
  outU32[1] = input.stepIdx >>> 0;
  outU32[2] = flags >>> 0;
  outU32[3] = ((terrainCode & 0xffff) | ((hDim & 0xffff) << 16)) >>> 0;

  // Slot 1 (f0)
  outF32[4] = safeNum(input.dt, 0.016);
  outF32[5] = safeNum(input.time, 0);
  outF32[6] = safeNum(G.arenaRadius, 8.26);
  outF32[7] = safeNum(G.gridHalfExtent, 9.5);

  // Slot 2 (f1)
  outF32[8] = safeNum(G.senseRadius, 0.12);
  outF32[9] = safeNum(G.bodyRadius, 0.06);
  outF32[10] = safeNum(G.spaceRadius, 0.11);
  outF32[11] = safeNum(G.worldRadius, 0.34);

  // Slot 3 (f2)
  outF32[12] = safeNum(P.piBms, 2.0);
  outF32[13] = safeNum(P.c0, 0.75);
  outF32[14] = safeNum(P.eOut, 0.1);
  outF32[15] = Math.max(1e-4, safeNum(P.sigmaSoc2, 1.0));

  // Slot 4 (f3)
  outF32[16] = safeNum(P.igWeight, 1.0);
  outF32[17] = safeNum(P.piConformity, 0.5);
  outF32[18] = Math.max(0.05, safeNum(P.piAuth, 1.2));
  outF32[19] = safeNum(P.piSelf, 0.45);

  // Slot 5 (f4)
  outF32[20] = safeNum(P.priorLearnRate, 0.04);
  outF32[21] = safeNum(P.kRing, 1.6);
  outF32[22] = safeNum(P.gBinary, 0.0);
  outF32[23] = safeNum(P.piWorld, 0.6);

  // Slot 6 (f5)
  outF32[24] = safeNum(P.etaW, 1.25);
  outF32[25] = Math.max(0.05, safeNum(P.lambdaBase, 1.1));
  outF32[26] = Math.max(0.05, safeNum(P.lambdaLow, 0.28));
  outF32[27] = Math.max(0.05, safeNum(P.lambdaHigh, 1.4));

  // Slot 7 (f6)
  outF32[28] = safeNum(P.envAmp, 0.28);
  outF32[29] = safeNum(P.envGrainAngle, 0.4);
  outF32[30] = safeNum(P.envDriftSpeed, 0.06);
  outF32[31] = safeNum(P.gammaW, 4.6);

  // Slot 8 (f7)
  outF32[32] = safeNum(P.wSoc, 2.6);
  outF32[33] = safeNum(P.kappaE, 14.0);
  outF32[34] = safeNum(P.ePref, 0.51);
  outF32[35] = safeNum(P.kappaG, 0.08);

  // Slot 9 (f8)
  outF32[36] = clamp(safeNum(P.g0, 0.55), 0.04, 0.96);
  outF32[37] = safeNum(P.kappaQ, 2.5);
  outF32[38] = safeNum(P.cruiseSpeed, 0.36);
  outF32[39] = safeNum(P.velAlign, 4.0);

  // Slot 10 (f9)
  outF32[40] = safeNum(P.mobilityX, 0.55);
  outF32[41] = safeNum(P.noiseX, 0.01);
  outF32[42] = safeNum(P.noiseB, 0.06);
  outF32[43] = safeNum(G.velScale, 1.0);

  // Slot 11 (f10): Scale patch radius smoothly if user kept small default radius
  const patchScale = Math.max(1.0, G.arenaRadius / 1.0);
  const effPatchRadius =
    P.patchRadius < G.arenaRadius * 0.05 ? P.patchRadius * patchScale : P.patchRadius;
  outF32[44] = safeNum(P.patchX, 0);
  outF32[45] = safeNum(P.patchY, 0);
  outF32[46] = Math.max(0.08, safeNum(effPatchRadius, G.arenaRadius * 0.22));
  outF32[47] = safeNum(P.patchStrength, 3.4);

  // Slot 12 (f11)
  outF32[48] = safeNum(P.patchBx, -0.82);
  outF32[49] = safeNum(P.patchBy, 0.2);
  outF32[50] = Math.max(1e-4, safeNum(G.fieldSplatNorm, 1.0));
  outF32[51] = safeNum(input.grainPhase1, 0.5);

  // Slot 13 (f12)
  outF32[52] = safeNum(input.grainPhase2, 1.1);
  outF32[53] = safeNum(input.grainPhase3, 2.3);
  outF32[54] = safeNum(input.paint?.x ?? 0, 0);
  outF32[55] = safeNum(input.paint?.y ?? 0, 0);

  // Slot 14 (f13)
  outF32[56] = Math.max(0.05, safeNum(input.paint?.radius ?? 0.24, 0.24));
  outF32[57] = safeNum(input.paint?.strength ?? 0, 0);
  outF32[58] = safeNum(input.paint?.bx ?? 0.76, 0.76);
  outF32[59] = safeNum(input.paint?.by ?? 0, 0);
}

/**
 * Pack `RenderUniforms` (exact 64 bytes = 4 x vec4, 16-byte aligned).
 */
export function packRenderUniforms(
  outF32: Float32Array,
  cam: GpuCameraParams,
  geom: GpuScaleGeometry,
  terrainMode: "uniform" | "pockets_and_basins",
  time: number,
): void {
  const bodyPx = geom.bodyRadius * cam.worldScale;
  const baseRadiusPx = clamp(Math.max(1.25, bodyPx * 0.62), 1.25, 9.5);

  outF32[0] = Math.max(1, safeNum(cam.viewportW, 1200));
  outF32[1] = Math.max(1, safeNum(cam.viewportH, 760));
  outF32[2] = safeNum(cam.vpCx, 600);
  outF32[3] = safeNum(cam.vpCy, 380);

  outF32[4] = Math.max(1e-4, safeNum(cam.worldScale, 30));
  outF32[5] = clamp(safeNum(cam.dpr, 1), 1, 2);
  outF32[6] = safeNum(geom.arenaRadius, 8.26);
  outF32[7] = safeNum(geom.gridHalfExtent, 9.5);

  outF32[8] = baseRadiusPx;
  outF32[9] = geom.count;
  outF32[10] = terrainMode === "pockets_and_basins" ? 1.0 : 0.0;
  outF32[11] = safeNum(time, 0);

  outF32[12] = safeNum(cam.padLeft, 344);
  outF32[13] = safeNum(cam.padTop, 96);
  outF32[14] = safeNum(cam.baseCx, 600);
  outF32[15] = safeNum(cam.baseCy, 380);
}

/**
 * CPU reference implementation of the exact 2-level Blelloch exclusive prefix sum
 * used in `PREFIX_SUM_LOCAL_WGSL` + `PREFIX_SUM_BLOCKS_WGSL` + `PREFIX_SUM_ADD_WGSL`.
 * Exported for deterministic unit testing without a GPU.
 */
export function cpuReferenceTwoLevelPrefixSum(counts: Uint32Array): {
  readonly cellStart: Uint32Array;
  readonly cellEnd: Uint32Array;
} {
  const n = counts.length;
  const cellStart = new Uint32Array(n);
  const cellEnd = new Uint32Array(n);
  const numBlocks = Math.ceil(n / WG_SIZE);
  const blockSums = new Uint32Array(numBlocks);

  // Pass 1: workgroup-local Blelloch exclusive scan
  const temp = new Uint32Array(WG_SIZE);
  for (let b = 0; b < numBlocks; b++) {
    const base = b * WG_SIZE;
    for (let t = 0; t < WG_SIZE; t++) {
      temp[t] = base + t < n ? counts[base + t]! : 0;
    }
    let offset = 1;
    for (let d = WG_SIZE >> 1; d > 0; d >>= 1) {
      for (let t = 0; t < d; t++) {
        const ai = offset * (2 * t + 1) - 1;
        const bi = offset * (2 * t + 2) - 1;
        temp[bi] = (temp[bi]! + temp[ai]!) >>> 0;
      }
      offset <<= 1;
    }
    blockSums[b] = temp[WG_SIZE - 1]!;
    temp[WG_SIZE - 1] = 0;
    for (let d = 1; d < WG_SIZE; d <<= 1) {
      offset >>= 1;
      for (let t = 0; t < d; t++) {
        const ai = offset * (2 * t + 1) - 1;
        const bi = offset * (2 * t + 2) - 1;
        const tmp = temp[ai]!;
        temp[ai] = temp[bi]!;
        temp[bi] = (temp[bi]! + tmp) >>> 0;
      }
    }
    for (let t = 0; t < WG_SIZE && base + t < n; t++) {
      cellStart[base + t] = temp[t]!;
    }
  }

  // Pass 2: block-sums exclusive scan
  const bLen = PREFIX_BLOCKS;
  const btemp = new Uint32Array(bLen);
  for (let t = 0; t < bLen; t++) {
    btemp[t] = t < numBlocks ? blockSums[t]! : 0;
  }
  let bOff = 1;
  for (let d = bLen >> 1; d > 0; d >>= 1) {
    for (let t = 0; t < d; t++) {
      const ai = bOff * (2 * t + 1) - 1;
      const bi = bOff * (2 * t + 2) - 1;
      btemp[bi] = (btemp[bi]! + btemp[ai]!) >>> 0;
    }
    bOff <<= 1;
  }
  btemp[bLen - 1] = 0;
  for (let d = 1; d < bLen; d <<= 1) {
    bOff >>= 1;
    for (let t = 0; t < d; t++) {
      const ai = bOff * (2 * t + 1) - 1;
      const bi = bOff * (2 * t + 2) - 1;
      const tmp = btemp[ai]!;
      btemp[ai] = btemp[bi]!;
      btemp[bi] = (btemp[bi]! + tmp) >>> 0;
    }
  }

  // Pass 3: add block offsets
  for (let b = 0; b < numBlocks; b++) {
    const add = btemp[b]!;
    const base = b * WG_SIZE;
    for (let t = 0; t < WG_SIZE && base + t < n; t++) {
      const idx = base + t;
      const s = (cellStart[idx]! + add) >>> 0;
      cellStart[idx] = s;
      cellEnd[idx] = (s + counts[idx]!) >>> 0;
    }
  }

  return { cellStart, cellEnd };
}

/**
 * Fast zero-allocation flat buffer generator for 10k-1M GPU agents matching each didactic preset.
 */
export function buildInitialAgentsBuffer(
  count: number,
  presetId: DidacticPresetId,
  params: Level1cParams,
  geom: GpuScaleGeometry,
  seed = 42,
): Float32Array {
  const out = new Float32Array(count * AGENT_STRIDE_FLOATS);
  let rngState = (seed ^ 0x9e3779b9) >>> 0;
  const nextRand = (): number => {
    rngState ^= rngState << 13;
    rngState ^= rngState >>> 17;
    rngState ^= rngState << 5;
    return (rngState >>> 0) / 4294967296;
  };

  const R = geom.arenaRadius;
  const vCruise = Math.max(0.08, params.cruiseSpeed * geom.velScale * 0.55);
  const g0Clamped = clamp(params.g0, 0.04, 0.96);
  const q0 = Math.log(g0Clamped / (1 - g0Clamped));

  for (let i = 0; i < count; i++) {
    const off = i * AGENT_STRIDE_FLOATS;
    const u1 = nextRand();
    const u2 = nextRand();
    const ang = u1 * Math.PI * 2;
    const rad = Math.sqrt(u2) * R * 0.94;

    let x = Math.cos(ang) * rad;
    let y = Math.sin(ang) * rad;
    let vx = -Math.sin(ang) * vCruise * (0.4 + 0.6 * nextRand());
    let vy = Math.cos(ang) * vCruise * (0.4 + 0.6 * nextRand());
    let bx = 0;
    let by = 0;
    let sigma2 = 0.26;
    let gateLogit = q0;
    let groupTag = 0;

    if (presetId === "tribes") {
      const leftCamp = (i & 1) === 0;
      const cx = leftCamp ? -R * 0.42 : R * 0.42;
      const localR = Math.sqrt(nextRand()) * R * 0.48;
      const localA = nextRand() * Math.PI * 2;
      x = clamp(cx + Math.cos(localA) * localR, -R * 0.96, R * 0.96);
      y = clamp(Math.sin(localA) * localR, -R * 0.96, R * 0.96);
      const bAng = (leftCamp ? 0 : Math.PI) + (nextRand() - 0.5) * 0.42;
      const bMag = 0.78 + 0.14 * nextRand();
      bx = Math.cos(bAng) * bMag;
      by = Math.sin(bAng) * bMag;
      sigma2 = 0.14 + 0.16 * nextRand();
    } else if (presetId === "hierarchy") {
      const rNorm = rad / Math.max(R * 0.94, 1e-4);
      const bAng = 0.35 + (nextRand() - 0.5) * (0.25 + 1.4 * rNorm);
      const bMag = 0.86 - 0.14 * rNorm;
      bx = Math.cos(bAng) * bMag;
      by = Math.sin(bAng) * bMag;
      sigma2 = clamp(0.028 + 0.52 * rNorm * rNorm, 0.02, 0.72);
      gateLogit = clamp(-0.9 + 2.2 * rNorm, -4.0, 4.0);
    } else if (presetId === "evangelists") {
      const isEvang = nextRand() < 0.36;
      if (isEvang) {
        const cluster = i % 3;
        const cAng = (cluster / 3) * Math.PI * 2;
        const cx = Math.cos(cAng) * R * 0.36;
        const cy = Math.sin(cAng) * R * 0.36;
        const lr = Math.sqrt(nextRand()) * R * 0.22;
        const la = nextRand() * Math.PI * 2;
        x = cx + Math.cos(la) * lr;
        y = cy + Math.sin(la) * lr;
        const bAng = 0.15 + cluster * 0.25 + (nextRand() - 0.5) * 0.22;
        bx = Math.cos(bAng) * 0.88;
        by = Math.sin(bAng) * 0.88;
        sigma2 = 0.032 + 0.04 * nextRand();
        gateLogit = 0.65;
      } else {
        const bAng = nextRand() * Math.PI * 2;
        const bMag = 0.55 + 0.3 * nextRand();
        bx = Math.cos(bAng) * bMag;
        by = Math.sin(bAng) * bMag;
        sigma2 = 0.42 + 0.32 * nextRand();
        gateLogit = 0.9;
      }
    } else if (presetId === "cult") {
      const rTight = Math.sqrt(u2) * R * 0.62;
      x = Math.cos(ang) * rTight;
      y = Math.sin(ang) * rTight;
      const rNorm = rTight / Math.max(R * 0.62, 1e-4);
      const bAng = 0.22 + (nextRand() - 0.5) * (0.12 + 0.95 * rNorm * rNorm);
      bx = Math.cos(bAng) * 0.86;
      by = Math.sin(bAng) * 0.86;
      sigma2 = clamp(0.025 + 0.34 * rNorm * rNorm, 0.02, 0.65);
      gateLogit = clamp(-1.8 + 1.4 * rNorm, -4.0, 2.0);
      vx *= 0.35;
      vy *= 0.35;
    } else if (presetId === "cult_vs_mainstream") {
      const isCult = i < Math.floor(count * 0.42);
      if (isCult) {
        const lr = Math.sqrt(nextRand()) * R * 0.36;
        const la = nextRand() * Math.PI * 2;
        x = -R * 0.42 + Math.cos(la) * lr;
        y = Math.sin(la) * lr;
        const rNorm = lr / Math.max(R * 0.36, 1e-4);
        const bAng = 0.15 + (nextRand() - 0.5) * (0.14 + 0.6 * rNorm);
        bx = Math.cos(bAng) * 0.86;
        by = Math.sin(bAng) * 0.86;
        sigma2 = clamp(0.028 + 0.24 * rNorm * rNorm, 0.02, 0.55);
        gateLogit = -1.35;
        groupTag = 1.0;
        vx *= 0.3;
        vy *= 0.3;
      } else {
        const lr = Math.sqrt(nextRand()) * R * 0.48;
        const la = nextRand() * Math.PI * 2;
        x = R * 0.34 + Math.cos(la) * lr;
        y = Math.sin(la) * lr;
        const bAng = Math.PI + (nextRand() - 0.5) * 2.6;
        const bMag = 0.68 + 0.22 * nextRand();
        bx = Math.cos(bAng) * bMag;
        by = Math.sin(bAng) * bMag;
        sigma2 = 0.22 + 0.24 * nextRand();
        gateLogit = 0.95;
        groupTag = 2.0;
      }
    } else {
      // flock: vibrant 2D Plurality swirl across the arena
      const bAng = ang * 1.0 + (nextRand() - 0.5) * 1.1;
      const bMag = 0.72 + 0.18 * nextRand();
      bx = Math.cos(bAng) * bMag;
      by = Math.sin(bAng) * bMag;
      sigma2 = 0.2 + 0.22 * nextRand();
    }

    // posVel
    out[off] = x;
    out[off + 1] = y;
    out[off + 2] = vx;
    out[off + 3] = vy;
    // beliefSpeech (sx=bx, sy=by initially)
    out[off + 4] = bx;
    out[off + 5] = by;
    out[off + 6] = bx;
    out[off + 7] = by;
    // anchorMeta (b0x, b0y, sigma2, gateLogit)
    out[off + 8] = bx;
    out[off + 9] = by;
    out[off + 10] = sigma2;
    out[off + 11] = gateLogit;
    // stateTag (empowerment, maskGap, geomExposure, groupTag)
    out[off + 12] = 0.42;
    out[off + 13] = 0.0;
    out[off + 14] = 0.75;
    out[off + 15] = groupTag;
  }

  return out;
}

/** Build initial `64x64` field buffer (`vec4(zx, zy, lam, alpha)`) matching environmental baseline. */
function buildInitialFieldBuffer(
  params: Level1cParams,
  geom: GpuScaleGeometry,
  phase1: number,
  phase2: number,
  phase3: number,
): Float32Array {
  const out = new Float32Array(FIELD_CELLS * 4);
  const halfExt = geom.gridHalfExtent;
  const delta = (2 * halfExt) / FIELD_DIM;
  const invScale = 0.92 / Math.max(0.25, geom.arenaRadius);
  const smooth = params.envGrainMode === "smooth_field";

  for (let gy = 0; gy < FIELD_DIM; gy++) {
    const cy = -halfExt + (gy + 0.5) * delta;
    for (let gx = 0; gx < FIELD_DIM; gx++) {
      const cx = -halfExt + (gx + 0.5) * delta;
      const g = gy * FIELD_DIM + gx;
      let angle = params.envGrainAngle;
      if (smooth) {
        const sx = cx * invScale;
        const sy = cy * invScale;
        angle +=
          0.85 * Math.sin(1.35 * sx + phase1) * Math.cos(1.15 * sy + phase2) +
          0.55 * Math.cos(1.1 * sx - 1.45 * sy + phase3);
      }
      out[g * 4] = params.envAmp * Math.cos(angle);
      out[g * 4 + 1] = params.envAmp * Math.sin(angle);
      out[g * 4 + 2] = Math.max(0.05, params.lambdaBase);
      out[g * 4 + 3] = 0.0;
    }
  }
  return out;
}

export class WebGpuLevel1cEngine {
  private readonly device: GPUDevice;
  private readonly ctx: GPUCanvasContext;
  private readonly canvas: HTMLCanvasElement;
  private readonly format: string;

  private readonly clearHashPipeline: GPUComputePipeline;
  private readonly countSplatPipeline: GPUComputePipeline;
  private readonly prefixLocalPipeline: GPUComputePipeline;
  private readonly prefixBlocksPipeline: GPUComputePipeline;
  private readonly prefixAddPipeline: GPUComputePipeline;
  private readonly scatterSortPipeline: GPUComputePipeline;
  private readonly stepFieldPipeline: GPUComputePipeline;
  private readonly stepAgentsPipeline: GPUComputePipeline;
  private readonly subsamplePipeline: GPUComputePipeline;
  private readonly renderFieldPipeline: GPURenderPipeline;
  private readonly renderEdgesPipeline: GPURenderPipeline;
  private readonly renderAgentsPipeline: GPURenderPipeline;

  // Persistent uniform, spatial-hash, field & staging buffers
  private readonly simUniformBuf: GPUBuffer;
  private readonly renderUniformBuf: GPUBuffer;
  private readonly cellCountsBuf: GPUBuffer;
  private readonly cellStartBuf: GPUBuffer;
  private readonly cellEndBuf: GPUBuffer;
  private readonly cellCursorBuf: GPUBuffer;
  private readonly blockSumsBuf: GPUBuffer;
  private readonly fieldAccumBuf: GPUBuffer;
  private readonly fieldStateBuf: GPUBuffer;
  private readonly fieldGridCBuf: GPUBuffer;
  private readonly subsampleBuf: GPUBuffer;
  private readonly subsampleReadBuf: GPUBuffer;
  private readonly extAgentsBuf: GPUBuffer;
  private readonly extFieldBuf: GPUBuffer;
  private readonly extEdgesBuf: GPUBuffer;

  // Dynamic population-sized ping-pong buffers
  private agentsABuf: GPUBuffer;
  private agentsBBuf: GPUBuffer;

  // Bind groups
  private clearHashBG: GPUBindGroup;
  private countSplatBG: GPUBindGroup;
  private prefixLocalBG: GPUBindGroup;
  private prefixBlocksBG: GPUBindGroup;
  private prefixAddBG: GPUBindGroup;
  private scatterSortBG: GPUBindGroup;
  private stepFieldBG: GPUBindGroup;
  private stepAgentsBG: GPUBindGroup;
  private subsampleBG: GPUBindGroup;
  private renderFieldBG: GPUBindGroup;
  private renderAgentsBG: GPUBindGroup;
  private extRenderFieldBG: GPUBindGroup;
  private extRenderEdgesBG: GPUBindGroup;
  private extRenderAgentsBG: GPUBindGroup;

  // CPU-side reusable scratch arrays (zero per-frame GC!)
  private readonly simUniformRaw = new ArrayBuffer(SIM_UNIFORM_BYTES);
  private readonly simUniformF32 = new Float32Array(this.simUniformRaw);
  private readonly simUniformU32 = new Uint32Array(this.simUniformRaw);
  private readonly renderUniformF32 = new Float32Array(RENDER_UNIFORM_FLOATS);
  private readonly extFieldScratch = new Float32Array(FIELD_CELLS * 4);

  private count: number;
  private geom: GpuScaleGeometry;
  private params: Level1cParams;
  private presetId: DidacticPresetId;
  private loopEnabled = true;
  private simTime = 0;
  private stepIdx = 0;
  private seed: number;
  private grainPhase1 = 0.72;
  private grainPhase2 = 1.94;
  private grainPhase3 = 3.61;

  // Queued one-shot GPU actions
  private pendingPaint: GpuPaintStamp | null = null;
  private pendingWedge = false;
  private pendingExpose = false;
  private pendingClearGroups = false;
  private outsiderCursor = 0;
  private outsiderDiversityIdx = 0;

  // Non-blocking async subsample state
  private mapPending = false;
  private frameCounter = 0;
  private latestSubsample = new Float32Array(SUBSAMPLE_COUNT * AGENT_STRIDE_FLOATS);
  private subsampleValid = false;

  // Telemetry & lifecycle
  private disposed = false;
  private deviceLost = false;
  private fpsEma = 60;
  private stepMsEma = 1.0;
  private lastFrameTs = 0;

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    ctx: GPUCanvasContext,
    format: string,
    initialCount: number,
    initialPresetId: DidacticPresetId,
    initialParams: Level1cParams,
    seed: number,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.ctx = ctx;
    this.format = format;
    this.seed = seed;
    this.presetId = initialPresetId;
    this.params = { ...initialParams };
    this.geom = computeGpuScaleGeometry(initialCount);
    this.count = this.geom.count;

    void device.lost.then((info) => {
      const intentional = this.disposed || info.reason === "destroyed";
      this.deviceLost = true;
      if (!intentional) {
        console.error("[WebGPU] Device lost:", info.reason, info.message);
      }
    });
    device.addEventListener?.("uncapturederror", (ev) => {
      console.error("[WebGPU] Uncaptured error:", ev.error.message);
    });

    const logShaderErrors = (label: string, mod: GPUShaderModule): void => {
      void mod.getCompilationInfo?.().then((info) => {
        for (const msg of info.messages) {
          if (msg.type === "error") {
            console.error(
              `[WebGPU] WGSL error in ${label} (${msg.lineNum}:${msg.linePos}): ${msg.message}`,
            );
          }
        }
      });
    };

    // Compile all WGSL compute & render pipelines once per device
    const mkCompute = (label: string, code: string, entryPoint: string): GPUComputePipeline => {
      const mod = device.createShaderModule({ label, code });
      logShaderErrors(label, mod);
      return device.createComputePipeline({
        label,
        layout: "auto",
        compute: {
          module: mod,
          entryPoint,
        },
      });
    };

    this.clearHashPipeline = mkCompute("clear_hash", CLEAR_HASH_WGSL, "clear_hash");
    this.countSplatPipeline = mkCompute("count_splat", COUNT_SPLAT_WGSL, "clear_and_count");
    this.prefixLocalPipeline = mkCompute("prefix_local", PREFIX_SUM_LOCAL_WGSL, "prefix_sum_local");
    this.prefixBlocksPipeline = mkCompute("prefix_blocks", PREFIX_SUM_BLOCKS_WGSL, "prefix_sum_blocks");
    this.prefixAddPipeline = mkCompute("prefix_add", PREFIX_SUM_ADD_WGSL, "prefix_sum_add");
    this.scatterSortPipeline = mkCompute("scatter_sort", SCATTER_SORT_WGSL, "scatter_sort");
    this.stepFieldPipeline = mkCompute("step_world_field", STEP_WORLD_FIELD_WGSL, "step_world_field");
    this.stepAgentsPipeline = mkCompute("step_agents", STEP_AGENTS_WGSL, "step_agents");
    this.subsamplePipeline = mkCompute("extract_subsample", EXTRACT_SUBSAMPLE_WGSL, "extract_subsample");

    const fieldRenderMod = device.createShaderModule({
      label: "render_field",
      code: RENDER_FIELD_WGSL,
    });
    logShaderErrors("render_field", fieldRenderMod);
    this.renderFieldPipeline = device.createRenderPipeline({
      label: "render_field_pipe",
      layout: "auto",
      vertex: { module: fieldRenderMod, entryPoint: "vs_field" },
      fragment: {
        module: fieldRenderMod,
        entryPoint: "fs_field",
        targets: [{ format }],
      },
      primitive: { topology: "triangle-strip" },
    });

    const edgesRenderMod = device.createShaderModule({
      label: "render_edges",
      code: RENDER_EDGES_WGSL,
    });
    logShaderErrors("render_edges", edgesRenderMod);
    const alphaBlendTarget = {
      format,
      blend: {
        color: {
          operation: "add" as const,
          srcFactor: "src-alpha",
          dstFactor: "one-minus-src-alpha",
        },
        alpha: {
          operation: "add" as const,
          srcFactor: "one",
          dstFactor: "one-minus-src-alpha",
        },
      },
    };
    this.renderEdgesPipeline = device.createRenderPipeline({
      label: "render_edges_pipe",
      layout: "auto",
      vertex: { module: edgesRenderMod, entryPoint: "vs_edges" },
      fragment: {
        module: edgesRenderMod,
        entryPoint: "fs_edges",
        targets: [alphaBlendTarget],
      },
      primitive: { topology: "line-list" },
    });

    const agentRenderMod = device.createShaderModule({
      label: "render_agents",
      code: RENDER_AGENTS_WGSL,
    });
    logShaderErrors("render_agents", agentRenderMod);
    this.renderAgentsPipeline = device.createRenderPipeline({
      label: "render_agents_pipe",
      layout: "auto",
      vertex: { module: agentRenderMod, entryPoint: "vs_agents" },
      fragment: {
        module: agentRenderMod,
        entryPoint: "fs_agents",
        targets: [alphaBlendTarget],
      },
      primitive: { topology: "triangle-strip" },
    });

    // Allocate persistent fixed-size buffers
    this.simUniformBuf = device.createBuffer({
      label: "simUniforms",
      size: SIM_UNIFORM_BYTES,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.renderUniformBuf = device.createBuffer({
      label: "renderUniforms",
      size: RENDER_UNIFORM_BYTES,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    const hashBytes = HASH_CELLS * 4;
    this.cellCountsBuf = device.createBuffer({
      label: "cellCounts",
      size: hashBytes,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.cellStartBuf = device.createBuffer({
      label: "cellStart",
      size: hashBytes,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.cellEndBuf = device.createBuffer({
      label: "cellEnd",
      size: hashBytes,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.cellCursorBuf = device.createBuffer({
      label: "cellCursor",
      size: hashBytes,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.blockSumsBuf = device.createBuffer({
      label: "blockSums",
      size: PREFIX_BLOCKS * 4,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.fieldAccumBuf = device.createBuffer({
      label: "fieldAccum",
      size: FIELD_CELLS * 3 * 4,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    this.fieldStateBuf = device.createBuffer({
      label: "fieldState",
      size: FIELD_CELLS * 16,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.fieldGridCBuf = device.createBuffer({
      label: "fieldGridC",
      size: FIELD_CELLS * 4,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });

    const subBytes = SUBSAMPLE_COUNT * AGENT_STRIDE_BYTES;
    this.subsampleBuf = device.createBuffer({
      label: "subsampleBuf",
      size: subBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
    });
    this.subsampleReadBuf = device.createBuffer({
      label: "subsampleReadBuf",
      size: subBytes,
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });

    this.extAgentsBuf = device.createBuffer({
      label: "extAgents",
      size: MAX_EXTERNAL_GPU_AGENTS * AGENT_STRIDE_BYTES,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.extFieldBuf = device.createBuffer({
      label: "extField",
      size: FIELD_CELLS * 16,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.extEdgesBuf = device.createBuffer({
      label: "extEdges",
      size: MAX_EXTERNAL_GPU_EDGE_VERTS * EDGE_VERT_FLOATS * 4,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });

    // Allocate initial population ping-pong buffers
    const agentBytes = this.count * AGENT_STRIDE_BYTES;
    this.agentsABuf = device.createBuffer({
      label: "agentsA",
      size: agentBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.agentsBBuf = device.createBuffer({
      label: "agentsB",
      size: agentBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });

    // Static bind groups (independent of agent buffers)
    this.clearHashBG = device.createBindGroup({
      layout: this.clearHashPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cellCountsBuf } },
        { binding: 1, resource: { buffer: this.fieldAccumBuf } },
      ],
    });
    this.prefixLocalBG = device.createBindGroup({
      layout: this.prefixLocalPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cellCountsBuf } },
        { binding: 1, resource: { buffer: this.cellStartBuf } },
        { binding: 2, resource: { buffer: this.blockSumsBuf } },
      ],
    });
    this.prefixBlocksBG = device.createBindGroup({
      layout: this.prefixBlocksPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.blockSumsBuf } }],
    });
    this.prefixAddBG = device.createBindGroup({
      layout: this.prefixAddPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cellCountsBuf } },
        { binding: 1, resource: { buffer: this.blockSumsBuf } },
        { binding: 2, resource: { buffer: this.cellStartBuf } },
        { binding: 3, resource: { buffer: this.cellEndBuf } },
        { binding: 4, resource: { buffer: this.cellCursorBuf } },
      ],
    });
    this.stepFieldBG = device.createBindGroup({
      layout: this.stepFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.fieldAccumBuf } },
        { binding: 2, resource: { buffer: this.fieldStateBuf } },
        { binding: 3, resource: { buffer: this.fieldGridCBuf } },
      ],
    });
    this.renderFieldBG = device.createBindGroup({
      layout: this.renderFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.fieldStateBuf } },
      ],
    });
    this.extRenderFieldBG = device.createBindGroup({
      layout: this.renderFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.extFieldBuf } },
      ],
    });
    this.extRenderEdgesBG = device.createBindGroup({
      layout: this.renderEdgesPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.extEdgesBuf } },
      ],
    });
    this.extRenderAgentsBG = device.createBindGroup({
      layout: this.renderAgentsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.extAgentsBuf } },
      ],
    });

    // Dynamic bind groups (referencing agentsA / agentsB)
    this.countSplatBG = this.buildCountSplatBG();
    this.scatterSortBG = this.buildScatterSortBG();
    this.stepAgentsBG = this.buildStepAgentsBG();
    this.subsampleBG = this.buildSubsampleBG();
    this.renderAgentsBG = this.buildRenderAgentsBG();

    this.uploadInitialState();
  }

  public static async create(
    canvas: HTMLCanvasElement,
    initialCount: number,
    initialPresetId: DidacticPresetId,
    initialParams: Level1cParams,
    seed = 42,
  ): Promise<WebGpuLevel1cEngine> {
    const gpu = getNavigatorGpu();
    if (!gpu) {
      throw new Error("WebGPU is not available in this browser.");
    }
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("No WebGPU adapter found.");
    }
    const maxStorage = Math.min(
      adapter.limits.maxStorageBufferBindingSize,
      256 * 1024 * 1024,
    );
    const maxBuf = Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024);
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.max(64 * 1024 * 1024, maxStorage),
        maxBufferSize: Math.max(64 * 1024 * 1024, maxBuf),
      },
    });
    const rawCtx = canvas.getContext("webgpu") as unknown as GPUCanvasContext | null;
    if (!rawCtx) {
      device.destroy();
      throw new Error("Failed to acquire WebGPU canvas context.");
    }
    const format = gpu.getPreferredCanvasFormat();
    rawCtx.configure({
      device,
      format,
      alphaMode: "opaque",
    });

    return new WebGpuLevel1cEngine(
      canvas,
      device,
      rawCtx,
      format,
      initialCount,
      initialPresetId,
      initialParams,
      seed,
    );
  }

  private buildCountSplatBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.countSplatPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsABuf } },
        { binding: 2, resource: { buffer: this.cellCountsBuf } },
        { binding: 3, resource: { buffer: this.fieldAccumBuf } },
      ],
    });
  }

  private buildScatterSortBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.scatterSortPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsABuf } },
        { binding: 2, resource: { buffer: this.agentsBBuf } },
        { binding: 3, resource: { buffer: this.cellCursorBuf } },
      ],
    });
  }

  private buildStepAgentsBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.stepAgentsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsBBuf } },
        { binding: 2, resource: { buffer: this.agentsABuf } },
        { binding: 3, resource: { buffer: this.cellStartBuf } },
        { binding: 4, resource: { buffer: this.cellEndBuf } },
        { binding: 5, resource: { buffer: this.fieldStateBuf } },
        { binding: 6, resource: { buffer: this.fieldGridCBuf } },
      ],
    });
  }

  private buildSubsampleBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.subsamplePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsABuf } },
        { binding: 2, resource: { buffer: this.subsampleBuf } },
      ],
    });
  }

  private buildRenderAgentsBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.renderAgentsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsABuf } },
      ],
    });
  }

  private uploadInitialState(): void {
    const initialAgents = buildInitialAgentsBuffer(
      this.count,
      this.presetId,
      this.params,
      this.geom,
      this.seed,
    );
    // Seed initial CPU subsample immediately so Belief Space HUD is populated on frame 0
    for (let s = 0; s < SUBSAMPLE_COUNT; s++) {
      const srcIdx = Math.min(Math.floor((s * this.count) / SUBSAMPLE_COUNT), this.count - 1);
      const srcOff = srcIdx * AGENT_STRIDE_FLOATS;
      const dstOff = s * AGENT_STRIDE_FLOATS;
      this.latestSubsample.set(
        initialAgents.subarray(srcOff, srcOff + AGENT_STRIDE_FLOATS),
        dstOff,
      );
    }
    this.subsampleValid = true;

    const initialField = buildInitialFieldBuffer(
      this.params,
      this.geom,
      this.grainPhase1,
      this.grainPhase2,
      this.grainPhase3,
    );
    const zeroGridC = new Float32Array(FIELD_CELLS);

    this.device.queue.writeBuffer(this.agentsABuf, 0, initialAgents);
    this.device.queue.writeBuffer(this.fieldStateBuf, 0, initialField);
    this.device.queue.writeBuffer(this.fieldGridCBuf, 0, zeroGridC);
    this.simTime = 0;
    this.stepIdx = 0;
    this.outsiderCursor = 0;
  }

  public getCount(): number {
    return this.count;
  }

  public getGeometry(): GpuScaleGeometry {
    return this.geom;
  }

  public getTime(): number {
    return this.simTime;
  }

  public isReady(): boolean {
    return !this.disposed && !this.deviceLost;
  }

  public resizePopulation(
    newCount: number,
    presetId: DidacticPresetId,
    params: Level1cParams,
  ): void {
    if (this.disposed || this.deviceLost) return;
    const nextGeom = computeGpuScaleGeometry(newCount);
    this.presetId = presetId;
    this.params = { ...params };
    this.geom = nextGeom;

    if (nextGeom.count !== this.count) {
      this.count = nextGeom.count;
      const oldA = this.agentsABuf;
      const oldB = this.agentsBBuf;
      const agentBytes = this.count * AGENT_STRIDE_BYTES;

      this.agentsABuf = this.device.createBuffer({
        label: "agentsA",
        size: agentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });
      this.agentsBBuf = this.device.createBuffer({
        label: "agentsB",
        size: agentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });

      this.countSplatBG = this.buildCountSplatBG();
      this.scatterSortBG = this.buildScatterSortBG();
      this.stepAgentsBG = this.buildStepAgentsBG();
      this.subsampleBG = this.buildSubsampleBG();
      this.renderAgentsBG = this.buildRenderAgentsBG();

      oldA.destroy();
      oldB.destroy();
    }

    this.uploadInitialState();
  }

  public resetPreset(presetId: DidacticPresetId, params: Level1cParams): void {
    if (this.disposed || this.deviceLost) return;
    this.presetId = presetId;
    this.params = { ...params };
    this.uploadInitialState();
  }

  public setParams(params: Level1cParams, loopEnabled: boolean): void {
    this.params = { ...params };
    this.loopEnabled = loopEnabled;
  }

  public queueClearGroupTags(): void {
    this.pendingClearGroups = true;
  }

  public triggerEvent(kind: "wedge" | "expose_apex"): void {
    if (kind === "wedge") {
      this.pendingWedge = true;
    } else {
      this.pendingExpose = true;
    }
  }

  public applyPaintBrush(
    wx: number,
    wy: number,
    radius: number,
    bx: number,
    by: number,
    strength: number,
  ): void {
    if (this.disposed || this.deviceLost) return;
    const effRadius = Math.max(radius, this.geom.arenaRadius * 0.08);
    this.pendingPaint = { x: wx, y: wy, radius: effRadius, bx, by, strength };
  }

  /**
   * Drop a tight cluster of sure-footed opposing Outsider agents directly into GPU memory
   * via a tiny partial `queue.writeBuffer` upload (zero full-buffer stall).
   */
  public dropOutsiders(wx: number, wy: number, clusterSize = 64): void {
    if (this.disposed || this.deviceLost) return;
    const nDrop = Math.max(1, Math.min(clusterSize, this.count));
    const buf = new Float32Array(nDrop * AGENT_STRIDE_FLOATS);
    const golden = Math.PI * (3 - Math.sqrt(5));
    const baseAng = Math.PI + this.outsiderDiversityIdx * golden;
    this.outsiderDiversityIdx += 1;
    const bx = Math.cos(baseAng) * 0.88;
    const by = Math.sin(baseAng) * 0.88;
    const spread = Math.max(this.geom.bodyRadius * 2.2, this.geom.arenaRadius * 0.035);

    for (let k = 0; k < nDrop; k++) {
      const off = k * AGENT_STRIDE_FLOATS;
      const a = k * golden;
      const r = spread * Math.sqrt((k + 0.5) / nDrop);
      buf[off] = clamp(wx + Math.cos(a) * r, -this.geom.arenaRadius * 0.96, this.geom.arenaRadius * 0.96);
      buf[off + 1] = clamp(wy + Math.sin(a) * r, -this.geom.arenaRadius * 0.96, this.geom.arenaRadius * 0.96);
      buf[off + 2] = 0;
      buf[off + 3] = 0;
      buf[off + 4] = bx;
      buf[off + 5] = by;
      buf[off + 6] = bx;
      buf[off + 7] = by;
      buf[off + 8] = bx;
      buf[off + 9] = by;
      buf[off + 10] = 0.045; // sure-footed low sigma2
      buf[off + 11] = 1.75; // wide-open gate
      buf[off + 12] = 0.65;
      buf[off + 13] = 0.0;
      buf[off + 14] = 0.92;
      buf[off + 15] = 3.0; // outsider tag
    }

    const startIdx = this.outsiderCursor % Math.max(1, this.count - nDrop + 1);
    this.outsiderCursor = (this.outsiderCursor + nDrop) % this.count;
    this.device.queue.writeBuffer(this.agentsABuf, startIdx * AGENT_STRIDE_BYTES, buf);
  }

  /**
   * Dispatch all GPU compute passes for one simulation step in a single command submission.
   */
  public step(dt: number): void {
    if (this.disposed || this.deviceLost) return;
    const safeDt = clamp(dt, 0, 0.035);
    const hasAgentEvent = this.pendingWedge || this.pendingExpose || this.pendingClearGroups;
    const hasPendingAction = this.pendingPaint !== null || hasAgentEvent;
    if (safeDt <= 0 && !hasPendingAction) return;

    const t0 = performance.now();
    this.simTime += safeDt;
    this.stepIdx += 1;
    this.frameCounter += 1;

    packSimUniforms(this.simUniformF32, this.simUniformU32, {
      params: this.params,
      geom: this.geom,
      count: this.count,
      stepIdx: this.stepIdx,
      dt: safeDt,
      time: this.simTime,
      loopEnabled: this.loopEnabled,
      grainPhase1: this.grainPhase1,
      grainPhase2: this.grainPhase2,
      grainPhase3: this.grainPhase3,
      paint: this.pendingPaint,
      eventWedge: this.pendingWedge,
      eventExpose: this.pendingExpose,
      clearGroups: this.pendingClearGroups,
    });
    this.pendingPaint = null;
    this.pendingWedge = false;
    this.pendingExpose = false;
    this.pendingClearGroups = false;

    this.device.queue.writeBuffer(this.simUniformBuf, 0, this.simUniformRaw);

    const agentWgs = Math.ceil(this.count / WG_SIZE);
    const hashWgs = HASH_CELLS / WG_SIZE; // 64
    const fieldWgs = FIELD_CELLS / WG_SIZE; // 16

    const enc = this.device.createCommandEncoder({ label: "level1c_step" });

    // Pass 1: Clear spatial hash counts & fixed-point field accumulators
    {
      const pass = enc.beginComputePass({ label: "clear_hash" });
      pass.setPipeline(this.clearHashPipeline);
      pass.setBindGroup(0, this.clearHashBG);
      pass.dispatchWorkgroups(hashWgs);
      pass.end();
    }

    // Pass 2: Count hash cell occupancy + atomic bilinear world-field splat
    {
      const pass = enc.beginComputePass({ label: "count_splat" });
      pass.setPipeline(this.countSplatPipeline);
      pass.setBindGroup(0, this.countSplatBG);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }

    // Pass 3a-3c: Two-level Blelloch exclusive prefix sum over 16,384 cells
    {
      const pass = enc.beginComputePass({ label: "prefix_sum" });
      pass.setPipeline(this.prefixLocalPipeline);
      pass.setBindGroup(0, this.prefixLocalBG);
      pass.dispatchWorkgroups(hashWgs);

      pass.setPipeline(this.prefixBlocksPipeline);
      pass.setBindGroup(0, this.prefixBlocksBG);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.prefixAddPipeline);
      pass.setBindGroup(0, this.prefixAddBG);
      pass.dispatchWorkgroups(hashWgs);
      pass.end();
    }

    // Pass 4: Counting-sort reorder (agentsA -> spatially sorted agentsB) + step 64x64 mutable world field
    {
      const pass = enc.beginComputePass({ label: "scatter_and_field" });
      pass.setPipeline(this.scatterSortPipeline);
      pass.setBindGroup(0, this.scatterSortBG);
      pass.dispatchWorkgroups(agentWgs);

      pass.setPipeline(this.stepFieldPipeline);
      pass.setBindGroup(0, this.stepFieldBG);
      pass.dispatchWorkgroups(fieldWgs);
      pass.end();
    }

    // Pass 5: Level 1c Active Inference physics compute (agentsB -> agentsA)
    if (safeDt > 0 || this.stepIdx === 1 || hasAgentEvent) {
      const pass = enc.beginComputePass({ label: "step_agents" });
      pass.setPipeline(this.stepAgentsPipeline);
      pass.setBindGroup(0, this.stepAgentsBG);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }

    // Optional throttled non-blocking 128-agent subsample readback (every 15 frames)
    const shouldCopySubsample = !this.mapPending && this.frameCounter % 15 === 0;
    if (shouldCopySubsample) {
      const pass = enc.beginComputePass({ label: "extract_subsample" });
      pass.setPipeline(this.subsamplePipeline);
      pass.setBindGroup(0, this.subsampleBG);
      pass.dispatchWorkgroups(1);
      pass.end();
      enc.copyBufferToBuffer(
        this.subsampleBuf,
        0,
        this.subsampleReadBuf,
        0,
        SUBSAMPLE_COUNT * AGENT_STRIDE_BYTES,
      );
    }

    this.device.queue.submit([enc.finish()]);

    if (shouldCopySubsample) {
      this.mapPending = true;
      void this.subsampleReadBuf
        .mapAsync(GPU_MAP_MODE.READ)
        .then(() => {
          if (this.disposed || this.deviceLost) return;
          const mapped = this.subsampleReadBuf.getMappedRange();
          this.latestSubsample.set(new Float32Array(mapped));
          this.subsampleReadBuf.unmap();
          this.subsampleValid = true;
          this.mapPending = false;
        })
        .catch(() => {
          this.mapPending = false;
        });
    }

    const elapsedMs = performance.now() - t0;
    this.stepMsEma = this.stepMsEma * 0.9 + elapsedMs * 0.1;
  }

  private acquireRenderView() {
    try {
      return this.ctx.getCurrentTexture().createView();
    } catch {
      try {
        this.ctx.configure({
          device: this.device,
          format: this.format,
          alphaMode: "opaque",
        });
        return this.ctx.getCurrentTexture().createView();
      } catch (err) {
        console.error("[WebGPU] getCurrentTexture failed:", err);
        return null;
      }
    }
  }

  /**
   * Render Pass A (`render_field`) + Pass B (`render_agents`: single `draw(4, N)` directly from GPU storage buffers).
   */
  public render(camera: GpuCameraParams): void {
    if (this.disposed || this.deviceLost) return;
    if (this.canvas.width === 0 || this.canvas.height === 0) return;

    const now = performance.now();
    if (this.lastFrameTs > 0) {
      const dtMs = now - this.lastFrameTs;
      if (dtMs > 1 && dtMs < 500) {
        const instFps = 1000 / dtMs;
        this.fpsEma = this.fpsEma * 0.9 + instFps * 0.1;
      }
    }
    this.lastFrameTs = now;

    packRenderUniforms(
      this.renderUniformF32,
      camera,
      this.geom,
      this.params.terrainMode,
      this.simTime,
    );
    this.device.queue.writeBuffer(this.renderUniformBuf, 0, this.renderUniformF32);

    const view = this.acquireRenderView();
    if (!view) return;
    const enc = this.device.createCommandEncoder({ label: "level1c_render" });
    const pass = enc.beginRenderPass({
      label: "main_render_pass",
      colorAttachments: [
        {
          view,
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.027, g: 0.043, b: 0.094, a: 1.0 },
        },
      ],
    });

    // Pass A: Fullscreen mutable world field + Spirit Realm indigo backdrop + arena ring
    pass.setPipeline(this.renderFieldPipeline);
    pass.setBindGroup(0, this.renderFieldBG);
    pass.draw(4, 1);

    // Pass B: Single instanced draw(4, N) reading agentsA directly on GPU (zero CPU upload!)
    pass.setPipeline(this.renderAgentsPipeline);
    pass.setBindGroup(0, this.renderAgentsBG);
    pass.draw(4, this.count);

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Render an externally simulated CPU frame (`24` or `100` agents) using the exact
   * same unified WebGPU field + edges/trails + morphing-mind pipeline.
   */
  public renderExternalFrame(input: GpuExternalFrameInput): void {
    if (this.disposed || this.deviceLost) return;
    if (this.canvas.width === 0 || this.canvas.height === 0) return;

    const n = Math.min(Math.max(0, Math.round(input.count)), MAX_EXTERNAL_GPU_AGENTS);
    const evCount = Math.min(Math.max(0, Math.round(input.edgeVertCount)), MAX_EXTERNAL_GPU_EDGE_VERTS);
    const { camera: cam, grid } = input;

    if (n > 0) {
      this.device.queue.writeBuffer(
        this.extAgentsBuf,
        0,
        input.agentsData,
        0,
        n * AGENT_STRIDE_FLOATS,
      );
    }
    if (evCount > 0) {
      this.device.queue.writeBuffer(
        this.extEdgesBuf,
        0,
        input.edgeVertsData,
        0,
        evCount * EDGE_VERT_FLOATS,
      );
    }

    if (input.showField && grid.gridN >= 2) {
      const gN = grid.gridN;
      const dst = this.extFieldScratch;
      for (let y = 0; y < FIELD_DIM; y++) {
        const sy = Math.min(gN - 1, Math.floor(((y + 0.5) / FIELD_DIM) * gN));
        const rowSrc = sy * gN;
        const rowDst = y * FIELD_DIM;
        for (let x = 0; x < FIELD_DIM; x++) {
          const sx = Math.min(gN - 1, Math.floor(((x + 0.5) / FIELD_DIM) * gN));
          const si = rowSrc + sx;
          const di = (rowDst + x) * 4;
          dst[di] = grid.zx[si] ?? 0;
          dst[di + 1] = grid.zy[si] ?? 0;
          dst[di + 2] = grid.lambda[si] ?? 1;
          dst[di + 3] = grid.alpha[si] ?? 0;
        }
      }
      this.device.queue.writeBuffer(this.extFieldBuf, 0, dst);
    }

    const u = this.renderUniformF32;
    const zoomScaleR = clamp(Math.sqrt(cam.worldScale / 360), 0.72, 1.35);
    u[0] = Math.max(1, safeNum(cam.viewportW, 1200));
    u[1] = Math.max(1, safeNum(cam.viewportH, 760));
    u[2] = safeNum(cam.vpCx, 600);
    u[3] = safeNum(cam.vpCy, 380);
    u[4] = Math.max(1e-4, safeNum(cam.worldScale, 360));
    u[5] = clamp(safeNum(cam.dpr, 1), 1, 2);
    u[6] = safeNum(input.arenaRadius, 0.98);
    u[7] = safeNum(grid.halfExtent, 1.15);
    u[8] = 9.4 * zoomScaleR;
    u[9] = n;
    u[10] = !input.showField ? -1.0 : input.terrainMode === "pockets_and_basins" ? 1.0 : 0.0;
    u[11] = safeNum(input.time, 0);
    u[12] = safeNum(cam.padLeft, 344);
    u[13] = safeNum(cam.padTop, 96);
    u[14] = safeNum(cam.baseCx, 600);
    u[15] = safeNum(cam.baseCy, 380);
    this.device.queue.writeBuffer(this.renderUniformBuf, 0, u);

    const view = this.acquireRenderView();
    if (!view) return;
    const enc = this.device.createCommandEncoder({ label: "level1c_ext_render" });
    const pass = enc.beginRenderPass({
      label: "ext_render_pass",
      colorAttachments: [
        {
          view,
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.027, g: 0.043, b: 0.094, a: 1.0 },
        },
      ],
    });

    pass.setPipeline(this.renderFieldPipeline);
    pass.setBindGroup(0, this.extRenderFieldBG);
    pass.draw(4, 1);

    if (evCount > 0) {
      pass.setPipeline(this.renderEdgesPipeline);
      pass.setBindGroup(0, this.extRenderEdgesBG);
      pass.draw(evCount, 1);
    }

    if (n > 0) {
      pass.setPipeline(this.renderAgentsPipeline);
      pass.setBindGroup(0, this.extRenderAgentsBG);
      pass.draw(4, n);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  public getTelemetry(): GpuTelemetry {
    const vramBytes =
      this.count * AGENT_STRIDE_BYTES * 2 +
      HASH_CELLS * 4 * 4 +
      PREFIX_BLOCKS * 4 +
      FIELD_CELLS * (12 + 16 + 4) +
      SUBSAMPLE_COUNT * AGENT_STRIDE_BYTES * 2 +
      SIM_UNIFORM_BYTES +
      RENDER_UNIFORM_BYTES;
    return {
      count: this.count,
      fps: Math.round(this.fpsEma),
      stepMs: Number(this.stepMsEma.toFixed(2)),
      vramMb: Number((vramBytes / (1024 * 1024)).toFixed(1)),
      lost: this.deviceLost,
      arenaRadius: this.geom.arenaRadius,
    };
  }

  /**
   * Build a lightweight `RealmSnapshot` from the latest non-blocking 128-agent GPU subsample
   * so `RightLensDock` (`Belief Space` mini-view, regime metrics, and explainer stats) stay live
   * at 10k / 100k / 1M agents with zero stall.
   */
  public buildSubsampleSnapshot(prevFallback?: RealmSnapshot): RealmSnapshot {
    const P = this.params;
    const sub = this.latestSubsample;
    const sampleN = this.subsampleValid ? SUBSAMPLE_COUNT : 0;
    const agents: RealmAgent[] = new Array(sampleN);
    const emptyTrail: readonly number[] = [];

    let sumEmp = 0;
    let sumCoh = 0;
    let maskingSample = 0;
    let apexId = 0;
    let minSig2 = Infinity;
    let covX = 0;
    let covY = 0;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;

    for (let i = 0; i < sampleN; i++) {
      const off = i * AGENT_STRIDE_FLOATS;
      const x = sub[off]!;
      const y = sub[off + 1]!;
      const vx = sub[off + 2]!;
      const vy = sub[off + 3]!;
      const bx = sub[off + 4]!;
      const by = sub[off + 5]!;
      const sx = sub[off + 6]!;
      const sy = sub[off + 7]!;
      const sigma2 = clamp(sub[off + 10]!, 0.015, 0.9);
      const gateLogit = sub[off + 11]!;
      const gate = 1 / (1 + Math.exp(-clamp(gateLogit, -10, 10)));
      const empowerment = clamp(sub[off + 12]!, 0, 1);
      const maskGap = clamp(sub[off + 13]!, 0, 1);
      const geomExposure = clamp(sub[off + 14]!, 0, 1);
      const tagCode = Math.round(sub[off + 15]!);
      const groupTag =
        tagCode === 1 ? "cult" : tagCode === 2 ? "mainstream" : tagCode === 3 ? "outsider" : null;

      if (sigma2 < minSig2) {
        minSig2 = sigma2;
        apexId = i;
      }
      if (maskGap > 0.16) maskingSample += 1;
      sumEmp += empowerment;
      sumCoh += Math.hypot(bx, by);
      covX += bx;
      covY += by;
      sxx += bx * bx;
      sxy += bx * by;
      syy += by * by;

      const cert = clamp(1 - (sigma2 - 0.015) / 0.885, 0, 1);
      agents[i] = {
        id: i,
        alive: true,
        x,
        y,
        vx,
        vy,
        bx,
        by,
        sx,
        sy,
        sigma2,
        pinnedSigma2: null,
        isBeliefPinned: false,
        gate,
        geomExposure,
        effExposure: geomExposure * gate,
        actionAim: 1 / (1 + sigma2 / 0.3),
        empowerment,
        worldResp: empowerment * 0.5,
        socialResp: empowerment * 0.5,
        agencyDeficit: Math.max(0, P.ePref - empowerment),
        freeEnergy: 0,
        maskGap,
        inTrust: cert * 0.65,
        outTrust: 0.45,
        authority: cert,
        parentId: -1,
        tierDepth: 0,
        clusterId: -1,
        wingMorph: 0,
        localWorldBx: bx,
        localWorldBy: by,
        realityStrain: maskGap * 0.45,
        xiWorld: 0,
        xiPeers: 0,
        xiMask: maskGap,
        groupTag,
        hasCustomOverrides: false,
        trailX: emptyTrail,
        trailY: emptyTrail,
      };
    }

    let dimensionality = 1.0;
    if (sampleN >= 2) {
      const mx = covX / sampleN;
      const my = covY / sampleN;
      const cxx = Math.max(0, sxx / sampleN - mx * mx);
      const cyy = Math.max(0, syy / sampleN - my * my);
      const cxy = sxy / sampleN - mx * my;
      const tr = cxx + cyy;
      const det = Math.max(0, cxx * cyy - cxy * cxy);
      const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
      const l1 = 0.5 * (tr + disc);
      const l2 = 0.5 * (tr - disc);
      dimensionality = l1 > 1e-5 ? clamp(1 + l2 / l1, 1, 2) : 1.0;
    }

    const scaleRatio = sampleN > 0 ? this.count / sampleN : 0;
    const maskingCount = Math.round(maskingSample * scaleRatio);
    const localCoherence = sampleN > 0 ? clamp(sumCoh / sampleN, 0, 1) : 0;
    const meanEmpowerment = sampleN > 0 ? clamp(sumEmp / sampleN, 0, 1) : 0;
    const countLabel =
      this.count >= 1_000_000
        ? "1M"
        : this.count >= 1_000
          ? `${Math.round(this.count / 1000)}k`
          : String(this.count);

    const regimeLabel = !this.loopEnabled
      ? `WebGPU drift (${countLabel})`
      : P.commCut
        ? `WebGPU isolated (${countLabel})`
        : dimensionality < 1.18
          ? `WebGPU tribes (${countLabel})`
          : `WebGPU swarm (${countLabel})`;

    const emptyGrid = prevFallback?.grid ?? {
      gridN: 2,
      halfExtent: this.geom.gridHalfExtent,
      zx: new Float32Array(4),
      zy: new Float32Array(4),
      lambda: new Float32Array(4).fill(1),
      alpha: new Float32Array(4),
    };

    const focal = agents[apexId] ?? agents[0];

    return {
      t: this.simTime,
      arenaRadius: this.geom.arenaRadius,
      terrainMode: P.terrainMode,
      loopEnabled: this.loopEnabled,
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
      agents,
      clusters: [],
      edges: [],
      W: new Float64Array(0),
      grid: emptyGrid,
      patch: {
        active: P.patchActive,
        x: P.patchX,
        y: P.patchY,
        radius:
          P.patchRadius < this.geom.arenaRadius * 0.05
            ? P.patchRadius * Math.max(1.0, this.geom.arenaRadius)
            : P.patchRadius,
        strength: P.patchStrength,
        bx: P.patchBx,
        by: P.patchBy,
      },
      metrics: {
        aliveCount: this.count,
        apexId,
        hierarchyAsymmetry: clamp(1 - minSig2 * 1.4, 0, 1),
        maxTierDepth: 0,
        maskingCount,
        isolatedCount: 0,
        clusterCount: 0,
        dimensionality,
        localCoherence,
        meanEmpowerment,
        worldCoverage: clamp(meanEmpowerment * 0.85, 0, 1),
        regimeLabel,
      },
      focalId: apexId,
      focalForces: [],
      focalErrors: focal
        ? [
            { label: "Mask split |bᵢ − sᵢ|", color: "#fbbf24", val: focal.xiMask },
            { label: "Agency deficit ΔEᵢ", color: "#f472b6", val: focal.agencyDeficit },
          ]
        : [],
    };
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.agentsABuf.destroy();
    this.agentsBBuf.destroy();
    this.simUniformBuf.destroy();
    this.renderUniformBuf.destroy();
    this.cellCountsBuf.destroy();
    this.cellStartBuf.destroy();
    this.cellEndBuf.destroy();
    this.cellCursorBuf.destroy();
    this.blockSumsBuf.destroy();
    this.fieldAccumBuf.destroy();
    this.fieldStateBuf.destroy();
    this.fieldGridCBuf.destroy();
    this.subsampleBuf.destroy();
    this.subsampleReadBuf.destroy();
    this.extAgentsBuf.destroy();
    this.extFieldBuf.destroy();
    this.extEdgesBuf.destroy();
    try {
      this.ctx.unconfigure();
    } catch {
      // Ignore if canvas is already detached
    }
    this.device.destroy();
  }
}
