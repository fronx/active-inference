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

import {
  DIDACTIC_PRESETS,
  agentOverridesFromDidactic,
  level1cParamsToDidacticControls,
  sigma2ToConfidence,
  type DidacticPresetId,
} from "../models/level1cDidacticAdapter.js";
import { getAgentArchetype } from "../models/level1cLayoutLoader.js";
import {
  computeNeedsAgentWork,
  createInitialResourceGrid,
  DEFAULT_INITIAL_VITALITY,
  NEEDS_ACCUM_BYTES,
  NEEDS_ACCUM_U32S,
  NEEDS_DEAD_VITALITY_EPS,
  NEEDS_EXACT_UNIFORM_BYTES,
  NEEDS_EXACT_UNIFORM_FLOATS,
  NEEDS_META_BYTES,
  NEEDS_META_FLOATS,
  NEEDS_UNIFORM_BYTES,
  NEEDS_UNIFORM_FLOATS,
  packDenseNeedsUniforms,
  packNeedsMetaBuffer,
  packNeedsUniforms,
  packTagVitality,
  recommendedResourceGridDim,
  RESOURCE_GRID_DIM,
  RESOURCE_GRID_EXACT_MAX_DIM,
  RESOURCE_GRID_MAX_CELLS,
  RESOURCE_GRID_MAX_DIM,
  SOLO_INITIAL_VITALITY,
  stepResourceGrid,
  unpackGroupTagCode,
  unpackTagVitality,
  type ResourceGrid,
  type SiteGatherSample,
} from "../models/level1cNeeds.js";
import {
  DEFAULT_LEVEL1C_PARAMS,
  computeArenaBounds,
  hasCustomLevel1cOverrides,
  level1cEnvBaselineAt,
  level1cLambdaAt,
  recommendedArenaRadius,
  type Level1cAgentOverrides,
  type Level1cModel,
  type Level1cParams,
  type Level1cSpawnAgentSpec,
} from "../models/level1cModel.js";
import { clamp } from "../ui/colorMap.js";
import type {
  RealmAgent,
  RealmCluster,
  RealmEdge,
  RealmErrorItem,
  RealmForceItem,
  RealmResourceGrid,
  RealmSnapshot,
} from "../ui/realmTypes.js";
import {
  DENSE_ADVANCE_FIELD_WGSL,
  DENSE_BUILD_EDGES_WGSL,
  DENSE_HASH_CLEAR_WGSL,
  DENSE_HASH_COUNT_WGSL,
  DENSE_HASH_SCAN_WGSL,
  DENSE_HASH_SCATTER_WGSL,
  DENSE_PREPASS_WGSL,
  DENSE_SCATTER_ELL_WGSL,
  DENSE_SPLAT_FIELD_WGSL,
  DENSE_STEP_AGENTS_WGSL,
  DENSE_WG_SIZE,
  EXACT_EDGE_SEGS_PER_AGENT,
  EXACT_ELL_DELTA_STRIDE_FLOATS,
  EXACT_HASH_BUF_U32S,
  EXACT_LARGE_EDGE_SEGS_PER_AGENT,
  EXACT_OVERRIDE_BYTES,
  EXACT_OVERRIDE_FLOATS,
  EXACT_PRE_BYTES,
  EXACT_TELEM_BYTES,
  EXACT_TELEM_FLOATS,
  EXACT_TRAIL_LEN,
  EXACT_TRAIL_STRIDE_VEC2,
  MAX_EXACT_AGENTS,
  OVERRIDE_UNSET,
} from "./exactDenseShaders.js";
import {
  SIM_UNIFORM_BYTES,
  packSimUniformFloats,
} from "./simUniforms.js";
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
  LABEL_UNIFORM_BYTES,
  MAX_GPU_LABELS,
  PREFIX_BLOCKS,
  PREFIX_SUM_ADD_WGSL,
  PREFIX_SUM_BLOCKS_WGSL,
  PREFIX_SUM_LOCAL_WGSL,
  RENDER_AGENTS_WGSL,
  RENDER_EDGES_WGSL,
  RENDER_FIELD_WGSL,
  RENDER_LABELS_WGSL,
  RENDER_UNIFORM_BYTES,
  RENDER_UNIFORM_FLOATS,
  SCATTER_SORT_WGSL,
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
  SPLAT_NEEDS_WGSL,
  STEP_AGENTS_WGSL,
  STEP_RESOURCE_GRID_WGSL,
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
  readonly arenaAspect: number;
  readonly arenaHalfX: number;
  readonly arenaHalfY: number;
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
  readonly patchSelected?: boolean;
  readonly arenaAspect?: number;
  readonly arenaHalfX?: number;
  readonly arenaHalfY?: number;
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
  readonly arenaAspect?: number;
  readonly arenaHalfX?: number;
  readonly arenaHalfY?: number;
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
  readonly needsEnabled?: boolean;
  readonly resourceGrid?: RealmResourceGrid;
}

export interface ExactGpuGeometry extends GpuScaleGeometry {
  readonly fieldDim: number;
}

export const MAX_EXTERNAL_GPU_AGENTS = 1280;
export const MAX_EXTERNAL_GPU_EDGE_VERTS = 24_576;
export const EDGE_VERT_FLOATS = 8;

const EXACT_OVERRIDE_KEYS: readonly (keyof Level1cAgentOverrides)[] = [
  "piBms",
  "c0",
  "eOut",
  "sigmaSoc2",
  "igWeight",
  "piConformity",
  "piAuth",
  "piSelf",
  "g0",
  "ePref",
];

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
  readonly exactMode?: boolean;
  readonly exactFieldDim?: number;
  readonly exactEllStride?: number;
  readonly recordTrail?: boolean;
  readonly errorsOn?: boolean;
}

function safeNum(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

/**
 * Compute exact-dense geometry for `N = 2 .. MAX_EXACT_AGENTS` (`1280`) matching
 * Level 1c `N = 24`, `N = 100`, and `N = 1000` physics parameters and field resolutions.
 */
export function computeExactGpuGeometry(
  count: number,
  params?: Partial<Level1cParams>,
): ExactGpuGeometry {
  const n = Math.max(1, Math.min(MAX_EXACT_AGENTS, Math.round(count)));
  let arenaRadius: number;
  let bodyRadius: number;
  let spaceRadius: number;
  let senseRadius: number;
  let worldRadius: number;
  let fieldDim: number;
  let velScale: number;

  if (n <= 24) {
    arenaRadius = params?.arenaRadius ?? 0.98;
    bodyRadius = 0.145;
    spaceRadius = 0.27;
    senseRadius = 0.36;
    worldRadius = 0.22;
    fieldDim = 16;
    velScale = 1.0;
  } else if (n <= 160) {
    arenaRadius = params?.arenaRadius ?? recommendedArenaRadius(n, 0.145);
    bodyRadius = 0.145;
    spaceRadius = 0.27;
    senseRadius = 0.36;
    worldRadius = 0.22;
    fieldDim = 32;
    velScale = 1.0;
  } else {
    arenaRadius = 4.5;
    bodyRadius = 0.105;
    spaceRadius = 0.195;
    senseRadius = 0.3;
    worldRadius = 0.38;
    fieldDim = 32;
    velScale = Math.pow(4.5, 0.55);
  }

  const arenaAspect = params?.arenaAspect ?? 0;
  const bounds = computeArenaBounds(arenaRadius, arenaAspect);
  const baseGridHalf = arenaRadius <= 0.98 ? 1.15 : Math.max(1.15, arenaRadius * 1.17347);
  const gridHalfExtent = bounds.isRect
    ? Math.max(baseGridHalf, Math.max(arenaRadius, bounds.maxHalf) * 1.15)
    : baseGridHalf;
  const hashCellWidth = (2.0 * gridHalfExtent) / fieldDim;
  const meanSpacing = arenaRadius * Math.sqrt(Math.PI / n);
  const occupiedCells = Math.PI * Math.pow(arenaRadius / hashCellWidth, 2);
  const avgAgentsPerHashCell = n / Math.max(1, occupiedCells);

  return {
    count: n,
    hashDim: fieldDim,
    arenaRadius,
    arenaAspect: bounds.isRect ? arenaAspect : 0,
    arenaHalfX: bounds.halfX,
    arenaHalfY: bounds.halfY,
    gridHalfExtent,
    hashCellWidth,
    meanSpacing,
    bodyRadius,
    spaceRadius,
    senseRadius,
    worldRadius,
    velScale,
    fieldSplatNorm: 1.0,
    avgAgentsPerHashCell,
    fieldDim,
  };
}

/**
 * Compute density-balanced arena, spatial-hash, and interaction radii for 10k-1M GPU crowds.
 * Keeps `senseRadius` and `bodyRadius` properly resolved inside the `128x128` hash grid
 * while scaling velocity and field splat normalization smoothly with population.
 */
export function computeGpuScaleGeometry(count: number, arenaAspect = 0): GpuScaleGeometry {
  const n = Math.max(256, Math.min(2_000_000, Math.round(count)));
  const hashDim = n <= 2500 ? 16 : n <= 25_000 ? 48 : n <= 250_000 ? 96 : HASH_DIM;
  const arenaRadius = Number((1.0 * Math.pow(n / 24, 0.35)).toFixed(3));
  const bounds = computeArenaBounds(arenaRadius, arenaAspect);
  const gridHalfExtent = bounds.isRect
    ? Math.max(arenaRadius, bounds.maxHalf) * 1.15
    : arenaRadius * 1.15;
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
    arenaAspect: bounds.isRect ? arenaAspect : 0,
    arenaHalfX: bounds.halfX,
    arenaHalfY: bounds.halfY,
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
  if (input.recordTrail) flags |= SIM_FLAG_RECORD_TRAIL;
  if (input.errorsOn) flags |= SIM_FLAG_ERRORS_ON;
  if (P.needsEnabled) flags |= SIM_FLAG_NEEDS_ENABLED;

  // Slot 0 (u0: vec4<u32>)
  const terrainCode = P.terrainMode === "pockets_and_basins" ? 1 : 0;
  outU32[0] = input.count >>> 0;
  outU32[1] = input.stepIdx >>> 0;
  outU32[2] = flags >>> 0;
  if (input.exactMode) {
    const fDim = clamp(Math.round(input.exactFieldDim ?? 16), 8, FIELD_DIM);
    const ellStride = clamp(Math.round(input.exactEllStride ?? 256), 1, 0xffff);
    outU32[3] = ((terrainCode & 0xff) | ((fDim & 0xff) << 8) | ((ellStride & 0xffff) << 16)) >>> 0;
  } else {
    const hDim = clamp(Math.round(G.hashDim || HASH_DIM), 16, HASH_DIM);
    outU32[3] = ((terrainCode & 0xffff) | ((hDim & 0xffff) << 16)) >>> 0;
  }

  // Scale patch radius smoothly if user kept small default radius
  const patchScale = Math.max(1.0, G.arenaRadius / 1.0);
  const effPatchRadius =
    P.patchRadius < G.arenaRadius * 0.05 ? P.patchRadius * patchScale : P.patchRadius;
  const arenaBounds = computeArenaBounds(G.arenaRadius, P.arenaAspect ?? G.arenaAspect ?? 0);

  packSimUniformFloats(outF32, {
    dt: safeNum(input.dt, 0.016),
    time: safeNum(input.time, 0),
    arenaRadius: safeNum(G.arenaRadius, 8.26),
    gridHalfExtent: safeNum(G.gridHalfExtent, 9.5),

    senseRadius: safeNum(G.senseRadius, 0.12),
    bodyRadius: safeNum(G.bodyRadius, 0.06),
    spaceRadius: safeNum(G.spaceRadius, 0.11),
    worldRadius: safeNum(G.worldRadius, 0.34),

    piBms: safeNum(P.piBms, 2.0),
    c0: safeNum(P.c0, 0.75),
    eOut: safeNum(P.eOut, 0.1),
    sigmaSoc2: Math.max(1e-4, safeNum(P.sigmaSoc2, 1.0)),

    igWeight: safeNum(P.igWeight, 1.0),
    piConformity: safeNum(P.piConformity, 0.5),
    piAuth: Math.max(0.05, safeNum(P.piAuth, 1.2)),
    piSelf: safeNum(P.piSelf, 0.45),

    priorLearnRate: safeNum(P.priorLearnRate, 0.04),
    kRing: safeNum(P.kRing, 1.6),
    gBinary: safeNum(P.gBinary, 0.0),
    piWorld: safeNum(P.piWorld, 0.6),

    etaW: safeNum(P.etaW, 1.25),
    lambdaBase: Math.max(0.05, safeNum(P.lambdaBase, 1.1)),
    lambdaLow: Math.max(0.05, safeNum(P.lambdaLow, 0.28)),
    lambdaHigh: Math.max(0.05, safeNum(P.lambdaHigh, 1.4)),

    envAmp: safeNum(P.envAmp, 0.28),
    envGrainAngle: safeNum(P.envGrainAngle, 0.4),
    envDriftSpeed: safeNum(P.envDriftSpeed, 0.06),
    gammaW: safeNum(P.gammaW, 4.6),

    wSoc: safeNum(P.wSoc, 2.6),
    kappaE: safeNum(P.kappaE, 14.0),
    ePref: safeNum(P.ePref, 0.51),
    kappaG: safeNum(P.kappaG, 0.08),

    g0: clamp(safeNum(P.g0, 0.55), 0.04, 0.96),
    kappaQ: safeNum(P.kappaQ, 2.5),
    cruiseSpeed: safeNum(P.cruiseSpeed, 0.36),
    velAlign: safeNum(P.velAlign, 4.0),

    mobilityX: safeNum(P.mobilityX, 0.55),
    noiseX: safeNum(P.noiseX, 0.01),
    noiseB: safeNum(P.noiseB, 0.06),
    velScale: safeNum(G.velScale, 1.0),

    patchX: safeNum(P.patchX, 0),
    patchY: safeNum(P.patchY, 0),
    patchRadius: Math.max(0.08, safeNum(effPatchRadius, G.arenaRadius * 0.22)),
    patchStrength: safeNum(P.patchStrength, 3.4),

    patchBx: safeNum(P.patchBx, -0.82),
    patchBy: safeNum(P.patchBy, 0.2),
    fieldSplatNorm: Math.max(1e-4, safeNum(G.fieldSplatNorm, 1.0)),
    grainPhase1: safeNum(input.grainPhase1, 0.5),

    grainPhase2: safeNum(input.grainPhase2, 1.1),
    grainPhase3: safeNum(input.grainPhase3, 2.3),
    paintX: safeNum(input.paint?.x ?? 0, 0),
    paintY: safeNum(input.paint?.y ?? 0, 0),

    paintRadius: Math.max(0.05, safeNum(input.paint?.radius ?? 0.24, 0.24)),
    paintStrength: safeNum(input.paint?.strength ?? 0, 0),
    paintBx: safeNum(input.paint?.bx ?? 0.76, 0.76),
    paintBy: safeNum(input.paint?.by ?? 0, 0),

    circArena: arenaBounds.isRect ? 0 : 1,
    rectArena: arenaBounds.isRect ? 1 : 0,
    arenaHalfX: safeNum(arenaBounds.halfX, G.arenaRadius),
    arenaHalfY: safeNum(arenaBounds.halfY, G.arenaRadius),
  });
}

export interface RenderUniformExactOptions {
  readonly fieldDim: number;
  readonly exactMode: boolean;
  readonly apexId: number;
  readonly hierarchyAsym: number;
}

export interface RenderUniformPatchOptions {
  readonly active: boolean;
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly bx: number;
  readonly by: number;
  readonly selected?: boolean;
}

/**
 * Pack `RenderUniforms` (exact 112 bytes = 7 x vec4, 16-byte aligned).
 */
export function packRenderUniforms(
  outF32: Float32Array,
  cam: GpuCameraParams,
  geom: GpuScaleGeometry,
  terrainMode: "uniform" | "pockets_and_basins",
  time: number,
  exact?: RenderUniformExactOptions,
  patch?: RenderUniformPatchOptions,
): void {
  const isExact = Boolean(exact?.exactMode);
  const zoomScaleR = clamp(Math.sqrt(Math.max(1e-4, safeNum(cam.worldScale, 30)) / 360), 0.72, 1.35);
  const bodyPx = geom.bodyRadius * cam.worldScale;
  const baseRadiusPx = isExact
    ? geom.count <= 160
      ? 9.4 * zoomScaleR
      : clamp(Math.max(2.6, bodyPx * 0.78), 2.6, 8.8)
    : clamp(Math.max(1.25, bodyPx * 0.62), 1.25, 9.5);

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

  outF32[16] = isExact ? clamp(Math.round(exact?.fieldDim ?? 16), 8, FIELD_DIM) : FIELD_DIM;
  outF32[17] = isExact ? 1.0 : 0.0;
  outF32[18] = isExact ? safeNum(exact?.apexId ?? -1, -1) : -1.0;
  outF32[19] = isExact ? clamp(safeNum(exact?.hierarchyAsym ?? 0, 0), 0, 1) : 0.0;

  outF32[20] = patch?.active ? (patch.selected ? 2.0 : 1.0) : 0.0;
  outF32[21] = safeNum(patch?.x ?? 0, 0);
  outF32[22] = safeNum(patch?.y ?? 0, 0);
  outF32[23] = Math.max(0.05, safeNum(patch?.radius ?? 0.35, 0.35));

  const bounds = computeArenaBounds(geom.arenaRadius, geom.arenaAspect);
  const rectHalfX = bounds.isRect
    ? safeNum(cam.arenaHalfX ?? bounds.halfX, bounds.halfX)
    : 0.0;
  const rectHalfY = bounds.isRect
    ? safeNum(cam.arenaHalfY ?? bounds.halfY, bounds.halfY)
    : 0.0;
  outF32[24] = safeNum(patch?.bx ?? 0, 0);
  outF32[25] = safeNum(patch?.by ?? 0, 0);
  outF32[26] = rectHalfX;
  outF32[27] = rectHalfY;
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
  const bounds = computeArenaBounds(R, geom.arenaAspect);
  const vCruise = Math.max(0.08, params.cruiseSpeed * geom.velScale * 0.55);
  const g0Clamped = clamp(params.g0, 0.04, 0.96);
  const q0 = Math.log(g0Clamped / (1 - g0Clamped));

  for (let i = 0; i < count; i++) {
    const off = i * AGENT_STRIDE_FLOATS;
    const u1 = nextRand();
    const u2 = nextRand();
    const ang = u1 * Math.PI * 2;
    const rad = Math.sqrt(u2) * R * 0.94;

    let x = bounds.isRect ? (u1 * 2 - 1) * bounds.halfX * 0.92 : Math.cos(ang) * rad;
    let y = bounds.isRect ? (u2 * 2 - 1) * bounds.halfY * 0.92 : Math.sin(ang) * rad;
    let vx = -Math.sin(ang) * vCruise * (0.4 + 0.6 * nextRand());
    let vy = Math.cos(ang) * vCruise * (0.4 + 0.6 * nextRand());
    let bx = 0;
    let by = 0;
    let sigma2 = 0.26;
    let gateLogit = q0;
    let groupTag = 0;

    if (count === 1 || presetId === "solo") {
      x = 0.04;
      y = -0.03;
      vx = vCruise * 0.85;
      vy = vCruise * 0.65;
      bx = 0.76;
      by = 0.28;
      sigma2 = 0.26;
      gateLogit = q0;
    } else if (presetId === "tribes") {
      const leftCamp = (i & 1) === 0;
      const cx = leftCamp ? -bounds.halfX * 0.42 : bounds.halfX * 0.42;
      const localR = Math.sqrt(nextRand()) * Math.min(bounds.halfX, bounds.halfY) * 0.54;
      const localA = nextRand() * Math.PI * 2;
      x = clamp(cx + Math.cos(localA) * localR, -bounds.halfX * 0.96, bounds.halfX * 0.96);
      y = clamp(Math.sin(localA) * localR, -bounds.halfY * 0.96, bounds.halfY * 0.96);
      const bAng = (leftCamp ? 0 : Math.PI) + (nextRand() - 0.5) * 0.42;
      const bMag = 0.78 + 0.14 * nextRand();
      bx = Math.cos(bAng) * bMag;
      by = Math.sin(bAng) * bMag;
      sigma2 = 0.14 + 0.16 * nextRand();
    } else if (presetId === "hierarchy") {
      const rNorm = bounds.isRect
        ? clamp(Math.hypot(x / Math.max(bounds.halfX, 1e-4), y / Math.max(bounds.halfY, 1e-4)), 0, 1)
        : rad / Math.max(R * 0.94, 1e-4);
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
        const cx = Math.cos(cAng) * bounds.halfX * 0.36;
        const cy = Math.sin(cAng) * bounds.halfY * 0.36;
        const lr = Math.sqrt(nextRand()) * Math.min(bounds.halfX, bounds.halfY) * 0.22;
        const la = nextRand() * Math.PI * 2;
        x = clamp(cx + Math.cos(la) * lr, -bounds.halfX * 0.95, bounds.halfX * 0.95);
        y = clamp(cy + Math.sin(la) * lr, -bounds.halfY * 0.95, bounds.halfY * 0.95);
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
      x = bounds.isRect
        ? Math.cos(ang) * Math.sqrt(u2) * bounds.halfX * 0.62
        : Math.cos(ang) * rTight;
      y = bounds.isRect
        ? Math.sin(ang) * Math.sqrt(u2) * bounds.halfY * 0.62
        : Math.sin(ang) * rTight;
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
        const lr = Math.sqrt(nextRand()) * Math.min(bounds.halfX, bounds.halfY) * 0.36;
        const la = nextRand() * Math.PI * 2;
        x = clamp(-bounds.halfX * 0.42 + Math.cos(la) * lr, -bounds.halfX * 0.95, bounds.halfX * 0.95);
        y = clamp(Math.sin(la) * lr, -bounds.halfY * 0.95, bounds.halfY * 0.95);
        const rNorm = lr / Math.max(Math.min(bounds.halfX, bounds.halfY) * 0.36, 1e-4);
        const bAng = 0.15 + (nextRand() - 0.5) * (0.14 + 0.6 * rNorm);
        bx = Math.cos(bAng) * 0.86;
        by = Math.sin(bAng) * 0.86;
        sigma2 = clamp(0.028 + 0.24 * rNorm * rNorm, 0.02, 0.55);
        gateLogit = -1.35;
        groupTag = 1.0;
        vx *= 0.3;
        vy *= 0.3;
      } else {
        const lr = Math.sqrt(nextRand()) * Math.min(bounds.halfX, bounds.halfY) * 0.48;
        const la = nextRand() * Math.PI * 2;
        x = clamp(bounds.halfX * 0.34 + Math.cos(la) * lr, -bounds.halfX * 0.95, bounds.halfX * 0.95);
        y = clamp(Math.sin(la) * lr, -bounds.halfY * 0.95, bounds.halfY * 0.95);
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
      const swarmAng = bounds.isRect ? Math.atan2(y, x) : ang;
      const bAng = swarmAng * 1.0 + (nextRand() - 0.5) * 1.1;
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
    const initVit = count === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY;
    // stateTag (empowerment, maskGap, geomExposure, packTagVitality(groupTag, vitality))
    out[off + 12] = 0.42;
    out[off + 13] = 0.0;
    out[off + 14] = 0.75;
    out[off + 15] = packTagVitality(groupTag, initVit);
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

/** Build initial exact-mode `fieldDim x fieldDim` field buffer (`vec4(zx, zy, lam, alpha)`). */
function buildInitialExactFieldBuffer(
  params: Level1cParams,
  geom: GpuScaleGeometry,
  fieldDim: number,
  phase1: number,
  phase2: number,
  phase3: number,
): Float32Array {
  const cells = fieldDim * fieldDim;
  const out = new Float32Array(cells * 4);
  const halfExt = geom.gridHalfExtent;
  const delta = (2 * halfExt) / fieldDim;
  const localParams: Level1cParams = { ...params, arenaRadius: geom.arenaRadius };

  for (let gy = 0; gy < fieldDim; gy++) {
    const cy = -halfExt + (gy + 0.5) * delta;
    for (let gx = 0; gx < fieldDim; gx++) {
      const cx = -halfExt + (gx + 0.5) * delta;
      const g = gy * fieldDim + gx;
      const [ex, ey] = level1cEnvBaselineAt(localParams, cx, cy, 0, phase1, phase2, phase3);
      out[g * 4] = ex;
      out[g * 4 + 1] = ey;
      out[g * 4 + 2] = Math.max(0.05, level1cLambdaAt(localParams, cx, cy));
      out[g * 4 + 3] = 0.0;
    }
  }
  return out;
}

function encodeGroupTag(tag: string | null): number {
  if (tag === "cult") return 1.0;
  if (tag === "mainstream") return 2.0;
  if (tag === "outsider") return 3.0;
  return 0.0;
}

function decodeGroupTag(packed: number): string | null {
  const code = unpackGroupTagCode(packed);
  if (code === 1) return "cult";
  if (code === 2) return "mainstream";
  if (code === 3) return "outsider";
  return null;
}

function exactSigmoid(x: number): number {
  const xc = clamp(x, -16, 16);
  return 1 / (1 + Math.exp(-xc));
}

function exactLogit(p: number): number {
  const pc = clamp(p, 1e-6, 1 - 1e-6);
  return Math.log(pc / (1 - pc));
}

function exactBayesianInfoGain2D(sigI2: number, sigJ2: number, sigSoc2: number): number {
  const denom = Math.max(sigJ2 + Math.max(sigSoc2, 1e-4), 1e-5);
  return Math.log(1 + Math.max(sigI2, 1e-5) / denom);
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
  private readonly splatNeedsPipeline: GPUComputePipeline;
  private readonly stepResourceGridPipeline: GPUComputePipeline;
  private readonly stepAgentsPipeline: GPUComputePipeline;
  private readonly subsamplePipeline: GPUComputePipeline;
  private readonly denseHashClearPipeline: GPUComputePipeline;
  private readonly denseHashCountPipeline: GPUComputePipeline;
  private readonly denseHashScanPipeline: GPUComputePipeline;
  private readonly denseHashScatterPipeline: GPUComputePipeline;
  private readonly denseScatterEllPipeline: GPUComputePipeline;
  private readonly densePrepassPipeline: GPUComputePipeline;
  private readonly denseSplatFieldPipeline: GPUComputePipeline;
  private readonly denseStepAgentsPipeline: GPUComputePipeline;
  private readonly denseAdvanceFieldPipeline: GPUComputePipeline;
  private readonly denseBuildEdgesPipeline: GPUComputePipeline;
  private readonly renderFieldPipeline: GPURenderPipeline;
  private readonly renderEdgesPipeline: GPURenderPipeline;
  private readonly renderAgentsPipeline: GPURenderPipeline;
  private readonly renderLabelsPipeline: GPURenderPipeline;

  // Persistent uniform, spatial-hash, field & staging buffers
  private readonly simUniformBuf: GPUBuffer;
  private readonly renderUniformBuf: GPUBuffer;
  private readonly labelUniformBuf: GPUBuffer;
  private readonly needsUniformBuf: GPUBuffer;
  private readonly needsMetaBuf: GPUBuffer;
  private readonly needsAccumBuf: GPUBuffer;
  private readonly denseNeedsUniformBuf: GPUBuffer;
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
  private splatNeedsBG: GPUBindGroup;
  private readonly stepResourceGridBG: GPUBindGroup;
  private stepAgentsBG: GPUBindGroup;
  private subsampleBG: GPUBindGroup;
  private renderFieldBG: GPUBindGroup;
  private renderAgentsBGPair: [GPUBindGroup, GPUBindGroup];
  private extRenderFieldBG: GPUBindGroup;
  private extRenderEdgesBG: GPUBindGroup;
  private extRenderAgentsBG: GPUBindGroup;

  // Lazy Exact-Dense GPU buffers & ping-pong bind groups
  private computeMode: "exact" | "swarm" = "swarm";
  private exactCapacity = 0;
  private exactFieldDim = 16;
  private exactEllStride = 256;
  private exactParity: 0 | 1 = 0;
  private exactEllParity: 0 | 1 = 0;
  private exactErrorsOn = false;
  private lastExactTrailT = -1;
  private latestApexId = 0;
  private latestHierarchyAsym = 0;

  private ellABuf: GPUBuffer | null = null;
  private ellBBuf: GPUBuffer | null = null;
  private exactOverridesBuf: GPUBuffer | null = null;
  private densePreTelemBuf: GPUBuffer | null = null;
  private denseHashBuf: GPUBuffer | null = null;
  private denseTrailsBuf: GPUBuffer | null = null;
  private denseFieldWorkBuf: GPUBuffer | null = null;
  private denseSelMaskBuf: GPUBuffer | null = null;
  private denseEdgesBuf: GPUBuffer | null = null;
  private denseRingMetaBuf: GPUBuffer | null = null;
  private readonly dummyRingMetaBuf: GPUBuffer;
  private exactReadAgentsBuf: GPUBuffer | null = null;
  private exactReadTelemBuf: GPUBuffer | null = null;
  private exactReadFieldBuf: GPUBuffer | null = null;

  private denseHashClearBG: GPUBindGroup | null = null;
  private denseHashCountBG: [GPUBindGroup, GPUBindGroup] | null = null;
  private denseHashScanBG: GPUBindGroup | null = null;
  private denseHashScatterBG: [GPUBindGroup, GPUBindGroup] | null = null;
  private denseScatterEllBG: GPUBindGroup | null = null;
  private densePrepassBG: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]] | null = null;
  private denseSplatBG: [GPUBindGroup, GPUBindGroup] | null = null;
  private denseStepAgentsBG: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]] | null = null;
  private denseAdvanceFieldBG: GPUBindGroup | null = null;
  private denseBuildEdgesBG: [GPUBindGroup, GPUBindGroup] | null = null;
  private exactRenderEdgesBG: GPUBindGroup | null = null;
  private exactRenderAgentsBGPair: [GPUBindGroup, GPUBindGroup] | null = null;
  private exactRenderLabelsBGPair: [GPUBindGroup, GPUBindGroup] | null = null;
  private exactSelectedIds: number[] = [];
  private exactLabelCount = 0;
  private lastLabelKey = "";
  private readonly labelUniformU32 = new Uint32Array(LABEL_UNIFORM_BYTES / 4);

  // CPU mirror state for Exact-Dense mode
  private exactMapPending = false;
  private exactReadSeq = 0;
  private exactSnapVersion = 0;
  private exactSnapCache: {
    version: number;
    focalId: number | null;
    includeForces: boolean;
    snapshot: RealmSnapshot;
  } | null = null;
  private lastParamsRef: Level1cParams | null = null;
  private latestExactAgents = new Float32Array(0);
  private latestExactTelem = new Float32Array(0);
  private exactOverridesCpu = new Float32Array(0);
  private exactSelMaskCpu = new Uint32Array(0);
  private exactOverridesList: Partial<Level1cAgentOverrides>[] = [];
  private exactGroupTags: (string | null)[] = [];
  private exactPinnedSigma2: (number | null)[] = [];
  private exactPinnedBeliefId: number | null = null;
  private exactDraggedIds: Set<number> | null = null;
  private exactDraggedSigma2: number | null = null;
  private exactFieldZx = new Float32Array(FIELD_CELLS);
  private exactFieldZy = new Float32Array(FIELD_CELLS);
  private exactFieldLam = new Float32Array(FIELD_CELLS).fill(1);
  private exactFieldAlpha = new Float32Array(FIELD_CELLS);
  private exactCpuTrailX: number[][] = [];
  private exactCpuTrailY: number[][] = [];
  private lastExactCpuTrailT = -1;

  // CPU-side reusable scratch arrays (zero per-frame GC!)
  private readonly simUniformRaw = new ArrayBuffer(SIM_UNIFORM_BYTES);
  private readonly simUniformF32 = new Float32Array(this.simUniformRaw);
  private readonly simUniformU32 = new Uint32Array(this.simUniformRaw);
  private readonly renderUniformF32 = new Float32Array(RENDER_UNIFORM_FLOATS);
  private readonly needsUniformF32 = new Float32Array(NEEDS_UNIFORM_FLOATS);
  private readonly needsMetaF32 = new Float32Array(NEEDS_META_FLOATS);
  private readonly needsAccumZero = new Uint32Array(NEEDS_ACCUM_U32S);
  private readonly denseNeedsUniformF32 = new Float32Array(NEEDS_EXACT_UNIFORM_FLOATS);
  private readonly extFieldScratch = new Float32Array(FIELD_CELLS * 4);
  private exactResourceGrid: ResourceGrid | null = null;
  private exactSiteSamples: SiteGatherSample[] = [];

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
    this.geom = computeGpuScaleGeometry(initialCount, initialParams.arenaAspect ?? 0);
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
    this.splatNeedsPipeline = mkCompute("splat_needs", SPLAT_NEEDS_WGSL, "splat_needs");
    this.stepResourceGridPipeline = mkCompute(
      "step_resource_grid",
      STEP_RESOURCE_GRID_WGSL,
      "step_resource_grid",
    );
    this.stepAgentsPipeline = mkCompute("step_agents", STEP_AGENTS_WGSL, "step_agents");
    this.subsamplePipeline = mkCompute("extract_subsample", EXTRACT_SUBSAMPLE_WGSL, "extract_subsample");

    this.denseHashClearPipeline = mkCompute("dense_hash_clear", DENSE_HASH_CLEAR_WGSL, "dense_hash_clear");
    this.denseHashCountPipeline = mkCompute("dense_hash_count", DENSE_HASH_COUNT_WGSL, "dense_hash_count");
    this.denseHashScanPipeline = mkCompute("dense_hash_scan", DENSE_HASH_SCAN_WGSL, "dense_hash_scan");
    this.denseHashScatterPipeline = mkCompute("dense_hash_scatter", DENSE_HASH_SCATTER_WGSL, "dense_hash_scatter");
    this.denseScatterEllPipeline = mkCompute("dense_scatter_ell", DENSE_SCATTER_ELL_WGSL, "dense_scatter_ell");
    this.densePrepassPipeline = mkCompute("dense_prepass", DENSE_PREPASS_WGSL, "dense_prepass");
    this.denseSplatFieldPipeline = mkCompute("dense_splat_field", DENSE_SPLAT_FIELD_WGSL, "dense_splat_field");
    this.denseStepAgentsPipeline = mkCompute("dense_step_agents", DENSE_STEP_AGENTS_WGSL, "dense_step_agents");
    this.denseAdvanceFieldPipeline = mkCompute(
      "dense_advance_field",
      DENSE_ADVANCE_FIELD_WGSL,
      "dense_advance_field",
    );
    this.denseBuildEdgesPipeline = mkCompute("dense_build_edges", DENSE_BUILD_EDGES_WGSL, "dense_build_edges");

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

    const labelsRenderMod = device.createShaderModule({
      label: "render_labels",
      code: RENDER_LABELS_WGSL,
    });
    logShaderErrors("render_labels", labelsRenderMod);
    this.renderLabelsPipeline = device.createRenderPipeline({
      label: "render_labels_pipe",
      layout: "auto",
      vertex: { module: labelsRenderMod, entryPoint: "vs_labels" },
      fragment: {
        module: labelsRenderMod,
        entryPoint: "fs_labels",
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
    this.labelUniformBuf = device.createBuffer({
      label: "labelUniforms",
      size: LABEL_UNIFORM_BYTES,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.needsUniformBuf = device.createBuffer({
      label: "needsUniforms",
      size: NEEDS_UNIFORM_BYTES,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    packNeedsUniforms(this.needsUniformF32, false, null, initialParams.etaW);
    device.queue.writeBuffer(this.needsUniformBuf, 0, this.needsUniformF32);
    this.needsMetaBuf = device.createBuffer({
      label: "needsMeta",
      size: NEEDS_META_BYTES,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.needsAccumBuf = device.createBuffer({
      label: "needsAccum",
      size: NEEDS_ACCUM_BYTES,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.denseNeedsUniformBuf = device.createBuffer({
      label: "denseNeedsUniforms",
      size: NEEDS_EXACT_UNIFORM_BYTES,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    packDenseNeedsUniforms(this.denseNeedsUniformF32, false, null, initialParams.etaW);
    device.queue.writeBuffer(this.denseNeedsUniformBuf, 0, this.denseNeedsUniformF32);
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
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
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
    this.dummyRingMetaBuf = device.createBuffer({
      label: "dummyRingMeta",
      size: 64,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });

    // Allocate initial population ping-pong buffers
    const agentBytes = this.count * AGENT_STRIDE_BYTES;
    this.agentsABuf = device.createBuffer({
      label: "agentsA",
      size: agentBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
    });
    this.agentsBBuf = device.createBuffer({
      label: "agentsB",
      size: agentBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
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
    this.stepResourceGridBG = device.createBindGroup({
      layout: this.stepResourceGridPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.needsUniformBuf } },
        { binding: 2, resource: { buffer: this.needsMetaBuf } },
        { binding: 3, resource: { buffer: this.needsAccumBuf } },
      ],
    });
    this.renderFieldBG = device.createBindGroup({
      layout: this.renderFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.fieldStateBuf } },
        { binding: 2, resource: { buffer: this.needsUniformBuf } },
      ],
    });
    this.extRenderFieldBG = device.createBindGroup({
      layout: this.renderFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.extFieldBuf } },
        { binding: 2, resource: { buffer: this.needsUniformBuf } },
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
        { binding: 2, resource: { buffer: this.dummyRingMetaBuf } },
      ],
    });

    // Dynamic bind groups (referencing agentsA / agentsB)
    this.countSplatBG = this.buildCountSplatBG();
    this.scatterSortBG = this.buildScatterSortBG();
    this.splatNeedsBG = this.buildSplatNeedsBG();
    this.stepAgentsBG = this.buildStepAgentsBG();
    this.subsampleBG = this.buildSubsampleBG();
    this.renderAgentsBGPair = [
      this.buildRenderAgentsBGFor(this.agentsABuf),
      this.buildRenderAgentsBGFor(this.agentsBBuf),
    ];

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

  private buildSplatNeedsBG(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.splatNeedsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.agentsABuf } },
        { binding: 2, resource: { buffer: this.needsUniformBuf } },
        { binding: 3, resource: { buffer: this.needsAccumBuf } },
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
        { binding: 7, resource: { buffer: this.needsUniformBuf } },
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

  private buildRenderAgentsBGFor(
    agentsBuf: GPUBuffer,
    ringBuf: GPUBuffer = this.dummyRingMetaBuf,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.renderAgentsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: agentsBuf } },
        { binding: 2, resource: { buffer: ringBuf } },
      ],
    });
  }

  private exactActiveAgentsBuf(): GPUBuffer {
    return this.exactParity === 0 ? this.agentsABuf : this.agentsBBuf;
  }

  private exactActiveEllBuf(): GPUBuffer {
    return (this.exactEllParity === 0 ? this.ellABuf : this.ellBBuf)!;
  }

  private ensureExactCapacity(needed: number): void {
    const targetCap = needed <= 160 ? 256 : MAX_EXACT_AGENTS;
    const minAgentBytes = targetCap * AGENT_STRIDE_BYTES;

    if (!this.denseFieldWorkBuf) {
      this.denseFieldWorkBuf = this.device.createBuffer({
        label: "denseFieldWork",
        size: FIELD_CELLS * 16,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });
    }
    if (!this.denseHashBuf) {
      this.denseHashBuf = this.device.createBuffer({
        label: "denseHash",
        size: EXACT_HASH_BUF_U32S * 4,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });
    }
    if (!this.exactReadAgentsBuf) {
      this.exactReadAgentsBuf = this.device.createBuffer({
        label: "exactReadAgents",
        size: MAX_EXACT_AGENTS * AGENT_STRIDE_BYTES,
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      });
    }
    if (!this.exactReadTelemBuf) {
      this.exactReadTelemBuf = this.device.createBuffer({
        label: "exactReadTelem",
        size: MAX_EXACT_AGENTS * EXACT_TELEM_BYTES,
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      });
    }
    if (!this.exactReadFieldBuf) {
      this.exactReadFieldBuf = this.device.createBuffer({
        label: "exactReadField",
        size: FIELD_CELLS * 16,
        usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      });
    }

    const needResizeAgents = this.agentsABuf.size < minAgentBytes || this.agentsBBuf.size < minAgentBytes;
    if (needResizeAgents) {
      const oldA = this.agentsABuf;
      const oldB = this.agentsBBuf;
      this.agentsABuf = this.device.createBuffer({
        label: "agentsA",
        size: minAgentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });
      this.agentsBBuf = this.device.createBuffer({
        label: "agentsB",
        size: minAgentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });
      this.countSplatBG = this.buildCountSplatBG();
      this.scatterSortBG = this.buildScatterSortBG();
      this.splatNeedsBG = this.buildSplatNeedsBG();
      this.stepAgentsBG = this.buildStepAgentsBG();
      this.subsampleBG = this.buildSubsampleBG();
      this.renderAgentsBGPair = [
        this.buildRenderAgentsBGFor(this.agentsABuf),
        this.buildRenderAgentsBGFor(this.agentsBBuf),
      ];
      oldA.destroy();
      oldB.destroy();
    }

    if (this.exactCapacity < targetCap || this.ellABuf === null) {
      this.ellABuf?.destroy();
      this.ellBBuf?.destroy();
      this.exactOverridesBuf?.destroy();
      this.densePreTelemBuf?.destroy();
      this.denseTrailsBuf?.destroy();
      this.denseSelMaskBuf?.destroy();
      this.denseEdgesBuf?.destroy();
      this.denseRingMetaBuf?.destroy();

      this.exactCapacity = targetCap;
      this.exactEllStride = targetCap;

      const ellBBytes =
        Math.max(
          targetCap <= 256 ? targetCap * targetCap : targetCap * EXACT_ELL_DELTA_STRIDE_FLOATS,
          256 * 256,
        ) * 4;
      const edgeSegs =
        targetCap <= 256 ? EXACT_EDGE_SEGS_PER_AGENT : EXACT_LARGE_EDGE_SEGS_PER_AGENT;

      this.ellABuf = this.device.createBuffer({
        label: "ellA",
        size: targetCap * targetCap * 4,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });
      this.ellBBuf = this.device.createBuffer({
        label: "ellB",
        size: ellBBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });
      this.exactOverridesBuf = this.device.createBuffer({
        label: "exactOverrides",
        size: targetCap * EXACT_OVERRIDE_BYTES,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });
      this.densePreTelemBuf = this.device.createBuffer({
        label: "densePreTelem",
        size: targetCap * 8 * 16,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST,
      });
      this.denseTrailsBuf = this.device.createBuffer({
        label: "denseTrails",
        size: targetCap * EXACT_TRAIL_STRIDE_VEC2 * 8,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });
      this.denseSelMaskBuf = this.device.createBuffer({
        label: "denseSelMask",
        size: targetCap * 4,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });
      this.denseEdgesBuf = this.device.createBuffer({
        label: "denseEdges",
        size: targetCap * edgeSegs * 2 * EDGE_VERT_FLOATS * 4,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });
      this.denseRingMetaBuf = this.device.createBuffer({
        label: "denseRingMeta",
        size: targetCap * 16,
        usage: GPU_BUFFER_USAGE.STORAGE,
      });

      const nextAgents = new Float32Array(targetCap * AGENT_STRIDE_FLOATS);
      if (this.latestExactAgents.length > 0) {
        nextAgents.set(this.latestExactAgents.subarray(0, Math.min(this.latestExactAgents.length, nextAgents.length)));
      }
      this.latestExactAgents = nextAgents;

      const nextTelem = new Float32Array(targetCap * EXACT_TELEM_FLOATS);
      if (this.latestExactTelem.length > 0) {
        nextTelem.set(this.latestExactTelem.subarray(0, Math.min(this.latestExactTelem.length, nextTelem.length)));
      }
      this.latestExactTelem = nextTelem;

      const nextOv = new Float32Array(targetCap * EXACT_OVERRIDE_FLOATS);
      if (this.exactOverridesCpu.length > 0) {
        nextOv.set(this.exactOverridesCpu.subarray(0, Math.min(this.exactOverridesCpu.length, nextOv.length)));
      }
      this.exactOverridesCpu = nextOv;

      const nextSel = new Uint32Array(targetCap);
      if (this.exactSelMaskCpu.length > 0) {
        nextSel.set(this.exactSelMaskCpu.subarray(0, Math.min(this.exactSelMaskCpu.length, nextSel.length)));
      }
      this.exactSelMaskCpu = nextSel;

      this.rebuildExactBindGroups();
    } else if (needResizeAgents) {
      this.rebuildExactBindGroups();
    }
  }

  private rebuildExactBindGroups(): void {
    if (
      !this.ellABuf ||
      !this.ellBBuf ||
      !this.exactOverridesBuf ||
      !this.densePreTelemBuf ||
      !this.denseHashBuf ||
      !this.denseTrailsBuf ||
      !this.denseFieldWorkBuf ||
      !this.denseSelMaskBuf ||
      !this.denseEdgesBuf ||
      !this.denseRingMetaBuf
    ) {
      return;
    }

    const agentsPair: [GPUBuffer, GPUBuffer] = [this.agentsABuf, this.agentsBBuf];
    const ellPair: [GPUBuffer, GPUBuffer] = [this.ellABuf, this.ellBBuf];

    this.denseHashClearBG = this.device.createBindGroup({
      layout: this.denseHashClearPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.denseHashBuf } }],
    });

    const mkHashCount = (p: 0 | 1): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.denseHashCountPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: this.denseHashBuf! } },
        ],
      });
    this.denseHashCountBG = [mkHashCount(0), mkHashCount(1)];

    this.denseHashScanBG = this.device.createBindGroup({
      layout: this.denseHashScanPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.denseHashBuf } }],
    });

    const mkHashScatter = (p: 0 | 1): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.denseHashScatterPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: this.denseHashBuf! } },
        ],
      });
    this.denseHashScatterBG = [mkHashScatter(0), mkHashScatter(1)];

    this.denseScatterEllBG = this.device.createBindGroup({
      layout: this.denseScatterEllPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.ellBBuf } },
        { binding: 2, resource: { buffer: this.ellABuf } },
      ],
    });

    const mkPrepass = (p: 0 | 1, ep: 0 | 1): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.densePrepassPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: ellPair[ep] } },
          { binding: 3, resource: { buffer: this.exactOverridesBuf! } },
          { binding: 4, resource: { buffer: this.densePreTelemBuf! } },
          { binding: 5, resource: { buffer: this.denseHashBuf! } },
        ],
      });
    this.densePrepassBG = [
      [mkPrepass(0, 0), mkPrepass(0, 1)],
      [mkPrepass(1, 0), mkPrepass(1, 1)],
    ];

    const mkSplat = (p: 0 | 1): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.denseSplatFieldPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: this.densePreTelemBuf! } },
          { binding: 3, resource: { buffer: this.fieldStateBuf } },
          { binding: 4, resource: { buffer: this.denseFieldWorkBuf! } },
          { binding: 5, resource: { buffer: this.denseHashBuf! } },
        ],
      });
    this.denseSplatBG = [mkSplat(0), mkSplat(1)];

    const mkStep = (p: 0 | 1, ep: 0 | 1): GPUBindGroup => {
      const q: 0 | 1 = p === 0 ? 1 : 0;
      const eq: 0 | 1 = ep === 0 ? 1 : 0;
      return this.device.createBindGroup({
        layout: this.denseStepAgentsPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: agentsPair[q] } },
          { binding: 3, resource: { buffer: ellPair[ep] } },
          { binding: 4, resource: { buffer: ellPair[eq] } },
          { binding: 5, resource: { buffer: this.exactOverridesBuf! } },
          { binding: 6, resource: { buffer: this.densePreTelemBuf! } },
          { binding: 7, resource: { buffer: this.fieldStateBuf } },
          { binding: 8, resource: { buffer: this.denseHashBuf! } },
          { binding: 9, resource: { buffer: this.denseNeedsUniformBuf } },
        ],
      });
    };
    this.denseStepAgentsBG = [
      [mkStep(0, 0), mkStep(0, 1)],
      [mkStep(1, 0), mkStep(1, 1)],
    ];

    this.denseAdvanceFieldBG = this.device.createBindGroup({
      layout: this.denseAdvanceFieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuf } },
        { binding: 1, resource: { buffer: this.fieldStateBuf } },
        { binding: 2, resource: { buffer: this.denseFieldWorkBuf } },
      ],
    });

    const mkEdges = (p: 0 | 1): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.denseBuildEdgesPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.simUniformBuf } },
          { binding: 1, resource: { buffer: agentsPair[p] } },
          { binding: 2, resource: { buffer: this.densePreTelemBuf! } },
          { binding: 3, resource: { buffer: this.denseSelMaskBuf! } },
          { binding: 4, resource: { buffer: this.denseTrailsBuf! } },
          { binding: 5, resource: { buffer: this.denseEdgesBuf! } },
          { binding: 6, resource: { buffer: this.exactOverridesBuf! } },
          { binding: 7, resource: { buffer: this.denseRingMetaBuf! } },
        ],
      });
    this.denseBuildEdgesBG = [mkEdges(0), mkEdges(1)];

    this.exactRenderAgentsBGPair = [
      this.buildRenderAgentsBGFor(this.agentsABuf, this.denseRingMetaBuf),
      this.buildRenderAgentsBGFor(this.agentsBBuf, this.denseRingMetaBuf),
    ];

    const mkLabelsBG = (agentsBuf: GPUBuffer): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.renderLabelsPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.renderUniformBuf } },
          { binding: 1, resource: { buffer: agentsBuf } },
          { binding: 2, resource: { buffer: this.labelUniformBuf } },
        ],
      });
    this.exactRenderLabelsBGPair = [
      mkLabelsBG(this.agentsABuf),
      mkLabelsBG(this.agentsBBuf),
    ];

    this.exactRenderEdgesBG = this.device.createBindGroup({
      layout: this.renderEdgesPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuf } },
        { binding: 1, resource: { buffer: this.denseEdgesBuf } },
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
    this.ensureResourceGrid(true);
    this.uploadNeedsUniforms(true);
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

  public getComputeMode(): "exact" | "swarm" {
    return this.computeMode;
  }

  public isExactMode(): boolean {
    return this.computeMode === "exact";
  }

  private bumpExactSnap(): void {
    this.exactSnapVersion += 1;
    this.exactSnapCache = null;
  }

  public resizePopulation(
    newCount: number,
    presetId: DidacticPresetId,
    params: Level1cParams,
  ): void {
    if (this.disposed || this.deviceLost) return;
    this.computeMode = "swarm";
    this.exactReadSeq += 1;
    this.bumpExactSnap();
    const nextGeom = computeGpuScaleGeometry(newCount, params.arenaAspect ?? 0);
    this.presetId = presetId;
    this.params = { ...params };
    this.geom = nextGeom;

    const agentBytes = nextGeom.count * AGENT_STRIDE_BYTES;
    if (nextGeom.count !== this.count || this.agentsABuf.size !== agentBytes) {
      this.count = nextGeom.count;
      const oldA = this.agentsABuf;
      const oldB = this.agentsBBuf;

      this.agentsABuf = this.device.createBuffer({
        label: "agentsA",
        size: agentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });
      this.agentsBBuf = this.device.createBuffer({
        label: "agentsB",
        size: agentBytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
      });

      this.countSplatBG = this.buildCountSplatBG();
      this.scatterSortBG = this.buildScatterSortBG();
      this.splatNeedsBG = this.buildSplatNeedsBG();
      this.stepAgentsBG = this.buildStepAgentsBG();
      this.subsampleBG = this.buildSubsampleBG();
      this.renderAgentsBGPair = [
        this.buildRenderAgentsBGFor(this.agentsABuf),
        this.buildRenderAgentsBGFor(this.agentsBBuf),
      ];
      if (this.ellABuf !== null) {
        this.rebuildExactBindGroups();
      }

      oldA.destroy();
      oldB.destroy();
    }

    this.uploadInitialState();
  }

  public resetPreset(presetId: DidacticPresetId, params: Level1cParams): void {
    if (this.disposed || this.deviceLost) return;
    if (this.computeMode === "exact") {
      this.enterExactPopulation(this.count, presetId, params);
      return;
    }
    this.presetId = presetId;
    this.params = { ...params };
    this.uploadInitialState();
  }

  private ensureResourceGrid(forceReset = false): ResourceGrid {
    const bounds = computeArenaBounds(this.geom.arenaRadius, this.geom.arenaAspect);
    const targetMaxHalf = Math.max(0.5, this.geom.arenaRadius, bounds.maxHalf);
    const expectedHalfExt = targetMaxHalf * 1.1;
    const maxDim =
      this.computeMode === "exact" ? RESOURCE_GRID_EXACT_MAX_DIM : RESOURCE_GRID_MAX_DIM;
    const expectedDim = Math.min(
      maxDim,
      recommendedResourceGridDim(this.count, this.geom.arenaRadius, this.geom.arenaAspect),
    );
    if (
      forceReset ||
      !this.exactResourceGrid ||
      this.exactResourceGrid.dim !== expectedDim ||
      this.exactResourceGrid.halfExtent < targetMaxHalf * 1.02 ||
      Math.abs(this.exactResourceGrid.halfExtent - expectedHalfExt) > expectedHalfExt * 0.25
    ) {
      this.exactResourceGrid = createInitialResourceGrid(
        this.geom.arenaRadius,
        this.seed,
        this.geom.arenaAspect,
        expectedDim,
      );
    }
    return this.exactResourceGrid;
  }

  private writeNeedsBufferToGpu(): void {
    const enabled = (this.needsUniformF32[0] ?? 0) > 0.5;
    if (!enabled) {
      this.device.queue.writeBuffer(this.needsUniformBuf, 0, this.needsUniformF32, 0, 4);
      return;
    }
    const dim = Math.max(
      1,
      Math.min(RESOURCE_GRID_MAX_DIM, Math.round(this.needsUniformF32[1] ?? 1)),
    );
    const cells = dim * dim;
    this.device.queue.writeBuffer(this.needsUniformBuf, 0, this.needsUniformF32, 0, 4 + cells);
    this.device.queue.writeBuffer(
      this.needsUniformBuf,
      (4 + RESOURCE_GRID_MAX_CELLS) * 4,
      this.needsUniformF32,
      4 + RESOURCE_GRID_MAX_CELLS,
      cells,
    );
  }

  private uploadNeedsUniforms(syncSwarmMeta = false): void {
    const enabled = Boolean(this.params.needsEnabled);
    if (enabled) {
      this.ensureResourceGrid();
    }
    packNeedsUniforms(
      this.needsUniformF32,
      enabled,
      this.exactResourceGrid,
      this.params.etaW,
    );
    this.writeNeedsBufferToGpu();
    if (syncSwarmMeta) {
      packNeedsMetaBuffer(this.needsMetaF32, enabled ? this.exactResourceGrid : null);
      this.device.queue.writeBuffer(this.needsMetaBuf, 0, this.needsMetaF32);
      this.device.queue.writeBuffer(this.needsAccumBuf, 0, this.needsAccumZero);
    }
    if (this.computeMode === "exact") {
      packDenseNeedsUniforms(
        this.denseNeedsUniformF32,
        enabled,
        this.exactResourceGrid,
        this.params.etaW,
      );
      this.device.queue.writeBuffer(this.denseNeedsUniformBuf, 0, this.denseNeedsUniformF32);
    }
  }

  public setParams(params: Level1cParams, loopEnabled: boolean): void {
    const changed = this.lastParamsRef !== params || this.loopEnabled !== loopEnabled;
    if (!changed) return;
    this.lastParamsRef = params;
    const wasCut = this.params.commCut;
    const wasNeeds = Boolean(this.params.needsEnabled);
    const nowNeeds = Boolean(params.needsEnabled);
    this.params = { ...params };
    this.loopEnabled = loopEnabled;
    const nextAspect = params.arenaAspect ?? 0;
    if (Math.abs(nextAspect - this.geom.arenaAspect) > 1e-4) {
      const nextBounds = computeArenaBounds(this.geom.arenaRadius, nextAspect);
      const nextGridHalf = nextBounds.isRect
        ? Math.max(this.geom.gridHalfExtent, nextBounds.maxHalf * 1.15)
        : this.geom.gridHalfExtent;
      this.geom = {
        ...this.geom,
        arenaAspect: nextBounds.isRect ? nextAspect : 0,
        arenaHalfX: nextBounds.halfX,
        arenaHalfY: nextBounds.halfY,
        gridHalfExtent: nextGridHalf,
      };
    }
    if (nowNeeds !== wasNeeds) {
      if (nowNeeds) {
        this.ensureResourceGrid(true);
      }
      if (this.computeMode === "exact") {
        const initVit = this.count === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY;
        for (let i = 0; i < this.count; i++) {
          const tagCode = encodeGroupTag(this.exactGroupTags[i] ?? null);
          this.latestExactAgents[i * AGENT_STRIDE_FLOATS + 15] = packTagVitality(tagCode, initVit);
          this.latestExactTelem[i * EXACT_TELEM_FLOATS + 15] = nowNeeds ? initVit : 0;
        }
        if (this.count > 0) {
          this.device.queue.writeBuffer(
            this.exactActiveAgentsBuf(),
            0,
            this.latestExactAgents,
            0,
            this.count * AGENT_STRIDE_FLOATS,
          );
        }
        if (this.densePreTelemBuf && this.count > 0) {
          this.device.queue.writeBuffer(
            this.densePreTelemBuf,
            this.exactEllStride * 2 * 16,
            this.latestExactTelem,
            0,
            this.count * EXACT_TELEM_FLOATS,
          );
        }
      }
      this.uploadNeedsUniforms(nowNeeds);
    } else if (nowNeeds && this.computeMode === "exact") {
      this.uploadNeedsUniforms(false);
    }
    this.bumpExactSnap();
    if (this.computeMode === "exact" && wasCut && !params.commCut && this.ellABuf) {
      this.reinitExactEllFromCpu();
      this.refreshExactEdges();
    }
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
   * Drop a diverse cluster of opposing Outsider agents directly into GPU memory
   * via a tiny partial `queue.writeBuffer` upload (zero full-buffer stall).
   */
  public dropOutsiders(wx: number, wy: number, clusterSize = 64): void {
    if (this.disposed || this.deviceLost) return;
    const nDrop = Math.max(1, Math.min(clusterSize, this.count));
    const buf = new Float32Array(nDrop * AGENT_STRIDE_FLOATS);
    const golden = Math.PI * (3 - Math.sqrt(5));
    const baseAng = Math.PI + this.outsiderDiversityIdx * golden;
    this.outsiderDiversityIdx += 1;
    const spread = Math.max(this.geom.bodyRadius * 2.2, this.geom.arenaRadius * 0.035);
    const vScale = Math.max(1.0, this.geom.velScale);

    for (let k = 0; k < nDrop; k++) {
      const off = k * AGENT_STRIDE_FLOATS;
      const a = k * golden;
      const r = spread * Math.sqrt((k + 0.5) / nDrop);
      const ang = baseAng + (Math.random() - 0.5) * 0.55;
      const bMag = 0.62 + 0.32 * Math.random();
      const bx = Math.cos(ang) * bMag;
      const by = Math.sin(ang) * bMag;
      const vAng = Math.random() * Math.PI * 2;
      const vSpd = (0.05 + 0.14 * Math.random()) * vScale;
      // Vary certainty (0.025..0.65) and sensory openness gateLogit (-0.8..2.2) across the cluster
      const sig2 = clamp(0.025 * Math.exp(Math.random() * Math.log(0.65 / 0.025)), 0.022, 0.68);
      const gateLogit = clamp(-0.8 + Math.random() * 3.0, -3.0, 3.2);

      const bounds = computeArenaBounds(this.geom.arenaRadius, this.geom.arenaAspect);
      const limX = bounds.halfX * 0.96;
      const limY = bounds.halfY * 0.96;
      buf[off] = clamp(wx + Math.cos(a) * r, -limX, limX);
      buf[off + 1] = clamp(wy + Math.sin(a) * r, -limY, limY);
      buf[off + 2] = Math.cos(vAng) * vSpd;
      buf[off + 3] = Math.sin(vAng) * vSpd;
      buf[off + 4] = bx;
      buf[off + 5] = by;
      buf[off + 6] = bx;
      buf[off + 7] = by;
      buf[off + 8] = bx;
      buf[off + 9] = by;
      buf[off + 10] = sig2;
      buf[off + 11] = gateLogit;
      buf[off + 12] = 0.45 + 0.4 * Math.random();
      buf[off + 13] = 0.0;
      buf[off + 14] = 0.92;
      buf[off + 15] = packTagVitality(
        3,
        this.count === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY,
      );
    }

    const startIdx = this.outsiderCursor % Math.max(1, this.count - nDrop + 1);
    this.outsiderCursor = (this.outsiderCursor + nDrop) % this.count;
    const targetBuf = this.computeMode === "exact" ? this.exactActiveAgentsBuf() : this.agentsABuf;
    this.device.queue.writeBuffer(targetBuf, startIdx * AGENT_STRIDE_BYTES, buf);
  }

  private packAgentOverrideAt(id: number): void {
    const off = id * EXACT_OVERRIDE_FLOATS;
    const ov = this.exactOverridesList[id] ?? {};
    const out = this.exactOverridesCpu;
    out[off] = ov.piBms ?? OVERRIDE_UNSET;
    out[off + 1] = ov.c0 ?? OVERRIDE_UNSET;
    out[off + 2] = ov.eOut ?? OVERRIDE_UNSET;
    out[off + 3] = ov.sigmaSoc2 ?? OVERRIDE_UNSET;
    out[off + 4] = ov.igWeight ?? OVERRIDE_UNSET;
    out[off + 5] = ov.piConformity ?? OVERRIDE_UNSET;
    out[off + 6] = ov.piAuth ?? OVERRIDE_UNSET;
    out[off + 7] = ov.piSelf ?? OVERRIDE_UNSET;
    out[off + 8] = ov.g0 ?? OVERRIDE_UNSET;
    out[off + 9] = ov.ePref ?? OVERRIDE_UNSET;

    const dragSig = this.exactDraggedIds?.has(id) ? this.exactDraggedSigma2 : null;
    const pinSig = dragSig ?? this.exactPinnedSigma2[id] ?? null;
    out[off + 10] = pinSig !== null && pinSig > 0 ? clamp(pinSig, 0.015, 0.9) : -1.0;

    const beliefPinned = this.exactPinnedBeliefId === id;
    const hasCustom = hasCustomLevel1cOverrides({ overrides: ov });
    out[off + 11] = (beliefPinned ? 1 : 0) | (hasCustom ? 2 : 0);

    const aOff = id * AGENT_STRIDE_FLOATS;
    out[off + 12] = beliefPinned ? (this.latestExactAgents[aOff + 4] ?? 0) : 0;
    out[off + 13] = beliefPinned ? (this.latestExactAgents[aOff + 5] ?? 0) : 0;
    out[off + 14] = 0;
    out[off + 15] = 0;
  }

  private uploadOverrideRange(minId: number, maxId: number): void {
    if (!this.exactOverridesBuf || maxId < minId) return;
    const startFloats = minId * EXACT_OVERRIDE_FLOATS;
    const endFloats = (maxId + 1) * EXACT_OVERRIDE_FLOATS;
    this.device.queue.writeBuffer(
      this.exactOverridesBuf,
      startFloats * 4,
      this.exactOverridesCpu,
      startFloats,
      endFloats - startFloats,
    );
  }

  private reinitExactEllFromCpu(): void {
    if (!this.ellABuf || !this.ellBBuf) return;
    const n = this.count;
    const stride = this.exactEllStride;
    const ellBuf = new Float32Array(n * stride);
    const inv2Rs2 = 0.5 / Math.max(1e-8, this.geom.senseRadius * this.geom.senseRadius);
    const P = this.params;

    for (let i = 0; i < n; i++) {
      const aOff = i * AGENT_STRIDE_FLOATS;
      const ax = this.latestExactAgents[aOff] ?? 0;
      const ay = this.latestExactAgents[aOff + 1] ?? 0;
      const bx = this.latestExactAgents[aOff + 4] ?? 0;
      const by = this.latestExactAgents[aOff + 5] ?? 0;
      const sigI2 = clamp(this.latestExactAgents[aOff + 10] ?? 0.25, 0.015, 0.9);
      const ovI = this.exactOverridesList[i] ?? {};
      const piBms = ovI.piBms ?? P.piBms;
      const c0 = ovI.c0 ?? P.c0;
      const igW = ovI.igWeight ?? P.igWeight;
      const sigSoc2 = Math.max(1e-4, ovI.sigmaSoc2 ?? P.sigmaSoc2);
      const row = i * stride;
      for (let j = 0; j < n; j++) {
        if (i === j) {
          ellBuf[row + j] = 0;
          continue;
        }
        if (P.commCut) {
          ellBuf[row + j] = -12;
          continue;
        }
        const bOff = j * AGENT_STRIDE_FLOATS;
        const dx = ax - (this.latestExactAgents[bOff] ?? 0);
        const dy = ay - (this.latestExactAgents[bOff + 1] ?? 0);
        const sxJ = this.latestExactAgents[bOff + 6] ?? 0;
        const syJ = this.latestExactAgents[bOff + 7] ?? 0;
        const sigJ2 = clamp(this.latestExactAgents[bOff + 10] ?? 0.25, 0.015, 0.9);
        const K = Math.exp(-(dx * dx + dy * dy) * inv2Rs2);
        const errB = 0.5 * piBms * ((bx - sxJ) ** 2 + (by - syJ) ** 2);
        const igIJ = exactBayesianInfoGain2D(sigI2, sigJ2, sigSoc2);
        const igJI = exactBayesianInfoGain2D(sigJ2, sigI2, sigSoc2);
        const ellPrior = clamp(-0.15 + igW * (igIJ - igJI), -5.5, 5.5);
        ellBuf[row + j] = clamp(ellPrior + K * (c0 - errB), -5.5, 5.5);
      }
    }
    this.device.queue.writeBuffer(this.exactActiveEllBuf(), 0, ellBuf);
  }

  private seedExactTelemFromCpu(
    ellFlat: Float32Array | null,
    ellRowStride: number,
    cpuVitalities?: readonly number[],
  ): void {
    const n = this.count;
    const P = this.params;
    const inv2Rs2 = 0.5 / Math.max(1e-8, this.geom.senseRadius * this.geom.senseRadius);

    for (let i = 0; i < n; i++) {
      const aOff = i * AGENT_STRIDE_FLOATS;
      const tOff = i * EXACT_TELEM_FLOATS;
      const ax = this.latestExactAgents[aOff] ?? 0;
      const ay = this.latestExactAgents[aOff + 1] ?? 0;
      const bx = this.latestExactAgents[aOff + 4] ?? 0;
      const by = this.latestExactAgents[aOff + 5] ?? 0;
      const sigI2 = clamp(this.latestExactAgents[aOff + 10] ?? 0.25, 0.015, 0.9);
      const localZ = this.sampleExactCpuField(ax, ay);

      let inTrustSum = 0;
      let outTrustSum = 0;
      let kSum = 0;
      let peerGapNum = 0;
      let peerGapDen = 0;
      let parentId = -1;
      let bestParentW = 0.24;
      let bestParentEffW = 0;
      const topIds = [-1, -1, -1, -1];
      const topWs = [0, 0, 0, 0];
      const topEffs = [0, 0, 0, 0];

      if (ellFlat && !P.commCut && n <= 256) {
        const rowI = i * ellRowStride;
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const bOff = j * AGENT_STRIDE_FLOATS;
          const dx = ax - (this.latestExactAgents[bOff] ?? 0);
          const dy = ay - (this.latestExactAgents[bOff + 1] ?? 0);
          const K = Math.exp(-(dx * dx + dy * dy) * inv2Rs2);
          const w = clamp(exactSigmoid(ellFlat[rowI + j] ?? -0.15), 1e-7, 1 - 1e-7);
          const wji = clamp(exactSigmoid(ellFlat[j * ellRowStride + i] ?? -0.15), 1e-7, 1 - 1e-7);
          const sxJ = this.latestExactAgents[bOff + 6] ?? 0;
          const syJ = this.latestExactAgents[bOff + 7] ?? 0;
          const sigJ2 = clamp(this.latestExactAgents[bOff + 10] ?? 0.25, 0.015, 0.9);

          outTrustSum += w * K;
          inTrustSum += wji * K;
          kSum += K;
          if (K >= 0.135) {
            peerGapNum += K * Math.hypot(bx - sxJ, by - syJ);
            peerGapDen += K;
          }
          if (w > bestParentW && sigJ2 < sigI2 * 0.94) {
            bestParentW = w;
            bestParentEffW = w * K;
            parentId = j;
          }
          const effW = w * K;
          if (w >= 0.14 && effW > topEffs[3]!) {
            let insId = j;
            let insW = w;
            let insEff = effW;
            for (let s = 0; s < 4; s++) {
              if (insEff > topEffs[s]!) {
                const tmpId = topIds[s]!;
                const tmpW = topWs[s]!;
                const tmpEff = topEffs[s]!;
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
      }

      const emp = this.latestExactAgents[aOff + 12] ?? 0.42;
      this.latestExactTelem[tOff] = emp * 0.5;
      this.latestExactTelem[tOff + 1] = emp * 0.5;
      this.latestExactTelem[tOff + 2] = 0;
      this.latestExactTelem[tOff + 3] = 1.0;
      this.latestExactTelem[tOff + 4] = (bx - localZ.zx) ** 2 + (by - localZ.zy) ** 2;
      this.latestExactTelem[tOff + 5] = kSum > 0.05 ? inTrustSum / kSum : 0;
      this.latestExactTelem[tOff + 6] = kSum > 0.05 ? outTrustSum / kSum : 0;
      this.latestExactTelem[tOff + 7] = parentId;
      this.latestExactTelem[tOff + 8] = localZ.zx;
      this.latestExactTelem[tOff + 9] = localZ.zy;
      this.latestExactTelem[tOff + 10] = parentId >= 0 ? bestParentW : 0;
      this.latestExactTelem[tOff + 11] = parentId >= 0 ? bestParentEffW : 0;
      this.latestExactTelem[tOff + 12] = 0;
      this.latestExactTelem[tOff + 13] = 0;
      this.latestExactTelem[tOff + 14] = peerGapDen > 1e-6 ? clamp(peerGapNum / peerGapDen, 0, 1.5) : 0;
      const initVit = clamp(
        cpuVitalities?.[i] ?? (n === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY),
        0.0,
        1.0,
      );
      this.latestExactTelem[tOff + 15] = P.needsEnabled ? initVit : 0;
      this.latestExactTelem[tOff + 16] = topIds[0]!;
      this.latestExactTelem[tOff + 17] = topWs[0]!;
      this.latestExactTelem[tOff + 18] = topIds[1]!;
      this.latestExactTelem[tOff + 19] = topWs[1]!;
      this.latestExactTelem[tOff + 20] = topIds[2]!;
      this.latestExactTelem[tOff + 21] = topWs[2]!;
      this.latestExactTelem[tOff + 22] = topIds[3]!;
      this.latestExactTelem[tOff + 23] = topWs[3]!;
    }
    if (this.densePreTelemBuf && n > 0) {
      this.device.queue.writeBuffer(
        this.densePreTelemBuf,
        this.exactEllStride * 2 * 16,
        this.latestExactTelem,
        0,
        n * EXACT_TELEM_FLOATS,
      );
    }
  }

  private sampleExactCpuField(x: number, y: number): { zx: number; zy: number } {
    const P = this.params;
    const fDim = this.exactFieldDim;
    const halfExt = this.geom.gridHalfExtent;
    const delta = (2 * halfExt) / Math.max(2, fDim);
    const fx = clamp((x + halfExt) / delta - 0.5, 0, fDim - 1);
    const fy = clamp((y + halfExt) / delta - 0.5, 0, fDim - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(fDim - 1, x0 + 1);
    const y1 = Math.min(fDim - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const i00 = y0 * fDim + x0;
    const i10 = y0 * fDim + x1;
    const i01 = y1 * fDim + x0;
    const i11 = y1 * fDim + x1;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    let zx =
      w00 * (this.exactFieldZx[i00] ?? 0) +
      w10 * (this.exactFieldZx[i10] ?? 0) +
      w01 * (this.exactFieldZx[i01] ?? 0) +
      w11 * (this.exactFieldZx[i11] ?? 0);
    let zy =
      w00 * (this.exactFieldZy[i00] ?? 0) +
      w10 * (this.exactFieldZy[i10] ?? 0) +
      w01 * (this.exactFieldZy[i01] ?? 0) +
      w11 * (this.exactFieldZy[i11] ?? 0);
    if (P.patchActive) {
      const dxP = x - P.patchX;
      const dyP = y - P.patchY;
      const pRad = Math.max(0.05, P.patchRadius);
      const kP = Math.exp(-(dxP * dxP + dyP * dyP) / (2 * pRad * pRad));
      const mix = clamp((P.patchStrength * kP) / (Math.max(0.2, P.piWorld) + P.patchStrength * kP), 0, 1);
      zx = zx + mix * (P.patchBx - zx);
      zy = zy + mix * (P.patchBy - zy);
    }
    return { zx, zy };
  }

  private resetExactCpuTrails(): void {
    const n = this.count;
    if (n > 160) {
      this.exactCpuTrailX = [];
      this.exactCpuTrailY = [];
      this.lastExactCpuTrailT = -1;
      return;
    }
    this.exactCpuTrailX = new Array(n);
    this.exactCpuTrailY = new Array(n);
    for (let i = 0; i < n; i++) {
      const off = i * AGENT_STRIDE_FLOATS;
      this.exactCpuTrailX[i] = [this.latestExactAgents[off] ?? 0];
      this.exactCpuTrailY[i] = [this.latestExactAgents[off + 1] ?? 0];
    }
    this.lastExactCpuTrailT = this.simTime;
  }

  private updateExactCpuTrails(): void {
    if (this.count > 160) return;
    if (this.simTime - this.lastExactCpuTrailT < 0.06 && this.lastExactCpuTrailT >= 0) return;
    this.lastExactCpuTrailT = this.simTime;
    while (this.exactCpuTrailX.length < this.count) {
      this.exactCpuTrailX.push([]);
      this.exactCpuTrailY.push([]);
    }
    for (let i = 0; i < this.count; i++) {
      const off = i * AGENT_STRIDE_FLOATS;
      const tx = this.exactCpuTrailX[i]!;
      const ty = this.exactCpuTrailY[i]!;
      tx.push(this.latestExactAgents[off] ?? 0);
      ty.push(this.latestExactAgents[off + 1] ?? 0);
      if (tx.length > EXACT_TRAIL_LEN) {
        tx.shift();
        ty.shift();
      }
    }
  }

  private refreshExactEdges(): void {
    if (
      this.disposed ||
      this.deviceLost ||
      this.computeMode !== "exact" ||
      !this.denseBuildEdgesBG ||
      this.count <= 0
    ) {
      return;
    }
    packSimUniforms(this.simUniformF32, this.simUniformU32, {
      params: this.params,
      geom: this.geom,
      count: this.count,
      stepIdx: this.stepIdx,
      dt: 0,
      time: this.simTime,
      loopEnabled: this.loopEnabled,
      grainPhase1: this.grainPhase1,
      grainPhase2: this.grainPhase2,
      grainPhase3: this.grainPhase3,
      exactMode: true,
      exactFieldDim: this.exactFieldDim,
      exactEllStride: this.exactEllStride,
      recordTrail: false,
      errorsOn: this.exactErrorsOn,
    });
    this.device.queue.writeBuffer(this.simUniformBuf, 0, this.simUniformRaw);
    const enc = this.device.createCommandEncoder({ label: "exact_refresh_edges" });
    const pass = enc.beginComputePass({ label: "dense_build_edges" });
    pass.setPipeline(this.denseBuildEdgesPipeline);
    pass.setBindGroup(0, this.denseBuildEdgesBG[this.exactParity]!);
    pass.dispatchWorkgroups(Math.max(1, Math.ceil(this.count / DENSE_WG_SIZE)));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  public enterExactFromModel(model: Level1cModel, presetId: DidacticPresetId): void {
    if (this.disposed || this.deviceLost) return;
    const st = model.state;
    const P = st.params;
    const agents = st.agents;
    const n = Math.max(1, Math.min(agents.length, MAX_EXACT_AGENTS));

    this.computeMode = "exact";
    const exactGeom = computeExactGpuGeometry(n, P);
    this.geom = exactGeom;
    this.count = n;
    this.presetId = presetId;
    this.params = {
      ...P,
      nAgents: n,
      arenaRadius: this.geom.arenaRadius,
      bodyRadius: this.geom.bodyRadius,
      senseRadius: this.geom.senseRadius,
      worldRadius: this.geom.worldRadius,
    };
    this.loopEnabled = model.isLoopEnabled();
    this.simTime = st.time;
    this.stepIdx = st.stepCount;
    this.grainPhase1 = st.grainPhase1;
    this.grainPhase2 = st.grainPhase2;
    this.grainPhase3 = st.grainPhase3;
    this.exactFieldDim = exactGeom.fieldDim;
    this.exactParity = 0;
    this.exactEllParity = 0;
    this.exactReadSeq += 1;
    this.lastExactTrailT = st.time;
    this.pendingPaint = null;
    this.pendingWedge = false;
    this.pendingExpose = false;
    this.pendingClearGroups = false;
    this.exactDraggedIds = null;
    this.exactDraggedSigma2 = null;

    this.ensureExactCapacity(n);

    this.exactOverridesList = new Array(n);
    this.exactGroupTags = new Array(n);
    this.exactPinnedSigma2 = new Array(n);
    this.exactPinnedBeliefId = model.getPinnedBeliefId();

    const agentsUpload = new Float32Array(n * AGENT_STRIDE_FLOATS);
    const trailsUpload = new Float32Array(n * EXACT_TRAIL_STRIDE_VEC2 * 2);

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      const off = i * AGENT_STRIDE_FLOATS;
      agentsUpload[off] = a.x;
      agentsUpload[off + 1] = a.y;
      agentsUpload[off + 2] = a.vx;
      agentsUpload[off + 3] = a.vy;
      agentsUpload[off + 4] = a.bx;
      agentsUpload[off + 5] = a.by;
      agentsUpload[off + 6] = a.sx;
      agentsUpload[off + 7] = a.sy;
      agentsUpload[off + 8] = a.b0x;
      agentsUpload[off + 9] = a.b0y;
      agentsUpload[off + 10] = a.sigma2;
      agentsUpload[off + 11] = a.gateLogit;
      agentsUpload[off + 12] = a.empowerment;
      agentsUpload[off + 13] = a.maskGap;
      agentsUpload[off + 14] = a.geomExposure;
      agentsUpload[off + 15] = packTagVitality(
        encodeGroupTag(a.groupTag),
        a.alive ? a.vitality : 0,
      );

      this.exactOverridesList[i] = { ...a.overrides };
      this.exactGroupTags[i] = a.groupTag;
      this.exactPinnedSigma2[i] = a.pinnedSigma2;

      const tOff = i * EXACT_TRAIL_STRIDE_VEC2 * 2;
      trailsUpload[tOff] = 1.0;
      trailsUpload[tOff + 1] = 0.0;
      trailsUpload[tOff + 2] = a.x;
      trailsUpload[tOff + 3] = a.y;
    }

    this.latestExactAgents.set(agentsUpload);
    for (let i = 0; i < n; i++) {
      this.packAgentOverrideAt(i);
    }

    // Copy / resample field into exactFieldDim x exactFieldDim
    const srcField = st.field;
    const srcN = srcField.gridN;
    const dstN = this.exactFieldDim;
    const dstCells = dstN * dstN;
    const fieldUpload = new Float32Array(dstCells * 4);
    for (let gy = 0; gy < dstN; gy++) {
      const sy = Math.min(srcN - 1, Math.floor(((gy + 0.5) / dstN) * srcN));
      for (let gx = 0; gx < dstN; gx++) {
        const sx = Math.min(srcN - 1, Math.floor(((gx + 0.5) / dstN) * srcN));
        const si = sy * srcN + sx;
        const di = gy * dstN + gx;
        const zx = srcField.zx[si] ?? 0;
        const zy = srcField.zy[si] ?? 0;
        const lam = Math.max(0.05, srcField.lambda[si] ?? P.lambdaBase);
        const cg = srcField.gridC[si] ?? 0;
        const alpha = clamp(cg / Math.max(lam + cg, 1e-6), 0, 1);
        fieldUpload[di * 4] = zx;
        fieldUpload[di * 4 + 1] = zy;
        fieldUpload[di * 4 + 2] = lam;
        fieldUpload[di * 4 + 3] = alpha;
        this.exactFieldZx[di] = zx;
        this.exactFieldZy[di] = zy;
        this.exactFieldLam[di] = lam;
        this.exactFieldAlpha[di] = alpha;
      }
    }

    // Copy dense ell (or seed from sparseChannel)
    const ellStride = this.exactEllStride;
    const ellUpload = new Float32Array(n * ellStride);
    if (st.ell && st.ell.length >= n * n) {
      for (let i = 0; i < n; i++) {
        const srcRow = i * n;
        const dstRow = i * ellStride;
        for (let j = 0; j < n; j++) {
          ellUpload[dstRow + j] = P.commCut && i !== j ? -12.0 : (st.ell[srcRow + j] ?? -0.15);
        }
      }
    } else {
      const defaultEll = P.commCut ? -12.0 : -0.15;
      for (let i = 0; i < n; i++) {
        const dstRow = i * ellStride;
        for (let j = 0; j < n; j++) {
          ellUpload[dstRow + j] = i === j ? 0.0 : defaultEll;
        }
      }
      if (st.sparseChannel && !P.commCut) {
        const sp = st.sparseChannel;
        const cap = sp.slotCapacity;
        for (let i = 0; i < n; i++) {
          const base = i * cap;
          const dstRow = i * ellStride;
          for (let s = 0; s < cap; s++) {
            const j = sp.slotPeer[base + s]!;
            if (j >= 0 && j < n && j !== i) {
              ellUpload[dstRow + j] = exactLogit(sp.slotW[base + s] ?? 0.45);
            }
          }
        }
      }
    }

    this.exactSelMaskCpu.fill(0, 0, n);
    this.device.queue.writeBuffer(this.agentsABuf, 0, agentsUpload);
    this.device.queue.writeBuffer(this.ellABuf!, 0, ellUpload);
    this.device.queue.writeBuffer(
      this.exactOverridesBuf!,
      0,
      this.exactOverridesCpu,
      0,
      n * EXACT_OVERRIDE_FLOATS,
    );
    this.device.queue.writeBuffer(this.fieldStateBuf, 0, fieldUpload);
    this.device.queue.writeBuffer(this.denseTrailsBuf!, 0, trailsUpload);
    this.device.queue.writeBuffer(this.denseSelMaskBuf!, 0, this.exactSelMaskCpu, 0, n);

    this.exactResourceGrid =
      st.resourceGrid.dim > 0
        ? {
            dim: st.resourceGrid.dim,
            halfExtent: st.resourceGrid.halfExtent,
            capacity: new Float32Array(st.resourceGrid.capacity),
            density: new Float32Array(st.resourceGrid.density),
            yieldGrid: new Float32Array(st.resourceGrid.yieldGrid),
            uncertainty: new Float32Array(st.resourceGrid.uncertainty),
            inArena: new Uint8Array(st.resourceGrid.inArena),
            harvestWork: st.resourceGrid.harvestWork,
          }
        : createInitialResourceGrid(this.geom.arenaRadius, this.seed, this.geom.arenaAspect);
    this.uploadNeedsUniforms();
    this.seedExactTelemFromCpu(
      ellUpload,
      ellStride,
      agents.map((a) => a.vitality),
    );
    this.resetExactCpuTrails();
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public enterExactPopulation(count: number, presetId: DidacticPresetId, params: Level1cParams): void {
    if (this.disposed || this.deviceLost) return;
    const n = Math.max(1, Math.min(MAX_EXACT_AGENTS, Math.round(count)));

    this.computeMode = "exact";
    const exactGeom = computeExactGpuGeometry(
      n,
      n <= 24 ? params : { arenaAspect: params.arenaAspect },
    );
    this.geom = exactGeom;
    this.count = n;
    this.presetId = presetId;
    this.params = {
      ...params,
      nAgents: n,
      arenaRadius: this.geom.arenaRadius,
      bodyRadius: this.geom.bodyRadius,
      senseRadius: this.geom.senseRadius,
      worldRadius: this.geom.worldRadius,
    };
    this.exactFieldDim = exactGeom.fieldDim;
    this.exactParity = 0;
    this.exactEllParity = 0;
    this.exactReadSeq += 1;
    this.simTime = 0;
    this.stepIdx = 0;
    this.lastExactTrailT = -1;
    this.pendingPaint = null;
    this.pendingWedge = false;
    this.pendingExpose = false;
    this.pendingClearGroups = false;
    this.exactPinnedBeliefId = null;
    this.exactDraggedIds = null;
    this.exactDraggedSigma2 = null;

    this.ensureExactCapacity(n);

    const agentsUpload = buildInitialAgentsBuffer(n, presetId, this.params, this.geom, this.seed);
    this.latestExactAgents.set(agentsUpload);

    this.exactOverridesList = new Array(n);
    this.exactGroupTags = new Array(n);
    this.exactPinnedSigma2 = new Array(n);
    const cultArchetypeOvr = getAgentArchetype("cult")?.overrides ?? {};
    const mainArchetypeOvr = getAgentArchetype("mainstream")?.overrides ?? {};
    const trailsUpload = new Float32Array(n * EXACT_TRAIL_STRIDE_VEC2 * 2);

    for (let i = 0; i < n; i++) {
      const off = i * AGENT_STRIDE_FLOATS;
      const tag = decodeGroupTag(agentsUpload[off + 15] ?? 0);
      this.exactGroupTags[i] = tag;
      this.exactPinnedSigma2[i] = null;
      if (tag === "cult") {
        this.exactOverridesList[i] = { ...(cultArchetypeOvr as Partial<Level1cAgentOverrides>) };
      } else if (tag === "mainstream") {
        this.exactOverridesList[i] = { ...(mainArchetypeOvr as Partial<Level1cAgentOverrides>) };
      } else {
        this.exactOverridesList[i] = {};
      }
      this.packAgentOverrideAt(i);

      const tOff = i * EXACT_TRAIL_STRIDE_VEC2 * 2;
      trailsUpload[tOff] = 1.0;
      trailsUpload[tOff + 1] = 0.0;
      trailsUpload[tOff + 2] = agentsUpload[off] ?? 0;
      trailsUpload[tOff + 3] = agentsUpload[off + 1] ?? 0;
    }

    const ellStride = this.exactEllStride;
    const ellUpload = new Float32Array(n * ellStride);
    const defaultEll = this.params.commCut ? -12.0 : -0.15;
    for (let i = 0; i < n; i++) {
      const row = i * ellStride;
      for (let j = 0; j < n; j++) {
        ellUpload[row + j] = i === j ? 0.0 : defaultEll;
      }
    }

    const fieldUpload = buildInitialExactFieldBuffer(
      this.params,
      this.geom,
      this.exactFieldDim,
      this.grainPhase1,
      this.grainPhase2,
      this.grainPhase3,
    );
    const dstCells = this.exactFieldDim * this.exactFieldDim;
    for (let g = 0; g < dstCells; g++) {
      this.exactFieldZx[g] = fieldUpload[g * 4]!;
      this.exactFieldZy[g] = fieldUpload[g * 4 + 1]!;
      this.exactFieldLam[g] = fieldUpload[g * 4 + 2]!;
      this.exactFieldAlpha[g] = fieldUpload[g * 4 + 3]!;
    }

    this.exactSelMaskCpu.fill(0, 0, n);
    this.device.queue.writeBuffer(this.agentsABuf, 0, agentsUpload);
    this.device.queue.writeBuffer(this.ellABuf!, 0, ellUpload);
    this.device.queue.writeBuffer(
      this.exactOverridesBuf!,
      0,
      this.exactOverridesCpu,
      0,
      n * EXACT_OVERRIDE_FLOATS,
    );
    this.device.queue.writeBuffer(this.fieldStateBuf, 0, fieldUpload);
    this.device.queue.writeBuffer(this.denseTrailsBuf!, 0, trailsUpload);
    this.device.queue.writeBuffer(this.denseSelMaskBuf!, 0, this.exactSelMaskCpu, 0, n);

    this.ensureResourceGrid(true);
    this.uploadNeedsUniforms();
    this.seedExactTelemFromCpu(n <= 256 ? ellUpload : null, ellStride);
    this.resetExactCpuTrails();
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public setExactSelection(selectedIds: readonly number[], errorsOn: boolean): void {
    this.exactErrorsOn = errorsOn;
    this.exactSelectedIds = Array.from(selectedIds);
    this.lastLabelKey = "";
    if (this.computeMode !== "exact" || !this.denseSelMaskBuf) return;
    this.exactSelMaskCpu.fill(0, 0, this.count);
    for (const id of selectedIds) {
      if (id >= 0 && id < this.count) {
        this.exactSelMaskCpu[id] = 1;
      }
    }
    this.device.queue.writeBuffer(this.denseSelMaskBuf, 0, this.exactSelMaskCpu, 0, this.count);
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public setExactAgentOverrides(
    ids: readonly number[],
    patch: Partial<Record<keyof Level1cAgentOverrides, number | null>>,
    groupTagUpdate?: string | null,
  ): void {
    if (this.computeMode !== "exact") return;
    let minId = this.count;
    let maxId = -1;
    const tagBuf = groupTagUpdate !== undefined ? new Float32Array(1) : null;
    const activeBuf = this.exactActiveAgentsBuf();

    for (const id of ids) {
      if (id < 0 || id >= this.count) continue;
      const ov = this.exactOverridesList[id] ?? {};
      this.exactOverridesList[id] = ov;
      for (const k of EXACT_OVERRIDE_KEYS) {
        if (!(k in patch)) continue;
        const val = patch[k];
        if (val === null || val === undefined) {
          delete ov[k];
        } else {
          ov[k] = val;
        }
      }
      if (groupTagUpdate !== undefined) {
        this.exactGroupTags[id] = groupTagUpdate;
        const curVit = unpackTagVitality(
          this.latestExactAgents[id * AGENT_STRIDE_FLOATS + 15] ?? DEFAULT_INITIAL_VITALITY,
        );
        tagBuf![0] = packTagVitality(encodeGroupTag(groupTagUpdate), curVit);
        this.latestExactAgents[id * AGENT_STRIDE_FLOATS + 15] = tagBuf![0]!;
        this.device.queue.writeBuffer(activeBuf, (id * AGENT_STRIDE_FLOATS + 15) * 4, tagBuf!);
      }
      this.packAgentOverrideAt(id);
      if (id < minId) minId = id;
      if (id > maxId) maxId = id;
    }

    if (maxId >= minId) {
      this.uploadOverrideRange(minId, maxId);
      this.refreshExactEdges();
      this.bumpExactSnap();
    }
  }

  public resetAllExactOverrides(): void {
    if (this.computeMode !== "exact" || this.count <= 0) return;
    for (let i = 0; i < this.count; i++) {
      this.exactOverridesList[i] = {};
      this.packAgentOverrideAt(i);
    }
    this.uploadOverrideRange(0, this.count - 1);
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public applyPresetToExactSelection(presetId: DidacticPresetId, ids: readonly number[]): boolean {
    if (this.computeMode !== "exact") return false;
    const validIds = ids.filter((id) => id >= 0 && id < this.count);
    if (validIds.length === 0) return false;

    if (presetId === "cult_vs_mainstream" && validIds.length >= 2) {
      const cultOvr = (getAgentArchetype("cult")?.overrides ?? {}) as Partial<
        Record<keyof Level1cAgentOverrides, number | null>
      >;
      const mainOvr = (getAgentArchetype("mainstream")?.overrides ?? {}) as Partial<
        Record<keyof Level1cAgentOverrides, number | null>
      >;
      const split = Math.ceil(validIds.length / 2);
      const cultIds = validIds.slice(0, split);
      const mainIds = validIds.slice(split);
      this.setExactAgentOverrides(cultIds, cultOvr, "cult");
      this.setExactAgentOverrides(mainIds, mainOvr, "mainstream");
      this.loopEnabled = true;
      return true;
    }

    const effectiveId: DidacticPresetId =
      presetId === "cult_vs_mainstream" ? "cult" : presetId;
    const spec = DIDACTIC_PRESETS.find((p) => p.id === effectiveId) ?? DIDACTIC_PRESETS[0]!;
    const targetParams: Level1cParams = { ...DEFAULT_LEVEL1C_PARAMS, ...spec.params };
    const targetCtrl = level1cParamsToDidacticControls(targetParams, true);
    const ovr = agentOverridesFromDidactic({
      realityExposure: targetCtrl.realityExposure,
      disagreementSensitivity: targetCtrl.disagreementSensitivity,
      certaintyDeference: targetCtrl.certaintyDeference,
      conformityPressure: targetCtrl.conformityPressure,
      agencyDrive: targetCtrl.agencyDrive,
    });
    const nonOutsiderIds: number[] = [];
    const outsiderIds: number[] = [];
    for (const id of validIds) {
      if (this.exactGroupTags[id] === "outsider") outsiderIds.push(id);
      else nonOutsiderIds.push(id);
    }
    if (nonOutsiderIds.length > 0) {
      this.setExactAgentOverrides(nonOutsiderIds, ovr, effectiveId === "cult" ? "cult" : null);
    }
    if (outsiderIds.length > 0) {
      this.setExactAgentOverrides(outsiderIds, ovr);
    }
    this.loopEnabled = true;
    return true;
  }

  public clearExactGroupOverrides(): void {
    if (this.computeMode !== "exact") return;
    const groupIds: number[] = [];
    for (let i = 0; i < this.count; i++) {
      const tag = this.exactGroupTags[i];
      if (tag === "cult" || tag === "mainstream") {
        groupIds.push(i);
      }
    }
    if (groupIds.length > 0) {
      this.setExactAgentOverrides(
        groupIds,
        {
          piBms: null,
          c0: null,
          eOut: null,
          igWeight: null,
          sigmaSoc2: null,
          piConformity: null,
          piAuth: null,
          g0: null,
          ePref: null,
          piSelf: null,
        },
        null,
      );
    }
  }

  public setExactPinnedBelief(agentId: number | null, bx?: number, by?: number): void {
    if (this.computeMode !== "exact") return;
    const prevPinned = this.exactPinnedBeliefId;
    if (agentId === null || agentId < 0 || agentId >= this.count) {
      this.exactPinnedBeliefId = null;
      if (prevPinned !== null && prevPinned >= 0 && prevPinned < this.count) {
        this.packAgentOverrideAt(prevPinned);
        this.uploadOverrideRange(prevPinned, prevPinned);
        this.refreshExactEdges();
        this.bumpExactSnap();
      }
      return;
    }

    this.exactPinnedBeliefId = agentId;
    if (prevPinned !== null && prevPinned !== agentId && prevPinned >= 0 && prevPinned < this.count) {
      this.packAgentOverrideAt(prevPinned);
      this.uploadOverrideRange(prevPinned, prevPinned);
    }
    if (bx !== undefined && by !== undefined) {
      const cx = clamp(bx, -1.15, 1.15);
      const cy = clamp(by, -1.15, 1.15);
      const aOff = agentId * AGENT_STRIDE_FLOATS;
      this.latestExactAgents[aOff + 4] = cx;
      this.latestExactAgents[aOff + 5] = cy;
      this.device.queue.writeBuffer(
        this.exactActiveAgentsBuf(),
        (aOff + 4) * 4,
        new Float32Array([cx, cy]),
      );
    }
    this.packAgentOverrideAt(agentId);
    this.uploadOverrideRange(agentId, agentId);
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public setExactDraggedConfidence(ids: readonly number[] | null, sigma2?: number): void {
    if (this.computeMode !== "exact") return;
    const prevDragged = this.exactDraggedIds;
    this.exactDraggedIds = null;
    this.exactDraggedSigma2 = null;

    if (prevDragged && prevDragged.size > 0) {
      let minId = this.count;
      let maxId = -1;
      for (const id of prevDragged) {
        if (id >= 0 && id < this.count) {
          this.packAgentOverrideAt(id);
          if (id < minId) minId = id;
          if (id > maxId) maxId = id;
        }
      }
      if (maxId >= minId) this.uploadOverrideRange(minId, maxId);
    }

    if (!ids || ids.length === 0 || sigma2 === undefined) {
      return;
    }

    const clamped = clamp(sigma2, 0.015, 0.9);
    const idSet = new Set<number>();
    const activeBuf = this.exactActiveAgentsBuf();
    const sigBuf = new Float32Array([clamped]);
    let minId = this.count;
    let maxId = -1;

    for (const id of ids) {
      if (id >= 0 && id < this.count) {
        idSet.add(id);
        this.latestExactAgents[id * AGENT_STRIDE_FLOATS + 10] = clamped;
        this.device.queue.writeBuffer(activeBuf, (id * AGENT_STRIDE_FLOATS + 10) * 4, sigBuf);
      }
    }
    this.exactDraggedIds = idSet.size > 0 ? idSet : null;
    this.exactDraggedSigma2 = idSet.size > 0 ? clamped : null;

    for (const id of idSet) {
      this.packAgentOverrideAt(id);
      if (id < minId) minId = id;
      if (id > maxId) maxId = id;
    }
    if (maxId >= minId) this.uploadOverrideRange(minId, maxId);
    this.bumpExactSnap();
  }

  public setExactPinnedConfidence(ids: readonly number[], pinned: boolean, sigma2?: number): void {
    if (this.computeMode !== "exact") return;
    const activeBuf = this.exactActiveAgentsBuf();
    let minId = this.count;
    let maxId = -1;

    for (const id of ids) {
      if (id < 0 || id >= this.count) continue;
      if (!pinned) {
        this.exactPinnedSigma2[id] = null;
      } else {
        const cur = this.latestExactAgents[id * AGENT_STRIDE_FLOATS + 10] ?? 0.25;
        const val = clamp(sigma2 ?? cur, 0.015, 0.9);
        this.exactPinnedSigma2[id] = val;
        this.latestExactAgents[id * AGENT_STRIDE_FLOATS + 10] = val;
        this.device.queue.writeBuffer(
          activeBuf,
          (id * AGENT_STRIDE_FLOATS + 10) * 4,
          new Float32Array([val]),
        );
      }
      this.packAgentOverrideAt(id);
      if (id < minId) minId = id;
      if (id > maxId) maxId = id;
    }
    if (maxId >= minId) this.uploadOverrideRange(minId, maxId);
    this.bumpExactSnap();
  }

  public flipExactAgentBeliefs(ids: readonly number[]): void {
    if (this.computeMode !== "exact") return;
    const activeBuf = this.exactActiveAgentsBuf();
    const sixFloats = new Float32Array(6);

    for (const id of ids) {
      if (id < 0 || id >= this.count) continue;
      const off = id * AGENT_STRIDE_FLOATS;
      for (let k = 0; k < 6; k++) {
        const flipped = -(this.latestExactAgents[off + 4 + k] ?? 0);
        this.latestExactAgents[off + 4 + k] = flipped;
        sixFloats[k] = flipped;
      }
      this.device.queue.writeBuffer(activeBuf, (off + 4) * 4, sixFloats);
      if (this.exactPinnedBeliefId === id) {
        this.packAgentOverrideAt(id);
        this.uploadOverrideRange(id, id);
      }
    }
    this.refreshExactEdges();
    this.bumpExactSnap();
  }

  public spawnExactAgents(specs: readonly Level1cSpawnAgentSpec[]): number[] {
    if (this.disposed || this.deviceLost || this.computeMode !== "exact" || specs.length === 0) {
      return [];
    }
    const prevN = this.count;
    const available = Math.max(0, MAX_EXACT_AGENTS - prevN);
    const toAdd = specs.slice(0, available);
    if (toAdd.length === 0) return [];

    const nextN = prevN + toAdd.length;
    const prevFieldDim = this.exactFieldDim;
    const expandedArena =
      nextN <= 160 ? Math.max(this.geom.arenaRadius, recommendedArenaRadius(nextN, 0.145)) : 4.5;
    const nextGeom = computeExactGpuGeometry(
      nextN,
      nextN <= 160
        ? { ...this.params, arenaRadius: expandedArena }
        : { arenaAspect: this.params.arenaAspect },
    );
    this.geom = nextGeom;
    this.params = {
      ...this.params,
      nAgents: nextN,
      arenaRadius: nextGeom.arenaRadius,
      bodyRadius: nextGeom.bodyRadius,
      senseRadius: nextGeom.senseRadius,
      worldRadius: nextGeom.worldRadius,
    };

    const grewCapacity = nextN > this.exactCapacity;
    if (grewCapacity) {
      this.ensureExactCapacity(nextN);
      this.exactParity = 0;
      this.exactEllParity = 0;
      this.device.queue.writeBuffer(
        this.agentsABuf,
        0,
        this.latestExactAgents,
        0,
        prevN * AGENT_STRIDE_FLOATS,
      );
      this.device.queue.writeBuffer(
        this.exactOverridesBuf!,
        0,
        this.exactOverridesCpu,
        0,
        prevN * EXACT_OVERRIDE_FLOATS,
      );
      this.device.queue.writeBuffer(this.denseSelMaskBuf!, 0, this.exactSelMaskCpu, 0, prevN);
      this.reinitExactEllFromCpu();
    }

    if (nextGeom.fieldDim !== prevFieldDim) {
      const dstN = nextGeom.fieldDim;
      const oldZx = this.exactFieldZx.slice(0, prevFieldDim * prevFieldDim);
      const oldZy = this.exactFieldZy.slice(0, prevFieldDim * prevFieldDim);
      const oldLam = this.exactFieldLam.slice(0, prevFieldDim * prevFieldDim);
      const oldAlpha = this.exactFieldAlpha.slice(0, prevFieldDim * prevFieldDim);
      const fieldUpload = new Float32Array(dstN * dstN * 4);
      for (let gy = 0; gy < dstN; gy++) {
        const sy = Math.min(prevFieldDim - 1, Math.floor(((gy + 0.5) / dstN) * prevFieldDim));
        for (let gx = 0; gx < dstN; gx++) {
          const sx = Math.min(prevFieldDim - 1, Math.floor(((gx + 0.5) / dstN) * prevFieldDim));
          const si = sy * prevFieldDim + sx;
          const di = gy * dstN + gx;
          const zx = oldZx[si] ?? 0;
          const zy = oldZy[si] ?? 0;
          const lam = oldLam[si] ?? Math.max(0.05, this.params.lambdaBase);
          const alpha = oldAlpha[si] ?? 0;
          this.exactFieldZx[di] = zx;
          this.exactFieldZy[di] = zy;
          this.exactFieldLam[di] = lam;
          this.exactFieldAlpha[di] = alpha;
          fieldUpload[di * 4] = zx;
          fieldUpload[di * 4 + 1] = zy;
          fieldUpload[di * 4 + 2] = lam;
          fieldUpload[di * 4 + 3] = alpha;
        }
      }
      this.exactFieldDim = dstN;
      this.device.queue.writeBuffer(this.fieldStateBuf, 0, fieldUpload);
    }

    const P = this.params;
    const newAgentsBuf = new Float32Array(toAdd.length * AGENT_STRIDE_FLOATS);
    const newTrailsBuf = new Float32Array(toAdd.length * EXACT_TRAIL_STRIDE_VEC2 * 2);
    const addedIds: number[] = [];

    for (let k = 0; k < toAdd.length; k++) {
      const sp = toAdd[k]!;
      const id = prevN + k;
      addedIds.push(id);
      const ov: Partial<Level1cAgentOverrides> = sp.overrides ? { ...sp.overrides } : {};
      const g0i = clamp(ov.g0 ?? P.g0, 0.04, 0.96);
      const gateLogit = clamp(sp.gateLogit ?? exactLogit(g0i), -4.5, 4.5);
      const sig2 = clamp(sp.sigma2 ?? 0.22, 0.015, 0.9);
      const bx = clamp(sp.bx, -1.15, 1.15);
      const by = clamp(sp.by, -1.15, 1.15);
      const sx = clamp(sp.sx ?? bx, -1.15, 1.15);
      const sy = clamp(sp.sy ?? by, -1.15, 1.15);
      const b0x = clamp(sp.b0x ?? bx, -1.15, 1.15);
      const b0y = clamp(sp.b0y ?? by, -1.15, 1.15);
      const groupTag = sp.groupTag ?? null;
      const maskGap = clamp(0.5 * Math.hypot(sx - bx, sy - by), 0, 1);

      const off = k * AGENT_STRIDE_FLOATS;
      newAgentsBuf[off] = sp.x;
      newAgentsBuf[off + 1] = sp.y;
      newAgentsBuf[off + 2] = sp.vx ?? 0;
      newAgentsBuf[off + 3] = sp.vy ?? 0;
      newAgentsBuf[off + 4] = bx;
      newAgentsBuf[off + 5] = by;
      newAgentsBuf[off + 6] = sx;
      newAgentsBuf[off + 7] = sy;
      newAgentsBuf[off + 8] = b0x;
      newAgentsBuf[off + 9] = b0y;
      newAgentsBuf[off + 10] = sig2;
      newAgentsBuf[off + 11] = gateLogit;
      newAgentsBuf[off + 12] = 0.5;
      newAgentsBuf[off + 13] = maskGap;
      newAgentsBuf[off + 14] = 0.85;
      newAgentsBuf[off + 15] = packTagVitality(encodeGroupTag(groupTag), DEFAULT_INITIAL_VITALITY);

      this.exactOverridesList[id] = ov;
      this.exactGroupTags[id] = groupTag;
      this.exactPinnedSigma2[id] = null;
      this.latestExactAgents.set(
        newAgentsBuf.subarray(off, off + AGENT_STRIDE_FLOATS),
        id * AGENT_STRIDE_FLOATS,
      );
      this.packAgentOverrideAt(id);

      const tOff = k * EXACT_TRAIL_STRIDE_VEC2 * 2;
      newTrailsBuf[tOff] = 1.0;
      newTrailsBuf[tOff + 1] = 0.0;
      newTrailsBuf[tOff + 2] = sp.x;
      newTrailsBuf[tOff + 3] = sp.y;

      if (nextN <= 160) {
        while (this.exactCpuTrailX.length <= id) {
          this.exactCpuTrailX.push([]);
          this.exactCpuTrailY.push([]);
        }
        this.exactCpuTrailX[id] = [sp.x];
        this.exactCpuTrailY[id] = [sp.y];
      }
    }

    this.count = nextN;
    this.exactSelMaskCpu.fill(0, prevN, nextN);

    const activeAgents = this.exactActiveAgentsBuf();
    const activeEll = this.exactActiveEllBuf();
    this.device.queue.writeBuffer(activeAgents, prevN * AGENT_STRIDE_BYTES, newAgentsBuf);
    this.uploadOverrideRange(prevN, nextN - 1);
    this.device.queue.writeBuffer(
      this.denseTrailsBuf!,
      prevN * EXACT_TRAIL_STRIDE_VEC2 * 8,
      newTrailsBuf,
    );
    this.device.queue.writeBuffer(
      this.denseSelMaskBuf!,
      prevN * 4,
      this.exactSelMaskCpu,
      prevN,
      toAdd.length,
    );

    const stride = this.exactEllStride;
    const defaultEll = P.commCut ? -12.0 : -0.15;
    if (!grewCapacity) {
      const colPatch = new Float32Array(toAdd.length).fill(defaultEll);
      for (let i = 0; i < prevN; i++) {
        this.device.queue.writeBuffer(activeEll, (i * stride + prevN) * 4, colPatch);
      }
      const rowsBuf = new Float32Array(toAdd.length * stride);
      for (let k = 0; k < toAdd.length; k++) {
        const id = prevN + k;
        const rOff = k * stride;
        for (let j = 0; j < nextN; j++) {
          rowsBuf[rOff + j] = id === j ? 0.0 : defaultEll;
        }
      }
      this.device.queue.writeBuffer(activeEll, prevN * stride * 4, rowsBuf, 0, toAdd.length * stride);
    }

    this.seedExactTelemFromCpu(null, stride);
    this.refreshExactEdges();
    this.bumpExactSnap();
    return addedIds;
  }

  public getExactAgentOverrideRecord(id: number): {
    readonly overrides: Partial<Level1cAgentOverrides>;
    readonly groupTag: string | null;
  } | null {
    if (this.computeMode !== "exact" || id < 0 || id >= this.count) return null;
    return {
      overrides: this.exactOverridesList[id] ?? {},
      groupTag: this.exactGroupTags[id] ?? null,
    };
  }

  public getExactOverrideCountForKeys(keys: readonly (keyof Level1cAgentOverrides)[]): {
    readonly customCount: number;
    readonly totalCount: number;
  } {
    if (this.computeMode !== "exact") return { customCount: 0, totalCount: 0 };
    let customCount = 0;
    for (let i = 0; i < this.count; i++) {
      const ov = this.exactOverridesList[i];
      if (ov && keys.some((k) => ov[k] !== undefined)) {
        customCount += 1;
      }
    }
    return { customCount, totalCount: this.count };
  }

  public getExactApexInfo(): {
    readonly id: number;
    readonly x: number;
    readonly y: number;
    readonly bx: number;
    readonly by: number;
  } | null {
    if (this.computeMode !== "exact" || this.count <= 0) return null;
    const id = clamp(this.latestApexId, 0, this.count - 1);
    const off = id * AGENT_STRIDE_FLOATS;
    return {
      id,
      x: this.latestExactAgents[off] ?? 0,
      y: this.latestExactAgents[off + 1] ?? 0,
      bx: this.latestExactAgents[off + 4] ?? 0,
      by: this.latestExactAgents[off + 5] ?? 0,
    };
  }

  /**
   * Dispatch all GPU compute passes for one simulation step in a single command submission.
   */
  public step(dt: number): void {
    if (this.disposed || this.deviceLost) return;
    if (this.computeMode === "exact") {
      this.stepExact(dt);
      return;
    }
    const safeDt = clamp(dt, 0, 0.035);
    const hasAgentEvent = this.pendingWedge || this.pendingExpose || this.pendingClearGroups;
    const hasPendingAction = this.pendingPaint !== null || hasAgentEvent;
    if (safeDt <= 0 && !hasPendingAction) return;

    const t0 = performance.now();
    this.simTime += safeDt;
    this.stepIdx += 1;
    this.frameCounter += 1;

    if (this.params.needsEnabled && safeDt > 0) {
      this.ensureResourceGrid();
    }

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

    // Pass 4b-4c: GPU resource pixel grazing/observation splat & grid evolution (Swarm Needs ON)
    if (this.params.needsEnabled && safeDt > 0) {
      const resDim = Math.max(
        1,
        Math.min(RESOURCE_GRID_MAX_DIM, Math.round(this.needsUniformF32[1] ?? RESOURCE_GRID_DIM)),
      );
      const gridWgs = Math.ceil((resDim * resDim) / WG_SIZE);
      {
        const pass = enc.beginComputePass({ label: "splat_needs" });
        pass.setPipeline(this.splatNeedsPipeline);
        pass.setBindGroup(0, this.splatNeedsBG);
        pass.dispatchWorkgroups(agentWgs);
        pass.end();
      }
      {
        const pass = enc.beginComputePass({ label: "step_resource_grid" });
        pass.setPipeline(this.stepResourceGridPipeline);
        pass.setBindGroup(0, this.stepResourceGridBG);
        pass.dispatchWorkgroups(gridWgs);
        pass.end();
      }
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

  private stepExact(dt: number): void {
    if (
      !this.densePrepassBG ||
      !this.denseSplatBG ||
      !this.denseStepAgentsBG ||
      !this.denseAdvanceFieldBG ||
      !this.denseBuildEdgesBG
    ) {
      return;
    }
    const safeDt = clamp(dt, 0, 0.035);
    const hasAgentEvent = this.pendingWedge || this.pendingExpose || this.pendingClearGroups;
    const hasPendingAction = this.pendingPaint !== null || hasAgentEvent;
    if (safeDt <= 0 && !hasPendingAction) return;

    const t0 = performance.now();
    this.simTime += safeDt;
    this.stepIdx += 1;
    this.frameCounter += 1;

    if (this.params.needsEnabled && safeDt > 0) {
      const resourceGrid = this.ensureResourceGrid();
      const n = this.count;
      while (this.exactSiteSamples.length < n) {
        this.exactSiteSamples.push({ x: 0, y: 0, work: 0 });
      }
      this.exactSiteSamples.length = n;
      const aBuf = this.latestExactAgents;
      const cruiseVel = this.params.cruiseSpeed * this.geom.velScale;
      let activeCount = 0;
      for (let i = 0; i < n; i++) {
        const aOff = i * AGENT_STRIDE_FLOATS;
        if (unpackTagVitality(aBuf[aOff + 15] ?? DEFAULT_INITIAL_VITALITY) <= NEEDS_DEAD_VITALITY_EPS) {
          continue;
        }
        const sig2 = clamp(aBuf[aOff + 10] ?? 0.25, 0.015, 0.9);
        const gateLogit = clamp(aBuf[aOff + 11] ?? 0, -4.5, 4.5);
        const gate = 1 / (1 + Math.exp(-gateLogit));
        const actionAim = 1 / (1 + sig2 / 0.3);
        const speed = Math.hypot(aBuf[aOff + 2] ?? 0, aBuf[aOff + 3] ?? 0);
        const s = this.exactSiteSamples[activeCount]!;
        s.x = aBuf[aOff] ?? 0;
        s.y = aBuf[aOff + 1] ?? 0;
        s.work = computeNeedsAgentWork(actionAim, gate, speed, cruiseVel);
        activeCount += 1;
      }
      this.exactSiteSamples.length = activeCount;
      stepResourceGrid(
        resourceGrid,
        this.exactSiteSamples,
        safeDt,
        this.params.etaW,
        this.geom.arenaRadius,
      );
      this.uploadNeedsUniforms();
    }

    let recordTrail = false;
    if (safeDt > 0 && (this.simTime - this.lastExactTrailT >= 0.06 || this.lastExactTrailT < 0)) {
      this.lastExactTrailT = this.simTime;
      recordTrail = true;
    }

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
      exactMode: true,
      exactFieldDim: this.exactFieldDim,
      exactEllStride: this.exactEllStride,
      recordTrail,
      errorsOn: this.exactErrorsOn,
    });
    this.pendingPaint = null;
    this.pendingWedge = false;
    this.pendingExpose = false;
    this.pendingClearGroups = false;

    this.device.queue.writeBuffer(this.simUniformBuf, 0, this.simUniformRaw);

    const agentWgs = Math.max(1, Math.ceil(this.count / DENSE_WG_SIZE));
    const fieldCells = this.exactFieldDim * this.exactFieldDim;
    const fieldWgs = Math.max(1, Math.ceil(fieldCells / DENSE_WG_SIZE));
    const useSpatialHash = this.count > 160;
    const p = this.exactParity;
    const ep: 0 | 1 = useSpatialHash ? 0 : this.exactEllParity;

    const enc = this.device.createCommandEncoder({ label: "level1c_exact_step" });

    if (
      useSpatialHash &&
      this.denseHashClearBG &&
      this.denseHashCountBG &&
      this.denseHashScanBG &&
      this.denseHashScatterBG
    ) {
      {
        const pass = enc.beginComputePass({ label: "dense_hash_clear" });
        pass.setPipeline(this.denseHashClearPipeline);
        pass.setBindGroup(0, this.denseHashClearBG);
        pass.dispatchWorkgroups(1);
        pass.end();
      }
      {
        const pass = enc.beginComputePass({ label: "dense_hash_count" });
        pass.setPipeline(this.denseHashCountPipeline);
        pass.setBindGroup(0, this.denseHashCountBG[p]);
        pass.dispatchWorkgroups(agentWgs);
        pass.end();
      }
      {
        const pass = enc.beginComputePass({ label: "dense_hash_scan" });
        pass.setPipeline(this.denseHashScanPipeline);
        pass.setBindGroup(0, this.denseHashScanBG);
        pass.dispatchWorkgroups(1);
        pass.end();
      }
      {
        const pass = enc.beginComputePass({ label: "dense_hash_scatter" });
        pass.setPipeline(this.denseHashScatterPipeline);
        pass.setBindGroup(0, this.denseHashScatterBG[p]);
        pass.dispatchWorkgroups(agentWgs);
        pass.end();
      }
    }

    {
      const pass = enc.beginComputePass({ label: "dense_prepass" });
      pass.setPipeline(this.densePrepassPipeline);
      pass.setBindGroup(0, this.densePrepassBG[p][ep]);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }
    {
      const pass = enc.beginComputePass({ label: "dense_splat_field" });
      pass.setPipeline(this.denseSplatFieldPipeline);
      pass.setBindGroup(0, this.denseSplatBG[p]);
      pass.dispatchWorkgroups(fieldWgs);
      pass.end();
    }
    {
      const pass = enc.beginComputePass({ label: "dense_step_agents" });
      pass.setPipeline(this.denseStepAgentsPipeline);
      pass.setBindGroup(0, this.denseStepAgentsBG[p][ep]);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }
    if (useSpatialHash && this.denseScatterEllBG) {
      const pass = enc.beginComputePass({ label: "dense_scatter_ell" });
      pass.setPipeline(this.denseScatterEllPipeline);
      pass.setBindGroup(0, this.denseScatterEllBG);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }
    {
      const pass = enc.beginComputePass({ label: "dense_advance_field" });
      pass.setPipeline(this.denseAdvanceFieldPipeline);
      pass.setBindGroup(0, this.denseAdvanceFieldBG);
      pass.dispatchWorkgroups(fieldWgs);
      pass.end();
    }

    const nextParity: 0 | 1 = p === 0 ? 1 : 0;
    this.exactParity = nextParity;
    this.exactEllParity = useSpatialHash ? 0 : ep === 0 ? 1 : 0;

    {
      const pass = enc.beginComputePass({ label: "dense_build_edges" });
      pass.setPipeline(this.denseBuildEdgesPipeline);
      pass.setBindGroup(0, this.denseBuildEdgesBG[nextParity]);
      pass.dispatchWorkgroups(agentWgs);
      pass.end();
    }

    const readStride = this.count <= 160 ? 2 : 6;
    const shouldRead =
      !this.exactMapPending &&
      (hasPendingAction || this.frameCounter % readStride === 0);
    if (
      shouldRead &&
      this.exactReadAgentsBuf &&
      this.exactReadTelemBuf &&
      this.exactReadFieldBuf &&
      this.densePreTelemBuf
    ) {
      const activeAgents = nextParity === 0 ? this.agentsABuf : this.agentsBBuf;
      enc.copyBufferToBuffer(
        activeAgents,
        0,
        this.exactReadAgentsBuf,
        0,
        this.count * AGENT_STRIDE_BYTES,
      );
      enc.copyBufferToBuffer(
        this.densePreTelemBuf,
        this.exactEllStride * EXACT_PRE_BYTES,
        this.exactReadTelemBuf,
        0,
        this.count * EXACT_TELEM_BYTES,
      );
      enc.copyBufferToBuffer(this.fieldStateBuf, 0, this.exactReadFieldBuf, 0, fieldCells * 16);
    }

    this.device.queue.submit([enc.finish()]);

    if (shouldRead && this.exactReadAgentsBuf && this.exactReadTelemBuf && this.exactReadFieldBuf) {
      const seq = this.exactReadSeq;
      const snapCount = this.count;
      const snapFieldCells = fieldCells;
      const aRead = this.exactReadAgentsBuf;
      const tRead = this.exactReadTelemBuf;
      const fRead = this.exactReadFieldBuf;
      this.exactMapPending = true;
      void Promise.all([
        aRead.mapAsync(GPU_MAP_MODE.READ, 0, snapCount * AGENT_STRIDE_BYTES),
        tRead.mapAsync(GPU_MAP_MODE.READ, 0, snapCount * EXACT_TELEM_BYTES),
        fRead.mapAsync(GPU_MAP_MODE.READ, 0, snapFieldCells * 16),
      ])
        .then(() => {
          if (
            this.disposed ||
            this.deviceLost ||
            this.exactReadSeq !== seq ||
            this.computeMode !== "exact"
          ) {
            try {
              aRead.unmap();
            } catch {
              // ignore
            }
            try {
              tRead.unmap();
            } catch {
              // ignore
            }
            try {
              fRead.unmap();
            } catch {
              // ignore
            }
            this.exactMapPending = false;
            return;
          }
          const aView = new Float32Array(aRead.getMappedRange(0, snapCount * AGENT_STRIDE_BYTES));
          const tView = new Float32Array(tRead.getMappedRange(0, snapCount * EXACT_TELEM_BYTES));
          const fView = new Float32Array(fRead.getMappedRange(0, snapFieldCells * 16));
          this.latestExactAgents.set(aView.subarray(0, snapCount * AGENT_STRIDE_FLOATS));
          this.latestExactTelem.set(tView.subarray(0, snapCount * EXACT_TELEM_FLOATS));
          for (let g = 0; g < snapFieldCells; g++) {
            const gi = g * 4;
            this.exactFieldZx[g] = fView[gi]!;
            this.exactFieldZy[g] = fView[gi + 1]!;
            this.exactFieldLam[g] = fView[gi + 2]!;
            this.exactFieldAlpha[g] = fView[gi + 3]!;
          }
          aRead.unmap();
          tRead.unmap();
          fRead.unmap();
          this.exactMapPending = false;
          this.updateExactCpuTrails();
          this.bumpExactSnap();
        })
        .catch(() => {
          try {
            aRead.unmap();
          } catch {
            // ignore
          }
          try {
            tRead.unmap();
          } catch {
            // ignore
          }
          try {
            fRead.unmap();
          } catch {
            // ignore
          }
          this.exactMapPending = false;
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

    const isExact = this.computeMode === "exact";
    const patchScale = Math.max(1.0, this.geom.arenaRadius / 1.0);
    const effPatchRadius =
      this.params.patchRadius < this.geom.arenaRadius * 0.05
        ? this.params.patchRadius * patchScale
        : this.params.patchRadius;
    packRenderUniforms(
      this.renderUniformF32,
      camera,
      this.geom,
      this.params.terrainMode,
      this.simTime,
      isExact
        ? {
            fieldDim: this.exactFieldDim,
            exactMode: true,
            apexId: this.latestApexId,
            hierarchyAsym: this.latestHierarchyAsym,
          }
        : undefined,
      {
        active: this.params.patchActive,
        x: this.params.patchX,
        y: this.params.patchY,
        radius: effPatchRadius,
        bx: this.params.patchBx,
        by: this.params.patchBy,
        selected: Boolean(camera.patchSelected),
      },
    );
    this.device.queue.writeBuffer(this.renderUniformBuf, 0, this.renderUniformF32);

    if (isExact && this.exactRenderLabelsBGPair) {
      const maxSlots = this.count > 160 ? 2 : MAX_GPU_LABELS;
      const slotIds: number[] = [];
      const slotApex: number[] = [];
      const hasApex =
        this.latestHierarchyAsym > 0.19 &&
        this.latestApexId >= 0 &&
        this.latestApexId < this.count;
      if (hasApex) {
        slotIds.push(this.latestApexId);
        slotApex.push(1);
      }
      if (this.exactSelectedIds.length > 0 && slotIds.length < maxSlots) {
        const focalSel = this.exactSelectedIds[this.exactSelectedIds.length - 1]!;
        if (focalSel >= 0 && focalSel < this.count && !slotIds.includes(focalSel)) {
          slotIds.push(focalSel);
          slotApex.push(0);
        }
        if (this.count <= 160) {
          for (let k = this.exactSelectedIds.length - 2; k >= 0 && slotIds.length < maxSlots; k--) {
            const id = this.exactSelectedIds[k]!;
            if (id >= 0 && id < this.count && !slotIds.includes(id)) {
              slotIds.push(id);
              slotApex.push(0);
            }
          }
        }
      }
      let labelKey = `${slotIds.length}`;
      for (let k = 0; k < slotIds.length; k++) {
        labelKey += `|${slotIds[k]}:${slotApex[k]}`;
      }
      if (labelKey !== this.lastLabelKey) {
        this.lastLabelKey = labelKey;
        this.exactLabelCount = slotIds.length;
        this.labelUniformU32.fill(0);
        this.labelUniformU32[0] = slotIds.length;
        for (let k = 0; k < slotIds.length; k++) {
          const base = 4 + k * 4;
          this.labelUniformU32[base] = slotIds[k]!;
          this.labelUniformU32[base + 1] = slotApex[k]!;
        }
        this.device.queue.writeBuffer(this.labelUniformBuf, 0, this.labelUniformU32);
      }
    } else {
      this.exactLabelCount = 0;
    }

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

    // Pass A.5: Exact-dense edges & motion trails underneath minds
    if (isExact && this.exactRenderEdgesBG && this.count > 0) {
      const segsPerAgent =
        this.count > 160 ? EXACT_LARGE_EDGE_SEGS_PER_AGENT : EXACT_EDGE_SEGS_PER_AGENT;
      pass.setPipeline(this.renderEdgesPipeline);
      pass.setBindGroup(0, this.exactRenderEdgesBG);
      pass.draw(this.count * segsPerAgent * 2, 1);
    }

    // Pass B: Single instanced draw(4, N) reading active agents buffer directly on GPU
    const agentsBG =
      isExact && this.exactRenderAgentsBGPair
        ? this.exactRenderAgentsBGPair[this.exactParity]
        : this.renderAgentsBGPair[0];
    pass.setPipeline(this.renderAgentsPipeline);
    pass.setBindGroup(0, agentsBG);
    pass.draw(4, this.count);

    if (isExact && this.exactLabelCount > 0 && this.exactRenderLabelsBGPair) {
      pass.setPipeline(this.renderLabelsPipeline);
      pass.setBindGroup(0, this.exactRenderLabelsBGPair[this.exactParity]);
      pass.draw(4, this.exactLabelCount);
    }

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

    if (input.needsEnabled && input.resourceGrid) {
      packNeedsUniforms(
        this.needsUniformF32,
        true,
        {
          dim: input.resourceGrid.dim,
          halfExtent: input.resourceGrid.halfExtent,
          capacity: input.resourceGrid.density,
          density: input.resourceGrid.density,
          yieldGrid: input.resourceGrid.yieldGrid,
          harvestWork: 0,
        },
        this.params.etaW,
      );
      this.writeNeedsBufferToGpu();
    } else if (this.needsUniformF32[0] !== 0) {
      packNeedsUniforms(this.needsUniformF32, false, null, this.params.etaW);
      this.writeNeedsBufferToGpu();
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
    u[16] = FIELD_DIM;
    u[17] = 0.0;
    u[18] = -1.0;
    u[19] = 0.0;
    u[20] = 0.0;
    u[21] = 0.0;
    u[22] = 0.0;
    u[23] = 0.35;
    const extBounds = computeArenaBounds(input.arenaRadius, input.arenaAspect ?? 0);
    const extRectHalfX = extBounds.isRect
      ? safeNum(input.arenaHalfX ?? extBounds.halfX, extBounds.halfX)
      : 0.0;
    const extRectHalfY = extBounds.isRect
      ? safeNum(input.arenaHalfY ?? extBounds.halfY, extBounds.halfY)
      : 0.0;
    u[24] = 0.0;
    u[25] = 0.0;
    u[26] = extRectHalfX;
    u[27] = extRectHalfY;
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
    const exactEdgeSegs =
      this.exactCapacity <= 256 ? EXACT_EDGE_SEGS_PER_AGENT : EXACT_LARGE_EDGE_SEGS_PER_AGENT;
    const exactBytes =
      this.computeMode === "exact"
        ? (this.ellABuf?.size ?? 0) +
          (this.ellBBuf?.size ?? 0) +
          EXACT_HASH_BUF_U32S * 4 +
          this.exactCapacity *
            (EXACT_OVERRIDE_BYTES +
              EXACT_PRE_BYTES +
              EXACT_TELEM_BYTES +
              EXACT_TRAIL_STRIDE_VEC2 * 8 +
              4 +
              exactEdgeSegs * 2 * EDGE_VERT_FLOATS * 4)
        : 0;
    const vramBytes =
      this.agentsABuf.size * 2 +
      HASH_CELLS * 4 * 4 +
      PREFIX_BLOCKS * 4 +
      FIELD_CELLS * (12 + 16 + 4) +
      SUBSAMPLE_COUNT * AGENT_STRIDE_BYTES * 2 +
      NEEDS_META_BYTES +
      NEEDS_ACCUM_BYTES +
      SIM_UNIFORM_BYTES +
      RENDER_UNIFORM_BYTES +
      exactBytes;
    return {
      count: this.count,
      fps: Math.round(this.fpsEma),
      stepMs: Number(this.stepMsEma.toFixed(2)),
      vramMb: Number((vramBytes / (1024 * 1024)).toFixed(1)),
      lost: this.deviceLost,
      arenaRadius: this.geom.arenaRadius,
    };
  }

  public buildExactSnapshot(selectedFocalId: number | null, includeForces = true): RealmSnapshot {
    if (
      this.exactSnapCache &&
      this.exactSnapCache.version === this.exactSnapVersion &&
      this.exactSnapCache.focalId === selectedFocalId &&
      this.exactSnapCache.includeForces === includeForces
    ) {
      return this.exactSnapCache.snapshot;
    }
    const P = this.params;
    const N = this.count;
    const aBuf = this.latestExactAgents;
    const tBuf = this.latestExactTelem;
    const emptyTrail: readonly number[] = [];

    const aliveArr = new Uint8Array(N);
    const vitArr = new Float64Array(N);
    let aliveCount = 0;
    const parentIds = new Int32Array(N).fill(-1);
    const inTrustArr = new Float64Array(N);
    const outTrustArr = new Float64Array(N);
    const sig2Arr = new Float64Array(N);

    for (let i = 0; i < N; i++) {
      const aOff = i * AGENT_STRIDE_FLOATS;
      const vit = unpackTagVitality(aBuf[aOff + 15] ?? DEFAULT_INITIAL_VITALITY);
      const isAlive = !P.needsEnabled || vit > NEEDS_DEAD_VITALITY_EPS;
      aliveArr[i] = isAlive ? 1 : 0;
      vitArr[i] = isAlive ? vit : 0;
      if (isAlive) aliveCount += 1;
    }

    for (let i = 0; i < N; i++) {
      const aOff = i * AGENT_STRIDE_FLOATS;
      const tOff = i * EXACT_TELEM_FLOATS;
      sig2Arr[i] = clamp(aBuf[aOff + 10] ?? 0.25, 0.015, 0.9);
      if (aliveArr[i] !== 1) {
        inTrustArr[i] = 0;
        outTrustArr[i] = 0;
        continue;
      }
      inTrustArr[i] = P.commCut ? 0 : Math.max(0, tBuf[tOff + 5] ?? 0);
      outTrustArr[i] = P.commCut ? 0 : Math.max(0, tBuf[tOff + 6] ?? 0);
      const rawP = Math.round(tBuf[tOff + 7] ?? -1);
      parentIds[i] =
        !P.commCut && rawP >= 0 && rawP < N && rawP !== i && aliveArr[rawP] === 1 ? rawP : -1;
    }

    const tierDepth = new Int32Array(N);
    let maxTierDepth = 0;
    for (let i = 0; i < N; i++) {
      let cur = parentIds[i]!;
      let depth = 0;
      let steps = 0;
      while (cur >= 0 && steps < N) {
        depth += 1;
        if (cur === i) {
          depth = 0;
          break;
        }
        cur = parentIds[cur]!;
        steps += 1;
      }
      tierDepth[i] = depth;
      if (depth > maxTierDepth) maxTierDepth = depth;
    }

    const authorityArr = new Float64Array(N);
    let apexId = 0;
    let bestAuth = -Infinity;
    let minSig2 = Infinity;
    for (let i = 0; i < N; i++) {
      if (aliveArr[i] !== 1) continue;
      const s2 = sig2Arr[i]!;
      if (s2 < minSig2) minSig2 = s2;
      const cert = sigma2ToConfidence(s2);
      const auth = clamp(0.45 * Math.min(1, inTrustArr[i]! * 1.45) + 0.55 * cert, 0, 1);
      authorityArr[i] = auth;
      if (auth > bestAuth) {
        bestAuth = auth;
        apexId = i;
      }
    }
    if (aliveCount === 0) minSig2 = 0.25;
    const hierarchyAsymmetry = aliveCount > 0 ? clamp(1 - minSig2 * 1.4, 0, 1) : 0;
    this.latestApexId = apexId;
    this.latestHierarchyAsym = hierarchyAsymmetry;

    const W = N <= 160 ? new Float64Array(N * N) : new Float64Array(0);
    const edges: RealmEdge[] = [];
    const effCutoff = N > 32 ? 0.12 : 0.08;
    const inv2Rs2 = 0.5 / Math.max(1e-8, this.geom.senseRadius * this.geom.senseRadius);

    if (!P.commCut) {
      for (let i = 0; i < N; i++) {
        if (aliveArr[i] !== 1) continue;
        const aOff = i * AGENT_STRIDE_FLOATS;
        const tOff = i * EXACT_TELEM_FLOATS;
        const ax = aBuf[aOff] ?? 0;
        const ay = aBuf[aOff + 1] ?? 0;
        const bx = aBuf[aOff + 4] ?? 0;
        const by = aBuf[aOff + 5] ?? 0;

        const pId = parentIds[i]!;
        if (pId >= 0) {
          const pOff = pId * AGENT_STRIDE_FLOATS;
          const pW = clamp(tBuf[tOff + 10] ?? 0, 0, 1);
          const pEffW = clamp(tBuf[tOff + 11] ?? 0, 0, 1);
          const psx = aBuf[pOff + 6] ?? 0;
          const psy = aBuf[pOff + 7] ?? 0;
          const pMask = clamp(aBuf[pOff + 13] ?? 0, 0, 1);
          if (W.length > 0) W[i * N + pId] = pW;
          edges.push({
            from: i,
            to: pId,
            weight: pW,
            effWeight: pEffW,
            isPrimaryBranch: true,
            surprise: 0.5 * ((bx - psx) ** 2 + (by - psy) ** 2),
            maskStrain: pMask,
          });
        }

        for (let slot = 0; slot < 4; slot++) {
          const peerIdF = tBuf[tOff + 16 + slot * 2] ?? -1;
          const peerW = clamp(tBuf[tOff + 17 + slot * 2] ?? 0, 0, 1);
          const j = Math.round(peerIdF);
          if (peerIdF < -0.5 || j < 0 || j >= N || j === i || aliveArr[j] !== 1) continue;
          if (W.length > 0 && peerW > 0) {
            W[i * N + j] = Math.max(W[i * N + j]!, peerW);
          }
          if (j === pId || peerW < 0.14) continue;
          const bOff = j * AGENT_STRIDE_FLOATS;
          const dx = ax - (aBuf[bOff] ?? 0);
          const dy = ay - (aBuf[bOff + 1] ?? 0);
          const K = Math.exp(-(dx * dx + dy * dy) * inv2Rs2);
          const effWeight = peerW * K;
          if (effWeight < effCutoff) continue;
          const jsx = aBuf[bOff + 6] ?? 0;
          const jsy = aBuf[bOff + 7] ?? 0;
          const jMask = clamp(aBuf[bOff + 13] ?? 0, 0, 1);
          edges.push({
            from: i,
            to: j,
            weight: peerW,
            effWeight,
            isPrimaryBranch: false,
            surprise: 0.5 * ((bx - jsx) ** 2 + (by - jsy) ** 2),
            maskStrain: jMask,
          });
        }
      }
    }

    // Connected components -> clusters & cult membrane enclosure depth (for N <= 160)
    const clusterIdArr = new Int32Array(N).fill(-1);
    const clusters: RealmCluster[] = [];
    if (N <= 160 && N >= 2) {
      const proxCut = Math.max(0.32, this.geom.senseRadius * 1.45);
      let nextCid = 0;
      for (let i = 0; i < N; i++) {
        if (clusterIdArr[i]! >= 0 || aliveArr[i] !== 1) continue;
        const queue = [i];
        const members: number[] = [];
        clusterIdArr[i] = nextCid;
        while (queue.length > 0) {
          const u = queue.shift()!;
          members.push(u);
          const uOff = u * AGENT_STRIDE_FLOATS;
          const ux = aBuf[uOff] ?? 0;
          const uy = aBuf[uOff + 1] ?? 0;
          const ubx = aBuf[uOff + 4] ?? 0;
          const uby = aBuf[uOff + 5] ?? 0;
          for (let v = 0; v < N; v++) {
            if (clusterIdArr[v]! >= 0 || aliveArr[v] !== 1) continue;
            const vOff = v * AGENT_STRIDE_FLOATS;
            const vx = aBuf[vOff] ?? 0;
            const vy = aBuf[vOff + 1] ?? 0;
            const vbx = aBuf[vOff + 4] ?? 0;
            const vby = aBuf[vOff + 5] ?? 0;
            const dist = Math.hypot(ux - vx, uy - vy);
            const strongLink =
              !P.commCut && ((W[u * N + v] ?? 0) >= 0.28 || (W[v * N + u] ?? 0) >= 0.28);
            const closeBelief = Math.hypot(ubx - vbx, uby - vby) < 0.72;
            if (dist <= proxCut && closeBelief && (strongLink || dist <= this.geom.bodyRadius * 2.1)) {
              clusterIdArr[v] = nextCid;
              queue.push(v);
            }
          }
        }

        const size = members.length;
        if (size >= 2) {
          const memberSet = new Set(members);
          let mx = 0;
          let my = 0;
          let mbx = 0;
          let mby = 0;
          let meanGate = 0;
          let meanGeom = 0;
          let meanMask = 0;
          let clMinSig2 = Infinity;
          let meanSig2 = 0;
          let maxClInTrust = 0;
          let sumClInTrust = 0;
          let inWSum = 0;
          let inWCount = 0;
          let outWSum = 0;
          let outWCount = 0;

          for (const m of members) {
            const mOff = m * AGENT_STRIDE_FLOATS;
            mx += aBuf[mOff] ?? 0;
            my += aBuf[mOff + 1] ?? 0;
            mbx += aBuf[mOff + 4] ?? 0;
            mby += aBuf[mOff + 5] ?? 0;
            meanGate += exactSigmoid(aBuf[mOff + 11] ?? 0);
            meanGeom += clamp(aBuf[mOff + 14] ?? 0.75, 0, 1);
            meanMask += clamp(aBuf[mOff + 13] ?? 0, 0, 1);
            const ms2 = sig2Arr[m]!;
            if (ms2 < clMinSig2) clMinSig2 = ms2;
            meanSig2 += ms2;
            const mIn = inTrustArr[m]!;
            if (mIn > maxClInTrust) maxClInTrust = mIn;
            sumClInTrust += mIn;
            if (!P.commCut) {
              for (let j = 0; j < N; j++) {
                if (j === m || aliveArr[j] !== 1) continue;
                const w = W[m * N + j] ?? 0;
                if (w <= 0) continue;
                if (memberSet.has(j)) {
                  inWSum += w;
                  inWCount += 1;
                } else {
                  outWSum += w;
                  outWCount += 1;
                }
              }
            }
          }
          mx /= size;
          my /= size;
          mbx /= size;
          mby /= size;
          meanGate /= size;
          meanGeom /= size;
          meanMask /= size;
          meanSig2 /= size;
          const meanClInTrust = sumClInTrust / size;
          const avgInW = inWCount > 0 ? inWSum / inWCount : 0;
          const avgOutW = outWCount > 0 ? outWSum / outWCount : 0;

          let maxR = this.geom.bodyRadius * 1.4;
          for (const m of members) {
            const mOff = m * AGENT_STRIDE_FLOATS;
            maxR = Math.max(
              maxR,
              Math.hypot((aBuf[mOff] ?? 0) - mx, (aBuf[mOff + 1] ?? 0) - my) +
                this.geom.bodyRadius * 0.75,
            );
          }

          const coherence = clamp(Math.hypot(mbx, mby) / 0.78, 0, 1);
          const gateShelter = clamp((0.64 - meanGate) / 0.44, 0, 1);
          const geomShelter = clamp((0.54 - meanGeom) / 0.32, 0, 1);
          const shelterFactor =
            gateShelter > 0
              ? clamp(Math.pow(gateShelter, 0.75) * (0.55 + 0.45 * geomShelter), 0, 1)
              : 0;
          const apexCert = clamp((sigma2ToConfidence(clMinSig2) - 0.55) / 0.4, 0, 1);
          const meanCert = clamp((sigma2ToConfidence(meanSig2) - 0.4) / 0.48, 0, 1);
          const trustFocus = clamp((maxClInTrust - meanClInTrust) * 2.5, 0, 1);
          const coreFactor = clamp(0.45 * apexCert + 0.35 * meanCert + 0.2 * trustFocus, 0, 1);
          const maskFactor = clamp(meanMask / 0.22, 0, 1);
          const insularity =
            outWCount > 0
              ? clamp((avgInW - avgOutW) / 0.4, 0, 1)
              : clamp((avgInW - 0.46) / 0.22, 0, 1);
          const socialClosure = clamp(0.65 * insularity + 0.35 * maskFactor, 0, 1);
          const rawEnc =
            size >= 4
              ? coherence * shelterFactor * (0.55 * coreFactor + 0.45 * socialClosure)
              : 0;
          const enclosure = rawEnc > 0.08 ? clamp(rawEnc * 1.25, 0, 1) : 0;

          clusters.push({
            id: nextCid,
            x: mx,
            y: my,
            radius: maxR,
            size,
            meanBx: mbx,
            meanBy: mby,
            enclosure,
          });
        }
        nextCid += 1;
      }
    }

    const clusterEncById = new Float64Array(Math.max(1, clusters.length + 1));
    for (const cl of clusters) {
      if (cl.id >= 0 && cl.id < clusterEncById.length) {
        clusterEncById[cl.id] = cl.enclosure;
      }
    }

    const agents: RealmAgent[] = new Array(N);
    let maskingCount = 0;
    let isolatedCount = 0;
    let sumEmp = 0;
    let sumCoh = 0;
    let covX = 0;
    let covY = 0;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;

    for (let i = 0; i < N; i++) {
      const aOff = i * AGENT_STRIDE_FLOATS;
      const tOff = i * EXACT_TELEM_FLOATS;
      const x = aBuf[aOff] ?? 0;
      const y = aBuf[aOff + 1] ?? 0;
      const vx = aBuf[aOff + 2] ?? 0;
      const vy = aBuf[aOff + 3] ?? 0;
      const bx = aBuf[aOff + 4] ?? 0;
      const by = aBuf[aOff + 5] ?? 0;
      const sx = aBuf[aOff + 6] ?? 0;
      const sy = aBuf[aOff + 7] ?? 0;
      const sigma2 = sig2Arr[i]!;
      const gate = exactSigmoid(aBuf[aOff + 11] ?? 0);
      const empowerment = clamp(aBuf[aOff + 12] ?? 0, 0, 1);
      const maskGap = clamp(aBuf[aOff + 13] ?? 0, 0, 1);
      const geomExposure = clamp(aBuf[aOff + 14] ?? 0, 0, 1);
      const effExposure = geomExposure * gate;
      const actionAim = 1 / (1 + sigma2 / 0.3);

      const ov = this.exactOverridesList[i] ?? {};
      const ePrefI = ov.ePref ?? P.ePref;
      const agencyDeficit = Math.max(0, ePrefI - empowerment);
      const worldResp = tBuf[tOff] ?? 0;
      const socialResp = tBuf[tOff + 1] ?? 0;
      const freeEnergy = tBuf[tOff + 2] ?? 0;
      const worldErr = tBuf[tOff + 4] ?? 0;
      const inTrust = inTrustArr[i]!;
      const outTrust = outTrustArr[i]!;
      const localWorldBx = tBuf[tOff + 8] ?? bx;
      const localWorldBy = tBuf[tOff + 9] ?? by;
      const xiPeers = P.commCut ? 0 : clamp(tBuf[tOff + 14] ?? 0, 0, 1.5);
      const xiWorld = clamp(Math.hypot(bx - localWorldBx, by - localWorldBy) * effExposure, 0, 1.5);
      const xiMask = clamp(maskGap, 0, 1.5);
      const realityStrain = clamp(worldErr * 0.65 + xiMask * 0.45, 0, 1);

      const cid = clusterIdArr[i]!;
      const clEnc = cid >= 0 && cid < clusterEncById.length ? clusterEncById[cid]! : 0;
      const speed = Math.hypot(vx, vy);
      const wingMorph =
        N <= 160
          ? clamp((speed / 0.32) * (1 - 0.65 * clEnc), 0, 1)
          : clamp(speed / (0.32 * this.geom.velScale), 0, 1);

      const isAlive = aliveArr[i] === 1;
      if (isAlive) {
        if (maskGap > 0.16) maskingCount += 1;
        if (inTrust < 0.08 && outTrust < 0.08) isolatedCount += 1;
        sumEmp += empowerment;
        sumCoh += Math.hypot(bx, by);
        covX += bx;
        covY += by;
        sxx += bx * bx;
        sxy += bx * by;
        syy += by * by;
      }

      const pinnedSig = this.exactDraggedIds?.has(i)
        ? this.exactDraggedSigma2
        : (this.exactPinnedSigma2[i] ?? null);

      agents[i] = {
        id: i,
        alive: isAlive,
        x,
        y,
        vx,
        vy,
        bx,
        by,
        sx,
        sy,
        sigma2,
        pinnedSigma2: pinnedSig,
        isBeliefPinned: this.exactPinnedBeliefId === i,
        gate,
        geomExposure,
        effExposure,
        actionAim,
        empowerment,
        worldResp,
        socialResp,
        agencyDeficit,
        freeEnergy,
        maskGap,
        inTrust,
        outTrust,
        authority: authorityArr[i]!,
        parentId: parentIds[i]!,
        tierDepth: tierDepth[i]!,
        clusterId: cid,
        wingMorph,
        localWorldBx,
        localWorldBy,
        realityStrain,
        xiWorld,
        xiPeers,
        xiMask,
        vitality: P.needsEnabled ? vitArr[i]! : undefined,
        groupTag: this.exactGroupTags[i] ?? decodeGroupTag(aBuf[aOff + 15] ?? 0),
        hasCustomOverrides: hasCustomLevel1cOverrides({ overrides: ov }),
        trailX: N <= 160 ? (this.exactCpuTrailX[i] ?? emptyTrail) : emptyTrail,
        trailY: N <= 160 ? (this.exactCpuTrailY[i] ?? emptyTrail) : emptyTrail,
      };
    }

    let dimensionality = 1.0;
    if (aliveCount >= 2) {
      const mx = covX / aliveCount;
      const my = covY / aliveCount;
      const cxx = Math.max(0, sxx / aliveCount - mx * mx);
      const cyy = Math.max(0, syy / aliveCount - my * my);
      const cxy = sxy / aliveCount - mx * my;
      const tr = cxx + cyy;
      const det = Math.max(0, cxx * cyy - cxy * cxy);
      const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
      const l1 = 0.5 * (tr + disc);
      const l2 = 0.5 * (tr - disc);
      dimensionality = l1 > 1e-5 ? clamp(1 + l2 / l1, 1, 2) : 1.0;
    }

    const fieldCells = this.exactFieldDim * this.exactFieldDim;
    const zx = this.exactFieldZx.slice(0, fieldCells);
    const zy = this.exactFieldZy.slice(0, fieldCells);
    const lambda = this.exactFieldLam.slice(0, fieldCells);
    const alpha = this.exactFieldAlpha.slice(0, fieldCells);
    let alphaSum = 0;
    for (let g = 0; g < fieldCells; g++) alphaSum += alpha[g]!;
    const worldCoverage = fieldCells > 0 ? clamp((alphaSum / fieldCells) * 2.8, 0, 1) : 0;

    const focalId =
      selectedFocalId !== null && selectedFocalId >= 0 && selectedFocalId < N
        ? selectedFocalId
        : apexId;
    const focalAgent = agents[focalId];

    const focalForces: RealmForceItem[] = [];
    if (includeForces && focalAgent && focalAgent.alive) {
      const fOff = focalId * AGENT_STRIDE_FLOATS;
      const ftOff = focalId * EXACT_TELEM_FLOATS;
      const ovF = this.exactOverridesList[focalId] ?? {};
      const piBmsF = ovF.piBms ?? P.piBms;
      const c0F = ovF.c0 ?? P.c0;
      const eOutF = ovF.eOut ?? P.eOut;
      const piConfF = ovF.piConformity ?? P.piConformity;
      const piSelfF = ovF.piSelf ?? P.piSelf;
      const igWF = ovF.igWeight ?? P.igWeight;
      const sigSoc2F = Math.max(1e-4, ovF.sigmaSoc2 ?? P.sigmaSoc2);
      const senseR = Math.max(1e-4, this.geom.senseRadius);
      const invRs2 = 1 / (senseR * senseR);
      const inv2Rs2 = 0.5 * invRs2;
      const spaceR = this.geom.spaceRadius;
      const bodyR = this.geom.bodyRadius;
      const repScale = (0.27 / Math.max(spaceR, 1e-4)) * (0.36 / senseR);
      const effSpaceK = 16.0 * repScale;
      const effBodyK = 56.0 * repScale;

      let fSocX = 0;
      let fSocY = 0;
      let fSpaceX = 0;
      let fSpaceY = 0;
      let fAgencyX = 0;
      let fAgencyY = 0;
      let nearPeers = 0;

      for (let j = 0; j < N; j++) {
        if (j === focalId || aliveArr[j] !== 1) continue;
        const b = agents[j]!;
        const dx = focalAgent.x - b.x;
        const dy = focalAgent.y - b.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < spaceR * spaceR) {
          const d = Math.sqrt(d2);
          if (d > 1e-8) {
            const fs = (effSpaceK * (spaceR - d)) / d;
            fSpaceX += fs * dx;
            fSpaceY += fs * dy;
            if (d < bodyR) {
              const fb = (effBodyK * (bodyR - d)) / d;
              fSpaceX += fb * dx;
              fSpaceY += fb * dy;
            }
          }
        }
        if (!P.commCut) {
          const K = Math.exp(-clamp(d2 * inv2Rs2, 0, 30));
          if (K > 0.005) nearPeers += 1;
          const dbx = focalAgent.bx - b.sx;
          const dby = focalAgent.by - b.sy;
          const dvx = (focalAgent.vx - b.vx) / this.geom.velScale;
          const dvy = (focalAgent.vy - b.vy) / this.geom.velScale;
          const errB = 0.5 * piBmsF * (dbx * dbx + dby * dby);
          const errV = 0.5 * P.velAlign * (dvx * dvx + dvy * dvy);
          const eIn = errB + errV - c0F;
          const psi = 1 - Math.exp(-clamp(errB, 0, 20));
          let w = W.length > 0 ? (W[focalId * N + j] ?? 0) : 0;
          if (w <= 0) {
            const igIJ = exactBayesianInfoGain2D(focalAgent.sigma2, b.sigma2, sigSoc2F);
            const igJI = exactBayesianInfoGain2D(b.sigma2, focalAgent.sigma2, sigSoc2F);
            const ellPrior = clamp(-0.15 + igWF * (igIJ - igJI), -5.5, 5.5);
            w = exactSigmoid(ellPrior + K * (c0F - errB));
          }
          const pairE = w * eIn + (1 - w) * eOutF * psi;
          const dsx = focalAgent.sx - b.sx;
          const dsy = focalAgent.sy - b.sy;
          const errS = 0.5 * piConfF * (dsx * dsx + dsy * dsy);
          const coeff = (K * invRs2 * (pairE + w * errS)) / 6.0;
          fSocX += coeff * dx;
          fSocY += coeff * dy;
        }
      }
      if (N > 150 && nearPeers > 0) {
        const sNorm = Math.min(1, 14 / nearPeers);
        fSocX *= sNorm;
        fSocY *= sNorm;
      }

      const wallBounds = computeArenaBounds(this.geom.arenaRadius, this.geom.arenaAspect);
      if (wallBounds.isRect) {
        if (focalAgent.x > wallBounds.halfX) fSpaceX -= 9.0 * (focalAgent.x - wallBounds.halfX);
        else if (focalAgent.x < -wallBounds.halfX) fSpaceX += 9.0 * (-wallBounds.halfX - focalAgent.x);
        if (focalAgent.y > wallBounds.halfY) fSpaceY -= 9.0 * (focalAgent.y - wallBounds.halfY);
        else if (focalAgent.y < -wallBounds.halfY) fSpaceY += 9.0 * (-wallBounds.halfY - focalAgent.y);
      } else {
        const rAr = Math.hypot(focalAgent.x, focalAgent.y);
        if (rAr > this.geom.arenaRadius && rAr > 1e-8) {
          const fa = (9.0 * (rAr - this.geom.arenaRadius)) / rAr;
          fSpaceX -= fa * focalAgent.x;
          fSpaceY -= fa * focalAgent.y;
        }
      }

      const mob = P.mobilityX;
      fSocX *= mob;
      fSocY *= mob;
      fSpaceX *= mob;
      fSpaceY *= mob;

      const netFx = tBuf[ftOff + 12] ?? 0;
      const netFy = tBuf[ftOff + 13] ?? 0;

      // World evidence + occlusion residual (with direct-contact patch pull)
      let fWorldX = netFx - fSocX - fSpaceX;
      let fWorldY = netFy - fSocY - fSpaceY;
      if (P.patchActive) {
        const dxP = focalAgent.x - P.patchX;
        const dyP = focalAgent.y - P.patchY;
        const pRad = Math.max(0.05, P.patchRadius);
        const invRp2 = 1 / (pRad * pRad);
        const piP = P.patchStrength * Math.exp(-clamp(0.5 * (dxP * dxP + dyP * dyP) * invRp2, 0, 30));
        const errP = 0.5 * ((focalAgent.bx - P.patchBx) ** 2 + (focalAgent.by - P.patchBy) ** 2);
        const pwX = mob * piP * errP * dxP * invRp2;
        const pwY = mob * piP * errP * dyP * invRp2;
        if (Math.hypot(fWorldX, fWorldY) < 1e-4) {
          fWorldX += pwX;
          fWorldY += pwY;
        }
      }

      if (P.kappaE > 0 && focalAgent.agencyDeficit > 0) {
        const resp = Math.tanh(focalAgent.worldResp + P.wSoc * focalAgent.socialResp);
        const scale = mob * P.kappaE * focalAgent.agencyDeficit * focalAgent.actionAim * (1 - resp * resp);
        if (Math.hypot(fWorldX, fWorldY) > 1e-5) {
          const share = clamp(scale * 0.25, 0, 0.45);
          fAgencyX = fWorldX * share;
          fAgencyY = fWorldY * share;
          fWorldX *= 1 - share;
          fWorldY *= 1 - share;
        }
      }

      const b0x = aBuf[fOff + 8] ?? focalAgent.bx;
      const b0y = aBuf[fOff + 9] ?? focalAgent.by;
      const idMag =
        piSelfF * Math.hypot(focalAgent.bx - b0x, focalAgent.by - b0y) +
        P.kRing *
          Math.abs(focalAgent.bx * focalAgent.bx + focalAgent.by * focalAgent.by - 0.78 * 0.78) *
          Math.hypot(focalAgent.bx, focalAgent.by);

      const candidates: RealmForceItem[] = [
        {
          id: "social_belief_bms",
          label: "Social BMS + Curiosity",
          color: "#38bdf8",
          x: fSocX,
          y: fSocY,
          mag: Math.hypot(fSocX, fSocY),
        },
        {
          id: "world_likelihood",
          label: "World Evidence + Occlusion",
          color: "#34d399",
          x: fWorldX,
          y: fWorldY,
          mag: Math.hypot(fWorldX, fWorldY),
        },
        {
          id: "agency_empowerment",
          label: "Agency + Empowerment",
          color: "#f472b6",
          x: fAgencyX,
          y: fAgencyY,
          mag: Math.hypot(fAgencyX, fAgencyY),
        },
        {
          id: "identity_anchor",
          label: "Personal Identity + Convictions",
          color: "#fbbf24",
          x: 0,
          y: 0,
          mag: idMag,
        },
        {
          id: "body_space_arena",
          label: "Space + Boundaries",
          color: "#fb923c",
          x: fSpaceX,
          y: fSpaceY,
          mag: Math.hypot(fSpaceX, fSpaceY),
        },
      ];
      for (const item of candidates) {
        if (Number.isFinite(item.mag) && item.mag > 1e-6) {
          focalForces.push(item);
        }
      }
      focalForces.sort((a, b) => b.mag - a.mag);
    }

    const focalErrors: RealmErrorItem[] = focalAgent
      ? [
          { label: "Outside world", color: "#34d399", val: focalAgent.xiWorld },
          { label: "Trusted peers", color: "#38bdf8", val: focalAgent.xiPeers },
          { label: "Mask split", color: "#fbbf24", val: focalAgent.xiMask },
          { label: "Agency deficit", color: "#f472b6", val: focalAgent.agencyDeficit },
        ]
      : [];

    const enclosedClusters = clusters.filter((c) => c.enclosure >= 0.18).length;
    const openClusters = clusters.filter((c) => c.enclosure < 0.08).length;
    const maxEnclosure = clusters.reduce((m, c) => Math.max(m, c.enclosure), 0);
    const localCoherence = aliveCount > 0 ? clamp(sumCoh / aliveCount, 0, 1) : 0;
    const meanEmpowerment = aliveCount > 0 ? clamp(sumEmp / aliveCount, 0, 1) : 0;

    const regimeLabel = !this.loopEnabled
      ? "Free drift"
      : P.commCut
        ? "Isolated minds"
        : N > 160
          ? dimensionality < 1.18
            ? "Polarized crowd"
            : hierarchyAsymmetry > 0.35
              ? "Epistemic pyramid"
              : `Exact WebGPU (${N})`
          : enclosedClusters >= 1 && openClusters >= 1
            ? "Cult vs. Mainstream"
            : maxEnclosure >= 0.22
              ? "Enclosed cult"
              : meanEmpowerment > 0.55 && localCoherence > 0.48
                ? "Evang. outreach"
                : dimensionality < 1.18 && clusters.length >= 2
                  ? "Polarized tribes"
                  : hierarchyAsymmetry > 0.35
                    ? "Epistemic pyramid"
                    : "Open flock";

    const snapshot: RealmSnapshot = {
      t: this.simTime,
      arenaRadius: this.geom.arenaRadius,
      arenaAspect: this.geom.arenaAspect,
      arenaHalfX: this.geom.arenaHalfX,
      arenaHalfY: this.geom.arenaHalfY,
      terrainMode: P.terrainMode,
      loopEnabled: this.loopEnabled,
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
      needsEnabled: Boolean(P.needsEnabled),
      resourceGrid:
        P.needsEnabled && this.exactResourceGrid
          ? {
              dim: this.exactResourceGrid.dim,
              halfExtent: this.exactResourceGrid.halfExtent,
              density: new Float32Array(this.exactResourceGrid.density),
              yieldGrid: new Float32Array(this.exactResourceGrid.yieldGrid),
            }
          : undefined,
      agents,
      clusters,
      edges,
      W,
      grid: {
        gridN: this.exactFieldDim,
        halfExtent: this.geom.gridHalfExtent,
        zx,
        zy,
        lambda,
        alpha,
      },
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
        aliveCount,
        apexId,
        hierarchyAsymmetry,
        maxTierDepth,
        maskingCount,
        isolatedCount,
        clusterCount: clusters.length,
        dimensionality,
        localCoherence,
        meanEmpowerment,
        worldCoverage,
        regimeLabel,
      },
      focalId,
      focalForces,
      focalErrors,
    };
    this.exactSnapCache = {
      version: this.exactSnapVersion,
      focalId: selectedFocalId,
      includeForces,
      snapshot,
    };
    return snapshot;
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

    let aliveSample = 0;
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
      const packedTagVit = sub[off + 15]!;
      const tagCode = unpackGroupTagCode(packedTagVit);
      const vit = unpackTagVitality(packedTagVit);
      const isAlive = !P.needsEnabled || vit > NEEDS_DEAD_VITALITY_EPS;
      const groupTag =
        tagCode === 1 ? "cult" : tagCode === 2 ? "mainstream" : tagCode === 3 ? "outsider" : null;

      if (isAlive) {
        aliveSample += 1;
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
      }

      const cert = clamp(1 - (sigma2 - 0.015) / 0.885, 0, 1);
      agents[i] = {
        id: i,
        alive: isAlive,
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
        vitality: P.needsEnabled ? (isAlive ? vit : 0) : undefined,
        groupTag,
        hasCustomOverrides: false,
        trailX: emptyTrail,
        trailY: emptyTrail,
      };
    }
    if (aliveSample === 0) minSig2 = 0.25;

    let dimensionality = 1.0;
    if (aliveSample >= 2) {
      const mx = covX / aliveSample;
      const my = covY / aliveSample;
      const cxx = Math.max(0, sxx / aliveSample - mx * mx);
      const cyy = Math.max(0, syy / aliveSample - my * my);
      const cxy = sxy / aliveSample - mx * my;
      const tr = cxx + cyy;
      const det = Math.max(0, cxx * cyy - cxy * cxy);
      const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
      const l1 = 0.5 * (tr + disc);
      const l2 = 0.5 * (tr - disc);
      dimensionality = l1 > 1e-5 ? clamp(1 + l2 / l1, 1, 2) : 1.0;
    }

    const scaleRatio = sampleN > 0 ? this.count / sampleN : 0;
    const maskingCount = Math.round(maskingSample * scaleRatio);
    const localCoherence = aliveSample > 0 ? clamp(sumCoh / aliveSample, 0, 1) : 0;
    const meanEmpowerment = aliveSample > 0 ? clamp(sumEmp / aliveSample, 0, 1) : 0;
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
      arenaAspect: this.geom.arenaAspect,
      arenaHalfX: this.geom.arenaHalfX,
      arenaHalfY: this.geom.arenaHalfY,
      terrainMode: P.terrainMode,
      loopEnabled: this.loopEnabled,
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
      needsEnabled: Boolean(P.needsEnabled),
      resourceGrid:
        P.needsEnabled && this.exactResourceGrid
          ? {
              dim: this.exactResourceGrid.dim,
              halfExtent: this.exactResourceGrid.halfExtent,
              density: new Float32Array(this.exactResourceGrid.density),
              yieldGrid: new Float32Array(this.exactResourceGrid.yieldGrid),
            }
          : undefined,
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
        aliveCount: Math.round(aliveSample * scaleRatio),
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
    this.labelUniformBuf.destroy();
    this.needsUniformBuf.destroy();
    this.needsMetaBuf.destroy();
    this.needsAccumBuf.destroy();
    this.denseNeedsUniformBuf.destroy();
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
    this.ellABuf?.destroy();
    this.ellBBuf?.destroy();
    this.exactOverridesBuf?.destroy();
    this.densePreTelemBuf?.destroy();
    this.denseHashBuf?.destroy();
    this.denseTrailsBuf?.destroy();
    this.denseFieldWorkBuf?.destroy();
    this.denseSelMaskBuf?.destroy();
    this.denseEdgesBuf?.destroy();
    this.denseRingMetaBuf?.destroy();
    this.dummyRingMetaBuf.destroy();
    this.exactReadAgentsBuf?.destroy();
    this.exactReadTelemBuf?.destroy();
    this.exactReadFieldBuf?.destroy();
    try {
      this.ctx.unconfigure();
    } catch {
      // Ignore if canvas is already detached
    }
    this.device.destroy();
  }
}
