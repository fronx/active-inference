/**
 * Pure Layer-3 viewport camera math, SoA agent hit-testing, and 3-level Edge LOD selection.
 *
 * Strictly zero engine/physics imports — operates solely on `WorldFrameSoA` typed arrays
 * and screen pixel coordinates.
 */

import type { WorldFrameSoA } from "../../../packages/aif-ts/src/runtime/protocol.js";

export interface Camera2D {
  /** World-space X coordinate centered in the viewport. */
  readonly centerX: number;
  /** World-space Y coordinate centered in the viewport. */
  readonly centerY: number;
  /** Multiplicative zoom where `1.0` frames `[-arenaRadius * 1.18, +arenaRadius * 1.18]`. */
  readonly zoom: number;
}

export const DEFAULT_CAMERA: Camera2D = {
  centerX: 0,
  centerY: 0,
  zoom: 1,
};

export type EdgeLodLevel = "macro" | "medium" | "inspect";

export const MIN_CAMERA_ZOOM = 0.25;
export const MAX_CAMERA_ZOOM = 64;

export function clampZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return 1;
  return zoom < MIN_CAMERA_ZOOM ? MIN_CAMERA_ZOOM : zoom > MAX_CAMERA_ZOOM ? MAX_CAMERA_ZOOM : zoom;
}

/** Pixels per world unit at the given viewport size and arena radius. */
export function worldScalePx(
  camera: Camera2D,
  viewportWidth: number,
  viewportHeight: number,
  arenaRadius: number,
): number {
  const safeArena = Math.max(arenaRadius, 0.25);
  const minDim = Math.max(1, Math.min(viewportWidth, viewportHeight));
  const baseScale = (minDim * 0.43) / safeArena;
  return baseScale * clampZoom(camera.zoom);
}

/** Convert world coordinates `(wx, wy)` (+Y up) to screen CSS pixels `(sx, sy)` (+Y down). */
export function worldToScreen(
  wx: number,
  wy: number,
  camera: Camera2D,
  viewportWidth: number,
  viewportHeight: number,
  arenaRadius: number,
): readonly [number, number] {
  const scale = worldScalePx(camera, viewportWidth, viewportHeight, arenaRadius);
  const sx = viewportWidth * 0.5 + (wx - camera.centerX) * scale;
  const sy = viewportHeight * 0.5 - (wy - camera.centerY) * scale;
  return [sx, sy] as const;
}

/** Convert screen CSS pixels `(sx, sy)` (+Y down) to world coordinates `(wx, wy)` (+Y up). */
export function screenToWorld(
  sx: number,
  sy: number,
  camera: Camera2D,
  viewportWidth: number,
  viewportHeight: number,
  arenaRadius: number,
): readonly [number, number] {
  const scale = worldScalePx(camera, viewportWidth, viewportHeight, arenaRadius);
  const wx = camera.centerX + (sx - viewportWidth * 0.5) / scale;
  const wy = camera.centerY - (sy - viewportHeight * 0.5) / scale;
  return [wx, wy] as const;
}

/** Visible world-space axis-aligned bounding box for frustum culling. */
export interface WorldBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
}

export function visibleWorldBounds(
  camera: Camera2D,
  viewportWidth: number,
  viewportHeight: number,
  arenaRadius: number,
  padWorld = 0,
): WorldBounds {
  const scale = worldScalePx(camera, viewportWidth, viewportHeight, arenaRadius);
  const halfW = (viewportWidth * 0.5) / scale + padWorld;
  const halfH = (viewportHeight * 0.5) / scale + padWorld;
  return {
    minX: camera.centerX - halfW,
    maxX: camera.centerX + halfW,
    minY: camera.centerY - halfH,
    maxY: camera.centerY + halfH,
  };
}

/**
 * Determine 3-level spatial Edge LOD mode from population size, zoom, and selection state:
 * - `"inspect"` : an agent is selected OR closely zoomed (`zoom >= 2.6`)
 * - `"macro"`   : large population (`count >= 1200`) at macro zoom (`zoom < 1.35`)
 * - `"medium"`  : intermediate zoom / frustum top-K strongest edges
 */
export function selectEdgeLod(
  camera: Camera2D,
  agentCount: number,
  selectedAgentId: number | null,
): EdgeLodLevel {
  if (selectedAgentId !== null && selectedAgentId >= 0 && selectedAgentId < agentCount) {
    return "inspect";
  }
  if (camera.zoom >= 2.6) {
    return "inspect";
  }
  if (agentCount >= 1200 && camera.zoom < 1.35) {
    return "macro";
  }
  return "medium";
}

/**
 * Exact O(N) hit-test directly over `WorldFrameSoA.x` / `WorldFrameSoA.y` Float32Arrays.
 * Returns the nearest agent index within `hitRadiusPx` screen pixels, or `null`.
 */
export function hitTestAgentSoA(
  soa: WorldFrameSoA,
  screenX: number,
  screenY: number,
  camera: Camera2D,
  viewportWidth: number,
  viewportHeight: number,
  arenaRadius: number,
  hitRadiusPx = 18,
): number | null {
  const n = soa.count;
  if (n <= 0) return null;
  const scale = worldScalePx(camera, viewportWidth, viewportHeight, arenaRadius);
  const [wx, wy] = screenToWorld(screenX, screenY, camera, viewportWidth, viewportHeight, arenaRadius);
  const maxWorldDist = hitRadiusPx / Math.max(scale, 1e-6);
  let bestD2 = maxWorldDist * maxWorldDist;
  let bestIdx = -1;

  const xs = soa.x;
  const ys = soa.y;
  for (let i = 0; i < n; i++) {
    const dx = xs[i]! - wx;
    const dy = ys[i]! - wy;
    const d2 = dx * dx + dy * dy;
    if (d2 <= bestD2) {
      bestD2 = d2;
      bestIdx = i;
    }
  }
  return bestIdx >= 0 ? bestIdx : null;
}

export type RenderBackendMode = "canvas2d" | "webgl2";
export type RenderBackendPreference = "auto" | RenderBackendMode;

/** Population threshold above which `auto` switches from Canvas 2D to WebGL2 Instanced. */
export const WEBGL2_AUTO_THRESHOLD = 300;

/**
 * Pure adaptive backend resolution rule:
 * - If WebGL2 is unavailable, always falls back to `"canvas2d"`.
 * - If preference is `"canvas2d"` or `"webgl2"`, honors preference when supported.
 * - Under `"auto"`, selects `"webgl2"` strictly when `agentCount > 300`, else `"canvas2d"`.
 */
export function resolveRenderBackend(
  agentCount: number,
  webgl2Available: boolean,
  preference: RenderBackendPreference = "auto",
): RenderBackendMode {
  if (!webgl2Available) return "canvas2d";
  if (preference === "canvas2d") return "canvas2d";
  if (preference === "webgl2") return "webgl2";
  return agentCount > WEBGL2_AUTO_THRESHOLD ? "webgl2" : "canvas2d";
}

const LOG_SLIDER_STEPS = 1000;

/** Generic logarithmic UI slider mapping (pure presentation transform for `scale: "log"`). */
export function valueToLogSlider(value: number, min: number, max: number): number {
  const safeMin = Math.max(min, 1e-6);
  const safeMax = Math.max(max, safeMin * 1.0001);
  const clamped = Math.max(safeMin, Math.min(safeMax, value));
  const frac = (Math.log(clamped) - Math.log(safeMin)) / (Math.log(safeMax) - Math.log(safeMin));
  return Math.round(frac * LOG_SLIDER_STEPS);
}

export function logSliderToValue(pos: number, min: number, max: number, step: number): number {
  const safeMin = Math.max(min, 1e-6);
  const safeMax = Math.max(max, safeMin * 1.0001);
  const frac = Math.max(0, Math.min(1, pos / LOG_SLIDER_STEPS));
  const raw = Math.exp(Math.log(safeMin) + frac * (Math.log(safeMax) - Math.log(safeMin)));
  if (step > 0) {
    const snapped = Math.round(raw / step) * step;
    return Number(Math.max(min, Math.min(max, snapped)).toFixed(6));
  }
  return raw;
}

