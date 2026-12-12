/**
 * Pure Layer-3 perceptual color mapping and provenance palette helpers.
 *
 * Strictly zero engine/physics imports — maps normalized 2D belief/speech vectors
 * `(bx, by)` and `ProvenanceTier` identifiers into CSS/RGB colors for Canvas 2D,
 * WebGL2, and React UI badges.
 */

import type { ProvenanceTier } from "../../../packages/aif-ts/src/dsl/energy.js";

export interface RgbTuple {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Convert HSL (h in [0, 360), s in [0, 1], l in [0, 1]) into RGB in [0, 255].
 */
export function hslToRgb(h: number, s: number, l: number): RgbTuple {
  const hue = ((h % 360) + 360) % 360;
  const sat = clamp01(s);
  const lig = clamp01(l);
  const c = (1 - Math.abs(2 * lig - 1)) * sat;
  const x = c * (1 - Math.abs(((hue / 60) % 2) - 1));
  const m = lig - c * 0.5;

  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (hue < 60) {
    r1 = c;
    g1 = x;
  } else if (hue < 120) {
    r1 = x;
    g1 = c;
  } else if (hue < 180) {
    g1 = c;
    b1 = x;
  } else if (hue < 240) {
    g1 = x;
    b1 = c;
  } else if (hue < 300) {
    r1 = x;
    b1 = c;
  } else {
    r1 = c;
    b1 = x;
  }

  return {
    r: Math.round((r1 + m) * 255),
    g: Math.round((g1 + m) * 255),
    b: Math.round((b1 + m) * 255),
  };
}

/**
 * Map a 2D belief or enacted speech vector `(bx, by)` onto a dark-mode perceptual
 * hue wheel. Matches the GLSL shader color function in `WebGL2Renderer.ts`:
 *   - angle `atan2(by, bx)` -> hue around the circle (0 rad = cyan-blue, pi = rose-coral)
 *   - magnitude `hypot(bx, by)` -> saturation & luminosity (neutral slate near 0, vivid at >= 0.8)
 */
export function beliefVecToRgb(bx: number, by: number): RgbTuple {
  const mag = Math.hypot(bx, by);
  const t = clamp01(mag / 0.9);
  const angle = Math.atan2(by, bx); // [-pi, pi]
  // Shift 0 rad (+e_x) to 195 deg (bright cyan), pi (-e_x) to 15 deg (warm coral)
  const hue = ((angle * 180) / Math.PI + 195 + 360) % 360;
  const sat = 0.12 + 0.78 * t;
  const lig = 0.44 + 0.18 * t;
  return hslToRgb(hue, sat, lig);
}

/** Format a 2D belief vector `(bx, by)` as an `rgba(...)` CSS string. */
export function beliefVecToCss(bx: number, by: number, alpha = 1): string {
  const { r, g, b } = beliefVecToRgb(bx, by);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

export interface ProvenanceStyle {
  readonly shortCode: "T0" | "T1" | "T2" | "T3";
  readonly title: string;
  readonly fg: string;
  readonly bg: string;
  readonly border: string;
  readonly stroke: string;
}

export const PROVENANCE_STYLES: Readonly<Record<ProvenanceTier, ProvenanceStyle>> = {
  T0_PURE_AIF: {
    shortCode: "T0",
    title: "Pure Active Inference (VFE/EFE)",
    fg: "#6ee7b7",
    bg: "rgba(16, 185, 129, 0.16)",
    border: "rgba(52, 211, 153, 0.48)",
    stroke: "#34d399",
  },
  T1_WORLD_PHYSICS: {
    shortCode: "T1",
    title: "World Physics & Geometry",
    fg: "#7dd3fc",
    bg: "rgba(14, 165, 233, 0.16)",
    border: "rgba(56, 189, 248, 0.48)",
    stroke: "#38bdf8",
  },
  T2_REGIME_PRIOR: {
    shortCode: "T2",
    title: "Explicit Regime Prior",
    fg: "#c4b5fd",
    bg: "rgba(139, 92, 246, 0.18)",
    border: "rgba(167, 139, 250, 0.50)",
    stroke: "#a78bfa",
  },
  T3_GRAFT_DEBT: {
    shortCode: "T3",
    title: "Graft Debt (Heuristic)",
    fg: "#fca5a5",
    bg: "rgba(239, 68, 68, 0.20)",
    border: "rgba(248, 113, 113, 0.58)",
    stroke: "#f87171",
  },
};
