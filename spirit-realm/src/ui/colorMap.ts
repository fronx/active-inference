/**
 * Shared Pure Layer-3 Color & Precision Word Utilities (`src/ui/colorMap.ts`).
 *
 * Delegates directly to `../lab/colorMap.ts` so every level (`Spirit Realm`,
 * `1c · Lab`, `1b`, `Level 2`) shares a single color wheel with zero `../engine/*` imports.
 */

import { beliefVecToCss, beliefVecToRgb } from "../lab/colorMap.js";

export { beliefVecToCss, beliefVecToRgb };

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function beliefVecColor(bx: number, by: number, alpha = 1): string {
  return beliefVecToCss(bx, by, alpha);
}

export function beliefVecRGB(bx: number, by: number): [number, number, number] {
  const { r, g, b } = beliefVecToRgb(bx, by);
  return [r, g, b];
}

export function certaintyWord(sigma2: number): string {
  if (sigma2 < 0.12) return "Certain";
  if (sigma2 < 0.38) return "Fairly sure";
  return "Unsure";
}

export function vecAngleDeg(bx: number, by: number): number {
  const deg = (Math.atan2(by, bx) * 180) / Math.PI;
  return Math.round(((deg % 360) + 360) % 360);
}
