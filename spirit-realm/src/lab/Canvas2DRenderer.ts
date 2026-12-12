/**
 * Pure Layer-3 Canvas 2D Renderer for small populations (`N <= 300`) or WebGL2 fallback.
 *
 * Reads ONLY `WorldFrameSoA` (plus optional `UiTermBreakdown` force arrows and camera state).
 * Strictly zero `../engine/*` imports and zero physics math.
 */

import type {
  UiTermBreakdown,
  WorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import {
  type Camera2D,
  selectEdgeLod,
  visibleWorldBounds,
  worldScalePx,
  worldToScreen,
} from "./camera.js";
import { PROVENANCE_STYLES, beliefVecToCss, beliefVecToRgb } from "./colorMap.js";

export interface CanvasRenderOptions {
  readonly camera: Camera2D;
  readonly arenaRadius: number;
  readonly commCutActive: boolean;
  readonly selectedAgentId: number | null;
  readonly breakdown?: UiTermBreakdown | null;
  readonly showGrid?: boolean;
  readonly showEdges?: boolean;
  readonly showForces?: boolean;
  readonly showBeliefMini?: boolean;
}

export class Canvas2DRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
  }

  /** Render one `WorldFrameSoA` onto the 2D canvas. */
  render(soa: WorldFrameSoA, opts: CanvasRenderOptions): void {
    const ctx = this.ctx;
    if (!ctx) return;

    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const cssW = Math.max(1, this.canvas.clientWidth || this.canvas.width || 800);
    const cssH = Math.max(1, this.canvas.clientHeight || this.canvas.height || 600);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);

    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // 1. Dark backdrop
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, cssW, cssH);

    const { camera, arenaRadius, commCutActive, selectedAgentId } = opts;
    const scale = worldScalePx(camera, cssW, cssH, arenaRadius);

    // 2. Mutable SpatialGridField layer (if present and enabled)
    if ((opts.showGrid ?? true) && soa.grid && soa.grid.gridN >= 2) {
      this.drawGridField(ctx, soa, camera, cssW, cssH, arenaRadius, scale);
    }

    // 3. Arena ring & subtle coordinate crosshairs
    this.drawArenaRing(ctx, camera, cssW, cssH, arenaRadius, scale);

    // 4. Trust edges (suppressed automatically under commCut)
    if ((opts.showEdges ?? true) && !commCutActive && soa.edgeCount > 0) {
      this.drawEdges(ctx, soa, camera, cssW, cssH, arenaRadius, selectedAgentId);
    }

    // 5. Agents (SDF-equivalent layered circles from WorldFrameSoA Float32Arrays)
    this.drawAgents(ctx, soa, camera, cssW, cssH, arenaRadius, scale, selectedAgentId);

    // 6. Selected agent live per-term force vectors (-grad F_k)
    if (
      (opts.showForces ?? true) &&
      selectedAgentId !== null &&
      selectedAgentId >= 0 &&
      selectedAgentId < soa.count &&
      opts.breakdown
    ) {
      this.drawForceVectors(
        ctx,
        soa,
        selectedAgentId,
        opts.breakdown,
        camera,
        cssW,
        cssH,
        arenaRadius,
      );
    }

    // 7. 2D Belief-Space PiP inset (only when small-N legible and enabled)
    if ((opts.showBeliefMini ?? true) && soa.count > 0 && soa.count <= 400 && cssW >= 540 && cssH >= 360) {
      this.drawBeliefMini(ctx, soa, selectedAgentId, cssW, cssH);
    }

    ctx.restore();
  }

  dispose(): void {
    // Canvas 2D owns no external GPU allocations.
  }

  private drawGridField(
    ctx: CanvasRenderingContext2D,
    soa: WorldFrameSoA,
    camera: Camera2D,
    cssW: number,
    cssH: number,
    arenaRadius: number,
    scale: number,
  ): void {
    const grid = soa.grid!;
    const gridN = grid.gridN;
    const halfExtent = grid.halfExtent ?? Math.max(arenaRadius * 1.1, 1.0);
    const cellWorld = (2 * halfExtent) / gridN;
    const cellPx = cellWorld * scale;
    const bounds = visibleWorldBounds(camera, cssW, cssH, arenaRadius, cellWorld);

    for (let gy = 0; gy < gridN; gy++) {
      const cy = -halfExtent + (gy + 0.5) * cellWorld;
      if (cy < bounds.minY || cy > bounds.maxY) continue;
      for (let gx = 0; gx < gridN; gx++) {
        const cx = -halfExtent + (gx + 0.5) * cellWorld;
        if (cx < bounds.minX || cx > bounds.maxX) continue;
        const idx = gy * gridN + gx;
        const zx = grid.zx[idx] ?? 0;
        const zy = grid.zy[idx] ?? 0;
        const lam = grid.lambda[idx] ?? 0.6;
        const alpha = grid.alpha[idx] ?? 0;

        const [sx, sy] = worldToScreen(cx, cy, camera, cssW, cssH, arenaRadius);
        const zMag = Math.hypot(zx, zy);
        const rgb = beliefVecToRgb(zx, zy);

        // Soft terrain stubbornness base + actualized belief tint
        const stubIntensity = Math.min(1, lam / 2.5);
        const tintAlpha = Math.min(0.42, 0.06 + zMag * 0.16 + alpha * 0.24);
        ctx.fillStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${tintAlpha.toFixed(3)})`;
        ctx.fillRect(sx - cellPx * 0.5, sy - cellPx * 0.5, cellPx + 0.6, cellPx + 0.6);

        // Subtle dark overlay for stiffer stubborn terrain (higher lambda)
        if (stubIntensity > 0.35) {
          ctx.fillStyle = `rgba(2, 6, 23, ${((stubIntensity - 0.35) * 0.28).toFixed(3)})`;
          ctx.fillRect(sx - cellPx * 0.5, sy - cellPx * 0.5, cellPx + 0.6, cellPx + 0.6);
        }

        // Tiny local vector field tick when cell is large enough
        if (cellPx >= 18 && zMag > 0.04) {
          const dirScale = Math.min(cellPx * 0.36, zMag * cellPx * 0.42);
          const nx = zx / zMag;
          const ny = zy / zMag;
          ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.55)`;
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx + nx * dirScale, sy - ny * dirScale);
          ctx.stroke();
        }
      }
    }
  }

  private drawArenaRing(
    ctx: CanvasRenderingContext2D,
    camera: Camera2D,
    cssW: number,
    cssH: number,
    arenaRadius: number,
    scale: number,
  ): void {
    const [cx, cy] = worldToScreen(0, 0, camera, cssW, cssH, arenaRadius);
    const radiusPx = arenaRadius * scale;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(1, radiusPx), 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  private drawEdges(
    ctx: CanvasRenderingContext2D,
    soa: WorldFrameSoA,
    camera: Camera2D,
    cssW: number,
    cssH: number,
    arenaRadius: number,
    selectedAgentId: number | null,
  ): void {
    const src = soa.edgeSrc;
    const dst = soa.edgeDst;
    const weight = soa.edgeWeight;
    if (!src || !dst || !weight) return;

    const lod = selectEdgeLod(camera, soa.count, selectedAgentId);
    const bounds = visibleWorldBounds(camera, cssW, cssH, arenaRadius, 0.2);
    const limit = Math.min(soa.edgeCount, src.length, dst.length, weight.length);
    const xs = soa.x;
    const ys = soa.y;

    for (let e = 0; e < limit; e++) {
      const i = src[e]!;
      const j = dst[e]!;
      if (i >= soa.count || j >= soa.count) continue;
      const w = weight[e]!;
      if (w < 0.04) continue;

      const x0 = xs[i]!;
      const y0 = ys[i]!;
      const x1 = xs[j]!;
      const y1 = ys[j]!;

      const outsideX = (x0 < bounds.minX && x1 < bounds.minX) || (x0 > bounds.maxX && x1 > bounds.maxX);
      const outsideY = (y0 < bounds.minY && y1 < bounds.minY) || (y0 > bounds.maxY && y1 > bounds.maxY);
      if (outsideX || outsideY) continue;

      const isOut = selectedAgentId !== null && i === selectedAgentId;
      const isIn = selectedAgentId !== null && j === selectedAgentId;
      if (lod === "inspect" && selectedAgentId !== null && !isOut && !isIn && w < 0.25) {
        continue;
      }

      const [sx0, sy0] = worldToScreen(x0, y0, camera, cssW, cssH, arenaRadius);
      const [sx1, sy1] = worldToScreen(x1, y1, camera, cssW, cssH, arenaRadius);

      if (isOut) {
        ctx.strokeStyle = `rgba(56, 189, 248, ${(0.35 + 0.6 * Math.min(1, w)).toFixed(3)})`;
        ctx.lineWidth = 1.4 + w * 1.4;
      } else if (isIn) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${(0.35 + 0.6 * Math.min(1, w)).toFixed(3)})`;
        ctx.lineWidth = 1.4 + w * 1.4;
      } else {
        const baseAlpha = selectedAgentId !== null ? 0.12 : 0.26;
        ctx.strokeStyle = `rgba(148, 163, 184, ${(baseAlpha * Math.min(1, w)).toFixed(3)})`;
        ctx.lineWidth = 0.8 + w * 0.7;
      }

      ctx.beginPath();
      ctx.moveTo(sx0, sy0);
      ctx.lineTo(sx1, sy1);
      ctx.stroke();
    }
  }

  private drawAgents(
    ctx: CanvasRenderingContext2D,
    soa: WorldFrameSoA,
    camera: Camera2D,
    cssW: number,
    cssH: number,
    arenaRadius: number,
    scale: number,
    selectedAgentId: number | null,
  ): void {
    const n = soa.count;
    const baseR = Math.max(3.5, Math.min(13, 0.042 * scale));
    const bounds = visibleWorldBounds(camera, cssW, cssH, arenaRadius, 0.25);

    for (let i = 0; i < n; i++) {
      const wx = soa.x[i]!;
      const wy = soa.y[i]!;
      if (wx < bounds.minX || wx > bounds.maxX || wy < bounds.minY || wy > bounds.maxY) {
        continue;
      }

      const [sx, sy] = worldToScreen(wx, wy, camera, cssW, cssH, arenaRadius);
      const bx = soa.bx[i]!;
      const by = soa.by[i]!;
      const spx = soa.sx[i]!;
      const spy = soa.sy[i]!;
      const vx = soa.vx[i]!;
      const vy = soa.vy[i]!;
      const sigma2 = soa.sigma2[i]!;
      const emp = Math.max(0, Math.min(1, soa.empowerment[i]!));
      const maskGap = Math.max(0, soa.maskGap[i]!);
      const gate = Math.max(0, Math.min(1, soa.gate[i]!));

      const r = baseR * (0.9 + 0.35 * emp);

      // Empowerment soft aura
      if (emp > 0.08) {
        ctx.fillStyle = beliefVecToCss(bx, by, 0.12 + 0.18 * emp);
        ctx.beginPath();
        ctx.arc(sx, sy, r * (1.55 + 0.45 * emp), 0, Math.PI * 2);
        ctx.fill();
      }

      // Velocity direction cue
      const speed = Math.hypot(vx, vy);
      if (speed > 0.015) {
        const tailLen = Math.min(r * 2.1, speed * scale * 0.25);
        ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx + (vx / speed) * tailLen, sy - (vy / speed) * tailLen);
        ctx.stroke();
      }

      // Mask halo (enacted speech s_i ring when speech diverges from private belief b_i)
      if (maskGap > 0.05) {
        const haloAlpha = Math.min(0.95, 0.28 + maskGap * 0.9);
        ctx.strokeStyle = beliefVecToCss(spx, spy, haloAlpha);
        ctx.lineWidth = Math.min(4.2, 1.4 + maskGap * 2.5);
        ctx.beginPath();
        ctx.arc(sx, sy, r + 3.2, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Core belief disc
      ctx.fillStyle = beliefVecToCss(bx, by, 0.96);
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();

      // Certainty ring (1 / (1 + sigma2))
      const certainty = 1 / (1 + Math.max(0, sigma2) * 3.2);
      ctx.strokeStyle = `rgba(241, 245, 249, ${(0.22 + 0.72 * certainty).toFixed(3)})`;
      ctx.lineWidth = 0.9 + 1.4 * certainty;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.stroke();

      // Active sensory gate inner dot
      if (r >= 5) {
        ctx.fillStyle = `rgba(248, 250, 252, ${(0.2 + 0.7 * gate).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(1.2, r * 0.22 * (0.4 + 0.6 * gate)), 0, Math.PI * 2);
        ctx.fill();
      }

      // Selection reticle
      if (i === selectedAgentId) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sx, sy, r + 7, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  private drawForceVectors(
    ctx: CanvasRenderingContext2D,
    soa: WorldFrameSoA,
    agentId: number,
    breakdown: UiTermBreakdown,
    camera: Camera2D,
    cssW: number,
    cssH: number,
    arenaRadius: number,
  ): void {
    const [sx, sy] = worldToScreen(
      soa.x[agentId]!,
      soa.y[agentId]!,
      camera,
      cssW,
      cssH,
      arenaRadius,
    );

    for (const term of breakdown.terms) {
      if (!term.enabled || !term.spatialForce) continue;
      const [fx, fy] = term.spatialForce;
      const mag = Math.hypot(fx, fy);
      if (mag < 1e-4) continue;

      const style = PROVENANCE_STYLES[term.provenance];
      const lenPx = Math.min(72, 16 + Math.log1p(mag * 4) * 24);
      const ex = sx + (fx / mag) * lenPx;
      const ey = sy - (fy / mag) * lenPx;

      ctx.strokeStyle = style.stroke;
      ctx.fillStyle = style.stroke;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      // Arrowhead
      const ang = Math.atan2(ey - sy, ex - sx);
      const head = 6.5;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang - 0.45), ey - head * Math.sin(ang - 0.45));
      ctx.lineTo(ex - head * Math.cos(ang + 0.45), ey - head * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
    }
  }

  private drawBeliefMini(
    ctx: CanvasRenderingContext2D,
    soa: WorldFrameSoA,
    selectedAgentId: number | null,
    cssW: number,
    cssH: number,
  ): void {
    const size = 112;
    const pad = 14;
    const x0 = Math.max(pad, Math.min(cssW - size - 364, 328));
    const y0 = cssH - size - pad;
    const cx = x0 + size * 0.5;
    const cy = y0 + size * 0.5;
    const r = size * 0.42;

    ctx.save();
    ctx.fillStyle = "rgba(10, 16, 30, 0.88)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x0, y0, size, size, 10);
    ctx.fill();
    ctx.stroke();

    // Axes and unit conviction circle
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.beginPath();
    ctx.moveTo(x0 + 8, cy);
    ctx.lineTo(x0 + size - 8, cy);
    ctx.moveTo(cx, y0 + 8);
    ctx.lineTo(cx, y0 + size - 8);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, r * 0.78, 0, Math.PI * 2);
    ctx.stroke();

    for (let i = 0; i < soa.count; i++) {
      const bx = soa.bx[i]!;
      const by = soa.by[i]!;
      const px = cx + Math.max(-1.2, Math.min(1.2, bx)) * (r / 1.2);
      const py = cy - Math.max(-1.2, Math.min(1.2, by)) * (r / 1.2);

      ctx.fillStyle = beliefVecToCss(bx, by, i === selectedAgentId ? 1 : 0.78);
      ctx.beginPath();
      ctx.arc(px, py, i === selectedAgentId ? 3.8 : 2.3, 0, Math.PI * 2);
      ctx.fill();

      if (i === selectedAgentId) {
        const sxp = cx + Math.max(-1.2, Math.min(1.2, soa.sx[i]!)) * (r / 1.2);
        const syp = cy - Math.max(-1.2, Math.min(1.2, soa.sy[i]!)) * (r / 1.2);
        ctx.strokeStyle = "rgba(248, 250, 252, 0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(sxp, syp);
        ctx.stroke();
      }
    }

    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 9px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
    ctx.fillText("BELIEF (b, s)", x0 + 8, y0 + 13);
    ctx.restore();
  }
}
