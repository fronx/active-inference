import { useCallback, useEffect, useRef } from "react";
import type {
  HighlightTerm,
  RealmParams,
  RealmSnapshot,
  TransparencyLayer,
} from "../engine/types";

export type SelectedEntity =
  | { kind: "whole" }
  | { kind: "unit"; id: number }
  | { kind: "agent"; id: number }
  | null;

interface Props {
  snapshot: RealmSnapshot;
  params: RealmParams;
  selected: SelectedEntity;
  hasRightPanel: boolean;
  layer: TransparencyLayer;
  highlightTerm: HighlightTerm;
  onSelect: (entity: SelectedEntity) => void;
  onMoveBeacon: (x: number, y: number) => void;
  onDragBeaconState?: (dragging: boolean) => void;
  /** Registers zero-React imperative 60fps draw callback for the main rAF loop */
  registerDraw?: (fn: ((snap: RealmSnapshot, p: RealmParams) => void) | null) => void;
}

/** Map epistemic scalar in [-1, +1] to cyan (external reality) <-> slate (neutral) <-> rose-crimson (spirit). */
function beliefColor(val: number, alpha = 1): string {
  const t = Math.max(-1, Math.min(1, val));
  let r: number;
  let g: number;
  let b: number;
  if (t < 0) {
    // Neutral #94a3b8 -> Reality cyan #22d3ee
    const u = -t;
    r = Math.round(148 + (34 - 148) * u);
    g = Math.round(163 + (211 - 163) * u);
    b = Math.round(184 + (238 - 184) * u);
  } else {
    // Neutral #94a3b8 -> Spirit crimson-rose #f43f5e
    const u = t;
    r = Math.round(148 + (244 - 148) * u);
    g = Math.round(163 + (63 - 163) * u);
    b = Math.round(184 + (94 - 184) * u);
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

interface Viewport {
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
}

function getViewport(
  w: number,
  h: number,
  hasRightPanel: boolean,
  layer: TransparencyLayer,
): Viewport {
  // World box: x in [-1, 1], y in [-0.62, 0.62]
  const padLeft = w > 960 ? 336 : 24;
  const padRight = hasRightPanel && w > 1060 ? (layer >= 1 ? 364 : 296) : 28;
  const padTop = layer >= 1 ? 104 : 80;
  const padBottom = 88;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const scale = Math.min(usableW / 2.08, usableH / 1.26);
  const cx = padLeft + usableW / 2;
  const cy = padTop + usableH / 2;
  return { w, h, cx, cy, scale };
}

function drawForceArrow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  fx: number,
  fy: number,
  pxPerUnit: number,
  maxLen: number,
  color: string,
  lineWidth: number,
  alpha: number,
): boolean {
  const mag = Math.hypot(fx, fy);
  if (mag < 0.015) return false;
  // Soft saturating length preserves direction & relative ordering without shooting off-screen
  const rawLen = mag * pxPerUnit;
  const len = Math.min(maxLen, rawLen / (1 + rawLen / (maxLen * 1.45)));
  if (len < 4.5) return false;

  const ux = fx / mag;
  const uy = fy / mag;
  const ex = x + ux * len;
  const ey = y + uy * len;
  const headLen = Math.min(8, Math.max(4.5, len * 0.28));
  const headW = headLen * 0.56;

  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";

  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(ex - ux * headLen * 0.65, ey - uy * headLen * 0.65);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - ux * headLen - uy * headW, ey - uy * headLen + ux * headW);
  ctx.lineTo(ex - ux * headLen + uy * headW, ey - uy * headLen - ux * headW);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  return true;
}

function drawCanvasBadge(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  borderColor: string,
  textColor: string,
): void {
  ctx.save();
  ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
  const tw = ctx.measureText(text).width + 10;
  const th = 16;
  ctx.fillStyle = "rgba(6, 10, 20, 0.88)";
  ctx.beginPath();
  ctx.roundRect(x - tw / 2, y - th / 2, tw, th, 8);
  ctx.fill();
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = textColor;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y + 0.5);
  ctx.restore();
}

function toScreen(wx: number, wy: number, vp: Viewport): [number, number] {
  return [vp.cx + wx * vp.scale, vp.cy + wy * vp.scale];
}

function toWorld(sx: number, sy: number, vp: Viewport): [number, number] {
  return [(sx - vp.cx) / vp.scale, (sy - vp.cy) / vp.scale];
}

export function RealmCanvas({
  snapshot,
  params,
  selected,
  hasRightPanel,
  layer,
  highlightTerm,
  onSelect,
  onMoveBeacon,
  onDragBeaconState,
  registerDraw,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingBeaconRef = useRef(false);
  const vpRef = useRef<Viewport>({ w: 1200, h: 760, cx: 600, cy: 380, scale: 420 });
  const sizeRef = useRef<{ w: number; h: number }>({ w: 1200, h: 760 });
  const latestSnapRef = useRef<RealmSnapshot>(snapshot);
  const uiStateRef = useRef({ selected, hasRightPanel, layer, highlightTerm });
  const bgCacheRef = useRef<{
    canvas: HTMLCanvasElement;
    key: string;
  } | null>(null);

  uiStateRef.current = { selected, hasRightPanel, layer, highlightTerm };

  // Track canvas CSS size cleanly via ResizeObserver (ZERO per-frame getBoundingClientRect reflows!)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const syncSize = () => {
      const w = Math.max(1, Math.round(canvas.clientWidth));
      const h = Math.max(1, Math.round(canvas.clientHeight));
      sizeRef.current = { w, h };
    };
    syncSize();
    const ro = new ResizeObserver(syncSize);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  const drawFrame = useCallback((snap: RealmSnapshot, curParams: RealmParams) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    latestSnapRef.current = snap;
    const {
      selected: curSelected,
      hasRightPanel: curHasRight,
      layer: curLayer,
      highlightTerm: curHighlight,
    } = uiStateRef.current;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = sizeRef.current.w;
    const ch = sizeRef.current.h;
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const vp = getViewport(cw, ch, curHasRight, curLayer);
    vpRef.current = vp;

    // 1. Cached Obsidian Backdrop + Spatial Depth Dots (rebuilt ONLY on resize/panel/layer change!)
    const bgKey = `${cw}x${ch}@${dpr}:${curHasRight ? 1 : 0}:${curLayer}`;
    if (!bgCacheRef.current || bgCacheRef.current.key !== bgKey) {
      const off = bgCacheRef.current?.canvas ?? document.createElement("canvas");
      off.width = targetW;
      off.height = targetH;
      const bctx = off.getContext("2d", { alpha: false });
      if (bctx) {
        bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const bg = bctx.createRadialGradient(vp.cx, vp.cy - 40, 20, vp.cx, vp.cy, Math.max(cw, ch) * 0.72);
        bg.addColorStop(0, "#0f1729");
        bg.addColorStop(0.55, "#090d16");
        bg.addColorStop(1, "#05070d");
        bctx.fillStyle = bg;
        bctx.fillRect(0, 0, cw, ch);

        bctx.fillStyle = "rgba(148, 163, 184, 0.08)";
        const gridStep = 44;
        for (let gx = vp.cx % gridStep; gx < cw; gx += gridStep) {
          for (let gy = vp.cy % gridStep; gy < ch; gy += gridStep) {
            bctx.fillRect(gx, gy, 1.2, 1.2);
          }
        }
      }
      bgCacheRef.current = { canvas: off, key: bgKey };
    }

    // Blit cached backdrop in 1 GPU copy (0 gradient allocs, 0 dot loops!)
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(bgCacheRef.current.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const params = curParams;
    const snapshot = snap;
    const selected = curSelected;
    const layer = curLayer;
    const highlightTerm = curHighlight;

    const spiritVis = Math.max(0, Math.min(1, params.normativeSpirit));
    const tribeVis = Math.max(0, Math.min(1, snapshot.whole.polarization * (1 - spiritVis * 1.1)));
    const unitVis = Math.max(spiritVis, params.unitSpecialization * 0.9, tribeVis * 0.65);
    const { whole, units, agents, beacon } = snapshot;

    // 1B. Soft Bipolar Tribal Echo-Chamber Camps (purely emergent from polarization & fades out into Cult!)
    if (tribeVis > 0.14) {
      const tribeLit = highlightTerm === "tribe";
      const [rx, ry] = toScreen(units[0].x, units[0].y, vp);
      const [bx, by] = toScreen(units[2].x, units[2].y, vp);
      const campR = 0.29 * vp.scale;

      const drawCamp = (cx: number, cy: number, rgb: string, title: string) => {
        ctx.save();
        const g = ctx.createRadialGradient(cx, cy, 8, cx, cy, campR);
        g.addColorStop(0, `rgba(${rgb}, ${(tribeLit ? 0.24 : 0.14) * tribeVis})`);
        g.addColorStop(1, `rgba(${rgb}, 0)`);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(cx, cy, campR, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash(tribeLit ? [] : [5, 5]);
        ctx.strokeStyle = `rgba(${rgb}, ${(tribeLit ? 0.85 : 0.42) * tribeVis})`;
        ctx.lineWidth = tribeLit ? 2.2 : 1.2;
        ctx.beginPath();
        ctx.arc(cx, cy, campR * 0.88, 0, Math.PI * 2);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${rgb}, ${Math.min(0.95, 0.72 * tribeVis + (tribeLit ? 0.25 : 0))})`;
        ctx.textAlign = "center";
        ctx.fillText(title, cx, cy + campR * 0.88 + 15);
        ctx.restore();
      };

      drawCamp(rx, ry, "244, 63, 94", "RED TRIBE · ECHO CAMP");
      drawCamp(bx, by, "34, 211, 238", "BLUE TRIBE · ECHO CAMP");

      // Center double-well ridge zone indicator for Bridge Cell moderates
      const [mx, my] = toScreen(0, 0.12, vp);
      ctx.save();
      ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = `rgba(192, 132, 252, ${0.65 * tribeVis})`;
      ctx.textAlign = "center";
      ctx.fillText("DOUBLE-WELL RIDGE · BRIDGERS", mx, my + 0.26 * vp.scale);
      ctx.restore();
    }

    // 2. Collective Membrane Boundary (proportional to normativeSpirit & policing, riding with live Whole frame!)
    if (spiritVis > 0.18 && (params.policing > 0.08 || params.exclusivity > 0.08)) {
      const memLit = highlightTerm === "membrane";
      const memAlpha = spiritVis * (0.16 + 0.50 * Math.max(params.policing, params.exclusivity));
      const [mcx, mcy] = toScreen(whole.x, whole.y + 0.43, vp);
      const rx = 0.80 * vp.scale;
      const ry = 0.50 * vp.scale;

      ctx.save();
      ctx.beginPath();
      ctx.ellipse(mcx, mcy, rx, ry, 0, 0, Math.PI * 2);
      const polGlow = Math.min(1, whole.meanPolicing * 1.4);
      ctx.fillStyle = memLit
        ? "rgba(167, 139, 250, 0.09)"
        : `rgba(244, 63, 94, ${(0.03 + 0.04 * polGlow) * spiritVis})`;
      ctx.fill();
      ctx.setLineDash(memLit ? [] : [7, 6]);
      ctx.lineWidth = memLit ? 3.2 : 1.4 + polGlow * 2.0;
      ctx.strokeStyle = memLit
        ? "rgba(196, 181, 253, 0.95)"
        : polGlow > 0.15
          ? `rgba(245, 158, 11, ${Math.min(0.85, memAlpha + polGlow * 0.4)})`
          : `rgba(148, 163, 184, ${memAlpha * 0.65})`;
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = memLit ? "#ddd6fe" : `rgba(148, 163, 184, ${memAlpha * 0.9})`;
      ctx.textAlign = "center";
      ctx.fillText("COLLECTIVE MEMBRANE", mcx, mcy + ry + 15);
      ctx.restore();
    }

    // 3. Interactive Reality Beacon OR Real Autonomous Hunting Predator!
    if (beacon.active) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const br = beacon.radius * vp.scale;
      const isPred = beacon.mode === "predator";

      if (isPred) {
        const sr = beacon.strikeRadius * vp.scale;
        const flash = beacon.attackFlash;

        // Outer sensory detection radius (amber-orange dashed)
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, `rgba(244, 63, 94, ${0.26 + 0.24 * flash})`);
        grad.addColorStop(0.45, "rgba(249, 115, 22, 0.11)");
        grad.addColorStop(1, "rgba(249, 115, 22, 0.0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = "rgba(251, 146, 60, 0.42)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.stroke();

        // Inner LETHAL STRIKE ZONE ring (flares bright crimson on contact!)
        ctx.setLineDash([]);
        ctx.strokeStyle = `rgba(244, 63, 94, ${0.58 + 0.42 * flash})`;
        ctx.lineWidth = 1.4 + 2.2 * flash;
        ctx.beginPath();
        ctx.arc(bx, by, sr, 0, Math.PI * 2);
        ctx.stroke();

        // Target lock reticle line to current prey
        if (beacon.hunting && beacon.targetId >= 0 && agents[beacon.targetId]?.alive) {
          const tgt = agents[beacon.targetId];
          const [tx, ty] = toScreen(tgt.x, tgt.y, vp);
          ctx.setLineDash([3, 4]);
          ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(tx, ty);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Sharp Falcon / Predator chevron pointing strictly along live velocity (vx, vy)
        const pAng = Math.hypot(beacon.vx, beacon.vy) > 0.02 ? Math.atan2(beacon.vy, beacon.vx) : 0;
        ctx.save();
        ctx.translate(bx, by);
        ctx.rotate(pAng);
        ctx.beginPath();
        ctx.moveTo(14, 0);
        ctx.lineTo(-9, -9.5);
        ctx.lineTo(-3.5, 0);
        ctx.lineTo(-9, 9.5);
        ctx.closePath();
        ctx.fillStyle = flash > 0.2 ? "#fda4af" : "#f43f5e";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();

        ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = flash > 0.2 ? "#fda4af" : "#fb923c";
        ctx.textAlign = "center";
        ctx.fillText(
          beacon.hunting ? "PREDATOR · HUNTING (DRAG)" : "PREDATOR · HOLD (DRAG)",
          bx,
          by - 16,
        );
        ctx.restore();
      } else {
        const rgb = "34, 211, 238";
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, `rgba(${rgb}, 0.28)`);
        grad.addColorStop(0.65, `rgba(${rgb}, 0.09)`);
        grad.addColorStop(1, `rgba(${rgb}, 0.0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = `rgba(${rgb}, 0.55)`;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = `rgba(${rgb}, 0.95)`;
        ctx.beginPath();
        ctx.arc(bx, by, 8, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.8;
        ctx.stroke();

        ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${rgb}, 0.95)`;
        ctx.textAlign = "center";
        ctx.fillText("REALITY · DRAG", bx, by - 14);
        ctx.restore();
      }
    }

    // 4. Local Topological Neighbor Filaments (Murmuration, Millipus & Free-Flying Schismed Units!)
    const isErrorLayer = layer === 2;
    const flockLineBase = Math.max(0.06, 1 - spiritVis * 0.9);
    const errorCallouts: Array<{ x: number; y: number; xi: number; label: string; color: string }> = [];

    for (const a of agents) {
      const isFree = a.standing < 0.25 || units[a.unitId].standing < 0.25;
      const lineAlpha = isFree ? 0.24 : 0.16 * flockLineBase;
      if (!isErrorLayer && lineAlpha < 0.03) continue;

      const [ax, ay] = toScreen(a.x, a.y, vp);
      for (const j of a.neighbors) {
        if (j <= a.id) continue; // draw undirected once
        const b = agents[j];
        const [bx, by] = toScreen(b.x, b.y, vp);

        if (isErrorLayer) {
          // Layer 2: Predictive Silence on calm edges, luminous Precision x Surprise on mismatched neighbors!
          const headingErr = Math.hypot(a.vx - b.vx, a.vy - b.vy);
          const beliefErr = Math.abs(a.belief - b.belief);
          const xiEdge = (headingErr * 2.4 + beliefErr * 1.1) * (0.35 + params.socialAlignment);
          const intensity = Math.min(1, xiEdge / 1.45);
          if (intensity < 0.08 && lineAlpha < 0.04) continue;
          ctx.save();
          ctx.strokeStyle =
            intensity > 0.35
              ? `rgba(56, 189, 248, ${0.14 + 0.80 * intensity})`
              : `rgba(148, 163, 184, ${0.05 + 0.16 * intensity})`;
          ctx.lineWidth = 0.7 + 2.6 * intensity;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
          ctx.restore();
          if (intensity > 0.58) {
            errorCallouts.push({
              x: (ax + bx) * 0.5,
              y: (ay + by) * 0.5,
              xi: xiEdge,
              label: `ξ ${xiEdge.toFixed(1)}`,
              color: "#38bdf8",
            });
          }
        } else {
          ctx.strokeStyle = beliefColor(0.5 * (a.belief + b.belief), lineAlpha);
          ctx.lineWidth = 1.0;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }
    }

    // 5. Hierarchical Tree Branches (Whole -> Inner Units -> Individuals) — driven strictly by w_i and W_u!
    const [wx, wy] = toScreen(whole.x, whole.y, vp);
    const selAgent = selected?.kind === "agent" ? snapshot.agents[selected.id] : null;

    if (spiritVis > 0.08) {
      for (const unit of units) {
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const Wu = unit.standing;
        const severed = Wu < 0.28;
        const unitErr = Math.abs(unit.consensus - whole.consensus);
        const unitXi = unitErr * Wu * Wu * (2.5 * spiritVis);
        const isSpiritHighlight =
          highlightTerm === "spirit" && selAgent !== null && selAgent.unitId === unit.id;

        // Whole -> Unit trunk branch
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(wx, wy + 18);
        const midY = (wy + uy) * 0.5;
        ctx.bezierCurveTo(wx, midY, ux, midY, ux, uy - 16);
        if (isSpiritHighlight) {
          // 2-pass luminous glow stroke (zero Skia offscreen shadowBlur!)
          ctx.strokeStyle = "rgba(244, 63, 94, 0.28)";
          ctx.lineWidth = 10;
          ctx.stroke();
          ctx.strokeStyle = "rgba(251, 113, 133, 0.98)";
          ctx.lineWidth = 4.2;
        } else if (severed) {
          ctx.setLineDash([4, 6]);
          ctx.strokeStyle = `rgba(148, 163, 184, ${(isErrorLayer ? 0.12 : 0.14) * spiritVis})`;
          ctx.lineWidth = 1.1;
        } else if (isErrorLayer) {
          // Layer 2: Precision = lineWidth (W_u^2), Surprise = 2-pass glow!
          const intensity = Math.min(1, unitXi / 1.1);
          const baseW = 1.0 + 3.6 * Wu * Wu * spiritVis;
          if (intensity > 0.35) {
            ctx.strokeStyle = `rgba(244, 63, 94, ${0.24 * intensity})`;
            ctx.lineWidth = baseW + 6 * intensity;
            ctx.stroke();
          }
          ctx.strokeStyle =
            intensity > 0.22
              ? `rgba(251, 113, 133, ${0.22 + 0.76 * intensity})`
              : `rgba(148, 163, 184, ${0.11 + 0.14 * Wu})`;
          ctx.lineWidth = baseW;
        } else {
          ctx.strokeStyle = beliefColor(unit.consensus, (0.18 + 0.62 * Wu) * spiritVis);
          ctx.lineWidth = 1.2 + 3.2 * Wu * spiritVis;
        }
        ctx.stroke();
        ctx.restore();

        if (isErrorLayer && !severed && unitXi > 0.32) {
          errorCallouts.push({
            x: (wx + ux) * 0.5,
            y: midY,
            xi: unitXi,
            label: `ξ_W ${unitXi.toFixed(1)}`,
            color: "#fb7185",
          });
        }
      }
    }

    if (unitVis > 0.12) {
      for (const a of agents) {
        if (!a.alive) continue;
        const unit = units[a.unitId];
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const [ax, ay] = toScreen(a.x, a.y, vp);
        const w = a.standing;
        const severed = w < 0.25;
        const isSelA = selAgent !== null && selAgent.id === a.id;
        const isUnitHighlight = isSelA && (highlightTerm === "unit" || highlightTerm === "membrane");
        const isSpiritHighlight = isSelA && highlightTerm === "spirit";

        const xiBranch = Math.max(a.decomp.xiUnit, a.decomp.xiMask * 0.55, a.decomp.xiWhole * 0.75);
        const errIntensity = Math.min(1, xiBranch / 4.2);

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(ux, uy + 10);
        const midY = uy + (ay - uy) * 0.52;
        ctx.bezierCurveTo(ux, midY, ax, midY, ax, ay - 10);
        if (isUnitHighlight || isSpiritHighlight) {
          const hColor =
            highlightTerm === "membrane"
              ? "#c4b5fd"
              : highlightTerm === "spirit"
                ? "#fb7185"
                : "#34d399";
          ctx.strokeStyle = hColor;
          ctx.globalAlpha = 0.26;
          ctx.lineWidth = 9;
          ctx.stroke();
          ctx.globalAlpha = 1;
          ctx.lineWidth = 3.4;
        } else if (severed) {
          ctx.setLineDash([3, 6]);
          ctx.strokeStyle = `rgba(148, 163, 184, ${(isErrorLayer ? 0.11 : 0.14) * unitVis})`;
          ctx.lineWidth = 0.9;
        } else if (isErrorLayer) {
          // Precision pipe: width scales with w^2 precision; calm channels fade to predictive silence!
          const precW = 0.75 + 2.8 * w * w * unitVis;
          const pipeW = precW + errIntensity * 1.4;
          if (errIntensity > 0.18) {
            ctx.strokeStyle =
              a.maskGap > 0.20
                ? `rgba(168, 85, 247, ${0.24 * errIntensity})`
                : `rgba(52, 211, 153, ${0.24 * errIntensity})`;
            ctx.lineWidth = pipeW + 5.5 * errIntensity;
            ctx.stroke();
            ctx.strokeStyle =
              a.maskGap > 0.20
                ? `rgba(192, 132, 252, ${0.32 + 0.66 * errIntensity})`
                : `rgba(52, 211, 153, ${0.26 + 0.70 * errIntensity})`;
            ctx.lineWidth = pipeW;
          } else {
            ctx.strokeStyle = `rgba(148, 163, 184, ${0.09 + 0.10 * w})`;
            ctx.lineWidth = pipeW;
          }
        } else {
          const alpha = (0.14 + 0.48 * w) * unitVis;
          ctx.strokeStyle =
            a.maskGap > 0.22
              ? `rgba(167, 139, 250, ${Math.min(0.85, alpha + 0.25)})`
              : beliefColor(a.expression, alpha);
          ctx.lineWidth = 0.8 + 1.8 * w * unitVis;
        }
        ctx.stroke();
        ctx.restore();

        // Layer 2: collect surprise callouts on blazing branches
        if (isErrorLayer) {
          if (!severed && (xiBranch > 0.85 || (isSelA && xiBranch > 0.18))) {
            errorCallouts.push({
              x: ux + (ax - ux) * 0.56,
              y: uy + (ay - uy) * 0.56,
              xi: xiBranch + (isSelA ? 10 : 0),
              label: `ξ ${xiBranch.toFixed(1)}`,
              color: a.maskGap > 0.2 ? "#d8b4fe" : "#6ee7b7",
            });
          }
        }
      }
    }

    // Layer 2: external Reality / Predator sensory error pipes (works in Murmuration AND Tree!)
    if (isErrorLayer) {
      for (const a of agents) {
        if (a.decomp.xiExt <= 0.65) continue;
        const [ax, ay] = toScreen(a.x, a.y, vp);
        const isSelA = selAgent !== null && selAgent.id === a.id;
        const [srcX, srcY] = beacon.active
          ? toScreen(beacon.x, beacon.y, vp)
          : [ax - 44, ay + 18];
        const extInt = Math.min(1, a.decomp.xiExt / 9.0);
        ctx.save();
        ctx.strokeStyle = `rgba(34, 211, 238, ${0.28 + 0.68 * extInt})`;
        ctx.lineWidth = 1.2 + 2.4 * extInt;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(srcX, srcY);
        ctx.lineTo(ax, ay);
        ctx.stroke();
        ctx.restore();

        const dxExt = srcX - ax;
        const dyExt = srcY - ay;
        const distExt = Math.hypot(dxExt, dyExt);
        const badgeX = distExt < 68 ? Math.max(srcX, ax) + 12 : (srcX + ax) * 0.5;
        const badgeY = distExt < 68 ? Math.max(srcY, ay) + 34 : (srcY + ay) * 0.5 + 16;

        errorCallouts.push({
          x: badgeX,
          y: badgeY,
          xi: a.decomp.xiExt + (isSelA ? 10 : 0),
          label: `ξ_ext ${a.decomp.xiExt.toFixed(1)}`,
          color: "#67e8f9",
        });
      }
    }

    // 6. Real Kinetic Motion Trails (bucketed into 3 clean polylines -> 5x fewer Canvas2D draw calls!)
    for (const a of agents) {
      if (!a.alive) continue;
      const speed = Math.hypot(a.vx, a.vy);
      const tLen = a.trail.length;
      if (speed < 0.045 || tLen < 2) continue;
      const spScale = Math.min(1, speed * 3.5);
      const buckets = 3;
      for (let b = 0; b < buckets; b++) {
        const startIdx = Math.floor((b * (tLen - 1)) / buckets);
        const endIdx = Math.floor(((b + 1) * (tLen - 1)) / buckets);
        if (endIdx <= startIdx) continue;
        const frac = (b + 1) / buckets;
        ctx.strokeStyle = beliefColor(a.belief, frac * 0.34 * spScale);
        ctx.lineWidth = 0.9 + frac * 1.6;
        ctx.beginPath();
        const [x0, y0] = toScreen(a.trail[startIdx].x, a.trail[startIdx].y, vp);
        ctx.moveTo(x0, y0);
        for (let k = startIdx + 1; k <= endIdx; k++) {
          const [xk, yk] = toScreen(a.trail[k].x, a.trail[k].y, vp);
          ctx.lineTo(xk, yk);
        }
        ctx.stroke();
      }
    }

    // 7. Inner Unit Nodes (Tier 1)
    if (unitVis > 0.14) {
      for (const unit of units) {
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const isSel = selected?.kind === "unit" && selected.id === unit.id;
        const r = isSel ? 18 : 15;

        ctx.save();
        ctx.globalAlpha = Math.min(1, unitVis * 1.15);

        // Unit policing amber glow
        if (unit.policing > 0.12) {
          const pg = ctx.createRadialGradient(ux, uy, r, ux, uy, r + 14 + unit.policing * 10);
          pg.addColorStop(0, `rgba(245, 158, 11, ${Math.min(0.45, unit.policing * 0.35)})`);
          pg.addColorStop(1, "rgba(245, 158, 11, 0)");
          ctx.fillStyle = pg;
          ctx.beginPath();
          ctx.arc(ux, uy, r + 22, 0, Math.PI * 2);
          ctx.fill();
        }

        // Core disc
        ctx.fillStyle = "#0b1120";
        ctx.beginPath();
        ctx.arc(ux, uy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = beliefColor(unit.meanBelief, 0.28);
        ctx.fill();

        // Left arc: Unit's alignment with Whole (coral-rose)
        ctx.lineWidth = 3.0;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.55, Math.PI * 1.45);
        ctx.stroke();
        ctx.strokeStyle = "#fb7185";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.55, Math.PI * 0.55 + Math.PI * 0.90 * unit.alignWhole);
        ctx.stroke();

        // Right arc: Unit internal cohesion (emerald)
        ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, -Math.PI * 0.45, Math.PI * 0.45);
        ctx.stroke();
        ctx.strokeStyle = "#34d399";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.45 - Math.PI * 0.90 * unit.cohesion, Math.PI * 0.45);
        ctx.stroke();

        // Selection ring
        if (isSel) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(ux, uy, r + 7, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Unit label & compact alignment pill cleanly above node (zero overlap with circle!)
        const displayName =
          tribeVis > 0.35
            ? unit.id === 0
              ? "Red Tribe"
              : unit.id === 2
                ? "Blue Tribe"
                : "Bridge / Moderates"
            : params.unitSpecialization > 0.45
              ? unit.roleLabel
              : unit.name;
        const metricText =
          unit.standing < 0.25
            ? `SCHISM · U ${Math.round(unit.cohesion * 100)}%`
            : `W ${Math.round(unit.alignWhole * 100)}% · U ${Math.round(unit.cohesion * 100)}%`;

        ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#f1f5f9";
        ctx.textAlign = "center";
        ctx.fillText(displayName, ux, uy - r - 23);

        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
        const tw = ctx.measureText(metricText).width + 10;
        ctx.fillStyle = "rgba(7, 11, 20, 0.85)";
        ctx.beginPath();
        ctx.roundRect(ux - tw / 2, uy - r - 19, tw, 14, 7);
        ctx.fill();
        ctx.strokeStyle = unit.standing < 0.25 ? "rgba(34, 211, 238, 0.45)" : "rgba(148, 163, 184, 0.22)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.fillStyle = unit.standing < 0.25 ? "#67e8f9" : "#cbd5e1";
        ctx.fillText(metricText, ux, uy - r - 9);
        ctx.restore();
      }
    }

    // 8. Crown / Whole Node (Tier 2 — fades in with normativeSpirit!)
    if (spiritVis > 0.14) {
      const isSel = selected?.kind === "whole";
      const cr = isSel ? 23 : 20;
      ctx.save();
      ctx.globalAlpha = Math.min(1, spiritVis * 1.15);

      const halo = ctx.createRadialGradient(wx, wy, 4, wx, wy, cr + 26);
      halo.addColorStop(0, beliefColor(whole.consensus, 0.36));
      halo.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(wx, wy, cr + 26, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#0b1120";
      ctx.beginPath();
      ctx.arc(wx, wy, cr, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = beliefColor(whole.consensus, 0.95);
      ctx.lineWidth = 2.6;
      ctx.stroke();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(wx, wy, cr + 5, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.font = "700 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "center";
      ctx.fillText("THE WHOLE", wx, wy - cr - 8);

      ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(`H ${Math.round(whole.hierarchyIndex * 100)}%`, wx, wy + 3.5);
      ctx.restore();
    }

    // 9. Individual Nodes (24 living agents + fallen casualties) with Dual Alignment Arcs + Private Core / Public Mask!
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      const isSel = selected?.kind === "agent" && selected.id === a.id;

      // Eliminated / captured casualty rendering (fractured hollow ghost ring)
      if (!a.alive) {
        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 1.3;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(ax, ay, 7.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(244, 63, 94, 0.55)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax - 3.5, ay - 3.5);
        ctx.lineTo(ax + 3.5, ay + 3.5);
        ctx.moveTo(ax + 3.5, ay - 3.5);
        ctx.lineTo(ax - 3.5, ay + 3.5);
        ctx.stroke();
        ctx.restore();
        continue;
      }

      const isFocal = a.id === params.focalNodeId;
      const speed = Math.hypot(a.vx, a.vy);
      const isFlying = speed > 0.11;

      // Active Predator strike distress flare + integrity arc!
      if (a.underAttack || a.integrity < 0.96) {
        ctx.save();
        ctx.strokeStyle = a.underAttack ? "rgba(244, 63, 94, 0.95)" : "rgba(251, 146, 60, 0.72)";
        ctx.lineWidth = a.underAttack ? 2.6 : 1.8;
        ctx.beginPath();
        ctx.arc(ax, ay, 17, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * a.integrity);
        ctx.stroke();
        ctx.restore();
      }

      // Active policing amber halo (strictly 0 when not policing!)
      if (a.policing > 0.12) {
        const pr = 14 + a.policing * 10;
        const pg = ctx.createRadialGradient(ax, ay, 5, ax, ay, pr);
        pg.addColorStop(0, `rgba(245, 158, 11, ${Math.min(0.55, a.policing * 0.42)})`);
        pg.addColorStop(1, "rgba(245, 158, 11, 0)");
        ctx.fillStyle = pg;
        ctx.beginPath();
        ctx.arc(ax, ay, pr, 0, Math.PI * 2);
        ctx.fill();
      }

      // PIMO violet strain aura when private self diverges sharply from public mask
      if (a.maskGap > 0.20) {
        const mr = 16 + a.maskGap * 12;
        const mg = ctx.createRadialGradient(ax, ay, 5, ax, ay, mr);
        mg.addColorStop(0, `rgba(167, 139, 250, ${Math.min(0.55, a.maskGap * 0.75)})`);
        mg.addColorStop(1, "rgba(167, 139, 250, 0)");
        ctx.fillStyle = mg;
        ctx.beginPath();
        ctx.arc(ax, ay, mr, 0, Math.PI * 2);
        ctx.fill();
      }

      // Direct sensory flash ring when sensing Predator/Reality Beacon
      if (a.sensorySignal > 0.15) {
        ctx.strokeStyle = `rgba(34, 211, 238, ${a.sensorySignal * 0.75})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(ax, ay, 14 + a.sensorySignal * 5, 0, Math.PI * 2);
        ctx.stroke();
      }

      const r = isSel ? 10.5 : isFocal ? 9.5 : 8.2;

      // DUAL ALIGNMENT ARCS around every individual node:
      // Left semicircle = Alignment with THE WHOLE (coral #fb7185)
      // Right semicircle = Alignment with INNER UNIT (emerald #34d399)
      const arcR = r + 4.2;
      ctx.lineWidth = isSel || isFocal ? 2.6 : 2.1;
      // Subtle empty track
      ctx.strokeStyle = "rgba(148, 163, 184, 0.15)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, 0, Math.PI * 2);
      ctx.stroke();

      // Left arc (Whole alignment: 95° -> 265°)
      const leftSpan = Math.PI * 0.88 * a.alignWhole;
      ctx.strokeStyle = "rgba(251, 113, 133, 0.92)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, Math.PI * 0.56, Math.PI * 0.56 + leftSpan);
      ctx.stroke();

      // Right arc (Inner Unit alignment: +85° upward toward -85°)
      const rightSpan = Math.PI * 0.88 * a.alignUnit;
      ctx.strokeStyle = "rgba(52, 211, 153, 0.92)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, Math.PI * 0.44 - rightSpan, Math.PI * 0.44);
      ctx.stroke();

      if (isFlying) {
        // Real directional bird/agent wing pointing strictly along velocity vector (vx, vy)
        const ang = Math.atan2(a.vy, a.vx);
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(ang);
        ctx.beginPath();
        ctx.moveTo(r + 2.5, 0);
        ctx.lineTo(-r * 0.85, -r * 0.72);
        ctx.lineTo(-r * 0.35, 0);
        ctx.lineTo(-r * 0.85, r * 0.72);
        ctx.closePath();
        ctx.fillStyle = beliefColor(a.belief, 0.95);
        ctx.fill();
        ctx.strokeStyle = beliefColor(a.expression, 0.95);
        ctx.lineWidth = a.maskGap > 0.18 ? 2.2 : 1.2;
        ctx.stroke();
        ctx.restore();
      } else {
        // Settled/tethered node: Inner disc = Private Belief b_i, Outer shell = Public Mask s_i
        ctx.fillStyle = beliefColor(a.belief, 0.96);
        ctx.beginPath();
        ctx.arc(ax, ay, r - 1.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = beliefColor(a.expression, 0.98);
        ctx.lineWidth = a.maskGap > 0.18 ? 3.4 : 2.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(ax, ay, arcR + 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Crisp inline callout ONLY when PIMO, Excommunicated, or Selected (zero label soup!)
      if (isSel || isFocal || a.maskGap > 0.24 || a.standing < 0.20) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        if (a.standing < 0.20) {
          ctx.fillStyle = "#22d3ee";
          ctx.fillText("OUT · FREE", ax, ay + arcR + 12);
        } else if (a.maskGap > 0.24) {
          ctx.fillStyle = "#c4b5fd";
          ctx.fillText("PIMO MASK", ax, ay + arcR + 12);
        } else if (isSel) {
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(a.label, ax, ay + arcR + 12);
        }
      }
    }

    // 10. LAYER 1 X-RAY: Spatial Kinetic Force Vectors & Epistemic Tug-of-War Arrows
    if (layer === 1) {
      for (const a of agents) {
        if (!a.alive) continue;
        const [ax, ay] = toScreen(a.x, a.y, vp);
        const isSel = selected?.kind === "agent" && selected.id === a.id;
        const d = a.decomp;
        const scalePx = isSel ? 76 : 44;
        const maxLen = isSel ? 68 : 34;
        const lw = isSel ? 2.2 : 1.35;
        const alpha = isSel ? 0.96 : 0.60;

        // Spatial active-inference forces (dv/dt = -grad_v F_kin)
        drawForceArrow(ctx, ax, ay, d.kinAlign.x, d.kinAlign.y, scalePx, maxLen, "#34d399", lw, alpha);
        drawForceArrow(ctx, ax, ay, d.kinCoh.x, d.kinCoh.y, scalePx * 1.1, maxLen, "#818cf8", lw, alpha);
        drawForceArrow(ctx, ax, ay, d.kinSep.x, d.kinSep.y, scalePx * 1.1, maxLen, "#fbbf24", lw, alpha);
        drawForceArrow(ctx, ax, ay, d.kinMorph.x, d.kinMorph.y, scalePx * 0.85, maxLen, "#fb7185", lw, alpha);
        drawForceArrow(ctx, ax, ay, d.kinBeacon.x, d.kinBeacon.y, scalePx * 0.7, maxLen + 10, "#22d3ee", lw + 0.3, Math.min(1, alpha + 0.15));

        // On settled tree nodes (or selected agent), also expose horizontal epistemic pull (-dF/db: Reality left vs Spirit right)
        const kinMag = Math.hypot(d.kinAlign.x, d.kinAlign.y) + Math.hypot(d.kinBeacon.x, d.kinBeacon.y);
        if ((isSel || a.maskGap > 0.2 || a.sensorySignal > 0.2) && (spiritVis > 0.3 || kinMag < 0.08)) {
          const leftPull = Math.min(0, d.fExt) + Math.min(0, d.fSelf);
          const rightPull = Math.max(0, d.fUnit) + Math.max(0, d.fWhole) + Math.max(0, d.fSpirit);
          const epScale = isSel ? 10 : 6.5;
          const epMax = isSel ? 56 : 30;
          if (Math.abs(leftPull) > 0.12) {
            drawForceArrow(ctx, ax - 12, ay, leftPull, 0, epScale, epMax, "#22d3ee", lw, isSel ? 0.95 : 0.65);
          }
          if (Math.abs(rightPull) > 0.12) {
            drawForceArrow(ctx, ax + 12, ay, rightPull, 0, epScale, epMax, "#fb7185", lw, isSel ? 0.95 : 0.65);
          }
        }
        // Tribal bipolar / out-group repulsion force arrow (amber-violet)
        const tribeNet = d.fTribe + d.fRep;
        if (isSel && Math.abs(tribeNet) > 0.18) {
          drawForceArrow(ctx, ax, ay - 14, -tribeNet, 0, 12, 54, "#f59e0b", 2.4, 0.96);
        }
      }
    }

    // 10B. MULTI-STEP G(pi) IMAGINED FUTURE ARCS (for selected agent when planning or X-Ray is active!)
    if (selAgent && selAgent.alive && (params.enablePlanning || layer >= 1)) {
      const plan = selAgent.decomp.plan;
      if (plan.navPolicies.length > 0) {
        const [sx, sy] = toScreen(selAgent.x, selAgent.y, vp);
        const maxProb = Math.max(...plan.navPolicies.map((p) => p.prob));

        ctx.save();
        for (const pol of plan.navPolicies) {
          if (pol.points.length === 0) continue;
          const isBest = pol.prob >= maxProb - 0.01;
          const isDangerous = pol.risk > 2.2 && !isBest;
          const isCurious = pol.infoGain > 0.35;
          const alpha = isBest ? 0.92 : Math.max(0.16, 0.22 + pol.prob * 0.7);
          const color = isDangerous
            ? `rgba(244, 63, 94, ${alpha * 0.85})`
            : isCurious
              ? `rgba(34, 211, 238, ${alpha})`
              : `rgba(52, 211, 153, ${alpha})`;

          ctx.beginPath();
          ctx.moveTo(sx, sy);
          for (const pt of pol.points) {
            const [px, py] = toScreen(pt.x, pt.y, vp);
            ctx.lineTo(px, py);
          }
          ctx.strokeStyle = color;
          ctx.lineWidth = isBest ? 2.4 : 1.0 + pol.prob * 1.4;
          ctx.setLineDash(isBest ? [] : [4, 4]);
          ctx.stroke();

          if (isBest) {
            const last = pol.points[pol.points.length - 1];
            const [lx, ly] = toScreen(last.x, last.y, vp);
            ctx.setLineDash([]);
            ctx.fillStyle = isCurious ? "#22d3ee" : "#34d399";
            ctx.beginPath();
            ctx.arc(lx, ly, 3.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // Draw agent's predicted future Predator intercept point (generalized motion extrapolation!)
        if (plan.predFuture && beacon.active && beacon.mode === "predator") {
          const [bx, by] = toScreen(beacon.x, beacon.y, vp);
          const [fx, fy] = toScreen(plan.predFuture.x, plan.predFuture.y, vp);
          ctx.setLineDash([2, 4]);
          ctx.strokeStyle = "rgba(251, 146, 60, 0.52)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(fx, fy);
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.strokeStyle = "rgba(244, 63, 94, 0.72)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(fx, fy, 7, 0, Math.PI * 2);
          ctx.stroke();
          ctx.font = "600 8.5px ui-monospace, SFMono-Regular, monospace";
          ctx.fillStyle = "rgba(253, 164, 175, 0.85)";
          ctx.textAlign = "center";
          ctx.fillText("PRED t+0.6s", fx, fy - 10);
        }
        ctx.restore();
      }
    }

    // 11. LAYER 2 X-RAY: Top precision-weighted surprise badges (crisp, non-overlapping)
    if (layer === 2 && errorCallouts.length > 0) {
      errorCallouts.sort((p1, p2) => p2.xi - p1.xi);
      const placed: Array<{ x: number; y: number }> = [];
      for (const c of errorCallouts) {
        if (placed.length >= 5) break;
        if (placed.some((p) => Math.hypot(p.x - c.x, p.y - c.y) < 52)) continue;
        drawCanvasBadge(ctx, c.x, c.y, c.label, c.color, c.color);
        placed.push({ x: c.x, y: c.y });
      }
    }

    // 12. HOVER-LINKED EQUATION HIGHLIGHT (Works in Layers 1, 2, and 3! Zero shadowBlur!)
    if (highlightTerm !== null && selAgent) {
      const [ax, ay] = toScreen(selAgent.x, selAgent.y, vp);
      ctx.save();
      if (highlightTerm === "reality") {
        const [rx, ry] = beacon.active ? toScreen(beacon.x, beacon.y, vp) : [ax - 66, ay];
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 2.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(rx, ry);
        ctx.lineTo(ax, ay);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(ax, ay, 20, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, (rx + ax) * 0.5, (ry + ay) * 0.5 - 12, "Π_ext · (b − y_ext)", "#22d3ee", "#67e8f9");
      } else if (highlightTerm === "self") {
        ctx.strokeStyle = "#818cf8";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(ax, ay, 19, 0, Math.PI * 2);
        ctx.stroke();
        drawForceArrow(ctx, ax, ay, selAgent.decomp.fSelf, 0, 26, 46, "#818cf8", 2.4, 1);
        drawCanvasBadge(ctx, ax, ay - 28, "Π_self · (b − b_self)", "#818cf8", "#c7d2fe");
      } else if (highlightTerm === "unit") {
        const unit = units[selAgent.unitId];
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.arc(ux, uy, 23, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, (ux + ax) * 0.5, (uy + ay) * 0.5, "Π_unit·w² · (b − s̄_u)", "#34d399", "#6ee7b7");
      } else if (highlightTerm === "spirit") {
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.arc(wx, wy, 29, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, ax, ay - 28, "Π_spirit·(w·W)² · (b − 1)", "#fb7185", "#fda4af");
      } else if (highlightTerm === "auth") {
        ctx.strokeStyle = "#a78bfa";
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        ctx.arc(ax, ay, 14, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, ax, ay - 28, "Π_auth · (s − b)", "#a78bfa", "#ddd6fe");
      } else if (highlightTerm === "membrane") {
        ctx.strokeStyle = "#c4b5fd";
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        ctx.arc(ax, ay, 21, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, ax - 32, ay - 36, "Π_mem·w²·p² · (s − s̄)", "#c4b5fd", "#e9d5ff");
      } else if (highlightTerm === "tribe") {
        const [rx, ry] = toScreen(units[0].x, units[0].y, vp);
        const [bx, by] = toScreen(units[2].x, units[2].y, vp);
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(rx, ry);
        ctx.lineTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(ax, ay, 20, 0, Math.PI * 2);
        ctx.stroke();
        drawCanvasBadge(ctx, ax, ay - 30, "F_tribes(b) + V_rep(b)", "#f59e0b", "#fde68a");
      } else if (highlightTerm === "policing") {
        const peers = agents.filter((p) => p.unitId === selAgent.unitId && p.id !== selAgent.id && p.policing > 0.06);
        for (const p of peers) {
          const [px, py] = toScreen(p.x, p.y, vp);
          ctx.strokeStyle = "rgba(251, 191, 36, 0.72)";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(ax, ay);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(px, py, 16, 0, Math.PI * 2);
          ctx.stroke();
        }
        drawCanvasBadge(ctx, ax, ay - 28, "Active Peer Policing p̄_u", "#fbbf24", "#fde68a");
      }
      ctx.restore();
    }

    // 13. Compact Top-Center X-Ray Banner Pill (self-explanatory legend for Layers 1-3!)
    if (layer >= 1) {
      ctx.save();
      const pillY = 76;
      const items: Array<{ color: string; text: string }> =
        layer === 1
          ? [
              { color: "#34d399", text: "Align" },
              { color: "#818cf8", text: "Cohesion" },
              { color: "#fbbf24", text: "Separation" },
              { color: "#fb7185", text: "Morph / Spirit" },
              { color: "#22d3ee", text: "Predator / Reality" },
            ]
          : layer === 2
            ? [
                { color: "#38bdf8", text: "Glow = Surprise ξ = Π|ε|" },
                { color: "#c084fc", text: "Width = Precision Π·w²" },
                { color: "#64748b", text: "Dim = Predictive Silence" },
              ]
            : [
                { color: "#f8fafc", text: "Live Free-Energy Bowls F(b), F(s) & dw/dt" },
                { color: "#38bdf8", text: "Hover equation terms on right to light channels" },
              ];

      ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
      const gap = 14;
      let totalW = 16;
      const widths = items.map((it) => {
        const wText = ctx.measureText(it.text).width + 13;
        totalW += wText + gap;
        return wText;
      });
      totalW -= gap;

      const x0 = vp.cx - totalW / 2;
      ctx.fillStyle = "rgba(11, 17, 32, 0.84)";
      ctx.beginPath();
      ctx.roundRect(x0, pillY, totalW, 24, 12);
      ctx.fill();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
      ctx.lineWidth = 1;
      ctx.stroke();

      let curX = x0 + 10;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      items.forEach((it, idx) => {
        ctx.fillStyle = it.color;
        ctx.beginPath();
        ctx.arc(curX + 3, pillY + 12, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(it.text, curX + 10, pillY + 12.5);
        curX += widths[idx] + gap;
      });
      ctx.restore();
    }
  }, []);

  // Register imperative zero-React 60fps painter for App's rAF loop
  useEffect(() => {
    registerDraw?.(drawFrame);
    return () => registerDraw?.(null);
  }, [registerDraw, drawFrame]);

  // Also paint whenever React state changes (pause/scrub/click/hover/layer/chapter switch)
  useEffect(() => {
    drawFrame(snapshot, params);
  }, [drawFrame, snapshot, params, selected, hasRightPanel, layer, highlightTerm]);

  // Pointer interactions: drag Beacon OR click any node (hit-tests exact latest frame!)
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;
    const liveSnap = latestSnapRef.current;

    // 1. Check Beacon handle first
    if (liveSnap.beacon.active) {
      const [bx, by] = toScreen(liveSnap.beacon.x, liveSnap.beacon.y, vp);
      if (Math.hypot(px - bx, py - by) <= 26) {
        draggingBeaconRef.current = true;
        onDragBeaconState?.(true);
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    // 2. Check individual agents
    for (const a of liveSnap.agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      if (Math.hypot(px - ax, py - ay) <= 18) {
        onSelect({ kind: "agent", id: a.id });
        return;
      }
    }

    // 3. Check Inner Units
    if (params.normativeSpirit > 0.14 || params.unitSpecialization > 0.14) {
      for (const u of liveSnap.units) {
        const [ux, uy] = toScreen(u.x, u.y, vp);
        if (Math.hypot(px - ux, py - uy) <= 24) {
          onSelect({ kind: "unit", id: u.id });
          return;
        }
      }
    }

    // 4. Check Whole Crown
    if (params.normativeSpirit > 0.14) {
      const [wx, wy] = toScreen(liveSnap.whole.x, liveSnap.whole.y, vp);
      if (Math.hypot(px - wx, py - wy) <= 28) {
        onSelect({ kind: "whole" });
        return;
      }
    }

    // Click empty space: if beacon is active, move beacon there; else clear selection
    if (liveSnap.beacon.active) {
      const [wx, wy] = toWorld(px, py, vp);
      draggingBeaconRef.current = true;
      onDragBeaconState?.(true);
      onMoveBeacon(Math.max(-0.92, Math.min(0.92, wx)), Math.max(-0.54, Math.min(0.54, wy)));
      canvas.setPointerCapture(e.pointerId);
    } else {
      onSelect(null);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingBeaconRef.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const [wx, wy] = toWorld(px, py, vpRef.current);
    onMoveBeacon(Math.max(-0.92, Math.min(0.92, wx)), Math.max(-0.54, Math.min(0.54, wy)));
  };

  const handlePointerUp = () => {
    if (draggingBeaconRef.current) {
      draggingBeaconRef.current = false;
      onDragBeaconState?.(false);
    }
  };

  return (
    <canvas
      ref={canvasRef}
      className="realm-canvas"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    />
  );
}
