import { useCallback, useEffect, useRef } from "react";
import type {
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";

interface Props {
  snapshot: EmergentSnapshot;
  params: EmergentParams;
  selectedId: number | null;
  hasRightPanel: boolean;
  onSelect: (id: number | null) => void;
  onMoveBeacon: (x: number, y: number) => void;
  registerDraw?: (fn: ((snap: EmergentSnapshot, p: EmergentParams) => void) | null) => void;
}

interface Viewport {
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
}

function beliefColor(val: number, alpha = 1): string {
  const t = Math.max(-1, Math.min(1, val));
  let r: number;
  let g: number;
  let b: number;
  if (t < 0) {
    const u = -t;
    r = Math.round(148 + (34 - 148) * u);
    g = Math.round(163 + (211 - 163) * u);
    b = Math.round(184 + (238 - 184) * u);
  } else {
    const u = t;
    r = Math.round(148 + (244 - 148) * u);
    g = Math.round(163 + (63 - 163) * u);
    b = Math.round(184 + (94 - 184) * u);
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function getViewport(w: number, h: number, hasRightPanel: boolean): Viewport {
  const padLeft = w > 960 ? 336 : 24;
  const padRight = hasRightPanel && w > 1060 ? 310 : 28;
  const padTop = 98;
  const padBottom = 86;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const scale = Math.min(usableW / 2.02, usableH / 1.20);
  return {
    w,
    h,
    cx: padLeft + usableW / 2,
    cy: padTop + usableH / 2,
    scale,
  };
}

function toScreen(wx: number, wy: number, vp: Viewport): [number, number] {
  return [vp.cx + wx * vp.scale, vp.cy + wy * vp.scale];
}

function toWorld(sx: number, sy: number, vp: Viewport): [number, number] {
  return [(sx - vp.cx) / vp.scale, (sy - vp.cy) / vp.scale];
}

export function EmergentCanvas({
  snapshot,
  params,
  selectedId,
  hasRightPanel,
  onSelect,
  onMoveBeacon,
  registerDraw,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingBeaconRef = useRef(false);
  const vpRef = useRef<Viewport>({ w: 1200, h: 760, cx: 600, cy: 380, scale: 420 });
  const sizeRef = useRef<{ w: number; h: number }>({ w: 1200, h: 760 });
  const latestSnapRef = useRef<EmergentSnapshot>(snapshot);
  const uiRef = useRef({ selectedId, hasRightPanel });
  const bgCacheRef = useRef<{ canvas: HTMLCanvasElement; key: string } | null>(null);

  uiRef.current = { selectedId, hasRightPanel };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const sync = () => {
      sizeRef.current = {
        w: Math.max(1, Math.round(canvas.clientWidth)),
        h: Math.max(1, Math.round(canvas.clientHeight)),
      };
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  const drawFrame = useCallback((snap: EmergentSnapshot, curParams: EmergentParams) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    latestSnapRef.current = snap;
    const { selectedId: selId, hasRightPanel: hasRight } = uiRef.current;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = sizeRef.current.w;
    const ch = sizeRef.current.h;
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const vp = getViewport(cw, ch, hasRight);
    vpRef.current = vp;

    // 1. Cached Obsidian Backdrop + Subtle Grid (rebuilt ONLY on resize/panel change!)
    const bgKey = `${cw}x${ch}@${dpr}:${hasRight ? 1 : 0}`;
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
        const step = 44;
        for (let gx = vp.cx % step; gx < cw; gx += step) {
          for (let gy = vp.cy % step; gy < ch; gy += step) {
            bctx.fillRect(gx, gy, 1.2, 1.2);
          }
        }
      }
      bgCacheRef.current = { canvas: off, key: bgKey };
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(bgCacheRef.current.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const { agents, edges, metrics, beacon } = snap;

    // 1B. Authority Elevation subtle axis hint (ONLY when hierarchy actually emerges!)
    if (curParams.authorityElevation && metrics.hierarchyAsymmetry > 0.18) {
      const aAlpha = Math.min(0.45, (metrics.hierarchyAsymmetry - 0.14) * 0.8);
      ctx.save();
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = `rgba(251, 191, 36, ${aAlpha})`;
      ctx.textAlign = "left";
      const leftX = vp.cx - 0.90 * vp.scale;
      ctx.fillText("▲ HIGH AUTHORITY (LOW σ² · INSULATED)", leftX, vp.cy - 0.44 * vp.scale);
      ctx.fillStyle = `rgba(103, 232, 249, ${aAlpha})`;
      ctx.fillText("▼ HIGH UNCERTAINTY (HIGH σ² · EXPOSED)", leftX, vp.cy + 0.46 * vp.scale);
      ctx.restore();
    }

    // 2. Draggable Reality Beacon (raises sigma^2 of any node inside it — drag onto Apex to dethrone!)
    if (beacon.active) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const br = beacon.radius * vp.scale;
      const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
      grad.addColorStop(0, "rgba(34, 211, 238, 0.28)");
      grad.addColorStop(0.65, "rgba(34, 211, 238, 0.08)");
      grad.addColorStop(1, "rgba(34, 211, 238, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(34, 211, 238, 0.55)";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#22d3ee";
      ctx.beginPath();
      ctx.arc(bx, by, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = "#67e8f9";
      ctx.textAlign = "center";
      ctx.fillText("REALITY BEACON · DRAG ONTO APEX", bx, by - 14);
      ctx.restore();
    }

    // 3. Pairwise Directed Trust Graph W_ij (ZERO pre-assigned tree branches!)
    for (const e of edges) {
      const a = agents[e.from];
      const b = agents[e.to];
      const [x1, y1] = toScreen(a.x, a.y, vp);
      const [x2, y2] = toScreen(b.x, b.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);
      const isAsym = e.asymmetry > 0.14;
      const baseAlpha = isTouchingSel
        ? 0.85
        : isAsym
          ? 0.18 + 0.45 * Math.min(1, e.asymmetry * 1.4)
          : 0.10 + 0.18 * e.weight;

      ctx.save();
      ctx.strokeStyle = isAsym
        ? `rgba(251, 191, 36, ${baseAlpha})`
        : `rgba(148, 163, 184, ${baseAlpha})`;
      ctx.lineWidth = (isTouchingSel ? 2.0 : 0.85) + e.weight * (isAsym ? 1.5 : 0.7);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      // Draw crisp directional deference arrowhead (listener -> trusted authority!) ONLY when asymmetric!
      if (isAsym) {
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        if (len > 22) {
          const ux = dx / len;
          const uy = dy / len;
          const bR = 8 + 10 * Math.max(0, Math.min(1, (b.authority - 0.025) * 6.5));
          const tipX = x2 - ux * (bR + 4);
          const tipY = y2 - uy * (bR + 4);
          const ah = isTouchingSel ? 8 : 6.2;
          const aw = ah * 0.55;
          ctx.fillStyle = `rgba(251, 191, 36, ${Math.min(0.95, baseAlpha + 0.25)})`;
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - ux * ah - uy * aw, tipY - uy * ah + ux * aw);
          ctx.lineTo(tipX - ux * ah + uy * aw, tipY - uy * ah - ux * aw);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // 4. 24 Unlabeled Symmetric Agents (Size = Emergent Authority, Dashed Halo = Uncertainty sigma^2!)
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      const isSel = selId === a.id;
      const isApex = metrics.apexId === a.id;
      const authNorm = Math.max(0, Math.min(1, (a.authority - 0.025) * 6.5));
      const r = (isSel ? 9.5 : 7.8) + 9.5 * authNorm;

      // Uncertainty sigma^2 ring: wide fuzzy cyan ring = uncertain/exposed; tight ring = dogmatic certainty!
      const sigRingR = r + 3 + a.sigma2 * 13;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle =
        a.sigma2 > 0.35
          ? `rgba(56, 189, 248, ${0.28 + 0.42 * a.sigma2})`
          : "rgba(251, 191, 36, 0.35)";
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      ctx.arc(ax, ay, sigRingR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Spontaneous PIMO violet halo when private belief diverges from public mask
      if (a.maskGap > 0.18) {
        ctx.strokeStyle = `rgba(192, 132, 252, ${Math.min(0.9, 0.35 + a.maskGap)})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Emergent Apex golden halo
      if (isApex) {
        ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 6.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Inner core = Private belief b_i, Outer shell = Public mask s_i
      ctx.fillStyle = beliefColor(a.belief, 0.96);
      ctx.beginPath();
      ctx.arc(ax, ay, r - 1.6, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = beliefColor(a.expression, 0.98);
      ctx.lineWidth = a.maskGap > 0.18 ? 3.2 : 2.0;
      ctx.beginPath();
      ctx.arc(ax, ay, r, 0, Math.PI * 2);
      ctx.stroke();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Minimal crisp callouts ONLY for Apex, PIMO, Isolated, or Selected
      if (isApex || isSel || a.maskGap > 0.22 || a.inTrust < 0.14) {
        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        const labelY = ay + sigRingR + 11;
        if (isApex) {
          ctx.fillStyle = "#fcd34d";
          ctx.fillText(`APEX #${a.id} · σ² ${a.sigma2.toFixed(2)}`, ax, ay - r - 10);
        }
        if (a.inTrust < 0.14) {
          ctx.fillStyle = "#67e8f9";
          ctx.fillText("ISOLATED", ax, labelY);
        } else if (a.maskGap > 0.22) {
          ctx.fillStyle = "#d8b4fe";
          ctx.fillText("PIMO MASK", ax, labelY);
        } else if (isSel && !isApex) {
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(`Agent #${a.id}`, ax, labelY);
        }
      }
      ctx.restore();
    }

    // 5. Compact Top-Center Zero-Scaffold Legend Pill
    ctx.save();
    const pillY = 76;
    const text = `ZERO SEATING CHART · 24 Identical Agents · Gold Arrows = One-Way Bayes Deference ln(σᵢ²/σⱼ²) · Dashed Ring = Uncertainty σ²`;
    ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
    const tw = ctx.measureText(text).width + 22;
    const x0 = vp.cx - tw / 2;
    ctx.fillStyle = "rgba(10, 16, 30, 0.90)";
    ctx.beginPath();
    ctx.roundRect(x0, pillY, tw, 24, 12);
    ctx.fill();
    ctx.strokeStyle = "rgba(251, 191, 36, 0.28)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#e2e8f0";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, vp.cx, pillY + 12.5);
    ctx.restore();
  }, []);

  useEffect(() => {
    registerDraw?.(drawFrame);
    return () => registerDraw?.(null);
  }, [registerDraw, drawFrame]);

  useEffect(() => {
    drawFrame(snapshot, params);
  }, [drawFrame, snapshot, params, selectedId, hasRightPanel]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;
    const live = latestSnapRef.current;

    if (live.beacon.active) {
      const [bx, by] = toScreen(live.beacon.x, live.beacon.y, vp);
      if (Math.hypot(px - bx, py - by) <= 26) {
        draggingBeaconRef.current = true;
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    for (const a of live.agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      if (Math.hypot(px - ax, py - ay) <= 20) {
        onSelect(a.id);
        return;
      }
    }

    if (live.beacon.active) {
      const [wx, wy] = toWorld(px, py, vp);
      draggingBeaconRef.current = true;
      onMoveBeacon(Math.max(-0.88, Math.min(0.88, wx)), Math.max(-0.46, Math.min(0.46, wy)));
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
    const [wx, wy] = toWorld(e.clientX - rect.left, e.clientY - rect.top, vpRef.current);
    onMoveBeacon(Math.max(-0.88, Math.min(0.88, wx)), Math.max(-0.46, Math.min(0.46, wy)));
  };

  const handlePointerUp = () => {
    draggingBeaconRef.current = false;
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
