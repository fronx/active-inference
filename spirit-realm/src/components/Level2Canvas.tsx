import { useCallback, useEffect, useRef } from "react";
import { beliefVecColor, beliefVecRGB } from "../engine/fieldEngine";
import {
  L2_ARENA_X,
  L2_ARENA_Y,
  type Level2Snapshot,
} from "../engine/level2Engine";

interface Props {
  snapshot: Level2Snapshot;
  selectedCollectiveId: number | null;
  leftInsetPx?: number;
  rightInsetPx?: number;
  onSelectCollective: (id: number | null) => void;
  registerDraw: (fn: (snap: Level2Snapshot) => void) => void;
}

interface Viewport {
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
}

function computeViewport(w: number, h: number, leftInset: number, rightInset: number): Viewport {
  const topInset = 52;
  const botInset = 18;
  const usableW = Math.max(240, w - leftInset - rightInset - 28);
  const usableH = Math.max(220, h - topInset - botInset - 24);
  const cx = leftInset + (w - leftInset - rightInset) * 0.5;
  const cy = topInset + (h - topInset - botInset) * 0.5;
  const scale = Math.min(usableW / (L2_ARENA_X * 2.15), usableH / (L2_ARENA_Y * 2.15));
  return { w, h, cx, cy, scale };
}

export function Level2Canvas({
  snapshot,
  selectedCollectiveId,
  leftInsetPx = 344,
  rightInsetPx = 288,
  onSelectCollective,
  registerDraw,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapRef = useRef<Level2Snapshot>(snapshot);
  const selRef = useRef<number | null>(selectedCollectiveId);
  const vpRef = useRef<Viewport>({ w: 1440, h: 820, cx: 748, cy: 430, scale: 280 });

  useEffect(() => {
    snapRef.current = snapshot;
  }, [snapshot]);

  useEffect(() => {
    selRef.current = selectedCollectiveId;
  }, [selectedCollectiveId]);

  const draw = useCallback(
    (snap: Level2Snapshot) => {
      snapRef.current = snap;
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      const cw = Math.round(w * dpr);
      const ch = Math.round(h * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      const vp = computeViewport(w, h, leftInsetPx, rightInsetPx);
      vpRef.current = vp;

      const toX = (wx: number) => vp.cx + wx * vp.scale;
      const toY = (wy: number) => vp.cy + wy * vp.scale;

      // 1. Deep soup studio background (zero shadowBlur, zero backdropFilter)
      ctx.fillStyle = "#080d1a";
      ctx.fillRect(0, 0, w, h);

      // Subtle ambient radial soup washes around collectives & reality niches
      for (const ni of snap.niches) {
        const nx = toX(ni.x);
        const ny = toY(ni.y);
        const nr = ni.radius * vp.scale * 1.15;
        const [r, g, b] = beliefVecRGB(ni.bx, ni.by);
        const grad = ctx.createRadialGradient(nx, ny, 0, nx, ny, nr);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0.085)`);
        grad.addColorStop(0.6, `rgba(${r}, ${g}, ${b}, 0.03)`);
        grad.addColorStop(1, "rgba(8, 13, 26, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(nx, ny, nr, 0, Math.PI * 2);
        ctx.fill();
      }

      const selId = selRef.current;
      for (const col of snap.collectives) {
        const ex = toX(col.x);
        const ey = toY(col.y);
        const washR = Math.max(60, col.radius * vp.scale * 1.9);
        const [r, g, b] = beliefVecRGB(col.meanBx, col.meanBy);
        const isSel = selId === col.id;
        const alpha = isSel ? 0.14 : selId !== null ? 0.05 : 0.09;
        const grad = ctx.createRadialGradient(ex, ey, 0, ex, ey, washR);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha})`);
        grad.addColorStop(1, "rgba(8, 13, 26, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(ex, ey, washR, 0, Math.PI * 2);
        ctx.fill();
      }

      // 2. Soft elliptical habitat boundary
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.ellipse(
        vp.cx,
        vp.cy,
        L2_ARENA_X * 0.92 * vp.scale,
        L2_ARENA_Y * 0.92 * vp.scale,
        0,
        0,
        Math.PI * 2,
      );
      ctx.stroke();
      ctx.restore();

      // 3. Empirical Reality Niches
      for (const ni of snap.niches) {
        const nx = toX(ni.x);
        const ny = toY(ni.y);
        const nr = ni.radius * vp.scale * 0.72;
        const [r, g, b] = beliefVecRGB(ni.bx, ni.by);
        ctx.save();
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.28)`;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 5]);
        ctx.beginPath();
        ctx.arc(nx, ny, nr, 0, Math.PI * 2);
        ctx.stroke();

        // Small center marker
        ctx.setLineDash([]);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.45)`;
        ctx.beginPath();
        ctx.arc(nx, ny, 3, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = "500 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.55)`;
        ctx.textAlign = "center";
        ctx.fillText("Reality niche", nx, ny + nr + 12);
        ctx.restore();
      }

      // 4. Higher-Level Agent Markov-Blanket Envelopes
      for (const col of snap.collectives) {
        const ex = toX(col.x);
        const ey = toY(col.y);
        const pulseScale = 1 + 0.055 * col.ritualPulse;
        const er = Math.max(26, col.radius * vp.scale * pulseScale);
        const [r, g, b] = beliefVecRGB(col.meanBx, col.meanBy);
        const isSel = selId === col.id;
        const dim = selId !== null && !isSel ? 0.45 : 1.0;

        ctx.save();
        // Translucent interior tint proportional to blanket insulation
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${(0.05 + 0.11 * col.blanketInsulation) * dim})`;
        ctx.beginPath();
        ctx.arc(ex, ey, er, 0, Math.PI * 2);
        ctx.fill();

        // Outer Markov blanket membrane
        if (col.blanketInsulation < 0.30) {
          ctx.setLineDash([5, 5]);
        }
        ctx.strokeStyle = isSel
          ? `rgba(${r}, ${g}, ${b}, 0.92)`
          : `rgba(${r}, ${g}, ${b}, ${(0.34 + 0.44 * col.blanketInsulation) * dim})`;
        ctx.lineWidth = isSel ? 2.2 : 1.1 + 1.1 * col.blanketInsulation;
        ctx.beginPath();
        ctx.arc(ex, ey, er, 0, Math.PI * 2);
        ctx.stroke();

        // Selected collective crisp outer selection halo
        if (isSel) {
          ctx.setLineDash([3, 4]);
          ctx.strokeStyle = "rgba(248, 250, 252, 0.48)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(ex, ey, er + 6, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Subtle ritual gathering ripple when ritualPulse is strong
        if (col.ritualPulse > 0.25 && dim > 0.6) {
          ctx.setLineDash([]);
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.26 * col.ritualPulse})`;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(ex, ey, er * (0.65 + 0.35 * (1 - col.ritualPulse)), 0, Math.PI * 2);
          ctx.stroke();
        }

        // Clean plain collective tag above the envelope
        ctx.setLineDash([]);
        ctx.font = `${isSel ? 600 : 500} 10.5px -apple-system, BlinkMacSystemFont, sans-serif`;
        ctx.textAlign = "center";
        const tag = `${col.label} · ${col.memberIds.length}`;
        ctx.fillStyle = isSel
          ? "#f8fafc"
          : `rgba(226, 232, 240, ${0.78 * dim})`;
        ctx.fillText(tag, ex, ey - er - 8);
        ctx.restore();
      }

      // 5. Local Pairwise Trust Edges
      for (const e of snap.edges) {
        const a = snap.agents[e.from];
        const b = snap.agents[e.to];
        if (!a || !b) continue;
        const inSel = selId === null || a.collectiveId === selId || b.collectiveId === selId;
        const dim = inSel ? 1.0 : 0.28;
        ctx.beginPath();
        ctx.moveTo(toX(a.x), toY(a.y));
        ctx.lineTo(toX(b.x), toY(b.y));
        if (e.asymmetry > 0.16) {
          ctx.strokeStyle = `rgba(251, 191, 36, ${Math.min(0.42, e.weight * 0.44) * dim})`;
          ctx.lineWidth = 1.1;
        } else {
          ctx.strokeStyle = `rgba(148, 163, 184, ${Math.min(0.28, e.weight * 0.30) * dim})`;
          ctx.lineWidth = 0.85;
        }
        ctx.stroke();
      }

      // 6. Micro-Agents (with Core vs. Boundary Blanket Anatomy!)
      for (const a of snap.agents) {
        const ax = toX(a.x);
        const ay = toY(a.y);
        const isInSel = selId !== null && a.collectiveId === selId;
        const dim = selId !== null && !isInSel ? 0.38 : 1.0;

        // Subtle swimmy wake trail
        if (a.trail.length > 1) {
          ctx.beginPath();
          ctx.moveTo(toX(a.trail[0].x), toY(a.trail[0].y));
          for (let k = 1; k < a.trail.length; k++) {
            ctx.lineTo(toX(a.trail[k].x), toY(a.trail[k].y));
          }
          const [tr, tg, tb] = beliefVecRGB(a.bx, a.by);
          ctx.strokeStyle = `rgba(${tr}, ${tg}, ${tb}, ${0.18 * dim})`;
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }

        // Uncertainty halo (proportional to sqrt(sigma2))
        if (a.sigma2 > 0.14) {
          ctx.save();
          ctx.setLineDash([2, 3]);
          ctx.strokeStyle = `rgba(148, 163, 184, ${(0.18 + 0.25 * a.sigma2) * dim})`;
          ctx.lineWidth = 0.9;
          ctx.beginPath();
          ctx.arc(ax, ay, 5.5 + 9.5 * Math.sqrt(a.sigma2), 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        const rBody = a.blanketRole === "core" ? 5.8 : a.blanketRole === "boundary" ? 5.0 : 4.2;

        // Public speech outer rim
        ctx.fillStyle = beliefVecColor(a.sx, a.sy, dim);
        ctx.beginPath();
        ctx.arc(ax, ay, rBody, 0, Math.PI * 2);
        ctx.fill();

        // Private belief core
        ctx.fillStyle = beliefVecColor(a.bx, a.by, dim);
        ctx.beginPath();
        ctx.arc(ax, ay, rBody * 0.68, 0, Math.PI * 2);
        ctx.fill();

        // Core vs. Boundary visual distinction
        if (a.blanketRole === "core") {
          ctx.strokeStyle = isInSel
            ? "rgba(251, 191, 36, 0.95)"
            : `rgba(251, 191, 36, ${0.58 * dim})`;
          ctx.lineWidth = isInSel ? 1.8 : 1.1;
          ctx.beginPath();
          ctx.arc(ax, ay, rBody + 2.2, 0, Math.PI * 2);
          ctx.stroke();
        } else if (isInSel && a.blanketRole === "boundary") {
          ctx.strokeStyle = "rgba(125, 211, 252, 0.85)";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(ax, ay, rBody + 2.0, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Subtle violet ring when masking strain is high
        if (a.maskGap > 0.18 && dim > 0.5) {
          ctx.strokeStyle = "rgba(192, 132, 252, 0.85)";
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.arc(ax, ay, rBody + 4.2, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // 7. Quiet bottom canvas legend when a collective is selected
      if (selId !== null) {
        const legendY = h - 16;
        ctx.font = "500 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.fillStyle = "rgba(148, 163, 184, 0.68)";
        ctx.fillText(
          "Gold ring = sheltered core · Blue ring = boundary layer · Click any collective to inspect",
          vp.cx,
          legendY,
        );
      }

      ctx.restore();
    },
    [leftInsetPx, rightInsetPx],
  );

  useEffect(() => {
    registerDraw(draw);
    draw(snapRef.current);
  }, [draw, registerDraw]);

  useEffect(() => {
    draw(snapshot);
  }, [snapshot, selectedCollectiveId, draw]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;
    const wx = (px - vp.cx) / vp.scale;
    const wy = (py - vp.cy) / vp.scale;

    const snap = snapRef.current;
    // 1. Check direct agent hit inside a collective first
    let bestCol: number | null = null;
    let bestD = 0.08;
    for (const a of snap.agents) {
      if (a.collectiveId < 0) continue;
      const d = Math.hypot(a.x - wx, a.y - wy);
      if (d < bestD) {
        bestD = d;
        bestCol = a.collectiveId;
      }
    }
    if (bestCol !== null) {
      onSelectCollective(bestCol);
      return;
    }

    // 2. Check collective envelope hit
    let bestEnv: number | null = null;
    let bestEnvD = Infinity;
    for (const col of snap.collectives) {
      const d = Math.hypot(col.x - wx, col.y - wy);
      if (d <= col.radius * 1.15 && d < bestEnvD) {
        bestEnvD = d;
        bestEnv = col.id;
      }
    }
    onSelectCollective(bestEnv);
  };

  return (
    <canvas
      ref={canvasRef}
      className="sr-l2-canvas"
      onClick={handleClick}
      aria-label="Level 2 higher-level agents canvas"
    />
  );
}
