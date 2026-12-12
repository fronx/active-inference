import { useCallback, useEffect, useRef } from "react";
import { beliefVecColor, beliefVecRGB } from "../engine/fieldEngine";
import { reducedWorldField, type ReducedSnapshot } from "../engine/reducedEngine";

interface Props {
  snapshot: ReducedSnapshot;
  selectedAgentId: number | null;
  leftInsetPx?: number;
  rightInsetPx?: number;
  onSelectAgent: (id: number | null) => void;
  onMovePatch: (x: number, y: number) => void;
  registerDraw: (fn: (snap: ReducedSnapshot) => void) => void;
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
  const usableW = Math.max(240, w - leftInset - rightInset - 36);
  const usableH = Math.max(220, h - topInset - botInset - 32);
  const cx = leftInset + (w - leftInset - rightInset) * 0.5;
  const cy = topInset + (h - topInset - botInset) * 0.5;
  const scale = Math.min(usableW / 2.25, usableH / 2.25);
  return { w, h, cx, cy, scale };
}

export function Level1bCanvas({
  snapshot,
  selectedAgentId,
  leftInsetPx = 344,
  rightInsetPx = 288,
  onSelectAgent,
  onMovePatch,
  registerDraw,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapRef = useRef<ReducedSnapshot>(snapshot);
  const selRef = useRef<number | null>(selectedAgentId);
  const vpRef = useRef<Viewport>({ w: 1440, h: 820, cx: 748, cy: 430, scale: 320 });
  const draggingPatchRef = useRef(false);

  useEffect(() => {
    snapRef.current = snapshot;
  }, [snapshot]);

  useEffect(() => {
    selRef.current = selectedAgentId;
  }, [selectedAgentId]);

  const draw = useCallback(
    (snap: ReducedSnapshot) => {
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

      // 1. Deep soup background (zero shadowBlur, zero backdropFilter)
      ctx.fillStyle = "#080d1a";
      ctx.fillRect(0, 0, w, h);

      // 1b. Living Spatially Structured Reality Field y(x, t) ("the medium is the field")
      // 6 smooth radial washes positioned around the arena at the exact live reducedWorldField(wx, wy, t) hues,
      // fading up with piWorld so you can literally see the environment pulling matching-color agents!
      const arenaR = snap.params.arenaRadius * vp.scale;
      const worldVis = Math.min(1, snap.params.piWorld / 0.85);
      if (worldVis > 0.03) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(vp.cx, vp.cy, arenaR * 1.04, 0, Math.PI * 2);
        ctx.clip();
        const envAlpha = 0.045 + 0.115 * worldVis;
        for (let k = 0; k < 6; k++) {
          const baseAng = (k / 6) * Math.PI * 2;
          const wx = Math.cos(baseAng) * snap.params.arenaRadius * 0.72;
          const wy = Math.sin(baseAng) * snap.params.arenaRadius * 0.72;
          const wf = reducedWorldField(wx, wy, snap.t);
          const [r, g, b] = beliefVecRGB(wf.yx, wf.yy);
          const gx = toX(wx);
          const gy = toY(wy);
          const gr = arenaR * 0.72;
          const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, gr);
          grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${envAlpha})`);
          grad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, ${envAlpha * 0.36})`);
          grad.addColorStop(1, "rgba(8, 13, 26, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(gx, gy, gr, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Ambient cluster belief washes (soft local field)
      const clusterSums = new Map<
        number,
        { sx: number; sy: number; bx: number; by: number; n: number }
      >();
      for (const a of snap.agents) {
        const entry = clusterSums.get(a.clusterId);
        if (entry) {
          entry.sx += a.x;
          entry.sy += a.y;
          entry.bx += a.bx;
          entry.by += a.by;
          entry.n += 1;
        } else {
          clusterSums.set(a.clusterId, { sx: a.x, sy: a.y, bx: a.bx, by: a.by, n: 1 });
        }
      }
      for (const c of clusterSums.values()) {
        if (c.n < 2) continue;
        const cx = toX(c.sx / c.n);
        const cy = toY(c.sy / c.n);
        const washR = (0.32 + 0.03 * Math.sqrt(c.n)) * vp.scale;
        const [r, g, b] = beliefVecRGB(c.bx / c.n, c.by / c.n);
        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, washR);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0.085)`);
        grad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, 0.028)`);
        grad.addColorStop(1, "rgba(8, 13, 26, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, washR, 0, Math.PI * 2);
        ctx.fill();
      }

      // 2. Soft circular arena boundary + 6 subtle rotating reality-field markers along the rim
      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.arc(vp.cx, vp.cy, arenaR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      if (worldVis > 0.06) {
        ctx.save();
        for (let k = 0; k < 6; k++) {
          const ang = (k / 6) * Math.PI * 2 - snap.t * 0.1;
          const wx = Math.cos(ang) * snap.params.arenaRadius;
          const wy = Math.sin(ang) * snap.params.arenaRadius;
          const wf = reducedWorldField(wx, wy, snap.t);
          const [ar, ag, ab] = beliefVecRGB(wf.yx, wf.yy);
          const rx = vp.cx + Math.cos(ang) * (arenaR + 10);
          const ry = vp.cy + Math.sin(ang) * (arenaR + 10);
          ctx.fillStyle = `rgba(${ar}, ${ag}, ${ab}, ${0.22 + 0.55 * worldVis})`;
          ctx.beginPath();
          ctx.arc(rx, ry, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.font = "500 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(148, 163, 184, ${0.28 + 0.35 * worldVis})`;
        ctx.textAlign = "center";
        ctx.fillText("Spatial world field", vp.cx, vp.cy - arenaR - 14);
        ctx.restore();
      }

      // 3. Interactive Counter-Reality Patch
      if (snap.params.patchActive) {
        const px = toX(snap.params.patchX);
        const py = toY(snap.params.patchY);
        const pr = snap.params.patchRadius * vp.scale;
        const [rr, rg, rb] = beliefVecRGB(snap.params.patchBx, snap.params.patchBy);

        const grad = ctx.createRadialGradient(px, py, 0, px, py, pr * 1.4);
        grad.addColorStop(0, `rgba(${rr}, ${rg}, ${rb}, 0.24)`);
        grad.addColorStop(0.7, `rgba(${rr}, ${rg}, ${rb}, 0.08)`);
        grad.addColorStop(1, "rgba(8, 13, 26, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, pr * 1.4, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.strokeStyle = `rgba(${rr}, ${rg}, ${rb}, 0.78)`;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        // Center handle dot
        ctx.fillStyle = `rgb(${rr}, ${rg}, ${rb})`;
        ctx.beginPath();
        ctx.arc(px, py, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 1.4;
        ctx.stroke();

        ctx.font = "500 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "rgba(226, 232, 240, 0.78)";
        ctx.textAlign = "center";
        ctx.fillText("Counter-reality · drag", px, py + pr + 13);
        ctx.restore();
      }

      // 4. Pairwise Trust Edges (mutual peer cyan vs asymmetric Kalman gold)
      for (const e of snap.edges) {
        const a = snap.agents[e.from];
        const b = snap.agents[e.to];
        if (!a || !b) continue;
        const x1 = toX(a.x);
        const y1 = toY(a.y);
        const x2 = toX(b.x);
        const y2 = toY(b.y);
        const isAsym = e.asymmetry > 0.14 || e.isPrimaryBranch;

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        if (isAsym) {
          ctx.strokeStyle = `rgba(251, 191, 36, ${Math.min(0.68, 0.18 + e.weight * 0.55)})`;
          ctx.lineWidth = e.isPrimaryBranch ? 1.6 : 1.05;
        } else {
          ctx.strokeStyle = `rgba(125, 211, 252, ${Math.min(0.42, 0.1 + e.weight * 0.34)})`;
          ctx.lineWidth = 0.9;
        }
        ctx.stroke();

        // Small directional arrowhead toward trusted peer on primary hierarchy branches
        if (e.isPrimaryBranch) {
          const dx = x2 - x1;
          const dy = y2 - y1;
          const dist = Math.hypot(dx, dy);
          if (dist > 22) {
            const ang = Math.atan2(dy, dx);
            const mx = x1 + dx * 0.62;
            const my = y1 + dy * 0.62;
            ctx.fillStyle = "rgba(251, 191, 36, 0.72)";
            ctx.beginPath();
            ctx.moveTo(mx + Math.cos(ang) * 4.2, my + Math.sin(ang) * 4.2);
            ctx.lineTo(mx + Math.cos(ang + 2.45) * 4.2, my + Math.sin(ang + 2.45) * 4.2);
            ctx.lineTo(mx + Math.cos(ang - 2.45) * 4.2, my + Math.sin(ang - 2.45) * 4.2);
            ctx.closePath();
            ctx.fill();
          }
        }
      }

      // 5. Velocity trails (makes living flying flocks immediately unmistakable!)
      for (const a of snap.agents) {
        if (a.trail.length < 2) continue;
        const sp = Math.hypot(a.vx, a.vy);
        if (sp < 0.04) continue;
        const alpha = Math.min(0.32, sp * 0.95);
        ctx.strokeStyle = beliefVecColor(a.bx, a.by, alpha);
        ctx.lineWidth = 1.6;
        ctx.lineCap = "round";
        ctx.beginPath();
        for (let k = 0; k < a.trail.length; k++) {
          const tx = toX(a.trail[k].x);
          const ty = toY(a.trail[k].y);
          if (k === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        }
        ctx.lineTo(toX(a.x), toY(a.y));
        ctx.stroke();
      }

      // 6. Agents (outer speech rim, inner private belief core, velocity needle, mask/apex/selection rings)
      const selId = selRef.current;
      const apexId = snap.metrics.apexId;
      for (const a of snap.agents) {
        const ax = toX(a.x);
        const ay = toY(a.y);
        const sp = Math.hypot(a.vx, a.vy);
        const r = 8.4;

        // Crisp velocity heading needle
        if (sp > 0.03) {
          const len = r + Math.min(18, sp * 52);
          ctx.strokeStyle = "rgba(226, 232, 240, 0.58)";
          ctx.lineWidth = 1.35;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(ax + (a.vx / sp) * len, ay + (a.vy / sp) * len);
          ctx.stroke();
        }

        // Outer ring = public speech s_i
        ctx.fillStyle = beliefVecColor(a.sx, a.sy, 0.96);
        ctx.beginPath();
        ctx.arc(ax, ay, r, 0, Math.PI * 2);
        ctx.fill();

        // Inner core = private belief b_i
        ctx.fillStyle = beliefVecColor(a.bx, a.by, 1);
        ctx.beginPath();
        ctx.arc(ax, ay, r * 0.64, 0, Math.PI * 2);
        ctx.fill();

        // Certainty border (crisp bright rim when sharp low sigma^2, subtle mist when uncertain)
        const certainty = Math.max(0, Math.min(1, 1 - Math.log(a.sigma2 / 0.015) / Math.log(0.9 / 0.015)));
        ctx.strokeStyle = `rgba(248, 250, 252, ${0.14 + 0.52 * certainty})`;
        ctx.lineWidth = 0.8 + 0.9 * certainty;
        ctx.beginPath();
        ctx.arc(ax, ay, r, 0, Math.PI * 2);
        ctx.stroke();

        // Suffocation / high-curiosity rim-escape indicator when vitality spread is active
        if (snap.params.vitalitySpread > 0.05 && a.suffocation > 0.14) {
          ctx.strokeStyle = `rgba(56, 189, 248, ${Math.min(0.75, 0.25 + a.suffocation * 0.6)})`;
          ctx.lineWidth = 1.25;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.arc(ax, ay, r + 4.2, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // PIMO mask halo
        if (a.maskGap > 0.16) {
          ctx.strokeStyle = `rgba(192, 132, 252, ${Math.min(0.95, 0.35 + a.maskGap * 1.1)})`;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(ax, ay, r + 3.8, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Emergent apex golden ring
        if (a.id === apexId) {
          ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
          ctx.lineWidth = 2.1;
          ctx.beginPath();
          ctx.arc(ax, ay, r + 5.6, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Selected agent highlight
        if (a.id === selId) {
          ctx.strokeStyle = "rgba(248, 250, 252, 0.9)";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      ctx.restore();
    },
    [leftInsetPx, rightInsetPx],
  );

  useEffect(() => {
    registerDraw(draw);
    draw(snapRef.current);
  }, [registerDraw, draw]);

  useEffect(() => {
    draw(snapshot);
  }, [snapshot, selectedAgentId, draw]);

  useEffect(() => {
    const onResize = () => draw(snapRef.current);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [draw]);

  const toWorld = (clientX: number, clientY: number): [number, number] => {
    const vp = vpRef.current;
    return [(clientX - vp.cx) / vp.scale, (clientY - vp.cy) / vp.scale];
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const snap = snapRef.current;
    const vp = vpRef.current;
    const x = e.clientX;
    const y = e.clientY;

    // 1. Check Counter-Reality patch drag handle first
    if (snap.params.patchActive) {
      const px = vp.cx + snap.params.patchX * vp.scale;
      const py = vp.cy + snap.params.patchY * vp.scale;
      const pr = Math.max(24, snap.params.patchRadius * vp.scale);
      if (Math.hypot(x - px, y - py) <= pr) {
        // If clicking directly on an agent inside the patch, prefer agent selection only if very close to center and shift-held;
        // otherwise drag the patch smoothly!
        const hitAgent = snap.agents.find(
          (a) => Math.hypot(x - (vp.cx + a.x * vp.scale), y - (vp.cy + a.y * vp.scale)) < 12,
        );
        if (!hitAgent || Math.hypot(x - px, y - py) < 16) {
          draggingPatchRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          return;
        }
      }
    }

    // 2. Hit-test agents
    let bestId: number | null = null;
    let bestDist = 18;
    for (const a of snap.agents) {
      const ax = vp.cx + a.x * vp.scale;
      const ay = vp.cy + a.y * vp.scale;
      const d = Math.hypot(x - ax, y - ay);
      if (d < bestDist) {
        bestDist = d;
        bestId = a.id;
      }
    }
    onSelectAgent(bestId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingPatchRef.current) return;
    const [wx, wy] = toWorld(e.clientX, e.clientY);
    onMovePatch(Math.max(-1.05, Math.min(1.05, wx)), Math.max(-1.05, Math.min(1.05, wy)));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingPatchRef.current) {
      draggingPatchRef.current = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  return (
    <canvas
      ref={canvasRef}
      className="sr-l2-canvas"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      aria-label="Spirit Realm Level 1b single-functional canvas"
    />
  );
}
