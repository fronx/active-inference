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
  onDragBeaconState?: (dragging: boolean) => void;
  registerDraw?: (fn: ((snap: EmergentSnapshot, p: EmergentParams) => void) | null) => void;
}

interface Viewport {
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
}

function beliefRGB(val: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, val));
  const u = Math.pow(Math.abs(t), 0.62);
  if (t < 0) {
    return [
      Math.round(148 + (34 - 148) * u),
      Math.round(163 + (211 - 163) * u),
      Math.round(184 + (238 - 184) * u),
    ];
  }
  return [
    Math.round(148 + (244 - 148) * u),
    Math.round(163 + (63 - 163) * u),
    Math.round(184 + (94 - 184) * u),
  ];
}

function beliefColor(val: number, alpha = 1): string {
  const [r, g, b] = beliefRGB(val);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function getViewport(w: number, h: number, hasRightPanel: boolean): Viewport {
  const padLeft = w > 960 ? 344 : 24;
  const padRight = hasRightPanel && w > 1060 ? 314 : 36;
  const padTop = 94;
  const padBottom = 94;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const scale = Math.min(usableW / 2.18, usableH / 1.32);
  return {
    w,
    h,
    cx: padLeft + usableW / 2,
    cy: padTop + usableH / 2,
    scale,
    padLeft,
    padRight,
    padTop,
    padBottom,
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
  onDragBeaconState,
  registerDraw,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingBeaconRef = useRef(false);
  const vpRef = useRef<Viewport>({
    w: 1200,
    h: 760,
    cx: 600,
    cy: 380,
    scale: 420,
    padLeft: 344,
    padRight: 36,
    padTop: 94,
    padBottom: 94,
  });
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

    // 1. Cached Obsidian Backdrop + Subtle Spatial Grid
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

    const { agents, edges, clusters, metrics, beacon } = snap;
    const isPyramid = curParams.authorityElevation && metrics.hierarchyAsymmetry > 0.26 && metrics.treeDepth >= 1;

    // 1B. Soft Emergent Tribal Cluster Hulls (ONLY when 2+ self-made camps separate!)
    if (!isPyramid && clusters.length >= 2) {
      for (const cl of clusters) {
        if (cl.size < 3) continue;
        const [hx, hy] = toScreen(cl.x, cl.y, vp);
        const hr = Math.min(0.38, cl.radius) * vp.scale;
        const [r, g, b] = beliefRGB(cl.meanBelief);

        ctx.save();
        const grad = ctx.createRadialGradient(hx, hy, 8, hx, hy, hr);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0.16)`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(hx, hy, hr, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.42)`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 0.92, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.90)`;
        ctx.textAlign = "center";
        const campTag =
          cl.meanBelief > 0.15
            ? `RED CAMP · ${cl.size}`
            : cl.meanBelief < -0.15
              ? `BLUE CAMP · ${cl.size}`
              : `CLIQUE · ${cl.size}`;
        const lx = Math.max(vp.padLeft + 46, Math.min(vp.w - vp.padRight - 46, hx));
        const rawLy = hy + hr * 0.92 + 14;
        const ly = rawLy > vp.h - vp.padBottom - 6 ? Math.max(vp.padTop + 14, hy - hr * 0.92 - 8) : rawLy;
        ctx.fillText(campTag, lx, ly);
        ctx.restore();
      }
    }

    // 2. Interactive Reality Beacon OR Hunting Falcon
    if (beacon.active) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const br = beacon.radius * vp.scale;
      const isPred = beacon.mode === "predator";

      if (isPred) {
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, "rgba(244, 63, 94, 0.26)");
        grad.addColorStop(0.55, "rgba(249, 115, 22, 0.08)");
        grad.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = "rgba(251, 146, 60, 0.45)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        const pAng = Math.hypot(beacon.vx, beacon.vy) > 0.02 ? Math.atan2(beacon.vy, beacon.vx) : 0;
        ctx.translate(bx, by);
        ctx.rotate(pAng);
        ctx.beginPath();
        ctx.moveTo(13, 0);
        ctx.lineTo(-8.5, -8.5);
        ctx.lineTo(-3, 0);
        ctx.lineTo(-8.5, 8.5);
        ctx.closePath();
        ctx.fillStyle = "#f43f5e";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();

        ctx.save();
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#fb923c";
        ctx.textAlign = "center";
        const labelY = by - br - 8 > vp.padTop + 12 ? by - br - 8 : by + br + 13;
        ctx.fillText("PREDATOR · DRAG", bx, labelY);
        ctx.restore();
      } else {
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
        ctx.arc(bx, by, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#67e8f9";
        ctx.textAlign = "center";
        const labelY = by + br + 14 < vp.h - vp.padBottom - 4 ? by + br + 14 : by - br - 8;
        ctx.fillText("REALITY · DRAG", bx, labelY);
        ctx.restore();
      }
    }

    // 3. Subtle Horizontal Peer Filaments (faded down when a pyramid emerges so branches shine cleanly!)
    const peerAlphaScale = isPyramid ? 0.09 : 0.22;
    for (const e of edges) {
      if (e.isPrimaryBranch) continue;
      const a = agents[e.from];
      const b = agents[e.to];
      const [x1, y1] = toScreen(a.x, a.y, vp);
      const [x2, y2] = toScreen(b.x, b.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      const isCouncilPeer = isPyramid && a.tierDepth === 0 && b.tierDepth === 0;
      ctx.strokeStyle = isTouchingSel
        ? "rgba(226, 232, 240, 0.55)"
        : isCouncilPeer
          ? `rgba(251, 191, 36, ${0.32 * e.weight})`
          : beliefColor(0.5 * (a.expression + b.expression), peerAlphaScale * e.weight);
      ctx.lineWidth = isTouchingSel ? 1.5 : isCouncilPeer ? 1.4 : 0.9;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    // 4. Clean Organic Curved Branches for the EMERGENT MULTI-TIER SPANNING TREE (ZERO arrowhead beards!)
    for (const e of edges) {
      if (!e.isPrimaryBranch) continue;
      const child = agents[e.from];
      const parent = agents[e.to];
      const [px, py] = toScreen(parent.x, parent.y, vp);
      const [cx, cy] = toScreen(child.x, child.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      // Smooth organic Bezier tree branch (thick near apex/parent, slender near leaves!)
      const midY = py + (cy - py) * 0.52;
      const tierThickness = parent.tierDepth === 0 ? 3.2 : parent.tierDepth === 1 ? 2.1 : 1.35;
      const lw = (isTouchingSel ? tierThickness + 1.2 : tierThickness) * (0.65 + 0.45 * e.weight);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);

      if (child.maskGap > 0.18) {
        // Violet branch glow when a peripheral node is hiding behind a PIMO mask!
        ctx.strokeStyle = `rgba(192, 132, 252, ${isTouchingSel ? 0.96 : 0.84})`;
      } else if (isTouchingSel) {
        ctx.strokeStyle = "rgba(251, 191, 36, 0.96)";
      } else {
        const grad = ctx.createLinearGradient(px, py, cx, cy);
        const topAlpha = parent.tierDepth === 0 ? 0.88 : 0.76;
        const botAlpha = parent.tierDepth === 0 ? 0.56 : 0.44;
        grad.addColorStop(0, beliefColor(parent.expression, topAlpha));
        grad.addColorStop(1, beliefColor(child.expression, botAlpha));
        ctx.strokeStyle = grad;
      }
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }

    // 5. Living Motion Trails (ONLY when genuinely flying free — NEVER on anchored pyramid nodes!)
    for (const a of agents) {
      const isIso = a.inTrust < 0.14 && a.outTrust < 0.22;
      if (isPyramid && !isIso) continue;
      const sp = Math.hypot(a.vx, a.vy);
      const tLen = a.trail.length;
      if (sp < 0.07 || tLen < 2) continue;
      const spScale = Math.min(1, sp * 3.2);
      for (let b = 0; b < 3; b++) {
        const sIdx = Math.floor((b * (tLen - 1)) / 3);
        const eIdx = Math.floor(((b + 1) * (tLen - 1)) / 3);
        if (eIdx <= sIdx) continue;
        const frac = (b + 1) / 3;
        ctx.strokeStyle = beliefColor(a.belief, frac * 0.34 * spScale);
        ctx.lineWidth = 0.8 + frac * 1.5;
        ctx.beginPath();
        const [x0, y0] = toScreen(a.trail[sIdx].x, a.trail[sIdx].y, vp);
        ctx.moveTo(x0, y0);
        for (let k = sIdx + 1; k <= eIdx; k++) {
          const [xk, yk] = toScreen(a.trail[k].x, a.trail[k].y, vp);
          ctx.lineTo(xk, yk);
        }
        ctx.stroke();
      }
    }

    // 6. 24 Unlabeled Living Agents (Directional Wings in Flight · Core/Mask Circles in Pyramid)
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      const isSel = selId === a.id;
      const isApex = metrics.apexId === a.id;
      const isIsolated = a.inTrust < 0.14 && a.outTrust < 0.22;
      const sp = Math.hypot(a.vx, a.vy);
      // Connected tree members stay crisp concentric circles (showing PIMO inner/outer contrast cleanly);
      // free flocks, orbiting tribes, Free Space, and excommunicated nodes take flight as directional wings!
      const isFlying = (!isPyramid || isIsolated) && sp > 0.08;

      const authBoost = isApex ? 6.5 : a.tierDepth === 0 && isPyramid ? 3.5 : a.tierDepth === 1 && isPyramid ? 1.8 : 0;
      const r = (isSel ? 9.8 : 8.2) + authBoost;

      ctx.save();

      // Subtle dashed uncertainty ring ONLY when uncertain (high sigma^2) or selected
      if (isSel || a.sigma2 > 0.42) {
        const sigR = r + 3.5 + a.sigma2 * 8;
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = `rgba(56, 189, 248, ${isSel ? 0.65 : 0.26 * a.sigma2})`;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(ax, ay, sigR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Spontaneous PIMO violet aura
      if (a.maskGap > 0.18) {
        ctx.strokeStyle = `rgba(192, 132, 252, ${Math.min(0.92, 0.45 + a.maskGap)})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Emergent Apex golden halo
      if (isApex) {
        ctx.strokeStyle = "rgba(251, 191, 36, 0.88)";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (isFlying) {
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
        ctx.fillStyle = beliefColor(a.belief, 0.96);
        ctx.fill();
        ctx.strokeStyle = beliefColor(a.expression, 0.98);
        ctx.lineWidth = a.maskGap > 0.18 ? 2.4 : 1.25;
        ctx.stroke();
        ctx.restore();
      } else {
        // Crisp concentric core (private belief) + thick outer mask ring (public speech)!
        ctx.fillStyle = beliefColor(a.belief, 0.98);
        ctx.beginPath();
        ctx.arc(ax, ay, a.maskGap > 0.18 ? r - 2.6 : r - 1.7, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = beliefColor(a.expression, 1.0);
        ctx.lineWidth = a.maskGap > 0.18 ? 4.4 : 2.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Crisp pill callouts ONLY for Apex, PIMO, Isolated, or Selected (zero occlusion!)
      if (isApex) {
        const txt = `SELF-MADE APEX · #${a.id}`;
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 12;
        ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2, ay - r - 26, tw, 16, 8);
        ctx.fill();
        ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "#fde68a";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ax, ay - r - 17.5);
      } else if (isIsolated) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#67e8f9";
        ctx.textAlign = "center";
        ctx.fillText("OUT · FREE", ax, ay + r + 14);
      } else if (isSel && a.maskGap > 0.18) {
        const txt = `PIMO · #${a.id}`;
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2, ay - r - 24, tw, 15, 7);
        ctx.fill();
        ctx.strokeStyle = "rgba(192, 132, 252, 0.65)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "#e9d5ff";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ax, ay - r - 16.5);
      } else if (a.maskGap > 0.22 && selId === null) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#d8b4fe";
        ctx.textAlign = "center";
        ctx.fillText("PIMO MASK", ax, ay - r - 10);
      } else if (isSel) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center";
        ctx.fillText(`Agent #${a.id}`, ax, ay + r + 15);
      }
      ctx.restore();
    }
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
        onDragBeaconState?.(true);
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
      onDragBeaconState?.(true);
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
