import { useCallback, useEffect, useRef } from "react";
import {
  beliefVecColor,
  beliefVecRGB,
  clamp,
  type FieldParams,
  type FieldSnapshot,
  type TransparencyLayer,
} from "../engine/fieldEngine";

interface Props {
  snapshot: FieldSnapshot;
  params: FieldParams;
  selectedId: number | null;
  layer: TransparencyLayer;
  hasRightPanel: boolean;
  hasWideLeftPanel?: boolean;
  onSelect: (id: number | null) => void;
  onMoveBeacon: (x: number, y: number) => void;
  onDragBeaconState?: (dragging: boolean) => void;
  registerDraw?: (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => void;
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

function getViewport(
  w: number,
  h: number,
  hasRightPanel: boolean,
  hasWideLeftPanel: boolean,
): Viewport {
  const padLeft = w > 960 ? (hasWideLeftPanel ? 372 : 344) : 24;
  const padRight = hasRightPanel && w > 1060 ? 326 : 36;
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

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  width = 2,
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 4) return;
  const ang = Math.atan2(dy, dx);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  const head = Math.min(7, 3.5 + width);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawMorphingMind(
  ctx: CanvasRenderingContext2D,
  ax: number,
  ay: number,
  r: number,
  heading: number,
  wingMorph: number,
  bx: number,
  by: number,
  sx: number,
  sy: number,
  maskGap: number,
) {
  const m = clamp(wingMorph, 0, 1);
  if (m < 0.04) {
    ctx.fillStyle = beliefVecColor(bx, by, 0.98);
    ctx.beginPath();
    ctx.arc(ax, ay, maskGap > 0.18 ? r - 2.6 : r - 1.7, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = beliefVecColor(sx, sy, 1.0);
    ctx.lineWidth = maskGap > 0.18 ? 4.4 : 2.2;
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.stroke();
    return;
  }

  const wingPts: Array<[number, number]> = [
    [1.30, 0.0],
    [0.62, -0.24],
    [-0.12, -0.50],
    [-0.86, -0.76],
    [-0.62, -0.38],
    [-0.46, -0.16],
    [-0.36, 0.0],
    [-0.46, 0.16],
    [-0.62, 0.38],
    [-0.86, 0.76],
    [-0.12, 0.50],
    [0.62, 0.24],
  ];
  const n = wingPts.length;
  const smoothM = m * m * (3 - 2 * m);

  ctx.save();
  ctx.translate(ax, ay);
  ctx.rotate(heading);
  ctx.beginPath();
  for (let k = 0; k < n; k++) {
    const theta = (k / n) * Math.PI * 2;
    const cx = Math.cos(theta);
    const cy = -Math.sin(theta);
    const [wx, wy] = wingPts[k];
    const px = (cx + (wx - cx) * smoothM) * r;
    const py = (cy + (wy - cy) * smoothM) * r;
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = beliefVecColor(bx, by, 0.97);
  ctx.fill();
  ctx.strokeStyle = beliefVecColor(sx, sy, 0.99);
  ctx.lineWidth = maskGap > 0.18 ? 3.4 - 0.9 * smoothM : 2.1 - 0.8 * smoothM;
  ctx.stroke();
  ctx.restore();
}

export function FieldCanvas({
  snapshot,
  params,
  selectedId,
  layer,
  hasRightPanel,
  hasWideLeftPanel = false,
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
  const latestSnapRef = useRef<FieldSnapshot>(snapshot);
  const uiRef = useRef({ selectedId, layer, hasRightPanel, hasWideLeftPanel });
  const bgCacheRef = useRef<{ canvas: HTMLCanvasElement; key: string } | null>(null);

  uiRef.current = { selectedId, layer, hasRightPanel, hasWideLeftPanel };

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

  const drawFrame = useCallback((snap: FieldSnapshot, curParams: FieldParams) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    latestSnapRef.current = snap;
    const {
      selectedId: selId,
      layer: curLayer,
      hasRightPanel: hasRight,
      hasWideLeftPanel: wideLeft,
    } = uiRef.current;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = sizeRef.current.w;
    const ch = sizeRef.current.h;
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const vp = getViewport(cw, ch, hasRight, wideLeft);
    vpRef.current = vp;

    // 1. Cached Obsidian Backdrop + Subtle Dot Grid (zero per-frame gradient/grid recompute!)
    const bgKey = `${cw}x${ch}@${dpr}:${hasRight ? 1 : 0}:${wideLeft ? 1 : 0}`;
    if (!bgCacheRef.current || bgCacheRef.current.key !== bgKey) {
      const off = bgCacheRef.current?.canvas ?? document.createElement("canvas");
      off.width = targetW;
      off.height = targetH;
      const bctx = off.getContext("2d", { alpha: false });
      if (bctx) {
        bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const bg = bctx.createRadialGradient(
          vp.cx,
          vp.cy - 40,
          20,
          vp.cx,
          vp.cy,
          Math.max(cw, ch) * 0.72,
        );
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
    const treePresence = curParams.treeLayoutLens
      ? clamp((metrics.hierarchyAsymmetry - 0.12) / 0.34, 0, 1)
      : 0;
    const hullPresence = clamp(1 - (metrics.hierarchyAsymmetry - 0.16) / 0.22, 0, 1);
    const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);

    // 1B. Soft Multi-Hue Emergent Cluster Hulls (Millipus bundles OR Binary camps — fade smoothly!)
    if (hullPresence > 0.02 && clusters.length >= 2) {
      for (const cl of clusters) {
        if (cl.size < 3) continue;
        const mag = Math.hypot(cl.meanBx, cl.meanBy);
        const clFade =
          hullPresence * clamp((cl.size - 2) / 3, 0, 1) * clamp((mag + 0.08) / 0.32, 0.25, 1);
        if (clFade < 0.02) continue;
        const [hx, hy] = toScreen(cl.x, cl.y, vp);
        const hr = Math.min(0.34, cl.radius) * vp.scale;
        const [r, g, b] = beliefVecRGB(cl.meanBx, cl.meanBy);

        ctx.save();
        const grad = ctx.createRadialGradient(hx, hy, 8, hx, hy, hr);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${0.15 * clFade})`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(hx, hy, hr, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.44 * clFade})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 0.92, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.92 * clFade})`;
        ctx.textAlign = "center";
        const tag =
          metrics.dimensionality > 0.26 || clusters.length >= 3
            ? `BUNDLE · ${cl.size}`
            : `CAMP · ${cl.size}`;
        const lx = Math.max(vp.padLeft + 46, Math.min(vp.w - vp.padRight - 46, hx));
        const rawLy = hy + hr * 0.92 + 14;
        const ly =
          rawLy > vp.h - vp.padBottom - 6 ? Math.max(vp.padTop + 14, hy - hr * 0.92 - 8) : rawLy;
        ctx.fillText(tag, lx, ly);
        ctx.restore();
      }
    }

    // 2. Interactive Counter-Reality Beacon (Silver-White Ring + Broadcast Hue Core) OR Hunting Predator Falcon
    if (beacon.active && beacon.strength > 0.02) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const bs = beacon.strength;
      const br = beacon.radius * vp.scale * (0.7 + 0.3 * bs);
      const isPred = beacon.mode === "predator";

      if (isPred) {
        const h = clamp(beacon.predHostility, 0, 1);
        const isTamed = beacon.predConverted;
        const suscOn = curParams.predatorSusceptibility > 0.02;
        const [pr, pg, pb] = beliefVecRGB(beacon.predBx, beacon.predBy);
        const effBr = br * (0.56 + 0.44 * h);
        const auraR = Math.round(52 * (1 - h) + 244 * h);
        const auraG = Math.round(211 * (1 - h) + 63 * h);
        const auraB = Math.round(153 * (1 - h) + 94 * h);

        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, effBr);
        grad.addColorStop(0, `rgba(${auraR}, ${auraG}, ${auraB}, ${(0.18 + 0.10 * h) * bs})`);
        grad.addColorStop(0.55, `rgba(${suscOn ? pr : 249}, ${suscOn ? pg : 115}, ${suscOn ? pb : 22}, ${0.09 * bs})`);
        grad.addColorStop(1, `rgba(${auraR}, ${auraG}, ${auraB}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, effBr, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.globalAlpha = bs;
        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = isTamed
          ? "rgba(110, 231, 183, 0.55)"
          : `rgba(251, 146, 60, ${0.22 + 0.30 * h})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(bx, by, effBr, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        const pAng = Math.hypot(beacon.vx, beacon.vy) > 0.02 ? Math.atan2(beacon.vy, beacon.vx) : 0;
        ctx.translate(bx, by);
        ctx.rotate(pAng);
        ctx.beginPath();
        ctx.moveTo(13.5, 0);
        ctx.lineTo(-8.5, -8.5);
        ctx.lineTo(-3, 0);
        ctx.lineTo(-8.5, 8.5);
        ctx.closePath();
        // When susceptible, show the Predator's OWN live 2D belief color morphing toward the group!
        ctx.fillStyle = suscOn ? `rgb(${pr}, ${pg}, ${pb})` : "#f43f5e";
        ctx.fill();
        ctx.strokeStyle = isTamed ? "#6ee7b7" : h < 0.85 ? "#fdba74" : "#ffffff";
        ctx.lineWidth = isTamed ? 2.1 : 1.7;
        ctx.stroke();
        ctx.restore();

        ctx.save();
        ctx.globalAlpha = bs;
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const labelTxt = isTamed
          ? "CONVERTED · JOINED"
          : suscOn && h < 0.96
            ? `PREDATOR · H ${Math.round(h * 100)}%`
            : "PREDATOR · DRAG";
        const labelY = by - effBr - 10 > vp.padTop + 14 ? by - effBr - 10 : by + effBr + 14;
        if (isTamed) {
          const tw = ctx.measureText(labelTxt).width + 12;
          ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
          ctx.beginPath();
          ctx.roundRect(bx - tw / 2, labelY - 8, tw, 16, 8);
          ctx.fill();
          ctx.strokeStyle = "rgba(52, 211, 153, 0.65)";
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = "#6ee7b7";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(labelTxt, bx, labelY);
        } else {
          ctx.fillStyle = h < 0.85 ? "#fdba74" : "#fb923c";
          ctx.textAlign = "center";
          ctx.fillText(labelTxt, bx, labelY);
        }
        ctx.restore();

        // Multi-step G(pi) Predicted Intercept Reticle (PRED t+0.6s) while Predator is still hostile!
        if (curParams.enablePlanning && !isTamed) {
          const fx = clamp(beacon.x + beacon.vx * 0.6, -0.78, 0.78);
          const fy = clamp(beacon.y + beacon.vy * 0.6, -0.40, 0.40);
          const [sfx, sfy] = toScreen(fx, fy, vp);
          ctx.save();
          ctx.globalAlpha = 0.75 * bs * h;
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = "#fb923c";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(sfx, sfy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(sfx, sfy, 8, 0, Math.PI * 2);
          ctx.stroke();
          ctx.font = "600 8.5px ui-monospace, SFMono-Regular, monospace";
          ctx.fillStyle = "#fdba74";
          ctx.textAlign = "center";
          ctx.fillText("PRED t+0.6s", sfx, sfy - 12);
          ctx.restore();
        }
      } else {
        // Luminous Silver-White Counter-Reality Ring (orthogonal to 360° belief hues!)
        // Inner dot shows the exact empirical vector (targetBx, targetBy) it radiates!
        const [tr, tg, tb] = beliefVecRGB(beacon.targetBx, beacon.targetBy);
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, `rgba(241, 245, 249, ${0.22 * bs})`);
        grad.addColorStop(0.55, `rgba(${tr}, ${tg}, ${tb}, ${0.09 * bs})`);
        grad.addColorStop(1, "rgba(241, 245, 249, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.globalAlpha = bs;
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(226, 232, 240, 0.62)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = `rgb(${tr}, ${tg}, ${tb})`;
        ctx.beginPath();
        ctx.arc(bx, by, 7.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 2.0;
        ctx.stroke();

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#e2e8f0";
        ctx.textAlign = "center";
        const labelY = by + br + 14 < vp.h - vp.padBottom - 4 ? by + br + 14 : by - br - 8;
        ctx.fillText("COUNTER-REALITY · DRAG", bx, labelY);
        ctx.restore();
      }
    }

    // 3. Horizontal Peer Filaments (or Layer 2 Precision-Weighted Error Flux!)
    const peerAlphaScale = curLayer === 2 ? 0.08 : 0.22 - 0.14 * treePresence;
    for (const e of edges) {
      if (e.isPrimaryBranch) continue;
      const a = agents[e.from];
      const b = agents[e.to];
      const [x1, y1] = toScreen(a.x, a.y, vp);
      const [x2, y2] = toScreen(b.x, b.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      if (curLayer === 2) {
        // Predictive Silence: silent when errorFlux ~ 0, bright amber-coral when surprise spikes!
        const flux = clamp(e.errorFlux / 1.1, 0, 1);
        ctx.strokeStyle =
          flux > 0.12
            ? `rgba(251, 146, 60, ${0.22 + 0.72 * flux})`
            : "rgba(148, 163, 184, 0.07)";
        ctx.lineWidth = 0.8 + flux * 2.6;
      } else {
        const isCouncilPeer = treePresence > 0.25 && a.tierDepth === 0 && b.tierDepth === 0;
        ctx.strokeStyle = isTouchingSel
          ? "rgba(226, 232, 240, 0.55)"
          : isCouncilPeer
            ? `rgba(251, 191, 36, ${0.32 * treePresence * e.weight})`
            : beliefVecColor(0.5 * (a.sx + b.sx), 0.5 * (a.sy + b.sy), peerAlphaScale * e.weight);
        ctx.lineWidth = isTouchingSel ? 1.5 : isCouncilPeer ? 1.4 : 0.9;
      }
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    // 4. Emergent Directed Tapered Bezier Branches (fade smoothly from live W_ij - W_ji!)
    for (const e of edges) {
      if (!e.isPrimaryBranch) continue;
      const child = agents[e.from];
      const parent = agents[e.to];
      const asymFade = clamp((e.asymmetry - 0.05) / 0.22, 0, 1);
      if (asymFade < 0.02) continue;
      const [px, py] = toScreen(parent.x, parent.y, vp);
      const [cx, cy] = toScreen(child.x, child.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      const curveMix = 0.52 * (0.25 + 0.75 * child.treeAnchor);
      const midY = py + (cy - py) * curveMix;
      const tierThickness = parent.tierDepth === 0 ? 3.2 : parent.tierDepth === 1 ? 2.1 : 1.35;
      const lw =
        (isTouchingSel ? tierThickness + 1.2 : tierThickness) *
        (0.55 + 0.45 * e.weight) *
        (0.4 + 0.6 * asymFade);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);

      if (curLayer === 2) {
        const flux = clamp(e.errorFlux / 1.0, 0, 1);
        ctx.strokeStyle =
          flux > 0.14
            ? `rgba(251, 146, 60, ${(0.30 + 0.68 * flux) * asymFade})`
            : `rgba(148, 163, 184, ${0.18 * asymFade})`;
      } else if (child.maskGap > 0.18) {
        ctx.strokeStyle = `rgba(192, 132, 252, ${(isTouchingSel ? 0.96 : 0.84) * asymFade})`;
      } else if (isTouchingSel) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.96 * asymFade})`;
      } else {
        const grad = ctx.createLinearGradient(px, py, cx, cy);
        const topAlpha = (parent.tierDepth === 0 ? 0.88 : 0.76) * asymFade;
        const botAlpha = (parent.tierDepth === 0 ? 0.56 : 0.44) * asymFade;
        grad.addColorStop(0, beliefVecColor(parent.sx, parent.sy, topAlpha));
        grad.addColorStop(1, beliefVecColor(child.sx, child.sy, botAlpha));
        ctx.strokeStyle = grad;
      }
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }

    // 5. Multi-Step G(pi) Imagined-Future Ghost Arcs (for selected mind, or closest threatened minds!)
    if (curParams.enablePlanning) {
      for (const a of agents) {
        if (!a.alive || !a.plan || a.plan.spatialRollouts.length === 0) continue;
        const showThis = selId === a.id || (selId === null && a.id % 3 === 0);
        if (!showThis) continue;
        for (const r of a.plan.spatialRollouts) {
          if (r.points.length < 2) continue;
          ctx.save();
          ctx.strokeStyle = r.chosen
            ? "rgba(56, 189, 248, 0.85)"
            : "rgba(148, 163, 184, 0.24)";
          ctx.lineWidth = r.chosen ? 2.0 : 1.0;
          ctx.setLineDash(r.chosen ? [] : [3, 3]);
          ctx.beginPath();
          const [x0, y0] = toScreen(r.points[0].x, r.points[0].y, vp);
          ctx.moveTo(x0, y0);
          for (let k = 1; k < r.points.length; k++) {
            const [xk, yk] = toScreen(r.points[k].x, r.points[k].y, vp);
            ctx.lineTo(xk, yk);
          }
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // 6. Living Motion Trails (scaled smoothly by wingMorph!)
    for (const a of agents) {
      if (!a.alive || a.wingMorph < 0.06 || a.trail.length < 2) continue;
      const tLen = a.trail.length;
      const spScale = a.wingMorph;
      for (let b = 0; b < 3; b++) {
        const sIdx = Math.floor((b * (tLen - 1)) / 3);
        const eIdx = Math.floor(((b + 1) * (tLen - 1)) / 3);
        if (eIdx <= sIdx) continue;
        const frac = (b + 1) / 3;
        ctx.strokeStyle = beliefVecColor(a.bx, a.by, frac * 0.34 * spScale);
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

    // 7. 24 100%-Exchangeable Minds (Morphing Orbs <-> Swept Wings + X-Ray Overlays!)
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      if (!a.alive) {
        // Ghosted knocked-out casualty marker
        ctx.save();
        ctx.strokeStyle = "rgba(244, 63, 94, 0.42)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax - 5, ay - 5);
        ctx.lineTo(ax + 5, ay + 5);
        ctx.moveTo(ax + 5, ay - 5);
        ctx.lineTo(ax - 5, ay + 5);
        ctx.stroke();
        ctx.restore();
        continue;
      }

      const isSel = selId === a.id;
      const isApex = metrics.apexId === a.id && apexPresence > 0.05;
      const isApostate = a.stage === "apostate";
      const isPomo = a.stage === "pomo";
      const isIsolated = a.inTrust < 0.20 && a.outTrust < 0.24;

      const authBoost = isApex
        ? 6.5 * apexPresence
        : isApostate
          ? 2.2
          : a.tierDepth === 0
            ? 3.2 * treePresence
            : a.tierDepth === 1
              ? 1.6 * treePresence
              : 0;
      const r = (isSel ? 9.8 : 8.2) + authBoost;

      ctx.save();

      // Endogenous Apostate counter-belief radiation field + fiery warning halo!
      if (isApostate) {
        const radR = Math.max(r + 18, 0.145 * vp.scale * (0.55 + 0.45 * a.hostility));
        const aGrad = ctx.createRadialGradient(ax, ay, r * 0.5, ax, ay, radR);
        aGrad.addColorStop(0, `rgba(249, 115, 22, ${0.24 * a.hostility})`);
        aGrad.addColorStop(0.65, `rgba(244, 63, 94, ${0.09 * a.hostility})`);
        aGrad.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = aGrad;
        ctx.beginPath();
        ctx.arc(ax, ay, radR, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = `rgba(251, 146, 60, ${0.58 * a.hostility})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(ax, ay, radR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = "#fb923c";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Layer 1 (Forces): Live kinetic gradient arrows on selected mind (or representative active minds)
      if (curLayer === 1 && (isSel || (selId === null && a.id % 4 === 0))) {
        const sK = 26;
        drawArrow(
          ctx,
          ax,
          ay,
          ax + clamp(a.decomp.kinFlock.x * sK, -52, 52),
          ay + clamp(a.decomp.kinFlock.y * sK, -52, 52),
          "#38bdf8",
          1.8,
        );
        drawArrow(
          ctx,
          ax,
          ay,
          ax + clamp(a.decomp.kinBeacon.x * sK, -64, 64),
          ay + clamp(a.decomp.kinBeacon.y * sK, -64, 64),
          "#fb923c",
          2.2,
        );
        if (Math.hypot(a.decomp.kinTree.x, a.decomp.kinTree.y) > 0.15) {
          drawArrow(
            ctx,
            ax,
            ay,
            ax + clamp(a.decomp.kinTree.x * sK, -48, 48),
            ay + clamp(a.decomp.kinTree.y * sK, -48, 48),
            "#fbbf24",
            1.6,
          );
        }
      }

      // Layer 2 (Errors): Surprise pulse halo
      if (curLayer === 2 && a.decomp.xiWorld + a.decomp.xiMask > 0.45) {
        const er = r + 5 + Math.min(12, (a.decomp.xiWorld + a.decomp.xiMask) * 1.4);
        ctx.strokeStyle = "rgba(251, 146, 60, 0.55)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(ax, ay, er, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Dashed uncertainty halo proportional to sigma^2
      if (isSel || a.sigma2 > 0.42) {
        const sigR = r + 3.5 + a.sigma2 * 8;
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = `rgba(148, 163, 184, ${isSel ? 0.65 : 0.28 * a.sigma2})`;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(ax, ay, sigR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Spontaneous PIMO violet aura
      if (a.maskGap > 0.16) {
        const pimoAlpha = clamp((a.maskGap - 0.16) / 0.18, 0, 1);
        ctx.strokeStyle = `rgba(192, 132, 252, ${Math.min(0.92, (0.45 + a.maskGap) * pimoAlpha)})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Emergent Apex golden halo
      if (isApex) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.88 * apexPresence})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Predator hit flash ring
      if (a.hitFlash > 0.05) {
        ctx.strokeStyle = `rgba(244, 63, 94, ${a.hitFlash})`;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 7, 0, Math.PI * 2);
        ctx.stroke();
      }

      drawMorphingMind(ctx, ax, ay, r, a.heading, a.wingMorph, a.bx, a.by, a.sx, a.sy, a.maskGap);

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (isApex) {
        ctx.globalAlpha = apexPresence;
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
      } else if (isApostate) {
        const txt = `APOSTATE · #${a.id}`;
        ctx.font = "650 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 12;
        ctx.fillStyle = "rgba(7, 11, 20, 0.90)";
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2, ay - r - 25, tw, 16, 8);
        ctx.fill();
        ctx.strokeStyle = "rgba(251, 146, 60, 0.82)";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = "#fdba74";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ax, ay - r - 17);
      } else if (isPomo) {
        const txt = `POMO · #${a.id}`;
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = "rgba(7, 11, 20, 0.86)";
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2, ay + r + 7, tw, 15, 7);
        ctx.fill();
        ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "#e2e8f0";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ax, ay + r + 14.5);
      } else if (isIsolated) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#e2e8f0";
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
        ctx.fillText(`Mind #${a.id}`, ax, ay + r + 15);
      }
      ctx.restore();
    }

    // 8. Expanding Catalyst Event Shockwave Ripples
    for (const rip of snap.ripples) {
      const u = clamp(rip.age / rip.duration, 0, 1);
      const fade = (1 - u) * (1 - u);
      if (fade < 0.02) continue;
      const [rx, ry] = toScreen(rip.x, rip.y, vp);
      const radius = (0.04 + 0.34 * Math.pow(u, 0.72)) * vp.scale;

      ctx.save();
      ctx.strokeStyle = `rgba(${rip.color}, ${0.85 * fade})`;
      ctx.lineWidth = 2.4 * (1 - 0.5 * u);
      ctx.beginPath();
      ctx.arc(rx, ry, radius, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = `rgba(${rip.color}, ${0.38 * fade})`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(rx, ry, radius * 0.62, 0, Math.PI * 2);
      ctx.stroke();

      if (u < 0.78) {
        ctx.font = "650 10px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${rip.color}, ${Math.min(1, fade * 1.4)})`;
        ctx.textAlign = "center";
        const ty = Math.max(vp.padTop + 14, ry - radius * 0.45 - 12);
        ctx.fillText(`⚡ ${rip.label}`, rx, ty);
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
  }, [drawFrame, snapshot, params, selectedId, layer, hasRightPanel, hasWideLeftPanel]);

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
      if (!a.alive) continue;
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
      onMoveBeacon(clamp(wx, -0.78, 0.78), clamp(wy, -0.38, 0.38));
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
    onMoveBeacon(clamp(wx, -0.78, 0.78), clamp(wy, -0.38, 0.38));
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
