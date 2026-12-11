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
  hasWideLeftPanel?: boolean;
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

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Draw a node that smoothly morphs from a concentric core/mask circle (wingMorph = 0)
 * into a swept winged bird (wingMorph = 1) with ZERO abrupt visual switch!
 */
function drawMorphingAgentShape(
  ctx: CanvasRenderingContext2D,
  ax: number,
  ay: number,
  r: number,
  heading: number,
  wingMorph: number,
  belief: number,
  expression: number,
  maskGap: number,
) {
  const m = clamp(wingMorph, 0, 1);
  if (m < 0.04) {
    // Pure perched orb: crisp concentric core (private belief) + thick outer mask ring (public speech)
    ctx.fillStyle = beliefColor(belief, 0.98);
    ctx.beginPath();
    ctx.arc(ax, ay, maskGap > 0.18 ? r - 2.6 : r - 1.7, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = beliefColor(expression, 1.0);
    ctx.lineWidth = maskGap > 0.18 ? 4.4 : 2.2;
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.stroke();
    return;
  }

  // Smooth 12-vertex interpolation between a circle of radius r and a sleek swept bird chevron!
  // Ordered around the unit circle in local heading frame: nose (0), upper leading edge, upper wingtip, tail notch, lower wingtip, lower leading edge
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
  ctx.fillStyle = beliefColor(belief, 0.97);
  ctx.fill();
  ctx.strokeStyle = beliefColor(expression, 0.99);
  ctx.lineWidth = maskGap > 0.18 ? 3.4 - 0.9 * smoothM : 2.1 - 0.8 * smoothM;
  ctx.stroke();
  ctx.restore();
}

function getViewport(
  w: number,
  h: number,
  hasRightPanel: boolean,
  hasWideLeftPanel: boolean,
): Viewport {
  const padLeft = w > 960 ? (hasWideLeftPanel ? 372 : 344) : 24;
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
  const latestSnapRef = useRef<EmergentSnapshot>(snapshot);
  const uiRef = useRef({ selectedId, hasRightPanel, hasWideLeftPanel });
  const bgCacheRef = useRef<{ canvas: HTMLCanvasElement; key: string } | null>(null);

  uiRef.current = { selectedId, hasRightPanel, hasWideLeftPanel };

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
    const { selectedId: selId, hasRightPanel: hasRight, hasWideLeftPanel: wideLeft } = uiRef.current;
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

    // 1. Cached Obsidian Backdrop + Subtle Spatial Grid
    const bgKey = `${cw}x${ch}@${dpr}:${hasRight ? 1 : 0}:${wideLeft ? 1 : 0}`;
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
    // Strictly CONTINUOUS visual blend scalars driven directly by live physics (ZERO binary mode switches!)
    const treePresence = curParams.authorityElevation
      ? clamp((metrics.hierarchyAsymmetry - 0.12) / 0.34, 0, 1)
      : 0;
    const hullPresence = clamp(1 - (metrics.hierarchyAsymmetry - 0.16) / 0.22, 0, 1);
    const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);

    // 1B. Soft Emergent Cluster Hulls — smoothly fade in as disconnected cliques separate, fade out when they merge!
    if (hullPresence > 0.02 && clusters.length >= 2) {
      for (const cl of clusters) {
        if (cl.size < 3) continue;
        const clFade =
          hullPresence *
          clamp((cl.size - 2) / 3, 0, 1) *
          clamp((Math.abs(cl.meanBelief) + 0.08) / 0.30, 0.25, 1);
        if (clFade < 0.02) continue;
        const [hx, hy] = toScreen(cl.x, cl.y, vp);
        const hr = Math.min(0.34, cl.radius) * vp.scale;
        const [r, g, b] = beliefRGB(cl.meanBelief);

        ctx.save();
        const grad = ctx.createRadialGradient(hx, hy, 8, hx, hy, hr);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${0.15 * clFade})`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(hx, hy, hr, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.42 * clFade})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(hx, hy, hr * 0.92, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.90 * clFade})`;
        ctx.textAlign = "center";
        // Clear semantic label: disconnected trust cluster tinted by its mean belief pole (+ vs −)
        const campTag =
          cl.meanBelief > 0.15
            ? `POLE + CLUSTER · ${cl.size}`
            : cl.meanBelief < -0.15
              ? `POLE − CLUSTER · ${cl.size}`
              : `CLIQUE · ${cl.size}`;
        const lx = Math.max(vp.padLeft + 54, Math.min(vp.w - vp.padRight - 54, hx));
        const rawLy = hy + hr * 0.92 + 14;
        const ly = rawLy > vp.h - vp.padBottom - 6 ? Math.max(vp.padTop + 14, hy - hr * 0.92 - 8) : rawLy;
        ctx.fillText(campTag, lx, ly);
        ctx.restore();
      }
    }

    // 2. Interactive Counter-Reality Beacon (Emerald + broadcast pole dot) OR Hunting Falcon (smoothly fades via beacon.strength!)
    if (beacon.active && beacon.strength > 0.02) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const bs = beacon.strength;
      const br = beacon.radius * vp.scale * (0.7 + 0.3 * bs);
      const isPred = beacon.mode === "predator";

      if (isPred) {
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, `rgba(244, 63, 94, ${0.26 * bs})`);
        grad.addColorStop(0.55, `rgba(249, 115, 22, ${0.08 * bs})`);
        grad.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.globalAlpha = bs;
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
        ctx.globalAlpha = bs;
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#fb923c";
        ctx.textAlign = "center";
        const labelY = by - br - 8 > vp.padTop + 12 ? by - br - 8 : by + br + 13;
        ctx.fillText("PREDATOR · DRAG", bx, labelY);
        ctx.restore();
      } else {
        // Emerald-mint outer aura (distinct from BOTH Red +1 and Blue −1 belief poles!),
        // with inner core colored by the empirical pole it currently broadcasts!
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
        grad.addColorStop(0, `rgba(52, 211, 153, ${0.26 * bs})`);
        grad.addColorStop(0.65, `rgba(52, 211, 153, ${0.07 * bs})`);
        grad.addColorStop(1, "rgba(52, 211, 153, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();

        ctx.save();
        ctx.globalAlpha = bs;
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.62)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = beliefColor(beacon.realityPole, 1.0);
        ctx.beginPath();
        ctx.arc(bx, by, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#6ee7b7";
        ctx.lineWidth = 2.0;
        ctx.stroke();

        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#6ee7b7";
        ctx.textAlign = "center";
        const labelY = by + br + 14 < vp.h - vp.padBottom - 4 ? by + br + 14 : by - br - 8;
        const poleSign = beacon.realityPole < 0 ? "−1" : "+1";
        ctx.fillText(`REALITY (${poleSign}) · DRAG`, bx, labelY);
        ctx.restore();
      }
    }

    // 3. Horizontal Peer Filaments (continuously dim from 0.22 -> 0.08 as directed tree presence rises!)
    const peerAlphaScale = 0.22 - 0.14 * treePresence;
    for (const e of edges) {
      if (e.isPrimaryBranch) continue;
      const a = agents[e.from];
      const b = agents[e.to];
      const [x1, y1] = toScreen(a.x, a.y, vp);
      const [x2, y2] = toScreen(b.x, b.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      const isCouncilPeer = treePresence > 0.25 && a.tierDepth === 0 && b.tierDepth === 0;
      ctx.strokeStyle = isTouchingSel
        ? "rgba(226, 232, 240, 0.55)"
        : isCouncilPeer
          ? `rgba(251, 191, 36, ${0.32 * treePresence * e.weight})`
          : beliefColor(0.5 * (a.expression + b.expression), peerAlphaScale * e.weight);
      ctx.lineWidth = isTouchingSel ? 1.5 : isCouncilPeer ? 1.4 : 0.9;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    // 4. Emergent Directed Branches — smoothly fade IN & thicken directly from live pairwise asymmetry (W_ij - W_ji)!
    for (const e of edges) {
      if (!e.isPrimaryBranch) continue;
      const child = agents[e.from];
      const parent = agents[e.to];
      const asymFade = clamp((e.asymmetry - 0.05) / 0.22, 0, 1);
      if (asymFade < 0.02) continue;
      const [px, py] = toScreen(parent.x, parent.y, vp);
      const [cx, cy] = toScreen(child.x, child.y, vp);
      const isTouchingSel = selId !== null && (e.from === selId || e.to === selId);

      // Curve strength grows smoothly with vertical tree anchor; straightens gently in Free Space!
      const curveMix = 0.52 * (0.25 + 0.75 * child.treeAnchor);
      const midY = py + (cy - py) * curveMix;
      const tierThickness = parent.tierDepth === 0 ? 3.2 : parent.tierDepth === 1 ? 2.1 : 1.35;
      const lw = (isTouchingSel ? tierThickness + 1.2 : tierThickness) * (0.55 + 0.45 * e.weight) * (0.4 + 0.6 * asymFade);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);

      if (child.maskGap > 0.18) {
        ctx.strokeStyle = `rgba(192, 132, 252, ${(isTouchingSel ? 0.96 : 0.84) * asymFade})`;
      } else if (isTouchingSel) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.96 * asymFade})`;
      } else {
        const grad = ctx.createLinearGradient(px, py, cx, cy);
        const topAlpha = (parent.tierDepth === 0 ? 0.88 : 0.76) * asymFade;
        const botAlpha = (parent.tierDepth === 0 ? 0.56 : 0.44) * asymFade;
        grad.addColorStop(0, beliefColor(parent.expression, topAlpha));
        grad.addColorStop(1, beliefColor(child.expression, botAlpha));
        ctx.strokeStyle = grad;
      }
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }

    // 5. Living Motion Trails — opacity scales CONTINUOUSLY with each agent's live wingMorph!
    for (const a of agents) {
      if (a.wingMorph < 0.06 || a.trail.length < 2) continue;
      const tLen = a.trail.length;
      const spScale = a.wingMorph;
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

    // 6. 24 Unlabeled Living Agents — smoothly morphing between perched core/mask orbs and swept wings!
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      const isSel = selId === a.id;
      const isApex = metrics.apexId === a.id && apexPresence > 0.05;
      const isIsolated = a.inTrust < 0.14 && a.outTrust < 0.22;

      const authBoost = isApex
        ? 6.5 * apexPresence
        : a.tierDepth === 0
          ? 3.2 * treePresence
          : a.tierDepth === 1
            ? 1.6 * treePresence
            : 0;
      const r = (isSel ? 9.8 : 8.2) + authBoost;

      ctx.save();

      // Subtle dashed uncertainty ring proportional to local variance sigma^2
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

      // Spontaneous PIMO violet aura (scales smoothly with maskGap!)
      if (a.maskGap > 0.16) {
        const pimoAlpha = clamp((a.maskGap - 0.16) / 0.18, 0, 1);
        ctx.strokeStyle = `rgba(192, 132, 252, ${Math.min(0.92, (0.45 + a.maskGap) * pimoAlpha)})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Emergent Apex golden halo (fades smoothly with apexPresence!)
      if (isApex) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.88 * apexPresence})`;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      drawMorphingAgentShape(
        ctx,
        ax,
        ay,
        r,
        a.heading,
        a.wingMorph,
        a.belief,
        a.expression,
        a.maskGap,
      );

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Crisp pill callouts ONLY for Apex, PIMO, Isolated, or Selected (zero occlusion!)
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
      } else if (isIsolated) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#6ee7b7";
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

    // 7. Expanding Catalyst Event Shockwave Ripples (pure crisp arcs, zero shadowBlur!)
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
  }, [drawFrame, snapshot, params, selectedId, hasRightPanel, hasWideLeftPanel]);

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
