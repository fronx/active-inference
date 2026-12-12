import { useCallback, useEffect, useRef, useState } from "react";
import {
  beliefVecColor,
  beliefVecRGB,
  clamp,
  FIELD_N,
  hasCustomAgentOverrides,
  sigma2ToConfidence,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import type { ContextMenuState } from "./NodeContextMenu";
import type { FieldEntitySelection } from "./SelectionDock";
import { hoverKey, type HoverTarget } from "./mapHover";
import { MapHoverTooltip } from "./MapHoverTooltip";

export type ViewProjection = "space" | "belief" | "tree";

interface Props {
  snapshot: FieldSnapshot;
  params: FieldParams;
  selectedIds: number[];
  selectedEntity?: FieldEntitySelection | null;
  showForces: boolean;
  showErrors: boolean;
  projection: ViewProjection;
  hasRightPanel: boolean;
  leftPanelInsetPx?: number;
  onSelect: (id: number | null, toggle?: boolean) => void;
  onSelectMany?: (ids: number[], additive?: boolean) => void;
  onSelectEntity?: (entity: FieldEntitySelection | null) => void;
  onOpenContextMenu?: (menu: ContextMenuState | null) => void;
  onMoveBeacon: (x: number, y: number) => void;
  onDragBeaconState?: (dragging: boolean) => void;
  onDragBelief?: (agentId: number | null, bx?: number, by?: number) => void;
  onAddInfluence?: (x: number, y: number) => void;
  onMoveInfluence?: (id: number, x: number, y: number) => void;
  onDragInfluenceBelief?: (id: number, bx: number, by: number) => void;
  onDragCitizen?: (id: number | null, x?: number, y?: number) => void;
  registerDraw?: (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => void;
  registerScreenToWorld?: (
    fn: ((clientX: number, clientY: number) => [number, number] | null) | null,
  ) => void;
}

interface Viewport {
  w: number;
  h: number;
  baseCx: number;
  baseCy: number;
  baseScale: number;
  cx: number;
  cy: number;
  scale: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
}

interface CameraState {
  zoom: number;
  panX: number;
  panY: number;
}

function getViewport(
  w: number,
  h: number,
  hasRightPanel: boolean,
  leftPanelInsetPx: number,
  cam: CameraState,
): Viewport {
  const padLeft = w > 960 ? leftPanelInsetPx : 24;
  // Flush layout: 288px right dock; top bar (48px) + map toolbar above, only a hint line below
  const padRight = hasRightPanel && w > 1060 ? 300 : 36;
  const padTop = 96;
  const padBottom = 44;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const baseScale = Math.min(usableW / 2.08, usableH / 1.18);
  const baseCx = padLeft + usableW / 2;
  const baseCy = padTop + usableH / 2;
  return {
    w,
    h,
    baseCx,
    baseCy,
    baseScale,
    cx: baseCx + cam.panX,
    cy: baseCy + cam.panY,
    scale: baseScale * cam.zoom,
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
  // Ultra-fast 2-ring bioluminescent optical halation (zero shadowBlur!)
  ctx.fillStyle = beliefVecColor(sx, sy, 0.11);
  ctx.beginPath();
  ctx.arc(ax, ay, r * 1.95, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = beliefVecColor(bx, by, 0.15);
  ctx.beginPath();
  ctx.arc(ax, ay, r * 1.38, 0, Math.PI * 2);
  ctx.fill();

  if (m < 0.04) {
    ctx.fillStyle = beliefVecColor(bx, by, 0.94);
    ctx.beginPath();
    ctx.arc(ax, ay, maskGap > 0.18 ? r - 2.6 : r - 1.6, 0, Math.PI * 2);
    ctx.fill();

    // Subtle translucent cellular nucleus specular sheen
    ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
    ctx.beginPath();
    ctx.arc(ax - r * 0.24, ay - r * 0.24, Math.max(1.5, r * 0.24), 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = beliefVecColor(sx, sy, 1.0);
    ctx.lineWidth = maskGap > 0.18 ? 4.4 : 2.3;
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
  ctx.fillStyle = beliefVecColor(bx, by, 0.94);
  ctx.fill();
  ctx.strokeStyle = beliefVecColor(sx, sy, 0.99);
  ctx.lineWidth = maskGap > 0.18 ? 3.4 - 0.9 * smoothM : 2.1 - 0.75 * smoothM;
  ctx.stroke();

  // Translucent luminous spine/core highlight so swimming organisms glow cleanly
  ctx.fillStyle = "rgba(255, 255, 255, 0.34)";
  ctx.beginPath();
  ctx.arc(r * 0.22 * smoothM, 0, Math.max(1.4, r * 0.20), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

const BELIEF_PLANE_R = 0.34;

/**
 * Pure read-only camera projection: maps the exact same live simulation state onto
 * Interaction Space (x, y), Semantic Belief Space (b_x, b_y), or Read-Only Hierarchy Tree.
 * NEVER writes back to the physics engine.
 */
function computeProjectionTargets(
  snap: FieldSnapshot,
  projection: ViewProjection,
  outX: Float64Array,
  outY: Float64Array,
): { maxTier: number } {
  const { agents } = snap;
  const N = agents.length;

  if (projection === "space") {
    for (let i = 0; i < N; i++) {
      outX[i] = agents[i].x;
      outY[i] = agents[i].y;
    }
    return { maxTier: snap.metrics.treeDepth };
  }

  if (projection === "belief") {
    for (let i = 0; i < N; i++) {
      const a = agents[i];
      // Tiny deterministic halo jitter so consensus clusters shimmer as distinct readable minds
      const jAng = i * 2.3999632;
      const jRad = 0.011 * (0.4 + 0.6 * ((i % 5) / 4));
      outX[i] = clamp(a.bx * BELIEF_PLANE_R + Math.cos(jAng) * jRad, -0.58, 0.58);
      outY[i] = clamp(-a.by * BELIEF_PLANE_R + Math.sin(jAng) * jRad, -0.37, 0.37);
    }
    return { maxTier: snap.metrics.treeDepth };
  }

  // projection === "tree" (100% read-only top-down canopy projection from emergent parentId & tierDepth)
  let maxDepth = 0;
  const byDepth: number[][] = [];
  const outcasts: number[] = [];

  for (let i = 0; i < N; i++) {
    const a = agents[i];
    if (!a.alive) {
      outX[i] = a.x;
      outY[i] = a.y;
      continue;
    }
    const isOutcast =
      a.stage === "apostate" ||
      a.stage === "pomo" ||
      (a.parentId < 0 && a.inTrust < 0.20 && a.outTrust < 0.24);
    if (isOutcast) {
      outcasts.push(i);
      continue;
    }
    const d = a.tierDepth;
    if (d > maxDepth) maxDepth = d;
    while (byDepth.length <= d) byDepth.push([]);
    byDepth[d].push(i);
  }

  // If the collective is completely flat (e.g. Living Flock / 2D Plurality), keep spatial positions cleanly
  if (maxDepth === 0) {
    for (let i = 0; i < N; i++) {
      outX[i] = agents[i].x;
      outY[i] = agents[i].y;
    }
    return { maxTier: 0 };
  }

  const totalLevels = Math.max(1, maxDepth);
  for (let d = 0; d <= maxDepth; d++) {
    const row = byDepth[d] ?? [];
    row.sort((ia, ib) => {
      const pa = agents[ia].parentId;
      const pb = agents[ib].parentId;
      const xa = pa >= 0 ? outX[pa] : agents[ia].x;
      const xb = pb >= 0 ? outX[pb] : agents[ib].x;
      return Math.abs(xa - xb) > 0.02 ? xa - xb : ia - ib;
    });
    const count = row.length;
    const width = d === 0 ? Math.min(0.42, (count - 1) * 0.22) : Math.min(1.20, (count - 1) * 0.17);
    const yLevel = -0.30 + (d / totalLevels) * 0.56;
    for (let idx = 0; idx < count; idx++) {
      const id = row[idx];
      const pa = agents[id].parentId;
      const frac = count === 1 ? 0 : idx / (count - 1) - 0.5;
      const arch = d > 0 ? (0.25 - frac * frac) * 0.045 : 0;
      if (d >= 2 && count <= 2 && pa >= 0) {
        const offset = count === 1 ? 0 : idx === 0 ? -0.09 : 0.09;
        outX[id] = clamp(outX[pa] + offset, -0.64, 0.64);
      } else {
        outX[id] = frac * width;
      }
      outY[id] = clamp(yLevel - arch, -0.33, 0.30);
    }
  }

  // Park shunned POMOs / Apostates cleanly below the outer rim so they never crowd the Apex row
  for (let k = 0; k < outcasts.length; k++) {
    const id = outcasts[k];
    const frac = outcasts.length === 1 ? 0 : k / (outcasts.length - 1) - 0.5;
    outX[id] = frac * Math.min(0.85, (outcasts.length - 1) * 0.18);
    outY[id] = 0.34;
  }

  return { maxTier: maxDepth };
}

export function FieldCanvas({
  snapshot,
  params,
  selectedIds,
  selectedEntity = null,
  showForces,
  showErrors,
  projection,
  hasRightPanel,
  leftPanelInsetPx = 372,
  onSelect,
  onSelectMany,
  onSelectEntity,
  onOpenContextMenu,
  onMoveBeacon,
  onDragBeaconState,
  onDragBelief,
  onAddInfluence,
  onMoveInfluence,
  onDragInfluenceBelief,
  onDragCitizen,
  registerDraw,
  registerScreenToWorld,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingBeaconRef = useRef(false);
  const draggingBeliefIdRef = useRef<number | null>(null);
  const draggingInfIdRef = useRef<number | null>(null);
  const draggingInfBeliefIdRef = useRef<number | null>(null);
  const draggingCitizenIdRef = useRef<number | null>(null);
  const marqueeRef = useRef<{
    active: boolean;
    additive: boolean;
    isShiftOnly: boolean;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  }>({ active: false, additive: false, isShiftOnly: false, x0: 0, y0: 0, x1: 0, y1: 0 });
  const panningRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  }>({ active: false, moved: false, startX: 0, startY: 0, startPanX: 0, startPanY: 0 });
  const camRef = useRef<CameraState>({ zoom: 1, panX: 0, panY: 0 });
  const [camUi, setCamUi] = useState<{ zoom: number; moved: boolean }>({ zoom: 1, moved: false });
  /** What the pointer rests on (agent, link, outsider, beacon, influence) and where, for the hover tooltip */
  const [hover, setHover] = useState<{ t: HoverTarget; x: number; y: number } | null>(null);
  const vpRef = useRef<Viewport>({
    w: 1200,
    h: 760,
    baseCx: 600,
    baseCy: 380,
    baseScale: 420,
    cx: 600,
    cy: 380,
    scale: 420,
    padLeft: 344,
    padRight: 316,
    padTop: 94,
    padBottom: 94,
  });
  const sizeRef = useRef<{ w: number; h: number }>({ w: 1200, h: 760 });
  const latestSnapRef = useRef<FieldSnapshot>(snapshot);
  const uiRef = useRef({
    selectedIds,
    selectedEntity,
    showForces,
    showErrors,
    projection,
    hasRightPanel,
    leftPanelInsetPx,
  });
  const bgCacheRef = useRef<{ canvas: HTMLCanvasElement; key: string } | null>(null);
  const membranesRef = useRef<{
    lastT: number;
    items: Array<{
      x: number;
      y: number;
      r: number;
      bx: number;
      by: number;
      opacity: number;
    }>;
  }>({ lastT: 0, items: [] });
  const dispRef = useRef<{
    x: Float64Array;
    y: Float64Array;
    tx: Float64Array;
    ty: Float64Array;
    init: boolean;
    lastProj: ViewProjection;
    morphFrames: number;
  }>({
    x: new Float64Array(FIELD_N),
    y: new Float64Array(FIELD_N),
    tx: new Float64Array(FIELD_N),
    ty: new Float64Array(FIELD_N),
    init: false,
    lastProj: projection,
    morphFrames: 0,
  });

  if (uiRef.current.projection !== projection) {
    dispRef.current.lastProj = projection;
    dispRef.current.morphFrames = 32;
  }
  uiRef.current = {
    selectedIds,
    selectedEntity,
    showForces,
    showErrors,
    projection,
    hasRightPanel,
    leftPanelInsetPx,
  };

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
      selectedIds: selIds,
      selectedEntity: selEnt,
      showForces: forcesOn,
      showErrors: errorsOn,
      projection: curProj,
      hasRightPanel: hasRight,
      leftPanelInsetPx: leftInset,
    } = uiRef.current;
    const selSet = new Set(selIds);
    const hasSel = selSet.size > 0;
    const hasAnyDockSel = hasSel || selEnt !== null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = sizeRef.current.w;
    const ch = sizeRef.current.h;
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const vp = getViewport(cw, ch, hasRight, leftInset, camRef.current);
    vpRef.current = vp;

    // 1. Cached Deep-Indigo Bioluminescent Soup Backdrop + Delicate Dark-Field Grid (zero per-frame recompute!)
    const bgKey = `${cw}x${ch}@${dpr}:${hasRight ? 1 : 0}:${leftInset}:soup1`;
    if (!bgCacheRef.current || bgCacheRef.current.key !== bgKey) {
      const off = bgCacheRef.current?.canvas ?? document.createElement("canvas");
      off.width = targetW;
      off.height = targetH;
      const bctx = off.getContext("2d", { alpha: false });
      if (bctx) {
        bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const bg = bctx.createRadialGradient(
          vp.baseCx,
          vp.baseCy - 26,
          24,
          vp.baseCx,
          vp.baseCy,
          Math.max(cw, ch) * 0.78,
        );
        bg.addColorStop(0, "#17224a");
        bg.addColorStop(0.48, "#0e1530");
        bg.addColorStop(1, "#070b18");
        bctx.fillStyle = bg;
        bctx.fillRect(0, 0, cw, ch);

        // Subtle warm/cool dark-field atmospheric depth in outer corners
        const cornerCool = bctx.createRadialGradient(
          vp.padLeft + 60,
          vp.padTop + 40,
          10,
          vp.padLeft + 60,
          vp.padTop + 40,
          Math.max(cw, ch) * 0.42,
        );
        cornerCool.addColorStop(0, "rgba(79, 70, 229, 0.08)");
        cornerCool.addColorStop(1, "rgba(79, 70, 229, 0)");
        bctx.fillStyle = cornerCool;
        bctx.fillRect(0, 0, cw, ch);

        bctx.fillStyle = "rgba(165, 195, 255, 0.065)";
        const step = 44;
        for (let gx = vp.baseCx % step; gx < cw; gx += step) {
          for (let gy = vp.baseCy % step; gy < ch; gy += step) {
            bctx.fillRect(gx, gy, 1.2, 1.2);
          }
        }
      }
      bgCacheRef.current = { canvas: off, key: bgKey };
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(bgCacheRef.current.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const { agents, edges, clusters, metrics, beacon, worldCitizens, influences } = snap;
    const hierPresence = clamp((metrics.hierarchyAsymmetry - 0.12) / 0.34, 0, 1);
    const hullPresence = clamp(1 - (metrics.hierarchyAsymmetry - 0.16) / 0.22, 0, 1);
    const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);

    // 1.0 Math-Driven Ambient Bioluminescent Soup Washes ("The Medium Is the Field")
    //     Every wash is computed strictly from live clusters, Predators/Enraged/Apostates, and Reality/Influences!
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (curProj === "space") {
      // Cluster belief-field washes diffusing softly into the surrounding indigo soup
      for (const cl of clusters) {
        if (cl.size < 2) continue;
        const [cxS, cyS] = toScreen(cl.x, cl.y, vp);
        const washR = Math.max(170, Math.min(0.46, cl.radius + 0.18) * vp.scale * 1.95);
        const [r, g, b] = beliefVecRGB(cl.meanBx, cl.meanBy);
        const weight = clamp(cl.size / 14, 0.28, 1);
        const alpha = (0.08 + 0.09 * metrics.localCoherence) * weight;
        const wGrad = ctx.createRadialGradient(cxS, cyS, 12, cxS, cyS, washR);
        wGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`);
        wGrad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.34).toFixed(3)})`);
        wGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = wGrad;
        ctx.beginPath();
        ctx.arc(cxS, cyS, washR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Active Predator warm ember atmospheric wash (or tranquil mint when Converted!)
      if (beacon.active && beacon.strength > 0.02) {
        const [bxS, byS] = toScreen(beacon.x, beacon.y, vp);
        const bs = beacon.strength;
        if (beacon.mode === "predator") {
          const h = clamp(beacon.predHostility, 0, 1);
          const washR = Math.max(220, beacon.radius * vp.scale * 2.55);
          const pGrad = ctx.createRadialGradient(bxS, byS, 10, bxS, byS, washR);
          if (beacon.predConverted) {
            pGrad.addColorStop(0, `rgba(52, 211, 153, ${(0.14 * bs).toFixed(3)})`);
            pGrad.addColorStop(0.55, `rgba(34, 211, 238, ${(0.05 * bs).toFixed(3)})`);
            pGrad.addColorStop(1, "rgba(52, 211, 153, 0)");
          } else {
            pGrad.addColorStop(0, `rgba(249, 115, 22, ${(0.20 * h * bs).toFixed(3)})`);
            pGrad.addColorStop(0.52, `rgba(244, 63, 94, ${(0.085 * h * bs).toFixed(3)})`);
            pGrad.addColorStop(1, "rgba(249, 115, 22, 0)");
          }
          ctx.fillStyle = pGrad;
          ctx.beginPath();
          ctx.arc(bxS, byS, washR, 0, Math.PI * 2);
          ctx.fill();
        } else {
          // Counter-Reality cool translucent pool of light in the fluid
          const [tr, tg, tb] = beliefVecRGB(beacon.targetBx, beacon.targetBy);
          const washR = Math.max(175, beacon.radius * vp.scale * 2.2);
          const rGrad = ctx.createRadialGradient(bxS, byS, 8, bxS, byS, washR);
          rGrad.addColorStop(0, `rgba(${tr}, ${tg}, ${tb}, ${(0.13 * bs).toFixed(3)})`);
          rGrad.addColorStop(0.55, `rgba(226, 232, 240, ${(0.05 * bs).toFixed(3)})`);
          rGrad.addColorStop(1, `rgba(${tr}, ${tg}, ${tb}, 0)`);
          ctx.fillStyle = rGrad;
          ctx.beginPath();
          ctx.arc(bxS, byS, washR, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Enraged outsiders & endogenous Apostates bleed warm ember washes into the soup
      for (const wc of worldCitizens) {
        if (wc.stage !== "enraged") continue;
        const [wx, wy] = toScreen(wc.x, wc.y, vp);
        const washR = 145;
        const eGrad = ctx.createRadialGradient(wx, wy, 6, wx, wy, washR);
        eGrad.addColorStop(0, `rgba(249, 115, 22, ${(0.13 * wc.outrage).toFixed(3)})`);
        eGrad.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = eGrad;
        ctx.beginPath();
        ctx.arc(wx, wy, washR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Placed External Influences (◆) diffuse soft translucent light pools
      for (const inf of influences) {
        const [ix, iy] = toScreen(inf.x, inf.y, vp);
        const [ir, ig, ib] = beliefVecRGB(inf.bx, inf.by);
        const washR = Math.max(150, inf.radius * vp.scale * 2.0);
        const iGrad = ctx.createRadialGradient(ix, iy, 6, ix, iy, washR);
        iGrad.addColorStop(0, `rgba(${ir}, ${ig}, ${ib}, 0.12)`);
        iGrad.addColorStop(1, `rgba(${ir}, ${ig}, ${ib}, 0)`);
        ctx.fillStyle = iGrad;
        ctx.beginPath();
        ctx.arc(ix, iy, washR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Subtle drifting dark-field micro-motes giving buoyant submerged depth (28 ultra-cheap specks)
    const moteT = snap.t * 0.14;
    for (let k = 0; k < 28; k++) {
      const seedA = k * 1.6180339;
      const nx = (((seedA * 3.7) % 1) + 1) % 1;
      const ny = (((seedA * 6.3) % 1) + 1) % 1;
      const mx =
        vp.padLeft +
        nx * (cw - vp.padLeft - vp.padRight) +
        Math.sin(moteT + k * 0.9) * 14;
      const my =
        vp.padTop +
        ny * (ch - vp.padTop - vp.padBottom) +
        Math.cos(moteT * 0.85 + k * 1.3) * 11;
      const mAlpha = 0.045 + 0.065 * (0.5 + 0.5 * Math.sin(moteT * 1.8 + k * 2.1));
      const mRad = 0.9 + (k % 3) * 0.45;
      ctx.fillStyle =
        k % 5 === 0
          ? `rgba(165, 243, 252, ${mAlpha.toFixed(3)})`
          : `rgba(199, 210, 254, ${mAlpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(mx, my, mRad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Compute 100% read-only display positions for the active projection (smooth glide on switch!)
    const disp = dispRef.current;
    const { maxTier } = computeProjectionTargets(snap, curProj, disp.tx, disp.ty);
    if (!disp.init) {
      for (let i = 0; i < agents.length; i++) {
        disp.x[i] = disp.tx[i];
        disp.y[i] = disp.ty[i];
      }
      disp.init = true;
    } else {
      const lerpAlpha =
        disp.morphFrames > 0 ? 0.18 : curProj === "space" ? 1.0 : curProj === "tree" ? 0.22 : 0.32;
      if (disp.morphFrames > 0) disp.morphFrames -= 1;
      for (let i = 0; i < agents.length; i++) {
        disp.x[i] += (disp.tx[i] - disp.x[i]) * lerpAlpha;
        disp.y[i] += (disp.ty[i] - disp.y[i]) * lerpAlpha;
      }
    }

    // 1A. Projection-Specific Coordinate Guides (explicitly answers "What do x and y mean?")
    if (curProj === "belief") {
      const [ox, oy] = toScreen(0, 0, vp);
      const unitR = BELIEF_PLANE_R * vp.scale;
      ctx.save();
      // Subtle unit conviction circle ||b|| = 1 + inner 0.5 ring
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(ox, oy, unitR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
      ctx.beginPath();
      ctx.arc(ox, oy, unitR * 0.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Orthogonal semantic axes b1 (x) and b2 (y)
      ctx.strokeStyle =
        curParams.binaryPrior > 0.35
          ? "rgba(251, 113, 133, 0.42)"
          : "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = curParams.binaryPrior > 0.35 ? 1.6 : 1.0;
      ctx.beginPath();
      ctx.moveTo(ox - unitR * 1.24, oy);
      ctx.lineTo(ox + unitR * 1.24, oy);
      ctx.stroke();

      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.moveTo(ox, oy - unitR * 1.16);
      ctx.lineTo(ox, oy + unitR * 1.16);
      ctx.stroke();

      // Subtle 360° hue ticks around unit circle
      for (let k = 0; k < 12; k++) {
        const ang = (k / 12) * Math.PI * 2;
        const hx = ox + Math.cos(ang) * (unitR + 6);
        const hy = oy - Math.sin(ang) * (unitR + 6);
        ctx.fillStyle = beliefVecColor(Math.cos(ang), Math.sin(ang), 0.72);
        ctx.beginPath();
        ctx.arc(hx, hy, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
      ctx.textAlign = "left";
      ctx.fillText(curParams.binaryPrior > 0.35 ? "+e₁ (Pole A)" : "+b₁", ox + unitR * 1.26, oy + 3);
      ctx.textAlign = "right";
      ctx.fillText(curParams.binaryPrior > 0.35 ? "−e₁ (Pole B)" : "−b₁", ox - unitR * 1.26, oy + 3);
      ctx.textAlign = "center";
      ctx.fillText("+b₂", ox, oy - unitR * 1.19);
      ctx.fillText("−b₂", ox, oy + unitR * 1.24);
      ctx.fillStyle = "rgba(148, 163, 184, 0.42)";
      ctx.fillText("‖b‖ = 1", ox + unitR * 0.74, oy - unitR * 0.74);
      ctx.restore();
    } else if (curProj === "tree") {
      ctx.save();
      if (maxTier > 0) {
        const totalLevels = Math.max(1, maxTier);
        ctx.font = "600 9px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "left";
        for (let d = 0; d <= maxTier; d++) {
          const yWorld = -0.30 + (d / totalLevels) * 0.56;
          const [, sy] = toScreen(0, yWorld, vp);
          ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
          ctx.setLineDash([3, 6]);
          ctx.beginPath();
          ctx.moveTo(vp.padLeft + 18, sy);
          ctx.lineTo(vp.w - vp.padRight - 18, sy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = d === 0 ? "rgba(251, 191, 36, 0.62)" : "rgba(148, 163, 184, 0.45)";
          ctx.fillText(d === 0 ? "TIER 0 · APEX" : `TIER ${d}`, vp.padLeft + 18, sy - 6);
        }
      } else {
        ctx.font = "500 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "rgba(148, 163, 184, 0.52)";
        ctx.textAlign = "center";
        ctx.fillText(
          "Flat egalitarian graph — raise Trust in confident people to watch tiers self-assemble",
          vp.cx,
          vp.padTop + 26,
        );
      }
      ctx.restore();
    }

    // 1B. Slowly Condensing Bioluminescent Cult Membranes (Interaction Space!)
    //     Only genuine closed cults — sizable, stratified (sheltered interior vs outer shell), with high exit/conformity
    //     cost that persists over several seconds — condense a soft translucent Markov-blanket membrane.
    //     Short-lived or loose early clusters stay purely in the soft ambient soup with zero hard rings!
    {
      const memState = membranesRef.current;
      const rawDt = snap.t - memState.lastT;
      if (rawDt < -0.05 || rawDt > 4.0) {
        memState.items = [];
      }
      const mDt = clamp(rawDt, 0, 0.12);
      memState.lastT = snap.t;

      const matched = new Uint8Array(memState.items.length);
      if (curProj === "space") {
        for (const cl of clusters) {
          if (cl.enclosure < 0.08) continue;
          const targetR = Math.min(0.40, Math.max(0.15, cl.radius * 1.08));
          let bestIdx = -1;
          let bestD = 0.28;
          for (let k = 0; k < memState.items.length; k++) {
            if (matched[k]) continue;
            const m = memState.items[k];
            const d = Math.hypot(m.x - cl.x, m.y - cl.y);
            if (d < bestD) {
              bestD = d;
              bestIdx = k;
            }
          }
          if (bestIdx >= 0) {
            matched[bestIdx] = 1;
            const m = memState.items[bestIdx];
            const posLerp = Math.min(1, mDt * 4.2);
            m.x += (cl.x - m.x) * posLerp;
            m.y += (cl.y - m.y) * posLerp;
            m.r += (targetR - m.r) * posLerp;
            m.bx += (cl.meanBx - m.bx) * posLerp;
            m.by += (cl.meanBy - m.by) * posLerp;
            // Slow organic condensation (~3s to crystallize) vs smoother dissolution when cult opens/shatters!
            const rate = cl.enclosure > m.opacity ? mDt * 0.28 : mDt * 0.85;
            m.opacity = clamp(m.opacity + (cl.enclosure - m.opacity) * Math.min(1, rate * 2.2), 0, 1);
          } else if (mDt > 0) {
            // Newly enclosed cult starts completely transparent and condenses gradually over seconds
            memState.items.push({
              x: cl.x,
              y: cl.y,
              r: targetR,
              bx: cl.meanBx,
              by: cl.meanBy,
              opacity: Math.min(cl.enclosure, mDt * 0.22),
            });
          }
        }
      }

      // Gently dissolve unmatched membranes and prune invisible ones
      for (let k = memState.items.length - 1; k >= 0; k--) {
        if (k < matched.length && matched[k]) continue;
        if (k >= matched.length) continue; // newly appended this frame
        memState.items[k].opacity -= mDt * 0.72;
        if (memState.items[k].opacity <= 0.015) {
          memState.items.splice(k, 1);
        }
      }

      if (curProj === "space") {
        for (const m of memState.items) {
          // Smooth S-curve reveal so very early/weak traces stay whisper-subtle rather than popping in
          const vis = clamp((m.opacity - 0.06) / 0.94, 0, 1);
          if (vis <= 0.01) continue;
          const softA = vis * vis * (3 - 2 * vis);
          const [hx, hy] = toScreen(m.x, m.y, vp);
          const hr = m.r * vp.scale;
          const [r, g, b] = beliefVecRGB(m.bx, m.by);
          // Blend cult hue with cool pale mist so the boundary feels submerged in fluid, never harsh neon white
          const mr = Math.round(r * 0.52 + 196 * 0.48);
          const mg = Math.round(g * 0.52 + 216 * 0.48);
          const mb = Math.round(b * 0.52 + 252 * 0.48);

          ctx.save();
          // 1) Whisper-soft interior fluid lens veil
          const mGrad = ctx.createRadialGradient(hx, hy, hr * 0.14, hx, hy, hr);
          mGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(0.028 * softA).toFixed(3)})`);
          mGrad.addColorStop(0.74, `rgba(${mr}, ${mg}, ${mb}, ${(0.042 * softA).toFixed(3)})`);
          mGrad.addColorStop(1, `rgba(${mr}, ${mg}, ${mb}, ${(0.088 * softA).toFixed(3)})`);
          ctx.fillStyle = mGrad;
          ctx.beginPath();
          ctx.arc(hx, hy, hr, 0, Math.PI * 2);
          ctx.fill();

          // 2) Wide diffused translucent membrane mist (melts gently into the surrounding soup)
          ctx.strokeStyle = `rgba(${mr}, ${mg}, ${mb}, ${(0.095 * softA).toFixed(3)})`;
          ctx.lineWidth = 11;
          ctx.beginPath();
          ctx.arc(hx, hy, hr, 0, Math.PI * 2);
          ctx.stroke();

          // 3) Delicate gossamer boundary rim that ONLY softly firms up once a cult has deeply hardened
          const rimA = Math.pow(softA, 1.45) * 0.28;
          if (rimA > 0.015) {
            ctx.strokeStyle = `rgba(${mr}, ${mg}, ${mb}, ${rimA.toFixed(3)})`;
            ctx.lineWidth = 1.15;
            ctx.beginPath();
            ctx.arc(hx, hy, hr, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    }

    if (curProj === "space" && hullPresence > 0.02 && clusters.length >= 2) {
      for (const cl of clusters) {
        if (cl.size < 4) continue;
        const mag = Math.hypot(cl.meanBx, cl.meanBy);
        const clFade =
          hullPresence * clamp((cl.size - 3) / 4, 0, 1) * clamp((mag + 0.08) / 0.32, 0.25, 1);
        if (clFade < 0.02) continue;
        const [hx, hy] = toScreen(cl.x, cl.y, vp);
        const hr = Math.min(0.34, cl.radius) * vp.scale;
        const [r, g, b] = beliefVecRGB(cl.meanBx, cl.meanBy);

        ctx.save();
        const grad = ctx.createRadialGradient(hx, hy, 8, hx, hy, hr);
        grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${0.12 * clFade})`);
        grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(hx, hy, hr, 0, Math.PI * 2);
        ctx.fill();

        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${0.30 * clFade})`;
        ctx.lineWidth = 1.05;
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

    // 1C. Reciprocal Environment Dots (calm passersby · golden evangelical converts · fiery enraged binary predators!)
    const worldAlpha = clamp((curParams.realityExposure - 0.04) / 0.35, 0, 1);
    const anyActiveCitizen = worldCitizens.some((w) => w.stage !== "citizen");
    if (
      (worldAlpha > 0.02 || draggingCitizenIdRef.current !== null || anyActiveCitizen) &&
      worldCitizens.length > 0
    ) {
      const baseAlpha = Math.max(worldAlpha, draggingCitizenIdRef.current !== null ? 0.85 : 0);
      if (curProj === "space") {
        ctx.save();
        for (const wc of worldCitizens) {
          const isHeld = draggingCitizenIdRef.current === wc.id;
          const isConvert = wc.stage === "convert";
          const isEnraged = wc.stage === "enraged";
          const drawAlpha = isEnraged || isConvert ? Math.max(0.92, baseAlpha) : baseAlpha;
          if (drawAlpha < 0.03) continue;

          const [wx, wy] = toScreen(wc.x, wc.y, vp);
          let maxClose = 0;
          let nearestAx = 0;
          let nearestAy = 0;
          let nearestD = Infinity;
          const reach = isHeld || isEnraged ? 0.32 : isConvert ? 0.40 : 0.27;

          for (const a of agents) {
            if (!a.alive || (!isHeld && !isEnraged && !isConvert && a.exposure < 0.26)) continue;
            const dW = Math.hypot(a.x - wc.x, a.y - wc.y);
            if (dW < nearestD) {
              nearestD = dW;
              const [sxA, syA] = toScreen(disp.x[a.id], disp.y[a.id], vp);
              nearestAx = sxA;
              nearestAy = syA;
            }
            if (dW < reach && !isConvert) {
              const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
              const close = clamp(1 - dW / reach, 0, 1);
              if (close > maxClose) maxClose = close;
              ctx.strokeStyle = isEnraged
                ? `rgba(251, 146, 60, ${0.56 * close})`
                : beliefVecColor(wc.bx, wc.by, (isHeld ? 0.72 : 0.52) * drawAlpha * close);
              ctx.lineWidth = isHeld || isEnraged ? 1.7 : 1.3;
              ctx.beginPath();
              ctx.moveTo(wx, wy);
              ctx.lineTo(ax, ay);
              ctx.stroke();
            }
          }

          if (isEnraged) {
            // Enraged Binary Outsider -> Fiery counter-predator aura + swept predator chevron!
            const radR = Math.max(24, 0.145 * vp.scale * (0.55 + 0.45 * wc.outrage));
            const eGrad = ctx.createRadialGradient(wx, wy, 4, wx, wy, radR);
            eGrad.addColorStop(0, `rgba(249, 115, 22, ${0.26 * wc.outrage})`);
            eGrad.addColorStop(0.65, `rgba(244, 63, 94, ${0.10 * wc.outrage})`);
            eGrad.addColorStop(1, "rgba(249, 115, 22, 0)");
            ctx.fillStyle = eGrad;
            ctx.beginPath();
            ctx.arc(wx, wy, radR, 0, Math.PI * 2);
            ctx.fill();

            ctx.setLineDash([3, 3]);
            ctx.strokeStyle = `rgba(251, 146, 60, ${0.65 * wc.outrage})`;
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.arc(wx, wy, radR, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.save();
            ctx.translate(wx, wy);
            ctx.rotate(wc.heading);
            ctx.beginPath();
            ctx.moveTo(11, 0);
            ctx.lineTo(-7, -6.5);
            ctx.lineTo(-2.5, 0);
            ctx.lineTo(-7, 6.5);
            ctx.closePath();
            ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.98);
            ctx.fill();
            ctx.strokeStyle = "#fb923c";
            ctx.lineWidth = 2.0;
            ctx.stroke();
            ctx.restore();

            if (metrics.enragedCount <= 3) {
              const txt = `ENRAGED · W#${wc.id}`;
              ctx.font = "650 8.5px -apple-system, BlinkMacSystemFont, sans-serif";
              const tw = ctx.measureText(txt).width + 10;
              ctx.fillStyle = "rgba(7, 11, 20, 0.90)";
              ctx.beginPath();
              ctx.roundRect(wx - tw / 2, wy - 22, tw, 14, 7);
              ctx.fill();
              ctx.strokeStyle = "rgba(251, 146, 60, 0.78)";
              ctx.lineWidth = 1.0;
              ctx.stroke();
              ctx.fillStyle = "#fdba74";
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(txt, wx, wy - 15);
            }
          } else if (isConvert) {
            // Evangelized Outsider Convert -> curved golden recruitment tether + filled cult hue + amber halo!
            if (nearestD < 0.45) {
              ctx.setLineDash([3, 3]);
              ctx.strokeStyle = "rgba(251, 191, 36, 0.52)";
              ctx.lineWidth = 1.3;
              ctx.beginPath();
              ctx.moveTo(wx, wy);
              ctx.lineTo(nearestAx, nearestAy);
              ctx.stroke();
              ctx.setLineDash([]);
            }
            ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(wx, wy, 9.6, 0, Math.PI * 2);
            ctx.stroke();

            ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.96);
            ctx.beginPath();
            ctx.arc(wx, wy, 6.6, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = isHeld ? "#ffffff" : "#fde68a";
            ctx.lineWidth = 1.5;
            ctx.stroke();

            if (metrics.convertCount <= 3) {
              ctx.font = "600 8.2px -apple-system, BlinkMacSystemFont, sans-serif";
              ctx.fillStyle = "#fde68a";
              ctx.textAlign = "center";
              ctx.fillText("CONVERT", wx, wy + 18);
            }
          } else {
            // Calm everyday outsider (hollow translucent ring + subtle pulse when influencing or converting)
            if (maxClose > 0.08 || isHeld || wc.cultTrust > 0.18 || wc.outrage > 0.18) {
              ctx.strokeStyle =
                wc.outrage > 0.18
                  ? `rgba(251, 146, 60, ${0.58 * wc.outrage})`
                  : wc.cultTrust > 0.18
                    ? `rgba(251, 191, 36, ${0.55 * wc.cultTrust})`
                    : beliefVecColor(wc.bx, wc.by, (isHeld ? 0.65 : 0.44 * maxClose) * drawAlpha);
              ctx.lineWidth = 1.15;
              ctx.setLineDash([2.5, 2.5]);
              ctx.beginPath();
              ctx.arc(wx, wy, isHeld ? 15 : 10 + 4 * maxClose, 0, Math.PI * 2);
              ctx.stroke();
              ctx.setLineDash([]);
            }
            const rWc = isHeld ? 6.8 : 5.6 + maxClose * 1.1;
            ctx.fillStyle = beliefVecColor(
              wc.bx,
              wc.by,
              (isHeld ? 0.68 : 0.42 + 0.22 * maxClose) * drawAlpha,
            );
            ctx.beginPath();
            ctx.arc(wx, wy, rWc, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = isHeld
              ? "#f8fafc"
              : `rgba(226, 232, 240, ${(0.48 + 0.28 * maxClose) * drawAlpha})`;
            ctx.lineWidth = isHeld ? 1.8 : 1.25;
            ctx.stroke();
          }
        }
        ctx.restore();
      } else if (curProj === "belief" && (baseAlpha > 0.08 || anyActiveCitizen)) {
        // Show calm outsiders in the middle ring, converts with gold halos, and enraged outsiders as orange chevrons!
        ctx.save();
        for (const wc of worldCitizens) {
          const [wx, wy] = toScreen(wc.bx * BELIEF_PLANE_R, -wc.by * BELIEF_PLANE_R, vp);
          if (wc.stage === "enraged") {
            ctx.save();
            ctx.translate(wx, wy);
            ctx.beginPath();
            ctx.moveTo(8, 0);
            ctx.lineTo(-5, -5);
            ctx.lineTo(-2, 0);
            ctx.lineTo(-5, 5);
            ctx.closePath();
            ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.96);
            ctx.fill();
            ctx.strokeStyle = "#fb923c";
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.restore();
          } else if (wc.stage === "convert") {
            ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.92);
            ctx.beginPath();
            ctx.arc(wx, wy, 4.6, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 1.5;
            ctx.stroke();
          } else if (baseAlpha > 0.08) {
            ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.34 * baseAlpha);
            ctx.beginPath();
            ctx.arc(wx, wy, 3.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = `rgba(203, 213, 225, ${0.42 * baseAlpha})`;
            ctx.lineWidth = 1.0;
            ctx.stroke();
          }
        }
        ctx.restore();
      }
    }

    // 2. Interactive Counter-Reality Beacon OR Hunting Predator Falcon
    //    - In Interaction Space: physical draggable beacon/predator at (beacon.x, beacon.y)
    //    - In Belief Space: Counter-Reality broadcast stance y OR susceptible Predator stance b_p!
    if (curProj === "belief" && beacon.active && beacon.strength > 0.02) {
      const bs = beacon.strength;
      if (beacon.mode === "reality") {
        const [bx, by] = toScreen(
          beacon.targetBx * BELIEF_PLANE_R,
          -beacon.targetBy * BELIEF_PLANE_R,
          vp,
        );
        const [tr, tg, tb] = beliefVecRGB(beacon.targetBx, beacon.targetBy);
        ctx.save();
        ctx.globalAlpha = bs;
        ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(bx, by, 22, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = `rgb(${tr}, ${tg}, ${tb})`;
        ctx.beginPath();
        ctx.arc(bx, by, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#e2e8f0";
        ctx.textAlign = "center";
        ctx.fillText("COUNTER-REALITY y", bx, by + 34);
        ctx.restore();
      } else {
        // Active epistemic Predator stance b_p in Belief Space + recruitment links to captured followers!
        const [bx, by] = toScreen(
          beacon.predBx * BELIEF_PLANE_R,
          -beacon.predBy * BELIEF_PLANE_R,
          vp,
        );
        const [pr, pg, pb] = beliefVecRGB(beacon.predBx, beacon.predBy);
        const isTamed = beacon.predConverted;
        const isPredLeader = metrics.predFollowersCount > 0 && !isTamed;
        const hasInternalLeader = metrics.apexId >= 0 && apexPresence > 0.15;

        for (const ag of agents) {
          if (!ag.alive || !ag.followsPredator) continue;
          const [ax, ay] = toScreen(disp.x[ag.id], disp.y[ag.id], vp);
          ctx.save();
          ctx.strokeStyle = "rgba(251, 146, 60, 0.72)";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(ax, ay);
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.globalAlpha = bs;
        if (isPredLeader) {
          ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(bx, by, 15, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.translate(bx, by);
        ctx.beginPath();
        ctx.moveTo(12, 0);
        ctx.lineTo(-8, -7.5);
        ctx.lineTo(-3, 0);
        ctx.lineTo(-8, 7.5);
        ctx.closePath();
        ctx.fillStyle = `rgb(${pr}, ${pg}, ${pb})`;
        ctx.fill();
        ctx.strokeStyle = isTamed ? "#6ee7b7" : isPredLeader ? "#fbbf24" : "#fb923c";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = isTamed ? "#6ee7b7" : isPredLeader ? "#fde68a" : "#fdba74";
        ctx.textAlign = "center";
        ctx.fillText(
          isTamed
            ? "PREDATOR · CONVERTED"
            : isPredLeader
              ? hasInternalLeader
                ? `RIVAL LEADER · ${metrics.predFollowersCount}`
                : `EXTERNAL LEADER · ${metrics.predFollowersCount}`
              : "PREDATOR bₚ",
          0,
          -18,
        );
        ctx.restore();
      }
    } else if (curProj === "space" && beacon.active && beacon.strength > 0.02) {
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

        // Sleek recruitment branches connecting a charismatic Rival Predator to minds deferring to it!
        if (!isTamed && metrics.predFollowersCount > 0) {
          for (const ag of agents) {
            if (!ag.alive || !ag.followsPredator) continue;
            const [fx, fy] = toScreen(disp.x[ag.id], disp.y[ag.id], vp);
            const mx = 0.5 * (bx + fx) - (fy - by) * 0.14;
            const my = 0.5 * (by + fy) + (fx - bx) * 0.14;
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(bx, by);
            ctx.quadraticCurveTo(mx, my, fx, fy);
            ctx.strokeStyle = `rgba(251, 146, 60, ${0.78 * bs})`;
            ctx.lineWidth = 2.1;
            ctx.stroke();
            ctx.restore();
          }
        }

        const pAng = Math.hypot(beacon.vx, beacon.vy) > 0.02 ? Math.atan2(beacon.vy, beacon.vx) : 0;
        const isRivalLeader = !isTamed && metrics.predFollowersCount > 0;
        if (isRivalLeader) {
          ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(bx, by, 16, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.translate(bx, by);
        ctx.rotate(pAng);
        ctx.beginPath();
        ctx.moveTo(13.5, 0);
        ctx.lineTo(-8.5, -8.5);
        ctx.lineTo(-3, 0);
        ctx.lineTo(-8.5, 8.5);
        ctx.closePath();
        ctx.fillStyle = suscOn || isRivalLeader ? `rgb(${pr}, ${pg}, ${pb})` : "#f43f5e";
        ctx.fill();
        ctx.strokeStyle = isTamed
          ? "#6ee7b7"
          : isRivalLeader
            ? "#fbbf24"
            : h < 0.85
              ? "#fdba74"
              : "#ffffff";
        ctx.lineWidth = isTamed || isRivalLeader ? 2.1 : 1.7;
        ctx.stroke();
        ctx.restore();

        if (selEnt?.kind === "predator") {
          ctx.save();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(bx, by, 19.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // Label pill is painted AFTER Pass 7 minds so orbiting followers never cover it!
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
        const preferAbove = by < vp.cy && by - br - 10 > vp.padTop + 12;
        const labelY = preferAbove
          ? by - br - 8
          : by + br + 14 < vp.h - vp.padBottom - 4
            ? by + br + 14
            : by - br - 8;
        ctx.fillText("COUNTER-REALITY · DRAG", bx, labelY);
        if (selEnt?.kind === "reality") {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(bx, by, 15.5, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // 2B. User-Placeable External Influence Sources (luminous white-bordered diamonds ◆)
    //     - In Interaction Space: dashed colored influence radius + draggable diamond at (inf.x, inf.y)
    //     - In Belief Space: draggable diamond at (inf.bx, inf.by) so user can aim exact 2D belief direction!
    if (influences.length > 0 && (curProj === "space" || curProj === "belief")) {
      for (const inf of influences) {
        const [ir, ig, ib] = beliefVecRGB(inf.bx, inf.by);
        if (curProj === "space") {
          const [ix, iy] = toScreen(inf.x, inf.y, vp);
          const radPx = inf.radius * vp.scale;
          const grad = ctx.createRadialGradient(ix, iy, 5, ix, iy, radPx);
          grad.addColorStop(0, `rgba(${ir}, ${ig}, ${ib}, 0.20)`);
          grad.addColorStop(0.55, `rgba(${ir}, ${ig}, ${ib}, 0.08)`);
          grad.addColorStop(1, `rgba(${ir}, ${ig}, ${ib}, 0)`);
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(ix, iy, radPx, 0, Math.PI * 2);
          ctx.fill();

          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = `rgba(${ir}, ${ig}, ${ib}, 0.56)`;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.arc(ix, iy, radPx, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);

          // Crisp luminous white-bordered diamond ◆
          ctx.translate(ix, iy);
          ctx.beginPath();
          ctx.moveTo(0, -10.5);
          ctx.lineTo(10.5, 0);
          ctx.lineTo(0, 10.5);
          ctx.lineTo(-10.5, 0);
          ctx.closePath();
          ctx.fillStyle = `rgb(${ir}, ${ig}, ${ib})`;
          ctx.fill();
          ctx.strokeStyle = "#f8fafc";
          ctx.lineWidth = 2.0;
          ctx.stroke();
          if (selEnt?.kind === "influence" && selEnt.id === inf.id) {
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(0, 0, 17, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.restore();
        } else {
          const [ix, iy] = toScreen(inf.bx * BELIEF_PLANE_R, -inf.by * BELIEF_PLANE_R, vp);
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = `rgba(${ir}, ${ig}, ${ib}, 0.65)`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(ix, iy, 17, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.translate(ix, iy);
          ctx.beginPath();
          ctx.moveTo(0, -9);
          ctx.lineTo(9, 0);
          ctx.lineTo(0, 9);
          ctx.lineTo(-9, 0);
          ctx.closePath();
          ctx.fillStyle = `rgb(${ir}, ${ig}, ${ib})`;
          ctx.fill();
          ctx.strokeStyle = "#f8fafc";
          ctx.lineWidth = 1.9;
          ctx.stroke();

          ctx.font = "600 9px -apple-system, BlinkMacSystemFont, sans-serif";
          ctx.fillStyle = "#f8fafc";
          ctx.textAlign = "center";
          ctx.fillText(`INF #${inf.id}`, 0, -14);
          ctx.restore();
        }
      }
    }

    // 3. Horizontal Peer Filaments (or Predictive Silence Error Flux when Error Pipes is open!)
    const peerAlphaScale =
      errorsOn ? 0.08 : curProj === "belief" ? 0.14 : 0.22 - 0.12 * hierPresence;
    for (const e of edges) {
      if (e.isPrimaryBranch) continue;
      const a = agents[e.from];
      const b = agents[e.to];
      const [x1, y1] = toScreen(disp.x[e.from], disp.y[e.from], vp);
      const [x2, y2] = toScreen(disp.x[e.to], disp.y[e.to], vp);
      const isTouchingSel = hasSel && (selSet.has(e.from) || selSet.has(e.to));

      if (errorsOn) {
        // Predictive Silence: silent when errorFlux ~ 0, bright amber-coral when surprise spikes!
        const flux = clamp(e.errorFlux / 1.1, 0, 1);
        ctx.strokeStyle =
          flux > 0.12
            ? `rgba(251, 146, 60, ${0.22 + 0.72 * flux})`
            : "rgba(148, 163, 184, 0.07)";
        ctx.lineWidth = 0.8 + flux * 2.6;
      } else {
        const isCouncilPeer = hierPresence > 0.25 && a.tierDepth === 0 && b.tierDepth === 0;
        ctx.strokeStyle = isTouchingSel
          ? "rgba(226, 232, 240, 0.55)"
          : isCouncilPeer
            ? `rgba(251, 191, 36, ${0.32 * hierPresence * e.weight})`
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
      const [px, py] = toScreen(disp.x[e.to], disp.y[e.to], vp);
      const [cx, cy] = toScreen(disp.x[e.from], disp.y[e.from], vp);
      const isTouchingSel = hasSel && (selSet.has(e.from) || selSet.has(e.to));

      const tierThickness = parent.tierDepth === 0 ? 3.2 : parent.tierDepth === 1 ? 2.1 : 1.35;
      const lw =
        (isTouchingSel ? tierThickness + 1.2 : tierThickness) *
        (0.55 + 0.45 * e.weight) *
        (0.4 + 0.6 * asymFade);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(px, py);
      if (curProj === "tree") {
        const midY = py + (cy - py) * 0.55;
        ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);
      } else {
        // Gentle organic arc in Free Space / Belief Space
        const mx = 0.5 * (px + cx) - (cy - py) * 0.14;
        const my = 0.5 * (py + cy) + (cx - px) * 0.14;
        ctx.quadraticCurveTo(mx, my, cx, cy);
      }

      if (errorsOn) {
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
        // Soft optical halation bloom pass underneath the crisp luminous deference tendril (zero shadowBlur!)
        ctx.strokeStyle = beliefVecColor(parent.sx, parent.sy, 0.16 * asymFade);
        ctx.lineWidth = lw * 3.1;
        ctx.lineCap = "round";
        ctx.stroke();

        const grad = ctx.createLinearGradient(px, py, cx, cy);
        const topAlpha = (parent.tierDepth === 0 ? 0.90 : 0.78) * asymFade;
        const botAlpha = (parent.tierDepth === 0 ? 0.58 : 0.46) * asymFade;
        grad.addColorStop(0, beliefVecColor(parent.sx, parent.sy, topAlpha));
        grad.addColorStop(1, beliefVecColor(child.sx, child.sy, botAlpha));
        ctx.strokeStyle = grad;
      }
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    }

    // 4B. Belief Space Live PIMO Mask Tethers (dashed violet cord from private b_i to public mask s_i!)
    if (curProj === "belief") {
      for (const a of agents) {
        if (!a.alive || a.maskGap < 0.14) continue;
        const [bxS, byS] = toScreen(disp.x[a.id], disp.y[a.id], vp);
        const [sxS, syS] = toScreen(a.sx * BELIEF_PLANE_R, -a.sy * BELIEF_PLANE_R, vp);
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(192, 132, 252, 0.82)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(bxS, byS);
        ctx.lineTo(sxS, syS);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = beliefVecColor(a.sx, a.sy, 0.95);
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(sxS, syS, 5.2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 5. Multi-Step G(pi) Imagined-Future Ghost Arcs (Interaction Space spatial rollouts!)
    if (curProj === "space" && curParams.enablePlanning) {
      for (const a of agents) {
        if (!a.alive || !a.plan || a.plan.spatialRollouts.length === 0) continue;
        const showThis = selSet.has(a.id) || (!hasSel && a.id % 3 === 0);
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

    // 6. Swimmy Bioluminescent Wakes (Interaction Space only — scaled smoothly by wingMorph!)
    if (curProj === "space") {
      ctx.save();
      ctx.lineCap = "round";
      for (const a of agents) {
        if (!a.alive || a.wingMorph < 0.06 || a.trail.length < 2) continue;
        const tLen = a.trail.length;
        const spScale = a.wingMorph;
        for (let b = 0; b < 3; b++) {
          const sIdx = Math.floor((b * (tLen - 1)) / 3);
          const eIdx = Math.floor(((b + 1) * (tLen - 1)) / 3);
          if (eIdx <= sIdx) continue;
          const frac = (b + 1) / 3;
          ctx.beginPath();
          const [x0, y0] = toScreen(a.trail[sIdx].x, a.trail[sIdx].y, vp);
          ctx.moveTo(x0, y0);
          for (let k = sIdx + 1; k <= eIdx; k++) {
            const [xk, yk] = toScreen(a.trail[k].x, a.trail[k].y, vp);
            ctx.lineTo(xk, yk);
          }
          // Soft outer bioluminescent wake bloom
          ctx.strokeStyle = beliefVecColor(a.bx, a.by, frac * 0.12 * spScale);
          ctx.lineWidth = 3.2 + frac * 3.0;
          ctx.stroke();
          // Crisp luminous inner filament wake
          ctx.strokeStyle = beliefVecColor(a.bx, a.by, frac * 0.42 * spScale);
          ctx.lineWidth = 0.85 + frac * 1.55;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // 7. 24 100%-Exchangeable Agents (Morphing Orbs <-> Swept Wings + X-Ray Overlays!)
    let pomoTotal = 0;
    let apostateTotal = 0;
    let misalignedTotal = 0;
    for (const ag of agents) {
      if (!ag.alive) continue;
      if (ag.stage === "pomo") pomoTotal += 1;
      if (ag.stage === "apostate") apostateTotal += 1;
      if (ag.realityStrain > 0.34 && !ag.isBeliefPinned) misalignedTotal += 1;
    }
    const drawnPills: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    const pillFits = (cx: number, cy: number, w: number, h: number): boolean => {
      const x1 = cx - w / 2 - 4;
      const x2 = cx + w / 2 + 4;
      const y1 = cy - h / 2 - 3;
      const y2 = cy + h / 2 + 3;
      for (const p of drawnPills) {
        if (x1 < p.x2 && x2 > p.x1 && y1 < p.y2 && y2 > p.y1) return false;
      }
      drawnPills.push({ x1, y1, x2, y2 });
      return true;
    };
    for (const a of agents) {
      const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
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

      const isSel = selSet.has(a.id);
      const isCustom = hasCustomAgentOverrides(a);
      const isApex = metrics.apexId === a.id && apexPresence > 0.05;
      const isApostate = a.stage === "apostate";
      const isPomo = a.stage === "pomo";
      const isIsolated = a.inTrust < 0.20 && a.outTrust < 0.24;

      const authBoost = isApex
        ? 6.5 * apexPresence
        : isApostate
          ? 2.2
          : a.tierDepth === 0
            ? 3.0 * hierPresence
            : a.tierDepth === 1
              ? 1.5 * hierPresence
              : 0;
      const r = (isSel ? 9.8 : 8.2) + authBoost;

      ctx.save();

      // Endogenous Apostate counter-belief radiation field + fiery warning halo!
      if (isApostate) {
        const radR =
          curProj === "space"
            ? Math.max(r + 18, 0.145 * vp.scale * (0.55 + 0.45 * a.hostility))
            : r + 15;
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

      // Forces (−∇F): Live gradient arrows when the Forces collapsible card is expanded!
      if (forcesOn && (isSel || (!hasSel && a.id % 4 === 0))) {
        if (curProj === "belief") {
          const sB = 22;
          drawArrow(
            ctx,
            ax,
            ay,
            ax + clamp(a.decomp.fWorld.x * sB, -58, 58),
            ay - clamp(a.decomp.fWorld.y * sB, -58, 58),
            "#f8fafc",
            2.0,
          );
          drawArrow(
            ctx,
            ax,
            ay,
            ax + clamp(a.decomp.fPeers.x * sB, -58, 58),
            ay - clamp(a.decomp.fPeers.y * sB, -58, 58),
            "#38bdf8",
            1.8,
          );
          if (Math.hypot(a.decomp.fBinary.x, a.decomp.fBinary.y) > 0.12) {
            drawArrow(
              ctx,
              ax,
              ay,
              ax + clamp(a.decomp.fBinary.x * sB, -52, 52),
              ay - clamp(a.decomp.fBinary.y * sB, -52, 52),
              "#fb7185",
              1.6,
            );
          }
        } else {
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
          if (Math.hypot(a.decomp.kinMentor.x, a.decomp.kinMentor.y) > 0.15) {
            drawArrow(
              ctx,
              ax,
              ay,
              ax + clamp(a.decomp.kinMentor.x * sK, -48, 48),
              ay + clamp(a.decomp.kinMentor.y * sK, -48, 48),
              "#fbbf24",
              1.6,
            );
          }
        }
      }

      // Error Pipes (ξ): Surprise pulse halo when the Error Pipes collapsible card is expanded!
      if (errorsOn && a.decomp.xiWorld + a.decomp.xiMask > 0.45) {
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

      // Custom per-node override ring (crisp dashed cyan indicator so customized skeptics/honest/open minds stand out!)
      if (isCustom) {
        ctx.setLineDash([2.5, 2.5]);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 6.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Active Inference Reality-Misalignment Strain halo & live prediction-error cue!
      if (a.realityStrain > 0.12 || a.isBeliefPinned) {
        const sLevel = a.isBeliefPinned ? Math.max(0.45, a.realityStrain) : a.realityStrain;
        const pulse = 0.5 + 0.5 * Math.sin(snap.t * 8.5 + a.id * 1.3);
        const sRad = r + 7.5 + sLevel * 7 + pulse * 3.2;
        ctx.strokeStyle =
          sLevel > 0.45
            ? `rgba(251, 113, 133, ${(0.38 + 0.48 * sLevel).toFixed(2)})`
            : `rgba(251, 191, 36, ${(0.35 + 0.45 * sLevel).toFixed(2)})`;
        ctx.lineWidth = 1.6 + sLevel * 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(ax, ay, sRad, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Predator hit flash ring
      if (a.hitFlash > 0.05) {
        ctx.strokeStyle = `rgba(244, 63, 94, ${a.hitFlash})`;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 7, 0, Math.PI * 2);
        ctx.stroke();
      }

      const renderWing = curProj === "space" ? a.wingMorph : 0;
      drawMorphingMind(ctx, ax, ay, r, a.heading, renderWing, a.bx, a.by, a.sx, a.sy, a.maskGap);

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 8.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (a.isBeliefPinned || (a.realityStrain > 0.34 && (isSel || misalignedTotal <= 2))) {
        const txt = a.isBeliefPinned
          ? `PINNED #${a.id} · F ${a.freeEnergy.toFixed(1)}`
          : `MISALIGNED #${a.id} · ${Math.round(a.realityStrain * 100)}%`;
        ctx.font = "650 9px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 12;
        ctx.fillStyle = "rgba(7, 11, 20, 0.92)";
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2, ay - r - 26, tw, 15.5, 7.5);
        ctx.fill();
        ctx.strokeStyle =
          a.realityStrain > 0.45 ? "rgba(251, 113, 133, 0.85)" : "rgba(251, 191, 36, 0.82)";
        ctx.lineWidth = 1.15;
        ctx.stroke();
        ctx.fillStyle = a.realityStrain > 0.45 ? "#fda4af" : "#fde68a";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ax, ay - r - 18);
      } else if (isApex) {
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
      } else if (isApostate && (isSel || apostateTotal <= 2)) {
        const txt = `APOSTATE · #${a.id}`;
        ctx.font = "650 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 12;
        if (isSel || pillFits(ax, ay - r - 17, tw, 16)) {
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
        }
      } else if (isPomo && (isSel || pomoTotal <= 3)) {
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
      } else if (isPomo) {
        // Subtle dashed silver ring instead of overlapping text pills during mass exodus
        ctx.setLineDash([2.5, 2.5]);
        ctx.strokeStyle = "rgba(226, 232, 240, 0.50)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(ax, ay, r + 4.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (isIsolated && (isSel || metrics.isolatedCount <= 3) && metrics.hierarchyAsymmetry > 0.22) {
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
      } else if (a.maskGap > 0.22 && !hasSel) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#d8b4fe";
        ctx.textAlign = "center";
        ctx.fillText("PIMO MASK", ax, ay - r - 10);
      } else if (isSel && selSet.size <= 5) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center";
        const tag =
          a.certaintyTrust !== null
            ? `Agent #${a.id} · αᵢ ${Math.round(a.certaintyTrust * 100)}%`
            : isCustom
              ? `Agent #${a.id} · custom`
              : `Agent #${a.id}`;
        ctx.fillText(tag, ax, ay + r + 15);
      } else if (isCustom && !hasSel) {
        ctx.font = "600 8.5px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = "#7dd3fc";
        ctx.textAlign = "center";
        const badge =
          a.certaintyTrust !== null
            ? `α ${Math.round(a.certaintyTrust * 100)}%`
            : a.conformityCost !== null
              ? `λ ${Math.round(a.conformityCost * 100)}%`
              : a.bmsSelectivity !== null
                ? `Π ${Math.round(a.bmsSelectivity * 100)}%`
                : `pinned ${Math.round(sigma2ToConfidence(a.pinnedSigma2 ?? a.sigma2) * 100)}%`;
        ctx.fillText(badge, ax, ay + r + 13);
      }
      ctx.restore();
    }

    // 8A. Predator Status Pill & G(pi) Intercept Reticle (drawn ON TOP of minds for 100% legibility!)
    if (curProj === "space" && beacon.active && beacon.strength > 0.02 && beacon.mode === "predator") {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const bs = beacon.strength;
      const h = clamp(beacon.predHostility, 0, 1);
      const isTamed = beacon.predConverted;
      const suscOn = curParams.predatorSusceptibility > 0.02;
      const isPredLeader = !isTamed && metrics.predFollowersCount > 0;
      const hasInternalLeader = metrics.apexId >= 0 && apexPresence > 0.15;
      const br = beacon.radius * vp.scale * (0.7 + 0.3 * bs);
      const effBr = br * (0.56 + 0.44 * h);

      ctx.save();
      ctx.globalAlpha = bs;
      ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
      const labelTxt = isTamed
        ? "CONVERTED · JOINED"
        : isPredLeader
          ? hasInternalLeader
            ? `RIVAL LEADER · ${metrics.predFollowersCount} ${metrics.predFollowersCount === 1 ? "RECRUIT" : "RECRUITS"}`
            : `EXTERNAL LEADER · ${metrics.predFollowersCount} ${metrics.predFollowersCount === 1 ? "FOLLOWER" : "FOLLOWERS"}`
          : curParams.predatorConfidence < 0.25
            ? `LIBERATOR (σ² ${beacon.predSigma2.toFixed(2)}) · DRAG`
            : suscOn && h < 0.96
              ? `PREDATOR · H ${Math.round(h * 100)}%`
              : "PREDATOR · DRAG";
      const labelY = by - effBr - 10 > vp.padTop + 14 ? by - effBr - 10 : by + effBr + 14;
      if (isTamed || isPredLeader) {
        const tw = ctx.measureText(labelTxt).width + 12;
        ctx.fillStyle = "rgba(7, 11, 20, 0.92)";
        ctx.beginPath();
        ctx.roundRect(bx - tw / 2, labelY - 8, tw, 16, 8);
        ctx.fill();
        ctx.strokeStyle = isTamed ? "rgba(52, 211, 153, 0.70)" : "rgba(251, 191, 36, 0.78)";
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.fillStyle = isTamed ? "#6ee7b7" : "#fde68a";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(labelTxt, bx, labelY);
      } else {
        ctx.fillStyle = h < 0.85 ? "#fdba74" : "#fb923c";
        ctx.textAlign = "center";
        ctx.fillText(labelTxt, bx, labelY);
      }
      ctx.restore();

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
    }

    // 8B. User-Placeable External Influence Labels (drawn AFTER minds for 100% crisp legibility!)
    if (curProj === "space" && influences.length > 0) {
      for (const inf of influences) {
        const [ix, iy] = toScreen(inf.x, inf.y, vp);
        const [ir, ig, ib] = beliefVecRGB(inf.bx, inf.by);
        const txt = `INFLUENCE #${inf.id} · DRAG`;
        ctx.save();
        ctx.font = "600 9px -apple-system, BlinkMacSystemFont, sans-serif";
        const tw = ctx.measureText(txt).width + 12;
        const labelY = iy - 22 > vp.padTop + 12 ? iy - 22 : iy + 22;
        ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
        ctx.beginPath();
        ctx.roundRect(ix - tw / 2, labelY - 7.5, tw, 15, 7.5);
        ctx.fill();
        ctx.strokeStyle = `rgba(${ir}, ${ig}, ${ib}, 0.72)`;
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, ix, labelY);
        ctx.restore();
      }
    }

    // 8. Expanding Catalyst Event Shockwave Ripples (Interaction Space)
    if (curProj === "space") {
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
    }

    // 8C. Live Marquee Multi-Selection Rectangle (Shift+drag or Cmd/Ctrl+drag on canvas!)
    const mq = marqueeRef.current;
    if (mq.active && Math.hypot(mq.x1 - mq.x0, mq.y1 - mq.y0) > 4) {
      const rx = Math.min(mq.x0, mq.x1);
      const ry = Math.min(mq.y0, mq.y1);
      const rw = Math.abs(mq.x1 - mq.x0);
      const rh = Math.abs(mq.y1 - mq.y0);
      ctx.save();
      ctx.fillStyle = "rgba(56, 189, 248, 0.10)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(125, 211, 252, 0.85)";
      ctx.lineWidth = 1.3;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
      ctx.restore();
    }

    // 9. Explicit Coordinate Caption (hidden automatically when bottom SelectionDock is up so they never overlap!)
    if (!hasAnyDockSel) {
      ctx.save();
      const axisCaption =
        curProj === "space"
          ? "Click / Shift+drag agents for detail dock  ·  Drag rim dots  ·  Shift+click empty = place ◆ Influence"
          : curProj === "belief"
            ? "x, y = private stance b ∈ ℝ² (drag dots/selection or ◆)  ·  Shift+drag = box-select"
            : "y = emergent deference tier (read-only)  ·  Click / Shift+drag agents to adjust properties";
      ctx.font = "500 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = "rgba(148, 163, 184, 0.68)";
      ctx.textAlign = "center";
      ctx.fillText(axisCaption, vp.baseCx, vp.h - 78);
      ctx.restore();
    }
  }, []);

  const syncCamUi = useCallback(() => {
    const c = camRef.current;
    const moved = Math.abs(c.zoom - 1) > 0.02 || Math.hypot(c.panX, c.panY) > 6;
    setCamUi({ zoom: c.zoom, moved });
    drawFrame(latestSnapRef.current, params);
  }, [drawFrame, params]);

  const applyZoom = useCallback(
    (nextZoomRaw: number, anchorX?: number, anchorY?: number) => {
      const vp = vpRef.current;
      const nextZoom = clamp(nextZoomRaw, 0.55, 2.8);
      const ax = anchorX ?? vp.baseCx;
      const ay = anchorY ?? vp.baseCy;
      const wx = (ax - vp.cx) / vp.scale;
      const wy = (ay - vp.cy) / vp.scale;
      const nextScale = vp.baseScale * nextZoom;
      camRef.current = {
        zoom: nextZoom,
        panX: clamp(ax - vp.baseCx - wx * nextScale, -560, 560),
        panY: clamp(ay - vp.baseCy - wy * nextScale, -420, 420),
      };
      syncCamUi();
    },
    [syncCamUi],
  );

  const resetCamera = useCallback(() => {
    camRef.current = { zoom: 1, panX: 0, panY: 0 };
    syncCamUi();
  }, [syncCamUi]);

  // Smooth cursor-centered wheel & trackpad-pinch zoom (non-passive so browser never scrolls/zooms page)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const speed = e.ctrlKey ? 0.011 : 0.0018;
      const factor = Math.exp(-e.deltaY * speed);
      applyZoom(camRef.current.zoom * factor, px, py);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [applyZoom]);

  useEffect(() => {
    registerDraw?.(drawFrame);
    return () => registerDraw?.(null);
  }, [registerDraw, drawFrame]);

  useEffect(() => {
    if (!registerScreenToWorld) return;
    registerScreenToWorld((clientX: number, clientY: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      const vp = vpRef.current;
      // Ignore drops over the left/right sidebars or top/bottom docks
      if (
        px < vp.padLeft - 6 ||
        px > vp.w - vp.padRight + 6 ||
        py < vp.padTop - 22 ||
        py > vp.h - vp.padBottom + 16
      ) {
        return null;
      }
      const [wx, wy] = toWorld(px, py, vp);
      return [clamp(wx, -0.80, 0.80), clamp(wy, -0.46, 0.46)];
    });
    return () => registerScreenToWorld(null);
  }, [registerScreenToWorld]);

  useEffect(() => {
    drawFrame(snapshot, params);
  }, [
    drawFrame,
    snapshot,
    params,
    selectedIds,
    selectedEntity,
    showForces,
    showErrors,
    projection,
    hasRightPanel,
    leftPanelInsetPx,
  ]);

  /** Find what is under the pointer, in the same priority the map draws and clicks use */
  const hitTestHover = (px: number, py: number): HoverTarget | null => {
    const vp = vpRef.current;
    const live = latestSnapRef.current;
    const curProj = uiRef.current.projection;
    const disp = dispRef.current;

    if (curProj === "space") {
      for (let idx = live.influences.length - 1; idx >= 0; idx--) {
        const inf = live.influences[idx];
        const [ix, iy] = toScreen(inf.x, inf.y, vp);
        if (Math.hypot(px - ix, py - iy) <= 18) return { kind: "influence", id: inf.id };
      }
      const b = live.beacon;
      if (b.active && b.strength > 0.02) {
        const [bx, by] = toScreen(b.x, b.y, vp);
        if (Math.hypot(px - bx, py - by) <= 20) return { kind: b.mode };
      }
    }

    let bestAgent = -1;
    let bestD = 15;
    for (const a of live.agents) {
      const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
      const d = Math.hypot(px - ax, py - ay);
      if (d < (a.alive ? bestD : Math.min(bestD, 9))) {
        bestD = d;
        bestAgent = a.id;
      }
    }
    if (bestAgent >= 0) return { kind: "agent", id: bestAgent };

    if (curProj === "space" && live.worldCitizens.length > 0) {
      const worldAlpha = clamp((params.realityExposure - 0.04) / 0.35, 0, 1);
      for (const wc of live.worldCitizens) {
        if (worldAlpha < 0.03 && wc.stage === "citizen") continue;
        const [wx, wy] = toScreen(wc.x, wc.y, vp);
        if (Math.hypot(px - wx, py - wy) <= 11) return { kind: "citizen", id: wc.id };
      }
    }

    // Links: curved deference branches first (drawn on top), then thin trust lines
    const distToSeg = (x1: number, y1: number, x2: number, y2: number) => {
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len2 = dx * dx + dy * dy || 1;
      const t = clamp(((px - x1) * dx + (py - y1) * dy) / len2, 0, 1);
      return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
    };
    for (const e of live.edges) {
      if (!e.isPrimaryBranch || e.asymmetry < 0.06) continue;
      const [x0, y0] = toScreen(disp.x[e.to], disp.y[e.to], vp);
      const [x2, y2] = toScreen(disp.x[e.from], disp.y[e.from], vp);
      // Same curve FieldCanvas draws: a quadratic arc (space/belief) or a vertical bezier (tree)
      const point = (t: number): [number, number] => {
        if (curProj === "tree") {
          const midY = y0 + (y2 - y0) * 0.55;
          const u = 1 - t;
          return [
            u * u * u * x0 + 3 * u * u * t * x0 + 3 * u * t * t * x2 + t * t * t * x2,
            u * u * u * y0 + 3 * u * u * t * midY + 3 * u * t * t * midY + t * t * t * y2,
          ];
        }
        const mx = 0.5 * (x0 + x2) - (y2 - y0) * 0.14;
        const my = 0.5 * (y0 + y2) + (x2 - x0) * 0.14;
        const u = 1 - t;
        return [u * u * x0 + 2 * u * t * mx + t * t * x2, u * u * y0 + 2 * u * t * my + t * t * y2];
      };
      let prev = point(0);
      for (let k = 1; k <= 12; k++) {
        const cur = point(k / 12);
        if (distToSeg(prev[0], prev[1], cur[0], cur[1]) <= 5) {
          return { kind: "edge", from: e.from, to: e.to, branch: true };
        }
        prev = cur;
      }
    }
    for (const e of live.edges) {
      if (e.isPrimaryBranch || e.weight < 0.1) continue;
      const [x1, y1] = toScreen(disp.x[e.from], disp.y[e.from], vp);
      const [x2, y2] = toScreen(disp.x[e.to], disp.y[e.to], vp);
      if (distToSeg(x1, y1, x2, y2) <= 4) return { kind: "edge", from: e.from, to: e.to, branch: false };
    }
    return null;
  };

  /** Update the hover tooltip; re-render only when the target changes or the pointer moves on */
  const updateHover = (e: React.PointerEvent<HTMLCanvasElement>, px: number, py: number) => {
    if (e.buttons !== 0 || e.pointerType === "touch") {
      if (hover) setHover(null);
      return;
    }
    const t = hitTestHover(px, py);
    if (!t) {
      if (hover) setHover(null);
      return;
    }
    if (!hover || hoverKey(hover.t) !== hoverKey(t) || Math.hypot(hover.x - e.clientX, hover.y - e.clientY) > 18) {
      setHover({ t, x: e.clientX, y: e.clientY });
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    setHover(null);
    if (e.button === 2) return; // Right-click is handled cleanly by onContextMenu
    const canvas = canvasRef.current;
    if (!canvas) return;
    e.preventDefault();
    onOpenContextMenu?.(null);
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;
    const live = latestSnapRef.current;
    const curProj = uiRef.current.projection;
    const disp = dispRef.current;
    const modKey = e.shiftKey || e.metaKey || e.ctrlKey;

    // 1. User-Placeable External Influence diamond hit-test (Interaction Space OR Belief Space!)
    if (curProj === "space" && live.influences.length > 0 && onMoveInfluence) {
      for (let idx = live.influences.length - 1; idx >= 0; idx--) {
        const inf = live.influences[idx];
        const [ix, iy] = toScreen(inf.x, inf.y, vp);
        if (Math.hypot(px - ix, py - iy) <= 22) {
          onSelectEntity?.({ kind: "influence", id: inf.id });
          draggingInfIdRef.current = inf.id;
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }
    } else if (curProj === "belief" && live.influences.length > 0 && onDragInfluenceBelief) {
      for (let idx = live.influences.length - 1; idx >= 0; idx--) {
        const inf = live.influences[idx];
        const [ix, iy] = toScreen(inf.bx * BELIEF_PLANE_R, -inf.by * BELIEF_PLANE_R, vp);
        if (Math.hypot(px - ix, py - iy) <= 20) {
          onSelectEntity?.({ kind: "influence", id: inf.id });
          draggingInfBeliefIdRef.current = inf.id;
          const [wx, wy] = toWorld(px, py, vp);
          onDragInfluenceBelief(inf.id, wx / BELIEF_PLANE_R, -wy / BELIEF_PLANE_R);
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }
    }

    if (curProj === "space" && live.beacon.active) {
      const [bx, by] = toScreen(live.beacon.x, live.beacon.y, vp);
      if (Math.hypot(px - bx, py - by) <= 28) {
        onSelectEntity?.({ kind: live.beacon.mode });
        draggingBeaconRef.current = true;
        onDragBeaconState?.(true);
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    } else if (curProj === "belief" && live.beacon.active) {
      const [bx, by] =
        live.beacon.mode === "predator"
          ? toScreen(live.beacon.predBx * BELIEF_PLANE_R, -live.beacon.predBy * BELIEF_PLANE_R, vp)
          : toScreen(
              live.beacon.targetBx * BELIEF_PLANE_R,
              -live.beacon.targetBy * BELIEF_PLANE_R,
              vp,
            );
      if (Math.hypot(px - bx, py - by) <= 22) {
        onSelectEntity?.({ kind: live.beacon.mode });
        return;
      }
    }

    for (const a of live.agents) {
      if (!a.alive) continue;
      const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
      if (Math.hypot(px - ax, py - ay) <= 20) {
        const alreadyInMulti = uiRef.current.selectedIds.length > 1 && uiRef.current.selectedIds.includes(a.id);
        if (modKey) {
          onSelect(a.id, true);
        } else if (!alreadyInMulti || curProj !== "belief") {
          onSelect(a.id, false);
        }
        if (curProj === "belief" && onDragBelief && !modKey) {
          draggingBeliefIdRef.current = a.id;
          const [wx, wy] = toWorld(px, py, vp);
          onDragBelief(a.id, wx / BELIEF_PLANE_R, -wy / BELIEF_PLANE_R);
          canvas.setPointerCapture(e.pointerId);
        }
        return;
      }
    }

    // 3. Draggable World Passersby (rim dots) when visible in Interaction Space!
    if (curProj === "space" && !modKey && params.realityExposure > 0.06 && onDragCitizen) {
      for (const wc of live.worldCitizens) {
        const [wx, wy] = toScreen(wc.x, wc.y, vp);
        if (Math.hypot(px - wx, py - wy) <= 16) {
          draggingCitizenIdRef.current = wc.id;
          const [worldX, worldY] = toWorld(px, py, vp);
          onDragCitizen(wc.id, clamp(worldX, -0.82, 0.82), clamp(worldY, -0.48, 0.48));
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }
    }

    // Shift+drag or Cmd/Ctrl+drag on empty canvas starts Marquee box-select!
    // (A stationary Shift+click on empty Interaction Space still drops an External Influence on pointerUp!)
    if (modKey) {
      marqueeRef.current = {
        active: true,
        additive: e.metaKey || e.ctrlKey || (e.shiftKey && uiRef.current.selectedIds.length > 0),
        isShiftOnly: e.shiftKey && !e.metaKey && !e.ctrlKey,
        x0: px,
        y0: py,
        x1: px,
        y1: py,
      };
      canvas.setPointerCapture(e.pointerId);
      return;
    }

    // Plain drag empty canvas pans smoothly!
    panningRef.current = {
      active: true,
      moved: false,
      startX: px,
      startY: py,
      startPanX: camRef.current.panX,
      startPanY: camRef.current.panY,
    };
    canvas.setPointerCapture(e.pointerId);
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    e.preventDefault();
    const live = latestSnapRef.current;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;
    const curProj = uiRef.current.projection;
    const disp = dispRef.current;

    // 1. Right-click External Influence diamond -> select it into SelectionDock
    if (live.influences.length > 0 && (curProj === "space" || curProj === "belief")) {
      for (let idx = live.influences.length - 1; idx >= 0; idx--) {
        const inf = live.influences[idx];
        const [ix, iy] =
          curProj === "belief"
            ? toScreen(inf.bx * BELIEF_PLANE_R, -inf.by * BELIEF_PLANE_R, vp)
            : toScreen(inf.x, inf.y, vp);
        if (Math.hypot(px - ix, py - iy) <= 24) {
          onOpenContextMenu?.(null);
          onSelectEntity?.({ kind: "influence", id: inf.id });
          return;
        }
      }
    }

    // 1B. Right-click active Predator or Reality beacon -> select it into SelectionDock
    if (live.beacon.active && (curProj === "space" || curProj === "belief")) {
      const [bx, by] =
        curProj === "space"
          ? toScreen(live.beacon.x, live.beacon.y, vp)
          : live.beacon.mode === "predator"
            ? toScreen(live.beacon.predBx * BELIEF_PLANE_R, -live.beacon.predBy * BELIEF_PLANE_R, vp)
            : toScreen(
                live.beacon.targetBx * BELIEF_PLANE_R,
                -live.beacon.targetBy * BELIEF_PLANE_R,
                vp,
              );
      if (Math.hypot(px - bx, py - by) <= (curProj === "space" ? 28 : 22)) {
        onOpenContextMenu?.(null);
        onSelectEntity?.({ kind: live.beacon.mode });
        return;
      }
    }

    // 2. Right-click an agent -> preserve multi-selection if already selected, else select into SelectionDock
    for (const a of live.agents) {
      if (!a.alive) continue;
      const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
      if (Math.hypot(px - ax, py - ay) <= 22) {
        onOpenContextMenu?.(null);
        const curSel = uiRef.current.selectedIds;
        if (!curSel.includes(a.id)) {
          onSelect(a.id, false);
        }
        return;
      }
    }

    // 3. Right-click empty canvas -> compact canvas menu
    const [wx, wy] = toWorld(px, py, vp);
    onOpenContextMenu?.({
      kind: "canvas",
      x: e.clientX,
      y: e.clientY,
      worldX: curProj === "space" ? clamp(wx, -0.78, 0.78) : undefined,
      worldY: curProj === "space" ? clamp(wy, -0.44, 0.44) : undefined,
    });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    updateHover(e, px, py);

    if (marqueeRef.current.active) {
      marqueeRef.current.x1 = px;
      marqueeRef.current.y1 = py;
      drawFrame(latestSnapRef.current, params);
      return;
    }

    if (draggingCitizenIdRef.current !== null && onDragCitizen) {
      const [wx, wy] = toWorld(px, py, vpRef.current);
      onDragCitizen(draggingCitizenIdRef.current, clamp(wx, -0.82, 0.82), clamp(wy, -0.48, 0.48));
      return;
    }

    if (draggingInfIdRef.current !== null && onMoveInfluence) {
      const [wx, wy] = toWorld(px, py, vpRef.current);
      onMoveInfluence(draggingInfIdRef.current, clamp(wx, -0.82, 0.82), clamp(wy, -0.48, 0.48));
      return;
    }

    if (draggingInfBeliefIdRef.current !== null && onDragInfluenceBelief) {
      const [wx, wy] = toWorld(px, py, vpRef.current);
      onDragInfluenceBelief(draggingInfBeliefIdRef.current, wx / BELIEF_PLANE_R, -wy / BELIEF_PLANE_R);
      return;
    }

    if (draggingBeliefIdRef.current !== null && onDragBelief) {
      const [wx, wy] = toWorld(px, py, vpRef.current);
      onDragBelief(draggingBeliefIdRef.current, wx / BELIEF_PLANE_R, -wy / BELIEF_PLANE_R);
      return;
    }

    if (draggingBeaconRef.current) {
      const [wx, wy] = toWorld(px, py, vpRef.current);
      onMoveBeacon(clamp(wx, -0.82, 0.82), clamp(wy, -0.48, 0.48));
      return;
    }

    const pan = panningRef.current;
    if (pan.active) {
      const dx = px - pan.startX;
      const dy = py - pan.startY;
      if (Math.hypot(dx, dy) > 3) pan.moved = true;
      camRef.current = {
        ...camRef.current,
        panX: clamp(pan.startPanX + dx, -560, 560),
        panY: clamp(pan.startPanY + dy, -420, 420),
      };
      syncCamUi();
    }
  };

  const handlePointerUp = () => {
    if (marqueeRef.current.active) {
      const mq = marqueeRef.current;
      marqueeRef.current.active = false;
      const dragDist = Math.hypot(mq.x1 - mq.x0, mq.y1 - mq.y0);
      if (dragDist <= 5) {
        // Stationary Shift+click on empty Interaction Space -> place External Influence right there!
        if (mq.isShiftOnly && uiRef.current.projection === "space" && onAddInfluence) {
          const [wx, wy] = toWorld(mq.x0, mq.y0, vpRef.current);
          onAddInfluence(clamp(wx, -0.78, 0.78), clamp(wy, -0.44, 0.44));
        }
      } else if (onSelectMany) {
        const minX = Math.min(mq.x0, mq.x1);
        const maxX = Math.max(mq.x0, mq.x1);
        const minY = Math.min(mq.y0, mq.y1);
        const maxY = Math.max(mq.y0, mq.y1);
        const vp = vpRef.current;
        const disp = dispRef.current;
        const hits: number[] = [];
        for (const a of latestSnapRef.current.agents) {
          if (!a.alive) continue;
          const [ax, ay] = toScreen(disp.x[a.id], disp.y[a.id], vp);
          if (ax >= minX && ax <= maxX && ay >= minY && ay <= maxY) {
            hits.push(a.id);
          }
        }
        onSelectMany(hits, mq.additive);
      }
      drawFrame(latestSnapRef.current, params);
      return;
    }
    if (draggingCitizenIdRef.current !== null) {
      draggingCitizenIdRef.current = null;
      onDragCitizen?.(null);
    }
    if (draggingInfIdRef.current !== null) {
      draggingInfIdRef.current = null;
    }
    if (draggingInfBeliefIdRef.current !== null) {
      draggingInfBeliefIdRef.current = null;
    }
    if (draggingBeliefIdRef.current !== null) {
      draggingBeliefIdRef.current = null;
      onDragBelief?.(null);
    }
    if (draggingBeaconRef.current) {
      draggingBeaconRef.current = false;
      onDragBeaconState?.(false);
    }
    if (panningRef.current.active) {
      const wasClick = !panningRef.current.moved;
      panningRef.current.active = false;
      if (wasClick) {
        onSelect(null, false);
        onSelectEntity?.(null);
      }
    }
  };

  return (
    <>
      <canvas
        ref={canvasRef}
        className="realm-canvas"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => setHover(null)}
        onContextMenu={handleContextMenu}
        onDoubleClick={resetCamera}
      />
      {hover && <MapHoverTooltip hover={hover} snapshot={snapshot} showErrors={showErrors} />}
      <div
        className="sr-zoom-pill"
        aria-label="Canvas zoom controls"
      >
        <button
          type="button"
          onClick={() => applyZoom(camRef.current.zoom / 1.22)}
          title="Zoom out (or scroll / pinch)"
        >
          −
        </button>
        <button
          type="button"
          className={`sr-zoom-val${camUi.moved ? " moved" : ""}`}
          onClick={resetCamera}
          title="Reset zoom and pan (or double-click canvas)"
        >
          {Math.round(camUi.zoom * 100)}%
        </button>
        <button
          type="button"
          onClick={() => applyZoom(camRef.current.zoom * 1.22)}
          title="Zoom in (or scroll / pinch)"
        >
          +
        </button>
      </div>
    </>
  );
}
