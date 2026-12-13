import { useCallback, useEffect, useRef, useState } from "react";
import {
  EDGE_VERT_FLOATS,
  MAX_EXTERNAL_GPU_AGENTS,
  MAX_EXTERNAL_GPU_EDGE_VERTS,
  type GpuCameraParams,
  type GpuExternalFrameInput,
} from "../gpu/WebGpuLevel1cEngine.js";
import { AGENT_STRIDE_FLOATS } from "../gpu/level1cShaders.js";
import { computeArenaBounds } from "../models/level1cModel.js";
import { beliefVecColor, beliefVecRGB, clamp } from "./colorMap.js";
import type { ContextMenuPos } from "./ContextMenu.js";
import { HoverTooltip, positionTooltipElement } from "./HoverTooltip.js";
import type {
  RealmEntitySelection,
  RealmHoverTarget,
  RealmHoverText,
  RealmSnapshot,
  ViewProjection,
} from "./realmTypes.js";

interface Props {
  snapshot: RealmSnapshot;
  selectedIds: number[];
  selectedEntity?: RealmEntitySelection | null;
  showForces: boolean;
  showErrors: boolean;
  projection: ViewProjection;
  leftPanelInsetPx?: number;
  paintActive?: boolean;
  paintRadius?: number;
  paintBx?: number;
  paintBy?: number;
  gpuMode?: boolean;
  exactGpuMode?: boolean;
  webGpuReady?: boolean;
  onGpuCanvasMount?: (canvas: HTMLCanvasElement | null) => void;
  onRenderGpu?: (camera: GpuCameraParams) => void;
  onRenderExternalGpu?: (frame: GpuExternalFrameInput) => void;
  describeHover?: (
    target: RealmHoverTarget,
    snapshot: RealmSnapshot,
    showErrors: boolean,
  ) => RealmHoverText | null;
  onSelect: (id: number | null, toggle?: boolean) => void;
  onSelectMany?: (ids: number[], additive?: boolean) => void;
  onSelectEntity?: (entity: RealmEntitySelection | null) => void;
  onOpenContextMenu?: (menu: ContextMenuPos | null) => void;
  onMovePatch?: (x: number, y: number) => void;
  onDragBelief?: (agentId: number | null, bx?: number, by?: number) => void;
  onPaintWorld?: (wx: number, wy: number) => void;
  registerDraw?: (fn: ((snap: RealmSnapshot) => void) | null) => void;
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
  leftPanelInsetPx: number,
  arenaRadius: number,
  cam: CameraState,
  arenaAspect = 0,
  arenaHalfX?: number,
  arenaHalfY?: number,
): Viewport {
  if (arenaAspect > 0) {
    const bounds = computeArenaBounds(arenaRadius, arenaAspect);
    const halfX = arenaHalfX && arenaHalfX > 0 ? arenaHalfX : bounds.halfX;
    const halfY = arenaHalfY && arenaHalfY > 0 ? arenaHalfY : bounds.halfY;
    const padLeft = 10;
    const padRight = 10;
    const padTop = 10;
    const padBottom = 10;
    const usableW = Math.max(100, w - padLeft - padRight);
    const usableH = Math.max(100, h - padTop - padBottom);
    const baseScale = Math.min(usableW / (2 * halfX), usableH / (2 * halfY));
    const baseCx = w / 2;
    const baseCy = h / 2;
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
  const isEdgeToEdge = leftPanelInsetPx === 0;
  const padLeft = isEdgeToEdge ? 18 : w > 960 ? leftPanelInsetPx : 24;
  const padRight = isEdgeToEdge ? (w > 1060 ? 304 : 36) : w > 1060 ? 300 : 36;
  const padTop = isEdgeToEdge ? 114 : 96;
  const padBottom = isEdgeToEdge ? 188 : 44;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const extent = Math.max(0.92, arenaRadius) / 0.92;
  const baseScale = Math.min(usableW / (2.08 * extent), usableH / (1.88 * extent));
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

function traceRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const cr = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + cr, y);
  ctx.lineTo(x + w - cr, y);
  ctx.arcTo(x + w, y, x + w, y + cr, cr);
  ctx.lineTo(x + w, y + h - cr);
  ctx.arcTo(x + w, y + h, x + w - cr, y + h, cr);
  ctx.lineTo(x + cr, y + h);
  ctx.arcTo(x, y + h, x, y + h - cr, cr);
  ctx.lineTo(x, y + cr);
  ctx.arcTo(x, y, x + cr, y, cr);
  ctx.closePath();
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
  gate: number,
) {
  const m = clamp(wingMorph, 0, 1);
  // Bioluminescent 2-ring optical halation (zero shadowBlur!)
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
    ctx.arc(ax, ay, maskGap > 0.16 ? r - 2.6 : r - 1.6, 0, Math.PI * 2);
    ctx.fill();

    // Subtle translucent cellular nucleus specular sheen
    ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
    ctx.beginPath();
    ctx.arc(ax - r * 0.24, ay - r * 0.24, Math.max(1.5, r * 0.24), 0, Math.PI * 2);
    ctx.fill();

    // Veiled sensory curtain when active gate is largely closed
    if (gate < 0.35) {
      ctx.strokeStyle = "rgba(15, 23, 42, 0.65)";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(ax, ay, Math.max(2, r - 2.4), Math.PI * 0.15, Math.PI * 0.85);
      ctx.stroke();
    }

    ctx.strokeStyle = beliefVecColor(sx, sy, 1.0);
    ctx.lineWidth = maskGap > 0.16 ? 4.4 : 2.3;
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.stroke();
    return;
  }

  const wingPts: Array<[number, number]> = [
    [1.3, 0.0],
    [0.62, -0.24],
    [-0.12, -0.5],
    [-0.86, -0.76],
    [-0.62, -0.38],
    [-0.46, -0.16],
    [-0.36, 0.0],
    [-0.46, 0.16],
    [-0.62, 0.38],
    [-0.86, 0.76],
    [-0.12, 0.5],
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
    const [wx, wy] = wingPts[k]!;
    const px = (cx + (wx - cx) * smoothM) * r;
    const py = (cy + (wy - cy) * smoothM) * r;
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = beliefVecColor(bx, by, 0.94);
  ctx.fill();
  ctx.strokeStyle = beliefVecColor(sx, sy, 0.99);
  ctx.lineWidth = maskGap > 0.16 ? 3.4 - 0.9 * smoothM : 2.1 - 0.75 * smoothM;
  ctx.stroke();

  ctx.fillStyle = "rgba(255, 255, 255, 0.34)";
  ctx.beginPath();
  ctx.arc(r * 0.22 * smoothM, 0, Math.max(1.4, r * 0.2), 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

const BELIEF_PLANE_R = 0.52;

function computeProjectionTargets(
  snap: RealmSnapshot,
  projection: ViewProjection,
  outX: Float64Array,
  outY: Float64Array,
): { maxTier: number } {
  const { agents, metrics } = snap;
  const N = agents.length;

  if (projection === "space") {
    for (let i = 0; i < N; i++) {
      outX[i] = agents[i]!.x;
      outY[i] = agents[i]!.y;
    }
    return { maxTier: metrics.maxTierDepth };
  }

  if (projection === "belief") {
    for (let i = 0; i < N; i++) {
      const a = agents[i]!;
      const jAng = i * 2.3999632;
      const jRad = 0.012 * (0.4 + 0.6 * ((i % 5) / 4));
      outX[i] = clamp(a.bx * BELIEF_PLANE_R + Math.cos(jAng) * jRad, -0.78, 0.78);
      outY[i] = clamp(-a.by * BELIEF_PLANE_R + Math.sin(jAng) * jRad, -0.72, 0.72);
    }
    return { maxTier: metrics.maxTierDepth };
  }

  let maxDepth = 0;
  const byDepth: number[][] = [];
  const isolated: number[] = [];

  for (let i = 0; i < N; i++) {
    const a = agents[i]!;
    if (!a.alive) {
      outX[i] = a.x;
      outY[i] = a.y;
      continue;
    }
    if (a.parentId < 0 && a.inTrust < 0.14 && a.outTrust < 0.18) {
      isolated.push(i);
      continue;
    }
    const d = a.tierDepth;
    if (d > maxDepth) maxDepth = d;
    while (byDepth.length <= d) byDepth.push([]);
    byDepth[d]!.push(i);
  }

  if (maxDepth === 0) {
    for (let i = 0; i < N; i++) {
      outX[i] = agents[i]!.x;
      outY[i] = agents[i]!.y;
    }
    return { maxTier: 0 };
  }

  const totalLevels = Math.max(1, maxDepth);
  for (let d = 0; d <= maxDepth; d++) {
    const row = byDepth[d] ?? [];
    row.sort((ia, ib) => {
      const pa = agents[ia]!.parentId;
      const pb = agents[ib]!.parentId;
      const xa = pa >= 0 ? outX[pa]! : agents[ia]!.x;
      const xb = pb >= 0 ? outX[pb]! : agents[ib]!.x;
      return Math.abs(xa - xb) > 0.02 ? xa - xb : ia - ib;
    });
    const count = row.length;
    const width =
      d === 0 ? Math.min(0.54, (count - 1) * 0.24) : Math.min(1.4, (count - 1) * 0.17);
    const yLevel = -0.42 + (d / totalLevels) * 0.76;
    for (let idx = 0; idx < count; idx++) {
      const id = row[idx]!;
      const pa = agents[id]!.parentId;
      const frac = count === 1 ? 0 : idx / (count - 1) - 0.5;
      const arch = d > 0 ? (0.25 - frac * frac) * 0.05 : 0;
      if (d >= 2 && count <= 2 && pa >= 0) {
        const offset = count === 1 ? 0 : idx === 0 ? -0.1 : 0.1;
        outX[id] = clamp(outX[pa]! + offset, -0.82, 0.82);
      } else {
        outX[id] = frac * width;
      }
      outY[id] = clamp(yLevel - arch, -0.46, 0.42);
    }
  }

  for (let k = 0; k < isolated.length; k++) {
    const id = isolated[k]!;
    const frac = isolated.length === 1 ? 0 : k / (isolated.length - 1) - 0.5;
    outX[id] = frac * Math.min(1.0, (isolated.length - 1) * 0.18);
    outY[id] = 0.55;
  }

  return { maxTier: maxDepth };
}

function hoverKey(t: RealmHoverTarget | null): string {
  if (!t) return "";
  switch (t.kind) {
    case "agent":
      return `agent:${t.id}`;
    case "edge":
      return `edge:${t.from}:${t.to}`;
    case "site":
      return `site:${t.id}`;
    case "reality":
      return "reality";
  }
}

export function RealmCanvas({
  snapshot,
  selectedIds,
  selectedEntity = null,
  showForces,
  showErrors,
  projection,
  leftPanelInsetPx = 344,
  paintActive = false,
  paintRadius = 0.24,
  paintBx = 0.75,
  paintBy = 0.0,
  gpuMode = false,
  exactGpuMode = false,
  webGpuReady = false,
  onGpuCanvasMount,
  onRenderGpu,
  onRenderExternalGpu,
  describeHover,
  onSelect,
  onSelectMany,
  onSelectEntity,
  onOpenContextMenu,
  onMovePatch,
  onDragBelief,
  onPaintWorld,
  registerDraw,
  registerScreenToWorld,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const gpuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const onRenderGpuRef = useRef(onRenderGpu);
  onRenderGpuRef.current = onRenderGpu;
  const onRenderExternalGpuRef = useRef(onRenderExternalGpu);
  onRenderExternalGpuRef.current = onRenderExternalGpu;
  const extAgentsScratchRef = useRef(
    new Float32Array(MAX_EXTERNAL_GPU_AGENTS * AGENT_STRIDE_FLOATS),
  );
  const extEdgesScratchRef = useRef(
    new Float32Array(MAX_EXTERNAL_GPU_EDGE_VERTS * EDGE_VERT_FLOATS),
  );
  const draggingPatchRef = useRef(false);
  const draggingBeliefIdRef = useRef<number | null>(null);
  const paintingRef = useRef(false);
  const cursorScreenRef = useRef<{ x: number; y: number } | null>(null);

  const marqueeRef = useRef<{
    active: boolean;
    additive: boolean;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  }>({ active: false, additive: false, x0: 0, y0: 0, x1: 0, y1: 0 });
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
  const lastCamUiRef = useRef<{ zoom: number; moved: boolean }>({ zoom: 1, moved: false });
  const [hover, setHover] = useState<{ t: RealmHoverTarget; x: number; y: number } | null>(null);
  const overlayHasInkRef = useRef(true);
  const hoverKeyRef = useRef<string>("");
  const hoverTipElRef = useRef<HTMLDivElement | null>(null);
  const hoverRafRef = useRef<number>(0);
  const pendingHoverPosRef = useRef<{ sx: number; sy: number; cx: number; cy: number } | null>(null);

  const vpRef = useRef<Viewport>({
    w: 1200,
    h: 760,
    baseCx: 600,
    baseCy: 380,
    baseScale: 380,
    cx: 600,
    cy: 380,
    scale: 380,
    padLeft: 344,
    padRight: 300,
    padTop: 96,
    padBottom: 44,
  });
  const sizeRef = useRef<{ w: number; h: number }>({
    w: typeof window !== "undefined" ? Math.max(1, window.innerWidth) : 1200,
    h: typeof window !== "undefined" ? Math.max(1, window.innerHeight) : 760,
  });
  const latestSnapRef = useRef<RealmSnapshot>(snapshot);
  const lastDrawnSnapRef = useRef<RealmSnapshot | null>(null);
  const lastDrawnSelIdsRef = useRef<number[] | null>(null);
  const lastDrawnOverlayKeyRef = useRef<string>("");
  const selSetCacheRef = useRef<{ ids: number[]; set: Set<number> }>({ ids: [], set: new Set() });
  const marqueeElRef = useRef<HTMLDivElement | null>(null);
  const uiRef = useRef({
    selectedIds,
    selectedEntity,
    showForces,
    showErrors,
    projection,
    leftPanelInsetPx,
    paintActive,
    paintRadius,
    paintBx,
    paintBy,
    gpuMode,
    exactGpuMode,
    webGpuReady,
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
    initCount: number;
    lastProj: ViewProjection;
    morphFrames: number;
  }>({
    x: new Float64Array(64),
    y: new Float64Array(64),
    tx: new Float64Array(64),
    ty: new Float64Array(64),
    initCount: 0,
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
    leftPanelInsetPx,
    paintActive,
    paintRadius,
    paintBx,
    paintBy,
    gpuMode,
    exactGpuMode,
    webGpuReady,
  };

  useEffect(() => {
    return () => {
      if (hoverRafRef.current) {
        cancelAnimationFrame(hoverRafRef.current);
        hoverRafRef.current = 0;
      }
    };
  }, []);

  useEffect(() => {
    onGpuCanvasMount?.(gpuCanvasRef.current);
    return () => onGpuCanvasMount?.(null);
  }, [onGpuCanvasMount]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const sync = () => {
      const w = Math.max(1, Math.round(canvas.clientWidth));
      const h = Math.max(1, Math.round(canvas.clientHeight));
      sizeRef.current = { w, h };
      const gpuEl = gpuCanvasRef.current;
      if (gpuEl) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const tw = Math.round(w * dpr);
        const th = Math.round(h * dpr);
        if (gpuEl.width !== tw || gpuEl.height !== th) {
          gpuEl.width = tw;
          gpuEl.height = th;
        }
      }
    };
    sync();
    const ro = new ResizeObserver(sync);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  const getSelSet = useCallback((ids: number[]): Set<number> => {
    if (selSetCacheRef.current.ids !== ids) {
      selSetCacheRef.current = { ids, set: new Set(ids) };
    }
    return selSetCacheRef.current.set;
  }, []);

  const drawFrame = useCallback((snap: RealmSnapshot) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    latestSnapRef.current = snap;
    lastDrawnSnapRef.current = snap;
    const {
      selectedIds: selIds,
      selectedEntity: selEnt,
      showForces: forcesOn,
      showErrors: errorsOn,
      projection: curProj,
      leftPanelInsetPx: leftInset,
      paintActive: pActive,
      paintRadius: pRadius,
      paintBx: pBx,
      paintBy: pBy,
      gpuMode: isGpuMode,
      exactGpuMode: isExactGpuMode,
      webGpuReady: isWebGpuReady,
    } = uiRef.current;
    lastDrawnSelIdsRef.current = selIds;
    lastDrawnOverlayKeyRef.current = `${selEnt?.kind ?? ""}|${forcesOn ? 1 : 0}|${errorsOn ? 1 : 0}|${curProj}|${pActive ? 1 : 0}|${pRadius}|${pBx}|${pBy}|${isGpuMode ? 1 : 0}|${isExactGpuMode ? 1 : 0}|${isWebGpuReady ? 1 : 0}`;

    const selSet = getSelSet(selIds);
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
      overlayHasInkRef.current = false;
    }

    const arenaBounds = computeArenaBounds(snap.arenaRadius, snap.arenaAspect ?? 0);
    const arenaHalfX =
      snap.arenaHalfX && snap.arenaHalfX > 0 ? snap.arenaHalfX : arenaBounds.halfX;
    const arenaHalfY =
      snap.arenaHalfY && snap.arenaHalfY > 0 ? snap.arenaHalfY : arenaBounds.halfY;
    const isRectArena = arenaBounds.isRect;
    const vp = getViewport(
      cw,
      ch,
      leftInset,
      snap.arenaRadius,
      camRef.current,
      snap.arenaAspect ?? 0,
      arenaHalfX,
      arenaHalfY,
    );
    vpRef.current = vp;

    // Fast WebGPU Compute + Instanced Render path (10k / 100k / 1M swarm agents in space projection)
    const gpuCanvas = gpuCanvasRef.current;
    if (isGpuMode && !isExactGpuMode && curProj === "space" && gpuCanvas) {
      if (gpuCanvas.width !== targetW || gpuCanvas.height !== targetH) {
        gpuCanvas.width = targetW;
        gpuCanvas.height = targetH;
      }

      onRenderGpuRef.current?.({
        viewportW: cw,
        viewportH: ch,
        vpCx: vp.cx,
        vpCy: vp.cy,
        worldScale: vp.scale,
        dpr,
        padLeft: vp.padLeft,
        padTop: vp.padTop,
        baseCx: vp.baseCx,
        baseCy: vp.baseCy,
        patchSelected: selEnt?.kind === "reality",
        arenaAspect: isRectArena ? snap.arenaAspect : 0,
        arenaHalfX: isRectArena ? arenaHalfX : 0,
        arenaHalfY: isRectArena ? arenaHalfY : 0,
      });

      // Transparent 2D overlay: reveals WebGPU canvas underneath & draws Paint brush cursor
      if (pActive && cursorScreenRef.current) {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, targetW, targetH);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        overlayHasInkRef.current = true;
        const { x: cx, y: cy } = cursorScreenRef.current;
        const effRad = Math.max(pRadius, snap.arenaRadius * 0.08);
        const rPx = effRad * vp.scale;
        const [rr, rg, rb] = beliefVecRGB(pBx, pBy);
        ctx.save();
        ctx.fillStyle = `rgba(${rr}, ${rg}, ${rb}, 0.14)`;
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.fill();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = `rgba(${rr}, ${rg}, ${rb}, 0.85)`;
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      } else if (overlayHasInkRef.current) {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, targetW, targetH);
        overlayHasInkRef.current = false;
      }
      return;
    }

    const useDirectExactGpu =
      isExactGpuMode && isWebGpuReady && curProj === "space" && Boolean(gpuCanvas);
    const useExternalGpu =
      !useDirectExactGpu &&
      !isGpuMode &&
      isWebGpuReady &&
      Boolean(gpuCanvas) &&
      onRenderExternalGpuRef.current !== undefined &&
      snap.agents.length <= MAX_EXTERNAL_GPU_AGENTS;

    if (useDirectExactGpu && gpuCanvas) {
      if (gpuCanvas.width !== targetW || gpuCanvas.height !== targetH) {
        gpuCanvas.width = targetW;
        gpuCanvas.height = targetH;
      }
      onRenderGpuRef.current?.({
        viewportW: cw,
        viewportH: ch,
        vpCx: vp.cx,
        vpCy: vp.cy,
        worldScale: vp.scale,
        dpr,
        padLeft: vp.padLeft,
        padTop: vp.padTop,
        baseCx: vp.baseCx,
        baseCy: vp.baseCy,
        patchSelected: selEnt?.kind === "reality",
        arenaAspect: isRectArena ? snap.arenaAspect : 0,
        arenaHalfX: isRectArena ? arenaHalfX : 0,
        arenaHalfY: isRectArena ? arenaHalfY : 0,
      });
    } else if (!useExternalGpu) {
      overlayHasInkRef.current = true;
      // 1. Canvas 2D Fallback Backdrop + 44px Micro-Dot Grid (when WebGPU unavailable)
      const bgKey = `${cw}x${ch}@${dpr}:${leftInset}:soup1`;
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

      // 1b. Mutable World Substrate z(x, y)
      if (curProj === "space" && snap.grid.gridN >= 2) {
        const { grid } = snap;
        const cellW = (2 * grid.halfExtent) / grid.gridN;
        const cellPx = cellW * vp.scale;
        ctx.save();
        if (isRectArena) {
          const [rx0, ry0] = toScreen(-arenaHalfX, -arenaHalfY, vp);
          const [rx1, ry1] = toScreen(arenaHalfX, arenaHalfY, vp);
          const rCornerPx = Math.min(arenaHalfX, arenaHalfY) * 0.06 * vp.scale;
          traceRoundedRect(ctx, rx0, ry0, rx1 - rx0, ry1 - ry0, rCornerPx);
          ctx.clip();
        }
        for (let gy = 0; gy < grid.gridN; gy++) {
          const wy = -grid.halfExtent + (gy + 0.5) * cellW;
          for (let gx = 0; gx < grid.gridN; gx++) {
            const wx = -grid.halfExtent + (gx + 0.5) * cellW;
            const idx = gy * grid.gridN + gx;
            const zx = grid.zx[idx] ?? 0;
            const zy = grid.zy[idx] ?? 0;
            const alpha = grid.alpha[idx] ?? 0;
            const mag = Math.hypot(zx, zy);
            const [sx, sy] = toScreen(wx, wy, vp);
            const [r, g, b] = beliefVecRGB(zx, zy);
            const opacity = clamp(0.015 + mag * 0.075 + alpha * 0.17, 0.01, 0.26);
            ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${opacity.toFixed(3)})`;
            ctx.fillRect(sx - cellPx * 0.5, sy - cellPx * 0.5, cellPx + 0.8, cellPx + 0.8);
          }
        }

        if (snap.terrainMode === "pockets_and_basins") {
          const sc = snap.arenaRadius / 0.92;
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = "rgba(110, 231, 183, 0.22)";
          ctx.lineWidth = 1.1;
          for (const [px, py, pr] of [
            [-0.48 * sc, 0.36 * sc, 0.42 * sc],
            [-0.48 * sc, -0.36 * sc, 0.42 * sc],
          ] as const) {
            const [cx, cy] = toScreen(px, py, vp);
            ctx.beginPath();
            ctx.arc(cx, cy, pr * vp.scale, 0, Math.PI * 2);
            ctx.stroke();
          }
          const [bx, by] = toScreen(0.42 * sc, 0, vp);
          ctx.strokeStyle = "rgba(248, 113, 113, 0.22)";
          ctx.beginPath();
          ctx.arc(bx, by, 0.44 * sc * vp.scale, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        ctx.restore();
      }
    } else {
      if (gpuCanvas && (gpuCanvas.width !== targetW || gpuCanvas.height !== targetH)) {
        gpuCanvas.width = targetW;
        gpuCanvas.height = targetH;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, targetW, targetH);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      overlayHasInkRef.current = true;
    }

    const { agents, edges, clusters, metrics, patch } = snap;
    const hullPresence = clamp(1 - (metrics.hierarchyAsymmetry - 0.16) / 0.22, 0, 1);

    const N = agents.length;
    const disp = dispRef.current;
    if (disp.x.length < N) {
      const cap = Math.max(N, disp.x.length * 2);
      const nx = new Float64Array(cap);
      const ny = new Float64Array(cap);
      const ntx = new Float64Array(cap);
      const nty = new Float64Array(cap);
      nx.set(disp.x);
      ny.set(disp.y);
      ntx.set(disp.tx);
      nty.set(disp.ty);
      disp.x = nx;
      disp.y = ny;
      disp.tx = ntx;
      disp.ty = nty;
    }

    const { maxTier } = computeProjectionTargets(snap, curProj, disp.tx, disp.ty);
    if (disp.initCount === 0) {
      for (let i = 0; i < N; i++) {
        disp.x[i] = disp.tx[i]!;
        disp.y[i] = disp.ty[i]!;
      }
      disp.initCount = N;
    } else {
      if (disp.initCount < N) {
        for (let i = disp.initCount; i < N; i++) {
          disp.x[i] = disp.tx[i]!;
          disp.y[i] = disp.ty[i]!;
        }
        disp.initCount = N;
      } else if (disp.initCount > N) {
        disp.initCount = N;
      }
      const lerpAlpha =
        disp.morphFrames > 0 ? 0.18 : curProj === "space" ? 1.0 : curProj === "tree" ? 0.22 : 0.32;
      if (disp.morphFrames > 0) disp.morphFrames -= 1;
      for (let i = 0; i < N; i++) {
        disp.x[i] = disp.x[i]! + (disp.tx[i]! - disp.x[i]!) * lerpAlpha;
        disp.y[i] = disp.y[i]! + (disp.ty[i]! - disp.y[i]!) * lerpAlpha;
      }
    }

    if (
      useDirectExactGpu &&
      clusters.length === 0 &&
      membranesRef.current.items.length === 0 &&
      !forcesOn &&
      !(pActive && cursorScreenRef.current)
    ) {
      if (overlayHasInkRef.current) {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, targetW, targetH);
        overlayHasInkRef.current = false;
      }
      return;
    }
    if (useDirectExactGpu) {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, targetW, targetH);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      overlayHasInkRef.current = true;
    }

    // 2. Additive Bioluminescent Ambient Cluster Washes + Reality Pool + 28 Drifting Micro-Motes
    if (!useDirectExactGpu || clusters.length > 0) {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      if (curProj === "space") {
        for (const cl of clusters) {
          if (cl.size < 2) continue;
          const [cxS, cyS] = toScreen(cl.x, cl.y, vp);
          const washR = Math.max(155, Math.min(0.46, cl.radius + 0.18) * vp.scale * 1.9);
          const [r, g, b] = beliefVecRGB(cl.meanBx, cl.meanBy);
          const weight = clamp(cl.size / 14, 0.28, 1);
          const alpha = (0.075 + 0.085 * metrics.localCoherence) * weight;
          const wGrad = ctx.createRadialGradient(cxS, cyS, 12, cxS, cyS, washR);
          wGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`);
          wGrad.addColorStop(0.55, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.34).toFixed(3)})`);
          wGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
          ctx.fillStyle = wGrad;
          ctx.beginPath();
          ctx.arc(cxS, cyS, washR, 0, Math.PI * 2);
          ctx.fill();
        }

        if (patch.active && !useDirectExactGpu) {
          const [bxS, byS] = toScreen(patch.x, patch.y, vp);
          const [tr, tg, tb] = beliefVecRGB(patch.bx, patch.by);
          const washR = Math.max(170, patch.radius * vp.scale * 2.2);
          const rGrad = ctx.createRadialGradient(bxS, byS, 8, bxS, byS, washR);
          rGrad.addColorStop(0, `rgba(${tr}, ${tg}, ${tb}, 0.14)`);
          rGrad.addColorStop(0.55, "rgba(226, 232, 240, 0.05)");
          rGrad.addColorStop(1, `rgba(${tr}, ${tg}, ${tb}, 0)`);
          ctx.fillStyle = rGrad;
          ctx.beginPath();
          ctx.arc(bxS, byS, washR, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (!useDirectExactGpu) {
        const moteT = snap.t * 0.14;
        for (let k = 0; k < 28; k++) {
          const seedA = k * 1.6180339;
          const nx = (((seedA * 3.7) % 1) + 1) % 1;
          const ny = (((seedA * 6.3) % 1) + 1) % 1;
          const mx =
            vp.padLeft + nx * (cw - vp.padLeft - vp.padRight) + Math.sin(moteT + k * 0.9) * 14;
          const my =
            vp.padTop + ny * (ch - vp.padTop - vp.padBottom) + Math.cos(moteT * 0.85 + k * 1.3) * 11;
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
      }
      ctx.restore();
    }

    // Arena boundary (rendered in WebGPU when useDirectExactGpu or useExternalGpu is true)
    if (!useDirectExactGpu && !useExternalGpu && curProj === "space") {
      ctx.save();
      if (isRectArena) {
        const [rx0, ry0] = toScreen(-arenaHalfX, -arenaHalfY, vp);
        const [rx1, ry1] = toScreen(arenaHalfX, arenaHalfY, vp);
        const rCornerPx = Math.min(arenaHalfX, arenaHalfY) * 0.06 * vp.scale;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
        ctx.lineWidth = 1.1;
        traceRoundedRect(ctx, rx0, ry0, rx1 - rx0, ry1 - ry0, rCornerPx);
        ctx.stroke();
      } else {
        const [ax0, ay0] = toScreen(0, 0, vp);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(ax0, ay0, snap.arenaRadius * vp.scale, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 3. Coordinate Guides for Belief & Tree Projections

    if (curProj === "belief") {
      const [ox, oy] = toScreen(0, 0, vp);
      const unitR = BELIEF_PLANE_R * vp.scale;
      ctx.save();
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

      ctx.strokeStyle = snap.binaryActive ? "rgba(251, 113, 133, 0.42)" : "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = snap.binaryActive ? 1.6 : 1.0;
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
      ctx.fillText(snap.binaryActive ? "+e₁ (Pole A)" : "+b₁", ox + unitR * 1.26, oy + 3);
      ctx.textAlign = "right";
      ctx.fillText(snap.binaryActive ? "−e₁ (Pole B)" : "−b₁", ox - unitR * 1.26, oy + 3);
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
          const yWorld = -0.42 + (d / totalLevels) * 0.76;
          const [, sy] = toScreen(0, yWorld, vp);
          ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
          ctx.setLineDash([3, 6]);
          ctx.beginPath();
          ctx.moveTo(vp.padLeft + 18, sy);
          ctx.lineTo(vp.w - vp.padRight - 18, sy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = d === 0 ? "rgba(251, 191, 36, 0.62)" : "rgba(148, 163, 184, 0.45)";
          ctx.fillText(d === 0 ? "TIER 0 · LEADER" : `TIER ${d}`, vp.padLeft + 18, sy - 6);
        }
      } else {
        ctx.font = "500 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "rgba(148, 163, 184, 0.52)";
        ctx.textAlign = "center";
        ctx.fillText(
          "Flat egalitarian graph — raise Defer to the certain to watch tiers self-assemble",
          vp.cx,
          vp.padTop + 26,
        );
      }
      ctx.restore();
    }

    // 4. Slowly Condensing Bioluminescent Cult Membranes (only genuine enclosed clusters crystallize)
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
          const targetR = Math.min(0.42, Math.max(0.15, cl.radius * 1.08));
          let bestIdx = -1;
          let bestD = 0.28;
          for (let k = 0; k < memState.items.length; k++) {
            if (matched[k]) continue;
            const m = memState.items[k]!;
            const d = Math.hypot(m.x - cl.x, m.y - cl.y);
            if (d < bestD) {
              bestD = d;
              bestIdx = k;
            }
          }
          if (bestIdx >= 0) {
            matched[bestIdx] = 1;
            const m = memState.items[bestIdx]!;
            const posLerp = Math.min(1, mDt * 4.2);
            m.x += (cl.x - m.x) * posLerp;
            m.y += (cl.y - m.y) * posLerp;
            m.r += (targetR - m.r) * posLerp;
            m.bx += (cl.meanBx - m.bx) * posLerp;
            m.by += (cl.meanBy - m.by) * posLerp;
            const rate = cl.enclosure > m.opacity ? mDt * 0.28 : mDt * 0.85;
            m.opacity = clamp(m.opacity + (cl.enclosure - m.opacity) * Math.min(1, rate * 2.2), 0, 1);
          } else if (mDt > 0) {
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

      for (let k = memState.items.length - 1; k >= 0; k--) {
        if (k < matched.length && matched[k]) continue;
        if (k >= matched.length) continue;
        memState.items[k]!.opacity -= mDt * 0.72;
        if (memState.items[k]!.opacity <= 0.015) {
          memState.items.splice(k, 1);
        }
      }

      if (curProj === "space") {
        for (const m of memState.items) {
          const vis = clamp((m.opacity - 0.06) / 0.94, 0, 1);
          if (vis <= 0.01) continue;
          const softA = vis * vis * (3 - 2 * vis);
          const [hx, hy] = toScreen(m.x, m.y, vp);
          const hr = m.r * vp.scale;
          const [r, g, b] = beliefVecRGB(m.bx, m.by);
          const mr = Math.round(r * 0.52 + 196 * 0.48);
          const mg = Math.round(g * 0.52 + 216 * 0.48);
          const mb = Math.round(b * 0.52 + 252 * 0.48);

          ctx.save();
          const mGrad = ctx.createRadialGradient(hx, hy, hr * 0.14, hx, hy, hr);
          mGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(0.028 * softA).toFixed(3)})`);
          mGrad.addColorStop(0.74, `rgba(${mr}, ${mg}, ${mb}, ${(0.042 * softA).toFixed(3)})`);
          mGrad.addColorStop(1, `rgba(${mr}, ${mg}, ${mb}, ${(0.088 * softA).toFixed(3)})`);
          ctx.fillStyle = mGrad;
          ctx.beginPath();
          ctx.arc(hx, hy, hr, 0, Math.PI * 2);
          ctx.fill();

          ctx.strokeStyle = `rgba(${mr}, ${mg}, ${mb}, ${(0.095 * softA).toFixed(3)})`;
          ctx.lineWidth = 11;
          ctx.beginPath();
          ctx.arc(hx, hy, hr, 0, Math.PI * 2);
          ctx.stroke();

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
        ctx.restore();
      }
    }

    // 5. Reality source (counter-evidence patch ◎)
    if (patch.active && curProj === "space" && !useDirectExactGpu) {
      const [px, py] = toScreen(patch.x, patch.y, vp);
      const prPx = patch.radius * vp.scale;
      const [rr, rg, rb] = beliefVecRGB(patch.bx, patch.by);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = selEnt?.kind === "reality" ? "#ffffff" : "rgba(226, 232, 240, 0.52)";
      ctx.lineWidth = selEnt?.kind === "reality" ? 1.8 : 1.2;
      ctx.beginPath();
      ctx.arc(px, py, prPx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = `rgb(${rr}, ${rg}, ${rb})`;
      ctx.beginPath();
      ctx.arc(px, py, 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    // 5b. Opt-in Needs Resource Pixel Grid (Canvas 2D fallback when GPU field shader is inactive)
    if (snap.needsEnabled && snap.resourceGrid && curProj === "space" && !useDirectExactGpu && !useExternalGpu) {
      const rg = snap.resourceGrid;
      const dim = rg.dim;
      const halfExt = Math.max(0.25, rg.halfExtent);
      const cellSize = (2 * halfExt) / dim;
      const cellPx = Math.max(2, cellSize * vp.scale);
      ctx.save();
      if (isRectArena) {
        const [rx0, ry0] = toScreen(-arenaHalfX, -arenaHalfY, vp);
        const [rx1, ry1] = toScreen(arenaHalfX, arenaHalfY, vp);
        const rCornerPx = Math.min(arenaHalfX, arenaHalfY) * 0.06 * vp.scale;
        traceRoundedRect(ctx, rx0, ry0, rx1 - rx0, ry1 - ry0, rCornerPx);
        ctx.clip();
      }
      for (let gy = 0; gy < dim; gy++) {
        const wyTop = -halfExt + gy * cellSize;
        const rowOff = gy * dim;
        for (let gx = 0; gx < dim; gx++) {
          const cellIdx = rowOff + gx;
          const dVal = rg.density[cellIdx] ?? 0;
          if (Math.abs(dVal) <= 0.01) continue;
          const isStubborn = dVal < 0;
          const mag = clamp(Math.abs(dVal), 0, 1);
          const yVal = clamp(rg.yieldGrid[cellIdx] ?? 0, 0, 1);
          const activeLift = isStubborn ? 0.45 + 0.75 * yVal : 1.0 + 0.25 * yVal;
          const alpha = clamp((0.18 + 0.68 * mag) * activeLift, 0.1, 0.9);
          const rgb = isStubborn ? "245, 158, 11" : "52, 211, 153";
          const wxLeft = -halfExt + gx * cellSize;
          const [rx0, ry0] = toScreen(wxLeft, wyTop, vp);
          const [rx1, ry1] = toScreen(wxLeft + cellSize, wyTop + cellSize, vp);
          const left = Math.min(rx0, rx1);
          const top = Math.min(ry0, ry1);
          const wPx = Math.max(cellPx, Math.abs(rx1 - rx0));
          const hPx = Math.max(cellPx, Math.abs(ry1 - ry0));
          ctx.fillStyle = `rgba(${rgb}, ${alpha.toFixed(3)})`;
          ctx.fillRect(left, top, wPx, hPx);
          ctx.strokeStyle = `rgba(15, 23, 42, ${(alpha * 0.4).toFixed(3)})`;
          ctx.lineWidth = 0.6;
          ctx.strokeRect(left, top, wPx, hPx);
        }
      }
      ctx.restore();
    }

    // 6 & 7. Unified WebGPU Render (edges + trails + morphing minds) OR Canvas 2D fallback
    const nowSec = performance.now() / 1000;
    const pulse = 0.5 + 0.5 * Math.sin(nowSec * 5.2);
    const zoomScaleR = clamp(Math.sqrt(vp.scale / 360), 0.72, 1.35);

    if (useDirectExactGpu || useExternalGpu) {
      if (useExternalGpu) {
        const edgeVerts = extEdgesScratchRef.current;
      let evVerts = 0;
      const pushSeg = (
        x1: number,
        y1: number,
        x2: number,
        y2: number,
        r: number,
        g: number,
        b: number,
        a: number,
      ) => {
        if (evVerts + 2 > MAX_EXTERNAL_GPU_EDGE_VERTS) return;
        const o1 = evVerts * EDGE_VERT_FLOATS;
        edgeVerts[o1] = x1;
        edgeVerts[o1 + 1] = y1;
        edgeVerts[o1 + 4] = r;
        edgeVerts[o1 + 5] = g;
        edgeVerts[o1 + 6] = b;
        edgeVerts[o1 + 7] = a;
        const o2 = o1 + EDGE_VERT_FLOATS;
        edgeVerts[o2] = x2;
        edgeVerts[o2 + 1] = y2;
        edgeVerts[o2 + 4] = r;
        edgeVerts[o2 + 5] = g;
        edgeVerts[o2 + 6] = b;
        edgeVerts[o2 + 7] = a;
        evVerts += 2;
      };

      if (!snap.commCut) {
        for (const e of edges) {
          const ax = disp.x[e.from];
          const ay = disp.y[e.from];
          const bx = disp.x[e.to];
          const by = disp.y[e.to];
          if (ax === undefined || ay === undefined || bx === undefined || by === undefined) continue;
          const aFrom = agents[e.from]!;
          const aTo = agents[e.to]!;
          const isSelEdge = hasSel && (selSet.has(e.from) || selSet.has(e.to));

          let r = 0.6;
          let g = 0.7;
          let b = 0.9;
          let alpha = 0.2;
          if (errorsOn) {
            const err = clamp(e.surprise / 1.1, 0, 1);
            if (err < 0.14 && !isSelEdge) continue;
            r = 251 / 255;
            g = 146 / 255;
            b = 60 / 255;
            alpha = 0.08 + 0.65 * err * e.effWeight;
          } else {
            alpha = isSelEdge
              ? clamp(0.18 + 0.55 * e.effWeight, 0.18, 0.72)
              : e.isPrimaryBranch
                ? clamp(0.16 + 0.45 * e.effWeight, 0.14, 0.56)
                : clamp(0.05 + 0.24 * e.effWeight, 0.04, 0.28);
            if (e.isPrimaryBranch && aFrom.maskGap > 0.16) {
              r = 192 / 255;
              g = 132 / 255;
              b = 252 / 255;
            } else {
              const [cr, cg, cb] = beliefVecRGB(
                0.5 * (aFrom.sx + aTo.sx),
                0.5 * (aFrom.sy + aTo.sy),
              );
              r = cr / 255;
              g = cg / 255;
              b = cb / 255;
            }
          }

          if (curProj === "tree" && e.isPrimaryBranch) {
            const midY = by + (ay - by) * 0.55;
            const segs = 6;
            let pxPrev = bx;
            let pyPrev = by;
            for (let s = 1; s <= segs; s++) {
              const t = s / segs;
              const u = 1 - t;
              const u2 = u * u;
              const t2 = t * t;
              const cx = u2 * u * bx + 3 * u2 * t * bx + 3 * u * t2 * ax + t2 * t * ax;
              const cy = u2 * u * by + 3 * u2 * t * midY + 3 * u * t2 * midY + t2 * t * ay;
              pushSeg(pxPrev, pyPrev, cx, cy, r, g, b, alpha);
              pxPrev = cx;
              pyPrev = cy;
            }
          } else {
            pushSeg(ax, ay, bx, by, r, g, b, alpha);
          }
        }
      }

      if (curProj === "space") {
        for (let i = 0; i < N; i++) {
          const a = agents[i]!;
          if (!a.alive || a.trailX.length < 2) continue;
          const [cr, cg, cb] = beliefVecRGB(a.bx, a.by);
          const r = cr / 255;
          const g = cg / 255;
          const b = cb / 255;
          for (let k = 1; k < a.trailX.length; k++) {
            pushSeg(
              a.trailX[k - 1]!,
              a.trailY[k - 1]!,
              a.trailX[k]!,
              a.trailY[k]!,
              r,
              g,
              b,
              0.22,
            );
          }
        }
      }

      const extAgents = extAgentsScratchRef.current;
      let gpuCountExt = 0;
      for (let i = 0; i < N && gpuCountExt < MAX_EXTERNAL_GPU_AGENTS; i++) {
        const a = agents[i]!;
        if (!a.alive) continue;
        const off = gpuCountExt * AGENT_STRIDE_FLOATS;
        const isApex = metrics.apexId === a.id && metrics.hierarchyAsymmetry > 0.19;
        const isSel = selSet.has(a.id);
        const morph = curProj === "space" ? clamp(a.wingMorph, 0, 1) : 0;
        const sizeCode = isApex ? 6.0 : isSel ? 4.0 : 2.0;
        const tagCode =
          a.groupTag === "outsider"
            ? 3
            : a.groupTag === "mainstream"
              ? 2
              : a.groupTag === "cult"
                ? 1
                : 0;
        const gc = clamp(a.gate, 1e-4, 1 - 1e-4);

        extAgents[off] = disp.x[i]!;
        extAgents[off + 1] = disp.y[i]!;
        extAgents[off + 2] = a.vx;
        extAgents[off + 3] = a.vy;
        extAgents[off + 4] = a.bx;
        extAgents[off + 5] = a.by;
        extAgents[off + 6] = a.sx;
        extAgents[off + 7] = a.sy;
        extAgents[off + 8] = a.bx;
        extAgents[off + 9] = a.by;
        extAgents[off + 10] = a.sigma2;
        extAgents[off + 11] = Math.log(gc / (1 - gc));
        extAgents[off + 12] = a.empowerment;
        extAgents[off + 13] = a.maskGap;
        extAgents[off + 14] = sizeCode + morph;
        extAgents[off + 15] = tagCode;
        gpuCountExt += 1;
      }

      onRenderExternalGpuRef.current?.({
        camera: {
          viewportW: cw,
          viewportH: ch,
          vpCx: vp.cx,
          vpCy: vp.cy,
          worldScale: vp.scale,
          dpr,
          padLeft: vp.padLeft,
          padTop: vp.padTop,
          baseCx: vp.baseCx,
          baseCy: vp.baseCy,
        },
        count: gpuCountExt,
        agentsData: extAgents,
        edgeVertsData: edgeVerts,
        edgeVertCount: evVerts,
        arenaRadius: snap.arenaRadius,
        arenaAspect: isRectArena ? snap.arenaAspect : 0,
        arenaHalfX: isRectArena ? arenaHalfX : 0,
        arenaHalfY: isRectArena ? arenaHalfY : 0,
        terrainMode: snap.terrainMode,
        showField: curProj === "space",
        grid: snap.grid,
        time: snap.t,
        needsEnabled: snap.needsEnabled,
        resourceGrid: snap.resourceGrid,
      });
      }

      // Overlay crisp 2D interactive rings + #id labels (when using external/non-direct GPU path; Direct Exact GPU renders rings in shader & labels in HTML badges)
      if (!useDirectExactGpu) {
        for (let i = 0; i < N; i++) {
          const a = agents[i]!;
          if (!a.alive) continue;
          const isApex = metrics.apexId === a.id && metrics.hierarchyAsymmetry > 0.19;
          const isSel = selSet.has(a.id);
          if (!isSel && !isApex && !a.isBeliefPinned && a.realityStrain <= 0.18 && !a.hasCustomOverrides) {
            continue;
          }
          const [ax, ay] = toScreen(disp.x[i]!, disp.y[i]!, vp);
          const baseR = (isApex ? 12.5 : isSel ? 11.2 : 9.4) * zoomScaleR;
          ctx.save();
          if (isSel) {
            ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.arc(ax, ay, baseR + 5.0, 0, Math.PI * 2);
            ctx.stroke();
          }
          if (isApex) {
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.arc(ax, ay, baseR + 3.4, 0, Math.PI * 2);
            ctx.stroke();
          }
          if (a.isBeliefPinned) {
            ctx.setLineDash([3, 2]);
            ctx.strokeStyle = `rgba(251, 191, 36, ${(0.55 + 0.45 * pulse).toFixed(2)})`;
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.arc(ax, ay, baseR + 6.4, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
          } else if (a.realityStrain > 0.18) {
            const strong = a.realityStrain > 0.45;
            ctx.setLineDash([3, 2]);
            ctx.strokeStyle = strong
              ? `rgba(251, 113, 133, ${(0.45 + 0.45 * pulse).toFixed(2)})`
              : `rgba(251, 191, 36, ${(0.42 + 0.42 * pulse).toFixed(2)})`;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(ax, ay, baseR + 5.8, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          if (a.hasCustomOverrides) {
            ctx.setLineDash([2, 2]);
            ctx.strokeStyle = "rgba(56, 189, 248, 0.78)";
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.arc(ax, ay, baseR + 6.8, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          if (isSel || isApex) {
            ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
            ctx.fillStyle = "rgba(241, 245, 249, 0.85)";
            ctx.textAlign = "center";
            ctx.fillText(`#${a.id}`, ax, ay + baseR + 13);
          }
          ctx.restore();
        }
      }
    } else {
      // 6. Canvas 2D Fallback Peer Trust & Deference Edges (or Predictive Silence Error Pipes)
      if (!snap.commCut) {
        for (const e of edges) {
          const ax = disp.x[e.from];
          const ay = disp.y[e.from];
          const bx = disp.x[e.to];
          const by = disp.y[e.to];
          if (ax === undefined || ay === undefined || bx === undefined || by === undefined) continue;
          const [x1, y1] = toScreen(ax, ay, vp);
          const [x2, y2] = toScreen(bx, by, vp);
          const aFrom = agents[e.from]!;
          const aTo = agents[e.to]!;
          const isSelEdge = hasSel && (selSet.has(e.from) || selSet.has(e.to));

          if (errorsOn) {
            const err = clamp(e.surprise / 1.1, 0, 1);
            if (err < 0.14 && !isSelEdge) continue;
            ctx.strokeStyle = `rgba(251, 146, 60, ${(0.08 + 0.65 * err * e.effWeight).toFixed(3)})`;
            ctx.lineWidth = 0.8 + 2.4 * err;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            continue;
          }

          const alpha = isSelEdge
            ? clamp(0.18 + 0.55 * e.effWeight, 0.18, 0.72)
            : e.isPrimaryBranch
              ? clamp(0.16 + 0.45 * e.effWeight, 0.14, 0.56)
              : clamp(0.05 + 0.24 * e.effWeight, 0.04, 0.28);

          const col =
            e.isPrimaryBranch && aFrom.maskGap > 0.16
              ? `rgba(192, 132, 252, ${alpha.toFixed(3)})`
              : beliefVecColor(0.5 * (aFrom.sx + aTo.sx), 0.5 * (aFrom.sy + aTo.sy), alpha);

          ctx.strokeStyle = col;
          ctx.lineWidth = e.isPrimaryBranch ? 1.8 : isSelEdge ? 1.4 : 0.9;
          ctx.beginPath();
          if (curProj === "tree" && e.isPrimaryBranch) {
            const midY = y2 + (y1 - y2) * 0.55;
            ctx.moveTo(x2, y2);
            ctx.bezierCurveTo(x2, midY, x1, midY, x1, y1);
          } else {
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
          }
          ctx.stroke();
        }
      }

      // 7. Canvas 2D Fallback Bioluminescent Morphing Minds + Trails + Semantic Rings
      for (let i = 0; i < N; i++) {
        const a = agents[i]!;
        if (!a.alive) continue;
        const [ax, ay] = toScreen(disp.x[i]!, disp.y[i]!, vp);

        if (curProj === "space" && a.trailX.length > 1) {
          ctx.beginPath();
          for (let k = 0; k < a.trailX.length; k++) {
            const [tx, ty] = toScreen(a.trailX[k]!, a.trailY[k]!, vp);
            if (k === 0) ctx.moveTo(tx, ty);
            else ctx.lineTo(tx, ty);
          }
          ctx.strokeStyle = beliefVecColor(a.bx, a.by, 0.22);
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }

        const isApex = metrics.apexId === a.id && metrics.hierarchyAsymmetry > 0.19;
        const isSel = selSet.has(a.id);
        const baseR = (isApex ? 12.5 : isSel ? 11.2 : 9.4) * zoomScaleR;
        const heading = curProj === "space" ? Math.atan2(a.vy, a.vx) : 0;
        const morph = curProj === "space" ? a.wingMorph : 0;

        ctx.save();
        if (hasAnyDockSel && !isSel && curProj !== "belief") {
          ctx.globalAlpha = 0.78;
        }

        if (isSel) {
          ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 5.0, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (isApex) {
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 3.4, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (a.maskGap > 0.16) {
          ctx.strokeStyle = "rgba(192, 132, 252, 0.9)";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 3.0, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (a.sigma2 > 0.38) {
          ctx.save();
          ctx.setLineDash([2.5, 2.5]);
          ctx.strokeStyle = "rgba(148, 163, 184, 0.72)";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 4.4, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        if (a.isBeliefPinned) {
          ctx.save();
          ctx.setLineDash([3, 2]);
          ctx.strokeStyle = `rgba(251, 191, 36, ${(0.55 + 0.45 * pulse).toFixed(2)})`;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 6.4, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        } else if (a.realityStrain > 0.18) {
          const strong = a.realityStrain > 0.45;
          ctx.save();
          ctx.setLineDash([3, 2]);
          ctx.strokeStyle = strong
            ? `rgba(251, 113, 133, ${(0.45 + 0.45 * pulse).toFixed(2)})`
            : `rgba(251, 191, 36, ${(0.42 + 0.42 * pulse).toFixed(2)})`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 5.8, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        if (a.hasCustomOverrides) {
          ctx.save();
          ctx.setLineDash([2, 2]);
          ctx.strokeStyle = "rgba(56, 189, 248, 0.78)";
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 6.8, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        if (snap.needsEnabled && a.vitality !== undefined) {
          const v = clamp(a.vitality, 0, 1);
          const startAng = -Math.PI / 2;
          ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 2.6, 0, Math.PI * 2);
          ctx.stroke();
          ctx.strokeStyle = v >= 0.45 ? "#34d399" : "#f59e0b";
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(ax, ay, baseR + 2.6, startAng, startAng + v * Math.PI * 2);
          ctx.stroke();
        }

        drawMorphingMind(
          ctx,
          ax,
          ay,
          baseR,
          heading,
          morph,
          a.bx,
          a.by,
          a.sx,
          a.sy,
          a.maskGap,
          a.gate,
        );

        if (isSel || isApex) {
          ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
          ctx.fillStyle = "rgba(241, 245, 249, 0.85)";
          ctx.textAlign = "center";
          ctx.fillText(`#${a.id}`, ax, ay + baseR + 13);
        }

        ctx.restore();
      }
    }

    // 8. Live -∇F Force Vectors on Focal Agent
    if (forcesOn && curProj === "space") {
      const focal = snap.agents[snap.focalId];
      if (focal) {
        const [fx, fy] = toScreen(disp.x[focal.id]!, disp.y[focal.id]!, vp);
        const fScale = 24;
        for (const f of snap.focalForces) {
          if (Math.hypot(f.x, f.y) < 0.05) continue;
          drawArrow(ctx, fx, fy, fx + f.x * fScale, fy + f.y * fScale, f.color, 2.0);
        }
      }
    }

    // 9. Paint Brush Cursor Preview
    if (pActive && curProj === "space" && cursorScreenRef.current) {
      const { x: cx, y: cy } = cursorScreenRef.current;
      const rPx = pRadius * vp.scale;
      const [rr, rg, rb] = beliefVecRGB(pBx, pBy);
      ctx.save();
      ctx.fillStyle = `rgba(${rr}, ${rg}, ${rb}, 0.14)`;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = `rgba(${rr}, ${rg}, ${rb}, 0.85)`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
    }
  }, [getSelSet]);

  useEffect(() => {
    registerDraw?.(drawFrame);
    return () => registerDraw?.(null);
  }, [drawFrame, registerDraw]);

  useEffect(() => {
    registerScreenToWorld?.((clientX: number, clientY: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      if (
        clientX < rect.left ||
        clientX > rect.right ||
        clientY < rect.top ||
        clientY > rect.bottom
      ) {
        return null;
      }
      return toWorld(clientX - rect.left, clientY - rect.top, vpRef.current);
    });
    return () => registerScreenToWorld?.(null);
  }, [registerScreenToWorld]);

  useEffect(() => {
    const key = `${selectedEntity?.kind ?? ""}|${showForces ? 1 : 0}|${showErrors ? 1 : 0}|${projection}|${paintActive ? 1 : 0}|${paintRadius}|${paintBx}|${paintBy}|${gpuMode ? 1 : 0}|${exactGpuMode ? 1 : 0}|${webGpuReady ? 1 : 0}`;
    if (
      lastDrawnSnapRef.current === snapshot &&
      lastDrawnSelIdsRef.current === selectedIds &&
      lastDrawnOverlayKeyRef.current === key
    ) {
      return;
    }
    drawFrame(snapshot);
  }, [
    drawFrame,
    snapshot,
    selectedIds,
    selectedEntity,
    showForces,
    showErrors,
    projection,
    paintActive,
    paintRadius,
    paintBx,
    paintBy,
    gpuMode,
    exactGpuMode,
    webGpuReady,
  ]);

  const hitTestHover = (sx: number, sy: number): RealmHoverTarget | null => {
    const snap = latestSnapRef.current;
    const vp = vpRef.current;
    const disp = dispRef.current;

    if (snap.patch.active && uiRef.current.projection === "space") {
      const [px, py] = toScreen(snap.patch.x, snap.patch.y, vp);
      if (Math.hypot(sx - px, sy - py) <= 16) return { kind: "reality" };
    }

    if (
      uiRef.current.gpuMode &&
      !uiRef.current.exactGpuMode &&
      uiRef.current.projection === "space"
    ) {
      return null;
    }

    let bestId = -1;
    let bestD = 18;
    for (let i = 0; i < snap.agents.length; i++) {
      if (!snap.agents[i]?.alive) continue;
      const [ax, ay] = toScreen(disp.x[i]!, disp.y[i]!, vp);
      const d = Math.hypot(sx - ax, sy - ay);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    if (bestId >= 0) return { kind: "agent", id: bestId };

    if (snap.needsEnabled && snap.resourceGrid && uiRef.current.projection === "space") {
      const rg = snap.resourceGrid;
      const halfExt = Math.max(0.25, rg.halfExtent);
      const [wx, wy] = toWorld(sx, sy, vp);
      const cellSize = (2 * halfExt) / rg.dim;
      const gx = Math.floor((wx + halfExt) / cellSize);
      const gy = Math.floor((wy + halfExt) / cellSize);
      if (gx >= 0 && gx < rg.dim && gy >= 0 && gy < rg.dim) {
        const cellIdx = gy * rg.dim + gx;
        const dVal = rg.density[cellIdx] ?? 0;
        if (Math.abs(dVal) > 0.01) {
          return { kind: "site", id: cellIdx };
        }
      }
    }

    if (!snap.commCut) {
      const selIds = uiRef.current.selectedIds;
      const largeN = snap.agents.length > 160;
      if (!largeN || (selIds.length > 0 && selIds.length <= 16)) {
        const selSet = largeN ? getSelSet(selIds) : null;
        let bestEdge: { from: number; to: number; branch: boolean; d: number } | null = null;
        for (const e of snap.edges) {
          if (e.effWeight < 0.22) continue;
          if (selSet && !selSet.has(e.from) && !selSet.has(e.to)) continue;
          const [x1, y1] = toScreen(disp.x[e.from]!, disp.y[e.from]!, vp);
          const [x2, y2] = toScreen(disp.x[e.to]!, disp.y[e.to]!, vp);
          const dx = x2 - x1;
          const dy = y2 - y1;
          const l2 = dx * dx + dy * dy;
          if (l2 < 100) continue;
          const t = clamp(((sx - x1) * dx + (sy - y1) * dy) / l2, 0.1, 0.9);
          const dist = Math.hypot(sx - (x1 + t * dx), sy - (y1 + t * dy));
          if (dist < 7 && (!bestEdge || dist < bestEdge.d)) {
            bestEdge = { from: e.from, to: e.to, branch: e.isPrimaryBranch, d: dist };
          }
        }
        if (bestEdge) return { kind: "edge", from: bestEdge.from, to: bestEdge.to, branch: bestEdge.branch };
      }
    }

    return null;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    onOpenContextMenu?.(null);
    pendingHoverPosRef.current = null;
    if (hoverKeyRef.current !== "") {
      hoverKeyRef.current = "";
      setHover(null);
    }

    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const vp = vpRef.current;
    const snap = latestSnapRef.current;
    const disp = dispRef.current;

    if (e.button === 2) return;

    if (uiRef.current.paintActive && uiRef.current.projection === "space" && e.button === 0) {
      paintingRef.current = true;
      canvas.setPointerCapture(e.pointerId);
      const [wx, wy] = toWorld(sx, sy, vp);
      onPaintWorld?.(wx, wy);
      return;
    }

    if (snap.patch.active && uiRef.current.projection === "space" && onMovePatch) {
      const [px, py] = toScreen(snap.patch.x, snap.patch.y, vp);
      if (Math.hypot(sx - px, sy - py) <= 16) {
        draggingPatchRef.current = true;
        onSelect(null, false);
        onSelectEntity?.({ kind: "reality" });
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    let hitAgentId: number | null = null;
    if (
      !(
        uiRef.current.gpuMode &&
        !uiRef.current.exactGpuMode &&
        uiRef.current.projection === "space"
      )
    ) {
      let bestD = 18;
      for (let i = 0; i < snap.agents.length; i++) {
        if (!snap.agents[i]?.alive) continue;
        const [ax, ay] = toScreen(disp.x[i]!, disp.y[i]!, vp);
        const d = Math.hypot(sx - ax, sy - ay);
        if (d < bestD) {
          bestD = d;
          hitAgentId = i;
        }
      }
    }

    if (hitAgentId !== null) {
      if (uiRef.current.projection === "belief" && onDragBelief) {
        draggingBeliefIdRef.current = hitAgentId;
        onSelectEntity?.(null);
        onSelect(hitAgentId, e.shiftKey || e.metaKey || e.ctrlKey);
        canvas.setPointerCapture(e.pointerId);
        return;
      }
      onSelectEntity?.(null);
      onSelect(hitAgentId, e.shiftKey || e.metaKey || e.ctrlKey);
      return;
    }

    if (e.shiftKey || e.metaKey || e.ctrlKey) {
      marqueeRef.current = {
        active: true,
        additive: e.shiftKey || e.metaKey || e.ctrlKey,
        x0: sx,
        y0: sy,
        x1: sx,
        y1: sy,
      };
      canvas.setPointerCapture(e.pointerId);
      return;
    }

    panningRef.current = {
      active: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      startPanX: camRef.current.panX,
      startPanY: camRef.current.panY,
    };
    canvas.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    cursorScreenRef.current = { x: sx, y: sy };
    const vp = vpRef.current;

    if (paintingRef.current) {
      const [wx, wy] = toWorld(sx, sy, vp);
      onPaintWorld?.(wx, wy);
      drawFrame(latestSnapRef.current);
      pendingHoverPosRef.current = null;
      if (hoverKeyRef.current !== "") {
        hoverKeyRef.current = "";
        setHover(null);
      }
      return;
    }

    if (draggingPatchRef.current && onMovePatch) {
      const [wx, wy] = toWorld(sx, sy, vp);
      const s = latestSnapRef.current;
      const b = computeArenaBounds(s.arenaRadius, s.arenaAspect ?? 0);
      const boundX = (s.arenaHalfX && s.arenaHalfX > 0 ? s.arenaHalfX : b.halfX) * 1.05;
      const boundY = (s.arenaHalfY && s.arenaHalfY > 0 ? s.arenaHalfY : b.halfY) * 1.05;
      onMovePatch(clamp(wx, -boundX, boundX), clamp(wy, -boundY, boundY));
      pendingHoverPosRef.current = null;
      return;
    }

    if (draggingBeliefIdRef.current !== null && onDragBelief) {
      const [wx, wy] = toWorld(sx, sy, vp);
      const bx = clamp(wx / BELIEF_PLANE_R, -1.1, 1.1);
      const by = clamp(-wy / BELIEF_PLANE_R, -1.1, 1.1);
      onDragBelief(draggingBeliefIdRef.current, bx, by);
      pendingHoverPosRef.current = null;
      return;
    }

    if (marqueeRef.current.active) {
      marqueeRef.current.x1 = sx;
      marqueeRef.current.y1 = sy;
      const mqEl = marqueeElRef.current;
      if (mqEl) {
        const mq = marqueeRef.current;
        const rx = Math.round(Math.min(mq.x0, mq.x1));
        const ry = Math.round(Math.min(mq.y0, mq.y1));
        const rw = Math.round(Math.abs(mq.x1 - mq.x0));
        const rh = Math.round(Math.abs(mq.y1 - mq.y0));
        mqEl.style.display = "block";
        mqEl.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
        mqEl.style.width = `${rw}px`;
        mqEl.style.height = `${rh}px`;
      }
      pendingHoverPosRef.current = null;
      return;
    }

    if (panningRef.current.active) {
      const dx = e.clientX - panningRef.current.startX;
      const dy = e.clientY - panningRef.current.startY;
      if (Math.hypot(dx, dy) > 4) panningRef.current.moved = true;
      camRef.current = {
        ...camRef.current,
        panX: panningRef.current.startPanX + dx,
        panY: panningRef.current.startPanY + dy,
      };
      const nextMoved = Math.hypot(camRef.current.panX, camRef.current.panY) > 6;
      if (
        lastCamUiRef.current.zoom !== camRef.current.zoom ||
        lastCamUiRef.current.moved !== nextMoved
      ) {
        const nextCamUi = { zoom: camRef.current.zoom, moved: nextMoved };
        lastCamUiRef.current = nextCamUi;
        setCamUi(nextCamUi);
      }
      pendingHoverPosRef.current = null;
      if (hoverKeyRef.current !== "") {
        hoverKeyRef.current = "";
        setHover(null);
      }
      drawFrame(latestSnapRef.current);
      return;
    }

    if (uiRef.current.paintActive) {
      drawFrame(latestSnapRef.current);
      pendingHoverPosRef.current = null;
      if (hoverKeyRef.current !== "") {
        hoverKeyRef.current = "";
        setHover(null);
      }
      return;
    }

    pendingHoverPosRef.current = { sx, sy, cx: e.clientX, cy: e.clientY };
    if (hoverRafRef.current === 0) {
      hoverRafRef.current = requestAnimationFrame(() => {
        hoverRafRef.current = 0;
        const pos = pendingHoverPosRef.current;
        if (!pos) return;
        pendingHoverPosRef.current = null;
        if (
          paintingRef.current ||
          draggingPatchRef.current ||
          draggingBeliefIdRef.current !== null ||
          marqueeRef.current.active ||
          panningRef.current.active ||
          uiRef.current.paintActive
        ) {
          return;
        }
        const nextHover = hitTestHover(pos.sx, pos.sy);
        const nextKey = hoverKey(nextHover);
        if (nextKey === hoverKeyRef.current) {
          if (nextKey !== "" && hoverTipElRef.current) {
            positionTooltipElement(hoverTipElRef.current, pos.cx, pos.cy);
          }
        } else {
          hoverKeyRef.current = nextKey;
          setHover(nextHover ? { t: nextHover, x: pos.cx, y: pos.cy } : null);
        }
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (canvas && canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }

    if (paintingRef.current) {
      paintingRef.current = false;
      return;
    }
    if (draggingPatchRef.current) {
      draggingPatchRef.current = false;
      return;
    }
    if (draggingBeliefIdRef.current !== null) {
      draggingBeliefIdRef.current = null;
      onDragBelief?.(null);
      return;
    }
    if (marqueeRef.current.active) {
      const mq = marqueeRef.current;
      mq.active = false;
      if (marqueeElRef.current) {
        marqueeElRef.current.style.display = "none";
      }
      const xMin = Math.min(mq.x0, mq.x1);
      const xMax = Math.max(mq.x0, mq.x1);
      const yMin = Math.min(mq.y0, mq.y1);
      const yMax = Math.max(mq.y0, mq.y1);
      const hits: number[] = [];
      const vp = vpRef.current;
      const disp = dispRef.current;
      for (let i = 0; i < latestSnapRef.current.agents.length; i++) {
        if (!latestSnapRef.current.agents[i]?.alive) continue;
        const [ax, ay] = toScreen(disp.x[i]!, disp.y[i]!, vp);
        if (ax >= xMin && ax <= xMax && ay >= yMin && ay <= yMax) {
          hits.push(i);
        }
      }
      onSelectMany?.(hits, mq.additive);
      drawFrame(latestSnapRef.current);
      return;
    }
    if (panningRef.current.active) {
      const moved = panningRef.current.moved;
      panningRef.current.active = false;
      if (!moved) {
        onSelect(null, false);
        onSelectEntity?.(null);
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const oldCam = camRef.current;
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = clamp(oldCam.zoom * factor, 0.5, 64.0);
    const vp = vpRef.current;
    const wx = (sx - vp.cx) / vp.scale;
    const wy = (sy - vp.cy) / vp.scale;
    const nextScale = vp.baseScale * nextZoom;
    camRef.current = {
      zoom: nextZoom,
      panX: sx - vp.baseCx - wx * nextScale,
      panY: sy - vp.baseCy - wy * nextScale,
    };
    const nextCamUi = {
      zoom: nextZoom,
      moved: Math.hypot(camRef.current.panX, camRef.current.panY) > 6,
    };
    lastCamUiRef.current = nextCamUi;
    setCamUi(nextCamUi);
    drawFrame(latestSnapRef.current);
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas || !onOpenContextMenu) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const [wx, wy] = toWorld(sx, sy, vpRef.current);
    onOpenContextMenu({
      x: e.clientX,
      y: e.clientY,
      worldX: uiRef.current.projection === "space" ? wx : undefined,
      worldY: uiRef.current.projection === "space" ? wy : undefined,
    });
  };

  const resetCam = () => {
    camRef.current = { zoom: 1, panX: 0, panY: 0 };
    const nextCamUi = { zoom: 1, moved: false };
    lastCamUiRef.current = nextCamUi;
    setCamUi(nextCamUi);
    drawFrame(latestSnapRef.current);
  };

  const hoverText =
    hover && describeHover ? describeHover(hover.t, snapshot, showErrors) : null;

  const showGpuCanvas = Boolean(
    webGpuReady &&
      ((gpuMode && projection === "space") ||
        (exactGpuMode &&
          (projection === "space" || snapshot.agents.length <= MAX_EXTERNAL_GPU_AGENTS)) ||
        (!gpuMode && !exactGpuMode && snapshot.agents.length <= MAX_EXTERNAL_GPU_AGENTS)),
  );

  return (
    <>
      <canvas
        ref={gpuCanvasRef}
        className="realm-canvas"
        style={{ display: showGpuCanvas ? "block" : "none", pointerEvents: "none" }}
      />
      <canvas
        ref={canvasRef}
        className={`realm-canvas${paintActive && projection === "space" ? " paint-cursor" : ""}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          cursorScreenRef.current = null;
          pendingHoverPosRef.current = null;
          if (hoverRafRef.current) {
            cancelAnimationFrame(hoverRafRef.current);
            hoverRafRef.current = 0;
          }
          if (hoverKeyRef.current !== "") {
            hoverKeyRef.current = "";
            setHover(null);
          }
        }}
        onWheel={handleWheel}
        onContextMenu={handleContextMenu}
      />
      <div ref={marqueeElRef} className="sr-marquee-box" aria-hidden="true" />

      {(Math.abs(camUi.zoom - 1) > 0.04 || camUi.moved) && (
        <button
          type="button"
          className={`sr-cam-reset${leftPanelInsetPx === 0 ? " edge" : ""}`}
          style={
            leftPanelInsetPx === 0
              ? { left: 14, top: 116 }
              : { left: leftPanelInsetPx + 14 }
          }
          onClick={resetCam}
          title="Reset camera zoom & pan"
        >
          {Math.round(camUi.zoom * 100)}% · Reset view
        </button>
      )}

      {hover && hoverText && (
        <HoverTooltip
          key={hoverKey(hover.t)}
          hover={{ text: hoverText, x: hover.x, y: hover.y }}
          tipRef={hoverTipElRef}
        />
      )}
    </>
  );
}
