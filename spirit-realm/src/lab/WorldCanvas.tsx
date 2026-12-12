/**
 * Pure Layer-3 adaptive `WorldCanvas` viewport component.
 *
 * Seamlessly switches between:
 * - `Canvas2DRenderer` (`N <= 300`, or fallback if WebGL2 is unavailable)
 * - `WebGL2Renderer` (`N > 300`, single-call instanced rendering up to 100k agents)
 *
 * Supports wheel zoom around cursor, pointer drag panning, double-click camera reset,
 * and click-to-select agent hit-testing directly over `WorldFrameSoA.x` / `WorldFrameSoA.y`.
 * Strictly zero physics math and zero `../engine/*` imports.
 */

import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type MutableRefObject,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from "react";
import type {
  UiTermBreakdown,
  WorldFrame,
  WorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import {
  type Camera2D,
  DEFAULT_CAMERA,
  type RenderBackendMode,
  type RenderBackendPreference,
  clampZoom,
  hitTestAgentSoA,
  resolveRenderBackend,
  screenToWorld,
  worldScalePx,
} from "./camera.js";
import { Canvas2DRenderer, type CanvasRenderOptions } from "./Canvas2DRenderer.js";
import { WebGL2Renderer } from "./WebGL2Renderer.js";

export type { RenderBackendMode, RenderBackendPreference };

export interface WorldCanvasHandle {
  drawFrame(frame: WorldFrame, breakdown?: UiTermBreakdown | null): void;
  resetCamera(): void;
  getCamera(): Camera2D;
}

export interface WorldCanvasProps {
  readonly frame: WorldFrame | null;
  readonly breakdown?: UiTermBreakdown | null;
  readonly selectedAgentId: number | null;
  readonly onSelectAgent: (agentId: number | null) => void;
  readonly backendPreference?: RenderBackendPreference;
  readonly onBackendChange?: (backend: RenderBackendMode) => void;
  readonly showGrid?: boolean;
  readonly showEdges?: boolean;
  readonly showForces?: boolean;
  readonly showBeliefMini?: boolean;
  readonly handleRef?: MutableRefObject<WorldCanvasHandle | null>;
}

/** Construct a minimal empty `WorldFrameSoA` when a frame has no `.soa` attached. */
function fallbackSoAFromFrame(frame: WorldFrame): WorldFrameSoA {
  if (frame.soa) return frame.soa;
  const n = frame.agents.length;
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const vx = new Float32Array(n);
  const vy = new Float32Array(n);
  const bx = new Float32Array(n);
  const by = new Float32Array(n);
  const sx = new Float32Array(n);
  const sy = new Float32Array(n);
  const sigma2 = new Float32Array(n);
  const empowerment = new Float32Array(n);
  const maskGap = new Float32Array(n);
  const gate = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const a = frame.agents[i]!;
    x[i] = a.x;
    y[i] = a.y;
    vx[i] = a.vx;
    vy[i] = a.vy;
    bx[i] = a.bx;
    by[i] = a.by;
    sx[i] = a.sx;
    sy[i] = a.sy;
    sigma2[i] = a.sigma2;
    empowerment[i] = a.empowerment ?? 0;
    maskGap[i] = a.maskGap;
    gate[i] = a.gateOpenness ?? 0.5;
  }

  const eCount = frame.edges.length;
  const edgeSrc = new Uint32Array(eCount);
  const edgeDst = new Uint32Array(eCount);
  const edgeWeight = new Float32Array(eCount);
  for (let e = 0; e < eCount; e++) {
    const edge = frame.edges[e]!;
    edgeSrc[e] = edge.from;
    edgeDst[e] = edge.to;
    edgeWeight[e] = edge.weight;
  }

  return {
    frameId: frame.frameId ?? 0,
    t: frame.t,
    count: n,
    x,
    y,
    vx,
    vy,
    bx,
    by,
    sx,
    sy,
    sigma2,
    empowerment,
    maskGap,
    gate,
    edgeCount: eCount,
    edgeSrc,
    edgeDst,
    edgeWeight,
    arenaRadius: frame.arenaRadius,
    commCutActive: frame.commCutActive,
  };
}

export function WorldCanvas({
  frame,
  breakdown = null,
  selectedAgentId,
  onSelectAgent,
  backendPreference = "auto",
  onBackendChange,
  showGrid = true,
  showEdges = true,
  showForces = true,
  showBeliefMini = true,
  handleRef,
}: WorldCanvasProps) {
  const [webgl2Capable] = useState<boolean>(() => WebGL2Renderer.isSupported());
  const [camera, setCamera] = useState<Camera2D>(DEFAULT_CAMERA);

  const agentCount = frame?.soa?.count ?? frame?.agents.length ?? 0;
  const activeBackend = resolveRenderBackend(agentCount, webgl2Capable, backendPreference);

  const canvas2dElRef = useRef<HTMLCanvasElement | null>(null);
  const webgl2ElRef = useRef<HTMLCanvasElement | null>(null);
  const renderer2dRef = useRef<Canvas2DRenderer | null>(null);
  const rendererGlRef = useRef<WebGL2Renderer | null>(null);

  const cameraRef = useRef<Camera2D>(camera);
  cameraRef.current = camera;

  const latestFrameRef = useRef<WorldFrame | null>(frame);
  const latestBreakdownRef = useRef<UiTermBreakdown | null>(breakdown);
  latestFrameRef.current = frame;
  latestBreakdownRef.current = breakdown;

  const selectedRef = useRef<number | null>(selectedAgentId);
  selectedRef.current = selectedAgentId;

  const layerOptsRef = useRef({ showGrid, showEdges, showForces, showBeliefMini });
  layerOptsRef.current = { showGrid, showEdges, showForces, showBeliefMini };

  const backendRef = useRef<RenderBackendMode>(activeBackend);
  backendRef.current = activeBackend;

  const dragStateRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    startCamX: number;
    startCamY: number;
    moved: boolean;
  }>({
    active: false,
    pointerId: -1,
    startX: 0,
    startY: 0,
    startCamX: 0,
    startCamY: 0,
    moved: false,
  });

  useEffect(() => {
    onBackendChange?.(activeBackend);
  }, [activeBackend, onBackendChange]);

  // Mount/dispose Canvas 2D or WebGL2 renderer cleanly when activeBackend switches.
  // Because separate canvas elements are keyed per backend, a canvas never mixes 2d & webgl2 contexts.
  useEffect(() => {
    if (activeBackend === "canvas2d") {
      const el = canvas2dElRef.current;
      if (!el) return;
      const r2d = new Canvas2DRenderer(el);
      renderer2dRef.current = r2d;
      return () => {
        r2d.dispose();
        renderer2dRef.current = null;
      };
    }

    const el = webgl2ElRef.current;
    if (!el) return;
    try {
      const rgl = new WebGL2Renderer(el);
      rendererGlRef.current = rgl;
      return () => {
        rgl.dispose();
        rendererGlRef.current = null;
      };
    } catch {
      rendererGlRef.current = null;
      return undefined;
    }
  }, [activeBackend]);

  const paintFrame = useCallback(
    (nextFrame: WorldFrame | null, nextBreakdown: UiTermBreakdown | null) => {
      if (!nextFrame) return;
      latestFrameRef.current = nextFrame;
      latestBreakdownRef.current = nextBreakdown;

      const soa = fallbackSoAFromFrame(nextFrame);
      const opts: CanvasRenderOptions = {
        camera: cameraRef.current,
        arenaRadius: nextFrame.arenaRadius,
        commCutActive: nextFrame.commCutActive,
        selectedAgentId: selectedRef.current,
        breakdown: nextBreakdown,
        ...layerOptsRef.current,
      };

      if (backendRef.current === "webgl2" && rendererGlRef.current) {
        rendererGlRef.current.render(soa, opts);
      } else if (renderer2dRef.current) {
        renderer2dRef.current.render(soa, opts);
      }
    },
    [],
  );

  // Re-paint whenever React-level view state changes (camera, selection, breakdown, layer toggles, backend)
  useEffect(() => {
    paintFrame(frame, breakdown);
  }, [
    frame,
    breakdown,
    camera,
    selectedAgentId,
    activeBackend,
    showGrid,
    showEdges,
    showForces,
    showBeliefMini,
    paintFrame,
  ]);

  // Re-paint on window resize
  useEffect(() => {
    const onResize = () => {
      paintFrame(latestFrameRef.current, latestBreakdownRef.current);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [paintFrame]);

  useImperativeHandle(
    handleRef,
    () => ({
      drawFrame(nextFrame: WorldFrame, nextBreakdown?: UiTermBreakdown | null) {
        paintFrame(nextFrame, nextBreakdown ?? latestBreakdownRef.current);
      },
      resetCamera() {
        setCamera(DEFAULT_CAMERA);
      },
      getCamera() {
        return cameraRef.current;
      },
    }),
    [paintFrame],
  );

  const handleWheel = useCallback((e: ReactWheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const arenaRadius = latestFrameRef.current?.arenaRadius ?? 1.0;

    setCamera((prev) => {
      const [wxBefore, wyBefore] = screenToWorld(sx, sy, prev, rect.width, rect.height, arenaRadius);
      const factor = Math.exp(-e.deltaY * 0.0014);
      const nextZoom = clampZoom(prev.zoom * factor);
      const nextScale = worldScalePx(
        { ...prev, zoom: nextZoom },
        rect.width,
        rect.height,
        arenaRadius,
      );
      const nextCenterX = wxBefore - (sx - rect.width * 0.5) / nextScale;
      const nextCenterY = wyBefore + (sy - rect.height * 0.5) / nextScale;
      return { centerX: nextCenterX, centerY: nextCenterY, zoom: nextZoom };
    });
  }, []);

  const handlePointerDown = useCallback((e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      active: true,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startCamX: cameraRef.current.centerX,
      startCamY: cameraRef.current.centerY,
      moved: false,
    };
  }, []);

  const handlePointerMove = useCallback((e: ReactPointerEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    if (!drag.active || drag.pointerId !== e.pointerId) return;
    const dxPx = e.clientX - drag.startX;
    const dyPx = e.clientY - drag.startY;
    if (!drag.moved && Math.hypot(dxPx, dyPx) > 4) {
      drag.moved = true;
    }
    if (!drag.moved) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const arenaRadius = latestFrameRef.current?.arenaRadius ?? 1.0;
    const scale = worldScalePx(cameraRef.current, rect.width, rect.height, arenaRadius);
    setCamera((prev) => ({
      ...prev,
      centerX: drag.startCamX - dxPx / Math.max(scale, 1e-4),
      centerY: drag.startCamY + dyPx / Math.max(scale, 1e-4),
    }));
  }, []);

  const handlePointerUp = useCallback(
    (e: ReactPointerEvent<HTMLCanvasElement>) => {
      const drag = dragStateRef.current;
      if (!drag.active || drag.pointerId !== e.pointerId) return;
      drag.active = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }

      if (!drag.moved && latestFrameRef.current) {
        const rect = e.currentTarget.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const soa = fallbackSoAFromFrame(latestFrameRef.current);
        const hit = hitTestAgentSoA(
          soa,
          sx,
          sy,
          cameraRef.current,
          rect.width,
          rect.height,
          latestFrameRef.current.arenaRadius,
          18,
        );
        onSelectAgent(hit);
      }
    },
    [onSelectAgent],
  );

  const handleDoubleClick = useCallback(() => {
    setCamera(DEFAULT_CAMERA);
  }, []);

  return (
    <div className="lab-viewport" data-render-backend={activeBackend}>
      {activeBackend === "webgl2" ? (
        <canvas
          key="webgl2"
          ref={webgl2ElRef}
          className="lab-canvas"
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onDoubleClick={handleDoubleClick}
        />
      ) : (
        <canvas
          key="canvas2d"
          ref={canvas2dElRef}
          className="lab-canvas"
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onDoubleClick={handleDoubleClick}
        />
      )}
    </div>
  );
}
