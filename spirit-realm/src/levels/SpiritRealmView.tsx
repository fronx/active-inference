/**
 * Public Didactic Spirit Realm View (`SpiritRealmView.tsx`) powered strictly
 * by verified Level 1c (`Level1cModel` on `packages/aif-ts/`) and the shared
 * reusable UI library in `../ui/`.
 *
 * Strictly ZERO imports from `../engine/*`.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  WebGpuLevel1cEngine,
  type GpuCameraParams,
  type GpuExternalFrameInput,
} from "../gpu/WebGpuLevel1cEngine.js";
import { isWebGpuSupported } from "../gpu/webgpuTypes.js";
import {
  DIDACTIC_PRESETS,
  DIDACTIC_SCENARIOS,
  Level1cDidacticController,
  agentOverridesFromDidactic,
  confidenceToSigma2,
  createCultGroupSpecs,
  createMainstreamGroupSpecs,
  createOutsiderSpec,
  describeLevel1cHover,
  didacticControlsToLevel1cPatch,
  didacticFromAgent,
  sigma2ToConfidence,
  type DidacticControls,
  type DidacticExplainKey,
  type DidacticPresetId,
} from "../models/level1cDidacticAdapter.js";
import {
  computeArenaBounds,
  type Level1cAgentOverrides,
  type Level1cParams,
  type Level1cSpawnAgentSpec,
} from "../models/level1cModel.js";
import {
  ComposableLoop,
  ContextMenu,
  EXPLAINER_ATTR,
  EntityToolbar,
  ExplainButton,
  ExplainerPanel,
  MarkedSlider,
  RealmCanvas,
  RightLensDock,
  SelectionDock,
  TimelineDock,
  formatStopwatch,
  type AifRole,
  type ContextMenuPos,
  type DockSliderSummary,
  type LoopSlotId,
  type PhaseColumnSpec,
  type RealmAgent,
  type RealmContextAction,
  type RealmEntitySelection,
  type RealmEventItem,
  type RealmSnapshot,
  type RealmToolbarItem,
  type RightDockState,
  type SelectionOverrideSliderSpec,
  type ViewProjection,
} from "../ui/index.js";
import "../ui/ui.css";
import { buildLevel1cExplainer } from "./level1cExplainers.js";

const BASE_TIME_SCALE = 0.65;
const SMALL_POP_TIERS = [1, 24, 100] as const;
const SWARM_POP_TIERS = [1000, 10_000, 100_000, 1_000_000] as const;

function formatPopTier(count: number): string {
  if (count >= 1_000_000) return "1M";
  if (count >= 1_000) return `${Math.round(count / 1000)}k`;
  return String(count);
}

type OverridableSliderKey =
  | "realityExposure"
  | "disagreementSensitivity"
  | "certaintyDeference"
  | "conformityPressure"
  | "agencyDrive";

const SLIDER_OVERRIDE_KEYS: Record<
  OverridableSliderKey,
  readonly (keyof Level1cAgentOverrides)[]
> = {
  realityExposure: ["g0"],
  disagreementSensitivity: ["piBms", "eOut"],
  certaintyDeference: ["sigmaSoc2", "igWeight"],
  conformityPressure: ["piConformity", "piAuth"],
  agencyDrive: ["ePref"],
};

function computeViewportArenaAspect(w?: number, h?: number): number {
  const vw = w ?? (typeof window !== "undefined" ? Math.max(1, window.innerWidth) : 1280);
  const vh = h ?? (typeof window !== "undefined" ? Math.max(1, window.innerHeight) : 760);
  return Math.min(2.4, Math.max(0.65, vw / Math.max(1, vh)));
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function didacticFieldFromOverrides(
  ov: Partial<Level1cAgentOverrides>,
  params: Level1cParams,
  key: OverridableSliderKey,
): number {
  switch (key) {
    case "realityExposure":
      return clamp01(((ov.g0 ?? params.g0) - 0.18) / 0.72);
    case "disagreementSensitivity":
      return clamp01(((ov.piBms ?? params.piBms) - 1.2) / 9.8);
    case "certaintyDeference": {
      const sigSoc = Math.max(0.008, Math.min(2.2, ov.sigmaSoc2 ?? params.sigmaSoc2));
      return clamp01(Math.log(sigSoc / 2.2) / Math.log(0.008 / 2.2));
    }
    case "conformityPressure":
      return clamp01(((ov.piConformity ?? params.piConformity) - 0.15) / 5.35);
    case "agencyDrive":
      return clamp01(((ov.ePref ?? params.ePref) - 0.2) / 0.68);
  }
}

function buildExactOutsiderSpec(
  wx: number,
  wy: number,
  agents: readonly RealmAgent[],
  spawnIdx: number,
): Level1cSpawnAgentSpec {
  const base = createOutsiderSpec(wx, wy, undefined, spawnIdx);
  if (agents.length === 0) return base;
  let meanBx = 0;
  let meanBy = 0;
  for (const a of agents) {
    meanBx += a.bx;
    meanBy += a.by;
  }
  meanBx /= agents.length;
  meanBy /= agents.length;
  const len = Math.hypot(meanBx, meanBy);
  if (len <= 0.12) return base;
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const consAng = Math.atan2(meanBy, meanBx);
  let ang = consAng + Math.PI + spawnIdx * goldenAngle;
  if (len > 0.35 && spawnIdx > 0) {
    const diff = Math.atan2(Math.sin(ang - consAng), Math.cos(ang - consAng));
    if (Math.abs(diff) < 0.75) {
      ang += diff >= 0 ? 0.85 : -0.85;
    }
  }
  const mag = Math.max(0.6, Math.hypot(base.bx, base.by));
  const bx = Math.cos(ang + (Math.random() - 0.5) * 0.36) * mag;
  const by = Math.sin(ang + (Math.random() - 0.5) * 0.36) * mag;
  return { ...base, bx, by, sx: bx, sy: by };
}

function summarizeDidacticField(
  targetIds: readonly number[],
  ctrl: Level1cDidacticController,
  key: OverridableSliderKey,
  globalControls: DidacticControls,
  gpuComputeMode: "cpu" | "exact" | "swarm",
  gpuEngine: WebGpuLevel1cEngine | null,
): DockSliderSummary {
  const keys = SLIDER_OVERRIDE_KEYS[key];
  const useExact = gpuComputeMode === "exact" && gpuEngine && gpuEngine.isReady();
  let isCustom = false;
  let sum = 0;
  let minV = Infinity;
  let maxV = -Infinity;
  const count = targetIds.length;
  for (let i = 0; i < count; i++) {
    const id = targetIds[i]!;
    let val = globalControls[key];
    if (useExact) {
      const rec = gpuEngine.getExactAgentOverrideRecord(id);
      if (rec && keys.some((k) => rec.overrides[k] !== undefined)) {
        isCustom = true;
        val = didacticFieldFromOverrides(rec.overrides, ctrl.model.state.params, key);
      }
    } else {
      const raw = ctrl.model.state.agents[id];
      if (raw && keys.some((k) => raw.overrides[k] !== undefined)) {
        isCustom = true;
        val = didacticFromAgent(raw)[key];
      }
    }
    sum += val;
    if (val < minV) minV = val;
    if (val > maxV) maxV = val;
  }
  const avg = count > 0 ? sum / count : globalControls[key];
  const spread = count > 1 ? maxV - minV : 0;
  return { avg, isCustom, isMixed: spread > 0.08 };
}

export function SpiritRealmView({ headerNav }: { readonly headerNav: ReactNode }) {
  const appContainerRef = useRef<HTMLDivElement | null>(null);
  const ctrlRef = useRef<Level1cDidacticController | null>(null);
  if (!ctrlRef.current) {
    ctrlRef.current = new Level1cDidacticController("flock", 42, {
      arenaAspect: computeViewportArenaAspect(),
    });
  }
  const ctrl = ctrlRef.current;

  const [controls, setControls] = useState<DidacticControls>(() => ctrl.getControls());
  const [activePreset, setActivePreset] = useState<DidacticPresetId | null>("flock");
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<RealmEntitySelection | null>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuPos | null>(null);
  const [projection, setProjection] = useState<ViewProjection>("space");
  const [openSections, setOpenSections] = useState<RightDockState>({
    belief: true,
    tree: true,
    mind: false,
    forces: false,
    errors: false,
    bowls: false,
  });
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const [explainKey, setExplainKey] = useState<DidacticExplainKey | null>(null);
  const [explainAnchor, setExplainAnchor] = useState<HTMLElement | null>(null);
  const [loopOpen, setLoopOpen] = useState(false);
  const [selectedLoopSlot, setSelectedLoopSlot] = useState<LoopSlotId | null>(null);
  const [hoveredLoopRole, setHoveredLoopRole] = useState<AifRole | null>(null);
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const loopBreakoutRef = useRef<HTMLDivElement | null>(null);

  const [paintActive, setPaintActive] = useState(false);
  const [paintRadius, setPaintRadius] = useState(0.24);
  const [paintStrength, setPaintStrength] = useState(0.45);
  const [paintBx, setPaintBx] = useState(0.76);
  const [paintBy, setPaintBy] = useState(0.0);

  const webGpuAvailable = useMemo(() => isWebGpuSupported(), []);
  const [webGpuReady, setWebGpuReady] = useState(false);
  const [gpuComputeMode, setGpuComputeMode] = useState<"cpu" | "exact" | "swarm">("cpu");
  const [activePopTier, setActivePopTier] = useState<number>(24);
  const [gpuFps, setGpuFps] = useState<number | null>(null);
  const [overrideVersion, setOverrideVersion] = useState(0);
  const bumpOverrideVersion = useCallback(() => setOverrideVersion((v) => v + 1), []);
  const gpuEngineRef = useRef<WebGpuLevel1cEngine | null>(null);
  const gpuCanvasElRef = useRef<HTMLCanvasElement | null>(null);
  const gpuInitSeqRef = useRef(0);
  const gpuComputeModeRef = useRef<"cpu" | "exact" | "swarm">("cpu");
  gpuComputeModeRef.current = gpuComputeMode;
  const activePopTierRef = useRef<number>(24);
  activePopTierRef.current = activePopTier;
  const activePresetRef = useRef<DidacticPresetId | null>(activePreset);
  activePresetRef.current = activePreset;
  const pendingFocusRoleRef = useRef<"apex" | "exposed" | null>(null);
  const exactOutsiderIdxRef = useRef<number>(0);

  const primarySelectedId =
    selectedIds.length > 0 ? selectedIds[selectedIds.length - 1]! : null;
  const [snapshot, setSnapshot] = useState<RealmSnapshot>(() =>
    ctrl.buildSnapshot(primarySelectedId),
  );

  const playingRef = useRef(playing);
  playingRef.current = playing;
  const speedRef = useRef(speed);
  speedRef.current = speed;
  const selectedIdsRef = useRef(selectedIds);
  selectedIdsRef.current = selectedIds;
  const openSectionsRef = useRef(openSections);
  openSectionsRef.current = openSections;
  const loopOpenRef = useRef(loopOpen);
  loopOpenRef.current = loopOpen;
  const explainKeyRef = useRef(explainKey);
  explainKeyRef.current = explainKey;
  const showForcesRef = useRef(openSections.forces);
  showForcesRef.current = openSections.forces;
  const showErrorsRef = useRef(openSections.errors);
  showErrorsRef.current = openSections.errors;
  const projectionRef = useRef(projection);
  projectionRef.current = projection;
  const timeValRef = useRef<HTMLSpanElement | null>(null);
  const fpsValRef = useRef<HTMLSpanElement | null>(null);
  const lastTimeLabelRef = useRef<string>("");
  const lastSnapUiTsRef = useRef<number>(0);

  const canvasDrawRef = useRef<((snap: RealmSnapshot) => void) | null>(null);
  const pipDrawRef = useRef<((snap: RealmSnapshot) => void) | null>(null);
  const screenToWorldRef = useRef<
    ((clientX: number, clientY: number) => [number, number] | null) | null
  >(null);

  const registerCanvasDraw = useCallback(
    (fn: ((snap: RealmSnapshot) => void) | null) => {
      canvasDrawRef.current = fn;
    },
    [],
  );
  const registerPipDraw = useCallback(
    (fn: ((snap: RealmSnapshot) => void) | null) => {
      pipDrawRef.current = fn;
    },
    [],
  );
  const registerScreenToWorld = useCallback(
    (fn: ((clientX: number, clientY: number) => [number, number] | null) | null) => {
      screenToWorldRef.current = fn;
    },
    [],
  );

  const handleGpuCanvasMount = useCallback((el: HTMLCanvasElement | null) => {
    gpuCanvasElRef.current = el;
  }, []);

  const handleRenderGpu = useCallback((camera: GpuCameraParams) => {
    const engine = gpuEngineRef.current;
    if (engine && engine.isReady()) {
      engine.render(camera);
    }
  }, []);

  const handleRenderExternalGpu = useCallback((frame: GpuExternalFrameInput) => {
    const engine = gpuEngineRef.current;
    if (engine && engine.isReady()) {
      engine.renderExternalFrame(frame);
    }
  }, []);

  // Eagerly initialize one persistent WebGPU renderer on mount so 24/100 and 1k-1M share the exact same renderer
  useEffect(() => {
    if (!webGpuAvailable) return;
    const canvas = gpuCanvasElRef.current;
    if (!canvas) return;
    const seq = ++gpuInitSeqRef.current;

    void WebGpuLevel1cEngine.create(
      canvas,
      1000,
      activePresetRef.current ?? "flock",
      ctrlRef.current!.model.state.params,
      42,
    )
      .then((engine) => {
        if (gpuInitSeqRef.current !== seq) {
          engine.dispose();
          return;
        }
        gpuEngineRef.current?.dispose();
        gpuEngineRef.current = engine;
        engine.enterExactFromModel(
          ctrlRef.current!.model,
          activePresetRef.current ?? "flock",
        );
        engine.setExactSelection(selectedIdsRef.current, showErrorsRef.current);
        gpuComputeModeRef.current = "exact";
        setGpuComputeMode("exact");
        setWebGpuReady(true);
        setGpuFps(engine.getTelemetry().fps);
        const fid =
          selectedIdsRef.current.length > 0
            ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
            : null;
        const snap = engine.buildExactSnapshot(fid, showForcesRef.current);
        setSnapshot(snap);
        setControls(ctrlRef.current!.getControls());
        canvasDrawRef.current?.(snap);
        pipDrawRef.current?.(snap);
      })
      .catch(() => {
        if (gpuInitSeqRef.current !== seq) return;
        gpuComputeModeRef.current = "cpu";
        setGpuComputeMode("cpu");
        setWebGpuReady(false);
        setGpuFps(null);
      });

    return () => {
      gpuInitSeqRef.current += 1;
      gpuEngineRef.current?.dispose();
      gpuEngineRef.current = null;
      gpuComputeModeRef.current = "cpu";
      setGpuComputeMode("cpu");
      setWebGpuReady(false);
      setGpuFps(null);
    };
  }, [webGpuAvailable]);

  useEffect(() => {
    const gpuEngine = gpuEngineRef.current;
    if (gpuComputeMode === "exact" && gpuEngine && gpuEngine.isReady()) {
      gpuEngine.setExactSelection(selectedIds, openSections.errors);
      if (!playingRef.current) {
        const fid = selectedIds.length > 0 ? selectedIds[selectedIds.length - 1]! : null;
        const snap = gpuEngine.buildExactSnapshot(fid, showForcesRef.current);
        setSnapshot(snap);
        canvasDrawRef.current?.(snap);
      }
    }
  }, [gpuComputeMode, selectedIds, openSections.errors]);

  const commitFrame = useCallback(
    (focalOverride?: number | null) => {
      const gpuEngine = gpuEngineRef.current;
      const mode = gpuComputeModeRef.current;
      if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setParams(
          ctrlRef.current!.model.state.params,
          ctrlRef.current!.model.isLoopEnabled(),
        );
        const snap = gpuEngine.buildSubsampleSnapshot();
        setSnapshot(snap);
        setControls(ctrlRef.current!.getControls());
        canvasDrawRef.current?.(snap);
        pipDrawRef.current?.(snap);
        return;
      }
      const fid =
        focalOverride !== undefined
          ? focalOverride
          : selectedIdsRef.current.length > 0
            ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
            : null;
      if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setParams(
          ctrlRef.current!.model.state.params,
          ctrlRef.current!.model.isLoopEnabled(),
        );
        const snap = gpuEngine.buildExactSnapshot(fid, showForcesRef.current);
        setSnapshot(snap);
        setControls(ctrlRef.current!.getControls());
        canvasDrawRef.current?.(snap);
        pipDrawRef.current?.(snap);
        return;
      }
      const snap = ctrlRef.current!.buildSnapshot(fid);
      setSnapshot(snap);
      setControls(ctrlRef.current!.getControls());
      canvasDrawRef.current?.(snap);
      pipDrawRef.current?.(snap);
    },
    [],
  );

  // Sync rectangular arena aspect ratio to container / viewport size without resetting positions
  useEffect(() => {
    const syncAspect = (w?: number, h?: number) => {
      const nextAspect = computeViewportArenaAspect(w, h);
      const curAspect = ctrl.model.state.params.arenaAspect;
      if (Math.abs(nextAspect - curAspect) <= 1e-3) return;
      ctrl.model.setParamsInPlace({ arenaAspect: nextAspect });
      const gpuEngine = gpuEngineRef.current;
      const mode = gpuComputeModeRef.current;
      if ((mode === "exact" || mode === "swarm") && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
      }
      if (!playingRef.current) {
        commitFrame();
      }
    };
    const el = appContainerRef.current;
    if (el) {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        syncAspect(rect.width, rect.height);
      }
    }
    let ro: ResizeObserver | null = null;
    if (el && typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry) return;
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          syncAspect(width, height);
        }
      });
      ro.observe(el);
    }
    const onResize = () => syncAspect();
    window.addEventListener("resize", onResize);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", onResize);
    };
  }, [ctrl, commitFrame]);

  // Single native-vsync imperative RAF loop + ~12Hz React UI commit + honest wall-clock FPS
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let lastTs = performance.now();
    let lastRenderTs = lastTs;
    let lastUiTs = lastTs;
    lastSnapUiTsRef.current = lastTs;
    let fpsWindowStart = lastTs;
    let rafFrames = 0;

    const updateStopwatch = (t: number) => {
      const label = formatStopwatch(t);
      if (label !== lastTimeLabelRef.current) {
        lastTimeLabelRef.current = label;
        if (timeValRef.current) {
          timeValRef.current.textContent = label;
        }
      }
    };

    const frame = (now: number) => {
      if (document.hidden) {
        lastTs = now;
        fpsWindowStart = now;
        rafFrames = 0;
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      const mode = gpuComputeModeRef.current;
      if (mode === "cpu" && now - lastRenderTs < 15.5) {
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      const elapsed = Math.min(0.04, (now - lastTs) / 1000);
      lastTs = now;
      lastRenderTs = now;
      rafFrames += 1;

      const dtSim = elapsed * BASE_TIME_SCALE * speedRef.current;
      const shouldDrawPip = now - lastUiTs >= 84;
      const needsFastReactUi =
        openSectionsRef.current.mind ||
        openSectionsRef.current.forces ||
        openSectionsRef.current.errors ||
        openSectionsRef.current.bowls ||
        loopOpenRef.current ||
        explainKeyRef.current !== null;
      const uiPeriodMs = needsFastReactUi ? 84 : 500;
      const shouldCommitSnapUi = now - lastSnapUiTsRef.current >= uiPeriodMs;
      const shouldUpdateFps = now - fpsWindowStart >= 500;
      const gpuEngine = gpuEngineRef.current;

      if (shouldUpdateFps) {
        const honestFps = Math.round((rafFrames * 1000) / Math.max(1, now - fpsWindowStart));
        rafFrames = 0;
        fpsWindowStart = now;
        if (mode !== "cpu" && fpsValRef.current) {
          fpsValRef.current.textContent = `${honestFps} FPS`;
        }
      }

      if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
        const wasGliding = ctrl.isGliding();
        ctrl.advanceGlideOnly(dtSim, elapsed);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuEngine.step(dtSim);
        const snap = gpuEngine.buildSubsampleSnapshot();
        canvasDrawRef.current?.(snap);
        updateStopwatch(snap.t);
        if (shouldDrawPip) {
          lastUiTs = now;
          pipDrawRef.current?.(snap);
        }
        if (shouldCommitSnapUi) {
          lastSnapUiTsRef.current = now;
          setSnapshot(snap);
          if (wasGliding) setControls(ctrl.getControls());
        } else if (wasGliding && !ctrl.isGliding()) {
          setControls(ctrl.getControls());
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }

      if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
        const wasGliding = ctrl.isGliding();
        const res = ctrl.advanceGlideOnly(dtSim, elapsed);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuEngine.step(dtSim);
        const fid =
          selectedIdsRef.current.length > 0
            ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
            : null;
        const snap = gpuEngine.buildExactSnapshot(fid, showForcesRef.current);
        canvasDrawRef.current?.(snap);
        updateStopwatch(snap.t);
        if (projectionRef.current !== "space" || shouldDrawPip) {
          if (shouldDrawPip) lastUiTs = now;
          pipDrawRef.current?.(snap);
        }
        if (res.glideCompletedAgentId !== undefined) {
          const role = pendingFocusRoleRef.current;
          pendingFocusRoleRef.current = null;
          let focusId = res.glideCompletedAgentId;
          if (snap.agents.length > 0) {
            if (role === "apex") {
              focusId = snap.metrics.apexId;
            } else if (role === "exposed") {
              let bestScore = -Infinity;
              for (const a of snap.agents) {
                const sc = a.geomExposure + a.maskGap * 1.4;
                if (sc > bestScore) {
                  bestScore = sc;
                  focusId = a.id;
                }
              }
            } else if (focusId >= snap.agents.length) {
              focusId = snap.metrics.apexId;
            }
          }
          setSelectedIds([focusId]);
        }
        if (shouldCommitSnapUi) {
          lastSnapUiTsRef.current = now;
          setSnapshot(snap);
          if (wasGliding) setControls(ctrl.getControls());
        } else if (wasGliding && !ctrl.isGliding()) {
          setControls(ctrl.getControls());
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }

      const wasGliding = ctrl.isGliding();
      const res = ctrl.step(dtSim, elapsed);
      const fid =
        selectedIdsRef.current.length > 0
          ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
          : null;
      const snap = ctrl.buildSnapshot(fid, showForcesRef.current || shouldCommitSnapUi);
      canvasDrawRef.current?.(snap);
      pipDrawRef.current?.(snap);
      updateStopwatch(snap.t);

      if (res.glideCompletedAgentId !== undefined) {
        setSelectedIds([res.glideCompletedAgentId]);
      }

      if (shouldCommitSnapUi) {
        lastSnapUiTsRef.current = now;
        setSnapshot(snap);
        if (wasGliding) setControls(ctrl.getControls());
      } else if (wasGliding && !ctrl.isGliding()) {
        setControls(ctrl.getControls());
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, ctrl]);

  // Keyboard Escape clears paint brush, menu, loop breakout, or selection cleanly
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (contextMenu) {
        setContextMenu(null);
      } else if (paintActive) {
        setPaintActive(false);
        setSelectedEntity(null);
      } else if (loopOpen) {
        setLoopOpen(false);
        setSelectedLoopSlot(null);
        setHoveredLoopRole(null);
      } else if (selectedIdsRef.current.length > 0 || selectedEntity) {
        setSelectedIds([]);
        setSelectedEntity(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [contextMenu, paintActive, loopOpen, selectedEntity]);

  // Click-outside closes the ? Loop breakout card while keeping dock & explainer clicks intact
  useEffect(() => {
    if (!loopOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Element | null;
      if (!target) return;
      if (loopBreakoutRef.current?.contains(target)) return;
      if (target.closest?.(`[${EXPLAINER_ATTR}]`)) return;
      if (target.closest?.("[data-unified-dock]")) return;
      setLoopOpen(false);
      setSelectedLoopSlot(null);
      setHoveredLoopRole(null);
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [loopOpen]);

  const handleChangeControls = useCallback(
    (patch: Partial<DidacticControls>) => {
      pendingFocusRoleRef.current = null;
      const keys = Object.keys(patch);
      const onlyWorldSwitch =
        keys.length > 0 && keys.every((k) => k === "needsEnabled" || k === "terrainMode");
      if (!onlyWorldSwitch) {
        setActivePreset(null);
      }
      ctrl.setControls(patch, true);
      setControls(ctrl.getControls());
      commitFrame();
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const handleSelectPreset = useCallback(
    (id: string) => {
      const pid = id as DidacticPresetId;
      const curSel = selectedIdsRef.current;
      const mode = gpuComputeModeRef.current;
      const gpuEngine = gpuEngineRef.current;
      pendingFocusRoleRef.current = null;

      if (curSel.length > 0) {
        if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
          if (gpuEngine.applyPresetToExactSelection(pid, curSel)) {
            bumpOverrideVersion();
            commitFrame();
            setPlaying(true);
          }
          return;
        }
        if (mode === "cpu") {
          if (ctrl.applyPresetToSelection(pid, curSel)) {
            bumpOverrideVersion();
            commitFrame();
            setPlaying(true);
          }
          return;
        }
      }

      setActivePreset(pid);
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);

      if (pid === "solo" && gpuEngine && gpuEngine.isReady()) {
        setActivePopTier(1);
        ctrl.applyPreset("solo");
        setControls(ctrl.getControls());
        gpuEngine.enterExactFromModel(ctrl.model, "solo");
        gpuEngine.setExactSelection([], showErrorsRef.current);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuComputeModeRef.current = "exact";
        setGpuComputeMode("exact");
        setGpuFps(gpuEngine.getTelemetry().fps);
        bumpOverrideVersion();
        commitFrame(null);
        setPlaying(true);
        return;
      }

      if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
        if (pid === "cult_vs_mainstream") {
          ctrl.applyPreset(pid);
          if (activePopTierRef.current <= 160) {
            setActivePopTier(ctrl.model.state.agents.length);
            gpuEngine.enterExactFromModel(ctrl.model, pid);
          } else {
            gpuEngine.enterExactPopulation(
              activePopTierRef.current,
              pid,
              ctrl.model.state.params,
            );
          }
          gpuEngine.setExactSelection([], showErrorsRef.current);
          gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        } else {
          ctrl.startPresetGlide(pid);
          gpuEngine.clearExactGroupOverrides();
          gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        }
        setControls(ctrl.getControls());
        bumpOverrideVersion();
        commitFrame(null);
        setPlaying(true);
        return;
      }

      if (pid === "solo") {
        setActivePopTier(1);
      }
      ctrl.startPresetGlide(pid);
      setControls(ctrl.getControls());
      if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
        if (pid === "cult_vs_mainstream") {
          gpuEngine.resetPreset(pid, ctrl.model.state.params);
        } else {
          gpuEngine.queueClearGroupTags();
          gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        }
      }
      bumpOverrideVersion();
      commitFrame(null);
      setPlaying(true);
    },
    [ctrl, commitFrame, bumpOverrideVersion],
  );

  const handleChangePopulation = useCallback(
    (nAgents: number) => {
      pendingFocusRoleRef.current = null;
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);
      setActivePopTier(nAgents);

      const presetForGpu: DidacticPresetId = activePresetRef.current ?? "flock";
      const existing = gpuEngineRef.current;

      if (nAgents <= 1000 && existing && existing.isReady()) {
        if (nAgents <= 160) {
          ctrl.setPopulation(nAgents);
          existing.enterExactFromModel(ctrl.model, presetForGpu);
        } else {
          existing.enterExactPopulation(nAgents, presetForGpu, ctrl.model.state.params);
        }
        existing.setExactSelection([], showErrorsRef.current);
        existing.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuComputeModeRef.current = "exact";
        setGpuComputeMode("exact");
        setGpuFps(existing.getTelemetry().fps);
        bumpOverrideVersion();
        commitFrame(null);
        setPlaying(true);
        return;
      }

      if (nAgents >= 10_000 && webGpuAvailable) {
        gpuComputeModeRef.current = "swarm";
        setGpuComputeMode("swarm");
        setProjection("space");

        if (existing && existing.isReady()) {
          existing.resizePopulation(nAgents, presetForGpu, ctrl.model.state.params);
          existing.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
          commitFrame(null);
          setPlaying(true);
          return;
        }

        const seq = ++gpuInitSeqRef.current;
        const canvas = gpuCanvasElRef.current;
        if (!canvas) {
          gpuComputeModeRef.current = "cpu";
          setGpuComputeMode("cpu");
          setGpuFps(null);
          const cpuCount = Math.min(1000, nAgents);
          setActivePopTier(cpuCount);
          ctrl.setPopulation(cpuCount);
          commitFrame(null);
          return;
        }

        void WebGpuLevel1cEngine.create(
          canvas,
          nAgents,
          presetForGpu,
          ctrl.model.state.params,
          42,
        )
          .then((engine) => {
            if (gpuInitSeqRef.current !== seq) {
              engine.dispose();
              return;
            }
            gpuEngineRef.current?.dispose();
            gpuEngineRef.current = engine;
            setWebGpuReady(true);
            engine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
            setGpuFps(engine.getTelemetry().fps);
            commitFrame(null);
            setPlaying(true);
          })
          .catch(() => {
            if (gpuInitSeqRef.current !== seq) return;
            gpuComputeModeRef.current = "cpu";
            setGpuComputeMode("cpu");
            setGpuFps(null);
            const cpuCount = Math.min(1000, nAgents);
            setActivePopTier(cpuCount);
            ctrl.setPopulation(cpuCount);
            commitFrame(null);
          });
        return;
      }

      const cpuCount = Math.min(1000, nAgents);
      setActivePopTier(cpuCount);
      gpuComputeModeRef.current = "cpu";
      setGpuComputeMode("cpu");
      setGpuFps(null);
      ctrl.setPopulation(cpuCount);
      bumpOverrideVersion();
      commitFrame(null);
      setPlaying(true);
    },
    [ctrl, commitFrame, webGpuAvailable, bumpOverrideVersion],
  );

  const handleReset = useCallback(() => {
    pendingFocusRoleRef.current = null;
    ctrl.reset();
    const gpuEngine = gpuEngineRef.current;
    const mode = gpuComputeModeRef.current;
    const presetId = activePresetRef.current ?? "flock";
    if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
      if (activePopTierRef.current <= 160) {
        if (
          activePopTierRef.current > 24 &&
          presetId !== "cult_vs_mainstream" &&
          ctrl.model.state.agents.length !== activePopTierRef.current
        ) {
          ctrl.setPopulation(activePopTierRef.current);
        } else {
          setActivePopTier(ctrl.model.state.agents.length);
        }
        gpuEngine.enterExactFromModel(ctrl.model, presetId);
      } else {
        gpuEngine.enterExactPopulation(
          activePopTierRef.current,
          presetId,
          ctrl.model.state.params,
        );
      }
      gpuEngine.setExactSelection([], showErrorsRef.current);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    } else if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
      gpuEngine.resetPreset(presetId, ctrl.model.state.params);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    }
    setSelectedIds([]);
    setSelectedEntity(null);
    setContextMenu(null);
    bumpOverrideVersion();
    commitFrame(null);
    setPlaying(true);
  }, [ctrl, commitFrame, bumpOverrideVersion]);

  const handleStep = useCallback(() => {
    setPlaying(false);
    const gpuEngine = gpuEngineRef.current;
    const mode = gpuComputeModeRef.current;
    if ((mode === "swarm" || mode === "exact") && gpuEngine && gpuEngine.isReady()) {
      ctrl.advanceGlideOnly(0.03 * BASE_TIME_SCALE, 0);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
      gpuEngine.step(0.03 * BASE_TIME_SCALE);
      commitFrame();
      return;
    }
    ctrl.step(0.03 * BASE_TIME_SCALE, 0);
    commitFrame();
  }, [ctrl, commitFrame]);

  const handleSelectAgent = useCallback(
    (id: number | null, toggle = false) => {
      setSelectedEntity(null);
      setPaintActive(false);
      if (id === null) {
        setSelectedIds([]);
        commitFrame(null);
        return;
      }
      setSelectedIds((prev) => {
        if (!toggle) return [id];
        return prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      });
      commitFrame(id);
    },
    [commitFrame],
  );

  const handleSelectMany = useCallback(
    (ids: number[], additive = false) => {
      setSelectedEntity(null);
      setPaintActive(false);
      setSelectedIds((prev) => {
        if (!additive) return ids;
        const set = new Set(prev);
        for (const id of ids) set.add(id);
        return Array.from(set);
      });
      commitFrame(ids.length > 0 ? ids[ids.length - 1]! : null);
    },
    [commitFrame],
  );

  const handleDragBelief = useCallback(
    (agentId: number | null, bx?: number, by?: number) => {
      const gpuEngine = gpuEngineRef.current;
      if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setExactPinnedBelief(agentId, bx, by);
        commitFrame(agentId);
        return;
      }
      ctrl.model.setPinnedBelief(agentId, bx, by);
      commitFrame(agentId);
    },
    [ctrl, commitFrame],
  );

  const handleDragConfidence = useCallback(
    (ids: number[] | null, conf?: number) => {
      const gpuEngine = gpuEngineRef.current;
      if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
        if (!ids || conf === undefined) {
          gpuEngine.setExactDraggedConfidence(null);
        } else {
          gpuEngine.setExactDraggedConfidence(ids, confidenceToSigma2(conf));
        }
        commitFrame();
        return;
      }
      if (!ids || conf === undefined) {
        ctrl.model.setDraggedConfidence(null);
      } else {
        ctrl.model.setDraggedConfidence(ids, confidenceToSigma2(conf));
      }
      commitFrame();
    },
    [ctrl, commitFrame],
  );

  const handlePinConfidence = useCallback(
    (ids: number[], pinned: boolean, conf?: number) => {
      const gpuEngine = gpuEngineRef.current;
      if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setExactPinnedConfidence(
          ids,
          pinned,
          conf !== undefined ? confidenceToSigma2(conf) : undefined,
        );
        commitFrame();
        return;
      }
      ctrl.model.setPinnedConfidence(
        ids,
        pinned,
        conf !== undefined ? confidenceToSigma2(conf) : undefined,
      );
      commitFrame();
    },
    [ctrl, commitFrame],
  );

  const handlePlaceItem = useCallback(
    (kind: string, wx?: number, wy?: number) => {
      if (kind === "paint") {
        const next = !paintActive;
        setPaintActive(next);
        setSelectedIds([]);
        setSelectedEntity(next ? { kind: "paint" } : null);
        return;
      }
      setPaintActive(false);
      const gpuEngine = gpuEngineRef.current;
      const mode = gpuComputeModeRef.current;
      if (kind === "outsider") {
        if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
          const arenaR = gpuEngine.getGeometry().arenaRadius;
          const bounds = computeArenaBounds(arenaR, ctrl.model.state.params.arenaAspect);
          const x = wx ?? bounds.halfX * 0.65;
          const y = wy ?? 0.0;
          const curSnap = gpuEngine.buildExactSnapshot(null, false);
          const spec = buildExactOutsiderSpec(x, y, curSnap.agents, exactOutsiderIdxRef.current++);
          const added = gpuEngine.spawnExactAgents([spec]);
          if (added.length > 0) setSelectedIds(added);
          setSelectedEntity(null);
          bumpOverrideVersion();
          commitFrame(added[0] ?? null);
          setPlaying(true);
          return;
        }
        if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
          const arenaR = gpuEngine.getGeometry().arenaRadius;
          const bounds = computeArenaBounds(arenaR, ctrl.model.state.params.arenaAspect);
          const x = wx ?? bounds.halfX * 0.55;
          const y = wy ?? 0.0;
          gpuEngine.dropOutsiders(x, y, 64);
          setSelectedIds([]);
          setSelectedEntity(null);
          bumpOverrideVersion();
          commitFrame(null);
          setPlaying(true);
          return;
        }
        const bounds = computeArenaBounds(
          ctrl.model.state.params.arenaRadius,
          ctrl.model.state.params.arenaAspect,
        );
        const x = wx ?? bounds.halfX * 0.65;
        const y = wy ?? 0.0;
        const added = ctrl.spawnOutsiderAt(x, y);
        if (added.length > 0) setSelectedIds(added);
        setSelectedEntity(null);
        bumpOverrideVersion();
        commitFrame(added[0] ?? null);
        setPlaying(true);
        return;
      }
      if (kind === "reality") {
        if (wx === undefined && ctrl.model.state.params.patchActive) {
          setSelectedIds([]);
          setSelectedEntity({ kind: "reality" });
          return;
        }
        const activeArenaR =
          mode !== "cpu" && gpuEngine && gpuEngine.isReady()
            ? gpuEngine.getGeometry().arenaRadius
            : ctrl.model.state.params.arenaRadius;
        const bounds = computeArenaBounds(activeArenaR, ctrl.model.state.params.arenaAspect);
        const x = wx ?? bounds.halfX * 0.45;
        const y = wy ?? 0.0;
        ctrl.model.setParamsInPlace({
          patchActive: true,
          patchX: x,
          patchY: y,
          patchRadius: mode !== "cpu" ? activeArenaR * 0.22 : 0.22,
          patchStrength: 3.4,
          patchBx: -0.82,
          patchBy: 0.2,
        });
        setSelectedIds([]);
        setSelectedEntity({ kind: "reality" });
        commitFrame(null);
      }
    },
    [ctrl, paintActive, commitFrame, bumpOverrideVersion],
  );

  const handleTriggerEvent = useCallback(
    (kind: string) => {
      if (kind !== "wedge" && kind !== "expose_apex") return;
      const gpuEngine = gpuEngineRef.current;
      const mode = gpuComputeModeRef.current;
      if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
        let apexId: number | undefined;
        if (kind === "expose_apex") {
          const apex = gpuEngine.getExactApexInfo();
          const r = gpuEngine.getGeometry().arenaRadius;
          const bLen = apex ? Math.hypot(apex.bx, apex.by) : 0;
          const patchBx = apex && bLen > 0.1 ? -(apex.bx / bLen) * 0.88 : -0.88;
          const patchBy = apex && bLen > 0.1 ? -(apex.by / bLen) * 0.88 : 0.0;
          ctrl.model.setParamsInPlace({
            patchActive: true,
            patchX: apex ? apex.x : 0,
            patchY: apex ? apex.y : 0,
            patchRadius: activePopTierRef.current <= 160 ? 0.22 : r * 0.24,
            patchStrength: 3.4,
            patchBx,
            patchBy,
          });
          if (apex) {
            apexId = apex.id;
            setSelectedIds([apex.id]);
          }
          setSelectedEntity({ kind: "reality" });
        }
        gpuEngine.triggerEvent(kind);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuEngine.step(0);
        commitFrame(apexId);
        setPlaying(true);
        return;
      }
      if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
        if (kind === "expose_apex") {
          const r = gpuEngine.getGeometry().arenaRadius;
          ctrl.model.setParamsInPlace({
            patchActive: true,
            patchX: 0,
            patchY: 0,
            patchRadius: r * 0.24,
            patchStrength: 4.0,
            patchBx: -0.85,
            patchBy: 0.2,
          });
          setSelectedEntity({ kind: "reality" });
        }
        gpuEngine.triggerEvent(kind);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuEngine.step(0);
        commitFrame();
        setPlaying(true);
        return;
      }
      const res = ctrl.model.triggerDidacticEvent(kind);
      if (res.focalId !== null) setSelectedIds([res.focalId]);
      if (res.patchUpdated) setSelectedEntity({ kind: "reality" });
      commitFrame(res.focalId ?? undefined);
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const handleTryScenario = useCallback(
    (k: DidacticExplainKey) => {
      const sc = DIDACTIC_SCENARIOS[k];
      const prevPreset = activePresetRef.current;
      const presetChanged = Boolean(sc.presetId && sc.presetId !== prevPreset);
      if (sc.clearSelection) setSelectedIds([]);
      if (sc.presetId) setActivePreset(sc.presetId);
      else setActivePreset(null);
      pendingFocusRoleRef.current = sc.focusRole ?? null;

      const gpuEngine = gpuEngineRef.current;
      if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
        if (presetChanged && sc.presetId) {
          if (activePopTierRef.current <= 160) {
            ctrl.applyPreset(sc.presetId);
            if (
              activePopTierRef.current > 24 &&
              sc.presetId !== "cult_vs_mainstream" &&
              ctrl.model.state.agents.length !== activePopTierRef.current
            ) {
              ctrl.setPopulation(activePopTierRef.current);
            } else {
              setActivePopTier(ctrl.model.state.agents.length);
            }
            ctrl.startScenarioGlide(sc);
            setControls(ctrl.getControls());
            gpuEngine.enterExactFromModel(ctrl.model, sc.presetId);
          } else {
            ctrl.startScenarioGlide(sc);
            setControls(ctrl.getControls());
            gpuEngine.enterExactPopulation(
              activePopTierRef.current,
              sc.presetId,
              ctrl.model.state.params,
            );
          }
          gpuEngine.setExactSelection(
            sc.clearSelection ? [] : selectedIdsRef.current,
            showErrorsRef.current,
          );
        } else {
          ctrl.startScenarioGlide(sc);
        }
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        bumpOverrideVersion();
        commitFrame(sc.clearSelection ? null : undefined);
        setPlaying(true);
        return;
      }

      ctrl.startScenarioGlide(sc);
      bumpOverrideVersion();
      commitFrame(sc.clearSelection ? null : undefined);
      setPlaying(true);
    },
    [ctrl, commitFrame, bumpOverrideVersion],
  );

  const leftPanelInsetPx = 0;
  const canvasCenterOffsetPx = 0;

  const explainProps = (k: DidacticExplainKey) => ({
    explainOpen: explainKey === k,
    onExplain: (from: HTMLElement) => {
      setExplainAnchor(
        from.closest<HTMLElement>(
          ".sr-marked-slider, .sr-sel-slider, .sr-switch-row, .sr-loop-node, .sr-needs-pill",
        ) ?? from,
      );
      setExplainKey((cur) => (cur === k ? null : k));
    },
  });

  const agentCount = snapshot.agents.length;
  const overrideNoteMap = useMemo(() => {
    const gpuEngine = gpuEngineRef.current;
    const isExact = gpuComputeMode === "exact" && gpuEngine && gpuEngine.isReady();
    const out: Partial<
      Record<
        OverridableSliderKey,
        { readonly count: number; readonly total: number; readonly onApplyAll: () => void }
      >
    > = {};
    if (overrideVersion < 0 || agentCount === 0) return out;
    const sliderKeys: OverridableSliderKey[] = [
      "realityExposure",
      "disagreementSensitivity",
      "certaintyDeference",
      "conformityPressure",
      "agencyDrive",
    ];
    for (const sliderKey of sliderKeys) {
      const keys = SLIDER_OVERRIDE_KEYS[sliderKey];
      let count = 0;
      let total = 0;
      if (isExact) {
        const res = gpuEngine.getExactOverrideCountForKeys(keys);
        count = res.customCount;
        total = res.totalCount;
      } else {
        const rawAgents = ctrl.model.state.agents;
        total = rawAgents.length;
        for (const a of rawAgents) {
          if (keys.some((k) => a.overrides[k] !== undefined)) {
            count++;
          }
        }
      }
      if (count > 0) {
        out[sliderKey] = {
          count,
          total,
          onApplyAll: () => {
            const clearPatch: Partial<Record<keyof Level1cAgentOverrides, null>> = {};
            for (const k of keys) clearPatch[k] = null;
            if (isExact) {
              const len = gpuEngine.getCount();
              const allIds = Array.from({ length: len }, (_, idx) => idx);
              gpuEngine.setExactAgentOverrides(allIds, clearPatch);
            } else {
              const allIds = ctrl.model.state.agents.map((a) => a.id);
              ctrl.model.setAgentOverrides(allIds, clearPatch);
            }
            bumpOverrideVersion();
            handleChangeControls({ [sliderKey]: controls[sliderKey] });
          },
        };
      }
    }
    return out;
  }, [
    ctrl,
    gpuComputeMode,
    overrideVersion,
    agentCount,
    controls,
    handleChangeControls,
    bumpOverrideVersion,
  ]);

  const overrideNoteFor = (sliderKey: OverridableSliderKey) => overrideNoteMap[sliderKey];

  const renderTerrainToggle = (disabled = false) => (
    <div className={`sr-terrain-row${disabled ? " disabled" : ""}`}>
      <span className="sr-terrain-label">Terrain</span>
      <div className="sr-terrain-seg" role="group" aria-label="Terrain mode">
        <button
          type="button"
          disabled={disabled}
          className={controls.terrainMode === "uniform" ? "active" : ""}
          onClick={() => handleChangeControls({ terrainMode: "uniform" })}
        >
          Uniform
        </button>
        <button
          type="button"
          disabled={disabled}
          className={controls.terrainMode === "pockets_and_basins" ? "active" : ""}
          onClick={() => handleChangeControls({ terrainMode: "pockets_and_basins" })}
        >
          Pockets &amp; Basin
        </button>
      </div>
    </div>
  );

  const renderPopulationRow = (disabled = false) => {
    const activePop = activePopTier;
    const gpuTiers = webGpuAvailable ? SWARM_POP_TIERS : ([1000] as const);
    const gpuActive = gpuComputeMode !== "cpu" && webGpuReady;
    return (
      <div className={`sr-terrain-row${disabled ? " disabled" : ""}`}>
        <span className="sr-nodes-label-group">
          <span className="sr-terrain-label">Nodes</span>
          {gpuActive ? (
            <>
              <span
                className="sr-gpu-badge"
                title={
                  gpuComputeMode === "swarm"
                    ? "WebGPU Swarm Compute + Morphing-Mind Render active"
                    : "WebGPU Exact-Dense Physics + Morphing-Mind Render active"
                }
              >
                GPU
              </span>
              {gpuFps !== null && (
                <span ref={fpsValRef} className="sr-gpu-fps" title="Live WebGPU frame rate">
                  {gpuFps} FPS
                </span>
              )}
            </>
          ) : !webGpuAvailable ? (
            <span
              className="sr-gpu-badge muted"
              title="WebGPU is unavailable in this browser; 10k-1M GPU tiers disabled"
            >
              GPU
            </span>
          ) : null}
        </span>
        <div className="sr-terrain-seg sr-nodes-seg" role="group" aria-label="Population size">
          {SMALL_POP_TIERS.map((count) => (
            <button
              key={count}
              type="button"
              disabled={disabled}
              className={activePop === count ? "active" : ""}
              onClick={() => handleChangePopulation(count)}
            >
              {formatPopTier(count)}
            </button>
          ))}
          {gpuTiers.map((count) => (
            <button
              key={count}
              type="button"
              disabled={disabled}
              className={`${webGpuAvailable ? "gpu-tier " : ""}${activePop === count ? "active" : ""}`}
              onClick={() => handleChangePopulation(count)}
              title={
                webGpuAvailable
                  ? `Simulate & render ${count.toLocaleString()} agents on WebGPU`
                  : `Simulate ${count.toLocaleString()} agents`
              }
            >
              {formatPopTier(count)}
            </button>
          ))}
        </div>
      </div>
    );
  };

  const focalAgent =
    snapshot.agents[primarySelectedId ?? snapshot.focalId] ?? snapshot.agents[0]!;
  const piWorldBase = didacticControlsToLevel1cPatch(controls).piWorld ?? 0.6;

  const plugLabels: Record<LoopSlotId, string> = {
    world: `${
      controls.realityExposure >= 0.55
        ? "Exposed"
        : controls.realityExposure >= 0.15
          ? "Sheltered"
          : "Buffered"
    }${snapshot.patch.active ? " · evidence" : ""}`,
    sense:
      controls.certaintyDeference >= 0.45 && controls.disagreementSensitivity >= 0.45
        ? "Sensitive + defers"
        : controls.certaintyDeference >= 0.45
          ? "Defers to certain"
          : controls.disagreementSensitivity >= 0.45
            ? "Disagreement-sensitive"
            : "Open to all",
    internal:
      controls.binaryThinking >= 0.45
        ? "Black & white"
        : controls.binaryThinking >= 0.2
          ? "Leaning two-sided"
          : "Nuanced 2D",
    active: `${
      controls.conformityPressure >= 0.5 ? "Masks view" : "Speaks freely"
    }${controls.agencyDrive >= 0.6 ? " · shapes world" : ""}`,
    energy: controls.loopEnabled ? "min Fᵢ" : "OFF (Drift)",
  };

  let outsiderCount = 0;
  let customAgentCount = 0;
  for (let i = 0; i < snapshot.agents.length; i++) {
    const a = snapshot.agents[i]!;
    if (!a.alive) continue;
    if (a.groupTag === "outsider") outsiderCount += 1;
    if (a.hasCustomOverrides) customAgentCount += 1;
  }

  const toolbarItems: RealmToolbarItem[] = [
    {
      kind: "outsider",
      icon: "▲",
      name: "Outsider",
      what: "Drop a sure-footed opposing agent into the room",
      mode: "drag-or-click",
      styleClass: "predator",
      active: outsiderCount > 0,
      selected: false,
      countBadge: outsiderCount,
      dragHint: "Click or drag onto canvas to add an outsider",
    },
    {
      kind: "reality",
      icon: "◎",
      name: "Reality",
      what: "Place outside counter-evidence nearby agents can see",
      mode: "drag-or-click",
      styleClass: "reality",
      active: snapshot.patch.active,
      selected: selectedEntity?.kind === "reality",
      dragHint: snapshot.patch.active ? "Click to adjust · or drag onto map" : "Click or drag onto map",
    },
    {
      kind: "paint",
      icon: "✦",
      name: "Paint world",
      what: "Paint beliefs straight onto the world substrate",
      mode: "toggle",
      styleClass: "influence",
      active: paintActive,
      selected: paintActive || selectedEntity?.kind === "paint",
      dragHint: "Click to toggle brush · drag on canvas to paint",
    },
  ];

  const toolbarEvents: RealmEventItem[] = [
    {
      kind: "wedge",
      name: "Shock",
      what: "Jolts beliefs apart into camps without changing any slider",
    },
    {
      kind: "expose_apex",
      name: "Expose leader",
      what: "Shakes the leader's certainty and opens local counter-evidence",
    },
  ];

  const contextActions: RealmContextAction[] = (() => {
    if (!contextMenu) return [];
    const list: RealmContextAction[] = [];
    if (contextMenu.worldX !== undefined && contextMenu.worldY !== undefined) {
      const wx = contextMenu.worldX;
      const wy = contextMenu.worldY;
      list.push(
        {
          id: "outsider",
          label: "Drop outsider here",
          tone: "accent",
          onSelect: () => {
            const gpuEngine = gpuEngineRef.current;
            const mode = gpuComputeModeRef.current;
            if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
              const curSnap = gpuEngine.buildExactSnapshot(null, false);
              const spec = buildExactOutsiderSpec(
                wx,
                wy,
                curSnap.agents,
                exactOutsiderIdxRef.current++,
              );
              const added = gpuEngine.spawnExactAgents([spec]);
              if (added.length > 0) setSelectedIds(added);
              bumpOverrideVersion();
              commitFrame(added[0] ?? null);
              setPlaying(true);
              return;
            }
            if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
              gpuEngine.dropOutsiders(wx, wy, 64);
              bumpOverrideVersion();
              commitFrame(null);
              setPlaying(true);
              return;
            }
            const added = ctrl.spawnOutsiderAt(wx, wy);
            if (added.length > 0) setSelectedIds(added);
            bumpOverrideVersion();
            commitFrame(added[0] ?? null);
            setPlaying(true);
          },
        },
        {
          id: "cult",
          label: "Place a cult group here",
          badge: "+8",
          onSelect: () => {
            const gpuEngine = gpuEngineRef.current;
            const added =
              gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()
                ? gpuEngine.spawnExactAgents(createCultGroupSpecs(wx, wy, 8))
                : ctrl.spawnCultGroupAt(wx, wy, 8);
            if (added.length > 0) setSelectedIds(added);
            bumpOverrideVersion();
            commitFrame(added[0] ?? null);
            setPlaying(true);
          },
        },
        {
          id: "mainstream",
          label: "Place a mainstream group here",
          badge: "+8",
          onSelect: () => {
            const gpuEngine = gpuEngineRef.current;
            const added =
              gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()
                ? gpuEngine.spawnExactAgents(createMainstreamGroupSpecs(wx, wy, 8))
                : ctrl.spawnMainstreamGroupAt(wx, wy, 8);
            if (added.length > 0) setSelectedIds(added);
            bumpOverrideVersion();
            commitFrame(added[0] ?? null);
            setPlaying(true);
          },
        },
      );
    }
    list.push({
      id: "sel-all",
      label: "Select all agents",
      badge: snapshot.metrics.aliveCount,
      onSelect: () => handleSelectMany(snapshot.agents.map((a) => a.id), false),
    });
    const maskOrIso: number[] = [];
    for (let i = 0; i < snapshot.agents.length; i++) {
      const a = snapshot.agents[i]!;
      if (a.maskGap > 0.16 || (a.inTrust < 0.14 && a.outTrust < 0.18)) {
        maskOrIso.push(a.id);
      }
    }
    if (maskOrIso.length > 0) {
      list.push({
        id: "sel-mask",
        label: "Select masking & isolated",
        badge: maskOrIso.length,
        onSelect: () => handleSelectMany(maskOrIso, false),
      });
    }
    if (selectedIds.length > 0) {
      list.push({
        id: "clear-sel",
        label: "Clear selection",
        badge: selectedIds.length,
        onSelect: () => handleSelectAgent(null, false),
      });
    }
    if (customAgentCount > 0) {
      list.push({
        id: "reset-ov",
        label: "Reset all custom settings",
        tone: "danger",
        onSelect: () => {
          const gpuEngine = gpuEngineRef.current;
          if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
            gpuEngine.resetAllExactOverrides();
          } else {
            ctrl.model.resetAllOverrides();
          }
          bumpOverrideVersion();
          commitFrame();
        },
      });
    }
    return list;
  })();

  const applyAgentOverrides = useCallback(
    (
      ids: readonly number[],
      patch: Partial<Record<keyof Level1cAgentOverrides, number | null>>,
    ) => {
      const gpuEngine = gpuEngineRef.current;
      if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setExactAgentOverrides(ids, patch);
      } else {
        ctrl.model.setAgentOverrides(ids, patch);
      }
      bumpOverrideVersion();
      commitFrame();
    },
    [ctrl, bumpOverrideVersion, commitFrame],
  );

  const overrideByKey = useMemo(() => {
    const map = new Map<string, SelectionOverrideSliderSpec>();
    if (selectedIds.length === 0 || overrideVersion < 0 || agentCount === 0) return map;
    const gpuEngine = gpuEngineRef.current;
    const targetIds = selectedIds;
    const specs: SelectionOverrideSliderSpec[] = [
      {
        key: "realityExposure",
        label: "Contact with outside reality",
        leftHint: "Sheltered",
        rightHint: "Fully exposed",
        summary: summarizeDidacticField(
          targetIds,
          ctrl,
          "realityExposure",
          controls,
          gpuComputeMode,
          gpuEngine,
        ),
        onChange: (v) =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ realityExposure: v })),
        onReset: () =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ realityExposure: null })),
      },
      {
        key: "disagreementSensitivity",
        label: "Sensitivity to disagreement",
        leftHint: "Thick-skinned",
        rightHint: "Thin-skinned",
        summary: summarizeDidacticField(
          targetIds,
          ctrl,
          "disagreementSensitivity",
          controls,
          gpuComputeMode,
          gpuEngine,
        ),
        onChange: (v) =>
          applyAgentOverrides(
            targetIds,
            agentOverridesFromDidactic({ disagreementSensitivity: v }),
          ),
        onReset: () =>
          applyAgentOverrides(
            targetIds,
            agentOverridesFromDidactic({ disagreementSensitivity: null }),
          ),
      },
      {
        key: "certaintyDeference",
        label: "Defer to the certain",
        leftHint: "Everyone equal",
        rightHint: "Follow the surest",
        summary: summarizeDidacticField(
          targetIds,
          ctrl,
          "certaintyDeference",
          controls,
          gpuComputeMode,
          gpuEngine,
        ),
        onChange: (v) =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ certaintyDeference: v })),
        onReset: () =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ certaintyDeference: null })),
      },
      {
        key: "conformityPressure",
        label: "Pressure to fit in",
        leftHint: "Say what you think",
        rightHint: "Hide behind a mask",
        summary: summarizeDidacticField(
          targetIds,
          ctrl,
          "conformityPressure",
          controls,
          gpuComputeMode,
          gpuEngine,
        ),
        onChange: (v) =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ conformityPressure: v })),
        onReset: () =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ conformityPressure: null })),
      },
      {
        key: "agencyDrive",
        label: "Need for agency",
        leftHint: "Just fit in",
        rightHint: "Make a mark",
        summary: summarizeDidacticField(
          targetIds,
          ctrl,
          "agencyDrive",
          controls,
          gpuComputeMode,
          gpuEngine,
        ),
        onChange: (v) =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ agencyDrive: v })),
        onReset: () =>
          applyAgentOverrides(targetIds, agentOverridesFromDidactic({ agencyDrive: null })),
      },
    ];
    for (const spec of specs) {
      map.set(spec.key, spec);
    }
    return map;
  }, [
    selectedIds,
    ctrl,
    controls,
    gpuComputeMode,
    overrideVersion,
    agentCount,
    applyAgentOverrides,
  ]);

  const populationCount = gpuComputeMode === "swarm" ? activePopTier : snapshot.metrics.aliveCount;

  const phaseColumns: PhaseColumnSpec[] = [
    {
      role: "world",
      title: "World",
      sliders: [
        {
          key: "realityExposure",
          label: "Contact with outside reality",
          leftHint: "Sheltered",
          rightHint: "Fully exposed",
          globalValue: controls.realityExposure,
          onGlobalChange: (v) => handleChangeControls({ realityExposure: v }),
          overrideNote: selectedIds.length === 0 ? overrideNoteFor("realityExposure") : undefined,
          perAgentOverride: overrideByKey.get("realityExposure"),
          ...explainProps("exposure"),
        },
        {
          key: "worldMalleability",
          label: "Shapeable world",
          leftHint: "Fixed stone",
          rightHint: "Malleable clay",
          globalValue: controls.worldMalleability,
          onGlobalChange: (v) => handleChangeControls({ worldMalleability: v }),
          ...explainProps("malleability"),
        },
      ],
    },
    {
      role: "sense",
      title: "Sensation",
      sliders: [
        {
          key: "disagreementSensitivity",
          label: "Sensitivity to disagreement",
          leftHint: "Thick-skinned",
          rightHint: "Thin-skinned",
          globalValue: controls.disagreementSensitivity,
          onGlobalChange: (v) => handleChangeControls({ disagreementSensitivity: v }),
          overrideNote:
            selectedIds.length === 0 ? overrideNoteFor("disagreementSensitivity") : undefined,
          perAgentOverride: overrideByKey.get("disagreementSensitivity"),
          ...explainProps("intolerance"),
        },
        {
          key: "certaintyDeference",
          label: "Defer to the certain",
          leftHint: "Everyone equal",
          rightHint: "Follow the surest",
          globalValue: controls.certaintyDeference,
          onGlobalChange: (v) => handleChangeControls({ certaintyDeference: v }),
          overrideNote:
            selectedIds.length === 0 ? overrideNoteFor("certaintyDeference") : undefined,
          perAgentOverride: overrideByKey.get("certaintyDeference"),
          ...explainProps("certainty"),
        },
      ],
    },
    {
      role: "internal",
      title: "Model",
      sliders: [
        {
          key: "binaryThinking",
          label: "Black-and-white thinking",
          leftHint: "Nuanced",
          rightHint: "Black or white",
          globalValue: controls.binaryThinking,
          onGlobalChange: (v) => handleChangeControls({ binaryThinking: v }),
          ...explainProps("binary"),
        },
      ],
    },
    {
      role: "active",
      title: "Action",
      sliders: [
        {
          key: "conformityPressure",
          label: "Pressure to fit in",
          leftHint: "Say what you think",
          rightHint: "Hide behind a mask",
          globalValue: controls.conformityPressure,
          onGlobalChange: (v) => handleChangeControls({ conformityPressure: v }),
          overrideNote:
            selectedIds.length === 0 ? overrideNoteFor("conformityPressure") : undefined,
          perAgentOverride: overrideByKey.get("conformityPressure"),
          ...explainProps("mask"),
        },
        {
          key: "agencyDrive",
          label: "Need for agency",
          leftHint: "Just fit in",
          rightHint: "Make a mark",
          globalValue: controls.agencyDrive,
          onGlobalChange: (v) => handleChangeControls({ agencyDrive: v }),
          overrideNote: selectedIds.length === 0 ? overrideNoteFor("agencyDrive") : undefined,
          perAgentOverride: overrideByKey.get("agencyDrive"),
          ...explainProps("agency"),
        },
      ],
    },
  ];

  const handleResetModel = () => {
    pendingFocusRoleRef.current = null;
    ctrl.applyPreset("hierarchy");
    const gpuEngine = gpuEngineRef.current;
    const mode = gpuComputeModeRef.current;
    if (mode === "exact" && gpuEngine && gpuEngine.isReady()) {
      if (activePopTierRef.current <= 160) {
        if (
          activePopTierRef.current > 24 &&
          ctrl.model.state.agents.length !== activePopTierRef.current
        ) {
          ctrl.setPopulation(activePopTierRef.current);
        }
        gpuEngine.enterExactFromModel(ctrl.model, "hierarchy");
      } else {
        gpuEngine.enterExactPopulation(
          activePopTierRef.current,
          "hierarchy",
          ctrl.model.state.params,
        );
      }
      gpuEngine.setExactSelection([], showErrorsRef.current);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    } else if (mode === "swarm" && gpuEngine && gpuEngine.isReady()) {
      gpuEngine.resetPreset("hierarchy", ctrl.model.state.params);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    }
    setActivePreset("hierarchy");
    setSelectedIds([]);
    setSelectedEntity(null);
    bumpOverrideVersion();
    commitFrame(null);
    setPlaying(true);
  };

  const loopBreakoutNode = (
    <div
      ref={loopBreakoutRef}
      className="sr-loop-breakout"
      role="dialog"
      aria-label="Active Inference Loop"
    >
      <div className="sr-loop-breakout-head">
        <div className="sr-loop-breakout-title">
          <strong>Active Inference Loop</strong>
          <span>
            {selectedIds.length === 1
              ? `Agent #${selectedIds[0]!}`
              : selectedIds.length > 1
                ? `${selectedIds.length} selected · focus #${focalAgent.id}`
                : `Focus Agent #${focalAgent.id}`}
          </span>
        </div>
        <div className="sr-loop-breakout-actions">
          <button
            type="button"
            className="sr-lesson-reset-btn"
            onClick={handleResetModel}
            title="Restore a clean showcase setup"
          >
            ↺ Reset model
          </button>
          <button
            type="button"
            className="sr-close-btn"
            onClick={() => {
              setLoopOpen(false);
              setSelectedLoopSlot(null);
              setHoveredLoopRole(null);
            }}
            aria-label="Close Active Inference Loop"
            title="Close (Esc)"
          >
            ×
          </button>
        </div>
      </div>

      <ComposableLoop
        agent={focalAgent}
        plugLabels={plugLabels}
        loopEnabled={controls.loopEnabled}
        onToggleLoop={(on) => handleChangeControls({ loopEnabled: on })}
        selectedSlot={selectedLoopSlot}
        onSelectSlot={setSelectedLoopSlot}
        activeRole={hoveredLoopRole ?? selectedLoopSlot}
        onHoverRole={setHoveredLoopRole}
        senseEmphasis={
          controls.disagreementSensitivity >= 0.45 || controls.certaintyDeference >= 0.45
        }
        compactHeader
        large
        renderSlotBody={(slot, slotBypassed) => (
          <>
            {slot === "world" && (
              <div className="sr-drop-stack">
                <MarkedSlider
                  label="Contact with outside reality"
                  value={controls.realityExposure}
                  left="Sheltered"
                  right="Fully exposed"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ realityExposure: v })}
                  overrideNote={overrideNoteFor("realityExposure")}
                  {...explainProps("exposure")}
                />
                <MarkedSlider
                  label="Shapeable world"
                  value={controls.worldMalleability}
                  left="Fixed stone"
                  right="Malleable clay"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ worldMalleability: v })}
                  {...explainProps("malleability")}
                />
              </div>
            )}
            {slot === "sense" && (
              <div className="sr-drop-stack">
                <MarkedSlider
                  label="Sensitivity to disagreement"
                  value={controls.disagreementSensitivity}
                  left="Thick-skinned"
                  right="Thin-skinned"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ disagreementSensitivity: v })}
                  overrideNote={overrideNoteFor("disagreementSensitivity")}
                  {...explainProps("intolerance")}
                />
                <MarkedSlider
                  label="Defer to the certain"
                  value={controls.certaintyDeference}
                  left="Everyone equal"
                  right="Follow the surest"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ certaintyDeference: v })}
                  overrideNote={overrideNoteFor("certaintyDeference")}
                  {...explainProps("certainty")}
                />
              </div>
            )}
            {slot === "internal" && (
              <MarkedSlider
                label="Black-and-white thinking"
                value={controls.binaryThinking}
                left="Nuanced"
                right="Black or white"
                disabled={slotBypassed}
                onChange={(v) => handleChangeControls({ binaryThinking: v })}
                {...explainProps("binary")}
              />
            )}
            {slot === "active" && (
              <div className="sr-drop-stack">
                <MarkedSlider
                  label="Pressure to fit in"
                  value={controls.conformityPressure}
                  left="Say what you think"
                  right="Hide behind a mask"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ conformityPressure: v })}
                  overrideNote={overrideNoteFor("conformityPressure")}
                  {...explainProps("mask")}
                />
                <MarkedSlider
                  label="Need for agency"
                  value={controls.agencyDrive}
                  left="Just fit in"
                  right="Make a mark"
                  disabled={slotBypassed}
                  onChange={(v) => handleChangeControls({ agencyDrive: v })}
                  overrideNote={overrideNoteFor("agencyDrive")}
                  {...explainProps("agency")}
                />
              </div>
            )}
            <div className="sr-loop-drop-foot">
              <span className="sr-loop-drop-stat">
                {slot === "world"
                  ? `Openness g=${Math.round(focalAgent.gate * 100)}% · coverage ${Math.round(snapshot.metrics.worldCoverage * 100)}%`
                  : slot === "sense"
                    ? `Average trust in neighbors: ${Math.round(focalAgent.outTrust * 100)}%`
                    : slot === "internal"
                      ? `Belief magnitude ${Math.hypot(focalAgent.bx, focalAgent.by).toFixed(2)} · σ² ${focalAgent.sigma2.toFixed(2)}`
                      : `Mask split ${Math.round(focalAgent.maskGap * 100)}% · agency ${Math.round(focalAgent.empowerment * 100)}%`}
              </span>
            </div>
          </>
        )}
      />

      <div className="sr-loop-breakout-foot">
        Hover or click any phase to highlight &amp; tune its column below · Click outside or press Esc to close
      </div>
    </div>
  );

  return (
    <div ref={appContainerRef} className="sr-app">
      <RealmCanvas
        snapshot={snapshot}
        selectedIds={selectedIds}
        selectedEntity={selectedEntity}
        showForces={openSections.forces}
        showErrors={openSections.errors}
        projection={projection}
        leftPanelInsetPx={leftPanelInsetPx}
        paintActive={paintActive}
        paintRadius={paintRadius}
        paintBx={paintBx}
        paintBy={paintBy}
        gpuMode={gpuComputeMode === "swarm"}
        exactGpuMode={gpuComputeMode === "exact"}
        webGpuReady={webGpuReady}
        onGpuCanvasMount={handleGpuCanvasMount}
        onRenderGpu={handleRenderGpu}
        onRenderExternalGpu={handleRenderExternalGpu}
        describeHover={describeLevel1cHover}
        onSelect={handleSelectAgent}
        onSelectMany={handleSelectMany}
        onSelectEntity={(ent) => {
          if (ent === null && !paintActive) setSelectedEntity(null);
          else if (ent !== null) setSelectedEntity(ent);
        }}
        onOpenContextMenu={setContextMenu}
        onMovePatch={(x, y) => {
          ctrl.model.setParamsInPlace({ patchX: x, patchY: y });
          commitFrame();
        }}
        onDragBelief={handleDragBelief}
        onPaintWorld={(wx, wy) => {
          const gpuEngine = gpuEngineRef.current;
          if (
            (gpuComputeModeRef.current === "exact" || gpuComputeModeRef.current === "swarm") &&
            gpuEngine &&
            gpuEngine.isReady()
          ) {
            gpuEngine.applyPaintBrush(wx, wy, paintRadius, paintBx, paintBy, paintStrength);
            if (!playingRef.current) {
              gpuEngine.step(0);
              commitFrame();
            }
            return;
          }
          ctrl.model.paintWorldField(wx, wy, paintBx, paintBy, paintRadius, paintStrength);
          commitFrame();
        }}
        registerDraw={registerCanvasDraw}
        registerScreenToWorld={registerScreenToWorld}
      />

      <div className="sr-top-left-pills" aria-label="World setup">
        <div className="sr-floating-strip sr-world-strip" aria-label="World terrain, nodes, and needs">
          {renderTerrainToggle(false)}
          <span className="sr-strip-sep" aria-hidden="true" />
          {renderPopulationRow(false)}
          <span className="sr-strip-sep" aria-hidden="true" />
          <div className="sr-needs-pill">
            <button
              type="button"
              role="switch"
              aria-checked={controls.needsEnabled}
              className={`sr-needs-switch${controls.needsEnabled ? " active" : ""}`}
              onClick={() => handleChangeControls({ needsEnabled: !controls.needsEnabled })}
              title="Opt-in Needs layer: shared individual Vitality + World Resource Sites requiring teaming on stubborn sites"
            >
              <span className="sr-needs-dot" aria-hidden="true" />
              <span>Needs</span>
              <span className="sr-needs-state">{controls.needsEnabled ? "ON" : "OFF"}</span>
            </button>
            <ExplainButton
              open={explainKey === "needs"}
              onClick={(from) => explainProps("needs").onExplain(from)}
            />
          </div>
        </div>
      </div>

      <EntityToolbar
        items={toolbarItems}
        events={toolbarEvents}
        centerOffsetPx={canvasCenterOffsetPx}
        align="right"
        screenToWorld={(cx, cy) => screenToWorldRef.current?.(cx, cy) ?? null}
        onPlaceItem={handlePlaceItem}
        onTriggerEvent={handleTriggerEvent}
      />

      {projection !== "space" && (
        <div className="sr-proj-bar right-aligned">
          <span className="sr-proj-label">
            {projection === "belief" ? "Belief Space (Main)" : "Tree View (Main)"}
          </span>
          <button type="button" className="active" onClick={() => setProjection("space")}>
            ← Interaction Space
          </button>
        </div>
      )}

      <header className="sr-topbar">
        <div className="sr-brand-group">
          <div className="sr-brand">
            <span className="sr-logo-orb" />
            <h1>Spirit Realm</h1>
          </div>
          {headerNav}
        </div>

        <TimelineDock
          playing={playing}
          speed={speed}
          simTime={snapshot.t}
          timeRef={timeValRef}
          onTogglePlay={() => setPlaying((p) => !p)}
          onStep={handleStep}
          onReset={handleReset}
          onSpeed={setSpeed}
        />
      </header>

      <RightLensDock
        snapshot={snapshot}
        piWorldBase={piWorldBase}
        selectedIds={selectedIds}
        projection={projection}
        openSections={openSections}
        onToggleSection={(key) => setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }))}
        onSelectAgent={handleSelectAgent}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onDragBelief={handleDragBelief}
        onPinBelief={handleDragBelief}
        onOpenContextMenu={setContextMenu}
        onExpandToMain={setProjection}
        registerPipDraw={registerPipDraw}
      />

      <SelectionDock
        selectedIds={selectedIds}
        selectedEntity={selectedEntity}
        snapshot={snapshot}
        populationCount={populationCount}
        customAgentCount={customAgentCount}
        centerOffsetPx={canvasCenterOffsetPx}
        phaseColumns={phaseColumns}
        presets={DIDACTIC_PRESETS.map((pr) => ({
          id: pr.id,
          label: pr.label,
          summary: pr.summary,
        }))}
        activePreset={activePreset}
        onSelectPreset={handleSelectPreset}
        loopOpen={loopOpen}
        loopEnabled={controls.loopEnabled}
        onToggleLoopBreakout={() => {
          setLoopOpen((prev) => {
            if (prev) {
              setSelectedLoopSlot(null);
              setHoveredLoopRole(null);
            }
            return !prev;
          });
        }}
        loopBreakout={loopBreakoutNode}
        highlightedRole={hoveredLoopRole ?? selectedLoopSlot}
        collapsed={dockCollapsed}
        onToggleCollapse={() => setDockCollapsed((c) => !c)}
        sigma2ToConfidence={sigma2ToConfidence}
        confidenceToSigma2={confidenceToSigma2}
        onClearSelection={() => {
          const gpuEngine = gpuEngineRef.current;
          if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
            gpuEngine.setExactDraggedConfidence(null);
          } else {
            ctrl.model.setDraggedConfidence(null);
          }
          setSelectedIds([]);
          setSelectedEntity(null);
          setPaintActive(false);
          commitFrame(null);
        }}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onFlipBelief={(ids) => {
          const gpuEngine = gpuEngineRef.current;
          if (gpuComputeModeRef.current === "exact" && gpuEngine && gpuEngine.isReady()) {
            gpuEngine.flipExactAgentBeliefs(ids);
          } else {
            ctrl.model.flipAgentBeliefs(ids);
          }
          commitFrame();
        }}
        onResetOverrides={(ids) =>
          applyAgentOverrides(
            ids,
            agentOverridesFromDidactic({
              realityExposure: null,
              disagreementSensitivity: null,
              certaintyDeference: null,
              conformityPressure: null,
              agencyDrive: null,
            }),
          )
        }
        onDragConfidence={handleDragConfidence}
        onPinConfidence={handlePinConfidence}
        realityProps={{
          onUpdatePatch: (patch) => {
            ctrl.model.setParamsInPlace({
              ...(patch.active !== undefined ? { patchActive: patch.active } : {}),
              ...(patch.radius !== undefined ? { patchRadius: patch.radius } : {}),
              ...(patch.strength !== undefined ? { patchStrength: patch.strength } : {}),
              ...(patch.bx !== undefined ? { patchBx: patch.bx } : {}),
              ...(patch.by !== undefined ? { patchBy: patch.by } : {}),
            });
            commitFrame();
          },
        }}
        paintProps={{
          radius: paintRadius,
          strength: paintStrength,
          bx: paintBx,
          by: paintBy,
          onChangeRadius: setPaintRadius,
          onChangeStrength: setPaintStrength,
          onChangeBelief: (bx, by) => {
            setPaintBx(bx);
            setPaintBy(by);
          },
          onFlipBelief: () => {
            setPaintBx((v) => -v);
            setPaintBy((v) => -v);
          },
          onClosePaint: () => {
            setPaintActive(false);
            setSelectedEntity(null);
          },
        }}
      />

      {explainKey && (
        <ExplainerPanel
          key={explainKey}
          spec={buildLevel1cExplainer(
            explainKey,
            controls,
            snapshot,
            focalAgent,
            handleTryScenario,
          )}
          anchor={explainAnchor}
          onClose={() => setExplainKey(null)}
          gap={12}
        />
      )}

      <ContextMenu
        menu={contextMenu}
        title="World Actions"
        actions={contextActions}
        onClose={() => setContextMenu(null)}
      />
    </div>
  );
}
