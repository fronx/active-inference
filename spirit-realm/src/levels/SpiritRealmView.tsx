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
  describeLevel1cHover,
  didacticControlsToLevel1cPatch,
  didacticFromAgent,
  sigma2ToConfidence,
  type DidacticControls,
  type DidacticExplainKey,
  type DidacticPresetId,
} from "../models/level1cDidacticAdapter.js";
import type { Level1cAgentOverrides } from "../models/level1cModel.js";
import {
  ComposableLoop,
  ContextMenu,
  EXPLAINER_ATTR,
  EntityToolbar,
  ExplainerPanel,
  MarkedSlider,
  RealmCanvas,
  RightLensDock,
  SelectionDock,
  TimelineDock,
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
const SMALL_POP_TIERS = [24, 100] as const;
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

function summarizeDidacticField(
  targets: readonly RealmAgent[],
  ctrl: Level1cDidacticController,
  key: OverridableSliderKey,
  globalControls: DidacticControls,
): DockSliderSummary {
  const keys = SLIDER_OVERRIDE_KEYS[key];
  const vals = targets.map((t) => {
    const raw = ctrl.model.state.agents[t.id];
    if (!raw) return globalControls[key];
    const hasOv = keys.some((k) => raw.overrides[k] !== undefined);
    return hasOv ? didacticFromAgent(raw)[key] : globalControls[key];
  });
  const avg = vals.reduce((s, v) => s + v, 0) / Math.max(1, vals.length);
  const spread = vals.length > 1 ? Math.max(...vals) - Math.min(...vals) : 0;
  const isCustom = targets.some((t) => {
    const ov = ctrl.model.state.agents[t.id]?.overrides;
    if (!ov) return false;
    return keys.some((k) => ov[k] !== undefined);
  });
  return { avg, isCustom, isMixed: spread > 0.08 };
}

export function SpiritRealmView({ headerNav }: { readonly headerNav: ReactNode }) {
  const ctrlRef = useRef<Level1cDidacticController | null>(null);
  if (!ctrlRef.current) {
    ctrlRef.current = new Level1cDidacticController("flock", 42);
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
  const [gpuCount, setGpuCount] = useState<number | null>(null);
  const [gpuFps, setGpuFps] = useState<number | null>(null);
  const gpuEngineRef = useRef<WebGpuLevel1cEngine | null>(null);
  const gpuCanvasElRef = useRef<HTMLCanvasElement | null>(null);
  const gpuInitSeqRef = useRef(0);
  const gpuCountRef = useRef<number | null>(null);
  gpuCountRef.current = gpuCount;
  const activePresetRef = useRef<DidacticPresetId | null>(activePreset);
  activePresetRef.current = activePreset;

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
  const showForcesRef = useRef(openSections.forces);
  showForcesRef.current = openSections.forces;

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
        setWebGpuReady(true);
        const fid =
          selectedIdsRef.current.length > 0
            ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
            : null;
        canvasDrawRef.current?.(ctrlRef.current!.buildSnapshot(fid));
      })
      .catch(() => {
        if (gpuInitSeqRef.current !== seq) return;
        setWebGpuReady(false);
      });

    return () => {
      gpuInitSeqRef.current += 1;
      gpuEngineRef.current?.dispose();
      gpuEngineRef.current = null;
      setWebGpuReady(false);
    };
  }, [webGpuAvailable]);

  const commitFrame = useCallback(
    (focalOverride?: number | null) => {
      const gpuEngine = gpuEngineRef.current;
      if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
        gpuEngine.setParams(ctrlRef.current!.model.state.params, ctrlRef.current!.model.isLoopEnabled());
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
      const snap = ctrlRef.current!.buildSnapshot(fid);
      setSnapshot(snap);
      setControls(ctrlRef.current!.getControls());
      canvasDrawRef.current?.(snap);
      pipDrawRef.current?.(snap);
    },
    [],
  );

  // Single 60fps imperative RAF loop + ~12Hz React UI commit (zero CPU physics when WebGPU mode is active)
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let lastTs = performance.now();
    let lastRenderTs = lastTs;
    let lastUiTs = lastTs;

    const frame = (now: number) => {
      if (document.hidden) {
        lastTs = now;
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      if (now - lastRenderTs < 15.5) {
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      const elapsed = Math.min(0.04, (now - lastTs) / 1000);
      lastTs = now;
      lastRenderTs = now;

      const dtSim = elapsed * BASE_TIME_SCALE * speedRef.current;
      const shouldCommitUi = now - lastUiTs >= 84;
      const gpuEngine = gpuEngineRef.current;

      if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
        ctrl.advanceGlideOnly(dtSim, elapsed);
        gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        gpuEngine.step(dtSim);
        const snap = gpuEngine.buildSubsampleSnapshot();
        canvasDrawRef.current?.(snap);
        if (shouldCommitUi) {
          lastUiTs = now;
          pipDrawRef.current?.(snap);
          setSnapshot(snap);
          setControls(ctrl.getControls());
          setGpuFps(gpuEngine.getTelemetry().fps);
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }

      const res = ctrl.step(dtSim, elapsed);
      const fid =
        selectedIdsRef.current.length > 0
          ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
          : null;
      const snap = ctrl.buildSnapshot(fid, showForcesRef.current || shouldCommitUi);
      canvasDrawRef.current?.(snap);
      pipDrawRef.current?.(snap);

      if (res.glideCompletedAgentId !== undefined) {
        setSelectedIds([res.glideCompletedAgentId]);
      }

      if (shouldCommitUi) {
        lastUiTs = now;
        setSnapshot(snap);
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
      setActivePreset(null);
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
      if (curSel.length > 0 && gpuCountRef.current === null) {
        if (ctrl.applyPresetToSelection(pid, curSel)) {
          commitFrame();
          setPlaying(true);
        }
        return;
      }
      setActivePreset(pid);
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);
      ctrl.startPresetGlide(pid);
      const gpuEngine = gpuEngineRef.current;
      if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
        if (pid === "cult_vs_mainstream") {
          gpuEngine.resetPreset(pid, ctrl.model.state.params);
        } else {
          gpuEngine.queueClearGroupTags();
          gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
        }
      }
      commitFrame(null);
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const handleChangePopulation = useCallback(
    (nAgents: number) => {
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);

      if (nAgents < 1000 || !webGpuAvailable) {
        gpuCountRef.current = null;
        setGpuCount(null);
        setGpuFps(null);
        ctrl.setPopulation(nAgents);
        commitFrame(null);
        setPlaying(true);
        return;
      }

      const presetForGpu: DidacticPresetId = activePresetRef.current ?? "flock";
      gpuCountRef.current = nAgents;
      setGpuCount(nAgents);
      setProjection("space");

      const existing = gpuEngineRef.current;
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
        gpuCountRef.current = null;
        setGpuCount(null);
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
          gpuCountRef.current = null;
          setGpuCount(null);
          setGpuFps(null);
        });
    },
    [ctrl, commitFrame, webGpuAvailable],
  );

  const handleReset = useCallback(() => {
    ctrl.reset();
    const gpuEngine = gpuEngineRef.current;
    if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
      gpuEngine.resetPreset(activePresetRef.current ?? "flock", ctrl.model.state.params);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    }
    setSelectedIds([]);
    setSelectedEntity(null);
    setContextMenu(null);
    commitFrame(null);
    setPlaying(true);
  }, [ctrl, commitFrame]);

  const handleStep = useCallback(() => {
    setPlaying(false);
    const gpuEngine = gpuEngineRef.current;
    if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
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
      ctrl.model.setPinnedBelief(agentId, bx, by);
      commitFrame(agentId);
    },
    [ctrl, commitFrame],
  );

  const handleDragConfidence = useCallback(
    (ids: number[] | null, conf?: number) => {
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
      if (kind === "outsider") {
        const gpuEngine = gpuEngineRef.current;
        if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
          const arenaR = gpuEngine.getGeometry().arenaRadius;
          const x = wx ?? arenaR * 0.55;
          const y = wy ?? 0.0;
          gpuEngine.dropOutsiders(x, y, 64);
          setSelectedIds([]);
          setSelectedEntity(null);
          commitFrame(null);
          setPlaying(true);
          return;
        }
        const x = wx ?? ctrl.model.state.params.arenaRadius * 0.65;
        const y = wy ?? 0.0;
        const added = ctrl.spawnOutsiderAt(x, y);
        if (added.length > 0) setSelectedIds(added);
        setSelectedEntity(null);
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
        const gpuEngine = gpuEngineRef.current;
        const activeArenaR =
          gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()
            ? gpuEngine.getGeometry().arenaRadius
            : ctrl.model.state.params.arenaRadius;
        const x = wx ?? activeArenaR * 0.45;
        const y = wy ?? 0.0;
        ctrl.model.setParamsInPlace({
          patchActive: true,
          patchX: x,
          patchY: y,
          patchRadius: gpuCountRef.current !== null ? activeArenaR * 0.22 : 0.22,
          patchStrength: 3.4,
          patchBx: -0.82,
          patchBy: 0.2,
        });
        setSelectedIds([]);
        setSelectedEntity({ kind: "reality" });
        commitFrame(null);
      }
    },
    [ctrl, paintActive, commitFrame],
  );

  const handleTriggerEvent = useCallback(
    (kind: string) => {
      if (kind !== "wedge" && kind !== "expose_apex") return;
      const gpuEngine = gpuEngineRef.current;
      if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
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
      if (sc.clearSelection) setSelectedIds([]);
      if (sc.presetId) setActivePreset(sc.presetId);
      else setActivePreset(null);
      ctrl.startScenarioGlide(sc);
      commitFrame(sc.clearSelection ? null : undefined);
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const leftPanelInsetPx = 0;
  const canvasCenterOffsetPx = -144;

  const explainProps = (k: DidacticExplainKey) => ({
    explainOpen: explainKey === k,
    onExplain: (from: HTMLElement) => {
      setExplainAnchor(
        from.closest<HTMLElement>(
          ".sr-marked-slider, .sr-sel-slider, .sr-switch-row, .sr-loop-node",
        ) ?? from,
      );
      setExplainKey((cur) => (cur === k ? null : k));
    },
  });

  const overrideNoteFor = (sliderKey: OverridableSliderKey) => {
    const rawAgents = ctrl.model.state.agents;
    const total = rawAgents.length;
    const keys = SLIDER_OVERRIDE_KEYS[sliderKey];
    let count = 0;
    for (const a of rawAgents) {
      if (keys.some((k) => a.overrides[k] !== undefined)) {
        count++;
      }
    }
    if (count === 0) return undefined;
    return {
      count,
      total,
      onApplyAll: () => {
        const clearPatch: Partial<Record<keyof Level1cAgentOverrides, null>> = {};
        for (const k of keys) clearPatch[k] = null;
        const allIds = ctrl.model.state.agents.map((a) => a.id);
        ctrl.model.setAgentOverrides(allIds, clearPatch);
        handleChangeControls({ [sliderKey]: controls[sliderKey] });
      },
    };
  };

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
    const activePop = gpuCount ?? snapshot.metrics.aliveCount;
    const gpuTiers = webGpuAvailable ? SWARM_POP_TIERS : ([1000] as const);
    return (
      <div className={`sr-terrain-row${disabled ? " disabled" : ""}`}>
        <span className="sr-nodes-label-group">
          <span className="sr-terrain-label">Nodes</span>
          {webGpuReady || gpuCount !== null ? (
            <>
              <span
                className="sr-gpu-badge"
                title={
                  gpuCount !== null
                    ? "WebGPU Compute + Morphing-Mind Render active"
                    : "Unified WebGPU Morphing-Mind Renderer active"
                }
              >
                GPU
              </span>
              {gpuCount !== null && gpuFps !== null && (
                <span className="sr-gpu-fps" title="Live WebGPU frame rate">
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

  const toolbarItems: RealmToolbarItem[] = [
    {
      kind: "outsider",
      icon: "▲",
      name: "Outsider",
      what: "Drop a sure-footed opposing agent into the room",
      mode: "drag-or-click",
      styleClass: "predator",
      active: snapshot.agents.some((a) => a.groupTag === "outsider"),
      selected: false,
      countBadge: snapshot.agents.filter((a) => a.groupTag === "outsider").length,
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
            if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
              gpuEngine.dropOutsiders(wx, wy, 64);
              commitFrame(null);
              setPlaying(true);
              return;
            }
            const added = ctrl.spawnOutsiderAt(wx, wy);
            if (added.length > 0) setSelectedIds(added);
            commitFrame(added[0] ?? null);
            setPlaying(true);
          },
        },
        {
          id: "cult",
          label: "Place a cult group here",
          badge: "+8",
          onSelect: () => {
            const added = ctrl.spawnCultGroupAt(wx, wy, 8);
            if (added.length > 0) setSelectedIds(added);
            commitFrame(added[0] ?? null);
            setPlaying(true);
          },
        },
        {
          id: "mainstream",
          label: "Place a mainstream group here",
          badge: "+8",
          onSelect: () => {
            const added = ctrl.spawnMainstreamGroupAt(wx, wy, 8);
            if (added.length > 0) setSelectedIds(added);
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
    const maskOrIso = snapshot.agents
      .filter((a) => a.maskGap > 0.16 || (a.inTrust < 0.14 && a.outTrust < 0.18))
      .map((a) => a.id);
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
    if (snapshot.agents.some((a) => a.hasCustomOverrides)) {
      list.push({
        id: "reset-ov",
        label: "Reset all custom settings",
        tone: "danger",
        onSelect: () => {
          ctrl.model.resetAllOverrides();
          commitFrame();
        },
      });
    }
    return list;
  })();

  const buildOverrideSliders = (targets: readonly RealmAgent[]): SelectionOverrideSliderSpec[] => {
    const ids = targets.map((t) => t.id);
    return [
      {
        key: "realityExposure",
        label: "Contact with outside reality",
        leftHint: "Sheltered",
        rightHint: "Fully exposed",
        summary: summarizeDidacticField(targets, ctrl, "realityExposure", controls),
        onChange: (v) => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ realityExposure: v }));
          commitFrame();
        },
        onReset: () => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ realityExposure: null }));
          commitFrame();
        },
      },
      {
        key: "disagreementSensitivity",
        label: "Sensitivity to disagreement",
        leftHint: "Thick-skinned",
        rightHint: "Thin-skinned",
        summary: summarizeDidacticField(targets, ctrl, "disagreementSensitivity", controls),
        onChange: (v) => {
          ctrl.model.setAgentOverrides(
            ids,
            agentOverridesFromDidactic({ disagreementSensitivity: v }),
          );
          commitFrame();
        },
        onReset: () => {
          ctrl.model.setAgentOverrides(
            ids,
            agentOverridesFromDidactic({ disagreementSensitivity: null }),
          );
          commitFrame();
        },
      },
      {
        key: "certaintyDeference",
        label: "Defer to the certain",
        leftHint: "Everyone equal",
        rightHint: "Follow the surest",
        summary: summarizeDidacticField(targets, ctrl, "certaintyDeference", controls),
        onChange: (v) => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ certaintyDeference: v }));
          commitFrame();
        },
        onReset: () => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ certaintyDeference: null }));
          commitFrame();
        },
      },
      {
        key: "conformityPressure",
        label: "Pressure to fit in",
        leftHint: "Say what you think",
        rightHint: "Hide behind a mask",
        summary: summarizeDidacticField(targets, ctrl, "conformityPressure", controls),
        onChange: (v) => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ conformityPressure: v }));
          commitFrame();
        },
        onReset: () => {
          ctrl.model.setAgentOverrides(
            ids,
            agentOverridesFromDidactic({ conformityPressure: null }),
          );
          commitFrame();
        },
      },
      {
        key: "agencyDrive",
        label: "Need for agency",
        leftHint: "Just fit in",
        rightHint: "Make a mark",
        summary: summarizeDidacticField(targets, ctrl, "agencyDrive", controls),
        onChange: (v) => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ agencyDrive: v }));
          commitFrame();
        },
        onReset: () => {
          ctrl.model.setAgentOverrides(ids, agentOverridesFromDidactic({ agencyDrive: null }));
          commitFrame();
        },
      },
    ];
  };

  const selectedTargets = selectedIds
    .map((id) => snapshot.agents[id])
    .filter((a): a is RealmAgent => Boolean(a && a.alive));
  const overrideByKey = new Map<string, SelectionOverrideSliderSpec>(
    selectedTargets.length > 0
      ? buildOverrideSliders(selectedTargets).map((spec) => [spec.key, spec])
      : [],
  );

  const populationCount = gpuCount ?? snapshot.metrics.aliveCount;
  const customAgentCount = snapshot.agents.reduce(
    (sum, a) => sum + (a.alive && a.hasCustomOverrides ? 1 : 0),
    0,
  );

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
          overrideNote: overrideNoteFor("realityExposure"),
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
          overrideNote: overrideNoteFor("disagreementSensitivity"),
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
          overrideNote: overrideNoteFor("certaintyDeference"),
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
          overrideNote: overrideNoteFor("conformityPressure"),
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
          overrideNote: overrideNoteFor("agencyDrive"),
          perAgentOverride: overrideByKey.get("agencyDrive"),
          ...explainProps("agency"),
        },
      ],
    },
  ];

  const handleResetModel = () => {
    ctrl.applyPreset("hierarchy");
    const gpuEngine = gpuEngineRef.current;
    if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
      gpuEngine.resetPreset("hierarchy", ctrl.model.state.params);
      gpuEngine.setParams(ctrl.model.state.params, ctrl.model.isLoopEnabled());
    }
    setActivePreset("hierarchy");
    setSelectedIds([]);
    setSelectedEntity(null);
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
            {selectedTargets.length === 1
              ? `Agent #${selectedTargets[0]!.id}`
              : selectedTargets.length > 1
                ? `${selectedTargets.length} selected · focus #${focalAgent.id}`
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
    <div className="sr-app">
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
        gpuMode={gpuCount !== null}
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
          if (gpuCountRef.current !== null && gpuEngine && gpuEngine.isReady()) {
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
        <div className="sr-floating-strip sr-world-strip" aria-label="World terrain and nodes">
          {renderTerrainToggle(false)}
          <span className="sr-strip-sep" aria-hidden="true" />
          {renderPopulationRow(false)}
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
          ctrl.model.setDraggedConfidence(null);
          setSelectedIds([]);
          setSelectedEntity(null);
          setPaintActive(false);
          commitFrame(null);
        }}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onFlipBelief={(ids) => {
          ctrl.model.flipAgentBeliefs(ids);
          commitFrame();
        }}
        onResetOverrides={(ids) => {
          ctrl.model.setAgentOverrides(
            ids,
            agentOverridesFromDidactic({
              realityExposure: null,
              disagreementSensitivity: null,
              certaintyDeference: null,
              conformityPressure: null,
              agencyDrive: null,
            }),
          );
          commitFrame();
        }}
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
