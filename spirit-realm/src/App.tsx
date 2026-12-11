import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_FIELD_PARAMS,
  LAB_DIAL_META,
  UnifiedFieldEngine,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "./engine/fieldEngine";
import { FieldCanvas, type ViewProjection } from "./components/FieldCanvas";
import { EntityToolbar, type PlaceableEntityKind } from "./components/EntityToolbar";
import { LearnPanel, type FieldTransitionRequest } from "./components/LearnPanel";
import { RightLensDock, type RightDockState } from "./components/RightLensDock";
import { NodeContextMenu, type ContextMenuState } from "./components/NodeContextMenu";
import { SelectionDock, type FieldEntitySelection } from "./components/SelectionDock";
import type { GlideViewState } from "./components/GlideProgressBar";
import { TimelineDock } from "./components/TimelineDock";
import { VisualKey } from "./components/VisualKey";

interface ActiveGlide {
  id: string;
  fromLabel: string;
  label: string;
  start: FieldParams;
  target: FieldParams;
  progress: number;
  duration: number;
  autoPlaying: boolean;
  holdPaused: boolean;
  scrubbing: boolean;
  completedOnce?: boolean;
  trackBeacon?: "edgeLeaf" | "apex";
  targetAgentId?: number;
}

function buildGlideView(g: ActiveGlide, curParams: FieldParams): GlideViewState {
  const dials = LAB_DIAL_META.map((m) => {
    const from = (g.start[m.key] as number) ?? 0;
    const to = (g.target[m.key] as number) ?? 0;
    const current = (curParams[m.key] as number) ?? 0;
    return {
      key: m.key,
      label: m.label,
      shortLabel: m.shortLabel,
      from,
      to,
      current,
      changed: Math.abs(to - from) >= 0.015,
    };
  });
  let beaconChange: string | null = null;
  if (
    g.start.beaconActive !== g.target.beaconActive ||
    (g.target.beaconActive && g.start.beaconMode !== g.target.beaconMode)
  ) {
    beaconChange = !g.target.beaconActive
      ? "Beacon OFF"
      : g.target.beaconMode === "predator"
        ? "Predator ON"
        : "Counter-Reality ON";
  }
  return {
    id: g.id,
    fromLabel: g.fromLabel,
    label: g.label,
    progress: g.progress,
    autoPlaying: g.autoPlaying,
    holdPaused: g.holdPaused,
    scrubbing: g.scrubbing,
    dials,
    beaconChange,
  };
}

const BASE_TIME_SCALE = 0.5;

const SMOOTH_KEYS: Array<keyof FieldParams> = [
  "certaintyFeedback",
  "bmsSelectivity",
  "binaryPrior",
  "conformityCost",
  "realityExposure",
  "predatorSusceptibility",
  "predatorConfidence",
  "apostateDrive",
  "beaconRadius",
];

function smoothstep(x: number): number {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

export default function App() {
  const [stepIdx, setStepIdx] = useState(0);
  const lastMathStepRef = useRef(1);
  const [params, setParams] = useState<FieldParams>(() => ({ ...DEFAULT_FIELD_PARAMS }));
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<FieldEntitySelection | null>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState | null>(null);
  const [activePreset, setActivePreset] = useState<string | null>("flock");
  const [glideView, setGlideView] = useState<GlideViewState | null>(null);
  const [projection, setProjection] = useState<ViewProjection>("space");
  const [rightDock, setRightDock] = useState<RightDockState>({
    belief: true,
    tree: true,
    mind: false,
    forces: false,
    errors: false,
    bowls: false,
  });
  const [keyOpen, setKeyOpen] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const seedRef = useRef(42);
  const engineRef = useRef<UnifiedFieldEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new UnifiedFieldEngine(DEFAULT_FIELD_PARAMS, 42);
  }

  const [snapshot, setSnapshot] = useState<FieldSnapshot>(() => engineRef.current!.snapshot());

  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  const paramsRef = useRef(params);
  const selectedIdsRef = useRef<number[]>(selectedIds);
  const glideRef = useRef<ActiveGlide | null>(null);
  const canvasDrawRef = useRef<((snap: FieldSnapshot, p: FieldParams) => void) | null>(null);
  const pipDrawRef = useRef<((snap: FieldSnapshot, p: FieldParams) => void) | null>(null);
  const screenToWorldRef = useRef<((clientX: number, clientY: number) => [number, number] | null) | null>(null);

  const registerCanvasDraw = useCallback(
    (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => {
      canvasDrawRef.current = fn;
    },
    [],
  );

  const registerPipDraw = useCallback(
    (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => {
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

  const convertScreenToWorld = useCallback((clientX: number, clientY: number) => {
    return screenToWorldRef.current?.(clientX, clientY) ?? null;
  }, []);

  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useEffect(() => {
    paramsRef.current = params;
  }, [params]);
  useEffect(() => {
    selectedIdsRef.current = selectedIds;
  }, [selectedIds]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (contextMenu) {
          setContextMenu(null);
        } else {
          if (selectedIdsRef.current.length > 0) setSelectedIds([]);
          setSelectedEntity(null);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [contextMenu]);

  const applyGlideAtProgress = useCallback(
    (g: ActiveGlide, eng: UnifiedFieldEngine): FieldParams => {
      const s = smoothstep(g.progress);
      const nextP: FieldParams = { ...paramsRef.current };
      for (const key of SMOOTH_KEYS) {
        const aVal = g.start[key] as number;
        const bVal = g.target[key] as number;
        (nextP as unknown as Record<string, number>)[key] = aVal + (bVal - aVal) * s;
      }
      const useStartBeacon = g.progress < 0.08;
      nextP.beaconActive = useStartBeacon ? g.start.beaconActive : g.target.beaconActive;
      nextP.beaconMode = useStartBeacon ? g.start.beaconMode : g.target.beaconMode;

      if (g.trackBeacon) {
        let tx = g.target.beaconX;
        let ty = g.target.beaconY;
        let chosenId = g.targetAgentId;
        if (g.trackBeacon === "apex") {
          const apexId = eng.metrics.apexId >= 0 ? eng.metrics.apexId : 0;
          chosenId = apexId;
          tx = eng.agents[apexId].x;
          ty = eng.agents[apexId].y;
        } else if (g.trackBeacon === "edgeLeaf") {
          const leaf =
            [...eng.agents]
              .filter((a) => a.alive && a.parentId >= 0)
              .sort((a, b) => b.tierDepth - a.tierDepth || b.exposure - a.exposure)[0] ??
            [...eng.agents].filter((a) => a.alive).sort((a, b) => b.exposure - a.exposure)[0];
          if (leaf) {
            chosenId = leaf.id;
            tx = leaf.x;
            ty = leaf.y;
          }
        }
        g.targetAgentId = chosenId;
        nextP.beaconX = g.start.beaconX + (tx - g.start.beaconX) * s;
        nextP.beaconY = g.start.beaconY + (ty - g.start.beaconY) * s;
      } else if (nextP.beaconActive && nextP.beaconMode !== "predator") {
        nextP.beaconX = g.start.beaconX + (g.target.beaconX - g.start.beaconX) * s;
        nextP.beaconY = g.start.beaconY + (g.target.beaconY - g.start.beaconY) * s;
      }

      eng.setParams(nextP);
      paramsRef.current = nextP;
      return nextP;
    },
    [],
  );

  // Single unified 60fps imperative Canvas loop + 12Hz React UI commit (stops completely when paused or tab-hidden!)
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

      const eng = engineRef.current;
      if (eng && playingRef.current) {
        const dtSim = elapsed * BASE_TIME_SCALE * speedRef.current;
        const g = glideRef.current;
        let morphed: FieldParams | null = null;

        if (g && g.autoPlaying && !g.scrubbing) {
          g.progress = Math.min(1, g.progress + dtSim / Math.max(0.2, g.duration));
          const nextP = applyGlideAtProgress(g, eng);
          morphed = nextP;
          if (g.progress >= 1) {
            g.autoPlaying = false;
            const selTarget = g.targetAgentId;
            setParams(nextP);
            setGlideView(buildGlideView(g, nextP));
            if (selTarget !== undefined && !g.completedOnce) {
              g.completedOnce = true;
              setSelectedIds([selTarget]);
            }
          }
        }

        eng.step(dtSim);
        const live = eng.liveView();
        canvasDrawRef.current?.(live, paramsRef.current);
        pipDrawRef.current?.(live, paramsRef.current);

        if (now - lastUiTs >= 84) {
          lastUiTs = now;
          if (morphed && g) {
            setParams(morphed);
            setGlideView(buildGlideView(g, morphed));
          }
          setSnapshot(eng.snapshot());
        }
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, applyGlideAtProgress]);

  const handleChangeParams = useCallback((patch: Partial<FieldParams>, reset = false) => {
    setParams((prev) => {
      const next = { ...prev, ...patch };
      paramsRef.current = next;
      const g = glideRef.current;
      if (reset) {
        glideRef.current = null;
        setGlideView(null);
      } else if (g) {
        g.autoPlaying = false;
        g.holdPaused = true;
        setGlideView(buildGlideView(g, next));
      }
      const eng = engineRef.current;
      if (eng) {
        if (reset) {
          eng.reset(next, seedRef.current);
          setSelectedIds([]);
          setContextMenu(null);
        } else {
          eng.setParams(patch);
        }
        setSnapshot(eng.snapshot());
        const live = eng.liveView();
        canvasDrawRef.current?.(live, next);
        pipDrawRef.current?.(live, next);
      }
      return next;
    });
    setPlaying(true);
  }, []);

  const handleResetLesson = useCallback(
    (patch: Partial<FieldParams>, warmupSec = 0, afterEvent?: FieldEventKind) => {
      const eng = engineRef.current;
      if (!eng) return;
      glideRef.current = null;
      setGlideView(null);
      const next: FieldParams = { ...DEFAULT_FIELD_PARAMS, ...patch };
      eng.reset(next, seedRef.current);
      if (warmupSec > 0) {
        const steps = Math.round(warmupSec / 0.03);
        for (let k = 0; k < steps; k++) eng.step(0.03);
      }
      let nextParams = next;
      let nextFocal: number | null = null;
      if (afterEvent) {
        const { focalId, beaconPatch } = eng.triggerEvent(afterEvent);
        if (beaconPatch) nextParams = { ...next, ...beaconPatch };
        if (focalId !== null) nextFocal = focalId;
      }
      paramsRef.current = nextParams;
      setParams(nextParams);
      setSelectedIds(nextFocal !== null ? [nextFocal] : []);
      setContextMenu(null);
      setSnapshot(eng.snapshot());
      const live = eng.liveView();
      canvasDrawRef.current?.(live, nextParams);
      pipDrawRef.current?.(live, nextParams);
      setPlaying(true);
    },
    [],
  );

  const handleTransitionTo = useCallback((req: FieldTransitionRequest) => {
    const eng = engineRef.current;
    if (!eng) return;
    const cur = { ...paramsRef.current };
    const live = eng.liveView();
    const liveBeacon = live.beacon;
    const start: FieldParams = { ...cur, beaconX: liveBeacon.x, beaconY: liveBeacon.y };
    const target: FieldParams = { ...start, ...req.target };
    if (req.target.beaconActive && req.target.beaconMode === "predator" && !cur.beaconActive) {
      start.beaconX = target.beaconX;
      start.beaconY = target.beaconY;
    }

    eng.setParams({
      beaconActive: target.beaconActive,
      beaconMode: target.beaconMode,
      beaconX: start.beaconX,
      beaconY: start.beaconY,
    });

    const nextGlide: ActiveGlide = {
      id: req.id,
      fromLabel: live.metrics.regimeLabel,
      label: req.label,
      start,
      target,
      progress: 0,
      duration: req.duration ?? 2.4,
      autoPlaying: true,
      holdPaused: false,
      scrubbing: false,
      trackBeacon: req.trackBeacon,
    };
    glideRef.current = nextGlide;
    setActivePreset(req.id);
    setGlideView(buildGlideView(nextGlide, start));
    if (!req.trackBeacon) setSelectedIds([]);
    setPlaying(true);
  }, []);

  const handleGlideScrubStart = useCallback(() => {
    const g = glideRef.current;
    if (!g) return;
    g.scrubbing = true;
    g.autoPlaying = false;
    setGlideView(buildGlideView(g, paramsRef.current));
  }, []);

  const handleGlideScrub = useCallback(
    (progress: number) => {
      const g = glideRef.current;
      const eng = engineRef.current;
      if (!g || !eng) return;
      g.scrubbing = true;
      g.autoPlaying = false;
      g.progress = Math.max(0, Math.min(1, progress));
      const nextP = applyGlideAtProgress(g, eng);
      setParams(nextP);
      setGlideView(buildGlideView(g, nextP));
      const live = eng.liveView();
      canvasDrawRef.current?.(live, nextP);
      pipDrawRef.current?.(live, nextP);
    },
    [applyGlideAtProgress],
  );

  const handleGlideScrubEnd = useCallback(() => {
    const g = glideRef.current;
    if (!g) return;
    g.scrubbing = false;
    if (!g.holdPaused && g.progress < 0.99) {
      g.autoPlaying = true;
      setPlaying(true);
    }
    setGlideView(buildGlideView(g, paramsRef.current));
  }, []);

  const handleGlideToggleHold = useCallback(() => {
    const g = glideRef.current;
    const eng = engineRef.current;
    if (!g || !eng) return;
    if (g.progress >= 0.99) {
      g.progress = 0;
      g.holdPaused = false;
      g.scrubbing = false;
      g.autoPlaying = true;
      const nextP = applyGlideAtProgress(g, eng);
      setParams(nextP);
      setGlideView(buildGlideView(g, nextP));
      setPlaying(true);
      return;
    }
    if (g.autoPlaying) {
      g.autoPlaying = false;
      g.holdPaused = true;
    } else {
      g.holdPaused = false;
      g.autoPlaying = true;
      setPlaying(true);
    }
    setGlideView(buildGlideView(g, paramsRef.current));
  }, [applyGlideAtProgress]);

  const handleGlideReplay = useCallback(() => {
    const g = glideRef.current;
    const eng = engineRef.current;
    if (!g || !eng) return;
    g.progress = 0;
    g.holdPaused = false;
    g.scrubbing = false;
    g.autoPlaying = true;
    const nextP = applyGlideAtProgress(g, eng);
    setParams(nextP);
    setGlideView(buildGlideView(g, nextP));
    const live = eng.liveView();
    canvasDrawRef.current?.(live, nextP);
    pipDrawRef.current?.(live, nextP);
    setPlaying(true);
  }, [applyGlideAtProgress]);

  const handleTriggerEvent = useCallback((kind: FieldEventKind) => {
    const eng = engineRef.current;
    if (!eng) return;
    const { focalId, beaconPatch } = eng.triggerEvent(kind);
    if (beaconPatch) {
      setParams((prev) => {
        const next = { ...prev, ...beaconPatch };
        paramsRef.current = next;
        return next;
      });
    }
    if (focalId !== null) setSelectedIds([focalId]);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, []);

  const handleMoveBeacon = useCallback((x: number, y: number) => {
    const eng = engineRef.current;
    if (!eng || !paramsRef.current.beaconActive) return;
    if (glideRef.current) {
      glideRef.current.autoPlaying = false;
      glideRef.current.holdPaused = true;
      setGlideView(buildGlideView(glideRef.current, paramsRef.current));
    }
    paramsRef.current = { ...paramsRef.current, beaconX: x, beaconY: y };
    eng.setBeaconDragged(true, x, y);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleDragBeaconState = useCallback((dragging: boolean) => {
    engineRef.current?.setBeaconDragged(dragging);
  }, []);

  const handleDragBelief = useCallback((agentId: number | null, bx?: number, by?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setDraggedBelief(agentId, bx, by, selectedIdsRef.current);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handlePinBelief = useCallback((agentId: number | null, bx?: number, by?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    // Multi-select group pinning: if multiple agents are selected, dragging the Free-Energy Bowl pins them together!
    const group =
      agentId !== null && selectedIdsRef.current.length > 1 && selectedIdsRef.current.includes(agentId)
        ? selectedIdsRef.current
        : undefined;
    eng.setDraggedBelief(agentId, bx, by, group, true);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    if (agentId !== null) setPlaying(true);
  }, []);

  const handleSelectEntity = useCallback((entity: FieldEntitySelection | null) => {
    setSelectedEntity(entity);
    if (entity !== null) {
      setSelectedIds([]);
      setKeyOpen(false);
    }
  }, []);

  const handlePlaceEntity = useCallback((kind: PlaceableEntityKind, wx?: number, wy?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    if (glideRef.current) {
      glideRef.current.autoPlaying = false;
      glideRef.current.holdPaused = true;
      setGlideView(buildGlideView(glideRef.current, paramsRef.current));
    }
    setKeyOpen(false);
    setSelectedIds([]);
    if (kind === "influence") {
      const created = eng.addInfluence(wx, wy);
      setSelectedEntity({ kind: "influence", id: created.id });
    } else {
      eng.placeBeacon(kind, wx, wy);
      const nextP: FieldParams = {
        ...paramsRef.current,
        beaconActive: eng.params.beaconActive,
        beaconMode: eng.params.beaconMode,
        beaconX: eng.params.beaconX,
        beaconY: eng.params.beaconY,
        beaconRadius: eng.params.beaconRadius,
      };
      paramsRef.current = nextP;
      setParams(nextP);
      setSelectedEntity({ kind });
    }
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, []);

  const handleSetBeaconTarget = useCallback((bx: number, by: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setBeaconTarget(bx, by);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleSetPredatorBelief = useCallback((bx: number, by: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setPredatorBelief(bx, by);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleUpdateInfluence = useCallback(
    (id: number, patch: { radius?: number; strength?: number; bx?: number; by?: number }) => {
      const eng = engineRef.current;
      if (!eng) return;
      eng.updateInfluence(id, patch);
      setSnapshot(eng.snapshot());
      const live = eng.liveView();
      canvasDrawRef.current?.(live, paramsRef.current);
      pipDrawRef.current?.(live, paramsRef.current);
    },
    [],
  );

  const handleToggleAif = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    const nextOn = !paramsRef.current.enableAif;
    const next: FieldParams = { ...paramsRef.current, enableAif: nextOn };
    paramsRef.current = next;
    setParams(next);
    eng.setParams({ enableAif: nextOn });
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, next);
    pipDrawRef.current?.(live, next);
    setPlaying(true);
  }, []);

  const handleAddInfluence = useCallback((x?: number, y?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    const created = eng.addInfluence(x, y);
    setSelectedIds([]);
    setSelectedEntity({ kind: "influence", id: created.id });
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, []);

  const handleMoveInfluence = useCallback((id: number, x: number, y: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.moveInfluence(id, x, y);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleDragInfluenceBelief = useCallback((id: number, bx: number, by: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setInfluenceBelief(id, bx, by);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleRemoveInfluence = useCallback((id: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.removeInfluence(id);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleClearInfluences = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.clearInfluences();
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleFlipInfluence = useCallback((id: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.flipInfluenceBelief(id);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleDragCitizen = useCallback((id: number | null, x?: number, y?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.moveWorldCitizen(id, x, y);
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleSetAgentsOverrides = useCallback((ids: number[], patch: AgentOverridePatch) => {
    const eng = engineRef.current;
    if (!eng || ids.length === 0) return;
    setSelectedIds((prev) => (prev.length === 0 ? ids : prev));
    eng.setAgentsOverrides(ids, patch);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleApplyAgentAction = useCallback((ids: number[], action: AgentContextAction) => {
    const eng = engineRef.current;
    if (!eng || ids.length === 0) return;
    eng.applyAgentAction(ids, action);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, []);

  const handleResetAllOverrides = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.applyAgentAction(
      eng.agents.map((a) => a.id),
      "reset_overrides",
    );
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleSelectAgent = useCallback((id: number | null, toggle = false) => {
    if (id === null) {
      if (!toggle) setSelectedIds([]);
      return;
    }
    setKeyOpen(false);
    setSelectedEntity(null);
    setRightDock((prev) => ({ ...prev, mind: true }));
    setSelectedIds((prev) => {
      if (toggle) {
        return prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      }
      return [id];
    });
  }, []);

  const handleSelectMany = useCallback((ids: number[], additive = false) => {
    setSelectedIds((prev) => {
      const next = additive ? Array.from(new Set([...prev, ...ids])) : ids;
      if (next.length > 0) {
        setKeyOpen(false);
        setSelectedEntity(null);
        setRightDock((d) => ({ ...d, mind: true }));
      }
      return next;
    });
  }, []);

  const handleToggleDockSection = useCallback((key: keyof RightDockState) => {
    setKeyOpen(false);
    setRightDock((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleTogglePlanning = useCallback(() => {
    const nextOn = !paramsRef.current.enablePlanning;
    handleChangeParams({ enablePlanning: nextOn }, false);
    if (nextOn) {
      setSelectedIds((prev) =>
        prev.length > 0 ? prev : [engineRef.current?.metrics.apexId ?? 0],
      );
    }
  }, [handleChangeParams]);

  const handleHealAll = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.healAll();
    setSnapshot(eng.snapshot());
  }, []);

  const handleStepOnce = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    setPlaying(false);
    eng.step((1 / 60) * 3 * BASE_TIME_SCALE);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handleReset = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    glideRef.current = null;
    setGlideView(null);
    eng.reset(paramsRef.current, seedRef.current);
    setSelectedIds([]);
    setContextMenu(null);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, []);

  const handleReshuffleSeed = useCallback(() => {
    seedRef.current += 59;
    handleReset();
  }, [handleReset]);

  const eng = engineRef.current!;
  const m = snapshot.metrics;
  const primarySelectedId =
    selectedIds.length > 0 ? selectedIds[selectedIds.length - 1] : null;
  const handleSelectStepIdx = useCallback((idx: number) => {
    setStepIdx(idx);
    if (idx > 0) lastMathStepRef.current = Math.min(6, idx);
  }, []);
  const isMathTour = stepIdx > 0;
  const leftPanelInsetPx = isMathTour ? 528 : 372;
  const canvasCenterOffsetPx = Math.round((leftPanelInsetPx - 314) / 2);

  return (
    <div className="sr-app">
      {/* ONE Unified 60fps Pure Free-Space Canvas */}
      <FieldCanvas
        snapshot={snapshot}
        params={params}
        selectedIds={selectedIds}
        selectedEntity={selectedEntity}
        showForces={rightDock.forces}
        showErrors={rightDock.errors}
        projection={projection}
        hasRightPanel={true}
        leftPanelInsetPx={leftPanelInsetPx}
        onSelect={handleSelectAgent}
        onSelectMany={handleSelectMany}
        onSelectEntity={handleSelectEntity}
        onOpenContextMenu={setContextMenu}
        onMoveBeacon={handleMoveBeacon}
        onDragBeaconState={handleDragBeaconState}
        onDragBelief={handleDragBelief}
        onAddInfluence={handleAddInfluence}
        onMoveInfluence={handleMoveInfluence}
        onDragInfluenceBelief={handleDragInfluenceBelief}
        onRemoveInfluence={handleRemoveInfluence}
        onDragCitizen={handleDragCitizen}
        registerDraw={registerCanvasDraw}
        registerScreenToWorld={registerScreenToWorld}
      />

      {/* Top-of-Map Draggable Field-Entity Toolbar (Predator, Counter-Reality, External Influence ◆) */}
      <EntityToolbar
        params={params}
        snapshot={snapshot}
        selectedEntity={selectedEntity}
        centerOffsetPx={canvasCenterOffsetPx}
        screenToWorld={convertScreenToWorld}
        onPlaceEntity={handlePlaceEntity}
        onSelectEntity={handleSelectEntity}
        onHealAll={handleHealAll}
      />

      {/* Only show a compact return pill when a PiP has been expanded onto the main canvas */}
      {projection !== "space" && (
        <div
          className="sr-proj-bar"
          style={{ left: `calc(50% + ${canvasCenterOffsetPx}px)` }}
        >
          <span className="sr-proj-label">
            {projection === "belief" ? "Belief Space (Main)" : "Tree View (Main)"}
          </span>
          <button
            type="button"
            className="active"
            onClick={() => setProjection("space")}
          >
            ← Interaction Space
          </button>
        </div>
      )}

      {/* Clean Unified Top HUD (Zero X-Ray clutter — all lenses live in the collapsible right sidebar!) */}
      <header className="sr-topbar">
        <div className="sr-brand">
          <span className="sr-logo-orb" />
          <h1>Spirit Realm</h1>
          <nav className="sr-mode-switch" aria-label="Workspace mode">
            <button
              type="button"
              className={stepIdx === 0 ? "active" : ""}
              onClick={() => handleSelectStepIdx(0)}
              title="Converged Spirit Lab: all continuous laws, preset glides, events & influences"
            >
              Spirit Lab
            </button>
            <button
              type="button"
              className={stepIdx > 0 ? "active" : ""}
              onClick={() => handleSelectStepIdx(lastMathStepRef.current)}
              title="6-chapter Active Inference Toolkit Tour: dials first, loop under the hood, math on demand"
            >
              Toolkit Tour
            </button>
          </nav>

          <button
            type="button"
            className={`sr-aif-btn${params.enableAif ? " on" : " off"}`}
            onClick={handleToggleAif}
            title={
              params.enableAif
                ? "Active Inference ON — click to turn OFF and watch passive Brownian drift with zero intelligence/agency"
                : "Active Inference OFF (Passive Brownian Drift) — click to activate Free Energy minimization and watch alignment crystallize!"
            }
          >
            <span className="sr-aif-dot" aria-hidden="true" />
            {params.enableAif ? "AIF: ON" : "AIF: OFF"}
          </button>

          <button
            type="button"
            className={`sr-plan-btn${params.enablePlanning ? " active" : ""}`}
            onClick={handleTogglePlanning}
            title="Multi-step Expected Free Energy G(π) planning: anticipatory predator evasion, imagined-future ghost arcs & curiosity vs strategic PIMO"
          >
            {params.enablePlanning ? "G(π): ON" : "G(π) Plan"}
          </button>
        </div>

        <div className="sr-hud-metrics">
          {snapshot.beacon.active && snapshot.beacon.mode === "predator" && (
            <div
              className="sr-hud-pill"
              title={
                snapshot.beacon.predConverted
                  ? "Predator converted by group Active Inference pull"
                  : "Living agents surviving predator strikes"
              }
            >
              <span>{snapshot.beacon.predConverted ? "Predator" : "Alive"}</span>
              <strong
                className={
                  snapshot.beacon.predConverted
                    ? "mint"
                    : m.aliveCount === 24
                      ? "mint"
                      : m.aliveCount > 18
                        ? "amber"
                        : "coral"
                }
              >
                {snapshot.beacon.predConverted ? "Tamed" : `${m.aliveCount}/24`}
              </strong>
            </div>
          )}
          {m.predFollowersCount > 0 && (
            <div className="sr-hud-pill" title="Agents recruited as followers by a high-confidence Rival Predator">
              <span>Recruits</span>
              <strong className="amber">{m.predFollowersCount}</strong>
            </div>
          )}
          {m.apostateCount > 0 && (
            <div className="sr-hud-pill" title="Endogenous Apostates (PIMO → POMO → Counter-Predator)">
              <span>Apostates</span>
              <strong className="orange">{m.apostateCount}</strong>
            </div>
          )}
          {m.convertCount > 0 && (
            <div className="sr-hud-pill" title="Environment passersby evangelized & converted by high collective certainty">
              <span>Converts</span>
              <strong className="amber">{m.convertCount}</strong>
            </div>
          )}
          {m.enragedCount > 0 && (
            <div className="sr-hud-pill" title="Environment passersby enraged by Binary Worldview backlash into counter-predators">
              <span>Enraged</span>
              <strong className="orange">{m.enragedCount}</strong>
            </div>
          )}
          {snapshot.influences.length > 0 && (
            <div
              className="sr-hud-pill"
              title="Placed External Influence diamonds (◆): drag in Space or Belief Space; right-click to remove"
            >
              <span>Influences</span>
              <strong className="mint">{snapshot.influences.length}</strong>
            </div>
          )}
          <div className="sr-hud-pill" title="Local coherence inside trusted neighborhoods">
            <span>Coherence</span>
            <strong className="mint">{Math.round(m.localCoherence * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Global belief uniformity across all agents">
            <span>Consensus</span>
            <strong className="coral">{Math.round(m.globalConsensus * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Emergent directed asymmetry & authority concentration">
            <span>Hierarchy</span>
            <strong className="amber">{Math.round(m.hierarchyAsymmetry * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Emergent clusters (Bundles in 2D Plurality, Camps in 1D Tribes)">
            <span>Clusters</span>
            <strong>{m.clusterCount}</strong>
          </div>
          <div className="sr-hud-pill" title="Spontaneous PIMO individuals (inner belief ≠ outer mask)">
            <span>PIMO</span>
            <strong className="violet">{m.pimoCount}</strong>
          </div>
        </div>

        <button
          type="button"
          className={`sr-key-btn${keyOpen ? " active" : ""}`}
          onClick={() => setKeyOpen((o) => !o)}
        >
          Key
        </button>
      </header>

      {/* ONE Unified Left Sidebar: Step 01 / Spirit Lab + Steps 02–10 Math Tour + Floating Onboarding Bubbles */}
      <LearnPanel
        stepIdx={stepIdx}
        onSelectStepIdx={handleSelectStepIdx}
        params={params}
        snapshot={snapshot}
        W={eng.W}
        selectedId={primarySelectedId}
        selectedCount={selectedIds.length}
        projection={projection}
        activePreset={activePreset}
        onSelectPreset={setActivePreset}
        glideView={glideView}
        onGlideScrubStart={handleGlideScrubStart}
        onGlideScrub={handleGlideScrub}
        onGlideScrubEnd={handleGlideScrubEnd}
        onGlideToggleHold={handleGlideToggleHold}
        onGlideReplay={handleGlideReplay}
        onSelectAgent={handleSelectAgent}
        onPinBelief={handlePinBelief}
        onChangeProjection={setProjection}
        onTransitionTo={handleTransitionTo}
        onChangeParams={handleChangeParams}
        onTriggerEvent={handleTriggerEvent}
        onResetLesson={handleResetLesson}
        onResetFreshSeed={handleReshuffleSeed}
      />

      {/* Unified Collapsible Right Lens Sidebar (Belief Space PiP, Emergent Tree PiP, Mind, Forces, Errors, Bowls) */}
      <RightLensDock
        snapshot={snapshot}
        params={params}
        W={eng.W}
        selectedIds={selectedIds}
        projection={projection}
        openSections={rightDock}
        onToggleSection={handleToggleDockSection}
        onSelectAgent={handleSelectAgent}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onDragBelief={handleDragBelief}
        onPinBelief={handlePinBelief}
        onDragInfluenceBelief={handleDragInfluenceBelief}
        onRemoveInfluence={handleRemoveInfluence}
        onOpenContextMenu={setContextMenu}
        onExpandToMain={setProjection}
        registerPipDraw={registerPipDraw}
      />

      {/* Automatic Bottom Selection Detail Bar (edits selected Agents, Predator, Reality, or ◆ Influences!) */}
      <SelectionDock
        selectedIds={selectedIds}
        selectedEntity={selectedEntity}
        snapshot={snapshot}
        params={params}
        centerOffsetPx={canvasCenterOffsetPx}
        leftPanelInsetPx={leftPanelInsetPx}
        onClearSelection={() => {
          setSelectedIds([]);
          setSelectedEntity(null);
        }}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onSetOverrides={handleSetAgentsOverrides}
        onAgentAction={handleApplyAgentAction}
        onChangeParams={(patch) => handleChangeParams(patch, false)}
        onTriggerEvent={handleTriggerEvent}
        onSetBeaconTarget={handleSetBeaconTarget}
        onSetPredatorBelief={handleSetPredatorBelief}
        onUpdateInfluence={handleUpdateInfluence}
        onFlipInfluence={handleFlipInfluence}
        onRemoveInfluence={handleRemoveInfluence}
        onClearInfluences={handleClearInfluences}
      />

      {/* Right-Click Floating Context Menu (Bonus power shortcut for Minds, External Influences & World) */}
      <NodeContextMenu
        menu={contextMenu}
        snapshot={snapshot}
        params={params}
        selectedIds={selectedIds}
        onClose={() => setContextMenu(null)}
        onSetOverrides={handleSetAgentsOverrides}
        onAgentAction={handleApplyAgentAction}
        onSelectIds={(ids) => handleSelectMany(ids, false)}
        onAddInfluenceAt={handleAddInfluence}
        onFlipInfluence={handleFlipInfluence}
        onRemoveInfluence={handleRemoveInfluence}
        onResetAllOverrides={handleResetAllOverrides}
      />

      {/* Unified Color & State Key */}
      <VisualKey open={keyOpen} onClose={() => setKeyOpen(false)} />

      {/* Bottom Live Timeline & Event Trail Dock (starts right of full-height left sidebar!) */}
      <TimelineDock
        playing={playing}
        speed={speed}
        simTime={snapshot.t}
        events={eng.events}
        leftInsetPx={leftPanelInsetPx}
        onTogglePlay={() => setPlaying((p) => !p)}
        onStep={handleStepOnce}
        onReset={handleReset}
        onSpeed={setSpeed}
      />
    </div>
  );
}
