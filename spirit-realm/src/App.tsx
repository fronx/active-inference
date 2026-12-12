import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_FIELD_PARAMS,
  describeGroupState,
  UnifiedFieldEngine,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "./engine/fieldEngine";
import {
  DEFAULT_LEVEL2_PARAMS,
  Level2SoupEngine,
  type Level2Snapshot,
  type Level2WorldParams,
} from "./engine/level2Engine";
import {
  DEFAULT_REDUCED_PARAMS,
  REDUCED_PRESETS,
  ReducedSoupEngine,
  type ReducedPresetId,
  type ReducedSnapshot,
  type ReducedSoupParams,
} from "./engine/reducedEngine";
import { FieldCanvas, type ViewProjection } from "./components/FieldCanvas";
import { Level1bCanvas } from "./components/Level1bCanvas";
import { Level1bSidebar } from "./components/Level1bSidebar";
import { Level1bInspector } from "./components/Level1bInspector";
import { Level2Canvas } from "./components/Level2Canvas";
import { Level2Sidebar } from "./components/Level2Sidebar";
import { Level2Inspector } from "./components/Level2Inspector";
import { EntityToolbar, type PlaceableEntityKind } from "./components/EntityToolbar";
import { LearnPanel, type FieldTransitionRequest } from "./components/LearnPanel";
import { RightLensDock, type RightDockState } from "./components/RightLensDock";
import { NodeContextMenu, type ContextMenuState } from "./components/NodeContextMenu";
import { SelectionDock, type FieldEntitySelection } from "./components/SelectionDock";
import { TimelineDock } from "./components/TimelineDock";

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

export type SimLevel = "1a" | "1b" | "2";

export default function App() {
  const [level, setLevel] = useState<SimLevel>("1a");
  const [stepIdx, setStepIdx] = useState(0);
  const [params, setParams] = useState<FieldParams>(() => ({ ...DEFAULT_FIELD_PARAMS }));
  const [rParams, setRParams] = useState<ReducedSoupParams>(() => ({
    ...DEFAULT_REDUCED_PARAMS,
    ...REDUCED_PRESETS.flock.params,
  }));
  const [rPreset, setRPreset] = useState<ReducedPresetId | null>("flock");
  const [rSelectedId, setRSelectedId] = useState<number | null>(null);
  const [l2Params, setL2Params] = useState<Level2WorldParams>(() => ({ ...DEFAULT_LEVEL2_PARAMS }));
  const [selectedCollectiveId, setSelectedCollectiveId] = useState<number | null>(null);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<FieldEntitySelection | null>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState | null>(null);
  const [activePreset, setActivePreset] = useState<string | null>("flock");
  const [projection, setProjection] = useState<ViewProjection>("space");
  const [rightDock, setRightDock] = useState<RightDockState>({
    belief: true,
    tree: true,
    mind: false,
    forces: false,
    errors: false,
    bowls: false,
  });
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const seedRef = useRef(42);
  const rSeedRef = useRef(42);
  const rSyncedPresetRef = useRef<string | null>(null);
  const l2SeedRef = useRef(73);
  const l2WarmedRef = useRef(false);
  const engineRef = useRef<UnifiedFieldEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new UnifiedFieldEngine(DEFAULT_FIELD_PARAMS, 42);
  }
  const [rEngine] = useState<ReducedSoupEngine>(
    () => new ReducedSoupEngine({ ...DEFAULT_REDUCED_PARAMS, ...REDUCED_PRESETS.flock.params }, 42),
  );
  const [l2Engine] = useState<Level2SoupEngine>(
    () => new Level2SoupEngine(DEFAULT_LEVEL2_PARAMS, 73),
  );

  const [snapshot, setSnapshot] = useState<FieldSnapshot>(() => engineRef.current!.snapshot());
  const [rSnapshot, setRSnapshot] = useState<ReducedSnapshot>(() => rEngine.snapshot());
  const [l2Snapshot, setL2Snapshot] = useState<Level2Snapshot>(() => l2Engine.snapshot());

  const levelRef = useRef<SimLevel>(level);
  const activePresetRef = useRef<string | null>(activePreset);
  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  const paramsRef = useRef(params);
  const selectedIdsRef = useRef<number[]>(selectedIds);
  const glideRef = useRef<ActiveGlide | null>(null);
  const canvasDrawRef = useRef<((snap: FieldSnapshot, p: FieldParams) => void) | null>(null);
  const pipDrawRef = useRef<((snap: FieldSnapshot, p: FieldParams) => void) | null>(null);
  const rDrawRef = useRef<((snap: ReducedSnapshot) => void) | null>(null);
  const l2DrawRef = useRef<((snap: Level2Snapshot) => void) | null>(null);
  const screenToWorldRef = useRef<((clientX: number, clientY: number) => [number, number] | null) | null>(null);

  const registerRDraw = useCallback((fn: (snap: ReducedSnapshot) => void) => {
    rDrawRef.current = fn;
  }, []);

  const registerL2Draw = useCallback((fn: (snap: Level2Snapshot) => void) => {
    l2DrawRef.current = fn;
  }, []);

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
    levelRef.current = level;
  }, [level]);
  useEffect(() => {
    activePresetRef.current = activePreset;
  }, [activePreset]);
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
        if (levelRef.current === "2") {
          setSelectedCollectiveId(null);
        } else if (levelRef.current === "1b") {
          setRSelectedId(null);
        } else if (contextMenu) {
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

      const dtSim = elapsed * BASE_TIME_SCALE * speedRef.current;
      if (playingRef.current && levelRef.current === "1b") {
        rEngine.step(dtSim * 1.5);
        const snap1b = rEngine.snapshot();
        rDrawRef.current?.(snap1b);
        if (now - lastUiTs >= 84) {
          lastUiTs = now;
          setRSnapshot(snap1b);
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      if (playingRef.current && levelRef.current === "2") {
        // Level 2 runs slightly faster (~1.5x) so generational turnover & blanket emergence feel alive
        l2Engine.step(dtSim * 1.5);
        const snap2 = l2Engine.snapshot();
        l2DrawRef.current?.(snap2);
        if (now - lastUiTs >= 90) {
          lastUiTs = now;
          setL2Snapshot(snap2);
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }

      const eng = engineRef.current;
      if (eng && playingRef.current) {
        const g = glideRef.current;
        let morphed: FieldParams | null = null;

        if (g && g.autoPlaying && !g.scrubbing) {
          // Glides are UI transitions: advance in wall-clock time, independent of sim speed
          g.progress = Math.min(1, g.progress + elapsed / Math.max(0.2, g.duration));
          const nextP = applyGlideAtProgress(g, eng);
          morphed = nextP;
          if (g.progress >= 1) {
            g.autoPlaying = false;
            const selTarget = g.targetAgentId;
            setParams(nextP);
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
          }
          setSnapshot(eng.snapshot());
        }
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, applyGlideAtProgress, rEngine, l2Engine]);

  const handleChangeParams = useCallback((patch: Partial<FieldParams>, reset = false) => {
    setParams((prev) => {
      const next = { ...prev, ...patch };
      paramsRef.current = next;
      const g = glideRef.current;
      if (reset) {
        glideRef.current = null;
      } else if (g) {
        g.autoPlaying = false;
        g.holdPaused = true;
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
      fromLabel: describeGroupState(live.metrics, paramsRef.current.enableAif),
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
    if (!req.trackBeacon) setSelectedIds([]);
    setPlaying(true);
  }, []);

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
    }
  }, []);

  const handlePlaceEntity = useCallback((kind: PlaceableEntityKind, wx?: number, wy?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    if (glideRef.current) {
      glideRef.current.autoPlaying = false;
      glideRef.current.holdPaused = true;
    }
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

  const handleDragConfidence = useCallback((ids: number[] | null, confidence?: number) => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.setDraggedConfidence(ids, confidence);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, []);

  const handlePinConfidence = useCallback(
    (ids: number[], pinned: boolean, confidence?: number) => {
      const eng = engineRef.current;
      if (!eng || ids.length === 0) return;
      eng.setAgentsConfidencePin(ids, pinned, confidence);
      setSnapshot(eng.snapshot());
      const live = eng.liveView();
      canvasDrawRef.current?.(live, paramsRef.current);
      pipDrawRef.current?.(live, paramsRef.current);
    },
    [],
  );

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
        setSelectedEntity(null);
        setRightDock((d) => ({ ...d, mind: true }));
      }
      return next;
    });
  }, []);

  const handleToggleDockSection = useCallback((key: keyof RightDockState) => {
    setRightDock((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleHealAll = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.healAll();
    setSnapshot(eng.snapshot());
  }, []);

  const handleSelect1bPreset = useCallback(
    (id: ReducedPresetId, warmupSteps = 60) => {
      const spec = REDUCED_PRESETS[id];
      const next: ReducedSoupParams = { ...DEFAULT_REDUCED_PARAMS, ...spec.params };
      rEngine.reset(next, rSeedRef.current);
      for (let k = 0; k < warmupSteps; k++) rEngine.step(0.02);
      const snap1b = rEngine.snapshot();
      setRParams(snap1b.params);
      setRPreset(id);
      setRSelectedId(null);
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
      rSyncedPresetRef.current = id;
    },
    [rEngine],
  );

  const handleChange1bParams = useCallback(
    (patch: Partial<ReducedSoupParams>) => {
      rEngine.setParams(patch);
      const snap1b = rEngine.snapshot();
      setRParams(snap1b.params);
      setRPreset(null);
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
    },
    [rEngine],
  );

  const handleMove1bPatch = useCallback(
    (x: number, y: number) => {
      rEngine.setParams({ patchX: x, patchY: y });
      const snap1b = rEngine.snapshot();
      setRParams(snap1b.params);
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
    },
    [rEngine],
  );

  const handleExpose1bAgent = useCallback(
    (id: number | null) => {
      const targetId = rEngine.placePatchOnAgent(id);
      const snap1b = rEngine.snapshot();
      setRParams(snap1b.params);
      if (targetId >= 0) setRSelectedId(targetId);
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
    },
    [rEngine],
  );

  const handle1bAgentAction = useCallback(
    (id: number, action: "flip" | "doubt" | "certain") => {
      rEngine.applyAgentAction(id, action);
      const snap1b = rEngine.snapshot();
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
    },
    [rEngine],
  );

  const handleSwitchLevel = useCallback(
    (nextLevel: SimLevel) => {
      if (nextLevel === "1b") {
        const cur1a = activePresetRef.current;
        const matchId: ReducedPresetId | null =
          cur1a && cur1a in REDUCED_PRESETS ? (cur1a as ReducedPresetId) : null;
        if (matchId && rSyncedPresetRef.current !== matchId) {
          handleSelect1bPreset(matchId, 70);
        } else if (rSyncedPresetRef.current === null) {
          handleSelect1bPreset("flock", 70);
        }
      } else if (nextLevel === "2" && !l2WarmedRef.current) {
        l2WarmedRef.current = true;
        // Brief 4s warmup on first visit so emerging collectives appear immediately in the roster
        for (let k = 0; k < 100; k++) l2Engine.step(0.04);
        const snap2 = l2Engine.snapshot();
        setL2Snapshot(snap2);
        if (snap2.collectives.length > 0) {
          setSelectedCollectiveId(snap2.collectives[0].id);
        }
      }
      setContextMenu(null);
      setLevel(nextLevel);
    },
    [l2Engine, handleSelect1bPreset],
  );

  const handleChangeL2Params = useCallback(
    (patch: Partial<Level2WorldParams>) => {
      setL2Params((prev) => {
        const next = { ...prev, ...patch };
        l2Engine.setParams(next);
        return next;
      });
    },
    [l2Engine],
  );

  const handleNewL2Soup = useCallback(() => {
    l2SeedRef.current += 19;
    l2Engine.reset(l2Engine.params, l2SeedRef.current);
    for (let k = 0; k < 75; k++) l2Engine.step(0.04);
    const snap2 = l2Engine.snapshot();
    setL2Snapshot(snap2);
    setSelectedCollectiveId(snap2.collectives[0]?.id ?? null);
    l2DrawRef.current?.(snap2);
    setPlaying(true);
  }, [l2Engine]);

  const handleShockCollective = useCallback(
    (id: number) => {
      l2Engine.shockCollective(id);
      const snap2 = l2Engine.snapshot();
      setL2Snapshot(snap2);
      l2DrawRef.current?.(snap2);
      setPlaying(true);
    },
    [l2Engine],
  );

  const handleStepOnce = useCallback(() => {
    setPlaying(false);
    if (levelRef.current === "1b") {
      rEngine.step(0.04);
      const snap1b = rEngine.snapshot();
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
      return;
    }
    if (levelRef.current === "2") {
      l2Engine.step(0.06);
      const snap2 = l2Engine.snapshot();
      setL2Snapshot(snap2);
      l2DrawRef.current?.(snap2);
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    eng.step((1 / 60) * 3 * BASE_TIME_SCALE);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
  }, [rEngine, l2Engine]);

  const handleReset = useCallback(() => {
    if (levelRef.current === "1b") {
      rEngine.reset(rEngine.params, rSeedRef.current);
      const snap1b = rEngine.snapshot();
      setRParams(snap1b.params);
      setRSelectedId(null);
      setRSnapshot(snap1b);
      rDrawRef.current?.(snap1b);
      setPlaying(true);
      return;
    }
    if (levelRef.current === "2") {
      l2Engine.reset(l2Engine.params, l2SeedRef.current);
      const snap2 = l2Engine.snapshot();
      setL2Snapshot(snap2);
      setSelectedCollectiveId(null);
      l2DrawRef.current?.(snap2);
      setPlaying(true);
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    glideRef.current = null;
    eng.reset(paramsRef.current, seedRef.current);
    setSelectedIds([]);
    setContextMenu(null);
    setSnapshot(eng.snapshot());
    const live = eng.liveView();
    canvasDrawRef.current?.(live, paramsRef.current);
    pipDrawRef.current?.(live, paramsRef.current);
    setPlaying(true);
  }, [rEngine, l2Engine]);

  const eng = engineRef.current!;
  const primarySelectedId =
    selectedIds.length > 0 ? selectedIds[selectedIds.length - 1] : null;
  const handleSelectStepIdx = useCallback((idx: number) => {
    setStepIdx(idx);
  }, []);
  const isMathTour = stepIdx > 0;
  // Flush layout: panels touch the window edges (left panel 344 or 500 px, right dock 288 px)
  const leftPanelInsetPx = isMathTour ? 500 : 344;
  const canvasCenterOffsetPx = Math.round((leftPanelInsetPx - 288) / 2);

  return (
    <div className="sr-app">
      {level === "1a" ? (
        <>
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
            onTriggerEvent={handleTriggerEvent}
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
        </>
      ) : level === "1b" ? (
        <Level1bCanvas
          snapshot={rSnapshot}
          selectedAgentId={rSelectedId}
          leftInsetPx={344}
          rightInsetPx={288}
          onSelectAgent={setRSelectedId}
          onMovePatch={handleMove1bPatch}
          registerDraw={registerRDraw}
        />
      ) : (
        <Level2Canvas
          snapshot={l2Snapshot}
          selectedCollectiveId={selectedCollectiveId}
          leftInsetPx={344}
          rightInsetPx={288}
          onSelectCollective={setSelectedCollectiveId}
          registerDraw={registerL2Draw}
        />
      )}

      {/* Clean Unified Top HUD */}
      <header className="sr-topbar">
        <div className="sr-brand-group">
          <div className="sr-brand">
            <span className="sr-logo-orb" />
            <h1>Spirit Realm</h1>
          </div>
          <div className="sr-level-switch" role="tablist" aria-label="Simulation level">
            <button
              type="button"
              role="tab"
              aria-selected={level === "1a"}
              className={level === "1a" ? "active" : ""}
              onClick={() => handleSwitchLevel("1a")}
              title="Level 1: 24 agents with direct sliders, Predator, and Model tour"
            >
              Level 1
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={level === "1b"}
              className={level === "1b" ? "active" : ""}
              onClick={() => handleSwitchLevel("1b")}
              title="Level 1b: causal reduction — one exact free-energy equation with Bayesian Kalman gain & empowerment"
            >
              1b
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={level === "2"}
              className={level === "2" ? "active" : ""}
              onClick={() => handleSwitchLevel("2")}
              title="Level 2: emerging higher-level agents with member turnover"
            >
              Level 2
            </button>
          </div>
        </div>

        {/* Play controls, time, and speed drive whichever level is active */}
        <TimelineDock
          playing={playing}
          speed={speed}
          simTime={level === "1a" ? snapshot.t : level === "1b" ? rSnapshot.t : l2Snapshot.t}
          onTogglePlay={() => setPlaying((p) => !p)}
          onStep={handleStepOnce}
          onReset={handleReset}
          onSpeed={setSpeed}
        />
      </header>

      {level === "1a" ? (
        <>
          {/* ONE Unified Left Sidebar */}
          <LearnPanel
            stepIdx={stepIdx}
            onSelectStepIdx={handleSelectStepIdx}
            params={params}
            snapshot={snapshot}
            W={eng.W}
            selectedId={primarySelectedId}
            activePreset={activePreset}
            onSelectPreset={setActivePreset}
            onSelectAgent={handleSelectAgent}
            onTransitionTo={handleTransitionTo}
            onChangeParams={handleChangeParams}
            onTriggerEvent={handleTriggerEvent}
            onResetLesson={handleResetLesson}
          />

          {/* Unified Collapsible Right Lens Sidebar */}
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
            onSelectEntity={handleSelectEntity}
            onDragBelief={handleDragBelief}
            onPinBelief={handlePinBelief}
            onDragInfluenceBelief={handleDragInfluenceBelief}
            onOpenContextMenu={setContextMenu}
            onExpandToMain={setProjection}
            registerPipDraw={registerPipDraw}
          />

          {/* Automatic Bottom Selection Detail Bar */}
          <SelectionDock
            selectedIds={selectedIds}
            selectedEntity={selectedEntity}
            snapshot={snapshot}
            params={params}
            centerOffsetPx={canvasCenterOffsetPx}
            leftPanelInsetPx={leftPanelInsetPx}
            onClearSelection={() => {
              engineRef.current?.setDraggedConfidence(null);
              setSelectedIds([]);
              setSelectedEntity(null);
            }}
            onSelectIds={(ids) => handleSelectMany(ids, false)}
            onSetOverrides={handleSetAgentsOverrides}
            onAgentAction={handleApplyAgentAction}
            onDragConfidence={handleDragConfidence}
            onPinConfidence={handlePinConfidence}
            onChangeParams={(patch) => handleChangeParams(patch, false)}
            onTriggerEvent={handleTriggerEvent}
            onSetBeaconTarget={handleSetBeaconTarget}
            onSetPredatorBelief={handleSetPredatorBelief}
            onUpdateInfluence={handleUpdateInfluence}
            onFlipInfluence={handleFlipInfluence}
            onRemoveInfluence={handleRemoveInfluence}
            onClearInfluences={handleClearInfluences}
          />

          {/* Empty-canvas right-click menu */}
          <NodeContextMenu
            menu={contextMenu}
            snapshot={snapshot}
            selectedIds={selectedIds}
            onClose={() => setContextMenu(null)}
            onSelectIds={(ids) => handleSelectMany(ids, false)}
            onAddInfluenceAt={handleAddInfluence}
            onResetAllOverrides={handleResetAllOverrides}
          />
        </>
      ) : level === "1b" ? (
        <>
          <Level1bSidebar
            params={rParams}
            activePreset={rPreset}
            selectedAgentId={rSelectedId}
            onSelectPreset={(id) => handleSelect1bPreset(id, 50)}
            onChangeParams={handleChange1bParams}
            onExposeAgent={handleExpose1bAgent}
          />
          <Level1bInspector
            snapshot={rSnapshot}
            selectedAgentId={rSelectedId}
            onSelectAgent={setRSelectedId}
            onAgentAction={handle1bAgentAction}
            onExposeAgent={(id) => handleExpose1bAgent(id)}
          />
        </>
      ) : (
        <>
          <Level2Sidebar
            snapshot={l2Snapshot}
            params={l2Params}
            selectedCollectiveId={selectedCollectiveId}
            onSelectCollective={setSelectedCollectiveId}
            onChangeParams={handleChangeL2Params}
            onNewSoup={handleNewL2Soup}
          />
          <Level2Inspector
            snapshot={l2Snapshot}
            selectedCollectiveId={selectedCollectiveId}
            onShockCollective={handleShockCollective}
            onClearSelection={() => setSelectedCollectiveId(null)}
          />
        </>
      )}
    </div>
  );
}
