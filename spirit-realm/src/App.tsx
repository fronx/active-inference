import { useCallback, useEffect, useRef, useState } from "react";
import { TOUR_CHAPTERS, type ChapterAction } from "./chapters";
import { SpiritRealmEngine } from "./engine/activeInference";
import {
  DEFAULT_EMERGENT_PARAMS,
  EmergentActiveInferenceEngine,
  type EmergentEventKind,
  type EmergentParams,
  type EmergentSnapshot,
} from "./engine/emergentEngine";
import type {
  HighlightTerm,
  RealmParams,
  RealmSnapshot,
  TransparencyLayer,
} from "./engine/types";
import { RealmCanvas, type SelectedEntity } from "./components/RealmCanvas";
import { EmergentCanvas } from "./components/EmergentCanvas";
import {
  EmergentInspector,
  EmergentLabSidebar,
  type EmergentTransitionRequest,
} from "./components/EmergentLabPanel";
import { LearnAifPanel } from "./components/LearnAifPanel";
import { TourSidebar } from "./components/TourSidebar";
import type { MorphPreset } from "./components/PhaseCompass";
import { NodeInspector } from "./components/NodeInspector";
import { TimelineDock } from "./components/TimelineDock";
import { VisualKey } from "./components/VisualKey";

interface ActiveMorph {
  label: string;
  start: RealmParams;
  target: RealmParams;
  elapsed: number;
  duration: number;
  stagedCapture: boolean;
}

interface ActiveEmergentMorph {
  label: string;
  start: EmergentParams;
  target: EmergentParams;
  elapsed: number;
  duration: number;
  trackBeacon?: "edgeLeaf" | "apex";
  targetAgentId?: number;
}

const EMERGENT_SMOOTH_KEYS: Array<keyof EmergentParams> = [
  "certaintyFeedback",
  "bmsSelectivity",
  "conformityCost",
  "realityExposure",
  "beaconRadius",
];

const SMOOTH_KEYS: Array<keyof RealmParams> = [
  "normativeSpirit",
  "socialAlignment",
  "policing",
  "exclusivity",
  "selfAutonomy",
  "unitSpecialization",
  "realityAccess",
  "outgroupRepulsion",
  "selectiveAttention",
];

function smoothstep(x: number): number {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

const XRAY_LAYERS: Array<{ id: TransparencyLayer; label: string; tip: string }> = [
  { id: 0, label: "0 Surface", tip: "Clean emergent dynamics" },
  { id: 1, label: "1 Forces", tip: "Live kinetic & belief gradient arrows (−∂F/∂x)" },
  { id: 2, label: "2 Errors", tip: "Precision × Surprise pipes (ξ = Π|ε|) & Predictive Silence" },
  { id: 3, label: "3 Landscape", tip: "Real-time Free-Energy Bowls F(b), F(s) & Membrane Phase Line" },
];

export default function App() {
  const [mode, setMode] = useState<"tour" | "sandbox" | "emergent" | "seams">("tour");
  const [chapterIdx, setChapterIdx] = useState(0);
  const [params, setParams] = useState<RealmParams>(() => ({ ...TOUR_CHAPTERS[0].params }));
  const [emergentParams, setEmergentParams] = useState<EmergentParams>(() => ({
    ...DEFAULT_EMERGENT_PARAMS,
  }));
  const [emergentSelectedId, setEmergentSelectedId] = useState<number | null>(null);
  const [emergentPreset, setEmergentPreset] = useState<string | null>("pyramid");
  const [emergentMorphLabel, setEmergentMorphLabel] = useState<string | null>(null);
  const emergentSeedRef = useRef(42);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [scrubIndex, setScrubIndex] = useState<number | null>(null);
  const [selected, setSelected] = useState<SelectedEntity>(null);
  const [layer, setLayer] = useState<TransparencyLayer>(0);
  const [highlightTerm, setHighlightTerm] = useState<HighlightTerm>(null);
  const [keyOpen, setKeyOpen] = useState(false);
  const [activeMorphLabel, setActiveMorphLabel] = useState<string | null>(null);

  const engineRef = useRef<SpiritRealmEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new SpiritRealmEngine(TOUR_CHAPTERS[0].params, 42);
  }
  const emergentRef = useRef<EmergentActiveInferenceEngine | null>(null);
  if (!emergentRef.current) {
    emergentRef.current = new EmergentActiveInferenceEngine(DEFAULT_EMERGENT_PARAMS, 42);
  }

  const [snapshot, setSnapshot] = useState<RealmSnapshot>(() => engineRef.current!.snapshot());
  const [emergentSnap, setEmergentSnap] = useState<EmergentSnapshot>(() =>
    emergentRef.current!.snapshot(),
  );
  const modeRef = useRef(mode);
  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  const scrubRef = useRef(scrubIndex);
  const paramsRef = useRef(params);
  const emergentParamsRef = useRef(emergentParams);
  const morphRef = useRef<ActiveMorph | null>(null);
  const emergentMorphRef = useRef<ActiveEmergentMorph | null>(null);
  const canvasDrawRef = useRef<((snap: RealmSnapshot, p: RealmParams) => void) | null>(null);
  const emergentDrawRef = useRef<((snap: EmergentSnapshot, p: EmergentParams) => void) | null>(
    null,
  );

  const registerCanvasDraw = useCallback(
    (fn: ((snap: RealmSnapshot, p: RealmParams) => void) | null) => {
      canvasDrawRef.current = fn;
    },
    [],
  );
  const registerEmergentDraw = useCallback(
    (fn: ((snap: EmergentSnapshot, p: EmergentParams) => void) | null) => {
      emergentDrawRef.current = fn;
    },
    [],
  );

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useEffect(() => {
    scrubRef.current = scrubIndex;
  }, [scrubIndex]);
  useEffect(() => {
    paramsRef.current = params;
  }, [params]);
  useEffect(() => {
    emergentParamsRef.current = emergentParams;
  }, [emergentParams]);

  // Low-overhead decoupled physics + 60fps imperative Canvas loop (12Hz React UI updates, stops completely when paused or hidden!)
  useEffect(() => {
    const usesEmergent = mode === "emergent" || mode === "seams";
    if (!playing || (!usesEmergent && scrubIndex !== null)) return;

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

      // Cap at ~60fps even on 120Hz ProMotion displays (cuts work in half vs uncapped rAF!)
      if (now - lastRenderTs < 15.5) {
        rafId = window.requestAnimationFrame(frame);
        return;
      }
      const elapsed = Math.min(0.04, (now - lastTs) / 1000);
      lastTs = now;
      lastRenderTs = now;

      if (modeRef.current === "emergent" || modeRef.current === "seams") {
        const em = emergentRef.current;
        if (em && playingRef.current) {
          const dtSim = elapsed * speedRef.current;
          const emMorph = emergentMorphRef.current;
          let morphedEm: EmergentParams | null = null;
          if (emMorph) {
            emMorph.elapsed += dtSim;
            const u = Math.min(1, emMorph.elapsed / emMorph.duration);
            const s = smoothstep(u);
            const nextE: EmergentParams = { ...emergentParamsRef.current };
            for (const key of EMERGENT_SMOOTH_KEYS) {
              const aVal = emMorph.start[key] as number;
              const bVal = emMorph.target[key] as number;
              (nextE as unknown as Record<string, number>)[key] = aVal + (bVal - aVal) * s;
            }
            nextE.beaconActive = emMorph.target.beaconActive;
            nextE.beaconMode = emMorph.target.beaconMode;

            // Smoothly glide beacon coordinates right onto the live outer leaf or live Apex (ZERO snap/teleport!)
            if (emMorph.trackBeacon) {
              let tx = emMorph.target.beaconX;
              let ty = emMorph.target.beaconY;
              let chosenId = emMorph.targetAgentId;
              if (emMorph.trackBeacon === "apex") {
                const apexId = em.metrics.apexId >= 0 ? em.metrics.apexId : 0;
                chosenId = apexId;
                tx = em.agents[apexId].x;
                ty = em.agents[apexId].y;
              } else if (emMorph.trackBeacon === "edgeLeaf") {
                const leaf =
                  [...em.agents]
                    .filter((a) => a.parentId >= 0)
                    .sort((a, b) => b.tierDepth - a.tierDepth || b.sigma2 - a.sigma2)[0] ??
                  [...em.agents].sort((a, b) => b.sigma2 - a.sigma2)[0];
                if (leaf) {
                  chosenId = leaf.id;
                  tx = leaf.x;
                  ty = leaf.y;
                }
              }
              emMorph.targetAgentId = chosenId;
              nextE.beaconX = emMorph.start.beaconX + (tx - emMorph.start.beaconX) * s;
              nextE.beaconY = emMorph.start.beaconY + (ty - emMorph.start.beaconY) * s;
            } else if (emMorph.target.beaconActive && emMorph.target.beaconMode !== "predator") {
              nextE.beaconX =
                emMorph.start.beaconX + (emMorph.target.beaconX - emMorph.start.beaconX) * s;
              nextE.beaconY =
                emMorph.start.beaconY + (emMorph.target.beaconY - emMorph.start.beaconY) * s;
            }

            em.setParams(nextE);
            emergentParamsRef.current = nextE;
            morphedEm = nextE;
            if (u >= 1) {
              const selTarget = emMorph.targetAgentId;
              emergentMorphRef.current = null;
              setEmergentMorphLabel(null);
              setEmergentParams(nextE);
              if (selTarget !== undefined) setEmergentSelectedId(selTarget);
            }
          }
          em.step(dtSim);
          emergentDrawRef.current?.(em.liveView(), emergentParamsRef.current);
          if (now - lastUiTs >= 84) {
            lastUiTs = now;
            if (morphedEm) setEmergentParams(morphedEm);
            setEmergentSnap(em.snapshot());
          }
        }
        rafId = window.requestAnimationFrame(frame);
        return;
      }

      const eng = engineRef.current;

      if (eng && playingRef.current && scrubRef.current === null) {
        const dtSim = elapsed * speedRef.current;
        const m = morphRef.current;
        let morphedParams: RealmParams | null = null;
        if (m) {
          m.elapsed += dtSim;
          const u = Math.min(1, m.elapsed / m.duration);
          const sBase = smoothstep(u);
          const sLead = m.stagedCapture ? smoothstep(Math.min(1, u * 1.65)) : sBase;
          const sLag = m.stagedCapture ? smoothstep(Math.max(0, (u - 0.35) / 0.65)) : sBase;
          const nextP: RealmParams = { ...m.target };
          for (const key of SMOOTH_KEYS) {
            const aVal = m.start[key] as number;
            const bVal = m.target[key] as number;
            const w =
              key === "normativeSpirit" || key === "outgroupRepulsion" || key === "selectiveAttention"
                ? sLead
                : key === "policing" || key === "exclusivity"
                  ? sLag
                  : sBase;
            (nextP as unknown as Record<string, number>)[key] = aVal + (bVal - aVal) * w;
          }
          eng.setParams(nextP);
          paramsRef.current = nextP;
          morphedParams = nextP;
          if (u >= 1) {
            morphRef.current = null;
            setActiveMorphLabel(null);
            setParams(nextP);
          }
        }
        eng.step(dtSim);

        // Paint <canvas> imperatively at 60fps with ZERO React commit and ZERO snapshot() deep clone!
        canvasDrawRef.current?.(eng.liveView(), paramsRef.current);

        // Throttle React HUD / Inspector / SVG / Slider commits to ~12Hz (84ms) -> 10x less DOM/SVG churn!
        if (now - lastUiTs >= 84) {
          lastUiTs = now;
          if (morphedParams) setParams(morphedParams);
          setSnapshot(eng.snapshot());
        }
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, scrubIndex, mode]);

  const handleChangeLayer = useCallback(
    (nextLayer: TransparencyLayer) => {
      setLayer(nextLayer);
      setHighlightTerm(null);
      if (nextLayer >= 1) {
        setKeyOpen(false);
        setSelected((prev) => {
          if (prev && prev.kind === "agent") return prev;
          if (params.focalNodeId >= 0) return { kind: "agent", id: params.focalNodeId };
          // Pick most dynamically active agent (highest sensory signal or kinetic speed)
          const eng = engineRef.current;
          if (eng) {
            const snap = eng.snapshot();
            let bestId = 23;
            let bestScore = -1;
            for (const a of snap.agents) {
              const score = a.sensorySignal * 4 + a.maskGap * 3 + Math.hypot(a.decomp.kinBeacon.x, a.decomp.kinBeacon.y) + a.freeEnergy * 0.25;
              if (score > bestScore) {
                bestScore = score;
                bestId = a.id;
              }
            }
            return { kind: "agent", id: bestId };
          }
          return { kind: "agent", id: 23 };
        });
      }
    },
    [params.focalNodeId],
  );

  const startContinuousMorph = useCallback(
    (label: string, patch: Partial<RealmParams>, stagedCapture = false) => {
      const start = { ...paramsRef.current };
      const target: RealmParams = { ...start, ...patch };
      // Apply discrete/beacon switches cleanly at start while continuous dials glide
      const immediatePatch: Partial<RealmParams> = {};
      if (patch.beaconActive !== undefined) immediatePatch.beaconActive = patch.beaconActive;
      if (patch.beaconMode !== undefined) immediatePatch.beaconMode = patch.beaconMode;
      if (patch.beaconX !== undefined) immediatePatch.beaconX = patch.beaconX;
      if (patch.beaconY !== undefined) immediatePatch.beaconY = patch.beaconY;
      if (patch.focalNodeId !== undefined) immediatePatch.focalNodeId = patch.focalNodeId;
      if (patch.focalEvidence !== undefined) immediatePatch.focalEvidence = patch.focalEvidence;
      if (patch.awakenedUnitId !== undefined) immediatePatch.awakenedUnitId = patch.awakenedUnitId;
      engineRef.current?.setParams(immediatePatch);

      morphRef.current = {
        label,
        start: { ...start, ...immediatePatch },
        target,
        elapsed: 0,
        duration: stagedCapture ? 4.2 : 2.8,
        stagedCapture,
      };
      setActiveMorphLabel(label);
      setScrubIndex(null);
      setPlaying(true);
    },
    [],
  );

  const handleMorphPreset = useCallback(
    (preset: MorphPreset) => {
      startContinuousMorph(preset.label, preset.target, Boolean(preset.stagedCapture));
    },
    [startContinuousMorph],
  );

  const loadChapter = useCallback((idx: number) => {
    const clamped = Math.max(0, Math.min(TOUR_CHAPTERS.length - 1, idx));
    const ch = TOUR_CHAPTERS[clamped];
    const nextParams = {
      ...ch.params,
      pureAIF: paramsRef.current.pureAIF,
      enablePlanning: paramsRef.current.enablePlanning,
    };
    morphRef.current = null;
    setActiveMorphLabel(null);
    setChapterIdx(clamped);
    setParams(nextParams);
    setScrubIndex(null);
    setPlaying(true);
    setHighlightTerm(null);
    setSelected((prev) => {
      if (ch.focusNodeId !== undefined) return { kind: "agent", id: ch.focusNodeId };
      if (layer >= 1) return prev && prev.kind === "agent" ? prev : { kind: "agent", id: 0 };
      return null;
    });
    engineRef.current?.reset(nextParams, 42 + clamped * 7);
    if (engineRef.current) setSnapshot(engineRef.current.snapshot());
  }, [layer]);

  const handlePatchParams = useCallback((patch: Partial<RealmParams>, reset = false) => {
    morphRef.current = null;
    setActiveMorphLabel(null);
    setParams((prev) => {
      const next = { ...prev, ...patch };
      const eng = engineRef.current;
      if (eng) {
        if (reset) {
          eng.reset(next, 42);
        } else {
          eng.setParams(patch);
        }
        setSnapshot(eng.snapshot());
      }
      return next;
    });
    setScrubIndex(null);
    setPlaying(true);
  }, []);

  const handleChapterAction = useCallback(
    (action: ChapterAction) => {
      if (action.morph) {
        startContinuousMorph(
          action.morphLabel ?? action.label.replace(/\s*→\s*$/, ""),
          action.patch,
          Boolean(action.stagedCapture),
        );
      } else {
        handlePatchParams(action.patch, Boolean(action.reset));
      }
    },
    [handlePatchParams, startContinuousMorph],
  );

  const handleMoveBeacon = useCallback((x: number, y: number) => {
    const eng = engineRef.current;
    if (!eng || !paramsRef.current.beaconActive) return;
    paramsRef.current = { ...paramsRef.current, beaconX: x, beaconY: y };
    eng.setBeaconDragged(true, x, y);
    canvasDrawRef.current?.(eng.liveView(), paramsRef.current);
  }, []);

  const handleDragBeaconState = useCallback((dragging: boolean) => {
    engineRef.current?.setBeaconDragged(dragging);
  }, []);

  const handleHealAll = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.healAll();
    setSnapshot(eng.snapshot());
  }, []);

  const handleTogglePureAIF = useCallback(() => {
    handlePatchParams({ pureAIF: !paramsRef.current.pureAIF }, false);
  }, [handlePatchParams]);

  const handleTogglePlanning = useCallback(() => {
    const nextOn = !paramsRef.current.enablePlanning;
    handlePatchParams({ enablePlanning: nextOn }, false);
    if (nextOn) {
      setSelected((prev) =>
        prev && prev.kind === "agent"
          ? prev
          : { kind: "agent", id: paramsRef.current.focalNodeId >= 0 ? paramsRef.current.focalNodeId : 0 },
      );
    }
  }, [handlePatchParams]);

  const handleChangeEmergentParams = useCallback(
    (patch: Partial<EmergentParams>, reset = false) => {
      emergentMorphRef.current = null;
      setEmergentMorphLabel(null);
      setEmergentParams((prev) => {
        const next = { ...prev, ...patch };
        emergentParamsRef.current = next;
        const em = emergentRef.current;
        if (em) {
          if (reset) {
            em.reset(next, 42);
            setEmergentSelectedId(null);
          } else {
            em.setParams(patch);
          }
          setEmergentSnap(em.snapshot());
          emergentDrawRef.current?.(em.liveView(), next);
        }
        return next;
      });
      setPlaying(true);
    },
    [],
  );

  const handleTransitionEmergent = useCallback((req: EmergentTransitionRequest) => {
    const em = emergentRef.current;
    if (!em) return;
    const cur = { ...emergentParamsRef.current };
    const liveBeacon = em.liveView().beacon;
    const start: EmergentParams = {
      ...cur,
      beaconX: liveBeacon.x,
      beaconY: liveBeacon.y,
    };
    const target: EmergentParams = { ...start, ...req.target };
    if (req.target.beaconActive && req.target.beaconMode === "predator" && !cur.beaconActive) {
      // Enter smoothly from the flank rather than snapping on top of agents
      start.beaconX = target.beaconX;
      start.beaconY = target.beaconY;
    }

    // Immediate non-numeric toggle switches (beaconActive/beaconMode smoothly fade via engine.beaconStrength!)
    em.setParams({
      beaconActive: target.beaconActive,
      beaconMode: target.beaconMode,
      beaconX: start.beaconX,
      beaconY: start.beaconY,
    });

    emergentMorphRef.current = {
      label: req.label,
      start,
      target,
      elapsed: 0,
      duration: req.duration ?? 2.6,
      trackBeacon: req.trackBeacon,
    };
    setEmergentPreset(req.id);
    setEmergentMorphLabel(req.label);
    if (!req.trackBeacon) {
      setEmergentSelectedId(null);
    }
    setPlaying(true);
  }, []);

  const handleMoveEmergentBeacon = useCallback((x: number, y: number) => {
    const em = emergentRef.current;
    if (!em || !emergentParamsRef.current.beaconActive) return;
    emergentMorphRef.current = null;
    setEmergentMorphLabel(null);
    emergentParamsRef.current = { ...emergentParamsRef.current, beaconX: x, beaconY: y };
    em.setBeaconDragged(true, x, y);
    emergentDrawRef.current?.(em.liveView(), emergentParamsRef.current);
  }, []);

  const handleDragEmergentBeacon = useCallback((dragging: boolean) => {
    emergentRef.current?.setBeaconDragged(dragging);
  }, []);

  const handleReshuffleEmergentSeed = useCallback(() => {
    const em = emergentRef.current;
    if (!em) return;
    emergentMorphRef.current = null;
    setEmergentMorphLabel(null);
    emergentSeedRef.current += 59;
    em.reset(emergentParamsRef.current, emergentSeedRef.current);
    setEmergentSelectedId(null);
    setEmergentSnap(em.snapshot());
    emergentDrawRef.current?.(em.liveView(), emergentParamsRef.current);
    setPlaying(true);
  }, []);

  const handleTriggerEmergentEvent = useCallback((kind: EmergentEventKind) => {
    const em = emergentRef.current;
    if (!em) return;
    const { focalId, beaconPatch } = em.triggerEvent(kind);
    if (beaconPatch) {
      setEmergentParams((prev) => {
        const next = { ...prev, ...beaconPatch };
        emergentParamsRef.current = next;
        return next;
      });
    }
    if (focalId !== null) {
      setEmergentSelectedId(focalId);
    }
    setEmergentSnap(em.snapshot());
    emergentDrawRef.current?.(em.liveView(), emergentParamsRef.current);
    setPlaying(true);
  }, []);

  const handleStepOnce = useCallback(() => {
    if (modeRef.current === "emergent" || modeRef.current === "seams") {
      const em = emergentRef.current;
      if (!em) return;
      setPlaying(false);
      em.step((1 / 60) * 3);
      setEmergentSnap(em.snapshot());
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    setPlaying(false);
    setScrubIndex(null);
    eng.step((1 / 60) * 3);
    setSnapshot(eng.snapshot());
  }, []);

  const handleReset = useCallback(() => {
    if (modeRef.current === "emergent" || modeRef.current === "seams") {
      const em = emergentRef.current;
      if (!em) return;
      emergentMorphRef.current = null;
      setEmergentMorphLabel(null);
      em.reset(emergentParamsRef.current, emergentSeedRef.current);
      setEmergentSnap(em.snapshot());
      setPlaying(true);
      return;
    }
    const eng = engineRef.current;
    if (!eng) return;
    setScrubIndex(null);
    eng.reset(params, 42 + chapterIdx * 7);
    setSnapshot(eng.snapshot());
    setPlaying(true);
  }, [params, chapterIdx]);

  const handleScrub = useCallback((idx: number | null) => {
    setScrubIndex(idx);
    if (idx !== null) {
      setPlaying(false);
    }
  }, []);

  const handleTogglePlay = useCallback(() => {
    if (scrubIndex !== null) {
      setScrubIndex(null);
      setPlaying(true);
    } else {
      setPlaying((p) => !p);
    }
  }, [scrubIndex]);

  const eng = engineRef.current!;
  const em = emergentRef.current!;
  const displayedSnapshot =
    scrubIndex !== null && eng.history[scrubIndex] ? eng.history[scrubIndex] : snapshot;
  const w = displayedSnapshot.whole;
  const emM = emergentSnap.metrics;
  const isEmergent = mode === "emergent" || mode === "seams";

  return (
    <div className="sr-app">
      {/* Full-viewport live Active Inference canvas */}
      {isEmergent ? (
        <EmergentCanvas
          snapshot={emergentSnap}
          params={emergentParams}
          selectedId={emergentSelectedId}
          hasRightPanel={emergentSelectedId !== null || keyOpen}
          hasWideLeftPanel={mode === "seams"}
          onSelect={setEmergentSelectedId}
          onMoveBeacon={handleMoveEmergentBeacon}
          onDragBeaconState={handleDragEmergentBeacon}
          registerDraw={registerEmergentDraw}
        />
      ) : (
        <RealmCanvas
          snapshot={displayedSnapshot}
          params={params}
          selected={selected}
          hasRightPanel={selected !== null || keyOpen}
          layer={layer}
          highlightTerm={highlightTerm}
          onSelect={setSelected}
          onMoveBeacon={handleMoveBeacon}
          onDragBeaconState={handleDragBeaconState}
          registerDraw={registerCanvasDraw}
        />
      )}

      {/* Top HUD */}
      <header className="sr-topbar">
        <div className="sr-brand">
          <span className="sr-logo-orb" />
          <h1>Spirit Realm</h1>
          <nav className="sr-mode-switch" aria-label="Workspace mode">
            <button
              type="button"
              className={mode === "tour" ? "active" : ""}
              onClick={() => setMode("tour")}
            >
              Guided Tour
            </button>
            <button
              type="button"
              className={mode === "sandbox" ? "active" : ""}
              onClick={() => setMode("sandbox")}
            >
              Sandbox
            </button>
            <button
              type="button"
              className={mode === "emergent" ? "active" : ""}
              onClick={() => setMode("emergent")}
              title="Zero-Seating-Chart Lab: 24 100%-exchangeable minds — pure local Bayes trust matrix W_ij"
            >
              Zero-Scaffold
            </button>
            <button
              type="button"
              className={mode === "seams" ? "active" : ""}
              onClick={() => setMode("seams")}
              title="Interactive Introduction to Active Inference: start with applications, then add one mathematical ingredient at a time"
            >
              Learn AIF
            </button>
          </nav>
        </div>

        {/* Center Controls: X-Ray + Pure AIF + G(pi) in Main Studio, or Pure Pairwise Bayes tag in Zero-Scaffold Lab */}
        {isEmergent ? (
          <div className="sr-center-controls">
            <span className="sr-lab-banner-chip">
              {emergentMorphLabel
                ? `Gliding Dials → ${emergentMorphLabel}`
                : `Zero Seating Chart · ${emM.treeDepth >= 2 ? `${emM.treeDepth + 1}-Tier Self-Made Tree` : emM.regimeLabel}`}
            </span>
          </div>
        ) : (
          <div className="sr-center-controls">
            <nav className="sr-xray-switch" aria-label="X-Ray transparency depth">
              {XRAY_LAYERS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  title={item.tip}
                  className={layer === item.id ? "active" : ""}
                  onClick={() => handleChangeLayer(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </nav>

            <button
              type="button"
              className={`sr-pure-btn${params.pureAIF ? " active" : ""}`}
              onClick={handleTogglePureAIF}
              title="Strip bolted-on heuristics: switches to pure Bayesian Model Selection, -dF/dp policing, Student-t precision, mixture-only double-well & Langevin noise"
            >
              {params.pureAIF ? "Pure AIF: ON" : "Pure AIF"}
            </button>

            <button
              type="button"
              className={`sr-plan-btn${params.enablePlanning ? " active" : ""}`}
              onClick={handleTogglePlanning}
              title="Multi-step Expected Free Energy G(π) planning: anticipatory predator evasion, curiosity vs. active ignorance, strategic PIMO & imagined future arcs"
            >
              {params.enablePlanning ? "G(π): ON" : "G(π) Plan"}
            </button>
          </div>
        )}

        {isEmergent ? (
          <div className="sr-hud-metrics">
            <div className="sr-hud-pill" title="Directed asymmetry & authority concentration emerging purely from W_ij">
              <span>Hierarchy</span>
              <strong className="amber">{Math.round(emM.hierarchyAsymmetry * 100)}%</strong>
            </div>
            <div className="sr-hud-pill" title="PageRank authority Gini coefficient across all 24 unlabeled agents">
              <span>Gini</span>
              <strong className="coral">{Math.round(emM.authorityGini * 100)}%</strong>
            </div>
            <div className="sr-hud-pill" title="Emergent clusters detected purely from live mutual trust W_ij > 0.36">
              <span>Clusters</span>
              <strong className="mint">{emM.clusterCount}</strong>
            </div>
            <div className="sr-hud-pill" title="Spontaneous PIMO nodes (private doubt behind public mask)">
              <span>PIMO</span>
              <strong className="violet">{emM.pimoCount}</strong>
            </div>
            <div className="sr-hud-pill" title="Spontaneously isolated/excommunicated nodes (inTrust < 14%)">
              <span>Out</span>
              <strong>{emM.isolatedCount}</strong>
            </div>
          </div>
        ) : (
          <div className="sr-hud-metrics">
            {displayedSnapshot.beacon.active && displayedSnapshot.beacon.mode === "predator" && (
              <div className="sr-hud-pill" title="Living intact agents surviving predator strikes">
                <span>Alive</span>
                <strong
                  className={
                    w.aliveCount === 24 ? "mint" : w.aliveCount > 18 ? "amber" : "coral"
                  }
                >
                  {w.aliveCount}/24
                </strong>
              </div>
            )}
            <div className="sr-hud-pill" title="Local bundle alignment minus internal PIMO strain">
              <span>Coherence</span>
              <strong className="mint">{Math.round(w.coherence * 100)}%</strong>
            </div>
            <div className="sr-hud-pill" title="Global belief uniformity across all 24 agents">
              <span>Consensus</span>
              <strong className="coral">{Math.round(w.consensusLevel * 100)}%</strong>
            </div>
            <div className="sr-hud-pill" title="Bipolar tribal polarization across rival camps">
              <span>Polariz.</span>
              <strong className="violet">{Math.round(w.polarization * 100)}%</strong>
            </div>
            <div className="sr-hud-pill" title="Degree of collapse into a rigid top-down tree">
              <span>Hierarchy</span>
              <strong className="amber">{Math.round(w.hierarchyIndex * 100)}%</strong>
            </div>
          </div>
        )}

        <button
          type="button"
          className={`sr-key-btn${keyOpen ? " active" : ""}`}
          onClick={() => setKeyOpen((o) => !o)}
        >
          Key
        </button>
      </header>

      {/* Left floating panel */}
      {mode === "seams" ? (
        <LearnAifPanel
          params={emergentParams}
          snapshot={emergentSnap}
          W={em.W}
          selectedId={emergentSelectedId}
          activeMorphLabel={emergentMorphLabel}
          onSelectAgent={setEmergentSelectedId}
          onTransitionTo={handleTransitionEmergent}
          onChangeParams={handleChangeEmergentParams}
          onTriggerEvent={handleTriggerEmergentEvent}
          onOpenLab={() => setMode("emergent")}
          onResetFreshSeed={handleReshuffleEmergentSeed}
        />
      ) : mode === "emergent" ? (
        <EmergentLabSidebar
          params={emergentParams}
          snapshot={emergentSnap}
          activePreset={emergentPreset}
          onSelectPreset={setEmergentPreset}
          onChangeParams={handleChangeEmergentParams}
          onTransitionTo={handleTransitionEmergent}
          onTriggerEvent={handleTriggerEmergentEvent}
        />
      ) : (
        <TourSidebar
          mode={mode}
          chapterIdx={chapterIdx}
          params={params}
          snapshot={displayedSnapshot}
          history={eng.history}
          activeMorphLabel={activeMorphLabel}
          onSelectChapter={loadChapter}
          onChapterAction={handleChapterAction}
          onChangeParams={(p) => handlePatchParams(p, false)}
          onMorphTo={handleMorphPreset}
          onHealAll={handleHealAll}
          onEnterSandbox={() => setMode("sandbox")}
        />
      )}

      {/* Right floating inspector */}
      {isEmergent ? (
        <EmergentInspector
          selectedId={emergentSelectedId}
          snapshot={emergentSnap}
          W={em.W}
          onClose={() => setEmergentSelectedId(null)}
          onSelect={setEmergentSelectedId}
        />
      ) : (
        <NodeInspector
          selected={selected}
          snapshot={displayedSnapshot}
          params={params}
          layer={layer}
          highlightTerm={highlightTerm}
          onHoverTerm={setHighlightTerm}
          onChangeLayer={handleChangeLayer}
          onSelect={setSelected}
          onClose={() => {
            setSelected(null);
            setHighlightTerm(null);
          }}
          onPatchParams={(p) => handlePatchParams(p, false)}
        />
      )}

      {/* Visual Key Popover */}
      <VisualKey
        open={keyOpen}
        mode={isEmergent ? "emergent" : "studio"}
        onClose={() => setKeyOpen(false)}
      />

      {/* Bottom Timeline Dock */}
      <TimelineDock
        playing={playing}
        speed={speed}
        simTime={isEmergent ? emergentSnap.t : displayedSnapshot.t}
        historyLen={isEmergent ? 1 : eng.history.length}
        scrubIndex={isEmergent ? null : scrubIndex}
        events={isEmergent ? em.events : eng.events}
        onTogglePlay={handleTogglePlay}
        onStep={handleStepOnce}
        onReset={handleReset}
        onSpeed={setSpeed}
        onScrub={handleScrub}
      />
    </div>
  );
}
