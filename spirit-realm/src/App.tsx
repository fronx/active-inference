import { useCallback, useEffect, useRef, useState } from "react";
import { TOUR_CHAPTERS, type ChapterAction } from "./chapters";
import { SpiritRealmEngine } from "./engine/activeInference";
import type {
  HighlightTerm,
  RealmParams,
  RealmSnapshot,
  TransparencyLayer,
} from "./engine/types";
import { RealmCanvas, type SelectedEntity } from "./components/RealmCanvas";
import { TourSidebar } from "./components/TourSidebar";
import { NodeInspector } from "./components/NodeInspector";
import { TimelineDock } from "./components/TimelineDock";
import { VisualKey } from "./components/VisualKey";

const XRAY_LAYERS: Array<{ id: TransparencyLayer; label: string; tip: string }> = [
  { id: 0, label: "0 Surface", tip: "Clean emergent dynamics" },
  { id: 1, label: "1 Forces", tip: "Live kinetic & belief gradient arrows (−∂F/∂x)" },
  { id: 2, label: "2 Errors", tip: "Precision × Surprise pipes (ξ = Π|ε|) & Predictive Silence" },
  { id: 3, label: "3 Landscape", tip: "Real-time Free-Energy Bowls F(b), F(s) & Membrane Phase Line" },
];

export default function App() {
  const [mode, setMode] = useState<"tour" | "sandbox">("tour");
  const [chapterIdx, setChapterIdx] = useState(0);
  const [params, setParams] = useState<RealmParams>(() => ({ ...TOUR_CHAPTERS[0].params }));
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [scrubIndex, setScrubIndex] = useState<number | null>(null);
  const [selected, setSelected] = useState<SelectedEntity>(null);
  const [layer, setLayer] = useState<TransparencyLayer>(0);
  const [highlightTerm, setHighlightTerm] = useState<HighlightTerm>(null);
  const [keyOpen, setKeyOpen] = useState(false);

  const engineRef = useRef<SpiritRealmEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new SpiritRealmEngine(TOUR_CHAPTERS[0].params, 42);
  }

  const [snapshot, setSnapshot] = useState<RealmSnapshot>(() => engineRef.current!.snapshot());
  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  const scrubRef = useRef(scrubIndex);

  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useEffect(() => {
    scrubRef.current = scrubIndex;
  }, [scrubIndex]);

  // Real-time 60fps Active Inference physics loop
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();

    const frame = (now: number) => {
      const elapsed = Math.min(0.04, (now - lastTs) / 1000);
      lastTs = now;
      const eng = engineRef.current;

      if (eng && playingRef.current && scrubRef.current === null) {
        eng.step(elapsed * speedRef.current);
        setSnapshot(eng.snapshot());
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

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

  const loadChapter = useCallback((idx: number) => {
    const clamped = Math.max(0, Math.min(TOUR_CHAPTERS.length - 1, idx));
    const ch = TOUR_CHAPTERS[clamped];
    const nextParams = { ...ch.params };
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
      handlePatchParams(action.patch, Boolean(action.reset));
    },
    [handlePatchParams],
  );

  const handleMoveBeacon = useCallback((x: number, y: number) => {
    setParams((prev) => {
      if (!prev.beaconActive) return prev;
      const next = { ...prev, beaconX: x, beaconY: y };
      engineRef.current?.setParams({ beaconX: x, beaconY: y });
      return next;
    });
  }, []);

  const handleStepOnce = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    setPlaying(false);
    setScrubIndex(null);
    eng.step((1 / 60) * 3);
    setSnapshot(eng.snapshot());
  }, []);

  const handleReset = useCallback(() => {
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
  const displayedSnapshot =
    scrubIndex !== null && eng.history[scrubIndex] ? eng.history[scrubIndex] : snapshot;
  const w = displayedSnapshot.whole;

  return (
    <div className="sr-app">
      {/* Full-viewport live Active Inference canvas */}
      <RealmCanvas
        snapshot={displayedSnapshot}
        params={params}
        selected={selected}
        hasRightPanel={selected !== null || keyOpen}
        layer={layer}
        highlightTerm={highlightTerm}
        onSelect={setSelected}
        onMoveBeacon={handleMoveBeacon}
      />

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
              Free Sandbox
            </button>
          </nav>
        </div>

        {/* 4-Layer Incremental Transparency Ladder */}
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

        <div className="sr-hud-metrics">
          <div className="sr-hud-pill" title="Local bundle alignment minus internal PIMO strain">
            <span>Coherence</span>
            <strong className="mint">{Math.round(w.coherence * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Global belief uniformity across all 24 agents">
            <span>Consensus</span>
            <strong className="coral">{Math.round(w.consensusLevel * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Degree of collapse into a rigid top-down tree">
            <span>Hierarchy</span>
            <strong className="amber">{Math.round(w.hierarchyIndex * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Mean variational free energy / internal tension">
            <span>Strain F</span>
            <strong>{w.meanFreeEnergy.toFixed(2)}</strong>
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

      {/* Left floating tour / sandbox panel */}
      <TourSidebar
        mode={mode}
        chapterIdx={chapterIdx}
        params={params}
        onSelectChapter={loadChapter}
        onChapterAction={handleChapterAction}
        onChangeParams={(p) => handlePatchParams(p, false)}
        onEnterSandbox={() => setMode("sandbox")}
      />

      {/* Right floating node & X-Ray inspector */}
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

      {/* Visual Key Popover */}
      <VisualKey open={keyOpen} onClose={() => setKeyOpen(false)} />

      {/* Bottom Timeline Dock */}
      <TimelineDock
        playing={playing}
        speed={speed}
        simTime={displayedSnapshot.t}
        historyLen={eng.history.length}
        scrubIndex={scrubIndex}
        events={eng.events}
        onTogglePlay={handleTogglePlay}
        onStep={handleStepOnce}
        onReset={handleReset}
        onSpeed={setSpeed}
        onScrub={handleScrub}
      />
    </div>
  );
}
