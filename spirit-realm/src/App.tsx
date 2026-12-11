import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_FIELD_PARAMS,
  UnifiedFieldEngine,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
  type TransparencyLayer,
} from "./engine/fieldEngine";
import { FieldCanvas } from "./components/FieldCanvas";
import { LearnPanel, type FieldTransitionRequest } from "./components/LearnPanel";
import { LabSidebar } from "./components/LabSidebar";
import { MindInspector } from "./components/MindInspector";
import { TimelineDock } from "./components/TimelineDock";
import { VisualKey } from "./components/VisualKey";

interface ActiveGlide {
  label: string;
  start: FieldParams;
  target: FieldParams;
  elapsed: number;
  duration: number;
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
  "apostateDrive",
  "beaconRadius",
];

function smoothstep(x: number): number {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

const XRAY_LAYERS: Array<{ id: TransparencyLayer; label: string; tip: string }> = [
  { id: 0, label: "0 Surface", tip: "Clean living emergent dynamics" },
  { id: 1, label: "1 Forces", tip: "Live kinetic & belief gradient arrows (−∂F/∂x)" },
  { id: 2, label: "2 Errors", tip: "Precision-weighted error pipes (ξ = Π‖ε‖) & Predictive Silence" },
  { id: 3, label: "3 Landscape", tip: "Live 2D Belief Compass, Free-Energy Bowls & G(π) Policies" },
];

export default function App() {
  const [mode, setMode] = useState<"learn" | "lab">("learn");
  const [params, setParams] = useState<FieldParams>(() => ({ ...DEFAULT_FIELD_PARAMS }));
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [activePreset, setActivePreset] = useState<string | null>("flock");
  const [activeMorphLabel, setActiveMorphLabel] = useState<string | null>(null);
  const [layer, setLayer] = useState<TransparencyLayer>(0);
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
  const glideRef = useRef<ActiveGlide | null>(null);
  const canvasDrawRef = useRef<((snap: FieldSnapshot, p: FieldParams) => void) | null>(null);

  const registerCanvasDraw = useCallback(
    (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => {
      canvasDrawRef.current = fn;
    },
    [],
  );

  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);
  useEffect(() => {
    paramsRef.current = params;
  }, [params]);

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

        if (g) {
          g.elapsed += dtSim;
          const u = Math.min(1, g.elapsed / g.duration);
          const s = smoothstep(u);
          const nextP: FieldParams = { ...paramsRef.current };
          for (const key of SMOOTH_KEYS) {
            const aVal = g.start[key] as number;
            const bVal = g.target[key] as number;
            (nextP as unknown as Record<string, number>)[key] = aVal + (bVal - aVal) * s;
          }
          nextP.beaconActive = g.target.beaconActive;
          nextP.beaconMode = g.target.beaconMode;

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
          } else if (g.target.beaconActive && g.target.beaconMode !== "predator") {
            nextP.beaconX = g.start.beaconX + (g.target.beaconX - g.start.beaconX) * s;
            nextP.beaconY = g.start.beaconY + (g.target.beaconY - g.start.beaconY) * s;
          }

          eng.setParams(nextP);
          paramsRef.current = nextP;
          morphed = nextP;
          if (u >= 1) {
            const selTarget = g.targetAgentId;
            glideRef.current = null;
            setActiveMorphLabel(null);
            setParams(nextP);
            if (selTarget !== undefined) setSelectedId(selTarget);
          }
        }

        eng.step(dtSim);
        canvasDrawRef.current?.(eng.liveView(), paramsRef.current);

        if (now - lastUiTs >= 84) {
          lastUiTs = now;
          if (morphed) setParams(morphed);
          setSnapshot(eng.snapshot());
        }
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing]);

  const handleChangeParams = useCallback((patch: Partial<FieldParams>, reset = false) => {
    glideRef.current = null;
    setActiveMorphLabel(null);
    setParams((prev) => {
      const next = { ...prev, ...patch };
      paramsRef.current = next;
      const eng = engineRef.current;
      if (eng) {
        if (reset) {
          eng.reset(next, seedRef.current);
          setSelectedId(null);
        } else {
          eng.setParams(patch);
        }
        setSnapshot(eng.snapshot());
        canvasDrawRef.current?.(eng.liveView(), next);
      }
      return next;
    });
    setPlaying(true);
  }, []);

  const handleTransitionTo = useCallback((req: FieldTransitionRequest) => {
    const eng = engineRef.current;
    if (!eng) return;
    const cur = { ...paramsRef.current };
    const liveBeacon = eng.liveView().beacon;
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

    glideRef.current = {
      label: req.label,
      start,
      target,
      elapsed: 0,
      duration: req.duration ?? 2.4,
      trackBeacon: req.trackBeacon,
    };
    setActivePreset(req.id);
    setActiveMorphLabel(req.label);
    if (!req.trackBeacon) setSelectedId(null);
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
    if (focalId !== null) setSelectedId(focalId);
    setSnapshot(eng.snapshot());
    canvasDrawRef.current?.(eng.liveView(), paramsRef.current);
    setPlaying(true);
  }, []);

  const handleMoveBeacon = useCallback((x: number, y: number) => {
    const eng = engineRef.current;
    if (!eng || !paramsRef.current.beaconActive) return;
    glideRef.current = null;
    setActiveMorphLabel(null);
    paramsRef.current = { ...paramsRef.current, beaconX: x, beaconY: y };
    eng.setBeaconDragged(true, x, y);
    canvasDrawRef.current?.(eng.liveView(), paramsRef.current);
  }, []);

  const handleDragBeaconState = useCallback((dragging: boolean) => {
    engineRef.current?.setBeaconDragged(dragging);
  }, []);

  const handleChangeLayer = useCallback((nextLayer: TransparencyLayer) => {
    setLayer(nextLayer);
    if (nextLayer >= 1) {
      setKeyOpen(false);
      setSelectedId((prev) => {
        if (prev !== null) return prev;
        const eng = engineRef.current;
        if (!eng) return 0;
        const best = [...eng.agents]
          .filter((a) => a.alive)
          .sort(
            (a, b) =>
              b.maskGap * 4 + b.decomp.xiWorld + b.authority * 3 -
              (a.maskGap * 4 + a.decomp.xiWorld + a.authority * 3),
          )[0];
        return best ? best.id : 0;
      });
    }
  }, []);

  const handleTogglePlanning = useCallback(() => {
    const nextOn = !paramsRef.current.enablePlanning;
    handleChangeParams({ enablePlanning: nextOn }, false);
    if (nextOn) {
      setSelectedId((prev) => prev ?? (engineRef.current?.metrics.apexId ?? 0));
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
    canvasDrawRef.current?.(eng.liveView(), paramsRef.current);
  }, []);

  const handleReset = useCallback(() => {
    const eng = engineRef.current;
    if (!eng) return;
    glideRef.current = null;
    setActiveMorphLabel(null);
    eng.reset(paramsRef.current, seedRef.current);
    setSelectedId(null);
    setSnapshot(eng.snapshot());
    canvasDrawRef.current?.(eng.liveView(), paramsRef.current);
    setPlaying(true);
  }, []);

  const handleReshuffleSeed = useCallback(() => {
    seedRef.current += 59;
    handleReset();
  }, [handleReset]);

  const eng = engineRef.current!;
  const m = snapshot.metrics;

  return (
    <div className="sr-app">
      {/* ONE Unified 60fps 2D-Vector Active Inference Canvas */}
      <FieldCanvas
        snapshot={snapshot}
        params={params}
        selectedId={selectedId}
        layer={layer}
        hasRightPanel={selectedId !== null || keyOpen}
        hasWideLeftPanel={mode === "learn"}
        onSelect={setSelectedId}
        onMoveBeacon={handleMoveBeacon}
        onDragBeaconState={handleDragBeaconState}
        registerDraw={registerCanvasDraw}
      />

      {/* Clean Unified Top HUD */}
      <header className="sr-topbar">
        <div className="sr-brand">
          <span className="sr-logo-orb" />
          <h1>Spirit Realm</h1>
          <nav className="sr-mode-switch" aria-label="Workspace mode">
            <button
              type="button"
              className={mode === "learn" ? "active" : ""}
              onClick={() => setMode("learn")}
              title="Start with living applications, then build the math one ingredient at a time"
            >
              Learn AIF
            </button>
            <button
              type="button"
              className={mode === "lab" ? "active" : ""}
              onClick={() => setMode("lab")}
              title="Full interactive lab: all 5 continuous laws, 5 catalyst events, X-Ray & G(π)"
            >
              Full Lab
            </button>
          </nav>
        </div>

        {/* Center X-Ray Transparency Ladder + Multi-Step G(pi) Toggle */}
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
                  : "Living minds surviving predator strikes"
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
          {m.apostateCount > 0 && (
            <div className="sr-hud-pill" title="Endogenous Apostates (PIMO → POMO → Counter-Predator)">
              <span>Apostates</span>
              <strong className="orange">{m.apostateCount}</strong>
            </div>
          )}
          <div className="sr-hud-pill" title="Local coherence inside trusted neighborhoods">
            <span>Coherence</span>
            <strong className="mint">{Math.round(m.localCoherence * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Global belief uniformity across all minds">
            <span>Consensus</span>
            <strong className="coral">{Math.round(m.globalConsensus * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Emergent directed asymmetry & authority concentration">
            <span>Hierarchy</span>
            <strong className="amber">{Math.round(m.hierarchyAsymmetry * 100)}%</strong>
          </div>
          <div className="sr-hud-pill" title="Emergent clusters (Bundles in 2D Millipus, Camps in 1D Tribes)">
            <span>Clusters</span>
            <strong>{m.clusterCount}</strong>
          </div>
          <div className="sr-hud-pill" title="Spontaneous PIMO minds (inner belief ≠ outer mask)">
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

      {/* Left Panel: Learn AIF (Applications -> Building Blocks) OR Full Lab */}
      {mode === "learn" ? (
        <LearnPanel
          params={params}
          snapshot={snapshot}
          W={eng.W}
          selectedId={selectedId}
          activeMorphLabel={activeMorphLabel}
          onSelectAgent={setSelectedId}
          onTransitionTo={handleTransitionTo}
          onChangeParams={handleChangeParams}
          onTriggerEvent={handleTriggerEvent}
          onOpenLab={() => setMode("lab")}
          onResetFreshSeed={handleReshuffleSeed}
        />
      ) : (
        <LabSidebar
          params={params}
          snapshot={snapshot}
          activePreset={activePreset}
          onSelectPreset={setActivePreset}
          onChangeParams={handleChangeParams}
          onTransitionTo={handleTransitionTo}
          onTriggerEvent={handleTriggerEvent}
          onHealAll={handleHealAll}
        />
      )}

      {/* Right Mind & X-Ray Inspector */}
      <MindInspector
        selectedId={selectedId}
        snapshot={snapshot}
        params={params}
        W={eng.W}
        layer={layer}
        onChangeLayer={handleChangeLayer}
        onClose={() => setSelectedId(null)}
        onSelect={setSelectedId}
      />

      {/* Unified Color & State Key */}
      <VisualKey open={keyOpen} onClose={() => setKeyOpen(false)} />

      {/* Bottom Live Timeline & Event Trail Dock */}
      <TimelineDock
        playing={playing}
        speed={speed}
        simTime={snapshot.t}
        events={eng.events}
        onTogglePlay={() => setPlaying((p) => !p)}
        onStep={handleStepOnce}
        onReset={handleReset}
        onSpeed={setSpeed}
      />
    </div>
  );
}
