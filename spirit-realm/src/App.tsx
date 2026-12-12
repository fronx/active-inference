import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_LEVEL2_PARAMS,
  Level2SoupEngine,
  type Level2Snapshot,
  type Level2WorldParams,
} from "./engine/level2Engine";
import { Level2Canvas } from "./components/Level2Canvas";
import { Level2Inspector } from "./components/Level2Inspector";
import { Level2Sidebar } from "./components/Level2Sidebar";
import { LabShell } from "./lab/LabShell";
import { SpiritRealmView } from "./levels/SpiritRealmView";
import { TimelineDock } from "./ui/TimelineDock";

const BASE_TIME_SCALE = 0.5;

export type SimLevel = "spirit" | "1c" | "2";

function resolveInitialLevel(): SimLevel {
  if (typeof window === "undefined") return "spirit";
  const raw = new URLSearchParams(window.location.search).get("level")?.toLowerCase();
  if (raw === "spirit" || raw === "1" || raw === "1a") return "spirit";
  if (raw === "1c") return "1c";
  if (raw === "2") return "2";
  return "spirit";
}

export default function App() {
  const [level, setLevel] = useState<SimLevel>(resolveInitialLevel);
  const [l2Params, setL2Params] = useState<Level2WorldParams>(() => ({
    ...DEFAULT_LEVEL2_PARAMS,
  }));
  const [selectedCollectiveId, setSelectedCollectiveId] = useState<number | null>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const l2SeedRef = useRef(73);
  const l2WarmedRef = useRef(false);

  const [l2Engine] = useState<Level2SoupEngine>(
    () => new Level2SoupEngine(DEFAULT_LEVEL2_PARAMS, 73),
  );

  const [l2Snapshot, setL2Snapshot] = useState<Level2Snapshot>(() => l2Engine.snapshot());

  const levelRef = useRef<SimLevel>(level);
  const playingRef = useRef(playing);
  const speedRef = useRef(speed);
  const l2DrawRef = useRef<((snap: Level2Snapshot) => void) | null>(null);

  const registerL2Draw = useCallback((fn: (snap: Level2Snapshot) => void) => {
    l2DrawRef.current = fn;
  }, []);

  useEffect(() => {
    levelRef.current = level;
  }, [level]);
  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    speedRef.current = speed;
  }, [speed]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (levelRef.current === "2") {
        setSelectedCollectiveId(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // 60fps Canvas loop + ~11Hz React UI commit for Level 2.
  // Spirit Realm and 1c Lab own their own dedicated RAF loops.
  useEffect(() => {
    if (!playing || level !== "2") return;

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
      if (playingRef.current && levelRef.current === "2") {
        l2Engine.step(dtSim * 1.5);
        const snap2 = l2Engine.snapshot();
        l2DrawRef.current?.(snap2);
        if (now - lastUiTs >= 90) {
          lastUiTs = now;
          setL2Snapshot(snap2);
        }
      }
      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, level, l2Engine]);

  const handleSwitchLevel = useCallback(
    (nextLevel: SimLevel) => {
      if (nextLevel === "2" && !l2WarmedRef.current) {
        l2WarmedRef.current = true;
        for (let k = 0; k < 100; k++) l2Engine.step(0.04);
        const snap2 = l2Engine.snapshot();
        setL2Snapshot(snap2);
        if (snap2.collectives.length > 0) {
          setSelectedCollectiveId(snap2.collectives[0].id);
        }
      }
      setLevel(nextLevel);
    },
    [l2Engine],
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
    if (levelRef.current !== "2") return;
    setPlaying(false);
    l2Engine.step(0.06);
    const snap2 = l2Engine.snapshot();
    setL2Snapshot(snap2);
    l2DrawRef.current?.(snap2);
  }, [l2Engine]);

  const handleReset = useCallback(() => {
    if (levelRef.current !== "2") return;
    l2Engine.reset(l2Engine.params, l2SeedRef.current);
    const snap2 = l2Engine.snapshot();
    setL2Snapshot(snap2);
    setSelectedCollectiveId(null);
    l2DrawRef.current?.(snap2);
    setPlaying(true);
  }, [l2Engine]);

  const renderLevelSwitch = (className: string) => (
    <div className={className} role="tablist" aria-label="Simulation level">
      <button
        type="button"
        role="tab"
        aria-selected={level === "spirit"}
        className={level === "spirit" ? "active" : ""}
        onClick={() => handleSwitchLevel("spirit")}
        title="Spirit Realm: didactic Level 1c world with interactive presets, loop tour, and shared controls"
      >
        Spirit Realm
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={level === "1c"}
        className={level === "1c" ? "active" : ""}
        onClick={() => handleSwitchLevel("1c")}
        title="Level 1c Lab: internal parameter workbench & equation diagnostics on aif-ts"
      >
        1c · Lab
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
  );

  if (level === "spirit") {
    return <SpiritRealmView headerNav={renderLevelSwitch("sr-level-switch")} />;
  }

  if (level === "1c") {
    return (
      <div className="sr-app">
        <LabShell headerNav={renderLevelSwitch("lab-segmented")} />
      </div>
    );
  }

  return (
    <div className="sr-app">
      <Level2Canvas
        snapshot={l2Snapshot}
        selectedCollectiveId={selectedCollectiveId}
        leftInsetPx={344}
        rightInsetPx={288}
        onSelectCollective={setSelectedCollectiveId}
        registerDraw={registerL2Draw}
      />

      <header className="sr-topbar">
        <div className="sr-brand-group">
          <div className="sr-brand">
            <span className="sr-logo-orb" />
            <h1>Spirit Realm</h1>
          </div>
          {renderLevelSwitch("sr-level-switch")}
        </div>

        <TimelineDock
          playing={playing}
          speed={speed}
          simTime={l2Snapshot.t}
          onTogglePlay={() => setPlaying((p) => !p)}
          onStep={handleStepOnce}
          onReset={handleReset}
          onSpeed={setSpeed}
        />
      </header>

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
    </div>
  );
}
