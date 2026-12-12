/**
 * Standalone Stage-A Active Inference Interactive Lab Page (`LabShell`).
 *
 * Combines:
 * - `SchemaSidebar` (declarative `ParameterSchema`, presets, `commCut`, transport selector)
 * - `WorldCanvas` (adaptive Canvas 2D <= 300 vs WebGL2 Instanced > 300 with zoom/pan/hit-test)
 * - `ProvenanceInspector` (live `T0`/`T1`/`T2`/`T3` provenance badges, per-term `evalTermBreakdown()`,
 *   one-click term ablation toggles, and live FD gradient verification)
 * - Live FPS / N / active renderer / transport HUD bar
 *
 * Strictly Layer 3: ZERO physics math, ZERO Euler/Kalman loops, ZERO `../engine/*` imports.
 * Ready to mount directly as a tab in `spirit-realm/src/App.tsx`.
 */

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import type {
  ProvenanceSummary,
  SessionTransportKind,
  SimulationSession,
  UiTermBreakdown,
  WorldFrame,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import { BinaryReplaySession } from "../../../packages/aif-ts/src/runtime/replaySession.js";
import type { GradientVerificationReport } from "../../../packages/aif-ts/src/workbench/verifyGradients.js";
import {
  InBrowserSession,
  type InBrowserLabParams,
} from "./InBrowserSession.js";
import { ProvenanceInspector } from "./ProvenanceInspector.js";
import {
  SchemaSidebar,
  type LabTransportChoice,
} from "./SchemaSidebar.js";
import { WebSocketPythonSession } from "./WebSocketPythonSession.js";
import {
  WorldCanvas,
  type RenderBackendMode,
  type RenderBackendPreference,
  type WorldCanvasHandle,
} from "./WorldCanvas.js";
import "./lab.css";

export interface LabShellProps {
  readonly initialTransport?: LabTransportChoice;
  readonly initialWsUrl?: string;
  readonly initialReplayBuffer?: ArrayBuffer | null;
  readonly initialParams?: Partial<InBrowserLabParams>;
  readonly initialPresetId?: string | null;
  /** Optional navigation slot (e.g. Spirit Realm level switcher tabs) rendered inside the top bar. */
  readonly headerNav?: ReactNode;
}

type AnyLabSession = SimulationSession<Record<string, unknown>, WorldFrame>;

export function LabShell({
  initialTransport = "in-browser-ts",
  initialWsUrl = "ws://127.0.0.1:8765/sim",
  initialReplayBuffer = null,
  initialParams,
  initialPresetId,
  headerNav,
}: LabShellProps) {
  const [transport, setTransport] = useState<LabTransportChoice>(initialTransport);
  const [wsUrl, setWsUrl] = useState<string>(initialWsUrl);
  const [paused, setPaused] = useState<boolean>(false);
  const [selectedAgentId, setSelectedAgentId] = useState<number | null>(0);
  const [activePresetId, setActivePresetId] = useState<string | null>(() =>
    initialPresetId !== undefined ? initialPresetId : initialParams ? null : "craft_pockets",
  );
  const [backendPreference, setBackendPreference] = useState<RenderBackendPreference>("auto");
  const [activeBackend, setActiveBackend] = useState<RenderBackendMode>("canvas2d");

  // Visual overlay toggles
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [showEdges, setShowEdges] = useState<boolean>(true);
  const [showForces, setShowForces] = useState<boolean>(true);
  const [showBeliefMini, setShowBeliefMini] = useState<boolean>(true);

  // Active session references
  const inBrowserRef = useRef<InBrowserSession | null>(null);
  const wsSessionRef = useRef<WebSocketPythonSession | null>(null);
  const replaySessionRef = useRef<BinaryReplaySession | null>(null);
  const sessionRef = useRef<AnyLabSession | null>(null);
  const canvasHandleRef = useRef<WorldCanvasHandle | null>(null);

  if (!inBrowserRef.current) {
    inBrowserRef.current = new InBrowserSession({ initialParams });
  }
  if (!sessionRef.current) {
    sessionRef.current = inBrowserRef.current as unknown as AnyLabSession;
  }

  // Synchronized React HUD snapshots (~10 Hz during live stepping + instant on user action)
  const [frame, setFrame] = useState<WorldFrame>(() => sessionRef.current!.getFrame());
  const [params, setParams] = useState<Readonly<Record<string, unknown>>>(() =>
    sessionRef.current!.getParams(),
  );
  const [provenance, setProvenance] = useState<ProvenanceSummary>(() =>
    sessionRef.current!.getProvenance(),
  );
  const [breakdown, setBreakdown] = useState<UiTermBreakdown | null>(() =>
    sessionRef.current!.getTermBreakdown(0),
  );
  const [gradReport, setGradReport] = useState<GradientVerificationReport | null>(null);
  const [wsStatus, setWsStatus] = useState<string>("idle");
  const [fps, setFps] = useState<number>(60);
  const [replayInfo, setReplayInfo] = useState<string | null>(null);

  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const selectedRef = useRef(selectedAgentId);
  selectedRef.current = selectedAgentId;

  const commitSnapshot = useCallback((targetIdOverride?: number | null) => {
    const sess = sessionRef.current;
    if (!sess) return;
    const tid = targetIdOverride !== undefined ? targetIdOverride : selectedRef.current;
    const nextFrame = sess.getFrame();
    const nextBreakdown = sess.getTermBreakdown(tid);
    setFrame(nextFrame);
    setParams(sess.getParams());
    setProvenance(sess.getProvenance());
    setBreakdown(nextBreakdown);
    if (wsSessionRef.current && sess === (wsSessionRef.current as unknown as AnyLabSession)) {
      setWsStatus(wsSessionRef.current.getStatus());
      const wsGrad = wsSessionRef.current.getLatestGradReport();
      if (wsGrad) setGradReport(wsGrad);
    }
    canvasHandleRef.current?.drawFrame(nextFrame, nextBreakdown);
  }, []);

  // Switch active transport cleanly
  const activateTransport = useCallback(
    (next: LabTransportChoice, replayBuffer?: ArrayBuffer, label?: string) => {
      setTransport(next);
      setGradReport(null);

      if (next === "in-browser-ts") {
        wsSessionRef.current?.disconnect();
        if (!inBrowserRef.current) {
          inBrowserRef.current = new InBrowserSession({ initialParams });
        }
        sessionRef.current = inBrowserRef.current as unknown as AnyLabSession;
        commitSnapshot();
        return;
      }

      if (next === "ws-python-lab") {
        wsSessionRef.current?.dispose();
        const wsSess = new WebSocketPythonSession({
          wsUrl,
          autoConnect: true,
          onUpdate: () => {
            if (sessionRef.current === (wsSess as unknown as AnyLabSession)) {
              commitSnapshot();
            }
          },
        });
        wsSessionRef.current = wsSess;
        sessionRef.current = wsSess as unknown as AnyLabSession;
        setWsStatus(wsSess.getStatus());
        commitSnapshot();
        return;
      }

      // Static .bin replay mode
      wsSessionRef.current?.disconnect();
      let buf = replayBuffer ?? initialReplayBuffer;
      if (!buf) {
        const recorder = inBrowserRef.current ?? new InBrowserSession({ initialParams });
        buf = recorder.recordReplayBuffer(40, 0.03);
        setReplayInfo("Local demo (40 frames)");
      } else if (label) {
        setReplayInfo(label);
      }
      const replaySess = new BinaryReplaySession(buf, { fps: 30, loop: true });
      replaySessionRef.current = replaySess;
      sessionRef.current = replaySess as unknown as AnyLabSession;
      commitSnapshot();
    },
    [commitSnapshot, initialParams, initialReplayBuffer, wsUrl],
  );

  // Initialize non-default transport if requested by props
  useEffect(() => {
    if (initialTransport !== "in-browser-ts") {
      activateTransport(initialTransport, initialReplayBuffer ?? undefined);
    }
    return () => {
      wsSessionRef.current?.dispose();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Single 60 FPS imperative RAF loop with ~10 Hz React HUD/Inspector commits
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();
    let lastUiCommit = lastTs;
    let fpsAccum = 0;
    let fpsFrames = 0;

    const tick = (now: number) => {
      const rawDt = (now - lastTs) / 1000;
      lastTs = now;
      const dt = Math.min(0.05, Math.max(0.001, rawDt));

      fpsAccum += rawDt;
      fpsFrames += 1;
      if (fpsAccum >= 0.5) {
        setFps(Math.round(fpsFrames / fpsAccum));
        fpsAccum = 0;
        fpsFrames = 0;
      }

      const sess = sessionRef.current;
      if (sess && !pausedRef.current) {
        sess.step(dt);
        const liveFrame = sess.getFrame();
        canvasHandleRef.current?.drawFrame(liveFrame);

        if (now - lastUiCommit >= 100) {
          lastUiCommit = now;
          const nextBreakdown = sess.getTermBreakdown(selectedRef.current);
          setFrame(liveFrame);
          setParams(sess.getParams());
          setProvenance(sess.getProvenance());
          setBreakdown(nextBreakdown);
        }
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const handleChangeParam = useCallback(
    (patch: Partial<Record<string, unknown>>) => {
      sessionRef.current?.setParams(patch);
      setActivePresetId(null);
      setGradReport(null);
      commitSnapshot();
    },
    [commitSnapshot],
  );

  const handleApplyPreset = useCallback(
    (presetId: string) => {
      sessionRef.current?.applyPreset(presetId);
      setActivePresetId(presetId);
      setGradReport(null);
      setSelectedAgentId(0);
      canvasHandleRef.current?.resetCamera();
      commitSnapshot(0);
    },
    [commitSnapshot],
  );

  const handleSetCommCut = useCallback(
    (cut: boolean) => {
      sessionRef.current?.setCommCut?.(cut);
      setGradReport(null);
      commitSnapshot();
    },
    [commitSnapshot],
  );

  const handleToggleTerm = useCallback(
    (termId: string, enabled: boolean) => {
      sessionRef.current?.setTermEnabled(termId, enabled);
      setGradReport(null);
      commitSnapshot();
    },
    [commitSnapshot],
  );

  const handleSelectAgent = useCallback(
    (agentId: number | null) => {
      setSelectedAgentId(agentId);
      commitSnapshot(agentId);
    },
    [commitSnapshot],
  );

  const handleVerifyGradients = useCallback(() => {
    const sess = sessionRef.current;
    if (!sess) return;
    if (sess.verifyLiveGradients) {
      const report = sess.verifyLiveGradients(selectedRef.current ?? 0);
      setGradReport(report);
    } else if (wsSessionRef.current && sess === (wsSessionRef.current as unknown as AnyLabSession)) {
      wsSessionRef.current.requestVerifyGradients(selectedRef.current ?? 0);
    }
  }, []);

  const handleStepOnce = useCallback(() => {
    const sess = sessionRef.current;
    if (!sess) return;
    if (wsSessionRef.current && sess === (wsSessionRef.current as unknown as AnyLabSession)) {
      wsSessionRef.current.requestStep(1, 0.03);
    } else {
      sess.step(0.03);
    }
    commitSnapshot();
  }, [commitSnapshot]);

  const handleReset = useCallback(() => {
    sessionRef.current?.reset();
    setGradReport(null);
    commitSnapshot();
  }, [commitSnapshot]);

  const handleReconnectWs = useCallback(() => {
    if (wsSessionRef.current) {
      wsSessionRef.current.connect(wsUrl);
      setWsStatus(wsSessionRef.current.getStatus());
    } else {
      activateTransport("ws-python-lab");
    }
  }, [activateTransport, wsUrl]);

  const handleLoadReplayBytes = useCallback(
    (bytes: ArrayBuffer, fileName: string) => {
      activateTransport("static-bin-replay", bytes, fileName);
    },
    [activateTransport],
  );

  const handleGenerateDemoReplay = useCallback(() => {
    const recorder = inBrowserRef.current ?? new InBrowserSession({ initialParams });
    const buf = recorder.recordReplayBuffer(40, 0.03);
    activateTransport("static-bin-replay", buf, "Recorded demo (40 frames)");
  }, [activateTransport, initialParams]);

  const activeSession = sessionRef.current!;
  const activeTransport: SessionTransportKind = activeSession.transport ?? transport;
  const agentCount = frame.soa?.count ?? frame.agents.length;
  const isReplay = activeTransport === "static-bin-replay";
  const replaySess = isReplay ? replaySessionRef.current : null;

  return (
    <div className="lab-shell" data-transport={activeTransport}>
      {/* Top HUD Bar */}
      <header className="lab-topbar lab-surface">
        <div className="lab-brand">
          <span className="lab-orb" />
          <span className="lab-title">Spirit Realm · Level 1c Lab</span>
          <span className="lab-badge">{activeSession.spec.levelBadge}</span>
          {headerNav}
        </div>

        <div className="lab-hud-metrics">
          <span className="lab-stat-pill">
            N <strong>{agentCount.toLocaleString()}</strong>
          </span>
          <span className="lab-stat-pill">
            <strong>{fps}</strong> FPS
          </span>
          <span className="lab-stat-pill">
            t=<strong>{frame.t.toFixed(2)}s</strong>
          </span>
          <span className={`lab-stat-pill ${activeBackend}`}>
            {activeBackend === "webgl2" ? "WebGL2 Instanced" : "Canvas 2D"}
          </span>
          {provenance.commCutActive && (
            <span className="lab-stat-pill commcut">commCut ACTIVE</span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <div className="lab-segmented" title="Renderer Backend">
            {(["auto", "canvas2d", "webgl2"] as const).map((pref) => (
              <button
                key={pref}
                type="button"
                className={backendPreference === pref ? "active" : ""}
                onClick={() => setBackendPreference(pref)}
              >
                {pref === "auto" ? "Auto" : pref === "canvas2d" ? "2D" : "GL2"}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={`lab-btn ${paused ? "success" : "primary"}`}
            onClick={() => {
              const next = !paused;
              setPaused(next);
              if (wsSessionRef.current && activeTransport === "ws-python-lab") {
                wsSessionRef.current.setPaused(next);
              }
            }}
          >
            {paused ? "Resume" : "Pause"}
          </button>
          <button type="button" className="lab-btn" onClick={handleStepOnce}>
            Step
          </button>
          <button type="button" className="lab-btn" onClick={handleReset}>
            Reset
          </button>
        </div>
      </header>

      {/* Adaptive WorldCanvas (Canvas 2D <= 300 vs WebGL2 Instanced > 300) */}
      <WorldCanvas
        frame={frame}
        breakdown={breakdown}
        selectedAgentId={selectedAgentId}
        onSelectAgent={handleSelectAgent}
        backendPreference={backendPreference}
        onBackendChange={setActiveBackend}
        showGrid={showGrid}
        showEdges={showEdges}
        showForces={showForces}
        showBeliefMini={showBeliefMini}
        handleRef={canvasHandleRef}
      />

      {/* Left SchemaSidebar */}
      <SchemaSidebar
        modelLabel={activeSession.spec.label}
        schema={activeSession.spec.parameters}
        params={params}
        presets={activeSession.spec.presets}
        activePresetId={activePresetId}
        hasCommCut={provenance.hasCommCut}
        commCutActive={provenance.commCutActive}
        transport={activeTransport}
        wsUrl={wsUrl}
        wsStatus={wsStatus}
        onChangeParam={handleChangeParam}
        onApplyPreset={handleApplyPreset}
        onSetCommCut={handleSetCommCut}
        onSelectTransport={(t) => activateTransport(t)}
        onChangeWsUrl={setWsUrl}
        onReconnectWs={handleReconnectWs}
        onLoadReplayBytes={handleLoadReplayBytes}
        onGenerateDemoReplay={handleGenerateDemoReplay}
      />

      {/* Right ProvenanceInspector */}
      <ProvenanceInspector
        provenance={provenance}
        breakdown={breakdown}
        soa={frame.soa ?? null}
        selectedAgentId={selectedAgentId}
        gradReport={gradReport}
        readOnly={isReplay}
        onToggleTerm={handleToggleTerm}
        onSetCommCut={handleSetCommCut}
        onVerifyGradients={
          activeSession.verifyLiveGradients || activeTransport === "ws-python-lab"
            ? handleVerifyGradients
            : undefined
        }
        onClearSelection={() => handleSelectAgent(null)}
      />

      {/* Bottom Camera & Layer Dock */}
      <div className="lab-bottom-dock lab-surface">
        <button
          type="button"
          className={`lab-chip${showGrid ? " active" : ""}`}
          onClick={() => setShowGrid((v) => !v)}
        >
          Grid
        </button>
        <button
          type="button"
          className={`lab-chip${showEdges ? " active" : ""}`}
          onClick={() => setShowEdges((v) => !v)}
        >
          Edges
        </button>
        <button
          type="button"
          className={`lab-chip${showForces ? " active" : ""}`}
          onClick={() => setShowForces((v) => !v)}
        >
          Forces
        </button>
        <button
          type="button"
          className={`lab-chip${showBeliefMini ? " active" : ""}`}
          onClick={() => setShowBeliefMini((v) => !v)}
        >
          Belief PiP
        </button>
        <button
          type="button"
          className="lab-chip"
          onClick={() => canvasHandleRef.current?.resetCamera()}
        >
          Reset View
        </button>
        {replaySess && (
          <span className="lab-stat-pill" style={{ padding: "2px 8px" }}>
            {replayInfo ? `${replayInfo} · ` : ""}Frame{" "}
            <strong>
              {replaySess.currentFrameIndex + 1}/{replaySess.frameCount}
            </strong>
          </span>
        )}
      </div>
    </div>
  );
}
