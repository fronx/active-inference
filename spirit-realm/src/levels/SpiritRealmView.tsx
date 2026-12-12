/**
 * Public Didactic Spirit Realm View (`SpiritRealmView.tsx`) powered strictly
 * by verified Level 1c (`Level1cModel` on `packages/aif-ts/`) and the shared
 * reusable UI library in `../ui/`.
 *
 * Strictly ZERO imports from `../engine/*`.
 */

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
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
  ContextMenu,
  EntityToolbar,
  ExplainerPanel,
  LearnPanel,
  MarkedSlider,
  RealmCanvas,
  RightLensDock,
  SelectionDock,
  StageHead,
  TimelineDock,
  type ContextMenuPos,
  type DockSliderSummary,
  type LoopSlotId,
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
  key: "certaintyDeference" | "disagreementSensitivity" | "conformityPressure",
): DockSliderSummary {
  const vals = targets.map((t) => {
    const raw = ctrl.model.state.agents[t.id];
    return raw ? didacticFromAgent(raw)[key] : 0;
  });
  const avg = vals.reduce((s, v) => s + v, 0) / Math.max(1, vals.length);
  const spread = vals.length > 1 ? Math.max(...vals) - Math.min(...vals) : 0;
  const isCustom = targets.some((t) => {
    const ov = ctrl.model.state.agents[t.id]?.overrides;
    if (!ov) return false;
    if (key === "certaintyDeference") return ov.igWeight !== undefined || ov.sigmaSoc2 !== undefined;
    if (key === "disagreementSensitivity") return ov.piBms !== undefined || ov.eOut !== undefined;
    return ov.piConformity !== undefined || ov.piAuth !== undefined;
  });
  return { avg, isCustom, isMixed: spread > 0.08 };
}

export function SpiritRealmView({ headerNav }: { readonly headerNav: ReactNode }) {
  const ctrlRef = useRef<Level1cDidacticController | null>(null);
  if (!ctrlRef.current) {
    ctrlRef.current = new Level1cDidacticController("flock", 42);
  }
  const ctrl = ctrlRef.current;

  const [stepIdx, setStepIdx] = useState(0);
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

  const [paintActive, setPaintActive] = useState(false);
  const [paintRadius, setPaintRadius] = useState(0.24);
  const [paintStrength, setPaintStrength] = useState(0.45);
  const [paintBx, setPaintBx] = useState(0.76);
  const [paintBy, setPaintBy] = useState(0.0);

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

  const commitFrame = useCallback(
    (focalOverride?: number | null) => {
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

  // Single 60fps imperative RAF loop + ~12Hz React UI commit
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
      const res = ctrl.step(dtSim, elapsed);
      const fid =
        selectedIdsRef.current.length > 0
          ? selectedIdsRef.current[selectedIdsRef.current.length - 1]!
          : null;
      const shouldCommitUi = now - lastUiTs >= 84;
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

  // Keyboard Escape clears paint brush, menu, or selection cleanly
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (contextMenu) {
        setContextMenu(null);
      } else if (paintActive) {
        setPaintActive(false);
        setSelectedEntity(null);
      } else if (selectedIdsRef.current.length > 0 || selectedEntity) {
        setSelectedIds([]);
        setSelectedEntity(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [contextMenu, paintActive, selectedEntity]);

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
      setActivePreset(pid);
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);
      ctrl.startPresetGlide(pid);
      commitFrame(null);
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const handleChangePopulation = useCallback(
    (nAgents: number) => {
      ctrl.setPopulation(nAgents);
      setSelectedIds([]);
      setSelectedEntity(null);
      setContextMenu(null);
      commitFrame(null);
      setPlaying(true);
    },
    [ctrl, commitFrame],
  );

  const handleReset = useCallback(() => {
    ctrl.reset();
    setSelectedIds([]);
    setSelectedEntity(null);
    setContextMenu(null);
    commitFrame(null);
    setPlaying(true);
  }, [ctrl, commitFrame]);

  const handleStep = useCallback(() => {
    setPlaying(false);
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
        const x = wx ?? ctrl.model.state.params.arenaRadius * 0.45;
        const y = wy ?? 0.0;
        ctrl.model.setParamsInPlace({
          patchActive: true,
          patchX: x,
          patchY: y,
          patchRadius: 0.22,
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

  const isModelView = stepIdx > 0;
  const leftPanelInsetPx = isModelView ? 500 : 344;
  const canvasCenterOffsetPx = Math.round((leftPanelInsetPx - 288) / 2);

  const explainProps = (k: DidacticExplainKey) => ({
    explainOpen: explainKey === k,
    onExplain: (from: HTMLElement) => {
      setExplainAnchor(from.closest<HTMLElement>(".sr-marked-slider, .sr-switch-row, .sr-loop-node"));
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
        key: "certaintyDeference",
        label: "Defer to the certain",
        leftHint: "Everyone equal",
        rightHint: "Follow the surest",
        summary: summarizeDidacticField(targets, ctrl, "certaintyDeference"),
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
        key: "disagreementSensitivity",
        label: "Sensitivity to disagreement",
        leftHint: "Thick-skinned",
        rightHint: "Thin-skinned",
        summary: summarizeDidacticField(targets, ctrl, "disagreementSensitivity"),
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
        key: "conformityPressure",
        label: "Pressure to fit in",
        leftHint: "Say what you think",
        rightHint: "Hide behind a mask",
        summary: summarizeDidacticField(targets, ctrl, "conformityPressure"),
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
    ];
  };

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
          ctrl.model.paintWorldField(wx, wy, paintBx, paintBy, paintRadius, paintStrength);
          commitFrame();
        }}
        registerDraw={registerCanvasDraw}
        registerScreenToWorld={registerScreenToWorld}
      />

      <EntityToolbar
        items={toolbarItems}
        events={toolbarEvents}
        centerOffsetPx={canvasCenterOffsetPx}
        screenToWorld={(cx, cy) => screenToWorldRef.current?.(cx, cy) ?? null}
        onPlaceItem={handlePlaceItem}
        onTriggerEvent={handleTriggerEvent}
      />

      {projection !== "space" && (
        <div className="sr-proj-bar" style={{ left: `calc(50% + ${canvasCenterOffsetPx}px)` }}>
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

      <LearnPanel
        stepIdx={stepIdx}
        onSelectStepIdx={setStepIdx}
        presets={DIDACTIC_PRESETS.map((pr) => ({
          id: pr.id,
          label: pr.label,
          title: pr.summary,
        }))}
        activePreset={activePreset}
        onSelectPreset={handleSelectPreset}
        loopEnabled={controls.loopEnabled}
        onToggleLoop={(on) => handleChangeControls({ loopEnabled: on })}
        onResetModel={() => {
          ctrl.applyPreset("hierarchy");
          setActivePreset("hierarchy");
          setSelectedIds([]);
          setSelectedEntity(null);
          commitFrame(null);
          setPlaying(true);
        }}
        renderFlatControls={() => (
          <>
            <StageHead role="world">World</StageHead>
            <MarkedSlider
              label="Contact with outside reality"
              value={controls.realityExposure}
              left="Sheltered"
              right="Fully exposed"
              onChange={(v) => handleChangeControls({ realityExposure: v })}
              overrideNote={overrideNoteFor("realityExposure")}
              {...explainProps("exposure")}
            />
            <MarkedSlider
              label="Shapeable world"
              value={controls.worldMalleability}
              left="Fixed stone"
              right="Malleable clay"
              onChange={(v) => handleChangeControls({ worldMalleability: v })}
              {...explainProps("malleability")}
            />
            {renderTerrainToggle()}
            <div className="sr-terrain-row">
              <span className="sr-terrain-label">Nodes</span>
              <div className="sr-terrain-seg" role="group" aria-label="Population size">
                {[24, 100, 1000].map((count) => (
                  <button
                    key={count}
                    type="button"
                    className={snapshot.metrics.aliveCount === count ? "active" : ""}
                    onClick={() => handleChangePopulation(count)}
                  >
                    {count === 1000 ? "1,000" : String(count)}
                  </button>
                ))}
              </div>
            </div>

            <StageHead role="sense">Sensation</StageHead>
            <MarkedSlider
              label="Sensitivity to disagreement"
              value={controls.disagreementSensitivity}
              left="Thick-skinned"
              right="Thin-skinned"
              onChange={(v) => handleChangeControls({ disagreementSensitivity: v })}
              overrideNote={overrideNoteFor("disagreementSensitivity")}
              {...explainProps("intolerance")}
            />
            <MarkedSlider
              label="Defer to the certain"
              value={controls.certaintyDeference}
              left="Everyone equal"
              right="Follow the surest"
              onChange={(v) => handleChangeControls({ certaintyDeference: v })}
              overrideNote={overrideNoteFor("certaintyDeference")}
              {...explainProps("certainty")}
            />

            <StageHead role="internal">Model</StageHead>
            <MarkedSlider
              label="Black-and-white thinking"
              value={controls.binaryThinking}
              left="Nuanced"
              right="Black or white"
              onChange={(v) => handleChangeControls({ binaryThinking: v })}
              {...explainProps("binary")}
            />

            <StageHead role="active">Action</StageHead>
            <MarkedSlider
              label="Pressure to fit in"
              value={controls.conformityPressure}
              left="Say what you think"
              right="Hide behind a mask"
              onChange={(v) => handleChangeControls({ conformityPressure: v })}
              overrideNote={overrideNoteFor("conformityPressure")}
              {...explainProps("mask")}
            />
            <MarkedSlider
              label="Need for agency"
              value={controls.agencyDrive}
              left="Just fit in"
              right="Make a mark"
              onChange={(v) => handleChangeControls({ agencyDrive: v })}
              overrideNote={overrideNoteFor("agencyDrive")}
              {...explainProps("agency")}
            />

            <p className="sr-flat-note">
              Each agent&apos;s colour shows its view: the centre is what it believes, the rim what it
              says, and the glow beneath is the world shaped around it. Right-click anywhere to drop
              a cult or mainstream group side by side.
            </p>
          </>
        )}
        loopProps={{
          agent: focalAgent,
          plugLabels,
          senseEmphasis:
            controls.disagreementSensitivity >= 0.45 || controls.certaintyDeference >= 0.45,
          renderSlotBody: (slot, slotBypassed) => (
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
                  {renderTerrainToggle(slotBypassed)}
                  <div className="sr-terrain-row">
                    <span className="sr-terrain-label">Nodes</span>
                    <div className="sr-terrain-seg" role="group" aria-label="Population size">
                      {[24, 100, 1000].map((count) => (
                        <button
                          key={count}
                          type="button"
                          disabled={slotBypassed}
                          className={snapshot.metrics.aliveCount === count ? "active" : ""}
                          onClick={() => handleChangePopulation(count)}
                        >
                          {count === 1000 ? "1,000" : String(count)}
                        </button>
                      ))}
                    </div>
                  </div>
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
          ),
        }}
        explainerOverlay={
          explainKey && (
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
              gap={stepIdx === 0 ? 30 : 12}
            />
          )
        }
      />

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
        centerOffsetPx={canvasCenterOffsetPx}
        leftPanelInsetPx={leftPanelInsetPx}
        sigma2ToConfidence={sigma2ToConfidence}
        confidenceToSigma2={confidenceToSigma2}
        buildOverrideSliders={buildOverrideSliders}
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
              certaintyDeference: null,
              disagreementSensitivity: null,
              conformityPressure: null,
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

      <ContextMenu
        menu={contextMenu}
        title="World Actions"
        actions={contextActions}
        onClose={() => setContextMenu(null)}
      />
    </div>
  );
}
