import { useEffect, useRef, useState } from "react";
import {
  beliefVecColor,
  confidenceToSigma2,
  hasCustomAgentOverrides,
  sigma2ToConfidence,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldAgent,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";

export type FieldEntitySelection =
  | { kind: "predator" }
  | { kind: "reality" }
  | { kind: "influence"; id: number };

interface Props {
  selectedIds: number[];
  selectedEntity: FieldEntitySelection | null;
  snapshot: FieldSnapshot;
  params: FieldParams;
  centerOffsetPx: number;
  leftPanelInsetPx?: number;
  onClearSelection: () => void;
  onSelectIds: (ids: number[]) => void;
  onSetOverrides: (ids: number[], patch: AgentOverridePatch) => void;
  onAgentAction: (ids: number[], action: AgentContextAction) => void;
  onDragConfidence: (ids: number[] | null, confidence?: number) => void;
  onPinConfidence: (ids: number[], pinned: boolean, confidence?: number) => void;
  onChangeParams: (patch: Partial<FieldParams>) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onSetBeaconTarget: (bx: number, by: number) => void;
  onSetPredatorBelief: (bx: number, by: number) => void;
  onUpdateInfluence: (
    id: number,
    patch: { radius?: number; strength?: number; bx?: number; by?: number },
  ) => void;
  onFlipInfluence: (id: number) => void;
  onRemoveInfluence: (id: number) => void;
  onClearInfluences: () => void;
}

interface OverrideSummary {
  value: number;
  state: "global" | "custom" | "mixed";
}

function summarize(
  agents: FieldAgent[],
  key: "certaintyTrust" | "bmsSelectivity" | "conformityCost",
  globalVal: number,
): OverrideSummary {
  let allNull = true;
  let allCustom = true;
  let minV = Infinity;
  let maxV = -Infinity;
  let effSum = 0;
  for (const a of agents) {
    const v = a[key];
    if (v === null) {
      allCustom = false;
      effSum += globalVal;
    } else {
      allNull = false;
      effSum += v;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const avg = effSum / Math.max(1, agents.length);
  if (allNull) return { value: globalVal, state: "global" };
  if (allCustom && maxV - minV < 0.015) return { value: avg, state: "custom" };
  return { value: avg, state: "mixed" };
}

function DockSlider({
  label,
  leftHint,
  rightHint,
  summary,
  globalVal,
  onChange,
  onReset,
}: {
  label: string;
  leftHint: string;
  rightHint: string;
  summary: OverrideSummary;
  globalVal: number;
  onChange: (v: number) => void;
  onReset: () => void;
}) {
  const isCustom = summary.state !== "global";
  const badge =
    summary.state === "global"
      ? `${Math.round(globalVal * 100)}%`
      : summary.state === "mixed"
        ? `~${Math.round(summary.value * 100)}%`
        : `${Math.round(summary.value * 100)}%`;

  return (
    <div className={`sr-sel-slider${isCustom ? " custom" : ""}`}>
      <div className="sr-sel-slider-head">
        <span className="sr-sel-slider-label">{label}</span>
        <span className="sr-ctx-slider-right">
          <strong
            title={
              summary.state === "global"
                ? "Following the group setting"
                : summary.state === "mixed"
                  ? "The selected agents have different settings"
                  : "This agent's own setting"
            }
          >
            {badge}
          </strong>
          {isCustom && (
            <button
              type="button"
              className="sr-alpha-reset"
              onClick={onReset}
              title={`Back to the group setting (${Math.round(globalVal * 100)}%)`}
            >
              ↺
            </button>
          )}
        </span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={summary.value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-ctx-slider-scale">
        <span>{leftHint}</span>
        <span>{rightHint}</span>
      </div>
    </div>
  );
}

function EntitySlider({
  label,
  valueLabel,
  leftHint,
  rightHint,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  valueLabel: string;
  leftHint: string;
  rightHint: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-sel-slider custom">
      <div className="sr-sel-slider-head">
        <span className="sr-sel-slider-label">{label}</span>
        <span className="sr-ctx-slider-right">
          <strong>{valueLabel}</strong>
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-ctx-slider-scale">
        <span>{leftHint}</span>
        <span>{rightHint}</span>
      </div>
    </div>
  );
}

/** Plain word for how sure an agent is, from its belief variance σ² */
function certaintyWord(sigma2: number): string {
  if (sigma2 < 0.12) return "Certain";
  if (sigma2 < 0.4) return "Fairly sure";
  return "Unsure";
}

function LiveConfidenceSlider({
  targets,
  targetIds,
  onDragConfidence,
  onPinConfidence,
}: {
  targets: FieldAgent[];
  targetIds: number[];
  onDragConfidence: (ids: number[] | null, confidence?: number) => void;
  onPinConfidence: (ids: number[], pinned: boolean, confidence?: number) => void;
}) {
  const [dragVal, setDragVal] = useState<number | null>(null);
  const draggingRef = useRef(false);
  const pointerDraggingRef = useRef(false);

  // Release engine drag cleanly on window pointerup/cancel or component unmount
  useEffect(() => {
    const release = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      pointerDraggingRef.current = false;
      setDragVal(null);
      onDragConfidence(null);
    };
    window.addEventListener("pointerup", release);
    window.addEventListener("pointercancel", release);
    return () => {
      window.removeEventListener("pointerup", release);
      window.removeEventListener("pointercancel", release);
      if (draggingRef.current) {
        draggingRef.current = false;
        pointerDraggingRef.current = false;
        onDragConfidence(null);
      }
    };
  }, [onDragConfidence]);

  const confValues = targets.map((a) => sigma2ToConfidence(a.sigma2));
  const avgConf = confValues.reduce((s, c) => s + c, 0) / Math.max(1, confValues.length);
  const spread =
    confValues.length > 1 ? Math.max(...confValues) - Math.min(...confValues) : 0;
  const anyPinned = targets.some((a) => a.pinnedSigma2 !== null);
  const allPinned = targets.every((a) => a.pinnedSigma2 !== null);

  const shownConf = dragVal !== null ? dragVal : avgConf;
  const shownSig2 = confidenceToSigma2(shownConf);
  const word = certaintyWord(shownSig2);
  const valueLabel =
    dragVal === null && spread > 0.12 ? `~${word}` : word;

  return (
    <div
      className={`sr-sel-slider sr-sel-live-conf${anyPinned ? " custom" : ""}${dragVal !== null ? " dragging" : ""}`}
    >
      <div className="sr-sel-slider-head">
        <span className="sr-sel-live-title">
          <span className="sr-sel-slider-label">Confidence</span>
          <span
            className={`sr-sel-live-tag${anyPinned ? " pinned" : ""}`}
            title={
              anyPinned
                ? "Confidence is held fixed instead of updating live"
                : "Moves live as reality and group trust shift — drag to test a nudge"
            }
          >
            {!anyPinned && <span className="sr-sel-live-dot" aria-hidden="true" />}
            {allPinned ? "Pinned" : anyPinned ? "Some pinned" : "Live"}
          </span>
        </span>
        <span className="sr-ctx-slider-right">
          <strong
            title={`Current confidence: ${Math.round(shownConf * 100)}%`}
          >
            {valueLabel}
          </strong>
          <button
            type="button"
            className={`sr-sel-pin-btn${anyPinned ? " active" : ""}`}
            onClick={() => {
              if (anyPinned) {
                onPinConfidence(targetIds, false);
              } else {
                onPinConfidence(targetIds, true, dragVal ?? undefined);
              }
            }}
            title={
              anyPinned
                ? "Unpin and let confidence change live again"
                : "Hold confidence fixed at this level"
            }
          >
            {anyPinned ? "Unpin" : "Pin"}
          </button>
        </span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.01}
        value={shownConf}
        aria-label="Confidence"
        onPointerDown={() => {
          draggingRef.current = true;
          pointerDraggingRef.current = true;
        }}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          draggingRef.current = true;
          setDragVal(v);
          onDragConfidence(targetIds, v);
        }}
        onKeyUp={() => {
          if (!pointerDraggingRef.current && draggingRef.current) {
            draggingRef.current = false;
            setDragVal(null);
            onDragConfidence(null);
          }
        }}
        onBlur={() => {
          if (draggingRef.current) {
            draggingRef.current = false;
            pointerDraggingRef.current = false;
            setDragVal(null);
            onDragConfidence(null);
          }
        }}
      />
      <div className="sr-ctx-slider-scale">
        <span>Unsure</span>
        <span>Certain</span>
      </div>
    </div>
  );
}

/** Plain role: leader, tier in the hierarchy, or its masking/outcast stage */
function roleWord(a: FieldAgent, isLeader: boolean): string {
  if (isLeader) return "Leader";
  if (a.stage === "pimo") return "Masking";
  if (a.stage === "pomo") return "Outcast";
  if (a.stage === "apostate") return "Hostile outcast";
  return a.tierDepth > 0 ? `Follower · tier ${a.tierDepth}` : "Member";
}

function vecAngleDeg(bx: number, by: number): number {
  const deg = (Math.atan2(by, bx) * 180) / Math.PI;
  return Math.round(((deg % 360) + 360) % 360);
}

export function SelectionDock({
  selectedIds,
  selectedEntity,
  snapshot,
  params,
  centerOffsetPx,
  leftPanelInsetPx = 372,
  onClearSelection,
  onSelectIds,
  onSetOverrides,
  onAgentAction,
  onDragConfidence,
  onPinConfidence,
  onChangeParams,
  onTriggerEvent,
  onSetBeaconTarget,
  onSetPredatorBelief,
  onUpdateInfluence,
  onFlipInfluence,
  onRemoveInfluence,
  onClearInfluences,
}: Props) {
  const sideTotal = leftPanelInsetPx + 314 + 24;
  const dockStyle = {
    left: `calc(50% + ${centerOffsetPx}px)`,
    width: `min(716px, max(440px, calc(100vw - ${sideTotal}px)))`,
  };

  // 1. Selected Field Entity (Predator, Counter-Reality, or External Influence ◆)
  if (selectedEntity) {
    if (
      selectedEntity.kind === "predator" &&
      params.beaconActive &&
      params.beaconMode === "predator"
    ) {
      const b = snapshot.beacon;
      const m = snapshot.metrics;
      const followers = `${m.predFollowersCount} follower${m.predFollowersCount === 1 ? "" : "s"}`;
      const statusText = b.predConverted
        ? "Won over by the group"
        : m.predFollowersCount > 0
          ? m.apexId >= 0 && m.hierarchyAsymmetry > 0.22
            ? `Rival leader · ${followers}`
            : `Leading · ${followers}`
          : "Hunting";
      return (
        <section
          className="sr-sel-dock"
          style={dockStyle}
          aria-label="Selected Predator detail controls"
        >
          <div className="sr-sel-top">
            <div className="sr-sel-top-left">
              <span className="sr-sel-name">
                <span
                  className="sr-mind-swatch"
                  style={{
                    width: 10,
                    height: 10,
                    background: beliefVecColor(b.predBx, b.predBy, 1),
                    borderColor: b.predConverted ? "#6ee7b7" : "#fb923c",
                  }}
                />
                <strong>Predator</strong>
              </span>
              <span className="sr-sel-state">
                {statusText} · {certaintyWord(b.predSigma2).toLowerCase()} · hostility{" "}
                {Math.round(b.predHostility * 100)}%
              </span>
            </div>

            <div className="sr-sel-top-right">
              <button
                type="button"
                className="sr-close-btn"
                onClick={onClearSelection}
                title="Close detail bar (Esc)"
                aria-label="Close detail bar"
              >
                ×
              </button>
            </div>
          </div>

          <div className="sr-sel-sliders">
            <EntitySlider
              label="Susceptibility"
              valueLabel={`${Math.round(params.predatorSusceptibility * 100)}%`}
              leftHint="Immune"
              rightHint="Easily converted"
              min={0}
              max={1}
              step={0.02}
              value={params.predatorSusceptibility}
              onChange={(v) => onChangeParams({ predatorSusceptibility: v })}
            />
            <EntitySlider
              label="Confidence"
              valueLabel={`${Math.round(params.predatorConfidence * 100)}%`}
              leftHint="Shakes people loose"
              rightHint="Recruits followers"
              min={0}
              max={1}
              step={0.02}
              value={params.predatorConfidence}
              onChange={(v) => onChangeParams({ predatorConfidence: v })}
            />
            <EntitySlider
              label="Reach"
              valueLabel={params.beaconRadius.toFixed(2)}
              leftHint="Tight"
              rightHint="Wide"
              min={0.12}
              max={0.36}
              step={0.01}
              value={params.beaconRadius}
              onChange={(v) => onChangeParams({ beaconRadius: v })}
            />
          </div>
          <div className="sr-sel-actions">
            <div className="sr-sel-actions-main">
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onTriggerEvent("predator_raid")}
                title="Send the predator after the group again"
              >
                Raid again
              </button>
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onSetPredatorBelief(-b.predBx, -b.predBy)}
                title="Turn the predator's view to the opposite"
              >
                Flip view
              </button>
              <button
                type="button"
                className="sr-sel-act danger"
                onClick={() => {
                  onChangeParams({ beaconActive: false });
                  onClearSelection();
                }}
                title="Remove Predator from the map"
              >
                Remove
              </button>
            </div>
          </div>
        </section>
      );
    }

    if (
      selectedEntity.kind === "reality" &&
      params.beaconActive &&
      params.beaconMode === "reality"
    ) {
      const b = snapshot.beacon;
      const deg = vecAngleDeg(b.targetBx, b.targetBy);
      const mag = Math.max(0.92, Math.hypot(b.targetBx, b.targetBy));
      return (
        <section
          className="sr-sel-dock"
          style={dockStyle}
          aria-label="Selected Counter-Reality detail controls"
        >
          <div className="sr-sel-top">
            <div className="sr-sel-top-left">
              <span className="sr-sel-name">
                <span
                  className="sr-mind-swatch"
                  style={{
                    width: 10,
                    height: 10,
                    background: beliefVecColor(b.targetBx, b.targetBy, 1),
                    borderColor: "#f8fafc",
                  }}
                />
                <strong>Reality source</strong>
              </span>
              <span className="sr-sel-state">Outside evidence that agents nearby can see</span>
            </div>

            <div className="sr-sel-top-right">
              <button
                type="button"
                className="sr-close-btn"
                onClick={onClearSelection}
                title="Close detail bar (Esc)"
                aria-label="Close detail bar"
              >
                ×
              </button>
            </div>
          </div>

          <div className="sr-sel-sliders">
            <EntitySlider
              label="Reach"
              valueLabel={params.beaconRadius.toFixed(2)}
              leftHint="Local"
              rightHint="Broad"
              min={0.10}
              max={0.34}
              step={0.01}
              value={params.beaconRadius}
              onChange={(v) => onChangeParams({ beaconRadius: v })}
            />
            <EntitySlider
              label="View"
              valueLabel=""
              leftHint="Drag to change the colour"
              rightHint=""
              min={0}
              max={358}
              step={2}
              value={deg}
              onChange={(nextDeg) => {
                const rad = (nextDeg * Math.PI) / 180;
                onSetBeaconTarget(Math.cos(rad) * mag, Math.sin(rad) * mag);
              }}
            />
            <EntitySlider
              label="Contact with outside reality"
              valueLabel={`${Math.round(params.realityExposure * 100)}%`}
              leftHint="Sheltered"
              rightHint="Fully exposed"
              min={0}
              max={1}
              step={0.02}
              value={params.realityExposure}
              onChange={(v) => onChangeParams({ realityExposure: v })}
            />
          </div>
          <div className="sr-sel-actions">
            <div className="sr-sel-actions-main">
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onSetBeaconTarget(-b.targetBx, -b.targetBy)}
                title="Show the opposite view"
              >
                Flip view
              </button>
              <button
                type="button"
                className="sr-sel-act danger"
                onClick={() => {
                  onChangeParams({ beaconActive: false });
                  onClearSelection();
                }}
                title="Remove Counter-Reality beacon from map"
              >
                Remove
              </button>
            </div>
          </div>
        </section>
      );
    }

    if (selectedEntity.kind === "influence") {
      const inf = snapshot.influences.find((x) => x.id === selectedEntity.id);
      if (inf) {
        const deg = vecAngleDeg(inf.bx, inf.by);
        const mag = Math.max(0.86, Math.hypot(inf.bx, inf.by));
        return (
          <section
            className="sr-sel-dock"
            style={dockStyle}
            aria-label={`Selected Influence #${inf.id} detail controls`}
          >
            <div className="sr-sel-top">
              <div className="sr-sel-top-left">
                <span className="sr-sel-name">
                  <span
                    className="dot diamond"
                    style={{
                      background: beliefVecColor(inf.bx, inf.by, 1),
                    }}
                  />
                  <strong>Influence #{inf.id}</strong>
                </span>
                <span className="sr-sel-state">Pulls agents nearby towards its view</span>
              </div>

              <div className="sr-sel-top-right">
                <button
                  type="button"
                  className="sr-close-btn"
                  onClick={onClearSelection}
                  title="Close detail bar (Esc)"
                  aria-label="Close detail bar"
                >
                  ×
                </button>
              </div>
            </div>

            <div className="sr-sel-sliders">
              <EntitySlider
                label="Strength"
                valueLabel={`${Math.round(inf.strength * 100)}%`}
                leftHint="Subtle"
                rightHint="Intense"
                min={0.2}
                max={2.0}
                step={0.05}
                value={inf.strength}
                onChange={(v) => onUpdateInfluence(inf.id, { strength: v })}
              />
              <EntitySlider
                label="Reach"
                valueLabel={inf.radius.toFixed(2)}
                leftHint="Tight"
                rightHint="Wide"
                min={0.10}
                max={0.36}
                step={0.01}
                value={inf.radius}
                onChange={(v) => onUpdateInfluence(inf.id, { radius: v })}
              />
              <EntitySlider
                label="View"
                valueLabel=""
                leftHint="Drag to change the colour"
                rightHint=""
                min={0}
                max={358}
                step={2}
                value={deg}
                onChange={(nextDeg) => {
                  const rad = (nextDeg * Math.PI) / 180;
                  onUpdateInfluence(inf.id, {
                    bx: Math.cos(rad) * mag,
                    by: Math.sin(rad) * mag,
                  });
                }}
              />
            </div>
            <div className="sr-sel-actions">
              <div className="sr-sel-actions-main">
                <button
                  type="button"
                  className="sr-sel-act"
                  onClick={() => onFlipInfluence(inf.id)}
                  title="Turn this influence to the opposite view"
                >
                  Flip view
                </button>
                <button
                  type="button"
                  className="sr-sel-act danger"
                  onClick={() => {
                    onRemoveInfluence(inf.id);
                    onClearSelection();
                  }}
                  title="Remove this External Influence"
                >
                  Remove
                </button>
                {snapshot.influences.length > 1 && (
                  <button
                    type="button"
                    className="sr-sel-act warn"
                    onClick={() => {
                      onClearInfluences();
                      onClearSelection();
                    }}
                    title="Remove all placed External Influences"
                  >
                    Remove all {snapshot.influences.length}
                  </button>
                )}
              </div>
            </div>
          </section>
        );
      }
    }
  }

  // 2. Selected Agent(s)
  const targets = selectedIds
    .map((id) => snapshot.agents[id])
    .filter((a): a is FieldAgent => Boolean(a && a.alive));
  if (targets.length === 0) return null;

  const targetIds = targets.map((a) => a.id);
  const single = targets.length === 1 ? targets[0] : null;
  const certSum = summarize(targets, "certaintyTrust", params.certaintyFeedback);
  const bmsSum = summarize(targets, "bmsSelectivity", params.bmsSelectivity);
  const confSum = summarize(targets, "conformityCost", params.conformityCost);
  const anyCustom = targets.some(hasCustomAgentOverrides);

  const avgMask = targets.reduce((s, a) => s + a.maskGap, 0) / targets.length;

  const clusterPeers = single
    ? snapshot.agents
        .filter((a) => a.alive && a.clusterId === single.clusterId)
        .map((a) => a.id)
    : [];

  return (
    <section
      className="sr-sel-dock"
      style={dockStyle}
      aria-label={
        single ? `Selected Agent #${single.id} detail controls` : `${targets.length} selected agents controls`
      }
    >
      {/* Row 1: Identity, Live Stats & Quick Epistemic Actions */}
      <div className="sr-sel-top">
        <div className="sr-sel-top-left">
          {single ? (
            <span className="sr-sel-name">
              <span
                className="sr-mind-swatch"
                style={{
                  width: 9,
                  height: 9,
                  background: beliefVecColor(single.bx, single.by, 1),
                  borderColor: beliefVecColor(single.sx, single.sy, 1),
                }}
              />
              <strong>Agent #{single.id}</strong>
              <span className="sr-sel-role">
                {roleWord(
                  single,
                  snapshot.metrics.apexId === single.id && snapshot.metrics.hierarchyAsymmetry > 0.2,
                )}
              </span>
            </span>
          ) : (
            <span className="sr-sel-name">
              <span className="sr-ctx-swatches">
                {targets.slice(0, 5).map((t) => (
                  <i key={t.id} style={{ background: beliefVecColor(t.bx, t.by, 1) }} />
                ))}
              </span>
              <strong>{targets.length} agents</strong>
            </span>
          )}

          <span className="sr-sel-facts">
            <span title={`Gap between private belief and what is said out loud: ${Math.round(avgMask * 100)}%`}>
              <em>Speech</em>{" "}
              {avgMask < 0.15 ? "matches belief" : `masks belief (${Math.round(avgMask * 100)}%)`}
            </span>
          </span>

        </div>

        <div className="sr-sel-top-right">
          <button
            type="button"
            className="sr-close-btn"
            onClick={onClearSelection}
            title="Clear selection (Esc)"
            aria-label="Clear selection"
          >
            ×
          </button>
        </div>
      </div>

      {/* Row 2: Live Confidence State Slider (moves live; drag to perturb, or Pin to hold fixed) */}
      <LiveConfidenceSlider
        targets={targets}
        targetIds={targetIds}
        onDragConfidence={onDragConfidence}
        onPinConfidence={onPinConfidence}
      />

      {/* Row 3: Per-Agent Settings Sliders */}
      <div className="sr-sel-sliders">
        <DockSlider
          label="Trust in confident people"
          leftHint="Everyone equal"
          rightHint="Follow the most certain"
          summary={certSum}
          globalVal={params.certaintyFeedback}
          onChange={(v) => onSetOverrides(targetIds, { certaintyTrust: v })}
          onReset={() => onSetOverrides(targetIds, { certaintyTrust: null })}
        />
        <DockSlider
          label="Sensitivity to disagreement"
          leftHint="Thick-skinned"
          rightHint="Thin-skinned"
          summary={bmsSum}
          globalVal={params.bmsSelectivity}
          onChange={(v) => onSetOverrides(targetIds, { bmsSelectivity: v })}
          onReset={() => onSetOverrides(targetIds, { bmsSelectivity: null })}
        />
        <DockSlider
          label="Pressure to fit in"
          leftHint="Say what you think"
          rightHint="Hide behind a mask"
          summary={confSum}
          globalVal={params.conformityCost}
          onChange={(v) => onSetOverrides(targetIds, { conformityCost: v })}
          onReset={() => onSetOverrides(targetIds, { conformityCost: null })}
        />
      </div>
      <div className="sr-sel-actions">
        <div className="sr-sel-actions-main">
          <button
            type="button"
            className="sr-sel-act"
            onClick={() => onAgentAction(targetIds, "flip_belief")}
            title="Turn this agent's private belief to the opposite"
          >
            Flip view
          </button>
        </div>
        <div className="sr-sel-actions-side">
          {single && clusterPeers.length > 1 && clusterPeers.length < snapshot.metrics.aliveCount && (
            <button
              type="button"
              className="sr-sel-cluster-btn"
              onClick={() => onSelectIds(clusterPeers)}
              title="Select everyone in this agent's group"
            >
              Select group ({clusterPeers.length})
            </button>
          )}
          {anyCustom && (
            <button
              type="button"
              className="sr-sel-cluster-btn"
              onClick={() => onAgentAction(targetIds, "reset_overrides")}
              title="Drop the custom settings and follow the group sliders again"
            >
              Use group settings
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
