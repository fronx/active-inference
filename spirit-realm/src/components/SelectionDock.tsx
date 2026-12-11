import {
  beliefVecColor,
  hasCustomAgentOverrides,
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
      ? `Global ${Math.round(globalVal * 100)}%`
      : summary.state === "mixed"
        ? `Mixed ~${Math.round(summary.value * 100)}%`
        : `${Math.round(summary.value * 100)}%`;

  return (
    <div className={`sr-sel-slider${isCustom ? " custom" : ""}`}>
      <div className="sr-sel-slider-head">
        <span className="sr-sel-slider-label">{label}</span>
        <span className="sr-ctx-slider-right">
          <strong>{badge}</strong>
          {isCustom && (
            <button
              type="button"
              className="sr-alpha-reset"
              onClick={onReset}
              title={`Reset ${label} to global (${Math.round(globalVal * 100)}%)`}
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
      const statusText = b.predConverted
        ? "CONVERTED"
        : m.predFollowersCount > 0
          ? m.apexId >= 0 && m.hierarchyAsymmetry > 0.22
            ? `RIVAL · ${m.predFollowersCount}`
            : `LEADER · ${m.predFollowersCount}`
          : "HUNTING";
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
                <span className="sr-sel-tier">{statusText}</span>
              </span>
              <span className="sr-sel-meta">
                <span>
                  σₚ² <strong>{b.predSigma2.toFixed(2)}</strong>
                </span>
                <span>
                  Hostility <strong>{Math.round(b.predHostility * 100)}%</strong>
                </span>
              </span>
            </div>

            <div className="sr-sel-top-right">
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onTriggerEvent("predator_raid")}
                title="Re-launch Predator raid across the collective"
              >
                ⚡ Raid
              </button>
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onSetPredatorBelief(-b.predBx, -b.predBy)}
                title="Flip Predator's belief direction bₚ → −bₚ"
              >
                ⇄ Flip bₚ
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
                ✕ Remove
              </button>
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
              label="Susceptibility (χ)"
              valueLabel={`${Math.round(params.predatorSusceptibility * 100)}%`}
              leftHint="0% Immune"
              rightHint="100% Convertible"
              min={0}
              max={1}
              step={0.02}
              value={params.predatorSusceptibility}
              onChange={(v) => onChangeParams({ predatorSusceptibility: v })}
            />
            <EntitySlider
              label="Confidence (1/σₚ²)"
              valueLabel={`${Math.round(params.predatorConfidence * 100)}%`}
              leftHint="0% Liberator"
              rightHint="100% Recruiter"
              min={0}
              max={1}
              step={0.02}
              value={params.predatorConfidence}
              onChange={(v) => onChangeParams({ predatorConfidence: v })}
            />
            <EntitySlider
              label="Reach (Radius)"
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
                <strong>Counter-Reality</strong>
                <span className="sr-sel-tier">BEACON y</span>
              </span>
              <span className="sr-sel-meta">
                <span>
                  Hue <strong>{deg}°</strong>
                </span>
                <span>
                  Radius <strong>{params.beaconRadius.toFixed(2)}</strong>
                </span>
              </span>
            </div>

            <div className="sr-sel-top-right">
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onSetBeaconTarget(-b.targetBx, -b.targetBy)}
                title="Flip Counter-Reality stance y → −y"
              >
                ⇄ Flip y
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
                ✕ Remove
              </button>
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
              label="Reach (Radius)"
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
              label="Stance Angle (θ)"
              valueLabel={`${deg}°`}
              leftHint="0°"
              rightHint="360°"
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
              leftHint="0% Sheltered"
              rightHint="100% Exposed"
              min={0}
              max={1}
              step={0.02}
              value={params.realityExposure}
              onChange={(v) => onChangeParams({ realityExposure: v })}
            />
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
                  <span className="sr-sel-tier">◆ FIELD</span>
                </span>
                <span className="sr-sel-meta">
                  <span>
                    Hue <strong>{deg}°</strong>
                  </span>
                  <span>
                    Strength <strong>{Math.round(inf.strength * 100)}%</strong>
                  </span>
                </span>
              </div>

              <div className="sr-sel-top-right">
                <button
                  type="button"
                  className="sr-sel-act"
                  onClick={() => onFlipInfluence(inf.id)}
                  title="Flip External Influence stance b → −b"
                >
                  ⇄ Flip b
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
                  ✕ Remove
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
                    Clear All ({snapshot.influences.length})
                  </button>
                )}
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
                leftHint="20% Subtle"
                rightHint="200% Intense"
                min={0.2}
                max={2.0}
                step={0.05}
                value={inf.strength}
                onChange={(v) => onUpdateInfluence(inf.id, { strength: v })}
              />
              <EntitySlider
                label="Reach (Radius)"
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
                label="Stance Angle (θ)"
                valueLabel={`${deg}°`}
                leftHint="0°"
                rightHint="360°"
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

  const avgSig2 = targets.reduce((s, a) => s + a.sigma2, 0) / targets.length;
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
              <span className="sr-sel-tier">
                {snapshot.metrics.apexId === single.id && snapshot.metrics.hierarchyAsymmetry > 0.2
                  ? "Apex"
                  : single.stage !== "member"
                    ? single.stage.toUpperCase()
                    : `T${single.tierDepth}`}
              </span>
            </span>
          ) : (
            <span className="sr-sel-name">
              <span className="sr-ctx-swatches">
                {targets.slice(0, 5).map((t) => (
                  <i key={t.id} style={{ background: beliefVecColor(t.bx, t.by, 1) }} />
                ))}
              </span>
              <strong>{targets.length} Agents</strong>
            </span>
          )}

          <span className="sr-sel-meta">
            <span>
              σ² <strong>{avgSig2.toFixed(2)}</strong>
            </span>
            <span>
              Mask <strong>{Math.round(avgMask * 100)}%</strong>
            </span>
          </span>

          {single && clusterPeers.length > 1 && clusterPeers.length < snapshot.metrics.aliveCount && (
            <button
              type="button"
              className="sr-sel-cluster-btn"
              onClick={() => onSelectIds(clusterPeers)}
            >
              + Cluster ({clusterPeers.length})
            </button>
          )}
        </div>

        <div className="sr-sel-top-right">
          <button
            type="button"
            className="sr-sel-act"
            onClick={() => onAgentAction(targetIds, "certainty")}
            title="Collapse posterior variance σ² → 0.012"
          >
            ⚡ Certainty
          </button>
          <button
            type="button"
            className="sr-sel-act"
            onClick={() => onAgentAction(targetIds, "doubt")}
            title="Raise posterior variance σ² → 0.65"
          >
            ☁ Doubt
          </button>
          <button
            type="button"
            className="sr-sel-act"
            onClick={() => onAgentAction(targetIds, "flip_belief")}
            title="Flip private belief b → −b"
          >
            ⇄ Flip b
          </button>
          <button
            type="button"
            className={`sr-sel-act${anyCustom ? " warn" : ""}`}
            disabled={!anyCustom}
            onClick={() => onAgentAction(targetIds, "reset_overrides")}
            title="Revert selected agents to global sliders"
          >
            ↺ Global
          </button>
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

      {/* Row 2: Full-Width Spacious Per-Node Active Inference Sliders */}
      <div className="sr-sel-sliders">
        <DockSlider
          label="Certainty (αᵢ)"
          leftHint="0% Skeptic"
          rightHint="100% Deferrer"
          summary={certSum}
          globalVal={params.certaintyFeedback}
          onChange={(v) => onSetOverrides(targetIds, { certaintyTrust: v })}
          onReset={() => onSetOverrides(targetIds, { certaintyTrust: null })}
        />
        <DockSlider
          label="Sensitivity to disagreement"
          leftHint="0% Barely matters"
          rightHint="100% Breaks trust"
          summary={bmsSum}
          globalVal={params.bmsSelectivity}
          onChange={(v) => onSetOverrides(targetIds, { bmsSelectivity: v })}
          onReset={() => onSetOverrides(targetIds, { bmsSelectivity: null })}
        />
        <DockSlider
          label="Mask (λᵢ)"
          leftHint="0% Honest"
          rightHint="100% Masked"
          summary={confSum}
          globalVal={params.conformityCost}
          onChange={(v) => onSetOverrides(targetIds, { conformityCost: v })}
          onReset={() => onSetOverrides(targetIds, { conformityCost: null })}
        />
      </div>
    </section>
  );
}
