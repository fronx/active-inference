import {
  beliefVecColor,
  hasCustomAgentOverrides,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";

interface Props {
  selectedIds: number[];
  snapshot: FieldSnapshot;
  params: FieldParams;
  centerOffsetPx: number;
  hasWideLeftPanel: boolean;
  onClearSelection: () => void;
  onSelectIds: (ids: number[]) => void;
  onSetOverrides: (ids: number[], patch: AgentOverridePatch) => void;
  onAgentAction: (ids: number[], action: AgentContextAction) => void;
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

export function SelectionDock({
  selectedIds,
  snapshot,
  params,
  centerOffsetPx,
  hasWideLeftPanel,
  onClearSelection,
  onSelectIds,
  onSetOverrides,
  onAgentAction,
}: Props) {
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
  const sideTotal = (hasWideLeftPanel ? 372 : 344) + 314 + 24;

  return (
    <section
      className="sr-sel-dock"
      style={{
        left: `calc(50% + ${centerOffsetPx}px)`,
        width: `min(716px, max(440px, calc(100vw - ${sideTotal}px)))`,
      }}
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
          label="Intolerance (Πᵢ)"
          leftHint="0% Open"
          rightHint="100% Shunning"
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
