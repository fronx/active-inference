import { useEffect, useRef } from "react";
import {
  beliefVecColor,
  clamp,
  hasCustomAgentOverrides,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";

export type ContextMenuState =
  | { kind: "agents"; x: number; y: number; agentIds: number[] }
  | { kind: "influence"; x: number; y: number; influenceId: number }
  | { kind: "canvas"; x: number; y: number; worldX?: number; worldY?: number };

interface Props {
  menu: ContextMenuState | null;
  snapshot: FieldSnapshot;
  params: FieldParams;
  selectedIds: number[];
  onClose: () => void;
  onSetOverrides: (ids: number[], patch: AgentOverridePatch) => void;
  onAgentAction: (ids: number[], action: AgentContextAction) => void;
  onSelectIds: (ids: number[]) => void;
  onAddInfluenceAt: (x?: number, y?: number) => void;
  onFlipInfluence: (id: number) => void;
  onRemoveInfluence: (id: number) => void;
  onResetAllOverrides: () => void;
}

interface OverrideSummary {
  value: number;
  state: "global" | "custom" | "mixed";
}

function summarizeOverride(
  agents: FieldAgent[],
  key: "certaintyTrust" | "bmsSelectivity" | "conformityCost",
  globalVal: number,
): OverrideSummary {
  if (agents.length === 0) return { value: globalVal, state: "global" };
  let allNull = true;
  let allCustom = true;
  let sum = 0;
  let minV = Infinity;
  let maxV = -Infinity;
  for (const a of agents) {
    const v = a[key];
    if (v === null) {
      allCustom = false;
    } else {
      allNull = false;
      sum += v;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (allNull) return { value: globalVal, state: "global" };
  if (allCustom && maxV - minV < 0.015) {
    return { value: sum / agents.length, state: "custom" };
  }
  let effSum = 0;
  for (const a of agents) effSum += a[key] ?? globalVal;
  return { value: effSum / agents.length, state: "mixed" };
}

function OverrideSlider({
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
  const badgeText =
    summary.state === "global"
      ? `Global (${Math.round(globalVal * 100)}%)`
      : summary.state === "mixed"
        ? `Mixed (~${Math.round(summary.value * 100)}%)`
        : `${Math.round(summary.value * 100)}%`;

  return (
    <div className={`sr-ctx-slider${isCustom ? " custom" : ""}`}>
      <div className="sr-ctx-slider-head">
        <span>{label}</span>
        <span className="sr-ctx-slider-right">
          <strong>{badgeText}</strong>
          {isCustom && (
            <button
              type="button"
              className="sr-alpha-reset"
              onClick={onReset}
              title={`Reset ${label} back to Global (${Math.round(globalVal * 100)}%)`}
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

export function NodeContextMenu({
  menu,
  snapshot,
  params,
  selectedIds,
  onClose,
  onSetOverrides,
  onAgentAction,
  onSelectIds,
  onAddInfluenceAt,
  onFlipInfluence,
  onRemoveInfluence,
  onResetAllOverrides,
}: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menu) return;
    const onDown = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [menu, onClose]);

  if (!menu) return null;

  const vw = typeof window !== "undefined" ? window.innerWidth : 1440;
  const vh = typeof window !== "undefined" ? window.innerHeight : 900;
  const menuW = menu.kind === "agents" ? 260 : 216;
  const estH = menu.kind === "agents" ? 344 : menu.kind === "influence" ? 118 : 196;
  const left = clamp(menu.x + 4, 12, Math.max(12, vw - menuW - 14));
  const top = clamp(menu.y + 4, 68, Math.max(68, vh - estH - 18));

  if (menu.kind === "influence") {
    const inf = snapshot.influences.find((item) => item.id === menu.influenceId);
    if (!inf) return null;
    return (
      <div
        ref={ref}
        className="sr-ctx-menu"
        style={{ left, top, width: menuW }}
        role="menu"
        aria-label={`External Influence #${inf.id} menu`}
        onContextMenu={(e) => e.preventDefault()}
      >
        <div className="sr-ctx-head">
          <div className="sr-ctx-title">
            <span
              className="dot diamond"
              style={{ background: beliefVecColor(inf.bx, inf.by, 1) }}
            />
            <strong>Influence #{inf.id}</strong>
          </div>
          <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close menu">
            ×
          </button>
        </div>
        <div className="sr-ctx-list">
          <button
            type="button"
            className="sr-ctx-item"
            onClick={() => {
              onFlipInfluence(inf.id);
              onClose();
            }}
          >
            <span>⇄ Flip Belief Direction (−b)</span>
          </button>
          <button
            type="button"
            className="sr-ctx-item danger"
            onClick={() => {
              onRemoveInfluence(inf.id);
              onClose();
            }}
          >
            <span>× Remove Influence #{inf.id}</span>
          </button>
        </div>
      </div>
    );
  }

  if (menu.kind === "canvas") {
    const anyCustom = snapshot.agents.some((a) => a.alive && hasCustomAgentOverrides(a));
    const pimoOrOutIds = snapshot.agents
      .filter((a) => a.alive && (a.maskGap > 0.16 || a.stage === "pomo" || a.stage === "apostate"))
      .map((a) => a.id);
    return (
      <div
        ref={ref}
        className="sr-ctx-menu"
        style={{ left, top, width: menuW }}
        role="menu"
        aria-label="Canvas context menu"
        onContextMenu={(e) => e.preventDefault()}
      >
        <div className="sr-ctx-head">
          <div className="sr-ctx-title">
            <strong>World Actions</strong>
          </div>
          <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close menu">
            ×
          </button>
        </div>
        <div className="sr-ctx-list">
          {menu.worldX !== undefined && menu.worldY !== undefined && (
            <button
              type="button"
              className="sr-ctx-item accent"
              onClick={() => {
                onAddInfluenceAt(menu.worldX, menu.worldY);
                onClose();
              }}
            >
              <span>◆ Place External Influence Here</span>
            </button>
          )}
          <button
            type="button"
            className="sr-ctx-item"
            onClick={() => {
              onSelectIds(snapshot.agents.filter((a) => a.alive).map((a) => a.id));
              onClose();
            }}
          >
            <span>Select All Agents ({snapshot.metrics.aliveCount})</span>
          </button>
          {pimoOrOutIds.length > 0 && (
            <button
              type="button"
              className="sr-ctx-item"
              onClick={() => {
                onSelectIds(pimoOrOutIds);
                onClose();
              }}
            >
              <span>Select PIMO / Outliers ({pimoOrOutIds.length})</span>
            </button>
          )}
          {selectedIds.length > 0 && (
            <button
              type="button"
              className="sr-ctx-item"
              onClick={() => {
                onSelectIds([]);
                onClose();
              }}
            >
              <span>Clear Selection ({selectedIds.length})</span>
            </button>
          )}
          {anyCustom && (
            <button
              type="button"
              className="sr-ctx-item danger"
              onClick={() => {
                onResetAllOverrides();
                onClose();
              }}
            >
              <span>↺ Reset All Custom Node Priors</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  // menu.kind === "agents"
  const activeIds =
    selectedIds.length > 0 && menu.agentIds.every((id) => selectedIds.includes(id))
      ? selectedIds
      : menu.agentIds;
  const targets = activeIds
    .map((id) => snapshot.agents[id])
    .filter((a): a is FieldAgent => Boolean(a && a.alive));
  if (targets.length === 0) return null;

  const single = targets.length === 1 ? targets[0] : null;
  const certSum = summarizeOverride(targets, "certaintyTrust", params.certaintyFeedback);
  const bmsSum = summarizeOverride(targets, "bmsSelectivity", params.bmsSelectivity);
  const confSum = summarizeOverride(targets, "conformityCost", params.conformityCost);
  const anyTargetCustom = targets.some(hasCustomAgentOverrides);

  const clusterPeers = single
    ? snapshot.agents
        .filter((a) => a.alive && a.clusterId === single.clusterId)
        .map((a) => a.id)
    : [];

  return (
    <div
      ref={ref}
      className="sr-ctx-menu"
      style={{ left, top, width: menuW }}
      role="menu"
      aria-label={single ? `Agent #${single.id} properties` : `${targets.length} selected agents`}
      onContextMenu={(e) => e.preventDefault()}
    >
      <div className="sr-ctx-head">
        <div className="sr-ctx-title">
          {single ? (
            <>
              <span
                className="sr-mind-swatch"
                style={{
                  width: 10,
                  height: 10,
                  background: beliefVecColor(single.bx, single.by, 1),
                  borderColor: beliefVecColor(single.sx, single.sy, 1),
                }}
              />
              <strong>Agent #{single.id}</strong>
              <span className="sr-ctx-badge">
                {snapshot.metrics.apexId === single.id && snapshot.metrics.hierarchyAsymmetry > 0.2
                  ? "Apex"
                  : single.stage !== "member"
                    ? single.stage.toUpperCase()
                    : `Tier ${single.tierDepth}`}
              </span>
            </>
          ) : (
            <>
              <span className="sr-ctx-swatches">
                {targets.slice(0, 5).map((t) => (
                  <i
                    key={t.id}
                    style={{ background: beliefVecColor(t.bx, t.by, 1) }}
                  />
                ))}
              </span>
              <strong>{targets.length} Agents Selected</strong>
            </>
          )}
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close menu">
          ×
        </button>
      </div>

      <div className="sr-ctx-sliders">
        <OverrideSlider
          label="Trust in confident people"
          leftHint="0% Skeptic"
          rightHint="100% Deferrer"
          summary={certSum}
          globalVal={params.certaintyFeedback}
          onChange={(v) => onSetOverrides(activeIds, { certaintyTrust: v })}
          onReset={() => onSetOverrides(activeIds, { certaintyTrust: null })}
        />
        <OverrideSlider
          label="Sensitivity to disagreement"
          leftHint="0% Barely matters"
          rightHint="100% Breaks trust"
          summary={bmsSum}
          globalVal={params.bmsSelectivity}
          onChange={(v) => onSetOverrides(activeIds, { bmsSelectivity: v })}
          onReset={() => onSetOverrides(activeIds, { bmsSelectivity: null })}
        />
        <OverrideSlider
          label="Mask Pressure (λᵢ)"
          leftHint="0% Honest"
          rightHint="100% Masked"
          summary={confSum}
          globalVal={params.conformityCost}
          onChange={(v) => onSetOverrides(activeIds, { conformityCost: v })}
          onReset={() => onSetOverrides(activeIds, { conformityCost: null })}
        />
      </div>

      <div className="sr-ctx-actions">
        <button
          type="button"
          className="sr-ctx-act"
          onClick={() => onAgentAction(activeIds, "certainty")}
          title="Collapse posterior variance σ² → 0.012 (anoint high conviction)"
        >
          ⚡ Sharp Certainty
        </button>
        <button
          type="button"
          className="sr-ctx-act"
          onClick={() => onAgentAction(activeIds, "doubt")}
          title="Raise posterior variance σ² → 0.65 (open to peers & reality)"
        >
          ☁ Seed Doubt
        </button>
        <button
          type="button"
          className="sr-ctx-act"
          onClick={() => onAgentAction(activeIds, "flip_belief")}
          title="Flip private belief b → −b (keeps mask s initially)"
        >
          ⇄ Flip Belief (−b)
        </button>
        <button
          type="button"
          className={`sr-ctx-act${anyTargetCustom ? " warn" : ""}`}
          disabled={!anyTargetCustom}
          onClick={() => onAgentAction(activeIds, "reset_overrides")}
          title="Revert all per-node overrides back to global sliders"
        >
          ↺ Reset Global
        </button>
      </div>

      <div className="sr-ctx-foot">
        {single && clusterPeers.length > 1 && clusterPeers.length < snapshot.metrics.aliveCount && (
          <button
            type="button"
            className="sr-ctx-foot-btn"
            onClick={() => onSelectIds(clusterPeers)}
          >
            Select Cluster ({clusterPeers.length})
          </button>
        )}
        <button
          type="button"
          className="sr-ctx-foot-btn"
          onClick={() => {
            onSelectIds([]);
            onClose();
          }}
        >
          Clear Selection
        </button>
      </div>
    </div>
  );
}
