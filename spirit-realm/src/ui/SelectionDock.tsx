import type { ReactNode } from "react";
import { beliefVecColor, vecAngleDeg } from "./colorMap.js";
import {
  DockSlider,
  EntitySlider,
  LiveConfidenceSlider,
  type DockSliderSummary,
} from "./Controls.js";
import { AIF_ROLES } from "./mathRoles.js";
import type { AifRole, RealmAgent, RealmEntitySelection, RealmSnapshot } from "./realmTypes.js";

export interface SelectionOverrideSliderSpec {
  readonly key: string;
  readonly label: string;
  readonly leftHint: string;
  readonly rightHint: string;
  readonly summary: DockSliderSummary;
  readonly onChange: (val: number) => void;
  readonly onReset: () => void;
}

export interface UnifiedDockSliderSpec {
  readonly key: string;
  readonly label: string;
  readonly leftHint: string;
  readonly rightHint: string;
  readonly globalValue: number;
  readonly onGlobalChange: (val: number) => void;
  readonly explainOpen?: boolean;
  readonly onExplain?: (from: HTMLElement) => void;
  readonly overrideNote?: {
    readonly count: number;
    readonly total: number;
    readonly onApplyAll: () => void;
  };
  readonly perAgentOverride?: SelectionOverrideSliderSpec;
}

export interface PhaseColumnSpec {
  readonly role: "world" | "sense" | "internal" | "active";
  readonly title: string;
  readonly sliders: readonly UnifiedDockSliderSpec[];
}

export interface PaintBrushProps {
  readonly radius: number;
  readonly strength: number;
  readonly bx: number;
  readonly by: number;
  readonly onChangeRadius: (r: number) => void;
  readonly onChangeStrength: (s: number) => void;
  readonly onChangeBelief: (bx: number, by: number) => void;
  readonly onFlipBelief: () => void;
  readonly onClosePaint: () => void;
}

export interface RealityPatchProps {
  readonly onUpdatePatch: (patch: {
    radius?: number;
    strength?: number;
    bx?: number;
    by?: number;
    active?: boolean;
  }) => void;
}

export interface DockPresetItem {
  readonly id: string;
  readonly label: string;
  readonly summary?: string;
}

interface Props {
  selectedIds: number[];
  selectedEntity: RealmEntitySelection | null;
  snapshot: RealmSnapshot;
  populationCount: number;
  customAgentCount: number;
  centerOffsetPx: number;
  phaseColumns: readonly PhaseColumnSpec[];
  presets?: readonly DockPresetItem[];
  activePreset?: string | null;
  onSelectPreset?: (id: string) => void;
  loopOpen: boolean;
  loopEnabled: boolean;
  onToggleLoopBreakout: () => void;
  loopBreakout?: ReactNode;
  highlightedRole?: AifRole | null;
  collapsed: boolean;
  onToggleCollapse: () => void;
  sigma2ToConfidence: (sigma2: number) => number;
  confidenceToSigma2: (conf: number) => number;
  onClearSelection: () => void;
  onSelectIds: (ids: number[]) => void;
  onFlipBelief: (ids: number[]) => void;
  onResetOverrides: (ids: number[]) => void;
  onDragConfidence: (ids: number[] | null, confidence?: number) => void;
  onPinConfidence: (ids: number[], pinned: boolean, confidence?: number) => void;
  realityProps?: RealityPatchProps;
  paintProps?: PaintBrushProps;
}

function formatPopulationCount(count: number): string {
  if (count >= 1_000_000) return "1M";
  if (count >= 1_000) return `${Math.round(count / 1000)}k`;
  return String(count);
}

function roleWord(a: RealmAgent, isLeader: boolean): string {
  const tagPrefix =
    a.groupTag === "cult"
      ? "Cult · "
      : a.groupTag === "mainstream"
        ? "Mainstream · "
        : a.groupTag === "outsider"
          ? "Outsider · "
          : "";
  if (isLeader) return `${tagPrefix}Leader`;
  if (a.maskGap > 0.16) return `${tagPrefix}Masking`;
  if (a.inTrust < 0.14 && a.outTrust < 0.18) return `${tagPrefix}Independent`;
  return a.tierDepth > 0 ? `${tagPrefix}Follower · tier ${a.tierDepth}` : `${tagPrefix}Peer`;
}

export function SelectionDock({
  selectedIds,
  selectedEntity,
  snapshot,
  populationCount,
  customAgentCount,
  centerOffsetPx,
  phaseColumns,
  presets = [],
  activePreset = null,
  onSelectPreset,
  loopOpen,
  loopEnabled,
  onToggleLoopBreakout,
  loopBreakout,
  highlightedRole = null,
  collapsed,
  onToggleCollapse,
  sigma2ToConfidence,
  confidenceToSigma2,
  onClearSelection,
  onSelectIds,
  onFlipBelief,
  onResetOverrides,
  onDragConfidence,
  onPinConfidence,
  realityProps,
  paintProps,
}: Props) {
  const dockStyle = {
    left: `calc(50% + ${centerOffsetPx}px)`,
    width: "min(1080px, calc(100vw - 320px))",
  };
  const toolDockStyle = {
    left: `calc(50% + ${centerOffsetPx}px)`,
    width: "min(760px, calc(100vw - 320px))",
  };

  if (selectedEntity?.kind === "paint" && paintProps) {
    const deg = vecAngleDeg(paintProps.bx, paintProps.by);
    const mag = Math.max(0.92, Math.hypot(paintProps.bx, paintProps.by));
    return (
      <section
        className="sr-sel-dock is-selecting"
        style={toolDockStyle}
        data-unified-dock=""
        aria-label="Paint World Brush controls"
      >
        {loopOpen && loopBreakout}
        <div className="sr-sel-top">
          <div className="sr-sel-top-left">
            <span className="sr-sel-name">
              <span
                className="dot diamond"
                style={{ background: beliefVecColor(paintProps.bx, paintProps.by, 1) }}
              />
              <strong>Paint world</strong>
            </span>
            <span className="sr-sel-state">Drag directly across the canvas to sculpt ground truth</span>
          </div>
          <div className="sr-sel-top-right">
            <button
              type="button"
              className="sr-close-btn"
              onClick={paintProps.onClosePaint}
              title="Exit Paint World brush (Esc)"
              aria-label="Exit Paint World brush"
            >
              ×
            </button>
          </div>
        </div>

        <div className="sr-sel-sliders">
          <EntitySlider
            label="Brush size"
            valueLabel={paintProps.radius.toFixed(2)}
            leftHint="Fine"
            rightHint="Wide"
            min={0.12}
            max={0.48}
            step={0.02}
            value={paintProps.radius}
            onChange={paintProps.onChangeRadius}
          />
          <EntitySlider
            label="Colour / view"
            valueLabel=""
            leftHint="Drag to pick the painted belief hue"
            rightHint=""
            min={0}
            max={358}
            step={2}
            value={deg}
            onChange={(nextDeg) => {
              const rad = (nextDeg * Math.PI) / 180;
              paintProps.onChangeBelief(Math.cos(rad) * mag, Math.sin(rad) * mag);
            }}
          />
          <EntitySlider
            label="Strength"
            valueLabel={`${Math.round(paintProps.strength * 100)}%`}
            leftHint="Gentle tint"
            rightHint="Strong reset"
            min={0.15}
            max={0.9}
            step={0.05}
            value={paintProps.strength}
            onChange={paintProps.onChangeStrength}
          />
        </div>

        <div className="sr-sel-actions">
          <div className="sr-sel-actions-main">
            <button type="button" className="sr-sel-act" onClick={paintProps.onFlipBelief}>
              Flip colour
            </button>
            <button type="button" className="sr-sel-act" onClick={paintProps.onClosePaint}>
              Done painting
            </button>
          </div>
        </div>
      </section>
    );
  }

  if (selectedEntity?.kind === "reality" && snapshot.patch.active && realityProps) {
    const p = snapshot.patch;
    const deg = vecAngleDeg(p.bx, p.by);
    const mag = Math.max(0.92, Math.hypot(p.bx, p.by));
    return (
      <section
        className="sr-sel-dock is-selecting"
        style={toolDockStyle}
        data-unified-dock=""
        aria-label="Reality source controls"
      >
        {loopOpen && loopBreakout}
        <div className="sr-sel-top">
          <div className="sr-sel-top-left">
            <span className="sr-sel-name">
              <span
                className="sr-mind-swatch"
                style={{
                  width: 10,
                  height: 10,
                  background: beliefVecColor(p.bx, p.by, 1),
                  borderColor: "#f8fafc",
                }}
              />
              <strong>Reality source</strong>
            </span>
            <span className="sr-sel-state">Local outside evidence felt by nearby open-eyed agents</span>
          </div>
          <div className="sr-sel-top-right">
            <button
              type="button"
              className="sr-close-btn"
              onClick={onClearSelection}
              title="Close reality controls (Esc)"
              aria-label="Close reality controls"
            >
              ×
            </button>
          </div>
        </div>

        <div className="sr-sel-sliders">
          <EntitySlider
            label="Reach"
            valueLabel={p.radius.toFixed(2)}
            leftHint="Local"
            rightHint="Broad"
            min={0.1}
            max={0.42}
            step={0.01}
            value={p.radius}
            onChange={(v) => realityProps.onUpdatePatch({ radius: v })}
          />
          <EntitySlider
            label="View"
            valueLabel=""
            leftHint="Drag to change the evidence colour"
            rightHint=""
            min={0}
            max={358}
            step={2}
            value={deg}
            onChange={(nextDeg) => {
              const rad = (nextDeg * Math.PI) / 180;
              realityProps.onUpdatePatch({
                bx: Math.cos(rad) * mag,
                by: Math.sin(rad) * mag,
              });
            }}
          />
          <EntitySlider
            label="Strength"
            valueLabel={p.strength.toFixed(1)}
            leftHint="Whisper"
            rightHint="Undeniable"
            min={0.5}
            max={6.0}
            step={0.1}
            value={p.strength}
            onChange={(v) => realityProps.onUpdatePatch({ strength: v })}
          />
        </div>

        <div className="sr-sel-actions">
          <div className="sr-sel-actions-main">
            <button
              type="button"
              className="sr-sel-act"
              onClick={() => realityProps.onUpdatePatch({ bx: -p.bx, by: -p.by })}
            >
              Flip view
            </button>
            <button
              type="button"
              className="sr-sel-act danger"
              onClick={() => {
                realityProps.onUpdatePatch({ active: false });
                onClearSelection();
              }}
            >
              Remove
            </button>
          </div>
        </div>
      </section>
    );
  }

  const targets: RealmAgent[] = [];
  const targetIds: number[] = [];
  let anyCustom = false;
  let sumMask = 0;
  let sumGate = 0;
  let sumEmp = 0;
  let sumVit = 0;
  let vitCount = 0;
  for (let i = 0; i < selectedIds.length; i++) {
    const a = snapshot.agents[selectedIds[i]!];
    if (!a || !a.alive) continue;
    targets.push(a);
    targetIds.push(a.id);
    if (a.hasCustomOverrides) anyCustom = true;
    sumMask += a.maskGap;
    sumGate += a.gate;
    sumEmp += a.empowerment;
    if (a.vitality !== undefined) {
      sumVit += a.vitality;
      vitCount += 1;
    }
  }
  const isSelecting = targets.length > 0;
  const single = targets.length === 1 ? targets[0]! : null;
  const avgMask = isSelecting ? sumMask / targets.length : 0;
  const avgGate = isSelecting ? sumGate / targets.length : 0;
  const avgEmp = isSelecting ? sumEmp / targets.length : 0;
  const avgVit = vitCount > 0 ? sumVit / vitCount : null;

  const clusterPeers = single
    ? snapshot.agents
        .filter(
          (a) =>
            a.alive &&
            (single.groupTag ? a.groupTag === single.groupTag : a.clusterId === single.clusterId),
        )
        .map((a) => a.id)
    : [];

  const visiblePresets = isSelecting
    ? presets.filter((p) => p.id !== "solo" && (targets.length >= 2 || p.id !== "cult_vs_mainstream"))
    : presets;

  const presetStrip =
    visiblePresets.length > 0 && onSelectPreset ? (
      <div
        className={`sr-dock-presets${isSelecting ? " in-selection" : ""}`}
        role="group"
        aria-label={
          isSelecting
            ? `Apply preset to selected ${single ? `Agent #${single.id}` : `${targets.length} agents`}`
            : "Apply preset to all agents"
        }
      >
        {isSelecting && (
          <span className="sr-dock-presets-label">
            Preset → {single ? `#${single.id}` : `${targets.length} selected`}
          </span>
        )}
        <div className="sr-dock-presets-chips">
          {visiblePresets.map((pr) => (
            <button
              key={pr.id}
              type="button"
              className={`sr-dock-preset-chip${!isSelecting && activePreset === pr.id ? " active" : ""}`}
              onClick={() => onSelectPreset(pr.id)}
              title={
                isSelecting
                  ? `Apply ${pr.label} settings to ${single ? `Agent #${single.id}` : `these ${targets.length} agents`}`
                  : pr.summary ?? pr.label
              }
            >
              {pr.label}
            </button>
          ))}
        </div>
      </div>
    ) : null;

  return (
    <section
      className={`sr-sel-dock sr-unified-dock${isSelecting ? " is-selecting" : ""}${collapsed ? " is-collapsed" : ""}`}
      style={dockStyle}
      data-unified-dock=""
      aria-label={
        single
          ? `Controls for Agent #${single.id}`
          : isSelecting
            ? `Controls for ${targets.length} selected agents`
            : `Global controls for all ${formatPopulationCount(populationCount)} agents`
      }
    >
      {loopOpen && loopBreakout}

      <div className="sr-sel-top">
        <div className="sr-sel-top-left">
          {!isSelecting ? (
            <>
              <span className="sr-dock-scope-pill">
                Editing: <strong>All {formatPopulationCount(populationCount)} agents</strong>
              </span>
              {customAgentCount > 0 && (
                <span
                  className="sr-dock-custom-pill"
                  title={`${customAgentCount} agents have custom per-agent overrides`}
                >
                  {customAgentCount} custom
                </span>
              )}
              {presetStrip}
            </>
          ) : (
            <>
              <span className="sr-dock-scope-pill selecting">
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
                    <strong>Editing: Agent #{single.id}</strong>
                    <span className="sr-sel-role">
                      ·{" "}
                      {roleWord(
                        single,
                        snapshot.metrics.apexId === single.id &&
                          snapshot.metrics.hierarchyAsymmetry > 0.19,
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
                    <strong>Editing: {targets.length} agents</strong>
                  </span>
                )}
              </span>

              <span className="sr-sel-facts">
                <span>
                  <em>Speech</em>{" "}
                  {avgMask < 0.16 ? "matches belief" : `masks belief (${Math.round(avgMask * 100)}%)`}
                </span>
                <span>
                  <em>Openness</em> {Math.round(avgGate * 100)}%
                </span>
                <span>
                  <em>Agency</em> {Math.round(avgEmp * 100)}%
                </span>
                {snapshot.needsEnabled && avgVit !== null && (
                  <span style={{ color: avgVit >= 0.45 ? "#34d399" : "#f59e0b" }}>
                    <em>Vitality</em> {Math.round(avgVit * 100)}%
                  </span>
                )}
              </span>
            </>
          )}
        </div>

        <div className="sr-sel-top-right">
          {isSelecting && (
            <div className="sr-sel-header-actions">
              <button
                type="button"
                className="sr-sel-act"
                onClick={() => onFlipBelief(targetIds)}
                title="Turn this agent's private belief to the opposite"
              >
                Flip view
              </button>
              {single &&
                clusterPeers.length > 1 &&
                clusterPeers.length < snapshot.metrics.aliveCount && (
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
                  onClick={() => onResetOverrides(targetIds)}
                  title="Drop custom settings and follow the group sliders again"
                >
                  Reset
                </button>
              )}
              <button
                type="button"
                className="sr-sel-clear-pill"
                onClick={onClearSelection}
                title="Clear selection and return to all agents (Esc)"
                aria-label="Clear selection (Esc · All)"
              >
                <span className="sr-sel-clear-hint">Esc · All</span>
                <span aria-hidden="true">×</span>
              </button>
              <span className="sr-dock-head-sep" aria-hidden="true" />
            </div>
          )}

          <button
            type="button"
            className={`sr-dock-loop-btn${loopOpen ? " open" : ""}${!loopEnabled ? " loop-off" : ""}`}
            onClick={onToggleLoopBreakout}
            aria-expanded={loopOpen}
            title={
              loopEnabled
                ? "Inspect the Active Inference Loop"
                : "Active Inference Loop is OFF (click to inspect or turn on)"
            }
          >
            <span className="sr-dock-loop-q" aria-hidden="true">
              ?
            </span>
            <span>Loop</span>
            <span
              className={`sr-dock-loop-dot${loopEnabled ? " on" : " off"}`}
              aria-hidden="true"
            />
          </button>

          <button
            type="button"
            className="sr-dock-collapse-btn"
            onClick={onToggleCollapse}
            aria-expanded={!collapsed}
            aria-label={collapsed ? "Expand control dock" : "Collapse control dock"}
            title={collapsed ? "Expand control dock" : "Collapse control dock"}
          >
            {collapsed ? "▴" : "▾"}
          </button>
        </div>
      </div>

      {isSelecting && presetStrip}

      {!collapsed && (
        <div className="sr-dock-body">
          {isSelecting && (
            <LiveConfidenceSlider
              compact
              targets={targets}
              sigma2ToConfidence={sigma2ToConfidence}
              confidenceToSigma2={confidenceToSigma2}
              onDragConfidence={onDragConfidence}
              onPinConfidence={onPinConfidence}
            />
          )}

          <div className="sr-dock-phases">
            {phaseColumns.map((col) => {
              const roleMeta = AIF_ROLES[col.role];
              const isHighlighted =
                loopOpen && (highlightedRole === col.role || highlightedRole === "energy");
              return (
                <div
                  key={col.role}
                  className={`sr-dock-phase${isHighlighted ? " highlighted" : ""}`}
                  style={
                    isHighlighted
                      ? {
                          borderColor: roleMeta.border,
                          background: roleMeta.tint,
                        }
                      : undefined
                  }
                >
                  <div className="sr-dock-phase-head" style={{ color: roleMeta.color }}>
                    <span>{col.title}</span>
                  </div>
                  <div className="sr-dock-slider-list">
                    {col.sliders.map((sl) => {
                      if (isSelecting) {
                        if (sl.perAgentOverride) {
                          return (
                            <DockSlider
                              key={sl.key}
                              label={sl.label}
                              leftHint={sl.leftHint}
                              rightHint={sl.rightHint}
                              summary={sl.perAgentOverride.summary}
                              onChange={sl.perAgentOverride.onChange}
                              onReset={sl.perAgentOverride.onReset}
                              explainOpen={sl.explainOpen}
                              onExplain={sl.onExplain}
                            />
                          );
                        }
                        return (
                          <DockSlider
                            key={sl.key}
                            label={sl.label}
                            leftHint={sl.leftHint}
                            rightHint={sl.rightHint}
                            value={sl.globalValue}
                            onChange={sl.onGlobalChange}
                            scopeBadge="World"
                            muted
                            title="Global setting — applies to the whole world"
                            explainOpen={sl.explainOpen}
                            onExplain={sl.onExplain}
                          />
                        );
                      }
                      return (
                        <DockSlider
                          key={sl.key}
                          label={sl.label}
                          leftHint={sl.leftHint}
                          rightHint={sl.rightHint}
                          value={sl.globalValue}
                          onChange={sl.onGlobalChange}
                          overrideNote={sl.overrideNote}
                          explainOpen={sl.explainOpen}
                          onExplain={sl.onExplain}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
