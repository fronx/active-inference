import { beliefVecColor, vecAngleDeg } from "./colorMap.js";
import {
  DockSlider,
  EntitySlider,
  LiveConfidenceSlider,
  type DockSliderSummary,
} from "./Controls.js";
import type { RealmAgent, RealmEntitySelection, RealmSnapshot } from "./realmTypes.js";

export interface SelectionOverrideSliderSpec {
  readonly key: string;
  readonly label: string;
  readonly leftHint: string;
  readonly rightHint: string;
  readonly summary: DockSliderSummary;
  readonly onChange: (val: number) => void;
  readonly onReset: () => void;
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

interface Props {
  selectedIds: number[];
  selectedEntity: RealmEntitySelection | null;
  snapshot: RealmSnapshot;
  centerOffsetPx: number;
  leftPanelInsetPx?: number;
  sigma2ToConfidence: (sigma2: number) => number;
  confidenceToSigma2: (conf: number) => number;
  buildOverrideSliders: (targets: readonly RealmAgent[]) => readonly SelectionOverrideSliderSpec[];
  onClearSelection: () => void;
  onSelectIds: (ids: number[]) => void;
  onFlipBelief: (ids: number[]) => void;
  onResetOverrides: (ids: number[]) => void;
  onDragConfidence: (ids: number[] | null, confidence?: number) => void;
  onPinConfidence: (ids: number[], pinned: boolean, confidence?: number) => void;
  realityProps?: RealityPatchProps;
  paintProps?: PaintBrushProps;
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
  centerOffsetPx,
  leftPanelInsetPx = 344,
  sigma2ToConfidence,
  confidenceToSigma2,
  buildOverrideSliders,
  onClearSelection,
  onSelectIds,
  onFlipBelief,
  onResetOverrides,
  onDragConfidence,
  onPinConfidence,
  realityProps,
  paintProps,
}: Props) {
  const sideTotal = leftPanelInsetPx + 314 + 24;
  const dockStyle = {
    left: `calc(50% + ${centerOffsetPx}px)`,
    width: `min(716px, max(440px, calc(100vw - ${sideTotal}px)))`,
  };

  if (selectedEntity?.kind === "paint" && paintProps) {
    const deg = vecAngleDeg(paintProps.bx, paintProps.by);
    const mag = Math.max(0.92, Math.hypot(paintProps.bx, paintProps.by));
    return (
      <section className="sr-sel-dock" style={dockStyle} aria-label="Paint World Brush controls">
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
      <section className="sr-sel-dock" style={dockStyle} aria-label="Reality source controls">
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

  const targets = selectedIds
    .map((id) => snapshot.agents[id])
    .filter((a): a is RealmAgent => Boolean(a && a.alive));
  if (targets.length === 0) return null;

  const targetIds = targets.map((a) => a.id);
  const single = targets.length === 1 ? targets[0]! : null;
  const anyCustom = targets.some((a) => a.hasCustomOverrides);
  const avgMask = targets.reduce((s, a) => s + a.maskGap, 0) / targets.length;
  const avgGate = targets.reduce((s, a) => s + a.gate, 0) / targets.length;
  const avgEmp = targets.reduce((s, a) => s + a.empowerment, 0) / targets.length;

  const clusterPeers = single
    ? snapshot.agents
        .filter(
          (a) =>
            a.alive &&
            (single.groupTag ? a.groupTag === single.groupTag : a.clusterId === single.clusterId),
        )
        .map((a) => a.id)
    : [];

  const overrideSliders = buildOverrideSliders(targets);

  return (
    <section
      className="sr-sel-dock"
      style={dockStyle}
      aria-label={
        single ? `Selected Agent #${single.id} detail controls` : `${targets.length} selected agents controls`
      }
    >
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
                  snapshot.metrics.apexId === single.id && snapshot.metrics.hierarchyAsymmetry > 0.19,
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

      <LiveConfidenceSlider
        targets={targets}
        sigma2ToConfidence={sigma2ToConfidence}
        confidenceToSigma2={confidenceToSigma2}
        onDragConfidence={onDragConfidence}
        onPinConfidence={onPinConfidence}
      />

      {overrideSliders.length > 0 && (
        <div className="sr-sel-sliders">
          {overrideSliders.map((sl) => (
            <DockSlider
              key={sl.key}
              label={sl.label}
              leftHint={sl.leftHint}
              rightHint={sl.rightHint}
              summary={sl.summary}
              onChange={sl.onChange}
              onReset={sl.onReset}
            />
          ))}
        </div>
      )}

      <div className="sr-sel-actions">
        <div className="sr-sel-actions-main">
          <button
            type="button"
            className="sr-sel-act"
            onClick={() => onFlipBelief(targetIds)}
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
              onClick={() => onResetOverrides(targetIds)}
              title="Drop custom settings and follow the group sliders again"
            >
              Use group settings
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
