/**
 * Shared Level-1 UI Controls (`src/ui/Controls.tsx`) reused across
 * Spirit Realm (Level 1c), Level 1b, and Level 2.
 *
 * Strictly ZERO imports from `../engine/*`.
 */

import { useEffect, useRef, useState } from "react";
import { certaintyWord, clamp } from "./colorMap.js";
import { AIF_ROLES } from "./mathRoles.js";
import type { AifRole, RealmPresetChip } from "./realmTypes.js";

export function StageHead({ role, children }: { role: AifRole; children: string }) {
  return (
    <div className="sr-flat-stage" style={{ color: AIF_ROLES[role].color }}>
      {children}
    </div>
  );
}

export function ExplainButton({
  open,
  onClick,
}: {
  open?: boolean;
  onClick: (from: HTMLElement) => void;
}) {
  return (
    <button
      type="button"
      className={`sr-explain-btn${open ? " open" : ""}`}
      onClick={(e) => onClick(e.currentTarget)}
      aria-pressed={open}
      aria-label="How does this work?"
      title="How does this work?"
    >
      ?
    </button>
  );
}

export function MarkedSlider({
  label,
  value,
  left,
  right,
  valueLabel,
  step = 0.02,
  disabled,
  onChange,
  explainOpen,
  onExplain,
  overrideNote,
}: {
  label: string;
  value: number;
  left: string;
  right: string;
  valueLabel?: string;
  step?: number;
  disabled?: boolean;
  onChange: (v: number) => void;
  explainOpen?: boolean;
  onExplain?: (from: HTMLElement) => void;
  overrideNote?: {
    readonly count: number;
    readonly total: number;
    readonly onApplyAll: () => void;
  };
}) {
  const safeVal = clamp(value, 0, 1);
  return (
    <div className={`sr-marked-slider${disabled ? " disabled" : ""}`}>
      <div className="sr-marked-slider-head">
        <span className="sr-marked-label">
          {label}
          {onExplain && <ExplainButton open={explainOpen} onClick={onExplain} />}
        </span>
        <strong>{valueLabel ?? `${Math.round(safeVal * 100)}%`}</strong>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={step}
        value={safeVal}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-marked-ends">
        <span>{left}</span>
        <span>{right}</span>
      </div>
      {overrideNote && overrideNote.count > 0 && (
        <div className="sr-marked-override-row">
          <span
            className="sr-marked-override-pill"
            title={`${overrideNote.count} of ${overrideNote.total} agents have custom per-agent overrides for this setting`}
          >
            {overrideNote.count}/{overrideNote.total} custom
          </span>
          <span className="sr-marked-override-sep" aria-hidden="true">
            ·
          </span>
          <button
            type="button"
            className="sr-marked-override-apply"
            disabled={disabled}
            onClick={overrideNote.onApplyAll}
            title="Clear custom overrides for this setting and apply the current global value to every agent"
          >
            Apply to all
          </button>
        </div>
      )}
    </div>
  );
}

export function SwitchRow({
  label,
  hint,
  on,
  onToggle,
  explain,
}: {
  label: string;
  hint: string;
  on: boolean;
  onToggle: () => void;
  explain?: { open: boolean; onClick: (from: HTMLElement) => void };
}) {
  return (
    <div className="sr-switch-row">
      <span className="sr-switch-copy">
        <strong>
          {label}
          {explain && <ExplainButton open={explain.open} onClick={explain.onClick} />}
        </strong>
        <span>{hint}</span>
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        aria-label={label}
        className={`sr-switch${on ? " on" : ""}`}
        onClick={onToggle}
      >
        <span className="sr-switch-knob" />
      </button>
    </div>
  );
}

export function PresetChipBar({
  title = "Start from",
  chips,
  activeId,
  onSelect,
}: {
  title?: string;
  chips: readonly RealmPresetChip[];
  activeId: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <div className="sr-lab-preset-block">
      <div className="sr-chip-group-label">{title}</div>
      <div className="sr-quick-presets sr-compact-chips">
        {chips.map((c) => (
          <button
            key={c.id}
            type="button"
            className={`sr-chip${activeId === c.id ? " active" : ""}`}
            onClick={() => onSelect(c.id)}
            title={c.title}
          >
            {c.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export interface DockSliderSummary {
  readonly avg: number;
  readonly isCustom: boolean;
  readonly isMixed: boolean;
}

export function DockSlider({
  label,
  leftHint,
  rightHint,
  summary,
  value,
  onChange,
  onReset,
  explainOpen,
  onExplain,
  overrideNote,
  scopeBadge,
  muted = false,
  disabled = false,
  title,
}: {
  label: string;
  leftHint: string;
  rightHint: string;
  summary?: DockSliderSummary;
  value?: number;
  onChange: (v: number) => void;
  onReset?: () => void;
  explainOpen?: boolean;
  onExplain?: (from: HTMLElement) => void;
  overrideNote?: {
    readonly count: number;
    readonly total: number;
    readonly onApplyAll: () => void;
  };
  scopeBadge?: string;
  muted?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  const rawVal = summary ? summary.avg : (value ?? 0);
  const pct = Math.round(clamp(rawVal, 0, 1) * 100);
  const isCustom = summary?.isCustom ?? false;
  const rightText = `${pct}%`;

  return (
    <div
      className={`sr-sel-slider${isCustom ? " custom" : ""}${muted ? " is-global-muted" : ""}${disabled ? " disabled" : ""}`}
      title={title}
    >
      <div className="sr-sel-slider-head">
        <span className="sr-sel-slider-label-wrap">
          <span className="sr-sel-slider-label">{label}</span>
          {scopeBadge && <span className="sr-global-badge">{scopeBadge}</span>}
          {onExplain && <ExplainButton open={explainOpen} onClick={onExplain} />}
        </span>
        <span className="sr-ctx-slider-right">
          {summary?.isMixed && <em className="sr-ctx-mixed">mixed</em>}
          <strong>{rightText}</strong>
          {isCustom && onReset && (
            <button
              type="button"
              className="sr-ctx-reset-mini"
              onClick={onReset}
              title={`Reset ${label} back to the group setting`}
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
        value={clamp(rawVal, 0, 1)}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-ctx-slider-scale">
        <span>{leftHint}</span>
        <span>{rightHint}</span>
      </div>
      {overrideNote && overrideNote.count > 0 && (
        <div className="sr-marked-override-row">
          <span
            className="sr-marked-override-pill"
            title={`${overrideNote.count} of ${overrideNote.total} agents have custom per-agent overrides for this setting`}
          >
            {overrideNote.count}/{overrideNote.total} custom
          </span>
          <span className="sr-marked-override-sep" aria-hidden="true">
            ·
          </span>
          <button
            type="button"
            className="sr-marked-override-apply"
            disabled={disabled}
            onClick={overrideNote.onApplyAll}
            title="Clear custom overrides for this setting and apply the current global value to every agent"
          >
            Apply to all
          </button>
        </div>
      )}
    </div>
  );
}

export function EntitySlider({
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

export function LiveConfidenceSlider({
  targets,
  sigma2ToConfidence,
  confidenceToSigma2,
  onDragConfidence,
  onPinConfidence,
  compact = false,
}: {
  targets: readonly { readonly id: number; readonly sigma2: number; readonly pinnedSigma2: number | null }[];
  sigma2ToConfidence: (sigma2: number) => number;
  confidenceToSigma2: (conf: number) => number;
  onDragConfidence: (ids: number[] | null, confidence?: number) => void;
  onPinConfidence: (ids: number[], pinned: boolean, confidence?: number) => void;
  compact?: boolean;
}) {
  const [dragVal, setDragVal] = useState<number | null>(null);
  const draggingRef = useRef(false);
  const pointerDraggingRef = useRef(false);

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

  const targetIds: number[] = new Array(targets.length);
  let sumConf = 0;
  let minConf = Infinity;
  let maxConf = -Infinity;
  let anyPinned = false;
  let allPinned = targets.length > 0;
  for (let i = 0; i < targets.length; i++) {
    const a = targets[i]!;
    targetIds[i] = a.id;
    const conf = sigma2ToConfidence(a.sigma2);
    sumConf += conf;
    if (conf < minConf) minConf = conf;
    if (conf > maxConf) maxConf = conf;
    if (a.pinnedSigma2 !== null) anyPinned = true;
    else allPinned = false;
  }
  const avgConf = targets.length > 0 ? sumConf / targets.length : 0;
  const spread = targets.length > 1 ? maxConf - minConf : 0;

  const shownConf = dragVal !== null ? dragVal : avgConf;
  const shownSig2 = confidenceToSigma2(shownConf);
  const word = certaintyWord(shownSig2);
  const valueLabel = dragVal === null && spread > 0.12 ? `~${word}` : word;

  const rangeInput = (
    <input
      type="range"
      min={0}
      max={1}
      step={0.01}
      value={clamp(shownConf, 0, 1)}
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
  );

  const pinButton = (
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
  );

  if (compact) {
    const pctText = `${Math.round(clamp(shownConf, 0, 1) * 100)}%`;
    return (
      <div
        className={`sr-sel-slider sr-sel-live-conf compact${anyPinned ? " custom" : ""}${dragVal !== null ? " dragging" : ""}`}
      >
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
        <div className="sr-sel-live-track-wrap">
          <span className="sr-sel-live-end">Unsure</span>
          {rangeInput}
          <span className="sr-sel-live-end">Certain</span>
        </div>
        <span className="sr-ctx-slider-right">
          <strong title={`Current confidence: ${valueLabel} (${pctText})`}>{pctText}</strong>
          {pinButton}
        </span>
      </div>
    );
  }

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
          <strong title={`Current confidence: ${Math.round(shownConf * 100)}%`}>{valueLabel}</strong>
          {pinButton}
        </span>
      </div>
      {rangeInput}
      <div className="sr-ctx-slider-scale">
        <span>Unsure</span>
        <span>Certain</span>
      </div>
    </div>
  );
}

export function MeterRow({
  label,
  value,
  valueText,
  color,
}: {
  label: string;
  value: number;
  valueText?: string;
  color: string;
}) {
  const pct = Math.round(clamp(value, 0, 1) * 100);
  return (
    <div className="sr-l2-norm">
      <div className="sr-l2-norm-head">
        <span>{label}</span>
        <strong>{valueText ?? `${pct}%`}</strong>
      </div>
      <div className="sr-l2-norm-track">
        <div className="sr-l2-norm-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}
