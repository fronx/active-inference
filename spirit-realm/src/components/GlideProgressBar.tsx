import { useState } from "react";
import { LAB_DIAL_META, type FieldParams } from "../engine/fieldEngine";

export interface GlideDialDelta {
  key: keyof FieldParams;
  label: string;
  shortLabel: string;
  from: number;
  to: number;
  current: number;
  changed: boolean;
}

export interface GlideViewState {
  id: string;
  fromLabel?: string;
  label: string;
  progress: number;
  autoPlaying: boolean;
  holdPaused: boolean;
  scrubbing: boolean;
  dials: GlideDialDelta[];
  beaconChange: string | null;
}

interface Props {
  glide: GlideViewState | null;
  params: FieldParams;
  /** In Learn AIF we show the expandable Full Lab Dials drawer; in Full Lab the real sliders sit right below. */
  showDetailsDrawer?: boolean;
  onScrubStart: () => void;
  onScrub: (progress: number) => void;
  onScrubEnd: () => void;
  onToggleHold: () => void;
  onReplay: () => void;
  onChangeParams?: (patch: Partial<FieldParams>) => void;
  onOpenLab?: () => void;
}

export function GlideProgressBar({
  glide,
  params,
  showDetailsDrawer = true,
  onScrubStart,
  onScrub,
  onScrubEnd,
  onToggleHold,
  onReplay,
  onChangeParams,
  onOpenLab,
}: Props) {
  const [expanded, setExpanded] = useState(false);

  // If no glide has been triggered yet (e.g. fresh load on Step 01), still offer a compact
  // collapsible "Full Lab Dials" peek in Learn AIF so every step connects clearly to the Full Lab!
  if (!glide) {
    if (!showDetailsDrawer) return null;
    const coreDials = LAB_DIAL_META.filter((d) => d.core);
    return (
      <div className={`sr-glide-card idle${expanded ? " open" : ""}`}>
        <div className="sr-glide-head">
          <button
            type="button"
            className="sr-glide-expand-row"
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
          >
            <span className="sr-pip-caret">{expanded ? "▾" : "▸"}</span>
            <span className="sr-glide-title">
              <strong>Full Lab Dials</strong>{" "}
              <span className="sr-glide-sub">(live behind this step)</span>
            </span>
          </button>
          {onOpenLab && (
            <button
              type="button"
              className="sr-glide-lab-link"
              onClick={onOpenLab}
              title="Open all controls in Full Lab"
            >
              Lab ↗
            </button>
          )}
        </div>
        {expanded && (
          <div className="sr-glide-dials">
            {coreDials.map((meta) => {
              const cur = (params[meta.key] as number) ?? 0;
              return (
                <div key={meta.key} className="sr-glide-dial-row">
                  <div className="sr-glide-dial-head">
                    <span>{meta.shortLabel}</span>
                    <strong>{Math.round(cur * 100)}%</strong>
                  </div>
                  <div className="sr-glide-dial-track">
                    <div
                      className="sr-glide-dial-fill"
                      style={{ width: `${Math.round(cur * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  }

  const pct = Math.round(glide.progress * 100);
  const isRunning = glide.autoPlaying && !glide.scrubbing && glide.progress < 0.999;
  const isDone = glide.progress >= 0.999 && !glide.scrubbing;
  const changedDials = glide.dials.filter((d) => d.changed);
  const displayDials = glide.dials.filter(
    (d) => d.changed || LAB_DIAL_META.some((m) => m.key === d.key && m.core),
  );

  return (
    <div
      className={`sr-glide-card${isRunning ? " running" : ""}${glide.scrubbing ? " scrubbing" : ""}${expanded ? " open" : ""}`}
    >
      <div className="sr-glide-head">
        <div className="sr-glide-label-wrap">
          <span className={`sr-glide-dot${isRunning ? " live" : isDone ? " done" : " hold"}`} />
          <span className="sr-glide-title">
            {glide.fromLabel ? (
              <>
                <span className="sr-glide-from">{glide.fromLabel}</span>
                {" → "}
                <strong>{glide.label}</strong>
              </>
            ) : (
              <>
                {glide.scrubbing
                  ? "Scrubbing → "
                  : isDone
                    ? "Glided → "
                    : glide.holdPaused
                      ? "Held → "
                      : "Gliding → "}
                <strong>{glide.label}</strong>
              </>
            )}
          </span>
        </div>

        <div className="sr-glide-controls">
          <span className="sr-glide-pct">{pct}%</span>
          <button
            type="button"
            className="sr-glide-icon-btn"
            onClick={onToggleHold}
            title={
              isRunning
                ? "Hold glide at current position"
                : isDone
                  ? "Replay glide from 0%"
                  : "Resume gliding to 100%"
            }
            aria-label={isRunning ? "Hold glide" : "Resume glide"}
          >
            {isRunning ? "⏸" : "▶"}
          </button>
          <button
            type="button"
            className="sr-glide-icon-btn"
            onClick={onReplay}
            title="Reset glide to 0% and run again"
            aria-label="Replay glide from start"
          >
            ↺
          </button>
          {showDetailsDrawer && (
            <button
              type="button"
              className={`sr-glide-dials-btn${expanded ? " active" : ""}`}
              onClick={() => setExpanded((v) => !v)}
              aria-expanded={expanded}
              title="Inspect which Full Lab sliders this transition moves"
            >
              {expanded ? "▾" : "▸"} {changedDials.length > 0 ? `${changedDials.length} dials` : "Dials"}
            </button>
          )}
        </div>
      </div>

      {/* Scrubbable Auto-Advancing Progress Slider (grab & hold anywhere, drag back to 0% & release to watch again!) */}
      <div className="sr-glide-slider-wrap">
        <div className="sr-glide-progress-bg">
          <div className="sr-glide-progress-fill" style={{ width: `${pct}%` }} />
        </div>
        <input
          type="range"
          className="sr-glide-range"
          min={0}
          max={1}
          step={0.01}
          value={glide.progress}
          aria-label={`Transition progress to ${glide.label}`}
          title="Grab & hold to inspect any point; drag back & release to watch it glide again"
          onPointerDown={onScrubStart}
          onChange={(e) => onScrub(parseFloat(e.target.value))}
          onPointerUp={onScrubEnd}
          onPointerCancel={onScrubEnd}
          onBlur={onScrubEnd}
        />
      </div>

      {/* Expandable Full Lab Dials Breakdown (connects every Learn AIF step straight to the Full Lab!) */}
      {showDetailsDrawer && expanded && (
        <div className="sr-glide-dials">
          <div className="sr-glide-dials-head">
            <span>Full Lab Dials ({changedDials.length} moving)</span>
            {onOpenLab && (
              <button type="button" className="sr-glide-lab-link" onClick={onOpenLab}>
                Open Full Lab ↗
              </button>
            )}
          </div>
          {displayDials.map((d) => {
            const curPct = Math.round(d.current * 100);
            const fromPct = Math.round(d.from * 100);
            const toPct = Math.round(d.to * 100);
            const dirUp = toPct > fromPct;
            return (
              <div
                key={d.key}
                className={`sr-glide-dial-row${d.changed ? " moving" : " steady"}`}
              >
                <div className="sr-glide-dial-head">
                  <span title={d.label}>{d.shortLabel}</span>
                  <span className="sr-glide-dial-nums">
                    {d.changed ? (
                      <>
                        <em>
                          {fromPct}% {dirUp ? "↗" : "↘"} {toPct}%
                        </em>
                        <strong>{curPct}%</strong>
                      </>
                    ) : (
                      <strong>{curPct}%</strong>
                    )}
                  </span>
                </div>
                <div className="sr-glide-dial-track">
                  {d.changed && (
                    <div
                      className="sr-glide-dial-target"
                      style={{ left: `${toPct}%` }}
                      title={`Target: ${toPct}%`}
                    />
                  )}
                  <div
                    className={`sr-glide-dial-fill${d.changed ? " moving" : ""}`}
                    style={{ width: `${curPct}%` }}
                  />
                  {onChangeParams && (
                    <input
                      type="range"
                      className="sr-glide-dial-input"
                      min={0}
                      max={1}
                      step={0.02}
                      value={d.current}
                      aria-label={d.label}
                      onChange={(e) =>
                        onChangeParams({ [d.key]: parseFloat(e.target.value) } as Partial<FieldParams>)
                      }
                    />
                  )}
                </div>
              </div>
            );
          })}
          {glide.beaconChange && (
            <div className="sr-glide-beacon-note">
              <span>Beacon:</span> <strong>{glide.beaconChange}</strong>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
