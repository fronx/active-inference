import type { FieldTimelineEvent } from "../engine/fieldEngine";

interface Props {
  playing: boolean;
  speed: number;
  simTime: number;
  events: FieldTimelineEvent[];
  leftInsetPx?: number;
  onTogglePlay: () => void;
  onStep: () => void;
  onReset: () => void;
  onSpeed: (s: number) => void;
}

const SPEEDS = [0.25, 0.5, 1, 2];

export function TimelineDock({
  playing,
  speed,
  simTime,
  events,
  leftInsetPx = 372,
  onTogglePlay,
  onStep,
  onReset,
  onSpeed,
}: Props) {
  const latestEvent = events.length > 0 ? events[events.length - 1] : null;
  const recentEvents = events.slice(-2);

  return (
    <div className="sr-timeline" style={{ left: leftInsetPx }}>
      <div className="sr-tl-buttons">
        <button type="button" className="sr-tl-btn primary" onClick={onTogglePlay}>
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" className="sr-tl-btn" onClick={onStep} title="Advance one physics step">
          Step
        </button>
        <button type="button" className="sr-tl-btn" onClick={onReset} title="Reset current world">
          Reset
        </button>
      </div>

      <div className="sr-tl-scrubber">
        <div className="sr-tl-meta">
          <span className="sr-time-val">t = {simTime.toFixed(1)}s (live · zero reset)</span>
          <div className="sr-event-trail">
            {recentEvents.length === 0 && (
              <span className="sr-event-pill calm">Continuous Active Inference Field</span>
            )}
            {recentEvents.map((ev, idx) => (
              <span
                key={`${ev.step}-${idx}`}
                className={`sr-event-pill ${ev.kind}${ev === latestEvent ? " latest" : ""}`}
              >
                {ev.label}
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="sr-speed-group">
        {SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            className={`sr-speed-btn${speed === s ? " active" : ""}`}
            onClick={() => onSpeed(s)}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  );
}
