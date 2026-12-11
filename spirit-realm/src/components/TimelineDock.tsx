import type { RealmEvent } from "../engine/types";

interface Props {
  playing: boolean;
  speed: number;
  simTime: number;
  historyLen: number;
  scrubIndex: number | null;
  events: RealmEvent[];
  onTogglePlay: () => void;
  onStep: () => void;
  onReset: () => void;
  onSpeed: (s: number) => void;
  onScrub: (idx: number | null) => void;
}

const SPEEDS = [0.25, 1, 2];

export function TimelineDock({
  playing,
  speed,
  simTime,
  historyLen,
  scrubIndex,
  events,
  onTogglePlay,
  onStep,
  onReset,
  onSpeed,
  onScrub,
}: Props) {
  const maxIdx = Math.max(0, historyLen - 1);
  const currentIdx = scrubIndex !== null ? Math.min(scrubIndex, maxIdx) : maxIdx;
  const latestEvent = events.length > 0 ? events[events.length - 1] : null;

  return (
    <div className="sr-timeline">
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
        <input
          type="range"
          min={0}
          max={maxIdx}
          value={currentIdx}
          onChange={(e) => {
            const idx = Number(e.target.value);
            onScrub(idx >= maxIdx ? null : idx);
          }}
        />
        <div className="sr-tl-meta">
          <span className="sr-time-val">
            t = {simTime.toFixed(1)}s {scrubIndex !== null ? "(replay)" : "(live)"}
          </span>
          {latestEvent && <span className={`sr-event-pill ${latestEvent.kind}`}>{latestEvent.label}</span>}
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
