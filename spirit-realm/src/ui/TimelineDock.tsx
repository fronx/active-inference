import type { RefObject } from "react";

interface Props {
  playing: boolean;
  speed: number;
  simTime: number;
  timeRef?: RefObject<HTMLSpanElement | null>;
  onTogglePlay: () => void;
  onStep: () => void;
  onReset: () => void;
  onSpeed: (s: number) => void;
}

const SPEEDS = [0.25, 0.5, 1, 2];

/** Stopwatch format mm:ss.t (hours added past 60 min), e.g. 329.8 → "05:29.8" */
export function formatStopwatch(totalSec: number): string {
  const tenths = Math.floor(Math.max(0, totalSec) * 10);
  const t = tenths % 10;
  const secs = Math.floor(tenths / 10);
  const s = secs % 60;
  const m = Math.floor(secs / 60) % 60;
  const h = Math.floor(secs / 3600);
  const mmss = `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${t}`;
  return h > 0 ? `${h}:${mmss}` : mmss;
}

export function TimelineDock({
  playing,
  speed,
  simTime,
  timeRef,
  onTogglePlay,
  onStep,
  onReset,
  onSpeed,
}: Props) {
  return (
    <div className="sr-timeline embedded">
      <div className="sr-player">
        <button
          type="button"
          className="sr-player-btn"
          onClick={onReset}
          title="Reset to the start"
          aria-label="Reset"
        >
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <rect x="3" y="3.5" width="1.8" height="9" rx="0.6" />
            <path d="M13 3.9v8.2a.6.6 0 0 1-.92.5L6.2 8.5a.6.6 0 0 1 0-1l5.88-4.1a.6.6 0 0 1 .92.5z" />
          </svg>
        </button>
        <button
          type="button"
          className="sr-player-btn main"
          onClick={onTogglePlay}
          title={playing ? "Pause" : "Play"}
          aria-label={playing ? "Pause" : "Play"}
        >
          {playing ? (
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <rect x="4" y="3" width="2.8" height="10" rx="0.8" />
              <rect x="9.2" y="3" width="2.8" height="10" rx="0.8" />
            </svg>
          ) : (
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="M5 3.2v9.6a.7.7 0 0 0 1.06.6l7.6-4.8a.7.7 0 0 0 0-1.2l-7.6-4.8A.7.7 0 0 0 5 3.2z" />
            </svg>
          )}
        </button>
        <button
          type="button"
          className="sr-player-btn"
          onClick={onStep}
          title="Step one frame forward"
          aria-label="Step"
        >
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <path d="M3 3.9v8.2a.6.6 0 0 0 .92.5L9.8 8.5a.6.6 0 0 0 0-1L3.92 3.4A.6.6 0 0 0 3 3.9z" />
            <rect x="11.2" y="3.5" width="1.8" height="9" rx="0.6" />
          </svg>
        </button>
      </div>

      <span ref={timeRef} className="sr-time-val" title="Simulated time">
        {formatStopwatch(simTime)}
      </span>

      <button
        type="button"
        className="sr-speed-cycle"
        onClick={() => onSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]!)}
        title="Playback speed: click to change"
        aria-label={`Playback speed ${speed}×, click to change`}
      >
        {speed}×
      </button>
    </div>
  );
}
