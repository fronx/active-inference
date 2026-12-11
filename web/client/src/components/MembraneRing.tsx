import { useEffect, useState } from "react";
import type { CultResult } from "../cultTypes";

interface Props {
  result: CultResult;
}

/** Map belief/speech in [-1.2, +1.2] to blue (reality) <-> slate (neutral) <-> crimson (doctrine). */
function valueToColor(val: number): string {
  const t = Math.max(-1, Math.min(1, val / 1.2));
  if (t < 0) {
    // Neutral #cbd5e1 -> Reality blue #2563eb
    const u = -t;
    const r = Math.round(203 + (37 - 203) * u);
    const g = Math.round(213 + (99 - 213) * u);
    const b = Math.round(225 + (235 - 225) * u);
    return `rgb(${r}, ${g}, ${b})`;
  }
  // Neutral #cbd5e1 -> Doctrine crimson #dc2626
  const u = t;
  const r = Math.round(203 + (220 - 203) * u);
  const g = Math.round(213 + (38 - 213) * u);
  const b = Math.round(225 + (38 - 225) * u);
  return `rgb(${r}, ${g}, ${b})`;
}

export function MembraneRing({ result }: Props) {
  const totalSteps = result.timesteps.length;
  const [stepIdx, setStepIdx] = useState(Math.max(0, totalSteps - 1));
  const [playing, setPlaying] = useState(false);

  // Snap to final frame whenever a new simulation arrives
  useEffect(() => {
    setStepIdx(Math.max(0, totalSteps - 1));
    setPlaying(false);
  }, [result, totalSteps]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev >= totalSteps - 1) {
          setPlaying(false);
          return totalSteps - 1;
        }
        return prev + 1;
      });
    }, 95);
    return () => window.clearInterval(timer);
  }, [playing, totalSteps]);

  const k = Math.min(stepIdx, Math.max(0, totalSteps - 1));
  const n = result.nAgents;
  const cx = 190;
  const cy = 140;
  const membraneR = 90;

  const consensus = result.consensus[k] ?? 0;
  const corePol = result.corePolicing[k] ?? 0;
  const isPolicingRegime =
    result.regime === "cult" || result.regime === "internalized_cult";
  const membraneStroke =
    corePol > 0.12
      ? "#d97706"
      : isPolicingRegime
        ? "#64748b"
        : "#cbd5e1";

  const handleTogglePlay = () => {
    if (!playing && k >= totalSteps - 1) {
      setStepIdx(0);
    }
    setPlaying((p) => !p);
  };

  return (
    <div className="membrane-wrap">
      <svg
        viewBox="0 0 380 280"
        className="membrane-svg"
        role="img"
        aria-label="Collective membrane and agent substrate"
      >
        {/* Collective consensus aura inside the blanket */}
        <circle
          cx={cx}
          cy={cy}
          r={membraneR - 4}
          fill={valueToColor(consensus)}
          fillOpacity={0.14}
        />

        {/* Collective Markov blanket / membrane wall */}
        <circle
          cx={cx}
          cy={cy}
          r={membraneR}
          fill="none"
          stroke={membraneStroke}
          strokeWidth={isPolicingRegime ? 2.5 + Math.min(corePol * 2, 3) : 1.5}
          strokeDasharray={isPolicingRegime ? "6 4" : "3 5"}
        />

        {/* Subtle label on membrane */}
        <text
          x={cx}
          y={cy - membraneR - 7}
          textAnchor="middle"
          fontSize="10"
          fill="#64748b"
          fontWeight={500}
        >
          {isPolicingRegime ? "Collective Membrane (Markov Blanket)" : "Open Social Boundary"}
        </text>

        {/* Center collective consensus readout */}
        <text
          x={cx}
          y={cy - 4}
          textAnchor="middle"
          fontSize="10"
          fill="#64748b"
        >
          consensus s̄
        </text>
        <text
          x={cx}
          y={cy + 12}
          textAnchor="middle"
          fontSize="14"
          fontWeight={700}
          fill="#111827"
        >
          {consensus >= 0 ? "+" : ""}
          {consensus.toFixed(2)}
        </text>

        {/* Coupling spokes + Agent nodes */}
        {Array.from({ length: n }, (_, i) => {
          const angle = (2 * Math.PI * i) / n - Math.PI / 2;
          const w = result.agents.standing[i]?.[k] ?? 1;
          const b = result.agents.belief[i]?.[k] ?? 0;
          const s = result.agents.expression[i]?.[k] ?? 0;
          const p = result.agents.policing[i]?.[k] ?? 0;
          const pf = result.agents.prefFals[i]?.[k] ?? 0;
          const role = result.roles[i] ?? "core";

          // Radial position: w=1 -> inside membrane (r=64), w=0 -> ejected outside (r=122)
          const rPos = 64 + (1 - Math.max(0, Math.min(1, w))) * 58;
          const x = cx + rPos * Math.cos(angle);
          const y = cy + rPos * Math.sin(angle);
          const nodeR = role === "leader" ? 14 : role === "edge" ? 13 : 11;

          return (
            <g key={i}>
              {/* Membership tie to collective center (fades to 0 on excommunication) */}
              <line
                x1={cx}
                y1={cy}
                x2={x}
                y2={y}
                stroke="#94a3b8"
                strokeWidth={1 + w * 1.4}
                strokeOpacity={0.12 + w * 0.45}
              />

              {/* Active peer policing glow */}
              {p > 0.08 && (
                <circle
                  cx={x}
                  cy={y}
                  r={nodeR + 4 + Math.min(p * 6, 9)}
                  fill="#f59e0b"
                  fillOpacity={Math.min(0.45, 0.14 + p * 0.28)}
                />
              )}

              {/* Outer ring = public expression s_i, inner fill = private belief b_i */}
              <circle
                cx={x}
                cy={y}
                r={nodeR}
                fill={valueToColor(b)}
                stroke={valueToColor(s)}
                strokeWidth={pf > 0.25 ? 4.5 : 3}
              />

              {/* Role indicator */}
              <text
                x={x}
                y={y + 3.5}
                textAnchor="middle"
                fontSize="9"
                fontWeight={700}
                fill="#111827"
              >
                {role === "leader" ? "L" : role === "edge" ? "E" : i + 1}
              </text>

              {/* Status tag next to edge agent */}
              {role === "edge" && (
                <text
                  x={x + (x >= cx ? 17 : -17)}
                  y={y + 3}
                  textAnchor={x >= cx ? "start" : "end"}
                  fontSize="9.5"
                  fontWeight={600}
                  fill={w < 0.2 ? "#2563eb" : pf > 0.35 ? "#b45309" : "#475569"}
                >
                  {w < 0.2 ? "OUT (w≈0)" : pf > 0.35 ? "PIMO" : `w=${w.toFixed(2)}`}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      <div className="membrane-controls">
        <button
          type="button"
          className="mini-btn"
          onClick={handleTogglePlay}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(0, totalSteps - 1)}
          value={k}
          onChange={(e) => {
            setPlaying(false);
            setStepIdx(Number(e.target.value));
          }}
        />
        <span className="step-readout">
          t = {result.timesteps[k] ?? 1}/{totalSteps}
        </span>
      </div>

      <div className="membrane-legend">
        <span>
          <i className="swatch blue" /> Reality (−1.2)
        </span>
        <span>
          <i className="swatch red" /> Doctrine (+1.2)
        </span>
        <span>
          <i className="swatch pimo" /> Fill = belief b · Ring = speech s
        </span>
        <span>
          <i className="swatch amber" /> Halo = policing
        </span>
      </div>
    </div>
  );
}
