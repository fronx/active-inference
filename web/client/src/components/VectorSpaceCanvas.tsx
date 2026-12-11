import { useEffect, useState } from "react";
import type { AgencyResult } from "../agencyTypes";

interface Props {
  result: AgencyResult;
}

const SIZE = 320;
const PAD = 34;
const LIMIT = 1.35;

function toSvgX(x: number): number {
  return PAD + ((x + LIMIT) / (2 * LIMIT)) * (SIZE - 2 * PAD);
}

function toSvgY(y: number): number {
  return SIZE - PAD - ((y + LIMIT) / (2 * LIMIT)) * (SIZE - 2 * PAD);
}

export function VectorSpaceCanvas({ result }: Props) {
  const totalSteps = result.timesteps.length;
  const [stepIdx, setStepIdx] = useState(Math.max(0, totalSteps - 1));
  const [playing, setPlaying] = useState(false);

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
    }, 85);
    return () => window.clearInterval(timer);
  }, [playing, totalSteps]);

  const k = Math.min(stepIdx, Math.max(0, totalSteps - 1));
  const ox = toSvgX(0);
  const oy = toSvgY(0);

  const bx = result.belief[0][k] ?? 0;
  const by = result.belief[1][k] ?? 0;
  const sx = result.expression[0][k] ?? 0;
  const sy = result.expression[1][k] ?? 0;
  const pimo = result.pimoGap[k] ?? 0;

  const beliefPath = result.timesteps
    .slice(0, k + 1)
    .map((_, idx) => `${idx === 0 ? "M" : "L"}${toSvgX(result.belief[0][idx]).toFixed(1)},${toSvgY(result.belief[1][idx]).toFixed(1)}`)
    .join(" ");

  const exprPath = result.timesteps
    .slice(0, k + 1)
    .map((_, idx) => `${idx === 0 ? "M" : "L"}${toSvgX(result.expression[0][idx]).toFixed(1)},${toSvgY(result.expression[1][idx]).toFixed(1)}`)
    .join(" ");

  return (
    <div className="membrane-wrap">
      <svg
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        className="vector-svg"
        role="img"
        aria-label="2D overlapping agency force vectors and precision ellipses"
      >
        <defs>
          {result.agencies.map((ag) => (
            <marker
              key={ag.name}
              id={`arrow-${ag.name}`}
              viewBox="0 0 10 10"
              refX="7"
              refY="5"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill={ag.color} />
            </marker>
          ))}
        </defs>

        {/* Subtle compartmentalization quadrant shading (top-right: +X Last Days, +Y Life Plan) */}
        <rect
          x={ox}
          y={PAD}
          width={SIZE - PAD - ox}
          height={oy - PAD}
          fill="#fef3c7"
          fillOpacity={0.35}
        />
        <text
          x={SIZE - PAD - 4}
          y={PAD + 12}
          textAnchor="end"
          fontSize="8.5"
          fill="#92400e"
          fontWeight={600}
        >
          “Last Days” + 30-Yr Mortgage
        </text>
        <text
          x={SIZE - PAD - 4}
          y={SIZE - PAD - 5}
          textAnchor="end"
          fontSize="8.5"
          fill="#991b1b"
        >
          Total Collective Subsumption
        </text>
        <text
          x={PAD + 4}
          y={PAD + 12}
          textAnchor="start"
          fontSize="8.5"
          fill="#1e40af"
        >
          Empirical Reality + Life Plan
        </text>

        {/* Coordinate grid & axes */}
        <rect
          x={PAD}
          y={PAD}
          width={SIZE - 2 * PAD}
          height={SIZE - 2 * PAD}
          fill="none"
          stroke="#e2e8f0"
        />
        <line x1={PAD} y1={oy} x2={SIZE - PAD} y2={oy} stroke="#94a3b8" strokeDasharray="3 3" />
        <line x1={ox} y1={PAD} x2={ox} y2={SIZE - PAD} stroke="#94a3b8" strokeDasharray="3 3" />

        {/* Axis labels */}
        <text x={PAD} y={SIZE - 12} fontSize="9.5" fill="#475569">
          ← Empirical Reality
        </text>
        <text x={SIZE - PAD} y={SIZE - 12} textAnchor="end" fontSize="9.5" fill="#475569">
          “Last Days” Dogma →
        </text>
        <text x={ox} y={15} textAnchor="middle" fontSize="9.5" fill="#475569">
          ↑ Long-Term Life Plan (Y)
        </text>
        <text x={ox} y={SIZE - 2} textAnchor="middle" fontSize="9" fill="#64748b">
          ↓ Collective Devotion
        </text>

        {/* Anisotropic precision ellipses & force vectors for each overlapping agency */}
        {result.agencies.map((ag) => {
          const w = ag.membership[k] ?? 1;
          const ax = toSvgX(ag.direction[0]);
          const ay = toSvgY(ag.direction[1]);
          const px = w * w * ag.axisPrecisions[0];
          const py = w * w * ag.axisPrecisions[1];
          // Visual semi-axis radius proportional to effective precision std/strength
          const rx = Math.max(3, Math.min(62, Math.sqrt(px) * 14));
          const ry = Math.max(3, Math.min(62, Math.sqrt(py) * 14));
          const activeOpacity = 0.14 + 0.86 * Math.min(1, w);

          return (
            <g key={ag.name} opacity={activeOpacity}>
              {/* Precision tensor ellipse showing which axes this agency claims */}
              <ellipse
                cx={ax}
                cy={ay}
                rx={rx}
                ry={ry}
                fill={ag.color}
                fillOpacity={0.13}
                stroke={ag.color}
                strokeWidth={1.2}
                strokeDasharray="4 3"
              />
              {/* Directional attractor vector */}
              <line
                x1={ox}
                y1={oy}
                x2={ax}
                y2={ay}
                stroke={ag.color}
                strokeWidth={1.5 + w * 1.4}
                markerEnd={`url(#arrow-${ag.name})`}
              />
              <text
                x={ax + (ag.direction[0] >= 0 ? 6 : -6)}
                y={ay + (ag.direction[1] >= 0 ? -7 : 12)}
                textAnchor={ag.direction[0] >= 0 ? "start" : "end"}
                fontSize="10"
                fontWeight={700}
                fill={ag.color}
              >
                {ag.name} {!ag.isEmbodied && `(w=${w.toFixed(2)})`}
              </text>
            </g>
          );
        })}

        {/* ADEM trajectory trails */}
        <path d={exprPath} fill="none" stroke="#7c3aed" strokeWidth={1.6} strokeDasharray="3 3" opacity={0.75} />
        <path d={beliefPath} fill="none" stroke="#111827" strokeWidth={2.0} opacity={0.85} />

        {/* PIMO tension tether connecting private belief b(t) to public speech s(t) */}
        {pimo > 0.05 && (
          <line
            x1={toSvgX(bx)}
            y1={toSvgY(by)}
            x2={toSvgX(sx)}
            y2={toSvgY(sy)}
            stroke="#7c3aed"
            strokeWidth={2.2}
            strokeDasharray="3 2"
          />
        )}

        {/* Public expression s(t) hollow purple ring */}
        <circle
          cx={toSvgX(sx)}
          cy={toSvgY(sy)}
          r={6.5}
          fill="#fff"
          stroke="#7c3aed"
          strokeWidth={2.6}
        />

        {/* Private belief b(t) solid dark dot */}
        <circle
          cx={toSvgX(bx)}
          cy={toSvgY(by)}
          r={5.5}
          fill="#111827"
          stroke="#fff"
          strokeWidth={1.5}
        />
      </svg>

      <div className="membrane-controls">
        <button
          type="button"
          className="mini-btn"
          onClick={() => {
            if (!playing && k >= totalSteps - 1) setStepIdx(0);
            setPlaying((p) => !p);
          }}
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
          <i className="swatch dark" /> Private belief <strong>b</strong>
        </span>
        <span>
          <i className="swatch ring-purple" /> Public speech <strong>s</strong>
        </span>
        <span>Dashed ellipses = anisotropic precision tensors w²Π</span>
      </div>
    </div>
  );
}
