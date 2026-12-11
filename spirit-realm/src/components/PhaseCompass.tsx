import type { RealmParams, RealmSnapshot } from "../engine/types";

export interface MorphPreset {
  id: string;
  label: string;
  shortLabel: string;
  x: number; // 0 = unified consensus, 1 = divided / diverse
  y: number; // 0 = open / fluid, 1 = hardened / closed
  color: string;
  /** Target continuous dials (null = keep current). */
  target: Partial<RealmParams>;
  /** When true, normativeSpirit leads before exclusivity/policing hardens (ideological capture vs sudden schism). */
  stagedCapture?: boolean;
}

const PHASE_PRESETS: MorphPreset[] = [
  {
    id: "murmuration",
    label: "Murmuration",
    shortLabel: "Murmuration",
    x: 0.14,
    y: 0.11,
    color: "#22d3ee",
    target: {
      normativeSpirit: 0,
      socialAlignment: 0.92,
      policing: 0,
      exclusivity: 0,
      selfAutonomy: 0,
      unitSpecialization: 0,
      realityAccess: 0,
      outgroupRepulsion: 0,
      selectiveAttention: 0,
      focalNodeId: -1,
      focalEvidence: 0,
      awakenedUnitId: -1,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.22,
      beaconY: 0.02,
    },
  },
  {
    id: "millipus",
    label: "Millipus",
    shortLabel: "Millipus",
    x: 0.60,
    y: 0.11,
    color: "#34d399",
    target: {
      normativeSpirit: 0.12,
      socialAlignment: 0.86,
      policing: 0,
      exclusivity: 0,
      selfAutonomy: 0.1,
      unitSpecialization: 0.96,
      realityAccess: 0,
      outgroupRepulsion: 0,
      selectiveAttention: 0,
      focalNodeId: -1,
      focalEvidence: 0,
      awakenedUnitId: -1,
      beaconActive: false,
    },
  },
  {
    id: "tribes",
    label: "Political Tribes",
    shortLabel: "Tribes",
    x: 0.86,
    y: 0.56,
    color: "#c084fc",
    target: {
      normativeSpirit: 0.06,
      socialAlignment: 0.86,
      policing: 0.36,
      exclusivity: 0.18,
      selfAutonomy: 0.12,
      unitSpecialization: 0.18,
      realityAccess: 0,
      outgroupRepulsion: 0.92,
      selectiveAttention: 0.86,
      focalNodeId: -1,
      focalEvidence: 0,
      awakenedUnitId: -1,
      beaconActive: false,
    },
  },
  {
    id: "cult",
    label: "Totalizing Cult",
    shortLabel: "Cult",
    x: 0.14,
    y: 0.89,
    color: "#fb7185",
    stagedCapture: true,
    target: {
      normativeSpirit: 0.94,
      socialAlignment: 0.86,
      policing: 0.86,
      exclusivity: 0.85,
      selfAutonomy: 0.04,
      unitSpecialization: 0,
      realityAccess: 0,
      outgroupRepulsion: 0,
      selectiveAttention: 0.10,
      focalNodeId: -1,
      focalEvidence: 0,
      awakenedUnitId: -1,
      beaconActive: false,
    },
  },
];

interface Props {
  snapshot: RealmSnapshot;
  history: RealmSnapshot[];
  activeMorphLabel: string | null;
  onMorphTo: (preset: MorphPreset) => void;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function phaseCoords(snap: RealmSnapshot): { x: number; y: number } {
  const w = snap.whole;
  const x = clamp(1 - w.consensusLevel, 0.04, 0.96);
  const y = clamp(0.62 * w.hierarchyIndex + 0.38 * w.echoClosure, 0.04, 0.96);
  return { x, y };
}

export function PhaseCompass({ snapshot, history, activeMorphLabel, onMorphTo }: Props) {
  const W = 276;
  const H = 152;
  const padL = 22;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const toX = (u: number) => padL + u * pw;
  const toY = (v: number) => padT + (1 - v) * ph;

  // Build trajectory polyline from recent history snapshots
  const recent = history.slice(-110);
  let trailPath = "";
  for (let i = 0; i < recent.length; i += 2) {
    const pt = phaseCoords(recent[i]);
    trailPath += `${i === 0 ? "M" : "L"}${toX(pt.x).toFixed(1)},${toY(pt.y).toFixed(1)} `;
  }
  const cur = phaseCoords(snapshot);
  const cx = toX(cur.x);
  const cy = toY(cur.y);
  if (trailPath) {
    trailPath += `L${cx.toFixed(1)},${cy.toFixed(1)}`;
  }

  return (
    <div className="sr-compass-box">
      <div className="sr-compass-head">
        <span>Live Phase Compass</span>
        <strong className="sr-regime-tag">
          {activeMorphLabel ? `Morphing → ${activeMorphLabel}` : snapshot.whole.regimeLabel}
        </strong>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="sr-compass-svg"
        role="img"
        aria-label="Interactive collective phase compass — click any regime to morph dials continuously"
      >
        {/* Subtle quadrant dividers */}
        <line
          x1={toX(0.5)}
          y1={padT}
          x2={toX(0.5)}
          y2={padT + ph}
          stroke="rgba(148,163,184,0.12)"
          strokeDasharray="3 3"
        />
        <line
          x1={padL}
          y1={toY(0.5)}
          x2={padL + pw}
          y2={toY(0.5)}
          stroke="rgba(148,163,184,0.12)"
          strokeDasharray="3 3"
        />

        {/* Continuous transition loop pathways between regimes */}
        <path
          d={`M${toX(0.14)},${toY(0.11)} L${toX(0.60)},${toY(0.11)} L${toX(0.86)},${toY(0.56)} L${toX(0.14)},${toY(0.89)} Z`}
          fill="rgba(56, 189, 248, 0.03)"
          stroke="rgba(148, 163, 184, 0.22)"
          strokeDasharray="3 3"
          strokeWidth="1"
        />

        {/* Live trajectory trail across phase space */}
        {trailPath && (
          <path
            d={trailPath}
            fill="none"
            stroke="#38bdf8"
            strokeOpacity="0.72"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* Clickable regime anchor basins */}
        {PHASE_PRESETS.map((p) => {
          const px = toX(p.x);
          const py = toY(p.y);
          const isCurrent = snapshot.whole.regimeLabel === p.label;
          return (
            <g
              key={p.id}
              className="sr-compass-node"
              onClick={() => onMorphTo(p)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") onMorphTo(p);
              }}
            >
              <circle
                cx={px}
                cy={py}
                r={isCurrent ? 15 : 12}
                fill={p.color}
                fillOpacity={isCurrent ? 0.22 : 0.11}
                stroke={p.color}
                strokeOpacity={isCurrent ? 0.9 : 0.5}
                strokeWidth={isCurrent ? 1.5 : 1}
              />
              <text
                x={px}
                y={p.y > 0.7 ? py - 15 : py + (p.y < 0.25 ? -14 : 22)}
                fill={isCurrent ? "#ffffff" : "#cbd5e1"}
                fontSize="9"
                fontWeight={isCurrent ? "700" : "600"}
                textAnchor={p.x < 0.2 ? "start" : p.x > 0.8 ? "end" : "middle"}
                dx={p.x < 0.2 ? -10 : p.x > 0.8 ? 10 : 0}
              >
                {p.shortLabel}
              </text>
            </g>
          );
        })}

        {/* Current live state orb */}
        <circle cx={cx} cy={cy} r="7.5" fill="rgba(56, 189, 248, 0.28)" />
        <circle cx={cx} cy={cy} r="4.2" fill="#f8fafc" stroke="#38bdf8" strokeWidth="1.8" />

        {/* Axis captions */}
        <text x={padL} y={H - 5} fill="#64748b" fontSize="8">
          ← Unified Consensus
        </text>
        <text x={W - padR} y={H - 5} fill="#64748b" fontSize="8" textAnchor="end">
          Divided / Bipolar →
        </text>
        <text
          x={9}
          y={padT + ph / 2}
          fill="#64748b"
          fontSize="8"
          textAnchor="middle"
          transform={`rotate(-90 9 ${padT + ph / 2})`}
        >
          Open ↔ Closed
        </text>
      </svg>

      <div className="sr-compass-hint">
        Click any basin to morph dials smoothly (zero reset)
      </div>
    </div>
  );
}
