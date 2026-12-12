import { useEffect, useRef } from "react";
import { beliefVecColor, beliefVecRGB } from "../engine/fieldEngine";
import {
  describeReducedRegime,
  type ReducedAgent,
  type ReducedSnapshot,
} from "../engine/reducedEngine";

interface Props {
  snapshot: ReducedSnapshot;
  selectedAgentId: number | null;
  onSelectAgent: (id: number | null) => void;
  onAgentAction: (id: number, action: "flip" | "doubt" | "certain") => void;
  onExposeAgent: (id: number) => void;
}

const PIP_W = 256;
const PIP_H = 144;

function certaintyWord(sigma2: number): string {
  if (sigma2 < 0.08) return "Certain";
  if (sigma2 < 0.32) return "Fairly sure";
  return "Unsure";
}

function MeterRow({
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
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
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

function BeliefSpaceMini({
  snapshot,
  selectedAgentId,
  onSelectAgent,
}: {
  snapshot: ReducedSnapshot;
  selectedAgentId: number | null;
  onSelectAgent: (id: number | null) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitsRef = useRef<Array<{ id: number; x: number; y: number }>>([]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== PIP_W * dpr || canvas.height !== PIP_H * dpr) {
      canvas.width = PIP_W * dpr;
      canvas.height = PIP_H * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#080d18";
    ctx.fillRect(0, 0, PIP_W, PIP_H);

    const cx = PIP_W * 0.5;
    const cy = PIP_H * 0.5;
    const unitR = Math.min(PIP_W, PIP_H) * 0.38;

    // Reference circles & axes
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, unitR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle =
      snapshot.params.gBinary > 0.7 ? "rgba(251, 113, 133, 0.45)" : "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = snapshot.params.gBinary > 0.7 ? 1.4 : 0.9;
    ctx.beginPath();
    ctx.moveTo(cx - unitR * 1.15, cy);
    ctx.lineTo(cx + unitR * 1.15, cy);
    ctx.stroke();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.moveTo(cx, cy - unitR * 1.12);
    ctx.lineTo(cx, cy + unitR * 1.12);
    ctx.stroke();

    for (let k = 0; k < 12; k++) {
      const ang = (k / 12) * Math.PI * 2;
      ctx.fillStyle = beliefVecColor(Math.cos(ang), Math.sin(ang), 0.7);
      ctx.beginPath();
      ctx.arc(cx + Math.cos(ang) * (unitR + 4.5), cy - Math.sin(ang) * (unitR + 4.5), 1.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // Ambient world belief point
    if (snapshot.params.piWorld > 0.12) {
      const wx = cx + snapshot.ambientWorld.yx * unitR;
      const wy = cy - snapshot.ambientWorld.yy * unitR;
      ctx.strokeStyle = "rgba(203, 213, 225, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(wx, wy, 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Counter-reality patch belief target
    if (snapshot.params.patchActive) {
      const rx = cx + snapshot.params.patchBx * unitR;
      const ry = cy - snapshot.params.patchBy * unitR;
      const [tr, tg, tb] = beliefVecRGB(snapshot.params.patchBx, snapshot.params.patchBy);
      ctx.setLineDash([2.5, 2.5]);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.65)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(rx, ry, 9.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = `rgb(${tr}, ${tg}, ${tb})`;
      ctx.beginPath();
      ctx.arc(rx, ry, 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Agents + PIMO dashed tethers
    const hits: Array<{ id: number; x: number; y: number }> = [];
    for (const a of snapshot.agents) {
      const jAng = a.id * 2.3999632;
      const jRad = 2.2 * (0.4 + 0.6 * ((a.id % 5) / 4));
      const px = Math.max(8, Math.min(PIP_W - 8, cx + a.bx * unitR + Math.cos(jAng) * jRad));
      const py = Math.max(8, Math.min(PIP_H - 8, cy - a.by * unitR + Math.sin(jAng) * jRad));
      hits.push({ id: a.id, x: px, y: py });

      if (a.maskGap > 0.14) {
        const sx = Math.max(8, Math.min(PIP_W - 8, cx + a.sx * unitR));
        const sy = Math.max(8, Math.min(PIP_H - 8, cy - a.sy * unitR));
        ctx.setLineDash([2.5, 2.5]);
        ctx.strokeStyle = "rgba(192, 132, 252, 0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(sx, sy);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = beliefVecColor(a.sx, a.sy, 0.9);
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.1, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    hitsRef.current = hits;

    for (let k = 0; k < snapshot.agents.length; k++) {
      const a = snapshot.agents[k];
      const pt = hits[k];
      const isSel = a.id === selectedAgentId;
      const isApex = a.id === snapshot.metrics.apexId;

      ctx.fillStyle = beliefVecColor(a.bx, a.by, 1);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isSel ? 4.8 : 3.6, 0, Math.PI * 2);
      ctx.fill();

      if (isApex) {
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
        ctx.stroke();
      } else if (isSel) {
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 6.4, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    ctx.restore();
  }, [snapshot, selectedAgentId]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * PIP_W;
    const y = ((e.clientY - rect.top) / rect.height) * PIP_H;
    let bestId: number | null = null;
    let bestD = 12;
    for (const h of hitsRef.current) {
      const d = Math.hypot(x - h.x, y - h.y);
      if (d < bestD) {
        bestD = d;
        bestId = h.id;
      }
    }
    onSelectAgent(bestId);
  };

  return (
    <canvas
      ref={canvasRef}
      width={PIP_W}
      height={PIP_H}
      className="sr-1b-belief-pip"
      onClick={handleClick}
      aria-label="Level 1b belief space overview"
    />
  );
}

export function Level1bInspector({
  snapshot,
  selectedAgentId,
  onSelectAgent,
  onAgentAction,
  onExposeAgent,
}: Props) {
  const m = snapshot.metrics;
  const regime = describeReducedRegime(snapshot);
  const sel: ReducedAgent | null =
    selectedAgentId !== null ? snapshot.agents[selectedAgentId] ?? null : null;

  // Rim vs. core vitality sorting readout when curiosity spread is enabled
  let highCurExp = 0;
  let lowCurExp = 0;
  let hasVitalitySplit = false;
  if (snapshot.params.vitalitySpread > 0.04) {
    const hi = snapshot.agents.filter((a) => a.vitalityFloor > snapshot.params.vitalityFloor + 0.06);
    const lo = snapshot.agents.filter((a) => a.vitalityFloor < snapshot.params.vitalityFloor - 0.06);
    if (hi.length > 0 && lo.length > 0) {
      highCurExp = hi.reduce((s, a) => s + a.exposure, 0) / hi.length;
      lowCurExp = lo.reduce((s, a) => s + a.exposure, 0) / lo.length;
      hasVitalitySplit = true;
    }
  }

  return (
    <aside className="sr-right-dock sr-l2-inspector sr-1b-inspector" aria-label="Level 1b state and empowerment readouts">
      <div className="sr-l2-scroll sr-1b-scroll">
        {/* Live 2D Belief Space */}
        <section className="sr-1b-pip-sec">
          <div className="sr-l2-sec-head">
            <span>BELIEF SPACE</span>
            <span>{m.clusterCount} {m.clusterCount === 1 ? "group" : "groups"}{m.isolatedCount > 0 ? ` · ${m.isolatedCount} out` : ""}</span>
          </div>
          <BeliefSpaceMini
            snapshot={snapshot}
            selectedAgentId={selectedAgentId}
            onSelectAgent={onSelectAgent}
          />
        </section>

        {/* Multi-Level Detected Regime Readout */}
        <section className="sr-l2-section">
          <div className="sr-l2-sec-head">
            <span>DETECTED REGIME</span>
          </div>
          <div className="sr-1b-regime-title">{regime.title}</div>
          <p className="sr-1b-regime-copy">{regime.subtitle}</p>
        </section>

        {/* Empowerment Asymmetry (Differential Amplification) */}
        <section className="sr-l2-section">
          <div className="sr-l2-sec-head">
            <span>EMPOWERMENT</span>
            <span>{Math.round(m.meanEmpowerment * 100)}% avg</span>
          </div>
          <MeterRow
            label={m.hierarchyAsymmetry > 0.15 ? "Core / leader" : "Top peers"}
            value={m.leaderEmpowerment}
            color="#fbbf24"
          />
          <MeterRow
            label={m.hierarchyAsymmetry > 0.15 ? "Followers" : "Other peers"}
            value={m.followerEmpowerment}
            color="#38bdf8"
          />
          {hasVitalitySplit && (
            <div className="sr-1b-vitality-split">
              <span>High-curiosity rim exposure</span>
              <strong>{Math.round(highCurExp * 100)}% vs {Math.round(lowCurExp * 100)}% core</strong>
            </div>
          )}
        </section>

        {/* Parity & Mechanics Readout Grid */}
        <section className="sr-l2-section">
          <div className="sr-l2-sec-head">
            <span>LIVE DYNAMICS</span>
          </div>
          <div className="sr-l2-kv-grid">
            <div>
              <span>Cruise speed</span>
              <strong>{m.meanSpeed.toFixed(2)}</strong>
            </div>
            <div>
              <span>Flock alignment</span>
              <strong>{Math.round(Math.max(0, m.flockAlignment) * 100)}%</strong>
            </div>
            <div>
              <span>Hierarchy</span>
              <strong>{Math.round(m.hierarchyAsymmetry * 100)}%</strong>
            </div>
            <div>
              <span>Shelter ↔ certainty</span>
              <strong>{m.shelterCertaintyCorr >= 0 ? "+" : ""}{m.shelterCertaintyCorr.toFixed(2)}</strong>
            </div>
          </div>
        </section>

        {/* Selected Agent Inspector */}
        {sel ? (
          <section className="sr-l2-section" aria-label={`Agent #${sel.id} details`}>
            <div className="sr-l2-insp-head">
              <div className="sr-l2-insp-title">
                <span
                  className="sr-l2-swatch lg"
                  style={{ background: beliefVecColor(sel.bx, sel.by, 1) }}
                />
                <div>
                  <h3>Agent #{sel.id}</h3>
                  <span className="sr-l2-insp-strategy">
                    {certaintyWord(sel.sigma2)} · {sel.id === m.apexId ? "Apex" : sel.maskGap > 0.16 ? "Masking" : sel.outTrust < 0.12 && sel.inTrust < 0.12 ? "Outside group" : "Member"}
                  </span>
                </div>
              </div>
              <button
                type="button"
                className="sr-close-btn"
                onClick={() => onSelectAgent(null)}
                aria-label="Clear selected agent"
              >
                ×
              </button>
            </div>

            <MeterRow label="Empowerment" value={sel.empowerment} color="#6ee7b7" />
            <MeterRow label="Action aim" value={sel.actionAim} color="#38bdf8" />
            <MeterRow label="Exposure to world" value={sel.exposure} color="#94a3b8" />
            <MeterRow
              label="Masking gap"
              value={sel.maskGap}
              color={sel.maskGap > 0.16 ? "#c084fc" : "#64748b"}
            />
            {snapshot.params.vitalitySpread > 0.02 && (
              <MeterRow
                label="Curiosity floor"
                value={sel.vitalityFloor}
                color="#fbbf24"
              />
            )}

            <div className="sr-1b-agent-actions">
              <button
                type="button"
                className="sr-mini-btn"
                onClick={() => onExposeAgent(sel.id)}
              >
                Expose
              </button>
              <button
                type="button"
                className="sr-mini-btn"
                onClick={() => onAgentAction(sel.id, "flip")}
              >
                Flip view
              </button>
              <button
                type="button"
                className="sr-mini-btn"
                onClick={() => onAgentAction(sel.id, "doubt")}
              >
                Doubt
              </button>
              <button
                type="button"
                className="sr-mini-btn"
                onClick={() => onAgentAction(sel.id, "certain")}
              >
                Certain
              </button>
            </div>
          </section>
        ) : (
          <div className="sr-1b-click-hint">
            Click any agent on the map or belief circle to inspect its empowerment, aim, and masking.
          </div>
        )}
      </div>
    </aside>
  );
}
