import {
  beliefVecColor,
  clamp,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";

function peerMeanVec(
  a: FieldAgent,
  snap: FieldSnapshot,
  W: Float64Array,
): { mx: number; my: number; totalW: number } {
  const N = snap.agents.length;
  let sx = 0;
  let sy = 0;
  let den = 0;
  for (let j = 0; j < N; j++) {
    if (j === a.id || !snap.agents[j].alive) continue;
    const wij = W[a.id * N + j];
    if (wij > 0.08) {
      sx += wij * snap.agents[j].sx;
      sy += wij * snap.agents[j].sy;
      den += wij;
    }
  }
  return {
    mx: den > 0.05 ? sx / den : a.sx,
    my: den > 0.05 ? sy / den : a.sy,
    totalW: den,
  };
}

/**
 * Live 2D Belief Space Compass: plots all 24 minds at their actual (bx, by) coordinates in R^2!
 * Shows visually how 360° Millipus pluralism collapses onto a 1D binary axis when Binary Worldview rises!
 */
export function BeliefCompass2DSvg({
  snapshot,
  params,
  focalId,
}: {
  snapshot: FieldSnapshot;
  params: FieldParams;
  focalId: number | null;
}) {
  const size = 104;
  const cx = 146;
  const cy = 52;
  const rad = 40;
  const toX = (bx: number) => cx + clamp(bx, -1.1, 1.1) * (rad / 1.1);
  const toY = (by: number) => cy - clamp(by, -1.1, 1.1) * (rad / 1.1);
  const bin = clamp(params.binaryPrior, 0, 1);

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Live 2D Belief Space (b ∈ ℝ²)</span>
        <span className="sr-mono" style={{ color: bin > 0.45 ? "#fda4af" : "#67e8f9" }}>
          2D Spread {Math.round(snapshot.metrics.dimensionality * 100)}%
        </span>
      </div>
      <svg viewBox={`0 0 292 ${size}`} className="sr-svg-plot">
        {/* Unit circle + crosshairs */}
        <circle
          cx={cx}
          cy={cy}
          r={rad}
          fill="rgba(15,23,42,0.55)"
          stroke="rgba(148,163,184,0.24)"
          strokeDasharray="3 3"
        />
        <line x1={cx - rad - 6} y1={cy} x2={cx + rad + 6} y2={cy} stroke="rgba(148,163,184,0.16)" />
        <line x1={cx} y1={cy - rad - 4} x2={cx} y2={cy + rad + 4} stroke="rgba(148,163,184,0.16)" />

        {/* Explicit Binary Worldview axis highlight when binaryPrior > 0 */}
        {bin > 0.05 && (
          <line
            x1={cx - rad * 1.05}
            y1={cy}
            x2={cx + rad * 1.05}
            y2={cy}
            stroke={`rgba(244, 63, 94, ${0.25 + 0.60 * bin})`}
            strokeWidth={1.2 + 1.6 * bin}
          />
        )}

        {/* All 24 live minds plotted in 2D semantic belief space */}
        {snapshot.agents.map((a) => {
          if (!a.alive) return null;
          const x = toX(a.bx);
          const y = toY(a.by);
          const isFocal = a.id === focalId || a.id === snapshot.metrics.apexId;
          return (
            <circle
              key={a.id}
              cx={x}
              cy={y}
              r={isFocal ? 4.4 : 3.0}
              fill={beliefVecColor(a.bx, a.by, 0.96)}
              stroke={
                a.id === snapshot.metrics.apexId
                  ? "#fbbf24"
                  : a.id === focalId
                    ? "#ffffff"
                    : "#0b1120"
              }
              strokeWidth={isFocal ? 1.5 : 0.8}
            />
          );
        })}

        <text x={12} y={24} fontSize="8.5" fill="#94a3b8">
          Angle = Stance Hue
        </text>
        <text x={12} y={36} fontSize="8.5" fill="#94a3b8">
          Radius = Conviction
        </text>
        <text x={12} y={88} fontSize="8.5" fill={bin > 0.45 ? "#fda4af" : "#6ee7b7"}>
          {bin > 0.45 ? "Binary Axis Active" : "Open 360° Pluralism"}
        </text>
        <text x={280} y={55} textAnchor="end" fontSize="8" fill="#fda4af">
          +e₁
        </text>
        <text x={cx - rad - 10} y={55} textAnchor="end" fontSize="8" fill="#67e8f9">
          −e₁
        </text>
      </svg>
    </div>
  );
}

/**
 * Live 1D Slice of Free-Energy Bowl F(b) along the active tension axis between World Evidence and Local Peers.
 */
export function FreeEnergyBowlSvg({
  agent,
  snapshot,
  W,
  mode,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W: Float64Array;
  mode: "single" | "competing";
}) {
  const w = 292;
  const h = 88;
  const padX = 16;
  const baseY = h - 14;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const { mx, my, totalW } = peerMeanVec(agent, snapshot, W);
  // Project 2D beliefs onto the unit axis from World Target -> Peer Mean (or x-axis if aligned)
  let ax = mx - agent.targetBx;
  let ay = my - agent.targetBy;
  const aLen = Math.hypot(ax, ay);
  if (aLen > 0.12) {
    ax /= aLen;
    ay /= aLen;
  } else {
    ax = 1;
    ay = 0;
  }
  const proj = (x: number, y: number) => clamp(x * ax + y * ay, -1.1, 1.1);

  const bProj = proj(agent.bx, agent.by);
  const yWorld = proj(agent.targetBx, agent.targetBy);
  const yPeers = proj(mx, my);

  const piWorld = clamp(agent.piExt, 0.25, 6.0);
  const piPeers = mode === "competing" ? clamp(totalW > 0.1 ? 2.4 : 0.3, 0.2, 3.2) : 0;

  const evalWorld = (b: number) => 0.5 * piWorld * (b - yWorld) * (b - yWorld);
  const evalPeers = (b: number) => 0.5 * piPeers * (b - yPeers) * (b - yPeers);
  const evalTotal = (b: number) => evalWorld(b) + evalPeers(b);

  const samples = 44;
  const valsTotal: number[] = [];
  const valsWorld: number[] = [];
  const valsPeers: number[] = [];
  let maxVal = 0.8;
  for (let k = 0; k <= samples; k++) {
    const b = -1.1 + (2.2 * k) / samples;
    const fw = evalWorld(b);
    const fp = evalPeers(b);
    const ft = fw + fp;
    valsWorld.push(fw);
    valsPeers.push(fp);
    valsTotal.push(ft);
    if (ft > maxVal) maxVal = ft;
  }
  const yCap = Math.min(maxVal, 7.5);
  const toX = (b: number) => padX + ((clamp(b, -1.1, 1.1) + 1.1) / 2.2) * plotW;
  const toY = (v: number) => baseY - (Math.min(v, yCap) / yCap) * plotH;

  const poly = (arr: number[]) =>
    arr
      .map((v, k) => {
        const b = -1.1 + (2.2 * k) / samples;
        return `${k === 0 ? "M" : "L"}${toX(b).toFixed(1)},${toY(v).toFixed(1)}`;
      })
      .join(" ");

  const bStar =
    piWorld + piPeers > 1e-4 ? (piWorld * yWorld + piPeers * yPeers) / (piWorld + piPeers) : 0;
  const fMin = evalTotal(bStar);

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>
          {mode === "single"
            ? `Free-Energy Bowl F(b) · Mind #${agent.id}`
            : `Competing Bowls · Mind #${agent.id}`}
        </span>
        <span className="sr-mono" style={{ color: "#7dd3fc" }}>
          F = {evalTotal(bProj).toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        {mode === "competing" && (
          <>
            <path d={poly(valsWorld)} fill="none" stroke="#e2e8f0" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.72" />
            <path d={poly(valsPeers)} fill="none" stroke="#fb7185" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.72" />
            {fMin > 0.08 && (
              <>
                <line
                  x1={padX}
                  y1={toY(fMin)}
                  x2={w - padX}
                  y2={toY(fMin)}
                  stroke="rgba(192,132,252,0.55)"
                  strokeDasharray="2 2"
                />
                <text x={w - padX - 2} y={toY(fMin) - 3} textAnchor="end" fontSize="8.5" fill="#d8b4fe">
                  strain floor F_min = {fMin.toFixed(2)}
                </text>
              </>
            )}
          </>
        )}

        <path
          d={poly(valsTotal)}
          fill="none"
          stroke={mode === "single" ? "#38bdf8" : "#f8fafc"}
          strokeWidth="2.1"
        />

        <circle cx={toX(yWorld)} cy={baseY} r="3" fill="#f8fafc" />
        {mode === "competing" && <circle cx={toX(yPeers)} cy={baseY} r="3" fill="#fb7185" />}

        <circle
          cx={toX(bProj)}
          cy={toY(evalTotal(bProj))}
          r="5"
          fill={beliefVecColor(agent.bx, agent.by, 1)}
          stroke="#ffffff"
          strokeWidth="1.6"
        />

        <text x={padX} y={h - 2} fontSize="8.5" fill="#cbd5e1">
          world evidence
        </text>
        <text x={w - padX} y={h - 2} textAnchor="end" fontSize="8.5" fill="#fda4af">
          peer consensus
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Perception (b_i) vs Active Public Speech / Mask (s_i) split gauge.
 */
export function PerceptionVsActionSvg({
  agent,
  snapshot,
  W,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W: Float64Array;
}) {
  const w = 292;
  const h = 76;
  const padX = 20;
  const plotW = w - padX * 2;
  const { mx, my } = peerMeanVec(agent, snapshot, W);
  let ax = mx - agent.targetBx;
  let ay = my - agent.targetBy;
  const aLen = Math.hypot(ax, ay);
  if (aLen > 0.12) {
    ax /= aLen;
    ay /= aLen;
  } else {
    ax = 1;
    ay = 0;
  }
  const toX = (vx: number, vy: number) =>
    padX + ((clamp(vx * ax + vy * ay, -1, 1) + 1) / 2) * plotW;

  const bx = toX(agent.bx, agent.by);
  const sx = toX(agent.sx, agent.sy);
  const rx = toX(agent.targetBx, agent.targetBy);
  const px = toX(mx, my);
  const isPimo = agent.maskGap > 0.18;

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Perception (b) vs Action / Mask (s) · #{agent.id}</span>
        <span className="sr-mono" style={{ color: isPimo ? "#d8b4fe" : "#94a3b8" }}>
          split {Math.round(agent.maskGap * 100)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <text x={padX} y={13} fontSize="8.5" fill="#94a3b8">
          INNER BELIEF b
        </text>
        <line x1={padX} y1={24} x2={w - padX} y2={24} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={rx} cy={24} r="3" fill="#f8fafc" opacity="0.85" />

        <text x={padX} y={69} fontSize="8.5" fill="#94a3b8">
          PUBLIC SPEECH s
        </text>
        <line x1={padX} y1={52} x2={w - padX} y2={52} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={px} cy={52} r="3" fill="#fb7185" opacity="0.85" />

        <line
          x1={bx}
          y1={24}
          x2={sx}
          y2={52}
          stroke={isPimo ? "#c084fc" : "rgba(148,163,184,0.45)"}
          strokeWidth={isPimo ? "2.4" : "1.2"}
        />

        <circle
          cx={bx}
          cy={24}
          r="5.5"
          fill={beliefVecColor(agent.bx, agent.by, 1)}
          stroke="#ffffff"
          strokeWidth="1.5"
        />
        <circle
          cx={sx}
          cy={52}
          r="5.5"
          fill="#0f172a"
          stroke={beliefVecColor(agent.sx, agent.sy, 1)}
          strokeWidth="3.2"
        />

        <text x={w - padX} y={13} textAnchor="end" fontSize="8.5" fill="#e2e8f0">
          ● world
        </text>
        <text x={w - padX} y={69} textAnchor="end" fontSize="8.5" fill="#fda4af">
          ● mentors
        </text>
      </svg>
    </div>
  );
}

/**
 * Live BMS Sigmoid Cliff W_ij(||s_i - s_j||) with focal agent's real peers plotted on the curve!
 */
export function BmsSigmoidCliffSvg({
  agent,
  snapshot,
  params,
  W,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
}) {
  const w = 292;
  const h = 86;
  const padL = 26;
  const padR = 14;
  const topY = 14;
  const baseY = h - 16;
  const plotW = w - padL - padR;
  const plotH = baseY - topY;

  const sel = clamp(params.bmsSelectivity, 0, 1);
  const piBms = 0.55 + 36.0 * sel * sel * sel;
  const cPrior = 1.28 - 0.96 * sel;
  const toX = (diff: number) => padL + (clamp(diff, 0, 2.0) / 2.0) * plotW;
  const toY = (weight: number) => baseY - clamp(weight, 0, 1) * plotH;

  const pts: string[] = [];
  for (let k = 0; k <= 40; k++) {
    const d = (2.0 * k) / 40;
    const ell = clamp(cPrior - 0.5 * piBms * d * d, -5, 5);
    const sig = 1 / (1 + Math.exp(-ell));
    pts.push(`${k === 0 ? "M" : "L"}${toX(d).toFixed(1)},${toY(sig).toFixed(1)}`);
  }

  const N = snapshot.agents.length;
  const peers: Array<{ id: number; diff: number; wij: number; bx: number; by: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === agent.id || !snapshot.agents[j].alive) continue;
    const other = snapshot.agents[j];
    const wij = W[agent.id * N + j];
    const diff = Math.hypot(agent.sx - other.sx, agent.sy - other.sy);
    if (wij > 0.05 || diff > 0.7) {
      peers.push({ id: j, diff, wij, bx: other.bx, by: other.by });
    }
  }

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Live Trust Cliff Wᵢⱼ(‖Δs‖) · Mind #{agent.id}</span>
        <span className="sr-mono" style={{ color: "#fbbf24" }}>
          Π_bms = {piBms.toFixed(1)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <line x1={padL} y1={baseY} x2={w - padR} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <line x1={padL} y1={topY} x2={padL} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <line
          x1={padL}
          y1={toY(0.5)}
          x2={w - padR}
          y2={toY(0.5)}
          stroke="rgba(148,163,184,0.16)"
          strokeDasharray="2 3"
        />
        <path d={pts.join(" ")} fill="none" stroke="#38bdf8" strokeWidth="2.0" />
        {peers.slice(0, 14).map((p) => (
          <circle
            key={p.id}
            cx={toX(p.diff)}
            cy={toY(p.wij)}
            r="3.2"
            fill={beliefVecColor(p.bx, p.by, 0.95)}
            stroke="#0b1120"
            strokeWidth="0.9"
          />
        ))}
        <text x={padL - 4} y={topY + 3} textAnchor="end" fontSize="8" fill="#94a3b8">
          1.0
        </text>
        <text x={padL - 4} y={baseY + 2} textAnchor="end" fontSize="8" fill="#94a3b8">
          0.0
        </text>
        <text x={padL} y={h - 3} fontSize="8.5" fill="#6ee7b7">
          agree (‖Δs‖=0)
        </text>
        <text x={w - padR} y={h - 3} textAnchor="end" fontSize="8.5" fill="#fda4af">
          disagree (‖Δs‖=2)
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Gaussian Precision Bell Curves (Sharp Sheltered Apex vs Wide Exposed Leaf).
 */
export function PrecisionBellsSvg({
  snapshot,
  params,
}: {
  snapshot: FieldSnapshot;
  params: FieldParams;
}) {
  const w = 292;
  const h = 86;
  const padX = 16;
  const baseY = h - 16;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const alive = snapshot.agents.filter((a) => a.alive);
  const sorted = [...alive].sort((a, b) => a.sigma2 - b.sigma2);
  const topMind =
    snapshot.metrics.apexId >= 0 && snapshot.agents[snapshot.metrics.apexId]?.alive
      ? snapshot.agents[snapshot.metrics.apexId]
      : sorted[0] ?? snapshot.agents[0];
  const leafMind = sorted[sorted.length - 1] ?? snapshot.agents[0];

  const sigA = Math.sqrt(Math.max(0.012, topMind.sigma2));
  const sigB = Math.sqrt(Math.max(0.012, leafMind.sigma2));
  const logRatio = Math.log(leafMind.sigma2 / topMind.sigma2);
  const bonus = params.certaintyFeedback * 2.1 * logRatio;

  const toX = (b: number) => padX + ((clamp(b, -1.35, 1.35) + 1.35) / 2.7) * plotW;
  const peakRef = 1 / Math.sqrt(0.015);

  const bellPath = (mu: number, sig: number) => {
    const pts: string[] = [];
    for (let k = 0; k <= 48; k++) {
      const x = -1.35 + (2.7 * k) / 48;
      const z = (x - mu) / sig;
      const pdf = (1 / sig) * Math.exp(-0.5 * z * z);
      const y = baseY - clamp(pdf / peakRef, 0, 1.02) * plotH;
      pts.push(`${k === 0 ? "M" : "L"}${toX(x).toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(" ");
  };

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>
          Precision Bells: #{topMind.id} vs #{leafMind.id}
        </span>
        <span className="sr-mono" style={{ color: "#fcd34d" }}>
          α·ln(σ²/σ²) = {bonus >= 0 ? "+" : ""}
          {bonus.toFixed(1)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <path
          d={bellPath(leafMind.bx, sigB)}
          fill="rgba(56,189,248,0.14)"
          stroke="#38bdf8"
          strokeWidth="1.6"
        />
        <path
          d={bellPath(topMind.bx, sigA)}
          fill="rgba(251,191,36,0.20)"
          stroke="#fbbf24"
          strokeWidth="2.0"
        />
        <text x={padX} y={h - 3} fontSize="8.5" fill="#fde68a">
          Sharp #{topMind.id}: σ²={topMind.sigma2.toFixed(2)}
        </text>
        <text x={w - padX} y={h - 3} textAnchor="end" fontSize="8.5" fill="#7dd3fc">
          Wide #{leafMind.id}: σ²={leafMind.sigma2.toFixed(2)}
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Multi-Step Expected Free Energy G(pi) Policy Ranking (Risk - Info Gain).
 */
export function EfePolicyBars({ agent }: { agent: FieldAgent }) {
  const plan = agent.plan;
  if (!plan) {
    return (
      <div className="sr-diagram-card">
        <div className="sr-diagram-head">
          <span>Expected Free Energy G(π)</span>
          <span className="sr-mono" style={{ color: "#64748b" }}>
            OFF
          </span>
        </div>
        <div className="sr-slider-hint" style={{ padding: "2px 0" }}>
          Enable <strong>G(π) Plan</strong> to evaluate multi-step Risk − Info Gain policies.
        </div>
      </div>
    );
  }
  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>G(π) = Risk − Info Gain · #{agent.id}</span>
        <span className="sr-mono" style={{ color: "#67e8f9" }}>
          {plan.winningSocial}
        </span>
      </div>
      <div className="sr-efe-list">
        {plan.socialPolicies.map((pol) => {
          const isWin = pol.id === plan.winningSocial;
          return (
            <div key={pol.id} className={`sr-efe-row${isWin ? " win" : ""}`}>
              <div className="sr-efe-head">
                <span>{pol.label}</span>
                <span className="sr-efe-nums">
                  <em className="risk">R {pol.risk.toFixed(1)}</em>
                  <em className="info">I {pol.infoGain.toFixed(1)}</em>
                  <strong>{Math.round(pol.prob * 100)}%</strong>
                </span>
              </div>
              <div className="sr-efe-track">
                <div
                  className="sr-efe-fill"
                  style={{
                    width: `${Math.round(pol.prob * 100)}%`,
                    background: isWin ? "#38bdf8" : "rgba(148,163,184,0.45)",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
