import type { EmergentAgent, EmergentParams, EmergentSnapshot } from "../engine/emergentEngine";

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function beliefHex(val: number): string {
  const t = clamp(val, -1, 1);
  const u = Math.pow(Math.abs(t), 0.65);
  if (t < 0) {
    const r = Math.round(148 + (34 - 148) * u);
    const g = Math.round(163 + (211 - 163) * u);
    const b = Math.round(184 + (238 - 184) * u);
    return `rgb(${r},${g},${b})`;
  }
  const r = Math.round(148 + (244 - 148) * u);
  const g = Math.round(163 + (63 - 163) * u);
  const b = Math.round(184 + (94 - 184) * u);
  return `rgb(${r},${g},${b})`;
}

/**
 * Compute live peer-average public speech seen by focal agent `a` weighted by W_ij.
 */
function peerMeanSpeech(a: EmergentAgent, snap: EmergentSnapshot, W: Float64Array): {
  meanS: number;
  totalW: number;
} {
  const N = snap.agents.length;
  let num = 0;
  let den = 0;
  for (let j = 0; j < N; j++) {
    if (j === a.id) continue;
    const wij = W[a.id * N + j];
    if (wij > 0.08) {
      num += wij * snap.agents[j].expression;
      den += wij;
    }
  }
  return { meanS: den > 0.05 ? num / den : a.expression, totalW: den };
}

/**
 * Block 1 & 2 Diagram: Live Free-Energy Bowl F(b).
 * - In "single" mode: shows one clean precision-weighted error bowl 1/2 Pi (b - y)^2 + rolling ball at live b_i.
 * - In "competing" mode: shows TWO bowls (World Evidence vs Local Peers) adding into a lifted combined bowl with strain floor F_min!
 */
export function FreeEnergyBowlSvg({
  agent,
  snapshot,
  W,
  mode,
}: {
  agent: EmergentAgent;
  snapshot: EmergentSnapshot;
  W: Float64Array;
  mode: "single" | "competing";
}) {
  const w = 292;
  const h = 92;
  const padX = 16;
  const baseY = h - 14;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const { meanS, totalW } = peerMeanSpeech(agent, snapshot, W);
  const piWorld = clamp(agent.piExt, 0.25, 6.0);
  const piPeers = mode === "competing" ? clamp(totalW > 0.1 ? 2.4 : 0.3, 0.2, 3.2) : 0;
  const yWorld = agent.realityTarget;

  const evalWorld = (b: number) => 0.5 * piWorld * (b - yWorld) * (b - yWorld);
  const evalPeers = (b: number) => 0.5 * piPeers * (b - meanS) * (b - meanS);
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
    piWorld + piPeers > 1e-4 ? (piWorld * yWorld + piPeers * meanS) / (piWorld + piPeers) : 0;
  const fMin = evalTotal(bStar);
  const curX = toX(agent.belief);
  const curY = toY(evalTotal(agent.belief));

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>
          {mode === "single"
            ? `Live Free-Energy Bowl · Agent #${agent.id}`
            : `Competing Bowls · Agent #${agent.id}`}
        </span>
        <span className="sr-mono" style={{ color: "#7dd3fc" }}>
          F = {evalTotal(agent.belief).toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        {/* Baseline */}
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <line
          x1={toX(0)}
          y1={topY}
          x2={toX(0)}
          y2={baseY}
          stroke="rgba(148,163,184,0.14)"
          strokeDasharray="2 3"
        />

        {mode === "competing" && (
          <>
            <path d={poly(valsWorld)} fill="none" stroke="#34d399" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.75" />
            <path d={poly(valsPeers)} fill="none" stroke="#fb7185" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.75" />
            {/* Irreducible strain floor F_min > 0 */}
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

        {/* Total Free Energy Bowl */}
        <path
          d={poly(valsTotal)}
          fill="none"
          stroke={mode === "single" ? "#38bdf8" : "#f8fafc"}
          strokeWidth="2.1"
        />

        {/* Target marker(s) */}
        <circle cx={toX(yWorld)} cy={baseY} r="3" fill="#34d399" />
        {mode === "competing" && <circle cx={toX(meanS)} cy={baseY} r="3" fill="#fb7185" />}

        {/* Live Belief Ball rolling down F(b) */}
        <circle
          cx={curX}
          cy={curY}
          r="5"
          fill={beliefHex(agent.belief)}
          stroke="#ffffff"
          strokeWidth="1.6"
        />
        <text x={padX} y={h - 2} fontSize="8.5" fill="#67e8f9">
          −1 (Blue)
        </text>
        <text x={w / 2} y={h - 2} textAnchor="middle" fontSize="8.5" fill="#94a3b8">
          belief b = {agent.belief >= 0 ? "+" : ""}
          {agent.belief.toFixed(2)}
        </text>
        <text x={w - padX} y={h - 2} textAnchor="end" fontSize="8.5" fill="#fda4af">
          +1 (Red)
        </text>
      </svg>
    </div>
  );
}

/**
 * Block 3 Diagram: Live Perception (b_i) vs Active Public Expression / Mask (s_i).
 */
export function PerceptionVsActionSvg({
  agent,
  snapshot,
  W,
}: {
  agent: EmergentAgent;
  snapshot: EmergentSnapshot;
  W: Float64Array;
}) {
  const w = 292;
  const h = 76;
  const padX = 20;
  const plotW = w - padX * 2;
  const toX = (v: number) => padX + ((clamp(v, -1, 1) + 1) / 2) * plotW;

  const { meanS } = peerMeanSpeech(agent, snapshot, W);
  const bx = toX(agent.belief);
  const sx = toX(agent.expression);
  const px = toX(meanS);
  const rx = toX(agent.realityTarget);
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
        {/* Track 1: Inner Belief b */}
        <text x={padX} y={13} fontSize="8.5" fill="#94a3b8">
          INNER BELIEF b (pulled by reality)
        </text>
        <line x1={padX} y1={24} x2={w - padX} y2={24} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={rx} cy={24} r="3" fill="#34d399" opacity="0.85" />
        <line x1={bx} y1={24} x2={rx} y2={24} stroke="rgba(52,211,153,0.45)" strokeWidth="1.5" strokeDasharray="2 2" />

        {/* Track 2: Public Mask s */}
        <text x={padX} y={46} fontSize="8.5" fill="#94a3b8">
          PUBLIC SPEECH s (pulled by mentors)
        </text>
        <line x1={padX} y1={57} x2={w - padX} y2={57} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={px} cy={57} r="3" fill="#fb7185" opacity="0.85" />
        <line x1={sx} y1={57} x2={px} y2={57} stroke="rgba(251,113,133,0.45)" strokeWidth="1.5" strokeDasharray="2 2" />

        {/* Violet Tension Connector between Inner Belief & Public Mask! */}
        <line
          x1={bx}
          y1={24}
          x2={sx}
          y2={57}
          stroke={isPimo ? "#c084fc" : "rgba(148,163,184,0.45)"}
          strokeWidth={isPimo ? "2.4" : "1.2"}
        />

        <circle cx={bx} cy={24} r="5.5" fill={beliefHex(agent.belief)} stroke="#ffffff" strokeWidth="1.5" />
        <circle cx={sx} cy={57} r="5.5" fill="#0f172a" stroke={beliefHex(agent.expression)} strokeWidth="3.2" />

        <text x={w - padX} y={13} textAnchor="end" fontSize="8.5" fill="#6ee7b7">
          ● world
        </text>
        <text x={w - padX} y={46} textAnchor="end" fontSize="8.5" fill="#fda4af">
          ● mentor
        </text>
      </svg>
    </div>
  );
}

/**
 * Block 4 Diagram: Live Bayesian Model Selection Sigmoid Cliff W_ij(|s_i - s_j|).
 * Plots the focal mind's real peers right onto the live sigmoid curve!
 */
export function BmsSigmoidCliffSvg({
  agent,
  snapshot,
  params,
  W,
}: {
  agent: EmergentAgent;
  snapshot: EmergentSnapshot;
  params: EmergentParams;
  W: Float64Array;
}) {
  const w = 292;
  const h = 88;
  const padL = 26;
  const padR = 14;
  const topY = 14;
  const baseY = h - 16;
  const plotW = w - padL - padR;
  const plotH = baseY - topY;

  const sel = clamp(params.bmsSelectivity, 0, 1);
  const piBms = 0.6 + 44.0 * sel * sel * sel;
  const cPrior = 1.15 - 0.88 * sel;
  const toX = (diff: number) => padL + (clamp(diff, 0, 2.0) / 2.0) * plotW;
  const toY = (weight: number) => baseY - clamp(weight, 0, 1) * plotH;

  // Sigmoid curve (at symmetric sigma^2 ratio = 0)
  const pts: string[] = [];
  for (let k = 0; k <= 40; k++) {
    const d = (2.0 * k) / 40;
    const ell = clamp(cPrior - 0.5 * piBms * d * d, -5, 5);
    const sig = 1 / (1 + Math.exp(-ell));
    pts.push(`${k === 0 ? "M" : "L"}${toX(d).toFixed(1)},${toY(sig).toFixed(1)}`);
  }

  // Plot actual neighbors of `agent`
  const N = snapshot.agents.length;
  const peers: Array<{ id: number; diff: number; wij: number; belief: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === agent.id) continue;
    const wij = W[agent.id * N + j];
    const diff = Math.abs(agent.expression - snapshot.agents[j].expression);
    if (wij > 0.05 || diff > 0.7) {
      peers.push({ id: j, diff, wij, belief: snapshot.agents[j].belief });
    }
  }

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Live Trust Cliff Wᵢⱼ(|Δs|) · Agent #{agent.id}</span>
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

        {/* BMS Sigmoid Curve */}
        <path d={pts.join(" ")} fill="none" stroke="#38bdf8" strokeWidth="2.0" />

        {/* Live peer dots */}
        {peers.slice(0, 14).map((p) => (
          <circle
            key={p.id}
            cx={toX(p.diff)}
            cy={toY(p.wij)}
            r="3.2"
            fill={beliefHex(p.belief)}
            stroke="#0b1120"
            strokeWidth="0.9"
            opacity="0.9"
          />
        ))}

        <text x={padL - 4} y={topY + 3} textAnchor="end" fontSize="8" fill="#94a3b8">
          1.0
        </text>
        <text x={padL - 4} y={baseY + 2} textAnchor="end" fontSize="8" fill="#94a3b8">
          0.0
        </text>
        <text x={padL} y={h - 3} fontSize="8.5" fill="#6ee7b7">
          agree (Δs=0)
        </text>
        <text x={w - padR} y={h - 3} textAnchor="end" fontSize="8.5" fill="#fda4af">
          disagree (Δs=2)
        </text>
      </svg>
    </div>
  );
}

/**
 * Block 5 Diagram: Live Gaussian Precision Bell Curves (Narrow Sheltered Apex vs Wide Exposed Leaf).
 * Shows visually WHY ln(sigma_leaf^2 / sigma_apex^2) > 0 produces asymmetric one-way deference!
 */
export function PrecisionBellsSvg({
  snapshot,
  params,
}: {
  snapshot: EmergentSnapshot;
  params: EmergentParams;
}) {
  const w = 292;
  const h = 88;
  const padX = 16;
  const baseY = h - 16;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const sorted = [...snapshot.agents].sort((a, b) => a.sigma2 - b.sigma2);
  const topMind =
    snapshot.metrics.apexId >= 0 ? snapshot.agents[snapshot.metrics.apexId] : sorted[0];
  const leafMind = sorted[sorted.length - 1] ?? snapshot.agents[0];

  const sigA = Math.sqrt(Math.max(0.012, topMind.sigma2));
  const sigB = Math.sqrt(Math.max(0.012, leafMind.sigma2));
  const logRatio = Math.log(leafMind.sigma2 / topMind.sigma2);
  const bonus = params.certaintyFeedback * 1.9 * logRatio;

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

        {/* Wide uncertain leaf bell */}
        <path
          d={bellPath(leafMind.belief, sigB)}
          fill="rgba(56,189,248,0.14)"
          stroke="#38bdf8"
          strokeWidth="1.6"
        />

        {/* Sharp sheltered apex bell */}
        <path
          d={bellPath(topMind.belief, sigA)}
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
