import type {
  AgentState,
  HighlightTerm,
  TransparencyLayer,
} from "../engine/types";

interface Props {
  agent: AgentState;
  layer: Exclude<TransparencyLayer, 0>;
  pureAIF: boolean;
  enablePlanning: boolean;
  highlightTerm: HighlightTerm;
  onHoverTerm: (term: HighlightTerm) => void;
}

function ProvBadge({ kind, label }: { kind: "core" | "prior" | "bolted" | "pure"; label: string }) {
  return <span className={`sr-prov ${kind}`}>{label}</span>;
}

/** Compact Expected Free Energy G(pi) = Risk - Info Gain card */
function EFEPolicyCard({ agent, enablePlanning }: { agent: AgentState; enablePlanning: boolean }) {
  const plan = agent.decomp.plan;
  if (!plan || plan.socialPolicies.length === 0) return null;

  return (
    <section className="sr-xray-card">
      <div className="sr-xray-card-head">
        <span className="sr-head-with-prov">
          Expected Free Energy G(π)
          <ProvBadge
            kind={enablePlanning ? "pure" : "core"}
            label={enablePlanning ? "Active H=5" : "Preview"}
          />
        </span>
        <strong className="sr-mono" style={{ color: agent.beliefVar > 0.28 ? "#22d3ee" : "#94a3b8" }}>
          σ² {agent.beliefVar.toFixed(2)}
        </strong>
      </div>
      <div className="sr-efe-list">
        {plan.socialPolicies.map((pol) => {
          const isWin = pol.id === plan.topSocialId;
          const pct = Math.round(pol.prob * 100);
          return (
            <div key={pol.id} className={`sr-efe-row${isWin ? " win" : ""}`}>
              <div className="sr-efe-head">
                <span>{pol.label}</span>
                <span className="sr-efe-nums">
                  <em className="risk" title="Pragmatic Risk">R {pol.risk.toFixed(1)}</em>
                  <em className="info" title="Epistemic Info Gain">I {pol.infoGain.toFixed(1)}</em>
                  <strong>{pct}%</strong>
                </span>
              </div>
              <div className="sr-efe-track">
                <div
                  className="sr-efe-fill"
                  style={{
                    width: `${pct}%`,
                    background:
                      pol.id === "investigate"
                        ? "#22d3ee"
                        : pol.id === "mask"
                          ? "#c084fc"
                          : pol.id === "exit"
                            ? "#fbbf24"
                            : "#34d399",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function fmtSigned(v: number, digits = 2): string {
  const s = v >= 0 ? "+" : "−";
  return `${s}${Math.abs(v).toFixed(digits)}`;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function TugRow({
  label,
  value,
  maxAbs,
  color,
  term,
  activeTerm,
  onHoverTerm,
}: {
  label: string;
  value: number;
  maxAbs: number;
  color: string;
  term: HighlightTerm;
  activeTerm: HighlightTerm;
  onHoverTerm: (t: HighlightTerm) => void;
}) {
  const pct = Math.min(50, (Math.abs(value) / Math.max(0.5, maxAbs)) * 50);
  const left = value < 0 ? 50 - pct : 50;
  const isLit = term !== null && activeTerm === term;

  return (
    <div
      className={`sr-tug-row${isLit ? " lit" : ""}`}
      onMouseEnter={() => onHoverTerm(term)}
      onMouseLeave={() => onHoverTerm(null)}
    >
      <div className="sr-tug-head">
        <span className="sr-tug-label">
          <i className="sr-swatch" style={{ background: color }} />
          {label}
        </span>
        <strong style={{ color }}>{fmtSigned(value)}</strong>
      </div>
      <div className="sr-tug-track">
        <div className="sr-tug-zero" />
        <div
          className="sr-tug-bar"
          style={{
            left: `${left}%`,
            width: `${Math.max(pct, Math.abs(value) > 0.02 ? 1.5 : 0)}%`,
            background: color,
          }}
        />
      </div>
    </div>
  );
}

/** Layer 1: Live Signed Force Tug-of-War & Kinetic Decomposition */
function ForcesView({ agent, pureAIF, enablePlanning, highlightTerm, onHoverTerm }: Omit<Props, "layer">) {
  const d = agent.decomp;
  const spiritForce = d.fWhole + d.fSpirit;
  const tribeForce = d.fTribe + d.fRep;
  const maxB = Math.max(
    1.6,
    Math.abs(d.fExt),
    Math.abs(d.fSelf),
    Math.abs(d.fSpec),
    Math.abs(d.fUnit),
    Math.abs(spiritForce),
    Math.abs(tribeForce),
  );
  const maxS = Math.max(1.6, Math.abs(d.fAuth), Math.abs(d.fMem));

  const kinItems = [
    { label: "Align", val: Math.hypot(d.kinAlign.x, d.kinAlign.y), color: "#34d399" },
    { label: "Cohesion", val: Math.hypot(d.kinCoh.x, d.kinCoh.y), color: "#818cf8" },
    { label: "Separation", val: Math.hypot(d.kinSep.x, d.kinSep.y), color: "#fbbf24" },
    { label: "Tree Morph", val: Math.hypot(d.kinMorph.x, d.kinMorph.y), color: "#fb7185" },
    { label: "Predator", val: Math.hypot(d.kinBeacon.x, d.kinBeacon.y), color: "#22d3ee" },
    { label: "Net |a|", val: Math.hypot(d.kinNet.x, d.kinNet.y), color: "#f8fafc" },
  ];

  return (
    <div className="sr-xray-stack">
      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            Belief Tug-of-War (−∂F/∂b)
            <ProvBadge
              kind={!pureAIF && d.piRep > 0.05 ? "bolted" : "core"}
              label={!pureAIF && d.piRep > 0.05 ? "AIF + V_rep" : "Core AIF"}
            />
          </span>
          <strong className="sr-mono">db/dt {fmtSigned(d.dbDt)}</strong>
        </div>
        <div className="sr-axis-hint">
          <span>← Reality (−1)</span>
          <span>0</span>
          <span>Spirit (+1) →</span>
        </div>
        <TugRow
          label={`Reality (Π ${d.piExt.toFixed(1)})`}
          value={d.fExt}
          maxAbs={maxB}
          color="#22d3ee"
          term="reality"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
        <TugRow
          label={`Embodied Self (Π ${d.piSelf.toFixed(1)})`}
          value={d.fSelf}
          maxAbs={maxB}
          color="#818cf8"
          term="self"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
        {d.piSpec > 0.05 && (
          <TugRow
            label={`Role Arm (Π ${d.piSpec.toFixed(1)})`}
            value={d.fSpec}
            maxAbs={maxB}
            color="#38bdf8"
            term="unit"
            activeTerm={highlightTerm}
            onHoverTerm={onHoverTerm}
          />
        )}
        <TugRow
          label={`Inner Unit · w² (Π ${d.piUnitEff.toFixed(1)})`}
          value={d.fUnit}
          maxAbs={maxB}
          color="#34d399"
          term="unit"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
        <TugRow
          label={`Whole + Spirit (Π ${(d.piWholeEff + d.piSpiritEff).toFixed(1)})`}
          value={spiritForce}
          maxAbs={maxB}
          color="#fb7185"
          term="spirit"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
        {(d.piTribe > 0.05 || d.piRep > 0.05) && (
          <TugRow
            label={`Tribal / Repel (Π ${d.piTribe.toFixed(1)})`}
            value={tribeForce}
            maxAbs={maxB}
            color="#f59e0b"
            term="tribe"
            activeTerm={highlightTerm}
            onHoverTerm={onHoverTerm}
          />
        )}
      </section>

      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            Public Mask Pulls (−∂F/∂s)
            <ProvBadge kind="core" label="Core AIF" />
          </span>
          <strong className="sr-mono">ds/dt {fmtSigned(d.dsDt)}</strong>
        </div>
        <TugRow
          label={`Authenticity (b = ${fmtSigned(agent.belief)})`}
          value={d.fAuth}
          maxAbs={maxS}
          color="#a78bfa"
          term="auth"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
        <TugRow
          label={`Membrane Threat (Π ${d.piMemEff.toFixed(1)})`}
          value={d.fMem}
          maxAbs={maxS}
          color="#c084fc"
          term="membrane"
          activeTerm={highlightTerm}
          onHoverTerm={onHoverTerm}
        />
      </section>

      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            Spatial Kinetic Forces (dv/dt)
            <ProvBadge
              kind={pureAIF ? "pure" : "prior"}
              label={pureAIF ? "Pure Flocking" : "AIF + Arena"}
            />
          </span>
          <strong className="sr-mono">|v| {Math.hypot(agent.vx, agent.vy).toFixed(2)}</strong>
        </div>
        <div className="sr-kin-grid">
          {kinItems.map((it) => (
            <div key={it.label} className="sr-kin-cell">
              <span>
                <i className="sr-swatch" style={{ background: it.color }} />
                {it.label}
              </span>
              <strong>{it.val.toFixed(2)}</strong>
            </div>
          ))}
        </div>
      </section>

      <EFEPolicyCard agent={agent} enablePlanning={enablePlanning} />
    </div>
  );
}

/** Layer 2: Precision-Weighted Prediction Error Channels (ξ = Π_eff · |ε|) */
function ErrorsView({ agent, pureAIF, highlightTerm, onHoverTerm }: Omit<Props, "layer">) {
  const d = agent.decomp;
  const spiritPi = d.piWholeEff + d.piSpiritEff;
  const spiritXi = d.xiWhole + d.piSpiritEff * Math.abs(agent.belief - d.targetSpirit);
  const authXi = d.piAuth * d.errMask;

  const rows: Array<{
    name: string;
    pi: number;
    err: number;
    xi: number;
    color: string;
    term: HighlightTerm;
  }> = [
    { name: "Reality", pi: d.piExt, err: d.errExt, xi: d.xiExt, color: "#22d3ee", term: "reality" },
    { name: "Inner Unit", pi: d.piUnitEff, err: d.errUnit, xi: d.xiUnit, color: "#34d399", term: "unit" },
    { name: "Whole/Spirit", pi: spiritPi, err: d.errWhole, xi: spiritXi, color: "#fb7185", term: "spirit" },
    { name: "Membrane", pi: d.piMemEff, err: Math.abs(agent.expression - d.targetConform), xi: d.xiMask, color: "#c084fc", term: "membrane" },
    { name: "Mask Auth", pi: d.piAuth, err: d.errMask, xi: authXi, color: "#a78bfa", term: "auth" },
  ];

  const maxXi = Math.max(1.2, ...rows.map((r) => r.xi));
  const wSq = agent.standing * agent.standing;

  return (
    <div className="sr-xray-stack">
      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span>Precision × Error Channels</span>
          <strong className="sr-mono">ξ = Π·|ε|</strong>
        </div>

        <div className="sr-err-header">
          <span>Channel</span>
          <span>Π_eff</span>
          <span>|ε|</span>
          <span>ξ</span>
        </div>

        <div className="sr-err-list">
          {rows.map((r) => {
            const pct = Math.min(100, (r.xi / maxXi) * 100);
            const isLit = highlightTerm === r.term;
            const silent = r.xi < 0.12;
            return (
              <div
                key={r.name}
                className={`sr-err-row${isLit ? " lit" : ""}${silent ? " silent" : ""}`}
                onMouseEnter={() => onHoverTerm(r.term)}
                onMouseLeave={() => onHoverTerm(null)}
              >
                <div className="sr-err-cols">
                  <span className="sr-tug-label">
                    <i className="sr-swatch" style={{ background: r.color }} />
                    {r.name}
                  </span>
                  <span className="sr-mono">{r.pi.toFixed(1)}</span>
                  <span className="sr-mono">{r.err.toFixed(2)}</span>
                  <strong className="sr-mono" style={{ color: silent ? "#64748b" : r.color }}>
                    {r.xi.toFixed(2)}
                  </strong>
                </div>
                <div className="sr-err-track">
                  <div className="sr-err-fill" style={{ width: `${pct}%`, background: r.color }} />
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <section
        className={`sr-xray-card sr-hoverable${highlightTerm === "membrane" ? " lit" : ""}`}
        onMouseEnter={() => onHoverTerm("membrane")}
        onMouseLeave={() => onHoverTerm(null)}
      >
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            {d.echoGateMean < 0.92 ? "Blanket & Echo Gate" : "Markov Blanket (w²)"}
            <ProvBadge
              kind={pureAIF ? "pure" : "bolted"}
              label={pureAIF ? "Pure BMS / t-Prec" : "Bolted-On"}
            />
          </span>
          <strong className="sr-mono" style={{ color: wSq < 0.08 || d.echoGateMean < 0.5 ? "#22d3ee" : "#c084fc" }}>
            {d.echoGateMean < 0.92
              ? `w² ${Math.round(wSq * 100)}% · echo ${Math.round(d.echoGateMean * 100)}%`
              : `${Math.round(wSq * 100)}% open`}
          </strong>
        </div>
        <p className="sr-gate-note">
          {d.echoGateMean < 0.65
            ? `Selective attention leaves only ${Math.round(d.echoGateMean * 100)}% precision open to out-tribe peers — echo chambers form bottom-up without formal shunning.`
            : wSq < 0.08
              ? `w = ${agent.standing.toFixed(2)} → w² = ${wSq.toFixed(2)}. Social & membrane error pipes are pinched shut — external belief no longer triggers peer strain.`
              : `w = ${agent.standing.toFixed(2)} → w² = ${wSq.toFixed(2)}. Every unit & membrane channel scales by w²; dissent stays loud until either belief conforms or w collapses.`}
        </p>
      </section>

      <section
        className={`sr-xray-card sr-hoverable${highlightTerm === "policing" ? " lit" : ""}`}
        onMouseEnter={() => onHoverTerm("policing")}
        onMouseLeave={() => onHoverTerm(null)}
      >
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            Policing & Model Evidence
            <ProvBadge kind={pureAIF ? "pure" : "bolted"} label={pureAIF ? "−∂F/∂p" : "Heuristic"} />
          </span>
          <strong className="sr-mono">ε_v {d.errHeading.toFixed(2)}</strong>
        </div>
        <div className="sr-mini-pair">
          <div>
            <span>Public Dev |s − s̄_u|</span>
            <strong>{Math.abs(d.devInd).toFixed(2)}</strong>
          </div>
          <div>
            <span>{pureAIF ? "BMS ΔF (F_in−F_out)" : "Ostracism Rate"}</span>
            <strong style={{ color: (pureAIF ? d.bmsDeltaF > 0 : d.ostracCoeff > 0.2) ? "#fbbf24" : "#94a3b8" }}>
              {pureAIF ? fmtSigned(d.bmsDeltaF) : `${d.ostracCoeff.toFixed(2)}/s`}
            </strong>
          </div>
        </div>
      </section>
    </div>
  );
}

/** Layer 3: Real-time 60fps SVG Free-Energy Bowls F(b), F(s), Membrane Phase Line dw/dt, & Hover Equations */
function LandscapeView({ agent, pureAIF, enablePlanning, highlightTerm, onHoverTerm }: Omit<Props, "layer">) {
  const d = agent.decomp;
  const W = 304;

  // --- Plot 1: Belief Free-Energy Bowl F_i(b) over b in [-1.1, +1.1] ---
  const H1 = 108;
  const padL = 22;
  const padR = 10;
  const padT = 12;
  const padB = 18;
  const pw = W - padL - padR;
  const ph1 = H1 - padT - padB;
  const bMin = -1.1;
  const bMax = 1.1;
  const samples = 44;

  const TRIBE_GAMMA = 2.0;
  const SIGMA_REP = 0.65;
  const poleGapSq = (d.tribePoleB - d.tribePoleA) ** 2;
  const tribeBaseline =
    d.piTribe > 0
      ? -(1 / TRIBE_GAMMA) * Math.log(1 + Math.exp(-0.5 * TRIBE_GAMMA * d.piTribe * poleGapSq))
      : 0;

  const evalExt = (b: number) => 0.5 * d.piExt * (b - d.targetExt) ** 2;
  const evalSelf = (b: number) => 0.5 * d.piSelf * (b - d.targetSelf) ** 2;
  const evalSpec = (b: number) => 0.5 * d.piSpec * (b - d.targetSpec) ** 2;
  const evalUnit = (b: number) => 0.5 * d.piUnitEff * (b - d.targetUnit) ** 2;
  const evalSpirit = (b: number) =>
    0.5 * d.piWholeEff * (b - d.targetWhole) ** 2 +
    0.5 * d.piSpiritEff * (b - d.targetSpirit) ** 2;
  const evalTribeAndRep = (b: number) => {
    let val = 0;
    if (d.piTribe > 0.02) {
      const eA = 0.5 * d.piTribe * (b - d.tribePoleA) ** 2;
      const eB = 0.5 * d.piTribe * (b - d.tribePoleB) ** 2;
      const m = eA < eB ? eA : eB;
      const diff = Math.abs(eA - eB);
      val += Math.max(0, m - (1 / TRIBE_GAMMA) * Math.log(1 + Math.exp(-TRIBE_GAMMA * diff)) - tribeBaseline);
    }
    if (d.piRep > 0.02) {
      const dr = b - d.repTarget;
      val += 0.5 * d.piRep * Math.exp(-(dr * dr) / (2 * SIGMA_REP * SIGMA_REP));
    }
    return val;
  };
  const evalTotalB = (b: number) =>
    evalExt(b) + evalSelf(b) + evalSpec(b) + evalUnit(b) + evalSpirit(b) + evalTribeAndRep(b) + 0.02 * b * b;
  const isDoubleWell = d.piTribe > 0.4 && Math.abs(d.tribePoleB - d.tribePoleA) > 0.45;

  const liveFb = evalTotalB(agent.belief);
  const fEdgeL = evalTotalB(-1.0);
  const fEdgeR = evalTotalB(1.0);
  const fMid = evalTotalB(0.0);
  const yMaxB = Math.max(
    2.4,
    Math.min(28, Math.max(liveFb * 1.9, d.beliefFloorF * 2.1 + 1.2, Math.min(fEdgeL, fEdgeR) * 1.35, fMid * 1.25)),
  );

  const bxToX = (b: number) => padL + ((b - bMin) / (bMax - bMin)) * pw;
  const fyToY1 = (f: number) => padT + ph1 - (Math.max(0, f) / yMaxB) * ph1;

  const buildCurve = (fn: (x: number) => number, x0: number, x1: number, toX: (x: number) => number, toY: (y: number) => number) => {
    let pts = "";
    for (let k = 0; k <= samples; k++) {
      const x = x0 + (k / samples) * (x1 - x0);
      pts += `${k === 0 ? "M" : "L"}${toX(x).toFixed(1)},${toY(fn(x)).toFixed(1)} `;
    }
    return pts;
  };

  const totalBPath = buildCurve(evalTotalB, bMin, bMax, bxToX, fyToY1);
  const floorY = fyToY1(d.beliefFloorF);
  const marbleBX = bxToX(clamp(agent.belief, bMin, bMax));
  const marbleBY = fyToY1(liveFb);

  // --- Plot 2: Public Mask Bowl F_i(s) over s in [-1.1, +1.1] ---
  const H2 = 90;
  const ph2 = H2 - padT - padB;
  const evalAuth = (s: number) => 0.5 * d.piAuth * (s - agent.belief) ** 2;
  const evalMem = (s: number) => 0.5 * d.piMemEff * (s - d.targetConform) ** 2;
  const evalTotalS = (s: number) => evalAuth(s) + evalMem(s);

  const liveFs = evalTotalS(agent.expression);
  const yMaxS = Math.max(
    2.4,
    Math.min(32, Math.max(liveFs * 2.5 + 1.5, evalAuth(d.targetConform) * 1.15, evalMem(agent.belief) * 1.05)),
  );
  const fyToY2 = (f: number) => padT + ph2 - (Math.max(0, f) / yMaxS) * ph2;

  const totalSPath = buildCurve(evalTotalS, bMin, bMax, bxToX, fyToY2);
  const authPath = buildCurve(evalAuth, bMin, bMax, bxToX, fyToY2);
  const memPath = buildCurve(evalMem, bMin, bMax, bxToX, fyToY2);
  const marbleSX = bxToX(clamp(agent.expression, bMin, bMax));
  const marbleSY = fyToY2(liveFs);

  // --- Plot 3: Membrane Phase Line dw/dt over w in [0, 1] ---
  const H3 = 82;
  const ph3 = H3 - padT - padB;
  const wxToX = (w: number) => padL + clamp(w, 0, 1) * pw;
  const dwLim = Math.max(0.45, d.reincCoeff * 1.25, d.ostracCoeff * 1.15);
  const dwToY = (v: number) => padT + ph3 * 0.5 - (clamp(v, -dwLim, dwLim) / dwLim) * (ph3 * 0.46);

  const evalReinc = (w: number) => d.reincCoeff * (1 - w);
  const evalNegOstrac = (w: number) => -d.ostracCoeff * w;
  const evalDw = (w: number) => evalReinc(w) + evalNegOstrac(w);

  const reincPath = buildCurve(evalReinc, 0, 1, wxToX, dwToY);
  const ostracPath = buildCurve(evalNegOstrac, 0, 1, wxToX, dwToY);
  const dwPath = buildCurve(evalDw, 0, 1, wxToX, dwToY);
  const wStar = d.reincCoeff + d.ostracCoeff > 1e-4 ? d.reincCoeff / (d.reincCoeff + d.ostracCoeff) : agent.standing;
  const liveWX = wxToX(agent.standing);
  const liveWY = dwToY(d.dwDt);

  const eqChips: Array<{
    term: HighlightTerm;
    label: string;
    formula: string;
    color: string;
  }> = [
    {
      term: "reality",
      label: "Reality",
      formula: `−${d.piExt.toFixed(1)}·(${fmtSigned(agent.belief - d.targetExt)}) = ${fmtSigned(d.fExt)}`,
      color: "#22d3ee",
    },
    {
      term: "unit",
      label: "Unit·w²",
      formula: `−${d.piUnitEff.toFixed(1)}·(${fmtSigned(agent.belief - d.targetUnit)}) = ${fmtSigned(d.fUnit)}`,
      color: "#34d399",
    },
    {
      term: "spirit",
      label: "Spirit",
      formula: `−${(d.piWholeEff + d.piSpiritEff).toFixed(1)}·(${fmtSigned(agent.belief - d.targetSpirit)}) = ${fmtSigned(d.fWhole + d.fSpirit)}`,
      color: "#fb7185",
    },
    {
      term: "auth",
      label: "Auth",
      formula: `−${d.piAuth.toFixed(1)}·(s−b) = ${fmtSigned(d.fAuth)}`,
      color: "#a78bfa",
    },
    {
      term: "membrane",
      label: "Membrane",
      formula: `−${d.piMemEff.toFixed(1)}·(s−s̄) = ${fmtSigned(d.fMem)}`,
      color: "#c084fc",
    },
    d.piTribe > 0.05 || d.piRep > 0.05
      ? {
          term: "tribe",
          label: "Tribal 2-Well",
          formula: `F_tr+V_rep = ${fmtSigned(d.fTribe + d.fRep)}`,
          color: "#f59e0b",
        }
      : {
          term: "policing",
          label: "Ostracism",
          formula: `−${d.ostracCoeff.toFixed(2)}·w = ${fmtSigned(-d.ostracCoeff * agent.standing)}`,
          color: "#fbbf24",
        },
  ];

  return (
    <div className="sr-xray-stack">
      {/* SVG 1: Belief Free-Energy Bowl F(b) */}
      <section className="sr-xray-card sr-plot-card">
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            {isDoubleWell ? "Double-Well F(b)" : "Belief Bowl F(b)"}
            <ProvBadge
              kind={!pureAIF && d.piRep > 0.05 ? "bolted" : "core"}
              label={!pureAIF && d.piRep > 0.05 ? "AIF+V_rep" : "Core AIF"}
            />
          </span>
          <strong className="sr-mono" style={{ color: isDoubleWell ? "#f59e0b" : d.beliefFloorF > 0.35 ? "#fbbf24" : "#94a3b8" }}>
            {isDoubleWell ? `2-WELL · ${d.beliefFloorF.toFixed(1)}` : `F_min ${d.beliefFloorF.toFixed(2)}`}
          </strong>
        </div>
        <svg viewBox={`0 0 ${W} ${H1}`} className="sr-svg-plot" role="img" aria-label="Belief Free Energy Bowl">
          <defs>
            <clipPath id="clip-bowl-b">
              <rect x={padL} y={padT - 3} width={pw} height={ph1 + 4} />
            </clipPath>
          </defs>
          {/* Axis baseline & zero vertical */}
          <line x1={padL} y1={padT + ph1} x2={W - padR} y2={padT + ph1} stroke="rgba(148,163,184,0.22)" strokeWidth="1" />
          <line x1={bxToX(0)} y1={padT} x2={bxToX(0)} y2={padT + ph1} stroke="rgba(148,163,184,0.14)" strokeDasharray="3 3" strokeWidth="1" />

          <g clipPath="url(#clip-bowl-b)">
            {/* Individual quadratic component parabolas */}
            {d.piExt > 0.08 && (
              <path
                d={buildCurve(evalExt, bMin, bMax, bxToX, fyToY1)}
                fill="none"
                stroke="#22d3ee"
                strokeOpacity={highlightTerm === "reality" ? 1 : 0.48}
                strokeWidth={highlightTerm === "reality" ? 2.4 : 1.1}
                strokeDasharray={highlightTerm === "reality" ? undefined : "3 3"}
              />
            )}
            {d.piSelf > 0.08 && (
              <path
                d={buildCurve(evalSelf, bMin, bMax, bxToX, fyToY1)}
                fill="none"
                stroke="#818cf8"
                strokeOpacity={highlightTerm === "self" ? 1 : 0.42}
                strokeWidth={highlightTerm === "self" ? 2.4 : 1.1}
                strokeDasharray={highlightTerm === "self" ? undefined : "3 3"}
              />
            )}
            {d.piUnitEff > 0.08 && (
              <path
                d={buildCurve(evalUnit, bMin, bMax, bxToX, fyToY1)}
                fill="none"
                stroke="#34d399"
                strokeOpacity={highlightTerm === "unit" ? 1 : 0.45}
                strokeWidth={highlightTerm === "unit" ? 2.4 : 1.1}
                strokeDasharray={highlightTerm === "unit" ? undefined : "3 3"}
              />
            )}
            {d.piWholeEff + d.piSpiritEff > 0.08 && (
              <path
                d={buildCurve(evalSpirit, bMin, bMax, bxToX, fyToY1)}
                fill="none"
                stroke="#fb7185"
                strokeOpacity={highlightTerm === "spirit" ? 1 : 0.48}
                strokeWidth={highlightTerm === "spirit" ? 2.4 : 1.1}
                strokeDasharray={highlightTerm === "spirit" ? undefined : "3 3"}
              />
            )}
            {(d.piTribe > 0.05 || d.piRep > 0.05) && (
              <path
                d={buildCurve(evalTribeAndRep, bMin, bMax, bxToX, fyToY1)}
                fill="none"
                stroke="#f59e0b"
                strokeOpacity={highlightTerm === "tribe" ? 1 : 0.72}
                strokeWidth={highlightTerm === "tribe" ? 2.6 : 1.35}
                strokeDasharray={highlightTerm === "tribe" ? undefined : "4 2"}
              />
            )}

            {/* Irreducible Residual Strain Floor F_min > 0 */}
            {d.beliefFloorF > 0.05 && (
              <>
                <line
                  x1={padL}
                  y1={floorY}
                  x2={W - padR}
                  y2={floorY}
                  stroke="rgba(251, 191, 36, 0.72)"
                  strokeDasharray="4 3"
                  strokeWidth="1.1"
                />
                <text x={padL + 3} y={Math.max(padT + 9, floorY - 3)} fill="#fcd34d" fontSize="8.5" fontFamily="ui-monospace, monospace">
                  floor {d.beliefFloorF.toFixed(1)}
                </text>
              </>
            )}

            {/* Summed Free-Energy Bowl */}
            <path d={totalBPath} fill="none" stroke="#f8fafc" strokeWidth="2.1" />
          </g>

          {/* Rolling Marble at live b_i(t) */}
          <line x1={marbleBX} y1={marbleBY} x2={marbleBX} y2={padT + ph1} stroke="rgba(103, 232, 249, 0.4)" strokeDasharray="2 2" />
          <circle cx={marbleBX} cy={marbleBY} r="5.5" fill={agent.belief < 0 ? "#22d3ee" : "#fb7185"} stroke="#ffffff" strokeWidth="1.8" />

          {/* Axis Labels */}
          <text x={padL} y={H1 - 4} fill="#67e8f9" fontSize="8.5">−1 Reality</text>
          <text x={bxToX(0)} y={H1 - 4} fill="#94a3b8" fontSize="8.5" textAnchor="middle">b = {fmtSigned(agent.belief)}</text>
          <text x={W - padR} y={H1 - 4} fill="#fda4af" fontSize="8.5" textAnchor="end">+1 Spirit</text>
        </svg>
      </section>

      {/* SVG 2: Public Mask Bowl F(s) */}
      <section className="sr-xray-card sr-plot-card">
        <div className="sr-xray-card-head">
          <span>Public Mask Bowl F(s)</span>
          <strong className="sr-mono" style={{ color: agent.maskGap > 0.2 ? "#c4b5fd" : "#94a3b8" }}>
            gap {Math.round(agent.maskGap * 100)}%
          </strong>
        </div>
        <svg viewBox={`0 0 ${W} ${H2}`} className="sr-svg-plot" role="img" aria-label="Public Mask Free Energy Bowl">
          <defs>
            <clipPath id="clip-bowl-s">
              <rect x={padL} y={padT - 3} width={pw} height={ph2 + 4} />
            </clipPath>
          </defs>
          <line x1={padL} y1={padT + ph2} x2={W - padR} y2={padT + ph2} stroke="rgba(148,163,184,0.22)" strokeWidth="1" />
          {/* Private belief reference marker */}
          <line
            x1={marbleBX}
            y1={padT}
            x2={marbleBX}
            y2={padT + ph2}
            stroke="rgba(34, 211, 238, 0.55)"
            strokeDasharray="3 3"
            strokeWidth="1.1"
          />

          <g clipPath="url(#clip-bowl-s)">
            <path
              d={authPath}
              fill="none"
              stroke="#a78bfa"
              strokeOpacity={highlightTerm === "auth" ? 1 : 0.52}
              strokeWidth={highlightTerm === "auth" ? 2.4 : 1.2}
              strokeDasharray={highlightTerm === "auth" ? undefined : "3 3"}
            />
            {d.piMemEff > 0.05 && (
              <path
                d={memPath}
                fill="none"
                stroke="#c084fc"
                strokeOpacity={highlightTerm === "membrane" ? 1 : 0.60}
                strokeWidth={highlightTerm === "membrane" ? 2.5 : 1.3}
                strokeDasharray={highlightTerm === "membrane" ? undefined : "4 2"}
              />
            )}
            <path d={totalSPath} fill="none" stroke="#f8fafc" strokeWidth="2.0" />
          </g>

          {/* Rolling Mask Marble at live s_i(t) */}
          <circle cx={marbleSX} cy={marbleSY} r="5.2" fill="#c084fc" stroke="#ffffff" strokeWidth="1.7" />

          <text x={padL} y={H2 - 4} fill="#a78bfa" fontSize="8.5">Auth @ b</text>
          <text x={bxToX(0)} y={H2 - 4} fill="#e2e8f0" fontSize="8.5" textAnchor="middle">s = {fmtSigned(agent.expression)}</text>
          <text x={W - padR} y={H2 - 4} fill="#d8b4fe" fontSize="8.5" textAnchor="end">Membrane @ s̄</text>
        </svg>
      </section>

      {/* SVG 3: Membrane Phase Line dw/dt (Pure Bayesian Model Selection vs Bolted-On Hill Switch) */}
      <section className="sr-xray-card sr-plot-card">
        <div className="sr-xray-card-head">
          <span className="sr-head-with-prov">
            {pureAIF ? "BMS Log-Odds dw/dt" : "Membrane dw/dt"}
            <ProvBadge kind={pureAIF ? "pure" : "bolted"} label={pureAIF ? "Pure BMS" : "Hill Switch"} />
          </span>
          <strong className="sr-mono" style={{ color: d.dwDt < -0.05 ? "#fb7185" : d.dwDt > 0.05 ? "#34d399" : "#94a3b8" }}>
            {pureAIF ? `ΔF ${fmtSigned(d.bmsDeltaF)}` : `${fmtSigned(d.dwDt)}/s`}
          </strong>
        </div>
        <svg viewBox={`0 0 ${W} ${H3}`} className="sr-svg-plot" role="img" aria-label="Membrane Phase Line">
          {/* Zero velocity horizontal axis */}
          <line x1={padL} y1={dwToY(0)} x2={W - padR} y2={dwToY(0)} stroke="rgba(148,163,184,0.34)" strokeWidth="1" />
          {/* Fixed point w* marker */}
          <circle cx={wxToX(wStar)} cy={dwToY(0)} r="3.2" fill="none" stroke="#94a3b8" strokeWidth="1.2" />

          <path d={reincPath} fill="none" stroke="#34d399" strokeOpacity="0.6" strokeWidth="1.1" strokeDasharray="3 3" />
          <path d={ostracPath} fill="none" stroke="#fbbf24" strokeOpacity={highlightTerm === "policing" ? 1 : 0.65} strokeWidth={highlightTerm === "policing" ? 2.2 : 1.1} strokeDasharray="3 3" />
          <path d={dwPath} fill="none" stroke="#38bdf8" strokeWidth="2.0" />

          {/* Current membrane bond w_i(t) */}
          <circle cx={liveWX} cy={liveWY} r="5.0" fill={agent.standing < 0.2 ? "#22d3ee" : "#38bdf8"} stroke="#ffffff" strokeWidth="1.7" />

          <text x={padL} y={H3 - 4} fill="#22d3ee" fontSize="8.5">0 Outside</text>
          <text x={wxToX(0.5)} y={H3 - 4} fill="#cbd5e1" fontSize="8.5" textAnchor="middle">w = {agent.standing.toFixed(2)}</text>
          <text x={W - padR} y={H3 - 4} fill="#34d399" fontSize="8.5" textAnchor="end">1 Inside</text>
        </svg>
      </section>

      {/* Hover-Linked Live Substituted Equations */}
      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span>Live Substituted Terms (Hover)</span>
          <strong className="sr-mono">F = {agent.freeEnergy.toFixed(2)}</strong>
        </div>
        <div className="sr-eq-grid">
          {eqChips.map((eq) => {
            const isLit = highlightTerm === eq.term;
            return (
              <button
                key={eq.label}
                type="button"
                className={`sr-eq-chip${isLit ? " lit" : ""}`}
                style={{ borderColor: isLit ? eq.color : undefined }}
                onMouseEnter={() => onHoverTerm(eq.term)}
                onMouseLeave={() => onHoverTerm(null)}
                onFocus={() => onHoverTerm(eq.term)}
                onBlur={() => onHoverTerm(null)}
              >
                <span style={{ color: eq.color }}>{eq.label}</span>
                <code>{eq.formula}</code>
              </button>
            );
          })}
        </div>
      </section>

      <EFEPolicyCard agent={agent} enablePlanning={enablePlanning} />
    </div>
  );
}

export function XRayPanel({ agent, layer, pureAIF, enablePlanning, highlightTerm, onHoverTerm }: Props) {
  if (layer === 1) {
    return (
      <ForcesView
        agent={agent}
        pureAIF={pureAIF}
        enablePlanning={enablePlanning}
        highlightTerm={highlightTerm}
        onHoverTerm={onHoverTerm}
      />
    );
  }
  if (layer === 2) {
    return (
      <ErrorsView
        agent={agent}
        pureAIF={pureAIF}
        enablePlanning={enablePlanning}
        highlightTerm={highlightTerm}
        onHoverTerm={onHoverTerm}
      />
    );
  }
  return (
    <LandscapeView
      agent={agent}
      pureAIF={pureAIF}
      enablePlanning={enablePlanning}
      highlightTerm={highlightTerm}
      onHoverTerm={onHoverTerm}
    />
  );
}
