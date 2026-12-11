import type {
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";

interface SidebarProps {
  params: EmergentParams;
  snapshot: EmergentSnapshot;
  onChangeParams: (patch: Partial<EmergentParams>, reset?: boolean) => void;
  onDethroneApex: () => void;
}

interface InspectorProps {
  selectedId: number | null;
  snapshot: EmergentSnapshot;
  W: Float64Array;
  onClose: () => void;
  onSelect: (id: number) => void;
}

function LabSlider({
  label,
  hint,
  value,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-slider">
      <div className="sr-slider-head">
        <span className="sr-slider-label">{label}</span>
        <span className="sr-slider-val">{Math.round(value * 100)}%</span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-slider-hint">{hint}</div>
    </div>
  );
}

export function EmergentLabSidebar({
  params,
  snapshot,
  onChangeParams,
  onDethroneApex,
}: SidebarProps) {
  const m = snapshot.metrics;

  return (
    <aside className="sr-sidebar">
      <div className="sr-kicker">Pure Pairwise Bayes · No Seating Chart</div>
      <h2 className="sr-chapter-title">Zero-Scaffold Lab</h2>
      <p className="sr-sandbox-intro">
        No <code>unitId</code>, no <code>treeSlot</code>, no hardcoded Crown. 24 identical agents
        update pairwise trust <code>W_ij</code> strictly via BMS disagreement &amp; exact Bayes
        precision ratio <code>ln(σᵢ²/σⱼ²)</code>.
      </p>

      <div className="sr-lab-status">
        <span>Emergent Regime</span>
        <strong className="sr-regime-tag">{m.regimeLabel}</strong>
      </div>

      <div className="sr-try-group" style={{ marginBottom: 10 }}>
        <div className="sr-try-label">Experiments (Find the Seams!)</div>
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onChangeParams(
              {
                certaintyFeedback: 0,
                bmsSelectivity: 0.25,
                conformityCost: 0.20,
                realityExposure: 0.65,
                beaconActive: false,
              },
              true,
            )
          }
        >
          1. Symmetric Seam (α=0 → Zero Hierarchy)
        </button>
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onChangeParams(
              {
                certaintyFeedback: 0.92,
                bmsSelectivity: 0.42,
                conformityCost: 0.78,
                realityExposure: 0.78,
                beaconActive: true,
                beaconX: 0.72,
                beaconY: 0.34,
              },
              true,
            )
          }
        >
          2. Insulation Paradox (Hierarchy Genesis)
        </button>
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onChangeParams(
              {
                certaintyFeedback: 0.05,
                bmsSelectivity: 0.96,
                conformityCost: 0.35,
                realityExposure: 0.15,
                beaconActive: false,
              },
              true,
            )
          }
        >
          3. Spontaneous Tribal Cliques (Zero unitId)
        </button>
        <button
          type="button"
          className="sr-action-btn sr-xray-cta"
          onClick={onDethroneApex}
        >
          4. Dethrone Emergent Apex (Drop Reality on Top)
        </button>
      </div>

      <div className="sr-controls-scroll">
        <LabSlider
          label="Certainty Feedback (α)"
          hint="0% = symmetric flat mesh · 100% = strong ln(σᵢ²/σⱼ²) authority"
          value={params.certaintyFeedback}
          onChange={(v) => onChangeParams({ certaintyFeedback: v })}
        />
        <LabSlider
          label="BMS Selectivity (Π_bms)"
          hint="How sharply disagreement severs pairwise trust W_ij"
          value={params.bmsSelectivity}
          onChange={(v) => onChangeParams({ bmsSelectivity: v })}
        />
        <LabSlider
          label="Conformity Cost (Π_conf)"
          hint="Cost of surprising peers who watch/trust you (drives PIMO)"
          value={params.conformityCost}
          onChange={(v) => onChangeParams({ conformityCost: v })}
        />
        <LabSlider
          label="Reality Exposure Gradient"
          hint="Heterogeneous contact with noisy outside reality"
          value={params.realityExposure}
          onChange={(v) => onChangeParams({ realityExposure: v })}
        />

        <div className="sr-beacon-box">
          <div className="sr-segmented">
            <button
              type="button"
              className={params.authorityElevation ? "active" : ""}
              onClick={() => onChangeParams({ authorityElevation: !params.authorityElevation })}
            >
              {params.authorityElevation ? "Y = Authority: ON" : "Y = Authority: OFF"}
            </button>
            <button
              type="button"
              className={params.beaconActive ? "active" : ""}
              onClick={() => onChangeParams({ beaconActive: !params.beaconActive })}
            >
              {params.beaconActive ? "Beacon: ON" : "Beacon: OFF"}
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}

export function EmergentInspector({
  selectedId,
  snapshot,
  W,
  onClose,
  onSelect,
}: InspectorProps) {
  if (selectedId === null) return null;
  const a = snapshot.agents[selectedId];
  if (!a) return null;
  const N = snapshot.agents.length;
  const isApex = snapshot.metrics.apexId === a.id;

  // Compute top 4 outgoing deference links (who a trusts) and top 4 incoming trust links (who defers to a)
  const outgoing: Array<{ id: number; w: number; logRatio: number }> = [];
  const incoming: Array<{ id: number; w: number; asym: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === a.id) continue;
    const wij = W[a.id * N + j];
    const wji = W[j * N + a.id];
    const other = snapshot.agents[j];
    outgoing.push({
      id: j,
      w: wij,
      logRatio: Math.log(a.sigma2 / other.sigma2),
    });
    incoming.push({ id: j, w: wji, asym: wji - wij });
  }
  outgoing.sort((x, y) => y.w - x.w);
  incoming.sort((x, y) => y.w - x.w);

  const roleSummary = isApex
    ? "Spontaneous Apex (Lowest σ² · Most Trusted)"
    : a.inTrust < 0.14
      ? "Spontaneously Isolated / Excommunicated"
      : a.maskGap > 0.18
        ? "Spontaneous PIMO (Private Doubt / Public Mask)"
        : a.inTrust > a.outTrust + 0.12
          ? "Emergent Core / Mid-Tier Authority"
          : a.outTrust > a.inTrust + 0.12
            ? "Reality-Exposed Periphery (Deferring Up)"
            : "Symmetric Egalitarian Peer";

  return (
    <aside className="sr-inspector">
      <div className="sr-insp-head">
        <div>
          <div className="sr-kicker">
            Unlabeled Agent · Emergent Cluster #{a.clusterId + 1}
          </div>
          <h3>Agent #{a.id}</h3>
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="sr-status-pill">{roleSummary}</div>

      <div className="sr-compact-strip">
        <div>
          <span>b</span>
          <strong style={{ color: a.belief < -0.15 ? "#22d3ee" : "#fb7185" }}>
            {a.belief >= 0 ? "+" : ""}
            {a.belief.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>s</span>
          <strong style={{ color: a.expression < -0.15 ? "#22d3ee" : "#fb7185" }}>
            {a.expression >= 0 ? "+" : ""}
            {a.expression.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>σ²</span>
          <strong style={{ color: a.sigma2 > 0.35 ? "#38bdf8" : "#fbbf24" }}>
            {a.sigma2.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>Auth</span>
          <strong style={{ color: "#fcd34d" }}>{Math.round(a.authority * 100)}%</strong>
        </div>
      </div>

      <div className="sr-stat-grid">
        <div>
          <span>Incoming Trust (others → me)</span>
          <strong style={{ color: "#fbbf24" }}>{Math.round(a.inTrust * 100)}%</strong>
        </div>
        <div>
          <span>Outgoing Deference (me → others)</span>
          <strong style={{ color: "#38bdf8" }}>{Math.round(a.outTrust * 100)}%</strong>
        </div>
        <div>
          <span>Direct Reality Π_ext</span>
          <strong>{a.piExt.toFixed(2)}</strong>
        </div>
        <div>
          <span>Mask Gap |s − b|/2</span>
          <strong style={{ color: a.maskGap > 0.18 ? "#c084fc" : "#94a3b8" }}>
            {Math.round(a.maskGap * 100)}%
          </strong>
        </div>
      </div>

      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span>Who I Defer To (W_ij &amp; Bayes Factor)</span>
        </div>
        <div className="sr-trust-list">
          {outgoing.slice(0, 4).map((it) => (
            <button
              key={it.id}
              type="button"
              className="sr-trust-row"
              onClick={() => onSelect(it.id)}
            >
              <span>→ Agent #{it.id}</span>
              <span className="sr-mono">
                W {it.w.toFixed(2)} · ln {it.logRatio >= 0 ? "+" : ""}
                {it.logRatio.toFixed(1)}
              </span>
            </button>
          ))}
        </div>
      </section>

      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span>Who Defers To Me (W_ji)</span>
        </div>
        <div className="sr-trust-list">
          {incoming.slice(0, 4).map((it) => (
            <button
              key={it.id}
              type="button"
              className="sr-trust-row"
              onClick={() => onSelect(it.id)}
            >
              <span>← Agent #{it.id}</span>
              <span className="sr-mono" style={{ color: it.asym > 0.15 ? "#fcd34d" : "#94a3b8" }}>
                W {it.w.toFixed(2)} ({it.asym >= 0 ? "+" : ""}
                {it.asym.toFixed(2)})
              </span>
            </button>
          ))}
        </div>
      </section>
    </aside>
  );
}
