import type {
  EmergentBeaconMode,
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";

interface SidebarProps {
  params: EmergentParams;
  snapshot: EmergentSnapshot;
  activePreset: string | null;
  onSelectPreset: (id: string | null) => void;
  onChangeParams: (patch: Partial<EmergentParams>, reset?: boolean) => void;
  onTriggerEdgePimo: () => void;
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
  activePreset,
  onSelectPreset,
  onChangeParams,
  onTriggerEdgePimo,
  onDethroneApex,
}: SidebarProps) {
  const m = snapshot.metrics;
  const beaconState: "off" | EmergentBeaconMode = !params.beaconActive ? "off" : params.beaconMode;

  return (
    <aside className="sr-sidebar">
      <div className="sr-kicker">No Seating Chart · Pure Local Bayes</div>
      <h2 className="sr-chapter-title">Zero-Scaffold</h2>
      <p className="sr-sandbox-intro">
        24 identical minds with no assigned roles or tree slots. Every flock, tribe, pyramid, mask,
        and coup emerges from local trust alone.
      </p>

      <div className="sr-lab-status">
        <span>Emergent Form</span>
        <strong className="sr-regime-tag">
          {m.regimeLabel}
          {m.treeDepth >= 2 ? ` · ${m.treeDepth + 1} tiers` : ""}
        </strong>
      </div>

      <div className="sr-quick-presets">
        <button
          type="button"
          className={`sr-chip${activePreset === "flock" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("flock");
            onChangeParams(
              {
                certaintyFeedback: 0,
                bmsSelectivity: 0.20,
                conformityCost: 0.15,
                realityExposure: 0.20,
                beaconActive: true,
                beaconMode: "predator",
                beaconX: 0.24,
                beaconY: 0,
                beaconRadius: 0.24,
              },
              true,
            );
          }}
        >
          Living Flock
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "tribes" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("tribes");
            onChangeParams(
              {
                certaintyFeedback: 0.03,
                bmsSelectivity: 0.86,
                conformityCost: 0.35,
                realityExposure: 0.06,
                beaconActive: false,
              },
              true,
            );
          }}
        >
          Self-Made Tribes
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "pyramid" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("pyramid");
            onChangeParams(
              {
                certaintyFeedback: 0.92,
                bmsSelectivity: 0.42,
                conformityCost: 0.82,
                realityExposure: 0.78,
                beaconActive: false,
              },
              true,
            );
          }}
        >
          Birth of a Pyramid
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "pimo" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("pimo");
            onTriggerEdgePimo();
          }}
        >
          Mask on the Edge
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "dethrone" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("dethrone");
            onDethroneApex();
          }}
        >
          Dethrone Apex
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "flat" ? " active" : ""}`}
          onClick={() => {
            onSelectPreset("flat");
            onChangeParams(
              {
                certaintyFeedback: 0,
                bmsSelectivity: 0.25,
                conformityCost: 0.20,
                realityExposure: 0.65,
                beaconActive: false,
              },
              true,
            );
          }}
        >
          Flat Equals (α=0)
        </button>
      </div>

      <div className="sr-controls-scroll">
        <LabSlider
          label="Trust in Certainty"
          hint="0% = flat equals · 100% = uncertain minds defer to unwavering ones"
          value={params.certaintyFeedback}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ certaintyFeedback: v });
          }}
        />
        <LabSlider
          label="Intolerance of Dissent"
          hint="How sharply disagreement severs local trust (splits tribes / shuns)"
          value={params.bmsSelectivity}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ bmsSelectivity: v });
          }}
        />
        <LabSlider
          label="Pressure to Fit In"
          hint="Cost of surprising peers who watch you (creates PIMO masks)"
          value={params.conformityCost}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ conformityCost: v });
          }}
        />
        <LabSlider
          label="Reality Exposure"
          hint="How unevenly minds touch noisy outside reality (insulation gap)"
          value={params.realityExposure}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ realityExposure: v });
          }}
        />

        <div className="sr-beacon-box">
          <div className="sr-slider-head">
            <span className="sr-slider-label">Interactive Beacon</span>
          </div>
          <div className="sr-segmented">
            <button
              type="button"
              className={beaconState === "off" ? "active" : ""}
              onClick={() => onChangeParams({ beaconActive: false })}
            >
              Off
            </button>
            <button
              type="button"
              className={beaconState === "predator" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "predator",
                  beaconRadius: 0.24,
                })
              }
            >
              Predator
            </button>
            <button
              type="button"
              className={beaconState === "reality" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "reality",
                  beaconRadius: 0.20,
                })
              }
            >
              Reality
            </button>
          </div>
          <div className="sr-segmented" style={{ marginTop: 6 }}>
            <button
              type="button"
              className={params.authorityElevation ? "active" : ""}
              onClick={() => onChangeParams({ authorityElevation: true })}
            >
              Tree Layout
            </button>
            <button
              type="button"
              className={!params.authorityElevation ? "active" : ""}
              onClick={() => onChangeParams({ authorityElevation: false })}
            >
              Free Space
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

  const outgoing: Array<{ id: number; w: number; logRatio: number }> = [];
  const incoming: Array<{ id: number; w: number; asym: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === a.id) continue;
    const wij = W[a.id * N + j];
    const wji = W[j * N + a.id];
    const other = snapshot.agents[j];
    if (wij > 0.20) {
      outgoing.push({
        id: j,
        w: wij,
        logRatio: Math.log(a.sigma2 / other.sigma2),
      });
    }
    if (wji > 0.20) {
      incoming.push({ id: j, w: wji, asym: wji - wij });
    }
  }
  outgoing.sort((x, y) => y.w - x.w);
  incoming.sort((x, y) => y.w - x.w);

  const roleSummary = isApex
    ? "Self-Made Apex (Most Insulated · Lowest σ²)"
    : a.inTrust < 0.14 && a.outTrust < 0.22
      ? "Spontaneously Shunned · Flying Free"
      : a.maskGap > 0.18
        ? "Spontaneous PIMO (Cyan Doubt · Crimson Mask)"
        : a.tierDepth === 1
          ? "Emergent Middle Tier (Relays Up & Down)"
          : a.tierDepth >= 2
            ? "Outer Leaf (Reality-Facing · Defers Up)"
            : "Egalitarian Peer";

  return (
    <aside className="sr-inspector">
      <div className="sr-insp-head">
        <div>
          <div className="sr-kicker">
            Unlabeled Mind · Emergent Tier {a.tierDepth}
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
          <span>Belief</span>
          <strong style={{ color: a.belief < -0.15 ? "#22d3ee" : "#fb7185" }}>
            {a.belief >= 0 ? "+" : ""}
            {a.belief.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>Mask</span>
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
          <span>Others Trust Me</span>
          <strong style={{ color: "#fbbf24" }}>{Math.round(a.inTrust * 100)}%</strong>
        </div>
        <div>
          <span>I Defer to Others</span>
          <strong style={{ color: "#38bdf8" }}>{Math.round(a.outTrust * 100)}%</strong>
        </div>
        <div>
          <span>Primary Mentor</span>
          <strong>{a.parentId >= 0 ? `Agent #${a.parentId}` : "None (Root/Free)"}</strong>
        </div>
        <div>
          <span>Mask Split</span>
          <strong style={{ color: a.maskGap > 0.18 ? "#c084fc" : "#94a3b8" }}>
            {Math.round(a.maskGap * 100)}%
          </strong>
        </div>
      </div>

      <section className="sr-xray-card">
        <div className="sr-xray-card-head">
          <span>Who I Listen To (W_ij · Bayes Ratio)</span>
        </div>
        <div className="sr-trust-list">
          {outgoing.slice(0, 4).map((it) => (
            <button
              key={it.id}
              type="button"
              className="sr-trust-row"
              onClick={() => onSelect(it.id)}
            >
              <span>
                {a.parentId === it.id ? "★ " : "→ "}Agent #{it.id}
              </span>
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
          <span>Who Listens To Me (W_ji)</span>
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
              <span className="sr-mono" style={{ color: it.asym > 0.12 ? "#fcd34d" : "#94a3b8" }}>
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
