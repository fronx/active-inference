import type {
  EmergentBeaconMode,
  EmergentEventKind,
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";

export interface EmergentTransitionRequest {
  id: string;
  label: string;
  target: Partial<EmergentParams>;
  trackBeacon?: "edgeLeaf" | "apex";
  duration?: number;
}

interface SidebarProps {
  params: EmergentParams;
  snapshot: EmergentSnapshot;
  activePreset: string | null;
  onSelectPreset: (id: string | null) => void;
  onChangeParams: (patch: Partial<EmergentParams>, reset?: boolean) => void;
  onTransitionTo: (req: EmergentTransitionRequest) => void;
  onTriggerEvent: (kind: EmergentEventKind) => void;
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
  onTransitionTo,
  onTriggerEvent,
}: SidebarProps) {
  const m = snapshot.metrics;
  const beaconState: "off" | EmergentBeaconMode = !params.beaconActive ? "off" : params.beaconMode;

  return (
    <aside className="sr-sidebar">
      <div className="sr-kicker">No Seating Chart · Pure Local Bayes</div>
      <h2 className="sr-chapter-title">Zero-Scaffold</h2>
      <p className="sr-sandbox-intro sr-lab-intro">
        24 exchangeable minds with zero roles or slots. Laws glide smoothly; events inject live
        shocks.
      </p>

      <div className="sr-lab-status">
        <span>Emergent Form</span>
        <strong className="sr-regime-tag">
          {m.regimeLabel}
          {m.treeDepth >= 2 ? ` · ${m.treeDepth + 1} tiers` : ""}
        </strong>
      </div>

      <div className="sr-chip-group-label">Glide Laws (Sliders)</div>
      <div className="sr-quick-presets sr-compact-chips">
        <button
          type="button"
          className={`sr-chip${activePreset === "flock" ? " active" : ""}`}
          onClick={() =>
            onTransitionTo({
              id: "flock",
              label: "Living Flock",
              target: {
                certaintyFeedback: 0,
                bmsSelectivity: 0.18,
                conformityCost: 0.15,
                realityExposure: 0.18,
                beaconActive: true,
                beaconMode: "predator",
                beaconX: 0.24,
                beaconY: 0,
                beaconRadius: 0.24,
              },
              duration: 2.5,
            })
          }
        >
          Flock
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "tribes" ? " active" : ""}`}
          onClick={() =>
            onTransitionTo({
              id: "tribes",
              label: "Self-Made Tribes",
              target: {
                certaintyFeedback: 0.02,
                bmsSelectivity: 0.86,
                conformityCost: 0.35,
                realityExposure: 0.06,
                beaconActive: false,
              },
              duration: 2.6,
            })
          }
        >
          Tribes
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "pyramid" ? " active" : ""}`}
          onClick={() =>
            onTransitionTo({
              id: "pyramid",
              label: "Birth of a Pyramid",
              target: {
                certaintyFeedback: 0.92,
                bmsSelectivity: 0.34,
                conformityCost: 0.82,
                realityExposure: 0.78,
                beaconActive: false,
              },
              duration: 2.8,
            })
          }
        >
          Pyramid
        </button>
        <button
          type="button"
          className={`sr-chip${activePreset === "flat" ? " active" : ""}`}
          onClick={() =>
            onTransitionTo({
              id: "flat",
              label: "Flat Equals (α=0)",
              target: {
                certaintyFeedback: 0,
                bmsSelectivity: 0.22,
                conformityCost: 0.20,
                realityExposure: 0.65,
                beaconActive: false,
              },
              duration: 2.4,
            })
          }
        >
          Flat (α=0)
        </button>
      </div>

      <div className="sr-chip-group-label">Trigger Events (Keep Current Sliders)</div>
      <div className="sr-quick-presets sr-compact-chips sr-event-chips">
        <button
          type="button"
          className="sr-chip sr-event-chip"
          title="One random mind locks into unwavering certainty (σ² → 0.01) — watch if the current dials ignore them or build a pyramid!"
          onClick={() => onTriggerEvent("prophet")}
        >
          ⚡ Prophet
        </button>
        <button
          type="button"
          className="sr-chip sr-event-chip"
          title="Polarizing shock nudges halves apart — heals in open flocks, kicks off tribal fission when Intolerance is high!"
          onClick={() => onTriggerEvent("wedge")}
        >
          ⚡ Wedge Issue
        </button>
        <button
          type="button"
          className="sr-chip sr-event-chip"
          title="Counter-evidence leaks to an outer leaf — spawns PIMO masks or triggers shunning!"
          onClick={() => onTriggerEvent("edge_leak")}
        >
          ⚡ Reality Leak
        </button>
        <button
          type="button"
          className="sr-chip sr-event-chip"
          title="Counter-evidence hits the self-made Apex — shatters its filter bubble and kicks off a permanent coup!"
          onClick={() => onTriggerEvent("expose_apex")}
        >
          ⚡ Expose Apex
        </button>
        <button
          type="button"
          className="sr-chip sr-event-chip"
          title="Send a hunting falcon sweeping across the collective!"
          onClick={() => onTriggerEvent("predator_raid")}
        >
          ⚡ Predator
        </button>
      </div>

      <div className="sr-controls-scroll sr-lab-sliders">
        <LabSlider
          label="Trust in Certainty"
          hint="0% = flat equals · 100% = defer to low-σ² certainty"
          value={params.certaintyFeedback}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ certaintyFeedback: v });
          }}
        />
        <LabSlider
          label="Intolerance of Dissent"
          hint="How sharply disagreement severs local trust"
          value={params.bmsSelectivity}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ bmsSelectivity: v });
          }}
        />
        <LabSlider
          label="Pressure to Fit In"
          hint="Conformity cost on public speech (creates PIMO)"
          value={params.conformityCost}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ conformityCost: v });
          }}
        />
        <LabSlider
          label="Reality Exposure"
          hint="Noise hitting exposed rim vs sheltered interior"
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

      <div className="sr-color-strip" aria-label="Color semantics legend">
        <div className="sr-color-strip-row">
          <span className="dot cyan-rose" />
          <span>
            <strong>Blue (−1) ↔ Red (+1)</strong> = belief / speech (symmetric)
          </span>
        </div>
        <div className="sr-color-strip-row">
          <span className="dot amber" />
          <span>
            <strong>Gold</strong> Apex · <strong style={{ color: "#d8b4fe" }}>Violet</strong> PIMO ·{" "}
            <strong style={{ color: "#6ee7b7" }}>Green</strong> Reality
          </span>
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
        ? "Spontaneous PIMO (Private Doubt ≠ Public Mask)"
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
        <div>
          <span>World Exposure</span>
          <strong style={{ color: a.exposure < 0.25 ? "#fbbf24" : "#6ee7b7" }}>
            {Math.round(a.exposure * 100)}%
          </strong>
        </div>
        <div>
          <span>Filter Shelter</span>
          <strong style={{ color: a.exposure < 0.25 ? "#fde68a" : "#94a3b8" }}>
            {Math.round((1 - a.exposure) * 100)}%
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
