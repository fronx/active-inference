import {
  beliefVecColor,
  type FieldParams,
  type FieldSnapshot,
  type TransparencyLayer,
} from "../engine/fieldEngine";
import {
  BeliefCompass2DSvg,
  EfePolicyBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
} from "./MathDiagrams";

interface Props {
  selectedId: number | null;
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
  layer: TransparencyLayer;
  onChangeLayer: (l: TransparencyLayer) => void;
  onClose: () => void;
  onSelect: (id: number) => void;
}

export function MindInspector({
  selectedId,
  snapshot,
  params,
  W,
  layer,
  onChangeLayer,
  onClose,
  onSelect,
}: Props) {
  if (selectedId === null) return null;
  const a = snapshot.agents[selectedId];
  if (!a) return null;
  const N = snapshot.agents.length;
  const isApex = snapshot.metrics.apexId === a.id;
  const bMag = Math.hypot(a.bx, a.by);

  const outgoing: Array<{ id: number; w: number; logRatio: number }> = [];
  const incoming: Array<{ id: number; w: number; asym: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === a.id || !snapshot.agents[j].alive) continue;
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

  const roleSummary = !a.alive
    ? "Casualty (Struck by Predator)"
    : isApex
      ? "Self-Made Apex (Lowest σ² · Sheltered)"
      : a.stage === "apostate"
        ? `Endogenous Apostate (PIMO→POMO · H ${Math.round(a.hostility * 100)}%)`
        : a.stage === "pomo"
          ? "Shunned POMO (Physically & Mentally Out)"
          : a.stage === "pimo" || a.maskGap > 0.18
            ? "Spontaneous PIMO (Inner b ≠ Outer Mask s)"
            : a.tierDepth === 1
              ? "Emergent Middle Tier (Relays Up & Down)"
              : a.tierDepth >= 2
                ? "Outer Leaf (Reality-Facing · Defers Up)"
                : "Egalitarian Peer";

  const fWorldM = Math.hypot(a.decomp.fWorld.x, a.decomp.fWorld.y);
  const fPeersM = Math.hypot(a.decomp.fPeers.x, a.decomp.fPeers.y);
  const fPriorM = Math.hypot(a.decomp.fPrior.x, a.decomp.fPrior.y);
  const fBinM = Math.hypot(a.decomp.fBinary.x, a.decomp.fBinary.y);
  const maxForce = Math.max(0.5, fWorldM, fPeersM, fPriorM, fBinM);

  return (
    <aside className={`sr-inspector${layer >= 1 ? " xray" : ""}`}>
      <div className="sr-insp-head">
        <div>
          <div className="sr-kicker">
            Exchangeable Mind · Emergent Tier {a.tierDepth}
          </div>
          <h3 style={{ display: "flex", alignItems: "center", gap: 7 }}>
            <span
              className="sr-mind-swatch"
              style={{
                background: beliefVecColor(a.bx, a.by, 1),
                borderColor: beliefVecColor(a.sx, a.sy, 1),
              }}
            />
            Mind #{a.id}
          </h3>
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="sr-status-pill">{roleSummary}</div>

      <div className="sr-compact-strip">
        <div>
          <span>‖b‖</span>
          <strong style={{ color: beliefVecColor(a.bx, a.by, 1) }}>{bMag.toFixed(2)}</strong>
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
        <div>
          <span>F</span>
          <strong style={{ color: "#e2e8f0" }}>{a.freeEnergy.toFixed(2)}</strong>
        </div>
      </div>

      {layer === 0 && (
        <>
          <div className="sr-stat-grid">
            <div>
              <span>Others Trust Me</span>
              <strong style={{ color: "#fbbf24" }}>{Math.round(a.inTrust * 100)}%</strong>
            </div>
            <div>
              <span>I Defer</span>
              <strong style={{ color: "#38bdf8" }}>{Math.round(a.outTrust * 100)}%</strong>
            </div>
            <div>
              <span>Primary Mentor</span>
              <strong>{a.parentId >= 0 ? `Mind #${a.parentId}` : "None (Root/Free)"}</strong>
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
              <span>{a.hostility > 0.05 ? "Apostate Drive" : "Filter Shelter"}</span>
              <strong
                style={{
                  color:
                    a.hostility > 0.42
                      ? "#fb923c"
                      : a.hostility > 0.05
                        ? "#fdba74"
                        : a.exposure < 0.25
                          ? "#fde68a"
                          : "#94a3b8",
                }}
              >
                {a.hostility > 0.05
                  ? `H ${Math.round(a.hostility * 100)}%`
                  : `${Math.round((1 - a.exposure) * 100)}%`}
              </strong>
            </div>
          </div>

          {params.enablePlanning && <EfePolicyBars agent={a} />}

          <section className="sr-xray-card">
            <div className="sr-xray-card-head">
              <span>Who I Listen To (Wᵢⱼ · Bayes Ratio)</span>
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
                    {a.parentId === it.id ? "★ " : "→ "}Mind #{it.id}
                  </span>
                  <span className="sr-mono">
                    W {it.w.toFixed(2)} · ln {it.logRatio >= 0 ? "+" : ""}
                    {it.logRatio.toFixed(1)}
                  </span>
                </button>
              ))}
              {outgoing.length === 0 && (
                <div className="sr-slider-hint">No trusted outgoing links (isolated).</div>
              )}
            </div>
          </section>

          <section className="sr-xray-card">
            <div className="sr-xray-card-head">
              <span>Who Listens To Me (Wⱼᵢ)</span>
            </div>
            <div className="sr-trust-list">
              {incoming.slice(0, 4).map((it) => (
                <button
                  key={it.id}
                  type="button"
                  className="sr-trust-row"
                  onClick={() => onSelect(it.id)}
                >
                  <span>← Mind #{it.id}</span>
                  <span
                    className="sr-mono"
                    style={{ color: it.asym > 0.12 ? "#fcd34d" : "#94a3b8" }}
                  >
                    W {it.w.toFixed(2)} ({it.asym >= 0 ? "+" : ""}
                    {it.asym.toFixed(2)})
                  </span>
                </button>
              ))}
              {incoming.length === 0 && (
                <div className="sr-slider-hint">No incoming deference links.</div>
              )}
            </div>
          </section>

          <button
            type="button"
            className="sr-action-btn sr-xray-cta"
            onClick={() => onChangeLayer(3)}
          >
            Inspect Live Free-Energy Bowls (Layer 3) →
          </button>
        </>
      )}

      {layer === 1 && (
        <div className="sr-xray-stack">
          <section className="sr-xray-card">
            <div className="sr-xray-card-head">
              <span>Belief Gradient Forces (−∂F/∂b)</span>
              <span className="sr-prov pure">Pure F</span>
            </div>
            {[
              { label: "World Evidence", val: fWorldM, color: "#e2e8f0" },
              { label: "Trusted Peers", val: fPeersM, color: "#38bdf8" },
              { label: "Innate Prior", val: fPriorM, color: "#a78bfa" },
              { label: "Binary / Shell Prior", val: fBinM, color: "#fb7185" },
            ].map((row) => (
              <div key={row.label} className="sr-meter">
                <div className="sr-meter-head">
                  <span>{row.label}</span>
                  <span className="sr-mono">{row.val.toFixed(2)}</span>
                </div>
                <div className="sr-meter-track">
                  <div
                    className="sr-meter-fill"
                    style={{
                      width: `${Math.min(100, (row.val / maxForce) * 100)}%`,
                      background: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
          </section>

          <section className="sr-xray-card">
            <div className="sr-xray-card-head">
              <span>Canvas Kinetic Arrows</span>
            </div>
            <div className="sr-kin-grid">
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#38bdf8" }} /> Flock
                </span>
                <strong>{Math.hypot(a.decomp.kinFlock.x, a.decomp.kinFlock.y).toFixed(2)}</strong>
              </div>
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#fb923c" }} /> Evasion
                </span>
                <strong>{Math.hypot(a.decomp.kinBeacon.x, a.decomp.kinBeacon.y).toFixed(2)}</strong>
              </div>
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#fbbf24" }} /> Tree Lens
                </span>
                <strong>{Math.hypot(a.decomp.kinTree.x, a.decomp.kinTree.y).toFixed(2)}</strong>
              </div>
            </div>
          </section>
          {params.enablePlanning && <EfePolicyBars agent={a} />}
        </div>
      )}

      {layer === 2 && (
        <div className="sr-xray-stack">
          <section className="sr-xray-card">
            <div className="sr-xray-card-head">
              <span>Precision-Weighted Errors (ξ = Π‖ε‖)</span>
              <span className="sr-prov pure">Pure F</span>
            </div>
            {[
              { label: "World Error ξ_world", val: a.decomp.xiWorld, color: "#e2e8f0" },
              { label: "Peer Error ξ_peers", val: a.decomp.xiPeers, color: "#fb923c" },
              { label: "Mask Strain ξ_mask", val: a.decomp.xiMask, color: "#c084fc" },
            ].map((row) => (
              <div key={row.label} className="sr-meter">
                <div className="sr-meter-head">
                  <span>{row.label}</span>
                  <span className="sr-mono">{row.val.toFixed(2)}</span>
                </div>
                <div className="sr-meter-track">
                  <div
                    className="sr-meter-fill"
                    style={{
                      width: `${Math.min(100, row.val * 24)}%`,
                      background: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
            <p className="sr-gate-note">
              <strong>Predictive Silence:</strong> edges on the canvas fade nearly invisible where
              neighbors already agree (ξ ≈ 0) and light up orange only where prediction errors flow.
            </p>
          </section>
          <PerceptionVsActionSvg agent={a} snapshot={snapshot} W={W} />
        </div>
      )}

      {layer === 3 && (
        <div className="sr-xray-stack">
          <BeliefCompass2DSvg snapshot={snapshot} params={params} focalId={a.id} />
          <FreeEnergyBowlSvg agent={a} snapshot={snapshot} W={W} mode="competing" />
          <PerceptionVsActionSvg agent={a} snapshot={snapshot} W={W} />
          <EfePolicyBars agent={a} />
        </div>
      )}
    </aside>
  );
}
