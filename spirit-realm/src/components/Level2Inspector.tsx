import { beliefVecColor } from "../engine/fieldEngine";
import type {
  CollectiveSample,
  HigherLevelAgent,
  Level2Snapshot,
} from "../engine/level2Engine";

interface Props {
  snapshot: Level2Snapshot;
  selectedCollectiveId: number | null;
  onShockCollective: (id: number) => void;
  onClearSelection: () => void;
}

function certaintyWord(sigma2: number): string {
  if (sigma2 < 0.12) return "Certain";
  if (sigma2 < 0.4) return "Fairly sure";
  return "Unsure";
}

function Sparkline({
  label,
  valueLabel,
  samples,
  accessor,
  minVal,
  maxVal,
  color,
}: {
  label: string;
  valueLabel: string;
  samples: CollectiveSample[];
  accessor: (s: CollectiveSample) => number;
  minVal: number;
  maxVal: number;
  color: string;
}) {
  const w = 248;
  const h = 28;
  const span = Math.max(1e-4, maxVal - minVal);
  let d = "";
  if (samples.length >= 2) {
    d = samples
      .map((s, idx) => {
        const x = (idx / (samples.length - 1)) * (w - 4) + 2;
        const norm = Math.max(0, Math.min(1, (accessor(s) - minVal) / span));
        const y = h - 3 - norm * (h - 6);
        return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  } else if (samples.length === 1) {
    const norm = Math.max(0, Math.min(1, (accessor(samples[0]) - minVal) / span));
    const y = h - 3 - norm * (h - 6);
    d = `M2,${y.toFixed(1)} L${(w - 2).toFixed(1)},${y.toFixed(1)}`;
  }

  return (
    <div className="sr-l2-spark">
      <div className="sr-l2-spark-head">
        <span>{label}</span>
        <strong>{valueLabel}</strong>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-l2-spark-svg" aria-hidden="true">
        <line x1="2" y1={h - 3} x2={w - 2} y2={h - 3} stroke="rgba(148,163,184,0.12)" strokeWidth="1" />
        {d && <path d={d} fill="none" stroke={color} strokeWidth="1.6" strokeLinecap="round" />}
      </svg>
    </div>
  );
}

function NormBar({ label, value }: { label: string; value: number }) {
  const pct = Math.round(value * 100);
  return (
    <div className="sr-l2-norm">
      <div className="sr-l2-norm-head">
        <span>{label}</span>
        <strong>{pct}%</strong>
      </div>
      <div className="sr-l2-norm-track">
        <div className="sr-l2-norm-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

export function Level2Inspector({
  snapshot,
  selectedCollectiveId,
  onShockCollective,
  onClearSelection,
}: Props) {
  const col: HigherLevelAgent | null =
    selectedCollectiveId !== null
      ? snapshot.collectives.find((c) => c.id === selectedCollectiveId) ?? null
      : null;

  if (!col) {
    return (
      <aside className="sr-right-dock sr-l2-inspector" aria-label="Collective state inspector">
        <div className="sr-l2-insp-empty">
          <h3>Select a higher-level agent</h3>
          <p>
            Click any collective in the left list or on the canvas to watch its boundary,
            founder turnover, and evolved norms unfold live.
          </p>
          <div className="sr-l2-world-facts">
            <div>
              <span>Longest-lived</span>
              <strong>{snapshot.stats.longestAge.toFixed(0)}s</strong>
            </div>
            <div>
              <span>Peak turnover survived</span>
              <strong>{snapshot.stats.maxTurnoverSurvived.toFixed(1)}×</strong>
            </div>
            <div>
              <span>Free agents</span>
              <strong>{snapshot.stats.freeCount}</strong>
            </div>
          </div>
        </div>
      </aside>
    );
  }

  const maxSize = Math.max(12, ...col.history.map((s) => s.size), col.memberIds.length);
  const colHue = beliefVecColor(col.meanBx, col.meanBy, 1);

  return (
    <aside className="sr-right-dock sr-l2-inspector" aria-label={`${col.label} state inspector`}>
      <div className="sr-l2-scroll">
        {/* Identity & Strategy Readout */}
        <div className="sr-l2-insp-head">
          <div className="sr-l2-insp-title">
            <span className="sr-l2-swatch lg" style={{ background: colHue }} />
            <div>
              <h3>{col.label}</h3>
              <span className="sr-l2-insp-strategy">{col.strategy}</span>
            </div>
          </div>
          <button
            type="button"
            className="sr-close-btn"
            onClick={onClearSelection}
            title="Clear selection"
            aria-label="Clear collective selection"
          >
            ×
          </button>
        </div>

        <p className="sr-l2-readout">{col.readoutSummary}</p>

        {/* Ship-of-Theseus Persistence Stats */}
        <section className="sr-l2-insp-sec">
          <div className="sr-l2-sec-head">
            <span>PERSISTENCE &amp; TURNOVER</span>
          </div>
          <div className="sr-l2-kv-grid">
            <div>
              <span>Members</span>
              <strong>{col.memberIds.length}</strong>
            </div>
            <div>
              <span>Age</span>
              <strong>{col.age.toFixed(1)}s</strong>
            </div>
            <div>
              <span>Founders left</span>
              <strong className={col.foundersRemaining === 0 ? "sr-l2-theseus" : ""}>
                {col.foundersRemaining} / {col.founderCount}
              </strong>
            </div>
            <div>
              <span>Turnover survived</span>
              <strong className={col.turnoverRatio >= 1 ? "sr-l2-theseus" : ""}>
                {col.turnoverRatio.toFixed(2)}×
              </strong>
            </div>
            <div>
              <span>Recruited</span>
              <strong>+{col.totalRecruited}</strong>
            </div>
            <div>
              <span>Departed</span>
              <strong>−{col.totalDeparted}</strong>
            </div>
          </div>
        </section>

        {/* Markov Blanket Anatomy (Core vs Boundary) */}
        <section className="sr-l2-insp-sec">
          <div className="sr-l2-sec-head">
            <span>MARKOV BLANKET</span>
            <span>{Math.round(col.blanketInsulation * 100)}% shielded</span>
          </div>
          <div className="sr-l2-blanket-rows">
            <div className="sr-l2-blanket-row">
              <span className="sr-l2-role-dot core" />
              <div className="sr-l2-blanket-copy">
                <strong>Core ({col.coreIds.length})</strong>
                <span>
                  {Math.round(col.coreExposure * 100)}% outside ·{" "}
                  {certaintyWord(col.coreSigma2).toLowerCase()}
                </span>
              </div>
            </div>
            <div className="sr-l2-blanket-row">
              <span className="sr-l2-role-dot boundary" />
              <div className="sr-l2-blanket-copy">
                <strong>Boundary ({col.boundaryIds.length})</strong>
                <span>
                  {Math.round(col.boundaryExposure * 100)}% outside ·{" "}
                  {certaintyWord(col.boundarySigma2).toLowerCase()}
                </span>
              </div>
            </div>
          </div>
        </section>

        {/* Live Evolving Macro-State Sparklines */}
        <section className="sr-l2-insp-sec">
          <div className="sr-l2-sec-head">
            <span>EVOLVING STATE</span>
          </div>
          <Sparkline
            label="Size"
            valueLabel={`${col.memberIds.length} agents`}
            samples={col.history}
            accessor={(s) => s.size}
            minVal={0}
            maxVal={maxSize}
            color="#7dd3fc"
          />
          <Sparkline
            label="Identity stability"
            valueLabel={`${Math.round(col.identityStability * 100)}%`}
            samples={col.history}
            accessor={(s) => s.stability}
            minVal={0}
            maxVal={1}
            color="#34d399"
          />
          <Sparkline
            label="Blanket insulation"
            valueLabel={`${Math.round(col.blanketInsulation * 100)}%`}
            samples={col.history}
            accessor={(s) => s.insulation}
            minVal={0}
            maxVal={1}
            color="#fbbf24"
          />
          <Sparkline
            label="Member masking strain"
            valueLabel={`${Math.round(col.memberMaskStrain * 100)}%`}
            samples={col.history}
            accessor={(s) => s.maskStrain}
            minVal={0}
            maxVal={0.5}
            color="#c084fc"
          />
        </section>

        {/* Evolved Cultural Norms (Read-Only) */}
        <section className="sr-l2-insp-sec">
          <div className="sr-l2-sec-head">
            <span>EVOLVED NORMS</span>
            <span>emergent</span>
          </div>
          <NormBar label="Sensitivity to disagreement" value={col.meanNorms.sensitivity} />
          <NormBar label="Trust in confident people" value={col.meanNorms.deference} />
          <NormBar label="Pressure to fit in" value={col.meanNorms.conformity} />
          <NormBar label="Identity rootedness" value={col.meanNorms.rootedness} />
          <NormBar label="Ritual gathering pulse" value={col.meanNorms.ritualPull} />
          <NormBar label="World openness" value={col.meanNorms.openness} />
        </section>

        {/* Probe Action */}
        <div className="sr-l2-insp-foot">
          <button
            type="button"
            className="sr-l2-probe-btn"
            onClick={() => onShockCollective(col.id)}
            title="Move an opposing empirical reality niche right onto this collective's boundary"
          >
            Test with reality shock
          </button>
        </div>
      </div>
    </aside>
  );
}
