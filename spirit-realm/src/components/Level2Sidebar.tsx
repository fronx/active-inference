import { beliefVecColor } from "../engine/fieldEngine";
import type {
  HigherLevelAgent,
  Level2Snapshot,
  Level2WorldParams,
} from "../engine/level2Engine";

interface Props {
  snapshot: Level2Snapshot;
  params: Level2WorldParams;
  selectedCollectiveId: number | null;
  onSelectCollective: (id: number | null) => void;
  onChangeParams: (patch: Partial<Level2WorldParams>) => void;
  onNewSoup: () => void;
}

function statusLabel(status: HigherLevelAgent["status"]): string {
  if (status === "thriving") return "Thriving";
  if (status === "established") return "Established";
  if (status === "fading") return "Fading";
  return "Forming";
}

function WorldSlider({
  label,
  value,
  leftHint,
  rightHint,
  onChange,
}: {
  label: string;
  value: number;
  leftHint: string;
  rightHint: string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-l2-slider">
      <div className="sr-l2-slider-head">
        <span>{label}</span>
        <strong>{Math.round(value * 100)}%</strong>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-l2-slider-scale">
        <span>{leftHint}</span>
        <span>{rightHint}</span>
      </div>
    </div>
  );
}

export function Level2Sidebar({
  snapshot,
  params,
  selectedCollectiveId,
  onSelectCollective,
  onChangeParams,
  onNewSoup,
}: Props) {
  const { collectives, stats, events } = snapshot;

  return (
    <aside className="sr-sidebar sr-l2-sidebar" aria-label="Level 2 collectives sidebar">
      <div className="sr-l2-scroll">
        <div className="sr-l2-intro">
          <div className="sr-l2-title-row">
            <h2>Higher-Level Agents</h2>
            <button
              type="button"
              className="sr-l2-new-btn"
              onClick={onNewSoup}
              title="Start a fresh random 48-agent soup"
            >
              New soup
            </button>
          </div>
          <p className="sr-l2-sub">
            No dials on individual agents. Each agent inherits norms from peers it trusts while
            members cycle out and newcomers arrive.
          </p>
          <div className="sr-l2-summary-strip">
            <span>
              <strong>{stats.activeCollectives}</strong> active
            </span>
            <span>
              <strong>{stats.affiliatedCount}</strong>/{snapshot.agents.length} in groups
            </span>
            <span>
              <strong>{stats.totalTurnovers}</strong> turnovers
            </span>
          </div>
        </div>

        {/* Live Selectable Roster of Emerging Higher-Level Agents */}
        <section className="sr-l2-section" aria-label="Detected higher-level agents">
          <div className="sr-l2-sec-head">
            <span>ESTABLISHING &amp; SURVIVING</span>
            <span>click to inspect</span>
          </div>

          {collectives.length === 0 ? (
            <div className="sr-l2-empty">
              No stable groups detected yet — agents are exploring the soup.
            </div>
          ) : (
            <div className="sr-l2-roster" role="listbox" aria-label="Higher-level agents list">
              {collectives.map((col) => {
                const isSel = selectedCollectiveId === col.id;
                const survivedFounders =
                  col.foundersRemaining === 0 && col.turnoverRatio >= 1.0;
                return (
                  <button
                    key={col.id}
                    type="button"
                    role="option"
                    aria-selected={isSel}
                    className={`sr-l2-col-row${isSel ? " selected" : ""}`}
                    onClick={() => onSelectCollective(col.id)}
                  >
                    <div className="sr-l2-col-top">
                      <span className="sr-l2-col-id">
                        <span
                          className="sr-l2-swatch"
                          style={{
                            background: beliefVecColor(col.meanBx, col.meanBy, 1),
                          }}
                        />
                        <strong>{col.label}</strong>
                      </span>
                      <span className={`sr-l2-status ${col.status}`}>
                        {statusLabel(col.status)}
                      </span>
                    </div>
                    <div className="sr-l2-col-strategy">{col.strategy}</div>
                    <div className="sr-l2-col-meta">
                      <span>{col.memberIds.length} members</span>
                      <span>{col.age.toFixed(0)}s</span>
                      <span className={survivedFounders ? "sr-l2-theseus" : ""}>
                        {col.turnoverRatio.toFixed(1)}× turnover
                        {survivedFounders ? " · 0 founders" : ""}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Macro Environment Conditions (World only — never micro-agent behavioral overrides) */}
        <section className="sr-l2-section" aria-label="Environment conditions">
          <div className="sr-l2-sec-head">
            <span>ENVIRONMENT CONDITIONS</span>
          </div>
          <WorldSlider
            label="World change rate"
            value={params.envVolatility}
            leftHint="Calm & steady"
            rightHint="Fast-shifting"
            onChange={(v) => onChangeParams({ envVolatility: v })}
          />
          <WorldSlider
            label="Member turnover"
            value={params.turnoverRate}
            leftHint="Immortal"
            rightHint="Rapid churn"
            onChange={(v) => onChangeParams({ turnoverRate: v })}
          />
          <WorldSlider
            label="Cultural drift"
            value={params.mutationRate}
            leftHint="Strict copy"
            rightHint="High variation"
            onChange={(v) => onChangeParams({ mutationRate: v })}
          />
        </section>

        {/* Live Macro Emergence Events */}
        {events.length > 0 && (
          <section className="sr-l2-section" aria-label="Emergence log">
            <div className="sr-l2-sec-head">
              <span>RECENT EVENTS</span>
            </div>
            <ul className="sr-l2-events">
              {events.slice(0, 6).map((ev, idx) => (
                <li key={`${ev.t}-${idx}`} className={ev.kind}>
                  <span className="sr-l2-ev-t">{ev.t.toFixed(0)}s</span>
                  <span>{ev.label}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </aside>
  );
}
