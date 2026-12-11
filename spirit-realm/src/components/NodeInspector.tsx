import type { RealmParams, RealmSnapshot } from "../engine/types";
import type { SelectedEntity } from "./RealmCanvas";

interface Props {
  selected: SelectedEntity;
  snapshot: RealmSnapshot;
  params: RealmParams;
  onClose: () => void;
  onPatchParams: (patch: Partial<RealmParams>) => void;
}

function Meter({
  label,
  value,
  color,
  text,
}: {
  label: string;
  value: number;
  color: string;
  text?: string;
}) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="sr-meter">
      <div className="sr-meter-head">
        <span>{label}</span>
        <strong>{text ?? `${pct}%`}</strong>
      </div>
      <div className="sr-meter-track">
        <div className="sr-meter-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

export function NodeInspector({
  selected,
  snapshot,
  params,
  onClose,
  onPatchParams,
}: Props) {
  if (!selected) return null;

  if (selected.kind === "whole") {
    const w = snapshot.whole;
    return (
      <aside className="sr-inspector">
        <div className="sr-insp-head">
          <div>
            <div className="sr-kicker">Tier 2 · Collective Identity</div>
            <h3>The Whole</h3>
          </div>
          <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>
        <Meter label="Distributed Coherence" value={w.coherence} color="#34d399" />
        <Meter label="Global Consensus" value={w.consensusLevel} color="#fb7185" />
        <Meter label="Hierarchy Index (H)" value={w.hierarchyIndex} color="#f59e0b" />
        <div className="sr-stat-grid">
          <div>
            <span>Excommunicated</span>
            <strong>{w.excommunicatedCount} / 24</strong>
          </div>
          <div>
            <span>Schismed Units</span>
            <strong>{w.schismUnitCount} / 3</strong>
          </div>
        </div>
      </aside>
    );
  }

  if (selected.kind === "unit") {
    const u = snapshot.units[selected.id];
    if (!u) return null;
    const isAwakened = params.awakenedUnitId === u.id;
    return (
      <aside className="sr-inspector">
        <div className="sr-insp-head">
          <div>
            <div className="sr-kicker">Tier 1 · Inner Hierarchical Unit</div>
            <h3>{params.unitSpecialization > 0.45 ? u.roleLabel : u.name}</h3>
          </div>
          <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>
        <Meter label="Aligned with Whole" value={u.alignWhole} color="#fb7185" />
        <Meter label="Internal Unit Cohesion" value={u.cohesion} color="#34d399" />
        <Meter
          label="Branch Bond to Whole (W)"
          value={u.standing}
          color={u.standing < 0.25 ? "#22d3ee" : "#818cf8"}
          text={u.standing < 0.25 ? "SCHISM (detached)" : `${Math.round(u.standing * 100)}%`}
        />
        <div className="sr-insp-actions">
          <button
            type="button"
            className="sr-action-btn"
            onClick={() =>
              onPatchParams({
                awakenedUnitId: isAwakened ? -1 : u.id,
              })
            }
          >
            {isAwakened ? "Stop Unit Reality Wave" : "Awaken Entire Unit (Schism)"}
          </button>
        </div>
      </aside>
    );
  }

  const a = snapshot.agents[selected.id];
  if (!a) return null;
  const unit = snapshot.units[a.unitId];
  const isFocal = params.focalNodeId === a.id;

  const statusText =
    a.standing < 0.2
      ? "Excommunicated · Free"
      : a.maskGap > 0.24
        ? "PIMO · Private Doubt / Public Mask"
        : a.policing > 0.25
          ? "Actively Policing Dissent"
          : "Inside Collective Blanket";

  return (
    <aside className="sr-inspector">
      <div className="sr-insp-head">
        <div>
          <div className="sr-kicker">Tier 0 · {unit.name}</div>
          <h3>{a.label}</h3>
        </div>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="sr-status-pill">{statusText}</div>

      <Meter label="Aligned with Whole (left arc)" value={a.alignWhole} color="#fb7185" />
      <Meter label="Aligned with Unit (right arc)" value={a.alignUnit} color="#34d399" />
      <Meter
        label="PIMO Mask Split |s − b|"
        value={a.maskGap}
        color="#a78bfa"
        text={`${Math.round(a.maskGap * 100)}%`}
      />
      <Meter
        label="Membrane Bond (w)"
        value={a.standing}
        color={a.standing < 0.2 ? "#22d3ee" : "#60a5fa"}
      />

      <div className="sr-stat-grid">
        <div>
          <span>Private belief b</span>
          <strong style={{ color: a.belief < -0.15 ? "#22d3ee" : "#fb7185" }}>
            {a.belief >= 0 ? "+" : ""}
            {a.belief.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>Public mask s</span>
          <strong style={{ color: a.expression < -0.15 ? "#22d3ee" : "#fb7185" }}>
            {a.expression >= 0 ? "+" : ""}
            {a.expression.toFixed(2)}
          </strong>
        </div>
        <div>
          <span>Free energy F</span>
          <strong>{a.freeEnergy.toFixed(2)}</strong>
        </div>
        <div>
          <span>Policing p</span>
          <strong style={{ color: a.policing > 0.2 ? "#fbbf24" : "#94a3b8" }}>
            {a.policing.toFixed(2)}
          </strong>
        </div>
      </div>

      <div className="sr-insp-actions">
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onPatchParams({
              focalNodeId: a.id,
              focalEvidence: 0.66,
              focalStartStanding: 1.0,
            })
          }
        >
          Give Moderate Evidence (PIMO)
        </button>
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onPatchParams({
              focalNodeId: a.id,
              focalEvidence: 1.0,
              focalStartStanding: 1.0,
            })
          }
        >
          Give Strong Evidence (Breach Wall)
        </button>
        <button
          type="button"
          className="sr-action-btn"
          onClick={() =>
            onPatchParams({
              focalNodeId: a.id,
              focalEvidence: isFocal ? Math.max(params.focalEvidence, 0.66) : 0.66,
              focalStartStanding: a.standing >= 0.5 ? 0.04 : 1.0,
            })
          }
        >
          {a.standing >= 0.5 ? "Move Outside Membrane (w → 0)" : "Place Inside Membrane (w → 1)"}
        </button>
      </div>
    </aside>
  );
}
