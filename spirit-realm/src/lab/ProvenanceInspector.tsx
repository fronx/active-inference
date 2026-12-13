/**
 * Pure Layer-3 Provenance & Per-Term Force/Energy Inspector (`ProvenanceInspector`).
 *
 * Displays:
 * - Live `T0`/`T1`/`T2`/`T3` provenance badges and `MilestoneScore` derived directly from
 *   `CompositeFreeEnergy.describeProvenance()` (`ProvenanceSummary`)
 * - Live per-term scalar energy `F_k` and isolated gradient/force breakdown (`-\nabla F_k`)
 *   from `CompositeFreeEnergy.evalTermBreakdown()` (`UiTermBreakdown`)
 * - One-click live term-ablation toggles (`setTermEnabled(term.id, enabled)`)
 * - Live `commCut` status & toggle and on-demand central-FD gradient verification readout
 *
 * Strictly zero physics math and zero `../engine/*` imports.
 */

import type {
  ProvenanceSummary,
  UiTermBreakdown,
  WorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import type { GradientVerificationReport } from "../../../packages/aif-ts/src/workbench/verifyGradients.js";
import { PROVENANCE_STYLES } from "./colorMap.js";

export interface ProvenanceInspectorProps {
  readonly provenance: ProvenanceSummary;
  readonly breakdown: UiTermBreakdown | null;
  readonly soa?: WorldFrameSoA | null;
  readonly selectedAgentId: number | null;
  readonly gradReport?: GradientVerificationReport | null;
  readonly readOnly?: boolean;
  readonly onToggleTerm: (termId: string, enabled: boolean) => void;
  readonly onSetCommCut?: (cut: boolean) => void;
  readonly onVerifyGradients?: () => void;
  readonly onClearSelection?: () => void;
}

function fmt(val: number, digits = 3): string {
  if (!Number.isFinite(val)) return "—";
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-3) return val.toExponential(2);
  return val.toFixed(digits);
}

export function ProvenanceInspector({
  provenance,
  breakdown,
  soa = null,
  selectedAgentId,
  gradReport = null,
  readOnly = false,
  onToggleTerm,
  onSetCommCut,
  onVerifyGradients,
  onClearSelection,
}: ProvenanceInspectorProps) {
  const { score } = provenance;
  const disabledSet = new Set(provenance.disabledTermIds);

  // Identify auxiliary non-energy provenance descriptors from describeProvenance()
  const breakdownIds = new Set(breakdown?.terms.map((t) => t.id) ?? []);
  const auxTerms = provenance.terms.filter((t) => !breakdownIds.has(t.id));

  const maxGradNorm = breakdown
    ? Math.max(
        1e-6,
        ...breakdown.terms.map((t) => (t.enabled ? (t.gradNorm ?? 0) : 0)),
      )
    : 1;

  const hasSelected =
    selectedAgentId !== null && soa !== null && selectedAgentId >= 0 && selectedAgentId < soa.count;

  return (
    <aside className="lab-inspector lab-surface" aria-label="Provenance and Free-Energy Inspector">
      {/* Header & MilestoneScore summary */}
      <div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "6px",
            marginBottom: "6px",
          }}
        >
          <div className="lab-section-title" style={{ marginBottom: 0 }}>
            Live Provenance Ledger
          </div>
          <span
            className="lab-tier-badge"
            style={
              score.graftDebtScore === 0
                ? {
                    color: "#6ee7b7",
                    background: "rgba(16, 185, 129, 0.18)",
                    borderColor: "rgba(52, 211, 153, 0.50)",
                  }
                : {
                    color: "#fca5a5",
                    background: "rgba(239, 68, 68, 0.22)",
                    borderColor: "rgba(248, 113, 113, 0.58)",
                  }
            }
          >
            Debt {score.graftDebtScore.toFixed(1)} · Purity {(score.vfePurityRatio * 100).toFixed(0)}%
          </span>
        </div>

        <div className="lab-score-grid">
          {(
            [
              ["T0_PURE_AIF", "T0 AIF"],
              ["T1_WORLD_PHYSICS", "T1 Phys"],
              ["T2_REGIME_PRIOR", "T2 Prior"],
              ["T3_GRAFT_DEBT", "T3 Debt"],
            ] as const
          ).map(([tier, label]) => {
            const style = PROVENANCE_STYLES[tier];
            return (
              <div
                key={tier}
                className="lab-score-cell"
                style={{ borderColor: style.border }}
                title={style.title}
              >
                <span className="k" style={{ color: style.fg }}>
                  {label}
                </span>
                <span className="v">{score.counts[tier]}</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Action row: Verify Gradients (FD) + commCut status */}
      <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
        {onVerifyGradients && (
          <button
            type="button"
            className="lab-btn success"
            style={{ flex: 1 }}
            onClick={onVerifyGradients}
          >
            Verify Gradients (FD)
          </button>
        )}
        {provenance.hasCommCut && onSetCommCut && !readOnly && (
          <button
            type="button"
            className={`lab-btn ${provenance.commCutActive ? "danger" : ""}`}
            onClick={() => onSetCommCut(!provenance.commCutActive)}
          >
            commCut: {provenance.commCutActive ? "ON" : "OFF"}
          </button>
        )}
      </div>

      {gradReport && (
        <div className={`lab-grad-report${gradReport.ok ? "" : " fail"}`}>
          <div>
            FD Check: <strong>{gradReport.ok ? "PASS" : "FAIL"}</strong> · maxErr=
            {gradReport.maxAbsErr.toExponential(2)} (tol {gradReport.tol.toExponential(0)})
          </div>
          <div style={{ fontSize: "10px", opacity: 0.85, marginTop: "2px" }}>
            worst: {gradReport.worstCoord} ({gradReport.coords.length} coords)
          </div>
        </div>
      )}

      {/* Selected agent telemetry */}
      <div className="lab-group-card">
        <div className="lab-field-head">
          <span className="lab-field-label">
            {hasSelected
              ? `Inspected Agent #${selectedAgentId}`
              : breakdown?.targetId !== null && breakdown?.targetId !== undefined
                ? `Agent #${breakdown.targetId} (Default)`
                : "Population Free Energy"}
          </span>
          {hasSelected && onClearSelection && (
            <button
              type="button"
              className="lab-btn"
              style={{ padding: "2px 7px", fontSize: "10px" }}
              onClick={onClearSelection}
            >
              Clear
            </button>
          )}
        </div>

        {hasSelected && soa ? (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: "4px 8px",
              fontSize: "10.5px",
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
              color: "#cbd5e1",
            }}
          >
            <span>
              x=({fmt(soa.x[selectedAgentId!]!, 2)}, {fmt(soa.y[selectedAgentId!]!, 2)})
            </span>
            <span>
              b=({fmt(soa.bx[selectedAgentId!]!, 2)}, {fmt(soa.by[selectedAgentId!]!, 2)})
            </span>
            <span>
              s=({fmt(soa.sx[selectedAgentId!]!, 2)}, {fmt(soa.sy[selectedAgentId!]!, 2)})
            </span>
            <span>
              mask={fmt(soa.maskGap[selectedAgentId!]!, 3)} · σ²={fmt(soa.sigma2[selectedAgentId!]!, 2)}
            </span>
            <span>gate={fmt(soa.gate[selectedAgentId!]!, 2)}</span>
            <span>emp={fmt(soa.empowerment[selectedAgentId!]!, 2)}</span>
          </div>
        ) : (
          <div style={{ fontSize: "11px", color: "#94a3b8" }}>
            Click any agent on the canvas to inspect its per-term forces &amp; Markov blanket.
          </div>
        )}

        {breakdown && (
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontSize: "11px",
              borderTop: "1px solid rgba(148,163,184,0.14)",
              paddingTop: "5px",
              color: "#e2e8f0",
            }}
          >
            <span>Total VFE F_i</span>
            <strong style={{ fontFamily: "ui-monospace, monospace", color: "#7dd3fc" }}>
              {fmt(breakdown.totalEnergy, 4)}
            </strong>
          </div>
        )}
      </div>

      {/* Scrollable per-term energy, force & one-click ablation toggles */}
      <div className="lab-scroll">
        <div className="lab-section-title" style={{ marginBottom: 0 }}>
          Composable Energy Terms (Click to Ablate)
        </div>

        {breakdown && breakdown.terms.length > 0 ? (
          breakdown.terms.map((term) => {
            const style = PROVENANCE_STYLES[term.provenance];
            const isEnabled = term.enabled && !disabledSet.has(term.id);
            const norm = term.gradNorm ?? 0;
            const barPct = isEnabled ? Math.min(100, (norm / maxGradNorm) * 100) : 0;

            return (
              <div
                key={term.id}
                className={`lab-term-card${isEnabled ? "" : " disabled"}`}
                data-term-id={term.id}
                data-provenance={term.provenance}
              >
                <div className="lab-term-top">
                  <div style={{ display: "flex", alignItems: "center", gap: "6px", minWidth: 0 }}>
                    <span
                      className="lab-tier-badge"
                      title={style.title}
                      style={{
                        color: style.fg,
                        background: style.bg,
                        borderColor: style.border,
                      }}
                    >
                      {style.shortCode}
                    </span>
                    <span className="lab-term-name" title={term.label}>
                      {term.label}
                    </span>
                  </div>

                  <button
                    type="button"
                    className={`lab-btn ${isEnabled ? "primary" : "danger"}`}
                    style={{ padding: "2px 8px", fontSize: "10px" }}
                    disabled={readOnly}
                    aria-pressed={isEnabled}
                    onClick={() => onToggleTerm(term.id, !isEnabled)}
                  >
                    {isEnabled ? "Active" : "Ablated"}
                  </button>
                </div>

                {term.equationMathML ? (
                  <div
                    className="lab-term-eq lab-term-mathml"
                    title={term.equationLatex ?? term.equation}
                    dangerouslySetInnerHTML={{ __html: term.equationMathML }}
                  />
                ) : (
                  <div className="lab-term-eq">{term.equation}</div>
                )}

                {term.equationWhereMathML && term.equationWhereMathML.length > 0 && (
                  <details className="lab-term-where">
                    <summary>
                      where {term.equationWhereMathML.map((w) => w.name).join(", ")}
                    </summary>
                    <div className="lab-term-where-list">
                      {term.equationWhereMathML.map((w) => (
                        <div
                          key={w.name}
                          className="lab-term-eq lab-term-mathml"
                          dangerouslySetInnerHTML={{ __html: w.mathml }}
                        />
                      ))}
                    </div>
                  </details>
                )}

                <div className="lab-term-metrics">
                  <span>F_k = {fmt(term.energy, 4)}</span>
                  <span>‖∇F_k‖ = {fmt(norm, 3)}</span>
                  <span
                    title={
                      term.constants
                        ? Object.entries(term.constants)
                            .map(([k, v]) => `${k} = ${v}`)
                            .join(", ")
                        : undefined
                    }
                  >
                    dof={term.dof}
                  </span>
                </div>

                {term.spatialForce && isEnabled && (
                  <div
                    style={{
                      fontSize: "10px",
                      color: "#94a3b8",
                      fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                    }}
                  >
                    −∇_x=({fmt(term.spatialForce[0], 2)}, {fmt(term.spatialForce[1], 2)})
                    {term.beliefForce
                      ? ` · −∇_b=(${fmt(term.beliefForce[0], 2)}, ${fmt(term.beliefForce[1], 2)})`
                      : ""}
                  </div>
                )}

                <div className="lab-force-bar-track">
                  <div
                    className="lab-force-bar-fill"
                    style={{
                      width: `${barPct.toFixed(1)}%`,
                      background: style.stroke,
                    }}
                  />
                </div>
              </div>
            );
          })
        ) : (
          <div className="lab-group-card" style={{ fontSize: "11px", color: "#94a3b8" }}>
            No per-term breakdown available for this transport yet.
          </div>
        )}

        {auxTerms.length > 0 && (
          <>
            <div className="lab-section-title" style={{ marginTop: "4px", marginBottom: 0 }}>
              Auxiliary Non-Gradient Laws
            </div>
            {auxTerms.map((aux) => {
              const style = PROVENANCE_STYLES[aux.provenance];
              return (
                <div key={aux.id} className="lab-term-card" data-provenance={aux.provenance}>
                  <div className="lab-term-top">
                    <div style={{ display: "flex", alignItems: "center", gap: "6px", minWidth: 0 }}>
                      <span
                        className="lab-tier-badge"
                        style={{
                          color: style.fg,
                          background: style.bg,
                          borderColor: style.border,
                        }}
                      >
                        {style.shortCode}
                      </span>
                      <span className="lab-term-name" title={aux.label}>
                        {aux.label}
                      </span>
                    </div>
                    <span style={{ fontSize: "10px", color: "#94a3b8" }}>dof={aux.dof}</span>
                  </div>
                  <div className="lab-term-eq">{aux.equation}</div>
                </div>
              );
            })}
          </>
        )}
      </div>
    </aside>
  );
}
