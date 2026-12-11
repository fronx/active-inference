import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { VectorSpaceCanvas } from "./VectorSpaceCanvas";
import { HierarchyPhaseMap } from "./HierarchyPhaseMap";
import type {
  AgencyParams,
  AgencyPhaseMapCell,
  AgencyPhaseMapResult,
  AgencyResult,
} from "../agencyTypes";

interface Props {
  result: AgencyResult | null;
  phaseMap: AgencyPhaseMapResult | null;
  params: AgencyParams;
  running: boolean;
  mapping: boolean;
  onRefreshPhaseMap: () => void;
  onSelectPhaseCell: (cell: AgencyPhaseMapCell) => void;
}

export function AgencyCharts({
  result,
  phaseMap,
  params,
  running,
  mapping,
  onRefreshPhaseMap,
  onSelectPhaseCell,
}: Props) {
  if (!result) {
    return (
      <div className="charts empty">
        <p>{running ? "Solving overlapping-agency ADEM..." : "Select a force-alignment preset."}</p>
      </div>
    );
  }

  const T = result.timesteps.length;
  const hEnd = result.hierarchyIndex[T - 1] ?? 0;
  const guiltEnd = result.residualGuilt[T - 1] ?? 0;
  const pimoEnd = result.pimoGap[T - 1] ?? 0;
  const selfCultPair = result.pairwise.find(
    (p) => p.pair[0] === "Self" && p.pair[1] === "Cult",
  );

  const series = result.timesteps.map((t, idx) => ({
    t,
    wSelf: result.agencies[0]?.membership[idx] ?? 1,
    wCult: result.agencies[1]?.membership[idx] ?? 0,
    wAlly: result.agencies[2]?.membership[idx] ?? 0,
    hierarchy: result.hierarchyIndex[idx] ?? 0,
    guilt: result.residualGuilt[idx] ?? 0,
    pimo: result.pimoGap[idx] ?? 0,
  }));

  return (
    <div className="charts">
      {running && <div className="loading-overlay">Solving ADEM...</div>}

      <div className="summary-strip wide">
        <div className="metric-card">
          <span className="metric-label">Emergent Regime</span>
          <span className={`outcome-pill ${result.regimeTone}`}>
            {result.regimeLabel}
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Hierarchy Index (H)</span>
          <span className="metric-value">
            {hEnd.toFixed(2)}{" "}
            <small className="metric-sub">
              {hEnd >= 0.72 ? "Tree Collapse" : "Non-Hierarchical"}
            </small>
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Residual Guilt (F_min)</span>
          <span className="metric-value">
            {guiltEnd.toFixed(2)}{" "}
            <small className="metric-sub">
              · cos={selfCultPair ? selfCultPair.cosine.toFixed(2) : "—"}
            </small>
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">2D PIMO Split ‖s − b‖</span>
          <span className="metric-value">
            {pimoEnd.toFixed(2)}{" "}
            <small className="metric-sub">
              · overlap={selfCultPair ? selfCultPair.subspaceOverlap.toFixed(2) : "—"}
            </small>
          </span>
        </div>
      </div>

      {/* Row 1: Live 2D Force Vectors & Ellipses + Clickable 2D Hierarchy-Subset Phase Map */}
      <div className="chart-cell">
        <h3>2D Latent Vector Space &amp; Precision Tensors (w²Π)</h3>
        <VectorSpaceCanvas result={result} />
      </div>

      <div className="chart-cell">
        <h3>Hierarchy Is a Corner Subset of Force-Alignment Space</h3>
        <HierarchyPhaseMap
          phaseMap={phaseMap}
          params={params}
          loading={mapping}
          onRefresh={onRefreshPhaseMap}
          onSelectCell={onSelectPhaseCell}
        />
      </div>

      {/* Row 2: Axis Ownership Bars + Dynamic Membranes & Residual Guilt */}
      <div className="chart-cell">
        <h3>Per-Axis Effective Ownership (Who Governs Which Dimension?)</h3>
        <div className="axis-bars">
          {result.axes.map((axisName, axIdx) => (
            <div key={axisName} className="axis-bar-block">
              <div className="axis-bar-header">
                <strong>
                  {axIdx === 0
                    ? "Axis X · Worldview / Eschatology"
                    : "Axis Y · Long-Term Life Plan"}
                </strong>
                <span>
                  b={result.belief[axIdx][T - 1]?.toFixed(2)} · s=
                  {result.expression[axIdx][T - 1]?.toFixed(2)}
                </span>
              </div>
              <div className="stacked-bar">
                {result.agencies.map((ag) => {
                  const pct = Math.round((ag.finalAxisShares[axIdx] ?? 0) * 100);
                  return (
                    <div
                      key={ag.name}
                      className="stacked-seg"
                      style={{
                        width: `${pct}%`,
                        background: ag.color,
                      }}
                      title={`${ag.name}: ${pct}%`}
                    >
                      {pct >= 14 ? `${ag.name} ${pct}%` : ""}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <h4 className="mini-heading">Pairwise Inner-Product Geometry</h4>
        <table className="dsl-table">
          <thead>
            <tr>
              <th>Agencies</th>
              <th>Cosine ⟨u, v⟩</th>
              <th>Subspace Overlap</th>
            </tr>
          </thead>
          <tbody>
            {result.pairwise.map((row) => (
              <tr key={row.pair.join("-")}>
                <td>
                  <strong>
                    {row.pair[0]} ↔ {row.pair[1]}
                  </strong>
                </td>
                <td>{row.cosine >= 0 ? `+${row.cosine.toFixed(2)}` : row.cosine.toFixed(2)}</td>
                <td>{row.subspaceOverlap.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="chart-cell">
        <h3>Membrane Couplings (w), Hierarchy (H) &amp; Chronic Guilt (F_min)</h3>
        <ResponsiveContainer width="100%" height={245}>
          <LineChart data={series}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" />
            <YAxis yAxisId="unit" domain={[0, 1.05]} />
            <YAxis yAxisId="guilt" orientation="right" domain={[0, "auto"]} />
            <Tooltip />
            <Legend />
            <Line
              yAxisId="unit"
              type="monotone"
              dataKey="wCult"
              name="w_Cult"
              stroke="#dc2626"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              yAxisId="unit"
              type="monotone"
              dataKey="wAlly"
              name="w_Ally"
              stroke="#059669"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              yAxisId="unit"
              type="monotone"
              dataKey="hierarchy"
              name="Hierarchy Index H"
              stroke="#111827"
              strokeWidth={2}
              strokeDasharray="4 3"
              dot={false}
              isAnimationActive={false}
            />
            <Line
              yAxisId="guilt"
              type="monotone"
              dataKey="guilt"
              name="Residual Guilt F_min (right)"
              stroke="#d97706"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Row 3: Pluggable InnerProductSpace & Diagnostics Drawer */}
      <details className="chart-cell wide dsl-drawer">
        <summary>
          <span>
            Pluggable <code>InnerProductSpace</code> &amp; Solver Diagnostics (
            <code>OverlappingAgencySystem</code>)
          </span>
          <span className={`diag-badge ${result.diagnostics.ok ? "ok" : "err"}`}>
            {result.diagnostics.ok
              ? `Diagnostics OK · ${result.diagnostics.errorCount} errors`
              : `Diagnostics Failed · ${result.diagnostics.errorCount} errors`}
          </span>
        </summary>
        <p className="card-subtitle" style={{ marginTop: 10 }}>
          Built on <code>aif.dsl.OverlappingAgencySystem</code> with pluggable{" "}
          <code>InnerProductSpace</code> (supports both <code>EuclideanSpace</code> and projected
          LLM sentence embeddings via <code>EmbeddingSubspace.from_sentences(...)</code>).
        </p>
      </details>
    </div>
  );
}
