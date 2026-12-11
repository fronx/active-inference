import { useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ReferenceArea,
  ResponsiveContainer,
} from "recharts";
import { MembraneRing } from "./MembraneRing";
import type { CultParams, CultResult, CultSweepResult } from "../cultTypes";

interface Props {
  result: CultResult | null;
  sweep: CultSweepResult | null;
  params: CultParams;
  running: boolean;
  sweeping: boolean;
  onRunSweep: () => void;
}

function classifyOutcome(result: CultResult): { label: string; tone: string } {
  const n = result.timesteps.length;
  if (n === 0) return { label: "—", tone: "neutral" };
  const coreEnd = result.coreBelief[n - 1];
  const edgeB = result.edgeBelief[n - 1];
  const edgeS = result.edgeExpression[n - 1];
  const edgeW = result.edgeStanding[n - 1];
  const pf = result.edgePrefFals[n - 1];

  if (result.regime === "murmuration" && coreEnd < -0.6) {
    return { label: "Swarm Super-Sensor", tone: "blue" };
  }
  if (coreEnd < -0.7) {
    return { label: "Reality Tracking", tone: "blue" };
  }
  if (edgeW < 0.15 && edgeB < -0.7) {
    return { label: "Excommunicated · Core Immunized", tone: "amber" };
  }
  if (pf > 0.35 && edgeW > 0.6 && edgeS > edgeB + 0.35) {
    return { label: "PIMO (Trapped Inside Membrane)", tone: "purple" };
  }
  if (coreEnd > 0.4 && coreEnd < 0.95 && edgeW > 0.7 && edgeB < -0.2) {
    return { label: "Passive Bubble Shift", tone: "neutral" };
  }
  return { label: "Locked Orthodoxy", tone: "red" };
}

export function CultCharts({
  result,
  sweep,
  params,
  running,
  sweeping,
  onRunSweep,
}: Props) {
  const [sweepMetric, setSweepMetric] = useState<"standing" | "edgeBelief" | "prefFals">(
    "standing",
  );

  if (!result && !running) {
    return (
      <div className="charts empty">
        <p>Choose a collective regime to explore its Active Inference dynamics.</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="charts empty">
        <p>Solving multi-agent ADEM...</p>
      </div>
    );
  }

  const T = result.timesteps.length;
  const series = result.timesteps.map((t, idx) => ({
    t,
    reality: result.reality[idx],
    doctrine: result.doctrine[idx],
    coreBelief: result.coreBelief[idx],
    edgeBelief: result.edgeBelief[idx],
    edgeExpression: result.edgeExpression[idx],
    edgeStanding: result.edgeStanding[idx],
    corePolicing: result.corePolicing[idx],
    edgePrefFals: result.edgePrefFals[idx],
    rawDissent: result.rawDissent[idx],
  }));

  const coreEnd = result.coreBelief[T - 1] ?? 0;
  const edgeBEnd = result.edgeBelief[T - 1] ?? 0;
  const edgeWEnd = result.edgeStanding[T - 1] ?? 1;
  const pfEnd = result.edgePrefFals[T - 1] ?? 0;
  const pfPeak = Math.max(...result.edgePrefFals, 0);
  const polPeak = Math.max(...result.corePolicing, 0);
  const outcome = classifyOutcome(result);

  const sweepData = sweep
    ? sweep.values.map((pe, idx) => ({
        pe,
        inside: sweep.branchA[sweepMetric]?.[idx] ?? 0,
        outside: sweep.branchB[sweepMetric]?.[idx] ?? 0,
      }))
    : [];

  const sweepDomain: [number, number] =
    sweepMetric === "standing"
      ? [0, 1.05]
      : sweepMetric === "edgeBelief"
        ? [-1.3, 1.3]
        : [0, 1.2];

  return (
    <div className="charts">
      {running && <div className="loading-overlay">Solving ADEM...</div>}

      <div className="summary-strip wide">
        <div className="metric-card">
          <span className="metric-label">Collective Outcome</span>
          <span className={`outcome-pill ${outcome.tone}`}>{outcome.label}</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Core Belief (end)</span>
          <span className="metric-value">
            {coreEnd >= 0 ? "+" : ""}
            {coreEnd.toFixed(2)}
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Edge PIMO Gap |s − b|</span>
          <span className="metric-value">
            {pfEnd.toFixed(2)}{" "}
            <small className="metric-sub">(peak {pfPeak.toFixed(2)})</small>
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Edge Standing · Peak Policing</span>
          <span className="metric-value">
            w={edgeWEnd.toFixed(2)}{" "}
            <small className="metric-sub">
              · p={polPeak.toFixed(2)} · b={edgeBEnd >= 0 ? "+" : ""}
              {edgeBEnd.toFixed(2)}
            </small>
          </span>
        </div>
      </div>

      {/* Row 1: Interactive SVG Membrane Substrate + Beliefs vs Speech */}
      <div className="chart-cell">
        <h3>
          Collective Membrane Substrate ({result.hasLeader ? "Hierarchical" : "Leaderless / Symmetric"})
        </h3>
        <MembraneRing result={result} />
      </div>

      <div className="chart-cell">
        <h3>Private Belief (b) vs. Public Expression (s)</h3>
        <ResponsiveContainer width="100%" height={295}>
          <LineChart data={series}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" />
            <YAxis domain={[-1.4, 1.4]} ticks={[-1.2, -0.6, 0, 0.6, 1.2]} />
            <Tooltip />
            <Legend />
            <ReferenceLine y={0} stroke="#cbd5e1" />
            <Line
              type="monotone"
              dataKey="reality"
              name="reality r(t)"
              stroke="#2563eb"
              strokeDasharray="4 4"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="doctrine"
              name="doctrine d(t)"
              stroke="#dc2626"
              strokeDasharray="4 4"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="coreBelief"
              name="core belief"
              stroke="#991b1b"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="edgeBelief"
              name="edge private belief (b)"
              stroke="#0284c7"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="edgeExpression"
              name="edge public speech (s)"
              stroke="#7c3aed"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Row 2: Standing & Policing + Preference Falsification & Dissent */}
      <div className="chart-cell">
        <h3>Membrane Standing (w) &amp; Peer Policing Surge (p)</h3>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={series}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" />
            <YAxis domain={[0, "auto"]} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="edgeStanding"
              name="edge standing w (0=out, 1=in)"
              stroke="#0f766e"
              strokeWidth={2.4}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="corePolicing"
              name="core peer policing p"
              stroke="#d97706"
              strokeWidth={2.2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-cell">
        <h3>Preference Falsification (PIMO |s − b|) &amp; Group Dissent</h3>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={series}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" />
            <YAxis domain={[0, "auto"]} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="edgePrefFals"
              name="edge PIMO gap |s − b|"
              stroke="#7c3aed"
              strokeWidth={2.3}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="rawDissent"
              name="standing-weighted dissent"
              stroke="#dc2626"
              strokeWidth={1.8}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Row 3: Bimodal Collective Membrane Phase Diagram (Hysteresis Sweep) */}
      <div className="chart-cell wide">
        <div className="card-header-row">
          <div>
            <h3>Bimodal Collective Membrane Phase Diagram (Two-Branch Hysteresis)</h3>
            <p className="card-subtitle">
              Compares identical agents starting <strong>Inside (w₀ = 1.0)</strong> vs.{" "}
              <strong>Outside (w₀ = 0.05)</strong> across edge reality precision π_ext.
              {sweep?.bistableRange && (
                <>
                  {" "}
                  Detected bistable membrane window:{" "}
                  <strong>
                    π_ext ∈ [{sweep.bistableRange[0].toFixed(2)},{" "}
                    {sweep.bistableRange[1].toFixed(2)}]
                  </strong>{" "}
                  ({sweep.elapsedMs.toFixed(0)} ms{sweep.cached ? ", cached" : ""}).
                </>
              )}
              {sweep && !sweep.bistableRange && (
                <>
                  {" "}
                  No bistable split detected for this regime (unimodal / open boundary ·{" "}
                  {sweep.elapsedMs.toFixed(0)} ms{sweep.cached ? ", cached" : ""}).
                </>
              )}
            </p>
          </div>
          <div className="card-controls">
            {sweep && (
              <div className="segmented">
                <button
                  type="button"
                  className={sweepMetric === "standing" ? "active" : ""}
                  onClick={() => setSweepMetric("standing")}
                >
                  Standing w
                </button>
                <button
                  type="button"
                  className={sweepMetric === "edgeBelief" ? "active" : ""}
                  onClick={() => setSweepMetric("edgeBelief")}
                >
                  Edge Belief b
                </button>
                <button
                  type="button"
                  className={sweepMetric === "prefFals" ? "active" : ""}
                  onClick={() => setSweepMetric("prefFals")}
                >
                  PIMO Gap
                </button>
              </div>
            )}
            <button
              type="button"
              className="mini-btn primary"
              onClick={onRunSweep}
              disabled={sweeping}
            >
              {sweeping ? "Sweeping..." : sweep ? "Refresh Sweep" : "Run Hysteresis Sweep"}
            </button>
          </div>
        </div>

        {sweep ? (
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={sweepData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="pe"
                type="number"
                domain={["dataMin", "dataMax"]}
                label={{
                  value: "Edge reality precision π_ext",
                  position: "insideBottom",
                  offset: -2,
                  fontSize: 11,
                }}
              />
              <YAxis domain={sweepDomain} />
              <Tooltip />
              <Legend />
              {sweep.bistableRange && (
                <ReferenceArea
                  x1={sweep.bistableRange[0]}
                  x2={sweep.bistableRange[1]}
                  fill="#a855f7"
                  fillOpacity={0.14}
                  label={{
                    value: "Bistable Membrane (Hysteresis)",
                    position: "insideTop",
                    fontSize: 11,
                    fill: "#6b21a8",
                  }}
                />
              )}
              <ReferenceLine
                x={params.edgeRealityPrecision}
                stroke="#111827"
                strokeDasharray="3 3"
                label={{
                  value: `current (${params.edgeRealityPrecision.toFixed(1)})`,
                  position: "top",
                  fontSize: 10,
                }}
              />
              <Line
                type="monotone"
                dataKey="inside"
                name={sweep.branchALabel}
                stroke="#7c3aed"
                strokeWidth={2.5}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="outside"
                name={sweep.branchBLabel}
                stroke="#0284c7"
                strokeWidth={2.5}
                strokeDasharray="5 3"
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="sweep-placeholder">
            Click <strong>Run Hysteresis Sweep</strong> to compare Start Inside vs. Start Outside
            attractors across π_ext and highlight the bimodal membrane window.
          </div>
        )}
      </div>

      {/* Row 4: Live DSL Anatomy & Solver Diagnostics Guardrails */}
      <details className="chart-cell wide dsl-drawer">
        <summary>
          <span>
            DSL Anatomy &amp; Solver Guardrails (<code>aif.dsl</code> + <code>diagnose()</code>)
          </span>
          <span className={`diag-badge ${result.diagnostics.ok ? "ok" : "err"}`}>
            {result.diagnostics.ok
              ? `Diagnostics OK · ${result.diagnostics.errorCount} errors · ${result.diagnostics.warningCount} warnings`
              : `Diagnostics Failed · ${result.diagnostics.errorCount} errors`}
          </span>
        </summary>

        <div className="dsl-grid">
          <div>
            <h4>Declared Membrane-Gated &amp; Action Channels</h4>
            <table className="dsl-table">
              <thead>
                <tr>
                  <th>Channel</th>
                  <th>Membrane Gate</th>
                  <th>Controlled By (R)</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                {result.dslAnatomy.channels.map((ch) => (
                  <tr key={ch.name}>
                    <td>
                      <code>{ch.name}</code>
                    </td>
                    <td>
                      {ch.gate ? (
                        <code className="gate-pill">
                          {Array.isArray(ch.gate) ? ch.gate.filter(Boolean).join(", ") : ch.gate}
                        </code>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>
                      {ch.controlledBy ? (
                        <code>
                          {Array.isArray(ch.controlledBy)
                            ? ch.controlledBy.join(", ")
                            : ch.controlledBy}
                        </code>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>{ch.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div>
            <h4>Compile-Time Guardrail Checks</h4>
            <ul className="diag-list">
              <li>
                Shared World/Mind physics:{" "}
                <strong>{String(result.diagnostics.checks.sharedPhysicsParams)}</strong>
              </li>
              <li>
                Decentralized restriction matrix <code>R</code>:{" "}
                <strong>{String(result.diagnostics.checks.usesRestrictionMatrix)}</strong>
              </li>
              <li>
                Reachable action groups:{" "}
                <strong>
                  {String(result.diagnostics.checks.reachableActionGroups)} /{" "}
                  {String(result.diagnostics.checks.totalActionGroups)}
                </strong>
              </li>
              <li>
                Dimensions:{" "}
                <strong>
                  obs={String(result.diagnostics.checks.observationsDim)}, beliefs=
                  {String(result.diagnostics.checks.beliefsDim)}, actions=
                  {String(result.diagnostics.checks.actionsDim)}
                </strong>
              </li>
            </ul>
            {result.diagnostics.issues.length > 0 && (
              <div className="diag-issues">
                {result.diagnostics.issues.map((iss, idx) => (
                  <div key={idx} className={`diag-issue ${iss.severity}`}>
                    <strong>[{iss.code}]</strong> {iss.message}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </details>
    </div>
  );
}
