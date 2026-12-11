import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";
import type { TimeStep } from "../types";

interface Props {
  data: TimeStep[];
  worldRewardScale: number;
  running: boolean;
  statusLabel: string | null;
}

const EFFICACY_DOMAIN: [number, number] = [-2.5, 2.5];
const EFFICACY_TICKS = [-2, -1, 0, 1, 2];
const OUTPUT_DOMAIN: [number, number] = [-0.2, 1.3];
const OUTPUT_TICKS = [0, 0.3, 0.6, 0.9, 1.2];
const BODY_DOMAIN: [number, number] = [0, 1.3];
const BODY_TICKS = [0, 0.3, 0.6, 0.9, 1.2];

export function ChartGrid({
  data,
  worldRewardScale,
  running,
  statusLabel,
}: Props) {
  if (data.length === 0 && !running) {
    return (
      <div className="charts empty">
        <p>Select parameters and run the simulation.</p>
      </div>
    );
  }

  const totalReward = data.reduce((acc, d) => acc + d.reward, 0);
  const endCap = data.length > 0 ? data[data.length - 1].capacity : 1;
  const meanMob =
    data.length > 0
      ? data.reduce((acc, d) => acc + d.mobilization, 0) / data.length
      : 0;
  const peakFat =
    data.length > 0 ? Math.max(...data.map((d) => d.fatigue)) : 0;

  return (
    <div className="charts">
      {running && data.length === 0 && (
        <div className="loading-overlay">{statusLabel ?? "Waiting..."}</div>
      )}

      {data.length > 0 && (
        <div className="summary-strip wide">
          <div className="metric-card">
            <span className="metric-label">Total reward</span>
            <span className="metric-value">{totalReward.toFixed(1)}</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Mean mobilization</span>
            <span className="metric-value">{meanMob.toFixed(2)}</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Peak fatigue</span>
            <span className="metric-value">{peakFat.toFixed(2)}</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">End capacity</span>
            <span className="metric-value">{endCap.toFixed(2)}</span>
          </div>
        </div>
      )}

      <div className="chart-cell">
        <h3>Free energy (−J)</h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" label={{ value: "time", position: "bottom" }} />
            <YAxis domain={[0, "auto"]} />
            <Tooltip />
            <Line
              type="monotone"
              dataKey="freeEnergy"
              name="free energy"
              stroke="#1f2937"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-cell">
        <h3>Self-efficacy belief vs. world richness</h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" label={{ value: "time", position: "bottom" }} />
            <YAxis domain={EFFICACY_DOMAIN} ticks={EFFICACY_TICKS} />
            <Tooltip />
            <Legend />
            <ReferenceLine
              y={worldRewardScale}
              stroke="#16a34a"
              strokeDasharray="4 4"
              label={{
                value: `world (${worldRewardScale.toFixed(1)}×)`,
                position: "insideTopRight",
                fontSize: 11,
                fill: "#16a34a",
              }}
            />
            <Line
              type="monotone"
              dataKey="efficacy"
              name="efficacy logit (θ)"
              stroke="#2563eb"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="believedGain"
              name="believed return gain"
              stroke="#16a34a"
              strokeWidth={1.75}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-cell">
        <h3>Mobilization, reward &amp; opportunity</h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" label={{ value: "time", position: "bottom" }} />
            <YAxis domain={OUTPUT_DOMAIN} ticks={OUTPUT_TICKS} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="mobilization"
              name="mobilization"
              stroke="#7c3aed"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="energy"
              name="realized energy"
              stroke="#1f2937"
              strokeWidth={1.75}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="reward"
              name="reward"
              stroke="#16a34a"
              strokeWidth={1.75}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="opportunity"
              name="opportunity"
              stroke="#6b7280"
              strokeDasharray="8 4"
              strokeWidth={1.25}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-cell">
        <h3>Body state &amp; allostatic capacity</h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="t" label={{ value: "time", position: "bottom" }} />
            <YAxis domain={BODY_DOMAIN} ticks={BODY_TICKS} />
            <Tooltip />
            <Legend />
            <Line
              type="monotone"
              dataKey="capacity"
              name="capacity"
              stroke="#0891b2"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="reserves"
              name="reserves"
              stroke="#2563eb"
              strokeDasharray="6 3"
              strokeWidth={1.75}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="fatigue"
              name="fatigue"
              stroke="#dc2626"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="feltEnergy"
              name="felt energy"
              stroke="#a855f7"
              strokeDasharray="3 3"
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-cell wide">
        <h3>Variable guide (Psychology v2 — strict shared physics)</h3>
        <div className="glossary">
          <div className="glossary-item">
            <code>efficacy logit (θ)</code>
            <p>
              Core latent belief about whether effort pays off. Identical model
              equations run for all regimes; only prior <code>U</code> and
              precision balance change.
            </p>
          </div>
          <div className="glossary-item">
            <code>believed return gain</code>
            <p>
              Mapped via <code>0.4 + 1.2 · σ(θ)</code>. Equals <code>1.0×</code>{" "}
              at realistic <code>θ = 0</code>; healthy tracks world richness,
              while rigid priors resist evidence.
            </p>
          </div>
          <div className="glossary-item">
            <code>mobilization</code>
            <p>
              Bodily activation driven by a proprioceptive reflex arc fulfilling
              expected mobilization paced to exogenous opportunity pulses.
            </p>
          </div>
          <div className="glossary-item">
            <code>realized energy &amp; reward</code>
            <p>
              Output is <code>reserves × mobilization</code>; reward has
              diminishing returns gated by opportunity and world richness.
            </p>
          </div>
          <div className="glossary-item">
            <code>reserves &amp; fatigue</code>
            <p>
              Shared physiology: exertion drains reserves and builds strain;
              rest during opportunity troughs clears fatigue and restores
              reserves.
            </p>
          </div>
          <div className="glossary-item">
            <code>capacity</code>
            <p>
              Slow allostatic ceiling: strengthens under moderate pacing,
              atrophies under chronic underuse (depression), and erodes under
              sustained fatigue (mania).
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
