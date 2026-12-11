import { PRESET_LABELS, type BuiltinPreset } from "../presets";
import type { SimulationParams, PresetName } from "../types";

interface Props {
  params: SimulationParams;
  preset: PresetName;
  running: boolean;
  onChange: (params: SimulationParams) => void;
  onPreset: (name: PresetName) => void;
  onRun: () => void;
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  suffix,
  digits = 1,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  suffix?: string;
  digits?: number;
}) {
  return (
    <div className="slider-row">
      <label>
        <span className="slider-label">{label}</span>
        <span className="slider-value">
          {value.toFixed(digits)}
          {suffix}
        </span>
      </label>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  );
}

function sigmoidGain(theta: number): string {
  const eta = 1 / (1 + Math.exp(-theta));
  return `${(0.4 + 1.2 * eta).toFixed(2)}×`;
}

const REGIME_PRESETS: BuiltinPreset[] = ["healthy", "depressed", "manic"];
const THERAPY_PRESETS: BuiltinPreset[] = ["therapyDepressed", "therapyManic"];

export function ParameterPanel({
  params,
  preset,
  running,
  onChange,
  onPreset,
  onRun,
}: Props) {
  function set<K extends keyof SimulationParams>(
    key: K,
    value: SimulationParams[K],
  ) {
    onChange({ ...params, [key]: value });
  }

  return (
    <div className="panel">
      <h2>Regimes &amp; Interventions</h2>

      <div className="preset-list">
        {REGIME_PRESETS.map((name) => (
          <button
            key={name}
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {PRESET_LABELS[name]}
          </button>
        ))}
      </div>

      <div className="preset-list">
        {THERAPY_PRESETS.map((name) => (
          <button
            key={name}
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {PRESET_LABELS[name]}
          </button>
        ))}
      </div>

      <fieldset>
        <legend>Self-efficacy belief (same shared body)</legend>
        <Slider
          label="Chronic prior (U)"
          value={params.efficacyPrior}
          min={-3}
          max={3}
          step={0.25}
          digits={2}
          onChange={(v) => set("efficacyPrior", v)}
          suffix={` (${sigmoidGain(params.efficacyPrior)})`}
        />
        <Slider
          label="Initial belief (θ₀)"
          value={params.initialEfficacy}
          min={-3}
          max={3}
          step={0.25}
          digits={2}
          onChange={(v) => set("initialEfficacy", v)}
          suffix={` (${sigmoidGain(params.initialEfficacy)})`}
        />
      </fieldset>

      <fieldset>
        <legend>Precision balance (rigidity vs. evidence)</legend>
        <Slider
          label="Prior precision (M2V)"
          value={params.M2V}
          min={-4}
          max={6}
          step={0.5}
          onChange={(v) => set("M2V", v)}
          suffix={` (e=${Math.exp(params.M2V).toFixed(1)})`}
        />
        <Slider
          label="Sensory precision (M1V)"
          value={params.M1V}
          min={-2}
          max={6}
          step={0.5}
          onChange={(v) => set("M1V", v)}
          suffix={` (e=${Math.exp(params.M1V).toFixed(1)})`}
        />
      </fieldset>

      <fieldset>
        <legend>Environment &amp; horizon</legend>
        <Slider
          label="World reward richness"
          value={params.worldRewardScale}
          min={0.4}
          max={1.6}
          step={0.1}
          onChange={(v) => set("worldRewardScale", v)}
          suffix="×"
        />
        <Slider
          label="Time steps (N)"
          value={params.N}
          min={16}
          max={96}
          step={8}
          digits={0}
          onChange={(v) => set("N", v)}
        />
      </fieldset>

      <button className="run-btn" onClick={onRun} disabled={running}>
        {running ? "Running..." : "Run simulation"}
      </button>
    </div>
  );
}
