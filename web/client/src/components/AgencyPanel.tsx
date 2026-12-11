import {
  AGENCY_PRESET_LABELS,
  AGENCY_PRESET_NOTES,
  type BuiltinAgencyPreset,
} from "../agencyPresets";
import type { AgencyParams, AgencyPresetName } from "../agencyTypes";

interface Props {
  params: AgencyParams;
  preset: AgencyPresetName;
  running: boolean;
  mapping: boolean;
  onChange: (params: AgencyParams) => void;
  onPreset: (name: AgencyPresetName) => void;
  onRun: () => void;
  onPhaseMap: () => void;
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  suffix = "",
  digits = 2,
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

const ROW_1: BuiltinAgencyPreset[] = ["orthogonal_pluralism", "aligned_community"];
const ROW_2: BuiltinAgencyPreset[] = ["last_days_mortgage", "competing_membranes"];
const ROW_3: BuiltinAgencyPreset[] = ["strict_hierarchy"];

export function AgencyPanel({
  params,
  preset,
  running,
  mapping,
  onChange,
  onPreset,
  onRun,
  onPhaseMap,
}: Props) {
  function set<K extends keyof AgencyParams>(key: K, value: AgencyParams[K]) {
    onChange({ ...params, [key]: value });
  }

  return (
    <div className="panel">
      <h2>Force-Alignment Configurations</h2>

      <div className="preset-list">
        {ROW_1.map((name) => (
          <button
            key={name}
            type="button"
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {AGENCY_PRESET_LABELS[name]}
          </button>
        ))}
      </div>
      <div className="preset-list">
        {ROW_2.map((name) => (
          <button
            key={name}
            type="button"
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {AGENCY_PRESET_LABELS[name]}
          </button>
        ))}
      </div>
      <div className="preset-list">
        {ROW_3.map((name) => (
          <button
            key={name}
            type="button"
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {AGENCY_PRESET_LABELS[name]} (Degenerate Corner)
          </button>
        ))}
      </div>

      {preset !== "custom" && (
        <p className="regime-note">{AGENCY_PRESET_NOTES[preset]}</p>
      )}

      <fieldset>
        <legend>Vector Alignment &amp; Subspace Rank</legend>
        <Slider
          label="Cult angle θ (vs Self at 132°)"
          value={params.cultAngleDeg}
          min={-180}
          max={180}
          step={5}
          digits={0}
          suffix="°"
          onChange={(v) => set("cultAngleDeg", v)}
        />
        <Slider
          label="Cult subspace rank (Scope)"
          value={params.cultScope}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set("cultScope", v)}
          suffix={params.cultScope < 0.15 ? " (1D)" : params.cultScope > 0.85 ? " (full)" : ""}
        />
      </fieldset>

      <fieldset>
        <legend>Subsumption &amp; Membrane Forces</legend>
        <Slider
          label="Heart attenuation (Π_self ↓)"
          value={params.selfAttenuation}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set("selfAttenuation", v)}
        />
        <Slider
          label="Cult exclusivity (severs Ally)"
          value={params.cultExclusivity}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set("cultExclusivity", v)}
        />
        <Slider
          label="Cult policing &amp; threat"
          value={params.cultPolicing}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set("cultPolicing", v)}
        />
        <Slider
          label="Ally / Family strength"
          value={params.allyStrength}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set("allyStrength", v)}
        />

        <div className="preset-list" style={{ marginTop: 8 }}>
          <button
            type="button"
            className={`preset-btn${params.cultInitialMembership >= 0.5 ? " active" : ""}`}
            onClick={() => set("cultInitialMembership", 1.0)}
          >
            Start Inside (w=1.0)
          </button>
          <button
            type="button"
            className={`preset-btn${params.cultInitialMembership < 0.5 ? " active" : ""}`}
            onClick={() => set("cultInitialMembership", 0.05)}
          >
            Start Outside (w=0.05)
          </button>
        </div>
      </fieldset>

      <div className="panel-actions">
        <button
          type="button"
          className="run-btn"
          onClick={onRun}
          disabled={running}
        >
          {running ? "Solving ADEM..." : "Run force alignment"}
        </button>
        <button
          type="button"
          className="secondary-btn"
          onClick={onPhaseMap}
          disabled={mapping}
        >
          {mapping ? "Mapping 49 points..." : "Compute 2D Hierarchy Phase Map"}
        </button>
      </div>
    </div>
  );
}
