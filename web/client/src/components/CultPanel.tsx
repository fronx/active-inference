import {
  CULT_PRESET_LABELS,
  CULT_REGIME_NOTES,
  roleEdgePrecision,
  type BuiltinCultPreset,
} from "../cultPresets";
import type {
  CultParams,
  CultPresetName,
  EdgeRoleName,
} from "../cultTypes";

interface Props {
  params: CultParams;
  preset: CultPresetName;
  running: boolean;
  sweeping: boolean;
  onChange: (params: CultParams) => void;
  onPreset: (name: CultPresetName) => void;
  onRun: () => void;
  onSweep: () => void;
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

const PRESET_ROW_1: BuiltinCultPreset[] = ["murmuration", "open_community", "echo_chamber_whistle"];
const PRESET_ROW_2: BuiltinCultPreset[] = ["cult_whistle", "internalized_pimo", "internalized_whistle"];
const EDGE_ROLES: Array<{ id: EdgeRoleName; label: string }> = [
  { id: "conformist", label: "Conformist" },
  { id: "doubter", label: "PIMO Doubter" },
  { id: "whistleblower", label: "Whistleblower" },
];

export function CultPanel({
  params,
  preset,
  running,
  sweeping,
  onChange,
  onPreset,
  onRun,
  onSweep,
}: Props) {
  function set<K extends keyof CultParams>(key: K, value: CultParams[K]) {
    onChange({ ...params, [key]: value });
  }

  function applyRole(role: EdgeRoleName) {
    const pe = roleEdgePrecision(params.regime, role, params.coreRealityPrecision);
    onChange({ ...params, edgeRole: role, edgeRealityPrecision: pe });
  }

  return (
    <div className="panel">
      <h2>Collective Regimes (Shared Physics)</h2>

      <div className="preset-list">
        {PRESET_ROW_1.map((name) => (
          <button
            key={name}
            type="button"
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {CULT_PRESET_LABELS[name]}
          </button>
        ))}
      </div>

      <div className="preset-list">
        {PRESET_ROW_2.map((name) => (
          <button
            key={name}
            type="button"
            className={`preset-btn${preset === name ? " active" : ""}`}
            onClick={() => onPreset(name)}
          >
            {CULT_PRESET_LABELS[name]}
          </button>
        ))}
      </div>

      <p className="regime-note">{CULT_REGIME_NOTES[params.regime]}</p>

      <fieldset>
        <legend>Boundary Member (Agent E) &amp; Membrane Side</legend>
        <div className="preset-list">
          {EDGE_ROLES.map((r) => (
            <button
              key={r.id}
              type="button"
              className={`preset-btn${params.edgeRole === r.id ? " active" : ""}`}
              onClick={() => applyRole(r.id)}
            >
              {r.label}
            </button>
          ))}
        </div>

        <Slider
          label="Edge reality evidence (π_ext)"
          value={params.edgeRealityPrecision}
          min={-3}
          max={6}
          step={0.1}
          onChange={(v) =>
            onChange({ ...params, edgeRole: undefined, edgeRealityPrecision: v })
          }
        />

        <div className="preset-list" style={{ marginTop: 8 }}>
          <button
            type="button"
            className={`preset-btn${params.edgeInitialStanding >= 0.5 ? " active" : ""}`}
            onClick={() => set("edgeInitialStanding", 1.0)}
          >
            Start Inside (w₀ = 1.0)
          </button>
          <button
            type="button"
            className={`preset-btn${params.edgeInitialStanding < 0.5 ? " active" : ""}`}
            onClick={() => set("edgeInitialStanding", 0.05)}
          >
            Start Outside (w₀ = 0.05)
          </button>
        </div>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={params.realityShock}
            onChange={(e) => set("realityShock", e.target.checked)}
          />
          <span>External reality shock (r: 0 → −1.2)</span>
        </label>
      </fieldset>

      <fieldset>
        <legend>Precision &amp; Membrane Axes</legend>
        <Slider
          label="Core reality access (π_ext,core)"
          value={params.coreRealityPrecision}
          min={-4}
          max={4}
          step={0.5}
          onChange={(v) => set("coreRealityPrecision", v)}
        />
        <Slider
          label="Social coupling (π_soc)"
          value={params.socialPrecision}
          min={0}
          max={5}
          step={0.25}
          digits={2}
          onChange={(v) => set("socialPrecision", v)}
        />
        <Slider
          label="Peer policing gain (U_pol)"
          value={params.policeActionPrecision}
          min={-4}
          max={7}
          step={0.2}
          onChange={(v) => set("policeActionPrecision", v)}
          suffix={params.policeActionPrecision <= -2 ? " (off)" : ""}
        />
        <Slider
          label="Membrane threat (π_mem)"
          value={params.membranePrecision}
          min={-4}
          max={4}
          step={0.5}
          onChange={(v) => set("membranePrecision", v)}
          suffix={params.membranePrecision <= -2 ? " (off)" : ""}
        />
        <Slider
          label="Horizon (N)"
          value={params.N}
          min={24}
          max={72}
          step={8}
          digits={0}
          onChange={(v) => set("N", v)}
        />
      </fieldset>

      <div className="panel-actions">
        <button
          type="button"
          className="run-btn"
          onClick={onRun}
          disabled={running}
        >
          {running ? "Solving ADEM..." : "Run simulation"}
        </button>
        <button
          type="button"
          className="secondary-btn"
          onClick={onSweep}
          disabled={sweeping}
        >
          {sweeping ? "Sweeping both branches..." : "Map Bimodal Membrane (Hysteresis)"}
        </button>
      </div>
    </div>
  );
}
