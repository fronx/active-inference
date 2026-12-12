import {
  REDUCED_PRESETS,
  type ReducedPresetId,
  type ReducedSoupParams,
} from "../engine/reducedEngine";
import { AIF_ROLES } from "./mathRoles";

interface Props {
  params: ReducedSoupParams;
  activePreset: ReducedPresetId | null;
  selectedAgentId: number | null;
  onSelectPreset: (id: ReducedPresetId) => void;
  onChangeParams: (patch: Partial<ReducedSoupParams>) => void;
  onExposeAgent: (id: number | null) => void;
}

const PRESET_ORDER: ReducedPresetId[] = [
  "flock",
  "plurality",
  "tribes",
  "pyramid",
  "cult",
  "vitality",
  "flat",
];

function StageHead({ role, children }: { role: keyof typeof AIF_ROLES; children: string }) {
  return (
    <div className="sr-flat-stage" style={{ color: AIF_ROLES[role].color }}>
      {children}
    </div>
  );
}

function ReducedSlider({
  label,
  valueLabel,
  value,
  left,
  right,
  onChange,
}: {
  label: string;
  valueLabel: string;
  value: number;
  left: string;
  right: string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-l2-slider">
      <div className="sr-l2-slider-head">
        <span>{label}</span>
        <strong>{valueLabel}</strong>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.01}
        value={Math.max(0, Math.min(1, value))}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-l2-slider-scale">
        <span>{left}</span>
        <span>{right}</span>
      </div>
    </div>
  );
}

// Log-mapped conversions between intuitive 0..1 sliders and Level 1b physical parameters
const SIG_MIN = 0.008;
const SIG_MAX = 2.2;
const LOG_SIG_SPAN = Math.log(SIG_MAX / SIG_MIN);

function sigmaSocToSlider(sigmaSoc2: number): number {
  const clamped = Math.max(SIG_MIN, Math.min(SIG_MAX, sigmaSoc2));
  // 0 (left) = skeptical peers (high sigmaSoc2), 1 (right) = exact Kalman deference (low sigmaSoc2)
  return 1 - Math.log(clamped / SIG_MIN) / LOG_SIG_SPAN;
}

function sliderToSigmaSoc(v: number): number {
  return SIG_MIN * Math.exp((1 - Math.max(0, Math.min(1, v))) * LOG_SIG_SPAN);
}

function piBmsToSlider(piBms: number): number {
  const clamped = Math.max(1.2, Math.min(16, piBms));
  return Math.log(clamped / 1.2) / Math.log(16 / 1.2);
}

function sliderToDisagreement(v: number): { piBms: number; eOut: number } {
  const t = Math.max(0, Math.min(1, v));
  const piBms = 1.2 * Math.exp(t * Math.log(16 / 1.2));
  const eOut = 0.04 + 1.25 * t * t;
  return { piBms, eOut };
}

function conformityToSlider(piConformity: number): number {
  return Math.max(0, Math.min(1, (piConformity - 0.2) / 6.8));
}

function sliderToConformity(v: number): { piConformity: number; piAuth: number } {
  const t = Math.max(0, Math.min(1, v));
  return {
    piConformity: 0.2 + t * 6.8,
    piAuth: 1.35 - t * 0.9,
  };
}

export function Level1bSidebar({
  params,
  activePreset,
  selectedAgentId,
  onSelectPreset,
  onChangeParams,
  onExposeAgent,
}: Props) {
  const worldVal = Math.max(0, Math.min(1, (params.piWorld - 0.04) / 1.56));
  const kalmanVal = sigmaSocToSlider(params.sigmaSoc2);
  const disagreeVal = piBmsToSlider(params.piBms);
  const binaryVal = Math.max(0, Math.min(1, params.gBinary / 2.6));
  const vitalityFloorVal = Math.max(0, Math.min(1, (params.vitalityFloor - 0.12) / 0.74));
  const vitalitySpreadVal = Math.max(0, Math.min(1, params.vitalitySpread / 0.36));
  const conformVal = conformityToSlider(params.piConformity);

  return (
    <aside className="sr-sidebar sr-l2-sidebar" aria-label="Level 1b reduced model controls">
      <div className="sr-l2-scroll">
        <div className="sr-l2-intro">
          <div className="sr-l2-title-row">
            <h2>Reduced Model (1b)</h2>
            <span className="sr-1b-badge">1 equation</span>
          </div>
          <p className="sr-l2-sub">
            Same regimes derived from one scalar free energy: exact 2D information gain,
            Kalman responsiveness, and empowerment — no shunning or freeze rules.
          </p>
        </div>

        {/* Presets matching Level 1 for direct apples-to-apples comparison */}
        <div className="sr-lab-preset-block sr-1b-presets">
          <div className="sr-chip-group-label">Start from</div>
          <div className="sr-quick-presets sr-compact-chips">
            {PRESET_ORDER.map((id) => {
              const spec = REDUCED_PRESETS[id];
              return (
                <button
                  key={id}
                  type="button"
                  className={`sr-chip${activePreset === id ? " active" : ""}`}
                  title={spec.description}
                  onClick={() => onSelectPreset(id)}
                >
                  {spec.shortLabel}
                </button>
              );
            })}
          </div>
        </div>

        <div className="sr-1b-controls">
          <StageHead role="world">World</StageHead>
          <ReducedSlider
            label="Contact with outside reality"
            valueLabel={`${Math.round(worldVal * 100)}%`}
            value={worldVal}
            left="Sheltered"
            right="Open world"
            onChange={(v) => onChangeParams({ piWorld: 0.04 + v * 1.56 })}
          />

          <div className="sr-1b-patch-row">
            <button
              type="button"
              className={`sr-1b-patch-btn${params.patchActive ? " active" : ""}`}
              onClick={() => {
                if (params.patchActive) {
                  onChangeParams({ patchActive: false });
                } else {
                  onExposeAgent(selectedAgentId);
                }
              }}
            >
              {params.patchActive ? "Turn off counter-reality" : "Expose rim agent"}
            </button>
            {params.patchActive && (
              <button
                type="button"
                className="sr-1b-patch-retarget"
                onClick={() => onExposeAgent(selectedAgentId)}
                title="Move opposing evidence onto the selected or most exposed rim agent"
              >
                Re-target
              </button>
            )}
          </div>

          <StageHead role="sense">Sensation</StageHead>
          <ReducedSlider
            label="Sensitivity to disagreement"
            valueLabel={`${Math.round(disagreeVal * 100)}%`}
            value={disagreeVal}
            left="Thick-skinned"
            right="Thin-skinned"
            onChange={(v) => onChangeParams(sliderToDisagreement(v))}
          />
          <ReducedSlider
            label="Trust in confident peers"
            valueLabel={params.sigmaSoc2 < 0.05 ? "Kalman" : params.sigmaSoc2 > 0.8 ? "Skeptical" : "Mixed"}
            value={kalmanVal}
            left="Skeptical equals"
            right="Exact Kalman gain"
            onChange={(v) => onChangeParams({ sigmaSoc2: sliderToSigmaSoc(v) })}
          />

          <StageHead role="internal">Model</StageHead>
          <ReducedSlider
            label="Black-and-white thinking"
            valueLabel={`${Math.round(binaryVal * 100)}%`}
            value={binaryVal}
            left="Nuanced 2D"
            right="Black or white"
            onChange={(v) => onChangeParams({ gBinary: v * 2.6 })}
          />
          <ReducedSlider
            label="Need for agency"
            valueLabel={`${Math.round(params.vitalityFloor * 100)}%`}
            value={vitalityFloorVal}
            left="Content in group"
            right="Must have agency"
            onChange={(v) => onChangeParams({ vitalityFloor: 0.12 + v * 0.74 })}
          />
          <ReducedSlider
            label="Individual curiosity spread"
            valueLabel={params.vitalitySpread < 0.02 ? "Uniform" : `${Math.round(vitalitySpreadVal * 100)}%`}
            value={vitalitySpreadVal}
            left="Identical needs"
            right="Varied curiosity"
            onChange={(v) =>
              onChangeParams({
                vitalitySpread: v * 0.36,
              })
            }
          />

          <StageHead role="active">Action</StageHead>
          <ReducedSlider
            label="Pressure to fit in"
            valueLabel={`${Math.round(conformVal * 100)}%`}
            value={conformVal}
            left="Say what you think"
            right="Hide behind a mask"
            onChange={(v) => onChangeParams(sliderToConformity(v))}
          />

          <p className="sr-flat-note">
            Removed in 1b: hard-coded shunning, hierarchy freeze, mentor orbits, authority
            shelter bonus, and the ad-hoc deference multiplier.
          </p>
        </div>
      </div>
    </aside>
  );
}
