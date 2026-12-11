import type { RefObject } from "react";
import type {
  FieldBeaconMode,
  FieldEventKind,
  FieldParams,
  FieldSnapshot,
} from "../engine/fieldEngine";
import type { FieldTransitionRequest } from "./LearnPanel";
import { GlideProgressBar, type GlideViewState } from "./GlideProgressBar";

interface Props {
  params: FieldParams;
  snapshot: FieldSnapshot;
  activePreset: string | null;
  glideView: GlideViewState | null;
  anchorRef?: RefObject<HTMLDivElement | null>;
  onGlideScrubStart: () => void;
  onGlideScrub: (progress: number) => void;
  onGlideScrubEnd: () => void;
  onGlideToggleHold: () => void;
  onGlideReplay: () => void;
  onSelectPreset: (id: string | null) => void;
  onChangeParams: (patch: Partial<FieldParams>, reset?: boolean) => void;
  onTransitionTo: (req: FieldTransitionRequest) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onAddInfluence: () => void;
  onClearInfluences: () => void;
  onHealAll: () => void;
  onNoteForm?: (formId: string) => void;
}

function CompactSlider({
  label,
  hint,
  value,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-slider">
      <div className="sr-slider-head">
        <span className="sr-slider-label">{label}</span>
        <span className="sr-slider-val">{Math.round(value * 100)}%</span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-slider-hint">{hint}</div>
    </div>
  );
}

/**
 * Converged Step 01 / Full Lab controls rendered cleanly inside the unified sidebar.
 */
export function LabSidebar({
  params,
  snapshot,
  activePreset,
  glideView,
  anchorRef,
  onGlideScrubStart,
  onGlideScrub,
  onGlideScrubEnd,
  onGlideToggleHold,
  onGlideReplay,
  onSelectPreset,
  onChangeParams,
  onTransitionTo,
  onTriggerEvent,
  onAddInfluence,
  onClearInfluences,
  onHealAll,
  onNoteForm,
}: Props) {
  const m = snapshot.metrics;
  const beaconState: "off" | FieldBeaconMode = !params.beaconActive ? "off" : params.beaconMode;

  const triggerPreset = (req: FieldTransitionRequest) => {
    onNoteForm?.(req.id);
    onTransitionTo(req);
  };

  return (
    <div className="sr-lab-converged">
      <div ref={anchorRef} className="sr-lab-preset-block">
        <div className="sr-chip-group-label">Glide Laws (Zero Reset)</div>
        <div className="sr-quick-presets sr-compact-chips">
          <button
            type="button"
            className={`sr-chip${activePreset === "flock" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "flock",
                label: "Living Flock",
                target: {
                  certaintyFeedback: 0,
                  bmsSelectivity: 0.18,
                  binaryPrior: 0,
                  conformityCost: 0.16,
                  realityExposure: 0.18,
                  beaconActive: true,
                  beaconMode: "predator",
                  beaconX: 0.28,
                  beaconY: 0.04,
                  beaconRadius: 0.23,
                },
                duration: 2.4,
              })
            }
          >
            Flock
          </button>
          <button
            type="button"
            className={`sr-chip${activePreset === "plurality" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "plurality",
                label: "2D Plurality",
                target: {
                  certaintyFeedback: 0.02,
                  bmsSelectivity: 0.88,
                  binaryPrior: 0,
                  conformityCost: 0.30,
                  realityExposure: 0.06,
                  beaconActive: false,
                },
                duration: 2.4,
              })
            }
          >
            Plurality
          </button>
          <button
            type="button"
            className={`sr-chip${activePreset === "tribes" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "tribes",
                label: "Binary Tribes",
                target: {
                  certaintyFeedback: 0.02,
                  bmsSelectivity: 0.86,
                  binaryPrior: 1.0,
                  conformityCost: 0.35,
                  realityExposure: 0.06,
                  beaconActive: false,
                },
                duration: 2.4,
              })
            }
          >
            Tribes
          </button>
          <button
            type="button"
            className={`sr-chip${activePreset === "pyramid" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "pyramid",
                label: "Self-Made Tree",
                target: {
                  certaintyFeedback: 0.92,
                  bmsSelectivity: 0.34,
                  binaryPrior: 0,
                  conformityCost: 0.82,
                  realityExposure: 0.78,
                  beaconActive: false,
                },
                duration: 2.6,
              })
            }
          >
            Pyramid
          </button>
          <button
            type="button"
            className={`sr-chip${activePreset === "flat" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "flat",
                label: "Flat Equals",
                target: {
                  certaintyFeedback: 0,
                  bmsSelectivity: 0.20,
                  binaryPrior: 0,
                  conformityCost: 0.18,
                  realityExposure: 0.65,
                  beaconActive: false,
                },
                duration: 2.2,
              })
            }
          >
            Flat
          </button>
        </div>

        {glideView && (
          <div className="sr-lab-glide-wrap">
            <GlideProgressBar
              glide={glideView}
              params={params}
              showDetailsDrawer={false}
              onScrubStart={onGlideScrubStart}
              onScrub={onGlideScrub}
              onScrubEnd={onGlideScrubEnd}
              onToggleHold={onGlideToggleHold}
              onReplay={onGlideReplay}
            />
          </div>
        )}
      </div>

      <div className="sr-chip-group-label">Trigger Events (Keep Sliders)</div>
      <div className="sr-quick-presets sr-compact-chips sr-event-chips">
        <button type="button" className="sr-chip sr-event-chip" onClick={() => onTriggerEvent("prophet")}>
          ⚡ Prophet
        </button>
        <button type="button" className="sr-chip sr-event-chip" onClick={() => onTriggerEvent("wedge")}>
          ⚡ Wedge
        </button>
        <button type="button" className="sr-chip sr-event-chip" onClick={() => onTriggerEvent("edge_leak")}>
          ⚡ Leak
        </button>
        <button type="button" className="sr-chip sr-event-chip" onClick={() => onTriggerEvent("expose_apex")}>
          ⚡ Expose Apex
        </button>
        <button type="button" className="sr-chip sr-event-chip" onClick={() => onTriggerEvent("predator_raid")}>
          ⚡ Predator
        </button>
      </div>

      <div className="sr-controls-scroll sr-lab-sliders">
        <CompactSlider
          label="Trust in Certainty (α)"
          hint="0% flat equals · 100% defer to low-σ² certainty"
          value={params.certaintyFeedback}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ certaintyFeedback: v });
          }}
        />
        <CompactSlider
          label="Intolerance of Dissent (Π_bms)"
          hint="How sharply disagreement severs local trust"
          value={params.bmsSelectivity}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ bmsSelectivity: v });
          }}
        />
        <CompactSlider
          label="Binary Worldview (Either-Or)"
          hint="0% 360° Plurality · 100% 1D binary axis"
          value={params.binaryPrior}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ binaryPrior: v });
          }}
        />
        <CompactSlider
          label="Pressure to Fit In (Mask)"
          hint="Conformity cost on speech sᵢ (spawns PIMO)"
          value={params.conformityCost}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ conformityCost: v });
          }}
        />
        <CompactSlider
          label="Reality Exposure"
          hint="Rim passersby contact · evangelical vs binary outrage"
          value={params.realityExposure}
          onChange={(v) => {
            onSelectPreset(null);
            onChangeParams({ realityExposure: v });
          }}
        />

        <div className="sr-beacon-box">
          <div className="sr-slider-head">
            <span className="sr-slider-label">Beacon &amp; Influences</span>
            <span className="sr-inf-actions">
              <button
                type="button"
                className="sr-inf-btn"
                onClick={onAddInfluence}
                title="Drop a draggable External Influence diamond (◆) — or Shift-click anywhere on the map!"
              >
                + Influence
              </button>
              {snapshot.influences.length > 0 && (
                <button
                  type="button"
                  className="sr-inf-clear-btn"
                  onClick={onClearInfluences}
                  title="Remove all placed External Influences"
                >
                  Clear ({snapshot.influences.length})
                </button>
              )}
              {m.aliveCount < 24 && (
                <button type="button" className="sr-heal-btn" onClick={onHealAll}>
                  Heal ({m.aliveCount}/24)
                </button>
              )}
            </span>
          </div>
          <div className="sr-segmented">
            <button
              type="button"
              className={beaconState === "off" ? "active" : ""}
              onClick={() => onChangeParams({ beaconActive: false })}
            >
              Off
            </button>
            <button
              type="button"
              className={beaconState === "predator" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "predator",
                  beaconRadius: 0.23,
                })
              }
            >
              Predator
            </button>
            <button
              type="button"
              className={beaconState === "reality" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "reality",
                  beaconRadius: 0.16,
                })
              }
            >
              Reality
            </button>
          </div>
          <div className="sr-micro-slider-trio">
            <label
              className="sr-micro-slider"
              title="Predator Susceptibility (χ): how strongly the group pulls the Predator's belief & converts it"
            >
              <span className="sr-micro-slider-head">
                <span>Susc.</span>
                <strong>{Math.round(params.predatorSusceptibility * 100)}%</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={params.predatorSusceptibility}
                onChange={(e) => {
                  onSelectPreset(null);
                  onChangeParams({ predatorSusceptibility: parseFloat(e.target.value) });
                }}
              />
            </label>
            <label
              className="sr-micro-slider"
              title="Predator Confidence (1/σₚ²): low = humble liberator (frees POMOs) · high = charismatic rival leader (recruits followers!)"
            >
              <span className="sr-micro-slider-head">
                <span>Conf.</span>
                <strong>{Math.round(params.predatorConfidence * 100)}%</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={params.predatorConfidence}
                onChange={(e) => {
                  onSelectPreset(null);
                  onChangeParams({ predatorConfidence: parseFloat(e.target.value) });
                }}
              />
            </label>
            <label
              className="sr-micro-slider"
              title="Apostate Drive (ρ): >42% turns a shunned POMO dissenter into a hunting Apostate counter-predator"
            >
              <span className="sr-micro-slider-head">
                <span>Apost.</span>
                <strong>{Math.round(params.apostateDrive * 100)}%</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={params.apostateDrive}
                onChange={(e) => {
                  onSelectPreset(null);
                  onChangeParams({ apostateDrive: parseFloat(e.target.value) });
                }}
              />
            </label>
          </div>
        </div>
      </div>

      <div className="sr-color-strip" aria-label="Unified color semantics">
        <div className="sr-color-strip-row">
          <span className="dot hue-wheel" />
          <span>
            <strong>360° Hue</strong> = 2D stance (core <em>b</em>, rim <em>s</em>)
          </span>
        </div>
        <div className="sr-color-strip-row">
          <span className="dot amber" />
          <span>
            <strong>Gold</strong> Apex/Convert · <strong style={{ color: "#d8b4fe" }}>Violet</strong> PIMO ·{" "}
            <strong style={{ color: "#f8fafc" }}>◆</strong> Influence
          </span>
        </div>
      </div>
    </div>
  );
}
