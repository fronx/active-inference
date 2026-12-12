import { useState, type RefObject } from "react";
import type { FieldAgent, FieldParams, FieldSnapshot } from "../engine/fieldEngine";
import type { FieldTransitionRequest } from "./LearnPanel";
import { ExplainButton, MarkedSlider } from "./ActiveInferenceLoop";
import { EXPLAINER_ATTR, SlotExplainerPanel, type ExplainKey } from "./SlotExplainer";
import { AIF_ROLES } from "./mathRoles";

interface Props {
  params: FieldParams;
  activePreset: string | null;
  anchorRef?: RefObject<HTMLDivElement | null>;
  onSelectPreset: (id: string | null) => void;
  onChangeParams: (patch: Partial<FieldParams>, reset?: boolean) => void;
  onTransitionTo: (req: FieldTransitionRequest) => void;
  onNoteForm?: (formId: string) => void;
  /** Live data for the "How it works" panels */
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W?: Float64Array;
  onTryScenario?: (key: ExplainKey) => void;
}

/** A plain on/off switch row: label and short description on the left, switch on the right */
function SwitchRow({
  label,
  hint,
  on,
  onToggle,
  explain,
}: {
  label: string;
  hint: string;
  on: boolean;
  onToggle: () => void;
  explain?: { open: boolean; onClick: (from: HTMLElement) => void };
}) {
  return (
    <div className="sr-switch-row">
      <span className="sr-switch-copy">
        <strong>
          {label}
          {explain && <ExplainButton open={explain.open} onClick={explain.onClick} />}
        </strong>
        <span>{hint}</span>
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        aria-label={label}
        className={`sr-switch${on ? " on" : ""}`}
        onClick={onToggle}
      >
        <span className="sr-switch-knob" />
      </button>
    </div>
  );
}

/** Small heading for one stage of the loop, in that stage's colour */
function StageHead({ role, children }: { role: keyof typeof AIF_ROLES; children: string }) {
  return (
    <div className="sr-flat-stage" style={{ color: AIF_ROLES[role].color }}>
      {children}
    </div>
  );
}

/**
 * Flat view: every control side by side, grouped by the loop stage it acts on
 * (World → Sensation → Model → Action), using the same slider as the Model view.
 */
export function LabSidebar({
  params,
  activePreset,
  anchorRef,
  onSelectPreset,
  onChangeParams,
  onTransitionTo,
  onNoteForm,
  agent,
  snapshot,
  W,
  onTryScenario,
}: Props) {
  const [explain, setExplain] = useState<ExplainKey | null>(null);
  const [explainAnchor, setExplainAnchor] = useState<HTMLElement | null>(null);
  /** Props that give a control its "?" button, opening its panel beside the slider */
  const explainProps = (key: ExplainKey) => ({
    explainOpen: explain === key,
    onExplain: (from: HTMLElement) => {
      setExplainAnchor(from.closest<HTMLElement>(".sr-marked-slider, .sr-switch-row"));
      setExplain((cur) => (cur === key ? null : key));
    },
  });

  /** Any manual change leaves the chosen starting point */
  const set = (patch: Partial<FieldParams>) => {
    onSelectPreset(null);
    onChangeParams(patch);
  };

  const triggerPreset = (req: FieldTransitionRequest) => {
    onNoteForm?.(req.id);
    onTransitionTo(req);
  };

  return (
    <div className="sr-lab-converged" {...{ [EXPLAINER_ATTR]: "" }}>
      {!params.enableAif && (
        <div className="sr-slot-bypass-banner">
          <span>Loop is off · agents are drifting randomly</span>
          <button
            type="button"
            className="sr-slot-bypass-on"
            onClick={() => onChangeParams({ enableAif: true })}
          >
            Turn on
          </button>
        </div>
      )}
      <div ref={anchorRef} className="sr-lab-preset-block">
        <div className="sr-chip-group-label">Start from</div>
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
                  apostateDrive: 0,
                  beaconActive: true,
                  beaconMode: "predator",
                  beaconX: 0.28,
                  beaconY: 0.04,
                  beaconRadius: 0.23,
                },
                duration: 1,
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
                  apostateDrive: 0,
                  beaconActive: false,
                },
                duration: 1,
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
                  apostateDrive: 0,
                  beaconActive: false,
                },
                duration: 1,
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
                  apostateDrive: 0,
                  beaconActive: false,
                },
                duration: 1,
              })
            }
          >
            Pyramid
          </button>
          <button
            type="button"
            className={`sr-chip${activePreset === "cult" ? " active" : ""}`}
            onClick={() =>
              triggerPreset({
                id: "cult",
                label: "High-Control Cult",
                target: {
                  certaintyFeedback: 0.94,
                  bmsSelectivity: 0.68,
                  binaryPrior: 0.44,
                  conformityCost: 0.92,
                  realityExposure: 0.46,
                  apostateDrive: 0.70,
                  beaconActive: false,
                },
                duration: 2.2,
              })
            }
          >
            Cult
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
                  apostateDrive: 0,
                  beaconActive: false,
                },
                duration: 1,
              })
            }
          >
            Flat
          </button>
        </div>
      </div>


      <div className="sr-controls-scroll sr-lab-sliders">
        <StageHead role="world">World</StageHead>
        <MarkedSlider
          label="Contact with outside reality"
          {...explainProps("exposure")}
          value={params.realityExposure}
          left="Sheltered"
          right="Fully exposed"
          onChange={(v) => set({ realityExposure: v })}
        />

        <StageHead role="sense">Sensation</StageHead>
        <MarkedSlider
          label="Sensitivity to disagreement"
          {...explainProps("intolerance")}
          value={params.bmsSelectivity}
          left="Thick-skinned"
          right="Thin-skinned"
          onChange={(v) => set({ bmsSelectivity: v })}
        />
        <MarkedSlider
          label="Trust in confident people"
          {...explainProps("certainty")}
          value={params.certaintyFeedback}
          left="Everyone equal"
          right="Follow the most certain"
          onChange={(v) => set({ certaintyFeedback: v })}
        />

        <StageHead role="internal">Model</StageHead>
        <MarkedSlider
          label="Black-and-white thinking"
          {...explainProps("binary")}
          value={params.binaryPrior}
          left="Nuanced"
          right="Black or white"
          onChange={(v) => set({ binaryPrior: v })}
        />

        <StageHead role="active">Action</StageHead>
        <MarkedSlider
          label="Pressure to fit in"
          {...explainProps("mask")}
          value={params.conformityCost}
          left="Say what you think"
          right="Hide behind a mask"
          onChange={(v) => set({ conformityCost: v })}
        />
        <MarkedSlider
          label="Outcast backlash"
          value={params.apostateDrive}
          left="Outcasts drift off"
          right="Outcasts turn hostile"
          onChange={(v) => set({ apostateDrive: v })}
        />
        <SwitchRow
          label="Think ahead"
          hint="Plan a few moves ahead instead of only reacting"
          on={params.enablePlanning}
          onToggle={() => onChangeParams({ enablePlanning: !params.enablePlanning })}
          explain={{
            open: explain === "planner",
            onClick: explainProps("planner").onExplain,
          }}
        />

        <p className="sr-flat-note">
          Each agent's colour shows its view: the centre is what it believes, the rim what it says.
        </p>
      </div>
      {explain && (
        <SlotExplainerPanel
          key={explain}
          which={explain}
          anchor={explainAnchor}
          params={params}
          agent={agent}
          snapshot={snapshot}
          W={W}
          onTry={onTryScenario}
          onClose={() => setExplain(null)}
          gap={30}
        />
      )}
    </div>
  );
}
