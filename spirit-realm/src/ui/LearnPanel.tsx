import { useCallback, useRef, useState, type ReactNode } from "react";
import { EXPLAINER_ATTR } from "./ExplainerPanel.js";
import { ComposableLoop, type ComposableLoopProps } from "./ComposableLoop.js";
import { PresetChipBar } from "./Controls.js";
import type { AifRole, LoopSlotId, RealmPresetChip } from "./realmTypes.js";

export interface LearnPanelProps {
  stepIdx: number;
  onSelectStepIdx: (idx: number) => void;
  presets: readonly RealmPresetChip[];
  activePreset: string | null;
  onSelectPreset: (id: string) => void;
  loopEnabled: boolean;
  onToggleLoop: (enabled: boolean) => void;
  onResetModel: () => void;
  modelTitle?: string;
  modelSummary?: string;
  renderFlatControls: () => ReactNode;
  loopProps: Omit<
    ComposableLoopProps,
    "selectedSlot" | "onSelectSlot" | "activeRole" | "onHoverRole" | "loopEnabled" | "onToggleLoop"
  >;
  renderSlotDetail?: (slot: LoopSlotId | null) => ReactNode;
  explainerOverlay?: ReactNode;
}

export function LearnPanel({
  stepIdx,
  onSelectStepIdx,
  presets,
  activePreset,
  onSelectPreset,
  loopEnabled,
  onToggleLoop,
  onResetModel,
  modelTitle = "The Active Inference Loop",
  modelSummary = "Every agent runs the same closed loop — four interfaces wired around one variational Free Energy engine. Click any box to trace or tune it.",
  renderFlatControls,
  loopProps,
  renderSlotDetail,
  explainerOverlay,
}: LearnPanelProps) {
  const isFlat = stepIdx === 0;
  const [selectedSlot, setSelectedSlot] = useState<LoopSlotId | null>(null);
  const [activeRole, setActiveRole] = useState<AifRole | null>(null);
  const [showLoop, setShowLoop] = useState(true);
  const loopCardRef = useRef<HTMLElement | null>(null);

  const enterMode = useCallback(
    (idx: number) => {
      setSelectedSlot(null);
      setActiveRole(null);
      setShowLoop(idx === 1);
      onSelectStepIdx(idx);
    },
    [onSelectStepIdx],
  );

  return (
    <aside className={`sr-sidebar sr-learn-panel${isFlat ? "" : " math-wide"}`}>
      <div className="sr-view-row">
        <div className="sr-view-switch" role="tablist" aria-label="View">
          <button
            type="button"
            role="tab"
            aria-selected={isFlat}
            className={isFlat ? "active" : ""}
            onClick={() => enterMode(0)}
            title="All sliders side by side"
          >
            <svg className="sr-view-icon" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M2 4h12M2 8h12M2 12h12" />
              <circle cx="5" cy="4" r="1.6" />
              <circle cx="10.5" cy="8" r="1.6" />
              <circle cx="7" cy="12" r="1.6" />
            </svg>
            Flat
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={!isFlat}
            className={!isFlat ? "active" : ""}
            onClick={() => enterMode(1)}
            title="The active inference loop, with explanations"
          >
            <svg className="sr-view-icon model" viewBox="0 0 16 16" aria-hidden="true">
              <circle cx="8" cy="8" r="5" />
              <rect x="6.2" y="1.2" width="3.6" height="3.6" rx="1" className="hub" />
              <rect x="11.2" y="6.2" width="3.6" height="3.6" rx="1" />
              <rect x="6.2" y="11.2" width="3.6" height="3.6" rx="1" />
              <rect x="1.2" y="6.2" width="3.6" height="3.6" rx="1" />
            </svg>
            Model
          </button>
        </div>
      </div>

      {isFlat ? (
        <div className="sr-lab-converged" {...{ [EXPLAINER_ATTR]: "" }}>
          {!loopEnabled && (
            <div className="sr-slot-bypass-banner">
              <span>Loop is off · agents are drifting freely</span>
              <button
                type="button"
                className="sr-slot-bypass-on"
                onClick={() => onToggleLoop(true)}
              >
                Turn on
              </button>
            </div>
          )}

          <PresetChipBar chips={presets} activeId={activePreset} onSelect={onSelectPreset} />

          <div className="sr-controls-scroll sr-lab-sliders">{renderFlatControls()}</div>
          {explainerOverlay}
        </div>
      ) : (
        <div
          className={`sr-controls-scroll sr-essay-body sr-math-scroll${selectedSlot ? " has-loop-popover" : ""}`}
          {...{ [EXPLAINER_ATTR]: "" }}
        >
          <div className="sr-essay-head">
            <div className="sr-essay-head-row">
              <h3>{modelTitle}</h3>
              <button
                type="button"
                className="sr-lesson-reset-btn"
                onClick={onResetModel}
                title="Restore a clean showcase setup"
              >
                ↺ Reset
              </button>
            </div>
            <p className="sr-essay-prose">{modelSummary}</p>
          </div>

          <section
            ref={loopCardRef}
            className={`sr-depth-section loop-section${showLoop ? " open" : ""}${!loopEnabled ? " aif-off-head" : ""}`}
          >
            <button
              type="button"
              className="sr-depth-head"
              onClick={() => {
                const next = !showLoop;
                setShowLoop(next);
                if (!next) setSelectedSlot(null);
                if (next) {
                  window.requestAnimationFrame(() =>
                    loopCardRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }),
                  );
                }
              }}
              aria-expanded={showLoop}
            >
              <span>Composable Active Inference Loop</span>
              <span>{showLoop ? "▾" : "▸"}</span>
            </button>
            {showLoop && (
              <div className="sr-depth-body">
                <ComposableLoop
                  {...loopProps}
                  loopEnabled={loopEnabled}
                  onToggleLoop={onToggleLoop}
                  selectedSlot={selectedSlot}
                  onSelectSlot={setSelectedSlot}
                  activeRole={activeRole}
                  onHoverRole={setActiveRole}
                  compactHeader
                  large
                />
              </div>
            )}
          </section>

          {renderSlotDetail?.(selectedSlot)}
          {explainerOverlay}
        </div>
      )}
    </aside>
  );
}
