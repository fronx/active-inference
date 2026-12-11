import { useCallback, useRef, useState } from "react";
import {
  clamp,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import {
  ActiveInferenceLoop,
  type LoopChapterFocus,
  type LoopSlotId,
} from "./ActiveInferenceLoop";
import type { GlideViewState } from "./GlideProgressBar";
import { LabSidebar } from "./LabSidebar";
import { FullMathSheetModal, MasterSystemCard } from "./MasterSystemCard";
import { LOOP_SCENARIOS } from "./loopScenarios";
import type { ExplainKey } from "./SlotExplainer";
import type { AifRole } from "./mathRoles";

export interface FieldTransitionRequest {
  id: string;
  label: string;
  target: Partial<FieldParams>;
  trackBeacon?: "edgeLeaf" | "apex";
  duration?: number;
}

interface Props {
  stepIdx: number;
  onSelectStepIdx: (idx: number) => void;
  params: FieldParams;
  snapshot: FieldSnapshot;
  W: Float64Array;
  selectedId: number | null;
  activePreset: string | null;
  onSelectPreset: (id: string | null) => void;
  glideView: GlideViewState | null;
  onGlideScrubStart: () => void;
  onGlideScrub: (progress: number) => void;
  onGlideScrubEnd: () => void;
  onGlideToggleHold: () => void;
  onGlideReplay: () => void;
  onSelectAgent: (id: number | null) => void;
  onTransitionTo: (req: FieldTransitionRequest) => void;
  onChangeParams: (patch: Partial<FieldParams>, reset?: boolean) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onResetLesson: (
    patch: Partial<FieldParams>,
    warmupSec?: number,
    afterEvent?: FieldEventKind,
  ) => void;
}

interface LessonResetSpec {
  params: Partial<FieldParams>;
  warmupSec?: number;
  afterEvent?: FieldEventKind;
}

const LESSON_RESETS: Record<string, LessonResetSpec> = {
  lab: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.18,
      binaryPrior: 0,
      conformityCost: 0.16,
      realityExposure: 0.18,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.28,
      beaconY: 0.04,
      beaconRadius: 0.23,
    },
  },
  loop: {
    params: {
      certaintyFeedback: 0.35,
      bmsSelectivity: 0.26,
      binaryPrior: 0,
      conformityCost: 0.32,
      realityExposure: 0.42,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 2.0,
  },
};

interface ChapterMeta {
  id: "lab" | LoopChapterFocus;
  num: string;
  shortTab: string;
  badgeKind: "pure" | "seam" | "lens";
  badge: string;
  title: string;
  toolkitSummary: string;
  loopCaption: string;
}

const CHAPTERS: ChapterMeta[] = [
  {
    id: "lab",
    num: "Lab",
    shortTab: "Lab",
    badgeKind: "pure",
    badge: "Interactive Lab",
    title: "Spirit Lab",
    toolkitSummary:
      "Play with all continuous laws, preset glides, events & influences for 24 identical agents.",
    loopCaption: "Full loop",
  },
  {
    id: "loop",
    num: "01",
    shortTab: "01",
    badgeKind: "pure",
    badge: "Architecture · One Loop",
    title: "The Active Inference Loop",
    toolkitSummary:
      "Every agent runs the same closed loop — four pluggable interfaces wired around one Free Energy engine. Click any box below to see and tune what is plugged into it.",
    loopCaption: "Whole cycle: η → o → μ → a → η",
  },
];

/**
 * Unified Left Sidebar with 3-Layer Progressive Depth in Math Tour:
 *   Layer 1 (Top, always visible)  : High-level Toolkit Controls, Dials & Interactive Curves
 *   Layer 2 (Middle, expandable)   : Under the Hood — Live Active Inference Loop (η → o → μ → a → η)
 *   Layer 3 (Bottom, opt-in)       : The Math — Words / Symbols / Numbers + Full Math Sheet poster
 */
export function LearnPanel({
  stepIdx,
  onSelectStepIdx,
  params,
  snapshot,
  W,
  selectedId,
  activePreset,
  onSelectPreset,
  glideView,
  onGlideScrubStart,
  onGlideScrub,
  onGlideScrubEnd,
  onGlideToggleHold,
  onGlideReplay,
  onSelectAgent,
  onTransitionTo,
  onChangeParams,
  onTriggerEvent,
  onResetLesson,
}: Props) {
  const safeStepIdx = clamp(stepIdx, 0, CHAPTERS.length - 1);
  const [activeRole, setActiveRole] = useState<AifRole | null>(null);
  const [selectedSlot, setSelectedSlot] = useState<LoopSlotId | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [showLoop, setShowLoop] = useState(true);
  const [showMath, setShowMath] = useState(false);
  const loopCardRef = useRef<HTMLElement | null>(null);
  const mathCardRef = useRef<HTMLElement | null>(null);

  const chapter = CHAPTERS[safeStepIdx];
  const isLab = safeStepIdx === 0;
  const m = snapshot.metrics;

  const focalAgent = (() => {
    if (selectedId !== null && snapshot.agents[selectedId]?.alive) {
      return snapshot.agents[selectedId];
    }
    if (m.apexId >= 0 && snapshot.agents[m.apexId]?.alive) {
      return snapshot.agents[m.apexId];
    }
    const alive = snapshot.agents.filter((a) => a.alive);
    return alive[0] ?? snapshot.agents[0];
  })();

  const enterChapter = useCallback(
    (nextIdx: number) => {
      const clamped = Math.max(0, Math.min(CHAPTERS.length - 1, nextIdx));
      setActiveRole(null);
      setSelectedSlot(null);
      setShowLoop(clamped === 1);
      setShowMath(false);
      onSelectStepIdx(clamped);
    },
    [onSelectStepIdx],
  );

  // "Try it" scenarios from the loop's How-it-works panels (formerly chapters 02–06)
  const runScenario = useCallback(
    (key: ExplainKey) => {
      const sc = LOOP_SCENARIOS[key];
      if (sc.clearSelection) onSelectAgent(null);
      if (sc.patch) onChangeParams(sc.patch);
      onTransitionTo(sc.request);
      if (sc.afterEvent) {
        const ev = sc.afterEvent;
        window.setTimeout(() => onTriggerEvent(ev), (sc.request.duration ?? 2) * 1000);
      }
    },
    [onChangeParams, onSelectAgent, onTransitionTo, onTriggerEvent],
  );

  const handleResetCurrentChapter = () => {
    const spec = LESSON_RESETS[chapter.id];
    if (spec) {
      onResetLesson(spec.params, spec.warmupSec ?? 0, spec.afterEvent);
    }
  };

  const loopFocus: LoopChapterFocus = "loop";
  const aifOff = !params.enableAif;

  return (
    <>
      <aside className={`sr-sidebar sr-learn-panel${isLab ? "" : " math-wide"}`}>
        {/* One page, two views of the same model: every slider flat, or the loop with explanations */}
        <div className="sr-view-row">
          <div className="sr-view-switch" role="tablist" aria-label="View">
            <button
              type="button"
              role="tab"
              aria-selected={isLab}
              className={isLab ? "active" : ""}
              onClick={() => enterChapter(0)}
              title="All sliders side by side"
            >
              Flat
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={!isLab}
              className={!isLab ? "active" : ""}
              onClick={() => enterChapter(1)}
              title="The active inference loop, with explanations"
            >
              Model
            </button>
          </div>
          {isLab && <span className="sr-regime-badge">{m.regimeLabel}</span>}
          <button
            type="button"
            className="sr-lesson-tip-btn"
            onClick={() => setSheetOpen(true)}
            title="Open the full math sheet: the whole loop and its equations"
          >
            ⤢ Math sheet
          </button>
        </div>

        {isLab ? (
          <LabSidebar
            params={params}
            activePreset={activePreset}
            glideView={glideView}
            onGlideScrubStart={onGlideScrubStart}
            onGlideScrub={onGlideScrub}
            onGlideScrubEnd={onGlideScrubEnd}
            onGlideToggleHold={onGlideToggleHold}
            onGlideReplay={onGlideReplay}
            onSelectPreset={onSelectPreset}
            onChangeParams={onChangeParams}
            onTransitionTo={onTransitionTo}
          />
        ) : (
          <>
            <div className={`sr-controls-scroll sr-essay-body sr-math-scroll${selectedSlot ? " has-loop-popover" : ""}`}>
              {/* Chapter Header — Toolkit First */}
              <div className="sr-essay-head">
                <div className="sr-essay-head-row">
                  <span className={`sr-seam-badge ${chapter.badgeKind}`}>{chapter.badge}</span>
                  <button
                    type="button"
                    className="sr-lesson-reset-btn"
                    onClick={handleResetCurrentChapter}
                    title={`Restore a clean showcase setup for Chapter ${chapter.num}`}
                  >
                    ↺ Reset
                  </button>
                </div>
                <h3>{chapter.title}</h3>
                <p className="sr-essay-prose">{chapter.toolkitSummary}</p>
              </div>

              {/* ============================================================
                  LAYER 2 (FLAT HAIRLINE SECTION): COMPOSABLE LOOP OVERLAY
                 ============================================================ */}
              <section
                ref={loopCardRef}
                className={`sr-depth-section loop-section${showLoop ? " open" : ""}${aifOff ? " aif-off-head" : ""}`}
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
                        loopCardRef.current?.scrollIntoView({
                          behavior: "smooth",
                          block: "nearest",
                        }),
                      );
                    }
                  }}
                  aria-expanded={showLoop}
                >
                  <span className="sr-depth-title">Composable Loop</span>
                  <span className="sr-depth-meta">
                    {aifOff
                      ? "Loop OFF · inactive"
                      : showLoop
                        ? "Click any box ▾ to open"
                        : chapter.loopCaption}
                  </span>
                  <span className="sr-depth-caret">{showLoop ? "▾" : "▸"}</span>
                </button>
                {showLoop && (
                  <div className="sr-depth-body">
                    <ActiveInferenceLoop
                      focus={loopFocus}
                      agent={focalAgent}
                      params={params}
                      activeRole={activeRole}
                      selectedSlot={selectedSlot}
                      onHoverRole={setActiveRole}
                      onSelectSlot={(slot) => setSelectedSlot(slot)}
                      snapshot={snapshot}
                      onChangeParams={(patch) => onChangeParams(patch, false)}
                      W={W}
                      onTryScenario={runScenario}
                      compactHeader
                    />
                  </div>
                )}
              </section>

              {/* ============================================================
                  LAYER 3 (FLAT HAIRLINE SECTION): THE MATH + FULL SHEET
                 ============================================================ */}
              <section
                ref={mathCardRef}
                className={`sr-depth-section math${showMath ? " open" : ""}${aifOff ? " aif-off-section" : ""}`}
              >
                <div className="sr-depth-head-row">
                  <button
                    type="button"
                    className="sr-depth-head"
                    onClick={() => {
                      const next = !showMath;
                      setShowMath(next);
                      if (next) {
                        window.requestAnimationFrame(() =>
                          mathCardRef.current?.scrollIntoView({
                            behavior: "smooth",
                            block: "nearest",
                          }),
                        );
                      }
                    }}
                    aria-expanded={showMath}
                  >
                    <span className="sr-depth-title">The Math</span>
                    <span className="sr-depth-meta">Words → Symbols → Numbers</span>
                    <span className="sr-depth-caret">{showMath ? "▾" : "▸"}</span>
                  </button>
                  <button
                    type="button"
                    className="sr-depth-sheet-btn"
                    onClick={() => setSheetOpen(true)}
                    title="Open large Full Math Sheet overlay for spacious reading"
                  >
                    ⤢ Full Sheet
                  </button>
                </div>
                {showMath && (
                  <div className="sr-depth-body">
                    <MasterSystemCard
                      key={chapter.id}
                      focus={loopFocus}
                      agent={focalAgent}
                      snapshot={snapshot}
                      params={params}
                      W={W}
                      activeRole={activeRole}
                      onHoverRole={setActiveRole}
                    />
                  </div>
                )}
              </section>
            </div>
          </>
        )}
      </aside>

      {/* Spacious Full-Screen 3Blue1Brown Study Sheet Overlay */}
      <FullMathSheetModal
        open={sheetOpen}
        focus={loopFocus}
        agent={focalAgent}
        snapshot={snapshot}
        params={params}
        W={W}
        onClose={() => setSheetOpen(false)}
      />
    </>
  );
}
