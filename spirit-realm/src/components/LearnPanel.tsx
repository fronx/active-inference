import { useCallback, useEffect, useRef, useState } from "react";
import {
  clamp,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import {
  ActiveInferenceLoop,
  LoopSlotInspector,
  type LoopChapterFocus,
  type LoopSlotId,
} from "./ActiveInferenceLoop";
import type { ViewProjection } from "./FieldCanvas";
import { GlideProgressBar, type GlideViewState } from "./GlideProgressBar";
import { LabSidebar } from "./LabSidebar";
import { FullMathSheetModal, MasterSystemCard } from "./MasterSystemCard";
import {
  BeliefCompass2DSvg,
  BmsSigmoidCliffSvg,
  EfePolicyBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
  PrecisionBellsSvg,
} from "./MathDiagrams";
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
  selectedCount: number;
  projection: ViewProjection;
  activePreset: string | null;
  onSelectPreset: (id: string | null) => void;
  glideView: GlideViewState | null;
  onGlideScrubStart: () => void;
  onGlideScrub: (progress: number) => void;
  onGlideScrubEnd: () => void;
  onGlideToggleHold: () => void;
  onGlideReplay: () => void;
  onSelectAgent: (id: number | null) => void;
  onPinBelief: (agentId: number | null, bx?: number, by?: number) => void;
  onChangeProjection: (p: ViewProjection) => void;
  onTransitionTo: (req: FieldTransitionRequest) => void;
  onChangeParams: (patch: Partial<FieldParams>, reset?: boolean) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onResetLesson: (
    patch: Partial<FieldParams>,
    warmupSec?: number,
    afterEvent?: FieldEventKind,
  ) => void;
  onResetFreshSeed: () => void;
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
  perception: {
    params: {
      certaintyFeedback: 0.84,
      bmsSelectivity: 0.32,
      binaryPrior: 0,
      conformityCost: 0.32,
      realityExposure: 0.66,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.0,
    afterEvent: "edge_leak",
  },
  action: {
    params: {
      certaintyFeedback: 0.90,
      bmsSelectivity: 0.36,
      binaryPrior: 0,
      conformityCost: 0.94,
      realityExposure: 0.72,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.2,
    afterEvent: "edge_leak",
  },
  blanket: {
    params: {
      certaintyFeedback: 0.02,
      bmsSelectivity: 0.86,
      binaryPrior: 0,
      conformityCost: 0.30,
      realityExposure: 0.08,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 1.5,
    afterEvent: "wedge",
  },
  precision: {
    params: {
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.82,
      realityExposure: 0.78,
      enableAif: true,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.6,
  },
  planning: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.18,
      binaryPrior: 0,
      conformityCost: 0.22,
      realityExposure: 0.22,
      enableAif: true,
      enablePlanning: true,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.34,
      beaconY: 0.02,
      beaconRadius: 0.23,
    },
    warmupSec: 1.2,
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
    badge: "Toolkit Architecture · One Loop",
    title: "How the Modeling Toolkit Works",
    toolkitSummary:
      "Every collective shape in Spirit Realm — Flocks, Plurality, Tribes, Pyramids, PIMO masks — comes from ONE Active Inference loop running identically inside all 24 agents. Turn the loop OFF to dissolve order into drift, then ON to watch it crystallize.",
    loopCaption: "Whole cycle: η → o → μ → a → η",
  },
  {
    id: "perception",
    num: "02",
    shortTab: "02",
    badgeKind: "pure",
    badge: "Lever 1 · Perception (o → μ)",
    title: "Competing Pulls: Reality vs. Peers",
    toolkitSummary:
      "Use World Precision to tune how strongly outside evidence bends a mind against its neighbors. When Reality and peers disagree, neither pull can reach zero — lifting the floor into persistent cognitive tension.",
    loopCaption: "Spotlight: Sensation o → Hidden Model μ",
  },
  {
    id: "action",
    num: "03",
    shortTab: "03",
    badgeKind: "pure",
    badge: "Lever 2 · Action (μ → a → η)",
    title: "Public Masks & Closing the Loop",
    toolkitSummary:
      "Give agents a second way out of tension: instead of changing their inner belief, they can adjust their public speech (spawning violet PIMO masks) or steer away in space. Because neighbors observe your speech, your action immediately feeds back into their senses.",
    loopCaption: "Spotlight: Hidden μ → Action a → World η",
  },
  {
    id: "blanket",
    num: "04",
    shortTab: "04",
    badgeKind: "seam",
    badge: "Lever 3 · Blanket Gate (Wᵢⱼ)",
    title: "Boundary Pruning: Plurality vs. Tribes",
    toolkitSummary:
      "Control who stays inside an agent’s social boundary. Raising Intolerance turns mild disagreement into severed trust (2D Plurality); adding the explicit Binary Worldview collapses 360° diversity onto a single Us-vs-Them axis.",
    loopCaption: "Spotlight: Gate Wᵢⱼ on the Markov Blanket border",
  },
  {
    id: "precision",
    num: "05",
    shortTab: "05",
    badgeKind: "seam",
    badge: "Lever 4 · Precision & Hierarchy",
    title: "How Self-Made Pyramids & Coups Emerge",
    toolkitSummary:
      "Symmetric disagreement stays flat. Turn up Trust in Certainty so uncertain outer agents defer to confident sheltered cores — and a random interior individual crowns itself Apex. Expose that Apex to Reality and watch a permanent coup.",
    loopCaption: "Spotlight: Hidden variance σ² → Gate Wᵢⱼ",
  },
  {
    id: "planning",
    num: "06",
    shortTab: "06",
    badgeKind: "lens",
    badge: "Lever 5 · Planning & Composer",
    title: "Looking Ahead G(π) & Full Toolkit",
    toolkitSummary:
      "Switch from reactive reflex (−∇F) to 5-step imagined rollouts G(π) so agents anticipate threats and trade risk against curiosity. Below, toggle every brick of the modeling toolkit on or off live.",
    loopCaption: "Spotlight: Future policy G(π) over the loop",
  },
];

function LessonSlider({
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
    <div className="sr-slider sr-lesson-slider">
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
  selectedCount,
  projection,
  activePreset,
  onSelectPreset,
  glideView,
  onGlideScrubStart,
  onGlideScrub,
  onGlideScrubEnd,
  onGlideToggleHold,
  onGlideReplay,
  onSelectAgent,
  onPinBelief,
  onChangeProjection,
  onTransitionTo,
  onChangeParams,
  onTriggerEvent,
  onResetLesson,
  onResetFreshSeed,
}: Props) {
  const safeStepIdx = clamp(stepIdx, 0, CHAPTERS.length - 1);
  const [activeRole, setActiveRole] = useState<AifRole | null>(null);
  const [selectedSlot, setSelectedSlot] = useState<LoopSlotId | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [showLoop, setShowLoop] = useState(true);
  const [showMath, setShowMath] = useState(false);
  const [bowlMode, setBowlMode] = useState<"single" | "competing">("competing");
  const [blanketPlot, setBlanketPlot] = useState<"cliff" | "plane">("cliff");
  const prevStepIdxRef = useRef<number>(safeStepIdx);
  const loopCardRef = useRef<HTMLElement | null>(null);
  const mathCardRef = useRef<HTMLElement | null>(null);

  const chapter = CHAPTERS[safeStepIdx];
  const isLab = safeStepIdx === 0;
  const m = snapshot.metrics;

  const focalAgent = (() => {
    if (selectedId !== null && snapshot.agents[selectedId]?.alive) {
      return snapshot.agents[selectedId];
    }
    const alive = snapshot.agents.filter((a) => a.alive);
    if (chapter.id === "action" || chapter.id === "perception") {
      return (
        [...alive].sort(
          (a, b) => b.maskGap * 3 + b.piExt * 0.25 - (a.maskGap * 3 + a.piExt * 0.25),
        )[0] ?? snapshot.agents[0]
      );
    }
    if (chapter.id === "precision" && m.apexId >= 0 && snapshot.agents[m.apexId]?.alive) {
      return snapshot.agents[m.apexId];
    }
    return alive[0] ?? snapshot.agents[0];
  })();

  const enterChapter = useCallback(
    (nextIdx: number) => {
      const clamped = Math.max(0, Math.min(CHAPTERS.length - 1, nextIdx));
      setActiveRole(null);
      setSelectedSlot(null);
      // On Ch. 01 (Architecture), show the Loop open right under the ON/OFF lever;
      // on Ch. 02–06 keep Layer 1 sliders & diagrams clean at the top and Layer 2/3 opt-in!
      setShowLoop(clamped === 1);
      setShowMath(false);
      onSelectStepIdx(clamped);
    },
    [onSelectStepIdx],
  );

  // Smoothly glide into each chapter's showcase regime (zero reset!)
  useEffect(() => {
    if (prevStepIdxRef.current === safeStepIdx) return;
    prevStepIdxRef.current = safeStepIdx;
    const next = CHAPTERS[safeStepIdx];
    if (!next || next.id === "lab") return;

    if (next.id === "loop") {
      onTransitionTo({
        id: "ch-loop",
        label: "Ch. 01: Active Inference Loop",
        target: {
          certaintyFeedback: 0.35,
          bmsSelectivity: 0.26,
          binaryPrior: 0,
          conformityCost: 0.32,
          realityExposure: 0.42,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: false,
        },
        duration: 1.8,
      });
    } else if (next.id === "perception") {
      onTransitionTo({
        id: "ch-perception",
        label: "Ch. 02: Perception (o → μ)",
        target: {
          certaintyFeedback: 0.84,
          bmsSelectivity: 0.32,
          binaryPrior: 0,
          conformityCost: 0.32,
          realityExposure: 0.66,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.145,
        },
        trackBeacon: "edgeLeaf",
        duration: 2.1,
      });
    } else if (next.id === "action") {
      onTransitionTo({
        id: "ch-action",
        label: "Ch. 03: Action & Masks (μ → a)",
        target: {
          certaintyFeedback: 0.90,
          bmsSelectivity: 0.36,
          binaryPrior: 0,
          conformityCost: 0.94,
          realityExposure: 0.72,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.135,
        },
        trackBeacon: "edgeLeaf",
        duration: 2.1,
      });
    } else if (next.id === "blanket") {
      onSelectAgent(null);
      onTransitionTo({
        id: "ch-blanket",
        label: "Ch. 04: Blanket Gate W_ij",
        target: {
          certaintyFeedback: 0.02,
          bmsSelectivity: 0.86,
          binaryPrior: 0,
          conformityCost: 0.30,
          realityExposure: 0.08,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: false,
        },
        duration: 2.1,
      });
    } else if (next.id === "precision") {
      onSelectAgent(null);
      onTransitionTo({
        id: "ch-precision",
        label: "Ch. 05: Precision & Pyramids",
        target: {
          certaintyFeedback: 0.92,
          bmsSelectivity: 0.34,
          binaryPrior: 0,
          conformityCost: 0.82,
          realityExposure: 0.78,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: false,
        },
        duration: 2.3,
      });
    } else if (next.id === "planning") {
      onChangeParams({ enablePlanning: true });
      onTransitionTo({
        id: "ch-planning",
        label: "Ch. 06: Multi-Step G(π)",
        target: {
          certaintyFeedback: 0,
          bmsSelectivity: 0.18,
          binaryPrior: 0,
          conformityCost: 0.22,
          realityExposure: 0.22,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: true,
          beaconMode: "predator",
          beaconX: 0.34,
          beaconY: 0.02,
          beaconRadius: 0.23,
        },
        duration: 2.0,
      });
    }
  }, [safeStepIdx, onChangeParams, onSelectAgent, onTransitionTo]);

  const handleResetCurrentChapter = () => {
    const spec = LESSON_RESETS[chapter.id];
    if (spec) {
      onResetLesson(spec.params, spec.warmupSec ?? 0, spec.afterEvent);
    }
  };

  const bmsOn = params.bmsSelectivity > 0.62;
  const binaryOn = params.binaryPrior > 0.45;
  const maskOn = params.conformityCost > 0.65;
  const deferralOn = params.certaintyFeedback > 0.45;
  const recipOn = params.predatorSusceptibility > 0.35 || params.apostateDrive > 0.35;
  const nextProj: ViewProjection =
    projection === "space" ? "belief" : projection === "belief" ? "tree" : "space";

  const loopFocus: LoopChapterFocus = chapter.id === "lab" ? "loop" : chapter.id;

  return (
    <>
      <aside className={`sr-sidebar sr-learn-panel${isLab ? "" : " math-wide"}`}>
        {isLab ? (
          <>
            <div className="sr-sidebar-top-row">
              <h2 className="sr-chapter-title">Spirit Lab</h2>
              <div className="sr-lab-head-right">
                <button
                  type="button"
                  className="sr-lesson-tip-btn"
                  onClick={() => setSheetOpen(true)}
                  title="Open spacious Full Math Sheet poster showing the complete Active Inference loop and 4 equations"
                >
                  ⤢ Math Sheet
                </button>
                <span className="sr-regime-badge">{m.regimeLabel}</span>
              </div>
            </div>

            <div
              className="sr-chapter-pips"
              role="tablist"
              aria-label="Spirit Lab & Active Inference Toolkit Tour"
              style={{ marginTop: 7 }}
            >
              {CHAPTERS.map((item, idx) => {
                const isLabPip = idx === 0;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="tab"
                    aria-selected={idx === safeStepIdx}
                    className={`sr-pip${isLabPip ? " lab-pip" : ""}${idx === safeStepIdx ? " active" : ""}`}
                    onClick={() => enterChapter(idx)}
                    title={`${item.num} · ${item.title}`}
                  >
                    {item.shortTab}
                  </button>
                );
              })}
            </div>
          </>
        ) : (
          <div className="sr-tour-nav-strip">
            <div
              className="sr-chapter-pips sr-tour-pips"
              role="tablist"
              aria-label="Spirit Lab & Active Inference Toolkit Tour"
            >
              {CHAPTERS.map((item, idx) => {
                const isLabPip = idx === 0;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="tab"
                    aria-selected={idx === safeStepIdx}
                    className={`sr-pip${isLabPip ? " lab-pip" : ""}${idx === safeStepIdx ? " active" : ""}`}
                    onClick={() => enterChapter(idx)}
                    title={`${item.num} · ${item.title}`}
                  >
                    {item.shortTab}
                  </button>
                );
              })}
            </div>
            <div className="sr-tour-nav-actions">
              <button
                type="button"
                className="sr-tour-step-btn"
                onClick={() => enterChapter(safeStepIdx - 1)}
                title={safeStepIdx === 1 ? "Back to Spirit Lab" : "Previous chapter"}
                aria-label="Previous chapter"
              >
                ‹
              </button>
              <button
                type="button"
                className="sr-tour-step-btn"
                onClick={() => enterChapter(safeStepIdx < CHAPTERS.length - 1 ? safeStepIdx + 1 : 0)}
                title={safeStepIdx < CHAPTERS.length - 1 ? "Next chapter" : "Open Spirit Lab"}
                aria-label="Next chapter"
              >
                ›
              </button>
              <button
                type="button"
                className="sr-lesson-tip-btn"
                onClick={() => setSheetOpen(true)}
                title="Open full-screen poster showing the complete Active Inference loop and all 4 equations"
              >
                ⤢ Sheet
              </button>
            </div>
          </div>
        )}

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
            onTriggerEvent={onTriggerEvent}
          />
        ) : (
          <>
            <div className="sr-controls-scroll sr-essay-body sr-math-scroll">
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
                  LAYER 1 (TOP — ALWAYS VISIBLE): PLAY & MODELING LEVERS
                 ============================================================ */}
              <div className="sr-layer1-box">
                {/* CH 01: THE TOOLKIT ARCHITECTURE */}
                {chapter.id === "loop" && (
                  <>
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className={`sr-action-btn${!params.enableAif ? " primary" : ""}`}
                        onClick={() => onChangeParams({ enableAif: false })}
                      >
                        Loop OFF · Passive Drift
                      </button>
                      <button
                        type="button"
                        className={`sr-action-btn${params.enableAif ? " primary" : ""}`}
                        onClick={() => onChangeParams({ enableAif: true })}
                      >
                        Loop ON · Active Inference
                      </button>
                    </div>
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() =>
                          onTransitionTo({
                            id: "ch1-flock",
                            label: "Living Flock",
                            target: {
                              enableAif: true,
                              certaintyFeedback: 0,
                              bmsSelectivity: 0.18,
                              binaryPrior: 0,
                              conformityCost: 0.16,
                              realityExposure: 0.18,
                            },
                            duration: 1.8,
                          })
                        }
                      >
                        Flock
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() =>
                          onTransitionTo({
                            id: "ch1-plural",
                            label: "2D Plurality",
                            target: {
                              enableAif: true,
                              certaintyFeedback: 0.02,
                              bmsSelectivity: 0.88,
                              binaryPrior: 0,
                              conformityCost: 0.28,
                              realityExposure: 0.08,
                            },
                            duration: 1.8,
                          })
                        }
                      >
                        2D Plurality
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() =>
                          onTransitionTo({
                            id: "ch1-pyramid",
                            label: "Self-Made Pyramid",
                            target: {
                              enableAif: true,
                              certaintyFeedback: 0.92,
                              bmsSelectivity: 0.34,
                              binaryPrior: 0,
                              conformityCost: 0.82,
                              realityExposure: 0.78,
                            },
                            duration: 2.0,
                          })
                        }
                      >
                        Pyramid
                      </button>
                    </div>
                  </>
                )}

                {/* CH 02: PERCEPTION (REALITY VS PEERS) */}
                {chapter.id === "perception" && (
                  <>
                    <LessonSlider
                      label="World Precision (Reality Exposure)"
                      hint="Steepens the empirical bowl so outside evidence pulls harder against peers"
                      value={params.realityExposure}
                      onChange={(v) => onChangeParams({ realityExposure: v })}
                    />
                    <button
                      type="button"
                      className="sr-action-btn primary"
                      onClick={() => onTriggerEvent("edge_leak")}
                    >
                      ⚡ Drop Counter-Reality (Lift Energy Floor)
                    </button>
                    <div className="sr-sub-switch" role="group" aria-label="Free-energy bowl mode">
                      <button
                        type="button"
                        className={bowlMode === "single" ? "active" : ""}
                        onClick={() => setBowlMode("single")}
                      >
                        1 Pull · World Only
                      </button>
                      <button
                        type="button"
                        className={bowlMode === "competing" ? "active" : ""}
                        onClick={() => setBowlMode("competing")}
                      >
                        2 Pulls · World + Peers
                      </button>
                    </div>
                    <FreeEnergyBowlSvg
                      agent={focalAgent}
                      snapshot={snapshot}
                      W={W}
                      mode={bowlMode}
                      interactive
                      selectedCount={selectedCount}
                      onPinBelief={onPinBelief}
                      onFocusAgent={(id) => onSelectAgent(id)}
                    />
                  </>
                )}

                {/* CH 03: ACTION & MASKS */}
                {chapter.id === "action" && (
                  <>
                    <LessonSlider
                      label="Pressure to Fit In (Conformity Cost)"
                      hint="Low: honest speech (s ≈ b) · High: violet PIMO mask splits open (s ≠ b)"
                      value={params.conformityCost}
                      onChange={(v) => onChangeParams({ conformityCost: v })}
                    />
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => onChangeParams({ conformityCost: 0.10 })}
                      >
                        Honest (10%)
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn primary"
                        onClick={() => {
                          onChangeParams({ conformityCost: 0.94 });
                          onTriggerEvent("edge_leak");
                        }}
                      >
                        PIMO Mask (94%) + ⚡ Leak
                      </button>
                    </div>
                    <PerceptionVsActionSvg
                      agent={focalAgent}
                      snapshot={snapshot}
                      W={W}
                      interactive
                    />
                  </>
                )}

                {/* CH 04: BLANKET GATE & 2D VS BINARY */}
                {chapter.id === "blanket" && (
                  <>
                    <LessonSlider
                      label="Intolerance of Dissent"
                      hint="Sharpens the trust cliff so disagreeing peers fall outside the blanket"
                      value={params.bmsSelectivity}
                      onChange={(v) => onChangeParams({ bmsSelectivity: v })}
                    />
                    <LessonSlider
                      label="Binary Worldview (Either-Or)"
                      hint="0% = open 360° 2D Plurality · 100% = 1D Us-vs-Them tribes"
                      value={params.binaryPrior}
                      onChange={(v) => onChangeParams({ binaryPrior: v })}
                    />
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => {
                          setBlanketPlot("plane");
                          onChangeParams({ binaryPrior: 0, bmsSelectivity: 0.88 });
                          onTriggerEvent("wedge");
                        }}
                      >
                        2D Plurality (0%)
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => {
                          setBlanketPlot("plane");
                          onChangeParams({ binaryPrior: 1.0, bmsSelectivity: 0.86 });
                          onTriggerEvent("wedge");
                        }}
                      >
                        Binary (100%)
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn primary"
                        onClick={() => onTriggerEvent("wedge")}
                      >
                        ⚡ Shock
                      </button>
                    </div>
                    <div className="sr-sub-switch" role="group" aria-label="Blanket diagram view">
                      <button
                        type="button"
                        className={blanketPlot === "cliff" ? "active" : ""}
                        onClick={() => setBlanketPlot("cliff")}
                      >
                        Trust Cliff Curve
                      </button>
                      <button
                        type="button"
                        className={blanketPlot === "plane" ? "active" : ""}
                        onClick={() => setBlanketPlot("plane")}
                      >
                        2D Plane vs Binary
                      </button>
                    </div>
                    {blanketPlot === "cliff" ? (
                      <BmsSigmoidCliffSvg
                        agent={focalAgent}
                        snapshot={snapshot}
                        params={params}
                        W={W}
                        interactive
                      />
                    ) : (
                      <BeliefCompass2DSvg
                        snapshot={snapshot}
                        params={params}
                        focalId={selectedId}
                      />
                    )}
                  </>
                )}

                {/* CH 05: PRECISION & HIERARCHY */}
                {chapter.id === "precision" && (
                  <>
                    <LessonSlider
                      label="Trust in Certainty (α)"
                      hint="0% = flat symmetric equals · 92% = self-made multi-tier Pyramid"
                      value={params.certaintyFeedback}
                      onChange={(v) => onChangeParams({ certaintyFeedback: v })}
                    />
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => onTriggerEvent("prophet")}
                      >
                        ⚡ Prophet
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn primary"
                        onClick={() => onTriggerEvent("expose_apex")}
                      >
                        ⚡ Expose Apex (Coup!)
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={onResetFreshSeed}
                        title="Reshuffle initial seed to verify a different random agent becomes Apex"
                      >
                        New Seed
                      </button>
                    </div>
                    <PrecisionBellsSvg snapshot={snapshot} params={params} interactive />
                  </>
                )}

                {/* CH 06: PLANNING & SYSTEM COMPOSER */}
                {chapter.id === "planning" && (
                  <>
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className={`sr-action-btn${!params.enablePlanning ? " primary" : ""}`}
                        onClick={() => onChangeParams({ enablePlanning: false })}
                      >
                        Myopic Reflex (OFF)
                      </button>
                      <button
                        type="button"
                        className={`sr-action-btn${params.enablePlanning ? " primary" : ""}`}
                        onClick={() => onChangeParams({ enablePlanning: true })}
                      >
                        5-Step Planning G(π) (ON)
                      </button>
                    </div>
                    <div className="sr-inline-pair">
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => onTriggerEvent("predator_raid")}
                      >
                        ⚡ Predator Raid
                      </button>
                      <button
                        type="button"
                        className="sr-action-btn"
                        onClick={() => onTriggerEvent("edge_leak")}
                      >
                        ⚡ Reality Curiosity
                      </button>
                    </div>
                    {params.enablePlanning ? (
                      <EfePolicyBars agent={focalAgent} />
                    ) : (
                      <div className="sr-essay-tip">
                        <strong>Myopic Reflex:</strong> agents react only to immediate error — zero
                        imagined trajectories or curiosity.
                      </div>
                    )}

                    <div className="sr-composer-head">
                      <span>Toolkit Bricks (Toggle Live)</span>
                    </div>
                    <div className="sr-composer-list">
                      <button
                        type="button"
                        className={`sr-composer-row${maskOn ? " on" : ""}`}
                        onClick={() =>
                          onChangeParams({ conformityCost: maskOn ? 0.14 : 0.92 })
                        }
                      >
                        <div>
                          <strong>Active Speech Mask</strong>
                          <span>High conformity → unlocks violet PIMO masks</span>
                        </div>
                        <span className="sr-toggle-pill">{maskOn ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        type="button"
                        className={`sr-composer-row${bmsOn ? " on" : ""}`}
                        onClick={() =>
                          onChangeParams({ bmsSelectivity: bmsOn ? 0.24 : 0.88 })
                        }
                      >
                        <div>
                          <strong>Blanket Dissent Gate</strong>
                          <span>Sharp mismatch severs trust → Plurality / shunning</span>
                        </div>
                        <span className="sr-toggle-pill">{bmsOn ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        type="button"
                        className={`sr-composer-row${binaryOn ? " on" : ""}`}
                        onClick={() =>
                          onChangeParams({ binaryPrior: binaryOn ? 0 : 1.0 })
                        }
                      >
                        <div>
                          <strong>Binary Worldview Prior</strong>
                          <span>OFF = 360° Plurality · ON = Us-vs-Them axis</span>
                        </div>
                        <span className="sr-toggle-pill">{binaryOn ? "1D" : "2D"}</span>
                      </button>

                      <button
                        type="button"
                        className={`sr-composer-row${deferralOn ? " on" : ""}`}
                        onClick={() =>
                          onChangeParams({
                            certaintyFeedback: deferralOn ? 0 : 0.92,
                            realityExposure: deferralOn ? 0.18 : 0.78,
                          })
                        }
                      >
                        <div>
                          <strong>Certainty Deferral</strong>
                          <span>Uncertain rim defers to sheltered core → Pyramid</span>
                        </div>
                        <span className="sr-toggle-pill">{deferralOn ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        type="button"
                        className={`sr-composer-row${recipOn ? " on" : ""}`}
                        onClick={() =>
                          onChangeParams({
                            predatorSusceptibility: recipOn ? 0 : 0.85,
                            apostateDrive: recipOn ? 0 : 0.85,
                          })
                        }
                      >
                        <div>
                          <strong>Reciprocal Field (Predators &amp; Apostates)</strong>
                          <span>Convert aggressors &amp; radicalize lone outcasts</span>
                        </div>
                        <span className="sr-toggle-pill">{recipOn ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        type="button"
                        className={`sr-composer-row lens${projection !== "space" ? " on" : ""}`}
                        onClick={() => onChangeProjection(nextProj)}
                      >
                        <div>
                          <strong>Read-Only View Lens</strong>
                          <span>Zero physics feedback (Hier {Math.round(m.hierarchyAsymmetry * 100)}%)</span>
                        </div>
                        <span className="sr-toggle-pill">
                          {projection === "space"
                            ? "SPACE"
                            : projection === "belief"
                              ? "BELIEF"
                              : "TREE"}
                        </span>
                      </button>
                    </div>
                  </>
                )}
              </div>

              <GlideProgressBar
                glide={glideView}
                params={params}
                showDetailsDrawer={true}
                onScrubStart={onGlideScrubStart}
                onScrub={onGlideScrub}
                onScrubEnd={onGlideScrubEnd}
                onToggleHold={onGlideToggleHold}
                onReplay={onGlideReplay}
                onChangeParams={(patch) => onChangeParams(patch, false)}
                onOpenLab={() => enterChapter(0)}
              />

              {/* ============================================================
                  LAYER 2 (FLAT HAIRLINE SECTION): COMPOSABLE LOOP & DRILL-IN
                 ============================================================ */}
              <section
                ref={loopCardRef}
                className={`sr-depth-section${showLoop ? " open" : ""}`}
              >
                {(!showLoop || !selectedSlot) && (
                  <button
                    type="button"
                    className="sr-depth-head"
                    onClick={() => {
                      const next = !showLoop;
                      setShowLoop(next);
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
                      {showLoop ? "Click a slot to inspect" : chapter.loopCaption}
                    </span>
                    <span className="sr-depth-caret">{showLoop ? "▾" : "▸"}</span>
                  </button>
                )}
                {showLoop && (
                  <div className="sr-depth-body">
                    {selectedSlot ? (
                      <LoopSlotInspector
                        key={selectedSlot}
                        slot={selectedSlot}
                        agent={focalAgent}
                        snapshot={snapshot}
                        params={params}
                        onChangeParams={(patch) => onChangeParams(patch, false)}
                        onTriggerEvent={onTriggerEvent}
                        onSelectSlot={setSelectedSlot}
                        onClose={() => setSelectedSlot(null)}
                        onOpenFullSheet={() => setSheetOpen(true)}
                      />
                    ) : (
                      <ActiveInferenceLoop
                        focus={loopFocus}
                        agent={focalAgent}
                        params={params}
                        activeRole={activeRole}
                        selectedSlot={null}
                        onHoverRole={setActiveRole}
                        onSelectSlot={(slot) => {
                          setSelectedSlot(slot);
                          window.requestAnimationFrame(() =>
                            loopCardRef.current?.scrollIntoView({
                              behavior: "smooth",
                              block: "nearest",
                            }),
                          );
                        }}
                        compactHeader
                      />
                    )}
                  </div>
                )}
              </section>

              {/* ============================================================
                  LAYER 3 (FLAT HAIRLINE SECTION): THE MATH + FULL SHEET
                 ============================================================ */}
              <section
                ref={mathCardRef}
                className={`sr-depth-section math${showMath ? " open" : ""}`}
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
                      onOpenSheet={() => setSheetOpen(true)}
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
