import { useState } from "react";
import type {
  FieldEventKind,
  FieldParams,
  FieldSnapshot,
} from "../engine/fieldEngine";
import type { ViewProjection } from "./FieldCanvas";
import {
  BeliefCompass2DSvg,
  BmsSigmoidCliffSvg,
  EfePolicyBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
  PrecisionBellsSvg,
} from "./MathDiagrams";

export interface FieldTransitionRequest {
  id: string;
  label: string;
  target: Partial<FieldParams>;
  trackBeacon?: "edgeLeaf" | "apex";
  duration?: number;
}

interface Props {
  params: FieldParams;
  snapshot: FieldSnapshot;
  W: Float64Array;
  selectedId: number | null;
  projection: ViewProjection;
  activeMorphLabel: string | null;
  onSelectAgent: (id: number | null) => void;
  onChangeProjection: (p: ViewProjection) => void;
  onTransitionTo: (req: FieldTransitionRequest) => void;
  onChangeParams: (patch: Partial<FieldParams>, reset?: boolean) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onResetLesson: (
    patch: Partial<FieldParams>,
    warmupSec?: number,
    afterEvent?: FieldEventKind,
  ) => void;
  onOpenLab: () => void;
  onResetFreshSeed: () => void;
}

interface LessonResetSpec {
  params: Partial<FieldParams>;
  warmupSec?: number;
  afterEvent?: FieldEventKind;
}

const LESSON_RESETS: Record<string, LessonResetSpec> = {
  apps: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.18,
      binaryPrior: 0,
      conformityCost: 0.16,
      realityExposure: 0.18,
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
  error: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.16,
      binaryPrior: 0,
      conformityCost: 0.12,
      realityExposure: 0.62,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 1.5,
    afterEvent: "edge_leak",
  },
  tension: {
    params: {
      certaintyFeedback: 0.86,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.35,
      realityExposure: 0.68,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.5,
    afterEvent: "edge_leak",
  },
  action: {
    params: {
      certaintyFeedback: 0.90,
      bmsSelectivity: 0.36,
      binaryPrior: 0,
      conformityCost: 0.94,
      realityExposure: 0.72,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.5,
    afterEvent: "edge_leak",
  },
  bms: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.86,
      binaryPrior: 0,
      conformityCost: 0.30,
      realityExposure: 0.08,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 1.5,
  },
  plural: {
    params: {
      certaintyFeedback: 0.02,
      bmsSelectivity: 0.88,
      binaryPrior: 0,
      conformityCost: 0.30,
      realityExposure: 0.06,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 1.5,
    afterEvent: "wedge",
  },
  deferral: {
    params: {
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.82,
      realityExposure: 0.78,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.8,
  },
  gpi: {
    params: {
      certaintyFeedback: 0,
      bmsSelectivity: 0.18,
      binaryPrior: 0,
      conformityCost: 0.22,
      realityExposure: 0.22,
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
  reciprocal: {
    params: {
      certaintyFeedback: 0.90,
      bmsSelectivity: 0.36,
      binaryPrior: 0,
      conformityCost: 0.84,
      realityExposure: 0.76,
      enablePlanning: false,
      predatorSusceptibility: 0.88,
      apostateDrive: 0.88,
      beaconActive: false,
    },
    warmupSec: 4.8,
  },
  compose: {
    params: {
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.82,
      realityExposure: 0.78,
      enablePlanning: false,
      predatorSusceptibility: 0,
      apostateDrive: 0,
      beaconActive: false,
    },
    warmupSec: 4.5,
  },
};

interface LessonMeta {
  id: string;
  num: string;
  badgeKind: "pure" | "seam" | "lens";
  badge: string;
  title: string;
  summary: string;
  formula?: string;
}

const LESSONS: LessonMeta[] = [
  {
    id: "apps",
    num: "01",
    badgeKind: "pure",
    badge: "Start With Applications",
    title: "Flocks, Millipus, Tribes, Pyramids & Masks",
    summary:
      "Play with the living collective phenomena first. Every shape below comes from 24 identical, 100%-exchangeable minds — next we’ll construct the math one ingredient at a time.",
  },
  {
    id: "error",
    num: "02",
    badgeKind: "pure",
    badge: "Ingredient 1 · Perception",
    title: "Prediction Error & Precision",
    summary:
      "Start with ONE mind sensing reality. Mismatch (b − y) forms a parabola bowl F(b); precision Π sets its steepness. Perception simply rolls downhill to minimize surprise.",
    formula: "F(b) = ½ Π ‖b − y‖²   ·   db/dt = −∂F/∂b",
  },
  {
    id: "tension",
    num: "03",
    badgeKind: "pure",
    badge: "Ingredient 2 · Competing Priors",
    title: "Why Conflict Lifts the Energy Floor",
    summary:
      "Add ONE second expectation: local peers. The two bowls add into a combined bowl whose minimum sits between them — lifted above zero (F_min > 0). That gap is tension.",
    formula: "Fᵢ(b) = ½ Π_world ‖b − y‖² + ½ Σⱼ Wᵢⱼ ‖b − sⱼ‖²",
  },
  {
    id: "action",
    num: "04",
    badgeKind: "pure",
    badge: "Ingredient 3 · Active Action",
    title: "Change Your Mask Instead of Your Mind",
    summary:
      "Here is the ‘Active’ in Active Inference: a mind can also adjust its public speech sᵢ. Slide ONE dial below to watch honest speech split into a violet PIMO mask (b ≠ s).",
    formula: "dsᵢ/dt = −∂Fᵢ/∂sᵢ   (inner belief ≠ outer mask)",
  },
  {
    id: "bms",
    num: "05",
    badgeKind: "seam",
    badge: "Ingredient 4 · Model Selection",
    title: "Choosing Who Belongs to Your World",
    summary:
      "Add ONE social gate: each mind scores a peer’s speech sⱼ against its own private model bᵢ. When mismatch grows too sharp, trust Wᵢⱼ drops off a sigmoid cliff.",
    formula: "ℓᵢⱼ* = C₀ − ½ Π_bms ‖bᵢ − sⱼ‖²   ·   Wᵢⱼ = σ(ℓᵢⱼ)",
  },
  {
    id: "plural",
    num: "06",
    badgeKind: "seam",
    badge: "Ingredient 5 · 2D Space vs Binary Axis",
    title: "Millipus Pluralism vs Binary Collapse",
    summary:
      "In open 2D belief space (ℝ²), dissent creates 3+ complementary bundles (‘coherence without consensus’). Turn ON the explicit Binary Worldview prior to watch 360° diversity flatten into Us-vs-Them.",
    formula: "Binary Prior = 0% (ℝ² Millipus) → 100% (±e₁ Tribes)",
  },
  {
    id: "deferral",
    num: "07",
    badgeKind: "seam",
    badge: "Ingredient 6 · Certainty Deferral",
    title: "How Pyramids & Coups Self-Assemble",
    summary:
      "Disagreement ‖Δb‖² alone stays flat. Add ONE Bayesian ratio — deferring to sharper (lower-σ²) certainty — and a random interior mind crowns itself Apex.",
    formula: "Δℓᵢⱼ = +α ln(σᵢ² / σⱼ²)   (sharp bell wins trust)",
  },
  {
    id: "gpi",
    num: "08",
    badgeKind: "pure",
    badge: "Ingredient 7 · Planning Over Futures",
    title: "Expected Free Energy G(π)",
    summary:
      "Ingredients 1–3 only descend current Free Energy F (myopic reflex). Add multi-step G(π) to evaluate imagined future trajectories π — trading pragmatic Risk (avoid predicted danger/shunning) against epistemic Info Gain (curiosity).",
    formula: "G(π) = Risk(π) − InfoGain(π)   ·   P(π) = σ(−γ G(π))",
  },
  {
    id: "reciprocal",
    num: "09",
    badgeKind: "seam",
    badge: "Ingredient 8 · Reciprocal Field",
    title: "Susceptible Predators & Apostates",
    summary:
      "No agent stands outside the field. Give the Predator susceptibility χ and the group’s certainty pulls its belief into alignment & converts it. Raise Apostate Drive ρ and a shunned PIMO → POMO turns back as an endogenous counter-predator.",
    formula: "Predator bₚ ← group pull (χ)   ·   PIMO → POMO → Apostate (ρ)",
  },
  {
    id: "compose",
    num: "10",
    badgeKind: "lens",
    badge: "Snap All Ingredients Together",
    title: "Equation Composer & The Seams",
    summary:
      "Toggle every mathematical brick ON or OFF live — including multi-step G(π), reciprocal Predator/Apostate coupling, and the pure Tree Layout lens.",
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
    <div className="sr-lesson-slider">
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

export function LearnPanel({
  params,
  snapshot,
  W,
  selectedId,
  projection,
  activeMorphLabel,
  onSelectAgent,
  onChangeProjection,
  onTransitionTo,
  onChangeParams,
  onTriggerEvent,
  onResetLesson,
  onOpenLab,
  onResetFreshSeed,
}: Props) {
  const [stepIdx, setStepIdx] = useState(0);
  const lesson = LESSONS[stepIdx];
  const m = snapshot.metrics;

  const focalAgent = (() => {
    if (selectedId !== null && snapshot.agents[selectedId]?.alive) {
      return snapshot.agents[selectedId];
    }
    const alive = snapshot.agents.filter((a) => a.alive);
    if (lesson.id === "action" || lesson.id === "tension" || lesson.id === "error") {
      return (
        [...alive].sort(
          (a, b) => b.maskGap * 3 + b.piExt * 0.25 - (a.maskGap * 3 + a.piExt * 0.25),
        )[0] ?? snapshot.agents[0]
      );
    }
    return alive[0] ?? snapshot.agents[0];
  })();

  const enterLesson = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(LESSONS.length - 1, nextIdx));
    setStepIdx(clamped);
    const next = LESSONS[clamped];

    if (next.id === "error") {
      onTransitionTo({
        id: "lesson-error",
        label: "Ingredient 1: Perception",
        target: {
          certaintyFeedback: 0,
          bmsSelectivity: 0.16,
          binaryPrior: 0,
          conformityCost: 0.12,
          realityExposure: 0.62,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.16,
        },
        trackBeacon: "edgeLeaf",
        duration: 2.0,
      });
    } else if (next.id === "tension") {
      onTransitionTo({
        id: "lesson-tension",
        label: "Ingredient 2: Competing Priors",
        target: {
          certaintyFeedback: 0.86,
          bmsSelectivity: 0.34,
          binaryPrior: 0,
          conformityCost: 0.35,
          realityExposure: 0.68,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.14,
        },
        trackBeacon: "edgeLeaf",
        duration: 2.2,
      });
    } else if (next.id === "action") {
      onTransitionTo({
        id: "lesson-action",
        label: "Ingredient 3: Active Masks",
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
        duration: 2.2,
      });
    } else if (next.id === "bms") {
      onSelectAgent(null);
      onTransitionTo({
        id: "lesson-bms",
        label: "Ingredient 4: Model Selection",
        target: {
          certaintyFeedback: 0,
          bmsSelectivity: 0.86,
          binaryPrior: 0,
          conformityCost: 0.30,
          realityExposure: 0.08,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: false,
        },
        duration: 2.2,
      });
    } else if (next.id === "plural") {
      onSelectAgent(null);
      onTransitionTo({
        id: "lesson-plural",
        label: "Ingredient 5: 2D Millipus",
        target: {
          certaintyFeedback: 0.02,
          bmsSelectivity: 0.88,
          binaryPrior: 0,
          conformityCost: 0.30,
          realityExposure: 0.06,
          predatorSusceptibility: 0,
          apostateDrive: 0,
          beaconActive: false,
        },
        duration: 2.2,
      });
    } else if (next.id === "deferral") {
      onSelectAgent(null);
      onTransitionTo({
        id: "lesson-deferral",
        label: "Ingredient 6: Certainty Deferral",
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
        duration: 2.4,
      });
    } else if (next.id === "gpi") {
      onChangeParams({ enablePlanning: true });
      onTransitionTo({
        id: "lesson-gpi",
        label: "Ingredient 7: Multi-Step G(π)",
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
    } else if (next.id === "reciprocal") {
      onSelectAgent(null);
      onTransitionTo({
        id: "lesson-reciprocal",
        label: "Ingredient 8: Reciprocal Field",
        target: {
          certaintyFeedback: 0.90,
          bmsSelectivity: 0.36,
          binaryPrior: 0,
          conformityCost: 0.84,
          realityExposure: 0.76,
          predatorSusceptibility: 0.88,
          apostateDrive: 0.88,
          beaconActive: false,
        },
        duration: 2.3,
      });
    }
  };

  const handleResetCurrentLesson = () => {
    const spec = LESSON_RESETS[lesson.id];
    if (spec) {
      onResetLesson(spec.params, spec.warmupSec ?? 0, spec.afterEvent);
    }
  };

  const bmsOn = params.bmsSelectivity > 0.62;
  const binaryOn = params.binaryPrior > 0.45;
  const maskOn = params.conformityCost > 0.65;
  const deferralOn = params.certaintyFeedback > 0.45;
  const planOn = params.enablePlanning;
  const recipOn = params.predatorSusceptibility > 0.35 || params.apostateDrive > 0.35;
  const nextProj: ViewProjection =
    projection === "space" ? "belief" : projection === "belief" ? "tree" : "space";

  return (
    <aside className="sr-sidebar sr-learn-panel">
      <div className="sr-kicker">Applications → One Ingredient at a Time</div>
      <h2 className="sr-chapter-title">Learn Active Inference</h2>

      <div
        className="sr-chapter-pips"
        role="tablist"
        aria-label="Active Inference lessons"
        style={{ marginTop: 8 }}
      >
        {LESSONS.map((item, idx) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={idx === stepIdx}
            className={`sr-pip${idx === stepIdx ? " active" : idx < stepIdx ? " done" : ""}`}
            onClick={() => enterLesson(idx)}
            title={`${item.num}. ${item.title}`}
          >
            {item.num}
          </button>
        ))}
      </div>

      <div className="sr-controls-scroll sr-essay-body">
        <div className="sr-essay-head">
          <div className="sr-essay-head-row">
            <span className={`sr-seam-badge ${lesson.badgeKind}`}>{lesson.badge}</span>
            <button
              type="button"
              className="sr-lesson-reset-btn"
              onClick={handleResetCurrentLesson}
              title={`Restore a fresh, healthy setup for Step ${lesson.num}`}
            >
              ↺ Reset Step
            </button>
          </div>
          <h3>{lesson.title}</h3>
          <p className="sr-essay-prose">{lesson.summary}</p>
        </div>

        {lesson.formula && <div className="sr-essay-formula">{lesson.formula}</div>}

        {/* STEP 01: APPLICATIONS FIRST */}
        {lesson.id === "apps" && (
          <div className="sr-essay-actions">
            <div className="sr-chip-group-label">Try 4 Living Collective Forms</div>
            <div className="sr-app-grid">
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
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
                    duration: 2.3,
                  })
                }
              >
                <strong>Living Flock</strong>
                <span>Evasive murmuration</span>
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
                    id: "millipus",
                    label: "Millipus Pluralism",
                    target: {
                      certaintyFeedback: 0.02,
                      bmsSelectivity: 0.88,
                      binaryPrior: 0,
                      conformityCost: 0.30,
                      realityExposure: 0.06,
                      beaconActive: false,
                    },
                    duration: 2.3,
                  })
                }
              >
                <strong>2D Millipus</strong>
                <span>Coherence ≠ consensus</span>
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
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
                    duration: 2.3,
                  })
                }
              >
                <strong>Binary Tribes</strong>
                <span>Us-vs-Them collapse</span>
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
                    id: "pyramid",
                    label: "Self-Made Pyramid",
                    target: {
                      certaintyFeedback: 0.92,
                      bmsSelectivity: 0.34,
                      binaryPrior: 0,
                      conformityCost: 0.82,
                      realityExposure: 0.78,
                      beaconActive: false,
                    },
                    duration: 2.5,
                  })
                }
              >
                <strong>Self-Made Tree</strong>
                <span>Multi-tier hierarchy</span>
              </button>
            </div>
            <div className="sr-inline-pair">
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("edge_leak")}
              >
                ⚡ Reality Leak (PIMO)
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("prophet")}
              >
                ⚡ Prophet Shock
              </button>
            </div>
            <div className="sr-essay-tip">
              Zero hardcoded roles or slots — click <strong>Next Ingredient →</strong> below to
              construct the exact equations piece by piece.
            </div>
          </div>
        )}

        {/* STEP 02: INGREDIENT 1 — PREDICTION ERROR & PRECISION */}
        {lesson.id === "error" && (
          <div className="sr-essay-actions">
            <FreeEnergyBowlSvg agent={focalAgent} snapshot={snapshot} W={W} mode="single" />
            <LessonSlider
              label="World Precision (Reality Exposure)"
              hint="Steepens the bowl F(b) so external evidence pulls harder"
              value={params.realityExposure}
              onChange={(v) => onChangeParams({ realityExposure: v })}
            />
            <button
              type="button"
              className="sr-action-btn primary"
              onClick={() => onTriggerEvent("edge_leak")}
            >
              ⚡ Drop Counter-Reality on a Mind (Watch Bowl Tilt!)
            </button>
          </div>
        )}

        {/* STEP 03: INGREDIENT 2 — COMPETING PRIORS */}
        {lesson.id === "tension" && (
          <div className="sr-essay-actions">
            <FreeEnergyBowlSvg agent={focalAgent} snapshot={snapshot} W={W} mode="competing" />
            <div className="sr-mini-legend-inline">
              <span>
                <em style={{ color: "#e2e8f0" }}>---</em> World Bowl
              </span>
              <span>
                <em style={{ color: "#fb7185" }}>---</em> Peers Bowl
              </span>
              <span>
                <em style={{ color: "#f8fafc" }}>—</em> Combined F(b)
              </span>
            </div>
            <button
              type="button"
              className="sr-action-btn primary"
              onClick={() => onTriggerEvent("edge_leak")}
            >
              ⚡ Pull Outer Leaf Against Its Mentor (Lift F_min!)
            </button>
            <div className="sr-essay-tip">
              Click any mind on the canvas to inspect its live competing bowls.
            </div>
          </div>
        )}

        {/* STEP 04: INGREDIENT 3 — ACTIVE ACTION & MASKS */}
        {lesson.id === "action" && (
          <div className="sr-essay-actions">
            <PerceptionVsActionSvg agent={focalAgent} snapshot={snapshot} W={W} />
            <LessonSlider
              label="Pressure to Fit In (Conformity Cost)"
              hint="Low: honest speech (s ≈ b) · High: violet PIMO mask (s ≠ b)"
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
          </div>
        )}

        {/* STEP 05: INGREDIENT 4 — MODEL SELECTION */}
        {lesson.id === "bms" && (
          <div className="sr-essay-actions">
            <BmsSigmoidCliffSvg agent={focalAgent} snapshot={snapshot} params={params} W={W} />
            <LessonSlider
              label="Intolerance of Dissent (Π_bms)"
              hint="Sharpens the trust cliff — disagreeing peers drop to W ≈ 0"
              value={params.bmsSelectivity}
              onChange={(v) => onChangeParams({ bmsSelectivity: v })}
            />
            <div className="sr-inline-pair">
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onChangeParams({ bmsSelectivity: 0.18 })}
              >
                Open (18%)
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onChangeParams({ bmsSelectivity: 0.86 })}
              >
                Intolerant (86%)
              </button>
            </div>
            <button
              type="button"
              className="sr-action-btn primary"
              onClick={() => onTriggerEvent("wedge")}
            >
              ⚡ Fire Divergence Shock (Heals at 18% · Splits at 86%!)
            </button>
          </div>
        )}

        {/* STEP 06: INGREDIENT 5 — 2D MILLIPUS PLURALISM VS BINARY WORLDVIEW COLLAPSE */}
        {lesson.id === "plural" && (
          <div className="sr-essay-actions">
            <BeliefCompass2DSvg snapshot={snapshot} params={params} focalId={selectedId} />
            <LessonSlider
              label="Binary Worldview Prior (Either-Or)"
              hint="0% = open 360° Millipus bundles · 100% = 1D Us-vs-Them axis"
              value={params.binaryPrior}
              onChange={(v) => onChangeParams({ binaryPrior: v })}
            />
            <div className="sr-inline-pair">
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => {
                  onChangeParams({ binaryPrior: 0, bmsSelectivity: 0.88 });
                  onTriggerEvent("wedge");
                }}
              >
                2D Millipus (0%)
              </button>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => {
                  onChangeParams({ binaryPrior: 1.0, bmsSelectivity: 0.86 });
                  onTriggerEvent("wedge");
                }}
              >
                Binary Collapse (100%)
              </button>
            </div>
          </div>
        )}

        {/* STEP 07: INGREDIENT 6 — UNCERTAINTY & DEFERRAL */}
        {lesson.id === "deferral" && (
          <div className="sr-essay-actions">
            <PrecisionBellsSvg snapshot={snapshot} params={params} />
            <LessonSlider
              label="Trust in Certainty (α)"
              hint="0% = flat equals · 92% = multi-tier self-made tree"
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
            </div>
            <button type="button" className="sr-action-btn" onClick={onResetFreshSeed}>
              Reshuffle Seed (New Random Apex!)
            </button>
          </div>
        )}

        {/* STEP 08: INGREDIENT 7 — EXPECTED FREE ENERGY G(pi) */}
        {lesson.id === "gpi" && (
          <div className="sr-essay-actions">
            {params.enablePlanning ? (
              <EfePolicyBars agent={focalAgent} />
            ) : (
              <div className="sr-essay-tip">
                <strong>Myopic Mode (−∇F):</strong> minds only react to immediate collision error —
                zero trajectory lookahead, zero epistemic curiosity.
              </div>
            )}
            <div className="sr-inline-pair">
              <button
                type="button"
                className={`sr-action-btn${!params.enablePlanning ? " primary" : ""}`}
                onClick={() => onChangeParams({ enablePlanning: false })}
              >
                Myopic −∇F (OFF)
              </button>
              <button
                type="button"
                className={`sr-action-btn${params.enablePlanning ? " primary" : ""}`}
                onClick={() => onChangeParams({ enablePlanning: true })}
              >
                Multi-Step G(π) (ON)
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
            <div className="sr-essay-tip">
              Watch cyan imagined-future arcs and <strong>PRED t+0.6s</strong> steer birds around
              where the Predator <em>will</em> be — or click any mind to inspect its Risk vs Info
              Gain bars.
            </div>
          </div>
        )}

        {/* STEP 09: INGREDIENT 8 — RECIPROCAL PREDATORS & ENDOGENOUS APOSTATES */}
        {lesson.id === "reciprocal" && (
          <div className="sr-essay-actions">
            <LessonSlider
              label="Predator Susceptibility (χ)"
              hint="0% immune falcon · 90% group certainty pulls its hue & converts it"
              value={params.predatorSusceptibility}
              onChange={(v) => onChangeParams({ predatorSusceptibility: v })}
            />
            <LessonSlider
              label="Apostate Drive (ρ)"
              hint="Shunned PIMO → POMO radicalizes & swoops back into the canopy"
              value={params.apostateDrive}
              onChange={(v) => onChangeParams({ apostateDrive: v })}
            />
            <div className="sr-inline-pair">
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => {
                  onChangeParams({
                    certaintyFeedback: 0.90,
                    bmsSelectivity: 0.36,
                    conformityCost: 0.84,
                    realityExposure: 0.76,
                    predatorSusceptibility: 0.90,
                    apostateDrive: 0,
                  });
                  onTriggerEvent("predator_raid");
                }}
              >
                1. Convert Aggressor
              </button>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => {
                  onChangeParams({
                    certaintyFeedback: 0.90,
                    bmsSelectivity: 0.82,
                    conformityCost: 0.56,
                    realityExposure: 0.76,
                    predatorSusceptibility: 0,
                    apostateDrive: 0.92,
                  });
                  onTriggerEvent("edge_leak");
                }}
              >
                2. Birth Apostate
              </button>
            </div>
            <div className="sr-essay-tip">
              {snapshot.beacon.active && snapshot.beacon.mode === "predator" && snapshot.beacon.predConverted
                ? "Predator converted! Its belief hue shifted into the group’s color and its hostility dropped to 0."
                : m.apostateCount > 0
                  ? `${m.apostateCount} endogenous Apostate active — watch its fiery counter-belief aura ripple back through the tree!`
                  : "Demo 1 pulls an external falcon into the group’s worldview. Demo 2 pushes a leaked leaf from PIMO → POMO → hunting Apostate."}
            </div>
          </div>
        )}

        {/* STEP 10: LIVE EQUATION COMPOSER + SEAM LEDGER */}
        {lesson.id === "compose" && (
          <div className="sr-essay-actions">
            <div className="sr-composer-list">
              <div className="sr-composer-row locked">
                <div>
                  <strong>1–2. Perception &amp; Local Flocking</strong>
                  <span>db/dt, dx/dt · always on</span>
                </div>
                <span className="sr-prov pure">Pure F</span>
              </div>

              <button
                type="button"
                className={`sr-composer-row${maskOn ? " on" : ""}`}
                onClick={() => onChangeParams({ conformityCost: maskOn ? 0.14 : 0.92 })}
              >
                <div>
                  <strong>3. Active Public Mask (sᵢ)</strong>
                  <span>Conformity cost → unlocks PIMO</span>
                </div>
                <span className="sr-toggle-pill">{maskOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row${bmsOn ? " on" : ""}`}
                onClick={() => onChangeParams({ bmsSelectivity: bmsOn ? 0.24 : 0.88 })}
              >
                <div>
                  <strong>4. Dissent Pruning (BMS)</strong>
                  <span>−½ Π_bms ‖bᵢ − sⱼ‖² → Pluralism / POMO</span>
                </div>
                <span className="sr-toggle-pill">{bmsOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row${binaryOn ? " on" : ""}`}
                onClick={() => onChangeParams({ binaryPrior: binaryOn ? 0 : 1.0 })}
              >
                <div>
                  <strong>5. Binary Worldview Prior</strong>
                  <span>OFF = 2D Millipus · ON = 1D Tribes</span>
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
                  <strong>6. Certainty Deferral (α)</strong>
                  <span>+α ln(σᵢ²/σⱼ²) → Multi-Tier Tree</span>
                </div>
                <span className="sr-toggle-pill">{deferralOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row${planOn ? " on" : ""}`}
                onClick={() => onChangeParams({ enablePlanning: !planOn })}
              >
                <div>
                  <strong>7. Multi-Step G(π) Lookahead</strong>
                  <span>Risk − InfoGain → evasion &amp; curiosity</span>
                </div>
                <span className="sr-toggle-pill">{planOn ? "ON" : "OFF"}</span>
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
                  <strong>8. Reciprocal Field (χ / ρ)</strong>
                  <span>Convert Predators &amp; birth Apostates</span>
                </div>
                <span className="sr-toggle-pill">{recipOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row lens${projection !== "space" ? " on" : ""}`}
                onClick={() => onChangeProjection(nextProj)}
              >
                <div>
                  <strong>Read-Only View Projection</strong>
                  <span>
                    Zero physics feedback (Hier {Math.round(m.hierarchyAsymmetry * 100)}%)
                  </span>
                </div>
                <span className="sr-toggle-pill">
                  {projection === "space" ? "SPACE" : projection === "belief" ? "BELIEF" : "TREE"}
                </span>
              </button>
            </div>

            <button type="button" className="sr-action-btn primary" onClick={onOpenLab}>
              Open Full Lab (All Dials, Events &amp; X-Ray) →
            </button>
          </div>
        )}

        {activeMorphLabel && (
          <div className="sr-essay-gliding">
            Gliding smoothly → <strong>{activeMorphLabel}</strong>
          </div>
        )}
      </div>

      <div className="sr-essay-nav">
        <button
          type="button"
          className="sr-tl-btn"
          disabled={stepIdx === 0}
          onClick={() => enterLesson(stepIdx - 1)}
        >
          ← Back
        </button>
        <span className="sr-essay-counter">
          {stepIdx + 1} / {LESSONS.length}
        </span>
        {stepIdx < LESSONS.length - 1 ? (
          <button
            type="button"
            className="sr-tl-btn primary"
            onClick={() => enterLesson(stepIdx + 1)}
          >
            Next Ingredient →
          </button>
        ) : (
          <button type="button" className="sr-tl-btn primary" onClick={onOpenLab}>
            Full Lab →
          </button>
        )}
      </div>
    </aside>
  );
}
