import { useState } from "react";
import type {
  EmergentEventKind,
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";
import type { EmergentTransitionRequest } from "./EmergentLabPanel";
import {
  BmsSigmoidCliffSvg,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
  PrecisionBellsSvg,
} from "./LearnAifDiagrams";

interface Props {
  params: EmergentParams;
  snapshot: EmergentSnapshot;
  W: Float64Array;
  selectedId: number | null;
  activeMorphLabel: string | null;
  onSelectAgent: (id: number | null) => void;
  onTransitionTo: (req: EmergentTransitionRequest) => void;
  onChangeParams: (patch: Partial<EmergentParams>, reset?: boolean) => void;
  onTriggerEvent: (kind: EmergentEventKind) => void;
  onOpenLab: () => void;
  onResetFreshSeed: () => void;
}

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
    badge: "Start With The Phenomenon",
    title: "Flocks, Tribes, Pyramids & Masks",
    summary:
      "First, play with the living applications. All of these collective shapes come from 24 identical minds running one loop — next we'll assemble its math one ingredient at a time.",
  },
  {
    id: "error",
    num: "02",
    badgeKind: "pure",
    badge: "Ingredient 1 · Perception",
    title: "Prediction Error & Precision",
    summary:
      "Start with ONE mind sensing the world. Mismatch (b − y) creates a parabola bowl F(b); precision Π sets how steep the bowl is. The mind rolls downhill to reduce surprise.",
    formula: "F(b) = ½ Π (b − y)²   ·   db/dt = −∂F/∂b",
  },
  {
    id: "tension",
    num: "03",
    badgeKind: "pure",
    badge: "Ingredient 2 · Competing Priors",
    title: "Why Conflict Lifts the Energy Floor",
    summary:
      "Add ONE more expectation: local peers. Two bowls add into a combined bowl whose minimum sits between them — lifted above zero (F_min > 0). That irreducible gap is tension.",
    formula: "Fᵢ(b) = ½ Π_world (b − y)² + ½ Σⱼ Wᵢⱼ (b − sⱼ)²",
  },
  {
    id: "action",
    num: "04",
    badgeKind: "pure",
    badge: "Ingredient 3 · Active Action",
    title: "Change Your Mask Instead of Your Mind",
    summary:
      "Here is the 'Active' in Active Inference: a mind can also adjust its public speech sᵢ. Drag just ONE dial below — watch honest speech split into a violet PIMO mask with zero 'hypocrisy rule'.",
    formula: "dsᵢ/dt = −∂Fᵢ/∂sᵢ   (inner b ≠ outer mask s)",
  },
  {
    id: "bms",
    num: "05",
    badgeKind: "seam",
    badge: "Ingredient 4 · Model Selection",
    title: "Choosing Who Belongs to Your World",
    summary:
      "Add ONE social gate: if a peer disagrees too sharply, drop their trust Wᵢⱼ off a sigmoid cliff. Fire the EXACT same Wedge Issue at low vs high Intolerance to see it heal vs split.",
    formula: "ℓᵢⱼ* = C₀ − ½ Π_bms (sᵢ − sⱼ)²   ·   Wᵢⱼ = σ(ℓᵢⱼ)",
  },
  {
    id: "deferral",
    num: "06",
    badgeKind: "seam",
    badge: "Ingredient 5 · Certainty Deferral",
    title: "How Pyramids & Coups Self-Assemble",
    summary:
      "Disagreement (sᵢ − sⱼ)² is symmetric, so Ingredient 4 alone stays flat. Add ONE Bayesian ratio — deferring to sharper (lower-σ²) certainty — and an interior mind crowns itself Apex.",
    formula: "Δℓᵢⱼ = +α ln(σᵢ² / σⱼ²)   (sharp bell wins trust)",
  },
  {
    id: "compose",
    num: "07",
    badgeKind: "lens",
    badge: "Snap All 5 Together",
    title: "Compose the Equation & Check the Seams",
    summary:
      "Now toggle each mathematical building block ON or OFF live and see what lives in pure F, what is a model prior, and what is strictly a visualization lens.",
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

export function LearnAifPanel({
  params,
  snapshot,
  W,
  selectedId,
  activeMorphLabel,
  onSelectAgent,
  onTransitionTo,
  onChangeParams,
  onTriggerEvent,
  onOpenLab,
  onResetFreshSeed,
}: Props) {
  const [stepIdx, setStepIdx] = useState(0);
  const lesson = LESSONS[stepIdx];
  const m = snapshot.metrics;

  // Pick a live focal agent for the inline SVG math diagrams (user's selection if any, else most informative mind!)
  const focalAgent = (() => {
    if (selectedId !== null && snapshot.agents[selectedId]) {
      return snapshot.agents[selectedId];
    }
    if (lesson.id === "action" || lesson.id === "tension" || lesson.id === "error") {
      // Prefer a PIMO or reality-exposed outer leaf so tension / bowl motion is vivid
      const bySignal = [...snapshot.agents].sort(
        (a, b) => b.maskGap * 3 + b.piExt * 0.25 - (a.maskGap * 3 + a.piExt * 0.25),
      );
      return bySignal[0] ?? snapshot.agents[0];
    }
    return snapshot.agents[0];
  })();

  // Cleanly isolate the background stage via smooth glide (ZERO reset!) when stepping into each new ingredient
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
          conformityCost: 0.12,
          realityExposure: 0.62,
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
          certaintyFeedback: 0.85,
          bmsSelectivity: 0.34,
          conformityCost: 0.35,
          realityExposure: 0.68,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.13,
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
          conformityCost: 0.94,
          realityExposure: 0.72,
          beaconActive: true,
          beaconMode: "reality",
          beaconRadius: 0.12,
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
          conformityCost: 0.30,
          realityExposure: 0.08,
          beaconActive: false,
        },
        duration: 2.2,
      });
    } else if (next.id === "deferral") {
      onSelectAgent(null);
      onTransitionTo({
        id: "lesson-deferral",
        label: "Ingredient 5: Certainty Deferral",
        target: {
          certaintyFeedback: 0.92,
          bmsSelectivity: 0.34,
          conformityCost: 0.80,
          realityExposure: 0.78,
          beaconActive: false,
        },
        duration: 2.4,
      });
    }
  };

  // Building-block ON/OFF flags for Step 07 Composer
  const bmsOn = params.bmsSelectivity > 0.62;
  const maskOn = params.conformityCost > 0.65;
  const deferralOn = params.certaintyFeedback > 0.45;
  const lensOn = params.authorityElevation;

  return (
    <aside className="sr-sidebar sr-learn-panel">
      <div className="sr-kicker">Interactive Guide · One Ingredient at a Time</div>
      <h2 className="sr-chapter-title">Learn Active Inference</h2>

      {/* 7-step progress pips */}
      <div className="sr-chapter-pips" role="tablist" aria-label="Active Inference lessons" style={{ marginTop: 8 }}>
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

      {/* Main lesson body */}
      <div className="sr-controls-scroll sr-essay-body">
        <div className="sr-essay-head">
          <span className={`sr-seam-badge ${lesson.badgeKind}`}>{lesson.badge}</span>
          <h3>{lesson.title}</h3>
          <p className="sr-essay-prose">{lesson.summary}</p>
        </div>

        {lesson.formula && <div className="sr-essay-formula">{lesson.formula}</div>}

        {/* STEP 01: START WITH APPLICATIONS */}
        {lesson.id === "apps" && (
          <div className="sr-essay-actions">
            <div className="sr-chip-group-label">Try 3 Living Applications First</div>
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
                      conformityCost: 0.15,
                      realityExposure: 0.18,
                      beaconActive: true,
                      beaconMode: "predator",
                      beaconX: 0.24,
                      beaconY: 0,
                      beaconRadius: 0.24,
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
                onClick={() => {
                  onTransitionTo({
                    id: "tribes",
                    label: "Self-Made Tribes",
                    target: {
                      certaintyFeedback: 0.02,
                      bmsSelectivity: 0.86,
                      conformityCost: 0.35,
                      realityExposure: 0.06,
                      beaconActive: false,
                    },
                    duration: 2.3,
                  });
                }}
              >
                <strong>Self-Made Tribes</strong>
                <span>Bipolar echo camps</span>
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
                    id: "pyramid",
                    label: "Birth of a Pyramid",
                    target: {
                      certaintyFeedback: 0.92,
                      bmsSelectivity: 0.34,
                      conformityCost: 0.82,
                      realityExposure: 0.78,
                      beaconActive: false,
                    },
                    duration: 2.5,
                  })
                }
              >
                <strong>Self-Made Pyramid</strong>
                <span>Multi-tier authority</span>
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("edge_leak")}
              >
                <strong>⚡ Reality Leak</strong>
                <span>Spontaneous PIMO mask</span>
              </button>
            </div>
            <div className="sr-essay-tip">
              No hidden roles or scripts — click <strong>Next Ingredient →</strong> below to build
              the exact equations behind all four, one brick at a time.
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
                <em style={{ color: "#34d399" }}>---</em> World Bowl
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
              Click any node on the canvas to inspect its competing bowls live.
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

        {/* STEP 05: INGREDIENT 4 — BAYESIAN MODEL SELECTION (W_ij) */}
        {lesson.id === "bms" && (
          <div className="sr-essay-actions">
            <BmsSigmoidCliffSvg agent={focalAgent} snapshot={snapshot} params={params} W={W} />
            <LessonSlider
              label="Intolerance of Dissent (Π_bms)"
              hint="Sharpens the trust cliff — peers who disagree drop to W ≈ 0"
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
                Echo (86%)
              </button>
            </div>
            <button
              type="button"
              className="sr-action-btn primary"
              onClick={() => onTriggerEvent("wedge")}
            >
              ⚡ Fire Wedge Issue (Heals at 18% · Splits at 86%!)
            </button>
          </div>
        )}

        {/* STEP 06: INGREDIENT 5 — UNCERTAINTY & DEFERRAL */}
        {lesson.id === "deferral" && (
          <div className="sr-essay-actions">
            <PrecisionBellsSvg snapshot={snapshot} params={params} />
            <LessonSlider
              label="Trust in Certainty (α)"
              hint="0% = symmetric flat equals · 92% = multi-tier self-made tree"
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
              Reshuffle Random Seed (New Random Apex!)
            </button>
          </div>
        )}

        {/* STEP 07: LIVE BUILDING-BLOCK COMPOSER & SEAM LEDGER */}
        {lesson.id === "compose" && (
          <div className="sr-essay-actions">
            <div className="sr-composer-list">
              <div className="sr-composer-row locked">
                <div>
                  <strong>1–2. Local Perception &amp; Flocking</strong>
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
                onClick={() => onChangeParams({ bmsSelectivity: bmsOn ? 0.28 : 0.86 })}
              >
                <div>
                  <strong>4. Dissent Pruning (BMS)</strong>
                  <span>−½ Π_bms Δs² → unlocks Tribes</span>
                </div>
                <span className="sr-toggle-pill">{bmsOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row${deferralOn ? " on" : ""}`}
                onClick={() =>
                  onChangeParams({
                    certaintyFeedback: deferralOn ? 0 : 0.92,
                    realityExposure: deferralOn ? 0.20 : 0.78,
                  })
                }
              >
                <div>
                  <strong>5. Certainty Deferral (α)</strong>
                  <span>+α ln(σᵢ²/σⱼ²) → unlocks Pyramids</span>
                </div>
                <span className="sr-toggle-pill">{deferralOn ? "ON" : "OFF"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row lens${lensOn ? " on" : ""}`}
                onClick={() => onChangeParams({ authorityElevation: !lensOn })}
              >
                <div>
                  <strong>Visual Lens: Tree Layout</strong>
                  <span>OFF = Free Space (Hierarchy {Math.round(m.hierarchyAsymmetry * 100)}%)</span>
                </div>
                <span className="sr-toggle-pill">{lensOn ? "TREE" : "FREE"}</span>
              </button>
            </div>

            <div className="sr-inline-pair">
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("wedge")}
              >
                ⚡ Wedge
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("prophet")}
              >
                ⚡ Prophet
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("edge_leak")}
              >
                ⚡ Leak
              </button>
            </div>

            <button type="button" className="sr-action-btn primary" onClick={onOpenLab}>
              Open Full Zero-Scaffold Lab (Keep Live World) →
            </button>
          </div>
        )}

        {activeMorphLabel && (
          <div className="sr-essay-gliding">
            Gliding smoothly → <strong>{activeMorphLabel}</strong>
          </div>
        )}
      </div>

      {/* Footer Prev / Next navigation */}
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
