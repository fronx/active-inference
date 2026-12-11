import { useCallback, useEffect, useRef, useState } from "react";
import {
  clamp,
  type FieldAgent,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import type { ViewProjection } from "./FieldCanvas";
import { GlideProgressBar, type GlideViewState } from "./GlideProgressBar";
import { LabSidebar } from "./LabSidebar";
import { LiveEquationCard, type EqToken } from "./LiveEquation";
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
  stepIdx: number;
  onSelectStepIdx: (idx: number) => void;
  params: FieldParams;
  snapshot: FieldSnapshot;
  W: Float64Array;
  selectedId: number | null;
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
  onAddInfluence: () => void;
  onClearInfluences: () => void;
  onHealAll: () => void;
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
    num: "Lab",
    badgeKind: "pure",
    badge: "Interactive Lab",
    title: "Spirit Lab · Flocks, Plurality, Tribes & Pyramids",
    summary:
      "Play with all continuous laws, preset glides, events & influences for 24 identical agents — then step through 02–10 to build the math one ingredient at a time.",
  },
  {
    id: "error",
    num: "02",
    badgeKind: "pure",
    badge: "Ingredient 1 · Perception",
    title: "Prediction Error & Precision",
    summary:
      "Start with ONE agent sensing reality. Mismatch (b − y) forms a parabola bowl F(b); precision Π sets its steepness. Perception simply rolls downhill to minimize surprise.",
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
      "Here is the ‘Active’ in Active Inference: an individual can also adjust its public speech sᵢ. Slide ONE dial below to watch honest speech split into a violet PIMO mask (b ≠ s).",
    formula: "dsᵢ/dt = −∂Fᵢ/∂sᵢ   (inner belief ≠ outer mask)",
  },
  {
    id: "bms",
    num: "05",
    badgeKind: "seam",
    badge: "Ingredient 4 · Model Selection",
    title: "Choosing Who Belongs to Your World",
    summary:
      "Add ONE social gate: each agent scores a peer’s speech sⱼ against its own private model bᵢ. When mismatch grows too sharp, trust Wᵢⱼ drops off a sigmoid cliff.",
    formula: "ℓᵢⱼ* = C₀ − ½ Π_bms ‖bᵢ − sⱼ‖²   ·   Wᵢⱼ = σ(ℓᵢⱼ)",
  },
  {
    id: "plural",
    num: "06",
    badgeKind: "seam",
    badge: "Ingredient 5 · 2D Space vs Binary Axis",
    title: "2D Plurality vs Binary Collapse",
    summary:
      "In open 2D belief space (ℝ²), dissent creates 3+ complementary bundles (‘coherence without consensus’). Turn ON the explicit Binary Worldview prior to watch 360° plurality flatten into Us-vs-Them.",
    formula: "Binary Prior = 0% (ℝ² Plurality) → 100% (±e₁ Tribes)",
  },
  {
    id: "deferral",
    num: "07",
    badgeKind: "seam",
    badge: "Ingredient 6 · Certainty Deferral",
    title: "How Pyramids & Coups Self-Assemble",
    summary:
      "Disagreement ‖Δb‖² alone stays flat. Add ONE Bayesian ratio — deferring to sharper (lower-σ²) certainty — and a random interior individual crowns itself Apex.",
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

function computeLiveTokens(
  lessonId: string,
  a: FieldAgent,
  snapshot: FieldSnapshot,
  params: FieldParams,
  W: Float64Array,
): EqToken[] | null {
  const m = snapshot.metrics;
  const N = snapshot.agents.length;
  const piWorld = clamp(a.piExt, 0.25, 6.0);
  const worldErr = Math.hypot(a.bx - a.targetBx, a.by - a.targetBy);

  if (lessonId === "error") {
    const fW = 0.5 * piWorld * worldErr * worldErr;
    return [
      {
        sym: "F(b)",
        val: fW.toFixed(2),
        color: "#38bdf8",
        name: "Variational Free Energy",
        meaning: "Current surprise — perception rolls downhill to shrink F toward 0.",
      },
      { sym: " = ½ · " },
      {
        sym: "Π",
        val: piWorld.toFixed(1),
        color: "#67e8f9",
        name: "World Precision (1/σ²)",
        meaning: "Trust weight on external evidence — steepens the bowl so Reality pulls harder.",
      },
      { sym: " · " },
      {
        sym: "‖b − y‖²",
        val: `${worldErr.toFixed(2)}²`,
        color: "#f8fafc",
        name: "Squared Prediction Error",
        meaning: "Gap between private belief b and empirical world signal y.",
      },
    ];
  }

  if (lessonId === "tension") {
    let socSq = 0;
    let wSum = 0;
    for (let j = 0; j < N; j++) {
      if (j === a.id || !snapshot.agents[j].alive) continue;
      const wij = W[a.id * N + j];
      if (wij > 0.08) {
        socSq += wij * ((a.bx - snapshot.agents[j].sx) ** 2 + (a.by - snapshot.agents[j].sy) ** 2);
        wSum += wij;
      }
    }
    const peerTerm = wSum > 0.05 ? 0.5 * (2.4 / (wSum + 0.9)) * socSq : 0;
    const worldTerm = 0.5 * piWorld * worldErr * worldErr;
    return [
      {
        sym: "Fᵢ",
        val: (worldTerm + peerTerm).toFixed(2),
        color: "#f8fafc",
        name: "Combined Free Energy",
        meaning: "Sum of both bowls — stays lifted above 0 (F_min > 0) when World and Peers disagree.",
      },
      { sym: " = " },
      {
        sym: "½ Π_w‖b−y‖²",
        val: worldTerm.toFixed(2),
        color: "#e2e8f0",
        name: "World Bowl",
        meaning: "Pull from empirical Reality signal y.",
      },
      { sym: " + " },
      {
        sym: "½ Σ Wᵢⱼ‖b−sⱼ‖²",
        val: peerTerm.toFixed(2),
        color: "#fb7185",
        name: "Trusted Peers Bowl",
        meaning: "Pull from what your trusted local neighbors say publicly (sⱼ).",
      },
    ];
  }

  if (lessonId === "action") {
    return [
      {
        sym: "dsᵢ/dt",
        val: `split ${Math.round(a.maskGap * 100)}%`,
        color: "#d8b4fe",
        name: "Active Mask Update",
        meaning: "Instead of changing inner belief bᵢ, an agent adjusts its public speech sᵢ directly.",
      },
      { sym: " = −" },
      {
        sym: "Π_a(s−b)",
        val: (1.55 * a.maskGap * 2).toFixed(2),
        color: "#38bdf8",
        name: "Authenticity Pull",
        meaning: "Internal strain pulling your mask back toward what you privately believe.",
      },
      { sym: " − " },
      {
        sym: "Π_c(s−s̄)",
        val: `${Math.round(params.conformityCost * 100)}%`,
        color: "#fb7185",
        name: "Conformity Cost",
        meaning: "Social penalty for expressing heresy against trusted peers.",
      },
    ];
  }

  if (lessonId === "bms") {
    const sel = clamp(params.bmsSelectivity, 0, 1);
    const piBms = 0.45 + 48.0 * sel * sel * sel * sel;
    const cPrior = 1.28 - 0.96 * sel;
    let diffSum = 0;
    let cnt = 0;
    for (let j = 0; j < N; j++) {
      if (j === a.id || !snapshot.agents[j].alive) continue;
      diffSum += Math.hypot(a.bx - snapshot.agents[j].sx, a.by - snapshot.agents[j].sy);
      cnt += 1;
    }
    const meanD = cnt > 0 ? diffSum / cnt : 0;
    return [
      {
        sym: "Wᵢⱼ",
        val: a.outTrust.toFixed(2),
        color: "#38bdf8",
        name: "Pairwise Trust",
        meaning: "Probability [0..1] that peer j belongs to your generative model.",
      },
      { sym: " = σ(" },
      {
        sym: "C₀",
        val: cPrior.toFixed(2),
        color: "#94a3b8",
        name: "Baseline Openness",
        meaning: "Prior log-odds of trusting a neighbor before disagreement is measured.",
      },
      { sym: " − ½ " },
      {
        sym: "Π_bms",
        val: piBms.toFixed(1),
        color: "#fbbf24",
        name: "Intolerance Steepness",
        meaning: "Controls how sharply disagreement pushes trust off the sigmoid cliff.",
      },
      { sym: " " },
      {
        sym: "‖bᵢ−sⱼ‖²",
        val: `${meanD.toFixed(2)}²`,
        color: "#fda4af",
        name: "Private-vs-Spoken Mismatch",
        meaning: "Your own internal model bᵢ compared against neighbor j’s spoken signal sⱼ.",
      },
      { sym: ")" },
    ];
  }

  if (lessonId === "plural") {
    return [
      {
        sym: "bᵢ ∈ ℝ²",
        val: `Spread ${Math.round(m.dimensionality * 100)}%`,
        color: "#67e8f9",
        name: "2D Semantic Plane",
        meaning: "360° open belief compass supporting 3+ complementary Plurality bundles.",
      },
      { sym: "  ·  " },
      {
        sym: "Binary Prior",
        val: `${Math.round(params.binaryPrior * 100)}%`,
        color: "#fda4af",
        name: "Either-Or Axis Collapse",
        meaning: "Explicit prior that flattens 360° diversity onto the 1D ±e₁ Us-vs-Them axis.",
      },
    ];
  }

  if (lessonId === "deferral") {
    const alive = snapshot.agents.filter((x) => x.alive);
    const sorted = [...alive].sort((x, y) => x.sigma2 - y.sigma2);
    const topSig2 = sorted[0]?.sigma2 ?? 0.04;
    const leafSig2 = sorted[sorted.length - 1]?.sigma2 ?? 0.65;
    const bonus = params.certaintyFeedback * 2.1 * Math.log(leafSig2 / Math.max(0.012, topSig2));
    return [
      {
        sym: "Δℓᵢⱼ",
        val: `${bonus >= 0 ? "+" : ""}${bonus.toFixed(1)}`,
        color: "#fcd34d",
        name: "Asymmetric Trust Shift",
        meaning: "Positive = uncertain leaf defers upward; negative = certain Apex ignores upward.",
      },
      { sym: " = +" },
      {
        sym: "α",
        val: params.certaintyFeedback.toFixed(2),
        color: "#fbbf24",
        name: "Certainty Deferral",
        meaning: "How strongly agents defer to peers with sharper (lower-σ²) confidence.",
      },
      { sym: " · ln(" },
      {
        sym: "σᵢ²",
        val: leafSig2.toFixed(2),
        color: "#38bdf8",
        name: "Exposed Variance",
        meaning: "Wide uncertainty bell of an outer, reality-facing individual.",
      },
      { sym: " / " },
      {
        sym: "σⱼ²",
        val: topSig2.toFixed(2),
        color: "#fde68a",
        name: "Sheltered Variance",
        meaning: "Narrow, high-certainty bell of an insulated interior individual.",
      },
      { sym: ")" },
    ];
  }

  if (lessonId === "gpi") {
    const win = a.plan?.socialPolicies.find((p) => p.id === a.plan?.winningSocial);
    return [
      {
        sym: "G(π)",
        val: win ? (win.risk - win.infoGain).toFixed(1) : "OFF",
        color: "#67e8f9",
        name: "Expected Free Energy",
        meaning: "Score for an imagined future policy π — lower G(π) wins softmax selection.",
      },
      { sym: " = " },
      {
        sym: "Risk(π)",
        val: win ? win.risk.toFixed(1) : "—",
        color: "#fda4af",
        name: "Pragmatic Risk",
        meaning: "Predicted future predator collision or social shunning cost.",
      },
      { sym: " − " },
      {
        sym: "InfoGain(π)",
        val: win ? win.infoGain.toFixed(1) : "—",
        color: "#6ee7b7",
        name: "Epistemic Curiosity",
        meaning: "Expected uncertainty reduction ½ ln(1 + σ² Π) from probing Counter-Reality.",
      },
    ];
  }

  if (lessonId === "reciprocal") {
    return [
      {
        sym: "χ",
        val: `${Math.round(params.predatorSusceptibility * 100)}%`,
        color: "#6ee7b7",
        name: "Predator Susceptibility",
        meaning: "Lets the group’s Active Inference pull convert an external Predator’s belief & pacify it.",
      },
      { sym: ": bₚ→b̄  ·  " },
      {
        sym: "ρ",
        val: `${Math.round(params.apostateDrive * 100)}%`,
        color: "#fb923c",
        name: "Apostate Drive",
        meaning: "Drives a shunned PIMO → POMO outcast back into the canopy as a counter-predator.",
      },
      { sym: ": POMO→Pred" },
    ];
  }

  return null;
}

interface GoalItem {
  id: string;
  label: string;
}

interface StepCoachMeta {
  title: string;
  hint: string;
  goals: GoalItem[];
}

const STEP_COACH: Record<string, StepCoachMeta> = {
  apps: {
    title: "Glide Between Collective Forms",
    hint: "Watch 24 identical agents morph across regimes with zero reset — then grab & scrub the Glide bar as the dials move live.",
    goals: [
      { id: "apps_forms", label: "Try 2 preset glides (e.g. Plurality + Pyramid)" },
    ],
  },
  error: {
    title: "Pull the Energy Bowl",
    hint: "The parabola steepens with precision Π. Pull the ball uphill & release, then drop Counter-Reality to bend a live agent.",
    goals: [
      { id: "error_probe", label: "Drag the glowing ball up the bowl wall & let go" },
      { id: "error_leak", label: "Drop Counter-Reality (⚡) and slide World Precision" },
    ],
  },
  tension: {
    title: "Lift the Energy Floor",
    hint: "When world evidence opposes trusted mentors, the combined minimum lifts above zero (F_min > 0) — pure cognitive dissonance.",
    goals: [
      {
        id: "tension_floor",
        label: "Pull an outer leaf in Belief Space (PiP or ⚡) until F_min > 0.15",
      },
    ],
  },
  action: {
    title: "Stretch a PIMO Mask",
    hint: "When speaking truth costs social belonging, public speech s splits away from private belief b.",
    goals: [
      { id: "action_probe", label: "Drag b or s inside the diagram to stretch the violet cord" },
      { id: "action_pimo", label: "Spawn a live violet PIMO mask on the canvas (PIMO ≥ 1)" },
    ],
  },
  bms: {
    title: "Cross the Trust Cliff",
    hint: "Above high Intolerance (Π_bms), small disagreement tips pairwise trust Wᵢⱼ straight off the sigmoid cliff.",
    goals: [
      { id: "bms_probe", label: "Drag the probe across the sigmoid cliff until W < 0.25" },
      { id: "bms_split", label: "Fire ⚡ Divergence Shock at 86% to split into 2+ clusters" },
    ],
  },
  plural: {
    title: "Flatten 360° → Binary Axis",
    hint: "Coherence without consensus thrives in 2D Plurality; adding an explicit Either-Or prior collapses it onto ±e₁.",
    goals: [
      { id: "plural_2d", label: "Open 2D Plurality (2+ bundles, spread > 30%)" },
      { id: "plural_1d", label: "Collapse onto ±e₁ (dial Binary Worldview ≥ 80%)" },
    ],
  },
  deferral: {
    title: "Flip Epistemic Authority",
    hint: "Uncertain outer leaves defer upward to sheltered low-σ² certainty. Expose the Apex to witness permanent coup hysteresis.",
    goals: [
      { id: "def_bells", label: "Drag the bell widths inside the diagram to flip Δℓ’s sign" },
      { id: "def_coup", label: "Hit ⚡ Expose Apex and watch a new Apex take the crown" },
    ],
  },
  gpi: {
    title: "See Imagined Futures",
    hint: "Multi-step G(π) trades pragmatic predator risk against epistemic curiosity — watch cyan PRED t+0.6s intercept arcs.",
    goals: [
      { id: "gpi_raid", label: "Run ⚡ Predator Raid with G(π) ON" },
    ],
  },
  reciprocal: {
    title: "Test Reciprocal Backlash",
    hint: "Predators can be converted by a confident group, while shunned PIMO dissenters can radicalize into counter-predators.",
    goals: [
      { id: "rec_convert", label: "Convert an external Predator into a companion (Tamed)" },
      { id: "rec_apostate", label: "Birth an endogenous Apostate (PIMO → POMO → Apostate)" },
    ],
  },
  compose: {
    title: "Sculpt Your Own Regime",
    hint: "Every collective form is just a combination of these building blocks — toggle bricks here, then jump back into Spirit Lab.",
    goals: [
      { id: "comp_toggle", label: "Toggle at least 2 equation bricks ON/OFF" },
    ],
  },
};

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
  stepIdx,
  onSelectStepIdx,
  params,
  snapshot,
  W,
  selectedId,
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
  onAddInfluence,
  onClearInfluences,
  onHealAll,
  onResetLesson,
  onResetFreshSeed,
}: Props) {
  const safeStepIdx = clamp(stepIdx, 0, LESSONS.length - 1);
  const [doneGoals, setDoneGoals] = useState<Record<string, boolean>>({});
  const [dismissedSteps, setDismissedSteps] = useState<Record<string, boolean>>({});
  const [muteAllCoach, setMuteAllCoach] = useState(false);
  const [bubbleTop, setBubbleTop] = useState(142);
  const actionAnchorRef = useRef<HTMLDivElement | null>(null);
  const scrollBodyRef = useRef<HTMLDivElement | null>(null);
  const triedFormsRef = useRef<Set<string>>(new Set());
  const toggledBricksRef = useRef<Set<string>>(new Set());
  const apexBeforeCoupRef = useRef<number>(-1);
  const prevStepIdxRef = useRef<number>(safeStepIdx);
  const hasGlide = Boolean(glideView);

  const measureAnchor = useCallback(() => {
    const el = actionAnchorRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const vh = typeof window !== "undefined" ? window.innerHeight : 900;
    // Align bubble arrow cleanly to the upper third of the active interactive widget, never hitting zoom pill or timeline!
    const targetTop = rect.top + Math.min(rect.height * 0.28, 36) - 24;
    setBubbleTop(clamp(Math.round(targetTop), 118, Math.max(128, vh - 252)));
  }, []);

  useEffect(() => {
    const raf = window.requestAnimationFrame(measureAnchor);
    window.addEventListener("resize", measureAnchor);
    return () => {
      window.cancelAnimationFrame(raf);
      window.removeEventListener("resize", measureAnchor);
    };
  }, [safeStepIdx, hasGlide, measureAnchor]);

  const markGoal = useCallback((id: string) => {
    setDoneGoals((prev) => (prev[id] ? prev : { ...prev, [id]: true }));
  }, []);

  const lesson = LESSONS[safeStepIdx];
  const isLab = safeStepIdx === 0;
  const m = snapshot.metrics;

  // Auto-check live simulation goals for the currently active lesson!
  useEffect(() => {
    const id = lesson.id;
    if (id === "tension") {
      // Check if any alive mind has strong competing strain (freeEnergy > 0.24 while under beacon)
      const strained = snapshot.agents.some(
        (ag) => ag.alive && ag.piExt > 1.0 && ag.freeEnergy > 0.22,
      );
      if (strained) markGoal("tension_floor");
    } else if (id === "action") {
      if (m.pimoCount >= 1) markGoal("action_pimo");
    } else if (id === "bms") {
      if (params.bmsSelectivity >= 0.72 && m.clusterCount >= 2) markGoal("bms_split");
    } else if (id === "plural") {
      if (params.binaryPrior <= 0.2 && m.clusterCount >= 2 && m.dimensionality > 0.28) {
        markGoal("plural_2d");
      }
      if (params.binaryPrior >= 0.8 && m.dimensionality < 0.26) {
        markGoal("plural_1d");
      }
    } else if (id === "deferral") {
      if (
        apexBeforeCoupRef.current >= 0 &&
        m.apexId >= 0 &&
        m.apexId !== apexBeforeCoupRef.current
      ) {
        markGoal("def_coup");
      }
    } else if (id === "gpi") {
      if (params.enablePlanning && snapshot.beacon.active && snapshot.beacon.mode === "predator") {
        markGoal("gpi_raid");
      }
    } else if (id === "reciprocal") {
      if (snapshot.beacon.active && snapshot.beacon.mode === "predator" && snapshot.beacon.predConverted) {
        markGoal("rec_convert");
      }
      if (m.apostateCount >= 1) markGoal("rec_apostate");
    }
  }, [lesson.id, snapshot, params, m, markGoal]);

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

  const enterLesson = useCallback(
    (nextIdx: number) => {
      const clamped = Math.max(0, Math.min(LESSONS.length - 1, nextIdx));
      onSelectStepIdx(clamped);
    },
    [onSelectStepIdx],
  );

  // Smoothly glide into any Math Tour step (02–10) whether chosen via top bar, pills, or coachmark CTA.
  // Returning to Step 0 (Spirit Lab) preserves the live physics seamlessly with zero reset!
  useEffect(() => {
    if (prevStepIdxRef.current === safeStepIdx) return;
    prevStepIdxRef.current = safeStepIdx;
    const next = LESSONS[safeStepIdx];
    if (!next || next.id === "apps") return;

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
        label: "Ingredient 5: 2D Plurality",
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
  }, [safeStepIdx, onChangeParams, onSelectAgent, onTransitionTo]);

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

  const liveEqTokens = computeLiveTokens(lesson.id, focalAgent, snapshot, params, W);
  const stepCoach = STEP_COACH[lesson.id];
  const stepGoals = stepCoach?.goals ?? [];
  const stepDoneCount = stepGoals.filter((g) => doneGoals[g.id]).length;
  const stepAllDone = stepGoals.length > 0 && stepDoneCount === stepGoals.length;
  const coachVisible = Boolean(stepCoach) && !muteAllCoach && !dismissedSteps[lesson.id];

  const noteForm = (formId: string) => {
    triedFormsRef.current.add(formId);
    if (triedFormsRef.current.size >= 2) markGoal("apps_forms");
  };

  const noteBrick = (brickId: string) => {
    toggledBricksRef.current.add(brickId);
    if (toggledBricksRef.current.size >= 2) markGoal("comp_toggle");
  };

  const isStepComplete = (lessonId: string) => {
    const list = STEP_COACH[lessonId]?.goals;
    return Boolean(list && list.length > 0 && list.every((g) => doneGoals[g.id]));
  };

  return (
    <>
      <aside className="sr-sidebar sr-learn-panel">
        <div className="sr-sidebar-top-row">
          <h2 className="sr-chapter-title">{isLab ? "Spirit Lab" : "Math Tour"}</h2>
          {isLab ? (
            <div className="sr-lab-head-right">
              {!coachVisible && stepCoach && (
                <button
                  type="button"
                  className="sr-lesson-tip-btn"
                  onClick={() => {
                    setMuteAllCoach(false);
                    setDismissedSteps((prev) => ({ ...prev, [lesson.id]: false }));
                  }}
                  title="Show onboarding tip for Spirit Lab"
                >
                  ? Tip
                </button>
              )}
              <span className="sr-regime-badge">{m.regimeLabel}</span>
            </div>
          ) : (
            <span className="sr-essay-counter">{lesson.num} / 10</span>
          )}
        </div>

        <div
          className="sr-chapter-pips"
          role="tablist"
          aria-label="Spirit Lab & Active Inference Math Tour"
          style={{ marginTop: 7 }}
        >
          {LESSONS.map((item, idx) => {
            const completed = isStepComplete(item.id);
            const isLabPip = idx === 0;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={idx === safeStepIdx}
                className={`sr-pip${isLabPip ? " lab-pip" : ""}${idx === safeStepIdx ? " active" : completed ? " done" : ""}`}
                onClick={() => enterLesson(idx)}
                title={`${item.num}. ${item.title}${completed ? " ✓" : ""}`}
              >
                {isLabPip ? "Lab" : completed && idx !== safeStepIdx ? "✓" : item.num}
              </button>
            );
          })}
        </div>

        {isLab ? (
          <LabSidebar
            params={params}
            snapshot={snapshot}
            activePreset={activePreset}
            glideView={glideView}
            anchorRef={actionAnchorRef}
            onGlideScrubStart={onGlideScrubStart}
            onGlideScrub={onGlideScrub}
            onGlideScrubEnd={onGlideScrubEnd}
            onGlideToggleHold={onGlideToggleHold}
            onGlideReplay={onGlideReplay}
            onSelectPreset={onSelectPreset}
            onChangeParams={onChangeParams}
            onTransitionTo={onTransitionTo}
            onTriggerEvent={onTriggerEvent}
            onAddInfluence={onAddInfluence}
            onClearInfluences={onClearInfluences}
            onHealAll={onHealAll}
            onNoteForm={noteForm}
          />
        ) : (
          <>
            <div
              ref={scrollBodyRef}
              className="sr-controls-scroll sr-essay-body"
              onScroll={measureAnchor}
            >
              <div className="sr-essay-head">
                <div className="sr-essay-head-row">
                  <span className={`sr-seam-badge ${lesson.badgeKind}`}>{lesson.badge}</span>
                  <span className="sr-lesson-head-btns">
                    {!coachVisible && stepCoach && (
                      <button
                        type="button"
                        className="sr-lesson-tip-btn"
                        onClick={() => {
                          setMuteAllCoach(false);
                          setDismissedSteps((prev) => ({ ...prev, [lesson.id]: false }));
                        }}
                        title="Show hands-on onboarding tip for this step"
                      >
                        ? Tip
                      </button>
                    )}
                    <button
                      type="button"
                      className="sr-lesson-reset-btn"
                      onClick={handleResetCurrentLesson}
                      title={`Restore a fresh, healthy setup for Step ${lesson.num}`}
                    >
                      ↺ Reset Step
                    </button>
                  </span>
                </div>
                <h3>{lesson.title}</h3>
                <p className="sr-essay-prose">{lesson.summary}</p>
              </div>

              {liveEqTokens && <LiveEquationCard key={lesson.id} tokens={liveEqTokens} />}

              <div ref={actionAnchorRef} className="sr-lesson-anchor">
                {/* STEP 02: INGREDIENT 1 — PREDICTION ERROR & PRECISION */}
        {lesson.id === "error" && (
          <div className="sr-essay-actions">
            <FreeEnergyBowlSvg
              agent={focalAgent}
              snapshot={snapshot}
              W={W}
              mode="single"
              interactive
              onProbe={() => markGoal("error_probe")}
              onPinBelief={onPinBelief}
              onFocusAgent={(id) => onSelectAgent(id)}
            />
            <LessonSlider
              label="World Precision (Reality Exposure)"
              hint="Steepens the bowl F(b) so external evidence pulls harder"
              value={params.realityExposure}
              onChange={(v) => onChangeParams({ realityExposure: v })}
            />
            <button
              type="button"
              className="sr-action-btn primary"
              onClick={() => {
                markGoal("error_leak");
                onTriggerEvent("edge_leak");
              }}
            >
              ⚡ Drop Counter-Reality (Tilt the Bowl!)
            </button>
          </div>
        )}

        {/* STEP 03: INGREDIENT 2 — COMPETING PRIORS */}
        {lesson.id === "tension" && (
          <div className="sr-essay-actions">
            <FreeEnergyBowlSvg
              agent={focalAgent}
              snapshot={snapshot}
              W={W}
              mode="competing"
              interactive
              onPinBelief={onPinBelief}
              onFocusAgent={(id) => onSelectAgent(id)}
            />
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
              ⚡ Pull Leaf in Belief Space (Lift F_min!)
            </button>
          </div>
        )}

        {/* STEP 04: INGREDIENT 3 — ACTIVE ACTION & MASKS */}
        {lesson.id === "action" && (
          <div className="sr-essay-actions">
            <PerceptionVsActionSvg
              agent={focalAgent}
              snapshot={snapshot}
              W={W}
              interactive
              onProbe={() => markGoal("action_probe")}
            />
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
            <BmsSigmoidCliffSvg
              agent={focalAgent}
              snapshot={snapshot}
              params={params}
              W={W}
              interactive
              onProbe={(wVal) => {
                if (wVal < 0.25) markGoal("bms_probe");
              }}
            />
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
              ⚡ Fire Divergence Shock (18% Heals · 86% Splits)
            </button>
          </div>
        )}

        {/* STEP 06: INGREDIENT 5 — 2D PLURALITY VS BINARY WORLDVIEW COLLAPSE */}
        {lesson.id === "plural" && (
          <div className="sr-essay-actions">
            <BeliefCompass2DSvg snapshot={snapshot} params={params} focalId={selectedId} />
            <LessonSlider
              label="Binary Worldview Prior (Either-Or)"
              hint="0% = open 360° Plurality bundles · 100% = 1D Us-vs-Them axis"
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
                2D Plurality (0%)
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
            <PrecisionBellsSvg
              snapshot={snapshot}
              params={params}
              interactive
              onProbe={() => markGoal("def_bells")}
            />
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
                onClick={() => {
                  apexBeforeCoupRef.current = m.apexId;
                  onTriggerEvent("expose_apex");
                }}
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
                <strong>Myopic Mode (−∇F):</strong> agents only react to immediate collision error —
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
          </div>
        )}

        {/* STEP 09: INGREDIENT 8 — RECIPROCAL PREDATORS & ENDOGENOUS APOSTATES */}
        {lesson.id === "reciprocal" && (
          <div className="sr-essay-actions">
            <div className="sr-micro-slider-pair" style={{ marginTop: 0, paddingTop: 0, borderTop: "none" }}>
              <label className="sr-micro-slider" title="Group pull converts Predator's belief & drains hostility">
                <span className="sr-micro-slider-head">
                  <span>Pred. Susc. (χ)</span>
                  <strong>{Math.round(params.predatorSusceptibility * 100)}%</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={params.predatorSusceptibility}
                  onChange={(e) => onChangeParams({ predatorSusceptibility: parseFloat(e.target.value) })}
                />
              </label>
              <label className="sr-micro-slider" title="Low = humble liberator (frees POMOs) · High = rival cult leader (recruits followers)">
                <span className="sr-micro-slider-head">
                  <span>Pred. Conf.</span>
                  <strong>{Math.round(params.predatorConfidence * 100)}%</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={params.predatorConfidence}
                  onChange={(e) => onChangeParams({ predatorConfidence: parseFloat(e.target.value) })}
                />
              </label>
            </div>
            <LessonSlider
              label="Apostate Drive (ρ)"
              hint=">42% turns a shunned PIMO → POMO into a counter-predator"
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
                    predatorConfidence: 0.35,
                    apostateDrive: 0,
                  });
                  onTriggerEvent("predator_raid");
                }}
              >
                1. Convert
              </button>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => {
                  onChangeParams({
                    certaintyFeedback: 0.90,
                    bmsSelectivity: 0.74,
                    conformityCost: 0.56,
                    realityExposure: 0.76,
                    predatorSusceptibility: 0,
                    predatorConfidence: 0.96,
                    apostateDrive: 0,
                  });
                  onTriggerEvent("predator_raid");
                }}
              >
                2. Rival Leader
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
                    predatorConfidence: 0.45,
                    apostateDrive: 0.92,
                  });
                  onTriggerEvent("edge_leak");
                }}
              >
                3. Apostate
              </button>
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
                onClick={() => {
                  noteBrick("mask");
                  onChangeParams({ conformityCost: maskOn ? 0.14 : 0.92 });
                }}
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
                onClick={() => {
                  noteBrick("bms");
                  onChangeParams({ bmsSelectivity: bmsOn ? 0.24 : 0.88 });
                }}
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
                onClick={() => {
                  noteBrick("binary");
                  onChangeParams({ binaryPrior: binaryOn ? 0 : 1.0 });
                }}
              >
                <div>
                  <strong>5. Binary Worldview Prior</strong>
                  <span>OFF = 2D Plurality · ON = 1D Tribes</span>
                </div>
                <span className="sr-toggle-pill">{binaryOn ? "1D" : "2D"}</span>
              </button>

              <button
                type="button"
                className={`sr-composer-row${deferralOn ? " on" : ""}`}
                onClick={() => {
                  noteBrick("deferral");
                  onChangeParams({
                    certaintyFeedback: deferralOn ? 0 : 0.92,
                    realityExposure: deferralOn ? 0.18 : 0.78,
                  });
                }}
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
                onClick={() => {
                  noteBrick("gpi");
                  onChangeParams({ enablePlanning: !planOn });
                }}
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
                onClick={() => {
                  noteBrick("recip");
                  onChangeParams({
                    predatorSusceptibility: recipOn ? 0 : 0.85,
                    apostateDrive: recipOn ? 0 : 0.85,
                  });
                }}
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

            <button type="button" className="sr-action-btn primary" onClick={() => enterLesson(0)}>
              Back to Spirit Lab (All Dials, Events &amp; Influences) →
            </button>
          </div>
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
                onOpenLab={() => enterLesson(0)}
              />
            </div>

            <div className="sr-essay-nav">
              <button
                type="button"
                className="sr-tl-btn"
                onClick={() => enterLesson(safeStepIdx - 1)}
              >
                {safeStepIdx === 1 ? "← Spirit Lab" : "← Back"}
              </button>
              <span className="sr-essay-counter">
                {safeStepIdx + 1} / {LESSONS.length}
              </span>
              {safeStepIdx < LESSONS.length - 1 ? (
                <button
                  type="button"
                  className="sr-tl-btn primary"
                  onClick={() => enterLesson(safeStepIdx + 1)}
                >
                  Next Ingredient →
                </button>
              ) : (
                <button
                  type="button"
                  className="sr-tl-btn primary"
                  onClick={() => enterLesson(0)}
                >
                  Spirit Lab →
                </button>
              )}
            </div>
          </>
        )}
      </aside>

      {/* Floating Onboarding Coachmark Bubble (points left directly at the active interactive section!) */}
      {coachVisible && stepCoach && (
        <div
          className={`sr-onboard-bubble${stepAllDone ? " complete" : ""}`}
          style={{ top: bubbleTop }}
          role="complementary"
          aria-label={isLab ? "Onboarding tip for Spirit Lab" : `Onboarding tip for Step ${lesson.num}`}
        >
          <div className="sr-onboard-head">
            <span className="sr-onboard-kicker">
              {isLab
                ? stepAllDone
                  ? "✓ Ready for the Math"
                  : "Quick Tour · Spirit Lab"
                : stepAllDone
                  ? `✓ Step ${lesson.num} Done`
                  : `Step ${lesson.num} · ${stepDoneCount}/${stepGoals.length}`}
            </span>
            <button
              type="button"
              className="sr-close-btn"
              onClick={() =>
                setDismissedSteps((prev) => ({ ...prev, [lesson.id]: true }))
              }
              title="Dismiss tip for this step"
              aria-label="Dismiss tip"
            >
              ×
            </button>
          </div>
          <div className="sr-onboard-title">{stepCoach.title}</div>
          <p className="sr-onboard-hint">{stepCoach.hint}</p>
          <div className="sr-onboard-goals">
            {stepGoals.map((g) => {
              const done = Boolean(doneGoals[g.id]);
              return (
                <div key={g.id} className={`sr-goal-row${done ? " done" : ""}`}>
                  <span className="sr-goal-check">{done ? "✓" : "○"}</span>
                  <span>{g.label}</span>
                </div>
              );
            })}
          </div>
          <div className="sr-onboard-foot">
            {stepAllDone ? (
              isLab ? (
                <button
                  type="button"
                  className="sr-onboard-next"
                  onClick={() => enterLesson(1)}
                >
                  Start Math Tour (02 →)
                </button>
              ) : safeStepIdx < LESSONS.length - 1 ? (
                <button
                  type="button"
                  className="sr-onboard-next"
                  onClick={() => enterLesson(safeStepIdx + 1)}
                >
                  Next Ingredient →
                </button>
              ) : (
                <button
                  type="button"
                  className="sr-onboard-next"
                  onClick={() => enterLesson(0)}
                >
                  Back to Spirit Lab →
                </button>
              )
            ) : (
              <button
                type="button"
                className="sr-onboard-mute"
                onClick={() => setMuteAllCoach(true)}
              >
                Hide tips
              </button>
            )}
          </div>
        </div>
      )}
    </>
  );
}
