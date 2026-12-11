import { useState } from "react";
import type {
  EmergentEventKind,
  EmergentParams,
  EmergentSnapshot,
} from "../engine/emergentEngine";
import type { EmergentTransitionRequest } from "./EmergentLabPanel";

interface Props {
  params: EmergentParams;
  snapshot: EmergentSnapshot;
  activeMorphLabel: string | null;
  onTransitionTo: (req: EmergentTransitionRequest) => void;
  onChangeParams: (patch: Partial<EmergentParams>, reset?: boolean) => void;
  onTriggerEvent: (kind: EmergentEventKind) => void;
  onOpenLab: () => void;
  onResetFreshSeed: () => void;
}

interface SeamChapter {
  id: string;
  num: string;
  tag: "pure" | "seam" | "lens";
  tagLabel: string;
  title: string;
  lead: string;
  body: string;
  formula?: string;
}

const CHAPTERS: SeamChapter[] = [
  {
    id: "free",
    num: "01",
    tag: "pure",
    tagLabel: "Pure Active Inference",
    title: "What Minimizing F Gives You For Free",
    lead: "24 completely exchangeable minds. Zero roles, zero tree slots, zero hidden index advantage.",
    body: "Each mind simply reduces prediction error against its local k = 8 neighbors and a roving predator. Coherent murmuration flight, lateral evasion waves, and calm consensus emerge purely from gradient descent on Variational Free Energy F.",
    formula: "dbᵢ/dt = −κ ∂Fᵢ/∂bᵢ  ·  k = 8 local peers",
  },
  {
    id: "tribes",
    num: "02",
    tag: "seam",
    tagLabel: "Seam #1 · Model Selection",
    title: "Dissent Intolerance Splits One Flock Into Two",
    lead: "No camp IDs exist — and neither Blue (−1) nor Red (+1) has any privileged status.",
    body: "Raise Bayesian Model Selection sharpness (Intolerance of Dissent) plus a symmetric two-pole mixture prior. When peers disagree too sharply, pairwise trust Wᵢⱼ collapses and the single murmuration spontaneously fissions into opposing orbiting camps.",
    formula: "ℓᵢⱼ* = C₀ − ½ Π_bms (sᵢ − sⱼ)²",
  },
  {
    id: "symmetry",
    num: "03",
    tag: "seam",
    tagLabel: "Seam #2 · The Symmetry Wall",
    title: "Why Pure BMS Can Never Build a Hierarchy",
    lead: "Disagreement (sᵢ − sⱼ)² is strictly symmetric — swap i and j and nothing changes.",
    body: "With Trust in Certainty (α) at 0%, even huge reality exposure stays permanently flat. Add one Bayesian term — deferring to lower-variance minds via α ln(σᵢ²/σⱼ²) — and whichever random mind sits in the sheltered interior crowns itself Apex.",
    formula: "ℓᵢⱼ* = C₀ − ½ Π_bms (sᵢ − sⱼ)² + α ln(σᵢ² / σⱼ²)",
  },
  {
    id: "pimo",
    num: "04",
    tag: "pure",
    tagLabel: "Emerges From F Alone",
    title: "PIMO Masks Need Zero 'Hypocrisy Rule'",
    lead: "Private doubt behind a public mask falls straight out of competing precisions.",
    body: "Glide the Emerald Counter-Reality Beacon onto an outer leaf. Direct empirical error pulls private belief bᵢ toward the opposite pole, while deference to a sheltered mentor holds public speech sᵢ loyal — splitting inner core from outer rim with violet tension.",
    formula: "dsᵢ/dt = −κ_s [ Π_auth (sᵢ − bᵢ) + Σⱼ Wᵢⱼ² (sᵢ − sⱼ) ]",
  },
  {
    id: "coup",
    num: "05",
    tag: "seam",
    tagLabel: "Seam #3 · Path-Dependent Coup",
    title: "Dethrone the Apex — And Watch the Coup Stick",
    lead: "Because no agent ID is hardwired as leader, shattering the filter bubble changes history.",
    body: "Move Counter-Reality straight onto the self-made Apex. Its variance σ² spikes, subordinates flip their Bayes ratio and re-parent under a newly sheltered mind, and even after you turn Reality completely OFF, the overthrown former leader stays dethroned.",
  },
  {
    id: "ledger",
    num: "06",
    tag: "lens",
    tagLabel: "Honest Seam Ledger",
    title: "Pure AIF vs. Model Priors vs. Visual Lens",
    lead: "Every simulation hides choices. Here is the exact boundary in Zero-Scaffold.",
    body: "Toggle between Tree Layout and Free Space below to prove that hierarchy lives inside the directed trust matrix Wᵢⱼ — the vertical canopy is strictly a visualization lens, not a seating chart driving the physics.",
  },
];

export function SeamsEssayPanel({
  params,
  snapshot,
  activeMorphLabel,
  onTransitionTo,
  onChangeParams,
  onTriggerEvent,
  onOpenLab,
  onResetFreshSeed,
}: Props) {
  const [stepIdx, setStepIdx] = useState(0);
  const ch = CHAPTERS[stepIdx];
  const m = snapshot.metrics;
  const apex = m.apexId >= 0 ? snapshot.agents[m.apexId] : null;
  const meanSpeed =
    snapshot.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) /
    Math.max(1, snapshot.agents.length);

  const goTo = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(CHAPTERS.length - 1, nextIdx));
    setStepIdx(clamped);
  };

  return (
    <aside className="sr-sidebar sr-essay-panel">
      <div className="sr-kicker">Interactive Field Essay · Live Physics</div>
      <h2 className="sr-chapter-title">Where Are the Seams?</h2>

      {/* Stepper pips matching Guided Tour design language */}
      <div className="sr-chapter-pips" role="tablist" aria-label="Essay sections" style={{ marginTop: 10 }}>
        {CHAPTERS.map((item, idx) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={idx === stepIdx}
            className={`sr-pip${idx === stepIdx ? " active" : idx < stepIdx ? " done" : ""}`}
            onClick={() => goTo(idx)}
            title={`${item.num}. ${item.title}`}
          >
            {item.num}
          </button>
        ))}
      </div>

      {/* Scrollable active essay section */}
      <div className="sr-controls-scroll sr-essay-body">
        <div className="sr-essay-head">
          <span className={`sr-seam-badge ${ch.tag}`}>{ch.tagLabel}</span>
          <h3>{ch.title}</h3>
          <p className="sr-essay-lead">{ch.lead}</p>
        </div>

        <p className="sr-essay-prose">{ch.body}</p>

        {ch.formula && <div className="sr-essay-formula">{ch.formula}</div>}

        {/* Playable Live Experiments per chapter (ZERO reset — pure smooth dial glides!) */}
        <div className="sr-essay-actions">
          {ch.id === "free" && (
            <>
              <button
                type="button"
                className="sr-action-btn primary"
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
                    duration: 2.5,
                  })
                }
              >
                Glide to Living Flock (α = 0%) →
              </button>
              <div className="sr-essay-readout">
                <span>
                  Speed <strong>{meanSpeed.toFixed(2)}</strong>
                </span>
                <span>
                  Hierarchy <strong>{Math.round(m.hierarchyAsymmetry * 100)}%</strong>
                </span>
                <span>
                  Tiers <strong>{m.treeDepth + 1}</strong>
                </span>
              </div>
            </>
          )}

          {ch.id === "tribes" && (
            <>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() =>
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
                    duration: 2.6,
                  })
                }
              >
                1. Glide Laws → High Dissent Intolerance (86%)
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("wedge")}
              >
                2. ⚡ Trigger Wedge Issue Event (Kick Off Split!)
              </button>
              <div className="sr-essay-readout">
                <span>
                  Dissent <strong>{Math.round(params.bmsSelectivity * 100)}%</strong>
                </span>
                <span>
                  Clusters <strong>{m.clusterCount}</strong>
                </span>
                <span>
                  Hierarchy <strong>{Math.round(m.hierarchyAsymmetry * 100)}%</strong>
                </span>
              </div>
            </>
          )}

          {ch.id === "symmetry" && (
            <>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
                    id: "flat",
                    label: "Flat Equals (α=0)",
                    target: {
                      certaintyFeedback: 0,
                      bmsSelectivity: 0.22,
                      conformityCost: 0.20,
                      realityExposure: 0.72,
                      beaconActive: false,
                    },
                    duration: 2.3,
                  })
                }
              >
                1. High Exposure, α = 0% (Stays Flat)
              </button>
              <button
                type="button"
                className="sr-action-btn primary"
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
                    duration: 2.8,
                  })
                }
              >
                2. Bayes Deferral α → 92% (Tree Forms) →
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() => onTriggerEvent("prophet")}
              >
                ⚡ Trigger Prophet (Test Current α)
              </button>
              <button type="button" className="sr-action-btn" onClick={onResetFreshSeed}>
                Reshuffle Seed (New Random Apex)
              </button>
              <div className="sr-essay-readout">
                <span>
                  Apex <strong>{apex ? `#${apex.id}` : "None"}</strong>
                </span>
                <span>
                  Apex σ² <strong>{apex ? apex.sigma2.toFixed(2) : "—"}</strong>
                </span>
                <span>
                  Shelter{" "}
                  <strong>{apex ? `${Math.round((1 - apex.exposure) * 100)}%` : "—"}</strong>
                </span>
              </div>
            </>
          )}

          {ch.id === "pimo" && (
            <>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => onTriggerEvent("edge_leak")}
              >
                ⚡ Trigger Reality Leak on an Outer Leaf →
              </button>
              <div className="sr-essay-readout">
                <span>
                  PIMO Minds <strong style={{ color: "#d8b4fe" }}>{m.pimoCount}</strong>
                </span>
                <span>
                  Conformity <strong>{Math.round(params.conformityCost * 100)}%</strong>
                </span>
                <span>
                  Out <strong>{m.isolatedCount}</strong>
                </span>
              </div>
            </>
          )}

          {ch.id === "coup" && (
            <>
              <button
                type="button"
                className="sr-action-btn primary"
                onClick={() => onTriggerEvent("expose_apex")}
              >
                1. ⚡ Trigger Expose Apex Event (Shatter Filter Bubble!) →
              </button>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onTransitionTo({
                    id: "pyramid",
                    label: "Remove Reality (Test Hysteresis)",
                    target: {
                      certaintyFeedback: 0.92,
                      bmsSelectivity: 0.34,
                      conformityCost: 0.82,
                      realityExposure: 0.78,
                      beaconActive: false,
                    },
                    duration: 1.6,
                  })
                }
              >
                2. Turn Counter-Reality OFF (Watch Coup Stick!)
              </button>
              <div className="sr-essay-readout">
                <span>
                  Current Apex <strong style={{ color: "#fcd34d" }}>{apex ? `#${apex.id}` : "—"}</strong>
                </span>
                <span>
                  Apex σ² <strong>{apex ? apex.sigma2.toFixed(2) : "—"}</strong>
                </span>
                <span>
                  Exposure <strong>{apex ? `${Math.round(apex.exposure * 100)}%` : "—"}</strong>
                </span>
              </div>
            </>
          )}

          {ch.id === "ledger" && (
            <>
              <div className="sr-ledger-list">
                <div className="sr-ledger-row">
                  <span className="sr-prov pure">Pure F</span>
                  <span>Belief/mask descent, PIMO split, BMS pruning, local flocking</span>
                </div>
                <div className="sr-ledger-row">
                  <span className="sr-prov prior">Model Priors</span>
                  <span>
                    k = 8 channels, α ln(σᵢ²/σⱼ²) deferral, 2-pole mixture, filter-bubble exposure
                  </span>
                </div>
                <div className="sr-ledger-row">
                  <span className="sr-prov bolted">Visual Lens</span>
                  <span>Vertical Tree Layout fan (toggle Free Space to prove it!)</span>
                </div>
              </div>
              <button
                type="button"
                className="sr-action-btn"
                onClick={() =>
                  onChangeParams({ authorityElevation: !params.authorityElevation })
                }
              >
                {params.authorityElevation
                  ? "Switch to Free Space (Proof: Hierarchy Stays 100%!) →"
                  : "Return to Tree Layout →"}
              </button>
              <button type="button" className="sr-action-btn primary" onClick={onOpenLab}>
                Open Full Zero-Scaffold Sliders (Keep Live State) →
              </button>
            </>
          )}
        </div>

        {activeMorphLabel && (
          <div className="sr-essay-gliding">
            Gliding dials live → <strong>{activeMorphLabel}</strong>
          </div>
        )}
      </div>

      {/* Footer Prev / Next navigation */}
      <div className="sr-essay-nav">
        <button
          type="button"
          className="sr-tl-btn"
          disabled={stepIdx === 0}
          onClick={() => goTo(stepIdx - 1)}
        >
          ← Back
        </button>
        <span className="sr-essay-counter">
          {stepIdx + 1} / {CHAPTERS.length}
        </span>
        {stepIdx < CHAPTERS.length - 1 ? (
          <button type="button" className="sr-tl-btn primary" onClick={() => goTo(stepIdx + 1)}>
            Next Seam →
          </button>
        ) : (
          <button type="button" className="sr-tl-btn primary" onClick={onOpenLab}>
            Play Free →
          </button>
        )}
      </div>
    </aside>
  );
}
