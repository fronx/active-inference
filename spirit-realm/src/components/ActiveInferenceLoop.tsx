import { useState } from "react";
import {
  clamp,
  type FieldAgent,
  type FieldEventKind,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import { AIF_ROLES, type AifRole } from "./mathRoles";
import { MFrac, MNorm, MOp, MVar } from "./MathTypeset";

export type LoopChapterFocus =
  | "loop"
  | "perception"
  | "action"
  | "blanket"
  | "precision"
  | "planning";

export type LoopSlotId = "world" | "sense" | "internal" | "active" | "energy";

interface LoopProps {
  focus: LoopChapterFocus;
  agent: FieldAgent;
  params: FieldParams;
  activeRole: AifRole | null;
  selectedSlot?: LoopSlotId | null;
  onHoverRole: (role: AifRole | null) => void;
  onSelectSlot?: (slot: LoopSlotId) => void;
  compactHeader?: boolean;
  large?: boolean;
}

/** Short live label showing what is currently plugged into each type hole */
function currentPlugLabels(params: FieldParams): Record<LoopSlotId, string> {
  const belief =
    params.binaryPrior > 0.55
      ? "±e₁ Binary"
      : params.binaryPrior > 0.18
        ? "ℝ² → ±e₁"
        : "ℝ² Plural";

  const gate =
    params.certaintyFeedback > 0.45
      ? "BMS + Deferral"
      : params.bmsSelectivity > 0.55
        ? "Dissent Cliff"
        : "Open Trust";

  const actionParts: string[] = ["Move"];
  if (params.conformityCost > 0.55) actionParts.push("Mask");
  if (params.enablePlanning) actionParts.push("G(π)");
  const action = actionParts.join(" + ");

  const world =
    params.beaconActive && params.beaconMode === "predator"
      ? "2D + Predator"
      : params.beaconActive && params.beaconMode === "reality"
        ? "2D + Reality"
        : "2D Arena · k=8";

  const energy = !params.enableAif
    ? "OFF (Drift)"
    : params.enablePlanning
      ? "min F & G(π)"
      : "min Fᵢ";

  return { world, sense: gate, internal: belief, active: action, energy };
}

/**
 * Minimal, Hierarchical Active Inference Loop — Composable Engineering Overview.
 *
 * Level 0 (Always Clean & Compact — 460×194):
 *   Shows ONLY the 4 pluggable Type-Hole slots around the invariant `min F` runtime:
 *     World <InteractionSpace> → Sensation <BlanketGate> → Model <BeliefSpace> → Action <ActionChannels> → World
 *   Each box displays just its Role + what is currently plugged in.
 *   Zero formula noise, zero arrow captions, zero metric clutter — click any box to drill in!
 */
export function ActiveInferenceLoop({
  focus,
  agent,
  params,
  activeRole,
  selectedSlot = null,
  onHoverRole,
  onSelectSlot,
  compactHeader = false,
  large = false,
}: LoopProps) {
  const plugs = currentPlugLabels(params);
  const aifOff = !params.enableAif;

  const slotToRole = (slot: LoopSlotId): AifRole => {
    if (slot === "sense" && (focus === "blanket" || focus === "precision")) return "precision";
    return slot;
  };

  const slotAlpha = (slot: LoopSlotId): number => {
    if (aifOff) return slot === "energy" ? 0.92 : 0.34;
    if (selectedSlot) return selectedSlot === slot ? 1 : 0.44;
    if (activeRole) {
      if (activeRole === "precision" && (slot === "sense" || slot === "internal")) return 1;
      return activeRole === slot ? 1 : 0.42;
    }
    if (focus === "loop") return 1;
    if (focus === "perception") return slot === "sense" || slot === "internal" || slot === "energy" ? 1 : 0.46;
    if (focus === "action") return slot === "internal" || slot === "active" || slot === "world" || slot === "energy" ? 1 : 0.46;
    if (focus === "blanket") return slot === "sense" || slot === "internal" ? 1 : 0.46;
    if (focus === "precision") return slot === "internal" || slot === "sense" ? 1 : 0.46;
    return slot === "active" || slot === "energy" || slot === "world" ? 1 : 0.48;
  };

  const isHighlighted = (slot: LoopSlotId): boolean => {
    if (aifOff) return false;
    if (selectedSlot) return selectedSlot === slot;
    if (activeRole) {
      if (activeRole === "precision" && slot === "sense") return true;
      return activeRole === slot;
    }
    if (focus === "perception") return slot === "sense" || slot === "internal";
    if (focus === "action") return slot === "active" || slot === "world";
    if (focus === "blanket" || focus === "precision") return slot === "sense" || slot === "internal";
    if (focus === "planning") return slot === "energy" || slot === "active";
    return false;
  };

  const arrowOpacity = (kind: "in" | "perceive" | "act" | "out"): number => {
    if (aifOff) return 0.18;
    if (selectedSlot) {
      if (kind === "in") return selectedSlot === "world" || selectedSlot === "sense" ? 0.92 : 0.25;
      if (kind === "perceive") return selectedSlot === "sense" || selectedSlot === "internal" ? 0.95 : 0.25;
      if (kind === "act") return selectedSlot === "internal" || selectedSlot === "active" ? 0.95 : 0.25;
      return selectedSlot === "active" || selectedSlot === "world" ? 0.92 : 0.25;
    }
    if (focus === "loop") return 0.85;
    if (focus === "perception") return kind === "in" || kind === "perceive" ? 0.95 : 0.24;
    if (focus === "action") return kind === "act" || kind === "out" ? 0.95 : 0.24;
    if (focus === "blanket" || focus === "precision") return kind === "in" || kind === "perceive" ? 0.92 : 0.24;
    return kind === "act" || kind === "out" ? 0.92 : 0.28;
  };

  const bindSlot = (slot: LoopSlotId) => ({
    style: { opacity: slotAlpha(slot), cursor: "pointer", transition: "opacity 150ms ease" },
    onMouseEnter: () => onHoverRole(slotToRole(slot)),
    onMouseLeave: () => onHoverRole(null),
    onClick: () => onSelectSlot?.(slot),
  });

  const mSuf = large ? "-lg" : "";
  const senseColor =
    focus === "blanket" || focus === "precision" || params.bmsSelectivity > 0.55 || params.certaintyFeedback > 0.45
      ? AIF_ROLES.precision.color
      : AIF_ROLES.sense.color;

  return (
    <div className={`sr-aif-loop-card${large ? " large" : ""}${compactHeader ? " frameless" : ""}`}>
      {!compactHeader && (
        <div className="sr-aif-loop-head">
          <span className="sr-aif-loop-title">
            Composable Loop · Agent #{agent.id}
          </span>
          <span className="sr-aif-loop-hint">
            {selectedSlot ? "Click slot again to close" : "Click any slot to inspect its interface"}
          </span>
        </div>
      )}

      <svg
        viewBox="0 0 460 196"
        className="sr-aif-loop-svg"
        role="img"
        aria-label="Minimal composable Active Inference loop: World, Sensation, Model, and Action around Free Energy"
      >
        <defs>
          <marker id={`m-in${mSuf}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={senseColor} />
          </marker>
          <marker id={`m-perc${mSuf}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.internal.color} />
          </marker>
          <marker id={`m-act${mSuf}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.active.color} />
          </marker>
          <marker id={`m-out${mSuf}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.world.color} />
          </marker>
        </defs>

        {/* Quiet dashed Markov Blanket boundary separating World (top) from Agent (bottom 3 nodes) */}
        <rect
          x="8"
          y="64"
          width="444"
          height="126"
          rx="18"
          fill="rgba(15, 23, 42, 0.38)"
          stroke={selectedSlot === "sense" ? "rgba(251, 191, 36, 0.55)" : "rgba(148, 163, 184, 0.22)"}
          strokeWidth={selectedSlot === "sense" ? 1.5 : 1.1}
          strokeDasharray="5 5"
        />

        {/* === 4 CLEAN FLOW ARROWS (DASHED & MUTED WHEN LOOP IS OFF) === */}
        {/* World -> Sensation */}
        <path
          d="M 152 30 Q 74 30 74 73"
          fill="none"
          stroke={aifOff ? "#64748b" : senseColor}
          strokeWidth={aifOff ? "1.4" : "2.1"}
          strokeDasharray={aifOff ? "4 4" : undefined}
          strokeOpacity={arrowOpacity("in")}
          markerEnd={aifOff ? undefined : `url(#m-in${mSuf})`}
        />
        {/* Sensation -> Model */}
        <path
          d="M 74 128 Q 74 162 146 162"
          fill="none"
          stroke={aifOff ? "#64748b" : AIF_ROLES.internal.color}
          strokeWidth={aifOff ? "1.4" : "2.1"}
          strokeDasharray={aifOff ? "4 4" : undefined}
          strokeOpacity={arrowOpacity("perceive")}
          markerEnd={aifOff ? undefined : `url(#m-perc${mSuf})`}
        />
        {/* Model -> Action */}
        <path
          d="M 310 162 Q 386 162 386 131"
          fill="none"
          stroke={aifOff ? "#64748b" : AIF_ROLES.active.color}
          strokeWidth={aifOff ? "1.4" : "2.1"}
          strokeDasharray={aifOff ? "4 4" : undefined}
          strokeOpacity={arrowOpacity("act")}
          markerEnd={aifOff ? undefined : `url(#m-act${mSuf})`}
        />
        {/* Action -> World */}
        <path
          d="M 386 76 Q 386 30 311 30"
          fill="none"
          stroke={aifOff ? "#64748b" : AIF_ROLES.world.color}
          strokeWidth={aifOff ? "1.4" : "2.1"}
          strokeDasharray={aifOff ? "4 4" : undefined}
          strokeOpacity={arrowOpacity("out")}
          markerEnd={aifOff ? undefined : `url(#m-out${mSuf})`}
        />

        {/* === SLOT 1: WORLD <InteractionSpace> === */}
        <g {...bindSlot("world")}>
          <rect
            x="152"
            y="8"
            width="156"
            height="44"
            rx="11"
            fill={isHighlighted("world") ? "rgba(251, 146, 60, 0.18)" : "rgba(15, 23, 42, 0.92)"}
            stroke={AIF_ROLES.world.color}
            strokeWidth={selectedSlot === "world" ? 2.4 : isHighlighted("world") ? 1.8 : 1.2}
          />
          <text x="230" y="27" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={AIF_ROLES.world.color}>
            World (η)
          </text>
          <text x="230" y="43" textAnchor="middle" fontSize="11" fontFamily="ui-monospace, monospace" fill="#fed7aa">
            {plugs.world}
          </text>
        </g>

        {/* === SLOT 2: SENSATION / GATE <BlanketGate> === */}
        <g {...bindSlot("sense")}>
          <rect
            x="16"
            y="76"
            width="124"
            height="52"
            rx="11"
            fill={isHighlighted("sense") ? "rgba(103, 232, 249, 0.16)" : "rgba(15, 23, 42, 0.92)"}
            stroke={senseColor}
            strokeWidth={selectedSlot === "sense" ? 2.4 : isHighlighted("sense") ? 1.8 : 1.2}
          />
          <text x="78" y="98" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={senseColor}>
            Sensation (o)
          </text>
          <text x="78" y="116" textAnchor="middle" fontSize="11" fontFamily="ui-monospace, monospace" fill="#e2e8f0">
            {plugs.sense}
          </text>
        </g>

        {/* === SLOT 3: MODEL <BeliefSpace> === */}
        <g {...bindSlot("internal")}>
          <rect
            x="150"
            y="138"
            width="160"
            height="46"
            rx="11"
            fill={isHighlighted("internal") ? "rgba(56, 189, 248, 0.18)" : "rgba(15, 23, 42, 0.94)"}
            stroke={AIF_ROLES.internal.color}
            strokeWidth={selectedSlot === "internal" ? 2.4 : isHighlighted("internal") ? 1.8 : 1.2}
          />
          <text x="230" y="158" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={AIF_ROLES.internal.color}>
            Model (μ)
          </text>
          <text x="230" y="175" textAnchor="middle" fontSize="11" fontFamily="ui-monospace, monospace" fill="#bae6fd">
            {plugs.internal}
          </text>
        </g>

        {/* === SLOT 4: ACTION <ActionChannels> === */}
        <g {...bindSlot("active")}>
          <rect
            x="320"
            y="76"
            width="124"
            height="52"
            rx="11"
            fill={isHighlighted("active") ? "rgba(192, 132, 252, 0.18)" : "rgba(15, 23, 42, 0.92)"}
            stroke={AIF_ROLES.active.color}
            strokeWidth={selectedSlot === "active" ? 2.4 : isHighlighted("active") ? 1.8 : 1.2}
          />
          <text x="382" y="98" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={AIF_ROLES.active.color}>
            Action (a)
          </text>
          <text x="382" y="116" textAnchor="middle" fontSize="11" fontFamily="ui-monospace, monospace" fill="#e9d5ff">
            {plugs.active}
          </text>
        </g>

        {/* === CENTER ENGINE: GENERIC RUNTIME (min F) === */}
        <g {...bindSlot("energy")}>
          <ellipse
            cx="230"
            cy="101"
            rx="58"
            ry="23"
            fill={isHighlighted("energy") ? "rgba(248, 250, 252, 0.14)" : "rgba(7, 12, 24, 0.96)"}
            stroke={
              !params.enableAif
                ? "#f87171"
                : params.enablePlanning
                  ? "#6ee7b7"
                  : selectedSlot === "energy"
                    ? "#ffffff"
                    : "rgba(226, 232, 240, 0.52)"
            }
            strokeWidth={selectedSlot === "energy" ? 2.2 : 1.3}
          />
          <text
            x="230"
            y="98"
            textAnchor="middle"
            fontSize="13.5"
            fontWeight="700"
            fontFamily="Georgia, 'Times New Roman', serif"
            fontStyle="italic"
            fill={!params.enableAif ? "#fca5a5" : "#f8fafc"}
          >
            {plugs.energy}
          </text>
          <text x="230" y="114" textAnchor="middle" fontSize="10.5" fontFamily="ui-monospace, monospace" fill="#94a3b8">
            F = {agent.freeEnergy.toFixed(2)}
          </text>
        </g>
      </svg>
    </div>
  );
}

/**
 * Level 1 & 2 Drill-In Card revealed ONLY when the user clicks a slot on the minimal loop.
 * Treats Active Inference as a composable engineering system with explicit Type Holes:
 *   - Type-Hole Interface Contract
 *   - Live Plug-In Switcher (swap implementations directly on the running collective!)
 *   - Live Agent Telemetry strictly for this slot
 *   - Opt-In "Show Math ▸" strictly for this slot (no formula wall!)
 */
export function LoopSlotInspector({
  slot,
  agent,
  snapshot,
  params,
  onChangeParams,
  onTriggerEvent,
  onSelectSlot,
  onClose,
  onOpenFullSheet,
}: {
  slot: LoopSlotId;
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  onChangeParams: (patch: Partial<FieldParams>) => void;
  onTriggerEvent: (kind: FieldEventKind) => void;
  onSelectSlot: (slot: LoopSlotId) => void;
  onClose: () => void;
  onOpenFullSheet: () => void;
}) {
  const [showSlotMath, setShowSlotMath] = useState(false);
  const aifOff = !params.enableAif;
  const slotBypassed = aifOff && slot !== "energy";

  const SLOT_TABS: Array<{ id: LoopSlotId; sym: string; label: string; color: string }> = [
    { id: "world", sym: "η", label: "World", color: AIF_ROLES.world.color },
    { id: "sense", sym: "o", label: "Sensation", color: AIF_ROLES.precision.color },
    { id: "internal", sym: "μ", label: "Model", color: AIF_ROLES.internal.color },
    { id: "active", sym: "a", label: "Action", color: AIF_ROLES.active.color },
    { id: "energy", sym: "F", label: "Engine", color: AIF_ROLES.energy.color },
  ];

  const bMag = Math.hypot(agent.bx, agent.by).toFixed(2);
  const sig2 = agent.sigma2.toFixed(2);
  const maskPct = Math.round(agent.maskGap * 100);
  const expPct = Math.round(agent.exposure * 100);
  const speed = Math.hypot(agent.vx, agent.vy).toFixed(2);
  const sel = clamp(params.bmsSelectivity, 0, 1);
  const piBms = (0.45 + 48.0 * sel * sel * sel * sel).toFixed(1);

  const meta = {
    world: {
      color: AIF_ROLES.world.color,
      title: "World (η)",
      typeHole: "interface InteractionSpace<X>",
      contract:
        "Supplies physical locality (k=8 neighbors), outside exposure gradient, and external fields (Reality, Predator, ◆ Influences). Swap this slot to move from a 2D arena to an org graph or tissue grid.",
      stats: [
        { k: "Local Degree", v: "k = 8" },
        { k: "Exposure", v: `${expPct}%` },
        { k: "World Dots", v: `${snapshot.worldCitizens.length}` },
      ],
    },
    sense: {
      color: AIF_ROLES.precision.color,
      title: "Sensation & Blanket Gate (o, Wᵢⱼ)",
      typeHole: "interface BlanketGate<O, W>",
      contract:
        "Filters which incoming signals (empirical Reality yᵢ and neighbors’ speech sⱼ) enter Free Energy Fᵢ. Swap the gate implementation to switch between open flocks, shunning cliffs, and self-made pyramids.",
      stats: [
        { k: "Mean Trust W̄", v: agent.outTrust.toFixed(2) },
        { k: "Dissent Πbms", v: piBms },
        { k: "Deferral α", v: `${Math.round(params.certaintyFeedback * 100)}%` },
      ],
    },
    internal: {
      color: AIF_ROLES.internal.color,
      title: "Hidden Model (μ)",
      typeHole: "interface BeliefSpace<B>  →  plugs into Fᵢ as U_prior(bᵢ)",
      contract:
        "Supplies the prior energy landscape U_prior(bᵢ) inside Free Energy Fᵢ (driving dbᵢ/dt = −∂Fᵢ/∂bᵢ). Swap between an isotropic 360° ring and a 1D ±e₁ double-well to see how the prior itself reshapes what collectives can exist.",
      stats: [
        { k: "Conviction ‖b‖", v: bMag },
        { k: "Variance σ²", v: sig2 },
        { k: "2D Spread", v: `${Math.round(snapshot.metrics.dimensionality * 100)}%` },
      ],
    },
    active: {
      color: AIF_ROLES.active.color,
      title: "Action Channels (a)",
      typeHole: "interface ActionChannels<A>",
      contract:
        "Outgoing actuators that change the world to reduce Fᵢ. Adding public speech sᵢ alongside movement vᵢ unlocks spontaneous PIMO masks — and closes the loop because peers sense your sᵢ.",
      stats: [
        { k: "Mask Split", v: `${maskPct}%` },
        { k: "Speed ‖v‖", v: speed },
        { k: "Policy π", v: params.enablePlanning ? (agent.plan?.winningSocial ?? "active") : "myopic" },
      ],
    },
    energy: {
      color: AIF_ROLES.energy.color,
      title: "Generic Engine (min F / G)",
      typeHole: "runtime ActiveInference<X, O, B, A>",
      contract:
        "The invariant core. It knows nothing about cults, tribes, or flocks — it only descends precision-weighted surprise Fᵢ (or imagined future G(π)) across whichever slots you plug in.",
      stats: [
        { k: "Free Energy F", v: agent.freeEnergy.toFixed(2) },
        { k: "Runtime", v: params.enableAif ? "ACTIVE" : "OFF" },
        { k: "Horizon", v: params.enablePlanning ? "H = 5 steps" : "H = 1 reflex" },
      ],
    },
  }[slot];

  return (
    <div className={`sr-slot-detail flat${slotBypassed ? " bypassed" : ""}`}>
      {/* Hierarchical Breadcrumb + 1-Click Lateral Slot Switcher */}
      <div className="sr-slot-crumb-bar">
        <button
          type="button"
          className="sr-slot-back-btn"
          onClick={onClose}
          title="Zoom back out to the 4-slot Composable Loop overview"
        >
          ← Loop
        </button>
        <div className="sr-slot-lateral" role="tablist" aria-label="Switch active inference slot">
          {SLOT_TABS.map((t) => {
            const active = t.id === slot;
            const pillColor = aifOff && t.id !== "energy" ? "#64748b" : t.color;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`sr-slot-mini-pill${active ? " active" : ""}`}
                style={
                  active
                    ? {
                        color: pillColor,
                        borderColor: `${pillColor}99`,
                        background: `${pillColor}22`,
                      }
                    : undefined
                }
                onClick={() => onSelectSlot(t.id)}
                title={`Inspect ${t.label} (${t.sym})`}
              >
                {t.sym}
              </button>
            );
          })}
        </div>
      </div>

      {slotBypassed && (
        <div className="sr-slot-bypass-banner">
          <span>Loop is OFF · this slot is inactive during passive drift</span>
          <button
            type="button"
            className="sr-slot-bypass-on"
            onClick={() => onChangeParams({ enableAif: true })}
          >
            Turn Loop ON
          </button>
        </div>
      )}

      <div className="sr-slot-detail-titles">
        <span className="sr-slot-sig" style={{ color: slotBypassed ? "#64748b" : meta.color }}>
          {meta.typeHole}
        </span>
        <strong>{meta.title}</strong>
      </div>

      <p className="sr-slot-contract">{meta.contract}</p>

      {/* Live Plug-In Switchers for this exact Type Hole */}
      <div className={`sr-slot-plug-block${slotBypassed ? " disabled" : ""}`}>
        <span className="sr-slot-sublabel">
          {slotBypassed ? "Plug-ins (inactive while loop is OFF):" : "Plug into this slot:"}
        </span>
        {slot === "world" && (
          <div className="sr-slot-plug-row">
            <button
              type="button"
              className="sr-slot-plug-btn"
              disabled={slotBypassed}
              onClick={() => onTriggerEvent("edge_leak")}
            >
              + Counter-Reality
            </button>
            <button
              type="button"
              className="sr-slot-plug-btn"
              disabled={slotBypassed}
              onClick={() => onTriggerEvent("predator_raid")}
            >
              + Hunting Predator
            </button>
            <button
              type="button"
              className="sr-slot-plug-btn"
              disabled={slotBypassed}
              onClick={() => onTriggerEvent("wedge")}
            >
              + Divergence Shock
            </button>
          </div>
        )}

        {slot === "sense" && (
          <div className="sr-slot-plug-row">
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.bmsSelectivity < 0.45 && params.certaintyFeedback < 0.35 ? " active" : ""}`}
              onClick={() => onChangeParams({ bmsSelectivity: 0.18, certaintyFeedback: 0 })}
            >
              Open Web
            </button>
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.bmsSelectivity >= 0.45 && params.certaintyFeedback < 0.35 ? " active" : ""}`}
              onClick={() => onChangeParams({ bmsSelectivity: 0.86, certaintyFeedback: 0 })}
            >
              + Dissent Cliff
            </button>
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.certaintyFeedback >= 0.35 ? " active" : ""}`}
              onClick={() =>
                onChangeParams({
                  certaintyFeedback: 0.92,
                  bmsSelectivity: 0.34,
                  realityExposure: 0.78,
                })
              }
            >
              + Certainty Deferral
            </button>
          </div>
        )}

        {slot === "internal" && (
          <>
            <div className="sr-slot-plug-row">
              <button
                type="button"
                disabled={slotBypassed}
                className={`sr-slot-plug-btn${!slotBypassed && params.binaryPrior < 0.45 ? " active" : ""}`}
                onClick={() => onChangeParams({ binaryPrior: 0 })}
              >
                ℝ² Open Plane (360° Ring)
              </button>
              <button
                type="button"
                disabled={slotBypassed}
                className={`sr-slot-plug-btn${!slotBypassed && params.binaryPrior >= 0.45 ? " active" : ""}`}
                onClick={() => onChangeParams({ binaryPrior: 1.0, bmsSelectivity: 0.86 })}
              >
                ±e₁ Binary Axis (Double-Well)
              </button>
            </div>
            {!slotBypassed && (
              <div className="sr-slot-plug-effect">
                {params.binaryPrior < 0.45 ? (
                  <>
                    <strong>Active plug-in · Isotropic Ring:</strong> equal prior energy at every
                    360° angle → dissenting groups settle into 3+ directions (Plurality).
                  </>
                ) : (
                  <>
                    <strong>Active plug-in · ±e₁ Double-Well:</strong> crushes perpendicular axis{" "}
                    <code>bᵧ → 0</code> and pulls <code>bₓ → ±0.88</code> (Us-vs-Them).
                  </>
                )}
              </div>
            )}
          </>
        )}

        {slot === "active" && (
          <div className="sr-slot-plug-row">
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.conformityCost < 0.5 ? " active" : ""}`}
              onClick={() => onChangeParams({ conformityCost: 0.12 })}
            >
              Honest Speech
            </button>
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.conformityCost >= 0.5 ? " active" : ""}`}
              onClick={() => onChangeParams({ conformityCost: 0.92 })}
            >
              + PIMO Mask
            </button>
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn${!slotBypassed && params.enablePlanning ? " active" : ""}`}
              onClick={() => onChangeParams({ enablePlanning: !params.enablePlanning })}
            >
              {params.enablePlanning ? "5-Step G(π): ON" : "+ 5-Step G(π)"}
            </button>
          </div>
        )}

        {slot === "energy" && (
          <div className="sr-slot-plug-row">
            <button
              type="button"
              className={`sr-slot-plug-btn${!params.enableAif ? " active" : ""}`}
              onClick={() => onChangeParams({ enableAif: false })}
            >
              OFF (Passive Drift)
            </button>
            <button
              type="button"
              className={`sr-slot-plug-btn${params.enableAif && !params.enablePlanning ? " active" : ""}`}
              onClick={() => onChangeParams({ enableAif: true, enablePlanning: false })}
            >
              Myopic min F
            </button>
            <button
              type="button"
              className={`sr-slot-plug-btn${params.enableAif && params.enablePlanning ? " active" : ""}`}
              onClick={() => onChangeParams({ enableAif: true, enablePlanning: true })}
            >
              Planning min G(π)
            </button>
          </div>
        )}
      </div>

      {/* Slot-Scoped Inline Telemetry Strip (no extra nested cards!) */}
      <div className="sr-slot-stats-inline">
        {meta.stats.map((st, idx) => (
          <span key={st.k} className="sr-slot-stat-item">
            {idx > 0 && <em className="sr-slot-sep">·</em>}
            <span className="sr-slot-stat-k">{st.k}</span>{" "}
            <strong className="sr-slot-stat-v">{st.v}</strong>
          </span>
        ))}
      </div>

      {/* Level 2: Opt-In Math Strictly For This Slot */}
      <div className="sr-slot-foot">
        <button
          type="button"
          className="sr-slot-math-toggle"
          onClick={() => setShowSlotMath((o) => !o)}
        >
          {showSlotMath ? "▾ Hide formula for this slot" : "▸ Show formula for this slot"}
        </button>
        <button
          type="button"
          className="sr-slot-sheet-link"
          onClick={onOpenFullSheet}
        >
          ⤢ Full Sheet
        </button>
      </div>

      {showSlotMath && (
        <div className="sr-slot-formula-box">
          {slot === "world" && (
            <div className="sr-m-display">
              <MVar v="Π" sub="w" roman />
              <MOp>∝</MOp>
              <MVar v="exposure" roman />(<MVar v="x" sub="i" vec />)
              <MOp>·</MOp>
              <MVar v="Reality" roman />
            </div>
          )}
          {slot === "sense" && (
            <div className="sr-m-display">
              <MVar v="W" sub="ij" />
              <MOp>=</MOp>
              <MVar v="σ" roman />(
              <MVar v="C" sub="0" />
              <span style={{ opacity: params.bmsSelectivity >= 0.45 ? 1 : 0.38, display: "inline-flex", alignItems: "center" }}>
                <MOp>−</MOp>
                <MFrac num="1" den="2" compact />
                <MVar v="Π" sub="bms" roman />
                <MNorm>
                  <MVar v="b" sub="i" vec />
                  <MOp>−</MOp>
                  <MVar v="s" sub="j" vec />
                </MNorm>
              </span>
              <span style={{ opacity: params.certaintyFeedback >= 0.35 ? 1 : 0.38, display: "inline-flex", alignItems: "center" }}>
                <MOp>+</MOp>
                <MVar v="α" />
                <MOp>ln</MOp>
                <MFrac num={<MVar v="σ" sub="i" sup="2" />} den={<MVar v="σ" sub="j" sup="2" />} compact />
              </span>
              )
            </div>
          )}
          {slot === "internal" && (
            <div className="sr-slot-math-stack">
              <div className="sr-m-display">
                <MFrac num={<>d<MVar v="b" sub="i" vec /></>} den="dt" />
                <MOp>=</MOp>
                <MOp>−</MOp>
                <MFrac num={<>∂<MVar v="F" sub="i" /></>} den={<>∂<MVar v="b" sub="i" vec /></>} />
                <MOp>=</MOp>
                <span style={{ opacity: 0.65 }}>f<sub className="sr-m-sub">sense</sub></span>
                <MOp>−</MOp>
                <span style={{ color: AIF_ROLES.internal.color }}>
                  <MVar v="∇" sub="b" roman />
                  <MVar v="U" sub="prior" />
                </span>
              </div>
              <div className="sr-m-display sub-eq" style={{ color: AIF_ROLES.internal.color }}>
                {params.binaryPrior < 0.45 ? (
                  <>
                    <MVar v="U" sub="prior" />(<MVar v="b" vec />)
                    <MOp>=</MOp>
                    <MFrac num="1" den="2" compact />
                    <MVar v="κ" />
                    (‖<MVar v="b" vec />‖ − <MVar v="r" sub="0" />)
                    <sup className="sr-m-sup">2</sup>
                    <span className="sr-slot-eq-tag">360° isotropic ring</span>
                  </>
                ) : (
                  <>
                    <MOp>−</MOp>
                    <MVar v="∇" sub="b" roman />
                    <MVar v="U" sub="prior" />
                    <MOp>=</MOp>
                    (−<MVar v="g" />(<MVar v="b" sub="x" /> − 0.88 tanh 4.2<MVar v="b" sub="x" />),
                    <MOp> </MOp>
                    −1.45<MVar v="g" />
                    <MVar v="b" sub="y" />)
                    <span className="sr-slot-eq-tag">±e₁ poles + bᵧ→0</span>
                  </>
                )}
              </div>
            </div>
          )}
          {slot === "active" && (
            <div className="sr-m-display">
              <MVar v="a" sub="x" vec />
              <MOp>=</MOp>
              <MOp>−</MOp>
              <MVar v="∇" sub="x" roman />
              <MVar v="F" sub="i" />
              <span style={{ opacity: params.conformityCost >= 0.5 ? 1 : 0.36, display: "inline-flex", alignItems: "center" }}>
                <MOp>,</MOp>
                <MFrac num={<>d<MVar v="s" sub="i" vec /></>} den="dt" />
                <MOp>=</MOp>
                <MOp>−</MOp>
                <MFrac num={<>∂<MVar v="F" sub="i" /></>} den={<>∂<MVar v="s" sub="i" vec /></>} />
              </span>
              {params.enablePlanning && (
                <span style={{ color: "#6ee7b7", display: "inline-flex", alignItems: "center" }}>
                  <MOp>,</MOp>
                  <MVar v="min" roman /> <MVar v="G" />(<MVar v="π" />)
                </span>
              )}
            </div>
          )}
          {slot === "energy" && (
            <div className="sr-m-display">
              {!params.enableAif ? (
                <span style={{ color: "#fca5a5" }}>
                  Runtime OFF · passive Brownian drift (F ignored)
                </span>
              ) : (
                <>
                  <MVar v="F" sub="i" />
                  <MOp>=</MOp>
                  <MVar v="World" roman />
                  <MOp>+</MOp>
                  <MVar v="Peers" roman />
                  <MOp>+</MOp>
                  <span style={{ color: AIF_ROLES.internal.color }}>
                    <MVar v="U" sub="prior" />(<MVar v="b" sub="i" vec />)
                  </span>
                  <MOp>+</MOp>
                  <MVar v="Mask" roman />
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
