import { useEffect, useRef, useState } from "react";
import {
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
  onSelectSlot?: (slot: LoopSlotId | null) => void;
  /** When supplied alongside `onChangeParams`, clicking a box unfolds it in place over the loop */
  snapshot?: FieldSnapshot;
  onChangeParams?: (patch: Partial<FieldParams>) => void;
  onTriggerEvent?: (kind: FieldEventKind) => void;
  compactHeader?: boolean;
  large?: boolean;
}

/** Short live label showing what is currently plugged into each slot */
function currentPlugLabels(params: FieldParams): Record<LoopSlotId, string> {
  const belief =
    params.binaryPrior > 0.65
      ? "±e₁ Binary"
      : params.binaryPrior > 0.15
        ? `ℝ²→±e₁ ${Math.round(params.binaryPrior * 100)}%`
        : "ℝ² Plane";

  const hasCliff = params.bmsSelectivity >= 0.45;
  const hasDef = params.certaintyFeedback >= 0.35;
  const gate =
    hasCliff && hasDef
      ? "Cliff + Defer"
      : hasDef
        ? "+ Deferral"
        : hasCliff
          ? "+ Dissent Cliff"
          : "Flat Trust";

  const actionParts: string[] = ["Move"];
  if (params.conformityCost >= 0.5) actionParts.push("Mask");
  if (params.enablePlanning) actionParts.push("G(π)");
  const action = actionParts.join(" + ");

  const world =
    params.beaconActive && params.beaconMode === "predator"
      ? "Arena + Pred"
      : params.beaconActive && params.beaconMode === "reality"
        ? "Arena + Real"
        : params.realityExposure >= 0.55
          ? `Open ${Math.round(params.realityExposure * 100)}%`
          : `Sheltered ${Math.round(params.realityExposure * 100)}%`;

  const energy = !params.enableAif
    ? "OFF (Drift)"
    : params.enablePlanning
      ? "min F & G(π)"
      : "min Fᵢ";

  return { world, sense: gate, internal: belief, active: action, energy };
}

function ChevronDownIcon({ rotated = false, size = 16 }: { rotated?: boolean; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
      className={`sr-loop-chev-svg${rotated ? " rotated" : ""}`}
    >
      <path
        d="M3.25 5.5 L8 10.5 L12.75 5.5"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Plain continuous slider: label + value, the track, and what each end means.
 * The longer explanation lives in a hover tooltip; the math lives in the Formula drawer.
 */
function MarkedSlider({
  label,
  hint,
  value,
  left,
  right,
  disabled,
  onChange,
}: {
  label: string;
  hint?: string;
  value: number;
  left: string;
  right: string;
  disabled?: boolean;
  onChange: (v: number) => void;
}) {
  return (
    <div className={`sr-marked-slider${disabled ? " disabled" : ""}`} title={hint}>
      <div className="sr-marked-slider-head">
        <span>{label}</span>
        <strong>{Math.round(value * 100)}%</strong>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-marked-ends">
        <span>{left}</span>
        <span>{right}</span>
      </div>
    </div>
  );
}

/**
 * Unfolded dropdown body rendered directly inside an expanded Composable Loop box overlay.
 *
 * Uses each slot's TRUE control geometry:
 * - Continuous parameters → `MarkedSlider`
 * - Genuine discrete modules (`efePlanner` G(π) sub-model, `Engine ON/OFF`) → switches
 * - Inline `▸ Formula` drawer → live equation responding in real time as you adjust controls
 */
function SlotDropdownBody({
  slot,
  agent,
  snapshot,
  params,
  onChangeParams,
  onTriggerEvent,
}: {
  slot: LoopSlotId;
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  onChangeParams: (patch: Partial<FieldParams>) => void;
  onTriggerEvent?: (kind: FieldEventKind) => void;
}) {
  const [showFormula, setShowFormula] = useState(false);
  const aifOff = !params.enableAif;
  const slotBypassed = aifOff && slot !== "energy";

  const bMag = Math.hypot(agent.bx, agent.by).toFixed(2);
  const sig2 = agent.sigma2.toFixed(2);
  const maskPct = Math.round(agent.maskGap * 100);
  const expPct = Math.round(agent.exposure * 100);

  const hasCliff = params.bmsSelectivity >= 0.45;
  const hasDef = params.certaintyFeedback >= 0.35;
  const hasMask = params.conformityCost >= 0.5;
  const isBinary = params.binaryPrior >= 0.45;

  const meta = {
    world: {
      slotType: "slot InteractionSpace<X> · 1 dial + field drops",
      compactStat: `k=8 · Exp ${expPct}% · Dots ${snapshot.worldCitizens.length}`,
    },
    sense: {
      slotType: "slot BlanketGate<O, W> · 2 weights in Wᵢⱼ",
      compactStat: `Trust W̄ ${agent.outTrust.toFixed(2)}`,
    },
    internal: {
      slotType: "slot BeliefSpace<B> · 1 prior U_prior(bᵢ)",
      compactStat: `‖b‖ ${bMag} · σ² ${sig2} · 2D ${Math.round(snapshot.metrics.dimensionality * 100)}%`,
    },
    active: {
      slotType: "slot ActionChannels<A> · 1 dial + sub-model",
      compactStat: `Mask ${maskPct}% · ${params.enablePlanning ? "G(π) ON" : "myopic"}`,
    },
    energy: {
      slotType: "runtime ActiveInference<X, O, B, A>",
      compactStat: `F = ${agent.freeEnergy.toFixed(2)} · ${params.enablePlanning ? "H = 5" : "H = 1"}`,
    },
  }[slot];

  return (
    <div className={`sr-loop-drop-body${slotBypassed ? " bypassed" : ""}`}>
      {slotBypassed && (
        <div className="sr-slot-bypass-banner">
          <span>Loop OFF · inactive during drift</span>
          <button
            type="button"
            className="sr-slot-bypass-on"
            onClick={() => onChangeParams({ enableAif: true })}
          >
            Turn ON
          </button>
        </div>
      )}

      <div className="sr-loop-drop-sig">{meta.slotType}</div>

      {/* === WORLD (η): 1 continuous exposure slider + discrete world drops === */}
      {slot === "world" && (
        <>
          <MarkedSlider
            label="Reality Exposure (Πw)"
            value={params.realityExposure}
            left="Sheltered"
            right="Open World"
            hint="How strongly outside empirical evidence hits exposed outer-rim agents."
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ realityExposure: v })}
          />
          {onTriggerEvent && (
            <div className={`sr-slot-plug-row${slotBypassed ? " disabled" : ""}`}>
              <button
                type="button"
                className="sr-slot-plug-btn"
                disabled={slotBypassed}
                onClick={() => onTriggerEvent("edge_leak")}
              >
                + Reality
              </button>
              <button
                type="button"
                className="sr-slot-plug-btn"
                disabled={slotBypassed}
                onClick={() => onTriggerEvent("predator_raid")}
              >
                + Predator
              </button>
              <button
                type="button"
                className="sr-slot-plug-btn"
                disabled={slotBypassed}
                onClick={() => onTriggerEvent("wedge")}
              >
                + Shock
              </button>
            </div>
          )}
        </>
      )}

      {/* === SENSATION (o): 2 continuous additive weights inside sigmoid gate W_ij === */}
      {slot === "sense" && (
        <div className="sr-drop-stack">
          <MarkedSlider
            label="Dissent Cliff"
            value={params.bmsSelectivity}
            left="Flat Trust"
            right="Sharp Cliff"
            hint="How sharply disagreement cuts off trust in a peer."
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ bmsSelectivity: v })}
          />
          <MarkedSlider
            label="Certainty Deferral"
            value={params.certaintyFeedback}
            left="Equal Peers"
            right="Defer to Core"
            hint="How much uncertain agents defer to confident ones."
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ certaintyFeedback: v })}
          />
        </div>
      )}

      {/* === MODEL (μ): 1 continuous prior deformation slider === */}
      {slot === "internal" && (
        <MarkedSlider
          label="Belief Space Prior (g_bin)"
          value={params.binaryPrior}
          left="ℝ² Open Plane"
          right="±e₁ Binary Axis"
          hint="Smoothly bends the 360° isotropic ring prior into a ±e₁ double-well."
          disabled={slotBypassed}
          onChange={(v) => onChangeParams({ binaryPrior: v })}
        />
      )}

      {/* === ACTION (a): 1 continuous mask slider + 1 genuine discrete sub-model switch === */}
      {slot === "active" && (
        <div className="sr-drop-stack">
          <MarkedSlider
            label="Speech Mask Cost (Πc)"
            value={params.conformityCost}
            left="Honest s ≈ b"
            right="PIMO Mask"
            hint="Conformity pressure that lets public speech sᵢ split from private belief bᵢ."
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ conformityCost: v })}
          />
          <div className={`sr-slot-submodel-row${slotBypassed ? " disabled" : ""}`}>
            <div className="sr-slot-submodel-copy">
              <strong>Sub-Model · 5-Step Planner G(π)</strong>
              <span>Plugs in efePlanner: 5 turn arcs × 4 social policies (Risk vs. Curiosity)</span>
            </div>
            <button
              type="button"
              disabled={slotBypassed}
              className={`sr-slot-plug-btn compact${!slotBypassed && params.enablePlanning ? " active" : ""}`}
              onClick={() => onChangeParams({ enablePlanning: !params.enablePlanning })}
            >
              {params.enablePlanning ? "ON" : "OFF"}
            </button>
          </div>
        </div>
      )}

      {/* === ENGINE (min F_i): genuine discrete ON/OFF runtime switch === */}
      {slot === "energy" && (
        <div className="sr-mod-list">
          <button
            type="button"
            className={`sr-mod-option${params.enableAif ? " selected" : ""}`}
            onClick={() => onChangeParams({ enableAif: true })}
          >
            <span className="sr-mod-mark">{params.enableAif ? "●" : "○"}</span>
            <div className="sr-mod-copy">
              <strong>Active Inference Engine (ON)</strong>
              <span>Runs all 4 slots through continuous Free Energy minimization.</span>
            </div>
          </button>
          <button
            type="button"
            className={`sr-mod-option${!params.enableAif ? " selected" : ""}`}
            onClick={() => onChangeParams({ enableAif: false })}
          >
            <span className="sr-mod-mark">{!params.enableAif ? "●" : "○"}</span>
            <div className="sr-mod-copy">
              <strong>Passive Brownian Drift (OFF)</strong>
              <span>Disconnects the loop — agents drift randomly with zero inference.</span>
            </div>
          </button>
        </div>
      )}

      {/* Footer: live telemetry + inline Formula drawer toggle */}
      <div className="sr-loop-drop-foot">
        <span className="sr-loop-drop-stat">{meta.compactStat}</span>
        <button
          type="button"
          className={`sr-slot-formula-toggle${showFormula ? " open" : ""}`}
          onClick={() => setShowFormula((v) => !v)}
        >
          {showFormula ? "▾ Formula" : "▸ Formula"}
        </button>
      </div>

      {/* Inline live formula (updates immediately while dragging sliders!) */}
      {showFormula && (
        <div className="sr-slot-formula-box">
          {slot === "world" && (
            <div className="sr-m-display drop-eq">
              <MVar v="Π" sub="w" roman />
              <MOp>∝</MOp>
              <MVar v="exp" roman />(<MVar v="x" sub="i" vec />)
              <MOp>·</MOp>
              <MVar v="Reality" roman />
            </div>
          )}
          {slot === "sense" && (
            <div className="sr-m-display drop-eq">
              <MVar v="W" sub="ij" />
              <MOp>=</MOp>
              <MVar v="σ" roman />(
              <MVar v="C" sub="0" />
              <span style={{ opacity: hasCliff ? 1 : 0.36, display: "inline-flex", alignItems: "center" }}>
                <MOp>−</MOp>
                <MFrac num="1" den="2" compact />
                <MVar v="Π" sub="bms" roman />
                <MNorm>
                  <MVar v="b" sub="i" vec />
                  <MOp>−</MOp>
                  <MVar v="s" sub="j" vec />
                </MNorm>
              </span>
              <span style={{ opacity: hasDef ? 1 : 0.36, display: "inline-flex", alignItems: "center" }}>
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
              <div className="sr-m-display drop-eq">
                <MFrac num={<>d<MVar v="b" sub="i" vec /></>} den="dt" />
                <MOp>=</MOp>
                <span style={{ opacity: 0.65 }}>f<sub className="sr-m-sub">sense</sub></span>
                <MOp>−</MOp>
                <span style={{ color: AIF_ROLES.internal.color }}>
                  <MVar v="∇" sub="b" roman />
                  <MVar v="U" sub="prior" />
                </span>
              </div>
              <div className="sr-m-display sub-eq" style={{ color: AIF_ROLES.internal.color }}>
                {!isBinary ? (
                  <>
                    <MVar v="U" sub="prior" />(<MVar v="b" vec />)
                    <MOp>=</MOp>
                    <MFrac num="1" den="2" compact />
                    <MVar v="κ" />
                    (‖<MVar v="b" vec />‖ − <MVar v="r" sub="0" />)
                    <sup className="sr-m-sup">2</sup>
                    <span className="sr-slot-eq-tag">360° ring</span>
                  </>
                ) : (
                  <>
                    (−<MVar v="g" />(<MVar v="b" sub="x" /> − 0.88 tanh 4.2<MVar v="b" sub="x" />), −1.45<MVar v="g" /><MVar v="b" sub="y" />)
                  </>
                )}
              </div>
            </div>
          )}
          {slot === "active" && (
            <div className="sr-m-display drop-eq">
              <MVar v="a" sub="x" vec />
              <MOp>=</MOp>
              <MOp>−</MOp>
              <MVar v="∇" sub="x" roman />
              <MVar v="F" sub="i" />
              <span style={{ opacity: hasMask ? 1 : 0.36, display: "inline-flex", alignItems: "center" }}>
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
            <div className="sr-m-display drop-eq">
              {aifOff ? (
                <span style={{ color: "#fca5a5" }}>
                  Runtime OFF · passive drift (F ignored)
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
                    <MVar v="U" sub="prior" />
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

/**
 * Spatial Composable Active Inference Loop (HTML + SVG hybrid stage).
 *
 * The entire loop ALWAYS remains visible. Each outer slot box has a large, clearly clickable
 * right-edge chevron; clicking it unfolds THAT box directly over the loop (keeping its anchor
 * edge, title, and live summary intact) like a spatial dropdown.
 */
export function ActiveInferenceLoop({
  focus,
  agent,
  params,
  activeRole,
  selectedSlot = null,
  onHoverRole,
  onSelectSlot,
  snapshot,
  onChangeParams,
  onTriggerEvent,
  compactHeader = false,
  large = false,
}: LoopProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const plugs = currentPlugLabels(params);
  const aifOff = !params.enableAif;
  const interactiveDropdown = Boolean(onChangeParams && snapshot);
  const openSlot = interactiveDropdown ? selectedSlot : null;

  // Fold unfolded box on outside click or Escape
  useEffect(() => {
    if (!openSlot || !onSelectSlot) return;
    const onPointerDown = (e: PointerEvent) => {
      if (stageRef.current && !stageRef.current.contains(e.target as Node)) {
        onSelectSlot(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onSelectSlot(null);
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [openSlot, onSelectSlot]);

  const slotToRole = (slot: LoopSlotId): AifRole => {
    if (slot === "sense" && (focus === "blanket" || focus === "precision")) return "precision";
    return slot;
  };

  const slotAlpha = (slot: LoopSlotId): number => {
    if (openSlot) return openSlot === slot ? 1 : aifOff && slot !== "energy" ? 0.28 : 0.68;
    if (aifOff) return slot === "energy" ? 0.96 : 0.36;
    if (selectedSlot) return selectedSlot === slot ? 1 : 0.48;
    if (activeRole) {
      if (activeRole === "precision" && (slot === "sense" || slot === "internal")) return 1;
      return activeRole === slot ? 1 : 0.44;
    }
    if (focus === "loop") return 1;
    if (focus === "perception") return slot === "sense" || slot === "internal" || slot === "energy" ? 1 : 0.54;
    if (focus === "action") return slot === "internal" || slot === "active" || slot === "world" || slot === "energy" ? 1 : 0.54;
    if (focus === "blanket" || focus === "precision") return slot === "sense" || slot === "internal" ? 1 : 0.54;
    return slot === "active" || slot === "energy" || slot === "world" ? 1 : 0.54;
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
      if (kind === "in") return selectedSlot === "world" || selectedSlot === "sense" ? 0.92 : 0.35;
      if (kind === "perceive") return selectedSlot === "sense" || selectedSlot === "internal" ? 0.95 : 0.35;
      if (kind === "act") return selectedSlot === "internal" || selectedSlot === "active" ? 0.95 : 0.35;
      return selectedSlot === "active" || selectedSlot === "world" ? 0.92 : 0.35;
    }
    if (focus === "loop") return 0.85;
    if (focus === "perception") return kind === "in" || kind === "perceive" ? 0.95 : 0.28;
    if (focus === "action") return kind === "act" || kind === "out" ? 0.95 : 0.28;
    if (focus === "blanket" || focus === "precision") return kind === "in" || kind === "perceive" ? 0.92 : 0.28;
    return kind === "act" || kind === "out" ? 0.92 : 0.30;
  };

  const mSuf = large ? "-lg" : "";
  const senseColor =
    focus === "blanket" || focus === "precision" || params.bmsSelectivity >= 0.45 || params.certaintyFeedback >= 0.35
      ? AIF_ROLES.precision.color
      : AIF_ROLES.sense.color;

  const toggleSlot = (slot: LoopSlotId) => {
    if (!onSelectSlot) return;
    if (interactiveDropdown) {
      onSelectSlot(openSlot === slot ? null : slot);
    } else {
      onSelectSlot(slot);
    }
  };

  const slotSpecs: Array<{
    id: Exclude<LoopSlotId, "energy">;
    title: string;
    value: string;
    color: string;
    valColor: string;
    posClass: string;
  }> = [
    {
      id: "world",
      title: "World (η)",
      value: plugs.world,
      color: AIF_ROLES.world.color,
      valColor: "#fed7aa",
      posClass: "pos-world",
    },
    {
      id: "sense",
      title: "Sensation (o)",
      value: plugs.sense,
      color: senseColor,
      valColor: "#e2e8f0",
      posClass: "pos-sense",
    },
    {
      id: "internal",
      title: "Model (μ)",
      value: plugs.internal,
      color: AIF_ROLES.internal.color,
      valColor: "#bae6fd",
      posClass: "pos-internal",
    },
    {
      id: "active",
      title: "Action (a)",
      value: plugs.active,
      color: AIF_ROLES.active.color,
      valColor: "#e9d5ff",
      posClass: "pos-active",
    },
  ];

  const energyOpen = openSlot === "energy";
  const energyColor = aifOff ? "#f87171" : params.enablePlanning ? "#6ee7b7" : "#e2e8f0";

  return (
    <div className={`sr-aif-loop-card${large ? " large" : ""}${compactHeader ? " frameless" : ""}`}>
      {!compactHeader && (
        <div className="sr-aif-loop-head">
          <span className="sr-aif-loop-title">
            Composable Loop · Agent #{agent.id}
          </span>
          <span className="sr-aif-loop-hint">
            {aifOff ? "Loop OFF · click center to reconnect" : "Click any box to trace or tune"}
          </span>
        </div>
      )}

      <div
        ref={stageRef}
        className={`sr-loop-stage${large ? " large" : ""}${openSlot ? " has-open" : ""}`}
        onClick={(e) => {
          if (openSlot && e.target === e.currentTarget) onSelectSlot?.(null);
        }}
      >
        {/* Background SVG: Markov Blanket frame + 4 flow arrows (stays visible behind open boxes) */}
        <svg
          viewBox="0 0 468 220"
          className="sr-loop-bg-svg"
          aria-hidden="true"
          preserveAspectRatio="none"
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

          {/* Quiet dashed Markov Blanket boundary */}
          <rect
            x="4"
            y="64"
            width="460"
            height="150"
            rx="18"
            fill="rgba(15, 23, 42, 0.36)"
            stroke={selectedSlot === "sense" && !aifOff ? "rgba(251, 191, 36, 0.52)" : "rgba(148, 163, 184, 0.22)"}
            strokeWidth={selectedSlot === "sense" && !aifOff ? 1.5 : 1.1}
            strokeDasharray="5 5"
          />

          {/* 4 Flow Arrows connecting exact box midpoints */}
          <path
            d="M 122 30 Q 82 30 82 74"
            fill="none"
            stroke={aifOff ? "#64748b" : senseColor}
            strokeWidth={aifOff ? "1.4" : "2.1"}
            strokeDasharray={aifOff ? "4 4" : undefined}
            strokeOpacity={arrowOpacity("in")}
            markerEnd={aifOff ? undefined : `url(#m-in${mSuf})`}
          />
          <path
            d="M 82 136 Q 82 184 118 184"
            fill="none"
            stroke={aifOff ? "#64748b" : AIF_ROLES.internal.color}
            strokeWidth={aifOff ? "1.4" : "2.1"}
            strokeDasharray={aifOff ? "4 4" : undefined}
            strokeOpacity={arrowOpacity("perceive")}
            markerEnd={aifOff ? undefined : `url(#m-perc${mSuf})`}
          />
          <path
            d="M 346 184 Q 386 184 386 139"
            fill="none"
            stroke={aifOff ? "#64748b" : AIF_ROLES.active.color}
            strokeWidth={aifOff ? "1.4" : "2.1"}
            strokeDasharray={aifOff ? "4 4" : undefined}
            strokeOpacity={arrowOpacity("act")}
            markerEnd={aifOff ? undefined : `url(#m-act${mSuf})`}
          />
          <path
            d="M 386 78 Q 386 30 350 30"
            fill="none"
            stroke={aifOff ? "#64748b" : AIF_ROLES.world.color}
            strokeWidth={aifOff ? "1.4" : "2.1"}
            strokeDasharray={aifOff ? "4 4" : undefined}
            strokeOpacity={arrowOpacity("out")}
            markerEnd={aifOff ? undefined : `url(#m-out${mSuf})`}
          />
        </svg>

        {/* 4 Outer Type-Hole Boxes (each unfolds right in place over the loop!) */}
        {slotSpecs.map((spec) => {
          const isOpen = openSlot === spec.id;
          const highlighted = isHighlighted(spec.id);
          const strokeColor = aifOff ? "#475569" : spec.color;
          const titleColor = aifOff ? "#94a3b8" : spec.color;
          const valueColor = aifOff ? "#64748b" : spec.valColor;

          return (
            <div
              key={spec.id}
              className={`sr-loop-node ${spec.posClass}${isOpen ? " open" : ""}${highlighted && !isOpen ? " highlighted" : ""}`}
              style={{
                opacity: slotAlpha(spec.id),
                borderColor: isOpen || highlighted ? strokeColor : `${strokeColor}b8`,
                boxShadow: isOpen
                  ? `0 16px 38px rgba(2, 6, 23, 0.80), 0 0 0 1px ${strokeColor}44`
                  : undefined,
              }}
              onMouseEnter={() => {
                if (!openSlot) onHoverRole(slotToRole(spec.id));
              }}
              onMouseLeave={() => {
                if (!openSlot) onHoverRole(null);
              }}
            >
              <button
                type="button"
                className="sr-loop-node-head"
                aria-expanded={interactiveDropdown ? isOpen : undefined}
                onClick={() => toggleSlot(spec.id)}
                title={
                  interactiveDropdown
                    ? isOpen
                      ? `Fold ${spec.title}`
                      : `Unfold ${spec.title}`
                    : `Highlight ${spec.title}`
                }
              >
                <span className="sr-loop-node-labels">
                  <strong className="sr-loop-node-title" style={{ color: titleColor }}>
                    {spec.title}
                  </strong>
                  <span className="sr-loop-node-val" style={{ color: valueColor }}>
                    {spec.value}
                  </span>
                </span>
                {interactiveDropdown && (
                  <span
                    className={`sr-loop-node-chev${isOpen ? " open" : ""}`}
                    style={{
                      color: titleColor,
                      borderLeftColor: `${strokeColor}38`,
                    }}
                  >
                    <ChevronDownIcon rotated={isOpen} size={16} />
                  </span>
                )}
              </button>

              {isOpen && snapshot && onChangeParams && (
                <SlotDropdownBody
                  key={spec.id}
                  slot={spec.id}
                  agent={agent}
                  snapshot={snapshot}
                  params={params}
                  onChangeParams={onChangeParams}
                  onTriggerEvent={onTriggerEvent}
                />
              )}
            </div>
          );
        })}

        {/* Center Generic Runtime (min Fᵢ) — unfolds cleanly on click */}
        <div
          className={`sr-loop-node pos-energy${energyOpen ? " open" : ""}${isHighlighted("energy") && !energyOpen ? " highlighted" : ""}`}
          style={{
            opacity: slotAlpha("energy"),
            borderColor: energyOpen ? energyColor : aifOff ? "#f87171" : params.enablePlanning ? "#6ee7b7" : "rgba(226, 232, 240, 0.48)",
            boxShadow: energyOpen
              ? `0 16px 38px rgba(2, 6, 23, 0.80), 0 0 0 1px ${energyColor}44`
              : undefined,
          }}
          onMouseEnter={() => {
            if (!openSlot) onHoverRole("energy");
          }}
          onMouseLeave={() => {
            if (!openSlot) onHoverRole(null);
          }}
        >
          <button
            type="button"
            className="sr-loop-node-head energy"
            aria-expanded={interactiveDropdown ? energyOpen : undefined}
            onClick={() => toggleSlot("energy")}
            title={interactiveDropdown ? "Toggle or inspect Free Energy engine" : "Highlight Free Energy equation"}
          >
            <span className="sr-loop-node-labels center">
              <strong
                className="sr-loop-node-title energy-title"
                style={{ color: aifOff ? "#fca5a5" : "#f8fafc" }}
              >
                {plugs.energy}
              </strong>
              <span className="sr-loop-node-val">
                F = {agent.freeEnergy.toFixed(2)}
              </span>
            </span>
            {interactiveDropdown && energyOpen && (
              <span
                className="sr-loop-node-chev open"
                style={{ color: energyColor, borderLeftColor: "rgba(148, 163, 184, 0.24)" }}
              >
                <ChevronDownIcon rotated size={16} />
              </span>
            )}
          </button>

          {energyOpen && snapshot && onChangeParams && (
            <SlotDropdownBody
              key="energy"
              slot="energy"
              agent={agent}
              snapshot={snapshot}
              params={params}
              onChangeParams={onChangeParams}
              onTriggerEvent={onTriggerEvent}
            />
          )}
        </div>
      </div>
    </div>
  );
}
