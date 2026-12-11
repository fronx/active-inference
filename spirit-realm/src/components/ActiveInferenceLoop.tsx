import { useEffect, useRef, useState } from "react";
import {
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import { AIF_ROLES, type AifRole } from "./mathRoles";
import { EXPLAINER_ATTR, SlotExplainerPanel, type ExplainKey } from "./SlotExplainer";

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
  /** Trust matrix, for the live diagrams in the "How it works" panels */
  W?: Float64Array;
  /** Runs a control's "Try it" scenario from its "How it works" panel */
  onTryScenario?: (key: ExplainKey) => void;
  compactHeader?: boolean;
  large?: boolean;
}

/**
 * Short live label for each closed box. Uses named bands instead of raw percentages;
 * band edges follow the engine's own thresholds where it has them (fieldEngine.ts).
 */
function currentPlugLabels(params: FieldParams): Record<LoopSlotId, string> {
  // Engine: >0.22 outsiders start snapping to the poles, >0.45 the group splits along them
  const belief =
    params.binaryPrior >= 0.45
      ? "Black & white"
      : params.binaryPrior >= 0.22
        ? "Leaning two-sided"
        : "Nuanced";

  const hasCliff = params.bmsSelectivity >= 0.45;
  const hasDef = params.certaintyFeedback >= 0.35;
  const gate =
    hasCliff && hasDef
      ? "Sensitive + defers"
      : hasDef
        ? "Defers to the sure"
        : hasCliff
          ? "Disagreement-sensitive"
          : "Open to all";

  const speech = params.conformityCost >= 0.5 ? "Masks its view" : "Says what it thinks";
  const action = params.enablePlanning ? `${speech} · plans` : speech;

  // Engine: outside evidence only reaches agents above ~0.14
  const exposure =
    params.realityExposure >= 0.55
      ? "Exposed"
      : params.realityExposure >= 0.15
        ? "Sheltered"
        : "Sealed off";
  const world =
    params.beaconActive && params.beaconMode === "predator"
      ? `${exposure} · predator`
      : params.beaconActive && params.beaconMode === "reality"
        ? `${exposure} · reality source`
        : exposure;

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
 * The "?" opens the SlotExplainerPanel (plain explanation → curve → math).
 */
function ExplainButton({ open, onClick }: { open?: boolean; onClick: (from: HTMLElement) => void }) {
  return (
    <button
      type="button"
      className={`sr-explain-btn${open ? " open" : ""}`}
      onClick={(e) => onClick(e.currentTarget)}
      aria-pressed={open}
      aria-label="How does this work?"
      title="How does this work?"
    >
      ?
    </button>
  );
}

function MarkedSlider({
  label,
  value,
  left,
  right,
  disabled,
  onChange,
  explainOpen,
  onExplain,
}: {
  label: string;
  value: number;
  left: string;
  right: string;
  disabled?: boolean;
  onChange: (v: number) => void;
  explainOpen?: boolean;
  onExplain?: (from: HTMLElement) => void;
}) {
  return (
    <div className={`sr-marked-slider${disabled ? " disabled" : ""}`}>
      <div className="sr-marked-slider-head">
        <span className="sr-marked-label">
          {label}
          {onExplain && <ExplainButton open={explainOpen} onClick={onExplain} />}
        </span>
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
 * Level 0 only: plain-language controls. Each control's "?" opens a floating explainer beside
 * the box (what it does → the curve it shapes → the math, with every symbol explained).
 */
function SlotDropdownBody({
  slot,
  agent,
  snapshot,
  W,
  params,
  onChangeParams,
  onTryScenario,
}: {
  slot: LoopSlotId;
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W?: Float64Array;
  params: FieldParams;
  onChangeParams: (patch: Partial<FieldParams>) => void;
  onTryScenario?: (key: ExplainKey) => void;
}) {
  const [explain, setExplain] = useState<ExplainKey | null>(null);
  const [explainAnchor, setExplainAnchor] = useState<HTMLElement | null>(null);
  const aifOff = !params.enableAif;
  const slotBypassed = aifOff && slot !== "energy";

  const toggleExplain = (key: ExplainKey, from: HTMLElement) => {
    setExplainAnchor(from.closest<HTMLElement>(".sr-loop-node"));
    setExplain((cur) => (cur === key ? null : key));
  };
  const explainProps = (key: ExplainKey) => ({
    explainOpen: explain === key,
    onExplain: (from: HTMLElement) => toggleExplain(key, from),
  });

  const footer: Record<LoopSlotId, string> = {
    world: `Outside contact for this agent: ${Math.round(agent.exposure * 100)}%`,
    sense: `This agent's average trust in neighbours: ${Math.round(agent.outTrust * 100)}%`,
    internal: `Belief strength ${Math.hypot(agent.bx, agent.by).toFixed(2)} · uncertainty ${agent.sigma2.toFixed(2)}`,
    active: `Hiding ${Math.round(agent.maskGap * 100)}% of its real view · ${params.enablePlanning ? "plans ahead" : "reacts in the moment"}`,
    energy: "",
  };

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

      {slot === "world" && (
        <>
          <MarkedSlider
            label="Contact with outside reality"
            value={params.realityExposure}
            left="Sheltered"
            right="Fully exposed"
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ realityExposure: v })}
            {...explainProps("exposure")}
          />
        </>
      )}

      {slot === "sense" && (
        <div className="sr-drop-stack">
          <MarkedSlider
            label="Sensitivity to disagreement"
            value={params.bmsSelectivity}
            left="Disagreement barely matters"
            right="Slight disagreement breaks trust"
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ bmsSelectivity: v })}
            {...explainProps("intolerance")}
          />
          <MarkedSlider
            label="Trust in confident people"
            value={params.certaintyFeedback}
            left="Everyone counts equally"
            right="Follow the most certain"
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ certaintyFeedback: v })}
            {...explainProps("certainty")}
          />
        </div>
      )}

      {slot === "internal" && (
        <MarkedSlider
          label="Black-and-white thinking"
          value={params.binaryPrior}
          left="Nuanced"
          right="Black or white"
          disabled={slotBypassed}
          onChange={(v) => onChangeParams({ binaryPrior: v })}
          {...explainProps("binary")}
        />
      )}

      {slot === "active" && (
        <div className="sr-drop-stack">
          <MarkedSlider
            label="Pressure to fit in"
            value={params.conformityCost}
            left="Say what you think"
            right="Hide behind a mask"
            disabled={slotBypassed}
            onChange={(v) => onChangeParams({ conformityCost: v })}
            {...explainProps("mask")}
          />
          <div className={`sr-slot-submodel-row${slotBypassed ? " disabled" : ""}`}>
            <div className="sr-slot-submodel-copy">
              <strong>
                Think ahead
                <ExplainButton open={explain === "planner"} onClick={(from) => toggleExplain("planner", from)} />
              </strong>
              <span>Agents plan a few moves ahead instead of only reacting.</span>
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

      <div className="sr-loop-drop-foot">
        <span className="sr-loop-drop-stat">{footer[slot]}</span>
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
        />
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
  W,
  onTryScenario,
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
      const target = e.target as Element;
      if (target.closest?.(`[${EXPLAINER_ATTR}]`)) return;
      if (stageRef.current && !stageRef.current.contains(target)) {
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
            {aifOff ? "Loop OFF · flip the switch to reconnect" : "Click any box to trace or tune"}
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
        {/* The one on/off control for the whole loop */}
        {onChangeParams && (
          <button
            type="button"
            role="switch"
            aria-checked={!aifOff}
            className={`sr-loop-power${aifOff ? " off" : ""}`}
            onClick={() => onChangeParams({ enableAif: aifOff })}
            title={aifOff ? "Turn the loop on: agents sense, infer and act" : "Turn the loop off: agents just drift randomly"}
          >
            <span className="sr-loop-power-track" aria-hidden="true">
              <span className="sr-loop-power-knob" />
            </span>
            <span className="sr-loop-power-label">Loop {aifOff ? "off" : "on"}</span>
          </button>
        )}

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
                  W={W}
                  onTryScenario={onTryScenario}
                  params={params}
                  onChangeParams={onChangeParams}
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
            onClick={() => {
              if (!interactiveDropdown) toggleSlot("energy");
            }}
            title={interactiveDropdown ? "Free energy: what every agent tries to keep low" : "Highlight Free Energy equation"}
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
          </button>

        </div>
      </div>
    </div>
  );
}
