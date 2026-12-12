import { useEffect, useRef, type ReactNode } from "react";
import { EXPLAINER_ATTR } from "./ExplainerPanel.js";
import { AIF_ROLES } from "./mathRoles.js";
import type { AifRole, LoopSlotId, RealmAgent } from "./realmTypes.js";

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

export interface ComposableLoopProps {
  agent: RealmAgent;
  plugLabels: Record<LoopSlotId, string>;
  loopEnabled: boolean;
  onToggleLoop: (enabled: boolean) => void;
  selectedSlot: LoopSlotId | null;
  onSelectSlot: (slot: LoopSlotId | null) => void;
  activeRole?: AifRole | null;
  onHoverRole?: (role: AifRole | null) => void;
  senseEmphasis?: boolean;
  renderSlotBody: (slot: LoopSlotId, slotBypassed: boolean) => ReactNode;
  compactHeader?: boolean;
  large?: boolean;
}

export function ComposableLoop({
  agent,
  plugLabels,
  loopEnabled,
  onToggleLoop,
  selectedSlot,
  onSelectSlot,
  activeRole = null,
  onHoverRole,
  senseEmphasis = false,
  renderSlotBody,
  compactHeader = false,
  large = false,
}: ComposableLoopProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const aifOff = !loopEnabled;
  const openSlot = selectedSlot;

  useEffect(() => {
    if (!openSlot) return;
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

  const slotAlpha = (slot: LoopSlotId): number => {
    if (openSlot) return openSlot === slot ? 1 : aifOff && slot !== "energy" ? 0.28 : 0.68;
    if (aifOff) return slot === "energy" ? 0.96 : 0.36;
    if (activeRole) {
      if (activeRole === "precision" && (slot === "sense" || slot === "internal")) return 1;
      return activeRole === slot ? 1 : 0.44;
    }
    return 1;
  };

  const arrowOpacity = (kind: "in" | "perceive" | "act" | "out"): number => {
    if (aifOff) return 0.18;
    if (selectedSlot) {
      if (kind === "in") return selectedSlot === "world" || selectedSlot === "sense" ? 0.92 : 0.35;
      if (kind === "perceive")
        return selectedSlot === "sense" || selectedSlot === "internal" ? 0.95 : 0.35;
      if (kind === "act")
        return selectedSlot === "internal" || selectedSlot === "active" ? 0.95 : 0.35;
      return selectedSlot === "active" || selectedSlot === "world" ? 0.92 : 0.35;
    }
    return 0.85;
  };

  const mSuf = large ? "-lg" : "";
  const senseColor = senseEmphasis ? AIF_ROLES.precision.color : AIF_ROLES.sense.color;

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
      value: plugLabels.world,
      color: AIF_ROLES.world.color,
      valColor: "#fed7aa",
      posClass: "pos-world",
    },
    {
      id: "sense",
      title: "Sensation (o)",
      value: plugLabels.sense,
      color: senseColor,
      valColor: "#e2e8f0",
      posClass: "pos-sense",
    },
    {
      id: "internal",
      title: "Model (μ)",
      value: plugLabels.internal,
      color: AIF_ROLES.internal.color,
      valColor: "#bae6fd",
      posClass: "pos-internal",
    },
    {
      id: "active",
      title: "Action (a)",
      value: plugLabels.active,
      color: AIF_ROLES.active.color,
      valColor: "#e9d5ff",
      posClass: "pos-active",
    },
  ];

  const energyOpen = openSlot === "energy";
  const energyColor = aifOff ? "#f87171" : "#6ee7b7";

  return (
    <div className={`sr-aif-loop-card${large ? " large" : ""}${compactHeader ? " frameless" : ""}`}>
      {!compactHeader && (
        <div className="sr-aif-loop-head">
          <span className="sr-aif-loop-title">Composable Loop · Agent #{agent.id}</span>
          <span className="sr-aif-loop-hint">
            {aifOff ? "Loop OFF · flip the switch to reconnect" : "Click any box to trace or tune"}
          </span>
        </div>
      )}

      <div
        ref={stageRef}
        className={`sr-loop-stage${large ? " large" : ""}${openSlot ? " has-open" : ""}`}
        onClick={(e) => {
          if (openSlot && e.target === e.currentTarget) onSelectSlot(null);
        }}
      >
        <button
          type="button"
          role="switch"
          aria-checked={!aifOff}
          className={`sr-loop-power${aifOff ? " off" : ""}`}
          onClick={() => onToggleLoop(aifOff)}
          title={
            aifOff
              ? "Turn the loop on: agents sense, infer and act"
              : "Turn the loop off: agents drift freely"
          }
        >
          <span className="sr-loop-power-track" aria-hidden="true">
            <span className="sr-loop-power-knob" />
          </span>
          <span className="sr-loop-power-label">Loop {aifOff ? "off" : "on"}</span>
        </button>

        <svg
          viewBox="0 0 468 220"
          className="sr-loop-bg-svg"
          aria-hidden="true"
          preserveAspectRatio="none"
        >
          <defs>
            <marker
              id={`m-in${mSuf}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={senseColor} />
            </marker>
            <marker
              id={`m-perc${mSuf}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.internal.color} />
            </marker>
            <marker
              id={`m-act${mSuf}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.active.color} />
            </marker>
            <marker
              id={`m-out${mSuf}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.world.color} />
            </marker>
          </defs>

          <rect
            x="4"
            y="64"
            width="460"
            height="150"
            rx="18"
            fill="rgba(15, 23, 42, 0.36)"
            stroke={
              selectedSlot === "sense" && !aifOff
                ? "rgba(251, 191, 36, 0.52)"
                : "rgba(148, 163, 184, 0.22)"
            }
            strokeWidth={selectedSlot === "sense" && !aifOff ? 1.5 : 1.1}
            strokeDasharray="5 5"
          />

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

        {slotSpecs.map((spec) => {
          const isOpen = openSlot === spec.id;
          const highlighted = !aifOff && activeRole === spec.id;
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
                if (!openSlot) onHoverRole?.(spec.id);
              }}
              onMouseLeave={() => {
                if (!openSlot) onHoverRole?.(null);
              }}
            >
              <button
                type="button"
                className="sr-loop-node-head"
                aria-expanded={isOpen}
                onClick={() => onSelectSlot(isOpen ? null : spec.id)}
                title={isOpen ? `Fold ${spec.title}` : `Unfold ${spec.title}`}
              >
                <span className="sr-loop-node-labels">
                  <strong className="sr-loop-node-title" style={{ color: titleColor }}>
                    {spec.title}
                  </strong>
                  <span className="sr-loop-node-val" style={{ color: valueColor }}>
                    {spec.value}
                  </span>
                </span>
                <span
                  className={`sr-loop-node-chev${isOpen ? " open" : ""}`}
                  style={{
                    color: titleColor,
                    borderLeftColor: `${strokeColor}38`,
                  }}
                >
                  <ChevronDownIcon rotated={isOpen} size={16} />
                </span>
              </button>

              {isOpen && (
                <div className={`sr-loop-drop-body${aifOff ? " bypassed" : ""}`}>
                  {aifOff && (
                    <div className="sr-slot-bypass-banner">
                      <span>Loop OFF · inactive during drift</span>
                      <button
                        type="button"
                        className="sr-slot-bypass-on"
                        onClick={() => onToggleLoop(true)}
                      >
                        Turn ON
                      </button>
                    </div>
                  )}
                  {renderSlotBody(spec.id, aifOff)}
                </div>
              )}
            </div>
          );
        })}

        <div
          className={`sr-loop-node pos-energy${energyOpen ? " open" : ""}`}
          style={{
            opacity: slotAlpha("energy"),
            borderColor: energyOpen
              ? energyColor
              : aifOff
                ? "#f87171"
                : "rgba(110, 231, 183, 0.55)",
            boxShadow: energyOpen
              ? `0 16px 38px rgba(2, 6, 23, 0.80), 0 0 0 1px ${energyColor}44`
              : undefined,
          }}
          onMouseEnter={() => {
            if (!openSlot) onHoverRole?.("energy");
          }}
          onMouseLeave={() => {
            if (!openSlot) onHoverRole?.(null);
          }}
        >
          <button
            type="button"
            className="sr-loop-node-head energy"
            onClick={() => onSelectSlot(energyOpen ? null : "energy")}
            title="Free energy: perception, gating, speech, and motion all descend this single objective"
          >
            <span className="sr-loop-node-labels center">
              <strong
                className="sr-loop-node-title energy-title"
                style={{ color: aifOff ? "#fca5a5" : "#f8fafc" }}
              >
                {plugLabels.energy}
              </strong>
              <span className="sr-loop-node-val">F = {agent.freeEnergy.toFixed(2)}</span>
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
