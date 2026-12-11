import { AIF_ROLES, type AifRole } from "./mathRoles";
import type { FieldAgent, FieldParams } from "../engine/fieldEngine";

export type LoopChapterFocus =
  | "loop"
  | "perception"
  | "action"
  | "blanket"
  | "precision"
  | "planning";

interface Props {
  focus: LoopChapterFocus;
  agent: FieldAgent;
  params: FieldParams;
  activeRole: AifRole | null;
  onHoverRole: (role: AifRole | null) => void;
  onSelectRole?: (role: AifRole) => void;
  large?: boolean;
}

/**
 * Persistent 3Blue1Brown-style Active Inference Action–Perception / Markov Blanket Loop.
 *
 * Spacious 480x294 layout with crisp 12–15.5px labels and zero line-over-text collisions:
 *   External World (η) -> [Gate W_ij] -> Sensory States (o) -> Hidden Model (μ) -> Active States (a) -> World (η)
 * with Variational Free Energy F (or Expected Free Energy G(π)) at the center driving BOTH halves.
 */
export function ActiveInferenceLoop({
  focus,
  agent,
  params,
  activeRole,
  onHoverRole,
  onSelectRole,
  large = false,
}: Props) {
  const roleAlpha = (role: AifRole): number => {
    if (activeRole) return activeRole === role ? 1 : 0.34;
    if (focus === "loop") return 1;
    if (focus === "perception") {
      return role === "sense" || role === "internal" || role === "energy" || role === "world" ? 1 : 0.36;
    }
    if (focus === "action") {
      return role === "internal" || role === "active" || role === "world" || role === "energy" ? 1 : 0.36;
    }
    if (focus === "blanket") {
      return role === "sense" || role === "precision" || role === "internal" ? 1 : 0.36;
    }
    if (focus === "precision") {
      return role === "internal" || role === "precision" || role === "sense" ? 1 : 0.36;
    }
    return role === "active" || role === "energy" || role === "internal" || role === "world" ? 1 : 0.44;
  };

  const arrowLit = (kind: "sense" | "perceive" | "act" | "world" | "gate"): boolean => {
    if (activeRole) {
      if (kind === "sense") return activeRole === "world" || activeRole === "sense" || activeRole === "precision";
      if (kind === "perceive") return activeRole === "sense" || activeRole === "internal" || activeRole === "energy";
      if (kind === "act") return activeRole === "internal" || activeRole === "active" || activeRole === "energy";
      if (kind === "world") return activeRole === "active" || activeRole === "world";
      if (kind === "gate") return activeRole === "precision" || activeRole === "internal";
    }
    if (focus === "loop") return true;
    if (focus === "perception") return kind === "sense" || kind === "perceive";
    if (focus === "action") return kind === "act" || kind === "world";
    if (focus === "blanket") return kind === "sense" || kind === "gate";
    if (focus === "precision") return kind === "gate" || kind === "perceive";
    return kind === "act" || kind === "world" || kind === "perceive";
  };

  const bMag = Math.hypot(agent.bx, agent.by).toFixed(2);
  const sig2 = agent.sigma2.toFixed(2);
  const maskPct = Math.round(agent.maskGap * 100);
  const fVal = agent.freeEnergy.toFixed(2);
  const trustAvg = agent.outTrust.toFixed(2);
  const expPct = Math.round(agent.exposure * 100);
  const winPlan = params.enablePlanning ? agent.plan?.winningSocial : null;

  const isLit = (r: AifRole) =>
    activeRole === r ||
    (activeRole === null &&
      ((focus === "perception" && (r === "sense" || r === "internal")) ||
        (focus === "action" && (r === "active" || r === "world")) ||
        (focus === "blanket" && (r === "precision" || r === "sense")) ||
        (focus === "precision" && (r === "precision" || r === "internal")) ||
        (focus === "planning" && (r === "energy" || r === "active"))));

  const nodeProps = (role: AifRole) => ({
    style: { opacity: roleAlpha(role), cursor: "pointer", transition: "opacity 160ms ease" },
    onMouseEnter: () => onHoverRole(role),
    onMouseLeave: () => onHoverRole(null),
    onClick: () => onSelectRole?.(role),
  });

  const markerSuffix = large ? "-lg" : "";

  return (
    <div className={`sr-aif-loop-card${large ? " large" : ""}`}>
      <div className="sr-aif-loop-head">
        <span className="sr-aif-loop-title">
          Active Inference Loop · Agent #{agent.id}
        </span>
        <span className="sr-aif-loop-hint">
          {params.enableAif
            ? focus === "loop"
              ? "Hover any box to trace its math"
              : focus === "perception"
                ? "Spotlight: o → μ (Perception)"
                : focus === "action"
                  ? "Spotlight: μ → a → η (Action)"
                  : focus === "blanket"
                    ? "Spotlight: Blanket Gate Wᵢⱼ"
                    : focus === "precision"
                      ? "Spotlight: Precision σ² → Wᵢⱼ"
                      : "Spotlight: Future Policy G(π)"
            : "AIF OFF — Loop Disconnected"}
        </span>
      </div>

      <svg
        viewBox="0 0 480 294"
        className="sr-aif-loop-svg"
        role="img"
        aria-label="Active Inference Markov Blanket loop connecting External World, Sensory States, Hidden Model, and Active States via Free Energy"
      >
        <defs>
          <marker id={`arr-sense${markerSuffix}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.sense.color} />
          </marker>
          <marker id={`arr-internal${markerSuffix}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.internal.color} />
          </marker>
          <marker id={`arr-active${markerSuffix}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.active.color} />
          </marker>
          <marker id={`arr-world${markerSuffix}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.world.color} />
          </marker>
          <marker id={`arr-prec${markerSuffix}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill={AIF_ROLES.precision.color} />
          </marker>
        </defs>

        {/* Soft dashed Markov Blanket boundary enclosing the Agent's Sensory (o), Hidden (μ), and Active (a) states */}
        <rect
          x="8"
          y="82"
          width="464"
          height="204"
          rx="20"
          fill="rgba(15, 23, 42, 0.44)"
          stroke={
            focus === "blanket" || activeRole === "precision"
              ? "rgba(251, 191, 36, 0.60)"
              : "rgba(148, 163, 184, 0.24)"
          }
          strokeWidth={focus === "blanket" || activeRole === "precision" ? 1.6 : 1.15}
          strokeDasharray="6 5"
        />
        <text
          x="240"
          y="102"
          textAnchor="middle"
          fontSize="11"
          fontWeight="650"
          letterSpacing="0.06em"
          fill={
            focus === "blanket" || activeRole === "precision"
              ? "#fde68a"
              : "rgba(148, 163, 184, 0.64)"
          }
        >
          MARKOV BLANKET (o, a)
        </text>

        {/* === FLOW ARROWS === */}
        {/* 1. World -> Gate -> Sensory (top-left curve stays completely below y=22 label!) */}
        <path
          d="M 148 38 Q 78 38 78 68"
          fill="none"
          stroke={AIF_ROLES.sense.color}
          strokeWidth={arrowLit("sense") ? 2.3 : 1.3}
          strokeOpacity={arrowLit("sense") ? 0.94 : 0.24}
        />
        <path
          d="M 78 96 L 78 117"
          fill="none"
          stroke={AIF_ROLES.sense.color}
          strokeWidth={arrowLit("sense") ? 2.3 : 1.3}
          strokeOpacity={arrowLit("sense") ? 0.96 : 0.24}
          markerEnd={`url(#arr-sense${markerSuffix})`}
        />
        <text
          x="18"
          y="22"
          fontSize="12"
          fontWeight="600"
          fill={AIF_ROLES.sense.color}
          fillOpacity={arrowLit("sense") ? 0.95 : 0.36}
        >
          world yᵢ, peers sⱼ
        </text>

        {/* 2. Sensory -> Hidden Model (PERCEPTION) */}
        <path
          d="M 78 192 Q 78 242 138 242"
          fill="none"
          stroke={AIF_ROLES.internal.color}
          strokeWidth={arrowLit("perceive") ? 2.4 : 1.3}
          strokeOpacity={arrowLit("perceive") ? 0.96 : 0.24}
          markerEnd={`url(#arr-internal${markerSuffix})`}
        />
        <text
          x="18"
          y="258"
          fontSize="12.5"
          fontWeight="700"
          fill={AIF_ROLES.internal.color}
          fillOpacity={arrowLit("perceive") ? 0.98 : 0.38}
        >
          Perception
        </text>
        <text
          x="18"
          y="275"
          fontSize="12.5"
          fontFamily="Georgia, 'Times New Roman', serif"
          fontStyle="italic"
          fill="#bae6fd"
          fillOpacity={arrowLit("perceive") ? 0.94 : 0.34}
        >
          −∂F / ∂b
        </text>

        {/* 3. Hidden Model -> Action (ACTION) */}
        <path
          d="M 338 242 Q 402 242 402 195"
          fill="none"
          stroke={AIF_ROLES.active.color}
          strokeWidth={arrowLit("act") ? 2.4 : 1.3}
          strokeOpacity={arrowLit("act") ? 0.96 : 0.24}
          markerEnd={`url(#arr-active${markerSuffix})`}
        />
        <text
          x="462"
          y="258"
          textAnchor="end"
          fontSize="12.5"
          fontWeight="700"
          fill={AIF_ROLES.active.color}
          fillOpacity={arrowLit("act") ? 0.98 : 0.38}
        >
          Action
        </text>
        <text
          x="462"
          y="275"
          textAnchor="end"
          fontSize="12.5"
          fontFamily="Georgia, 'Times New Roman', serif"
          fontStyle="italic"
          fill="#e9d5ff"
          fillOpacity={arrowLit("act") ? 0.94 : 0.34}
        >
          −∂F/∂s, −∇ₓF
        </text>

        {/* 4. Action -> World (CLOSES THE LOOP!) */}
        <path
          d="M 402 120 Q 402 38 335 38"
          fill="none"
          stroke={AIF_ROLES.world.color}
          strokeWidth={arrowLit("world") ? 2.3 : 1.3}
          strokeOpacity={arrowLit("world") ? 0.95 : 0.24}
          markerEnd={`url(#arr-world${markerSuffix})`}
        />
        <text
          x="462"
          y="22"
          textAnchor="end"
          fontSize="12"
          fontWeight="600"
          fill={AIF_ROLES.world.color}
          fillOpacity={arrowLit("world") ? 0.95 : 0.36}
        >
          peers sense sᵢ
        </text>

        {/* 5. Precision Feedback (Hidden σ² -> Blanket Gate W_ij, with clean opaque badge behind σ²!) */}
        <path
          d="M 164 210 Q 158 142 133 88"
          fill="none"
          stroke={AIF_ROLES.precision.color}
          strokeWidth={arrowLit("gate") ? 2.0 : 1.1}
          strokeDasharray="4 3.5"
          strokeOpacity={arrowLit("gate") ? 0.95 : 0.28}
          markerEnd={`url(#arr-prec${markerSuffix})`}
        />
        <g style={{ opacity: arrowLit("gate") ? 1 : 0.38 }}>
          <circle
            cx="157"
            cy="148"
            r="12"
            fill="#070c18"
            stroke={AIF_ROLES.precision.color}
            strokeWidth="1.2"
          />
          <text
            x="157"
            y="152.5"
            textAnchor="middle"
            fontSize="12"
            fontWeight="700"
            fontFamily="Georgia, 'Times New Roman', serif"
            fontStyle="italic"
            fill={AIF_ROLES.precision.color}
          >
            σ²
          </text>
        </g>

        {/* === NODE 1: EXTERNAL WORLD (η) === */}
        <g {...nodeProps("world")}>
          <rect
            x="148"
            y="10"
            width="184"
            height="52"
            rx="12"
            fill={isLit("world") ? "rgba(251, 146, 60, 0.16)" : "rgba(15, 23, 42, 0.92)"}
            stroke={AIF_ROLES.world.color}
            strokeWidth={isLit("world") ? 2.0 : 1.25}
          />
          <text x="240" y="32" textAnchor="middle" fontSize="14" fontWeight="700" fill={AIF_ROLES.world.color}>
            External World (η)
          </text>
          <text x="240" y="50" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            Reality · Peers · Arena
          </text>
        </g>

        {/* === BLANKET GATE PILL ON THE BORDER (W_ij) === */}
        <g {...nodeProps("precision")}>
          <rect
            x="26"
            y="68"
            width="104"
            height="28"
            rx="14"
            fill={isLit("precision") ? "rgba(251, 191, 36, 0.24)" : "rgba(7, 12, 24, 0.96)"}
            stroke={AIF_ROLES.precision.color}
            strokeWidth={isLit("precision") ? 1.9 : 1.25}
          />
          <text x="78" y="86.5" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={AIF_ROLES.precision.color}>
            Gate Wᵢⱼ · Π
          </text>
        </g>

        {/* === NODE 2: SENSORY STATES (o) === */}
        <g {...nodeProps("sense")}>
          <rect
            x="16"
            y="120"
            width="124"
            height="72"
            rx="12"
            fill={isLit("sense") ? "rgba(103, 232, 249, 0.16)" : "rgba(15, 23, 42, 0.92)"}
            stroke={AIF_ROLES.sense.color}
            strokeWidth={isLit("sense") ? 2.0 : 1.25}
          />
          <text x="78" y="142" textAnchor="middle" fontSize="14" fontWeight="700" fill={AIF_ROLES.sense.color}>
            Sensation (o)
          </text>
          <text x="78" y="161" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            World yᵢ · Peers sⱼ
          </text>
          <text x="78" y="179" textAnchor="middle" fontSize="11.5" fontFamily="ui-monospace, monospace" fill="#a5f3fc">
            Exp {expPct}% · W̄ {trustAvg}
          </text>
        </g>

        {/* === NODE 3: HIDDEN MODEL (μ) === */}
        <g {...nodeProps("internal")}>
          <rect
            x="142"
            y="210"
            width="196"
            height="68"
            rx="12"
            fill={isLit("internal") ? "rgba(56, 189, 248, 0.18)" : "rgba(15, 23, 42, 0.94)"}
            stroke={AIF_ROLES.internal.color}
            strokeWidth={isLit("internal") ? 2.0 : 1.25}
          />
          <text x="240" y="232" textAnchor="middle" fontSize="14" fontWeight="700" fill={AIF_ROLES.internal.color}>
            Hidden Model (μ)
          </text>
          <text x="240" y="250" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            Belief bᵢ ∈ ℝ² · Variance σᵢ²
          </text>
          <text x="240" y="267" textAnchor="middle" fontSize="11.5" fontFamily="ui-monospace, monospace" fill="#bae6fd">
            ‖b‖ {bMag} · σ² {sig2}
          </text>
        </g>

        {/* === NODE 4: ACTIVE STATES (a) === */}
        <g {...nodeProps("active")}>
          <rect
            x="340"
            y="120"
            width="124"
            height="72"
            rx="12"
            fill={isLit("active") ? "rgba(192, 132, 252, 0.18)" : "rgba(15, 23, 42, 0.92)"}
            stroke={AIF_ROLES.active.color}
            strokeWidth={isLit("active") ? 2.0 : 1.25}
          />
          <text x="402" y="142" textAnchor="middle" fontSize="14" fontWeight="700" fill={AIF_ROLES.active.color}>
            Action (a)
          </text>
          <text x="402" y="161" textAnchor="middle" fontSize="12" fill="#cbd5e1">
            Mask sᵢ · Move vᵢ
          </text>
          <text x="402" y="179" textAnchor="middle" fontSize="11.5" fontFamily="ui-monospace, monospace" fill="#e9d5ff">
            {winPlan ? `π: ${winPlan}` : `Mask ${maskPct}%`}
          </text>
        </g>

        {/* === CENTER HUB: VARIATIONAL FREE ENERGY F / G(π) === */}
        <g {...nodeProps("energy")}>
          <ellipse
            cx="240"
            cy="156"
            rx="62"
            ry="30"
            fill={isLit("energy") ? "rgba(248, 250, 252, 0.14)" : "rgba(8, 13, 24, 0.95)"}
            stroke={params.enablePlanning ? "#6ee7b7" : "rgba(226, 232, 240, 0.60)"}
            strokeWidth={isLit("energy") ? 2.0 : 1.3}
          />
          <text
            x="240"
            y="152"
            textAnchor="middle"
            fontSize="15"
            fontWeight="700"
            fontFamily="Georgia, 'Times New Roman', serif"
            fontStyle="italic"
            fill="#f8fafc"
          >
            {params.enablePlanning ? "min F & G(π)" : "min Fᵢ"}
          </text>
          <text
            x="240"
            y="171"
            textAnchor="middle"
            fontSize="12"
            fontFamily="ui-monospace, monospace"
            fill={params.enablePlanning ? "#6ee7b7" : "#cbd5e1"}
          >
            F = {fVal}
          </text>
        </g>
      </svg>
    </div>
  );
}
