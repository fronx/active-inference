import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { clamp, type FieldAgent, type FieldParams, type FieldSnapshot } from "../engine/fieldEngine";
import { LOOP_SCENARIOS } from "./loopScenarios";
import { MFrac, MNorm, MOp, MVar } from "./MathTypeset";
import {
  BeliefCompass2DSvg,
  EfePolicyBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
  PrecisionBellsSvg,
} from "./MathDiagrams";

/**
 * Progressive disclosure for the Composable Loop's controls.
 *
 *   Level 0 — the slider itself, in plain words (lives in ActiveInferenceLoop)
 *   Level 1 — "How it works": what the setting does, what low/high look like, and the curve it shapes
 *   Level 2 — "Show the math": the engine's formula, every symbol explained, and where it plugs into the loop
 *
 * The panel floats beside the open box (portaled to <body>) so it never fights the loop's layout.
 */

export type ExplainKey = "exposure" | "intolerance" | "certainty" | "binary" | "mask" | "planner";

/** Marks DOM that belongs to the explainer, so the loop's outside-click handler leaves the box open. */
export const EXPLAINER_ATTR = "data-loop-explainer";

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** Same constants as fieldEngine's pairwise trust step (W_ij = σ(C₀ − ½Π‖bᵢ − sⱼ‖² + 2.1α ln σᵢ²/σⱼ²)) */
function trustConstants(sel: number, cert: number) {
  const s = clamp(sel, 0, 1);
  return {
    pi: 0.45 + 48 * s ** 4,
    c0: 1.28 - 0.96 * s,
    a: 2.1 * clamp(cert, 0, 1),
  };
}

// ---------------------------------------------------------------------------
// Mini curve chart
// ---------------------------------------------------------------------------

interface CurveSpec {
  fn: (x: number) => number;
  label: string;
  emphasis?: boolean;
}

function MiniCurve({
  domain,
  curves,
  xLabel,
  yLabel,
  xTicks,
}: {
  domain: [number, number];
  curves: CurveSpec[];
  xLabel: string;
  yLabel: string;
  xTicks: Array<{ x: number; label: string }>;
}) {
  const W = 300;
  const H = 128;
  const padL = 30;
  const padR = 8;
  const padT = 8;
  const padB = 22;
  const sx = (x: number) => padL + ((x - domain[0]) / (domain[1] - domain[0])) * (W - padL - padR);
  const sy = (y: number) => padT + (1 - y) * (H - padT - padB);

  const path = (fn: (x: number) => number) => {
    const n = 80;
    let d = "";
    for (let k = 0; k <= n; k++) {
      const x = domain[0] + (k / n) * (domain[1] - domain[0]);
      d += `${k === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(clamp(fn(x), 0, 1)).toFixed(1)}`;
    }
    return d;
  };

  const faint = curves.filter((c) => !c.emphasis);
  const main = curves.find((c) => c.emphasis);

  return (
    <figure className="sr-explain-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} against ${xLabel}`}>
        {[0, 0.5, 1].map((y) => (
          <g key={y}>
            <line x1={padL} x2={W - padR} y1={sy(y)} y2={sy(y)} className="grid" />
            <text x={padL - 5} y={sy(y) + 3} textAnchor="end" className="tick">
              {Math.round(y * 100)}%
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t.label} x={sx(t.x)} y={H - 7} textAnchor="middle" className="tick">
            {t.label}
          </text>
        ))}
        {faint.map((c) => (
          <path key={c.label} d={path(c.fn)} className="curve faint" />
        ))}
        {main && <path d={path(main.fn)} className="curve main" />}
      </svg>
      <figcaption>
        <span className="axis">
          ↑ {yLabel} · → {xLabel}
        </span>
        <span className="legend">
          {main && (
            <span className="key main">
              <i /> {main.label}
            </span>
          )}
          {faint.map((c) => (
            <span key={c.label} className="key faint">
              <i /> {c.label}
            </span>
          ))}
        </span>
      </figcaption>
    </figure>
  );
}

// ---------------------------------------------------------------------------
// Content per control
// ---------------------------------------------------------------------------

interface SymbolRow {
  sym: ReactNode;
  meaning: string;
  now?: string;
}

interface Explainer {
  title: string;
  plain: string[];
  low: string;
  high: string;
  chart?: ReactNode;
  math: {
    formula: ReactNode;
    symbols: SymbolRow[];
    fits: string;
  };
}

function trustFormula(highlight: "pi" | "alpha") {
  const dim = (on: boolean) => ({ opacity: on ? 1 : 0.38, display: "inline-flex", alignItems: "center" }) as const;
  return (
    <>
      <MVar v="W" sub="ij" />
      <MOp>=</MOp>
      <MVar v="σ" roman />(
      <MVar v="C" sub="0" />
      <span style={dim(highlight === "pi")}>
        <MOp>−</MOp>
        <MFrac num="1" den="2" compact />
        <MVar v="Π" />
        <MNorm>
          <MVar v="b" sub="i" vec />
          <MOp>−</MOp>
          <MVar v="s" sub="j" vec />
        </MNorm>
      </span>
      <span style={dim(highlight === "alpha")}>
        <MOp>+</MOp>
        <MVar v="α" />
        <MOp>ln</MOp>
        <MFrac num={<MVar v="σ" sub="i" sup="2" />} den={<MVar v="σ" sub="j" sup="2" />} compact />
      </span>
      )
    </>
  );
}

function trustSymbols(params: FieldParams, agent: FieldAgent): SymbolRow[] {
  const { pi, c0, a } = trustConstants(params.bmsSelectivity, params.certaintyFeedback);
  return [
    { sym: <MVar v="W" sub="ij" />, meaning: "How much agent i trusts neighbour j, from 0 to 1. It decides how strongly j's words pull on i's belief.", now: `avg ${agent.outTrust.toFixed(2)}` },
    { sym: <MVar v="σ" roman />, meaning: "The sigmoid: squashes any score into the 0–1 range." },
    { sym: <MVar v="C" sub="0" />, meaning: "Trust before any gap is counted. Falls a little as sensitivity rises.", now: c0.toFixed(2) },
    { sym: <MVar v="b" sub="i" vec />, meaning: "What i privately believes: a point in the Model box's belief space." },
    { sym: <MVar v="s" sub="j" vec />, meaning: "What j says out loud (shaped by the Action box's mask)." },
    { sym: <MNorm><MVar v="b" sub="i" vec /><MOp>−</MOp><MVar v="s" sub="j" vec /></MNorm>, meaning: "How far apart they are, squared: the disagreement." },
    { sym: <MVar v="Π" />, meaning: "Sensitivity to disagreement: how fast trust falls as the gap grows. It is a precision, so the tolerated gap is about 1/√Π wide. Grows with the 4th power of the slider.", now: pi.toFixed(1) },
    { sym: <><MVar v="σ" sub="i" sup="2" />, <MVar v="σ" sub="j" sup="2" /></>, meaning: "How unsure i and j are. Smaller means more certain.", now: `σᵢ² ${agent.sigma2.toFixed(2)}` },
    { sym: <MVar v="α" />, meaning: "Trust in confident people: the bonus for a neighbour who is surer than you (2.1 × slider).", now: a.toFixed(2) },
  ];
}

const TRUST_FITS =
  "This runs at the boundary between an agent and its neighbours (the Sensation box). The resulting trust weights decide which voices the Model box listens to when it updates its belief, and disagreement with trusted voices is part of the free energy each agent tries to reduce.";

function getExplainer(key: ExplainKey, params: FieldParams, agent: FieldAgent): Explainer {
  switch (key) {
    case "intolerance": {
      const now = trustConstants(params.bmsSelectivity, 0);
      const lo = trustConstants(0, 0);
      const hi = trustConstants(1, 0);
      const at = (k: { pi: number; c0: number }) => (d: number) => sigmoid(k.c0 - 0.5 * k.pi * d * d);
      return {
        title: "Sensitivity to disagreement",
        plain: [
          "Each agent compares what a neighbour says out loud with what it privately believes itself. The bigger that gap, the less it trusts the neighbour, and the less their words move its own belief.",
          "This setting decides how fast trust falls as the gap grows. At 0% trust stays above half even for opposite views; at 100% a slight difference halves it. It also lowers trust a little across the board.",
          "Turning it up also makes agents hold their own view more firmly, and above about 55% they physically move away from neighbours they no longer trust. Nobody forces anyone else to agree: each agent only changes whom it listens to.",
        ],
        low: "Disagreement barely matters. Agents keep trusting neighbours whatever they say.",
        high: "Slight disagreement breaks trust. Agents only take in what is already close to their own belief, so separate clusters can harden.",
        chart: (
          <MiniCurve
            domain={[0, 1.5]}
            xLabel="gap between what they say and what I believe"
            yLabel="my trust in them"
            xTicks={[
              { x: 0, label: "no gap" },
              { x: 0.75, label: "moderate" },
              { x: 1.5, label: "opposite" },
            ]}
            curves={[
              { fn: at(lo), label: "least sensitive" },
              { fn: at(hi), label: "most sensitive" },
              { fn: at(now), label: `your setting (${Math.round(params.bmsSelectivity * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        math: { formula: trustFormula("pi"), symbols: trustSymbols(params, agent), fits: TRUST_FITS },
      };
    }
    case "certainty": {
      const base = trustConstants(params.bmsSelectivity, 0).c0;
      const at = (cert: number) => (log2r: number) => sigmoid(base + 2.1 * cert * log2r * Math.LN2);
      return {
        title: "Trust in confident people",
        plain: [
          "Agents also judge how sure a neighbour seems. With this turned up, an unsure agent gives extra weight to anyone who sounds more certain than itself, and less to anyone who sounds less certain.",
          "This is what lets a confident core form, with unsure agents on the edge deferring to it.",
        ],
        low: "Everyone's voice counts the same, however sure they sound.",
        high: "Unsure agents follow whoever sounds most certain.",
        chart: (
          <MiniCurve
            domain={[-2, 2]}
            xLabel="how much surer they are than me"
            yLabel="my trust in them"
            xTicks={[
              { x: -2, label: "4× less" },
              { x: 0, label: "same" },
              { x: 2, label: "4× more" },
            ]}
            curves={[
              { fn: at(0), label: "equal voices" },
              { fn: at(1), label: "full deference" },
              { fn: at(params.certaintyFeedback), label: `your setting (${Math.round(params.certaintyFeedback * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        math: { formula: trustFormula("alpha"), symbols: trustSymbols(params, agent), fits: TRUST_FITS },
      };
    }
    case "exposure":
      return {
        title: "Contact with outside reality",
        plain: [
          "Besides their neighbours, agents can get evidence from the world outside the group. Agents on the outer edge of the group are exposed to it the most.",
          "This setting is how strongly that outside evidence reaches them.",
        ],
        low: "The group is sheltered. Beliefs are shaped almost only by each other.",
        high: "Outside evidence hits hard, especially on the edges, and can pull agents away.",
        math: {
          formula: (
            <>
              <MVar v="Π" sub="w" />
              <MOp>∝</MOp>
              <MVar v="exposure" roman />
              <MOp>·</MOp>
              <MVar v="edge" sub="i" roman />
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="w" />, meaning: "How much weight outside evidence gets in an agent's belief update." },
            { sym: <MVar v="exposure" roman />, meaning: "This slider.", now: `${Math.round(params.realityExposure * 100)}%` },
            { sym: <MVar v="edge" sub="i" roman />, meaning: "How far out agent i sits from the group's centre (0 inside, 1 on the rim).", now: `${Math.round(agent.exposure * 100)}%` },
          ],
          fits: "This is the World box: the part of the loop the agents don't control. It feeds the Sensation box alongside what neighbours say.",
        },
      };
    case "binary":
      return {
        title: "Black-and-white thinking",
        plain: [
          "Beliefs live on a flat map where any position is possible. This setting pulls every belief toward one of two opposite points and squeezes out the other direction, so the in-between and the sideways positions become hard to hold.",
        ],
        low: "Nuanced: a belief can sit anywhere on the map, in any direction, not just somewhere between two poles.",
        high: "Black or white: beliefs snap to one of two opposite poles, and the group tends to split into two camps.",
        math: {
          formula: (
            <>
              <MFrac num={<>d<MVar v="b" vec /></>} den="dt" />
              <MOp>∋</MOp>
              (−<MVar v="g" />(<MVar v="b" sub="x" /> − 0.88 tanh 4.2<MVar v="b" sub="x" />), −1.45<MVar v="g" /><MVar v="b" sub="y" />)
            </>
          ),
          symbols: [
            { sym: <MVar v="b" vec />, meaning: "The agent's belief: a point on the 2D map." },
            { sym: <MVar v="g" />, meaning: "Strength of the pull (2.4 × slider).", now: (2.4 * params.binaryPrior).toFixed(2) },
            { sym: <>tanh</>, meaning: "Creates the two poles at about ±0.88 on the x axis." },
            { sym: <MVar v="b" sub="y" />, meaning: "The sideways direction, which gets flattened away." },
          ],
          fits: "This is a prior in the Model box: what an agent expects beliefs to look like before it hears anyone.",
        },
      };
    case "mask":
      return {
        title: "Pressure to fit in",
        plain: [
          "What an agent says out loud doesn't have to match what it believes. With this turned up, agents say what the people they trust want to hear, while privately keeping their own view.",
        ],
        low: "People say what they think.",
        high: "People hide their real view behind a mask of agreement.",
        math: {
          formula: (
            <>
              <MFrac num={<>d<MVar v="s" sub="i" vec /></>} den="dt" />
              <MOp>=</MOp>
              <MOp>−</MOp>
              <MFrac num={<>∂<MVar v="F" sub="i" /></>} den={<>∂<MVar v="s" sub="i" vec /></>} />
            </>
          ),
          symbols: [
            { sym: <MVar v="s" sub="i" vec />, meaning: "What agent i says out loud." },
            { sym: <MVar v="F" sub="i" />, meaning: "Agent i's free energy: its total sense of surprise or friction. Fitting in lowers it." },
            { sym: <MVar v="mask" roman />, meaning: "Gap between what i says and believes.", now: `${Math.round(agent.maskGap * 100)}%` },
          ],
          fits: "This is the Action box: speech is an action, and agents adjust it to reduce their free energy.",
        },
      };
    case "planner":
      return {
        title: "Thinking ahead",
        plain: [
          "Normally an agent only reacts to how things feel right now. With this on, it imagines a few moves ahead and picks what it expects to work out best, balancing staying safe against learning something new.",
        ],
        low: "Off: agents react in the moment.",
        high: "On: agents look 5 steps ahead across 4 social strategies.",
        math: {
          formula: (
            <>
              <MVar v="π" />* <MOp>=</MOp> <MVar v="argmin" roman /> <MVar v="G" />(<MVar v="π" />)
            </>
          ),
          symbols: [
            { sym: <MVar v="π" />, meaning: "A plan: a sequence of moves." },
            { sym: <MVar v="G" />, meaning: "Expected free energy: the predicted risk of a plan minus what it would teach you." },
          ],
          fits: "This adds a planner on top of the Action box.",
        },
      };
  }
}

// ---------------------------------------------------------------------------
// Floating panel
// ---------------------------------------------------------------------------

export function SlotExplainerPanel({
  which,
  anchor,
  params,
  agent,
  snapshot,
  W,
  onTry,
  onClose,
  gap = 12,
}: {
  which: ExplainKey;
  anchor: HTMLElement | null;
  params: FieldParams;
  agent: FieldAgent;
  /** Live group data for the "in the group right now" diagram (omit to hide it) */
  snapshot?: FieldSnapshot;
  W?: Float64Array;
  /** Runs this control's "Try it" scenario (omit to hide the button) */
  onTry?: (key: ExplainKey) => void;
  onClose: () => void;
  /** Space between the anchor's edge and the panel */
  gap?: number;
}) {
  const [showMath, setShowMath] = useState(false);
  const [bowlMode, setBowlMode] = useState<"single" | "competing">("competing");
  const panelRef = useRef<HTMLElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; maxH: number } | null>(null);
  const width = showMath ? 440 : 340;
  const placed = pos !== null;
  const ex = getExplainer(which, params, agent);

  useLayoutEffect(() => {
    if (!anchor) return;
    const place = () => {
      const r = anchor.getBoundingClientRect();
      const vw = window.innerWidth;
      let left: number;
      if (vw - r.right - gap * 2 >= width) left = r.right + gap;
      else if (r.left - gap * 2 >= width) left = r.left - width - gap;
      else left = clamp(r.left, gap, vw - width - gap);
      // Start level with the box, but slide up as far as needed to show the whole panel
      const vh = window.innerHeight;
      const contentH = Math.min(panelRef.current?.scrollHeight ?? 420, vh - gap * 2);
      const top = clamp(Math.min(r.top, vh - contentH - gap), gap, vh - gap - 160);
      setPos({ left, top, maxH: vh - top - gap });
    };
    place();
    // The box animates its width when it unfolds, so follow its size, not just the window's
    const ro = new ResizeObserver(place);
    ro.observe(anchor);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
    // Re-run once the panel exists (to measure it) and whenever the math section opens or closes
  }, [anchor, width, placed, gap]);

  // Escape closes this panel first, leaving the box open
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopImmediatePropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  if (!pos) return null;

  return createPortal(
    <aside
      ref={panelRef}
      {...{ [EXPLAINER_ATTR]: "" }}
      className="sr-explain-panel"
      style={{ left: pos.left, top: pos.top, width, maxHeight: pos.maxH }}
      role="dialog"
      aria-label={`How it works: ${ex.title}`}
    >
      <header className="sr-explain-head">
        <span className="sr-explain-kicker">How it works</span>
        <strong>{ex.title}</strong>
        <button type="button" className="sr-explain-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>

      {ex.plain.map((p) => (
        <p key={p} className="sr-explain-p">
          {p}
        </p>
      ))}

      <dl className="sr-explain-ends">
        <dt>Low</dt>
        <dd>{ex.low}</dd>
        <dt>High</dt>
        <dd>{ex.high}</dd>
      </dl>

      {ex.chart}

      {snapshot && W && (
        <section className="sr-explain-live">
          <span className="sr-explain-live-head">In the group right now</span>
          {which === "exposure" && (
            <>
              <div className="sr-sub-switch" role="group" aria-label="Pulls on this agent">
                <button
                  type="button"
                  className={bowlMode === "single" ? "active" : ""}
                  onClick={() => setBowlMode("single")}
                >
                  Outside evidence only
                </button>
                <button
                  type="button"
                  className={bowlMode === "competing" ? "active" : ""}
                  onClick={() => setBowlMode("competing")}
                >
                  Evidence + peers
                </button>
              </div>
              <FreeEnergyBowlSvg agent={agent} snapshot={snapshot} W={W} mode={bowlMode} />
            </>
          )}
          {which === "mask" && <PerceptionVsActionSvg agent={agent} snapshot={snapshot} W={W} />}
          {which === "certainty" && <PrecisionBellsSvg snapshot={snapshot} params={params} />}
          {which === "binary" && (
            <BeliefCompass2DSvg snapshot={snapshot} params={params} focalId={agent.id} />
          )}
          {which === "planner" && <EfePolicyBars agent={agent} />}
          {onTry && (
            <button type="button" className="sr-explain-try" onClick={() => onTry(which)}>
              ▶ {LOOP_SCENARIOS[which].label}
            </button>
          )}
        </section>
      )}

      <button
        type="button"
        className={`sr-explain-more${showMath ? " open" : ""}`}
        onClick={() => setShowMath((v) => !v)}
      >
        {showMath ? "Hide the math ▴" : "Show the math ▾"}
      </button>

      {showMath && (
        <section className="sr-explain-math">
          <div className="sr-m-display drop-eq sr-explain-eq">{ex.math.formula}</div>
          <table className="sr-explain-symbols">
            <tbody>
              {ex.math.symbols.map((s, i) => (
                <tr key={i}>
                  <th>{s.sym}</th>
                  <td>{s.meaning}</td>
                  <td className="now">{s.now ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="sr-explain-fits">
            <strong>Where it fits.</strong> {ex.math.fits}
          </p>
        </section>
      )}
    </aside>,
    document.body,
  );
}
