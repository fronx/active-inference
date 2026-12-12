import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { clamp } from "./colorMap.js";
import type { RealmExplainerSpec } from "./realmTypes.js";

/** Marks DOM belonging to the progressive-disclosure explainer so outside clicks keep the box open. */
export const EXPLAINER_ATTR = "data-loop-explainer";

export function ExplainerPanel({
  spec,
  anchor,
  onClose,
  gap = 12,
}: {
  spec: RealmExplainerSpec;
  anchor: HTMLElement | null;
  onClose: () => void;
  gap?: number;
}) {
  const [showMath, setShowMath] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; maxH: number } | null>(null);
  const width = showMath ? 440 : 340;
  const placed = pos !== null;

  useLayoutEffect(() => {
    if (!anchor) return;
    const place = () => {
      const r = anchor.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const horizPad = 12;
      const contentH = Math.min(panelRef.current?.scrollHeight ?? 420, vh - gap * 2);
      const inLowerHalf = r.top + r.height / 2 > vh * 0.5;

      if (inLowerHalf) {
        const dockEl = anchor.closest(".sr-loop-breakout")
          ? null
          : anchor.closest<HTMLElement>(".sr-sel-dock");
        const ceilingTop = dockEl ? Math.min(r.top, dockEl.getBoundingClientRect().top) : r.top;
        const availAbove = Math.max(160, ceilingTop - gap * 2);
        const usedH = Math.min(contentH, availAbove);
        const left = clamp(r.left, horizPad, Math.max(horizPad, vw - width - horizPad));
        const top = Math.max(gap, ceilingTop - gap - usedH);
        const maxH = Math.max(160, ceilingTop - gap - top);
        setPos({ left, top, maxH });
        return;
      }

      let left: number;
      if (vw - r.right - gap * 2 >= width) left = r.right + gap;
      else if (r.left - gap * 2 >= width) left = r.left - width - gap;
      else left = clamp(r.left, horizPad, Math.max(horizPad, vw - width - horizPad));
      left = clamp(left, horizPad, Math.max(horizPad, vw - width - horizPad));
      const top = clamp(Math.min(r.top, vh - contentH - gap), gap, vh - gap - 160);
      setPos({ left, top, maxH: vh - top - gap });
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(anchor);
    if (panelRef.current) ro.observe(panelRef.current);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [anchor, width, placed, gap, showMath, spec.title]);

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
      aria-label={`How it works: ${spec.title}`}
    >
      <header className="sr-explain-head">
        <span className="sr-explain-kicker">How it works</span>
        <strong>{spec.title}</strong>
        <button type="button" className="sr-explain-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>

      {spec.plain.map((p) => (
        <p key={p} className="sr-explain-p">
          {p}
        </p>
      ))}

      <dl className="sr-explain-ends">
        <dt>Low</dt>
        <dd>{spec.low}</dd>
        <dt>High</dt>
        <dd>{spec.high}</dd>
      </dl>

      {spec.chart}

      {(spec.liveDiagram || (spec.tryLabel && spec.onTry)) && (
        <section className="sr-explain-live">
          <span className="sr-explain-live-head">In the group right now</span>
          {spec.liveDiagram}
          {spec.tryLabel && spec.onTry && (
            <button type="button" className="sr-explain-try" onClick={spec.onTry}>
              ▶ {spec.tryLabel}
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
          <div className="sr-m-display drop-eq sr-explain-eq">{spec.math.formula}</div>
          <table className="sr-explain-symbols">
            <tbody>
              {spec.math.symbols.map((s, i) => (
                <tr key={i}>
                  <th>{s.sym}</th>
                  <td>{s.meaning}</td>
                  <td className="now">{s.now ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="sr-explain-fits">
            <strong>Where it fits.</strong> {spec.math.fits}
          </p>
        </section>
      )}
    </aside>,
    document.body,
  );
}
