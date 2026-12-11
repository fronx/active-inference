import { useState } from "react";

export interface EqToken {
  /** Mathematical symbol or literal operator */
  sym: string;
  /** Live numeric value substituted when "Numbers" mode is active */
  val?: string;
  /** Semantic accent color matching the canvas & diagrams */
  color?: string;
  /** Plain-English title shown on hover/tap */
  name?: string;
  /** Concise 1-sentence intuition shown on hover/tap */
  meaning?: string;
}

interface Props {
  tokens: EqToken[];
  defaultHint?: string;
}

/**
 * Interactive color-coded equation card:
 * - Hover or tap any mathematical symbol to see its plain-English role + live value
 * - Toggle "Symbols" <-> "Numbers" to watch the live simulation substitute real values in place
 */
export function LiveEquationCard({ tokens, defaultHint }: Props) {
  const [showNumbers, setShowNumbers] = useState(false);
  const [activeIdx, setActiveIdx] = useState<number | null>(null);
  const [pinnedIdx, setPinnedIdx] = useState<number | null>(null);

  const inspectIdx = pinnedIdx ?? activeIdx;
  const activeTok = inspectIdx !== null ? tokens[inspectIdx] : null;

  return (
    <div className="sr-live-eq">
      <div className="sr-live-eq-head">
        <span className="sr-live-eq-label">
          {showNumbers ? "Live Numbers" : "Notation · Tap Symbol"}
        </span>
        <div className="sr-live-eq-toggle" role="group" aria-label="Equation display mode">
          <button
            type="button"
            className={!showNumbers ? "active" : ""}
            onClick={() => setShowNumbers(false)}
          >
            Symbols
          </button>
          <button
            type="button"
            className={showNumbers ? "active" : ""}
            onClick={() => setShowNumbers(true)}
          >
            Numbers
          </button>
        </div>
      </div>

      <div className="sr-live-eq-line">
        {tokens.map((tok, idx) => {
          const isInteractive = Boolean(tok.name || tok.meaning);
          const display = showNumbers && tok.val !== undefined ? tok.val : tok.sym;
          if (!isInteractive) {
            return (
              <span key={idx} className="sr-eq-op">
                {display}
              </span>
            );
          }
          const isLit = inspectIdx === idx;
          return (
            <button
              key={idx}
              type="button"
              className={`sr-eq-tok${isLit ? " lit" : ""}`}
              style={{
                color: tok.color ?? "#7dd3fc",
                borderBottomColor: isLit
                  ? tok.color ?? "#7dd3fc"
                  : `${tok.color ?? "#7dd3fc"}66`,
              }}
              onMouseEnter={() => setActiveIdx(idx)}
              onMouseLeave={() => setActiveIdx((cur) => (cur === idx ? null : cur))}
              onClick={() => setPinnedIdx((cur) => (cur === idx ? null : idx))}
            >
              {display}
            </button>
          );
        })}
      </div>

      <div className="sr-live-eq-note">
        {activeTok && activeTok.name ? (
          <>
            <strong style={{ color: activeTok.color ?? "#7dd3fc" }}>
              {activeTok.sym}
              {activeTok.val ? ` (${activeTok.val})` : ""}
            </strong>{" "}
            <span className="sr-eq-note-name">{activeTok.name}:</span> {activeTok.meaning}
          </>
        ) : (
          <span className="sr-eq-note-muted">
            {defaultHint ?? "Hover or tap any colored symbol above to decode it — or switch to Numbers."}
          </span>
        )}
      </div>
    </div>
  );
}
