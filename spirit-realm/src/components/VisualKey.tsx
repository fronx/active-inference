interface Props {
  open: boolean;
  onClose: () => void;
}

export function VisualKey({ open, onClose }: Props) {
  if (!open) return null;
  return (
    <div className="sr-key-popover" role="dialog" aria-label="How to read Spirit Realm">
      <div className="sr-insp-head">
        <h3>How to Read Each Node</h3>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="sr-key-diagram">
        <svg viewBox="0 0 260 112" width="100%">
          {/* Left arc (Whole) */}
          <path
            d="M 130 82 A 26 26 0 0 1 130 30"
            fill="none"
            stroke="#fb7185"
            strokeWidth="4"
            strokeLinecap="round"
          />
          {/* Right arc (Inner Unit) */}
          <path
            d="M 130 30 A 26 26 0 0 1 130 82"
            fill="none"
            stroke="#34d399"
            strokeWidth="4"
            strokeLinecap="round"
          />
          {/* Public mask rim */}
          <circle cx="130" cy="56" r="16" fill="#22d3ee" stroke="#f43f5e" strokeWidth="4.5" />

          {/* Callouts */}
          <text x="12" y="34" fill="#fda4af" fontSize="10" fontWeight="600">
            Left arc:
          </text>
          <text x="12" y="46" fill="#cbd5e1" fontSize="9.5">
            Whole alignment
          </text>
          <line x1="94" y1="42" x2="104" y2="46" stroke="#64748b" strokeWidth="1" />

          <text x="172" y="34" fill="#6ee7b7" fontSize="10" fontWeight="600">
            Right arc:
          </text>
          <text x="172" y="46" fill="#cbd5e1" fontSize="9.5">
            Unit alignment
          </text>
          <line x1="167" y1="42" x2="156" y2="46" stroke="#64748b" strokeWidth="1" />

          <text x="12" y="84" fill="#67e8f9" fontSize="10" fontWeight="600">
            Inner fill:
          </text>
          <text x="12" y="96" fill="#cbd5e1" fontSize="9.5">
            Private self (b)
          </text>

          <text x="172" y="84" fill="#fb7185" fontSize="10" fontWeight="600">
            Outer rim:
          </text>
          <text x="172" y="96" fill="#cbd5e1" fontSize="9.5">
            Public mask (s)
          </text>
        </svg>
      </div>

      <ul className="sr-key-list">
        <li>
          <span className="dot cyan" /> <strong>Cyan</strong> = External empirical reality (−1)
        </li>
        <li>
          <span className="dot rose" /> <strong>Rose-Crimson</strong> = Collective Spirit / Dogma (+1)
        </li>
        <li>
          <span className="dot violet" /> <strong>Cyan core + Crimson rim</strong> = PIMO (private doubt, public mask)
        </li>
        <li>
          <span className="dot amber" /> <strong>Amber glow</strong> = Active peer policing minimizing dissent
        </li>
        <li>
          <span className="dot dashed" /> <strong>Branch thickness</strong> = Membrane bond (snaps when severed)
        </li>
      </ul>
    </div>
  );
}
