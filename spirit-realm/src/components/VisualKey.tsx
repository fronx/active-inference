interface Props {
  open: boolean;
  mode?: "studio" | "emergent";
  onClose: () => void;
}

export function VisualKey({ open, mode = "studio", onClose }: Props) {
  if (!open) return null;

  if (mode === "emergent") {
    return (
      <div className="sr-key-popover" role="dialog" aria-label="Zero-Scaffold Color & State Key">
        <div className="sr-insp-head">
          <h3>Zero-Scaffold State &amp; Color Key</h3>
          <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>

        <div className="sr-key-section-title">Local Dynamical State</div>
        <ul className="sr-key-list">
          <li>
            <span className="dot cyan-rose" />
            <span>
              <strong>Blue (−1) ↔ Red (+1)</strong> = Symmetric 1D belief axis (core = private{" "}
              <em>b</em>, rim = public speech <em>s</em>). Neither color is a built-in “normative”
              side.
            </span>
          </li>
          <li>
            <span className="dot violet" />
            <span>
              <strong>Violet halo &amp; branch</strong> = PIMO mask tension (|<em>s</em> −{" "}
              <em>b</em>|, core ≠ rim).
            </span>
          </li>
          <li>
            <span className="dot amber" />
            <span>
              <strong>Gold ring &amp; pill</strong> = Emergent Apex (lowest variance{" "}
              <em>σ²</em> &amp; top incoming trust — can be Red or Blue).
            </span>
          </li>
          <li>
            <span className="dot dashed" />
            <span>
              <strong>Dashed halo around node</strong> = Local epistemic uncertainty (<em>σ²</em>).
            </span>
          </li>
        </ul>

        <div className="sr-key-section-title" style={{ marginTop: 10 }}>
          Emergent Graph &amp; Beacons
        </div>
        <ul className="sr-key-list">
          <li>
            <span className="dot emerald" />
            <span>
              <strong>Emerald ring</strong> = Counter-Reality Beacon (dot shows empirical pole it
              broadcasts).
            </span>
          </li>
          <li>
            <span className="dot dashed" />
            <span>
              <strong>Dashed cluster hull</strong> = Disconnected trust clique (tinted by that
              cluster’s mean belief).
            </span>
          </li>
          <li>
            <span className="dot slate-line" />
            <span>
              <strong>Curved branch vs faint line</strong> = Asymmetric deference (
              <em>W</em>ᵢⱼ &gt; <em>W</em>ⱼᵢ) vs symmetric peers; wings unfold smoothly with speed.
            </span>
          </li>
        </ul>
      </div>
    );
  }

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
