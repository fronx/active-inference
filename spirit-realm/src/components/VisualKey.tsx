interface Props {
  open: boolean;
  onClose: () => void;
}

export function VisualKey({ open, onClose }: Props) {
  if (!open) return null;

  return (
    <div className="sr-key-popover" role="dialog" aria-label="Spirit Realm State and Color Key">
      <div className="sr-insp-head">
        <h3>State &amp; Color Key</h3>
        <button type="button" className="sr-close-btn" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="sr-key-section-title">What Do x and y Mean? (Read-Only Views)</div>
      <ul className="sr-key-list">
        <li>
          <span className="dot cyan" />
          <span>
            <strong>Interaction Space</strong> = isotropic 2D physical/social proximity (who is near
            whom, exposed rim vs. sheltered interior, flight &amp; predators). Physics always runs
            here.
          </span>
        </li>
        <li>
          <span className="dot hue-wheel" />
          <span>
            <strong>Belief Space</strong> = live 2D plot of private stance <strong>b</strong> ∈ ℝ²
            (<strong>drag any dot</strong> to pull a mind or leader into new territory!); dashed
            violet cords link private core <em>b</em> to public mask <em>s</em>.
          </span>
        </li>
        <li>
          <span className="dot amber" />
          <span>
            <strong>Tree (Read-Only)</strong> = projects emergent deference tiers vertically (zero
            effect on physics).
          </span>
        </li>
      </ul>

      <div className="sr-key-section-title" style={{ marginTop: 10 }}>
        Local Dynamical State
      </div>
      <ul className="sr-key-list">
        <li>
          <span className="dot hue-wheel" />
          <span>
            <strong>360° Hue + Saturation</strong> = 2D belief vector (<strong>b</strong> ∈ ℝ²).
            Inner core = private belief <em>b</em>; outer rim = public speech <em>s</em>. No hue has
            built-in privilege.
          </span>
        </li>
        <li>
          <span className="dot violet" />
          <span>
            <strong>Violet halo &amp; branch</strong> = PIMO mask tension (‖<em>s</em> − <em>b</em>
            ‖, core ≠ rim).
          </span>
        </li>
        <li>
          <span className="dot amber" />
          <span>
            <strong>Gold ring &amp; pill</strong> = Self-Made Apex (lowest variance <em>σ²</em> &amp;
            highest incoming trust — can hold any hue).
          </span>
        </li>
        <li>
          <span className="dot dashed" />
          <span>
            <strong>Dashed halo around node</strong> = Local uncertainty <em>σ²</em>.
          </span>
        </li>
      </ul>

      <div className="sr-key-section-title" style={{ marginTop: 10 }}>
        Emergent Graph, Beacons &amp; Lenses
      </div>
      <ul className="sr-key-list">
        <li>
          <span className="dot white-ring" />
          <span>
            <strong>White ring</strong> = Counter-Reality Beacon; <strong>muted rim dots</strong> =
            reciprocal everyday World Passersby (<strong>drag any rim dot</strong> into the cult:
            high certainty <em>evangelizes</em> them into <strong>gold-rimmed Converts</strong>,
            while high <em>Black-and-white thinking</em> enrages opposing passersby into{" "}
            <strong>fiery counter-predators</strong>!).
          </span>
        </li>
        <li>
          <span className="dot diamond" />
          <span>
            <strong>White-bordered Diamond (◆)</strong> = User-placed <strong>External Influence</strong>{" "}
            (click <em>+ Influence</em> or <strong>Shift-click</strong> canvas; drag in Space or Belief
            Space; right-click for menu). Rigid collectives steer away via exact −∇ₓ<em>F</em>!
          </span>
        </li>
        <li>
          <span className="dot cyan" />
          <span>
            <strong>Selection Detail Dock &amp; Multi-Select</strong> = Click any agent,{" "}
            <strong>Shift/Cmd-click</strong>, or <strong>Shift+drag</strong> a box to pop up the
            bottom detail bar automatically (tune per-node <em>αᵢ</em>, <em>Πᵢ</em>, mask <em>λᵢ</em>,
            or inject certainty/doubt/flips; dashed cyan ring = custom node priors).
          </span>
        </li>
        <li>
          <span className="dot rose" />
          <span>
            <strong>Epistemic Predator / Apostate</strong> = pulls individuals off their cult in Belief
            Space. High <em>Confidence</em> (low σₚ²) recruits followers as a <strong>Rival Leader</strong>;
            low <em>Confidence</em> frees independent POMOs; <em>Susceptibility</em> lets the group
            convert it (mint); <em>Apostate Drive</em> &gt; 42% turns shunned POMOs militant.
          </span>
        </li>
        <li>
          <span className="dot dashed" />
          <span>
            <strong>Dashed hull</strong> = Disconnected trust cluster (tinted by its mean hue;
            <em> Bundle</em> in 2D Plurality, <em>Camp</em> in 1D Binary Tribes).
          </span>
        </li>
        <li>
          <span className="dot slate-line" />
          <span>
            <strong>Curved branch vs faint line</strong> = Asymmetric deference (<em>W</em>ᵢⱼ &gt;{" "}
            <em>W</em>ⱼᵢ) vs symmetric peers; orbs smoothly unfold wings in flight.
          </span>
        </li>
      </ul>
    </div>
  );
}
