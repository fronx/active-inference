import { TOUR_CHAPTERS, type ChapterAction, type TourChapter } from "../chapters";
import type { BeaconMode, RealmParams } from "../engine/types";

interface Props {
  mode: "tour" | "sandbox";
  chapterIdx: number;
  params: RealmParams;
  onSelectChapter: (idx: number) => void;
  onChapterAction: (action: ChapterAction) => void;
  onChangeParams: (patch: Partial<RealmParams>) => void;
  onEnterSandbox: () => void;
}

function ControlSlider({
  label,
  hint,
  value,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="sr-slider">
      <div className="sr-slider-head">
        <span className="sr-slider-label">{label}</span>
        <span className="sr-slider-val">{Math.round(value * 100)}%</span>
      </div>
      <input
        type="range"
        min={0}
        max={1}
        step={0.02}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="sr-slider-hint">{hint}</div>
    </div>
  );
}

export function TourSidebar({
  mode,
  chapterIdx,
  params,
  onSelectChapter,
  onChapterAction,
  onChangeParams,
  onEnterSandbox,
}: Props) {
  const chapter: TourChapter = TOUR_CHAPTERS[chapterIdx] ?? TOUR_CHAPTERS[0];

  if (mode === "tour") {
    return (
      <aside className="sr-sidebar">
        <div className="sr-chapter-pips" role="tablist" aria-label="Tour chapters">
          {TOUR_CHAPTERS.map((ch, idx) => (
            <button
              key={ch.id}
              type="button"
              className={`sr-pip${idx === chapterIdx ? " active" : ""}${idx < chapterIdx ? " done" : ""}`}
              onClick={() => onSelectChapter(idx)}
              title={`${ch.number}. ${ch.title}`}
            >
              {ch.number}
            </button>
          ))}
        </div>

        <div className="sr-kicker">
          Chapter {chapter.number} of {TOUR_CHAPTERS.length}
        </div>
        <h2 className="sr-chapter-title">{chapter.title}</h2>
        <div className="sr-chapter-sub">{chapter.subtitle}</div>

        <p className="sr-narrative">{chapter.narrative}</p>

        <div className="sr-watch-box">
          <div className="sr-watch-label">What to look for</div>
          <p>{chapter.watchFor}</p>
        </div>

        {chapter.tryActions.length > 0 && (
          <div className="sr-try-group">
            <div className="sr-try-label">Try it live</div>
            {chapter.tryActions.map((act) => (
              <button
                key={act.label}
                type="button"
                className="sr-action-btn"
                onClick={() => onChapterAction(act)}
              >
                {act.label}
              </button>
            ))}
          </div>
        )}

        <div className="sr-tour-nav">
          <button
            type="button"
            className="sr-nav-btn"
            disabled={chapterIdx === 0}
            onClick={() => onSelectChapter(chapterIdx - 1)}
          >
            ← Previous
          </button>
          {chapterIdx < TOUR_CHAPTERS.length - 1 ? (
            <button
              type="button"
              className="sr-nav-btn primary"
              onClick={() => onSelectChapter(chapterIdx + 1)}
            >
              Next Chapter →
            </button>
          ) : (
            <button
              type="button"
              className="sr-nav-btn primary"
              onClick={onEnterSandbox}
            >
              Open Sandbox →
            </button>
          )}
        </div>
      </aside>
    );
  }

  const beaconState: "off" | BeaconMode = !params.beaconActive
    ? "off"
    : params.beaconMode;

  return (
    <aside className="sr-sidebar">
      <div className="sr-kicker">Active Inference Physics Engine</div>
      <h2 className="sr-chapter-title">Free Sandbox</h2>
      <p className="sr-sandbox-intro">
        Every movement, tree branch, mask split, and excommunication follows directly from these
        free-energy precisions.
      </p>

      <div className="sr-quick-presets">
        <button type="button" className="sr-chip" onClick={() => onSelectChapter(0)}>
          Murmuration
        </button>
        <button type="button" className="sr-chip" onClick={() => onSelectChapter(1)}>
          Millipus
        </button>
        <button type="button" className="sr-chip" onClick={() => onSelectChapter(2)}>
          Cult Tree
        </button>
        <button type="button" className="sr-chip" onClick={() => onSelectChapter(4)}>
          PIMO
        </button>
        <button type="button" className="sr-chip" onClick={() => onSelectChapter(6)}>
          Schism
        </button>
      </div>

      <div className="sr-controls-scroll">
        <ControlSlider
          label="Normative Spirit"
          hint="0% = open flying flock · 100% = morphogenetic tree"
          value={params.normativeSpirit}
          onChange={(v) => onChangeParams({ normativeSpirit: v })}
        />
        <ControlSlider
          label="Social Alignment"
          hint="Strength of local neighbor & peer coupling"
          value={params.socialAlignment}
          onChange={(v) => onChangeParams({ socialAlignment: v })}
        />
        <ControlSlider
          label="Peer Policing & Membrane"
          hint="Active dissent policing & inward conformity threat"
          value={params.policing}
          onChange={(v) => onChangeParams({ policing: v })}
        />
        <ControlSlider
          label="Exclusivity"
          hint="Boundary sharpness & unit-level branch pruning"
          value={params.exclusivity}
          onChange={(v) => onChangeParams({ exclusivity: v })}
        />
        <ControlSlider
          label="Embodied Self Autonomy"
          hint="Personal life plans & reality pull (0% = self attenuated)"
          value={params.selfAutonomy}
          onChange={(v) => onChangeParams({ selfAutonomy: v })}
        />
        <ControlSlider
          label="Unit Specialization (Millipus)"
          hint="Complementary unit roles without forced consensus"
          value={params.unitSpecialization}
          onChange={(v) => onChangeParams({ unitSpecialization: v })}
        />
        <ControlSlider
          label="Ambient Reality Access"
          hint="Direct outside evidence reaching interior nodes"
          value={params.realityAccess}
          onChange={(v) => onChangeParams({ realityAccess: v })}
        />

        <div className="sr-beacon-box">
          <div className="sr-slider-head">
            <span className="sr-slider-label">Interactive Canvas Beacon</span>
          </div>
          <div className="sr-segmented">
            <button
              type="button"
              className={beaconState === "off" ? "active" : ""}
              onClick={() => onChangeParams({ beaconActive: false })}
            >
              Off
            </button>
            <button
              type="button"
              className={beaconState === "predator" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "predator",
                  beaconRadius: 0.23,
                  beaconStrength: 1.0,
                })
              }
            >
              Predator
            </button>
            <button
              type="button"
              className={beaconState === "reality" ? "active" : ""}
              onClick={() =>
                onChangeParams({
                  beaconActive: true,
                  beaconMode: "reality",
                  beaconRadius: 0.20,
                  beaconStrength: 1.0,
                })
              }
            >
              Reality
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
}
