# Session Notes

## [spirit-realm-ui] 2026-12-12
**Focus**: Keep simplifying the Spirit Realm UI: plain words, fewer controls, explanations where you look
**Status**: in-progress

### Accomplished
- Dropped the Full Math Sheet and inline Math section (MasterSystemCard deleted); maths lives in each control's How-it-works panel. Dropped the top-bar metrics pills and the event readout.
- Top bar is now: name · player (round Reset / Play-Pause / Step icons, mm:ss.t stopwatch with fixed-width digits, one cycling speed button). Bottom timeline removed; canvas paddings updated.
- Flat/Model are full-width panel tabs with icons (custom loop icon for Model). Flat view grouped by loop stage (World → Sensation → Model → Action) using the loop's MarkedSlider, real switches, "?" explainers on every control, "Outcast backlash" (was Apostate Drive).
- Presets: no glide bar; click → sliders settle in 1s. Glides now advance in wall-clock time (were sim time, so ran ~2× slow and drifted from Try-it events).
- Group-state label ("1 group · 3 tiers") moved to the Emergent tree header. Sensitivity ends: Thick-skinned ↔ Thin-skinned.
- Selection cards: read-only header (role · Confidence · Speech), sliders, then an action footer; no Greek symbols, no "it". Card 10px from bottom.
- Removed Prophet (UI + engine event); its hold timer is renamed certaintyBoost (used by the Certainty action).
- Belief map drags move the selected agent; a click switches agents.
- Key box replaced by decomposition hover tooltips on agents, links, outsiders, predator, reality source and influences (`mapHover.ts` + `MapHoverTooltip.tsx`): the thing as drawn, then each visual layer drawn alone with its meaning.

### Open Threads
- Text labels painted on the map still use old vocabulary (SELF-MADE APEX, PIMO MASK, OUT · FREE, PREDATOR · DRAG) — tooltips now explain marks, so labels could go plain or be dropped
- `mapHover.ts` repeats FieldCanvas drawing thresholds by hand — keep in sync (or extract shared constants)
- "Outcast backlash" has no How-it-works explainer yet
- Narrow window (< ~900px) layout overlaps the right dock
- Curves exist only for the two Sensation controls; preset names still story vocabulary
- Pre-existing lint errors: 4 in App.tsx, 4 in FieldCanvas.tsx, 1 in RightLensDock.tsx

### Key Locations
- `spirit-realm/src/components/mapHover.ts` / `MapHoverTooltip.tsx` — hover decomposition
- `spirit-realm/src/components/SlotExplainer.tsx` — How-it-works panel (shared by Model loop and Flat view)
- `spirit-realm/src/components/LabSidebar.tsx` — Flat view
- `spirit-realm/src/components/SelectionDock.tsx` — agent / entity cards
- `spirit-realm/src/components/TimelineDock.tsx` — player in the top bar

## [spirit-realm-ui] 2026-12-11
**Focus**: Simplify the Spirit Realm UI: plain language, progressive disclosure, one page
**Status**: in-progress

### Accomplished
- Loop boxes use plain names tied to the math: Sensitivity to disagreement (Π, gap between what a neighbour says and what I believe), Trust in confident people (α), Black-and-white thinking (Nuanced ↔ Black or white), Pressure to fit in, Contact with outside reality. Same names across Lab sidebar, chapter text, per-agent menus, glide bar, math sheet.
- Closed boxes show named bands at engine thresholds (e.g. Model: Nuanced <22%, Leaning two-sided, Black & white ≥45%) instead of percentages.
- Each control has a "?" opening a floating "How it works" panel: plain explanation → low/high → curve → live group diagram + "Try it" scenario → "Show the math" with every symbol explained.
- Chapters 02–06 folded into those panels (diagrams + scenarios in `loopScenarios.ts`); one page with a Flat ↔ Model view switch replaces the Spirit Lab / Toolkit Tour modes.
- One loop on/off switch on the loop itself (removed AIF pill, chapter button pair, centre-box menu); Lab shows a "Turn on" banner when off.
- Map toolbar: ▲ ◎ ◆ placeables + Prophet · Shock · Expose apex events, flat (no nested outlines) with tooltips. Dropped Predator raid (= placing ▲) and Leak (= placing ◎).
- Flush layout: panels against window edges, hairline borders, CSS vars `--sr-bar-h` / `--sr-dock-w`.

### Open Threads
- Regime headline in Flat view ("Living Flock") is an interpretation, not a description — replace with a descriptive label
- Curves exist only for the two Sensation controls; others show live diagrams but no shape curve
- "New seed" (reshuffle) button was dropped with chapter 05 — re-add next to Reset if wanted
- App.tsx canvas insets (344/500, 288) must be kept in sync with CSS by hand
- 5 pre-existing lint errors in App.tsx, 4 in FieldCanvas.tsx

### Key Locations
- `spirit-realm/src/components/SlotExplainer.tsx` — How-it-works panel, curves, symbol tables
- `spirit-realm/src/components/loopScenarios.ts` — Try-it scenarios (former chapters 02–06)
- `spirit-realm/src/components/ActiveInferenceLoop.tsx` — loop boxes, band labels, power switch
- `spirit-realm/src/components/EntityToolbar.tsx` — map toolbar

## [psychology-web-ui] 2026-03-31
**Focus**: Interactive browser UI for psychology active inference model
**Status**: in-progress

### Accomplished
- Removed categorical belief layer — hidden causes are now direct beliefs: [expected_energy, expected_reward, expected_fatigue]. Categories (healthy/depressed/manic) exist only as UI presets.
- Modularized Octave code into `psychology/` folder: `dem_psychology_core.m`, `psychology_expect.m`, `psychology_observe.m`, `psychology_extract.m`, `psychology_params.m`
- Built React frontend (Vite + Recharts) with parameter sliders and 4 charts. Express backend spawns persistent Octave worker. Disk + client-side caching by parameter hash. SSE streaming.
- Fixed Octave IPC — switched from stdin pipe to named FIFO at `/tmp/octave_psychology_worker`
- Adapted session-start skill for slow-pace projects: briefing shows last 3 active days (not calendar days), done-stream prune threshold extended to 2 weeks
- Replaced preset dropdown with one-click button row (auto-runs simulation on click)
- Synced web UI data pipeline with new state-space model: added reserves, effort, fatigueState, actionTarget traces through server types, SSE streaming, client types, and charts
- Updated chart panels to match dem_psychology.m: "State-gated expenditure" and "Outcomes and cost memory"
- Cleared stale simulation cache (old schema)
- Auto-run healthy preset on first load
- URL-based history: params encoded in URL (`?p=healthy` or `?b=...&pv=...&sv=...&n=...`), browser back/forward restores and re-runs
- Added activation and opportunity traces to UI pipeline
- Fixed Y-axis tick labels (explicit ticks instead of Recharts auto-generation on non-round domains)
- Added capacity trace to data pipeline and body state chart
- Server now kills Octave worker on SIGINT/SIGTERM shutdown
- Added variable guide glossary below charts

### Open Threads
- `web/client/README.md` still has Vite boilerplate — replace or delete
- Preset param values in presets.ts and server index.ts still old — need updating when psychology_params.m changes

### Next Steps
- Smoke test full stack with the new state-space model
- Update preset values once regime parameters are finalized

### Key Locations
- `psychology/dem_psychology_core.m` — core simulation (now with hidden states)
- `psychology/psychology_defaults.m` — shared parameters and initial conditions
- `psychology/psychology_worker.m` — persistent Octave worker
- `web/server/src/octave.ts` — worker management
- `web/client/src/components/` — UI components
- `.claude/skills/session-start/SKILL.md` — session start skill
