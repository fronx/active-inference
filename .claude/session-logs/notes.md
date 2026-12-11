# Session Notes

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
