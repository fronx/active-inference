import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  DIDACTIC_PRESETS,
  DIDACTIC_SCENARIOS,
  Level1cDidacticController,
  confidenceToSigma2,
  createOutsiderSpec,
  describeLevel1cHover,
  didacticControlsToLevel1cPatch,
  level1cParamsToDidacticControls,
  sigma2ToConfidence,
  type DidacticControls,
} from "../models/level1cDidacticAdapter.js";
import { DEFAULT_LEVEL1C_PARAMS, computeArenaBounds, type Level1cAgentOverrides } from "../models/level1cModel.js";
import { expandNamedLayout, getAgentArchetype } from "../models/level1cLayoutLoader.js";

function collectSourceFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    if (entry.startsWith(".")) continue;
    const full = path.join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      out.push(...collectSourceFiles(full));
    } else if (/\.(ts|tsx)$/.test(entry)) {
      out.push(full);
    }
  }
  return out;
}

describe("Shared UI library & Level 1c didactic adapter", () => {
  it("enforces strict layer boundary: zero ../engine/* imports in ui/, levels/, models/, lab/", () => {
    const srcRoot = path.resolve(import.meta.dirname, "..");
    const checkedDirs = ["ui", "levels", "models", "lab"];
    const violations: string[] = [];
    for (const sub of checkedDirs) {
      const files = collectSourceFiles(path.join(srcRoot, sub));
      for (const f of files) {
        const txt = readFileSync(f, "utf8");
        const importLines = txt
          .split(/\r?\n/)
          .filter((line) => /^\s*(import|export)\b.*from\s+["'].*engine\//.test(line));
        if (importLines.length > 0) {
          violations.push(`${path.relative(srcRoot, f)}: ${importLines.join(" | ")}`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("loads declarative JSON layouts and archetypes with exact agent counts", () => {
    const expected: ReadonlyArray<readonly [string, number]> = [
      ["craft_pockets", 7],
      ["bunker_vs_craft", 16],
      ["evangelical_outreach", 12],
      ["territorial_competition", 16],
      ["cult_vs_mainstream", 24],
      ["cult_24", 24],
    ];
    for (const [id, count] of expected) {
      const expanded = expandNamedLayout(id, count);
      expect(expanded).not.toBeNull();
      expect(expanded?.length).toBe(count);
    }
    expect(getAgentArchetype("cult")?.groupTag).toBe("cult");
    expect(getAgentArchetype("mainstream")?.groupTag).toBe("mainstream");
    expect(getAgentArchetype("outsider")?.groupTag).toBe("outsider");
  });

  it("round-trips confidence <-> sigma2 and all 7 didactic sliders monotonically", () => {
    for (const c of [0, 0.15, 0.4, 0.68, 0.9, 1]) {
      const s2 = confidenceToSigma2(c);
      const back = sigma2ToConfidence(s2);
      expect(Math.abs(back - c)).toBeLessThan(1e-6);
    }
    expect(confidenceToSigma2(0.9)).toBeLessThan(confidenceToSigma2(0.2));

    const sliderKeys: Array<
      Exclude<keyof DidacticControls, "terrainMode" | "needsEnabled" | "loopEnabled">
    > = [
      "realityExposure",
      "worldMalleability",
      "disagreementSensitivity",
      "certaintyDeference",
      "binaryThinking",
      "conformityPressure",
      "agencyDrive",
    ];

    for (const key of sliderKeys) {
      const mappedVals: number[] = [];
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        const patch = didacticControlsToLevel1cPatch({ [key]: v });
        const merged = { ...DEFAULT_LEVEL1C_PARAMS, ...patch };
        const round = level1cParamsToDidacticControls(merged, true);
        expect(Math.abs(round[key] - v)).toBeLessThan(0.02);
        mappedVals.push(round[key]);
      }
      for (let i = 1; i < mappedVals.length; i++) {
        expect(mappedVals[i]!).toBeGreaterThan(mappedVals[i - 1]!);
      }
    }
  });

  it("runs all 7 public presets cleanly for 60 frames with proper flock vs cult enclosure", () => {
    expect(DIDACTIC_PRESETS.map((p) => p.id)).toEqual([
      "solo",
      "flock",
      "tribes",
      "hierarchy",
      "evangelists",
      "cult",
      "cult_vs_mainstream",
    ]);

    for (const preset of DIDACTIC_PRESETS) {
      const ctrl = new Level1cDidacticController(preset.id, 42);
      const initialSnap = ctrl.buildSnapshot(null);

      if (preset.id === "cult_vs_mainstream") {
        const mainstreamCount = initialSnap.agents.filter((a) => a.groupTag === "mainstream").length;
        const cultCount = initialSnap.agents.filter((a) => a.groupTag === "cult").length;
        expect(mainstreamCount).toBe(14);
        expect(cultCount).toBe(10);
      }

      for (let k = 0; k < 60; k++) {
        ctrl.step(0.025, 0.016);
      }
      const snap = ctrl.buildSnapshot(null);
      expect(snap.agents.length).toBeGreaterThan(0);
      expect(Number.isFinite(snap.metrics.meanEmpowerment)).toBe(true);
      expect(Number.isFinite(snap.metrics.worldCoverage)).toBe(true);
      expect(snap.focalForces.length).toBeGreaterThan(0);
      expect(snap.focalErrors.length).toBe(4);

      for (const a of snap.agents) {
        expect(Number.isFinite(a.x)).toBe(true);
        expect(Number.isFinite(a.y)).toBe(true);
        expect(Number.isFinite(a.bx)).toBe(true);
        expect(Number.isFinite(a.by)).toBe(true);
        expect(Number.isFinite(a.sigma2)).toBe(true);
        expect(Number.isFinite(a.empowerment)).toBe(true);
      }
      for (let g = 0; g < snap.grid.zx.length; g++) {
        expect(Number.isFinite(snap.grid.zx[g]!)).toBe(true);
        expect(Number.isFinite(snap.grid.alpha[g]!)).toBe(true);
      }

      const maxEnclosure = snap.clusters.reduce((m, c) => Math.max(m, c.enclosure), 0);
      if (preset.id === "flock") {
        expect(maxEnclosure).toBe(0);
      } else if (preset.id === "cult" || preset.id === "cult_vs_mainstream") {
        expect(maxEnclosure).toBeGreaterThan(0.08);
      }
    }
  });

  it("supports group/outsider spawning, field painting, shock events, pinning, loop toggle, and hover inspection", () => {
    const ctrl = new Level1cDidacticController("flock", 7);
    const startN = ctrl.model.state.agents.length;

    const outsiderIds = ctrl.spawnOutsiderAt(0.45, 0.15);
    expect(outsiderIds.length).toBe(1);
    const outsiderIds2 = ctrl.spawnOutsiderAt(-0.45, 0.15);
    const o1 = ctrl.model.state.agents[outsiderIds[0]!]!;
    const o2 = ctrl.model.state.agents[outsiderIds2[0]!]!;
    // Rapidly spawned outsiders should bring distinct outside-world belief directions/colors
    expect(Math.hypot(o1.bx - o2.bx, o1.by - o2.by)).toBeGreaterThan(0.5);
    const cultIds = ctrl.spawnCultGroupAt(-0.4, 0.2, 6);
    expect(cultIds.length).toBe(6);
    const mainIds = ctrl.spawnMainstreamGroupAt(0.4, -0.3, 6);
    expect(mainIds.length).toBe(6);
    expect(ctrl.model.state.agents.length).toBe(startN + 14);

    ctrl.model.paintWorldField(0.1, 0.1, 0.85, -0.25, 0.24, 0.5);
    ctrl.model.setPinnedBelief(0, 0.5, -0.5);
    ctrl.model.setPinnedConfidence([0], true, confidenceToSigma2(0.85));

    const wedgeRes = ctrl.model.triggerDidacticEvent("wedge");
    expect(wedgeRes.patchUpdated).toBe(false);
    const exposeRes = ctrl.model.triggerDidacticEvent("expose_apex");
    expect(exposeRes.patchUpdated).toBe(true);
    expect(exposeRes.focalId).not.toBeNull();

    ctrl.step(0.025, 0.016);
    ctrl.setControls({ loopEnabled: false });
    ctrl.step(0.025, 0.016);
    expect(ctrl.getControls().loopEnabled).toBe(false);

    // Also test a scenario glide to completion
    ctrl.startScenarioGlide(DIDACTIC_SCENARIOS.certainty);
    for (let i = 0; i < 40; i++) {
      ctrl.step(0.02, 0.05);
    }

    const snap = ctrl.buildSnapshot(0);
    const hoverAgent = describeLevel1cHover({ kind: "agent", id: 0 }, snap, true);
    expect(hoverAgent?.title).toContain("#0");
    const hoverReality = describeLevel1cHover({ kind: "reality" }, snap, true);
    expect(hoverReality?.title).toContain("Reality");
    if (snap.edges.length > 0) {
      const e = snap.edges[0]!;
      const hoverEdge = describeLevel1cHover(
        { kind: "edge", from: e.from, to: e.to, branch: e.isPrimaryBranch },
        snap,
        true,
      );
      expect(hoverEdge?.title).toContain("→");
    }

    // Verify uniform regime presets glide sliders in-place without resetting the scene
    const glideCtrl = new Level1cDidacticController("flock", 42);
    const originalModel = glideCtrl.model;
    const originalN = originalModel.state.agents.length;
    glideCtrl.spawnOutsiderAt(0.4, 0.2);
    expect(glideCtrl.model.state.agents.length).toBe(originalN + 1);
    for (const nextPreset of ["hierarchy", "cult", "tribes", "evangelists", "flock"] as const) {
      glideCtrl.startPresetGlide(nextPreset);
      expect(glideCtrl.model).toBe(originalModel);
      expect(glideCtrl.model.state.agents.length).toBe(originalN + 1);
      for (let k = 0; k < 15; k++) glideCtrl.step(0.025, 0.1);
    }
    // Cult vs. Mainstream divides the room into two contrasting groups
    glideCtrl.startPresetGlide("cult_vs_mainstream");
    expect(glideCtrl.model).not.toBe(originalModel);
    expect(glideCtrl.model.state.agents.filter((a) => a.groupTag === "cult").length).toBe(10);
    expect(glideCtrl.model.state.agents.filter((a) => a.groupTag === "mainstream").length).toBe(14);
    // Gliding from Cult vs. Mainstream back to Flock clears group overrides in-place without resetting
    const cvmModel = glideCtrl.model;
    glideCtrl.startPresetGlide("flock");
    expect(glideCtrl.model).toBe(cvmModel);
    expect(glideCtrl.model.state.agents.every((a) => a.groupTag === null)).toBe(true);

    // Contextual preset application: applies exclusively to selected agents without moving global controls
    const beforeCtrl = glideCtrl.getControls();
    expect(glideCtrl.applyPresetToSelection("cult", [0, 1])).toBe(true);
    expect(glideCtrl.getControls().conformityPressure).toBeCloseTo(beforeCtrl.conformityPressure, 5);
    expect(glideCtrl.model.state.agents[0]!.groupTag).toBe("cult");
    expect(glideCtrl.model.state.agents[1]!.groupTag).toBe("cult");
    expect(glideCtrl.model.state.agents[2]!.groupTag).toBeNull();
    expect(glideCtrl.model.state.agents[0]!.piConformity).toBeGreaterThan(3.0);

    // 1,000-node sparse WebGL2 crowd mode builds zero-N^2 SoA snapshot cleanly
    glideCtrl.setPopulation(1000);
    glideCtrl.step(0.016, 0.016);
    const snap1k = glideCtrl.buildSnapshot(null, false);
    expect(snap1k.metrics.aliveCount).toBe(1000);
    expect(snap1k.W.length).toBe(0);
    expect(snap1k.soa).toBeDefined();
    expect(snap1k.soa!.count).toBe(1000);
    expect(snap1k.soa!.grid?.gridN).toBe(48);
  });

  it("spawns diverse outsiders spanning all 10 trait overrides, certainty, velocity, and anti-assimilation spectrum", () => {
    const mulberry32 = (seed: number): (() => number) => {
      let a = seed >>> 0;
      return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };

    const rng = mulberry32(20261212);
    const specs = Array.from({ length: 30 }, (_, idx) =>
      createOutsiderSpec(0.3, -0.2, undefined, idx, rng),
    );

    const overrideKeys: ReadonlyArray<keyof Level1cAgentOverrides> = [
      "g0",
      "piBms",
      "eOut",
      "sigmaSoc2",
      "igWeight",
      "piConformity",
      "piAuth",
      "ePref",
      "c0",
      "piSelf",
    ];

    for (const sp of specs) {
      expect(sp.x).toBeCloseTo(0.3, 6);
      expect(sp.y).toBeCloseTo(-0.2, 6);
      expect(sp.groupTag).toBe("outsider");
      expect(sp.overrides).toBeDefined();
      for (const k of overrideKeys) {
        const val = sp.overrides![k];
        expect(typeof val).toBe("number");
        expect(Number.isFinite(val)).toBe(true);
      }
      expect(sp.sigma2).toBeGreaterThanOrEqual(0.022);
      expect(sp.sigma2).toBeLessThanOrEqual(0.68);
      const g0 = sp.overrides!.g0!;
      const expectedGateLogit = Math.max(-3.0, Math.min(3.2, Math.log(g0 / (1 - g0))));
      expect(sp.gateLogit).toBeCloseTo(expectedGateLogit, 6);

      const vSpd = Math.hypot(sp.vx ?? 0, sp.vy ?? 0);
      expect(vSpd).toBeGreaterThanOrEqual(0.05 - 1e-6);
      expect(vSpd).toBeLessThanOrEqual(0.19 + 1e-6);

      const bMag = Math.hypot(sp.bx, sp.by);
      expect(bMag).toBeGreaterThanOrEqual(0.62 - 1e-6);
      expect(bMag).toBeLessThanOrEqual(0.94 + 1e-6);
    }

    const spreadOf = (vals: number[]): number => Math.max(...vals) - Math.min(...vals);

    expect(spreadOf(specs.map((s) => s.overrides!.g0!))).toBeGreaterThan(0.35);
    expect(spreadOf(specs.map((s) => s.overrides!.piBms!))).toBeGreaterThan(5.0);
    expect(spreadOf(specs.map((s) => s.overrides!.eOut!))).toBeGreaterThan(0.45);
    expect(spreadOf(specs.map((s) => s.overrides!.sigmaSoc2!))).toBeGreaterThan(1.0);
    expect(spreadOf(specs.map((s) => s.overrides!.igWeight!))).toBeGreaterThan(0.5);
    expect(spreadOf(specs.map((s) => s.overrides!.piConformity!))).toBeGreaterThan(2.0);
    expect(spreadOf(specs.map((s) => s.overrides!.piAuth!))).toBeGreaterThan(0.4);
    expect(spreadOf(specs.map((s) => s.overrides!.ePref!))).toBeGreaterThan(0.3);
    expect(spreadOf(specs.map((s) => s.overrides!.c0!))).toBeGreaterThan(0.5);
    expect(spreadOf(specs.map((s) => s.overrides!.piSelf!))).toBeGreaterThan(1.2);

    expect(spreadOf(specs.map((s) => s.sigma2!))).toBeGreaterThan(0.35);
    expect(spreadOf(specs.map((s) => s.gateLogit!))).toBeGreaterThan(1.5);
    expect(spreadOf(specs.map((s) => s.vx!))).toBeGreaterThan(0.15);
    expect(spreadOf(specs.map((s) => s.vy!))).toBeGreaterThan(0.15);
    expect(spreadOf(specs.map((s) => Math.hypot(s.bx, s.by)))).toBeGreaterThan(0.15);
    expect(Math.min(...specs.map((s) => s.bx))).toBeLessThan(-0.3);
    expect(Math.max(...specs.map((s) => s.bx))).toBeGreaterThan(0.3);
    expect(Math.min(...specs.map((s) => s.by))).toBeLessThan(-0.3);
    expect(Math.max(...specs.map((s) => s.by))).toBeGreaterThan(0.3);

    const antiAssimilating = specs.filter(
      (s) => s.overrides!.c0! < 0.35 && s.overrides!.piSelf! > 1.0,
    );
    const joinerLeaning = specs.filter((s) => s.overrides!.c0! > 0.6);
    expect(antiAssimilating.length).toBeGreaterThanOrEqual(8);
    expect(joinerLeaning.length).toBeGreaterThanOrEqual(3);
  });

  it("propagates rectangular arenaAspect & area-conserving half-extents into snapshots and preserves across presets", () => {
    const ctrl = new Level1cDidacticController("flock", 42, { arenaAspect: 1.6 });
    const snap = ctrl.buildSnapshot(null);
    const b = computeArenaBounds(snap.arenaRadius, 1.6);
    expect(snap.arenaAspect).toBeCloseTo(1.6, 6);
    expect(snap.arenaHalfX).toBeCloseTo(b.halfX, 6);
    expect(snap.arenaHalfY).toBeCloseTo(b.halfY, 6);
    expect(4 * snap.arenaHalfX! * snap.arenaHalfY!).toBeCloseTo(
      Math.PI * snap.arenaRadius * snap.arenaRadius,
      8,
    );

    ctrl.applyPreset("cult_vs_mainstream");
    const snapAfter = ctrl.buildSnapshot(null);
    expect(snapAfter.arenaAspect).toBeCloseTo(1.6, 6);
  });
});
