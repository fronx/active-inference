/**
 * Verification suite for Spirit Realm Level 1c on `packages/aif-ts/` (`level1cModel.test.ts`).
 *
 * Verifies:
 * 1. Strict Layer-2 boundary: ZERO imports from `../engine/*` inside `spirit-realm/src/models/`.
 * 2. Exact central-FD gradient verification (`verifyGradients()`) `< 1e-6` across ALL 10 coordinate
 *    groups (`bx, by, sx, sy, x, y, vx, vy, g, W`) — both per-term and total, with `commCut=false`,
 *    `commCut=true`, active patch, binary well, agency deficit `def > 0` and `def === 0`, and
 *    Tier-1 sparse mode (`SpatialIndex2D` + `wendlandC2Kernel` + `SparseCouplingChannel`).
 * 3. `describeProvenance()` reports `graftDebtScore === 0` (`T3 = 0`) and strictly passes
 *    `checkStrokeRatchet()` against the Pass-0 EXPLORE predecessor.
 * 4. `evalTermBreakdown(agentId)` returns finite per-term energies & gradients, and live
 *    `setTermEnabled(id, false)` ablations cleanly zero each term's energy and change total VFE/grad.
 * 5. `commCut = true` cleanly severs inter-agent coupling while preserving world sensing & occlusion.
 * 6. All 7 presets (including `crowd_1000_webgl2`, 1,000 agents) initialize and step cleanly with zero NaNs.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Tape } from "../../../packages/aif-ts/src/math/diff.js";
import type { ExprDomainSchema } from "../../../packages/aif-ts/src/math/expr.js";
import { checkStrokeRatchet } from "../../../packages/aif-ts/src/workbench/ratchet.js";
import {
  LEVEL1C_ENV_SCHEMA,
  createLevel1cExprEnv,
  exprTerm,
  type Level1cDomainName,
  type Level1cScalarSymbol,
  type Level1cVectorSymbol,
} from "./level1c/adEnv.js";
import { Level1cRuntime } from "./level1c/integrators.js";
import { DIDACTIC_PRESETS } from "./level1cDidacticAdapter.js";
import {
  LEVEL1C_PASS0_EXPLORE_MILESTONE,
  LEVEL1C_PRESETS,
  LEVEL1C_SPARSE_THRESHOLD,
  Level1cModel,
  computeArenaBounds,
  createLevel1cGrad,
  recommendedArenaRadius,
  recommendedGridN,
  type Level1cAgentGrad,
} from "./level1cModel.js";
import {
  computeNeedsBioDrive,
  computeNeedsPerchFactor,
  createInitialResourceGrid,
  evalSiteYield,
  NEEDS_DEAD_VITALITY_EPS,
  NEEDS_FORAGE_HORIZON_FRAC,
  RESOURCE_GRID_DIM,
  SOFT_SITE_THRESHOLD,
  STUBBORN_SITE_THRESHOLD,
  stampOrganicPatch,
  type ResourceGrid,
} from "./level1cNeeds.js";

const MODELS_DIR = path.dirname(fileURLToPath(import.meta.url));

function gradL2Norm(g: Level1cAgentGrad): number {
  let s =
    g.dFdbx * g.dFdbx +
    g.dFdby * g.dFdby +
    g.dFdsx * g.dFdsx +
    g.dFdsy * g.dFdsy +
    g.dFdx * g.dFdx +
    g.dFdy * g.dFdy +
    g.dFdvx * g.dFdvx +
    g.dFdvy * g.dFdvy +
    g.dFdg * g.dFdg;
  for (let i = 0; i < g.dFdW.length; i++) {
    const v = g.dFdW[i]!;
    s += v * v;
  }
  return Math.sqrt(s);
}

describe("Spirit Realm Level 1c on aif-ts (level1cModel.ts)", () => {
  it("enforces strict Layer-2 boundary: ZERO imports from ../engine/ in spirit-realm/src/models/", () => {
    const files = fs
      .readdirSync(MODELS_DIR)
      .filter((f) => f.endsWith(".ts") || f.endsWith(".tsx"));
    expect(files.length).toBeGreaterThanOrEqual(2);
    const forbidden = /from\s+["'][^"']*\.\.\/engine\//;
    for (const file of files) {
      const src = fs.readFileSync(path.join(MODELS_DIR, file), "utf8");
      expect(forbidden.test(src), `Found forbidden ../engine/ import in ${file}`).toBe(false);
    }
  });

  it("passes verifyGradients() < 1e-6 across all 10 coordinate groups (bx, by, sx, sy, x, y, vx, vy, g, W)", () => {
    const model = new Level1cModel(
      {
        nAgents: 14,
        piBms: 8.5,
        c0: 1.05,
        eOut: 0.65,
        sigmaSoc2: 0.08,
        piConformity: 2.2,
        piAuth: 1.1,
        piSelf: 0.45,
        kRing: 1.4,
        gBinary: 1.5,
        piWorld: 0.85,
        etaW: 1.45,
        terrainMode: "pockets_and_basins",
        envGrainMode: "smooth_field",
        envDriftSpeed: 0.08,
        gammaW: 4.6,
        wSoc: 2.6,
        kappaE: 14.0,
        ePref: 0.85,
        ePrefSpread: 0.2,
        kappaG: 0.16,
        g0: 0.55,
        cruiseSpeed: 0.3,
        velAlign: 4.5,
        patchActive: true,
        patchX: 0.15,
        patchY: -0.1,
        patchRadius: 0.22,
        patchStrength: 3.0,
        patchBx: -0.8,
        patchBy: 0.3,
      },
      19,
    );

    for (let i = 0; i < model.state.agents.length; i++) {
      model.configureAgent(i, {
        sigmaSoc2: i % 3 === 0 ? 0.015 : i % 3 === 1 ? 0.35 : 2.1,
        gateLogit: -1.4 + (i / model.state.agents.length) * 2.8,
      });
    }
    model.reinitTrustFromState();
    for (let k = 0; k < 20; k++) model.step(0.02);

    // Exercise both def === 0 and def > 0 agency branches plus arena & belief boundary potentials
    model.state.agents[0]!.ePref = 0.05; // def = 0
    model.state.agents[3]!.ePref = 0.92; // def > 0
    model.state.agents[7]!.x = 0.98; // outside arenaRadius = 0.92
    model.state.agents[7]!.bx = 1.22; // outside BELIEF_BOUND_R = 1.15
    model.state.agents[11]!.ePref = 0.92;
    model.updateGeometryAndFieldState();

    const coordPrefixes = new Set<string>();
    for (const agentId of [0, 3, 7, 11]) {
      const report = model.verifyAgentGradients(agentId, {
        eps: 1e-6,
        tol: 1e-6,
        checkPerTerm: true,
        includeTrust: true,
      });
      expect(report.ok, `FD failed on agent ${agentId}: worst=${report.worstCoord} err=${report.maxAbsErr}`).toBe(true);
      expect(report.maxAbsErr).toBeLessThan(1e-6);
      expect(report.termReports).toBeDefined();
      for (const tr of report.termReports!) {
        expect(tr.ok, `Term ${tr.termId} failed on agent ${agentId}: err=${tr.maxAbsErr}`).toBe(true);
        expect(tr.maxAbsErr).toBeLessThan(1e-6);
      }
      for (const c of report.coords) {
        if (c.name.startsWith("W[")) {
          coordPrefixes.add("W");
        } else {
          const dot = c.name.lastIndexOf(".");
          coordPrefixes.add(c.name.slice(dot + 1));
        }
      }
    }

    // Confirm all 10 coordinate groups were checked
    expect(Array.from(coordPrefixes).sort()).toEqual([
      "W",
      "bx",
      "by",
      "g",
      "sx",
      "sy",
      "vx",
      "vy",
      "x",
      "y",
    ]);

    // Also verify exact gradients under commCut = true
    model.setCommCut(true);
    for (const agentId of [0, 3, 7, 11]) {
      const cutReport = model.verifyAgentGradients(agentId, {
        eps: 1e-6,
        tol: 1e-6,
        checkPerTerm: true,
        includeTrust: true,
      });
      expect(cutReport.ok).toBe(true);
      expect(cutReport.maxAbsErr).toBeLessThan(1e-6);
    }
  });

  it("reports zero graft debt (T3 = 0) in describeProvenance() and passes checkStrokeRatchet()", () => {
    const model = new Level1cModel({ nAgents: 10 }, 42);
    for (let k = 0; k < 5; k++) model.step(0.02);

    const provenance = model.describeProvenance();
    expect(provenance.length).toBeGreaterThanOrEqual(13);
    expect(model.energy.hasGraftDebt()).toBe(false);
    expect(provenance.filter((t) => t.provenance === "T3_GRAFT_DEBT")).toHaveLength(0);
    expect(provenance.filter((t) => t.provenance === "T0_PURE_AIF").length).toBe(5); // 4 energy + 1 aux laplace_posterior_variance
    expect(provenance.filter((t) => t.provenance === "T1_WORLD_PHYSICS").length).toBe(3); // 2 energy + 1 SpatialGridField aux
    expect(provenance.filter((t) => t.provenance === "T2_REGIME_PRIOR").length).toBe(6);
    expect(provenance.some((t) => t.id === "laplace_posterior_variance" && !t.exactGrad)).toBe(true);

    const gradReport = model.verifyAgentGradients(0, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
    expect(gradReport.ok).toBe(true);

    const score = model.scoreProvenance(gradReport.maxAbsErr);
    expect(score.graftDebtScore).toBe(0);
    expect(score.counts.T3_GRAFT_DEBT).toBe(0);
    expect(score.exactGradShare).toBeCloseTo(10 / 11, 6); // 10/11 agent terms exact in grad F_i (laplace_posterior_variance disclosed quasistatic)

    const nextMilestone = model.buildMilestoneRecord(gradReport.maxAbsErr);
    const ratchet = checkStrokeRatchet(LEVEL1C_PASS0_EXPLORE_MILESTONE, nextMilestone);
    expect(ratchet.ok, `Ratchet violations: ${ratchet.violations.join("; ")}`).toBe(true);
    expect(ratchet.prevScore.graftDebtScore).toBeGreaterThan(0);
    expect(ratchet.nextScore.graftDebtScore).toBe(0);
  });

  it("returns finite per-term energies & gradients in evalTermBreakdown() and supports live setTermEnabled() ablation", () => {
    const model = new Level1cModel(
      {
        nAgents: 10,
        gBinary: 1.0,
        ePref: 0.9,
        piConformity: 2.0,
      },
      7,
    );
    for (let k = 0; k < 10; k++) model.step(0.02);
    // Create non-trivial speech-belief gap & identity offset so every single term is non-zero
    const a0 = model.state.agents[0]!;
    a0.sx = a0.bx + 0.15;
    a0.b0x = a0.bx - 0.12;
    a0.x = 0.96; // trigger arena boundary inside body_space_arena
    a0.vx = 0.3;
    a0.ePref = 0.92;
    model.updateGeometryAndFieldState();

    const bd0 = model.evalTermBreakdown(0);
    expect(bd0.hasGraftDebt).toBe(false);
    expect(bd0.terms.length).toBe(12);
    let sumTerms = 0;
    for (const term of bd0.terms) {
      expect(term.enabled).toBe(true);
      expect(Number.isFinite(term.energy)).toBe(true);
      expect(term.grad).toBeDefined();
      expect(Number.isFinite(gradL2Norm(term.grad!))).toBe(true);
      sumTerms += term.energy;
    }
    expect(bd0.totalEnergy).toBeCloseTo(sumTerms, 10);

    // Ablate representative T0, T1, and T2 terms live and verify both VFE and total gradient change cleanly
    const baseGrad = createLevel1cGrad(model.state.agents.length);
    model.energy.grad(model.state, { agentIndex: 0 }, baseGrad);
    const baseGradNorm = gradL2Norm(baseGrad);

    for (const termId of [
      "social_belief_bms",
      "world_likelihood",
      "agency_empowerment",
      "conviction_ring",
      "authenticity_cost",
    ]) {
      const before = bd0.terms.find((t) => t.id === termId)!;
      expect(Math.abs(before.energy) + gradL2Norm(before.grad!)).toBeGreaterThan(1e-6);

      model.setTermEnabled(termId, false);
      const bdAbl = model.evalTermBreakdown(0);
      const ablatedEntry = bdAbl.terms.find((t) => t.id === termId)!;
      expect(ablatedEntry.enabled).toBe(false);
      expect(ablatedEntry.energy).toBe(0);
      expect(bdAbl.totalEnergy).toBeCloseTo(bd0.totalEnergy - before.energy, 10);

      const ablGrad = createLevel1cGrad(model.state.agents.length);
      model.energy.grad(model.state, { agentIndex: 0 }, ablGrad);
      const diffNorm = Math.hypot(
        ablGrad.dFdbx - baseGrad.dFdbx,
        ablGrad.dFdby - baseGrad.dFdby,
        ablGrad.dFdsx - baseGrad.dFdsx,
        ablGrad.dFdsy - baseGrad.dFdsy,
        ablGrad.dFdx - baseGrad.dFdx,
        ablGrad.dFdy - baseGrad.dFdy,
        ablGrad.dFdvx - baseGrad.dFdvx,
        ablGrad.dFdvy - baseGrad.dFdvy,
        ablGrad.dFdg - baseGrad.dFdg,
      );
      expect(diffNorm + Math.abs(gradL2Norm(ablGrad) - baseGradNorm)).toBeGreaterThan(1e-6);

      model.setTermEnabled(termId, true);
    }

    expect(model.energy.disabledIds.size).toBe(0);
  });

  it("cleanly severs inter-agent coupling under commCut = true while preserving world sensing & occlusion", () => {
    const model = new Level1cModel({ nAgents: 10, piWorld: 1.0, piConformity: 2.0 }, 11);
    for (let k = 0; k < 5; k++) model.step(0.02);

    const openBd = model.evalTermBreakdown(0);
    expect(Math.abs(openBd.terms.find((t) => t.id === "social_belief_bms")!.energy)).toBeGreaterThan(0);
    expect(model.state.agents[0]!.socialResp).toBeGreaterThan(0);

    model.setCommCut(true);
    expect(model.state.params.commCut).toBe(true);
    expect(model.state.channel!.commCut).toBe(true);
    expect(model.state.channel!.meanTrust()).toBe(0);
    expect(model.state.agents[0]!.socialResp).toBe(0);
    // Physical horizon occlusion and world sensing remain strictly active
    expect(model.state.agents[0]!.geomExposure).toBeGreaterThan(0);
    expect(model.state.agents[0]!.geomExposure).toBeLessThanOrEqual(1);

    const cutBd = model.evalTermBreakdown(0);
    expect(cutBd.terms.find((t) => t.id === "social_belief_bms")!.energy).toBe(0);
    expect(cutBd.terms.find((t) => t.id === "social_conformity")!.energy).toBe(0);
    expect(cutBd.terms.find((t) => t.id === "world_likelihood")!.energy).toBeGreaterThan(0);

    // Stepping under commCut keeps all weights at zero
    model.step(0.02);
    expect(model.state.channel!.meanTrust()).toBe(0);

    // Restoring commCut cleanly re-enables social trust
    model.setCommCut(false);
    expect(model.state.channel!.commCut).toBe(false);
    expect(model.state.channel!.meanTrust()).toBeGreaterThan(0);
  });

  it("scales recommendedArenaRadius with sqrt(N) while preserving N <= 24 parity and upgrading gridN", () => {
    expect(recommendedArenaRadius(7)).toBe(0.92);
    expect(recommendedArenaRadius(24)).toBe(0.92);
    expect(recommendedArenaRadius(1000)).toBeGreaterThanOrEqual(6.0);
    expect(recommendedArenaRadius(5000)).toBeGreaterThanOrEqual(14.0);

    expect(recommendedGridN(0.92)).toBe(16);
    expect(recommendedGridN(2.5)).toBe(32);
    expect(recommendedGridN(6.4)).toBe(48);
    expect(recommendedGridN(11.2)).toBe(64);
  });

  it("initializes and steps all 9 presets (including cult_vs_mainstream, crowd_1000_webgl2 & crowd_3000_webgl2) cleanly with zero NaNs", () => {
    expect(LEVEL1C_PRESETS.map((p) => p.id)).toEqual([
      "craft_pockets",
      "living_flock",
      "kalman_hierarchy",
      "bunker_vs_craft",
      "evangelical_outreach",
      "territorial_competition",
      "cult_vs_mainstream",
      "crowd_1000_webgl2",
      "crowd_3000_webgl2",
    ]);

    for (const preset of LEVEL1C_PRESETS) {
      const model = new Level1cModel(preset.params, 42);
      const isCrowd1k = preset.id === "crowd_1000_webgl2";
      const isCrowd3k = preset.id === "crowd_3000_webgl2";
      expect(model.state.sparseMode).toBe(model.state.agents.length > LEVEL1C_SPARSE_THRESHOLD);

      const steps = isCrowd3k ? 2 : isCrowd1k ? 4 : 10;
      for (let s = 0; s < steps; s++) {
        model.step(0.02);
      }

      // Verify zero NaNs across all agent channels and grid cells
      for (const a of model.state.agents) {
        expect(Number.isFinite(a.x), `${preset.id} agent ${a.id} x`).toBe(true);
        expect(Number.isFinite(a.y), `${preset.id} agent ${a.id} y`).toBe(true);
        expect(Number.isFinite(a.vx), `${preset.id} agent ${a.id} vx`).toBe(true);
        expect(Number.isFinite(a.vy), `${preset.id} agent ${a.id} vy`).toBe(true);
        expect(Number.isFinite(a.bx), `${preset.id} agent ${a.id} bx`).toBe(true);
        expect(Number.isFinite(a.by), `${preset.id} agent ${a.id} by`).toBe(true);
        expect(Number.isFinite(a.sx), `${preset.id} agent ${a.id} sx`).toBe(true);
        expect(Number.isFinite(a.sy), `${preset.id} agent ${a.id} sy`).toBe(true);
        expect(Number.isFinite(a.gate), `${preset.id} agent ${a.id} gate`).toBe(true);
        expect(Number.isFinite(a.sigma2), `${preset.id} agent ${a.id} sigma2`).toBe(true);
        expect(Number.isFinite(a.empowerment), `${preset.id} agent ${a.id} emp`).toBe(true);
      }
      for (let g = 0; g < model.state.field.cellCount; g++) {
        expect(Number.isFinite(model.state.field.zx[g]!)).toBe(true);
        expect(Number.isFinite(model.state.field.zy[g]!)).toBe(true);
        expect(Number.isFinite(model.state.field.lambda[g]!)).toBe(true);
      }

      // Check breakdown and sparse-mode exact gradients too!
      const bd = model.evalTermBreakdown(0);
      expect(Number.isFinite(bd.totalEnergy)).toBe(true);
      expect(bd.hasGraftDebt).toBe(false);

      if (isCrowd1k) {
        expect(model.state.agents.length).toBe(1000);
        expect(model.state.params.arenaRadius).toBe(6.4);
        expect(model.state.field.gridN).toBe(48);
        expect(model.state.sparseChannel).not.toBeNull();
        expect(model.state.spatialIndex).not.toBeNull();
        expect(model.state.channel).toBeNull();
        // Verify exact Option-A + Wendland C2 gradients even on the 1,000-agent crowd!
        const crowdGrad = model.verifyAgentGradients(0, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
        expect(crowdGrad.ok, `1000-agent crowd FD worst=${crowdGrad.worstCoord} err=${crowdGrad.maxAbsErr}`).toBe(true);
        expect(crowdGrad.maxAbsErr).toBeLessThan(1e-6);
      }
      if (isCrowd3k) {
        expect(model.state.agents.length).toBe(3000);
        expect(model.state.params.arenaRadius).toBe(11.2);
        expect(model.state.field.gridN).toBe(64);
        expect(model.state.sparseChannel).not.toBeNull();
        expect(model.state.spatialIndex).not.toBeNull();
        expect(model.state.channel).toBeNull();
      }
    }
  }, 15_000);

  it("preserves exact FD < 1e-6 with heterogeneous per-agent overrides and supports cult_vs_mainstream + live didactic tools", () => {
    const preset = LEVEL1C_PRESETS.find((p) => p.id === "cult_vs_mainstream")!;
    const model = new Level1cModel(preset.params, 42);
    expect(model.state.agents.length).toBe(24);
    expect(model.state.agents.filter((a) => a.groupTag === "mainstream").length).toBe(14);
    expect(model.state.agents.filter((a) => a.groupTag === "cult").length).toBe(10);

    // Protect per-agent overrides when global parameters change
    const prevCultPiBms = model.state.agents[14]!.piBms;
    model.setParamsInPlace({ piBms: 3.1 });
    expect(model.state.agents[14]!.piBms).toBe(prevCultPiBms);

    // Override a mainstream agent explicitly, then clear back to global
    model.setAgentOverrides([0], { piConformity: 5.5, g0: 0.22 });
    expect(model.state.agents[0]!.piConformity).toBe(5.5);

    for (let s = 0; s < 15; s++) model.step(0.02);

    // Exact FD check across both heterogeneous groups
    for (const aid of [0, 5, 14, 20]) {
      const rep = model.verifyAgentGradients(aid, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
      expect(rep.ok, `Heterogeneous FD failed on agent ${aid}: ${rep.worstCoord} (${rep.maxAbsErr})`).toBe(true);
      expect(rep.maxAbsErr).toBeLessThan(1e-6);
    }

    // addAgents preserves existing weights and keeps FD exact
    const prevW01 = model.state.channel!.weights[0 * 24 + 1]!;
    const added = model.addAgents([
      {
        x: 0.0,
        y: 0.55,
        bx: 0.1,
        by: -0.82,
        sigma2: 0.04,
        groupTag: "outsider",
        overrides: { piBms: 4.0, igWeight: 0.9 },
      },
    ]);
    expect(added).toEqual([24]);
    expect(model.state.agents.length).toBe(25);
    expect(model.state.channel!.weights[0 * 25 + 1]!).toBeCloseTo(prevW01, 12);
    const repAdded = model.verifyAgentGradients(24, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
    expect(repAdded.ok).toBe(true);
    expect(repAdded.maxAbsErr).toBeLessThan(1e-6);

    // Pin belief, pin confidence, paint world field, shock events, and loop toggle
    model.setPinnedBelief(0, 0.9, -0.2);
    model.setPinnedConfidence([14], true, 0.03);
    model.paintWorldField(0, 0, -0.8, 0.2, 0.3, 0.6);
    const localWorld = model.sampleLocalWorldAt(0, 0);
    expect(Math.hypot(localWorld.zx, localWorld.zy)).toBeGreaterThan(0);
    model.step(0.02);
    expect(model.state.agents[0]!.bx).toBeCloseTo(0.9, 9);
    expect(model.state.agents[14]!.sigma2).toBeCloseTo(0.03, 9);

    model.setPinnedBelief(null);
    model.setPinnedConfidence([14], false);
    const expRes = model.triggerDidacticEvent("expose_apex");
    expect(expRes.focalId).not.toBeNull();
    expect(model.state.params.patchActive).toBe(true);
    model.triggerDidacticEvent("wedge");

    model.setLoopEnabled(false);
    expect(model.isLoopEnabled()).toBe(false);
    model.step(0.02);
    model.setLoopEnabled(true);
    expect(model.scoreProvenance(repAdded.maxAbsErr).graftDebtScore).toBe(0);
  });

  it("Solo Quest (N = 1, Needs ON): lone agent actively forages, sustains Vitality, and harvests soft pixels", () => {
    const model = new Level1cModel({
      nAgents: 1,
      needsEnabled: true,
      etaW: 0.68,
      cruiseSpeed: 0.38,
      presetLayout: "default",
    });
    expect(model.state.agents.length).toBe(1);
    expect(model.state.resourceGrid.dim).toBe(RESOURCE_GRID_DIM);

    const a0 = model.state.agents[0]!;
    const startX = a0.x;
    const startY = a0.y;
    let totalMoveDist = 0;
    let minVit = a0.vitality;
    let maxVit = a0.vitality;
    let prevX = startX;
    let prevY = startY;

    for (let s = 0; s < 500; s++) {
      model.step(0.025);
      const cur = model.state.agents[0]!;
      expect(Number.isFinite(cur.x)).toBe(true);
      expect(Number.isFinite(cur.y)).toBe(true);
      expect(Number.isFinite(cur.vitality)).toBe(true);
      totalMoveDist += Math.hypot(cur.x - prevX, cur.y - prevY);
      prevX = cur.x;
      prevY = cur.y;
      if (cur.vitality < minVit) minVit = cur.vitality;
      if (cur.vitality > maxVit) maxVit = cur.vitality;
    }

    expect(totalMoveDist).toBeGreaterThan(1.0);
    expect(model.state.agents[0]!.vitality).toBeGreaterThan(0.35);
    expect(minVit).toBeGreaterThan(0.2);
    expect(maxVit).toBeGreaterThan(0.62);
    expect(model.state.resourceGrid.harvestWork).toBeGreaterThan(0.2);
  });

  it("Collective threshold: stubborn site yields <25% alone vs >65% for an 8-agent team", () => {
    const soloYield = evalSiteYield(1.0, STUBBORN_SITE_THRESHOLD, 0.55);
    const softSoloYield = evalSiteYield(1.0, SOFT_SITE_THRESHOLD, 0.55);
    const teamYield = evalSiteYield(8.0, STUBBORN_SITE_THRESHOLD, 0.55);

    expect(softSoloYield).toBeGreaterThan(0.75);
    expect(soloYield).toBeLessThan(0.25);
    expect(teamYield).toBeGreaterThan(0.65);
  });

  it("Needs OFF preserves default falsy state and identical base physics", () => {
    const modelA = new Level1cModel({ nAgents: 12 }, 77);
    const modelB = new Level1cModel({ nAgents: 12, needsEnabled: false }, 77);
    expect(Boolean(modelA.state.params.needsEnabled)).toBe(false);
    for (let s = 0; s < 10; s++) {
      modelA.step(0.02);
      modelB.step(0.02);
    }
    expect(modelA.state.agents[0]!.x).toBeCloseTo(modelB.state.agents[0]!.x, 12);
    expect(modelA.state.agents[0]!.bx).toBeCloseTo(modelB.state.agents[0]!.bx, 12);
  });

  it("auto-compiles new scope:\"local\" exprTerms into dense & sparse CPU runtimes without touching integrators.ts", () => {
    const extraTerm = exprTerm({
      id: "test_belief_position_cross",
      label: "Synthetic Local Cross-Coupling",
      provenance: "T2_REGIME_PRIOR",
      scope: "local",
      constants: { c_x: 0.35 },
      formula: `0.5 * c_x * (b_i.x * x_i.x + b_i.y * x_i.y)^2`,
    });

    for (const nAgents of [6, LEVEL1C_SPARSE_THRESHOLD + 5]) {
      const mBase = new Level1cModel({ nAgents }, 31);
      const mExtra = new Level1cModel({ nAgents }, 31);
      mExtra.energy.addTerm(extraTerm);

      // Zero noise so velocity/belief step isolates pure compiled local gradient
      mBase.setParamsInPlace({ noiseX: 0, noiseB: 0 });
      mExtra.setParamsInPlace({ noiseX: 0, noiseB: 0 });

      const gExpected = createLevel1cGrad(1);
      extraTerm.grad(mExtra.state, { agentIndex: 0 }, gExpected);

      const rtBase = new Level1cRuntime(mBase.state, mBase.energy, () => 0.5);
      const rtExtra = new Level1cRuntime(mExtra.state, mExtra.energy, () => 0.5);

      const dt = 0.001;
      rtBase.step(dt);
      rtExtra.step(dt);

      const aBase = mBase.state.agents[0]!;
      const aExtra = mExtra.state.agents[0]!;
      const dvxDiff = aExtra.vx - aBase.vx;
      const dvyDiff = aExtra.vy - aBase.vy;
      expect(dvxDiff).toBeCloseTo(-dt * mExtra.state.params.mobilityX * gExpected.dFdx, 10);
      expect(dvyDiff).toBeCloseTo(-dt * mExtra.state.params.mobilityX * gExpected.dFdy, 10);

      const rep = mExtra.verifyAgentGradients(0, { checkPerTerm: true });
      expect(rep.ok, `Synthetic local term FD failed: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(
        true,
      );
      expect(rep.maxAbsErr).toBeLessThan(1e-6);
    }
  });

  it("auto-compiles new scope:\"peer\", \"body\", and \"sites\" exprTerms into dense & sparse CPU runtimes without touching integrators.ts", () => {
    const peerExtra = exprTerm({
      id: "test_peer_vel_extra",
      label: "Synthetic Peer + Residual Term",
      provenance: "T2_REGIME_PRIOR",
      scope: "peer",
      constants: { k_p_extra: 0.4, k_p_res: 0.15 },
      formula: `0.5 * k_p_extra * sum(j in peers, K_ij * W_ij * ||v_i - v_j||^2) + 0.5 * k_p_res * ||s_i||^2`,
    });
    const bodyExtra = exprTerm({
      id: "test_body_extra",
      label: "Synthetic Body + Residual Term",
      provenance: "T2_REGIME_PRIOR",
      scope: "body",
      constants: { k_b_extra: 0.25, k_b_res: 0.1 },
      formula: `k_b_extra * sum(j in nearbyBodies, 0.5 * [r_space - ||x_i - x_j||]_+^2) + 0.5 * k_b_res * ||x_i||^2`,
    });
    const siteExtra = exprTerm({
      id: "test_sites_lse_extra",
      label: "Synthetic g_i-Coupled Sites LogSumExp Term",
      provenance: "T2_REGIME_PRIOR",
      scope: "sites",
      constants: { k_s_extra: 0.18, beta_x: 10, eps_x: 0.04, k_s_g: 0.05 },
      formula: `-(k_s_extra * g_i / beta_x) * logSumExp(s in sites, beta_x * (R_s - c_dist * sqrt(||x_i - x_s||^2 + eps_x))) - k_s_g * g_i`,
    });

    for (const nAgents of [6, LEVEL1C_SPARSE_THRESHOLD + 5]) {
      const mBase = new Level1cModel({ nAgents, needsEnabled: true }, 53);
      const mExtra = new Level1cModel({ nAgents, needsEnabled: true }, 53);
      // Place agent 1 inside agent 0's body exclusion radius so nearbyBodies is active too
      for (const m of [mBase, mExtra]) {
        m.step(0.01);
        m.state.agents[1]!.pos.set(m.state.agents[0]!.x + 0.04, m.state.agents[0]!.y);
        m.state.agents[0]!.vx = 0.25;
        m.state.agents[1]!.vx = -0.15;
        m.setParamsInPlace({ noiseX: 0, noiseB: 0 });
        m.step(1e-6);
        m.updateGeometryAndFieldState();
      }
      mExtra.energy.addTerm(peerExtra);
      mExtra.energy.addTerm(bodyExtra);
      mExtra.energy.addTerm(siteExtra);

      const gPeer = createLevel1cGrad(mExtra.state.sparseMode ? 24 : nAgents);
      const gBody = createLevel1cGrad(mExtra.state.sparseMode ? 24 : nAgents);
      const gSite = createLevel1cGrad(mExtra.state.sparseMode ? 24 : nAgents);
      peerExtra.grad(mExtra.state, { agentIndex: 0 }, gPeer);
      bodyExtra.grad(mExtra.state, { agentIndex: 0 }, gBody);
      siteExtra.grad(mExtra.state, { agentIndex: 0 }, gSite);

      const rtBase = new Level1cRuntime(mBase.state, mBase.energy, () => 0.5);
      const rtExtra = new Level1cRuntime(mExtra.state, mExtra.energy, () => 0.5);

      const dt = 0.001;
      rtBase.step(dt);
      rtExtra.step(dt);

      const aBase = mBase.state.agents[0]!;
      const aExtra = mExtra.state.agents[0]!;
      const mobX = mExtra.state.params.mobilityX;
      // syncAndStepNeedsSites(dt) advances resourceSites energy/yield by O(dt) before evalNeedsAgentStep
      expect(aExtra.vx - aBase.vx).toBeCloseTo(
        -dt *
          (mobX * (gPeer.dFdx + gBody.dFdx + gSite.dFdx) +
            1.15 * (gPeer.dFdvx + gBody.dFdvx + gSite.dFdvx)),
        5,
      );
      expect(aExtra.vy - aBase.vy).toBeCloseTo(
        -dt *
          (mobX * (gPeer.dFdy + gBody.dFdy + gSite.dFdy) +
            1.15 * (gPeer.dFdvy + gBody.dFdvy + gSite.dFdvy)),
        5,
      );
      expect(aExtra.sx - aBase.sx).toBeCloseTo(
        -dt * 1.6 * (gPeer.dFdsx + gBody.dFdsx + gSite.dFdsx),
        9,
      );
      expect(Math.abs(aExtra.gate - aBase.gate)).toBeGreaterThan(1e-6);

      const rep = mExtra.verifyAgentGradients(0, { checkPerTerm: true });
      expect(rep.ok, `Collective FD failed for N=${nAgents}: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(
        true,
      );
      expect(rep.maxAbsErr).toBeLessThan(1e-6);
    }
  });

  it("verifies needs_foraging variational gradients (< 1e-6) in dense Solo, dense team, and sparse modes", () => {
    for (const cfg of [
      { nAgents: 1, needsEnabled: true },
      { nAgents: 12, needsEnabled: true },
      { nAgents: LEVEL1C_SPARSE_THRESHOLD + 5, needsEnabled: true },
    ]) {
      const m = new Level1cModel(cfg, 19);
      stampOrganicPatch(
        m.state.resourceGrid,
        m.state.agents[0]!.x + 0.04,
        m.state.agents[0]!.y,
        0.14,
        0,
        2.0,
      );
      for (let k = 0; k < 5; k++) m.step(0.025);

      const rep = m.verifyAgentGradients(0, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
      expect(rep.ok, `Needs FD failed for N=${cfg.nAgents}: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(
        true,
      );
      expect(rep.maxAbsErr).toBeLessThan(1e-6);

      const bdOn = m.evalTermBreakdown(0);
      const needsOn = bdOn.terms.find((t) => t.id === "needs_foraging")!;
      expect(needsOn.enabled).toBe(true);
      expect(Math.abs(needsOn.energy) + gradL2Norm(needsOn.grad!)).toBeGreaterThan(1e-3);

      // Live ablation disables needs_foraging force cleanly while keeping other terms intact
      m.setTermEnabled("needs_foraging", false);
      const bdOff = m.evalTermBreakdown(0);
      const needsOff = bdOff.terms.find((t) => t.id === "needs_foraging")!;
      expect(needsOff.enabled).toBe(false);
      expect(needsOff.energy).toBe(0);
      expect(needsOff.grad).toBeUndefined();
      expect(bdOff.totalEnergy).toBeCloseTo(bdOn.totalEnergy - needsOn.energy, 10);
    }

    // With needsEnabled: false, needs_foraging evaluates to zero energy and zero gradient
    const mDisabled = new Level1cModel({ nAgents: 8, needsEnabled: false }, 19);
    const needsTerm = mDisabled.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!;
    expect(needsTerm.energy + 0).toBe(0);
    expect(gradL2Norm(needsTerm.grad!)).toBe(0);
  });

  it("Interlocking Needs: active Hierarchy mobilizes and harvests faster than sheltered Cult", () => {
    const hierSpec = DIDACTIC_PRESETS.find((p) => p.id === "hierarchy")!;
    const cultSpec = DIDACTIC_PRESETS.find((p) => p.id === "cult")!;
    const hier = new Level1cModel({ ...hierSpec.params, needsEnabled: true }, 42);
    const cult = new Level1cModel({ ...cultSpec.params, needsEnabled: true }, 42);

    const meanSpeed = (m: Level1cModel) =>
      m.state.agents.reduce((acc, a) => acc + a.vel.norm(), 0) / m.state.agents.length;
    const meanVitality = (m: Level1cModel) =>
      m.state.agents.reduce((acc, a) => acc + a.vitality, 0) / m.state.agents.length;

    let hierSpeedSum = 0;
    let cultSpeedSum = 0;
    for (let s = 0; s < 260; s++) {
      hier.step(0.025);
      cult.step(0.025);
      hierSpeedSum += meanSpeed(hier);
      cultSpeedSum += meanSpeed(cult);
    }

    expect(hierSpeedSum / 260).toBeGreaterThan((cultSpeedSum / 260) * 1.2);
    expect(hier.state.resourceGrid.harvestWork).toBeGreaterThan(cult.state.resourceGrid.harvestWork);
    expect(meanVitality(hier)).toBeGreaterThan(meanVitality(cult));
  });

  it("Interoceptive Laplace variance: harvesting scout earns sharper precision and authority over a hungry core", () => {
    const hierSpec = DIDACTIC_PRESETS.find((p) => p.id === "hierarchy")!;
    const m = new Level1cModel({ ...hierSpec.params, nAgents: 10, needsEnabled: true }, 7);
    const grid = m.state.resourceGrid;
    grid.capacity.fill(0);
    grid.density.fill(0);
    grid.yieldGrid.fill(0);
    stampOrganicPatch(grid, 0.36, 0, 0.16, 0, 1.0);

    m.configureAgent(0, { x: -0.32, y: 0, vx: 0, vy: 0, sigma2: 0.04, vitality: 0.22 });
    m.configureAgent(1, { x: 0.36, y: 0, vx: 0, vy: 0, sigma2: 0.30, vitality: 0.85 });
    for (let k = 2; k < 10; k++) {
      m.configureAgent(k, {
        x: -0.32 + 0.08 * Math.cos(k),
        y: 0.08 * Math.sin(k),
        vitality: 0.35,
      });
    }
    m.reinitTrustFromState();
    m.updateGeometryAndFieldState();

    const wCoreToScoutInit = m.state.channel!.weights[0 * 10 + 1]!;
    expect(wCoreToScoutInit).toBeLessThan(0.1);

    for (let s = 0; s < 160; s++) {
      m.step(0.025);
    }

    const core = m.state.agents[0]!;
    const scout = m.state.agents[1]!;
    const ch = m.state.channel!;
    const wCoreToScoutEnd = ch.weights[0 * 10 + 1]!;
    const wScoutToCoreEnd = ch.weights[1 * 10 + 0]!;

    expect(scout.vitality).toBeGreaterThan(core.vitality);
    expect(scout.sigma2).toBeLessThan(core.sigma2);
    expect(wCoreToScoutEnd).toBeGreaterThan(0.55);
    expect(wCoreToScoutEnd).toBeGreaterThan(wScoutToCoreEnd);
  });

  it("Homeostatic KL & Solms SEEKING preserve Cult epistemic shelter when well-fed while driving dark-room arousal when hungry", () => {
    const sat = computeNeedsBioDrive(1.0);
    expect(sat.dBio).toBe(0);
    expect(sat.lambdaBio).toBe(0);

    const fed = computeNeedsBioDrive(0.78);
    expect(fed.dBio).toBeLessThan(0.05);
    expect(fed.lambdaBio).toBeGreaterThan(0.5);

    const hungry = computeNeedsBioDrive(0.1);
    expect(hungry.dBio).toBeGreaterThan(0.5);
    expect(hungry.lambdaBio).toBeGreaterThan(4 * fed.lambdaBio);

    // Solms dark-room check: in an empty U = 0 room, a starving sheltered agent still gets
    // negative dFdg (gate opening) from U_seek, while a satiated agent gets dFdg === 0.
    const mDark = new Level1cModel({ nAgents: 1, needsEnabled: true }, 42);
    const dGrid = mDark.state.resourceGrid;
    dGrid.capacity.fill(0);
    dGrid.density.fill(0);
    dGrid.yieldGrid.fill(0);
    dGrid.uncertainty.fill(0);
    mDark.configureAgent(0, { x: 0.025, y: 0.025, gate: 0.25, vitality: 0.15 });
    mDark.updateGeometryAndFieldState();
    const starvedGrad = mDark.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    expect(starvedGrad.dFdg).toBeLessThan(-0.1);

    mDark.configureAgent(0, { x: 0.025, y: 0.025, gate: 0.25, vitality: 1.0 });
    mDark.updateGeometryAndFieldState();
    const fedGrad = mDark.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    expect(fedGrad.dFdg).toBeCloseTo(0, 8);

    const cvmSpec = DIDACTIC_PRESETS.find((p) => p.id === "cult_vs_mainstream")!;
    const m = new Level1cModel({ ...cvmSpec.params, needsEnabled: true }, 42);
    for (let s = 0; s < 120; s++) {
      m.step(0.025);
    }

    const cult = m.state.agents.filter((a) => a.groupTag === "cult");
    const main = m.state.agents.filter((a) => a.groupTag === "mainstream");
    const cultMeanGate = cult.reduce((acc, a) => acc + a.gate, 0) / cult.length;
    const mainMeanGate = main.reduce((acc, a) => acc + a.gate, 0) / main.length;

    expect(cultMeanGate).toBeLessThan(0.65);
    expect(mainMeanGate).toBeGreaterThan(0.9);
    expect(cultMeanGate).toBeLessThan(mainMeanGate);
  });

  it("Satiation release: Flock agents enter deposits hungry and peel away once satiated", () => {
    const flockSpec = DIDACTIC_PRESETS.find((p) => p.id === "flock")!;
    const m = new Level1cModel({ ...flockSpec.params, needsEnabled: true }, 42);
    const n = m.state.agents.length;
    const hungryEntry = Array.from({ length: n }, () => false);
    const exitedSatiated = new Set<number>();

    const localFoodDensity = (x: number, y: number, grid: ResourceGrid) => {
      const halfExt = grid.halfExtent;
      const cs = (2 * halfExt) / grid.dim;
      const gxC = Math.min(grid.dim - 1, Math.max(0, Math.floor((x + halfExt) / cs)));
      const gyC = Math.min(grid.dim - 1, Math.max(0, Math.floor((y + halfExt) / cs)));
      let sum = 0;
      let cnt = 0;
      for (let gy = Math.max(0, gyC - 1); gy <= Math.min(grid.dim - 1, gyC + 1); gy++) {
        for (let gx = Math.max(0, gxC - 1); gx <= Math.min(grid.dim - 1, gxC + 1); gx++) {
          sum += Math.abs(grid.density[gy * grid.dim + gx]!);
          cnt += 1;
        }
      }
      return cnt > 0 ? sum / cnt : 0;
    };

    for (let s = 0; s < 300; s++) {
      m.step(0.025);
      for (let i = 0; i < n; i++) {
        const a = m.state.agents[i]!;
        const fd = localFoodDensity(a.x, a.y, m.state.resourceGrid);
        if (fd > 0.25 && a.vitality < 0.85) {
          hungryEntry[i] = true;
        } else if (fd < 0.08 && hungryEntry[i] && a.vitality > 0.85) {
          exitedSatiated.add(i);
          hungryEntry[i] = false;
        }
      }
    }

    expect(exitedSatiated.size).toBeGreaterThanOrEqual(6);
  });

  it("Finite foraging horizon: agents sense nearby pixels strongly but have zero god's-eye GPS across the arena", () => {
    const m = new Level1cModel({ nAgents: 1, needsEnabled: true, arenaRadius: 0.92 }, 19);
    const grid = m.state.resourceGrid;
    grid.capacity.fill(0);
    grid.density.fill(0);
    grid.yieldGrid.fill(0);
    grid.uncertainty.fill(0);
    stampOrganicPatch(grid, 0.55, 0, 0.14, 0, 1.0);

    const nearX = 0.55 - Math.max(0.08, NEEDS_FORAGE_HORIZON_FRAC * 0.92);
    m.configureAgent(0, { x: nearX, y: 0, vitality: 0.25 });
    m.updateGeometryAndFieldState();
    const nearGrad = m.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    const nearPull = -nearGrad.dFdx;
    expect(nearPull).toBeGreaterThan(0.3);

    m.configureAgent(0, { x: -0.55, y: 0, vitality: 0.25 });
    m.updateGeometryAndFieldState();
    const farGrad = m.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    const farPull = Math.hypot(farGrad.dFdx, farGrad.dFdy);
    expect(farPull).toBe(0);
  });

  it("Uneven pixel consumption & slow steady regrowth: bites erode touched pixels while untouched edge stays intact", () => {
    const m = new Level1cModel({ nAgents: 1, needsEnabled: true, arenaRadius: 0.92 }, 19);
    const grid = m.state.resourceGrid;
    grid.capacity.fill(0);
    grid.density.fill(0);
    grid.yieldGrid.fill(0);
    stampOrganicPatch(grid, 0, 0, 0.18, 0, 1.0);

    const cellIdxAt = (wx: number, wy: number) => {
      const cellSize = (2 * grid.halfExtent) / grid.dim;
      const gx = Math.min(grid.dim - 1, Math.max(0, Math.floor((wx + grid.halfExtent) / cellSize)));
      const gy = Math.min(grid.dim - 1, Math.max(0, Math.floor((wy + grid.halfExtent) / cellSize)));
      return gy * grid.dim + gx;
    };

    const touchedIdx = cellIdxAt(0.1, 0);
    const untouchedIdx = cellIdxAt(-0.1, 0);
    const touchedBefore = grid.density[touchedIdx]!;
    const untouchedBefore = grid.density[untouchedIdx]!;
    const capBefore = grid.capacity[touchedIdx]!;
    expect(touchedBefore).toBeGreaterThan(0.4);
    expect(untouchedBefore).toBeGreaterThan(0.4);

    for (let s = 0; s < 80; s++) {
      m.configureAgent(0, { x: 0.1, y: 0, vx: 0, vy: 0, vitality: 0.25 });
      m.step(0.025);
    }

    const touchedAfterBite = grid.density[touchedIdx]!;
    const untouchedAfterBite = grid.density[untouchedIdx]!;
    expect(touchedAfterBite).toBeLessThan(touchedBefore * 0.7);
    expect(untouchedAfterBite).toBe(untouchedBefore);

    for (let s = 0; s < 80; s++) {
      m.configureAgent(0, { x: 0.85, y: 0.85, vx: 0, vy: 0, vitality: 0.9 });
      m.step(0.025);
    }

    expect(grid.density[touchedIdx]!).toBeGreaterThan(touchedAfterBite);
    expect(grid.density[touchedIdx]!).toBeLessThan(touchedBefore);
    expect(grid.capacity[touchedIdx]!).toBe(capBefore);
  });

  it("Pure EFE Epistemic SEEK: barren uncertainty gradient drives deterministic exploration with exact < 1e-6 FD gradients", () => {
    const mGrad = new Level1cModel({ nAgents: 1, needsEnabled: true, arenaRadius: 0.92 }, 19);
    const gGrid = mGrad.state.resourceGrid;
    gGrid.capacity.fill(0);
    gGrid.density.fill(0);
    gGrid.yieldGrid.fill(0);
    gGrid.uncertainty.fill(0);
    const gCs = (2 * gGrid.halfExtent) / gGrid.dim;
    for (let gy = 0; gy < gGrid.dim; gy++) {
      for (let gx = 0; gx < gGrid.dim; gx++) {
        const px = -gGrid.halfExtent + (gx + 0.5) * gCs;
        const idx = gy * gGrid.dim + gx;
        if (px > 0 && gGrid.inArena[idx] === 1) {
          gGrid.uncertainty[idx] = 1.0;
        }
      }
    }
    mGrad.configureAgent(0, { x: 0.025, y: 0.025, vx: 0, vy: 0, vitality: 0.25 });
    mGrad.updateGeometryAndFieldState();
    const grad = mGrad.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    expect(-grad.dFdx).toBeGreaterThan(0.2);

    const rep = mGrad.verifyAgentGradients(0, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
    expect(rep.ok, `Epistemic SEEK FD failed: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(true);
    expect(rep.maxAbsErr).toBeLessThan(1e-6);

    const mExplore = new Level1cModel(
      { nAgents: 1, needsEnabled: true, noiseX: 0, noiseB: 0, cruiseSpeed: 0.48 },
      42,
    );
    const eGrid = mExplore.state.resourceGrid;
    eGrid.capacity.fill(0);
    eGrid.density.fill(0);
    eGrid.yieldGrid.fill(0);
    mExplore.configureAgent(0, { x: 0, y: 0, vx: 0, vy: 0, vitality: 0.25 });
    mExplore.updateGeometryAndFieldState();

    let dist = 0;
    let px = 0;
    let py = 0;
    for (let s = 0; s < 200; s++) {
      mExplore.step(0.025);
      const a = mExplore.state.agents[0]!;
      dist += Math.hypot(a.x - px, a.y - py);
      px = a.x;
      py = a.y;
    }
    expect(dist).toBeGreaterThan(0.4);
    const eCs = (2 * eGrid.halfExtent) / eGrid.dim;
    const ox = Math.min(eGrid.dim - 1, Math.max(0, Math.floor((0 + eGrid.halfExtent) / eCs)));
    const oy = Math.min(eGrid.dim - 1, Math.max(0, Math.floor((0 + eGrid.halfExtent) / eCs)));
    expect(eGrid.uncertainty[oy * eGrid.dim + ox]!).toBeLessThan(0.9);
  });

  it("preserves exact < 1e-6 FD gradients when ResourceGrid scales to higher dim (128x128)", () => {
    const m = new Level1cModel({ nAgents: 6, needsEnabled: true, arenaRadius: 2.2 }, 77);
    m.state.resourceGrid = createInitialResourceGrid(2.2, 42, 0, 128);
    m.step(0.01);
    const rep = m.verifyAgentGradients(0, { checkPerTerm: true });
    expect(rep.ok, `128x128 needs FD failed: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(true);
    expect(rep.maxAbsErr).toBeLessThan(1e-6);
  });

  it("rejects unbound symbols at exprTerm definition time and unwired non-local terms in Level1cRuntime", () => {
    expect(() =>
      exprTerm({
        id: "bad_needs_typo",
        label: "Typo symbol test",
        scope: "local",
        formula: `0.5 * kappa_typo * ||b_i||^2`,
      }),
    ).toThrow(/\[bad_needs_typo\].*Unbound symbol "kappa_typo".*adEnv\.ts/);

    const m = new Level1cModel({ nAgents: 6 }, 42);
    const unwiredField = exprTerm({
      id: "unwired_custom_field",
      label: "Unwired Field Term",
      provenance: "T2_REGIME_PRIOR",
      scope: "field",
      formula: `0.5 * pi_self * ||b_i||^2`,
    });
    m.energy.addTerm(unwiredField);

    expect(() => new Level1cRuntime(m.state, m.energy, () => 0.5)).toThrow(
      /\[integrators\.ts \(CPU runtime\)\].*unhandled term\(s\): \[unwired_custom_field\]/,
    );
  });

  it("keeps LEVEL1C_ENV_SCHEMA bidirectionally synced with adEnv.createEnv() and requires context on every compiler call", () => {
    const m = new Level1cModel({ nAgents: 6, needsEnabled: true, patchActive: true }, 42);
    // Ensure nearbyBodies & occPeers & influencedPeers are populated for full domain item checks
    m.state.agents[1]!.pos.set(m.state.agents[0]!.x + 0.05, m.state.agents[0]!.y);
    m.updateGeometryAndFieldState();
    m.step(0.025);

    const env = createLevel1cExprEnv(new Tape(), m.state, { agentIndex: 0 }, {});
    const sorted = (xs: Iterable<string>) => [...xs].sort();

    expect(sorted(Object.keys(env.scalars ?? {}))).toEqual(sorted(LEVEL1C_ENV_SCHEMA.scalars ?? []));
    expect(sorted(Object.keys(env.vectors ?? {}))).toEqual(sorted(LEVEL1C_ENV_SCHEMA.vectors ?? []));
    expect(sorted(Object.keys(env.domains ?? {}))).toEqual(
      sorted(Object.keys(LEVEL1C_ENV_SCHEMA.domains ?? {})),
    );

    for (const [domName, rawDomSchema] of Object.entries(LEVEL1C_ENV_SCHEMA.domains)) {
      const domSchema: ExprDomainSchema = rawDomSchema;
      const items = [...env.domains![domName]!()];
      expect(items.length, `Expected non-empty domain "${domName}" for schema check`).toBeGreaterThan(0);
      const first = items[0]!;
      expect(sorted(Object.keys(first.scalars ?? {})), `domain ${domName}.scalars`).toEqual(
        sorted(domSchema.scalars ?? []),
      );
      expect(sorted(Object.keys(first.vectors ?? {})), `domain ${domName}.vectors`).toEqual(
        sorted(domSchema.vectors ?? []),
      );
    }

    // Static check: every compileClosedFormJS / emitClosedFormBlock call site declares context:
    const callTargets = [
      path.resolve(MODELS_DIR, "level1c/integrators.ts"),
      path.resolve(MODELS_DIR, "../gpu/wgslTermCompiler.ts"),
      path.resolve(MODELS_DIR, "../gpu/exactDenseShaders.ts"),
      path.resolve(MODELS_DIR, "../gpu/level1cShaders.ts"),
    ];
    for (const filePath of callTargets) {
      const src = fs.readFileSync(filePath, "utf8");
      const re =
        /\b(?:compileClosedFormJS|emitClosedFormBlock|compileDomainTermJS|emitDomainLoopBlock)(?:<[^>]*>)?\(/g;
      let match: RegExpExecArray | null;
      let checked = 0;
      while ((match = re.exec(src)) !== null) {
        let depth = 1;
        let idx = match.index + match[0].length;
        while (idx < src.length && depth > 0) {
          const ch = src[idx]!;
          if (ch === "(") depth += 1;
          else if (ch === ")") depth -= 1;
          idx += 1;
        }
        const callBody = src.slice(match.index, idx);
        checked += 1;
        expect(callBody, `Missing \`context:\` in ${path.basename(filePath)} near "${callBody.slice(0, 80)}"`).toMatch(
          /\bcontext\s*:/,
        );
      }
      expect(checked, `Expected compiler calls in ${path.basename(filePath)}`).toBeGreaterThan(0);
    }

    // Compile-time schema check: invalid scalar/zeroGuard symbols must fail `tsc`
    const validScalar: Level1cScalarSymbol = "k_ring";
    const validVector: Level1cVectorSymbol = "b_i";
    const validDomain: Level1cDomainName = "peers";
    // @ts-expect-error "k_rng" is not a declared Level1cScalarSymbol
    const badScalar: Level1cScalarSymbol = "k_rng";
    const checkZeroGuardTypo = () =>
      exprTerm({
        id: "typo_zero_guard",
        label: "Typo Zero Guard",
        scope: "local",
        // @ts-expect-error "k_rng" is not a declared Level1cScalarSymbol
        zeroGuard: "k_rng",
        formula: `0.5 * k_ring * ||b_i||^2`,
      });
    expect([validScalar, validVector, validDomain, badScalar, checkZeroGuardTypo]).toHaveLength(5);
  });

  it("conserves circle area in computeArenaBounds(R, aspect) and supports circular default", () => {
    const circ = computeArenaBounds(0.92, 0);
    expect(circ).toEqual({ isRect: false, halfX: 0.92, halfY: 0.92, maxHalf: 0.92 });

    const neg = computeArenaBounds(1.5, -1);
    expect(neg).toEqual({ isRect: false, halfX: 1.5, halfY: 1.5, maxHalf: 1.5 });

    for (const [R, aspect] of [
      [0.92, 1.6],
      [1.8, 0.75],
      [4.5, 2.2],
      [0.98, 0.2], // clamps to 0.55
      [0.98, 5.0], // clamps to 2.6
    ] as const) {
      const b = computeArenaBounds(R, aspect);
      expect(b.isRect).toBe(true);
      expect(4 * b.halfX * b.halfY).toBeCloseTo(Math.PI * R * R, 10);
      expect(b.maxHalf).toBe(Math.max(b.halfX, b.halfY));
    }
    const clampedLo = computeArenaBounds(1.0, 0.2);
    expect(clampedLo.halfX / clampedLo.halfY).toBeCloseTo(0.55, 10);
    const clampedHi = computeArenaBounds(1.0, 5.0);
    expect(clampedHi.halfX / clampedHi.halfY).toBeCloseTo(2.6, 10);
  });

  it("passes verifyGradients() < 1e-6 across all 10 coordinate groups in rectangular arena (arenaAspect = 1.6)", () => {
    const model = new Level1cModel(
      {
        nAgents: 10,
        arenaRadius: 0.92,
        arenaAspect: 1.6,
        piBms: 5.5,
        c0: 0.85,
        eOut: 0.35,
        piConformity: 1.4,
        piAuth: 1.1,
        piSelf: 0.45,
        kRing: 1.2,
        gBinary: 0.8,
        piWorld: 0.75,
        etaW: 1.2,
        ePref: 0.88,
        kappaE: 12.0,
        cruiseSpeed: 0.3,
        velAlign: 4.0,
        needsEnabled: true,
      },
      29,
    );
    for (let k = 0; k < 5; k++) model.step(0.02);

    const b = computeArenaBounds(0.92, 1.6);
    // Place agents inside, outside +x/-x walls, and outside +y/-y walls
    model.state.agents[0]!.pos.set(0.1, -0.1);
    model.state.agents[1]!.pos.set(b.halfX + 0.08, 0.15);
    model.state.agents[2]!.pos.set(-(b.halfX + 0.07), -b.halfY - 0.06);
    model.state.agents[3]!.pos.set(0.2, b.halfY + 0.09);
    model.updateGeometryAndFieldState();

    const coordPrefixes = new Set<string>();
    for (const agentId of [0, 1, 2, 3]) {
      const report = model.verifyAgentGradients(agentId, {
        eps: 1e-6,
        tol: 1e-6,
        checkPerTerm: true,
        includeTrust: true,
      });
      expect(
        report.ok,
        `Rect arena FD failed on agent ${agentId}: worst=${report.worstCoord} err=${report.maxAbsErr}`,
      ).toBe(true);
      expect(report.maxAbsErr).toBeLessThan(1e-6);
      for (const tr of report.termReports!) {
        expect(tr.ok, `Rect term ${tr.termId} failed on agent ${agentId}: err=${tr.maxAbsErr}`).toBe(
          true,
        );
        expect(tr.maxAbsErr).toBeLessThan(1e-6);
      }
      for (const c of report.coords) {
        if (c.name.startsWith("W[")) coordPrefixes.add("W");
        else coordPrefixes.add(c.name.slice(c.name.lastIndexOf(".") + 1));
      }
    }
    expect(Array.from(coordPrefixes).sort()).toEqual([
      "W",
      "bx",
      "by",
      "g",
      "sx",
      "sy",
      "vx",
      "vy",
      "x",
      "y",
    ]);
  });

  it("populates rectangular x-axis corners in createInitialResourceGrid(R, 42, 1.6) while keeping arenaAspect=0 identical", () => {
    const R = 0.92;
    const gridDefault = createInitialResourceGrid(R);
    const gridCirc = createInitialResourceGrid(R, 42, 0);
    expect(gridCirc.halfExtent).toBe(gridDefault.halfExtent);
    expect(Array.from(gridCirc.density)).toEqual(Array.from(gridDefault.density));

    const gridRect = createInitialResourceGrid(R, 42, 1.6);
    const b = computeArenaBounds(R, 1.6);
    expect(gridRect.halfExtent).toBeCloseTo(Math.max(R, b.maxHalf) * 1.1, 6);

    const cellSize = (2 * gridRect.halfExtent) / gridRect.dim;
    const circMaxR = 0.88 * R;
    let extraCornerCells = 0;
    for (let gy = 0; gy < gridRect.dim; gy++) {
      const py = -gridRect.halfExtent + (gy + 0.5) * cellSize;
      for (let gx = 0; gx < gridRect.dim; gx++) {
        const px = -gridRect.halfExtent + (gx + 0.5) * cellSize;
        const d = gridRect.density[gy * gridRect.dim + gx]!;
        if (Math.abs(d) > 0.01) {
          expect(Math.abs(px)).toBeLessThanOrEqual(b.halfX * 0.94 + 1e-6);
          expect(Math.abs(py)).toBeLessThanOrEqual(b.halfY * 0.94 + 1e-6);
          if (Math.hypot(px, py) > circMaxR && Math.abs(px) > circMaxR * 0.95) {
            extraCornerCells += 1;
          }
        }
      }
    }
    expect(extraCornerCells).toBeGreaterThan(0);
  });

  it("Us-vs-Everyone-Else binary_worldview (gBinary > 0): exact < 1e-6 FD across all 10 coords including W, crisp 0/1 trust snapping, physical out-group separation, and 3+ 2D tribes without 1D collapse", () => {
    const baseCfg = {
      nAgents: 24,
      presetLayout: "default" as const,
      senseRadius: 0.36,
      bodyRadius: 0.145,
      arenaRadius: 0.92,
      piBms: 14.0,
      c0: 0.78,
      eOut: 1.2,
      sigmaSoc2: 2.2,
      piConformity: 0.5,
      piAuth: 1.2,
      piSelf: 0.42,
      priorLearnRate: 0.04,
      kRing: 1.4,
      gBinary: 2.2,
      piWorld: 0.08,
      worldRadius: 0.22,
      etaW: 1.38,
      terrainMode: "uniform" as const,
      lambdaBase: 0.9,
      envGrainMode: "uniform" as const,
      envAmp: 0.08,
      cruiseSpeed: 0.38,
      velAlign: 4.5,
      mobilityX: 0.55,
      noiseX: 0.015,
      noiseB: 0.14,
    };

    const mBin = new Level1cModel(baseCfg, 42);
    const mNoBin = new Level1cModel({ ...baseCfg, gBinary: 0 }, 42);

    for (let k = 0; k < 400; k++) {
      mBin.step(0.025);
      mNoBin.step(0.025);
    }

    // 1. Exact < 1e-6 FD gradients across all 10 coordinate groups (including W_ij for peer-scoped binary_worldview)
    const coordPrefixes = new Set<string>();
    for (const agentId of [0, 7, 15]) {
      const rep = mBin.verifyAgentGradients(agentId, {
        eps: 1e-6,
        tol: 1e-6,
        checkPerTerm: true,
        includeTrust: true,
      });
      expect(
        rep.ok,
        `binary_worldview FD failed on agent ${agentId}: worst=${rep.worstCoord} err=${rep.maxAbsErr}`,
      ).toBe(true);
      expect(rep.maxAbsErr).toBeLessThan(1e-6);
      const binTerm = rep.termReports!.find((t) => t.termId === "binary_worldview")!;
      expect(binTerm.ok).toBe(true);
      expect(binTerm.maxAbsErr).toBeLessThan(1e-6);
      for (const c of rep.coords) {
        if (c.name.startsWith("W[")) coordPrefixes.add("W");
        else coordPrefixes.add(c.name.slice(c.name.lastIndexOf(".") + 1));
      }
    }
    expect(Array.from(coordPrefixes).sort()).toEqual([
      "W",
      "bx",
      "by",
      "g",
      "sx",
      "sy",
      "vx",
      "vy",
      "x",
      "y",
    ]);

    // 2. Measure 2D dimensionality, cluster count, crisp 0/1 trust snapping, and out-group spatial separation
    const analyze = (m: Level1cModel) => {
      const agents = m.state.agents;
      const N = agents.length;
      const P = m.state.params;
      const W = m.state.channel!.weights;
      const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);
      const KW = new Float64Array(N * N);

      let meanBx = 0;
      let meanBy = 0;
      for (let i = 0; i < N; i++) {
        meanBx += agents[i]!.bx;
        meanBy += agents[i]!.by;
        for (let j = 0; j < N; j++) {
          if (i === j) continue;
          const d2 = (agents[i]!.x - agents[j]!.x) ** 2 + (agents[i]!.y - agents[j]!.y) ** 2;
          KW[i * N + j] = Math.exp(-d2 * inv2rs2) * W[i * N + j]!;
        }
      }
      meanBx /= N;
      meanBy /= N;

      let covXX = 0;
      let covXY = 0;
      let covYY = 0;
      for (let i = 0; i < N; i++) {
        const dx = agents[i]!.bx - meanBx;
        const dy = agents[i]!.by - meanBy;
        covXX += dx * dx;
        covXY += dx * dy;
        covYY += dy * dy;
      }
      covXX /= N;
      covXY /= N;
      covYY /= N;
      const tr = covXX + covYY;
      const disc = Math.sqrt(Math.max(0, (covXX - covYY) ** 2 + 4 * covXY * covXY));
      const lam1 = 0.5 * (tr + disc);
      const lam2 = 0.5 * Math.max(0, tr - disc);
      const dimensionality = lam1 > 0.03 ? Math.min(1, Math.max(0, lam2 / lam1)) : 0;

      let ambNear = 0;
      let nNear = 0;
      let inSum = 0;
      let inN = 0;
      let outSum = 0;
      let outN = 0;
      let agreeD = 0;
      let agreeN = 0;
      let disD = 0;
      let disN = 0;
      for (let i = 0; i < N; i++) {
        const a = agents[i]!;
        for (let j = 0; j < N; j++) {
          if (i === j) continue;
          const b = agents[j]!;
          const w = W[i * N + j]!;
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          const K = Math.exp(-(d * d) * inv2rs2);
          const bDist = Math.hypot(a.bx - b.bx, a.by - b.by);
          if (K > 0.15) {
            ambNear += w * (1 - w);
            nNear += 1;
            if (bDist < 0.45) {
              inSum += w;
              inN += 1;
            } else if (bDist > 0.9) {
              outSum += w;
              outN += 1;
            }
          }
          if (j > i) {
            if (bDist < 0.45) {
              agreeD += d;
              agreeN += 1;
            } else if (bDist > 0.9) {
              disD += d;
              disN += 1;
            }
          }
        }
      }

      const vis = new Uint8Array(N);
      let clusterCount = 0;
      for (let i = 0; i < N; i++) {
        if (vis[i]) continue;
        const q = [i];
        vis[i] = 1;
        let sz = 0;
        while (q.length > 0) {
          const u = q.pop()!;
          sz += 1;
          for (let v = 0; v < N; v++) {
            if (!vis[v] && u !== v && 0.5 * (KW[u * N + v]! + KW[v * N + u]!) > 0.22) {
              vis[v] = 1;
              q.push(v);
            }
          }
        }
        if (sz >= 2) clusterCount += 1;
      }

      return {
        clusterCount,
        dimensionality,
        ambNear: nNear > 0 ? ambNear / nNear : 0,
        inTrust: inN > 0 ? inSum / inN : 0,
        outTrust: outN > 0 ? outSum / outN : 0,
        spatialSep: (disN > 0 ? disD / disN : 0) - (agreeN > 0 ? agreeD / agreeN : 0),
      };
    };

    const sBin = analyze(mBin);
    const sNoBin = analyze(mNoBin);
    const meanAbsBy =
      mBin.state.agents.reduce((s, a) => s + Math.abs(a.by), 0) / mBin.state.agents.length;

    expect(sBin.clusterCount).toBeGreaterThanOrEqual(3);
    expect(sBin.dimensionality).toBeGreaterThan(0.12);
    expect(meanAbsBy).toBeGreaterThan(0.15);
    expect(sBin.ambNear).toBeLessThan(0.14);
    expect(sBin.ambNear).toBeLessThan(sNoBin.ambNear * 0.65);
    expect(sBin.inTrust - sBin.outTrust).toBeGreaterThan(0.55);
    expect(sBin.spatialSep).toBeGreaterThan(0.44);
  });

  it("Perching & variational braking: computeNeedsPerchFactor tapers with speed and needs_foraging emits exact < 1e-6 velocity gradients", () => {
    expect(computeNeedsPerchFactor(0, 0.48)).toBe(1);
    expect(computeNeedsPerchFactor(0.48, 0.48)).toBeLessThan(0.05);
    expect(computeNeedsPerchFactor(0.2, 0.48)).toBeGreaterThan(computeNeedsPerchFactor(0.48, 0.48));

    const m = new Level1cModel({ nAgents: 1, needsEnabled: true, cruiseSpeed: 0.48 }, 31);
    const grid = m.state.resourceGrid;
    grid.capacity.fill(0);
    grid.density.fill(0);
    grid.yieldGrid.fill(0);
    grid.uncertainty.fill(0);
    stampOrganicPatch(grid, 0, 0, 0.25, 0, 1);

    m.configureAgent(0, { x: 0.025, y: 0.025, vx: 0.4, vy: -0.2, vitality: 0.45 });
    m.updateGeometryAndFieldState();

    const grad = m.evalTermBreakdown(0).terms.find((t) => t.id === "needs_foraging")!.grad!;
    expect(grad.dFdvx).toBeGreaterThan(0);
    expect(grad.dFdvy).toBeLessThan(0);

    const rep = m.verifyAgentGradients(0, { eps: 1e-6, tol: 1e-6, checkPerTerm: true });
    expect(rep.ok, `Perching FD failed: worst=${rep.worstCoord} err=${rep.maxAbsErr}`).toBe(true);
    expect(rep.maxAbsErr).toBeLessThan(1e-6);

    const runTrajectory = (withFood: boolean, clearUnc: boolean, steps: number) => {
      const mRun = new Level1cModel(
        { nAgents: 1, needsEnabled: true, cruiseSpeed: 0.48, noiseX: 0, noiseB: 0 },
        31,
      );
      const rg = mRun.state.resourceGrid;
      rg.capacity.fill(0);
      rg.density.fill(0);
      rg.yieldGrid.fill(0);
      if (clearUnc) rg.uncertainty.fill(0);
      if (withFood) {
        stampOrganicPatch(rg, 0, 0, 0.25, 0, 1);
      }
      mRun.configureAgent(0, { x: 0, y: 0, vx: 0.4, vy: 0, vitality: 0.45 });
      for (let stepIdx = 0; stepIdx < steps; stepIdx++) {
        mRun.step(0.025);
      }
      const agent = mRun.state.agents[0]!;
      return {
        spd: Math.hypot(agent.vx, agent.vy),
        x: agent.x,
        vitality: agent.vitality,
      };
    };

    const food15 = runTrajectory(true, true, 15);
    const cleared15 = runTrajectory(false, true, 15);
    const food40 = runTrajectory(true, true, 40);
    const barren120 = runTrajectory(false, false, 120);

    expect(food15.spd).toBeLessThan(0.1);
    expect(cleared15.spd).toBeGreaterThan(food15.spd * 2);
    expect(food40.spd).toBeLessThan(0.15);
    expect(food40.vitality).toBeGreaterThan(0.60);
    expect(food40.vitality).toBeLessThan(0.85);
    expect(barren120.spd).toBeGreaterThan(0.2);
  });

  it("Pure metabolic starvation: barren agents deplete to vitality = 0, stay dead without respawn, and revive when Needs turns OFF", () => {
    const m = new Level1cModel(
      { nAgents: 4, needsEnabled: true, arenaRadius: 0.92, noiseX: 0, noiseB: 0 },
      13,
    );
    const grid = m.state.resourceGrid;
    grid.capacity.fill(0);
    grid.density.fill(0);
    grid.yieldGrid.fill(0);
    grid.uncertainty.fill(0);
    for (let i = 0; i < 4; i++) {
      m.configureAgent(i, { vitality: 0.04, vx: 0.35, vy: 0 });
    }

    for (let s = 0; s < 160; s++) {
      m.step(0.025);
    }

    for (const a of m.state.agents) {
      expect(a.vitality).toBe(0);
      expect(a.alive).toBe(false);
      expect(a.vx).toBe(0);
      expect(a.vy).toBe(0);
    }

    // No procreation / respawn after death
    for (let s = 0; s < 120; s++) {
      m.step(0.025);
    }
    expect(m.state.agents.every((a) => !a.alive && a.vitality === 0)).toBe(true);

    // Toggling Needs OFF revives all starved agents cleanly
    m.setParamsInPlace({ needsEnabled: false });
    for (const a of m.state.agents) {
      expect(a.alive).toBe(true);
      expect(a.vitality).toBeGreaterThan(NEEDS_DEAD_VITALITY_EPS);
    }
  });
});
