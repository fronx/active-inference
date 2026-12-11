import { describe, expect, it } from "vitest";
import {
  DEFAULT_EMERGENT_PARAMS,
  EmergentActiveInferenceEngine,
  type EmergentParams,
} from "./emergentEngine";

function runSec(eng: EmergentActiveInferenceEngine, seconds: number, dt = 1 / 60): void {
  const steps = Math.round(seconds / dt);
  for (let i = 0; i < steps; i++) eng.step(dt);
}

function glideParams(
  eng: EmergentActiveInferenceEngine,
  target: Partial<EmergentParams>,
  glideSec = 2.4,
  settleSec = 4.5,
  dt = 1 / 60,
): void {
  const start = { ...eng.params };
  const keys = [
    "certaintyFeedback",
    "bmsSelectivity",
    "conformityCost",
    "realityExposure",
  ] as const;
  if (target.beaconActive !== undefined) eng.setParams({ beaconActive: target.beaconActive });
  if (target.beaconMode !== undefined) eng.setParams({ beaconMode: target.beaconMode });
  const gSteps = Math.round(glideSec / dt);
  for (let i = 1; i <= gSteps; i++) {
    const u = i / gSteps;
    const s = u * u * (3 - 2 * u);
    const patch: Partial<EmergentParams> = {};
    for (const k of keys) {
      if (target[k] !== undefined) {
        patch[k] = start[k] + (target[k]! - start[k]) * s;
      }
    }
    eng.setParams(patch);
    eng.step(dt);
  }
  runSec(eng, settleSec, dt);
}

describe("EmergentActiveInferenceEngine (Zero-Seating-Chart Pure AIF)", () => {
  it("Seam proof + Living Flock: with certaintyFeedback=0, trust stays symmetric, hierarchy=0, and agents fly coherently", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0,
      bmsSelectivity: 0.20,
      conformityCost: 0.15,
      realityExposure: 0.25,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.22,
      beaconY: 0,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 5.0);

    const meanSpeed =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) / eng.agents.length;
    expect(meanSpeed).toBeGreaterThan(0.14);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.08);
    expect(eng.metrics.treeDepth).toBe(0);
    expect(eng.metrics.apexId).toBe(-1);
  });

  it("Birth of a Multi-Tier Pyramid: local k-NN + Bayes log-precision ratio self-organizes a depth>=2 tree with zero slots", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.42,
      conformityCost: 0.80,
      realityExposure: 0.78,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 7.0);

    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.35);
    expect(eng.metrics.treeDepth).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.apexId).toBeGreaterThanOrEqual(0);

    const apex = eng.agents[eng.metrics.apexId];
    const sortedBySig = [...eng.agents].sort((a, b) => b.sigma2 - a.sigma2);
    const leaf = sortedBySig[0];
    expect(apex.sigma2).toBeLessThan(leaf.sigma2 * 0.55);
    expect(apex.inTrust).toBeGreaterThan(apex.outTrust + 0.12);
    // Sheltered low-sigma^2 Apex crystallizes vivid symmetric conviction (either Pole +1 or Pole -1, never muddy neutral)!
    expect(Math.abs(apex.belief)).toBeGreaterThan(0.30);
  });

  it("Self-Made Tribes: high dissent intolerance splits 24 unlabeled agents into opposing crimson vs. cyan camps", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.04,
      bmsSelectivity: 0.95,
      conformityCost: 0.35,
      realityExposure: 0.08,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 6.0);

    expect(eng.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.22);
    const beliefs = eng.liveView().clusters.map((c) => c.meanBelief);
    expect(Math.max(...beliefs)).toBeGreaterThan(0.25);
    expect(Math.min(...beliefs)).toBeLessThan(-0.25);
  });

  it("Edge PIMO & Dethroning the Apex: Reality Beacon creates PIMO mask on a leaf and dethrones the emergent leader when placed on top", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.40,
      conformityCost: 0.88,
      realityExposure: 0.75,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 6.0);

    // 1. Place Reality Beacon near a bottom-tier leaf -> spontaneous PIMO mask!
    const leaf = [...eng.agents].sort((a, b) => b.tierDepth - a.tierDepth || b.sigma2 - a.sigma2)[0];
    eng.setParams({
      beaconActive: true,
      beaconMode: "reality",
      beaconX: leaf.x,
      beaconY: leaf.y,
      beaconRadius: 0.16,
    });
    runSec(eng, 3.5);
    expect(eng.agents[leaf.id].maskGap).toBeGreaterThan(0.16);

    // 2. Move Reality Beacon directly onto the emergent Apex -> spikes sigma^2 & drops authority!
    const oldApexId = eng.metrics.apexId;
    expect(oldApexId).toBeGreaterThanOrEqual(0);
    const oldApex = eng.agents[oldApexId];
    const oldAuth = oldApex.authority;
    const oldSig2 = oldApex.sigma2;

    eng.setParams({
      beaconActive: true,
      beaconMode: "reality",
      beaconX: oldApex.x,
      beaconY: oldApex.y,
      beaconRadius: 0.22,
    });
    runSec(eng, 6.0);
    expect(eng.agents[oldApexId].sigma2).toBeGreaterThan(oldSig2 * 1.8);
    expect(eng.agents[oldApexId].authority).toBeLessThan(oldAuth * 0.78);
  });

  it("Continuous Zero-Reset Transitions: ONE unbroken run glides Living Flock -> Self-Made Tribes -> Multi-Tier Pyramid -> Flat Equals", () => {
    const eng = new EmergentActiveInferenceEngine(
      {
        ...DEFAULT_EMERGENT_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        conformityCost: 0.15,
        realityExposure: 0.18,
        beaconActive: true,
        beaconMode: "predator",
      },
      42,
    );
    // Phase 1: Living Flock (coherent flying murmuration)
    runSec(eng, 4.0);
    const flockSpeed =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) / eng.agents.length;
    expect(flockSpeed).toBeGreaterThan(0.14);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.06);
    expect(eng.metrics.treeDepth).toBe(0);

    // Phase 2 (ZERO reset!): Glide dials to Self-Made Tribes -> spontaneous fission into opposing + vs - camps!
    glideParams(
      eng,
      {
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.86,
        conformityCost: 0.35,
        realityExposure: 0.06,
        beaconActive: false,
      },
      2.4,
      5.5,
    );
    expect(eng.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    const tribeBeliefs = eng.liveView().clusters.map((c) => c.meanBelief);
    expect(Math.max(...tribeBeliefs)).toBeGreaterThan(0.25);
    expect(Math.min(...tribeBeliefs)).toBeLessThan(-0.25);

    // Phase 3 (ZERO reset!): Glide dials to Birth of a Pyramid -> tribes condense into a multi-tier tree!
    glideParams(
      eng,
      {
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        conformityCost: 0.82,
        realityExposure: 0.78,
        beaconActive: false,
      },
      2.6,
      6.5,
    );
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.40);
    expect(eng.metrics.treeDepth).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.apexId).toBeGreaterThanOrEqual(0);

    // Phase 4 (ZERO reset!): Glide Trust in Certainty back to 0 -> pyramid dissolves & lifts off into Flat Equals flock!
    glideParams(
      eng,
      {
        certaintyFeedback: 0,
        bmsSelectivity: 0.22,
        conformityCost: 0.20,
        realityExposure: 0.65,
        beaconActive: false,
      },
      2.4,
      5.0,
    );
    const flatSpeed =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) / eng.agents.length;
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.06);
    expect(eng.metrics.treeDepth).toBe(0);
    expect(flatSpeed).toBeGreaterThan(0.14);
  });

  it("100% Exchangeability & Spontaneous Symmetry Breaking: different seeds crown different random Apex IDs (zero index privilege)", () => {
    const pyramidParams: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      conformityCost: 0.82,
      realityExposure: 0.78,
      beaconActive: false,
    };
    const apexes = new Set<number>();
    for (const seed of [42, 101, 303, 777]) {
      const eng = new EmergentActiveInferenceEngine(pyramidParams, seed);
      runSec(eng, 6.5);
      expect(eng.metrics.apexId).toBeGreaterThanOrEqual(0);
      expect(eng.metrics.treeDepth).toBeGreaterThanOrEqual(2);
      apexes.add(eng.metrics.apexId);
    }
    // At least 3 distinct random agents should win the crown across 4 seeds (zero hardcoded #0 privilege!)
    expect(apexes.size).toBeGreaterThanOrEqual(3);
  });

  it("Permanent Coup Hysteresis: dethroning the Apex transfers the filter bubble, and the new Apex KEEPS the crown after Reality turns off", () => {
    const pyramidParams: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      conformityCost: 0.82,
      realityExposure: 0.78,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(pyramidParams, 42);
    runSec(eng, 6.5);
    const oldApexId = eng.metrics.apexId;
    expect(oldApexId).toBeGreaterThanOrEqual(0);
    const oldApex = eng.agents[oldApexId];

    // Flood the old Apex with Counter-Reality -> shatters its certainty & filter bubble!
    eng.setParams({
      beaconActive: true,
      beaconMode: "reality",
      beaconX: oldApex.x,
      beaconY: oldApex.y,
      beaconRadius: 0.22,
    });
    runSec(eng, 6.5);
    const coupApexId = eng.metrics.apexId;
    expect(coupApexId).toBeGreaterThanOrEqual(0);
    expect(coupApexId).not.toBe(oldApexId);

    // Turn Counter-Reality completely OFF -> true path-dependent hysteresis: the overthrown leader does NOT reclaim the crown!
    eng.setParams({ beaconActive: false });
    runSec(eng, 6.0);
    expect(eng.metrics.apexId).not.toBe(oldApexId);
    expect(eng.agents[eng.metrics.apexId].exposure).toBeLessThan(eng.agents[oldApexId].exposure);
  });

  it("Regime-Dependent Catalyst Events: the EXACT same Wedge Issue heals in an open flock (18% intolerance) but splits a high-intolerance flock (86%) into opposing tribes", () => {
    // 1. Open flock: Wedge Issue shock ripples through and HEALS back into 1 unified cluster!
    const openFlock = new EmergentActiveInferenceEngine(
      {
        ...DEFAULT_EMERGENT_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        conformityCost: 0.15,
        realityExposure: 0.12,
        beaconActive: false,
      },
      42,
    );
    runSec(openFlock, 2.5);
    openFlock.triggerEvent("wedge");
    expect(openFlock.ripples.length).toBeGreaterThanOrEqual(1);
    runSec(openFlock, 5.5);
    // In an open flock (18% intolerance), the Wedge Issue heals back into high consensus (zero opposing camps!)
    expect(openFlock.metrics.consensus).toBeGreaterThan(0.72);
    const openSpread =
      Math.max(...openFlock.agents.map((a) => a.belief)) -
      Math.min(...openFlock.agents.map((a) => a.belief));
    expect(openSpread).toBeLessThan(0.95);

    // 2. High-intolerance flock: the EXACT same Wedge Issue kicks off runaway fission into >= 2 opposing camps!
    const tenseFlock = new EmergentActiveInferenceEngine(
      {
        ...DEFAULT_EMERGENT_PARAMS,
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.86,
        conformityCost: 0.35,
        realityExposure: 0.06,
        beaconActive: false,
      },
      42,
    );
    runSec(tenseFlock, 1.5);
    tenseFlock.triggerEvent("wedge");
    runSec(tenseFlock, 4.5);
    expect(tenseFlock.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(tenseFlock.metrics.consensus).toBeLessThan(0.65);
    const beliefs = tenseFlock.liveView().clusters.map((c) => c.meanBelief);
    expect(Math.max(...beliefs)).toBeGreaterThan(0.35);
    expect(Math.min(...beliefs)).toBeLessThan(-0.35);

    // 3. Prophet event at alpha=0 gets absorbed with zero hierarchy; Prophet event at alpha=0.92 builds authority!
    openFlock.triggerEvent("prophet");
    runSec(openFlock, 4.0);
    expect(openFlock.metrics.hierarchyAsymmetry).toBeLessThan(0.06);
  });
});
