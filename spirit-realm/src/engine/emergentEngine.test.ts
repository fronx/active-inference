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
    // Warm crimson core contrasts cleanly against cyan reality!
    expect(apex.belief).toBeGreaterThan(0.20);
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
});
