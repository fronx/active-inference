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
  it("Seam proof: with certaintyFeedback=0, trust stays strictly symmetric and ZERO hierarchy emerges", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0,
      bmsSelectivity: 0.25,
      conformityCost: 0.2,
      realityExposure: 0.65,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 6.0);

    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.05);
    expect(eng.metrics.authorityGini).toBeLessThan(0.05);
    expect(eng.metrics.apexId).toBe(-1);
  });

  it("Insulation Paradox: Bayesian Kalman precision asymmetry spontaneously self-organizes a directed hierarchy with zero tree slots", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.40,
      conformityCost: 0.75,
      realityExposure: 0.78,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 7.0);

    // Directed asymmetry & authority Gini emerge strictly from K_ij = sigma_i^2 / (sigma_i^2 + sigma_j^2)
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.35);
    expect(eng.metrics.authorityGini).toBeGreaterThan(0.15);
    expect(eng.metrics.apexId).toBeGreaterThanOrEqual(0);

    // The emergent apex has strictly lower uncertainty sigma^2 and higher net authority than the periphery!
    const apex = eng.agents[eng.metrics.apexId];
    const sortedBySig = [...eng.agents].sort((a, b) => b.sigma2 - a.sigma2);
    const peripheral = sortedBySig[0];
    expect(apex.sigma2).toBeLessThan(peripheral.sigma2 * 0.55);
    expect(apex.inTrust).toBeGreaterThan(apex.outTrust + 0.15);
    expect(peripheral.outTrust).toBeGreaterThan(peripheral.inTrust + 0.10);
  });

  it("Spontaneous Tribal Cliques: high pairwise BMS selectivity fractures 24 unlabeled agents into distinct clusters with zero unitId", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.05,
      bmsSelectivity: 0.95,
      conformityCost: 0.35,
      realityExposure: 0.15,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 6.5);

    expect(eng.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.25);
  });

  it("Dethroning the Apex: moving the Reality Beacon directly onto the emergent leader raises its sigma^2 and drops its authority", () => {
    const params: EmergentParams = {
      ...DEFAULT_EMERGENT_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.42,
      conformityCost: 0.70,
      realityExposure: 0.75,
      beaconActive: false,
    };
    const eng = new EmergentActiveInferenceEngine(params, 42);
    runSec(eng, 6.5);

    const oldApexId = eng.metrics.apexId;
    expect(oldApexId).toBeGreaterThanOrEqual(0);
    const oldApex = eng.agents[oldApexId];
    const oldAuth = oldApex.authority;
    const oldSig2 = oldApex.sigma2;

    // Now drop the Reality Beacon directly on top of the emergent leader!
    eng.setParams({
      beaconActive: true,
      beaconX: oldApex.x,
      beaconY: oldApex.y,
      beaconRadius: 0.22,
    });
    runSec(eng, 6.5);

    // Reality exposure spikes the former leader's uncertainty & strips away their authority!
    expect(eng.agents[oldApexId].sigma2).toBeGreaterThan(oldSig2 * 1.8);
    expect(eng.agents[oldApexId].authority).toBeLessThan(oldAuth * 0.75);
  });
});
