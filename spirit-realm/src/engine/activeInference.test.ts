import { describe, expect, it } from "vitest";
import { SpiritRealmEngine } from "./activeInference";
import type { RealmParams } from "./types";

const BASE: RealmParams = {
  normativeSpirit: 0,
  socialAlignment: 0.88,
  policing: 0,
  exclusivity: 0,
  selfAutonomy: 0,
  unitSpecialization: 0,
  realityAccess: 0,
  beaconActive: false,
  beaconMode: "predator",
  beaconX: 0.35,
  beaconY: 0,
  beaconRadius: 0.24,
  beaconStrength: 1.0,
  focalNodeId: -1,
  focalEvidence: 0,
  awakenedUnitId: -1,
  focalStartStanding: 1.0,
};

function runSeconds(engine: SpiritRealmEngine, seconds: number, dt = 1 / 60): void {
  const steps = Math.round(seconds / dt);
  for (let i = 0; i < steps; i++) {
    engine.step(dt);
  }
}

describe("SpiritRealmEngine (pure-math Active Inference physics)", () => {
  it("murmuration: flies coherently with high alignment and low hierarchy", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0,
      socialAlignment: 0.92,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.15,
      beaconY: 0.0,
    });
    runSeconds(eng, 4.0);

    const meanSpeed =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) / eng.agents.length;
    expect(meanSpeed).toBeGreaterThan(0.18);
    expect(eng.whole.hierarchyIndex).toBeLessThan(0.05);
    expect(eng.whole.coherence).toBeGreaterThan(0.75);
    expect(eng.whole.excommunicatedCount).toBe(0);
  });

  it("millipus: achieves high distributed coherence without uniform consensus", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.15,
      unitSpecialization: 0.95,
      socialAlignment: 0.85,
      policing: 0,
    });
    runSeconds(eng, 5.0);

    expect(eng.whole.coherence).toBeGreaterThan(0.85);
    expect(eng.whole.consensusLevel).toBeLessThan(0.72);
    expect(eng.whole.hierarchyIndex).toBeLessThan(0.15);
    expect(eng.units[0].consensus).toBeGreaterThan(0.45);
    expect(eng.units[2].consensus).toBeLessThan(-0.45);
  });

  it("morphogenesis: normative spirit crystallizes flock into an upright hierarchical tree", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.95,
      socialAlignment: 0.85,
      policing: 0.8,
      exclusivity: 0.85,
      selfAutonomy: 0.05,
    });
    runSeconds(eng, 5.0);

    const meanDistToSlot =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.x - a.treeSlotX, a.y - a.treeSlotY), 0) /
      eng.agents.length;
    expect(meanDistToSlot).toBeLessThan(0.08);
    expect(eng.whole.hierarchyIndex).toBeGreaterThan(0.80);
    expect(eng.whole.consensus).toBeGreaterThan(0.80);
  });

  it("PIMO inside vs. bimodal hysteresis vs. excommunication snap-through", () => {
    // Sub-threshold doubter starting INSIDE: privately doubts while publicly conforming (PIMO)
    const pimoParams: RealmParams = {
      ...BASE,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 1.0,
    };
    const pimoEng = new SpiritRealmEngine(pimoParams);
    runSeconds(pimoEng, 6.0);
    const pimoAgent = pimoEng.agents[23];
    expect(pimoAgent.standing).toBeGreaterThan(0.65);
    expect(pimoAgent.belief).toBeLessThan(0.0);
    expect(pimoAgent.expression).toBeGreaterThan(0.35);
    expect(pimoAgent.maskGap).toBeGreaterThan(0.28);

    // Exact same agent starting OUTSIDE: zero membrane leverage -> snaps cleanly to reality!
    const outEng = new SpiritRealmEngine({ ...pimoParams, focalStartStanding: 0.04 });
    runSeconds(outEng, 6.0);
    const outAgent = outEng.agents[23];
    expect(outAgent.standing).toBeLessThan(0.10);
    expect(outAgent.belief).toBeLessThan(-0.80);
    expect(outAgent.maskGap).toBeLessThan(0.05);

    // Super-threshold whistleblower starting INSIDE: breaches membrane -> ejected (w -> 0) -> mask dissolves!
    const exitEng = new SpiritRealmEngine({
      ...pimoParams,
      focalEvidence: 1.0,
      focalStartStanding: 1.0,
    });
    runSeconds(exitEng, 8.0);
    const exitAgent = exitEng.agents[23];
    expect(exitAgent.standing).toBeLessThan(0.15);
    expect(exitAgent.belief).toBeLessThan(-0.70);
    expect(exitAgent.maskGap).toBeLessThan(0.08);
    expect(exitEng.units[0].consensus).toBeGreaterThan(0.75);
  });

  it("branch schism: awakened unit maintains high internal unit alignment while detaching from the Whole", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.90,
      socialAlignment: 0.88,
      policing: 0.92,
      exclusivity: 0.95,
      awakenedUnitId: 2,
    });
    runSeconds(eng, 8.5);

    const u2 = eng.units[2];
    expect(u2.standing).toBeLessThan(0.25); // Unit 2 detached from the Whole!
    expect(u2.cohesion).toBeGreaterThan(0.85); // Members inside Unit 2 stayed tightly aligned with each other!
    expect(u2.alignWhole).toBeLessThan(0.25); // Diverged sharply from the Whole
    expect(eng.units[0].standing).toBeGreaterThan(0.90); // Core unit stayed locked to the Whole
  });

  it("X-Ray force decomposition matches live belief, mask, and membrane dynamics", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 1.0,
    });
    runSeconds(eng, 4.5);
    const a = eng.agents[23];
    const d = a.decomp;

    // Under PIMO: Reality pulls left (<0), Spirit/Unit pull right (>0), Authenticity pulls mask left while Membrane pulls right
    expect(d.fExt).toBeLessThan(-1.0);
    expect(d.fUnit + d.fSpirit).toBeGreaterThan(1.0);
    expect(d.fAuth).toBeLessThan(-0.5);
    expect(d.fMem).toBeGreaterThan(0.5);
    // Irreducible residual free energy floor F_min > 0 when competing forces disagree
    expect(d.beliefFloorF).toBeGreaterThan(2.0);
    expect(a.freeEnergy).toBeGreaterThanOrEqual(d.beliefFloorF - 0.05);
  });
});
