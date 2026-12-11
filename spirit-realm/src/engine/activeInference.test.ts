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
  outgroupRepulsion: 0,
  selectiveAttention: 0,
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

  it("tribal polarization: out-group repulsion & selective attention split flock into bipolar echo chambers with double-well ridge", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.05,
      socialAlignment: 0.85,
      outgroupRepulsion: 0.90,
      selectiveAttention: 0.85,
      policing: 0.40,
      exclusivity: 0.20,
    });
    runSeconds(eng, 6.0);

    // Opposite poles separate sharply while staying fluid (low hierarchy, zero total excommunication)
    expect(eng.units[0].consensus).toBeGreaterThan(0.65);
    expect(eng.units[2].consensus).toBeLessThan(-0.65);
    expect(eng.whole.polarization).toBeGreaterThan(0.55);
    expect(eng.whole.hierarchyIndex).toBeLessThan(0.15);
    expect(eng.whole.excommunicatedCount).toBe(0);
    expect(eng.whole.regimeLabel).toBe("Political Tribes");
    // Cross-tribe selective attention chokes down out-of-unit channel precision
    expect(eng.agents[0].decomp.echoGateMean).toBeLessThan(0.55);
    expect(eng.agents[0].decomp.piTribe).toBeGreaterThan(2.0);
  });

  it("continuous dial morph: transitions Murmuration -> Millipus -> Political Tribes -> Totalizing Cult -> Murmuration without reset", () => {
    const eng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0,
      socialAlignment: 0.92,
    });
    runSeconds(eng, 2.5);
    expect(eng.whole.regimeLabel).toBe("Murmuration");

    // 1. Dial up role specialization -> Millipus
    eng.setParams({ unitSpecialization: 0.95, normativeSpirit: 0.12 });
    runSeconds(eng, 4.5);
    expect(eng.whole.regimeLabel).toBe("Millipus");
    expect(eng.whole.coherence).toBeGreaterThan(0.80);

    // 2. Dial up out-group repulsion & selective attention -> Political Tribes
    eng.setParams({ unitSpecialization: 0.15, outgroupRepulsion: 0.92, selectiveAttention: 0.88, policing: 0.35, exclusivity: 0.20 });
    runSeconds(eng, 5.5);
    expect(eng.whole.regimeLabel).toBe("Political Tribes");
    expect(eng.whole.polarization).toBeGreaterThan(0.50);

    // 3. Gradual ideological capture (Normative Spirit rises first, then membrane hardens) -> Totalizing Cult
    eng.setParams({ normativeSpirit: 0.94, outgroupRepulsion: 0.0, selectiveAttention: 0.1, policing: 0.25, exclusivity: 0.2 });
    runSeconds(eng, 4.5);
    eng.setParams({ policing: 0.85, exclusivity: 0.85 });
    runSeconds(eng, 3.0);
    expect(eng.whole.regimeLabel).toBe("Totalizing Cult");
    expect(eng.whole.hierarchyIndex).toBeGreaterThan(0.75);
    expect(eng.whole.consensus).toBeGreaterThan(0.70);

    // 4. Dissolve spirit & membrane -> back to open Murmuration!
    eng.setParams({ normativeSpirit: 0, policing: 0, exclusivity: 0, unitSpecialization: 0, outgroupRepulsion: 0, selectiveAttention: 0 });
    runSeconds(eng, 5.0);
    expect(eng.whole.regimeLabel).toBe("Murmuration");
    expect(eng.whole.hierarchyIndex).toBeLessThan(0.05);
  });

  it("Pure AIF mode (Strip the Scaffolding): Bayesian Model Selection reproduces PIMO hysteresis, excommunication, and branch schism with zero Hill switch", () => {
    const purePimo: RealmParams = {
      ...BASE,
      pureAIF: true,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 1.0,
    };
    // 1. Inside PIMO: F_in < F_out -> stays coupled with mask gap!
    const inEng = new SpiritRealmEngine(purePimo);
    runSeconds(inEng, 6.0);
    expect(inEng.agents[23].standing).toBeGreaterThan(0.55);
    expect(inEng.agents[23].maskGap).toBeGreaterThan(0.24);
    expect(inEng.agents[23].decomp.bmsDeltaF).toBeLessThan(0);

    // 2. Exact same evidence starting outside: F_in >> F_out -> stays decoupled!
    const outEng = new SpiritRealmEngine({ ...purePimo, focalStartStanding: 0.04 });
    runSeconds(outEng, 6.0);
    expect(outEng.agents[23].standing).toBeLessThan(0.10);
    expect(outEng.agents[23].maskGap).toBeLessThan(0.06);
    expect(outEng.agents[23].decomp.bmsDeltaF).toBeGreaterThan(5.0);

    // 3. Super-threshold evidence inside: F_in crosses F_out -> pure BMS excommunication snap-through!
    const exitEng = new SpiritRealmEngine({ ...purePimo, focalEvidence: 1.0 });
    runSeconds(exitEng, 8.5);
    expect(exitEng.agents[23].standing).toBeLessThan(0.15);
    expect(exitEng.agents[23].belief).toBeLessThan(-0.70);

    // 4. Branch Schism under Pure BMS
    const schismEng = new SpiritRealmEngine({
      ...BASE,
      pureAIF: true,
      normativeSpirit: 0.90,
      socialAlignment: 0.88,
      policing: 0.92,
      exclusivity: 0.95,
      awakenedUnitId: 2,
    });
    runSeconds(schismEng, 8.5);
    expect(schismEng.units[2].standing).toBeLessThan(0.20);
    expect(schismEng.units[0].standing).toBeGreaterThan(0.85);
  });

  it("real hunting predator: aligned murmuration & open hierarchy evade, whereas a blind rigid cult suffers casualties", () => {
    // 1. Aligned murmuration evades via lateral alignment waves & confusion effect
    const flockEng = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0,
      socialAlignment: 0.92,
      beaconActive: true,
      beaconMode: "predator",
      predatorAutoHunt: true,
      beaconX: 0.20,
      beaconY: 0.0,
      beaconRadius: 0.25,
    });
    runSeconds(flockEng, 8.0);
    expect(flockEng.whole.aliveCount).toBeGreaterThanOrEqual(21);

    // 2. Blind rigid cult (realityAccess=0, exclusivity=0.88, selfAutonomy=0) ignores outer alarms and gets torn apart!
    const blindCult = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.94,
      socialAlignment: 0.85,
      policing: 0.85,
      exclusivity: 0.88,
      realityAccess: 0,
      selfAutonomy: 0,
      beaconActive: true,
      beaconMode: "predator",
      predatorAutoHunt: true,
      beaconX: 0.15,
      beaconY: 0.10,
      beaconRadius: 0.25,
    });
    runSeconds(blindCult, 10.0);
    expect(blindCult.whole.evasionOpenness).toBeLessThan(0.15);
    expect(blindCult.whole.aliveCount).toBeLessThanOrEqual(21);

    // 3. Reality-coupled open hierarchy (matching user screenshot: Spirit 64%, Reality 100%, Exclusivity 0%) coordinates collective evasion!
    const openTree = new SpiritRealmEngine({
      ...BASE,
      normativeSpirit: 0.64,
      socialAlignment: 0.92,
      policing: 0,
      exclusivity: 0,
      realityAccess: 1.0,
      selfAutonomy: 0,
      beaconActive: true,
      beaconMode: "predator",
      predatorAutoHunt: true,
      beaconX: 0.15,
      beaconY: 0.10,
      beaconRadius: 0.25,
    });
    runSeconds(openTree, 10.0);
    expect(openTree.whole.evasionOpenness).toBeGreaterThan(0.90);
    expect(openTree.whole.aliveCount).toBeGreaterThan(blindCult.whole.aliveCount);
  });

  it("multi-step G(pi) planning: drives curiosity vs. dogmatic ignorance, anticipatory predator evasion, and forward-looking strategic PIMO", () => {
    // 1. Epistemic Curiosity vs. Dogmatic Cult Overconfidence (unexplored Reality Beacon at distance)
    const openCurious = new SpiritRealmEngine({
      ...BASE,
      enablePlanning: true,
      normativeSpirit: 0,
      socialAlignment: 0.45,
      policing: 0,
      beaconActive: true,
      beaconMode: "reality",
      beaconX: 0.72,
      beaconY: 0.30,
      beaconRadius: 0.20,
      beaconStrength: 1.0,
    });
    runSeconds(openCurious, 2.5);
    const openAg = openCurious.agents[0];
    const openInvest = openAg.decomp.plan.socialPolicies.find((p) => p.id === "investigate")!;

    const dogmaticCult = new SpiritRealmEngine({
      ...BASE,
      enablePlanning: true,
      normativeSpirit: 0.94,
      socialAlignment: 0.88,
      policing: 0.92,
      exclusivity: 0.88,
      beaconActive: true,
      beaconMode: "reality",
      beaconX: 0.72,
      beaconY: 0.30,
      beaconRadius: 0.20,
      beaconStrength: 1.0,
    });
    runSeconds(dogmaticCult, 2.5);
    const cultAg = dogmaticCult.agents[0];
    const cultInvest = cultAg.decomp.plan.socialPolicies.find((p) => p.id === "investigate")!;

    // Uncertain open agents have higher posterior variance & higher epistemic curiosity than dogmatic cultists!
    expect(openAg.beliefVar).toBeGreaterThan(cultAg.beliefVar * 1.5);
    expect(openInvest.infoGain).toBeGreaterThan(cultInvest.infoGain * 1.3);
    expect(openInvest.prob).toBeGreaterThan(cultInvest.prob);

    // 2. Strategic Forward-Looking PIMO vs. Freedom Outside
    const pimoPlan = new SpiritRealmEngine({
      ...BASE,
      enablePlanning: true,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 1.0,
    });
    runSeconds(pimoPlan, 5.0);
    const pimoSoc = pimoPlan.agents[23].decomp.plan.socialPolicies;
    const pimoMask = pimoSoc.find((p) => p.id === "mask")!;
    const pimoTruth = pimoSoc.find((p) => p.id === "truth")!;
    expect(pimoMask.prob).toBeGreaterThan(pimoTruth.prob);

    const freePlan = new SpiritRealmEngine({
      ...BASE,
      enablePlanning: true,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 0.04,
    });
    runSeconds(freePlan, 5.0);
    const freeSoc = freePlan.agents[23].decomp.plan.socialPolicies;
    const freeTruth = freeSoc.find((p) => p.id === "truth")!;
    const freeMask = freeSoc.find((p) => p.id === "mask")!;
    expect(freeTruth.prob).toBeGreaterThan(freeMask.prob);

    // 3. Anticipatory Predator Evasion generates 5 lookahead rollouts & future predator intercept prediction
    const evadeEng = new SpiritRealmEngine({
      ...BASE,
      enablePlanning: true,
      normativeSpirit: 0,
      socialAlignment: 0.92,
      beaconActive: true,
      beaconMode: "predator",
      predatorAutoHunt: true,
      beaconX: 0.22,
      beaconY: 0.0,
      beaconRadius: 0.25,
    });
    runSeconds(evadeEng, 5.0);
    expect(evadeEng.agents[0].decomp.plan.navPolicies.length).toBe(5);
    expect(evadeEng.agents[0].decomp.plan.predFuture).not.toBeNull();
    expect(evadeEng.whole.aliveCount).toBeGreaterThanOrEqual(21);
  });
});
