import { describe, expect, it } from "vitest";
import {
  DEFAULT_FIELD_PARAMS,
  SIGMA2_MAX,
  SIGMA2_MIN,
  UnifiedFieldEngine,
  confidenceToSigma2,
  hasCustomAgentOverrides,
  sigma2ToConfidence,
  type FieldParams,
} from "./fieldEngine";

function runSec(eng: UnifiedFieldEngine, seconds: number, dt = 1 / 60): void {
  const steps = Math.round(seconds / dt);
  for (let i = 0; i < steps; i++) eng.step(dt);
}

function glideParams(
  eng: UnifiedFieldEngine,
  target: Partial<FieldParams>,
  glideSec = 2.4,
  settleSec = 4.5,
  dt = 1 / 60,
): void {
  const start = { ...eng.params };
  const keys = [
    "certaintyFeedback",
    "bmsSelectivity",
    "binaryPrior",
    "conformityCost",
    "realityExposure",
    "apostateDrive",
  ] as const;
  if (target.beaconActive !== undefined) eng.setParams({ beaconActive: target.beaconActive });
  if (target.beaconMode !== undefined) eng.setParams({ beaconMode: target.beaconMode });
  const gSteps = Math.round(glideSec / dt);
  for (let i = 1; i <= gSteps; i++) {
    const u = i / gSteps;
    const s = u * u * (3 - 2 * u);
    const patch: Partial<FieldParams> = {};
    for (const k of keys) {
      if (target[k] !== undefined) patch[k] = start[k] + (target[k]! - start[k]) * s;
    }
    eng.setParams(patch);
    eng.step(dt);
  }
  runSec(eng, settleSec, dt);
}

describe("UnifiedFieldEngine (2D-Vector Zero-Scaffold Active Inference)", () => {
  it("Living Flock & Symmetry Wall: with alpha=0, trust stays symmetric, hierarchy=0, and agents fly coherently", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        binaryPrior: 0,
        conformityCost: 0.15,
        realityExposure: 0.25,
        beaconActive: true,
        beaconMode: "predator",
      },
      42,
    );
    runSec(eng, 4.5);
    const meanSpeed =
      eng.agents.reduce((acc, a) => acc + Math.hypot(a.vx, a.vy), 0) / eng.agents.length;
    expect(meanSpeed).toBeGreaterThan(0.14);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.06);
    expect(eng.metrics.treeDepth).toBe(0);
    expect(eng.metrics.apexId).toBe(-1);
  });

  it("Emergent 2D Plurality vs Explicit Binary Worldview Collapse", () => {
    // 1. Open 2D space (binaryPrior=0) + high dissent selectivity -> 2D Plurality (high local coherence, low global consensus, high 2D dimensionality!)
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.88,
        binaryPrior: 0,
        conformityCost: 0.30,
        realityExposure: 0.06,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);
    expect(eng.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.localCoherence).toBeGreaterThan(0.65);
    expect(eng.metrics.globalConsensus).toBeLessThan(0.62);
    expect(eng.metrics.dimensionality).toBeGreaterThan(0.22);
    // Healthy pluralistic bundles must NEVER be mislabeled as shunned POMOs!
    expect(eng.agents.filter((a) => a.stage === "pomo").length).toBe(0);

    // 2. Turn ON explicit Binary Worldview (ZERO reset!) -> collapses 2D pluralism onto a 1D binary axis (+/- x)!
    const pluralDim = eng.metrics.dimensionality;
    glideParams(eng, { binaryPrior: 1.0 }, 2.2, 4.5);
    expect(eng.metrics.dimensionality).toBeLessThan(0.16);
    expect(eng.metrics.dimensionality).toBeLessThan(pluralDim * 0.5);
    const xs = eng.liveView().clusters.map((c) => c.meanBx);
    expect(Math.max(...xs)).toBeGreaterThan(0.30);
    expect(Math.min(...xs)).toBeLessThan(-0.30);
  });

  it("100% Exchangeable Multi-Tier Pyramid: local k-NN + Bayes deferral builds depth>=2 trees and crowns different random Apexes across seeds", () => {
    const pyramidParams: FieldParams = {
      ...DEFAULT_FIELD_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.82,
      realityExposure: 0.78,
      beaconActive: false,
    };
    const apexes = new Set<number>();
    for (const seed of [42, 101, 303, 777]) {
      const eng = new UnifiedFieldEngine(pyramidParams, seed);
      runSec(eng, 6.5);
      expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.35);
      expect(eng.metrics.treeDepth).toBeGreaterThanOrEqual(2);
      expect(eng.metrics.apexId).toBeGreaterThanOrEqual(0);
      const apex = eng.agents[eng.metrics.apexId];
      expect(Math.hypot(apex.bx, apex.by)).toBeGreaterThan(0.30);
      apexes.add(eng.metrics.apexId);
    }
    expect(apexes.size).toBeGreaterThanOrEqual(3);
  });

  it("Spontaneous PIMO Mask & Permanent Coup Hysteresis (new Apex keeps crown after Counter-Reality turns OFF)", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.36,
        binaryPrior: 0,
        conformityCost: 0.92,
        realityExposure: 0.76,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 6.5);

    // 1. Edge Reality Leak -> spontaneous opposite-hue PIMO mask!
    const { focalId } = eng.triggerEvent("edge_leak");
    expect(focalId).not.toBeNull();
    runSec(eng, 3.5);
    expect(eng.agents[focalId!].maskGap).toBeGreaterThan(0.16);

    // 2. Expose Apex -> dethrones leader and transfers filter bubble permanently!
    const oldApexId = eng.metrics.apexId;
    expect(oldApexId).toBeGreaterThanOrEqual(0);
    eng.triggerEvent("expose_apex");
    runSec(eng, 6.5);
    expect(eng.metrics.apexId).not.toBe(oldApexId);

    // 3. Turn Counter-Reality OFF -> overthrown former leader does NOT reclaim crown!
    eng.setParams({ beaconActive: false });
    runSec(eng, 5.5);
    expect(eng.metrics.apexId).not.toBe(oldApexId);
    expect(eng.agents[eng.metrics.apexId].exposure).toBeLessThan(eng.agents[oldApexId].exposure);
  });

  it("Continuous Zero-Reset Transitions: ONE unbroken run glides Flock -> Plurality -> Binary Tribes -> Pyramid -> Flat Equals", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        binaryPrior: 0,
        conformityCost: 0.16,
        realityExposure: 0.18,
        beaconActive: false,
      },
      42,
    );
    // 1. Living Flock
    runSec(eng, 3.5);
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.06);

    // 2. 2D Plurality
    glideParams(eng, { bmsSelectivity: 0.88, binaryPrior: 0, realityExposure: 0.06 }, 2.2, 4.5);
    eng.triggerEvent("wedge");
    runSec(eng, 4.0);
    expect(eng.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(eng.metrics.dimensionality).toBeGreaterThan(0.22);

    // 3. Binary Tribes collapse
    glideParams(eng, { binaryPrior: 1.0 }, 2.0, 4.0);
    expect(eng.metrics.dimensionality).toBeLessThan(0.16);

    // 4. Multi-Tier Pyramid
    glideParams(
      eng,
      {
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.82,
        realityExposure: 0.78,
      },
      2.6,
      6.5,
    );
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.38);
    expect(eng.metrics.treeDepth).toBeGreaterThanOrEqual(2);

    // 5. Flat Equals dissolution
    glideParams(
      eng,
      { certaintyFeedback: 0, bmsSelectivity: 0.20, conformityCost: 0.18, realityExposure: 0.65 },
      2.2,
      4.5,
    );
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.06);
    expect(eng.metrics.treeDepth).toBe(0);
  });

  it("Regime-Dependent Catalyst Events: exact same Wedge heals in open flock (18%) and splits high-intolerance flock (86%)", () => {
    const open = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        binaryPrior: 0,
        conformityCost: 0.15,
        realityExposure: 0.12,
        beaconActive: false,
      },
      42,
    );
    runSec(open, 2.0);
    open.triggerEvent("wedge");
    runSec(open, 6.0);
    expect(open.metrics.globalConsensus).toBeGreaterThan(0.70);

    const tense = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.86,
        binaryPrior: 0,
        conformityCost: 0.35,
        realityExposure: 0.06,
        beaconActive: false,
      },
      42,
    );
    runSec(tense, 1.5);
    tense.triggerEvent("wedge");
    runSec(tense, 4.5);
    expect(tense.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(tense.metrics.globalConsensus).toBeLessThan(0.60);
  });

  it("Predator Survival Stakes & Multi-Step G(pi) Planning: open flock & G(pi) evade, while rigid frozen pyramid suffers casualties", () => {
    // 1. Rigid blind pyramid under Predator
    const cult = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.95,
        bmsSelectivity: 0.55,
        binaryPrior: 0.8,
        conformityCost: 0.95,
        realityExposure: 0.78,
        enablePlanning: false,
        beaconActive: false,
      },
      42,
    );
    runSec(cult, 4.5);
    cult.setParams({
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.0,
      beaconY: 0.0,
      beaconRadius: 0.24,
    });
    runSec(cult, 7.0);

    // 2. Nimble G(pi) Murmuration under exact same Predator
    const flock = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        binaryPrior: 0,
        conformityCost: 0.15,
        realityExposure: 0.20,
        enablePlanning: true,
        beaconActive: true,
        beaconMode: "predator",
        beaconX: 0.0,
        beaconY: 0.0,
        beaconRadius: 0.24,
      },
      42,
    );
    runSec(flock, 7.0);

    // Verify G(pi) generated real rollouts + intercept predictions AND nimble flock survives better than frozen cult!
    const activePlans = flock.agents.filter((a) => a.plan && a.plan.spatialRollouts.length === 5);
    expect(activePlans.length).toBeGreaterThan(0);
    expect(flock.metrics.aliveCount).toBeGreaterThanOrEqual(cult.metrics.aliveCount);
    const flockIntegrity = flock.agents.reduce((s, a) => s + a.integrity, 0);
    const cultIntegrity = cult.agents.reduce((s, a) => s + a.integrity, 0);
    expect(flockIntegrity).toBeGreaterThan(cultIntegrity);
  });

  it("Predator Susceptibility (Tamed / Converted Aggressor): high susceptibility lets a confident group pull the Predator's belief into alignment and pacify it", () => {
    const basePyramid: FieldParams = {
      ...DEFAULT_FIELD_PARAMS,
      certaintyFeedback: 0.92,
      bmsSelectivity: 0.34,
      binaryPrior: 0,
      conformityCost: 0.80,
      realityExposure: 0.78,
      beaconActive: false,
    };

    // 1. Immune Predator (susceptibility = 0%): stays hostile = 1.0
    const immune = new UnifiedFieldEngine({ ...basePyramid, predatorSusceptibility: 0 }, 42);
    runSec(immune, 5.0);
    immune.triggerEvent("predator_raid");
    runSec(immune, 5.5);
    expect(immune.liveView().beacon.predHostility).toBeGreaterThan(0.95);
    expect(immune.liveView().beacon.predConverted).toBe(false);

    // 2. Susceptible Predator (susceptibility = 90%): group pulls predBx/predBy into alignment & converts it!
    const susceptible = new UnifiedFieldEngine({ ...basePyramid, predatorSusceptibility: 0.90 }, 42);
    runSec(susceptible, 5.0);
    susceptible.triggerEvent("predator_raid");
    runSec(susceptible, 7.0);
    const b = susceptible.liveView().beacon;
    const apex = susceptible.agents[susceptible.metrics.apexId];
    const dot =
      (b.predBx * apex.bx + b.predBy * apex.by) /
      (Math.hypot(b.predBx, b.predBy) * Math.hypot(apex.bx, apex.by) + 1e-4);
    expect(dot).toBeGreaterThan(0.55);
    expect(b.predHostility).toBeLessThan(0.28);
    expect(b.predConverted).toBe(true);
  });

  it("Endogenous Predator (PIMO -> POMO -> Apostate): high intolerance + Apostate Drive radicalizes a shunned dissenter into a hunting Apostate", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.90,
        bmsSelectivity: 0.36,
        binaryPrior: 0,
        conformityCost: 0.84,
        realityExposure: 0.76,
        apostateDrive: 0.92,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);

    // 1. Reality Leak creates PIMO on an outer leaf
    const { focalId } = eng.triggerEvent("edge_leak");
    expect(focalId).not.toBeNull();
    runSec(eng, 2.5);
    expect(eng.agents[focalId!].maskGap).toBeGreaterThan(0.14);

    // 2. Tighten intolerance (shunning threshold) -> PIMO gets severed into lone POMO -> radicalizes into a hunting Apostate!
    eng.setParams({ bmsSelectivity: 0.82, conformityCost: 0.52 });
    runSec(eng, 4.0);
    expect(eng.metrics.apostateCount).toBeGreaterThanOrEqual(1);
    const apostate = eng.agents.find((a) => a.stage === "apostate");
    expect(apostate).toBeDefined();
    expect(apostate!.hostility).toBeGreaterThan(0.42);
    // Apostates must be genuinely isolated/shunned — never a cozy mutual-trust cluster!
    expect(apostate!.inTrust).toBeLessThan(0.20);
    expect(apostate!.outTrust).toBeLessThan(0.24);
  });

  it("Editable Belief Space (Leader Leaving Followers Behind): dragging an Apex far under high intolerance strands the leader and crowns a successor", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.82,
        realityExposure: 0.78,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);
    const oldApexId = eng.metrics.apexId;
    expect(oldApexId).toBeGreaterThanOrEqual(0);
    const oldApex = eng.agents[oldApexId];
    const mag = Math.hypot(oldApex.bx, oldApex.by) + 1e-4;
    const antiX = (-oldApex.bx / mag) * 0.98;
    const antiY = (-oldApex.by / mag) * 0.98;

    // Under high intolerance, jump the Apex into antipodal belief territory -> followers cannot follow past BMS cliff!
    eng.setParams({ bmsSelectivity: 0.82 });
    eng.setDraggedBelief(oldApexId, antiX, antiY);
    runSec(eng, 5.0);
    eng.setDraggedBelief(null);
    runSec(eng, 2.0);

    expect(eng.agents[oldApexId].inTrust).toBeLessThan(0.28);
    expect(eng.metrics.apexId).not.toBe(oldApexId);
  });

  it("Epistemic Predator (Rival Recruiter vs Humble Liberator): high Predator Confidence recruits followers, while low Confidence frees without capturing", () => {
    const basePyramid: FieldParams = {
      ...DEFAULT_FIELD_PARAMS,
      certaintyFeedback: 0.90,
      bmsSelectivity: 0.74,
      binaryPrior: 0,
      conformityCost: 0.58,
      realityExposure: 0.76,
      predatorSusceptibility: 0,
      beaconActive: false,
    };

    // 1. Charismatic Rival Leader (low sigma_p^2): pulls leaves off cult AND recruits them as followers!
    const recruiter = new UnifiedFieldEngine({ ...basePyramid, predatorConfidence: 0.96 }, 42);
    runSec(recruiter, 5.0);
    recruiter.triggerEvent("predator_raid");
    runSec(recruiter, 6.5);
    expect(recruiter.metrics.predFollowersCount).toBeGreaterThanOrEqual(2);

    // 2. Humble Liberator (high sigma_p^2): pulls targets off orthodoxy WITHOUT capturing followers!
    const liberator = new UnifiedFieldEngine({ ...basePyramid, predatorConfidence: 0.06 }, 42);
    runSec(liberator, 5.0);
    liberator.triggerEvent("predator_raid");
    runSec(liberator, 6.5);
    expect(liberator.metrics.predFollowersCount).toBe(0);
  });

  it("Ambient World Citizens & Per-Node Certainty Skeptic (alpha_i = 0): moderate independent passersby + individual skepticism overrides global hierarchy", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.80,
        realityExposure: 0.80,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.0);

    // 1. 12 calm everyday World Citizens drift around the perimeter (unconverted citizens remain moderate)
    expect(eng.worldCitizens).toHaveLength(12);
    const startPos = eng.worldCitizens.map((w) => ({ x: w.x, y: w.y }));
    const calmCitizens = eng.worldCitizens.filter((wc) => wc.stage === "citizen" && wc.cultTrust < 0.15);
    expect(calmCitizens.length).toBeGreaterThanOrEqual(6);
    for (const wc of calmCitizens) {
      const mag = Math.hypot(wc.bx, wc.by);
      expect(mag).toBeGreaterThan(0.24);
      expect(mag).toBeLessThan(0.66);
    }

    // 2. Pick a deferring outer leaf in the Pyramid and override ONLY its personal alpha_i = 0 (Skeptic!)
    const apexId = eng.metrics.apexId;
    expect(apexId).toBeGreaterThanOrEqual(0);
    const leaf =
      [...eng.agents]
        .filter((a) => a.alive && a.id !== apexId && a.parentId >= 0)
        .sort((a, b) => b.tierDepth - a.tierDepth || b.sigma2 - a.sigma2)[0]!;
    expect(leaf).toBeDefined();
    const prevParent = leaf.parentId;
    const prevAsym = eng.W[leaf.id * 24 + prevParent] - eng.W[prevParent * 24 + leaf.id];
    expect(prevAsym).toBeGreaterThan(0.10);

    // Setting certaintyTrust = 0 removes the asymmetric log-precision deference term for THIS mind alone!
    eng.setAgentCertaintyTrust(leaf.id, 0);
    runSec(eng, 4.5);

    // World citizens kept drifting smoothly
    const movedCount = eng.worldCitizens.filter(
      (w, idx) => Math.hypot(w.x - startPos[idx].x, w.y - startPos[idx].y) > 0.02,
    ).length;
    expect(movedCount).toBeGreaterThanOrEqual(8);

    // The skeptic's deference asymmetry toward its former mentor collapses while the rest of the Pyramid remains intact!
    const newAsym = eng.W[leaf.id * 24 + prevParent] - eng.W[prevParent * 24 + leaf.id];
    expect(newAsym).toBeLessThan(prevAsym - 0.08);
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.45);

    // 3. Dragging an opposing World Passerby (rim dot) right onto the outer leaf visibly pulls its belief toward the passerby!
    const oppCitizen = [...eng.worldCitizens].sort(
      (a, b) =>
        (a.bx * leaf.bx + a.by * leaf.by) - (b.bx * leaf.bx + b.by * leaf.by),
    )[0]!;
    const distBeforeWc = Math.hypot(leaf.bx - oppCitizen.bx, leaf.by - oppCitizen.by);
    eng.moveWorldCitizen(oppCitizen.id, leaf.x, leaf.y);
    runSec(eng, 2.2);
    const distAfterWc = Math.hypot(leaf.bx - oppCitizen.bx, leaf.by - oppCitizen.by);
    eng.moveWorldCitizen(null);
    expect(distAfterWc).toBeLessThan(distBeforeWc - 0.25);
  });

  it("External Influence Sources & Exact -grad_x F Collective Epistemic Avoidance: rigid collective steers away to persist while absorbed leaves align", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.72,
        binaryPrior: 0,
        conformityCost: 0.76,
        realityExposure: 0.72,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);

    // Compute rigid collective centroid & mean stance
    const centroid = () => {
      let cx = 0;
      let cy = 0;
      let n = 0;
      for (const a of eng.agents) {
        if (!a.alive) continue;
        cx += a.x;
        cy += a.y;
        n += 1;
      }
      return { x: cx / n, y: cy / n };
    };
    const c0 = centroid();
    const apex = eng.agents[eng.metrics.apexId];
    const aMag = Math.hypot(apex.bx, apex.by) + 1e-4;
    // Drop a conflicting External Influence right next to the collective on its right flank!
    const inf = eng.addInfluence(c0.x + 0.14, c0.y, (-apex.bx / aMag) * 0.95, (-apex.by / aMag) * 0.95);
    const meanDistBefore =
      eng.agents.reduce((s, a) => s + Math.hypot(a.x - inf.x, a.y - inf.y), 0) / eng.agents.length;

    runSec(eng, 6.0);

    // Measure distance of orthodox core (agents still holding original stance) from the Influence!
    let coreDistSum = 0;
    let coreN = 0;
    for (const a of eng.agents) {
      if (!a.alive) continue;
      const dotInf =
        (a.bx * inf.bx + a.by * inf.by) /
        (Math.hypot(a.bx, a.by) * Math.hypot(inf.bx, inf.by) + 1e-4);
      if (dotInf < 0.2) {
        coreDistSum += Math.hypot(a.x - inf.x, a.y - inf.y);
        coreN += 1;
      }
    }
    expect(coreN).toBeGreaterThanOrEqual(8);
    const meanDistAfter = coreDistSum / coreN;
    const apexDistAfter = Math.hypot(
      eng.agents[eng.metrics.apexId].x - inf.x,
      eng.agents[eng.metrics.apexId].y - inf.y,
    );
    // Exact -grad_x F steers the orthodox collective & Apex safely AWAY from the opposing Influence!
    expect(meanDistAfter).toBeGreaterThan(meanDistBefore + 0.14);
    expect(apexDistAfter).toBeGreaterThan(0.28);
    // Moving the influence right onto a specific exposed rim leaf pulls that uncertain leaf toward the influence!
    const rim = [...eng.agents]
      .filter((a) => a.alive && a.id !== eng.metrics.apexId && a.sigma2 > 0.28)
      .sort((a, b) => b.sigma2 - a.sigma2)[0]!;
    for (let k = 0; k < 90; k++) {
      eng.moveInfluence(inf.id, rim.x, rim.y);
      eng.step(1 / 30);
    }
    const rimDotAfter =
      (rim.bx * inf.bx + rim.by * inf.by) /
      (Math.hypot(rim.bx, rim.by) * Math.hypot(inf.bx, inf.by) + 1e-4);
    expect(rimDotAfter).toBeGreaterThan(0.35);

    // Crucial distinction: placing a 100% opposing Social Influence RIGHT ON TOP of the dogmatic Cult Apex
    // bounces off its Bayesian epistemic armor (low sigma^2 -> W_{apex->inf} ~ 0), whereas Reality pierces it!
    const apexNow = eng.agents[eng.metrics.apexId];
    const origApexBx = apexNow.bx;
    const origApexBy = apexNow.by;
    const origMag = Math.hypot(origApexBx, origApexBy) + 1e-4;
    eng.clearInfluences();
    const directInf = eng.addInfluence(
      apexNow.x,
      apexNow.y,
      (-origApexBx / origMag) * 0.95,
      (-origApexBy / origMag) * 0.95,
    );
    // Keep holding directInf right on the Apex for 2.5s
    for (let k = 0; k < 75; k++) {
      eng.moveInfluence(directInf.id, apexNow.x, apexNow.y);
      eng.step(1 / 30);
    }
    const apexStayDot =
      (apexNow.bx * origApexBx + apexNow.by * origApexBy) /
      (Math.hypot(apexNow.bx, apexNow.by) * origMag + 1e-4);
    // Dogmatic Cult Leader remains unshaken by a standard opposing Social Influence!
    expect(apexStayDot).toBeGreaterThan(0.65);
    expect(apexNow.sigma2).toBeLessThan(0.22);

    // Now lock Counter-Reality right on the exact same Apex -> empirical truth DOES pierce its certainty!
    eng.clearInfluences();
    eng.placeBeacon("reality", apexNow.x, apexNow.y);
    const fixedY = { bx: eng.liveView().beacon.targetBx, by: eng.liveView().beacon.targetBy };
    runSec(eng, 2.5);
    // Counter-Reality empirical vector y stays rock-steady (never chases its own tail!)
    expect(Math.hypot(eng.liveView().beacon.targetBx - fixedY.bx, eng.liveView().beacon.targetBy - fixedY.by)).toBeLessThan(0.01);
    expect(apexNow.sigma2).toBeGreaterThan(0.32);
  });

  it("Multi-Node Overrides & Context Actions: radical honesty (conformityCost = 0) drops PIMO masks while flipped conformists mask up, and batch reset restores global laws", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.90,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.88,
        realityExposure: 0.72,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.0);

    // Pick 4 non-apex minds: 2 stay high-conformity (masked), 2 get per-node Radical Honesty (conformityCost = 0)!
    const nonApex = eng.agents.filter((a) => a.alive && a.id !== eng.metrics.apexId).slice(0, 4);
    const maskedPair = [nonApex[0].id, nonApex[1].id];
    const honestPair = [nonApex[2].id, nonApex[3].id];

    eng.setAgentsOverrides(maskedPair, { conformityCost: 0.98 });
    eng.setAgentsOverrides(honestPair, { conformityCost: 0, bmsSelectivity: 0, certaintyTrust: 0 });
    eng.applyAgentAction([...maskedPair, ...honestPair], "flip_belief");
    // Run 0.45s: while private b is still counter-orthodox, conformists keep their public mask s on,
    // whereas Radical Honesty (conformityCost = 0) immediately speaks its private truth (maskGap -> ~0)!
    runSec(eng, 0.45);

    const honestGap =
      0.5 * (eng.agents[honestPair[0]].maskGap + eng.agents[honestPair[1]].maskGap);
    const maskedGap =
      0.5 * (eng.agents[maskedPair[0]].maskGap + eng.agents[maskedPair[1]].maskGap);
    expect(honestGap).toBeLessThan(0.14);
    expect(maskedGap).toBeGreaterThan(honestGap + 0.14);

    // Batch reset clears all per-node overrides back to null (100% exchangeable global inheritance)
    eng.applyAgentAction([...maskedPair, ...honestPair], "reset_overrides");
    for (const id of [...maskedPair, ...honestPair]) {
      expect(eng.agents[id].certaintyTrust).toBeNull();
      expect(eng.agents[id].bmsSelectivity).toBeNull();
      expect(eng.agents[id].conformityCost).toBeNull();
    }
  });

  it("Reciprocal Environment Dots: evangelical high-certainty cult converts a nearby outsider, while high Binary Worldview enrages an opposing outsider into a counter-predator", () => {
    // 1. Evangelical Conversion: confident Pyramid (alpha=92%, Binary=0%) converts a nearby rim citizen!
    const cult = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.80,
        realityExposure: 0.82,
        beaconActive: false,
      },
      42,
    );
    runSec(cult, 5.0);
    const apex = cult.agents[cult.metrics.apexId];
    const wc0 = cult.worldCitizens[0];
    // Bring outsider W#0 close to the confident Pyramid's rim and let evangelical deferral work!
    cult.moveWorldCitizen(wc0.id, apex.x + 0.16, apex.y + 0.08);
    runSec(cult, 3.8);
    cult.moveWorldCitizen(null);
    expect(wc0.stage).toBe("convert");
    expect(wc0.cultTrust).toBeGreaterThan(0.58);
    expect(cult.metrics.convertCount).toBeGreaterThanOrEqual(1);
    const convDot =
      (wc0.bx * apex.sx + wc0.by * apex.sy) /
      (Math.hypot(wc0.bx, wc0.by) * Math.hypot(apex.sx, apex.sy) + 1e-4);
    expect(convDot).toBeGreaterThan(0.65);

    // 2. Binary Outrage -> Emergent Outsider Predator: under Binary Worldview + Intolerance, an opposing-pole outsider radicalizes!
    const binaryCult = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.90,
        bmsSelectivity: 0.82,
        binaryPrior: 0.96,
        conformityCost: 0.72,
        realityExposure: 0.85,
        beaconActive: false,
      },
      42,
    );
    runSec(binaryCult, 5.0);
    const bApex = binaryCult.agents[binaryCult.metrics.apexId];
    // Pick an outsider holding the opposite x-pole to the binary cult and bring it into contact!
    const oppWc = binaryCult.worldCitizens.find((w) => w.bx * bApex.sx < -0.15) ?? binaryCult.worldCitizens[0];
    binaryCult.moveWorldCitizen(oppWc.id, bApex.x + 0.18, bApex.y);
    runSec(binaryCult, 3.5);
    binaryCult.moveWorldCitizen(null);
    expect(oppWc.stage).toBe("enraged");
    expect(oppWc.outrage).toBeGreaterThan(0.48);
    expect(binaryCult.metrics.enragedCount).toBeGreaterThanOrEqual(1);
  });

  it("Live Free-Energy Bowl Pinning & Behavioral Reality Misalignment: holding b far from Reality triggers -grad_x F recoil, sigma^2 shock, and motor strain, then rolls downhill on release", () => {
    const baseParams = {
      ...DEFAULT_FIELD_PARAMS,
      certaintyFeedback: 0,
      bmsSelectivity: 0.16,
      binaryPrior: 0,
      conformityCost: 0.12,
      realityExposure: 0.70,
      beaconActive: true,
      beaconMode: "reality" as const,
      beaconRadius: 0.22,
    };
    const pinned = new UnifiedFieldEngine(baseParams, 42);
    const control = new UnifiedFieldEngine(baseParams, 42);
    runSec(pinned, 1.5);
    runSec(control, 1.5);

    // Place Counter-Reality directly beside Agent #0 in BOTH engines
    const aPin = pinned.agents[0];
    const aCtl = control.agents[0];
    const bxBeacon = aPin.x + 0.04;
    const byBeacon = aPin.y;
    pinned.setParams({ beaconX: bxBeacon, beaconY: byBeacon, beaconActive: true, beaconMode: "reality" });
    control.setParams({ beaconX: bxBeacon, beaconY: byBeacon, beaconActive: true, beaconMode: "reality" });
    runSec(pinned, 0.2);
    runSec(control, 0.2);

    // Pin Agent #0's private belief b opposite to Counter-Reality (preservePrior=true, just like FreeEnergyBowlSvg!)
    const snapBefore = pinned.liveView();
    const oppBx = -snapBefore.beacon.targetBx * 1.05;
    const oppBy = -snapBefore.beacon.targetBy * 1.05;
    pinned.setDraggedBelief(0, oppBx, oppBy, undefined, true);
    expect(aPin.isBeliefPinned).toBe(true);

    let peakStrain = 0;
    let peakSig2 = 0;
    for (let k = 0; k < 42; k++) {
      pinned.step(1 / 30);
      control.step(1 / 30);
      if (aPin.realityStrain > peakStrain) peakStrain = aPin.realityStrain;
      if (aPin.sigma2 > peakSig2) peakSig2 = aPin.sigma2;
    }

    // 1) Sustained reality-misalignment strain & direct sigma^2 uncertainty shock!
    expect(peakStrain).toBeGreaterThan(0.65);
    expect(aPin.realityStrain).toBeGreaterThan(0.35);
    expect(peakSig2).toBeGreaterThan(0.55);
    // 2) Exact -grad_x F spatial recoil drives the stubbornly misaligned agent farther from Reality than the adapting control!
    const distPin = Math.hypot(aPin.x - bxBeacon, aPin.y - byBeacon);
    const distCtl = Math.hypot(aCtl.x - bxBeacon, aCtl.y - byBeacon);
    expect(distPin).toBeGreaterThan(distCtl + 0.05);

    // 3) Releasing the pin lets real db/dt = -dF/db roll belief back downhill & calm strain!
    pinned.setDraggedBelief(null);
    expect(aPin.isBeliefPinned).toBe(false);
    runSec(pinned, 2.4);
    expect(aPin.realityStrain).toBeLessThan(0.25);
  });

  it("Doubt Action Upgrade: softens conviction ||b|| toward neutral and holds elevated sigma^2 long enough to shatter an Apex's dominance", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.80,
        realityExposure: 0.78,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);
    const apexId = eng.metrics.apexId;
    expect(apexId).toBeGreaterThanOrEqual(0);
    const apex = eng.agents[apexId];
    const magBefore = Math.hypot(apex.bx, apex.by);
    const sig2Before = apex.sigma2;
    expect(magBefore).toBeGreaterThan(0.45);
    expect(sig2Before).toBeLessThan(0.14);

    eng.applyAgentAction([apexId], "doubt");
    // Immediate conviction softening + variance spike
    expect(Math.hypot(apex.bx, apex.by)).toBeLessThan(magBefore * 0.65);
    expect(apex.sigma2).toBeGreaterThanOrEqual(0.78);

    // Hold timer keeps sigma^2 elevated across 2.0s so the Apex loses authority instead of snapping right back!
    runSec(eng, 2.0);
    expect(apex.sigma2).toBeGreaterThan(0.42);
    expect(eng.metrics.apexId).not.toBe(apexId);
  });

  it("Global Active Inference ON/OFF Switch & Entity Placement: AIF OFF dissolves order into passive Brownian drift, and flipping AIF ON re-crystallizes coherence & hierarchy out of chaos", () => {
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        enableAif: true,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.80,
        realityExposure: 0.78,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.0);
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.32);
    expect(eng.metrics.localCoherence).toBeGreaterThan(0.80);

    // Turn Active Inference OFF -> passive Brownian drift dissolves trust, hierarchy & coherence!
    eng.setParams({ enableAif: false });
    runSec(eng, 4.5);
    expect(eng.metrics.regimeLabel).toBe("Passive Drift (AIF OFF)");
    expect(eng.metrics.hierarchyAsymmetry).toBeLessThan(0.05);
    const meanInTrust =
      eng.agents.reduce((s, a) => s + a.inTrust, 0) / eng.agents.length;
    expect(meanInTrust).toBeLessThan(0.12);

    // Flip Active Inference back ON -> order spontaneously self-organizes straight out of Brownian chaos!
    eng.setParams({ enableAif: true });
    runSec(eng, 6.5);
    expect(eng.metrics.localCoherence).toBeGreaterThan(0.72);
    expect(eng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.25);

    // Verify top-of-map entity placement & per-entity Detail Dock editing helpers
    eng.placeBeacon("predator", 0.34, -0.14);
    expect(eng.params.beaconActive).toBe(true);
    expect(eng.params.beaconMode).toBe("predator");
    const inf = eng.addInfluence(-0.28, 0.16);
    eng.updateInfluence(inf.id, { radius: 0.32, strength: 1.65 });
    expect(inf.radius).toBeCloseTo(0.32, 2);
    expect(inf.strength).toBeCloseTo(1.65, 2);
  });

  it("Live Confidence Slider: dragging perturbs sigma^2 continuously (and triggers a coup on an Apex), releasing hands back to Active Inference, and Pin locks/unlocks sigma^2 cleanly", () => {
    // 1) Round-trip perceptual confidence <-> sigma^2 mapping across Unsure / Fairly sure / Certain thirds
    expect(confidenceToSigma2(1)).toBeCloseTo(SIGMA2_MIN, 4);
    expect(confidenceToSigma2(0)).toBeCloseTo(SIGMA2_MAX, 4);
    expect(sigma2ToConfidence(confidenceToSigma2(0.25))).toBeCloseTo(0.25, 4);
    expect(sigma2ToConfidence(confidenceToSigma2(0.65))).toBeCloseTo(0.65, 4);
    expect(confidenceToSigma2(0.5)).toBeGreaterThan(0.12);
    expect(confidenceToSigma2(0.5)).toBeLessThan(0.4);

    // 2) Grow a real pyramid, then drag the Apex's Confidence slider down to Unsure (0%) and hold
    const eng = new UnifiedFieldEngine(
      {
        ...DEFAULT_FIELD_PARAMS,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.8,
        realityExposure: 0.78,
        beaconActive: false,
      },
      42,
    );
    runSec(eng, 5.5);
    const apexId = eng.metrics.apexId;
    expect(apexId).toBeGreaterThanOrEqual(0);
    const apex = eng.agents[apexId];
    expect(apex.sigma2).toBeLessThan(0.14);

    // Drag and hold Confidence at 0% (Unsure) -> pure Bayesian log-precision ratio flips trust away & unseats the Apex!
    eng.setDraggedConfidence([apexId], 0);
    expect(apex.sigma2).toBeCloseTo(SIGMA2_MAX, 4);
    runSec(eng, 1.8);
    expect(apex.sigma2).toBeCloseTo(SIGMA2_MAX, 4);
    expect(eng.metrics.apexId).not.toBe(apexId);

    // Release slider -> short smooth hold, then Active Inference regains control (sigma^2 relaxes away from 0.92)
    eng.setDraggedConfidence(null);
    runSec(eng, 3.8);
    expect(apex.sigma2).toBeLessThan(0.75);

    // 3) Pin an exposed rim agent at 100% Certain -> stays locked even under heavy reality exposure until unpinned or reset
    const rim = [...eng.agents].filter((a) => a.alive).sort((a, b) => b.exposure - a.exposure)[0];
    eng.setAgentsConfidencePin([rim.id], true, 1.0);
    expect(rim.pinnedSigma2).toBeCloseTo(SIGMA2_MIN, 4);
    expect(hasCustomAgentOverrides(rim)).toBe(true);
    runSec(eng, 2.5);
    expect(rim.sigma2).toBeCloseTo(SIGMA2_MIN, 4);

    // Unpin via reset_overrides -> live dynamics resume and sigma^2 lifts off the pinned floor
    eng.applyAgentAction([rim.id], "reset_overrides");
    expect(rim.pinnedSigma2).toBeNull();
    expect(hasCustomAgentOverrides(rim)).toBe(false);
    runSec(eng, 2.5);
    expect(rim.sigma2).toBeGreaterThan(SIGMA2_MIN + 0.015);

    // Also verify pinning an agent at 0% (Unsure) holds sigma^2 = SIGMA2_MAX until explicitly unpinned
    eng.setAgentsConfidencePin([rim.id], true, 0.0);
    runSec(eng, 1.5);
    expect(rim.sigma2).toBeCloseTo(SIGMA2_MAX, 4);
    eng.setAgentsConfidencePin([rim.id], false);
    runSec(eng, 2.5);
    expect(rim.sigma2).toBeLessThan(0.65);
  });

  it("High-Control Cult Preset: Flock -> Cult forms a unified enclosed hierarchy with a sheltered core, and opposing Reality drives doubting -> masking -> excommunication", () => {
    const cultTarget: Partial<FieldParams> = {
      certaintyFeedback: 0.94,
      bmsSelectivity: 0.68,
      binaryPrior: 0.44,
      conformityCost: 0.92,
      realityExposure: 0.46,
      apostateDrive: 0.70,
      beaconActive: false,
    };

    // 1. Glide from Living Flock -> Cult
    const eng = new UnifiedFieldEngine({ ...DEFAULT_FIELD_PARAMS }, 42);
    runSec(eng, 3.0);
    glideParams(eng, cultTarget, 2.0, 6.5);

    const snap = eng.liveView();
    expect(snap.metrics.clusterCount).toBe(1);
    expect(snap.metrics.hierarchyAsymmetry).toBeGreaterThan(0.35);
    expect(snap.metrics.treeDepth).toBeGreaterThanOrEqual(2);
    expect(snap.metrics.globalConsensus).toBeGreaterThan(0.85);
    expect(snap.metrics.apexId).toBeGreaterThanOrEqual(0);
    const apex = eng.agents[snap.metrics.apexId];
    expect(apex.exposure).toBeLessThan(0.25);
    expect(apex.sigma2).toBeLessThan(0.14);
    const maxEnclosure = Math.max(0, ...snap.clusters.map((c) => c.enclosure));
    expect(maxEnclosure).toBeGreaterThan(0.5);

    // 2. Exposing an outer leaf to opposing Reality drives genuine doubting -> PIMO masking -> POMO/Apostate excommunication
    const { focalId } = eng.triggerEvent("edge_leak");
    expect(focalId).not.toBeNull();
    const leaf = eng.agents[focalId!];
    let sawDoubt = false;
    let sawMasking = false;
    let sawExcommunication = false;
    let sawApostate = false;
    for (let k = 0; k < 60; k++) {
      runSec(eng, 0.1);
      if (leaf.sigma2 > 0.40) sawDoubt = true;
      if (leaf.stage === "pimo" && leaf.maskGap > 0.16) sawMasking = true;
      if ((leaf.stage === "pomo" || leaf.stage === "apostate") && leaf.inTrust < 0.20 && leaf.outTrust < 0.24) {
        sawExcommunication = true;
      }
      if (leaf.stage === "apostate") sawApostate = true;
    }
    expect(sawDoubt).toBe(true);
    expect(sawMasking).toBe(true);
    expect(sawExcommunication).toBe(true);
    expect(sawApostate).toBe(true);

    // 3. Switching back to Pyramid explicitly resets apostateDrive to 0 and calms apostate hostility
    glideParams(
      eng,
      {
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.82,
        realityExposure: 0.78,
        apostateDrive: 0,
        beaconActive: false,
      },
      1.0,
      4.0,
    );
    expect(eng.params.apostateDrive).toBeCloseTo(0, 4);
    expect(eng.metrics.apostateCount).toBe(0);
  });
});
