import { describe, expect, it } from "vitest";
import { MinimalSoupEngine } from "./minimalSoup";
import { Level2SoupEngine } from "./level2Engine";

describe("Step A: Minimal Single-Functional Variational Free Energy Soup", () => {
  it("Analytical gradients match central finite differences of computeFreeEnergy(i) to < 1e-6 across b, s, x, and W", () => {
    const eng = new MinimalSoupEngine(
      {
        piBms: 8.5,
        c0: 1.2,
        eOut: 0.55,
        alpha: 1.8,
        piConformity: 2.2,
        piAuth: 1.1,
        piSelf: 0.45,
        kRing: 1.4,
        gBinary: 1.6,
        piWorld: 0.7,
        patchActive: true,
        patchX: 0.15,
        patchY: -0.1,
        patchRadius: 0.22,
        patchStrength: 3.0,
        patchBx: -0.8,
        patchBy: 0.3,
      },
      17,
    );
    for (let k = 0; k < 35; k++) eng.step(0.02);
    eng.updateGeometricExposure();

    const eps = 1e-6;
    let maxErr = 0;

    for (const i of [0, 7, 15, 22]) {
      const a = eng.agents[i];
      const g = eng.computeAgentGradients(i);
      const dFdWCopy = new Float64Array(g.dFdW);

      const check = (analytic: number, get: () => number, set: (v: number) => void) => {
        const orig = get();
        set(orig + eps);
        const fp = eng.computeFreeEnergy(i);
        set(orig - eps);
        const fm = eng.computeFreeEnergy(i);
        set(orig);
        const err = Math.abs(analytic - (fp - fm) / (2 * eps));
        if (err > maxErr) maxErr = err;
      };

      check(g.dFdbx, () => a.bx, (v) => (a.bx = v));
      check(g.dFdby, () => a.by, (v) => (a.by = v));
      check(g.dFdsx, () => a.sx, (v) => (a.sx = v));
      check(g.dFdsy, () => a.sy, (v) => (a.sy = v));
      check(g.dFdx, () => a.x, (v) => (a.x = v));
      check(g.dFdy, () => a.y, (v) => (a.y = v));

      const N = eng.agents.length;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const idx = i * N + j;
        check(dFdWCopy[j], () => eng.W[idx], (v) => (eng.W[idx] = v));
      }
    }

    expect(maxErr).toBeLessThan(1e-6);
  });

  it("Bare Variational F_i spontaneously produces Hierarchy (geometric Insulation Paradox) and Mask-to-Excommunication without hand-coded rules", () => {
    // 1. Bare geometric hierarchy
    const hEng = new MinimalSoupEngine(
      { piBms: 3.0, c0: 1.25, eOut: 0.15, alpha: 2.6, piConformity: 1.2, piWorld: 1.45, kRing: 1.4 },
      42,
    );
    for (let k = 0; k < 600; k++) hEng.step(0.02);
    expect(hEng.metrics.clusterCount).toBe(1);
    expect(hEng.metrics.hierarchyAsymmetry).toBeGreaterThan(0.5);
    expect(hEng.metrics.shelterCertaintyCorr).toBeGreaterThan(0.75);

    // 2. Masking -> Mask Snap -> Permanent -grad_x F spatial excommunication
    const cEng = new MinimalSoupEngine(
      { piBms: 1.8, c0: 1.35, eOut: 0.1, alpha: 2.2, piConformity: 6.5, piAuth: 0.45, piWorld: 0.55, kRing: 2.4 },
      42,
    );
    for (let k = 0; k < 375; k++) cEng.step(0.02); // 7.5s warmup
    cEng.params.piBms = 14.0;
    cEng.params.eOut = 1.25;
    cEng.params.c0 = 1.05;
    const rim = [...cEng.agents].sort((a, b) => b.exposure - a.exposure)[0];
    const mag = Math.hypot(rim.bx, rim.by) + 1e-4;
    cEng.params.patchActive = true;
    cEng.params.patchRadius = 0.17;
    cEng.params.patchStrength = 7.5;
    cEng.params.patchBx = (-rim.bx / mag) * 0.92;
    cEng.params.patchBy = (-rim.by / mag) * 0.92;

    let peakMask = 0;
    for (let k = 0; k < 450; k++) {
      if (cEng.t < 12.0) {
        cEng.params.patchX = rim.x;
        cEng.params.patchY = rim.y;
      } else {
        cEng.params.patchActive = false;
      }
      cEng.step(0.02);
      if (rim.maskGap > peakMask) peakMask = rim.maskGap;
    }

    expect(peakMask).toBeGreaterThan(0.22);
    expect(rim.inTrust).toBeLessThan(0.1);
    expect(rim.outTrust).toBeLessThan(0.1);
    expect(cEng.metrics.isolatedCount).toBeGreaterThanOrEqual(1);
  });
});

describe("Step B: Level 2 Higher-Level Agent Emergence & Ship-of-Theseus Persistence", () => {
  it("Collectives establish Markov blankets, diverge in evolved norms, and survive >150% member turnover with zero founders left", () => {
    const eng = new Level2SoupEngine({ envVolatility: 0.4, turnoverRate: 0.55, mutationRate: 0.25 }, 73);
    for (let k = 0; k < 1500; k++) eng.step(0.04); // 60s
    const snap = eng.snapshot();

    expect(snap.stats.totalTurnovers).toBeGreaterThan(60);
    expect(snap.stats.establishedCollectives).toBeGreaterThanOrEqual(2);

    // At least one collective survives 100% founder replacement (>1.5x turnover, 0 founders remaining)
    const shipOfTheseus = snap.collectives.find(
      (c) => c.foundersRemaining === 0 && c.turnoverRatio >= 1.5 && c.age >= 40,
    );
    expect(shipOfTheseus).toBeDefined();
    expect(shipOfTheseus!.blanketInsulation).toBeGreaterThan(0.35);
    expect(shipOfTheseus!.identityStability).toBeGreaterThan(0.6);

    // Evolved cultural phenotype divergence across coexisting collectives (no collapse to uniform 50%)
    const defs = snap.collectives.map((c) => c.meanNorms.deference);
    const opens = snap.collectives.map((c) => c.meanNorms.openness);
    const defSpread = Math.max(...defs) - Math.min(...defs);
    const openSpread = Math.max(...opens) - Math.min(...opens);
    expect(Math.max(defSpread, openSpread)).toBeGreaterThan(0.22);
  });
});
