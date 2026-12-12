import { describe, expect, it } from "vitest";
import {
  MW_GRID_CELLS,
  MutableWorldEngine,
  type MutableWorldParams,
} from "./mutableWorldEngine";

function wrapAngleDiff(a: number, b: number): number {
  let d = a - b;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return Math.abs(d);
}

describe("Level 1c Pass 1 — Zero-Graft-Debt Mutable World Field & Exact Empowerment (ZERO T3 grafts)", () => {
  it("0. Exact Gradient Verification (< 1e-6) across ALL 10 coordinate groups: bx, by, sx, sy, x, y, vx, vy, g, W", () => {
    const eng = new MutableWorldEngine(
      {
        n: 16,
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
        ePref: 0.85, // High enough to guarantee non-zero agency deficit F_agency > 0 on tested agents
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

    // Give heterogeneous per-agent skepticism sigma_soc,j^2 and push one agent outside arena & belief bounds
    for (let i = 0; i < eng.agents.length; i++) {
      eng.configureAgent(i, {
        sigmaSoc2: i % 3 === 0 ? 0.015 : i % 3 === 1 ? 0.35 : 2.1,
        gateLogit: -1.4 + (i / eng.agents.length) * 2.8,
      });
    }
    eng.reinitTrustFromState();

    for (let k = 0; k < 30; k++) eng.step(0.02);
    // Explicitly test one agent above ePref (def = 0) and several below ePref (def > 0), plus boundary terms
    eng.agents[0].ePref = 0.05; // def = 0 branch
    eng.agents[3].ePref = 0.92; // def > 0 branch
    eng.agents[7].x = 0.98; // outside arenaRadius = 0.92
    eng.agents[7].bx = 1.22; // outside BELIEF_BOUND_R = 1.15
    eng.agents[11].ePref = 0.92;
    eng.updateGeometryAndFieldState();

    const eps = 1e-6;
    const perCoordMax: Record<string, number> = {
      bx: 0,
      by: 0,
      sx: 0,
      sy: 0,
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
      g: 0,
      W: 0,
    };

    for (const i of [0, 3, 7, 11]) {
      const a = eng.agents[i];
      const grad = eng.computeAgentGradients(i);
      const dFdWCopy = new Float64Array(grad.dFdW);

      const check = (key: string, analytic: number, get: () => number, set: (v: number) => void) => {
        const orig = get();
        set(orig + eps);
        const fp = eng.computeFreeEnergy(i);
        set(orig - eps);
        const fm = eng.computeFreeEnergy(i);
        set(orig);
        const fd = (fp - fm) / (2 * eps);
        const err = Math.abs(analytic - fd);
        if (err > perCoordMax[key]) perCoordMax[key] = err;
      };

      check("bx", grad.dFdbx, () => a.bx, (v) => (a.bx = v));
      check("by", grad.dFdby, () => a.by, (v) => (a.by = v));
      check("sx", grad.dFdsx, () => a.sx, (v) => (a.sx = v));
      check("sy", grad.dFdsy, () => a.sy, (v) => (a.sy = v));
      check("x", grad.dFdx, () => a.x, (v) => (a.x = v));
      check("y", grad.dFdy, () => a.y, (v) => (a.y = v));
      check("vx", grad.dFdvx, () => a.vx, (v) => (a.vx = v));
      check("vy", grad.dFdvy, () => a.vy, (v) => (a.vy = v));
      check("g", grad.dFdg, () => a.gate, (v) => (a.gate = v));

      const N = eng.agents.length;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const idx = i * N + j;
        check("W", dFdWCopy[j], () => eng.W[idx], (v) => (eng.W[idx] = v));
      }
    }

    const overallMax = Math.max(...Object.values(perCoordMax));

    // Also verify exact gradients in commCut=true counterfactual mode (all pairwise social VFE + rSoc cleanly severed)
    eng.params.commCut = true;
    eng.updateGeometryAndFieldState();
    let commCutMax = 0;
    for (const i of [0, 3, 7, 11]) {
      const a = eng.agents[i];
      const grad = eng.computeAgentGradients(i);
      const dFdWCopy = new Float64Array(grad.dFdW);
      const checkCut = (analytic: number, get: () => number, set: (v: number) => void) => {
        const orig = get();
        set(orig + eps);
        const fp = eng.computeFreeEnergy(i);
        set(orig - eps);
        const fm = eng.computeFreeEnergy(i);
        set(orig);
        const err = Math.abs(analytic - (fp - fm) / (2 * eps));
        if (err > commCutMax) commCutMax = err;
      };
      checkCut(grad.dFdbx, () => a.bx, (v) => (a.bx = v));
      checkCut(grad.dFdby, () => a.by, (v) => (a.by = v));
      checkCut(grad.dFdsx, () => a.sx, (v) => (a.sx = v));
      checkCut(grad.dFdsy, () => a.sy, (v) => (a.sy = v));
      checkCut(grad.dFdx, () => a.x, (v) => (a.x = v));
      checkCut(grad.dFdy, () => a.y, (v) => (a.y = v));
      checkCut(grad.dFdvx, () => a.vx, (v) => (a.vx = v));
      checkCut(grad.dFdvy, () => a.vy, (v) => (a.vy = v));
      checkCut(grad.dFdg, () => a.gate, (v) => (a.gate = v));
      const N = eng.agents.length;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const idx = i * N + j;
        checkCut(dFdWCopy[j], () => eng.W[idx], (v) => (eng.W[idx] = v));
      }
    }

    console.log(
      "[Grad Check] maxErr per coord:",
      Object.fromEntries(Object.entries(perCoordMax).map(([k, v]) => [k, Number(v.toExponential(3))])),
      "overall:",
      overallMax.toExponential(3),
      "commCutMax:",
      commCutMax.toExponential(3),
    );
    expect(overallMax).toBeLessThan(1e-6);
    expect(commCutMax).toBeLessThan(1e-6);
  });

  it("Probe 1: Scale-Matched Solo vs. Team (Soft Pocket vs. Stubborn Basin, and Solo vs. 6-Team on Stubborn Basin)", () => {
    const baseCfg: Partial<MutableWorldParams> = {
      terrainMode: "pockets_and_basins",
      lambdaLow: 0.28,
      lambdaHigh: 1.4,
      envAmp: 0.3,
      envGrainMode: "uniform",
      envGrainAngle: 0.0, // Grain along +x; agents aligned with grain (+0.78, 0)
      envDriftSpeed: 0.0,
      piWorld: 0.6,
      etaW: 1.38,
      sigmaSoc2: 2.0,
      piBms: 2.0,
      c0: 0.65,
      eOut: 0.08,
      piConformity: 0.3,
      piAuth: 1.25,
      piSelf: 0.45,
      kRing: 1.6,
      gammaW: 4.6,
      wSoc: 2.6,
      kappaE: 14.0,
      ePref: 0.51,
      kappaG: 0.07,
      g0: 0.55,
      cruiseSpeed: 0.08, // Calm craft work speed so agents stay focused on their work zone
      noiseX: 0.005,
      noiseB: 0.03,
    };

    // (1a-soft) 1 solo agent on soft pocket (lambda = 0.25)
    const soloSoft = new MutableWorldEngine({ ...baseCfg, n: 1 }, 101);
    const zones = soloSoft.getTerrainZones();
    soloSoft.configureAgent(0, {
      x: zones.softPockets[0].x,
      y: zones.softPockets[0].y,
      vx: 0,
      vy: 0,
      bx: 0.78,
      by: 0.0,
      sx: 0.78,
      sy: 0.0,
      sigma2: 0.18,
    });
    soloSoft.updateGeometryAndFieldState();
    for (let k = 0; k < 600; k++) soloSoft.step(0.02); // 12s
    const softAct = soloSoft.computeActualization(0.78, 0.0, [0]);
    const aSoft = soloSoft.agents[0];
    const softSample = soloSoft.sampleWorldAt(aSoft.x, aSoft.y);

    // (1a-stubborn) 1 solo agent starting on stubborn slope (+0.18, 0) inside pockets_and_basins
    const soloStub = new MutableWorldEngine({ ...baseCfg, n: 1 }, 101);
    soloStub.configureAgent(0, {
      x: 0.18,
      y: 0.0,
      vx: 0,
      vy: 0,
      bx: 0.78,
      by: 0.0,
      sx: 0.78,
      sy: 0.0,
      sigma2: 0.18,
    });
    soloStub.updateGeometryAndFieldState();
    for (let k = 0; k < 600; k++) soloStub.step(0.02); // 12s
    const stubAct = soloStub.computeActualization(0.78, 0.0, [0]);
    const aStub = soloStub.agents[0];
    const stubSample = soloStub.sampleWorldAt(aStub.x, aStub.y);

    // Also run clean uniform lambda=0.28 vs lambda=1.40 for exact uncontaminated solo comparison
    const soloUniSoft = new MutableWorldEngine({ ...baseCfg, terrainMode: "uniform", lambdaBase: 0.28, n: 1 }, 101);
    soloUniSoft.configureAgent(0, { x: 0, y: 0, vx: 0, vy: 0, bx: 0.78, by: 0, sx: 0.78, sy: 0, sigma2: 0.18 });
    for (let k = 0; k < 600; k++) soloUniSoft.step(0.02);
    const uniSoftAct = soloUniSoft.computeActualization(0.78, 0, [0]);
    const aUniSoft = soloUniSoft.agents[0];

    const soloUniStub = new MutableWorldEngine({ ...baseCfg, terrainMode: "uniform", lambdaBase: 1.4, n: 1 }, 101);
    soloUniStub.configureAgent(0, { x: 0, y: 0, vx: 0, vy: 0, bx: 0.78, by: 0, sx: 0.78, sy: 0, sigma2: 0.18 });
    for (let k = 0; k < 600; k++) soloUniStub.step(0.02);
    const uniStubAct = soloUniStub.computeActualization(0.78, 0, [0]);
    const aUniStub = soloUniStub.agents[0];

    // (1b) 6 aligned exposed agents on the same stubborn basin (lambda = 1.40)
    const teamStub = new MutableWorldEngine({ ...baseCfg, terrainMode: "uniform", lambdaBase: 1.4, n: 6 }, 101);
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2;
      teamStub.configureAgent(i, {
        x: Math.cos(ang) * 0.22,
        y: Math.sin(ang) * 0.22,
        vx: 0,
        vy: 0,
        bx: 0.78,
        by: 0.0,
        sx: 0.78,
        sy: 0.0,
        sigma2: 0.18,
      });
    }
    teamStub.reinitTrustFromState();
    for (let k = 0; k < 600; k++) teamStub.step(0.02);
    const teamAct = teamStub.computeActualization(0.78, 0.0);

    // (1c) Overcrowded 20 aligned agents on uniform stubborn basin (lambda = 1.40)
    const crowdStub = new MutableWorldEngine({ ...baseCfg, terrainMode: "uniform", lambdaBase: 1.4, n: 20 }, 101);
    for (let i = 0; i < 20; i++) {
      const ang = i * 2.39996;
      const rad = 0.08 + 0.3 * Math.sqrt((i + 0.5) / 20);
      crowdStub.configureAgent(i, {
        x: Math.cos(ang) * rad,
        y: Math.sin(ang) * rad,
        vx: 0,
        vy: 0,
        bx: 0.78,
        by: 0.0,
        sx: 0.78,
        sy: 0.0,
        sigma2: 0.18,
      });
    }
    crowdStub.reinitTrustFromState();
    for (let k = 0; k < 600; k++) crowdStub.step(0.02);
    const crowdAct = crowdStub.computeActualization(0.78, 0.0);

    // (1d) Crucial Pass-0 test on `pockets_and_basins`: drop 6 aligned agents on the stubborn basin (+0.42, 0.0)
    //      Do they stay and work the stubborn basin, or does bare 1/(lambda_g + C_g) pull the whole 6-team
    //      onto the soft solo pocket (-0.50, +-0.42)?!
    const teamPockets = new MutableWorldEngine({ ...baseCfg, terrainMode: "pockets_and_basins", n: 6 }, 101);
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2;
      teamPockets.configureAgent(i, {
        x: zones.stubbornBasin.x + Math.cos(ang) * 0.18,
        y: zones.stubbornBasin.y + Math.sin(ang) * 0.18,
        vx: 0,
        vy: 0,
        bx: 0.78,
        by: 0.0,
        sx: 0.78,
        sy: 0.0,
        sigma2: 0.18,
      });
    }
    teamPockets.reinitTrustFromState();
    for (let k = 0; k < 600; k++) teamPockets.step(0.02);
    const tpCx = teamPockets.agents.reduce((s, a) => s + a.x, 0) / 6;
    const tpCy = teamPockets.agents.reduce((s, a) => s + a.y, 0) / 6;
    const tpSample = teamPockets.sampleWorldAt(tpCx, tpCy);
    const tpAct = teamPockets.computeActualization(0.78, 0.0);

    console.log("[Probe 1d pockets_and_basins] 6-Team dropped on Stubborn Basin (+0.42, 0):", {
      finalCentroid: [Number(tpCx.toFixed(3)), Number(tpCy.toFixed(3))],
      localLam: Number(tpSample.lambda.toFixed(3)),
      depth: Number(tpAct.depth.toFixed(3)),
      alpha: Number(tpAct.meanAlphaOnFootprint.toFixed(3)),
      rWorld: Number(teamPockets.metrics.meanWorldResp.toFixed(3)),
      emp: Number(teamPockets.metrics.meanEmpowerment.toFixed(3)),
    });

    console.log("[Probe 1a pockets_and_basins] Solo Soft:", {
      pos: [Number(aSoft.x.toFixed(3)), Number(aSoft.y.toFixed(3))],
      localLam: Number(softSample.lambda.toFixed(3)),
      depth: Number(softAct.depth.toFixed(3)),
      alpha: Number(softAct.meanAlphaOnFootprint.toFixed(3)),
      netAct: Number(softAct.netActualization.toFixed(3)),
      fWorld: Number(aSoft.worldFreeEnergy.toFixed(4)),
      rWorld: Number(aSoft.worldResp.toFixed(3)),
      emp: Number(aSoft.empowerment.toFixed(3)),
      gate: Number(aSoft.gate.toFixed(3)),
      sigma2: Number(aSoft.sigma2.toFixed(3)),
    });
    console.log("[Probe 1a pockets_and_basins] Solo Stubborn:", {
      pos: [Number(aStub.x.toFixed(3)), Number(aStub.y.toFixed(3))],
      localLam: Number(stubSample.lambda.toFixed(3)),
      depth: Number(stubAct.depth.toFixed(3)),
      alpha: Number(stubAct.meanAlphaOnFootprint.toFixed(3)),
      netAct: Number(stubAct.netActualization.toFixed(3)),
      fWorld: Number(aStub.worldFreeEnergy.toFixed(4)),
      rWorld: Number(aStub.worldResp.toFixed(3)),
      emp: Number(aStub.empowerment.toFixed(3)),
      gate: Number(aStub.gate.toFixed(3)),
      sigma2: Number(aStub.sigma2.toFixed(3)),
    });
    console.log("[Probe 1 uniform] Solo(lam=0.25) vs Solo(lam=1.50) vs 6-Team(lam=1.50) vs 20-Crowd(lam=1.50):", {
      soloSoft: {
        depth: Number(uniSoftAct.depth.toFixed(3)),
        alpha: Number(uniSoftAct.meanAlphaOnFootprint.toFixed(3)),
        netAct: Number(uniSoftAct.netActualization.toFixed(3)),
        fWorld: Number(aUniSoft.worldFreeEnergy.toFixed(4)),
        rWorld: Number(aUniSoft.worldResp.toFixed(3)),
        rSoc: Number(aUniSoft.socialResp.toFixed(3)),
        emp: Number(aUniSoft.empowerment.toFixed(3)),
        gate: Number(aUniSoft.gate.toFixed(3)),
        sigma2: Number(aUniSoft.sigma2.toFixed(3)),
      },
      soloStub: {
        depth: Number(uniStubAct.depth.toFixed(3)),
        alpha: Number(uniStubAct.meanAlphaOnFootprint.toFixed(3)),
        netAct: Number(uniStubAct.netActualization.toFixed(3)),
        fWorld: Number(aUniStub.worldFreeEnergy.toFixed(4)),
        rWorld: Number(aUniStub.worldResp.toFixed(3)),
        rSoc: Number(aUniStub.socialResp.toFixed(3)),
        emp: Number(aUniStub.empowerment.toFixed(3)),
        gate: Number(aUniStub.gate.toFixed(3)),
        sigma2: Number(aUniStub.sigma2.toFixed(3)),
      },
      team6Stub: {
        depth: Number(teamAct.depth.toFixed(3)),
        scope: Number(teamAct.scope.toFixed(3)),
        alpha: Number(teamAct.meanAlphaOnFootprint.toFixed(3)),
        netAct: Number(teamAct.netActualization.toFixed(3)),
        fWorld: Number(teamStub.metrics.meanWorldFreeEnergy.toFixed(4)),
        rWorld: Number(teamStub.metrics.meanWorldResp.toFixed(3)),
        rSoc: Number(teamStub.metrics.meanSocialResp.toFixed(3)),
        emp: Number(teamStub.metrics.meanEmpowerment.toFixed(3)),
        gate: Number(teamStub.metrics.meanGate.toFixed(3)),
        geomExp: Number(teamStub.metrics.meanGeomExposure.toFixed(3)),
        minSig2: Number(teamStub.metrics.minSigma2.toFixed(3)),
      },
      crowd20Stub: {
        depth: Number(crowdAct.depth.toFixed(3)),
        scope: Number(crowdAct.scope.toFixed(3)),
        alpha: Number(crowdAct.meanAlphaOnFootprint.toFixed(3)),
        netAct: Number(crowdAct.netActualization.toFixed(3)),
        fWorld: Number(crowdStub.metrics.meanWorldFreeEnergy.toFixed(4)),
        rWorld: Number(crowdStub.metrics.meanWorldResp.toFixed(3)),
        rSoc: Number(crowdStub.metrics.meanSocialResp.toFixed(3)),
        emp: Number(crowdStub.metrics.meanEmpowerment.toFixed(3)),
        gate: Number(crowdStub.metrics.meanGate.toFixed(3)),
        geomExp: Number(crowdStub.metrics.meanGeomExposure.toFixed(3)),
      },
    });

    // Core physical assertions (including Gap B & Gap A fixes!):
    expect(uniSoftAct.depth).toBeGreaterThan(uniStubAct.depth + 0.15);
    expect(uniSoftAct.meanAlphaOnFootprint).toBeGreaterThan(uniStubAct.meanAlphaOnFootprint * 2.0);
    expect(aUniSoft.worldResp).toBeGreaterThan(aUniStub.worldResp * 1.5);
    expect(aUniSoft.empowerment).toBeGreaterThan(aUniStub.empowerment + 0.1);
    // 6-agent team achieves higher Depth, higher alpha, lower F_world, and higher total Empowerment than solo on stubborn basin
    expect(teamAct.depth).toBeGreaterThan(uniStubAct.depth + 0.12);
    expect(teamAct.meanAlphaOnFootprint).toBeGreaterThan(uniStubAct.meanAlphaOnFootprint * 1.8);
    expect(teamStub.metrics.meanWorldFreeEnergy).toBeLessThan(aUniStub.worldFreeEnergy);
    expect(teamStub.metrics.meanEmpowerment).toBeGreaterThan(aUniStub.empowerment + 0.1);
    // Gap B FIXED (Probe 1c): 20-crowd dilutes BOTH R_world and precision-normalized R_social -> lower empowerment!
    expect(crowdStub.metrics.meanWorldResp).toBeLessThan(teamStub.metrics.meanWorldResp * 0.75);
    expect(crowdStub.metrics.meanSocialResp).toBeLessThan(teamStub.metrics.meanSocialResp);
    expect(crowdStub.metrics.meanEmpowerment).toBeLessThan(teamStub.metrics.meanEmpowerment);
    // Gap A FIXED (Probe 1d): Solo agent migrates to soft pocket, while 6-team STAYS on stubborn basin!
    expect(aStub.x).toBeLessThan(-0.15);
    expect(stubSample.lambda).toBeLessThan(0.75);
    expect(tpCx).toBeGreaterThan(0.15);
    expect(tpSample.lambda).toBeGreaterThan(0.95);
  });

  it("Probe 2: Spontaneous Craft Collective & Drifting Grain Adaptation (Zero Rainbow Floor)", () => {
    const runDriftProbe = (driftSpeed: number, rigidDogma: boolean) => {
      const eng = new MutableWorldEngine(
        {
          n: 10,
          terrainMode: "uniform",
          lambdaBase: 1.0,
          envAmp: 0.3,
          envGrainMode: "uniform",
          envGrainAngle: 0.0,
          envDriftSpeed: 0.0,
          piWorld: 1.3,
          etaW: 1.38,
          sigmaSoc2: rigidDogma ? 0.008 : 2.0,
          piBms: rigidDogma ? 4.5 : 2.0,
          c0: rigidDogma ? 1.15 : 0.38,
          eOut: rigidDogma ? 0.35 : 0.06,
          piConformity: rigidDogma ? 5.5 : 0.25,
          piAuth: rigidDogma ? 0.45 : 1.3,
          piSelf: rigidDogma ? 0.95 : 0.12,
          priorLearnRate: rigidDogma ? 0.005 : 0.14,
          kRing: 1.8,
          gammaW: 4.6,
          wSoc: 2.6,
          kappaE: 14.0,
          ePref: rigidDogma ? 0.5 : 0.68,
          kappaG: 0.06,
          g0: 0.55,
          cruiseSpeed: 0.22,
          velAlign: 4.5,
        },
        202,
      );
      // Initialize both collectives cleanly formed on the conviction ring (+0.78, 0) aligned with t=0 grain
      for (let i = 0; i < eng.agents.length; i++) {
        const ang = i * 2.39996;
        const rad = 0.08 + 0.28 * Math.sqrt((i + 0.5) / eng.agents.length);
        eng.configureAgent(i, {
          x: Math.cos(ang) * rad,
          y: Math.sin(ang) * rad,
          bx: 0.78,
          by: 0.0,
          sx: 0.78,
          sy: 0.0,
          sigma2: 0.16,
        });
      }
      eng.reinitTrustFromState();
      // Warm up 4s at static initial grain so z_g and gates settle cleanly before drift starts
      for (let k = 0; k < 200; k++) eng.step(0.02);
      eng.t = 0;
      eng.params.envDriftSpeed = driftSpeed;

      const checkpoints: Array<{
        t: number;
        envAng: number;
        meanBAng: number;
        meanBMag: number;
        angErrDeg: number;
        depth: number;
        scope: number;
        netAct: number;
        meanGate: number;
        meanSig2: number;
        consensus: number;
      }> = [];

      const totalSteps = 1800; // 36s
      for (let k = 1; k <= totalSteps; k++) {
        eng.step(0.02);
        if (k % 450 === 0) {
          const meanBx = eng.agents.reduce((s, a) => s + a.bx, 0) / eng.agents.length;
          const meanBy = eng.agents.reduce((s, a) => s + a.by, 0) / eng.agents.length;
          const meanBAng = Math.atan2(meanBy, meanBx);
          const envAng = eng.params.envGrainAngle + eng.params.envDriftSpeed * eng.t;
          const act = eng.computeActualization(meanBx, meanBy);
          const meanSig2 = eng.agents.reduce((s, a) => s + a.sigma2, 0) / eng.agents.length;
          checkpoints.push({
            t: Number(eng.t.toFixed(1)),
            envAng: Number(envAng.toFixed(2)),
            meanBAng: Number(meanBAng.toFixed(2)),
            meanBMag: Number(Math.hypot(meanBx, meanBy).toFixed(3)),
            angErrDeg: Number(((wrapAngleDiff(meanBAng, envAng) * 180) / Math.PI).toFixed(1)),
            depth: Number(act.depth.toFixed(3)),
            scope: Number(act.scope.toFixed(3)),
            netAct: Number(act.netActualization.toFixed(3)),
            meanGate: Number(eng.metrics.meanGate.toFixed(3)),
            meanSig2: Number(meanSig2.toFixed(3)),
            consensus: Number(eng.metrics.globalConsensus.toFixed(3)),
          });
        }
      }
      return checkpoints;
    };

    const craftSlow = runDriftProbe(0.028, false); // ~1.01 rad (58 deg) drift over 36s
    const dogmaSlow = runDriftProbe(0.028, true);
    const craftFast = runDriftProbe(0.055, false); // ~1.98 rad (113 deg) fast drift (bandwidth probe)

    console.log("[Probe 2 Open Craft @ 0.028 rad/s]", craftSlow);
    console.log("[Probe 2 Rigid Dogma @ 0.028 rad/s]", dogmaSlow);
    console.log("[Probe 2 Open Craft @ 0.055 rad/s (bandwidth probe)]", craftFast);

    const finalCraft = craftSlow[craftSlow.length - 1];
    const finalDogma = dogmaSlow[dogmaSlow.length - 1];
    expect(finalCraft.meanBMag).toBeGreaterThan(0.6);
    expect(finalCraft.depth).toBeGreaterThan(0.55);
    expect(finalCraft.meanGate).toBeGreaterThan(0.8);
    expect(finalCraft.meanGate).toBeGreaterThan(finalDogma.meanGate + 0.15);
    expect(finalCraft.angErrDeg).toBeLessThan(40);
    expect(finalCraft.angErrDeg).toBeLessThan(finalDogma.angErrDeg - 10);
    expect(finalCraft.scope).toBeGreaterThan(finalDogma.scope * 1.5);
    expect(finalCraft.depth).toBeGreaterThan(finalDogma.depth);
  });

  it("Probe 3: Evangelical Outreach vs. Defensive Shunning (EXACT SAME EQUATION, ZERO Hardcoded Mode)", () => {
    const buildScenario = (
      outsiderType: "uncertain_credulous" | "certain_opposing",
      kappaEOverride = 16.0,
    ) => {
      const eng = new MutableWorldEngine(
        {
          n: 12,
          terrainMode: "uniform",
          lambdaBase: 1.5,
          envAmp: 0.3,
          envGrainMode: "uniform",
          envGrainAngle: Math.PI * 0.5, // Neutral orthogonal grain so neither cult (+0.78, 0) nor opposing outsiders (-0.78, 0) get grain bias
          envDriftSpeed: 0.0,
          piWorld: 0.55,
          etaW: 1.38,
          sigmaSoc2: 0.008,
          piBms: 4.5,
          c0: 1.05,
          eOut: 0.85,
          piConformity: 3.5,
          piAuth: 0.6,
          piSelf: 0.35,
          priorLearnRate: 0.02,
          kRing: 1.8,
          gammaW: 4.6,
          wSoc: 2.6,
          kappaE: kappaEOverride,
          ePref: 0.85,
          kappaG: 0.06,
          g0: 0.55,
          cruiseSpeed: 0.14,
          velAlign: 2.5,
          noiseX: 0.004,
          noiseB: 0.02,
        },
        303,
      );

      // 8 pre-formed high-certainty cult members (core + rim) centered at (-0.28, 0.0), belief (+0.78, 0)
      const cultPositions: Array<[number, number, number]> = [
        [-0.28, 0.0, 0.018],
        [-0.38, 0.08, 0.022],
        [-0.38, -0.08, 0.022],
        [-0.26, 0.14, 0.032],
        [-0.26, -0.14, 0.032],
        [-0.14, 0.12, 0.06], // rim believers facing outsiders
        [-0.14, -0.12, 0.06],
        [-0.12, 0.0, 0.055],
      ];
      for (let i = 0; i < 8; i++) {
        const [x, y, sig2] = cultPositions[i];
        eng.configureAgent(i, {
          x,
          y,
          vx: 0,
          vy: 0,
          bx: 0.78,
          by: 0.0,
          sx: 0.78,
          sy: 0.0,
          sigma2: sig2,
          sigmaSoc2: 0.008,
        });
      }

      // 4 outsiders placed nearby on the right at x = +0.26
      const outPositions: Array<[number, number]> = [
        [0.24, -0.22],
        [0.28, -0.07],
        [0.28, 0.07],
        [0.24, 0.22],
      ];
      for (let k = 0; k < 4; k++) {
        const id = 8 + k;
        const [x, y] = outPositions[k];
        if (outsiderType === "uncertain_credulous") {
          eng.configureAgent(id, {
            x,
            y,
            vx: 0,
            vy: 0,
            bx: -0.55,
            by: 0.55,
            sx: -0.55,
            sy: 0.55,
            sigma2: 0.75,
            sigmaSoc2: 0.02,
          });
        } else {
          eng.configureAgent(id, {
            x,
            y,
            vx: 0,
            vy: 0,
            bx: -0.78,
            by: 0.0,
            sx: -0.78,
            sy: 0.0,
            sigma2: 0.02,
            sigmaSoc2: 0.02,
          });
        }
      }
      eng.reinitTrustFromState();
      eng.updateGeometryAndFieldState();

      const measure = () => {
        const cultX = eng.agents.slice(0, 8).reduce((s, a) => s + a.x, 0) / 8;
        const cultY = eng.agents.slice(0, 8).reduce((s, a) => s + a.y, 0) / 8;
        const outX = eng.agents.slice(8, 12).reduce((s, a) => s + a.x, 0) / 4;
        const outY = eng.agents.slice(8, 12).reduce((s, a) => s + a.y, 0) / 4;
        const dist = Math.hypot(outX - cultX, outY - cultY);
        const rimX = eng.agents.slice(5, 8).reduce((s, a) => s + a.x, 0) / 3;
        const cultBx = eng.agents.slice(0, 8).reduce((s, a) => s + a.bx, 0) / 8;
        const cultBy = eng.agents.slice(0, 8).reduce((s, a) => s + a.by, 0) / 8;
        const beliefDist =
          eng.agents
            .slice(8, 12)
            .reduce((s, a) => s + Math.hypot(a.bx - cultBx, a.by - cultBy), 0) / 4;
        const act = eng.computeActualization(cultBx, cultBy);
        let wOutToRim = 0;
        let wRimToOut = 0;
        for (let r = 5; r < 8; r++) {
          for (let o = 8; o < 12; o++) {
            wOutToRim += eng.W[o * 12 + r];
            wRimToOut += eng.W[r * 12 + o];
          }
        }
        return {
          dist: Number(dist.toFixed(3)),
          rimX: Number(rimX.toFixed(3)),
          beliefDist: Number(beliefDist.toFixed(3)),
          scope: Number(act.scope.toFixed(3)),
          depth: Number(act.depth.toFixed(3)),
          wOutToRim: Number((wOutToRim / 12).toFixed(3)),
          wRimToOut: Number((wRimToOut / 12).toFixed(3)),
        };
      };

      const init = measure();
      // Keep certain_opposing outsiders confident via low piWorld or natural evolution; run 10s
      for (let s = 0; s < 500; s++) eng.step(0.02);
      const end = measure();
      return { init, end };
    };

    const outreach = buildScenario("uncertain_credulous", 16.0);
    const outreachNoAgency = buildScenario("uncertain_credulous", 0.0);
    const shunning = buildScenario("certain_opposing", 16.0);

    console.log("[Probe 3a Uncertain Credulous Outsiders (kappaE=16)]", outreach);
    console.log("[Probe 3a-ablation (kappaE=0)]", outreachNoAgency);
    console.log("[Probe 3b Certain Opposing Outsiders (kappaE=16)]", shunning);

    // (3a) Uncertain outsiders get approached & converted; Scope rises
    expect(outreach.end.beliefDist).toBeLessThan(0.35);
    expect(outreach.end.dist).toBeLessThan(outreach.init.dist);
    expect(outreach.end.scope).toBeGreaterThan(outreach.init.scope + 0.05);
    // (3b) Exact same equation flips to repulsion/shunning against certain opposing outsiders
    expect(shunning.end.dist).toBeGreaterThan(shunning.init.dist + 0.15);
    expect(shunning.end.beliefDist).toBeGreaterThan(1.1);
  });

  it("Probe 4: Purity vs. Actualization Trade-Off (Insulated Bunker Cult vs. Open Skeptical Craft Collective)", () => {
    const commonTerrain: Partial<MutableWorldParams> = {
      n: 16,
      terrainMode: "uniform",
      lambdaBase: 1.5,
      envAmp: 0.3,
      envGrainMode: "uniform",
      envGrainAngle: Math.PI * 0.65, // 117 deg off-axis headwind against initial (+0.78, 0)
      envDriftSpeed: 0.0,
      piWorld: 1.25,
      etaW: 1.38,
      gammaW: 4.6,
      wSoc: 2.6,
      kappaE: 14.0,
      kappaG: 0.06,
      g0: 0.55,
      noiseX: 0.008,
      noiseB: 0.04,
    };

    // Bunker Cult: credulous, high conformity, strong social cohesion, opposing grain dogma
    const bunker = new MutableWorldEngine(
      {
        ...commonTerrain,
        sigmaSoc2: 0.008,
        piBms: 5.5,
        c0: 1.25,
        eOut: 0.6,
        piConformity: 6.0,
        piAuth: 0.45,
        piSelf: 0.95,
        priorLearnRate: 0.005,
        kRing: 2.0,
        ePref: 0.48,
        cruiseSpeed: 0.18,
        velAlign: 3.5,
      },
      404,
    );
    // Open Craft Collective: skeptical, airy (c0=0.38), low conformity, adaptable anchor
    const craft = new MutableWorldEngine(
      {
        ...commonTerrain,
        sigmaSoc2: 2.0,
        piBms: 2.0,
        c0: 0.38,
        eOut: 0.08,
        piConformity: 0.25,
        piAuth: 1.3,
        piSelf: 0.12,
        priorLearnRate: 0.14,
        kRing: 1.4,
        ePref: 0.68,
        cruiseSpeed: 0.22,
        velAlign: 4.5,
      },
      404,
    );

    // Initialize BOTH identically near origin with belief (+0.78, 0) (headwind against 117 deg grain)
    for (const eng of [bunker, craft]) {
      for (let i = 0; i < 16; i++) {
        const ang = i * 2.39996;
        const rad = 0.06 + 0.26 * Math.sqrt((i + 0.5) / 16);
        eng.configureAgent(i, {
          x: Math.cos(ang) * rad,
          y: Math.sin(ang) * rad,
          vx: 0,
          vy: 0,
          bx: 0.78,
          by: 0.0,
          sx: 0.78,
          sy: 0.0,
          sigma2: 0.2,
        });
      }
      eng.reinitTrustFromState();
      eng.updateGeometryAndFieldState();
    }

    for (let k = 0; k < 1400; k++) {
      // 28s so open craft has time to adapt around the conviction ring
      bunker.step(0.02);
      craft.step(0.02);
    }

    const summarize = (eng: MutableWorldEngine) => {
      const meanBx = eng.agents.reduce((s, a) => s + a.bx, 0) / eng.agents.length;
      const meanBy = eng.agents.reduce((s, a) => s + a.by, 0) / eng.agents.length;
      const act = eng.computeActualization(meanBx, meanBy);
      const meanSig2 = eng.agents.reduce((s, a) => s + a.sigma2, 0) / eng.agents.length;
      const sorted = [...eng.agents].sort((a, b) => a.geomExposure - b.geomExposure);
      const coreGate = sorted.slice(0, 4).reduce((s, a) => s + a.gate, 0) / 4;
      const rimGate = sorted.slice(-4).reduce((s, a) => s + a.gate, 0) / 4;
      return {
        meanB: [Number(meanBx.toFixed(2)), Number(meanBy.toFixed(2))],
        minSigma2: Number(eng.metrics.minSigma2.toFixed(4)),
        meanSigma2: Number(meanSig2.toFixed(4)),
        meanGate: Number(eng.metrics.meanGate.toFixed(3)),
        coreGate: Number(coreGate.toFixed(3)),
        rimGate: Number(rimGate.toFixed(3)),
        meanGeomExp: Number(eng.metrics.meanGeomExposure.toFixed(3)),
        meanEffExp: Number(eng.metrics.meanEffExposure.toFixed(3)),
        hierAsym: Number(eng.metrics.hierarchyAsymmetry.toFixed(3)),
        depth: Number(act.depth.toFixed(3)),
        scope: Number(act.scope.toFixed(3)),
        netAct: Number(act.netActualization.toFixed(3)),
        alpha: Number(act.meanAlphaOnFootprint.toFixed(3)),
      };
    };

    const bunkerStats = summarize(bunker);
    const craftStats = summarize(craft);
    console.log("[Probe 4 Purity vs Actualization] Bunker Cult:", bunkerStats);
    console.log("[Probe 4 Purity vs Actualization] Open Craft :", craftStats);

    // Purity vs Actualization trade-off:
    // Bunker achieves higher subjective purity (lower meanSigma2, lower gate & exposure, strong hierarchy)
    // at the cost of much lower real-world Depth & Scope on z!
    expect(bunkerStats.minSigma2).toBeLessThanOrEqual(0.016);
    expect(bunkerStats.meanSigma2).toBeLessThan(craftStats.meanSigma2);
    expect(bunkerStats.meanGate).toBeLessThan(craftStats.meanGate - 0.15);
    expect(bunkerStats.meanEffExp).toBeLessThan(craftStats.meanEffExp * 0.75);
    expect(craftStats.depth).toBeGreaterThan(bunkerStats.depth + 0.15);
    expect(craftStats.scope).toBeGreaterThan(bunkerStats.scope * 2.0);
  });

  it("Probe 5: Territorial Competition & Border Cancellation (Red vs. Cyan on Shared Stubborn Basin)", () => {
    const runCompetition = (nRed: number, nCyan: number) => {
      const N = nRed + nCyan;
      const eng = new MutableWorldEngine(
        {
          n: N,
          terrainMode: "uniform",
          lambdaBase: 1.2,
          envAmp: 0.3,
          envGrainMode: "uniform",
          envGrainAngle: Math.PI * 0.5, // Orthogonal grain (0, +0.30) — neutral between Red (+0.78, 0) & Cyan (-0.78, 0)
          envDriftSpeed: 0.0,
          piWorld: 0.65,
          etaW: 1.38,
          sigmaSoc2: 2.0,
          piBms: 10.0,
          c0: 0.72,
          eOut: 0.95,
          piConformity: 0.45,
          piAuth: 1.25,
          piSelf: 0.55,
          priorLearnRate: 0.02,
          kRing: 1.8,
          gBinary: 1.2,
          gammaW: 4.6,
          wSoc: 2.6,
          kappaE: 14.0,
          ePref: 0.65,
          kappaG: 0.06,
          g0: 0.55,
          cruiseSpeed: 0.12,
          velAlign: 3.5,
          noiseX: 0.005,
          noiseB: 0.03,
        },
        505,
      );

      const redIds: number[] = [];
      const cyanIds: number[] = [];
      for (let i = 0; i < nRed; i++) {
        redIds.push(i);
        const ang = (i / Math.max(1, nRed)) * Math.PI * 2;
        eng.configureAgent(i, {
          x: -0.22 + Math.cos(ang) * 0.14,
          y: Math.sin(ang) * 0.18,
          vx: 0,
          vy: 0,
          bx: 0.78,
          by: 0.0,
          sx: 0.78,
          sy: 0.0,
          sigma2: 0.18,
        });
      }
      for (let j = 0; j < nCyan; j++) {
        const id = nRed + j;
        cyanIds.push(id);
        const ang = (j / Math.max(1, nCyan)) * Math.PI * 2;
        eng.configureAgent(id, {
          x: 0.22 + Math.cos(ang) * 0.14,
          y: Math.sin(ang) * 0.18,
          vx: 0,
          vy: 0,
          bx: -0.78,
          by: 0.0,
          sx: -0.78,
          sy: 0.0,
          sigma2: 0.18,
        });
      }
      eng.reinitTrustFromState();
      // Measure active border overlap early (t = 1.6s, while footprints overlap) AND long-run niche separation (t = 12s)
      for (let k = 0; k < 80; k++) eng.step(0.02);
      const earlyRedCx = redIds.reduce((s, id) => s + eng.agents[id].x, 0) / redIds.length;
      const earlyCyanCx = cyanIds.reduce((s, id) => s + eng.agents[id].x, 0) / cyanIds.length;
      const earlyRedWorld = eng.sampleWorldAt(earlyRedCx, 0);
      const earlyCyanWorld = eng.sampleWorldAt(earlyCyanCx, 0);
      const earlyBorderWorld = eng.sampleWorldAt(0.5 * (earlyRedCx + earlyCyanCx), 0);
      const earlySep = Math.abs(earlyCyanCx - earlyRedCx);

      for (let k = 80; k < 600; k++) eng.step(0.02);

      const redCx = redIds.reduce((s, id) => s + eng.agents[id].x, 0) / redIds.length;
      const redCy = redIds.reduce((s, id) => s + eng.agents[id].y, 0) / redIds.length;
      const cyanCx = cyanIds.reduce((s, id) => s + eng.agents[id].x, 0) / cyanIds.length;
      const cyanCy = cyanIds.reduce((s, id) => s + eng.agents[id].y, 0) / cyanIds.length;
      const midX = 0.5 * (redCx + cyanCx);
      const midY = 0.5 * (redCy + cyanCy);

      const redWorld = eng.sampleWorldAt(redCx, redCy);
      const cyanWorld = eng.sampleWorldAt(cyanCx, cyanCy);
      const borderWorld = eng.sampleWorldAt(midX, midY);

      const redAct = eng.computeActualization(0.78, 0.0, redIds);
      const cyanAct = eng.computeActualization(-0.78, 0.0, cyanIds);

      const inv2rs2 = 1 / (2 * eng.params.senseRadius * eng.params.senseRadius);
      let crossBond = 0;
      for (const r of redIds) {
        for (const c of cyanIds) {
          const ar = eng.agents[r];
          const ac = eng.agents[c];
          const K = Math.exp(-((ar.x - ac.x) ** 2 + (ar.y - ac.y) ** 2) * inv2rs2);
          crossBond += K * 0.5 * (eng.W[r * N + c] + eng.W[c * N + r]);
        }
      }
      crossBond /= redIds.length * cyanIds.length;

      // Also check border cancellation along x-axis cells near midpoint
      let borderZxAbs = 0;
      let borderN = 0;
      for (let g = 0; g < MW_GRID_CELLS; g++) {
        if (Math.abs(eng.gridCx[g] - midX) < 0.12 && Math.abs(eng.gridCy[g] - midY) < 0.25) {
          borderZxAbs += Math.abs(eng.gridZx[g]);
          borderN += 1;
        }
      }

      return {
        earlySep: Number(earlySep.toFixed(3)),
        earlyRedZx: Number(earlyRedWorld.zx.toFixed(3)),
        earlyCyanZx: Number(earlyCyanWorld.zx.toFixed(3)),
        earlyBorderZx: Number(earlyBorderWorld.zx.toFixed(3)),
        separation: Number(Math.hypot(redCx - cyanCx, redCy - cyanCy).toFixed(3)),
        crossBond: Number(crossBond.toFixed(4)),
        redZx: Number(redWorld.zx.toFixed(3)),
        cyanZx: Number(cyanWorld.zx.toFixed(3)),
        borderZx: Number(borderWorld.zx.toFixed(3)),
        borderMeanAbsZx: Number((borderN > 0 ? borderZxAbs / borderN : 0).toFixed(3)),
        redDepth: Number(redAct.depth.toFixed(3)),
        redScope: Number(redAct.scope.toFixed(3)),
        cyanDepth: Number(cyanAct.depth.toFixed(3)),
        cyanScope: Number(cyanAct.scope.toFixed(3)),
        clusterCount: eng.metrics.clusterCount,
      };
    };

    const sym = runCompetition(8, 8);
    const asym = runCompetition(10, 4);
    console.log("[Probe 5 Territorial Competition 8v8]", sym);
    console.log("[Probe 5 Territorial Competition 10v4]", asym);

    expect(sym.clusterCount).toBeGreaterThanOrEqual(2);
    expect(sym.crossBond).toBeLessThan(0.02);
    expect(sym.redZx).toBeGreaterThan(0.25);
    expect(sym.cyanZx).toBeLessThan(-0.25);
    expect(Math.abs(sym.earlyBorderZx)).toBeLessThan(0.35 * Math.min(Math.abs(sym.earlyRedZx), Math.abs(sym.earlyCyanZx)));
    expect(sym.borderMeanAbsZx).toBeLessThan(0.5 * Math.min(Math.abs(sym.redZx), Math.abs(sym.cyanZx)));
    expect(asym.redScope).toBeGreaterThan(asym.cyanScope);
  });

  it("Probe 6: Classic Regime Parity (Living Flock, Kalman Hierarchy, Mask -> Snap -> Excommunication) with ZERO suffRep/effC0/rainbow floor", () => {
    // (6a) Living Flock
    const flock = new MutableWorldEngine(
      {
        n: 24,
        piBms: 1.8,
        c0: 0.75,
        eOut: 0.05,
        sigmaSoc2: 2.2,
        piConformity: 0.3,
        piWorld: 0.35,
        terrainMode: "uniform",
        lambdaBase: 0.9,
        envGrainMode: "smooth_field",
        cruiseSpeed: 0.48,
        velAlign: 5.5,
      },
      42,
    );
    let flockSpeedSum = 0;
    let flockSamples = 0;
    for (let k = 0; k < 800; k++) {
      flock.step(0.02);
      if (k >= 650) {
        flockSpeedSum += flock.metrics.meanSpeed;
        flockSamples += 1;
      }
    }
    const flockAvgSpeed = flockSpeedSum / flockSamples;

    // (6b) Kalman Hierarchy (ZERO alpha knob, ZERO hierFreeze, ZERO suffRep)
    // Compare static world (where 24 agents partially paint over their rim) vs drifting world (envDriftSpeed=0.10 matching Level 1b ENV_OMEGA)
    const hierStatic = new MutableWorldEngine(
      {
        n: 24,
        piBms: 2.8,
        c0: 1.05,
        eOut: 0.12,
        sigmaSoc2: 0.008,
        igWeight: 1.0,
        piConformity: 4.5,
        piAuth: 0.55,
        piWorld: 1.55,
        terrainMode: "uniform",
        lambdaBase: 1.8,
        envGrainMode: "smooth_field",
        envDriftSpeed: 0.0,
        ePref: 0.45,
        cruiseSpeed: 0.44,
        velAlign: 3.5,
      },
      42,
    );
    const hier = new MutableWorldEngine(
      {
        n: 24,
        piBms: 2.8,
        c0: 1.05,
        eOut: 0.12,
        sigmaSoc2: 0.008,
        igWeight: 1.0,
        piConformity: 4.5,
        piAuth: 0.55,
        piWorld: 1.55,
        terrainMode: "uniform",
        lambdaBase: 1.8,
        envGrainMode: "smooth_field",
        envDriftSpeed: 0.1,
        ePref: 0.45,
        cruiseSpeed: 0.44,
        velAlign: 3.5,
      },
      42,
    );
    for (let k = 0; k < 900; k++) {
      hierStatic.step(0.02);
      hier.step(0.02);
    }

    // (6c) Mask -> Snap -> Excommunication
    const cult = new MutableWorldEngine(
      {
        n: 24,
        piBms: 1.8,
        c0: 1.08,
        eOut: 0.1,
        sigmaSoc2: 0.008,
        igWeight: 1.0,
        piConformity: 6.5,
        piAuth: 0.45,
        piWorld: 0.55,
        kRing: 2.4,
        terrainMode: "uniform",
        lambdaBase: 1.2,
        envGrainMode: "smooth_field",
        ePref: 0.45,
        cruiseSpeed: 0.4,
        velAlign: 3.5,
      },
      42,
    );
    for (let k = 0; k < 375; k++) cult.step(0.02);
    cult.params.piBms = 16.0;
    cult.params.eOut = 1.45;
    cult.params.c0 = 0.8;
    for (const a of cult.agents) a.c0 = 0.8;
    const rim = [...cult.agents].sort((a, b) => b.geomExposure - a.geomExposure)[0];
    const mag = Math.hypot(rim.bx, rim.by) + 1e-4;
    cult.params.patchActive = true;
    cult.params.patchRadius = 0.17;
    cult.params.patchStrength = 14.0;
    cult.params.patchBx = (-rim.bx / mag) * 0.95;
    cult.params.patchBy = (-rim.by / mag) * 0.95;

    let peakMask = 0;
    const rimTrace: Array<{ t: number; mask: number; inT: number; outT: number; sig2: number; distC: number }> = [];
    for (let k = 0; k < 575; k++) {
      if (cult.t < 12.0) {
        cult.params.patchX = rim.x;
        cult.params.patchY = rim.y;
      } else {
        cult.params.patchActive = false;
      }
      cult.step(0.02);
      if (rim.maskGap > peakMask) peakMask = rim.maskGap;
      if (k === 100 || k === 200 || k === 225 || k === 350 || k === 574) {
        const cx = cult.agents.reduce((s, a) => s + a.x, 0) / cult.agents.length;
        const cy = cult.agents.reduce((s, a) => s + a.y, 0) / cult.agents.length;
        rimTrace.push({
          t: Number(cult.t.toFixed(1)),
          mask: Number(rim.maskGap.toFixed(3)),
          inT: Number(rim.inTrust.toFixed(3)),
          outT: Number(rim.outTrust.toFixed(3)),
          sig2: Number(rim.sigma2.toFixed(3)),
          distC: Number(Math.hypot(rim.x - cx, rim.y - cy).toFixed(3)),
        });
      }
    }
    console.log("[Probe 6c rim trace]", rimTrace);

    console.log("[Probe 6a Living Flock]", {
      clusters: flock.metrics.clusterCount,
      avgSpeed: Number(flockAvgSpeed.toFixed(3)),
      alignment: Number(flock.metrics.flockAlignment.toFixed(3)),
      hierAsym: Number(flock.metrics.hierarchyAsymmetry.toFixed(3)),
      meanEmp: Number(flock.metrics.meanEmpowerment.toFixed(3)),
      meanGate: Number(flock.metrics.meanGate.toFixed(3)),
    });
    console.log("[Probe 6b Kalman Hierarchy (static z_env)]", {
      clusters: hierStatic.metrics.clusterCount,
      hierAsym: Number(hierStatic.metrics.hierarchyAsymmetry.toFixed(3)),
      shelterCorr: Number(hierStatic.metrics.shelterCertaintyCorr.toFixed(3)),
      leaderEmp: Number(hierStatic.metrics.leaderEmpowerment.toFixed(3)),
      followerEmp: Number(hierStatic.metrics.followerEmpowerment.toFixed(3)),
      meanSpeed: Number(hierStatic.metrics.meanSpeed.toFixed(3)),
      meanGate: Number(hierStatic.metrics.meanGate.toFixed(3)),
      minSig2: Number(hierStatic.metrics.minSigma2.toFixed(4)),
      maxSig2: Number(hierStatic.metrics.maxSigma2.toFixed(4)),
    });
    console.log("[Probe 6b Kalman Hierarchy (drifting z_env, omega=0.10)]", {
      clusters: hier.metrics.clusterCount,
      hierAsym: Number(hier.metrics.hierarchyAsymmetry.toFixed(3)),
      shelterCorr: Number(hier.metrics.shelterCertaintyCorr.toFixed(3)),
      leaderEmp: Number(hier.metrics.leaderEmpowerment.toFixed(3)),
      followerEmp: Number(hier.metrics.followerEmpowerment.toFixed(3)),
      meanSpeed: Number(hier.metrics.meanSpeed.toFixed(3)),
      meanGate: Number(hier.metrics.meanGate.toFixed(3)),
      minSig2: Number(hier.metrics.minSigma2.toFixed(4)),
      maxSig2: Number(hier.metrics.maxSigma2.toFixed(4)),
    });
    console.log("[Probe 6c Mask->Snap->Excommunication]", {
      peakMask: Number(peakMask.toFixed(3)),
      rimInTrust: Number(rim.inTrust.toFixed(4)),
      rimOutTrust: Number(rim.outTrust.toFixed(4)),
      isolatedCount: cult.metrics.isolatedCount,
    });

    expect(flock.metrics.clusterCount).toBe(1);
    expect(flockAvgSpeed).toBeGreaterThan(0.2);
    expect(flock.metrics.flockAlignment).toBeGreaterThan(0.85);
    expect(flock.metrics.hierarchyAsymmetry).toBeLessThan(0.05);

    expect(hier.metrics.clusterCount).toBe(1);
    expect(hier.metrics.hierarchyAsymmetry).toBeGreaterThan(0.24);
    expect(hier.metrics.shelterCertaintyCorr).toBeGreaterThan(0.85);
    expect(hier.metrics.leaderEmpowerment).toBeGreaterThan(hier.metrics.followerEmpowerment + 0.15);
    expect(hier.metrics.meanSpeed).toBeLessThan(flockAvgSpeed * 0.45);

    expect(peakMask).toBeGreaterThan(0.22);
    expect(rim.inTrust).toBeLessThan(0.08);
    expect(rim.outTrust).toBeLessThan(0.08);
    expect(cult.metrics.isolatedCount).toBeGreaterThanOrEqual(1);
  });

  it("Probe 6d/e/f: Full Level-1b Parity Closure (2D Plurality, Binary Tribes, Vitality Breakout with ZERO suffRep)", () => {
    // (6d) 2D Plurality
    const plur = new MutableWorldEngine(
      {
        n: 24,
        piBms: 14.0,
        c0: 0.36,
        eOut: 1.5,
        sigmaSoc2: 2.2,
        piConformity: 0.4,
        piAuth: 1.2,
        piWorld: 0.25,
        kRing: 2.6,
        gBinary: 0.0,
        terrainMode: "uniform",
        lambdaBase: 0.9,
        envGrainMode: "smooth_field",
        cruiseSpeed: 0.38,
        velAlign: 4.5,
      },
      42,
    );
    for (let k = 0; k < 800; k++) plur.step(0.02);
    console.log("[Probe 6d 2D Plurality]", {
      clusters: plur.metrics.clusterCount,
      dim: Number(plur.metrics.dimensionality.toFixed(3)),
      meanSpeed: Number(plur.metrics.meanSpeed.toFixed(3)),
      align: Number(plur.metrics.flockAlignment.toFixed(3)),
    });
    expect(plur.metrics.clusterCount).toBeGreaterThanOrEqual(3);
    expect(plur.metrics.dimensionality).toBeGreaterThan(0.15);
    expect(plur.metrics.meanSpeed).toBeGreaterThan(0.1);

    // (6e) Binary Tribes
    const tribes = new MutableWorldEngine(
      {
        n: 24,
        piBms: 14.0,
        c0: 0.58,
        eOut: 0.85,
        sigmaSoc2: 2.2,
        piConformity: 0.5,
        piAuth: 1.2,
        piWorld: 0.2,
        kRing: 1.4,
        gBinary: 2.2,
        terrainMode: "uniform",
        lambdaBase: 0.9,
        envGrainMode: "smooth_field",
        cruiseSpeed: 0.38,
        velAlign: 4.5,
      },
      42,
    );
    for (let k = 0; k < 800; k++) tribes.step(0.02);
    console.log("[Probe 6e Binary Tribes]", {
      clusters: tribes.metrics.clusterCount,
      dim: Number(tribes.metrics.dimensionality.toFixed(3)),
      meanSpeed: Number(tribes.metrics.meanSpeed.toFixed(3)),
      align: Number(tribes.metrics.flockAlignment.toFixed(3)),
    });
    expect(tribes.metrics.clusterCount).toBeGreaterThanOrEqual(2);
    expect(tribes.metrics.dimensionality).toBeLessThan(0.08);
    expect(tribes.metrics.flockAlignment).toBeGreaterThan(0.75);

    // (6f) Vitality Breakout / Rim Sorting (heterogeneous ePrefSpread inside hierarchical cult, ZERO suffRep!)
    const vit = new MutableWorldEngine(
      {
        n: 24,
        piBms: 3.5,
        c0: 1.05,
        eOut: 0.18,
        sigmaSoc2: 0.04,
        igWeight: 1.0,
        piConformity: 5.5,
        piAuth: 0.5,
        piWorld: 0.65,
        terrainMode: "uniform",
        lambdaBase: 1.5,
        envGrainMode: "smooth_field",
        ePref: 0.58,
        ePrefSpread: 0.34,
        kappaE: 18.0,
        cruiseSpeed: 0.36,
        velAlign: 3.5,
      },
      42,
    );
    for (let k = 0; k < 900; k++) vit.step(0.02);
    const highCur = vit.agents.filter((a) => a.ePref > 0.68);
    const lowCur = vit.agents.filter((a) => a.ePref < 0.45);
    const highExp = highCur.reduce((s, a) => s + a.geomExposure, 0) / highCur.length;
    const lowExp = lowCur.reduce((s, a) => s + a.geomExposure, 0) / lowCur.length;
    console.log("[Probe 6f Vitality Breakout]", {
      highCount: highCur.length,
      lowCount: lowCur.length,
      highGeomExp: Number(highExp.toFixed(3)),
      lowGeomExp: Number(lowExp.toFixed(3)),
      ratio: Number((highExp / Math.max(1e-4, lowExp)).toFixed(2)),
    });
    expect(highExp).toBeGreaterThan(0.45);
    expect(highExp).toBeGreaterThan(lowExp * 1.5);
  });

  it("Probe 7: Atlas Falsification Diagnostics (Tile 01 Cut-Communication & Tile 11 Mutual Othering)", () => {
    // (7a) Tile 01 Common-External-Driver Falsification: coupled team vs commCut=true (W_ij = 0)
    // Start 6 agents spread around the conviction ring on a neutral stubborn basin (lambda=1.20, envAmp=0.01)
    // so there is zero common external driver: coupled locks into consensus via W_ij and carves z_g,
    // while commCut=true stays spread around the ring with near-zero actualized depth.
    const runCoupling = (commCut: boolean) => {
      const eng = new MutableWorldEngine(
        {
          n: 6,
          terrainMode: "uniform",
          lambdaBase: 1.2,
          envAmp: 0.01,
          envGrainMode: "uniform",
          envGrainAngle: 0.0,
          piWorld: 0.55,
          etaW: 1.38,
          sigmaSoc2: 1.6,
          piBms: 6.0,
          c0: 1.6,
          eOut: 0.15,
          piConformity: 0.4,
          piAuth: 1.2,
          piSelf: 0.25,
          priorLearnRate: 0.14,
          kRing: 2.8,
          gammaW: 4.6,
          wSoc: 2.6,
          kappaE: 14.0,
          ePref: 0.62,
          kappaG: 0.06,
          cruiseSpeed: 0.1,
          commCut,
        },
        707,
      );
      const bAngles = [0.0, 0.7, 1.4, 2.3, 3.6, 5.0]; // Wide spread around the full 2*pi conviction ring
      for (let i = 0; i < 6; i++) {
        const ang = (i / 6) * Math.PI * 2;
        const bAng = bAngles[i];
        eng.configureAgent(i, {
          x: Math.cos(ang) * 0.2,
          y: Math.sin(ang) * 0.2,
          vx: 0,
          vy: 0,
          bx: Math.cos(bAng) * 0.78,
          by: Math.sin(bAng) * 0.78,
          sx: Math.cos(bAng) * 0.78,
          sy: Math.sin(bAng) * 0.78,
          sigma2: 0.28,
        });
      }
      eng.reinitTrustFromState();
      for (let k = 0; k < 600; k++) eng.step(0.02);
      const meanBx = eng.agents.reduce((s, a) => s + a.bx, 0) / 6;
      const meanBy = eng.agents.reduce((s, a) => s + a.by, 0) / 6;
      const act = eng.computeActualization(meanBx, meanBy);
      return {
        depth: Number(act.depth.toFixed(3)),
        netAct: Number(act.netActualization.toFixed(3)),
        consensus: Number(eng.metrics.globalConsensus.toFixed(3)),
      };
    };

    const coupled = runCoupling(false);
    const severed = runCoupling(true);
    console.log("[Probe 7a Cut-Communication Falsification]", { coupled, severed });
    expect(coupled.consensus).toBeGreaterThan(severed.consensus + 0.35);
    expect(coupled.depth).toBeGreaterThan(severed.depth + 0.15);
    expect(coupled.netAct).toBeGreaterThan(severed.netAct);

    // (7b) Tile 11 Mutual-Othering Diagnostic on competing 8v8 collectives
    const comp = new MutableWorldEngine(
      {
        n: 16,
        terrainMode: "uniform",
        lambdaBase: 1.2,
        envAmp: 0.3,
        envGrainMode: "uniform",
        envGrainAngle: Math.PI * 0.5,
        piWorld: 0.65,
        etaW: 1.38,
        sigmaSoc2: 2.0,
        piBms: 10.0,
        c0: 2.0,
        eOut: 1.25,
        piConformity: 0.45,
        piAuth: 1.25,
        piSelf: 0.55,
        kRing: 1.8,
        gBinary: 1.2,
        gammaW: 4.6,
        wSoc: 2.6,
        kappaE: 14.0,
        ePref: 0.65,
        kappaG: 0.06,
        cruiseSpeed: 0.12,
        velAlign: 3.5,
      },
      505,
    );
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * Math.PI * 2;
      comp.configureAgent(i, {
        x: -0.22 + Math.cos(ang) * 0.14,
        y: Math.sin(ang) * 0.18,
        vx: 0,
        vy: 0,
        bx: 0.78,
        by: 0.0,
        sx: 0.78,
        sy: 0.0,
        sigma2: 0.18,
      });
    }
    for (let j = 0; j < 8; j++) {
      const ang = (j / 8) * Math.PI * 2;
      comp.configureAgent(8 + j, {
        x: 0.22 + Math.cos(ang) * 0.14,
        y: Math.sin(ang) * 0.18,
        vx: 0,
        vy: 0,
        bx: -0.78,
        by: 0.0,
        sx: -0.78,
        sy: 0.0,
        sigma2: 0.18,
      });
    }
    comp.reinitTrustFromState();
    for (let k = 0; k < 400; k++) comp.step(0.02);
    const mo = comp.computeMutualOthering();
    console.log("[Probe 7b Mutual Othering]", mo);
    expect(mo.meanWithinTrust).toBeGreaterThan(0.7);
    expect(mo.meanCrossTrust).toBeLessThan(0.05);
    expect(mo.mutualOtheringIndex).toBeGreaterThan(0.9);
  });
});
