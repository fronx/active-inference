import { describe, expect, it } from "vitest";
import {
  ALL_PHENOMENON_IDS,
  ALL_PROVENANCE_TIERS,
  HISTORICAL_MILESTONES,
  LEVEL_1C_LOO_MATRIX,
  LEVEL_1C_PASS0_PROBES,
  LEVEL_1C_PASS1_PROBES,
  checkStrokeRatchet,
  scoreMilestone,
  type CanonicalCheckId,
  type FormulaTerm,
  type MilestoneEntry,
} from "./formulaLedger";
import { Level1cModel, type Level1cParams } from "../models/level1cModel";

interface CheckOutcome {
  passed: boolean;
  detail: string;
}

const CANONICAL_CHECKS: readonly CanonicalCheckId[] = [
  "living_flock",
  "plurality_2d",
  "binary_tribes",
  "hierarchy_insulation",
  "mask_snap_excomm",
  "vitality_breakout",
] as const;

interface AblationSpec {
  id: string;
  label: string;
  patch: Partial<Level1cParams>;
}

const ABLATIONS: readonly AblationSpec[] = [
  { id: "igWeight", label: "KL(W || IG_2D) = 0", patch: { igWeight: 0 } },
  { id: "eOut", label: "Welsch E_out = 0", patch: { eOut: 0 } },
  { id: "velAlign", label: "Vel Alignment = 0", patch: { velAlign: 0 } },
  { id: "piConformity", label: "Conformity Pi_c = 0", patch: { piConformity: 0 } },
  { id: "kRing", label: "Conviction Ring k_ring = 0", patch: { kRing: 0 } },
  { id: "gBinary", label: "Binary Prior g_bin = 0", patch: { gBinary: 0 } },
  { id: "kappaE", label: "Agency Deficit κ_E = 0", patch: { kappaE: 0 } },
];

const BASE_LEVEL1C_CHECK_PARAMS: Partial<Level1cParams> = {
  nAgents: 24,
  presetLayout: "default",
  senseRadius: 0.36,
  bodyRadius: 0.145,
  arenaRadius: 0.92,
  piBms: 2.0,
  c0: 0.65,
  eOut: 0.08,
  sigmaSoc2: 1.8,
  igWeight: 1.0,
  piConformity: 0.5,
  piAuth: 1.2,
  piSelf: 0.42,
  priorLearnRate: 0.04,
  kRing: 1.6,
  gBinary: 0.0,
  piWorld: 0.55,
  worldRadius: 0.22,
  etaW: 1.38,
  terrainMode: "uniform",
  lambdaBase: 0.85,
  lambdaLow: 0.28,
  lambdaHigh: 1.4,
  envAmp: 0.3,
  envGrainMode: "smooth_field",
  envGrainAngle: 0.4,
  envDriftSpeed: 0.0,
  gammaW: 4.6,
  wSoc: 2.6,
  kappaE: 14.0,
  ePref: 0.51,
  ePrefSpread: 0.0,
  kappaG: 0.07,
  g0: 0.55,
  kappaQ: 2.5,
  cruiseSpeed: 0.48,
  velAlign: 4.5,
  mobilityX: 0.55,
  noiseX: 0.015,
  noiseB: 0.14,
  commCut: false,
};

interface Level1cMetricsSnapshot {
  meanSpeed: number;
  flockAlignment: number;
  localCoherence: number;
  globalConsensus: number;
  dimensionality: number;
  clusterCount: number;
  isolatedCount: number;
  hierarchyAsymmetry: number;
  shelterCertaintyCorr: number;
  leaderEmpowerment: number;
  followerEmpowerment: number;
  meanAgreeDist: number;
  meanDisagreeDist: number;
  nearTrustAmbiguity: number;
  nearCrispTrustFrac: number;
  nearInTrust: number;
  nearOutTrust: number;
  inTrust: Float64Array;
  outTrust: Float64Array;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function computeLevel1cMetrics(model: Level1cModel): Level1cMetricsSnapshot {
  const agents = model.state.agents;
  const N = agents.length;
  const P = model.state.params;
  const W = model.state.channel!.weights;
  const inv2rs2 = 1 / (2 * P.senseRadius * P.senseRadius);

  let sumSp = 0;
  let meanBx = 0;
  let meanBy = 0;
  const KW = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    const a = agents[i]!;
    sumSp += Math.hypot(a.vx, a.vy);
    meanBx += a.bx;
    meanBy += a.by;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const b = agents[j]!;
      const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
      KW[i * N + j] = Math.exp(-d2 * inv2rs2) * W[i * N + j]!;
    }
  }
  meanBx /= N;
  meanBy /= N;

  let asymSum = 0;
  let activePairs = 0;
  let cohSum = 0;
  let cohW = 0;
  let alignSum = 0;
  let alignW = 0;
  let agreeD = 0;
  let agreeN = 0;
  let disD = 0;
  let disN = 0;
  let ambSum = 0;
  let nearCount = 0;
  let crispCount = 0;
  let nearInSum = 0;
  let nearInCount = 0;
  let nearOutSum = 0;
  let nearOutCount = 0;
  const inTrust = new Float64Array(N);
  const outTrust = new Float64Array(N);

  for (let i = 0; i < N; i++) {
    const a = agents[i]!;
    let inS = 0;
    let outS = 0;
    let kS = 0;
    const spI = Math.hypot(a.vx, a.vy);
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const b = agents[j]!;
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const K = Math.exp(-(d * d) * inv2rs2);
      const bDist = Math.hypot(a.bx - b.bx, a.by - b.by);
      if (K > 0.15) {
        kS += K;
        outS += KW[i * N + j]!;
        inS += KW[j * N + i]!;
        const w = W[i * N + j]!;
        ambSum += w * (1 - w);
        nearCount += 1;
        if (w < 0.15 || w > 0.85) crispCount += 1;
        if (bDist < 0.45) {
          nearInSum += w;
          nearInCount += 1;
        } else if (bDist > 0.9) {
          nearOutSum += w;
          nearOutCount += 1;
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
        if (K > 0.2) {
          asymSum += Math.abs(W[i * N + j]! - W[j * N + i]!);
          activePairs += 1;
          const bond = 0.5 * (KW[i * N + j]! + KW[j * N + i]!);
          if (bond > 0.1) {
            cohSum += bond * Math.exp(-0.5 * bDist * bDist);
            cohW += bond;
            const spJ = Math.hypot(b.vx, b.vy);
            if (spI > 0.03 && spJ > 0.03) {
              const cosV = (a.vx * b.vx + a.vy * b.vy) / (spI * spJ);
              alignSum += bond * cosV;
              alignW += bond;
            }
          }
        }
      }
    }
    outTrust[i] = kS > 0.05 ? outS / kS : 0;
    inTrust[i] = kS > 0.05 ? inS / kS : 0;
  }

  let varB = 0;
  let covXX = 0;
  let covXY = 0;
  let covYY = 0;
  for (let i = 0; i < N; i++) {
    const dx = agents[i]!.bx - meanBx;
    const dy = agents[i]!.by - meanBy;
    varB += dx * dx + dy * dy;
    covXX += dx * dx;
    covXY += dx * dy;
    covYY += dy * dy;
  }
  varB /= N;
  covXX /= N;
  covXY /= N;
  covYY /= N;
  const globalConsensus = Math.exp(-1.2 * varB);
  const tr = covXX + covYY;
  const disc = Math.sqrt(Math.max(0, (covXX - covYY) ** 2 + 4 * covXY * covXY));
  const lam1 = 0.5 * (tr + disc);
  const lam2 = 0.5 * Math.max(0, tr - disc);
  const dimensionality = lam1 > 0.03 ? clamp01(lam2 / lam1) : 0;

  // Directed PageRank authority on KW
  const pr = new Float64Array(N).fill(1 / N);
  const tmp = new Float64Array(N);
  for (let it = 0; it < 15; it++) {
    tmp.fill(0.15 / N);
    for (let i = 0; i < N; i++) {
      let rSum = 0;
      for (let j = 0; j < N; j++) if (i !== j) rSum += KW[i * N + j]!;
      if (rSum > 1e-5) {
        const s = (0.85 * pr[i]!) / rSum;
        for (let j = 0; j < N; j++) if (i !== j) tmp[j] = tmp[j]! + s * KW[i * N + j]!;
      } else {
        const s = (0.85 * pr[i]!) / N;
        for (let j = 0; j < N; j++) tmp[j] = tmp[j]! + s;
      }
    }
    pr.set(tmp);
  }

  let giniNum = 0;
  let sumAuth = 0;
  for (let i = 0; i < N; i++) {
    sumAuth += pr[i]!;
    for (let j = 0; j < N; j++) giniNum += Math.abs(pr[i]! - pr[j]!);
  }
  const authorityGini = clamp01(giniNum / (2 * N * Math.max(1e-5, sumAuth)));
  const meanAsym = asymSum / Math.max(1, activePairs);
  const hierarchyAsymmetry = clamp01(
    meanAsym * 2.2 + clamp01(meanAsym / 0.06) * authorityGini * 0.8,
  );

  const byAuth = agents
    .map((a, idx) => ({ emp: a.empowerment, auth: pr[idx]! }))
    .sort((a, b) => b.auth - a.auth);
  const topK = Math.min(3, N);
  const leaderEmpowerment = byAuth.slice(0, topK).reduce((s, x) => s + x.emp, 0) / topK;
  const botStart = Math.floor(N / 2);
  const followerEmpowerment =
    byAuth.slice(botStart).reduce((s, x) => s + x.emp, 0) / Math.max(1, N - botStart);

  // Clusters
  const vis = new Uint8Array(N);
  let clusterCount = 0;
  let isolatedCount = 0;
  for (let i = 0; i < N; i++) {
    if (vis[i]) continue;
    const q = [i];
    vis[i] = 1;
    let compSize = 0;
    while (q.length > 0) {
      const u = q.pop()!;
      compSize += 1;
      for (let v = 0; v < N; v++) {
        if (vis[v] || u === v) continue;
        if (0.5 * (KW[u * N + v]! + KW[v * N + u]!) > 0.22) {
          vis[v] = 1;
          q.push(v);
        }
      }
    }
    if (compSize >= 2) clusterCount += 1;
    else isolatedCount += 1;
  }

  // Shelter-certainty correlation (pure geometric shelter 1 - e_geom vs 1 / sigma2)
  let meanSh = 0;
  let meanCe = 0;
  for (let i = 0; i < N; i++) {
    meanSh += 1 - agents[i]!.geomExposure;
    meanCe += 1 / agents[i]!.sigma2;
  }
  meanSh /= N;
  meanCe /= N;
  let num = 0;
  let denS = 0;
  let denC = 0;
  for (let i = 0; i < N; i++) {
    const ds = 1 - agents[i]!.geomExposure - meanSh;
    const dc = 1 / agents[i]!.sigma2 - meanCe;
    num += ds * dc;
    denS += ds * ds;
    denC += dc * dc;
  }
  const shelterCertaintyCorr = denS > 1e-8 && denC > 1e-8 ? num / Math.sqrt(denS * denC) : 0;

  return {
    meanSpeed: sumSp / N,
    flockAlignment: alignW > 0.05 ? alignSum / alignW : 0,
    localCoherence: cohW > 0.05 ? cohSum / cohW : 0,
    globalConsensus,
    dimensionality,
    clusterCount,
    isolatedCount,
    hierarchyAsymmetry,
    shelterCertaintyCorr,
    leaderEmpowerment,
    followerEmpowerment,
    meanAgreeDist: agreeN > 0 ? agreeD / agreeN : 0,
    meanDisagreeDist: disN > 0 ? disD / disN : 0,
    nearTrustAmbiguity: nearCount > 0 ? ambSum / nearCount : 0,
    nearCrispTrustFrac: nearCount > 0 ? crispCount / nearCount : 0,
    nearInTrust: nearInCount > 0 ? nearInSum / nearInCount : 0,
    nearOutTrust: nearOutCount > 0 ? nearOutSum / nearOutCount : 0,
    inTrust,
    outTrust,
  };
}

function runCanonicalCheck(
  checkId: CanonicalCheckId,
  ablation: Partial<Level1cParams> = {},
): CheckOutcome {
  if (checkId === "living_flock") {
    const model = new Level1cModel(
      {
        ...BASE_LEVEL1C_CHECK_PARAMS,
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
        ...ablation,
      },
      42,
    );
    let spSum = 0;
    let spN = 0;
    let alnSum = 0;
    let alnN = 0;
    for (let k = 0; k < 380; k++) {
      model.step(0.025);
      if (k >= 240) {
        const sp =
          model.state.agents.reduce((s, a) => s + Math.hypot(a.vx, a.vy), 0) /
          model.state.agents.length;
        spSum += sp;
        spN += 1;
        if (k % 10 === 0) {
          alnSum += computeLevel1cMetrics(model).flockAlignment;
          alnN += 1;
        }
      }
    }
    const avgSp = spSum / spN;
    const avgAln = alnSum / alnN;
    const m = computeLevel1cMetrics(model);
    const passed =
      m.clusterCount === 1 &&
      avgSp > 0.18 &&
      avgAln > 0.85 &&
      m.hierarchyAsymmetry < 0.08;
    return {
      passed,
      detail: `c=${m.clusterCount} sp=${avgSp.toFixed(2)} aln=${avgAln.toFixed(2)} hier=${m.hierarchyAsymmetry.toFixed(2)}`,
    };
  }

  if (checkId === "plurality_2d") {
    // Uniform neutral grain so 2D plurality + spatial segregation must emerge socially (BMS + Welsch E_out)
    const model = new Level1cModel(
      {
        ...BASE_LEVEL1C_CHECK_PARAMS,
        piBms: 14.0,
        c0: 0.36,
        eOut: 1.5,
        sigmaSoc2: 2.2,
        piConformity: 0.4,
        piAuth: 1.2,
        piWorld: 0.1,
        kRing: 2.6,
        gBinary: 0.0,
        terrainMode: "uniform",
        lambdaBase: 0.9,
        envGrainMode: "uniform",
        envAmp: 0.08,
        cruiseSpeed: 0.38,
        velAlign: 4.5,
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 400; k++) model.step(0.025);
    const m = computeLevel1cMetrics(model);
    const meanBMag =
      model.state.agents.reduce((s, a) => s + Math.hypot(a.bx, a.by), 0) /
      model.state.agents.length;
    const passed =
      m.clusterCount >= 3 &&
      m.dimensionality > 0.14 &&
      m.localCoherence > 0.75 &&
      m.globalConsensus < 0.8 &&
      meanBMag > 0.45 &&
      m.meanDisagreeDist > m.meanAgreeDist + 0.65;
    return {
      passed,
      detail: `c=${m.clusterCount} dim=${m.dimensionality.toFixed(2)} coh=${m.localCoherence.toFixed(2)} |b|=${meanBMag.toFixed(2)} sep=${(m.meanDisagreeDist - m.meanAgreeDist).toFixed(2)}`,
    };
  }

  if (checkId === "binary_tribes") {
    // Rotationally invariant Us-vs-Everyone-Else sectarian polarization across 3+ 2D tribes
    const model = new Level1cModel(
      {
        ...BASE_LEVEL1C_CHECK_PARAMS,
        piBms: 14.0,
        c0: 0.78,
        eOut: 1.2,
        sigmaSoc2: 2.2,
        piConformity: 0.5,
        piAuth: 1.2,
        piWorld: 0.08,
        kRing: 1.4,
        gBinary: 2.2,
        terrainMode: "uniform",
        lambdaBase: 0.9,
        envGrainMode: "uniform",
        envAmp: 0.08,
        cruiseSpeed: 0.38,
        velAlign: 4.5,
        ...ablation,
      },
      42,
    );
    let alnSum = 0;
    let alnN = 0;
    for (let k = 0; k < 400; k++) {
      model.step(0.025);
      if (k >= 280 && k % 10 === 0) {
        alnSum += computeLevel1cMetrics(model).flockAlignment;
        alnN += 1;
      }
    }
    const avgAln = alnSum / alnN;
    const m = computeLevel1cMetrics(model);
    const trustGap = m.nearInTrust - m.nearOutTrust;
    const passed =
      m.clusterCount >= 2 &&
      m.dimensionality > 0.14 &&
      m.globalConsensus < 0.8 &&
      m.nearTrustAmbiguity < 0.14 &&
      m.nearCrispTrustFrac > 0.45 &&
      trustGap > 0.55 &&
      m.meanDisagreeDist > m.meanAgreeDist + 0.44 &&
      avgAln > 0.6;
    return {
      passed,
      detail: `c=${m.clusterCount} dim=${m.dimensionality.toFixed(2)} cons=${m.globalConsensus.toFixed(2)} amb=${m.nearTrustAmbiguity.toFixed(3)} crisp=${m.nearCrispTrustFrac.toFixed(2)} gap=${trustGap.toFixed(2)} sep=${(m.meanDisagreeDist - m.meanAgreeDist).toFixed(2)} aln=${avgAln.toFixed(2)}`,
    };
  }

  if (checkId === "hierarchy_insulation") {
    const model = new Level1cModel(
      {
        ...BASE_LEVEL1C_CHECK_PARAMS,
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
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 440; k++) model.step(0.025);
    const m = computeLevel1cMetrics(model);
    const passed =
      m.clusterCount === 1 &&
      m.hierarchyAsymmetry > 0.24 &&
      m.shelterCertaintyCorr > 0.8 &&
      m.leaderEmpowerment > m.followerEmpowerment + 0.12 &&
      m.meanSpeed < 0.14;
    return {
      passed,
      detail: `c=${m.clusterCount} hier=${m.hierarchyAsymmetry.toFixed(2)} shCorr=${m.shelterCertaintyCorr.toFixed(2)} emp=${m.leaderEmpowerment.toFixed(2)}/${m.followerEmpowerment.toFixed(2)} sp=${m.meanSpeed.toFixed(3)}`,
    };
  }

  if (checkId === "mask_snap_excomm") {
    const model = new Level1cModel(
      {
        ...BASE_LEVEL1C_CHECK_PARAMS,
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
        ...ablation,
      },
      42,
    );
    for (let k = 0; k < 220; k++) model.step(0.025);
    const rim = [...model.state.agents].sort((a, b) => b.geomExposure - a.geomExposure)[0]!;
    const others = model.state.agents.filter((a) => a.id !== rim.id);
    const gSx = others.reduce((s, a) => s + a.sx, 0) / others.length;
    const gSy = others.reduce((s, a) => s + a.sy, 0) / others.length;
    const gMag = Math.hypot(gSx, gSy) + 1e-4;
    const ux = gSx / gMag;
    const uy = gSy / gMag;

    // Phase 2a: Sustained moderate dissonance inside group -> separates true conformity PIMO mask from impulse lag
    model.setParamsInPlace({
      patchActive: true,
      patchRadius: 0.17,
      patchStrength: 5.5,
      patchBx: -ux * 0.95,
      patchBy: -uy * 0.95,
    });
    let sustainedMaskSum = 0;
    let sustainedMaskN = 0;
    for (let k = 0; k < 80; k++) {
      model.state.params = { ...model.state.params, patchX: rim.x, patchY: rim.y };
      model.step(0.025);
      if (k >= 40) {
        sustainedMaskSum += rim.maskGap;
        sustainedMaskN += 1;
      }
    }
    const sustainedMask = sustainedMaskSum / sustainedMaskN;

    // Phase 2b: Sharpen intolerance -> Mask Snap -> Permanent Excommunication after patch turns OFF
    model.setParamsInPlace({
      piBms: 16.0,
      eOut: ablation.eOut !== undefined ? ablation.eOut : 1.45,
      c0: 0.8,
      patchStrength: 14.0,
    });
    let peakMask = sustainedMask;
    for (let k = 0; k < 170; k++) {
      if (k < 76) {
        model.state.params = { ...model.state.params, patchX: rim.x, patchY: rim.y };
      } else if (model.state.params.patchActive) {
        model.state.params = { ...model.state.params, patchActive: false };
      }
      model.step(0.025);
      if (rim.maskGap > peakMask) peakMask = rim.maskGap;
    }

    const m = computeLevel1cMetrics(model);
    const cx = others.reduce((s, a) => s + a.x, 0) / others.length;
    const cy = others.reduce((s, a) => s + a.y, 0) / others.length;
    const rimDist = Math.hypot(rim.x - cx, rim.y - cy);
    const rimIn = m.inTrust[rim.id]!;
    const rimOut = m.outTrust[rim.id]!;
    const passed =
      sustainedMask > 0.22 &&
      rimIn < 0.08 &&
      rimOut < 0.08 &&
      m.isolatedCount >= 1 &&
      rimDist > 0.65;
    return {
      passed,
      detail: `sustMask=${sustainedMask.toFixed(2)} peak=${peakMask.toFixed(2)} inW=${rimIn.toFixed(2)} outW=${rimOut.toFixed(2)} iso=${m.isolatedCount} dRim=${rimDist.toFixed(2)}`,
    };
  }

  // vitality_breakout: Interleave high/low ePref across initial radius (zero initial exposure bias!),
  // proving genuine agency-driven rim breakout via kappaE + differentiable 8-ray occlusion (zero suffRep graft!)
  const model = new Level1cModel(
    {
      ...BASE_LEVEL1C_CHECK_PARAMS,
      piBms: 3.5,
      c0: 0.85,
      eOut: 0.18,
      sigmaSoc2: 0.12,
      igWeight: 1.0,
      piConformity: 3.5,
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
      ...ablation,
    },
    42,
  );
  const byRadius = [...model.state.agents].sort(
    (a, b) => Math.hypot(a.x, a.y) - Math.hypot(b.x, b.y),
  );
  byRadius.forEach((a, idx) => {
    model.configureAgent(a.id, { ePref: idx % 2 === 0 ? 0.88 : 0.28 });
  });
  model.updateGeometryAndFieldState();

  for (let k = 0; k < 400; k++) model.step(0.025);
  const highAgents = model.state.agents.filter((a) => a.ePref > 0.6);
  const lowAgents = model.state.agents.filter((a) => a.ePref < 0.4);
  const highExp = highAgents.reduce((s, a) => s + a.geomExposure, 0) / highAgents.length;
  const lowExp = lowAgents.reduce((s, a) => s + a.geomExposure, 0) / lowAgents.length;
  const highEff = highAgents.reduce((s, a) => s + a.effExposure, 0) / highAgents.length;
  const lowEff = lowAgents.reduce((s, a) => s + a.effExposure, 0) / lowAgents.length;
  const passed = highExp > 0.4 && highExp > lowExp * 1.5 && highEff > lowEff * 2.0;
  return {
    passed,
    detail: `hiExp=${highExp.toFixed(2)} loExp=${lowExp.toFixed(2)} ratio=${(highExp / Math.max(0.01, lowExp)).toFixed(2)}x hiEff=${highEff.toFixed(2)} loEff=${lowEff.toFixed(2)}`,
  };
}

function makeTerm(overrides: Partial<FormulaTerm> = {}): FormulaTerm {
  return {
    id: "t_default",
    label: "Default Term",
    symbol: "0.5 * Pi * ||b - y||^2",
    tier: "T0_PURE_VFE",
    dof: 0,
    exactGrad: true,
    codeRef: "synthetic.ts:1",
    notes: "synthetic test term",
    phenomena: ["living_flock"],
    ...overrides,
  };
}

function makeMilestone(overrides: Partial<MilestoneEntry> = {}): MilestoneEntry {
  return {
    id: "m_default",
    label: "Synthetic Milestone",
    engineFile: "synthetic.ts",
    phase: "BASELINE",
    maxGradErr: 1e-9,
    verifiedPhenomena: ["living_flock"],
    terms: [makeTerm()],
    ...overrides,
  };
}

describe("Formula Ledger Schema & Historical Consistency Ratchet", () => {
  it("All historical milestones have valid schema, non-empty terms, valid tiers/phenomena, and dof >= 0", () => {
    const validTiers = new Set<string>(ALL_PROVENANCE_TIERS);
    const validPhenomena = new Set<string>(ALL_PHENOMENON_IDS);

    expect(HISTORICAL_MILESTONES.length).toBeGreaterThanOrEqual(5);

    for (const m of HISTORICAL_MILESTONES) {
      expect(m.terms.length).toBeGreaterThan(0);
      expect(m.verifiedPhenomena.length).toBeGreaterThan(0);
      expect(new Set(m.verifiedPhenomena).size).toBe(m.verifiedPhenomena.length);

      const seenTermIds = new Set<string>();
      for (const t of m.terms) {
        expect(seenTermIds.has(t.id)).toBe(false);
        seenTermIds.add(t.id);
        expect(validTiers.has(t.tier)).toBe(true);
        expect(t.dof).toBeGreaterThanOrEqual(0);
        expect(Number.isFinite(t.dof)).toBe(true);
        expect(t.codeRef.length).toBeGreaterThan(0);
        expect(t.symbol.length).toBeGreaterThan(0);
        for (const p of t.phenomena) {
          expect(validPhenomena.has(p)).toBe(true);
        }
      }
      for (const p of m.verifiedPhenomena) {
        expect(validPhenomena.has(p)).toBe(true);
      }
    }
  });

  it("Exact-gradient milestones, Step-A debt purge, and Level-1b honest T3 accounting hold quantitatively", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const l1a = byId.get("level_1a")!;
    const stepA = byId.get("step_a")!;
    const l1b = byId.get("level_1b")!;
    const l2p = byId.get("level_2_proto")!;

    expect(l1a).toBeDefined();
    expect(stepA).toBeDefined();
    expect(l1b).toBeDefined();
    expect(l2p).toBeDefined();

    const s1a = scoreMilestone(l1a);
    const sA = scoreMilestone(stepA);
    const s1b = scoreMilestone(l1b);
    const s2p = scoreMilestone(l2p);

    // Exact-gradient discipline on Step A and Level 1b
    expect(stepA.maxGradErr).not.toBeNull();
    expect(stepA.maxGradErr!).toBeLessThan(1e-6);
    expect(l1b.maxGradErr).not.toBeNull();
    expect(l1b.maxGradErr!).toBeLessThan(1e-6);

    // Step A strictly reduces T3 graft debt and effective complexity vs Level 1a
    expect(sA.counts.T3_GRAFT_DEBT).toBe(0);
    expect(sA.graftDebtScore).toBe(0);
    expect(sA.graftDebtScore).toBeLessThan(s1a.graftDebtScore);
    expect(sA.effectiveComplexity).toBeLessThan(s1a.effectiveComplexity);

    // Level 1b expands verified phenomena vs Step A (6 > 4) while keeping T3 debt well below Level 1a
    expect(s1b.phenomenaCount).toBeGreaterThan(sA.phenomenaCount);
    expect(s1b.phenomenaCount).toBe(6);
    expect(s1b.graftDebtScore).toBeLessThan(s1a.graftDebtScore);
    expect(s1b.effectiveComplexity).toBeLessThan(s1a.effectiveComplexity);

    // Ruthless honesty: Level 1b explicitly documents its remaining T3 debt items (including suffRep mismatch & rotating floor)
    const l1bT3Ids = l1b.terms.filter((t) => t.tier === "T3_GRAFT_DEBT").map((t) => t.id);
    expect(l1bT3Ids.length).toBeGreaterThanOrEqual(4);
    expect(l1bT3Ids).toContain("l1b_suffocation_repulsion_mismatch");
    expect(l1bT3Ids).toContain("l1b_rotating_rainbow_world_field");

    // Level 2 proto explicitly documents its grafted turnover/mutation/ritual T3 debt and fails consecutive-EXPAND ratchet
    expect(s2p.counts.T3_GRAFT_DEBT).toBeGreaterThanOrEqual(3);
    const l1bToL2p = checkStrokeRatchet(l1b, l2p);
    expect(l1bToL2p.ok).toBe(false);
    expect(l1bToL2p.violations.some((v) => v.includes("Consecutive EXPAND"))).toBe(true);
  });

  it("Level 1c (Pass 0) strictly cuts T3 debt & complexity vs Level 1b, keeps < 1e-6 gradients, and honestly flags residual T3 debt + untested parity checks", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const l1b = byId.get("level_1b")!;
    const l1c = byId.get("level_1c_pass0")!;

    expect(l1b).toBeDefined();
    expect(l1c).toBeDefined();

    const s1b = scoreMilestone(l1b);
    const s1c = scoreMilestone(l1c);

    // Exact analytical gradient contract across all 10 coordinate groups
    expect(l1c.maxGradErr).not.toBeNull();
    expect(l1c.maxGradErr!).toBeLessThan(1e-6);
    expect(l1c.maxGradErr!).toBeCloseTo(5.31e-10, 14);

    // Strict reduction in graft debt & effective complexity, higher VFE purity & exactGrad share, and more verified phenomena
    expect(s1c.graftDebtScore).toBeLessThan(s1b.graftDebtScore);
    expect(s1c.effectiveComplexity).toBeLessThan(s1b.effectiveComplexity);
    expect(s1c.vfePurityRatio).toBeGreaterThan(s1b.vfePurityRatio);
    expect(s1c.exactGradShare).toBeGreaterThan(s1b.exactGradShare);
    expect(s1c.phenomenaCount).toBe(10);
    expect(s1c.phenomenaCount).toBeGreaterThan(s1b.phenomenaCount);

    // Ruthless honesty: residual vPref piecewise mobilization heuristic is still explicitly tracked as T3_GRAFT_DEBT
    const l1cT3Ids = l1c.terms.filter((t) => t.tier === "T3_GRAFT_DEBT").map((t) => t.id);
    expect(l1cT3Ids).toEqual(["l1c_vpref_mobilization_heuristic"]);
    expect(s1c.graftDebtScore).toBe(6);

    // Ratchet check from level_1b -> level_1c_pass0 passes debt/complexity/count/gradient checks,
    // and honestly flags ONLY the 3 Level-1b parity tests not yet verified in mutableWorld.test.ts
    const l1bToL1c = checkStrokeRatchet(l1b, l1c);
    expect(l1bToL1c.ok).toBe(false);
    expect(l1bToL1c.violations).toHaveLength(1);
    expect(l1bToL1c.violations[0]).toContain("plurality_2d");
    expect(l1bToL1c.violations[0]).toContain("binary_tribes");
    expect(l1bToL1c.violations[0]).toContain("vitality_breakout");

    // Pass-0 empirical probe scorecard honestly tracks both 7 PASSes and 2 exposed GAPs
    const passCount = LEVEL_1C_PASS0_PROBES.filter((p) => p.status === "PASS").length;
    const gapIds = LEVEL_1C_PASS0_PROBES.filter((p) => p.status === "GAP").map((p) => p.id);
    expect(passCount).toBe(7);
    expect(gapIds).toEqual(["p1c_crowd", "p1d_basin"]);
  });

  it("Level 1c (Pass 1) achieves ZERO T3 graft debt (0.0), closes all 13 verified phenomena & Gaps A/B, and passes the strict REDUCE ratchet from BOTH Level 1b and Pass 0", () => {
    const byId = new Map(HISTORICAL_MILESTONES.map((m) => [m.id, m]));
    const stepA = byId.get("step_a")!;
    const l1b = byId.get("level_1b")!;
    const p0 = byId.get("level_1c_pass0")!;
    const p1 = byId.get("level_1c_pass1")!;

    expect(p1).toBeDefined();

    const sA = scoreMilestone(stepA);
    const s1b = scoreMilestone(l1b);
    const sP0 = scoreMilestone(p0);
    const sP1 = scoreMilestone(p1);

    // Zero T3 graft debt and exact sub-nanometric analytical gradients across all 10 coordinate groups
    expect(sP1.counts.T3_GRAFT_DEBT).toBe(0);
    expect(sP1.graftDebtScore).toBe(0);
    expect(p1.maxGradErr).not.toBeNull();
    expect(p1.maxGradErr!).toBeLessThan(1e-6);
    expect(p1.maxGradErr!).toBeCloseTo(9.282e-10, 14);

    // Strict reduction in effective complexity below Pass 0 and Level 1b, with all 13 verified phenomena (>3x Step A)
    expect(sP1.effectiveComplexity).toBe(7.25);
    expect(sP1.effectiveComplexity).toBeLessThan(sP0.effectiveComplexity);
    expect(sP1.effectiveComplexity).toBeLessThan(s1b.effectiveComplexity);
    expect(sP1.vfePurityRatio).toBeGreaterThan(sP0.vfePurityRatio);
    expect(sP1.exactGradShare).toBeGreaterThan(sP0.exactGradShare);
    expect(sP1.phenomenaCount).toBe(13);
    expect(sP1.phenomenaCount).toBeGreaterThan(sA.phenomenaCount * 3);

    // Strict Two-Stroke REDUCE ratchet passes with ZERO violations from BOTH level_1b and level_1c_pass0
    const l1bToP1 = checkStrokeRatchet(l1b, p1);
    expect(l1bToP1).toEqual({ ok: true, violations: [] });
    const p0ToP1 = checkStrokeRatchet(p0, p1);
    expect(p0ToP1).toEqual({ ok: true, violations: [] });

    // Pass-1 empirical scorecard has ZERO remaining GAPs (all 11 probes PASS)
    const p1Gaps = LEVEL_1C_PASS1_PROBES.filter((p) => p.status === "GAP");
    expect(p1Gaps).toHaveLength(0);
    expect(LEVEL_1C_PASS1_PROBES).toHaveLength(11);
  });
});

describe("Two-Stroke Causal-Reduction Ratchet Unit Tests", () => {
  it("Allows a valid EXPAND -> REDUCE cycle that strictly cuts T3 debt while preserving all phenomena and < 1e-6 gradients", () => {
    const expanded = makeMilestone({
      id: "m_expand",
      phase: "EXPAND",
      maxGradErr: 3e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "graft", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });
    const reduced = makeMilestone({
      id: "m_reduce",
      phase: "REDUCE",
      maxGradErr: 2e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "derived", tier: "T0_PURE_VFE", dof: 0, exactGrad: true }),
      ],
    });

    const res = checkStrokeRatchet(expanded, reduced);
    expect(res.ok).toBe(true);
    expect(res.violations).toHaveLength(0);
  });

  it("Catches forbidden consecutive EXPAND strokes that carry unresolved T3 graft debt", () => {
    const exp1 = makeMilestone({
      id: "exp1",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "solo_craft"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 3, exactGrad: false }),
      ],
    });
    const exp2 = makeMilestone({
      id: "exp2",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "solo_craft", "team_amplification"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 3, exactGrad: false }),
        makeTerm({ id: "g2", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });

    const res = checkStrokeRatchet(exp1, exp2);
    expect(res.ok).toBe(false);
    expect(res.violations.some((v) => v.includes("Consecutive EXPAND"))).toBe(true);
  });

  it("Catches fake REDUCE strokes that drop verified phenomena, fail to cut debt, or break exact gradients", () => {
    const prev = makeMilestone({
      id: "prev",
      phase: "EXPAND",
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });

    // 1. Drops a verified phenomenon
    const droppedPhen = makeMilestone({
      id: "fake_drop",
      phase: "REDUCE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [makeTerm({ id: "core", tier: "T0_PURE_VFE" })],
    });
    const resDrop = checkStrokeRatchet(prev, droppedPhen);
    expect(resDrop.ok).toBe(false);
    expect(resDrop.violations.some((v) => v.includes("binary_tribes"))).toBe(true);

    // 2. Fails to reduce T3 debt
    const noDebtCut = makeMilestone({
      id: "fake_nodebt",
      phase: "REDUCE",
      maxGradErr: 1e-10,
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE" }),
        makeTerm({ id: "g1", tier: "T3_GRAFT_DEBT", dof: 4, exactGrad: false }),
      ],
    });
    const resNoCut = checkStrokeRatchet(prev, noDebtCut);
    expect(resNoCut.ok).toBe(false);
    expect(resNoCut.violations.some((v) => v.includes("graftDebtScore"))).toBe(true);

    // 3. Violates < 1e-6 gradient contract
    const badGrad = makeMilestone({
      id: "fake_grad",
      phase: "REDUCE",
      maxGradErr: 2e-5,
      verifiedPhenomena: ["living_flock", "plurality_2d", "binary_tribes"],
      terms: [makeTerm({ id: "core", tier: "T0_PURE_VFE" })],
    });
    const resGrad = checkStrokeRatchet(prev, badGrad);
    expect(resGrad.ok).toBe(false);
    expect(resGrad.violations.some((v) => v.includes("maxGradErr"))).toBe(true);
  });

  it("Allows a zero-debt REDUCE stroke when graftDebtScore stays 0 and effectiveComplexity strictly decreases", () => {
    const prevZero = makeMilestone({
      id: "prev_zero",
      phase: "BASELINE",
      maxGradErr: 1e-9,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "prior", tier: "T2_EXPLICIT_PRIOR", dof: 3 }),
      ],
    });
    const nextSimpler = makeMilestone({
      id: "next_simpler",
      phase: "REDUCE",
      maxGradErr: 1e-9,
      verifiedPhenomena: ["living_flock", "plurality_2d"],
      terms: [
        makeTerm({ id: "core", tier: "T0_PURE_VFE", dof: 1 }),
        makeTerm({ id: "prior", tier: "T2_EXPLICIT_PRIOR", dof: 1 }),
      ],
    });
    const res = checkStrokeRatchet(prevZero, nextSimpler);
    expect(res.ok).toBe(true);
  });
});

describe("Automated Leave-One-Out (LOO) Ablation Matrix on Level1cModel (Level 1c)", () => {
  it("Baseline passes all 6 canonical phenomena and every ablated term breaks at least one phenomenon (zero silent dead weight)", async () => {
    const yieldEventLoop = () => new Promise<void>((resolve) => setImmediate(resolve));

    // 1. Verify baseline passes all 6 canonical checks first
    const baseline = {} as Record<CanonicalCheckId, CheckOutcome>;
    for (const checkId of CANONICAL_CHECKS) {
      baseline[checkId] = runCanonicalCheck(checkId);
    }
    await yieldEventLoop();

    const header = [
      "Ablation".padEnd(26),
      ...CANONICAL_CHECKS.map((c) => c.slice(0, 10).padEnd(10)),
    ].join(" | ");
    const rows: string[] = [
      header,
      "-".repeat(header.length),
      [
        "BASELINE".padEnd(26),
        ...CANONICAL_CHECKS.map((c) => (baseline[c].passed ? "PASS" : "FAIL").padEnd(10)),
      ].join(" | "),
    ];

    for (const checkId of CANONICAL_CHECKS) {
      expect(
        baseline[checkId].passed,
        `Baseline failed ${checkId}: ${baseline[checkId].detail}`,
      ).toBe(true);
    }

    // 2. Run Leave-One-Out ablations (exact deterministic reuse when gBinary=0 is already 0 in baseline)
    const brokenByAblation: Record<string, CanonicalCheckId[]> = {};
    for (const abl of ABLATIONS) {
      const broken: CanonicalCheckId[] = [];
      const cells: string[] = [];
      for (const checkId of CANONICAL_CHECKS) {
        const out =
          abl.id === "gBinary" && checkId !== "binary_tribes"
            ? baseline[checkId]
            : runCanonicalCheck(checkId, abl.patch);
        if (!out.passed) {
          broken.push(checkId);
          cells.push("BREAK".padEnd(10));
        } else {
          cells.push("ok".padEnd(10));
        }
      }
      brokenByAblation[abl.id] = broken;
      rows.push([abl.label.padEnd(26), ...cells].join(" | "));
      await yieldEventLoop();
    }

    console.info("\n=== Level 1c Automated LOO Ablation Matrix ===\n" + rows.join("\n") + "\n");

    // 3. Assert zero silent dead weight across every ablated term
    for (const abl of ABLATIONS) {
      expect(
        brokenByAblation[abl.id]!.length,
        `Dead weight detected: ablation "${abl.label}" broke 0 phenomena!`,
      ).toBeGreaterThanOrEqual(1);
    }

    // 4. Verify core T0 & T2 causal mechanisms light up their target phenomena cleanly
    expect(brokenByAblation.igWeight!.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.igWeight).toContain("hierarchy_insulation");
    expect(brokenByAblation.eOut!.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.eOut).toContain("plurality_2d");
    expect(brokenByAblation.eOut).toContain("binary_tribes");
    expect(brokenByAblation.velAlign!.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.velAlign).toContain("living_flock");
    expect(brokenByAblation.piConformity!.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.piConformity).toContain("hierarchy_insulation");
    expect(brokenByAblation.piConformity).toContain("mask_snap_excomm");
    expect(brokenByAblation.kRing).toContain("plurality_2d");
    expect(brokenByAblation.gBinary).toContain("binary_tribes");
    expect(brokenByAblation.kappaE!.length).toBeGreaterThanOrEqual(2);
    expect(brokenByAblation.kappaE).toContain("vitality_breakout");

    // 5. Guarantee exported LEVEL_1C_LOO_MATRIX in formulaLedger.ts stays 100% synchronized with live engine telemetry
    expect(LEVEL_1C_LOO_MATRIX).toHaveLength(ABLATIONS.length);
    for (const row of LEVEL_1C_LOO_MATRIX) {
      expect(
        brokenByAblation[row.id],
        `Ledger LOO matrix drift detected on "${row.id}"`,
      ).toBeDefined();
      expect([...brokenByAblation[row.id]!].sort()).toEqual([...row.brokenPhenomena].sort());
    }
  }, 90_000);
});
