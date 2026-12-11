import type {
  AgentPlanSummary,
  NavPolicyRollout,
  RealmParams,
  SocialPolicyEval,
  Vec2,
} from "./types";

const NAV_HORIZON = 6;
const NAV_DT = 0.14; // 6 * 0.14s = 0.84s lookahead
const SOC_HORIZON = 5;
const SOC_DT = 0.25; // 5 * 0.25s = 1.25s lookahead

const FLY_OMGS = [0, -1.65, 1.65, -3.25, 3.25] as const;
const FLY_LABELS = ["Cruise", "Bank L", "Bank R", "Hard L", "Hard R"] as const;
const SETTLED_ANGLES = [0, -1.05, 1.05, -2.35, 2.35] as const;
const SETTLED_LABELS = ["Toward", "Flank L", "Flank R", "Evade L", "Evade R"] as const;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function emptyPlan(): AgentPlanSummary {
  return {
    beliefVar: 0.35,
    predFuture: null,
    navPolicies: [],
    socialPolicies: [
      { id: "mask", label: "Conform / Mask", risk: 0, infoGain: 0, efe: 0, prob: 0.25 },
      { id: "truth", label: "Speak Truth", risk: 0, infoGain: 0, efe: 0, prob: 0.25 },
      { id: "investigate", label: "Investigate", risk: 0, infoGain: 0, efe: 0, prob: 0.25 },
      { id: "exit", label: "Detach / Exit", risk: 0, infoGain: 0, efe: 0, prob: 0.25 },
    ],
    topSocialId: "truth",
  };
}

export interface PlanInputs {
  x: number;
  y: number;
  vx: number;
  vy: number;
  belief: number;
  expression: number;
  standing: number;
  unitStanding: number;
  policingPeer: number;
  beliefVar: number;
  avgVx: number;
  avgVy: number;
  slotX: number;
  slotY: number;
  tauEff: number;
  flockFactor: number;
  indivEvadeScale: number;
  sUnitLoo: number;
  conformTarget: number;
  piAuth: number;
  piMem: number;
  piExt: number;
  realityVal: number;
  predActive: boolean;
  predX: number;
  predY: number;
  predVx: number;
  predVy: number;
  strikeRadius: number;
  params: RealmParams;
}

export interface PlanResult {
  summary: AgentPlanSummary;
  /** Anticipatory spatial steering acceleration from winning G(pi_nav) */
  steerX: number;
  steerY: number;
  /** Social policy probabilities for active modulation */
  qMask: number;
  qTruth: number;
  qInvestigate: number;
  qExit: number;
}

/**
 * Exact Multi-Step Expected Free Energy G(pi) = Pragmatic Risk - Epistemic Info Gain.
 * Evaluates 5 spatial lookahead maneuvers (H=6) and 4 social/epistemic policies (H=5).
 */
export function evaluateAgentEFE(inp: PlanInputs): PlanResult {
  const P = inp.params;
  const sp = Math.hypot(inp.vx, inp.vy);
  const isMoving = sp > 0.09 && inp.flockFactor > 0.22;
  const baseSpeed = isMoving ? clamp(sp, 0.16, 0.42) : 0.20;
  const beaconActive = P.beaconActive;
  const realityBeacon = beaconActive && P.beaconMode === "reality";
  const predActive = inp.predActive;
  const rDet = Math.max(0.08, P.beaconRadius);
  const rStrikeEff = inp.strikeRadius * 1.48;

  // Base heading: velocity angle when flying; toward beacon (or outward) when settled
  let baseTheta: number;
  if (isMoving) {
    baseTheta = Math.atan2(inp.vy, inp.vx);
  } else if (beaconActive) {
    const bx = predActive ? inp.predX : P.beaconX;
    const by = predActive ? inp.predY : P.beaconY;
    baseTheta = Math.atan2(by - inp.y, bx - inp.x);
  } else {
    baseTheta = inp.x >= 0 ? 0 : Math.PI;
  }

  const avgSp = Math.hypot(inp.avgVx, inp.avgVy);
  const avgHx = avgSp > 0.02 ? inp.avgVx / avgSp : Math.cos(baseTheta);
  const avgHy = avgSp > 0.02 ? inp.avgVy / avgSp : Math.sin(baseTheta);

  // Predicted Predator position at horizon (generalized velocity extrapolation!)
  const predFuture: Vec2 | null = predActive
    ? {
        x: clamp(inp.predX + inp.predVx * (NAV_HORIZON * NAV_DT * 0.72), -0.92, 0.92),
        y: clamp(inp.predY + inp.predVy * (NAV_HORIZON * NAV_DT * 0.72), -0.54, 0.54),
      }
    : null;

  // --- 1. Spatial Navigation Policy Rollouts (P=5 x H=6) ---
  const navPolicies: NavPolicyRollout[] = [];
  const firstStepVx: number[] = [];
  const firstStepVy: number[] = [];
  let minNavG = Infinity;

  for (let k = 0; k < 5; k++) {
    const pts: Vec2[] = [];
    let px = inp.x;
    let py = inp.y;
    let theta = isMoving ? baseTheta : baseTheta + SETTLED_ANGLES[k];
    const omega = isMoving ? FLY_OMGS[k] : 0;

    let risk = 0;
    let infoGain = 0;

    for (let h = 1; h <= NAV_HORIZON; h++) {
      theta += omega * NAV_DT;
      const vxStep = Math.cos(theta) * baseSpeed;
      const vyStep = Math.sin(theta) * baseSpeed;
      if (h === 1) {
        firstStepVx.push(vxStep);
        firstStepVy.push(vyStep);
      }
      px = clamp(px + vxStep * NAV_DT, -0.95, 0.95);
      py = clamp(py + vyStep * NAV_DT, -0.57, 0.57);
      pts.push({ x: px, y: py });

      const disc = 1.0 - 0.07 * (h - 1);

      // A) Pragmatic Predator Intercept Risk (extrapolated along predator's velocity!)
      if (predActive) {
        const tAhead = h * NAV_DT;
        const ptx = clamp(inp.predX + inp.predVx * tAhead, -0.92, 0.92);
        const pty = clamp(inp.predY + inp.predVy * tAhead, -0.54, 0.54);
        const d2 = (px - ptx) * (px - ptx) + (py - pty) * (py - pty);
        const strikeRisk = 15.0 * Math.exp(-d2 / (2 * rStrikeEff * rStrikeEff));
        const proxRisk = 2.6 * Math.exp(-d2 / (2 * rDet * rDet));
        risk += disc * (strikeRisk + proxRisk) * inp.indivEvadeScale;
      }

      // B) Flock Heading / Morphogenetic Slot Pragmatic Risk
      if (inp.tauEff > 0.08) {
        const ds2 = (px - inp.slotX) ** 2 + (py - inp.slotY) ** 2;
        risk += disc * 4.5 * inp.tauEff * ds2;
      } else if (isMoving && avgSp > 0.04) {
        const cosAlign = Math.cos(theta) * avgHx + Math.sin(theta) * avgHy;
        risk += disc * (0.45 + 0.85 * P.socialAlignment) * (1 - cosAlign) * 0.55;
      }

      // C) Reality Beacon: Epistemic Information Gain (Curiosity!) vs Taboo Membrane Risk (Active Ignorance!)
      if (realityBeacon) {
        const d2b = (px - P.beaconX) ** 2 + (py - P.beaconY) ** 2;
        const proxB = Math.exp(-d2b / (2 * rDet * rDet));
        const piObs = 14.0 * P.beaconStrength * proxB;
        // Exact Gaussian Mutual Information: 0.5 * ln(1 + sigma_b^2 * Pi_obs)
        infoGain += disc * 2.6 * 0.5 * Math.log(1 + inp.beliefVar * piObs);
        // Pragmatic social taboo risk inside a policed cult membrane
        if (P.policing > 0.15 && inp.standing > 0.35) {
          const taboo =
            3.8 *
            P.policing *
            (inp.standing * inp.standing) *
            (0.35 + 0.65 * P.exclusivity) *
            proxB;
          risk += disc * taboo;
        }
      }

      // D) Soft arena boundary penalty
      if (Math.abs(px) > 0.84) risk += 3.0 * (Math.abs(px) - 0.84);
      if (Math.abs(py) > 0.48) risk += 3.0 * (Math.abs(py) - 0.48);
    }

    // Small turn-effort preference for cruising smoothly when all else is equal
    if (isMoving) {
      risk += 0.04 * omega * omega;
    }

    const efe = risk - infoGain;
    if (efe < minNavG) minNavG = efe;
    navPolicies.push({
      label: isMoving ? FLY_LABELS[k] : SETTLED_LABELS[k],
      points: pts,
      risk,
      infoGain,
      efe,
      prob: 0.2,
    });
  }

  // Softmax posterior q(pi_nav) = softmax(-gamma * G)
  const gammaNav = 1.65;
  let sumNavExp = 0;
  for (let k = 0; k < navPolicies.length; k++) {
    const w = Math.exp(clamp(-gammaNav * (navPolicies[k].efe - minNavG), -25, 0));
    navPolicies[k].prob = w;
    sumNavExp += w;
  }
  let desVx = 0;
  let desVy = 0;
  for (let k = 0; k < navPolicies.length; k++) {
    navPolicies[k].prob /= sumNavExp + 1e-9;
    desVx += navPolicies[k].prob * firstStepVx[k];
    desVy += navPolicies[k].prob * firstStepVy[k];
  }

  // Only steer actively when policies meaningfully differentiate (predator threat OR curiosity/taboo gradient!)
  const maxNavP = Math.max(...navPolicies.map((p) => p.prob));
  const navConfidence = clamp((maxNavP - 0.22) / 0.45, 0, 1);
  const steerGain = (isMoving ? 3.2 : 1.35 * (1 - 0.8 * inp.tauEff)) * navConfidence;
  const steerX = steerGain * (desVx - inp.vx);
  const steerY = steerGain * (desVy - inp.vy);

  // --- 2. Social / Epistemic Policy Rollouts (P=4 x H=5) ---
  const socialDefs: Array<{ id: SocialPolicyEval["id"]; label: string }> = [
    { id: "mask", label: "Conform / Mask" },
    { id: "truth", label: "Speak Truth" },
    { id: "investigate", label: "Investigate" },
    { id: "exit", label: "Detach / Exit" },
  ];

  const socialPolicies: SocialPolicyEval[] = [];
  let minSocG = Infinity;
  // Belonging preference weight (strong inside hierarchical/policed collectives, low in flat flocks)
  const belongPref =
    0.45 + 3.4 * Math.max(P.normativeSpirit * 0.85, P.policing * (0.45 + 0.55 * P.exclusivity));
  const piBmsSim =
    1.2 +
    18.5 *
      P.policing *
      (0.35 + 0.65 * P.exclusivity) *
      (0.50 + inp.policingPeer);
  const fOutSim = 3.0 - 0.85 * P.exclusivity;

  for (const def of socialDefs) {
    let bSim = inp.belief;
    let sSim = inp.expression;
    let wSim = clamp(inp.standing, 0.01, 0.99);
    let varSim = inp.beliefVar;
    let risk = 0;
    let infoGain = 0;

    for (let h = 1; h <= SOC_HORIZON; h++) {
      const disc = 1.0 - 0.08 * (h - 1);

      if (def.id === "mask") {
        // Actively perform group conformity
        sSim += SOC_DT * 2.4 * (inp.conformTarget - sSim);
      } else if (def.id === "truth") {
        // Drop mask -> express private belief honestly
        sSim += SOC_DT * 2.6 * (bSim - sSim);
      } else if (def.id === "investigate") {
        // Epistemic foraging: open sensory channel to external reality (+5.5 precision!)
        const piBoost = 5.5;
        infoGain += disc * 2.4 * 0.5 * Math.log(1 + varSim * piBoost);
        varSim = varSim / (1 + varSim * piBoost * SOC_DT * 1.4);
        bSim = clamp(bSim - SOC_DT * 0.85 * piBoost * (bSim - inp.realityVal) * 0.25, -1.1, 1.1);
        // Investigating exposes partial curiosity on public expression if mask isn't held
        sSim += SOC_DT * 1.2 * (0.55 * bSim + 0.45 * inp.conformTarget - sSim);
      } else if (def.id === "exit") {
        // Voluntarily detach Markov blanket w -> 0.02 and speak honestly
        wSim = clamp(wSim - SOC_DT * 1.8 * wSim, 0.01, 0.99);
        sSim += SOC_DT * 2.6 * (bSim - sSim);
      }

      // Simulate Bayesian Model Selection membership trajectory under this policy
      const devSim = sSim - inp.sUnitLoo;
      const fInSim = 0.5 * piBmsSim * devSim * devSim;
      if (def.id !== "exit") {
        const ell = Math.log(wSim / (1 - wSim));
        const targetEll = clamp(fOutSim - fInSim, -5.0, 5.0);
        const ellNext = clamp(ell + SOC_DT * 1.8 * (targetEll - ell), -5.0, 5.0);
        wSim = 1 / (1 + Math.exp(-ellNext));
      }

      // Pragmatic risks at step h:
      // 1) Authenticity dissonance cost |s - b|^2
      const authCost = 0.5 * inp.piAuth * (sSim - bSim) ** 2;
      // 2) Expected social policing & conformity surprise while still coupled
      const memCost = 0.5 * inp.piMem * (wSim * wSim) * (sSim - inp.conformTarget) ** 2 * 0.35;
      // 3) Belonging-loss pragmatic penalty (only relevant if agent currently belongs: inp.standing > 0.3!)
      const lossFromStanding = Math.max(0, inp.standing - wSim);
      const belongLossCost = belongPref * lossFromStanding * 1.45;
      // 4) Small ongoing alienation cost if currently attached & choosing exit
      const exitPenalty = def.id === "exit" && inp.standing > 0.3 ? belongPref * 0.38 : 0;

      risk += disc * (authCost + memCost + belongLossCost + exitPenalty) * SOC_DT * 1.6;
    }

    const efe = risk - infoGain;
    if (efe < minSocG) minSocG = efe;
    socialPolicies.push({
      id: def.id,
      label: def.label,
      risk,
      infoGain,
      efe,
      prob: 0.25,
    });
  }

  const gammaSoc = 1.45;
  let sumSocExp = 0;
  let topSocialId: SocialPolicyEval["id"] = "truth";
  let topProb = -1;
  for (let k = 0; k < socialPolicies.length; k++) {
    const w = Math.exp(clamp(-gammaSoc * (socialPolicies[k].efe - minSocG), -25, 0));
    socialPolicies[k].prob = w;
    sumSocExp += w;
  }
  for (let k = 0; k < socialPolicies.length; k++) {
    socialPolicies[k].prob /= sumSocExp + 1e-9;
    if (socialPolicies[k].prob > topProb) {
      topProb = socialPolicies[k].prob;
      topSocialId = socialPolicies[k].id;
    }
  }

  return {
    summary: {
      beliefVar: inp.beliefVar,
      predFuture,
      navPolicies,
      socialPolicies,
      topSocialId,
    },
    steerX,
    steerY,
    qMask: socialPolicies[0].prob,
    qTruth: socialPolicies[1].prob,
    qInvestigate: socialPolicies[2].prob,
    qExit: socialPolicies[3].prob,
  };
}
