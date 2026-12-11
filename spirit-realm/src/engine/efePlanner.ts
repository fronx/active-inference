/**
 * Multi-Step Expected Free Energy G(pi) Planner for UnifiedFieldEngine (Zero-Scaffold 2D Vector Space).
 *
 * Evaluates explicit future trajectories over H = 5 steps:
 *   G(pi) = Pragmatic Risk (expected future threat / shunning / incoherence)
 *           - Epistemic Value (expected Bayesian information gain 0.5 * ln(1 + sigma_i^2 * Pi_src))
 *
 * 1. Spatial Rollouts (5 turn-arc policies x 5 steps):
 *    Extrapolates the Predator's future intercept (x_pred + tau * v_pred), scores 5 candidate arcs,
 *    and returns smooth anticipatory steering + imagined-future ghost trajectories for rendering.
 *
 * 2. Social / Epistemic Rollouts (4 policies: Conform / Mask, Speak Truth, Explore Reality, Detach):
 *    Predicts whether speaking honestly will drop local neighbors' BMS trust W_ji next step
 *    -> unlocks forward-looking STRATEGIC PIMO and genuine Epistemic Curiosity vs. Dogmatic Ignorance!
 */

import type { FieldAgent, FieldBeaconMode, FieldParams, Vec2 } from "./fieldEngine";

export interface SpatialRollout {
  id: string;
  G: number;
  risk: number;
  points: Vec2[];
  chosen: boolean;
}

export interface SocialPolicyEval {
  id: "conform" | "speak" | "explore" | "detach";
  label: string;
  G: number;
  risk: number;
  infoGain: number;
  prob: number;
}

export interface AgentPlan {
  /** Anticipatory spatial steering acceleration from winning spatial policy */
  steerX: number;
  steerY: number;
  /** Predicted predator position at t + 0.6s (for canvas intercept reticle) */
  predFuture: Vec2 | null;
  spatialRollouts: SpatialRollout[];
  /** Social policy winner + full softmax distribution */
  socialPolicies: SocialPolicyEval[];
  winningSocial: SocialPolicyEval["id"];
  /** Modulates reality absorption (> 1 when Curious/Explore wins, < 1 when Dogmatic/Conform wins) */
  curiosityGain: number;
  /** Modulates conformity pressure (> 1 when Strategic PIMO predicts shunning risk!) */
  strategicMaskBoost: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

const TURN_OFFSETS = [0, 0.55, -0.55, 1.15, -1.15];
const TURN_IDS = ["straight", "left", "right", "hard_left", "hard_right"];

export function planSpatialAndSocialEFE(
  agent: FieldAgent,
  agents: FieldAgent[],
  W: Float64Array,
  localMask: Uint8Array,
  params: FieldParams,
  beacon: {
    active: boolean;
    mode: FieldBeaconMode;
    x: number;
    y: number;
    vx: number;
    vy: number;
    targetBx: number;
    targetBy: number;
  },
  hierarchyAsymmetry: number,
): AgentPlan {
  const N = agents.length;
  const rowOff = agent.id * N;

  // --- 1. Spatial 5x5 Rollouts (Anticipatory Predator Evasion) ---
  let steerX = 0;
  let steerY = 0;
  let predFuture: Vec2 | null = null;
  const spatialRollouts: SpatialRollout[] = [];

  const isPred = beacon.active && beacon.mode === "predator";
  const distToPred = Math.hypot(agent.x - beacon.x, agent.y - beacon.y);

  if (isPred && distToPred < 0.72) {
    const dtH = 0.12;
    const steps = 5;
    predFuture = {
      x: clamp(beacon.x + beacon.vx * 0.6, -0.78, 0.78),
      y: clamp(beacon.y + beacon.vy * 0.6, -0.40, 0.40),
    };

    const sp0 = Math.max(0.22, Math.hypot(agent.vx, agent.vy));
    const head0 = sp0 > 0.05 ? Math.atan2(agent.vy, agent.vx) : agent.heading;

    let bestG = Infinity;
    let bestIdx = 0;

    for (let k = 0; k < TURN_OFFSETS.length; k++) {
      const ang = head0 + TURN_OFFSETS[k];
      const vx = Math.cos(ang) * sp0;
      const vy = Math.sin(ang) * sp0;
      let px = agent.x;
      let py = agent.y;
      let risk = 0;
      const pts: Vec2[] = [{ x: px, y: py }];

      for (let h = 1; h <= steps; h++) {
        px = clamp(px + vx * dtH, -0.78, 0.78);
        py = clamp(py + vy * dtH, -0.40, 0.40);
        pts.push({ x: px, y: py });
        const fx = beacon.x + beacon.vx * dtH * h;
        const fy = beacon.y + beacon.vy * dtH * h;
        const d = Math.hypot(px - fx, py - fy);
        // High pragmatic risk near predicted intercept + soft arena boundary risk
        risk += 4.2 * Math.exp(-(d * d) / (2 * 0.16 * 0.16));
        if (Math.abs(px) > 0.68) risk += (Math.abs(px) - 0.68) * 3.0;
        if (Math.abs(py) > 0.34) risk += (Math.abs(py) - 0.34) * 3.0;
      }
      // Small effort prior for sharp turns
      const effort = 0.18 * TURN_OFFSETS[k] * TURN_OFFSETS[k];
      const G = risk + effort;
      spatialRollouts.push({ id: TURN_IDS[k], G, risk, points: pts, chosen: false });
      if (G < bestG) {
        bestG = G;
        bestIdx = k;
      }
    }

    spatialRollouts[bestIdx].chosen = true;
    const winAng = head0 + TURN_OFFSETS[bestIdx];
    const urgency = clamp(1 - distToPred / 0.70, 0.1, 1.0);
    // Rigid cults damp individual initiative slightly less when G(pi) planning is active
    const agility = 1 - 0.45 * clamp(hierarchyAsymmetry * params.conformityCost, 0, 1);
    steerX = (Math.cos(winAng) * 0.36 - agent.vx) * 4.5 * urgency * agility;
    steerY = (Math.sin(winAng) * 0.36 - agent.vy) * 4.5 * urgency * agility;
  }

  // --- 2. Social / Epistemic 4-Policy G(pi) Rollouts ---
  // Compute trusted local mentors' mean speech & current shunning sensitivity
  let mentorSx = 0;
  let mentorSy = 0;
  let wSum = 0;
  for (let j = 0; j < N; j++) {
    if (j === agent.id || !agents[j].alive || localMask[rowOff + j] === 0) continue;
    const wij = W[rowOff + j];
    if (wij > 0.20) {
      mentorSx += wij * agents[j].sx;
      mentorSy += wij * agents[j].sy;
      wSum += wij;
    }
  }
  const hasPeers = wSum > 0.15;
  const meanMx = hasPeers ? mentorSx / wSum : agent.sx;
  const meanMy = hasPeers ? mentorSy / wSum : agent.sy;

  const diffBeliefPeerSq = (agent.bx - meanMx) ** 2 + (agent.by - meanMy) ** 2;
  const sel = clamp(params.bmsSelectivity, 0, 1);
  const conf = clamp(params.conformityCost, 0, 1);
  const piBms = 0.55 + 36.0 * sel * sel * sel;

  // Expected Bayesian Information Gain from exploring external reality: 0.5 * ln(1 + sigma^2 * Pi_world)
  const nearReality =
    beacon.active && beacon.mode === "reality"
      ? Math.exp(-((agent.x - beacon.x) ** 2 + (agent.y - beacon.y) ** 2) / (2 * 0.24 * 0.24))
      : 0;
  const worldPi = 0.6 + 6.5 * params.realityExposure + 12.0 * nearReality;
  const rawInfoGain = 0.5 * Math.log(1 + agent.sigma2 * worldPi);

  // Policy A: Conform / Strategic Mask (speak mentor's speech s -> meanM; avoids BMS shunning, pays authenticity cost)
  const riskConform = 0.65 * diffBeliefPeerSq + 0.12 * (1 - conf);
  const infoConform = 0.05 * rawInfoGain;
  const gConform = riskConform - infoConform;

  // Policy B: Speak Truth (speak own belief s -> b; pays projected future BMS shunning risk!)
  const projectedShunCost = hasPeers ? (0.35 + 1.8 * conf + 0.12 * piBms) * diffBeliefPeerSq : 0.05;
  const riskSpeak = projectedShunCost;
  const infoSpeak = 0.28 * rawInfoGain;
  const gSpeak = riskSpeak - infoSpeak;

  // Policy C: Investigate Reality (high epistemic value when uncertain sigma^2 is high; suppressed in dogmatic low-sigma^2 cores!)
  const dogmatismPenalty = 1.6 * clamp((0.18 - agent.sigma2) / 0.16, 0, 1) * (0.4 + 0.6 * conf);
  const riskExplore = 0.32 + dogmatismPenalty + 0.30 * conf * diffBeliefPeerSq;
  const infoExplore = 1.35 * rawInfoGain;
  const gExplore = riskExplore - infoExplore;

  // Policy D: Break Away / Detach (only attractive when both mask strain & social conflict are extreme)
  const riskDetach = 1.45 - 0.55 * clamp(diffBeliefPeerSq, 0, 1.8) + 0.5 * (1 - sel);
  const infoDetach = 0.55 * rawInfoGain;
  const gDetach = riskDetach - infoDetach;

  const raw: Array<Omit<SocialPolicyEval, "prob">> = [
    { id: "conform", label: "Conform / Mask", G: gConform, risk: riskConform, infoGain: infoConform },
    { id: "speak", label: "Speak Truth", G: gSpeak, risk: riskSpeak, infoGain: infoSpeak },
    { id: "explore", label: "Explore Reality", G: gExplore, risk: riskExplore, infoGain: infoExplore },
    { id: "detach", label: "Detach / Exit", G: gDetach, risk: riskDetach, infoGain: infoDetach },
  ];

  // Precision-weighted softmax over -gamma * G(pi)
  const gamma = 2.6;
  const minG = Math.min(...raw.map((r) => r.G));
  const exps = raw.map((r) => Math.exp(-gamma * (r.G - minG)));
  const expSum = exps.reduce((a, b) => a + b, 0) + 1e-9;
  const socialPolicies: SocialPolicyEval[] = raw.map((r, idx) => ({
    ...r,
    prob: exps[idx] / expSum,
  }));
  const winner = socialPolicies.reduce((best, cur) => (cur.prob > best.prob ? cur : best), socialPolicies[0]);

  const pExplore = socialPolicies[2].prob;
  const pConform = socialPolicies[0].prob;
  const curiosityGain = clamp(0.65 + 1.15 * pExplore, 0.55, 1.65);
  const strategicMaskBoost = clamp(0.82 + 0.78 * pConform, 0.75, 1.60);

  return {
    steerX,
    steerY,
    predFuture,
    spatialRollouts,
    socialPolicies,
    winningSocial: winner.id,
    curiosityGain,
    strategicMaskBoost,
  };
}
