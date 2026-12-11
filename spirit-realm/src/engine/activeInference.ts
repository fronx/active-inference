/**
 * Pure-math real-time Active Inference physics engine for Spirit Realm.
 *
 * Every visual motion, heading turn, morphogenetic tree assembly, PIMO mask split,
 * peer-policing surge, excommunication break, and unit branch schism emerges directly
 * from continuous-time variational free energy gradient descent:
 *   dx/dt = f(x, a)
 *   db/dt = -k_b * dF/db
 *   ds/dt = -k_s * dF/ds
 *   dp/dt = -k_p * dF/dp
 *   dw/dt = conditional re-inclusion - policing ostracism
 */

import type {
  AgentDecomposition,
  AgentState,
  RealmEvent,
  RealmParams,
  RealmSnapshot,
  UnitState,
  WholeState,
} from "./types";

const N_UNITS = 3;
const PER_UNIT = 8;
export const N_AGENTS = N_UNITS * PER_UNIT; // 24 living agents
const K_NEIGHBORS = 6; // Ballerini et al. topological interaction range for starling murmurations
const TRAIL_LEN = 18;
const MAX_HISTORY = 320;

const UNIT_META = [
  { name: "Core Circle", roleLabel: "Consolidators", slotX: -0.54, slotY: -0.10, color: "#f43f5e", specializedTarget: 0.80 },
  { name: "Bridge Cell", roleLabel: "Builders", slotX: 0.00, slotY: -0.10, color: "#818cf8", specializedTarget: 0.00 },
  { name: "Outer Family", roleLabel: "Explorers", slotX: 0.54, slotY: -0.10, color: "#22d3ee", specializedTarget: -0.80 },
] as const;

const CROWN_X = 0.0;
const CROWN_Y = -0.45;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Deterministic PRNG (Mulberry32) so chapters start reproducibly while staying organic. */
function emptyDecomp(): AgentDecomposition {
  return {
    kinAlign: { x: 0, y: 0 },
    kinCoh: { x: 0, y: 0 },
    kinSep: { x: 0, y: 0 },
    kinMorph: { x: 0, y: 0 },
    kinBeacon: { x: 0, y: 0 },
    kinNet: { x: 0, y: 0 },
    piExt: 0,
    targetExt: -1,
    fExt: 0,
    piSelf: 0,
    targetSelf: -0.6,
    fSelf: 0,
    piSpec: 0,
    targetSpec: 0,
    fSpec: 0,
    piUnitEff: 0,
    targetUnit: 0,
    fUnit: 0,
    piWholeEff: 0,
    targetWhole: 0,
    fWhole: 0,
    piSpiritEff: 0,
    targetSpirit: 1,
    fSpirit: 0,
    piTribe: 0,
    tribePoleA: -0.75,
    tribePoleB: 0.75,
    fTribe: 0,
    piRep: 0,
    repTarget: 0,
    fRep: 0,
    echoGateMean: 1,
    dbDt: 0,
    piAuth: 2.2,
    fAuth: 0,
    piMemEff: 0,
    targetConform: 0,
    fMem: 0,
    dsDt: 0,
    reincCoeff: 0,
    ostracCoeff: 0,
    dwDt: 0,
    devInd: 0,
    perceivedDissent: 0,
    errExt: 0,
    errUnit: 0,
    errWhole: 0,
    errMask: 0,
    errHeading: 0,
    xiExt: 0,
    xiUnit: 0,
    xiWhole: 0,
    xiMask: 0,
    beliefFloorF: 0,
  };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function treeSlotFor(unitId: number, memberIdx: number): { x: number; y: number } {
  const ux = UNIT_META[unitId].slotX;
  const row = memberIdx < 4 ? 0 : 1;
  const col = memberIdx % 4;
  // Staggered two-arc crescent underneath each inner unit
  const spread = row === 0 ? 0.195 : 0.225;
  const frac = (col - 1.5) / 1.5; // -1, -1/3, +1/3, +1
  const x = ux + frac * spread;
  const arch = (1 - frac * frac) * 0.045;
  const y = (row === 0 ? 0.165 : 0.355) - arch;
  return { x, y };
}

function millipusSlotFor(unitId: number, memberIdx: number): { x: number; y: number } {
  // Three organic specialized arms radiating gracefully from center
  const baseAngles = [-Math.PI * 0.78, Math.PI * 0.5, -Math.PI * 0.22];
  const baseAngle = baseAngles[unitId];
  const ring = memberIdx < 4 ? 0.30 : 0.48;
  const fan = ((memberIdx % 4) - 1.5) * 0.22;
  const angle = baseAngle + fan;
  return {
    x: Math.cos(angle) * ring * 1.25,
    y: Math.sin(angle) * ring * 0.85,
  };
}

export class SpiritRealmEngine {
  public params: RealmParams;
  public t = 0;
  public stepCount = 0;
  public agents: AgentState[] = [];
  public units: UnitState[] = [];
  public whole: WholeState;
  public events: RealmEvent[] = [];
  public history: RealmSnapshot[] = [];

  private selfTargets: number[] = [];
  private firedFlags = {
    policing: false,
    excomm: false,
    schism: false,
    calmAfterEject: false,
  };

  constructor(initialParams: RealmParams, seed = 42) {
    this.params = { ...initialParams };
    this.whole = this.makeInitialWhole();
    this.reset(initialParams, seed);
  }

  private makeInitialWhole(): WholeState {
    return {
      x: CROWN_X,
      y: CROWN_Y,
      consensus: 0,
      meanBelief: 0,
      coherence: 1,
      consensusLevel: 1,
      hierarchyIndex: 0,
      polarization: 0,
      echoClosure: 0,
      regimeLabel: "Murmuration",
      meanFreeEnergy: 0,
      meanMaskGap: 0,
      meanPolicing: 0,
      excommunicatedCount: 0,
      schismUnitCount: 0,
    };
  }

  public setParams(next: Partial<RealmParams>): void {
    const prevFocalStand = this.params.focalStartStanding;
    const prevFocalId = this.params.focalNodeId;
    this.params = { ...this.params, ...next };

    // Immediate membrane-side intervention when user flips Start Inside <-> Start Outside
    if (
      next.focalStartStanding !== undefined &&
      next.focalStartStanding !== prevFocalStand &&
      this.params.focalNodeId >= 0 &&
      this.params.focalNodeId < this.agents.length
    ) {
      const ag = this.agents[this.params.focalNodeId];
      ag.standing = clamp(this.params.focalStartStanding, 0.02, 1.0);
      if (ag.standing < 0.2) {
        ag.x = clamp(ag.treeSlotX + 0.16, -0.9, 0.9);
        ag.y = clamp(ag.treeSlotY + 0.08, -0.52, 0.52);
        ag.vx = 0.18;
        ag.vy = 0.06;
      } else {
        ag.x = ag.treeSlotX;
        ag.y = ag.treeSlotY;
      }
    }
    if (next.focalNodeId !== undefined && next.focalNodeId !== prevFocalId) {
      this.firedFlags.excomm = false;
    }
  }

  public reset(params: RealmParams, seed = 42): void {
    this.params = { ...params };
    this.t = 0;
    this.stepCount = 0;
    this.events = [];
    this.history = [];
    this.firedFlags = {
      policing: false,
      excomm: false,
      schism: false,
      calmAfterEject: false,
    };

    const rand = mulberry32(seed);
    this.selfTargets = [];
    this.agents = [];
    this.units = [];

    const startInTree = params.normativeSpirit > 0.45;
    const startInTribes = !startInTree && (params.outgroupRepulsion > 0.35 || params.selectiveAttention > 0.45);
    const startInMillipus = !startInTree && !startInTribes && params.unitSpecialization > 0.45;
    const initSpiritBelief = params.normativeSpirit > 0.45 ? 0.85 : 0.0;

    for (let u = 0; u < N_UNITS; u++) {
      const meta = UNIT_META[u];
      const memberIds: number[] = [];
      for (let m = 0; m < PER_UNIT; m++) {
        const id = u * PER_UNIT + m;
        memberIds.push(id);
        const slot = treeSlotFor(u, m);
        const milli = millipusSlotFor(u, m);

        let x: number;
        let y: number;
        let vx: number;
        let vy: number;
        if (startInTree) {
          x = slot.x + (rand() - 0.5) * 0.07;
          y = slot.y + (rand() - 0.5) * 0.07;
          vx = (rand() - 0.5) * 0.04;
          vy = (rand() - 0.5) * 0.04;
        } else if (startInTribes) {
          // Two rival tribal camps (Red left, Blue right) with Bridge Cell moderates near center
          const campX = u === 0 ? -0.52 : u === 2 ? 0.52 : (rand() - 0.5) * 0.24;
          const campY = u === 1 ? 0.14 : -0.02;
          x = campX + (rand() - 0.5) * 0.18;
          y = campY + (rand() - 0.5) * 0.24;
          const ang = rand() * Math.PI * 2;
          vx = Math.cos(ang) * 0.16;
          vy = Math.sin(ang) * 0.16;
        } else if (startInMillipus) {
          x = milli.x + (rand() - 0.5) * 0.12;
          y = milli.y + (rand() - 0.5) * 0.12;
          const ang = rand() * Math.PI * 2;
          vx = Math.cos(ang) * 0.14;
          vy = Math.sin(ang) * 0.14;
        } else {
          // Organic starling flock cluster sweeping rightward
          const ang = rand() * Math.PI * 2;
          const rad = 0.08 + rand() * 0.34;
          x = -0.25 + Math.cos(ang) * rad * 1.25;
          y = Math.sin(ang) * rad * 0.78;
          const h = (rand() - 0.5) * 0.55;
          vx = Math.cos(h) * 0.34;
          vy = Math.sin(h) * 0.34;
        }

        const isFocal = id === params.focalNodeId;
        const w0 = isFocal ? clamp(params.focalStartStanding, 0.02, 1.0) : 1.0;
        if (isFocal && w0 < 0.2 && startInTree) {
          x = clamp(slot.x + 0.17, -0.9, 0.9);
          y = clamp(slot.y + 0.09, -0.52, 0.52);
          vx = 0.16;
          vy = 0.05;
        }

        const bInit = startInTribes
          ? meta.specializedTarget * 0.85 + (rand() - 0.5) * 0.12
          : startInMillipus
            ? meta.specializedTarget * 0.65
            : isFocal && w0 < 0.2
              ? -0.85
              : initSpiritBelief + (rand() - 0.5) * 0.08;

        // Distinct embodied personal life-plan pulls (creating natural diversity & split-self tension)
        this.selfTargets.push(-0.45 - 0.45 * rand());

        this.agents.push({
          id,
          unitId: u,
          label: `${meta.name.split(" ")[0]} ${m + 1}`,
          x,
          y,
          vx,
          vy,
          trail: [{ x, y }],
          belief: bInit,
          expression: bInit,
          standing: w0,
          policing: 0,
          alignWhole: 1,
          alignUnit: 1,
          maskGap: 0,
          freeEnergy: 0,
          strain: 0,
          sensorySignal: 0,
          treeSlotX: slot.x,
          treeSlotY: slot.y,
          neighbors: [],
          decomp: emptyDecomp(),
        });
      }

      this.units.push({
        id: u,
        name: meta.name,
        roleLabel: meta.roleLabel,
        x: meta.slotX,
        y: meta.slotY,
        slotX: meta.slotX,
        slotY: meta.slotY,
        vx: 0,
        vy: 0,
        consensus: initSpiritBelief,
        meanBelief: initSpiritBelief,
        standing: 1.0,
        alignWhole: 1.0,
        cohesion: 1.0,
        policing: 0,
        accentColor: meta.color,
        memberIds,
      });
    }

    this.recomputeMetrics();
    this.recordSnapshot();
  }

  /** Advance the Active Inference physics engine by dt seconds (sub-stepped for stability). */
  public step(dt: number): void {
    const safeDt = clamp(dt, 0.001, 0.05);
    const subSteps = 2;
    const h = safeDt / subSteps;
    for (let s = 0; s < subSteps; s++) {
      this.integrateStep(h);
    }
    this.stepCount += 1;
    this.recomputeMetrics();
    this.detectEvents();
    if (this.stepCount % 2 === 0) {
      this.recordSnapshot();
    }
  }

  private integrateStep(dt: number): void {
    this.t += dt;
    const P = this.params;
    const eps = 1e-4;
    const n = this.agents.length;

    // Smooth onset ramp for external reality wave after t = 0.6s so user sees calm -> transition
    const shockRamp = 1 / (1 + Math.exp(-3.2 * (this.t - 0.85)));
    const realityVal = -1.0 * shockRamp;
    const spiritVal = 1.0;

    // 1. Compute unit-level and whole-level standing-weighted fields
    const unitWsum = new Float64Array(N_UNITS);
    const unitSsum = new Float64Array(N_UNITS);
    const unitPsum = new Float64Array(N_UNITS);
    const unitXsum = new Float64Array(N_UNITS);
    const unitYsum = new Float64Array(N_UNITS);
    const unitVxSum = new Float64Array(N_UNITS);
    const unitVySum = new Float64Array(N_UNITS);

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const w = Math.max(0, a.standing);
      const u = a.unitId;
      unitWsum[u] += w;
      unitSsum[u] += w * a.expression;
      unitPsum[u] += w * a.policing;
      unitXsum[u] += w * a.x;
      unitYsum[u] += w * a.y;
      unitVxSum[u] += w * a.vx;
      unitVySum[u] += w * a.vy;
    }

    const sUnit = new Float64Array(N_UNITS);
    const pUnit = new Float64Array(N_UNITS);
    const cxUnit = new Float64Array(N_UNITS);
    const cyUnit = new Float64Array(N_UNITS);
    const vxUnit = new Float64Array(N_UNITS);
    const vyUnit = new Float64Array(N_UNITS);

    let wholeWsum = 0;
    let wholeSsum = 0;
    let wholePsum = 0;
    for (let u = 0; u < N_UNITS; u++) {
      const denom = unitWsum[u] + eps;
      sUnit[u] = unitSsum[u] / denom;
      pUnit[u] = unitPsum[u] / denom;
      cxUnit[u] = unitWsum[u] > 0.05 ? unitXsum[u] / denom : this.units[u].slotX;
      cyUnit[u] = unitWsum[u] > 0.05 ? unitYsum[u] / denom : this.units[u].slotY;
      vxUnit[u] = unitVxSum[u] / denom;
      vyUnit[u] = unitVySum[u] / denom;

      const Wu = Math.max(0, this.units[u].standing);
      wholeWsum += Wu * unitWsum[u];
      wholeSsum += Wu * unitSsum[u];
      wholePsum += Wu * unitPsum[u];
    }

    const sWhole = wholeSsum / (wholeWsum + eps);
    const pWhole = wholePsum / (wholeWsum + eps);

    // Leave-one-out unit-vs-whole consensus & policing
    const sWholeLooU = new Float64Array(N_UNITS);
    const pWholeLooU = new Float64Array(N_UNITS);
    for (let u = 0; u < N_UNITS; u++) {
      let ws = 0;
      let ss = 0;
      let ps = 0;
      for (let v = 0; v < N_UNITS; v++) {
        if (v === u) continue;
        const Wv = Math.max(0, this.units[v].standing);
        ws += Wv;
        ss += Wv * sUnit[v];
        ps += Wv * pUnit[v];
      }
      sWholeLooU[u] = ws > eps ? ss / ws : sWhole;
      pWholeLooU[u] = ws > eps ? ps / ws : pWhole;
    }

    // Per-unit weighted RMS dissent & whole weighted RMS dissent
    const dissentUnit = new Float64Array(N_UNITS);
    let wholeVarNum = 0;
    for (let u = 0; u < N_UNITS; u++) {
      let vNum = 0;
      for (const id of this.units[u].memberIds) {
        const a = this.agents[id];
        const w = Math.max(0, a.standing);
        const du = a.expression - sUnit[u];
        vNum += w * du * du;
        const dw = a.expression - sWhole;
        wholeVarNum += w * Math.max(0, this.units[u].standing) * dw * dw;
      }
      dissentUnit[u] = Math.sqrt(vNum / (unitWsum[u] + eps) + 0.04 * 0.04) - 0.04;
    }
    const dissentWhole = Math.sqrt(wholeVarNum / (wholeWsum + eps) + 0.04 * 0.04) - 0.04;

    // 2. Compute topological k-nearest neighbors & integrate each agent's Active Inference step
    const nextB = new Float64Array(n);
    const nextS = new Float64Array(n);
    const nextW = new Float64Array(n);
    const nextP = new Float64Array(n);
    const nextVx = new Float64Array(n);
    const nextVy = new Float64Array(n);
    const nextX = new Float64Array(n);
    const nextY = new Float64Array(n);

    const piAlignKin = 0.9 + 4.4 * P.socialAlignment;
    const piCohKin = 0.65 + 1.55 * P.socialAlignment;
    const piSpirit = P.normativeSpirit > 0.03 ? 0.3 + 5.8 * P.normativeSpirit * P.normativeSpirit : 0.0;
    const piUnitSoc = 0.8 + 4.2 * P.socialAlignment;
    const piWholeSoc =
      P.unitSpecialization > 0.35
        ? 0.35 * (1 - 0.7 * P.unitSpecialization)
        : 0.4 + 2.4 * P.socialAlignment * (0.4 + 0.6 * P.normativeSpirit);
    const piSelf = 2.8 * P.selfAutonomy;
    const piMem = P.policing > 0.03 ? 0.6 + 5.6 * P.policing * (0.4 + 0.6 * P.exclusivity) : 0.0;
    const piAuth = 2.2;
    const repAmt = clamp(P.outgroupRepulsion ?? 0, 0, 1);
    const echoAmt = clamp(P.selectiveAttention ?? 0, 0, 1);
    const TRIBE_GAMMA = 2.0;
    const SIGMA_REP = 0.65;

    // Emergent bipolar tribe poles (Unit 2 Blue / Left vs Unit 0 Red / Right) with spontaneous symmetry breaking
    const rawDiff = sUnit[0] - sUnit[2];
    const symBreak = repAmt > 0.05 && Math.abs(rawDiff) < 0.30 ? 0.34 * repAmt : 0;
    const tribePoleA = clamp(sUnit[2] - symBreak, -1.0, 1.0); // Blue / Left pole
    const tribePoleB = clamp(sUnit[0] + symBreak, -1.0, 1.0); // Red / Right pole
    const piTribe = repAmt > 0.02 ? 5.6 * repAmt * (1 - 0.55 * P.normativeSpirit) : 0.0;
    const poleGapSq = (tribePoleB - tribePoleA) * (tribePoleB - tribePoleA);
    const tribeBaseline =
      piTribe > 0
        ? -(1 / TRIBE_GAMMA) * Math.log(1 + Math.exp(-0.5 * TRIBE_GAMMA * piTribe * poleGapSq))
        : 0;

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const u = a.unitId;
      const w = clamp(a.standing, 0, 1);
      const Wu = clamp(this.units[u].standing, 0, 1);
      const wWhole = w * Wu;
      const tauEff = P.normativeSpirit * wWhole; // Morphogenetic lock-in vanishes automatically if w -> 0 or Wu -> 0!

      // Leave-one-out within unit u
      const looDen = Math.max(unitWsum[u] - w, 0) + eps;
      const sUnitLoo = unitWsum[u] - w > 0.05 ? (unitSsum[u] - w * a.expression) / looDen : sUnit[u];
      const pUnitLoo = unitWsum[u] - w > 0.05 ? (unitPsum[u] - w * a.policing) / looDen : 0;

      // Direct sensory precision from ambient reality, pinned focal/unit awakening, and live Beacon
      let piExt = 0.04 + 4.8 * P.realityAccess * P.realityAccess;
      let beaconAvoidX = 0;
      let beaconAvoidY = 0;
      let sensoryFlash = 0;

      if (i === P.focalNodeId && P.focalEvidence > 0) {
        // Scales smoothly from sub-threshold PIMO (focalEvidence ~ 0.65) to super-threshold exit (~ 0.95)
        const ev = Math.exp(0.2 + 3.6 * P.focalEvidence) - 1.22;
        piExt += Math.max(0, ev) * shockRamp;
        sensoryFlash = Math.max(sensoryFlash, P.focalEvidence * shockRamp);
      }

      if (u === P.awakenedUnitId) {
        piExt += 9.5 * shockRamp;
        sensoryFlash = Math.max(sensoryFlash, 0.9 * shockRamp);
      }

      if (P.beaconActive) {
        const dxB = a.x - P.beaconX;
        const dyB = a.y - P.beaconY;
        const distSq = dxB * dxB + dyB * dyB;
        const r = Math.max(0.08, P.beaconRadius);
        const prox = Math.exp(-distSq / (2 * r * r));
        if (prox > 0.04) {
          const sig = P.beaconStrength * prox;
          sensoryFlash = Math.max(sensoryFlash, clamp(sig, 0, 1));
          if (P.beaconMode === "predator") {
            // Boundary birds directly sense the predator & steer sharply away (high surprise!)
            const dist = Math.sqrt(distSq) + 1e-4;
            const avoidGain = 3.6 * sig;
            beaconAvoidX = (dxB / dist) * avoidGain;
            beaconAvoidY = (dyB / dist) * avoidGain;
            piExt += 8.5 * sig;
          } else {
            // Reality Beacon floods nearby tree nodes with direct empirical reality precision
            piExt += 14.0 * sig;
          }
        }
      }
      a.sensorySignal = sensoryFlash;

      // --- Topological k-nearest neighbor sensory field ---
      const dists: Array<{ j: number; d2: number; compat: number }> = [];
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy;

        // Blanket compatibility: ejected nodes decouple from inside nodes; schismed units flock with own unit;
        // bottom-up selective attention smoothly gates out discordant peers into echo chambers!
        let compat = 1.0;
        if (P.normativeSpirit > 0.1 || P.unitSpecialization > 0.25 || repAmt > 0.05) {
          const sameU = b.unitId === u;
          const bOut = b.standing < 0.25;
          const aOut = w < 0.25;
          if (aOut !== bOut) {
            compat = 0.02;
          } else if (!sameU) {
            const WuB = this.units[b.unitId].standing;
            compat = Math.max(0.05, Wu * WuB * (1 - 0.75 * Math.max(P.unitSpecialization, repAmt * 0.85)));
          }
        }
        if (echoAmt > 0.02) {
          const sDiff = a.expression - b.expression;
          compat *= Math.exp(-4.5 * echoAmt * sDiff * sDiff);
        }
        dists.push({ j, d2, compat });
      }
      dists.sort((p1, p2) => p1.d2 - p2.d2);
      const topK = dists.slice(0, K_NEIGHBORS);
      a.neighbors = topK.filter((nb) => nb.compat > 0.25 && nb.d2 < 0.22).map((nb) => nb.j);

      // Local neighbor kinetic averages + short-range collision avoidance
      let nbW = 0;
      let nbVx = 0;
      let nbVy = 0;
      let nbX = 0;
      let nbY = 0;
      let nbS = 0;
      let sepX = 0;
      let sepY = 0;
      const rSep = 0.088;

      for (const nb of topK) {
        const b = this.agents[nb.j];
        const cw = nb.compat;
        nbW += cw;
        nbVx += cw * b.vx;
        nbVy += cw * b.vy;
        nbX += cw * b.x;
        nbY += cw * b.y;
        nbS += cw * b.expression;

        const d = Math.sqrt(nb.d2) + 1e-4;
        if (d < rSep) {
          const push = (1 / d - 1 / rSep) * 0.065;
          sepX -= ((b.x - a.x) / d) * push;
          sepY -= ((b.y - a.y) / d) * push;
        }
      }

      const avgVx = nbW > eps ? nbVx / nbW : a.vx;
      const avgVy = nbW > eps ? nbVy / nbW : a.vy;
      const avgX = nbW > eps ? nbX / nbW : a.x;
      const avgY = nbW > eps ? nbY / nbW : a.y;
      const avgNbS = nbW > eps ? nbS / nbW : sUnitLoo;

      // --- 2A. Epistemic Belief Gradient Descent: db/dt = -k_b * dF/db ---
      const specTarget = UNIT_META[u].specializedTarget;
      const piSpec = P.unitSpecialization > 0.05 ? 3.2 * P.unitSpecialization : 0.0;

      // In pure murmuration (tau ~ 0), social belief propagates through topological neighbors!
      const flatFrac = 1 - clamp(P.normativeSpirit * 1.4, 0, 1);
      const socialTarget = flatFrac * avgNbS + (1 - flatFrac) * sUnitLoo;

      const piUnitEff = piUnitSoc * (w * w);
      const echoWholeGate =
        (echoAmt > 0.02 ? Math.exp(-3.8 * echoAmt * (a.expression - sWhole) ** 2) : 1.0) *
        (1 - 0.75 * repAmt * (1 - P.normativeSpirit));
      const piWholeEff = piWholeSoc * (wWhole * wWhole) * echoWholeGate;
      const piSpiritEff = piSpirit * (wWhole * wWhole);

      // Measure mean selective-attention gate to out-of-unit peers (for Layer 2 / telemetry)
      let outGateSum = 0;
      let outGateCnt = 0;
      for (let j = 0; j < n; j++) {
        if (this.agents[j].unitId === u) continue;
        const sd = a.expression - this.agents[j].expression;
        outGateSum += echoAmt > 0.02 ? Math.exp(-4.5 * echoAmt * sd * sd) : 1.0;
        outGateCnt += 1;
      }
      const echoGateMean = outGateCnt > 0 ? outGateSum / outGateCnt : 1.0;

      // Exact mixture-of-tribes double-well free energy force: -dF_tribes/db
      let fTribe = 0;
      if (piTribe > 0) {
        const eA = 0.5 * piTribe * (a.belief - tribePoleA) ** 2;
        const eB = 0.5 * piTribe * (a.belief - tribePoleB) ** 2;
        const qA = 1 / (1 + Math.exp(clamp(TRIBE_GAMMA * (eA - eB), -30, 30)));
        const qB = 1 - qA;
        fTribe = -piTribe * (qA * (a.belief - tribePoleA) + qB * (a.belief - tribePoleB));
      }

      // Smooth Gaussian out-group repulsion: V_rep(b) = 0.5 * piRep * exp(-(b - repTarget)^2 / (2*sigma^2))
      const repTarget =
        u === 0
          ? tribePoleA
          : u === 2
            ? tribePoleB
            : a.belief >= 0
              ? tribePoleA
              : tribePoleB;
      const piRep = repAmt > 0.02 ? (u === 1 ? 0.85 : 2.2) * repAmt * (1 - 0.55 * P.normativeSpirit) : 0.0;
      let fRep = 0;
      if (piRep > 0) {
        const dRep = a.belief - repTarget;
        const repExp = Math.exp(-(dRep * dRep) / (2 * SIGMA_REP * SIGMA_REP));
        fRep = piRep * (dRep / (SIGMA_REP * SIGMA_REP)) * repExp;
      }

      const fExt = -piExt * (a.belief - realityVal);
      const fSelf = -piSelf * (a.belief - this.selfTargets[i]);
      const fSpec = -piSpec * (a.belief - specTarget);
      const fUnit = -piUnitEff * (a.belief - socialTarget);
      const fWhole = -piWholeEff * (a.belief - sWhole);
      const fSpirit = -piSpiritEff * (a.belief - spiritVal);

      const dFdb = -(fExt + fSelf + fSpec + fUnit + fWhole + fSpirit + fTribe + fRep) + 0.04 * a.belief;

      // Smooth damped gradient descent on private belief
      const bNext = clamp(a.belief - dt * 1.35 * dFdb, -1.15, 1.15);

      // --- 2B. Public Expression / Mask Gradient Descent: ds/dt = -k_s * dF/ds ---
      // Bimodal collective membrane threat: vanishes cleanly when w -> 0!
      const polThreat = 0.68 + 1.75 * (pUnitLoo + 0.35 * Wu * pWhole);
      const memWeight = piMem * (w * w) * (polThreat * polThreat);
      // Target of public conformity: unit consensus (with whole anchor only when unit stays aligned)
      const conformTarget =
        P.normativeSpirit > 0.3 && Wu > 0.4
          ? 0.72 * sUnitLoo + 0.28 * sWhole
          : sUnitLoo;

      const fAuth = -piAuth * (a.expression - bNext);
      const fMem = -memWeight * (a.expression - conformTarget);
      const dFds = -(fAuth + fMem);
      const sNext = clamp(a.expression - dt * 1.65 * dFds, -1.15, 1.15);

      // --- 2C. Active Peer Policing Gradient Descent: dp/dt = -k_p * dF/dp ---
      // Perceived dissent weighted by own membership w_i; subsides cleanly once deviant is ejected!
      const perceivedDissent =
        w * (0.72 * dissentUnit[u] + 0.55 * Wu * dissentWhole) / (1 + 2.0 * (0.5 * a.policing + 0.5 * pWhole));
      const pTarget =
        P.policing > 0.04 ? clamp((3.1 * P.policing * perceivedDissent - 0.06) * 4.0, 0, 2.4) : 0;
      const pNext = clamp(a.policing + dt * 2.4 * (pTarget - a.policing), 0, 2.4);

      // --- 2D. Individual-to-Unit Bimodal Membrane Dynamics: dw/dt ---
      const devInd = sNext - sUnitLoo;
      const dev2 = devInd * devInd;
      const dev4 = dev2 * dev2;
      const th4 = 0.56 ** 4;
      const openReinc = 0.55 * (1 - P.policing) * (1 - P.exclusivity);
      const reincCoeff = 0.22 * Math.exp(-dev2 / (2 * 0.28 * 0.28)) + openReinc;
      const reinc = reincCoeff * (1 - w);
      const polPressure = (pUnitLoo + 0.45 * Wu * pWhole) * (0.45 + 0.55 * P.exclusivity);
      const ostracCoeff = 5.2 * P.policing * polPressure * (dev4 / (dev4 + th4));
      const ostrac = ostracCoeff * w;
      const dwDt = reinc - ostrac;
      const wNext = clamp(w + dt * dwDt, 0, 1);

      // --- 2E. Spatial / Kinetic Active Inference Force: dv/dt = -dF_kin/dv ---
      const flockFactor = 1 - 0.88 * tauEff;
      const alignX = flockFactor * piAlignKin * (avgVx - a.vx);
      const alignY = flockFactor * piAlignKin * (avgVy - a.vy);
      const cohX = flockFactor * piCohKin * (avgX - a.x);
      const cohY = flockFactor * piCohKin * (avgY - a.y);
      const sepFx = sepX * 6.0;
      const sepFy = sepY * 6.0;
      let morphX = 0;
      let morphY = 0;

      let ax = alignX + cohX + sepFx;
      let ay = alignY + cohY + sepFy;

      // 2) Friston Morphogenesis: internalized tree slot attraction weighted by tauEff = spirit * w * Wu
      if (tauEff > 0.01) {
        const kMorph = 7.5 * tauEff;
        // Slight outward strain pull if experiencing PIMO mask gap (the physical feel of tethering!)
        const pimoPull = Math.abs(sNext - bNext) * 0.045 * (a.treeSlotX >= 0 ? 1 : -1);
        morphX = kMorph * (a.treeSlotX + pimoPull - a.x) - 3.6 * tauEff * a.vx;
        morphY = kMorph * (a.treeSlotY + Math.abs(sNext - bNext) * 0.03 - a.y) - 3.6 * tauEff * a.vy;
        ax += morphX;
        ay += morphY;
      }

      // 3) Millipus specialized arm coherence (gentle spatial differentiation without tree rigidity)
      if (P.unitSpecialization > 0.1 && P.normativeSpirit < 0.65) {
        const milli = millipusSlotFor(u, i % PER_UNIT);
        const kMilli = 1.6 * P.unitSpecialization * (1 - P.normativeSpirit);
        ax += kMilli * (milli.x - a.x) - 0.8 * kMilli * a.vx;
        ay += kMilli * (milli.y - a.y) - 0.8 * kMilli * a.vy;
      }

      // 3B) Tribal affective spatial sorting & out-group repulsion (continuous with Millipus & Cult!)
      if (repAmt > 0.03 && tauEff < 0.72) {
        const triScale = repAmt * (1 - tauEff);
        // Red (+1) gathers left matching Core Circle; Blue (-1) gathers right matching Outer Family; moderates hover center
        const campTargetX = clamp(-a.belief * 0.58, -0.62, 0.62);
        const campTargetY = Math.abs(a.belief) < 0.35 ? 0.14 : -0.02;
        ax += 1.45 * triScale * (campTargetX - a.x) - 0.65 * triScale * a.vx;
        ay += 0.95 * triScale * (campTargetY - a.y) - 0.55 * triScale * a.vy;
      }

      // 4) Excommunicated / Schismed freedom: once membrane bond snaps (w -> 0 or Wu -> 0), drift past membrane wall!
      if (P.normativeSpirit > 0.25 && w < 0.35) {
        // Gentle outward push away from the tree trunk into open sky + slight cruising lift
        const outDirX = a.x >= 0 ? 1 : -1;
        const distFromTree = Math.hypot(a.x, a.y + 0.05);
        if (distFromTree < 0.68) {
          ax += outDirX * 1.15 * (1 - w);
          ay += 0.35 * (1 - w);
        }
      }
      if (P.normativeSpirit > 0.25 && Wu < 0.35 && w >= 0.35) {
        // Entire schismed unit detaches sideways & glides cohesively together!
        const sideDir = u === 0 ? -1 : 1;
        if (Math.abs(a.x) < 0.72) {
          ax += sideDir * 0.65 * (1 - Wu);
        }
      }

      // 5) Predator avoidance / Reality Beacon interaction
      ax += beaconAvoidX;
      ay += beaconAvoidY;

      // 6) Smooth cruising speed homeostasis & organic sky banking (ONLY when flying: flockFactor > 0.25)
      if (flockFactor > 0.25) {
        const speed = Math.hypot(a.vx, a.vy) + 1e-4;
        const targetSpeed = (P.unitSpecialization > 0.45 ? 0.18 : 0.36) * flockFactor;
        const speedCorr = 2.8 * (targetSpeed - speed);
        ax += (a.vx / speed) * speedCorr;
        ay += (a.vy / speed) * speedCorr;

        // Gentle deterministic swirling curl (zero randomness) keeps the murmuration continuously wheeling
        const swirl = 0.28 * flockFactor * Math.sin(this.t * 0.55 + u * 0.7);
        ax += -a.vy * swirl;
        ay += a.vx * swirl;
      }

      // 7) Soft arena containment boundary (graceful banking turns, never rigid wall bounce)
      const bxLim = 0.84;
      const byLim = 0.49;
      if (a.x > bxLim) ax -= 5.5 * (a.x - bxLim);
      if (a.x < -bxLim) ax -= 5.5 * (a.x + bxLim);
      if (a.y > byLim) ay -= 5.5 * (a.y - byLim);
      if (a.y < -byLim) ay -= 5.5 * (a.y + byLim);

      // 8) Internal agonist-antagonist strain (residual free energy when competing pulls act at once!)
      const maskGapNow = Math.abs(sNext - bNext) / 2;
      const selfConflict = piSelf > 0.1 && piSpirit > 0.1 ? (piSelf * piSpirit) / (piSelf + piSpirit) * (spiritVal - this.selfTargets[i]) ** 2 * 0.25 : 0;
      const strain = clamp(maskGapNow * 1.4 + selfConflict * 0.35, 0, 1);
      a.strain = strain;

      const evalBeliefPotential = (bVal: number): number => {
        let val =
          0.5 * piExt * (bVal - realityVal) ** 2 +
          0.5 * piSelf * (bVal - this.selfTargets[i]) ** 2 +
          0.5 * piSpec * (bVal - specTarget) ** 2 +
          0.5 * piUnitEff * (bVal - socialTarget) ** 2 +
          0.5 * piWholeEff * (bVal - sWhole) ** 2 +
          0.5 * piSpiritEff * (bVal - spiritVal) ** 2;
        if (piTribe > 0) {
          const eA = 0.5 * piTribe * (bVal - tribePoleA) ** 2;
          const eB = 0.5 * piTribe * (bVal - tribePoleB) ** 2;
          const m = eA < eB ? eA : eB;
          const diff = Math.abs(eA - eB);
          const fTr = m - (1 / TRIBE_GAMMA) * Math.log(1 + Math.exp(-TRIBE_GAMMA * diff)) - tribeBaseline;
          val += Math.max(0, fTr);
        }
        if (piRep > 0) {
          const dr = bVal - repTarget;
          val += 0.5 * piRep * Math.exp(-(dr * dr) / (2 * SIGMA_REP * SIGMA_REP));
        }
        return val;
      };

      // Exact instantaneous variational free energy F_i
      a.freeEnergy =
        evalBeliefPotential(bNext) +
        0.5 * piAuth * (sNext - bNext) ** 2 +
        0.5 * memWeight * (sNext - conformTarget) ** 2;

      // Exact minimum achievable belief free energy F_min >= 0 (analytic when quadratic, grid-exact for double-well!)
      let beliefFloorF: number;
      if (piTribe === 0 && piRep === 0) {
        const sumPiB = piExt + piSelf + piSpec + piUnitEff + piWholeEff + piSpiritEff + 0.04;
        const bStar =
          (piExt * realityVal +
            piSelf * this.selfTargets[i] +
            piSpec * specTarget +
            piUnitEff * socialTarget +
            piWholeEff * sWhole +
            piSpiritEff * spiritVal) /
          sumPiB;
        beliefFloorF = evalBeliefPotential(bStar);
      } else {
        beliefFloorF = evalBeliefPotential(bNext);
        for (let k = 0; k <= 44; k++) {
          const bk = -1.1 + (k / 44) * 2.2;
          const fk = evalBeliefPotential(bk);
          if (fk < beliefFloorF) beliefFloorF = fk;
        }
      }

      const errExt = Math.abs(bNext - realityVal);
      const errUnit = Math.abs(bNext - socialTarget);
      const errWhole = Math.abs(bNext - sWhole);
      const errMask = Math.abs(sNext - bNext);
      const errHeading = Math.hypot(avgVx - a.vx, avgVy - a.vy);

      a.decomp = {
        kinAlign: { x: alignX, y: alignY },
        kinCoh: { x: cohX, y: cohY },
        kinSep: { x: sepFx, y: sepFy },
        kinMorph: { x: morphX, y: morphY },
        kinBeacon: { x: beaconAvoidX, y: beaconAvoidY },
        kinNet: { x: ax, y: ay },
        piExt,
        targetExt: realityVal,
        fExt,
        piSelf,
        targetSelf: this.selfTargets[i],
        fSelf,
        piSpec,
        targetSpec: specTarget,
        fSpec,
        piUnitEff,
        targetUnit: socialTarget,
        fUnit,
        piWholeEff,
        targetWhole: sWhole,
        fWhole,
        piSpiritEff,
        targetSpirit: spiritVal,
        fSpirit,
        piTribe,
        tribePoleA,
        tribePoleB,
        fTribe,
        piRep,
        repTarget,
        fRep,
        echoGateMean,
        dbDt: -1.35 * dFdb,
        piAuth,
        fAuth,
        piMemEff: memWeight,
        targetConform: conformTarget,
        fMem,
        dsDt: -1.65 * dFds,
        reincCoeff,
        ostracCoeff,
        dwDt,
        devInd,
        perceivedDissent,
        errExt,
        errUnit,
        errWhole,
        errMask,
        errHeading,
        xiExt: piExt * errExt,
        xiUnit: piUnitEff * errUnit,
        xiWhole: piWholeEff * errWhole,
        xiMask: memWeight * Math.abs(sNext - conformTarget),
        beliefFloorF,
      };

      const vxNew = clamp(a.vx + dt * ax, -0.75, 0.75);
      const vyNew = clamp(a.vy + dt * ay, -0.75, 0.75);
      const xNew = clamp(a.x + dt * vxNew, -0.96, 0.96);
      const yNew = clamp(a.y + dt * vyNew, -0.58, 0.58);

      nextB[i] = bNext;
      nextS[i] = sNext;
      nextW[i] = wNext;
      nextP[i] = pNext;
      nextVx[i] = vxNew;
      nextVy[i] = vyNew;
      nextX[i] = xNew;
      nextY[i] = yNew;
    }

    // 3. Unit-to-Whole Membrane Dynamics: dW_u/dt (Branch Schism!)
    for (let u = 0; u < N_UNITS; u++) {
      const unit = this.units[u];
      const Wu = clamp(unit.standing, 0, 1);
      const devU = sUnit[u] - sWholeLooU[u];
      const d2 = devU * devU;
      const d4 = d2 * d2;
      const th4 = 0.42 ** 4;
      const openReincU = 0.65 * (1 - P.policing) * (1 - P.exclusivity);
      const reincU = (0.14 * Math.exp(-d2 / (2 * 0.26 * 0.26)) + openReincU) * (1 - Wu);
      const schismRate = 2.8 * P.exclusivity * P.policing * (pWholeLooU[u] + 0.45 * pWhole);
      const ostracU = schismRate * (d4 / (d4 + th4)) * Wu;
      unit.standing = clamp(Wu + dt * (reincU - ostracU), 0, 1);

      // Smoothly move unit anchor between its morphogenetic tree slot (when attached) & member centroid (when schismed or flocking!)
      const attach = P.normativeSpirit * unit.standing;
      const targetX = attach * unit.slotX + (1 - attach) * cxUnit[u];
      const targetY = attach * unit.slotY + (1 - attach) * cyUnit[u];
      unit.x += dt * 4.2 * (targetX - unit.x);
      unit.y += dt * 4.2 * (targetY - unit.y);
      unit.vx = vxUnit[u];
      unit.vy = vyUnit[u];
    }

    // Commit synchronous state updates & update motion trails
    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      a.belief = nextB[i];
      a.expression = nextS[i];
      a.standing = nextW[i];
      a.policing = nextP[i];
      a.vx = nextVx[i];
      a.vy = nextVy[i];
      a.x = nextX[i];
      a.y = nextY[i];
      if (this.stepCount % 2 === 0) {
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > TRAIL_LEN) a.trail.shift();
      }
    }
  }

  private recomputeMetrics(): void {
    const P = this.params;
    const eps = 1e-4;
    const n = this.agents.length;

    // Unit summaries
    let wholeW = 0;
    let wholeS = 0;
    let wholeB = 0;
    let wholeVx = 0;
    let wholeVy = 0;
    let wholeX = 0;
    let wholeY = 0;

    for (let u = 0; u < N_UNITS; u++) {
      const unit = this.units[u];
      let wSum = 0;
      let sSum = 0;
      let bSum = 0;
      let pSum = 0;
      let vxSum = 0;
      let vySum = 0;
      for (const id of unit.memberIds) {
        const a = this.agents[id];
        const w = Math.max(0, a.standing);
        wSum += w;
        sSum += w * a.expression;
        bSum += w * a.belief;
        pSum += w * a.policing;
        vxSum += w * a.vx;
        vySum += w * a.vy;
      }
      unit.consensus = sSum / (wSum + eps);
      unit.meanBelief = bSum / (wSum + eps);
      unit.policing = pSum / (wSum + eps);
      unit.vx = vxSum / (wSum + eps);
      unit.vy = vySum / (wSum + eps);

      const Wu = Math.max(0, unit.standing);
      wholeW += Wu * wSum;
      wholeS += Wu * sSum;
      wholeB += Wu * bSum;
      wholeVx += Wu * vxSum;
      wholeVy += Wu * vySum;
      wholeX += Wu * wSum * unit.x;
      wholeY += Wu * wSum * unit.y;
    }

    const sWhole = wholeS / (wholeW + eps);
    const bWhole = wholeB / (wholeW + eps);
    const vxWhole = wholeVx / (wholeW + eps);
    const vyWhole = wholeVy / (wholeW + eps);
    const wholeSpeed = Math.hypot(vxWhole, vyWhole) + eps;

    // Smoothly blend kinetic heading alignment (in flock) with belief alignment (in collective/tree/tribes)
    const beliefWeight = clamp(
      0.25 + 0.75 * Math.max(P.normativeSpirit, P.unitSpecialization, P.outgroupRepulsion ?? 0),
      0.25,
      1.0,
    );
    const kinWeight = 1 - beliefWeight;

    let sumF = 0;
    let sumMask = 0;
    let sumPol = 0;
    let excommCnt = 0;
    let sumUnitAlign = 0;
    let varWholeB = 0;

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const unit = this.units[a.unitId];
      const sp = Math.hypot(a.vx, a.vy) + eps;
      const uSp = Math.hypot(unit.vx, unit.vy) + eps;

      const cosWhole = (a.vx * vxWhole + a.vy * vyWhole) / (sp * wholeSpeed);
      const cosUnit = (a.vx * unit.vx + a.vy * unit.vy) / (sp * uSp);
      const kinAlignWhole = clamp(0.5 * (1 + cosWhole), 0, 1);
      const kinAlignUnit = clamp(0.5 * (1 + cosUnit), 0, 1);

      const belAlignWhole = Math.exp(-0.85 * (a.belief - sWhole) ** 2);
      const belAlignUnit = Math.exp(-0.85 * (a.belief - unit.consensus) ** 2);

      a.alignWhole = clamp(beliefWeight * belAlignWhole + kinWeight * kinAlignWhole, 0, 1);
      a.alignUnit = clamp(beliefWeight * belAlignUnit + kinWeight * kinAlignUnit, 0, 1);
      a.maskGap = clamp(Math.abs(a.expression - a.belief) / 2, 0, 1);

      sumF += a.freeEnergy;
      sumMask += a.maskGap;
      sumPol += a.policing;
      sumUnitAlign += a.alignUnit;
      varWholeB += (a.belief - bWhole) ** 2;
      if (a.standing < 0.20) excommCnt += 1;
    }

    let schismCnt = 0;
    let meanWUnit = 0;
    for (let u = 0; u < N_UNITS; u++) {
      const unit = this.units[u];
      unit.alignWhole = Math.exp(-0.85 * (unit.meanBelief - sWhole) ** 2);
      let sumA = 0;
      let cnt = 0;
      for (const id of unit.memberIds) {
        if (this.agents[id].standing >= 0.25) {
          sumA += this.agents[id].alignUnit;
          cnt += 1;
        }
      }
      unit.cohesion = cnt > 0 ? sumA / cnt : 0;
      meanWUnit += unit.standing / N_UNITS;
      if (unit.standing < 0.25) schismCnt += 1;
    }

    const consensusLevel = Math.exp(-1.4 * (varWholeB / n));
    const meanUnitAlign = sumUnitAlign / n;
    const meanMask = sumMask / n;
    // Coherence = local bundle alignment penalized by internal PIMO strain (does NOT require global consensus!)
    const coherence = clamp(meanUnitAlign * (1 - 0.65 * meanMask), 0, 1);

    // Emergent Hierarchy Index H in [0, 1]: high ONLY when normative spirit dominates, self is attenuated, and units are locked
    const hierarchyIndex = clamp(
      P.normativeSpirit * (0.45 + 0.35 * (1 - P.selfAutonomy) + 0.20 * P.exclusivity) * meanWUnit * (1 - 0.6 * P.unitSpecialization),
      0,
      1,
    );

    // Emergent Bipolar Tribal Polarization & Epistemic Closure indices
    const stdB = Math.sqrt(varWholeB / n);
    const bipolarSpread = clamp((stdB / 0.72) * (1 - 0.65 * Math.abs(bWhole)), 0, 1);
    const repP = clamp(P.outgroupRepulsion ?? 0, 0, 1);
    const echoP = clamp(P.selectiveAttention ?? 0, 0, 1);
    const polarization = clamp(bipolarSpread * (0.28 + 0.72 * Math.max(repP, echoP)), 0, 1);
    const echoClosure = clamp(
      0.55 * P.exclusivity * P.normativeSpirit +
        0.30 * Math.min(1, sumPol / n) +
        0.55 * echoP * (1 - 0.35 * P.normativeSpirit),
      0,
      1,
    );

    let regimeLabel = "Transitional";
    if (schismCnt > 0) {
      regimeLabel = "Branch Schism";
    } else if (hierarchyIndex > 0.56) {
      regimeLabel = "Totalizing Cult";
    } else if (polarization > 0.44) {
      regimeLabel = "Political Tribes";
    } else if (coherence > 0.65 && consensusLevel < 0.78 && hierarchyIndex < 0.35) {
      regimeLabel = "Millipus";
    } else if (hierarchyIndex < 0.25 && polarization < 0.30) {
      regimeLabel = "Murmuration";
    }

    const wholeTargetX = P.normativeSpirit * CROWN_X + (1 - P.normativeSpirit) * (wholeX / (wholeW + eps));
    const wholeTargetY = P.normativeSpirit * CROWN_Y + (1 - P.normativeSpirit) * (wholeY / (wholeW + eps));

    this.whole = {
      x: wholeTargetX,
      y: wholeTargetY,
      consensus: sWhole,
      meanBelief: bWhole,
      coherence,
      consensusLevel,
      hierarchyIndex,
      polarization,
      echoClosure,
      regimeLabel,
      meanFreeEnergy: sumF / n,
      meanMaskGap: meanMask,
      meanPolicing: sumPol / n,
      excommunicatedCount: excommCnt,
      schismUnitCount: schismCnt,
    };
  }

  private detectEvents(): void {
    if (!this.firedFlags.policing && this.whole.meanPolicing > 0.22) {
      this.firedFlags.policing = true;
      this.events.push({
        t: this.t,
        step: this.stepCount,
        kind: "policing",
        label: "Peer policing surges",
      });
    }
    if (!this.firedFlags.excomm && this.whole.excommunicatedCount > 0 && this.params.focalStartStanding > 0.5) {
      this.firedFlags.excomm = true;
      this.events.push({
        t: this.t,
        step: this.stepCount,
        kind: "excommunication",
        label: "Membrane ruptures — member ejected",
      });
    }
    if (!this.firedFlags.schism && this.whole.schismUnitCount > 0) {
      this.firedFlags.schism = true;
      this.events.push({
        t: this.t,
        step: this.stepCount,
        kind: "schism",
        label: "Branch schism — inner unit detaches",
      });
    }
    if (
      this.firedFlags.excomm &&
      !this.firedFlags.calmAfterEject &&
      this.whole.meanPolicing < 0.08
    ) {
      this.firedFlags.calmAfterEject = true;
      this.events.push({
        t: this.t,
        step: this.stepCount,
        kind: "calm",
        label: "Core heals back to calm orthodoxy",
      });
    }
  }

  public snapshot(): RealmSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      whole: { ...this.whole },
      units: this.units.map((u) => ({ ...u, memberIds: [...u.memberIds] })),
      agents: this.agents.map((a) => ({
        ...a,
        trail: a.trail.map((pt) => ({ ...pt })),
        neighbors: [...a.neighbors],
        decomp: {
          ...a.decomp,
          kinAlign: { ...a.decomp.kinAlign },
          kinCoh: { ...a.decomp.kinCoh },
          kinSep: { ...a.decomp.kinSep },
          kinMorph: { ...a.decomp.kinMorph },
          kinBeacon: { ...a.decomp.kinBeacon },
          kinNet: { ...a.decomp.kinNet },
        },
      })),
      beacon: {
        active: this.params.beaconActive,
        mode: this.params.beaconMode,
        x: this.params.beaconX,
        y: this.params.beaconY,
        radius: this.params.beaconRadius,
      },
    };
  }

  private recordSnapshot(): void {
    this.history.push(this.snapshot());
    if (this.history.length > MAX_HISTORY) {
      this.history.shift();
    }
  }
}
