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
import { emptyPlan, evaluateAgentEFE } from "./efePlanner";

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
    bmsDeltaF: 0,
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
    plan: emptyPlan(),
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

export const STRIKE_RADIUS = 0.088;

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
  private noiseRand: () => number = mulberry32(1337);
  // Autonomous hunting predator physics (external Generative Process)
  private predX = 0.22;
  private predY = 0.0;
  private predVx = -0.18;
  private predVy = 0.08;
  private predTargetId = -1;
  private predCooldown = 0;
  private predAttackFlash = 0;
  private beaconDragged = false;
  // Movable collective morphogenetic frame driven strictly by upward threat errors
  private wholeOffsetX = 0;
  private wholeOffsetY = 0;
  private wholeVelX = 0;
  private wholeVelY = 0;
  private unitEvadeX = [0, 0, 0];
  private unitEvadeY = [0, 0, 0];
  // Cached G(pi) anticipatory steering & social modulation per agent (updated once per step!)
  private planSteerX = new Float64Array(N_AGENTS);
  private planSteerY = new Float64Array(N_AGENTS);
  private planMaskBias = new Float64Array(N_AGENTS);
  private planInvestBoost = new Float64Array(N_AGENTS);
  // Pre-allocated scratch buffers to eliminate per-substep TypedArray GC churn
  private scratchUnitWsum = new Float64Array(N_UNITS);
  private scratchUnitAlive = new Float64Array(N_UNITS);
  private scratchUnitSsum = new Float64Array(N_UNITS);
  private scratchUnitPsum = new Float64Array(N_UNITS);
  private scratchUnitXsum = new Float64Array(N_UNITS);
  private scratchUnitYsum = new Float64Array(N_UNITS);
  private scratchUnitVxSum = new Float64Array(N_UNITS);
  private scratchUnitVySum = new Float64Array(N_UNITS);
  private scratchSUnit = new Float64Array(N_UNITS);
  private scratchPUnit = new Float64Array(N_UNITS);
  private scratchCxUnit = new Float64Array(N_UNITS);
  private scratchCyUnit = new Float64Array(N_UNITS);
  private scratchVxUnit = new Float64Array(N_UNITS);
  private scratchVyUnit = new Float64Array(N_UNITS);
  private scratchSWholeLoo = new Float64Array(N_UNITS);
  private scratchPWholeLoo = new Float64Array(N_UNITS);
  private scratchDissentUnit = new Float64Array(N_UNITS);
  private scratchNextB = new Float64Array(N_AGENTS);
  private scratchNextS = new Float64Array(N_AGENTS);
  private scratchNextW = new Float64Array(N_AGENTS);
  private scratchNextP = new Float64Array(N_AGENTS);
  private scratchNextVx = new Float64Array(N_AGENTS);
  private scratchNextVy = new Float64Array(N_AGENTS);
  private scratchNextX = new Float64Array(N_AGENTS);
  private scratchNextY = new Float64Array(N_AGENTS);
  private firedFlags = {
    policing: false,
    excomm: false,
    schism: false,
    calmAfterEject: false,
    firstCasualty: false,
    disintegrated: false,
  };

  constructor(initialParams: RealmParams, seed = 42) {
    this.params = { ...initialParams };
    this.whole = this.makeInitialWhole();
    this.reset(initialParams, seed);
  }

  private nextGaussian(): number {
    const u1 = Math.max(1e-7, this.noiseRand());
    const u2 = this.noiseRand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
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
      aliveCount: N_AGENTS,
      meanIntegrity: 1,
      evasionOpenness: 1,
    };
  }

  public setBeaconDragged(dragging: boolean, x?: number, y?: number): void {
    this.beaconDragged = dragging;
    if (x !== undefined && y !== undefined) {
      this.predVx = clamp((x - this.predX) * 10, -0.7, 0.7);
      this.predVy = clamp((y - this.predY) * 10, -0.7, 0.7);
      this.predX = x;
      this.predY = y;
      this.params.beaconX = x;
      this.params.beaconY = y;
    }
  }

  public healAll(): void {
    for (let i = 0; i < this.agents.length; i++) {
      const a = this.agents[i];
      a.integrity = 1.0;
      a.alive = true;
      a.underAttack = false;
      if (a.standing < 0.1 && i !== this.params.focalNodeId) {
        a.standing = 1.0;
      }
    }
    this.firedFlags.firstCasualty = false;
    this.firedFlags.disintegrated = false;
    this.recomputeMetrics();
  }

  public setParams(next: Partial<RealmParams>): void {
    const prevFocalStand = this.params.focalStartStanding;
    const prevFocalId = this.params.focalNodeId;
    const prevBeaconActive = this.params.beaconActive;
    const prevBeaconMode = this.params.beaconMode;
    this.params = { ...this.params, ...next };

    if (next.beaconX !== undefined) this.predX = next.beaconX;
    if (next.beaconY !== undefined) this.predY = next.beaconY;
    // Turning predator off or switching to Reality heals casualties cleanly for new experiments
    if (
      (prevBeaconActive && this.params.beaconActive === false) ||
      (prevBeaconMode === "predator" && this.params.beaconMode === "reality")
    ) {
      this.healAll();
    }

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
    this.noiseRand = mulberry32(seed + 7919);
    this.predX = params.beaconX;
    this.predY = params.beaconY;
    this.predVx = -0.22;
    this.predVy = 0.10;
    this.predTargetId = -1;
    this.predCooldown = 0;
    this.predAttackFlash = 0;
    this.beaconDragged = false;
    this.wholeOffsetX = 0;
    this.wholeOffsetY = 0;
    this.wholeVelX = 0;
    this.wholeVelY = 0;
    this.unitEvadeX = [0, 0, 0];
    this.unitEvadeY = [0, 0, 0];
    this.planSteerX.fill(0);
    this.planSteerY.fill(0);
    this.planMaskBias.fill(0);
    this.planInvestBoost.fill(0);
    this.firedFlags = {
      policing: false,
      excomm: false,
      schism: false,
      calmAfterEject: false,
      firstCasualty: false,
      disintegrated: false,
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
          beliefVar: startInTree ? 0.12 : 0.42,
          expression: bInit,
          standing: w0,
          policing: 0,
          alignWhole: 1,
          alignUnit: 1,
          maskGap: 0,
          freeEnergy: 0,
          strain: 0,
          sensorySignal: 0,
          integrity: 1.0,
          alive: true,
          underAttack: false,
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
    const planThisStep = Boolean(this.params.enablePlanning) || this.stepCount % 4 === 0;
    for (let s = 0; s < subSteps; s++) {
      this.integrateStep(h, s === 0 && planThisStep, s === subSteps - 1);
    }
    this.stepCount += 1;
    // Append motion trails cleanly once every 2 steps (outside subSteps loop!)
    if (this.stepCount % 2 === 0) {
      for (let i = 0; i < this.agents.length; i++) {
        const a = this.agents[i];
        if (!a.alive) continue;
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > TRAIL_LEN) a.trail.shift();
      }
    }
    this.recomputeMetrics();
    this.detectEvents();
    // Record timeline history at ~10Hz (every 6th step) -> 3x less RAM/GC & 3x longer scrub replay!
    if (this.stepCount % 6 === 0) {
      this.recordSnapshot();
    }
  }

  private integrateStep(dt: number, runPlan: boolean, recordDecomp: boolean): void {
    this.t += dt;
    const P = this.params;
    const eps = 1e-4;
    const n = this.agents.length;

    // Smooth onset ramp for external reality wave after t = 0.6s so user sees calm -> transition
    const shockRamp = 1 / (1 + Math.exp(-3.2 * (this.t - 0.85)));
    const realityVal = -1.0 * shockRamp;
    const spiritVal = 1.0;

    // 0. External Generative Process: Autonomous Hunting Predator (stalks slow/isolated prey; confused by fast aligned flocks!)
    const pureAIF = Boolean(P.pureAIF);
    const predActive = P.beaconActive && P.beaconMode === "predator";
    const autoHunt = predActive && P.predatorAutoHunt !== false && !this.beaconDragged;
    this.predAttackFlash = Math.max(0, this.predAttackFlash - dt * 3.2);
    if (this.predCooldown > 0) this.predCooldown = Math.max(0, this.predCooldown - dt);

    if (predActive) {
      if (autoHunt) {
        // Choose most vulnerable living target (prefers close, slow/pinned, or isolated stragglers!)
        let bestTarget = -1;
        let bestScore = -1e9;
        for (let i = 0; i < n; i++) {
          const a = this.agents[i];
          if (!a.alive) continue;
          const dist = Math.hypot(a.x - this.predX, a.y - this.predY);
          const sp = Math.hypot(a.vx, a.vy);
          // Biological confusion effect: fast, synchronized flock members are harder to lock onto than pinned/isolated targets
          const syncConfusion = sp > 0.18 && a.neighbors.length >= 3 && a.alignUnit > 0.78 ? 0.55 : 0;
          const keepBonus = i === this.predTargetId ? 0.18 : 0;
          const score = -dist * 1.45 - sp * 1.15 - syncConfusion + keepBonus;
          if (score > bestScore) {
            bestScore = score;
            bestTarget = i;
          }
        }
        this.predTargetId = bestTarget;

        if (bestTarget >= 0) {
          const tgt = this.agents[bestTarget];
          const dx = tgt.x - this.predX;
          const dy = tgt.y - this.predY;
          const dist = Math.hypot(dx, dy) + 1e-4;
          const tgtSp = Math.hypot(tgt.vx, tgt.vy);
          // Confusion degrades pursuit precision when locked onto a fast aligned starling!
          const confused = tgtSp > 0.20 && tgt.neighbors.length >= 3 && tgt.alignUnit > 0.78;
          const maxPredSp = this.predCooldown > 0 ? 0.26 : confused ? 0.31 : 0.44;
          const turnGain = this.predCooldown > 0 ? 1.2 : confused ? 1.35 : 2.85;

          // After a strike, bank outward briefly before diving again; when closing in on unconfused prey, latch on to strike!
          let desVx: number;
          let desVy: number;
          if (this.predCooldown > 0) {
            desVx = -0.75 * (dx / dist) * maxPredSp;
            desVy = -0.75 * (dy / dist) * maxPredSp;
          } else if (dist < STRIKE_RADIUS * 1.5 && !confused) {
            // Engage & latch onto slow/pinned prey to deliver lethal strike instead of overshooting!
            desVx = tgt.vx + clamp(dx * 5.0, -maxPredSp, maxPredSp);
            desVy = tgt.vy + clamp(dy * 5.0, -maxPredSp, maxPredSp);
          } else {
            desVx = (dx / dist) * maxPredSp;
            desVy = (dy / dist) * maxPredSp;
          }
          const effTurn = dist < STRIKE_RADIUS * 1.5 && !confused ? 7.5 : turnGain;
          this.predVx += dt * effTurn * (desVx - this.predVx);
          this.predVy += dt * effTurn * (desVy - this.predVy);

          // Soft arena bounds for predator
          if (this.predX > 0.86) this.predVx -= dt * 3.0 * (this.predX - 0.86);
          if (this.predX < -0.86) this.predVx -= dt * 3.0 * (this.predX + 0.86);
          if (this.predY > 0.50) this.predVy -= dt * 3.0 * (this.predY - 0.50);
          if (this.predY < -0.50) this.predVy -= dt * 3.0 * (this.predY + 0.50);

          const pSp = Math.hypot(this.predVx, this.predVy) + 1e-4;
          if (pSp > maxPredSp) {
            this.predVx = (this.predVx / pSp) * maxPredSp;
            this.predVy = (this.predVy / pSp) * maxPredSp;
          }
          this.predX = clamp(this.predX + dt * this.predVx, -0.92, 0.92);
          this.predY = clamp(this.predY + dt * this.predVy, -0.54, 0.54);
          this.params.beaconX = this.predX;
          this.params.beaconY = this.predY;
        }
      } else {
        this.predTargetId = -1;
      }
    } else {
      this.predTargetId = -1;
    }

    // 1. Compute unit-level and whole-level standing-weighted fields (living agents only, zero-alloc scratch!)
    const unitWsum = this.scratchUnitWsum.fill(0);
    const unitAliveCnt = this.scratchUnitAlive.fill(0);
    const unitSsum = this.scratchUnitSsum.fill(0);
    const unitPsum = this.scratchUnitPsum.fill(0);
    const unitXsum = this.scratchUnitXsum.fill(0);
    const unitYsum = this.scratchUnitYsum.fill(0);
    const unitVxSum = this.scratchUnitVxSum.fill(0);
    const unitVySum = this.scratchUnitVySum.fill(0);

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      if (!a.alive) continue;
      const w = Math.max(0, a.standing);
      const u = a.unitId;
      unitAliveCnt[u] += 1;
      unitWsum[u] += w;
      unitSsum[u] += w * a.expression;
      unitPsum[u] += w * a.policing;
      unitXsum[u] += w * a.x;
      unitYsum[u] += w * a.y;
      unitVxSum[u] += w * a.vx;
      unitVySum[u] += w * a.vy;
    }

    const sUnit = this.scratchSUnit;
    const pUnit = this.scratchPUnit;
    const cxUnit = this.scratchCxUnit;
    const cyUnit = this.scratchCyUnit;
    const vxUnit = this.scratchVxUnit;
    const vyUnit = this.scratchVyUnit;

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
    const sWholeLooU = this.scratchSWholeLoo;
    const pWholeLooU = this.scratchPWholeLoo;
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
    const dissentUnit = this.scratchDissentUnit;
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
    const nextB = this.scratchNextB;
    const nextS = this.scratchNextS;
    const nextW = this.scratchNextW;
    const nextP = this.scratchNextP;
    const nextVx = this.scratchNextVx;
    const nextVy = this.scratchNextVy;
    const nextX = this.scratchNextX;
    const nextY = this.scratchNextY;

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

    // Emergent bipolar tribe poles (Unit 2 Blue / Left vs Unit 0 Red / Right)
    // In Pure AIF, natural Langevin sensory noise breaks symmetry instead of deterministic symBreak!
    const rawDiff = sUnit[0] - sUnit[2];
    const symBreak = !pureAIF && repAmt > 0.05 && Math.abs(rawDiff) < 0.30 ? 0.34 * repAmt : 0;
    const tribePoleA = clamp(sUnit[2] - symBreak, -1.0, 1.0); // Blue / Left pole
    const tribePoleB = clamp(sUnit[0] + symBreak, -1.0, 1.0); // Red / Right pole
    const piTribe = repAmt > 0.02 ? 5.6 * repAmt * (1 - 0.55 * P.normativeSpirit) : 0.0;
    const poleGapSq = (tribePoleB - tribePoleA) * (tribePoleB - tribePoleA);
    const tribeBaseline =
      piTribe > 0
        ? -(1 / TRIBE_GAMMA) * Math.log(1 + Math.exp(-0.5 * TRIBE_GAMMA * piTribe * poleGapSq))
        : 0;

    // Upward threat transmission openness: blind exclusive cults ignore outer alarms; open hierarchies coordinate evasion!
    const evasionOpenness = clamp(
      (0.06 + 0.94 * P.realityAccess) * (1 - 0.88 * P.exclusivity * P.normativeSpirit),
      0,
      1,
    );
    let wholeThreatX = 0;
    let wholeThreatY = 0;
    let wholeThreatW = 0;
    const unitThreatX = [0, 0, 0];
    const unitThreatY = [0, 0, 0];
    const unitThreatW = [0, 0, 0];

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const u = a.unitId;
      a.underAttack = false;

      if (!a.alive) {
        a.sensorySignal = 0;
        a.neighbors = [];
        a.decomp = emptyDecomp();
        nextB[i] = a.belief;
        nextS[i] = a.expression;
        nextW[i] = 0;
        nextP[i] = 0;
        nextVx[i] = a.vx * Math.exp(-dt * 4.0);
        nextVy[i] = a.vy * Math.exp(-dt * 4.0);
        nextX[i] = a.x + dt * nextVx[i];
        nextY[i] = a.y + dt * nextVy[i];
        continue;
      }

      const w = clamp(a.standing, 0, 1);
      const Wu = clamp(this.units[u].standing, 0, 1);
      const wWhole = w * Wu;
      // Structural disintegration when a unit loses >= 40% of its members under predator attack
      const unitSurvivalFrac = unitAliveCnt[u] / PER_UNIT;
      const unitDisintFactor = unitSurvivalFrac < 0.62 ? clamp(unitSurvivalFrac / 0.62, 0.15, 1) : 1.0;

      // Leave-one-out within unit u
      const looDen = Math.max(unitWsum[u] - w, 0) + eps;
      const sUnitLoo = unitWsum[u] - w > 0.05 ? (unitSsum[u] - w * a.expression) / looDen : sUnit[u];
      const pUnitLoo = unitWsum[u] - w > 0.05 ? (unitPsum[u] - w * a.policing) / looDen : 0;

      // Direct sensory precision from ambient reality, pinned focal/unit awakening, and live Beacon
      const planningOn = Boolean(P.enablePlanning);
      let piExt = 0.04 + 4.8 * P.realityAccess * P.realityAccess + (planningOn ? this.planInvestBoost[i] : 0);
      let beaconAvoidX = 0;
      let beaconAvoidY = 0;
      let sensoryFlash = 0;
      let predProx = 0;
      let indivEvadeScale = 1.0;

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
        const bxPos = predActive ? this.predX : P.beaconX;
        const byPos = predActive ? this.predY : P.beaconY;
        const dxB = a.x - bxPos;
        const dyB = a.y - byPos;
        const distSq = dxB * dxB + dyB * dyB;
        const dist = Math.sqrt(distSq) + 1e-4;
        const r = Math.max(0.08, P.beaconRadius);
        const prox = Math.exp(-distSq / (2 * r * r));
        if (prox > 0.04) {
          const sig = P.beaconStrength * prox;
          sensoryFlash = Math.max(sensoryFlash, clamp(sig, 0, 1));
          if (predActive) {
            predProx = sig;
            // True fountain-bank evasion: radial escape + perpendicular swerve away from predator's approach line!
            const rx = dxB / dist;
            const ry = dyB / dist;
            const pSpeed = Math.hypot(this.predVx, this.predVy);
            let tx = -ry;
            let ty = rx;
            if (pSpeed > 0.04) {
              // Pick the perpendicular side matching which side of the falcon's flight path the agent lies on
              const cross = this.predVx * dyB - this.predVy * dxB;
              const side = cross >= 0 ? 1 : -1;
              tx = (-this.predVy / pSpeed) * side;
              ty = (this.predVx / pSpeed) * side;
            }
            indivEvadeScale = clamp(
              1 - 0.88 * P.normativeSpirit * wWhole * (1 - Math.max(P.selfAutonomy, P.realityAccess * 0.75)),
              0.08,
              1.0,
            );
            const avoidGain = 5.4 * sig * indivEvadeScale;
            beaconAvoidX = (0.72 * rx + 0.65 * tx) * avoidGain;
            beaconAvoidY = (0.72 * ry + 0.65 * ty) * avoidGain;
            piExt += 9.5 * sig;

            // Transmit sensory threat error upward to Unit & Whole (gated by epistemic openness!)
            const upW = w * Wu * sig;
            unitThreatX[u] += rx * upW;
            unitThreatY[u] += ry * upW;
            unitThreatW[u] += upW;
            wholeThreatX += rx * upW;
            wholeThreatY += ry * upW;
            wholeThreatW += upW;
          } else {
            // Reality Beacon floods nearby tree nodes with direct empirical reality precision
            piExt += 14.0 * sig;
          }
        }

        // LETHAL STRIKE CONTACT: if predator catches agent inside STRIKE_RADIUS, drain real integrity!
        if (predActive && dist < STRIKE_RADIUS && (this.predCooldown <= 0 || this.beaconDragged)) {
          a.underAttack = true;
          this.predAttackFlash = 1.0;
          const mySp = Math.hypot(a.vx, a.vy);
          const alignedEvasion = mySp > 0.20 && a.neighbors.length >= 3 && a.alignUnit > 0.78;
          const damageRate = alignedEvasion ? 0.32 : 1.65;
          a.integrity = Math.max(0, a.integrity - dt * damageRate);
          sensoryFlash = 1.0;
          piExt += 18.0;
          if (a.integrity <= 0) {
            a.alive = false;
            a.standing = 0;
            this.predCooldown = this.beaconDragged ? 0 : 0.85;
            this.predTargetId = -1;
            const remaining = this.agents.filter((ag) => ag.alive).length;
            this.events.push({
              t: this.t,
              step: this.stepCount,
              kind: "shock",
              label: `Predator struck ${a.label} (${remaining}/${n} surviving)`,
            });
          }
        } else if (a.integrity < 1.0) {
          // Slow homeostatic recovery when safely clear of the strike zone
          a.integrity = Math.min(1.0, a.integrity + dt * 0.14);
        }
      } else if (a.integrity < 1.0) {
        a.integrity = Math.min(1.0, a.integrity + dt * 0.35);
      }

      a.sensorySignal = sensoryFlash;
      // Embodied self survival override under acute predator terror + unit disintegration weakens rigid slot pinning
      const selfEscape = clamp(P.selfAutonomy * predProx * 1.1, 0, 0.85);
      const tauEff = P.normativeSpirit * wWhole * unitDisintFactor * (1 - selfEscape);

      // --- Topological k-nearest neighbor sensory field ---
      const dists: Array<{ j: number; d2: number; compat: number }> = [];
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const b = this.agents[j];
        if (!b.alive) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy;

        // Blanket compatibility: ejected nodes decouple from inside nodes; schismed units flock with own unit;
        // bottom-up selective attention gates out discordant peers!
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
          // Pure AIF: exact Student-t / Gamma-Gaussian variational precision gate 1/(1 + alpha*e^2)
          // Scaffolded: exponential Gaussian gate
          compat *= pureAIF
            ? 1 / (1 + 14.0 * echoAmt * sDiff * sDiff)
            : Math.exp(-4.5 * echoAmt * sDiff * sDiff);
        }
        dists.push({ j, d2, compat });
      }
      dists.sort((p1, p2) => p1.d2 - p2.d2);
      const topK = dists.slice(0, K_NEIGHBORS);
      a.neighbors = topK.filter((nb) => nb.compat > 0.25 && nb.d2 < 0.22).map((nb) => nb.j);

      // Local neighbor kinetic averages + short-range collision avoidance
      // Alarmed boundary birds broadcast higher precision velocity cues (real starling agitation wave!)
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
        const alarmBoost = predActive && b.sensorySignal > 0.25 ? 1 + 2.4 * b.sensorySignal : 1.0;
        const cw = nb.compat * alarmBoost;
        nbW += cw;
        nbVx += cw * b.vx;
        nbVy += cw * b.vy;
        nbX += nb.compat * b.x;
        nbY += nb.compat * b.y;
        nbS += nb.compat * b.expression;

        const d = Math.sqrt(nb.d2) + 1e-4;
        if (d < rSep) {
          const push = (1 / d - 1 / rSep) * 0.065;
          sepX -= ((b.x - a.x) / d) * push;
          sepY -= ((b.y - a.y) / d) * push;
        }
      }
      const posW = topK.reduce((acc, nb) => acc + nb.compat, 0);

      const avgVx = nbW > eps ? nbVx / nbW : a.vx;
      const avgVy = nbW > eps ? nbVy / nbW : a.vy;
      const avgX = posW > eps ? nbX / posW : a.x;
      const avgY = posW > eps ? nbY / posW : a.y;
      const avgNbS = posW > eps ? nbS / posW : sUnitLoo;

      // --- 2A. Epistemic Belief Gradient Descent: db/dt = -k_b * dF/db ---
      const specTarget = UNIT_META[u].specializedTarget;
      const piSpec = P.unitSpecialization > 0.05 ? 3.2 * P.unitSpecialization : 0.0;

      // In pure murmuration (tau ~ 0), social belief propagates through topological neighbors!
      const flatFrac = 1 - clamp(P.normativeSpirit * 1.4, 0, 1);
      const socialTarget = flatFrac * avgNbS + (1 - flatFrac) * sUnitLoo;

      const piUnitEff = piUnitSoc * (w * w);
      const echoWholeGate =
        (echoAmt > 0.02
          ? pureAIF
            ? 1 / (1 + 12.0 * echoAmt * (a.expression - sWhole) ** 2)
            : Math.exp(-3.8 * echoAmt * (a.expression - sWhole) ** 2)
          : 1.0) *
        (1 - 0.75 * repAmt * (1 - P.normativeSpirit));
      const piWholeEff = piWholeSoc * (wWhole * wWhole) * echoWholeGate;
      const piSpiritEff = piSpirit * (wWhole * wWhole);

      // Measure mean selective-attention gate to out-of-unit peers (for Layer 2 / telemetry)
      let outGateSum = 0;
      let outGateCnt = 0;
      for (let j = 0; j < n; j++) {
        if (!this.agents[j].alive || this.agents[j].unitId === u) continue;
        const sd = a.expression - this.agents[j].expression;
        outGateSum +=
          echoAmt > 0.02
            ? pureAIF
              ? 1 / (1 + 14.0 * echoAmt * sd * sd)
              : Math.exp(-4.5 * echoAmt * sd * sd)
            : 1.0;
        outGateCnt += 1;
      }
      const echoGateMean = outGateCnt > 0 ? outGateSum / outGateCnt : 1.0;

      // Exact mixture-of-tribes double-well free energy force: -dF_tribes/db (Core Variational AIF!)
      let fTribe = 0;
      if (piTribe > 0) {
        const eA = 0.5 * piTribe * (a.belief - tribePoleA) ** 2;
        const eB = 0.5 * piTribe * (a.belief - tribePoleB) ** 2;
        const qA = 1 / (1 + Math.exp(clamp(TRIBE_GAMMA * (eA - eB), -30, 30)));
        const qB = 1 - qA;
        fTribe = -piTribe * (qA * (a.belief - tribePoleA) + qB * (a.belief - tribePoleB));
      }

      // Bolted-on Gaussian out-group repulsion (STRIPPED to 0 in Pure AIF mode!)
      const repTarget =
        u === 0
          ? tribePoleA
          : u === 2
            ? tribePoleB
            : a.belief >= 0
              ? tribePoleA
              : tribePoleB;
      const piRep =
        !pureAIF && repAmt > 0.02
          ? (u === 1 ? 0.85 : 2.2) * repAmt * (1 - 0.55 * P.normativeSpirit)
          : 0.0;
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
      const langevinB = pureAIF ? 0.032 * Math.sqrt(dt) * this.nextGaussian() : 0;

      // Smooth damped gradient descent on private belief
      const bNext = clamp(a.belief - dt * 1.35 * dFdb + langevinB, -1.15, 1.15);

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
      const planMemBonus = planningOn && w > 0.35 ? this.planMaskBias[i] * piMem * (w * w) * 0.45 : 0;
      const fMem = -(memWeight + planMemBonus) * (a.expression - conformTarget);
      const dFds = -(fAuth + fMem);
      const sNext = clamp(a.expression - dt * 1.65 * dFds, -1.15, 1.15);

      // --- 2C. Active Peer Policing: Pure -dF_pol/dp in Pure AIF vs proportional target in Scaffolded ---
      const rawDissentObs = w * (0.72 * dissentUnit[u] + 0.55 * Wu * dissentWhole);
      const perceivedDissent = rawDissentObs / (1 + 2.0 * (0.5 * a.policing + 0.5 * pWhole));
      let pNext: number;
      if (pureAIF) {
        // Pure Action Gradient Descent on F_pol(p) = 0.5*Pi_vig*(D / (1 + g*p))^2 + 0.5*lambda*p^2
        const piVig = P.policing > 0.04 ? 26.0 * P.policing * P.policing : 0;
        const gammaP = 1.6;
        const lambdaP = 0.72;
        const denomP = 1 + gammaP * a.policing;
        const dpDt = (piVig * gammaP * (rawDissentObs * rawDissentObs)) / (denomP * denomP * denomP) - lambdaP * a.policing;
        pNext = clamp(a.policing + dt * 2.2 * dpDt, 0, 2.4);
      } else {
        const pTarget =
          P.policing > 0.04 ? clamp((3.1 * P.policing * perceivedDissent - 0.06) * 4.0, 0, 2.4) : 0;
        pNext = clamp(a.policing + dt * 2.4 * (pTarget - a.policing), 0, 2.4);
      }

      // --- 2D. Individual-to-Unit Membrane Dynamics: Pure Bayesian Model Selection vs Hill Switch ---
      const devInd = sNext - sUnitLoo;
      const dev2 = devInd * devInd;
      let reincCoeff: number;
      let ostracCoeff: number;
      let dwDt: number;
      let wNext: number;
      let bmsDeltaF = 0;

      if (pureAIF) {
        // Pure Variational Bayesian Model Selection between M_in (w=1) and M_out (w=0)!
        // F_in = 0.5 * Pi_bms * (s_i - s_u)^2, F_out = exit prior evidence cost
        const piBms =
          1.2 +
          17.5 *
            P.policing *
            (0.35 + 0.65 * P.exclusivity) *
            (0.50 + pUnitLoo + 0.35 * Wu * pWhole);
        const fIn = 0.5 * piBms * dev2;
        const fOut = 3.05 - 0.85 * P.exclusivity;
        bmsDeltaF = fIn - fOut; // > 0 favors M_out (excommunication); < 0 favors M_in (belonging)
        const wSafe = clamp(w, 0.004, 0.996);
        const ell = Math.log(wSafe / (1 - wSafe));
        const targetEll = clamp(fOut - fIn, -5.5, 5.5);
        const ellNext = clamp(ell + dt * 2.2 * (targetEll - ell), -5.5, 5.5);
        wNext = 1 / (1 + Math.exp(-ellNext));
        dwDt = (wNext - w) / Math.max(1e-4, dt);
        // Equivalent linear rates for Phase Line readout
        reincCoeff = Math.max(0, 0.55 * fOut);
        ostracCoeff = Math.max(0, 0.55 * fIn);
      } else {
        const dev4 = dev2 * dev2;
        const th4 = 0.56 ** 4;
        const openReinc = 0.55 * (1 - P.policing) * (1 - P.exclusivity);
        reincCoeff = 0.22 * Math.exp(-dev2 / (2 * 0.28 * 0.28)) + openReinc;
        const reinc = reincCoeff * (1 - w);
        const polPressure = (pUnitLoo + 0.45 * Wu * pWhole) * (0.45 + 0.55 * P.exclusivity);
        ostracCoeff = 5.2 * P.policing * polPressure * (dev4 / (dev4 + th4));
        const ostrac = ostracCoeff * w;
        dwDt = reinc - ostrac;
        wNext = clamp(w + dt * dwDt, 0, 1);
      }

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

      // 2) Friston Morphogenesis: tree slots ride on movable collective Whole frame (+ elastic unit evasion!)
      if (tauEff > 0.01) {
        const kMorph = 7.5 * tauEff;
        const pimoPull = !pureAIF ? Math.abs(sNext - bNext) * 0.045 * (a.treeSlotX >= 0 ? 1 : -1) : 0;
        const slotXLive = a.treeSlotX + this.wholeOffsetX + this.unitEvadeX[u] + pimoPull;
        const slotYLive = a.treeSlotY + this.wholeOffsetY + this.unitEvadeY[u] + (!pureAIF ? Math.abs(sNext - bNext) * 0.03 : 0);
        morphX = kMorph * (slotXLive - a.x) - 3.6 * tauEff * a.vx;
        morphY = kMorph * (slotYLive - a.y) - 3.6 * tauEff * a.vy;
        ax += morphX;
        ay += morphY;
      }

      // 3) Bolted-on spatial choreography (STRIPPED in Pure AIF mode so you see pure emergent flocking!)
      if (!pureAIF) {
        // 3A) Millipus specialized arm fan (+ live unit evasion offset!)
        if (P.unitSpecialization > 0.1 && P.normativeSpirit < 0.65) {
          const milli = millipusSlotFor(u, i % PER_UNIT);
          const kMilli = 1.6 * P.unitSpecialization * (1 - P.normativeSpirit);
          ax += kMilli * (milli.x + this.unitEvadeX[u] - a.x) - 0.8 * kMilli * a.vx;
          ay += kMilli * (milli.y + this.unitEvadeY[u] - a.y) - 0.8 * kMilli * a.vy;
        }

        // 3B) Tribal left/right camp sorting
        if (repAmt > 0.03 && tauEff < 0.72) {
          const triScale = repAmt * (1 - tauEff);
          const campTargetX = clamp(-a.belief * 0.58, -0.62, 0.62);
          const campTargetY = Math.abs(a.belief) < 0.35 ? 0.14 : -0.02;
          ax += 1.45 * triScale * (campTargetX - a.x) - 0.65 * triScale * a.vx;
          ay += 0.95 * triScale * (campTargetY - a.y) - 0.55 * triScale * a.vy;
        }

        // 4) Excommunicated / Schismed outward framing nudge
        if (P.normativeSpirit > 0.25 && w < 0.35) {
          const outDirX = a.x >= 0 ? 1 : -1;
          const distFromTree = Math.hypot(a.x - this.wholeOffsetX, a.y - this.wholeOffsetY + 0.05);
          if (distFromTree < 0.68) {
            ax += outDirX * 1.15 * (1 - w);
            ay += 0.35 * (1 - w);
          }
        }
        if (P.normativeSpirit > 0.25 && Wu < 0.35 && w >= 0.35) {
          const sideDir = u === 0 ? -1 : 1;
          if (Math.abs(a.x) < 0.72) {
            ax += sideDir * 0.65 * (1 - Wu);
          }
        }
      }

      // 5) Predator avoidance / Reality Beacon interaction + G(pi) anticipatory steering!
      ax += beaconAvoidX + (planningOn ? this.planSteerX[i] : 0);
      ay += beaconAvoidY + (planningOn ? this.planSteerY[i] : 0);

      // 6) Cruising speed homeostasis (+ deterministic swirl in Scaffolded vs Langevin noise in Pure AIF)
      if (flockFactor > 0.25) {
        const speed = Math.hypot(a.vx, a.vy) + 1e-4;
        const targetSpeed = (P.unitSpecialization > 0.45 ? 0.18 : 0.36) * flockFactor;
        const speedCorr = 2.8 * (targetSpeed - speed);
        ax += (a.vx / speed) * speedCorr;
        ay += (a.vy / speed) * speedCorr;

        if (pureAIF) {
          const kNoise = 0.09 * flockFactor / Math.sqrt(Math.max(1e-3, dt));
          ax += kNoise * 0.22 * this.nextGaussian();
          ay += kNoise * 0.22 * this.nextGaussian();
        } else {
          const swirl = 0.28 * flockFactor * Math.sin(this.t * 0.55 + u * 0.7);
          ax += -a.vy * swirl;
          ay += a.vx * swirl;
        }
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

      // Exact minimum achievable belief free energy F_min >= 0 (only needed on final substep or when planning!)
      let beliefFloorF = a.decomp.beliefFloorF;
      if (recordDecomp || runPlan) {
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
          for (let k = 0; k <= 36; k++) {
            const bk = -1.1 + (k / 36) * 2.2;
            const fk = evalBeliefPotential(bk);
            if (fk < beliefFloorF) beliefFloorF = fk;
          }
        }
      }

      // Laplace posterior uncertainty sigma_i^2: shrinks under direct empirical evidence (learning) OR dogmatic Spirit certainty!
      const piDogma = 2.2 * piSpiritEff + piUnitEff * (0.25 + 0.75 * P.exclusivity);
      const piPost = piExt + piSelf + piSpec + piDogma + 0.35 * piWholeEff + 0.5;
      const varEq = clamp(1.35 / (piPost + 0.65) + 0.04 * Math.min(6, beliefFloorF), 0.03, 0.85);
      a.beliefVar = clamp(a.beliefVar + dt * 1.8 * (varEq - a.beliefVar), 0.03, 0.85);

      // Multi-Step Expected Free Energy G(pi) Policy Planner (H=6 spatial + H=5 social rollouts)
      let planSummary = a.decomp.plan;
      if (runPlan) {
        const slotXLive = a.treeSlotX + this.wholeOffsetX + this.unitEvadeX[u];
        const slotYLive = a.treeSlotY + this.wholeOffsetY + this.unitEvadeY[u];
        const planRes = evaluateAgentEFE({
          x: a.x,
          y: a.y,
          vx: a.vx,
          vy: a.vy,
          belief: bNext,
          expression: sNext,
          standing: wNext,
          unitStanding: Wu,
          policingPeer: pUnitLoo + 0.35 * Wu * pWhole,
          beliefVar: a.beliefVar,
          avgVx,
          avgVy,
          slotX: slotXLive,
          slotY: slotYLive,
          tauEff,
          flockFactor,
          indivEvadeScale,
          sUnitLoo,
          conformTarget,
          piAuth,
          piMem,
          piExt,
          realityVal,
          predActive,
          predX: this.predX,
          predY: this.predY,
          predVx: this.predVx,
          predVy: this.predVy,
          strikeRadius: STRIKE_RADIUS,
          params: P,
        });
        planSummary = planRes.summary;
        this.planSteerX[i] = planRes.steerX;
        this.planSteerY[i] = planRes.steerY;
        this.planMaskBias[i] = planRes.qMask;
        this.planInvestBoost[i] = planRes.qInvestigate > 0.35 ? (planRes.qInvestigate - 0.35) * 1.8 : 0;
      }

      if (recordDecomp) {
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
          bmsDeltaF,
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
          plan: planSummary,
        };
      } else if (runPlan) {
        a.decomp.plan = planSummary;
      }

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

    // 2F. Organized Collective Evasion of Whole & Unit Frames (driven strictly by upward threat errors * openness!)
    if (predActive && wholeThreatW > 0.04) {
      const avgTx = wholeThreatX / wholeThreatW;
      const avgTy = wholeThreatY / wholeThreatW;
      // Add slight perpendicular bank so an evading tree circles around the arena rather than getting cornered
      const tanX = -avgTy * 0.45;
      const tanY = avgTx * 0.45;
      const drive = 2.4 * evasionOpenness * clamp(wholeThreatW * 0.45, 0, 1.4);
      this.wholeVelX += dt * ((avgTx + tanX) * drive - 1.8 * this.wholeVelX - 0.55 * this.wholeOffsetX);
      this.wholeVelY += dt * ((avgTy + tanY) * drive - 1.8 * this.wholeVelY - 0.75 * this.wholeOffsetY);
    } else {
      this.wholeVelX += dt * (-2.2 * this.wholeVelX - 0.75 * this.wholeOffsetX);
      this.wholeVelY += dt * (-2.2 * this.wholeVelY - 0.75 * this.wholeOffsetY);
    }
    this.wholeOffsetX = clamp(this.wholeOffsetX + dt * this.wholeVelX, -0.34, 0.34);
    this.wholeOffsetY = clamp(this.wholeOffsetY + dt * this.wholeVelY, -0.18, 0.18);

    // 3. Unit-to-Whole Membrane Dynamics: Pure Bayesian Model Selection vs Hill Switch + elastic unit evasion!
    for (let u = 0; u < N_UNITS; u++) {
      if (predActive && unitThreatW[u] > 0.04) {
        const utx = unitThreatX[u] / unitThreatW[u];
        const uty = unitThreatY[u] / unitThreatW[u];
        const uDrive = 0.22 * (0.25 + 0.75 * evasionOpenness);
        this.unitEvadeX[u] = clamp(
          this.unitEvadeX[u] + dt * (utx * uDrive * 3.8 - 1.6 * this.unitEvadeX[u]),
          -0.22,
          0.22,
        );
        this.unitEvadeY[u] = clamp(
          this.unitEvadeY[u] + dt * (uty * uDrive * 3.8 - 1.6 * this.unitEvadeY[u]),
          -0.16,
          0.16,
        );
      } else {
        this.unitEvadeX[u] *= Math.exp(-dt * 2.2);
        this.unitEvadeY[u] *= Math.exp(-dt * 2.2);
      }

      const unit = this.units[u];
      const Wu = clamp(unit.standing, 0, 1);
      const devU = sUnit[u] - sWholeLooU[u];
      const d2 = devU * devU;
      if (pureAIF) {
        // Pure Bayesian Model Selection for Unit-to-Whole Branch Schism!
        const piBmsU = 1.1 + 13.5 * P.policing * P.exclusivity * (0.5 + pWholeLooU[u] + 0.35 * pWhole);
        const fInU = 0.5 * piBmsU * d2;
        const fOutU = 3.0 - 0.85 * P.exclusivity;
        const wSafeU = clamp(Wu, 0.004, 0.996);
        const ellU = Math.log(wSafeU / (1 - wSafeU));
        const ellUNext = clamp(ellU + dt * 1.45 * (clamp(fOutU - fInU, -5.5, 5.5) - ellU), -5.5, 5.5);
        unit.standing = 1 / (1 + Math.exp(-ellUNext));
      } else {
        const d4 = d2 * d2;
        const th4 = 0.42 ** 4;
        const openReincU = 0.65 * (1 - P.policing) * (1 - P.exclusivity);
        const reincU = (0.14 * Math.exp(-d2 / (2 * 0.26 * 0.26)) + openReincU) * (1 - Wu);
        const schismRate = 2.8 * P.exclusivity * P.policing * (pWholeLooU[u] + 0.45 * pWhole);
        const ostracU = schismRate * (d4 / (d4 + th4)) * Wu;
        unit.standing = clamp(Wu + dt * (reincU - ostracU), 0, 1);
      }

      // Smoothly move unit anchor between its movable morphogenetic slot & member centroid
      const attach = P.normativeSpirit * unit.standing * (unitAliveCnt[u] / PER_UNIT);
      const targetX = attach * (unit.slotX + this.wholeOffsetX + this.unitEvadeX[u]) + (1 - attach) * cxUnit[u];
      const targetY = attach * (unit.slotY + this.wholeOffsetY + this.unitEvadeY[u]) + (1 - attach) * cyUnit[u];
      unit.x += dt * 4.2 * (targetX - unit.x);
      unit.y += dt * 4.2 * (targetY - unit.y);
      unit.vx = vxUnit[u];
      unit.vy = vyUnit[u];
    }

    // Commit synchronous state updates (trails appended cleanly once per step in step()!)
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
        if (!a.alive) continue;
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
    let aliveCnt = 0;
    let sumIntegrity = 0;
    let sumUnitAlign = 0;
    let varWholeB = 0;

    for (let i = 0; i < n; i++) {
      const a = this.agents[i];
      const unit = this.units[a.unitId];
      sumIntegrity += a.integrity;
      if (!a.alive) {
        a.alignWhole = 0;
        a.alignUnit = 0;
        continue;
      }
      aliveCnt += 1;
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
    const aliveDen = Math.max(1, aliveCnt);

    let schismCnt = 0;
    let meanWUnit = 0;
    for (let u = 0; u < N_UNITS; u++) {
      const unit = this.units[u];
      unit.alignWhole = Math.exp(-0.85 * (unit.meanBelief - sWhole) ** 2);
      let sumA = 0;
      let cnt = 0;
      for (const id of unit.memberIds) {
        if (this.agents[id].alive && this.agents[id].standing >= 0.25) {
          sumA += this.agents[id].alignUnit;
          cnt += 1;
        }
      }
      unit.cohesion = cnt > 0 ? sumA / cnt : 0;
      meanWUnit += unit.standing / N_UNITS;
      if (unit.standing < 0.25) schismCnt += 1;
    }

    const consensusLevel = Math.exp(-1.4 * (varWholeB / aliveDen));
    const meanUnitAlign = sumUnitAlign / aliveDen;
    const meanMask = sumMask / aliveDen;
    const survivalRatio = aliveCnt / n;
    // Coherence = local bundle alignment penalized by PIMO strain & structural casualties!
    const coherence = clamp(meanUnitAlign * (1 - 0.65 * meanMask) * survivalRatio, 0, 1);

    // Emergent Hierarchy Index H in [0, 1]: drops if the collective disintegrates!
    const hierarchyIndex = clamp(
      P.normativeSpirit *
        (0.45 + 0.35 * (1 - P.selfAutonomy) + 0.20 * P.exclusivity) *
        meanWUnit *
        (1 - 0.6 * P.unitSpecialization) *
        survivalRatio,
      0,
      1,
    );

    // Emergent Bipolar Tribal Polarization & Epistemic Closure indices
    const stdB = Math.sqrt(varWholeB / aliveDen);
    const bipolarSpread = clamp((stdB / 0.72) * (1 - 0.65 * Math.abs(bWhole)), 0, 1);
    const repP = clamp(P.outgroupRepulsion ?? 0, 0, 1);
    const echoP = clamp(P.selectiveAttention ?? 0, 0, 1);
    const polarization = clamp(bipolarSpread * (0.28 + 0.72 * Math.max(repP, echoP)), 0, 1);
    const echoClosure = clamp(
      0.55 * P.exclusivity * P.normativeSpirit +
        0.30 * Math.min(1, sumPol / aliveDen) +
        0.55 * echoP * (1 - 0.35 * P.normativeSpirit),
      0,
      1,
    );
    const evasionOpenness = clamp(
      (0.06 + 0.94 * P.realityAccess) * (1 - 0.88 * P.exclusivity * P.normativeSpirit),
      0,
      1,
    );

    let regimeLabel = "Transitional";
    if (aliveCnt <= Math.floor(n * 0.68)) {
      regimeLabel = "Disintegrating";
    } else if (schismCnt > 0) {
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

    const wholeTargetX =
      P.normativeSpirit * (CROWN_X + this.wholeOffsetX) + (1 - P.normativeSpirit) * (wholeX / (wholeW + eps));
    const wholeTargetY =
      P.normativeSpirit * (CROWN_Y + this.wholeOffsetY) + (1 - P.normativeSpirit) * (wholeY / (wholeW + eps));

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
      meanFreeEnergy: sumF / aliveDen,
      meanMaskGap: meanMask,
      meanPolicing: sumPol / aliveDen,
      excommunicatedCount: excommCnt,
      schismUnitCount: schismCnt,
      aliveCount: aliveCnt,
      meanIntegrity: sumIntegrity / n,
      evasionOpenness,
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

  /** Zero-allocation read-only view for imperative 60fps Canvas2D rendering (zero heap clones!). */
  public liveView(): RealmSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      whole: this.whole,
      units: this.units,
      agents: this.agents,
      beacon: {
        active: this.params.beaconActive,
        mode: this.params.beaconMode,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
        strikeRadius: STRIKE_RADIUS,
        hunting:
          this.params.beaconActive &&
          this.params.beaconMode === "predator" &&
          this.params.predatorAutoHunt !== false &&
          !this.beaconDragged,
        targetId: this.predTargetId,
        attackFlash: this.predAttackFlash,
      },
    };
  }

  public snapshot(): RealmSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      whole: { ...this.whole },
      units: this.units.map((u) => ({ ...u, memberIds: u.memberIds })),
      agents: this.agents.map((a) => ({
        ...a,
        // Trail points are immutable once pushed -> shallow array copy saves 432 object clones per snapshot!
        trail: [...a.trail],
        neighbors: [...a.neighbors],
        decomp: a.decomp,
      })),
      beacon: {
        active: this.params.beaconActive,
        mode: this.params.beaconMode,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
        strikeRadius: STRIKE_RADIUS,
        hunting:
          this.params.beaconActive &&
          this.params.beaconMode === "predator" &&
          this.params.predatorAutoHunt !== false &&
          !this.beaconDragged,
        targetId: this.predTargetId,
        attackFlash: this.predAttackFlash,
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
