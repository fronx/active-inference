/**
 * Spirit Realm Level 2 — Emergence & Persistence of Higher-Level Agents.
 *
 * Built directly on the validated Step-A Variational Free Energy functional F_i
 * (exact intensive Gaussian-mixture + KL(W || pi_prior(sigma^2)) + Welsch clash,
 * zero hand-coded shunning/freeze/authority-shelter hacks), with THREE Level-2 upgrades:
 *
 *   1. Internalized "God dials" (heritable local norms theta_i per agent):
 *      No global behavioral sliders. Each agent carries its own local norm vector:
 *        - sensitivity (Pi_bms, E_out)
 *        - deference   (alpha)
 *        - conformity  (Pi_c)
 *        - rootedness  (Pi_self)
 *        - ritualPull  (periodic gathering & slow-prior re-anchoring pulse)
 *        - openness    (Pi_world)
 *      Agents inherit norms slowly from the peers they trust (weighted by K*W), with small innovation noise.
 *
 *   2. Continuous Member Turnover (Ship-of-Theseus selection pressure):
 *      Agents age and eventually depart (accelerated by chronic unresolved Free Energy stress),
 *      replaced by naive newcomers entering from the perimeter with wide uncertainty sigma^2 and
 *      diverse beliefs/norms. A collective survives ONLY if it recruits and socializes newcomers
 *      faster than attrition while preserving its macro-identity!
 *
 *   3. Persistent Level-2 Agent Detection & Diagnostics:
 *      Connected mutual-trust assemblies (size >= 4) are tracked continuously across member turnover
 *      with persistent IDs, core (mu^(2)) vs boundary (o^(2)/a^(2)) blanket partition,
 *      blanket insulation score, identity stability, turnover ratio (founders replaced),
 *      member masking strain, evolved norm profile, and live history sparklines.
 */

export interface Level2WorldParams {
  /** Number of micro-agents in the Level-2 soup */
  n: number;
  /** Environmental volatility in [0, 1] (0 = calm slow world, 1 = fast-shifting multi-niche reality) */
  envVolatility: number;
  /** Member turnover rate in [0, 1] (0 = immortal, 0.5 = realistic generational turnover, 1 = rapid churn) */
  turnoverRate: number;
  /** Cultural mutation / exploration rate in [0, 1] when inheriting norms from trusted peers */
  mutationRate: number;
  /** Resource / carrying pressure: enables chronic high-F stress departure */
  stressSelection: boolean;
}

export const DEFAULT_LEVEL2_PARAMS: Level2WorldParams = {
  n: 48,
  envVolatility: 0.35,
  turnoverRate: 0.45,
  mutationRate: 0.25,
  stressSelection: true,
};

/** Heritable local norm phenotype carried by each micro-agent (all in [0, 1]) */
export interface AgentNorms {
  /** Sensitivity to disagreement (maps to Pi_bms and E_out) */
  sensitivity: number;
  /** Trust in confident people (maps to alpha in KL prior) */
  deference: number;
  /** Pressure to fit in (maps to Pi_c on speech alignment) */
  conformity: number;
  /** Identity rootedness (maps to Pi_self anchor strength) */
  rootedness: number;
  /** Periodic gathering / ritual setpoint refresh strength */
  ritualPull: number;
  /** Receptivity to outside empirical world signals */
  openness: number;
}

export interface Level2Agent {
  id: number;
  /** Unique lifetime serial (increments every time this slot turns over -> Ship-of-Theseus tracking!) */
  incarnation: number;
  age: number;
  maxLifespan: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  bx: number;
  by: number;
  b0x: number;
  b0y: number;
  sx: number;
  sy: number;
  sigma2: number;
  exposure: number;
  inTrust: number;
  outTrust: number;
  freeEnergy: number;
  /** Smoothed chronic Free Energy stress (drives high-stress exit / turnover) */
  chronicStress: number;
  maskGap: number;
  norms: AgentNorms;
  /** Persistent Level-2 Collective ID (-1 if unaffiliated / lone drifter) */
  collectiveId: number;
  /** Structural role inside its collective: interior core (mu^2), boundary blanket (o^2/a^2), or free */
  blanketRole: "core" | "boundary" | "free";
  authority: number;
  trail: Array<{ x: number; y: number }>;
}

export interface RealityNiche {
  id: number;
  x: number;
  y: number;
  radius: number;
  bx: number;
  by: number;
  strength: number;
}

export interface CollectiveSample {
  t: number;
  size: number;
  insulation: number;
  stability: number;
  meanF: number;
  maskStrain: number;
}

/** A tracked emergent Higher-Level Agent (Level-2 Collective) */
export interface HigherLevelAgent {
  id: number;
  label: string;
  /** Plain descriptive strategy archetype read directly from its evolved traits & structure */
  strategy: string;
  birthTime: number;
  age: number;
  status: "forming" | "established" | "thriving" | "fading";
  /** Current member slot IDs */
  memberIds: number[];
  coreIds: number[];
  boundaryIds: number[];
  /** Persistent incarnation serials seen at founding vs total unique incarnations ever hosted */
  founderCount: number;
  foundersRemaining: number;
  totalRecruited: number;
  totalDeparted: number;
  /** Ship-of-Theseus turnover ratio = totalDeparted / max(1, memberIds.length) */
  turnoverRatio: number;
  /** Spatial centroid & soft radius */
  x: number;
  y: number;
  radius: number;
  /** Collective macro-belief (mean b_i) & its drift speed */
  meanBx: number;
  meanBy: number;
  /** Identity stability in [0, 1]: 1 = rock-steady macro-stance, 0 = wobbling */
  identityStability: number;
  /** Real Markov-blanket insulation in [0, 1]: core exposure shielding vs boundary exposure */
  blanketInsulation: number;
  /** Mean outside exposure of interior core vs outer boundary agents */
  coreExposure: number;
  boundaryExposure: number;
  /** Mean belief variance sigma^2 of interior core vs outer boundary agents */
  coreSigma2: number;
  boundarySigma2: number;
  /** Plain-language multi-level behavioral readout derived purely from measured observables */
  readoutSummary: string;
  /** Internal belief coherence in [0, 1] */
  coherence: number;
  /** Internal hierarchy asymmetry in [0, 1] */
  hierarchy: number;
  /** Mean member masking gap (internal strain / extractive cost of cohesion) */
  memberMaskStrain: number;
  /** Mean member Variational Free Energy */
  meanFreeEnergy: number;
  /** Mean evolved local norm vector across members */
  meanNorms: AgentNorms;
  /** Live ritual pulse phase in [0, 1] (visible breathing when ritualPull is high) */
  ritualPulse: number;
  /** Recent time-series samples (up to 60 points for live sparklines!) */
  history: CollectiveSample[];
}

export interface Level2Edge {
  from: number;
  to: number;
  weight: number;
  asymmetry: number;
}

export interface Level2Event {
  t: number;
  label: string;
  kind: "birth" | "turnover" | "dissolved" | "split";
}

export interface Level2Snapshot {
  t: number;
  step: number;
  params: Level2WorldParams;
  agents: Level2Agent[];
  collectives: HigherLevelAgent[];
  edges: Level2Edge[];
  niches: RealityNiche[];
  events: Level2Event[];
  stats: {
    activeCollectives: number;
    establishedCollectives: number;
    affiliatedCount: number;
    freeCount: number;
    totalTurnovers: number;
    maxTurnoverSurvived: number;
    longestAge: number;
  };
}

export const L2_ARENA_X = 1.28;
export const L2_ARENA_Y = 0.78;
const SENSE_R = 0.31;
const BODY_R = 0.115;
const BODY_K = 68.0;
const Z0 = 6.0;
const RING_R0 = 0.78;
const MIN_SIG2 = 0.016;
const MAX_SIG2 = 0.90;
const TRAIL_LEN = 8;
const HISTORY_LEN = 64;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

/** Map normalized agent norms in [0, 1] to exact Variational Free Energy precisions */
function normToPhysics(n: AgentNorms) {
  const piBms = 1.6 + 15.0 * n.sensitivity * n.sensitivity;
  const eOut = 0.05 + 1.15 * n.sensitivity * n.sensitivity;
  const c0 = 1.32 - 0.30 * n.sensitivity;
  const alpha = 2.6 * n.deference;
  const piConf = 0.25 + 5.8 * n.conformity * n.conformity;
  const piAuth = 1.25 - 0.65 * n.conformity;
  const piSelf = 0.20 + 1.80 * n.rootedness;
  const piWorld = 0.12 + 1.25 * n.openness;
  return { piBms, eOut, c0, alpha, piConf, piAuth, piSelf, piWorld };
}

function classifyStrategy(c: {
  hierarchy: number;
  meanNorms: AgentNorms;
  blanketInsulation: number;
  memberMaskStrain: number;
}): string {
  const { sensitivity, deference, conformity, ritualPull, openness } = c.meanNorms;
  if (
    c.hierarchy > 0.35 &&
    deference >= 0.48 &&
    (conformity > 0.54 || sensitivity > 0.54) &&
    c.blanketInsulation > 0.35
  ) {
    return ritualPull > 0.50 ? "Ritualized high-control group" : "Sheltered orthodoxy";
  }
  if (openness >= 0.56 && sensitivity < 0.48 && deference < 0.46) {
    return "Adaptive open group";
  }
  if (deference >= 0.50 && c.hierarchy > 0.35) {
    return "Certainty hierarchy";
  }
  if (sensitivity > 0.58 && openness < 0.45) {
    return "Insular faction";
  }
  if (ritualPull > 0.55) {
    return "Ritual community";
  }
  return "Cooperative cluster";
}

interface InternalCollectiveRecord {
  id: number;
  birthTime: number;
  founderIncarnations: Set<number>;
  seenIncarnations: Set<number>;
  prevIncarnations: Set<number>;
  totalRecruited: number;
  totalDeparted: number;
  prevMeanBx: number;
  prevMeanBy: number;
  driftEma: number;
  missingTime: number;
  ritualPhase: number;
  history: CollectiveSample[];
  lastHistoryT: number;
  milestoneLogged: number; // 0=none, 1=established, 2=1x turnover
  lastData: HigherLevelAgent | null;
}

export class Level2SoupEngine {
  public params: Level2WorldParams;
  public agents: Level2Agent[] = [];
  public W: Float64Array;
  public ell: Float64Array;
  public niches: RealityNiche[] = [];
  public collectives: HigherLevelAgent[] = [];
  public edges: Level2Edge[] = [];
  public events: Level2Event[] = [];
  public t = 0;
  public stepCount = 0;

  private rng: () => number;
  private nextIncarnation = 1;
  private nextCollectiveId = 1;
  private totalTurnovers = 0;
  private records = new Map<number, InternalCollectiveRecord>();
  private lastTrackT = -1;

  // Scratch buffers
  private nX: Float64Array;
  private nY: Float64Array;
  private nVx: Float64Array;
  private nVy: Float64Array;
  private nBx: Float64Array;
  private nBy: Float64Array;
  private nB0x: Float64Array;
  private nB0y: Float64Array;
  private nSx: Float64Array;
  private nSy: Float64Array;
  private nSig2: Float64Array;
  private nF: Float64Array;
  private nEll: Float64Array;

  constructor(params: Partial<Level2WorldParams> = {}, seed = 73) {
    this.params = { ...DEFAULT_LEVEL2_PARAMS, ...params };
    const N = this.params.n;
    this.W = new Float64Array(N * N);
    this.ell = new Float64Array(N * N);
    this.nX = new Float64Array(N);
    this.nY = new Float64Array(N);
    this.nVx = new Float64Array(N);
    this.nVy = new Float64Array(N);
    this.nBx = new Float64Array(N);
    this.nBy = new Float64Array(N);
    this.nB0x = new Float64Array(N);
    this.nB0y = new Float64Array(N);
    this.nSx = new Float64Array(N);
    this.nSy = new Float64Array(N);
    this.nSig2 = new Float64Array(N);
    this.nF = new Float64Array(N);
    this.nEll = new Float64Array(N * N);
    this.rng = mulberry32(seed);
    this.reset(this.params, seed);
  }

  public setParams(patch: Partial<Level2WorldParams>): void {
    this.params = { ...this.params, ...patch };
  }

  private pushEvent(label: string, kind: Level2Event["kind"]): void {
    this.events.unshift({ t: this.t, label, kind });
    if (this.events.length > 24) this.events.length = 24;
  }

  private randomNorms(archetypeHint?: number): AgentNorms {
    const r = this.rng;
    // Diverse initial soup spanning open/adaptive, moderate/rooted, and high-control/ritual tendencies
    if (archetypeHint !== undefined) {
      const m = archetypeHint % 3;
      if (m === 0) {
        // Open adaptive seed
        return {
          sensitivity: clamp(0.18 + r() * 0.25, 0.05, 0.95),
          deference: clamp(0.10 + r() * 0.30, 0.05, 0.95),
          conformity: clamp(0.15 + r() * 0.25, 0.05, 0.95),
          rootedness: clamp(0.25 + r() * 0.35, 0.05, 0.95),
          ritualPull: clamp(0.10 + r() * 0.30, 0.05, 0.95),
          openness: clamp(0.55 + r() * 0.35, 0.05, 0.95),
        };
      }
      if (m === 1) {
        // Sheltered hierarchical / ritual seed
        return {
          sensitivity: clamp(0.55 + r() * 0.35, 0.05, 0.95),
          deference: clamp(0.60 + r() * 0.32, 0.05, 0.95),
          conformity: clamp(0.55 + r() * 0.35, 0.05, 0.95),
          rootedness: clamp(0.50 + r() * 0.35, 0.05, 0.95),
          ritualPull: clamp(0.55 + r() * 0.35, 0.05, 0.95),
          openness: clamp(0.12 + r() * 0.28, 0.05, 0.95),
        };
      }
      // Rooted plural / intermediate seed
      return {
        sensitivity: clamp(0.35 + r() * 0.40, 0.05, 0.95),
        deference: clamp(0.30 + r() * 0.40, 0.05, 0.95),
        conformity: clamp(0.30 + r() * 0.40, 0.05, 0.95),
        rootedness: clamp(0.55 + r() * 0.35, 0.05, 0.95),
        ritualPull: clamp(0.30 + r() * 0.40, 0.05, 0.95),
        openness: clamp(0.30 + r() * 0.40, 0.05, 0.95),
      };
    }
    return {
      sensitivity: clamp(0.12 + r() * 0.78, 0.05, 0.95),
      deference: clamp(0.12 + r() * 0.78, 0.05, 0.95),
      conformity: clamp(0.12 + r() * 0.78, 0.05, 0.95),
      rootedness: clamp(0.15 + r() * 0.72, 0.05, 0.95),
      ritualPull: clamp(0.10 + r() * 0.78, 0.05, 0.95),
      openness: clamp(0.12 + r() * 0.78, 0.05, 0.95),
    };
  }

  public reset(params: Partial<Level2WorldParams> = {}, seed = 73): void {
    this.params = { ...this.params, ...params };
    const N = this.params.n;
    this.t = 0;
    this.stepCount = 0;
    this.rng = mulberry32(seed);
    this.nextIncarnation = 1;
    this.nextCollectiveId = 1;
    this.totalTurnovers = 0;
    this.records.clear();
    this.collectives = [];
    this.edges = [];
    this.events = [];
    this.lastTrackT = -1;

    // 3 empirical reality niches orbiting gently through the open arena
    this.niches = [
      { id: 0, x: -0.64, y: -0.18, radius: 0.44, bx: 0.78, by: 0.22, strength: 1.5 },
      { id: 1, x: 0.62, y: -0.16, radius: 0.44, bx: -0.58, by: 0.56, strength: 1.5 },
      { id: 2, x: 0.02, y: 0.36, radius: 0.44, bx: -0.22, by: -0.76, strength: 1.5 },
    ];

    // Spawn N diverse agents across the arena in 3 gentle spatial seeds + perimeter floaters
    // (NOT pre-grouped collectives — just heterogeneous soup!)
    this.agents = [];
    for (let i = 0; i < N; i++) {
      const sector = i % 3;
      const sx = sector === 0 ? -0.58 : sector === 1 ? 0.58 : 0.0;
      const sy = sector === 0 ? -0.14 : sector === 1 ? -0.14 : 0.24;
      const rad = 0.10 + 0.42 * Math.sqrt(this.rng());
      const ang = this.rng() * Math.PI * 2;
      const x = clamp(sx + Math.cos(ang) * rad, -L2_ARENA_X * 0.92, L2_ARENA_X * 0.92);
      const y = clamp(sy + Math.sin(ang) * rad * 0.85, -L2_ARENA_Y * 0.92, L2_ARENA_Y * 0.92);

      const bAng = (sector / 3) * Math.PI * 2 + (this.rng() - 0.5) * 1.45;
      const bMag = 0.65 + 0.24 * this.rng();
      const bx = Math.cos(bAng) * bMag;
      const by = Math.sin(bAng) * bMag;
      const maxLifespan = 22 + this.rng() * 18;
      // Stagger initial ages so turnover flows continuously instead of all dying at once!
      const age = this.rng() * maxLifespan * 0.82;

      this.agents.push({
        id: i,
        incarnation: this.nextIncarnation++,
        age,
        maxLifespan,
        x,
        y,
        vx: (this.rng() - 0.5) * 0.06,
        vy: (this.rng() - 0.5) * 0.06,
        bx,
        by,
        b0x: bx,
        b0y: by,
        sx: bx,
        sy: by,
        sigma2: 0.28 + this.rng() * 0.25,
        exposure: 0.55,
        inTrust: 0.3,
        outTrust: 0.3,
        freeEnergy: 0,
        chronicStress: 0,
        maskGap: 0,
        norms: this.randomNorms(sector),
        collectiveId: -1,
        blanketRole: "free",
        authority: 1 / N,
        trail: [{ x, y }],
      });
    }

    const inv2rs2 = 1 / (2 * SENSE_R * SENSE_R);
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const phys = normToPhysics(a.norms);
      for (let j = 0; j < N; j++) {
        const idx = i * N + j;
        if (i === j) {
          this.ell[idx] = 0;
          this.W[idx] = 0;
          continue;
        }
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        const errB = 0.5 * phys.piBms * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const ell0 = clamp(-0.2 + K * (phys.c0 - errB), -5.5, 5.5);
        this.ell[idx] = ell0;
        this.W[idx] = 1 / (1 + Math.exp(-ell0));
      }
    }
    this.updateGeometricExposure();
    this.trackCollectives(0);
  }

  /** Replace a departing agent slot with a naive newcomer entering from the perimeter */
  private respawnNewcomer(i: number): void {
    const a = this.agents[i];
    const ang = this.rng() * Math.PI * 2;
    const x = Math.cos(ang) * L2_ARENA_X * (0.76 + 0.18 * this.rng());
    const y = Math.sin(ang) * L2_ARENA_Y * (0.76 + 0.18 * this.rng());
    const bAng = this.rng() * Math.PI * 2;
    const bMag = 0.45 + 0.30 * this.rng();
    const bx = Math.cos(bAng) * bMag;
    const by = Math.sin(bAng) * bMag;

    a.incarnation = this.nextIncarnation++;
    a.age = 0;
    a.maxLifespan = 22 + this.rng() * 18;
    a.x = x;
    a.y = y;
    // Gentle inward drift so newcomers encounter existing collectives' boundaries!
    a.vx = -Math.cos(ang) * 0.14 + (this.rng() - 0.5) * 0.06;
    a.vy = -Math.sin(ang) * 0.10 + (this.rng() - 0.5) * 0.06;
    a.bx = bx;
    a.by = by;
    a.b0x = bx;
    a.b0y = by;
    a.sx = bx;
    a.sy = by;
    // Naive newcomers arrive uncertain (high sigma^2 -> open to learning or recruitment!)
    a.sigma2 = 0.68 + 0.18 * this.rng();
    a.exposure = 0.88;
    a.inTrust = 0;
    a.outTrust = 0;
    a.freeEnergy = 0;
    a.chronicStress = 0;
    a.maskGap = 0;
    a.norms = this.randomNorms();
    a.collectiveId = -1;
    a.blanketRole = "free";
    a.trail = [{ x, y }];

    const N = this.agents.length;
    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      this.ell[i * N + j] = -0.3;
      this.W[i * N + j] = 1 / (1 + Math.exp(0.3));
      this.ell[j * N + i] = -0.3;
      this.W[j * N + i] = 1 / (1 + Math.exp(0.3));
    }
    this.totalTurnovers += 1;
  }

  private updateGeometricExposure(): void {
    const N = this.agents.length;
    const rOcc = SENSE_R * 1.1;
    const inv2r2 = 1 / (2 * rOcc * rOcc);
    const SECTORS = 8;
    const cover = new Float64Array(SECTORS);

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      cover.fill(0);
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy;
        if (d2 > rOcc * rOcc * 5.0) continue;
        const k = Math.exp(-d2 * inv2r2);
        const w = 0.5 * (this.W[i * N + j] + this.W[j * N + i]);
        const c = k * (0.15 + 0.85 * w);
        const ang = Math.atan2(dy, dx);
        const sf = (((ang + Math.PI) / (2 * Math.PI)) * SECTORS) % SECTORS;
        const s0 = Math.floor(sf);
        const s1 = (s0 + 1) % SECTORS;
        const frac = sf - s0;
        cover[s0] = Math.min(1, cover[s0] + c * (1 - 0.5 * frac) * 1.25);
        cover[s1] = Math.min(1, cover[s1] + c * (0.5 + 0.5 * frac) * 0.8);
      }
      let open = 0;
      for (let s = 0; s < SECTORS; s++) open += 1 - Math.min(1, cover[s]);
      a.exposure = clamp(open / SECTORS, 0.04, 1.0);
    }
  }

  public step(dt: number): void {
    const substeps = dt > 0.025 ? Math.ceil(dt / 0.02) : 1;
    const h = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      this.integrateSubstep(h);
    }
    if (this.t - this.lastTrackT >= 0.14 || this.lastTrackT < 0) {
      this.trackCollectives(this.t - Math.max(0, this.lastTrackT));
      this.lastTrackT = this.t;
    }
  }

  private integrateSubstep(dt: number): void {
    this.t += dt;
    this.stepCount += 1;
    const P = this.params;
    const N = this.agents.length;
    const invRs2 = 1 / (SENSE_R * SENSE_R);
    const inv2rs2 = 0.5 * invRs2;
    const invZ0 = 1 / Z0;

    // 1. Evolve empirical Reality Niches (speed & belief drift scale with envVolatility!)
    const driftSpeed = 0.03 + 0.52 * P.envVolatility * P.envVolatility;
    for (let k = 0; k < this.niches.length; k++) {
      const ni = this.niches[k];
      const ang = Math.atan2(ni.by, ni.bx) + dt * driftSpeed * (k % 2 === 0 ? 1 : -1.15);
      ni.bx = Math.cos(ang) * 0.82;
      ni.by = Math.sin(ang) * 0.82;
      const orb = this.t * (0.04 + 0.14 * P.envVolatility) + k * ((Math.PI * 2) / 3);
      ni.x = Math.cos(orb) * 0.62;
      ni.y = Math.sin(orb) * 0.36;
      ni.strength = 0.95 + 1.85 * P.envVolatility;
    }

    this.updateGeometricExposure();

    // Precompute ritual pulse per collective (rhythmic homeostatic gathering!)
    const ritualMap = new Map<number, number>();
    for (const [cid, rec] of this.records.entries()) {
      rec.ritualPhase = (rec.ritualPhase + dt * 1.05) % (Math.PI * 2);
      const pulse = Math.pow(0.5 + 0.5 * Math.cos(rec.ritualPhase), 2.5);
      ritualMap.set(cid, pulse);
    }

    // 2. Micro-agent Variational Free Energy integration + Cultural Norm Inheritance
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const phys = normToPhysics(a.norms);
      const ritPulse = a.collectiveId >= 0 ? (ritualMap.get(a.collectiveId) ?? 0) : 0;
      const ritualBoost = 1 + 0.95 * a.norms.ritualPull * ritPulse;

      // Local world reality signal (from nearby reality niches, attenuated by pure geometric exposure!)
      let wWorldX = 0;
      let wWorldY = 0;
      let dFdxWorld = 0;
      let dFdyWorld = 0;
      let worldSurprise = 0;
      let nearestNicheErr = 2.0;

      for (let k = 0; k < this.niches.length; k++) {
        const ni = this.niches[k];
        const dxN = a.x - ni.x;
        const dyN = a.y - ni.y;
        const d2N = dxN * dxN + dyN * dyN;
        const invRn2 = 1 / (ni.radius * ni.radius);
        const kN = Math.exp(-0.5 * d2N * invRn2);
        const dbxN = a.bx - ni.bx;
        const dbyN = a.by - ni.by;
        const sqErrN = dbxN * dbxN + dbyN * dbyN;
        if (sqErrN < nearestNicheErr) nearestNicheErr = sqErrN;
        if (kN > 0.02) {
          const piN = phys.piWorld * ni.strength * a.exposure * kN;
          const errN = 0.5 * sqErrN;
          wWorldX += piN * dbxN;
          wWorldY += piN * dbyN;
          worldSurprise += piN * sqErrN;
          // Analytical -grad_x F_world avoidance when misaligned with an empirical niche,
          // gentle attraction when aligned (seeking confirming empirical niches in the open arena!)
          const nicheEnergy = errN - 0.18 * a.norms.openness;
          dFdxWorld += -piN * nicheEnergy * dxN * invRn2;
          dFdyWorld += -piN * nicheEnergy * dyN * invRn2;
        }
      }

      // Isotropic 2D stance-conviction ring gradient + slow identity anchor
      const ringDiff = a.bx * a.bx + a.by * a.by - RING_R0 * RING_R0;
      let dFdbx = wWorldX + phys.piSelf * (a.bx - a.b0x) + 1.45 * ringDiff * a.bx - phys.piAuth * (a.sx - a.bx);
      let dFdby = wWorldY + phys.piSelf * (a.by - a.b0y) + 1.45 * ringDiff * a.by - phys.piAuth * (a.sy - a.by);
      let dFdsx = phys.piAuth * (a.sx - a.bx);
      let dFdsy = phys.piAuth * (a.sy - a.by);
      let dFdx = dFdxWorld;
      let dFdy = dFdyWorld;

      const bMagNow = Math.hypot(a.bx, a.by);
      if (bMagNow > 1.15) {
        const f = (8.0 * (bMagNow - 1.15)) / bMagNow;
        dFdbx += f * a.bx;
        dFdby += f * a.by;
      }

      let F =
        0.5 * worldSurprise +
        0.5 * phys.piSelf * ((a.bx - a.b0x) ** 2 + (a.by - a.b0y) ** 2) +
        0.5 * phys.piAuth * ((a.sx - a.bx) ** 2 + (a.sy - a.by) ** 2);

      // Pairwise exact Variational Bayes social terms + cultural norm inheritance accumulators
      const rowOff = i * N;
      let sumKW = 0;
      let sumKInW = 0;
      let sumKWSurprise = 0;
      let normW = 0;
      let nSens = 0,
        nDef = 0,
        nConf = 0,
        nRoot = 0,
        nRit = 0,
        nOpen = 0;
      let ritRefBx = 0,
        ritRefBy = 0;

      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const b = this.agents[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        const K = Math.exp(-d2 * inv2rs2);
        const w = clamp(this.W[rowOff + j], 1e-6, 1 - 1e-6);

        const dbx = a.bx - b.sx;
        const dby = a.by - b.sy;
        const dsx = a.sx - b.sx;
        const dsy = a.sy - b.sy;
        const errB = 0.5 * phys.piBms * (dbx * dbx + dby * dby);
        const errS = 0.5 * phys.piConf * (dsx * dsx + dsy * dsy);
        const eIn = errB + errS - phys.c0 * ritualBoost;
        const expNegErrB = Math.exp(-errB);
        const psi = 1 - expNegErrB;

        const bWeight = w + (1 - w) * phys.eOut * expNegErrB;
        dFdbx += invZ0 * K * bWeight * phys.piBms * dbx;
        dFdby += invZ0 * K * bWeight * phys.piBms * dby;

        dFdsx += invZ0 * K * w * phys.piConf * dsx;
        dFdsy += invZ0 * K * w * phys.piConf * dsy;

        const pairEnergy = w * eIn + (1 - w) * phys.eOut * psi;
        dFdx += -invZ0 * K * invRs2 * pairEnergy * dx;
        dFdy += -invZ0 * K * invRs2 * pairEnergy * dy;

        F += invZ0 * K * Math.max(0, pairEnergy + phys.c0 * ritualBoost);

        // Soft-core physical body exclusion
        const d = Math.sqrt(d2);
        if (d < BODY_R && d > 1e-8) {
          const f = -(BODY_K * (BODY_R - d)) / d;
          dFdx += f * dx;
          dFdy += f * dy;
        }

        // Exact trust logit posterior with KL(W || pi_prior(sigma^2))
        const ellPrior = clamp(-0.2 + phys.alpha * Math.log(a.sigma2 / b.sigma2), -5.5, 5.5);
        const targetEll = clamp(ellPrior + K * (phys.eOut * psi - eIn), -6, 6);
        this.nEll[rowOff + j] = clamp(
          this.ell[rowOff + j] + dt * 3.0 * (targetEll - this.ell[rowOff + j]),
          -6,
          6,
        );

        const kw = K * w;
        sumKW += kw;
        sumKInW += K * this.W[j * N + i];
        sumKWSurprise += kw * (dbx * dbx + dby * dby);

        // Cultural transmission weighted by trust AND mentor certainty (newcomers copy low-sigma^2 veterans, not other confused newcomers!)
        if (kw > 0.06) {
          const mentorWeight = 1 / (0.04 + b.sigma2);
          const cw = kw * mentorWeight;
          normW += cw;
          nSens += cw * b.norms.sensitivity;
          nDef += cw * b.norms.deference;
          nConf += cw * b.norms.conformity;
          nRoot += cw * b.norms.rootedness;
          nRit += cw * b.norms.ritualPull;
          nOpen += cw * b.norms.openness;
          ritRefBx += cw * b.sx;
          ritRefBy += cw * b.sy;
        }
      }

      // Soft elliptical habitat basin (keeps collectives interacting in the open arena instead of wedging into 4 corners!)
      const rxNorm = a.x / (L2_ARENA_X * 0.86);
      const ryNorm = a.y / (L2_ARENA_Y * 0.86);
      const rEll = Math.hypot(rxNorm, ryNorm);
      // Gentle shared habitat gravity toward the central commons (stronger for unaffiliated newcomers)
      const commonsPull = sumKW < 0.25 ? 0.36 : 0.14;
      dFdx += commonsPull * a.x;
      dFdy += commonsPull * a.y * (L2_ARENA_X / L2_ARENA_Y);
      if (rEll > 1.0) {
        const ov = rEll - 1.0;
        dFdx += (11.0 * ov * rxNorm) / (rEll * L2_ARENA_X * 0.86);
        dFdy += (11.0 * ov * ryNorm) / (rEll * L2_ARENA_Y * 0.86);
      }

      // Perception step (Kalman-weighted by sigma^2)
      const kalman = 0.20 + 1.65 * a.sigma2;
      let dbxStep = -dt * kalman * dFdbx + (this.rng() - 0.5) * dt * 0.12;
      let dbyStep = -dt * kalman * dFdby + (this.rng() - 0.5) * dt * 0.12;
      const dbM = Math.hypot(dbxStep, dbyStep);
      if (dbM > 0.12) {
        dbxStep = (dbxStep / dbM) * 0.12;
        dbyStep = (dbyStep / dbM) * 0.12;
      }
      const bxNext = clamp(a.bx + dbxStep, -1.2, 1.2);
      const byNext = clamp(a.by + dbyStep, -1.2, 1.2);

      // Slow identity anchor consolidation (ritual pulses actively re-anchor b0 toward trusted core!)
      const baseLearn = 0.04 + 0.06 * (1 - a.norms.rootedness);
      let b0xNext = a.b0x + dt * baseLearn * (bxNext - a.b0x);
      let b0yNext = a.b0y + dt * baseLearn * (byNext - a.b0y);
      if (ritPulse > 0.35 && a.norms.ritualPull > 0.25 && normW > 0.25) {
        const refX = ritRefBx / normW;
        const refY = ritRefBy / normW;
        const ritLearn = dt * 0.38 * a.norms.ritualPull * ritPulse;
        b0xNext += ritLearn * (refX - b0xNext);
        b0yNext += ritLearn * (refY - b0yNext);
      }

      // Active speech / masking
      let dsxStep = -dt * 1.6 * dFdsx;
      let dsyStep = -dt * 1.6 * dFdsy;
      const dsM = Math.hypot(dsxStep, dsyStep);
      if (dsM > 0.14) {
        dsxStep = (dsxStep / dsM) * 0.14;
        dsyStep = (dsyStep / dsM) * 0.14;
      }
      const sxNext = clamp(a.sx + dsxStep, -1.2, 1.2);
      const syNext = clamp(a.sy + dsyStep, -1.2, 1.2);

      // Spatial kinematics
      let ax = -0.95 * dFdx - 2.9 * a.vx + (this.rng() - 0.5) * 0.14;
      let ay = -0.95 * dFdy - 2.9 * a.vy + (this.rng() - 0.5) * 0.14;
      const aM = Math.hypot(ax, ay);
      if (aM > 9.0) {
        ax = (ax / aM) * 9.0;
        ay = (ay / aM) * 9.0;
      }
      let vxNext = a.vx + dt * ax;
      let vyNext = a.vy + dt * ay;
      const vM = Math.hypot(vxNext, vyNext);
      if (vM > 0.62) {
        vxNext = (vxNext / vM) * 0.62;
        vyNext = (vyNext / vM) * 0.62;
      }

      // Pure Laplace posterior variance (ritual confirmation also briefly lowers uncertainty!)
      const socialMeanErr = sumKW > 0.05 ? sumKWSurprise / sumKW : 0;
      const effPeers = sumKW / Z0;
      const effEndorse = sumKInW / Z0;
      const vol =
        0.028 +
        0.85 * phys.piWorld * a.exposure * a.exposure * (0.4 + 0.6 * P.envVolatility) +
        0.60 * worldSurprise +
        0.55 * socialMeanErr;
      const ritPrec = 0.55 * a.norms.ritualPull * ritPulse * Math.min(1, effPeers);
      const prec = Math.max(0.45, 0.55 + 0.90 * effPeers + 1.15 * effEndorse + ritPrec);
      const targetSig2 = clamp(vol / prec, MIN_SIG2, MAX_SIG2);
      const sig2Next = clamp(a.sigma2 + dt * 1.5 * (targetSig2 - a.sigma2), MIN_SIG2, MAX_SIG2);

      // Cultural norm inheritance — STRICTLY gated by uncertainty sigma_i^2!
      // Faster than sigma^2 collapse while uncertain (newcomer absorbs the group's cultural DNA rapidly),
      // near-zero once certain (sigma^2 < 0.10 -> veterans preserve lineage DNA across 100%+ turnover!).
      if (normW > 0.15) {
        const plasticity = Math.pow(clamp((a.sigma2 - 0.06) / 0.45, 0, 1.4), 1.5);
        const adopt = dt * 3.6 * plasticity;
        const mut = dt * 0.05 * P.mutationRate * (0.15 + 0.85 * plasticity);
        const stepNorm = (cur: number, avg: number) =>
          clamp(cur + adopt * (avg - cur) + (this.rng() - 0.5) * 2 * mut, 0.04, 0.96);
        a.norms.sensitivity = stepNorm(a.norms.sensitivity, nSens / normW);
        a.norms.deference = stepNorm(a.norms.deference, nDef / normW);
        a.norms.conformity = stepNorm(a.norms.conformity, nConf / normW);
        a.norms.rootedness = stepNorm(a.norms.rootedness, nRoot / normW);
        a.norms.ritualPull = stepNorm(a.norms.ritualPull, nRit / normW);
        a.norms.openness = stepNorm(a.norms.openness, nOpen / normW);
      }

      // Real empirical-reality viability cost under high environmental volatility:
      // in stormy worlds, ignoring shifting empirical reality raises chronic viability stress,
      // giving adaptive open collectives a real selective advantage over rigid closed orthodoxies!
      const realityDriftStress = P.envVolatility * P.envVolatility * 0.95 * Math.min(2.0, nearestNicheErr);

      this.nX[i] = a.x + dt * vxNext;
      this.nY[i] = a.y + dt * vyNext;
      this.nVx[i] = vxNext;
      this.nVy[i] = vyNext;
      this.nBx[i] = bxNext;
      this.nBy[i] = byNext;
      this.nB0x[i] = b0xNext;
      this.nB0y[i] = b0yNext;
      this.nSx[i] = sxNext;
      this.nSy[i] = syNext;
      this.nSig2[i] = sig2Next;
      this.nF[i] = F + realityDriftStress;
    }

    // 3. Commit micro-states & run Member Turnover (aging + stress selection)
    const turnScale = P.turnoverRate * 2.2;
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      a.x = this.nX[i];
      a.y = this.nY[i];
      a.vx = this.nVx[i];
      a.vy = this.nVy[i];
      a.bx = this.nBx[i];
      a.by = this.nBy[i];
      a.b0x = this.nB0x[i];
      a.b0y = this.nB0y[i];
      a.sx = this.nSx[i];
      a.sy = this.nSy[i];
      a.sigma2 = this.nSig2[i];
      a.freeEnergy = this.nF[i];
      a.maskGap = clamp(0.5 * Math.hypot(a.sx - a.bx, a.sy - a.by), 0, 1);
      a.chronicStress = clamp(a.chronicStress + dt * 0.45 * (a.freeEnergy - a.chronicStress), 0, 5);

      if (this.stepCount % 5 === 0) {
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > TRAIL_LEN) a.trail.shift();
      }

      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        this.ell[rowOff + j] = this.nEll[rowOff + j];
        this.W[rowOff + j] = 1 / (1 + Math.exp(-this.ell[rowOff + j]));
      }

      // Member turnover: aging + optional high-Free-Energy viability stress!
      if (P.turnoverRate > 0.01) {
        const stressFactor = P.stressSelection ? 1 + 0.55 * Math.max(0, a.chronicStress - 0.65) : 1;
        a.age += dt * turnScale * stressFactor;
        if (a.age >= a.maxLifespan) {
          this.respawnNewcomer(i);
        }
      }
    }
  }

  /**
   * Detect and persistently track emerging Higher-Level Agents (collectives of size >= 4)
   * across frames and across 100% member turnover!
   */
  private trackCollectives(dtTrack: number): void {
    const N = this.agents.length;
    const inv2rs2 = 1 / (2 * SENSE_R * SENSE_R);

    // 1. Build effective local trust matrix KW & per-agent trust/authority
    const KW = new Float64Array(N * N);
    const edges: Level2Edge[] = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let inS = 0,
        outS = 0,
        kS = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        const K = Math.exp(-d2 * inv2rs2);
        const kw = K * this.W[i * N + j];
        KW[i * N + j] = kw;
        if (K > 0.16) {
          kS += K;
          outS += kw;
          inS += K * this.W[j * N + i];
        }
        if (j > i) {
          const kwBack = K * this.W[j * N + i];
          const wMax = Math.max(kw, kwBack);
          if (wMax > 0.28) {
            edges.push({
              from: kw >= kwBack ? i : j,
              to: kw >= kwBack ? j : i,
              weight: wMax,
              asymmetry: Math.abs(kw - kwBack),
            });
          }
        }
      }
      a.outTrust = kS > 0.05 ? outS / kS : 0;
      a.inTrust = kS > 0.05 ? inS / kS : 0;
    }
    this.edges = edges;

    // Quick PageRank authority on KW
    const pr = new Float64Array(N).fill(1 / N);
    const tmp = new Float64Array(N);
    for (let it = 0; it < 10; it++) {
      tmp.fill(0.15 / N);
      for (let i = 0; i < N; i++) {
        let rs = 0;
        for (let j = 0; j < N; j++) if (i !== j) rs += KW[i * N + j];
        if (rs > 1e-5) {
          const s = (0.85 * pr[i]) / rs;
          for (let j = 0; j < N; j++) if (i !== j) tmp[j] += s * KW[i * N + j];
        } else {
          const s = (0.85 * pr[i]) / N;
          for (let j = 0; j < N; j++) tmp[j] += s;
        }
      }
      pr.set(tmp);
    }
    for (let i = 0; i < N; i++) this.agents[i].authority = pr[i];

    // 2. Find connected mutual-trust components (bond > 0.24 & belief aligned < 0.95)
    const vis = new Uint8Array(N);
    const rawComps: number[][] = [];
    for (let i = 0; i < N; i++) {
      if (vis[i]) continue;
      const q = [i];
      vis[i] = 1;
      const comp: number[] = [];
      while (q.length > 0) {
        const u = q.pop()!;
        comp.push(u);
        for (let v = 0; v < N; v++) {
          if (vis[v] || u === v) continue;
          const bond = 0.5 * (KW[u * N + v] + KW[v * N + u]);
          if (bond > 0.24) {
            const bDist = Math.hypot(
              this.agents[u].bx - this.agents[v].bx,
              this.agents[u].by - this.agents[v].by,
            );
            if (bDist < 0.95) {
              vis[v] = 1;
              q.push(v);
            }
          }
        }
      }
      if (comp.length >= 4) rawComps.push(comp);
    }

    // Reset agent assignments before matching
    for (const a of this.agents) {
      a.collectiveId = -1;
      a.blanketRole = "free";
    }

    // 3. Greedy bipartite matching between detected components & existing persistent collective records
    //    (matched by shared incarnations first, with spatial+belief continuity fallback!)
    const matchedRecs = new Set<number>();
    const compToRec = new Map<number, number>();
    const candidates: Array<{ ci: number; rid: number; score: number }> = [];

    for (let ci = 0; ci < rawComps.length; ci++) {
      const comp = rawComps[ci];
      const incSet = new Set(comp.map((id) => this.agents[id].incarnation));
      let cx = 0,
        cy = 0,
        mbx = 0,
        mby = 0;
      for (const id of comp) {
        cx += this.agents[id].x;
        cy += this.agents[id].y;
        mbx += this.agents[id].bx;
        mby += this.agents[id].by;
      }
      cx /= comp.length;
      cy /= comp.length;
      mbx /= comp.length;
      mby /= comp.length;

      for (const [rid, rec] of this.records.entries()) {
        let overlap = 0;
        for (const inc of incSet) if (rec.prevIncarnations.has(inc)) overlap += 1;
        const union = incSet.size + rec.prevIncarnations.size - overlap;
        const jaccard = union > 0 ? overlap / union : 0;
        const bSim = rec.lastData
          ? Math.exp(-2.0 * ((mbx - rec.prevMeanBx) ** 2 + (mby - rec.prevMeanBy) ** 2))
          : 0;
        const xSim = rec.lastData
          ? Math.exp(-3.0 * ((cx - rec.lastData.x) ** 2 + (cy - rec.lastData.y) ** 2))
          : 0;
        const score = jaccard * 2.0 + 0.45 * bSim * xSim;
        if (overlap >= 2 || (jaccard >= 0.25) || (bSim > 0.72 && xSim > 0.65)) {
          candidates.push({ ci, rid, score });
        }
      }
    }
    candidates.sort((a, b) => b.score - a.score);
    for (const c of candidates) {
      if (compToRec.has(c.ci) || matchedRecs.has(c.rid)) continue;
      compToRec.set(c.ci, c.rid);
      matchedRecs.add(c.rid);
    }

    // 4. Update matched records & create new records for newly emerging collectives
    const activeList: HigherLevelAgent[] = [];
    for (let ci = 0; ci < rawComps.length; ci++) {
      const comp = rawComps[ci];
      let rid = compToRec.get(ci);
      let rec: InternalCollectiveRecord;
      const curIncs = new Set(comp.map((id) => this.agents[id].incarnation));

      if (rid === undefined) {
        rid = this.nextCollectiveId++;
        let mbx0 = 0,
          mby0 = 0;
        for (const id of comp) {
          mbx0 += this.agents[id].bx;
          mby0 += this.agents[id].by;
        }
        mbx0 /= comp.length;
        mby0 /= comp.length;
        rec = {
          id: rid,
          birthTime: this.t,
          founderIncarnations: new Set(curIncs),
          seenIncarnations: new Set(curIncs),
          prevIncarnations: new Set(curIncs),
          totalRecruited: 0,
          totalDeparted: 0,
          prevMeanBx: mbx0,
          prevMeanBy: mby0,
          driftEma: 0,
          missingTime: 0,
          ritualPhase: this.rng() * Math.PI * 2,
          history: [],
          lastHistoryT: -999,
          milestoneLogged: 0,
          lastData: null,
        };
        this.records.set(rid, rec);
        if (this.t > 1.0) {
          this.pushEvent(`Collective #${rid} forming (${comp.length} agents)`, "birth");
        }
      } else {
        rec = this.records.get(rid)!;
        rec.missingTime = 0;
        for (const inc of curIncs) {
          if (!rec.seenIncarnations.has(inc)) {
            rec.seenIncarnations.add(inc);
            rec.totalRecruited += 1;
          }
        }
        for (const prev of rec.prevIncarnations) {
          if (!curIncs.has(prev)) {
            rec.totalDeparted += 1;
          }
        }
        rec.prevIncarnations = curIncs;
      }

      // Compute collective macro-observables & Core vs Boundary Markov blanket partition!
      let cx = 0,
        cy = 0,
        mbx = 0,
        mby = 0,
        sumF = 0,
        sumMask = 0;
      const meanNorms: AgentNorms = {
        sensitivity: 0,
        deference: 0,
        conformity: 0,
        rootedness: 0,
        ritualPull: 0,
        openness: 0,
      };
      for (const id of comp) {
        const a = this.agents[id];
        a.collectiveId = rid;
        cx += a.x;
        cy += a.y;
        mbx += a.bx;
        mby += a.by;
        sumF += a.freeEnergy;
        sumMask += a.maskGap;
        meanNorms.sensitivity += a.norms.sensitivity;
        meanNorms.deference += a.norms.deference;
        meanNorms.conformity += a.norms.conformity;
        meanNorms.rootedness += a.norms.rootedness;
        meanNorms.ritualPull += a.norms.ritualPull;
        meanNorms.openness += a.norms.openness;
      }
      const m = comp.length;
      cx /= m;
      cy /= m;
      mbx /= m;
      mby /= m;
      meanNorms.sensitivity /= m;
      meanNorms.deference /= m;
      meanNorms.conformity /= m;
      meanNorms.rootedness /= m;
      meanNorms.ritualPull /= m;
      meanNorms.openness /= m;

      // Coherence & hierarchy inside this collective
      let varB = 0;
      let maxR = 0.08;
      let asymS = 0;
      let pairC = 0;
      for (let p = 0; p < m; p++) {
        const u = this.agents[comp[p]];
        varB += (u.bx - mbx) ** 2 + (u.by - mby) ** 2;
        const d = Math.hypot(u.x - cx, u.y - cy);
        if (d > maxR) maxR = d;
        for (let q = p + 1; q < m; q++) {
          const v = this.agents[comp[q]];
          const wuv = this.W[u.id * N + v.id];
          const wvu = this.W[v.id * N + u.id];
          asymS += Math.abs(wuv - wvu);
          pairC += 1;
        }
      }
      const coherence = Math.exp(-1.4 * (varB / m));
      const hierarchy = clamp((asymS / Math.max(1, pairC)) * 2.4, 0, 1);

      // Partition members into Core (mu^(2)) vs Boundary Blanket (o^(2), a^(2)) by pure geometric exposure!
      const sortedByExp = [...comp].sort((a, b) => this.agents[a].exposure - this.agents[b].exposure);
      const coreIds: number[] = [];
      const boundaryIds: number[] = [];
      const expThreshold = 0.34;
      for (const id of sortedByExp) {
        if (this.agents[id].exposure < expThreshold && coreIds.length < Math.max(1, Math.floor(m * 0.55))) {
          coreIds.push(id);
          this.agents[id].blanketRole = "core";
        } else {
          boundaryIds.push(id);
          this.agents[id].blanketRole = "boundary";
        }
      }

      // Real Markov-blanket insulation score: how shielded is the core relative to its boundary shell?
      let coreExp = 1;
      let bndExp = 0;
      let coreSig2 = 0.5;
      let bndSig2 = 0.5;
      if (coreIds.length > 0) {
        coreExp = coreIds.reduce((s, id) => s + this.agents[id].exposure, 0) / coreIds.length;
        coreSig2 = coreIds.reduce((s, id) => s + this.agents[id].sigma2, 0) / coreIds.length;
      }
      if (boundaryIds.length > 0) {
        bndExp = boundaryIds.reduce((s, id) => s + this.agents[id].exposure, 0) / boundaryIds.length;
        bndSig2 = boundaryIds.reduce((s, id) => s + this.agents[id].sigma2, 0) / boundaryIds.length;
      }
      if (coreIds.length === 0) {
        coreExp = bndExp;
        coreSig2 = bndSig2;
      }
      const blanketInsulation =
        coreIds.length > 0 && boundaryIds.length > 0
          ? clamp(((bndExp - coreExp) / Math.max(0.25, bndExp)) * clamp((0.42 - coreExp) / 0.30, 0.25, 1), 0, 1)
          : 0;

      // Macro-identity stability (inverse EMA of belief centroid drift speed)
      const dB = Math.hypot(mbx - rec.prevMeanBx, mby - rec.prevMeanBy);
      const driftSpeed = dtTrack > 0.01 ? dB / dtTrack : 0;
      rec.driftEma = rec.driftEma * 0.86 + driftSpeed * 0.14;
      rec.prevMeanBx = mbx;
      rec.prevMeanBy = mby;
      const identityStability = clamp(Math.exp(-2.6 * rec.driftEma), 0, 1);

      let foundersRemaining = 0;
      for (const inc of curIncs) {
        if (rec.founderIncarnations.has(inc)) foundersRemaining += 1;
      }
      const age = this.t - rec.birthTime;
      const turnoverRatio = rec.totalDeparted / Math.max(1, m);

      const status: HigherLevelAgent["status"] =
        m <= 4 && age > 4
          ? "fading"
          : turnoverRatio >= 0.75 || (age >= 12 && m >= 7 && identityStability > 0.65)
            ? "thriving"
            : age >= 5 && m >= 5
              ? "established"
              : "forming";

      if (rec.milestoneLogged < 1 && status === "established") {
        rec.milestoneLogged = 1;
        this.pushEvent(`Collective #${rid} established (${m} members)`, "birth");
      } else if (rec.milestoneLogged < 2 && turnoverRatio >= 1.0) {
        rec.milestoneLogged = 2;
        this.pushEvent(`Collective #${rid} survived 100% turnover!`, "turnover");
      }

      const memberMaskStrain = sumMask / m;
      const meanFreeEnergy = sumF / m;
      const ritualPulse = Math.pow(0.5 + 0.5 * Math.cos(rec.ritualPhase), 2.5) * meanNorms.ritualPull;

      if (this.t - rec.lastHistoryT >= 0.6) {
        rec.lastHistoryT = this.t;
        rec.history.push({
          t: this.t,
          size: m,
          insulation: blanketInsulation,
          stability: identityStability,
          meanF: meanFreeEnergy,
          maskStrain: memberMaskStrain,
        });
        if (rec.history.length > HISTORY_LEN) rec.history.shift();
      }

      const strategy = classifyStrategy({
        hierarchy,
        meanNorms,
        blanketInsulation,
        memberMaskStrain,
      });

      const readoutParts: string[] = [];
      if (blanketInsulation > 0.45 && coreIds.length > 0) {
        const bndArt = boundaryIds.length === 8 || boundaryIds.length === 11 || boundaryIds.length === 18 ? "an" : "a";
        readoutParts.push(
          `${coreIds.length} sheltered core agent${coreIds.length === 1 ? "" : "s"} buffered by ${bndArt} ${boundaryIds.length}-agent boundary`,
        );
      } else if (coreIds.length > 0) {
        readoutParts.push(`partially shielded (${coreIds.length} core, ${boundaryIds.length} rim)`);
      } else {
        readoutParts.push("flat, unshielded boundary");
      }
      if (turnoverRatio >= 1.0) {
        readoutParts.push(`persisting across ${turnoverRatio.toFixed(1)}× member turnover`);
      } else if (meanNorms.ritualPull > 0.55) {
        readoutParts.push("ritual pulses re-anchor its stance");
      } else if (meanNorms.openness > 0.58) {
        readoutParts.push("open to shifting reality niches");
      }
      if (memberMaskStrain > 0.12) {
        readoutParts.push("members carrying noticeable masking strain");
      }
      const readoutSummary =
        readoutParts.length > 0
          ? readoutParts[0].charAt(0).toUpperCase() +
            readoutParts[0].slice(1) +
            (readoutParts.length > 1 ? "; " + readoutParts.slice(1).join("; ") : "") +
            "."
          : "Forming local consensus.";

      const hla: HigherLevelAgent = {
        id: rid,
        label: `Collective #${rid}`,
        strategy,
        birthTime: rec.birthTime,
        age,
        status,
        memberIds: comp,
        coreIds,
        boundaryIds,
        founderCount: rec.founderIncarnations.size,
        foundersRemaining,
        totalRecruited: rec.totalRecruited,
        totalDeparted: rec.totalDeparted,
        turnoverRatio,
        x: cx,
        y: cy,
        radius: Math.min(0.42, maxR + 0.055),
        meanBx: mbx,
        meanBy: mby,
        identityStability,
        blanketInsulation,
        coreExposure: coreExp,
        boundaryExposure: bndExp,
        coreSigma2: coreSig2,
        boundarySigma2: bndSig2,
        readoutSummary,
        coherence,
        hierarchy,
        memberMaskStrain,
        meanFreeEnergy,
        meanNorms,
        ritualPulse,
        history: rec.history,
      };
      rec.lastData = hla;
      activeList.push(hla);
    }

    // 5. Retire dissolved collectives after brief grace period (1.5s)
    for (const [rid, rec] of this.records.entries()) {
      if (matchedRecs.has(rid)) continue;
      rec.missingTime += Math.max(0.14, dtTrack);
      if (rec.missingTime > 1.5) {
        if (rec.milestoneLogged >= 1) {
          this.pushEvent(`Collective #${rid} dissolved (lived ${(this.t - rec.birthTime).toFixed(0)}s)`, "dissolved");
        }
        this.records.delete(rid);
      }
    }

    // Sort cleanly: largest / longest-lived established collectives first
    activeList.sort((a, b) => b.memberIds.length - a.memberIds.length || b.age - a.age);
    this.collectives = activeList;
  }

  /** Optional user nudge on a selected Level-2 collective (e.g. Reality Shock at its core!) */
  public shockCollective(collectiveId: number): void {
    const col = this.collectives.find((c) => c.id === collectiveId);
    if (!col) return;
    // Move nearest reality niche right onto the collective's boundary with opposing belief!
    const ni = this.niches[0];
    if (!ni) return;
    const mag = Math.hypot(col.meanBx, col.meanBy) + 1e-4;
    ni.x = clamp(col.x + 0.06, -L2_ARENA_X * 0.85, L2_ARENA_X * 0.85);
    ni.y = clamp(col.y, -L2_ARENA_Y * 0.85, L2_ARENA_Y * 0.85);
    ni.bx = (-col.meanBx / mag) * 0.88;
    ni.by = (-col.meanBy / mag) * 0.88;
    this.pushEvent(`Reality shock aimed at ${col.label}`, "split");
  }

  public snapshot(): Level2Snapshot {
    let affiliated = 0;
    let established = 0;
    let maxTurn = 0;
    let maxAge = 0;
    for (const a of this.agents) if (a.collectiveId >= 0) affiliated += 1;
    for (const c of this.collectives) {
      if (c.status === "established" || c.status === "thriving") established += 1;
      if (c.turnoverRatio > maxTurn) maxTurn = c.turnoverRatio;
      if (c.age > maxAge) maxAge = c.age;
    }
    return {
      t: this.t,
      step: this.stepCount,
      params: { ...this.params },
      agents: this.agents.map((a) => ({
        ...a,
        norms: { ...a.norms },
        trail: [...a.trail],
      })),
      collectives: this.collectives.map((c) => ({
        ...c,
        memberIds: [...c.memberIds],
        coreIds: [...c.coreIds],
        boundaryIds: [...c.boundaryIds],
        meanNorms: { ...c.meanNorms },
        history: [...c.history],
      })),
      edges: this.edges,
      niches: this.niches.map((n) => ({ ...n })),
      events: [...this.events],
      stats: {
        activeCollectives: this.collectives.length,
        establishedCollectives: established,
        affiliatedCount: affiliated,
        freeCount: this.agents.length - affiliated,
        totalTurnovers: this.totalTurnovers,
        maxTurnoverSurvived: maxTurn,
        longestAge: maxAge,
      },
    };
  }
}
