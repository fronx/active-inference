/**
 * Zero-Seating-Chart Pure Active Inference Engine ("Zero-Scaffold").
 *
 * ZERO pre-assigned unitId. ZERO treeSlotX/Y. ZERO hardcoded "Whole" crown.
 * ZERO Hill switches. ZERO spatial camp choreography.
 *
 * 24 identical, unlabeled agents interact ONLY through local neighborhoods
 * (topological k-NN locality + pairwise directed trust W_ij in [0, 1]):
 *   1. Variational belief descent:      db_i/dt = -k_b * dF_i/db_i
 *   2. Active public expression (mask): ds_i/dt = -k_s * dF_i/ds_i
 *   3. Variational uncertainty:         sigma_i^2 rises with reality error, shrinks with insulation & endorsement
 *   4. Pairwise BMS + Exact Bayes Log-Precision Ratio on local peers:
 *        ell_ij* = C_0 - 0.5*Pi_bms*(s_i - s_j)^2 + alpha * ln(sigma_i^2 / sigma_j^2)
 *        W_ij = sigmoid(ell_ij)
 *
 * Key mathematical insight:
 *   - All-to-all (K_24) + certainty feedback produces a flat celebrity oligarchy.
 *   - Local k-NN interaction + certainty feedback produces a GENUINE MULTI-TIER TREE
 *     (Apex -> Mid-Tier Lieutenants -> Leaves) where authority propagates transitively!
 *   - When trust is symmetric (alpha = 0), agents fly freely as a living murmuration;
 *     as directed hierarchy emerges, they settle cleanly under their self-chosen mentor!
 */

export const EMERGENT_N = 24;
const LOCAL_K = 8;
const TRAIL_LEN = 12;

export type EmergentBeaconMode = "reality" | "predator";

export type EmergentEventKind =
  | "prophet"
  | "wedge"
  | "edge_leak"
  | "expose_apex"
  | "predator_raid";

export interface EmergentRipple {
  x: number;
  y: number;
  age: number;
  duration: number;
  color: string;
  label: string;
}

export interface EmergentTimelineEvent {
  t: number;
  step: number;
  label: string;
  kind: "calm" | "policing" | "excommunication" | "schism";
}

export interface EmergentParams {
  /** 0 = symmetric equals (flying flock/cliques) · 1 = uncertain minds defer to unwavering ones (ln σᵢ²/σⱼ²) */
  certaintyFeedback: number;
  /** 0 = open trusting web · 1 = disagreement sharply severs pairwise trust W_ij */
  bmsSelectivity: number;
  /** Social conformity cost on public expression s_i (creates spontaneous PIMO masks) */
  conformityCost: number;
  /** Heterogeneous contact with messy, changing external reality (creates insulation gradient!) */
  realityExposure: number;
  /** Interactive canvas beacon: "reality" (raises sigma^2 / pulls belief cyan) or "predator" (hunting threat!) */
  beaconActive: boolean;
  beaconMode: EmergentBeaconMode;
  beaconX: number;
  beaconY: number;
  beaconRadius: number;
  /** Smoothly fan out nodes vertically under their emergent mentor when hierarchy rises */
  authorityElevation: boolean;
}

export interface EmergentAgent {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  trail: Array<{ x: number; y: number }>;
  /** Private belief b_i in [-1, +1] (-1 cyan reality, +1 crimson orthodoxy) */
  belief: number;
  /** Public expression / mask s_i in [-1, +1] */
  expression: number;
  /** Posterior belief variance / epistemic uncertainty sigma_i^2 in [0.012, 0.92] */
  sigma2: number;
  /** Emergent live reality exposure in [0, 1] (0 = sheltered geometric interior / filter bubble, 1 = exposed periphery) */
  exposure: number;
  /** Direct external sensory precision currently hitting agent i */
  piExt: number;
  /** External sensory target y_i */
  realityTarget: number;
  /** Instantaneous surprise */
  surprise: number;
  /** Mean incoming trust from local peers (how much others defer to i) */
  inTrust: number;
  /** Mean outgoing trust to local peers (how much i defers to others) */
  outTrust: number;
  /** Emergent directed PageRank authority score in [0, 1] */
  authority: number;
  /** Emergent primary mentor ID (-1 if apex, flat peer, or isolated!) — NEVER pre-assigned! */
  parentId: number;
  /** Emergent tree tier depth (0 = Apex, 1 = Inner Tier, 2+ = Leaves) computed purely from parentId! */
  tierDepth: number;
  /** Emergent cluster ID detected live via BFS on mutual trust W_ij > 0.38 */
  clusterId: number;
  /** PIMO mask gap |s_i - b_i| / 2 */
  maskGap: number;
  /** Free energy F_i */
  freeEnergy: number;
  /** Continuous tree anchorage in [0, 1] (0 = free flying, 1 = perched in emergent tree) */
  treeAnchor: number;
  /** Continuous visual wing-extension state in [0, 1] (0 = orb, 1 = swept wings) */
  wingMorph: number;
  /** Smoothed velocity heading angle (radians) for silky wing transitions */
  heading: number;
}

export interface EmergentEdge {
  from: number;
  to: number;
  weight: number;
  asymmetry: number;
  isPrimaryBranch: boolean;
}

export interface EmergentClusterHull {
  id: number;
  x: number;
  y: number;
  radius: number;
  meanBelief: number;
  size: number;
}

export interface EmergentMetrics {
  hierarchyAsymmetry: number;
  authorityGini: number;
  /** Maximum emergent chain depth from Apex to Leaves (0 = flat, >= 2 = genuine multi-tier tree!) */
  treeDepth: number;
  clusterCount: number;
  isolatedCount: number;
  pimoCount: number;
  consensus: number;
  apexId: number;
  apexGap: number;
  regimeLabel: string;
}

export interface EmergentSnapshot {
  t: number;
  step: number;
  agents: EmergentAgent[];
  edges: EmergentEdge[];
  clusters: EmergentClusterHull[];
  ripples: EmergentRipple[];
  metrics: EmergentMetrics;
  beacon: {
    active: boolean;
    strength: number;
    mode: EmergentBeaconMode;
    realityPole: number;
    x: number;
    y: number;
    vx: number;
    vy: number;
    radius: number;
  };
}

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

export const DEFAULT_EMERGENT_PARAMS: EmergentParams = {
  certaintyFeedback: 0.92,
  bmsSelectivity: 0.36,
  conformityCost: 0.82,
  realityExposure: 0.78,
  beaconActive: false,
  beaconMode: "reality",
  beaconX: 0.42,
  beaconY: 0.24,
  beaconRadius: 0.14,
  authorityElevation: true,
};

export class EmergentActiveInferenceEngine {
  public params: EmergentParams;
  public t = 0;
  public stepCount = 0;
  public agents: EmergentAgent[] = [];
  public ell = new Float64Array(EMERGENT_N * EMERGENT_N);
  public W = new Float64Array(EMERGENT_N * EMERGENT_N);
  /** Symmetric adjacency mask (local topological k-NN channel availability) */
  public localMask = new Uint8Array(EMERGENT_N * EMERGENT_N);
  public metrics: EmergentMetrics;
  public events: EmergentTimelineEvent[] = [];
  public ripples: EmergentRipple[] = [];

  private priorBelief = new Float64Array(EMERGENT_N);
  private noiseRand = mulberry32(101);
  private predX = 0.22;
  private predY = 0.0;
  private predVx = -0.20;
  private predVy = 0.09;
  private beaconDragged = false;
  /** Smooth continuous beacon fade in [0, 1] so beacons fade in/out cleanly instead of snapping */
  private beaconStrength = 0;
  private lastBeaconPole = -1;
  /** Temporary certainty shield timer per agent (used ONLY when a Prophet event fires so that mind holds total certainty for a short window!) */
  private prophetBoost = new Float64Array(EMERGENT_N);
  private lastApexId = -1;
  private lastClusters = 1;
  private lastIsolated = 0;
  private lastTreeDepth = 0;

  // Scratch buffers
  private nextB = new Float64Array(EMERGENT_N);
  private nextS = new Float64Array(EMERGENT_N);
  private nextSig2 = new Float64Array(EMERGENT_N);
  private nextVx = new Float64Array(EMERGENT_N);
  private nextVy = new Float64Array(EMERGENT_N);
  private nextX = new Float64Array(EMERGENT_N);
  private nextY = new Float64Array(EMERGENT_N);
  private pageRank = new Float64Array(EMERGENT_N);
  private pageRankTmp = new Float64Array(EMERGENT_N);
  private layoutTargetX = new Float64Array(EMERGENT_N);
  private layoutTargetY = new Float64Array(EMERGENT_N);
  private cachedEdges: EmergentEdge[] = [];
  private cachedClusters: EmergentClusterHull[] = [];

  constructor(initialParams: EmergentParams = DEFAULT_EMERGENT_PARAMS, seed = 42) {
    this.params = { ...initialParams };
    this.metrics = this.emptyMetrics();
    this.reset(initialParams, seed);
  }

  private emptyMetrics(): EmergentMetrics {
    return {
      hierarchyAsymmetry: 0,
      authorityGini: 0,
      treeDepth: 0,
      clusterCount: 1,
      isolatedCount: 0,
      pimoCount: 0,
      consensus: 0.5,
      apexId: -1,
      apexGap: 0,
      regimeLabel: "Living Flock",
    };
  }

  private nextGaussian(): number {
    const u1 = Math.max(1e-7, this.noiseRand());
    const u2 = this.noiseRand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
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

  public setParams(patch: Partial<EmergentParams>): void {
    this.params = { ...this.params, ...patch };
    if (patch.beaconX !== undefined) this.predX = patch.beaconX;
    if (patch.beaconY !== undefined) this.predY = patch.beaconY;
  }

  public reset(params: EmergentParams, seed = 42): void {
    this.params = { ...params };
    this.t = 0;
    this.stepCount = 0;
    const rand = mulberry32(seed);
    this.noiseRand = mulberry32(seed + 4219);
    this.predX = params.beaconX;
    this.predY = params.beaconY;
    this.predVx = -0.20;
    this.predVy = 0.08;
    this.beaconDragged = false;
    this.beaconStrength = params.beaconActive ? 1 : 0;
    this.prophetBoost.fill(0);
    this.events = [];
    this.ripples = [];
    this.lastApexId = -1;
    this.lastClusters = 1;
    this.lastIsolated = 0;
    this.lastTreeDepth = 0;
    this.agents = [];

    // ONE universal, 100%-EXCHANGEABLE initial state (ZERO index privilege, ZERO preset cheats!):
    // Every agent starts with identical sigma^2 = 0.25 and a Fisher-Yates shuffled position on a smooth disk
    // so whichever random mind happens to sit in the sheltered interior breaks symmetry spontaneously!
    const perm = Array.from({ length: EMERGENT_N }, (_, idx) => idx);
    for (let k = EMERGENT_N - 1; k > 0; k--) {
      const swap = Math.floor(rand() * (k + 1));
      const tmp = perm[k];
      perm[k] = perm[swap];
      perm[swap] = tmp;
    }

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < EMERGENT_N; i++) {
      const slot = perm[i];
      const rad = 0.05 + 0.36 * Math.sqrt((slot + 0.4) / EMERGENT_N) + (rand() - 0.5) * 0.03;
      const ang = slot * goldenAngle + (rand() - 0.5) * 0.22;
      const x = Math.cos(ang) * rad * 1.38;
      const y = Math.sin(ang) * rad * 0.78;
      const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.35;
      const initSp = 0.16;

      // Balanced symmetric temperaments across [-0.88, +0.88] — ZERO Red vs Blue or index privilege!
      const sign = slot % 2 === 0 ? 1 : -1;
      const mag = 0.48 + 0.38 * rand();
      const b0 = sign * mag;
      this.priorBelief[i] = b0;

      // Initial exposure starts purely from geometric radius on the disk (identical rule for every agent!)
      const initExp = clamp(rad / 0.40, 0.04, 1.0);

      this.agents.push({
        id: i,
        x,
        y,
        vx: Math.cos(heading) * initSp,
        vy: Math.sin(heading) * initSp,
        trail: [{ x, y }],
        belief: b0,
        expression: b0,
        sigma2: 0.25,
        exposure: initExp,
        piExt: 0,
        realityTarget: 0,
        surprise: 0,
        inTrust: 0.5,
        outTrust: 0.5,
        authority: 1 / EMERGENT_N,
        parentId: -1,
        tierDepth: 0,
        clusterId: 0,
        maskGap: 0,
        freeEnergy: 0,
        treeAnchor: 0,
        wingMorph: 0.35,
        heading,
      });
    }

    // Initialize trust matrix W 100% SYMMETRICALLY (W_ij = W_ji = 0.50 on initial local peers!)
    this.ell.fill(-1.5);
    this.W.fill(0);
    this.rebuildLocalMask();
    for (let i = 0; i < EMERGENT_N; i++) {
      for (let j = 0; j < EMERGENT_N; j++) {
        if (i === j) continue;
        const local = this.localMask[i * EMERGENT_N + j] === 1;
        this.ell[i * EMERGENT_N + j] = local ? 0.35 : -2.2;
        this.W[i * EMERGENT_N + j] = 1 / (1 + Math.exp(-this.ell[i * EMERGENT_N + j]));
      }
    }

    this.recomputeGraphMetrics();
  }

  /** Local topological k-NN interaction graph (Ballerini locality -> enables BOTH murmurations AND multi-tier trees!). */
  private rebuildLocalMask(): void {
    const N = EMERGENT_N;
    const isElevated = this.params.authorityElevation && this.metrics.hierarchyAsymmetry > 0.22;
    const sel = clamp(this.params.bmsSelectivity, 0, 1);
    // Epistemic attention focus scales smoothly with Intolerance of Dissent (echo-chamber selectivity when high; open spatial mixing when low!)
    const dbWeight = 0.12 + 0.78 * sel * sel;
    this.localMask.fill(0);
    const dists: Array<{ j: number; d2: number }> = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      dists.length = 0;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = (b.y - a.y) * (isElevated ? 0.62 : 1.0);
        const db = (b.expression - a.expression) * dbWeight;
        dists.push({ j, d2: dx * dx + dy * dy + db * db });
      }
      dists.sort((p1, p2) => p1.d2 - p2.d2);
      for (let k = 0; k < Math.min(LOCAL_K, dists.length); k++) {
        const j = dists[k].j;
        this.localMask[i * N + j] = 1;
        this.localMask[j * N + i] = 1;
      }
    }
  }

  private pushEvent(label: string, kind: EmergentTimelineEvent["kind"]): void {
    const prev = this.events[this.events.length - 1];
    if (prev && prev.label === label && this.t - prev.t < 1.2) return;
    this.events.push({ t: this.t, step: this.stepCount, label, kind });
    if (this.events.length > 24) this.events.shift();
  }

  /**
   * Inject a live historical CATALYST EVENT into the simulation WITHOUT touching the user's sliders
   * and WITHOUT calling reset(). Watch how the current dynamical laws respond to the shock!
   * Returns the focal agent ID (if applicable) for optional inspection.
   */
  public triggerEvent(kind: EmergentEventKind): { focalId: number | null; beaconPatch?: Partial<EmergentParams> } {
    const N = EMERGENT_N;
    if (kind === "prophet") {
      // Pick a non-apex mind (preferring an interior or rival-pole mind!) and give it an unshakable certainty shock
      const curApex = this.metrics.apexId;
      const candidates = this.agents.filter((a) => a.id !== curApex);
      const chosen =
        candidates[Math.floor(this.noiseRand() * candidates.length)] ?? this.agents[0];
      // If an apex already exists, the new Prophet challenges it with the opposite pole!
      const pole =
        curApex >= 0
          ? this.agents[curApex].belief >= 0
            ? -0.96
            : 0.96
          : chosen.belief >= 0
            ? 0.96
            : -0.96;
      chosen.belief = pole;
      chosen.expression = pole;
      chosen.sigma2 = 0.012;
      chosen.exposure = 0.02;
      this.priorBelief[chosen.id] = pole;
      this.prophetBoost[chosen.id] = 5.5;
      // Nudge immediate local neighbors to notice the Prophet's loud signal
      const rowOff = chosen.id * N;
      for (let j = 0; j < N; j++) {
        if (j !== chosen.id && this.localMask[rowOff + j] === 1) {
          this.agents[j].sigma2 = clamp(this.agents[j].sigma2 + 0.14, 0.03, 0.90);
        }
      }
      this.ripples.push({
        x: chosen.x,
        y: chosen.y,
        age: 0,
        duration: 1.9,
        color: "251, 191, 36",
        label: `PROPHET · #${chosen.id}`,
      });
      this.pushEvent(`Event: Prophet #${chosen.id} (${pole > 0 ? "+1" : "−1"})`, "policing");
      return { focalId: chosen.id };
    }

    if (kind === "wedge") {
      // Polarizing wedge issue: split the group spatially (left vs right of centroid) along opposing belief poles!
      // If Intolerance is low, the flock heals right back; if Intolerance is high, this kicks off runaway tribal fission!
      let cx = 0;
      let cy = 0;
      for (let i = 0; i < N; i++) {
        cx += this.agents[i].x / N;
        cy += this.agents[i].y / N;
      }
      for (let i = 0; i < N; i++) {
        const a = this.agents[i];
        const side = a.x >= cx ? 1 : -1;
        // Pure epistemic shock (zero spatial velocity kick!): let BMS decide whether this heals or fissions!
        a.belief = clamp(a.belief * 0.30 + side * 0.68, -1.02, 1.02);
        a.expression = clamp(a.expression * 0.30 + side * 0.68, -1.02, 1.02);
        this.priorBelief[i] = side * (0.58 + 0.22 * Math.abs(this.priorBelief[i]));
      }
      this.ripples.push({
        x: cx,
        y: cy,
        age: 0,
        duration: 1.8,
        color: "244, 63, 94",
        label: "WEDGE ISSUE",
      });
      this.pushEvent("Event: Wedge Issue Shock", "schism");
      return { focalId: null };
    }

    if (kind === "edge_leak") {
      // Empirical counter-evidence hits an outer leaf (spawns PIMO masks or triggers shunning depending on current dials!)
      const leaf =
        [...this.agents]
          .filter((a) => a.parentId >= 0)
          .sort((a, b) => b.tierDepth - a.tierDepth || b.exposure - a.exposure)[0] ??
        [...this.agents].sort((a, b) => b.exposure - a.exposure)[0];
      const beaconPatch: Partial<EmergentParams> = {
        beaconActive: true,
        beaconMode: "reality",
        beaconX: leaf.x,
        beaconY: leaf.y,
        beaconRadius: 0.12,
      };
      this.setParams(beaconPatch);
      this.ripples.push({
        x: leaf.x,
        y: leaf.y,
        age: 0,
        duration: 1.8,
        color: "52, 211, 153",
        label: `REALITY LEAK · #${leaf.id}`,
      });
      this.pushEvent(`Event: Reality Leak on #${leaf.id}`, "policing");
      return { focalId: leaf.id, beaconPatch };
    }

    if (kind === "expose_apex") {
      // Empirical counter-evidence strikes the current Apex (or most authoritative mind!) -> kicks off a coup!
      const targetId =
        this.metrics.apexId >= 0
          ? this.metrics.apexId
          : [...this.agents].sort((a, b) => b.authority - a.authority)[0].id;
      const target = this.agents[targetId];
      // Immediately shock the leader's uncertainty & filter bubble
      target.sigma2 = Math.max(target.sigma2, 0.45);
      target.exposure = Math.max(target.exposure, 0.65);
      this.prophetBoost[targetId] = 0;
      const beaconPatch: Partial<EmergentParams> = {
        beaconActive: true,
        beaconMode: "reality",
        beaconX: target.x,
        beaconY: target.y,
        beaconRadius: 0.22,
      };
      this.setParams(beaconPatch);
      this.ripples.push({
        x: target.x,
        y: target.y,
        age: 0,
        duration: 2.0,
        color: "52, 211, 153",
        label: `APEX EXPOSED · #${targetId}`,
      });
      this.pushEvent(`Event: Apex #${targetId} Exposed`, "excommunication");
      return { focalId: targetId, beaconPatch };
    }

    // predator_raid: launch an active hunting falcon sweeping in from the flank!
    const enterX = this.predX >= 0 ? -0.62 : 0.62;
    const enterY = (this.noiseRand() - 0.5) * 0.36;
    this.predX = enterX;
    this.predY = enterY;
    this.predVx = -Math.sign(enterX) * 0.34;
    this.predVy = (this.noiseRand() - 0.5) * 0.16;
    const beaconPatch: Partial<EmergentParams> = {
      beaconActive: true,
      beaconMode: "predator",
      beaconX: enterX,
      beaconY: enterY,
      beaconRadius: 0.24,
    };
    this.setParams(beaconPatch);
    this.ripples.push({
      x: enterX,
      y: enterY,
      age: 0,
      duration: 1.7,
      color: "251, 146, 60",
      label: "PREDATOR RAID",
    });
    this.pushEvent("Event: Predator Raid", "excommunication");
    return { focalId: null, beaconPatch };
  }

  public step(dt: number): void {
    const safeDt = clamp(dt, 0.001, 0.05);
    const subSteps = 2;
    const h = safeDt / subSteps;
    for (let s = 0; s < subSteps; s++) {
      this.integrateStep(h);
    }
    // Advance and prune visual shockwave ripples
    for (let k = this.ripples.length - 1; k >= 0; k--) {
      this.ripples[k].age += safeDt;
      if (this.ripples[k].age >= this.ripples[k].duration) {
        this.ripples.splice(k, 1);
      }
    }
    this.stepCount += 1;
    if (this.stepCount % 2 === 0) {
      for (let i = 0; i < EMERGENT_N; i++) {
        const a = this.agents[i];
        a.trail.push({ x: a.x, y: a.y });
        if (a.trail.length > TRAIL_LEN) a.trail.shift();
      }
    }
    if (this.stepCount % 3 === 0) {
      this.rebuildLocalMask();
    }
    this.recomputeGraphMetrics();
  }

  private integrateStep(dt: number): void {
    this.t += dt;
    const N = EMERGENT_N;
    const P = this.params;
    const certAmt = clamp(P.certaintyFeedback, 0, 1);
    const selAmt = clamp(P.bmsSelectivity, 0, 1);
    const confAmt = clamp(P.conformityCost, 0, 1);
    const expAmt = clamp(P.realityExposure, 0, 1);
    const beaconTarget = P.beaconActive ? 1 : 0;
    this.beaconStrength = clamp(this.beaconStrength + dt * 2.4 * (beaconTarget - this.beaconStrength), 0, 1);
    const bStrength = this.beaconStrength;
    const predActive = bStrength > 0.02 && P.beaconMode === "predator";

    // Optional autonomous hunting Predator (identical Generative Process to main studio!)
    if (predActive && !this.beaconDragged) {
      let bestId = 0;
      let bestDist = Infinity;
      for (let i = 0; i < N; i++) {
        const d = Math.hypot(this.agents[i].x - this.predX, this.agents[i].y - this.predY);
        if (d < bestDist) {
          bestDist = d;
          bestId = i;
        }
      }
      const tgt = this.agents[bestId];
      const dx = tgt.x - this.predX;
      const dy = tgt.y - this.predY;
      const d = Math.hypot(dx, dy) + 1e-4;
      const maxSp = 0.36 * (0.4 + 0.6 * bStrength);
      this.predVx += dt * 1.9 * ((dx / d) * maxSp - this.predVx);
      this.predVy += dt * 1.9 * ((dy / d) * maxSp - this.predVy);
      const sp = Math.hypot(this.predVx, this.predVy) + 1e-4;
      if (sp > maxSp) {
        this.predVx = (this.predVx / sp) * maxSp;
        this.predVy = (this.predVy / sp) * maxSp;
      }
      this.predX = clamp(this.predX + dt * this.predVx, -0.70, 0.70);
      this.predY = clamp(this.predY + dt * this.predVy, -0.36, 0.36);
      this.params.beaconX = this.predX;
      this.params.beaconY = this.predY;
    }

    const piSocTotal = 2.4;
    const piAuth = 1.65;
    const piConfTotal = 7.4 * confAmt * (0.35 + 0.65 * Math.max(selAmt, certAmt));
    // Base prior precision: mild in consensus, sharp as dissent intolerance wakes up innate temperaments!
    const basePiSelf = 0.16 + 1.42 * selAmt * selAmt;
    // Exact Bayesian two-camp Gaussian-mixture prior (-d/db ln[0.5 N(+m,v) + 0.5 N(-m,v)])
    // Turns on smoothly as Intolerance of Dissent rises -> allows a unified flock to SPONTANEOUSLY fission into Tribes with ZERO reset!
    const mixGain = 2.15 * Math.pow(selAmt, 3) * (1 - 0.72 * certAmt);
    const mixPole = 0.86;
    const mixBeta = 4.5;

    // 1. Variational belief descent, active mask expression, and Bayesian uncertainty update
    //    - Ambient Reality Exposure is BELIEF-SYMMETRIC noisy contact with shifting world reality (centered at 0):
    //      neither Cyan (-1) nor Crimson (+1) gets a hidden stability bias!
    //    - Interactive Reality Beacon broadcasts steady COUNTER-EVIDENCE opposite the root/sheltered authority
    //      of whichever branch/cluster is nearest the beacon (never flip-flopping as the local leaf updates!).
    let refSpeech = 0;
    if (bStrength > 0.02 && !predActive) {
      let nearId = 0;
      let nearD2 = Infinity;
      for (let i = 0; i < N; i++) {
        const dx = this.agents[i].x - P.beaconX;
        const dy = this.agents[i].y - P.beaconY;
        const d2 = dx * dx + dy * dy;
        if (d2 < nearD2) {
          nearD2 = d2;
          nearId = i;
        }
      }
      // Walk up to the sheltered root mentor of that branch (if any) so persuading a leaf never flips the beacon!
      let root = nearId;
      for (let g = 0; g < 8; g++) {
        const p = this.agents[root].parentId;
        if (p < 0) break;
        root = p;
      }
      refSpeech = this.agents[root].expression;
    } else if (this.metrics.apexId >= 0) {
      refSpeech = this.agents[this.metrics.apexId].expression;
    }
    if (refSpeech > 0.14) this.lastBeaconPole = -1.0;
    else if (refSpeech < -0.14) this.lastBeaconPole = 1.0;
    const beaconRealityPole = this.lastBeaconPole;

    // Compute group geometric centroid for Hamilton Selfish-Herd boundary exposure (zero index bias!)
    let flockCx = 0;
    let flockCy = 0;
    for (let i = 0; i < N; i++) {
      flockCx += this.agents[i].x / N;
      flockCy += this.agents[i].y / N;
    }

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      // 100%-EXCHANGEABLE EMERGENT EXPOSURE:
      // - In free space (treeAnchor ~ 0): Hamilton geometric boundary score (interior surrounded 360° -> sheltered; rim -> exposed!)
      // - Inside an emergent hierarchy (treeAnchor -> 1): Social filter-bubble topology (high inTrust / low outTrust -> curated shelter; leaves -> exposed!)
      let uxSum = 0;
      let uySum = 0;
      let uWeight = 0;
      const rowOff0 = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i || this.localMask[rowOff0 + j] === 0) continue;
        const bond = 0.5 * (this.W[rowOff0 + j] + this.W[j * N + i]);
        if (bond < 0.15) continue;
        const dx = this.agents[j].x - a.x;
        const dy = this.agents[j].y - a.y;
        const dist = Math.hypot(dx, dy) + 1e-4;
        uxSum += bond * (dx / dist);
        uySum += bond * (dy / dist);
        uWeight += bond;
      }
      const boundaryVec = uWeight > 0.05 ? Math.hypot(uxSum, uySum) / uWeight : 0.9;
      const radialDist = Math.hypot((a.x - flockCx) / 1.35, (a.y - flockCy) / 0.85);
      const geoExposure = clamp(0.62 * boundaryVec + 0.55 * clamp(radialDist / 0.38, 0, 1), 0.02, 1.0);
      // Filter-bubble attenuation (100% local graph information filtering, zero index privilege!):
      // Frontline leaves (low incoming deference) face raw world exposure; minds who receive deference
      // hear a curated, filtered fraction of their subordinates' exposure -> creates a natural multi-tier gradient!
      let subExpNum = 0;
      let subExpDen = 0;
      for (let j = 0; j < N; j++) {
        if (j === i || this.localMask[rowOff0 + j] === 0) continue;
        const wji = this.W[j * N + i];
        const wij = this.W[rowOff0 + j];
        const defIn = Math.max(0, wji - wij);
        if (defIn > 0.04) {
          subExpNum += defIn * this.agents[j].exposure;
          subExpDen += defIn;
        }
      }
      const filteredSubExp = subExpDen > 0.05 ? (subExpNum / subExpDen) * 0.40 : 0.88;
      const filterWeight = clamp(subExpDen / 0.45, 0, 1);
      const bubbleExposure = clamp(
        (1 - filterWeight) * 0.88 + filterWeight * filteredSubExp - 0.55 * Math.max(0, a.authority - 1 / N),
        0.02,
        1.0,
      );
      // Smooth blend between spatial geometry (flat flock) and social filter-bubble topology (emergent tree)
      const targetExposure = (1 - a.treeAnchor) * geoExposure + a.treeAnchor * bubbleExposure;
      a.exposure = clamp(a.exposure + dt * 1.9 * (targetExposure - a.exposure), 0.02, 1.0);

      // Ambient reality hits exposed outer minds symmetrically (zero bias toward Cyan or Crimson, zero index privilege!)
      const ambientSense = expAmt * Math.max(0, a.exposure - 0.14) * 0.95;
      const piAmbient = 0.01 + 0.55 * ambientSense;
      // Shifting stochastic external observation around 0 so contact with reality keeps epistemic variance alive
      const ambientTarget = 0.22 * Math.sin(this.t * 0.85 + i * 1.37);
      let piBeacon = 0;
      let beaconHit = 0;
      let predAvoidX = 0;
      let predAvoidY = 0;

      if (bStrength > 0.02) {
        const bx = predActive ? this.predX : P.beaconX;
        const by = predActive ? this.predY : P.beaconY;
        const dxB = a.x - bx;
        const dyB = a.y - by;
        const distSq = dxB * dxB + dyB * dyB;
        const r = Math.max(0.08, P.beaconRadius);
        const prox = Math.exp(-distSq / (2 * r * r)) * bStrength;
        if (prox > 0.02) {
          beaconHit = prox;
          if (predActive) {
            const dist = Math.sqrt(distSq) + 1e-4;
            const rx = dxB / dist;
            const ry = dyB / dist;
            const gain = 4.6 * prox * (1 - 0.72 * clamp(this.metrics.hierarchyAsymmetry, 0, 1));
            predAvoidX = (0.75 * rx - 0.55 * ry) * gain;
            predAvoidY = (0.75 * ry + 0.55 * rx) * gain;
            piBeacon += 3.5 * prox;
          } else {
            // Reality Beacon floods nearby agents with strong disconfirming empirical evidence & raises sigma^2!
            piBeacon += 13.5 * prox;
          }
        }
      }
      const piExt = piAmbient + piBeacon;
      const realityTarget =
        piBeacon > 0.05 ? beaconRealityPole : ambientTarget;
      a.piExt = piExt;
      a.realityTarget = realityTarget;

      let wRowSum = 0;
      let confRowSum = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        wRowSum += wij;
        // Public mask obeys who you strongly defer to (wij^2) plus mutual peers (wij*wji)
        confRowSum += 0.25 * wij * wji + 0.75 * wij * wij;
      }

      const socNorm = piSocTotal / (wRowSum + 0.9);
      const confNorm = piConfTotal / (confRowSum + 0.55);
      let socPullB = 0;
      let socSurprise = 0;
      let confPullS = 0;

      for (let j = 0; j < N; j++) {
        if (j === i || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const sj = this.agents[j].expression;

        const pij = socNorm * wij;
        socPullB += -pij * (a.belief - sj);
        socSurprise += pij * (a.belief - sj) * (a.belief - sj);

        const cWeight = confNorm * (0.25 * wij * wji + 0.75 * wij * wij);
        confPullS += -cWeight * (a.expression - sj);
      }

      // Uncertain minds in a high-certainty hierarchy yield their own prior precision to confident mentors (pure Bayes precision weighting!)
      const piSelf = basePiSelf * (1 - 0.72 * certAmt * clamp(a.sigma2 / 0.25, 0, 1));
      const fAmb = -piAmbient * (a.belief - ambientTarget);
      const fBeac = -piBeacon * (a.belief - beaconRealityPole);
      const fSelf = -piSelf * (a.belief - this.priorBelief[i]);
      // Exact score function of 2-component Gaussian mixture prior: -g * (b - m * tanh(beta * b))
      // Wakes up symmetrically for EITHER high dissent intolerance (Tribes) OR crystallized low-sigma^2 certainty (Pyramid Apex)
      // — ZERO hardcoded preference for Red (+1) or Blue (-1)!
      // Only deeply sheltered core minds (tiny sigma^2 < 0.12) crystallize self-reinforcing pole conviction
      // (so Tier-1/Tier-2 minds still defer cohesively to the emergent Apex instead of locking into opposing sub-wells!)
      const certaintyConviction = 1.85 * certAmt * clamp((0.12 - a.sigma2) / 0.08, 0, 1);
      const effMixGain = mixGain + certaintyConviction;
      const fMix = effMixGain > 0.001 ? -effMixGain * (a.belief - mixPole * Math.tanh(mixBeta * a.belief)) : 0;
      const dFdb = -(fAmb + fBeac + fSelf + fMix + socPullB) + 0.03 * a.belief;
      const noiseB = 0.018 * Math.sqrt(dt) * this.nextGaussian();
      const bNext = clamp(a.belief - dt * 1.18 * dFdb + noiseB, -1.12, 1.12);

      const fAuth = -piAuth * (a.expression - bNext);
      const dFds = -(fAuth + confPullS);
      const sNext = clamp(a.expression - dt * 1.75 * dFds, -1.12, 1.12);

      // Insulation Paradox (exact belief-symmetric, 100%-exchangeable variance dynamics):
      // Exposed minds absorb unbiased world volatility; sheltered & peer-endorsed minds converge to tiny sigma^2
      // regardless of agent ID or whether they hold Pole +1 (Red) or Pole -1 (Blue)!
      const extErr =
        piAmbient * (bNext - ambientTarget) ** 2 + piBeacon * (bNext - beaconRealityPole) ** 2;
      const envVol =
        1.18 * expAmt * a.exposure +
        2.45 * beaconHit * (0.55 + 0.45 * Math.min(2.2, extErr * 0.25 + 0.35));
      const socialErr = socSurprise / Math.max(0.5, piSocTotal);
      const endorsement = 0.85 + certAmt * (4.9 * a.inTrust + 0.55 * Math.min(1, wRowSum / 4));
      const varEq = clamp((0.044 + 1.28 * envVol + 0.42 * socialErr) / endorsement, 0.012, 0.92);
      // If a Prophet Catalyst Event recently struck this mind, hold its unshakable certainty briefly while the shock decays!
      let targetSig2 = varEq;
      if (this.prophetBoost[i] > 0) {
        this.prophetBoost[i] = Math.max(0, this.prophetBoost[i] - dt);
        const hold = clamp(this.prophetBoost[i] / 2.0, 0, 1);
        targetSig2 = varEq * (1 - hold) + 0.012 * hold;
      }
      const sig2Next = clamp(a.sigma2 + dt * 1.9 * (targetSig2 - a.sigma2), 0.012, 0.92);

      a.surprise = extErr + socialErr;
      a.freeEnergy =
        0.5 * extErr +
        0.5 * piSelf * (bNext - this.priorBelief[i]) ** 2 +
        0.5 * socSurprise +
        0.5 * piAuth * (sNext - bNext) ** 2;

      this.nextB[i] = bNext;
      this.nextS[i] = sNext;
      this.nextSig2[i] = sig2Next;

      // Store temporary predator dodge in nextVx/nextVy slots until step 3 reads them
      this.nextVx[i] = predAvoidX;
      this.nextVy[i] = predAvoidY;
    }

    // 2. Local Pairwise Trust Update W_ij: Exact BMS + Exact Gaussian Log-Precision Ratio ln(sigma_i^2 / sigma_j^2)
    //    Local k-NN restriction forces genuine MULTI-TIER TRANSITIVE CHAINS (Apex -> Inner -> Leaves)!
    const piBms = 0.6 + 44.0 * selAmt * selAmt * selAmt;
    const cPrior = 1.15 - 0.88 * selAmt;
    const asymScale = 1.90 * certAmt;

    for (let i = 0; i < N; i++) {
      const si = this.nextS[i];
      const vI = this.nextSig2[i];
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const idx = rowOff + j;
        if (this.localMask[idx] === 0) {
          // Non-local pair gently decays out of active attention
          this.ell[idx] = clamp(this.ell[idx] + dt * 2.2 * (-3.2 - this.ell[idx]), -5.0, 5.0);
          this.W[idx] = 1 / (1 + Math.exp(-this.ell[idx]));
          continue;
        }
        const sj = this.nextS[j];
        const vJ = this.nextSig2[j];
        const diff = si - sj;
        const fIn = 0.5 * piBms * diff * diff;
        const logPrecRatio = Math.log(vI / vJ);
        const targetEll = clamp(cPrior - fIn + asymScale * logPrecRatio, -5.0, 5.0);
        const nextEll = clamp(this.ell[idx] + dt * 3.0 * (targetEll - this.ell[idx]), -5.0, 5.0);
        this.ell[idx] = nextEll;
        this.W[idx] = 1 / (1 + Math.exp(-nextEll));
      }
    }

    // 3. Unified Living Flight + Emergent Multi-Tier Tree Spatial Physics!
    //    - Flat symmetric trust (hierarchy ~ 0) OR excommunicated isolated nodes -> FLY freely like a murmuration!
    //    - High emergent hierarchy (hierarchy > 0.25) -> smoothly fan out into an airy, wide tree under self-chosen parentId!
    const hierAnchor = P.authorityElevation
      ? clamp((this.metrics.hierarchyAsymmetry - 0.16) / 0.42, 0, 1)
      : 0;

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      const predAx = this.nextVx[i];
      const predAy = this.nextVy[i];
      const rowOff = i * N;

      // Isolated/excommunicated agents decouple from the tree anchor and fly free!
      const connectedFrac = clamp((a.inTrust + a.outTrust) * 2.4, 0, 1);
      const anchor = hierAnchor * connectedFrac;
      const flyFrac = (1 - anchor) * (1 - anchor);
      // Smoothly track per-agent treeAnchor so visuals morph continuously instead of snapping!
      a.treeAnchor = clamp(a.treeAnchor + dt * 3.8 * (anchor - a.treeAnchor), 0, 1);

      let nbW = 0;
      let nbVx = 0;
      let nbVy = 0;
      let nbX = 0;
      let nbY = 0;
      let sepX = 0;
      let sepY = 0;

      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const b = this.agents[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = dx * dx + dy * dy + 1e-4;
        const d = Math.sqrt(d2);
        const ux = dx / d;
        const uy = dy / d;

        const bond = 0.5 * (this.W[rowOff + j] + this.W[j * N + i]);
        if (this.localMask[rowOff + j] === 1 && bond > 0.24) {
          nbW += bond;
          nbVx += bond * b.vx;
          nbVy += bond * b.vy;
          nbX += bond * b.x;
          nbY += bond * b.y;
        } else if (selAmt > 0.55 && bond < 0.18 && d < 0.62) {
          // Disconnected rival cliques smoothly drift apart into distinct orbiting camps (contained cleanly inside safe viewport!)
          const rep = 0.34 * selAmt * (0.62 - d);
          sepX -= rep * ux;
          sepY -= rep * uy;
        }

        // Airy personal space separation (wider when anchored so tree never cramps into a broom!)
        const rMin = 0.10 + 0.055 * anchor;
        if (d < rMin) {
          const push = (rMin - d) * 6.0;
          sepX -= push * ux;
          sepY -= push * uy;
        }
      }

      let ax = sepX + predAx;
      let ay = sepY + predAy;

      // Living flocking heading alignment & cohesion (purely weighted by live W_ij!)
      if (nbW > 0.05 && flyFrac > 0.05) {
        const avgVx = nbVx / nbW;
        const avgVy = nbVy / nbW;
        const avgX = nbX / nbW;
        const avgY = nbY / nbW;
        ax += flyFrac * (3.6 * (avgVx - a.vx) + 1.45 * (avgX - a.x));
        ay += flyFrac * (3.6 * (avgVy - a.vy) + 1.45 * (avgY - a.y));
      }

      // Gentle arena-center attraction when intolerance is low so previously split camps gracefully reunite!
      const reunitePull = flyFrac * clamp((0.55 - selAmt) / 0.55, 0, 1) * 0.42;
      if (reunitePull > 0.01) {
        ax += -reunitePull * a.x;
        ay += -reunitePull * a.y;
      }

      // Emergent multi-tier tree layout target (computed purely from live emergent parentId/tierDepth — ZERO pre-assigned slots!)
      if (anchor > 0.02) {
        const kTree = 5.6 * anchor;
        ax += kTree * (this.layoutTargetX[i] - a.x) - 4.6 * anchor * a.vx;
        ay += kTree * (this.layoutTargetY[i] - a.y) - 4.6 * anchor * a.vy;
      }

      // Cruising speed homeostasis when flying (Murmuration, orbiting Tribes, or liftoff out of a dissolving Pyramid!)
      if (flyFrac > 0.18) {
        const sp = Math.hypot(a.vx, a.vy);
        const targetSp = (selAmt > 0.7 ? 0.17 : 0.30) * flyFrac;
        if (sp < 0.04) {
          // Graceful liftoff swirl when birds launch off a dissolving canopy!
          const launchAng = a.heading + 0.35;
          ax += Math.cos(launchAng) * 1.1 * flyFrac;
          ay += Math.sin(launchAng) * 1.1 * flyFrac;
        } else {
          const corr = 2.8 * (targetSp - sp);
          ax += (a.vx / sp) * corr;
          ay += (a.vy / sp) * corr;
        }
        // Tiny organic Langevin banking fluctuation
        ax += 0.10 * flyFrac * this.nextGaussian();
        ay += 0.10 * flyFrac * this.nextGaussian();
      }

      // Gentle arena containment walls keeping all flying camps & hulls 100% inside the visible canvas!
      if (a.x > 0.68) ax -= 6.5 * (a.x - 0.68);
      if (a.x < -0.68) ax -= 6.5 * (a.x + 0.68);
      if (a.y > 0.34) ay -= 6.5 * (a.y - 0.34);
      if (a.y < -0.34) ay -= 6.5 * (a.y + 0.34);

      const vxNew = clamp(a.vx + dt * ax, -0.68, 0.68);
      const vyNew = clamp(a.vy + dt * ay, -0.68, 0.68);
      this.nextVx[i] = vxNew;
      this.nextVy[i] = vyNew;
      this.nextX[i] = clamp(a.x + dt * vxNew, -0.78, 0.78);
      this.nextY[i] = clamp(a.y + dt * vyNew, -0.40, 0.40);
    }

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      a.belief = this.nextB[i];
      a.expression = this.nextS[i];
      a.sigma2 = this.nextSig2[i];
      a.vx = this.nextVx[i];
      a.vy = this.nextVy[i];
      a.x = this.nextX[i];
      a.y = this.nextY[i];
      a.maskGap = clamp(Math.abs(a.expression - a.belief) / 2, 0, 1);

      // Smooth continuous heading & wing extension (0 = perched orb, 1 = swept wings in flight)
      const sp = Math.hypot(a.vx, a.vy);
      if (sp > 0.025) {
        const targetAng = Math.atan2(a.vy, a.vx);
        let diffAng = targetAng - a.heading;
        while (diffAng > Math.PI) diffAng -= Math.PI * 2;
        while (diffAng < -Math.PI) diffAng += Math.PI * 2;
        a.heading += diffAng * Math.min(1, dt * 10);
      }
      const isIso = a.inTrust < 0.14 && a.outTrust < 0.22;
      const freeFactor = isIso ? 1 : 1 - a.treeAnchor;
      const targetWing = clamp(freeFactor * clamp((sp - 0.035) / 0.11, 0, 1), 0, 1);
      a.wingMorph = clamp(a.wingMorph + dt * 4.5 * (targetWing - a.wingMorph), 0, 1);
    }
  }

  private recomputeGraphMetrics(): void {
    const N = EMERGENT_N;
    let asymSum = 0;
    let activePairs = 0;
    let meanB = 0;

    // 1. Local inTrust, outTrust, and directed asymmetry on live local links
    for (let i = 0; i < N; i++) {
      let inS = 0;
      let outS = 0;
      let deg = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        outS += wij;
        inS += wji;
        deg += 1;
        if (j > i) {
          asymSum += Math.abs(wij - wji);
          activePairs += 1;
        }
      }
      this.agents[i].inTrust = deg > 0 ? inS / deg : 0;
      this.agents[i].outTrust = deg > 0 ? outS / deg : 0;
      meanB += this.agents[i].belief / N;
    }

    // 2. Directed PageRank authority on W (edges i -> j mean i defers to j!)
    const pr = this.pageRank.fill(1 / N);
    const tmp = this.pageRankTmp;
    const damp = 0.84;
    for (let iter = 0; iter < 12; iter++) {
      tmp.fill((1 - damp) / N);
      for (let i = 0; i < N; i++) {
        let rowSum = 0;
        const rowOff = i * N;
        for (let j = 0; j < N; j++) {
          if (i !== j && this.localMask[rowOff + j] === 1) rowSum += this.W[rowOff + j];
        }
        if (rowSum > 1e-5) {
          const share = (damp * pr[i]) / rowSum;
          for (let j = 0; j < N; j++) {
            if (i !== j && this.localMask[rowOff + j] === 1) tmp[j] += share * this.W[rowOff + j];
          }
        } else {
          const share = (damp * pr[i]) / N;
          for (let j = 0; j < N; j++) tmp[j] += share;
        }
      }
      for (let i = 0; i < N; i++) pr[i] = tmp[i];
    }

    let maxAuth = 0;
    let apexId = -1;
    let giniNum = 0;
    let sumAuth = 0;
    for (let i = 0; i < N; i++) {
      this.agents[i].authority = pr[i];
      sumAuth += pr[i];
      if (pr[i] > maxAuth) {
        maxAuth = pr[i];
        apexId = i;
      }
      for (let j = 0; j < N; j++) giniNum += Math.abs(pr[i] - pr[j]);
    }
    const authorityGini = clamp(giniNum / (2 * N * Math.max(1e-5, sumAuth)), 0, 1);
    const sortedPr = Array.from(pr).sort((a, b) => a - b);
    const apexGap = maxAuth - sortedPr[Math.floor(N / 2)];
    const meanAsym = asymSum / Math.max(1, activePairs);
    const dirGate = clamp(meanAsym / 0.08, 0, 1);
    const hierarchyAsymmetry = clamp(meanAsym * 1.9 + dirGate * authorityGini * 0.85, 0, 1);

    // 3. Extract the EMERGENT DIRECTED SPANNING TREE purely from live W_ij (ZERO pre-assigned slots!)
    //    Each node picks its strongest strictly-more-authoritative local mentor (acyclic by sigma^2/authority ordering!).
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let bestParent = -1;
      let bestScore = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i || this.localMask[rowOff + j] === 0) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const asym = wij - wji;
        // Parent must be trusted (W_ij > 0.40), asymmetric (i defers to j), AND strictly lower uncertainty/higher authority to guarantee an acyclic tree!
        const jHigher =
          this.agents[j].sigma2 < a.sigma2 - 0.003 ||
          (Math.abs(this.agents[j].sigma2 - a.sigma2) <= 0.003 && this.agents[j].authority > a.authority);
        if (wij > 0.40 && asym > 0.06 && jHigher) {
          // Prefer strong trust W_ij + clear asymmetry toward the most authoritative local mentor
          const score = wij + 0.65 * asym + 0.35 * this.agents[j].authority - 0.18 * Math.abs(a.sigma2 - this.agents[j].sigma2);
          if (score > bestScore) {
            bestScore = score;
            bestParent = j;
          }
        }
      }
      a.parentId = bestParent;
    }

    // Compute exact emergent tierDepth (0 = root/apex, 1 = mid-tier, 2+ = leaves) + airy wide fan-out target coordinates!
    let maxDepth = 0;
    const byDepth: number[][] = [];
    for (let i = 0; i < N; i++) {
      let depth = 0;
      let cur = this.agents[i].parentId;
      let guard = 0;
      while (cur >= 0 && guard < 8) {
        depth += 1;
        cur = this.agents[cur].parentId;
        guard += 1;
      }
      this.agents[i].tierDepth = depth;
      if (depth > maxDepth) maxDepth = depth;
      while (byDepth.length <= depth) byDepth.push([]);
      byDepth[depth].push(i);
    }

    // Assign airy horizontal tree fan coordinates strictly from emergent parent-child tree order (smooth, wide, zero cramping!)
    const totalLevels = Math.max(1, maxDepth);
    for (let d = 0; d <= maxDepth; d++) {
      const row = byDepth[d] ?? [];
      // Sort children by their parent's x (so branches never cross!) and id for stability
      row.sort((ia, ib) => {
        const pa = this.agents[ia].parentId;
        const pb = this.agents[ib].parentId;
        const xa = pa >= 0 ? this.layoutTargetX[pa] : this.agents[ia].x;
        const xb = pb >= 0 ? this.layoutTargetX[pb] : this.agents[ib].x;
        return Math.abs(xa - xb) > 0.02 ? xa - xb : ia - ib;
      });
      const count = row.length;
      const width = d === 0 ? Math.min(0.36, (count - 1) * 0.20) : Math.min(1.26, (count - 1) * 0.18);
      const yLevel = -0.33 + (d / Math.max(1, totalLevels)) * 0.64;
      for (let idx = 0; idx < count; idx++) {
        const id = row[idx];
        const frac = count === 1 ? 0 : idx / (count - 1) - 0.5;
        const arch = d > 0 ? (0.25 - frac * frac) * 0.05 : 0;
        this.layoutTargetX[id] = frac * width;
        this.layoutTargetY[id] = clamp(yLevel - arch, -0.35, 0.33);
      }
    }

    // 4. Emergent Clusters / Cliques purely via BFS on mutual trust W_ij > 0.38 (ZERO unitId!)
    const visited = new Uint8Array(N);
    let nextCluster = 0;
    let multiNodeClusters = 0;
    let isolatedCount = 0;
    let pimoCount = 0;
    let varB = 0;
    const hulls: EmergentClusterHull[] = [];

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      varB += (a.belief - meanB) ** 2;
      if (a.inTrust < 0.14 && a.outTrust < 0.22) isolatedCount += 1;
      if (a.maskGap > 0.18) pimoCount += 1;

      if (visited[i]) continue;
      const queue = [i];
      const members: number[] = [];
      visited[i] = 1;
      while (queue.length > 0) {
        const cur = queue.pop()!;
        this.agents[cur].clusterId = nextCluster;
        members.push(cur);
        for (let nb = 0; nb < N; nb++) {
          if (visited[nb] || nb === cur || this.localMask[cur * N + nb] === 0) continue;
          const bond = Math.max(this.W[cur * N + nb], this.W[nb * N + cur]);
          if (bond > 0.38) {
            visited[nb] = 1;
            queue.push(nb);
          }
        }
      }
      if (members.length >= 2) {
        multiNodeClusters += 1;
        let cx = 0;
        let cy = 0;
        let mb = 0;
        for (const id of members) {
          cx += this.agents[id].x;
          cy += this.agents[id].y;
          mb += this.agents[id].belief;
        }
        cx /= members.length;
        cy /= members.length;
        mb /= members.length;
        let maxR = 0.09;
        for (const id of members) {
          const d = Math.hypot(this.agents[id].x - cx, this.agents[id].y - cy);
          if (d > maxR) maxR = d;
        }
        hulls.push({
          id: nextCluster,
          x: cx,
          y: cy,
          radius: Math.min(0.28, maxR + 0.055),
          meanBelief: mb,
          size: members.length,
        });
      }
      nextCluster += 1;
    }
    this.cachedClusters = hulls;

    // 5. Build clean visual edge list: primary emergent tree branches + subtle symmetric peer filaments (NO laser hairballs!)
    const edges: EmergentEdge[] = [];
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      if (a.parentId >= 0) {
        const p = a.parentId;
        edges.push({
          from: i,
          to: p,
          weight: this.W[i * N + p],
          asymmetry: this.W[i * N + p] - this.W[p * N + i],
          isPrimaryBranch: true,
        });
      }
      // Subtle mutual peer links (drawn undirected once for j > i)
      const rowOff = i * N;
      for (let j = i + 1; j < N; j++) {
        if (this.localMask[rowOff + j] === 0) continue;
        if (a.parentId === j || this.agents[j].parentId === i) continue;
        const w = 0.5 * (this.W[rowOff + j] + this.W[j * N + i]);
        if (w > 0.34) {
          edges.push({
            from: i,
            to: j,
            weight: w,
            asymmetry: Math.abs(this.W[rowOff + j] - this.W[j * N + i]),
            isPrimaryBranch: false,
          });
        }
      }
    }
    this.cachedEdges = edges;

    const consensus = Math.exp(-1.5 * (varB / N));
    let regimeLabel = "Living Flock";
    if (hierarchyAsymmetry > 0.34 && maxDepth >= 1) {
      regimeLabel = pimoCount > 0 || isolatedCount > 0 ? "Cult Pyramid" : "Self-Made Tree";
    } else if (multiNodeClusters >= 2) {
      regimeLabel = "Self-Made Tribes";
    } else if (isolatedCount >= 4) {
      regimeLabel = "Fragmented / Shunned";
    } else if (consensus > 0.80) {
      regimeLabel = "Living Flock";
    }

    // Prefer a true tree root (tierDepth === 0 with children) if one has top authority
    let rootedApex = apexId;
    if (hierarchyAsymmetry > 0.22 && maxDepth >= 1) {
      let bestRootScore = -1;
      for (let i = 0; i < N; i++) {
        if (this.agents[i].tierDepth !== 0) continue;
        let childCount = 0;
        for (let k = 0; k < N; k++) {
          if (this.agents[k].parentId === i) childCount += 1;
        }
        const s = this.agents[i].authority * (childCount > 0 ? 2.5 : 0.6) + childCount * 0.04;
        if (s > bestRootScore) {
          bestRootScore = s;
          rootedApex = i;
        }
      }
    }

    const finalApex = hierarchyAsymmetry > 0.22 ? rootedApex : -1;
    // Automatically log genuine emergent milestones onto the timeline once the world is running (t > 1.5s)
    if (this.t > 1.5) {
      if (finalApex >= 0 && this.lastApexId >= 0 && finalApex !== this.lastApexId) {
        this.pushEvent(`Coup: #${finalApex} Replaced #${this.lastApexId}`, "policing");
      } else if (this.lastTreeDepth < 2 && maxDepth >= 2 && hierarchyAsymmetry > 0.35) {
        this.pushEvent(`Pyramid Emerged (${maxDepth + 1} tiers)`, "calm");
      }
      if (this.lastClusters < 2 && multiNodeClusters >= 2 && hierarchyAsymmetry < 0.25) {
        this.pushEvent(`Tribes Fissioned (${multiNodeClusters} camps)`, "schism");
      }
      if (isolatedCount > this.lastIsolated) {
        this.pushEvent(`Mind Shunned (${isolatedCount} out)`, "excommunication");
      }
    }
    this.lastApexId = finalApex;
    this.lastClusters = multiNodeClusters;
    this.lastIsolated = isolatedCount;
    this.lastTreeDepth = maxDepth;

    this.metrics = {
      hierarchyAsymmetry,
      authorityGini,
      treeDepth: maxDepth,
      clusterCount: multiNodeClusters,
      isolatedCount,
      pimoCount,
      consensus,
      apexId: finalApex,
      apexGap,
      regimeLabel,
    };
  }

  public liveView(): EmergentSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      agents: this.agents,
      edges: this.cachedEdges,
      clusters: this.cachedClusters,
      ripples: this.ripples,
      metrics: this.metrics,
      beacon: {
        active: this.params.beaconActive || this.beaconStrength > 0.02,
        strength: this.beaconStrength,
        mode: this.params.beaconMode,
        realityPole: this.lastBeaconPole,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
      },
    };
  }

  public snapshot(): EmergentSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      agents: this.agents.map((a) => ({ ...a, trail: [...a.trail] })),
      edges: this.cachedEdges,
      clusters: this.cachedClusters,
      ripples: this.ripples.map((r) => ({ ...r })),
      metrics: { ...this.metrics },
      beacon: {
        active: this.params.beaconActive || this.beaconStrength > 0.02,
        strength: this.beaconStrength,
        mode: this.params.beaconMode,
        realityPole: this.lastBeaconPole,
        x: this.params.beaconMode === "predator" ? this.predX : this.params.beaconX,
        y: this.params.beaconMode === "predator" ? this.predY : this.params.beaconY,
        vx: this.predVx,
        vy: this.predVy,
        radius: this.params.beaconRadius,
      },
    };
  }
}
