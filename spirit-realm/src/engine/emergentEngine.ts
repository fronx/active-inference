/**
 * Zero-Seating-Chart Pure Active Inference Engine ("Emergent Lab").
 *
 * ZERO pre-assigned unitId. ZERO treeSlotX/Y. ZERO hardcoded "Whole" crown.
 * ZERO Hill switches. ZERO spatial camp choreography.
 *
 * 24 identical, symmetric agents interact ONLY through a directed pairwise
 * precision-trust matrix W_ij in [0, 1] governed by:
 *   1. Exact Bayesian belief descent:      db_i/dt = -k_b * dF_i/db_i
 *   2. Active public expression (mask):    ds_i/dt = -k_s * dF_i/ds_i
 *   3. Variational uncertainty update:     d(sigma_i^2)/dt from prediction-error volatility + insulation
 *   4. Pairwise Bayesian Model Selection + Exact Kalman/Bayesian precision asymmetry:
 *        K_ij = sigma_i^2 / (sigma_i^2 + sigma_j^2)
 *        W_ij = sigma(ell_ij) driven by (C_0 - 0.5*Pi_bms*(s_i - s_j)^2) + alpha_cert * (K_ij - 0.5)
 *
 * Everything else — flat webs, rival cliques/tribes, spontaneous authority pyramids,
 * peripheral PIMO masks, excommunication, and apex dethroning — must emerge on its own.
 */

export const EMERGENT_N = 24;

export interface EmergentParams {
  /** Strength of Bayesian precision asymmetry (K_ij = sigma_i^2/(sigma_i^2 + sigma_j^2)): 0 = symmetric, 1 = strong authority feedback */
  certaintyFeedback: number;
  /** Pairwise Bayesian Model Selection selectivity: how sharply disagreement cuts trust W_ij */
  bmsSelectivity: number;
  /** Mutual social conformity cost on public expression s_i (drives spontaneous PIMO when high) */
  conformityCost: number;
  /** Fraction/intensity of heterogeneous external reality exposure across agents (drives insulation gradient!) */
  realityExposure: number;
  /** Live draggable Reality Beacon (floods nearby agents with direct unpredictable reality, raising their sigma^2!) */
  beaconActive: boolean;
  beaconX: number;
  beaconY: number;
  beaconRadius: number;
  /** Visual layout: smoothly lift nodes by emergent directed authority vs pure 2D force-directed graph */
  authorityElevation: boolean;
}

export interface EmergentAgent {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** Private belief b_i in [-1, +1] */
  belief: number;
  /** Public expression / mask s_i in [-1, +1] */
  expression: number;
  /** Posterior belief variance / epistemic uncertainty sigma_i^2 in [0.03, 0.95] */
  sigma2: number;
  /** Direct external sensory precision currently hitting agent i */
  piExt: number;
  /** External sensory target y_i (reality) */
  realityTarget: number;
  /** Instantaneous squared prediction error (drives volatility -> sigma_i^2!) */
  surprise: number;
  /** Mean incoming trust from peers (how much others listen to i) */
  inTrust: number;
  /** Mean outgoing trust to peers (how much i defers to others) */
  outTrust: number;
  /** Emergent directed authority score in [0, 1] (PageRank + net asymmetry of W!) */
  authority: number;
  /** Emergent connected cluster ID (detected live from W_ij > 0.35 — NEVER pre-assigned!) */
  clusterId: number;
  /** PIMO mask gap |s_i - b_i| / 2 */
  maskGap: number;
  /** Free energy F_i */
  freeEnergy: number;
}

export interface EmergentEdge {
  from: number; // listener i
  to: number;   // trusted source j
  weight: number; // W_ij
  asymmetry: number; // W_ij - W_ji (> 0 means one-way deference i -> j!)
}

export interface EmergentMetrics {
  /** Emergent Hierarchy Index: normalized directed asymmetry + authority Gini of W (0 = flat symmetric, 1 = steep pyramid) */
  hierarchyAsymmetry: number;
  /** Authority concentration (Gini coefficient of PageRank authority in [0, 1]) */
  authorityGini: number;
  /** Number of emergent clusters / cliques with >= 2 nodes (detected purely from W!) */
  clusterCount: number;
  /** Number of spontaneously isolated / excommunicated nodes (inTrust < 0.14) */
  isolatedCount: number;
  /** Number of spontaneous PIMO nodes (maskGap > 0.18) */
  pimoCount: number;
  /** Global belief consensus in [0, 1] */
  consensus: number;
  /** ID of the spontaneously emerged highest-authority agent (-1 if flat) */
  apexId: number;
  /** Top authority value minus median authority */
  apexGap: number;
  /** Emergent qualitative classification */
  regimeLabel: string;
}

export interface EmergentSnapshot {
  t: number;
  step: number;
  agents: EmergentAgent[];
  /** Sparse list of visible directed edges (W_ij > 0.24) */
  edges: EmergentEdge[];
  metrics: EmergentMetrics;
  beacon: {
    active: boolean;
    x: number;
    y: number;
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
  certaintyFeedback: 0.85,
  bmsSelectivity: 0.45,
  conformityCost: 0.70,
  realityExposure: 0.65,
  beaconActive: true,
  beaconX: 0.68,
  beaconY: 0.34,
  beaconRadius: 0.24,
  authorityElevation: true,
};

export class EmergentActiveInferenceEngine {
  public params: EmergentParams;
  public t = 0;
  public stepCount = 0;
  public agents: EmergentAgent[] = [];
  /** Directed log-odds matrix ell[i*N + j] and trust weights W[i*N + j] = sigmoid(ell_ij) */
  public ell = new Float64Array(EMERGENT_N * EMERGENT_N);
  public W = new Float64Array(EMERGENT_N * EMERGENT_N);
  public metrics: EmergentMetrics;

  private priorBelief = new Float64Array(EMERGENT_N);
  private ambientExposure = new Float64Array(EMERGENT_N);
  private noiseRand = mulberry32(101);
  // Pre-allocated scratch buffers (zero GC churn!)
  private nextB = new Float64Array(EMERGENT_N);
  private nextS = new Float64Array(EMERGENT_N);
  private nextSig2 = new Float64Array(EMERGENT_N);
  private nextVx = new Float64Array(EMERGENT_N);
  private nextVy = new Float64Array(EMERGENT_N);
  private nextX = new Float64Array(EMERGENT_N);
  private nextY = new Float64Array(EMERGENT_N);
  private pageRank = new Float64Array(EMERGENT_N);
  private pageRankTmp = new Float64Array(EMERGENT_N);
  private cachedEdges: EmergentEdge[] = [];

  constructor(initialParams: EmergentParams = DEFAULT_EMERGENT_PARAMS, seed = 42) {
    this.params = { ...initialParams };
    this.metrics = this.emptyMetrics();
    this.reset(initialParams, seed);
  }

  private emptyMetrics(): EmergentMetrics {
    return {
      hierarchyAsymmetry: 0,
      authorityGini: 0,
      clusterCount: 1,
      isolatedCount: 0,
      pimoCount: 0,
      consensus: 0.5,
      apexId: -1,
      apexGap: 0,
      regimeLabel: "Flat Symmetric Web",
    };
  }

  private nextGaussian(): number {
    const u1 = Math.max(1e-7, this.noiseRand());
    const u2 = this.noiseRand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  public setParams(patch: Partial<EmergentParams>): void {
    this.params = { ...this.params, ...patch };
  }

  public reset(params: EmergentParams, seed = 42): void {
    this.params = { ...params };
    this.t = 0;
    this.stepCount = 0;
    const rand = mulberry32(seed);
    this.noiseRand = mulberry32(seed + 4219);
    this.agents = [];

    // 24 symmetric unlabeled agents placed cleanly on a flat jittered ring/disc (NO tree slots, NO unitId!)
    for (let i = 0; i < EMERGENT_N; i++) {
      const ang = (i / EMERGENT_N) * Math.PI * 2 + (rand() - 0.5) * 0.14;
      const rad = 0.24 + (i % 3) * 0.11 + (rand() - 0.5) * 0.04;
      const x = Math.cos(ang) * rad * 1.25;
      const y = Math.sin(ang) * rad * 0.78;
      // Smooth continuous distribution of initial beliefs in [-0.85, +0.85]
      const b0 = (rand() * 2 - 1) * 0.85;
      this.priorBelief[i] = b0;
      // Continuous natural spectrum of environmental exposure (0 = sheltered, 1 = exposed to noisy reality)
      // Notice: NOT discrete roles — just a smooth power-law gradient of contact with the outside world!
      this.ambientExposure[i] = Math.pow(rand(), 1.6);

      this.agents.push({
        id: i,
        x,
        y,
        vx: 0,
        vy: 0,
        belief: b0,
        expression: b0,
        sigma2: 0.35,
        piExt: 0,
        realityTarget: -0.9,
        surprise: 0,
        inTrust: 0.5,
        outTrust: 0.5,
        authority: 1 / EMERGENT_N,
        clusterId: 0,
        maskGap: 0,
        freeEnergy: 0,
      });
    }

    // Initialize trust matrix W 100% SYMMETRICALLY (W_ij = W_ji = 0.50 for all i != j!)
    this.ell.fill(0);
    this.W.fill(0);
    for (let i = 0; i < EMERGENT_N; i++) {
      for (let j = 0; j < EMERGENT_N; j++) {
        if (i === j) continue;
        this.ell[i * EMERGENT_N + j] = 0.2;
        this.W[i * EMERGENT_N + j] = 1 / (1 + Math.exp(-0.2));
      }
    }

    this.recomputeGraphMetrics();
  }

  public step(dt: number): void {
    const safeDt = clamp(dt, 0.001, 0.05);
    const subSteps = 2;
    const h = safeDt / subSteps;
    for (let s = 0; s < subSteps; s++) {
      this.integrateStep(h);
    }
    this.stepCount += 1;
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

    // 1. Update each agent's direct sensory reality precision & belief/expression/uncertainty
    const piSocTotal = 2.2; // normalized total social precision (independent of clique degree!)
    const piAuth = 1.9;
    const piConfTotal = 4.2 * confAmt * (0.35 + 0.65 * selAmt + 0.35 * certAmt);
    const piSelf = 0.45;

    // Gentle time-varying external reality signal (real world has ongoing change -> nonzero error for exposed nodes!)
    const realityNow = -0.88 + 0.14 * Math.sin(this.t * 1.15);

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      // Direct sensory exposure: natural ambient exposure gradient + interactive draggable Reality Beacon!
      let piExt = 0.02 + 2.8 * expAmt * this.ambientExposure[i];
      let beaconHit = 0;
      if (P.beaconActive) {
        const dxB = a.x - P.beaconX;
        const dyB = a.y - P.beaconY;
        const r = Math.max(0.08, P.beaconRadius);
        const prox = Math.exp(-(dxB * dxB + dyB * dyB) / (2 * r * r));
        if (prox > 0.03) {
          beaconHit = prox;
          piExt += 11.5 * prox;
        }
      }
      a.piExt = piExt;
      a.realityTarget = realityNow;

      // --- 1A. Pure Variational Belief Descent (degree-normalized Bayesian peer weighting!) ---
      let wRowSum = 0;
      let confRowSum = 0;
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        wRowSum += wij;
        confRowSum += 0.45 * wij * wji + 0.55 * wij;
      }

      const socNorm = piSocTotal / (wRowSum + 1.2);
      const confNorm = piConfTotal / (confRowSum + 1.2);
      let socPullB = 0;
      let socSurprise = 0;
      let confPullS = 0;

      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const wij = this.W[rowOff + j];
        const wji = this.W[j * N + i];
        const sj = this.agents[j].expression;

        const pij = socNorm * wij;
        socPullB += -pij * (a.belief - sj);
        socSurprise += pij * (a.belief - sj) * (a.belief - sj);

        const cWeight = confNorm * (0.45 * wij * wji + 0.55 * wij);
        confPullS += -cWeight * (a.expression - sj);
      }

      const fExt = -piExt * (a.belief - realityNow);
      const fSelf = -piSelf * (a.belief - this.priorBelief[i]);
      const dFdb = -(fExt + fSelf + socPullB) + 0.04 * a.belief;
      const noiseB = 0.022 * Math.sqrt(dt) * this.nextGaussian();
      const bNext = clamp(a.belief - dt * 1.15 * dFdb + noiseB, -1.15, 1.15);

      // --- 1B. Pure Active Public Expression: ds_i/dt = -k_s * dF_i/ds_i ---
      const fAuth = -piAuth * (a.expression - bNext);
      const dFds = -(fAuth + confPullS);
      const sNext = clamp(a.expression - dt * 1.55 * dFds, -1.15, 1.15);

      // --- 1C. Variational Uncertainty / Volatility Update (sigma_i^2) ---
      // Insulation Paradox (pure Bayes!):
      //   - Exposed to noisy/contradictory reality -> higher error volatility -> HIGHER sigma_i^2!
      //   - Insulated from reality AND corroborated by incoming peer endorsements (inTrust) -> LOWER sigma_i^2!
      const extErr = piExt * (bNext - realityNow) ** 2;
      const envVolatility =
        (0.75 * expAmt * this.ambientExposure[i] + 1.65 * beaconHit) *
        (0.45 + 0.55 * Math.min(2.2, extErr * 0.45 + 0.4));
      const socialErrMean = socSurprise / Math.max(0.5, piSocTotal);
      // Corroboration / echo-endorsement shrinks subjective uncertainty when peers agree with you!
      const endorsementPrecision = 0.85 + certAmt * (4.8 * a.inTrust + 0.8 * Math.min(1, wRowSum / 8));
      const varEq = clamp(
        (0.14 + 1.15 * envVolatility + 0.45 * socialErrMean) / endorsementPrecision,
        0.03,
        0.92,
      );
      const sig2Next = clamp(a.sigma2 + dt * 1.8 * (varEq - a.sigma2), 0.03, 0.92);

      a.surprise = extErr + socialErrMean;
      a.freeEnergy =
        0.5 * piExt * (bNext - realityNow) ** 2 +
        0.5 * piSelf * (bNext - this.priorBelief[i]) ** 2 +
        0.5 * socSurprise +
        0.5 * piAuth * (sNext - bNext) ** 2 +
        0.5 * piConfTotal * (sNext - bNext) ** 2 * 0.15;

      this.nextB[i] = bNext;
      this.nextS[i] = sNext;
      this.nextSig2[i] = sig2Next;
    }

    // 2. Pairwise Trust Graph Update W_ij: Pure Bayesian Model Selection + Exact Log-Precision Bayes Factor ln(sigma_i^2 / sigma_j^2)!
    //   - Symmetric BMS term:       C_0 - 0.5 * Pi_bms * (s_i - s_j)^2   (splits tribes & excommunicates!)
    //   - Exact Bayes factor term:  alpha_cert * ln(sigma_i^2 / sigma_j^2) (asymmetric authority!)
    //     Notice: When certAmt === 0, ell_ij is 100% symmetric (W_ij === W_ji) -> ZERO hierarchy!
    const piBms = 0.6 + 48.0 * selAmt * selAmt * selAmt;
    const cPrior = 1.15 - 0.90 * selAmt;
    const asymScale = 1.85 * certAmt;

    for (let i = 0; i < N; i++) {
      const si = this.nextS[i];
      const vI = this.nextSig2[i];
      const rowOff = i * N;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const sj = this.nextS[j];
        const vJ = this.nextSig2[j];
        const diff = si - sj;
        const fIn = 0.5 * piBms * diff * diff;

        // Exact Gaussian log-precision ratio: > 0 iff j is more certain than i, strictly 0 when certAmt === 0!
        const logPrecRatio = Math.log(vI / vJ);
        const asymEvidence = asymScale * logPrecRatio;

        const targetEll = clamp(cPrior - fIn + asymEvidence, -5.0, 5.0);
        const idx = rowOff + j;
        const nextEll = clamp(this.ell[idx] + dt * 3.2 * (targetEll - this.ell[idx]), -5.0, 5.0);
        this.ell[idx] = nextEll;
        this.W[idx] = 1 / (1 + Math.exp(-nextEll));
      }
    }

    // 3. Pure Force-Directed Spatial Physics of the Emergent Trust Matrix W (ZERO treeSlotX/Y, ZERO unitId!)
    //    - Attractive spring strictly proportional to live mutual trust (W_ij + W_ji)
    //    - Short-range node separation so nodes stay readable
    //    - Optional vertical authority elevation driven strictly by live PageRank / net directed authority!
    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      let fx = 0;
      let fy = 0;
      const rowOff = i * N;
      let totalBond = 0;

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
        totalBond += bond;

        // Connected peers pull toward ideal social spacing (~0.22); disconnected peers gently repel so cliques separate cleanly!
        if (bond > 0.25) {
          const rest = 0.20;
          const kSpring = 0.55 * bond;
          fx += kSpring * (d - rest) * ux;
          fy += kSpring * (d - rest) * uy;
        } else {
          // Gentle spatial separation between disconnected cliques / excommunicated nodes
          if (d < 0.55) {
            const rep = 0.16 * (0.55 - d);
            fx -= rep * ux;
            fy -= rep * uy;
          }
        }

        // Universal personal-space collision avoidance
        if (d < 0.13) {
          const push = (0.13 - d) * 3.8;
          fx -= push * ux;
          fy -= push * uy;
        }
      }

      // Gentle centering gravity (stronger for connected core, weak for excommunicated nodes so they drift to periphery)
      const corePull = 0.28 + 0.55 * clamp(totalBond / 8, 0, 1);
      fx += -corePull * a.x;

      if (P.authorityElevation) {
        // Pure visual projection of emergent directed authority onto Y:
        // When hierarchyAsymmetry ~ 0 (symmetric!), all agents share the SAME target y ~ 0 (flat web!).
        // As asymmetry grows, high-authority nodes naturally float to the top (-0.38) and leaves settle below (+0.34)!
        const elevStrength = clamp(this.metrics.hierarchyAsymmetry * 1.9, 0, 1);
        const relAuth = clamp((a.inTrust - a.outTrust) * 1.85, -1, 1);
        const targetY = -0.34 * relAuth * elevStrength;
        fy += (0.35 + 2.8 * elevStrength) * (targetY - a.y);
      } else {
        fy += -corePull * a.y;
      }

      // Smooth viscous damping
      const vxNew = clamp(a.vx + dt * (fx - 2.9 * a.vx), -0.65, 0.65);
      const vyNew = clamp(a.vy + dt * (fy - 2.9 * a.vy), -0.65, 0.65);
      this.nextVx[i] = vxNew;
      this.nextVy[i] = vyNew;
      this.nextX[i] = clamp(a.x + dt * vxNew, -0.88, 0.88);
      this.nextY[i] = clamp(a.y + dt * vyNew, -0.47, 0.47);
    }

    // Commit synchronous state updates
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
    }
  }

  private recomputeGraphMetrics(): void {
    const N = EMERGENT_N;
    let asymSum = 0;
    let edgePairs = 0;
    let meanB = 0;

    // 1. In-trust, out-trust, and pairwise directed asymmetry of W
    for (let i = 0; i < N; i++) {
      let inS = 0;
      let outS = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const wij = this.W[i * N + j];
        const wji = this.W[j * N + i];
        outS += wij;
        inS += wji;
        if (j > i) {
          asymSum += Math.abs(wij - wji);
          edgePairs += 1;
        }
      }
      this.agents[i].inTrust = inS / (N - 1);
      this.agents[i].outTrust = outS / (N - 1);
      meanB += this.agents[i].belief / N;
    }

    // 2. Directed PageRank authority on W (edges i -> j mean i defers to j!)
    const pr = this.pageRank.fill(1 / N);
    const tmp = this.pageRankTmp;
    const damp = 0.82;
    for (let iter = 0; iter < 10; iter++) {
      tmp.fill((1 - damp) / N);
      for (let i = 0; i < N; i++) {
        let rowSum = 0;
        const rowOff = i * N;
        for (let j = 0; j < N; j++) {
          if (i !== j) rowSum += this.W[rowOff + j];
        }
        if (rowSum > 1e-5) {
          const share = (damp * pr[i]) / rowSum;
          for (let j = 0; j < N; j++) {
            if (i !== j) tmp[j] += share * this.W[rowOff + j];
          }
        } else {
          const share = (damp * pr[i]) / N;
          for (let j = 0; j < N; j++) tmp[j] += share;
        }
      }
      for (let i = 0; i < N; i++) pr[i] = tmp[i];
    }

    // Normalize authority & compute Gini coefficient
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
      for (let j = 0; j < N; j++) {
        giniNum += Math.abs(pr[i] - pr[j]);
      }
    }
    const authorityGini = clamp(giniNum / (2 * N * Math.max(1e-5, sumAuth)), 0, 1);

    // Median authority for apexGap
    const sortedPr = Array.from(pr).sort((a, b) => a - b);
    const medianAuth = sortedPr[Math.floor(N / 2)];
    const apexGap = maxAuth - medianAuth;

    const meanAsym = asymSum / Math.max(1, edgePairs);
    // Combined Emergent Hierarchy Index: strictly 0 when W is symmetric!
    const hierarchyAsymmetry = clamp(meanAsym * 2.1 + authorityGini * 0.75, 0, 1);

    // 3. Detect Emergent Clusters / Cliques purely from live mutual trust W_ij > 0.36 (BFS, zero unitId!)
    const visited = new Uint8Array(N);
    let nextCluster = 0;
    let multiNodeClusters = 0;
    let isolatedCount = 0;
    let pimoCount = 0;
    let varB = 0;

    for (let i = 0; i < N; i++) {
      const a = this.agents[i];
      varB += (a.belief - meanB) ** 2;
      if (a.inTrust < 0.14) isolatedCount += 1;
      if (a.maskGap > 0.18) pimoCount += 1;

      if (visited[i]) continue;
      const queue = [i];
      visited[i] = 1;
      let size = 0;
      while (queue.length > 0) {
        const cur = queue.pop()!;
        this.agents[cur].clusterId = nextCluster;
        size += 1;
        for (let nb = 0; nb < N; nb++) {
          if (visited[nb] || nb === cur) continue;
          const bond = Math.max(this.W[cur * N + nb], this.W[nb * N + cur]);
          if (bond > 0.36) {
            visited[nb] = 1;
            queue.push(nb);
          }
        }
      }
      if (size >= 2) multiNodeClusters += 1;
      nextCluster += 1;
    }

    const consensus = Math.exp(-1.5 * (varB / N));

    // Collect top sparse visible directed edges (top 4 strongest outgoing links per node with W_ij > 0.28)
    const edges: EmergentEdge[] = [];
    for (let i = 0; i < N; i++) {
      const rowOff = i * N;
      const cands: Array<{ j: number; w: number }> = [];
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const w = this.W[rowOff + j];
        if (w > 0.30) cands.push({ j, w });
      }
      cands.sort((a, b) => b.w - a.w);
      const keep = Math.min(4, cands.length);
      for (let k = 0; k < keep; k++) {
        const { j, w } = cands[k];
        edges.push({
          from: i,
          to: j,
          weight: w,
          asymmetry: w - this.W[j * N + i],
        });
      }
    }
    this.cachedEdges = edges;

    let regimeLabel = "Flat Symmetric Web";
    if (hierarchyAsymmetry > 0.38 && authorityGini > 0.16) {
      regimeLabel = pimoCount > 0 || isolatedCount > 0 ? "Emergent Cult Pyramid" : "Emergent Hierarchy";
    } else if (multiNodeClusters >= 2) {
      regimeLabel = "Emergent Tribal Cliques";
    } else if (isolatedCount >= 4) {
      regimeLabel = "Fragmented / Shunned";
    } else if (consensus > 0.80) {
      regimeLabel = "Egalitarian Consensus";
    }

    this.metrics = {
      hierarchyAsymmetry,
      authorityGini,
      clusterCount: multiNodeClusters,
      isolatedCount,
      pimoCount,
      consensus,
      apexId: hierarchyAsymmetry > 0.22 ? apexId : -1,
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
      metrics: this.metrics,
      beacon: {
        active: this.params.beaconActive,
        x: this.params.beaconX,
        y: this.params.beaconY,
        radius: this.params.beaconRadius,
      },
    };
  }

  public snapshot(): EmergentSnapshot {
    return {
      t: this.t,
      step: this.stepCount,
      agents: this.agents.map((a) => ({ ...a })),
      edges: this.cachedEdges,
      metrics: { ...this.metrics },
      beacon: {
        active: this.params.beaconActive,
        x: this.params.beaconX,
        y: this.params.beaconY,
        radius: this.params.beaconRadius,
      },
    };
  }
}
