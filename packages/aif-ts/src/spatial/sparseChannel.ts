/**
 * Open-addressed fixed-capacity sparse Markov-blanket trust channel (`SparseCouplingChannel`)
 * implementing **Option-A Fixed Active Slot-Set Bernoulli KL** + exact analytical gradient
 * helpers + built-in `commCut` counterfactual toggle.
 *
 * Why Option-A Fixed Active Slot-Set KL?
 * - As proved in `docs/research/scaling-10k-nodes.md` §3.2–3.3, skipping the unweighted
 *   trust prior `KL(W_ij || pi_ij)` whenever `d_ij >= rCut` creates a discontinuous jump
 *   in `F` as a peer crosses `rCut` (FD error > `1e4`).
 * - Summing `KL(W_ij || pi_ij)` over agent `i`'s fixed active slot set `S_i` *independent*
 *   of `d_ij < rCut`, while gating spatial pairwise terms by a C2 compact kernel `K(d_ij^2)`,
 *   eliminates boundary kinks completely (`max |grad_analytic - grad_FD| < 1e-9` right across
 *   `d = rCut +/- 5e-7`) and preserves enduring relational memory (`spatial_lru`).
 *
 * Memory footprint: `O(N * slotCapacity)` flat typed arrays (zero per-step allocations,
 * zero-copy WASM/Worker ready).
 */

import type { ProvenanceTermDescriptor } from "../dsl/energy.js";
import { clamp, sigmoid, welschPotential, welschWeight } from "../math/kalman.js";
import type { CompactKernel2D, KernelEvalOut } from "./kernels.js";
import type { SpatialIndex2D } from "./spatialHash.js";

export type SparseTrustMemoryMode = "spatial_lru" | "spatial_only";

export interface SparseCouplingConfig {
  readonly nAgents: number;
  /** Slots per agent (rounded up to power-of-2 >= 4; default: `64`). */
  readonly slotCapacity?: number;
  /** Compact spatial sensing cutoff radius `rCut`. */
  readonly cutoffRadius: number;
  /** Baseline trust logit prior `ell_0` (default: `-0.15`). */
  readonly priorLogitBias?: number;
  /** Weight on exact 2D Bayesian Information Gain asymmetry (default: `1.0`). */
  readonly igWeight?: number;
  /** Social-certainty skepticism noise floor `sigma_soc^2 > 0` (default: `1.0`). */
  readonly sigmaSoc2?: number;
  /** Atlas Tile 01 counterfactual toggle: sever all inter-agent communication (`W_ij = 0`). */
  readonly commCut?: boolean;
  /** Keep remembered ties across distance (`spatial_lru`) vs evict relaxed entries (`spatial_only`). */
  readonly memoryMode?: SparseTrustMemoryMode;
  /** Optional provenance ledger ID. */
  readonly id?: string;
}

export interface OptionASocialStateView {
  readonly x: ArrayLike<number>;
  readonly y: ArrayLike<number>;
  readonly bx: ArrayLike<number>;
  readonly by: ArrayLike<number>;
  readonly sx: ArrayLike<number>;
  readonly sy: ArrayLike<number>;
  readonly sigma2: ArrayLike<number>;
}

export interface OptionASocialParams {
  /** Precision weight on pairwise social belief BMS likelihood `pi_bms` (default: `1.0`). */
  readonly piBms?: number;
  /** Welsch belief-disagreement scale `c0 > 0` (default: `0.65`). */
  readonly c0?: number;
  /** Out-group/untrusted baseline cost `eOut` (default: `0.12`). */
  readonly eOut?: number;
  /** Weight multiplier on the Option-A Bernoulli KL prior (default: `1.0`). */
  readonly klWeight?: number;
  /**
   * Fixed normalization divisor `Z0` (default: `Math.max(1, activeSlotCount)`).
   * Must remain constant while differentiating w.r.t. coordinates so FD checks match exactly.
   */
  readonly normZ?: number;
}

export interface OptionASocialGradOut {
  /** Scalar total social VFE `F_pair + F_kl` for agent `i`. */
  energy: number;
  /** Pairwise spatial-likelihood component `F_pair`. */
  pairEnergy: number;
  /** Fixed active slot-set Bernoulli KL component `F_kl`. */
  klEnergy: number;
  /** Exact analytical `dF / dx_i`. */
  dFdx: number;
  /** Exact analytical `dF / dy_i`. */
  dFdy: number;
  /** Exact analytical `dF / dbx_i`. */
  dFdbx: number;
  /** Exact analytical `dF / dby_i`. */
  dFdby: number;
  /**
   * Optional per-slot `dF / dW_{i,s}` buffer of length >= `slotCapacity`
   * (indexed by local slot `0 .. slotCapacity - 1`).
   */
  slotGradW?: Float64Array;
  /**
   * Optional per-slot `dF / dell_{i,s} = W*(1-W)*dF/dW` buffer of length >= `slotCapacity`
   * (indexed by local slot `0 .. slotCapacity - 1`).
   */
  slotGradEll?: Float64Array;
}

const W_EPS = 1e-12;

function nextPow2(v: number): number {
  let p = 4;
  while (p < v) p <<= 1;
  return p;
}

function hashPeer(peer: number, mask: number): number {
  return (Math.imul(peer | 0, 2654435761) >>> 0) & mask;
}

/** Overflow-safe `ln(1 + exp(x))`. */
function softplus(x: number): number {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
}

/**
 * Exact 2D Gaussian Bayesian Information Gain `IG_2D(i <- j) = ln(1 + sig_i^2 / (sig_j^2 + sig_soc^2))`.
 */
export function sparseBayesianInfoGain2D(
  sigma2Listener: number,
  sigma2Speaker: number,
  sigmaSoc2: number,
): number {
  const denom = Math.max(sigma2Speaker + sigmaSoc2, 1e-9);
  return Math.log1p(Math.max(sigma2Listener, 0) / denom);
}

/**
 * Exact Bernoulli KL divergence `KL(Bern(w) || Bern(sigmoid(ellPrior)))` evaluated via
 * softplus so `d/dw KL = ln(w / (1 - w)) - ellPrior` holds identically without prior clamping drift.
 */
export function exactBernoulliKLLogit(w: number, ellPrior: number): number {
  const wc = clamp(w, W_EPS, 1.0 - W_EPS);
  return wc * Math.log(wc) + (1.0 - wc) * Math.log(1.0 - wc) - wc * ellPrior + softplus(ellPrior);
}

/**
 * Exact partial derivative `d/dw KL(Bern(w) || Bern(sigmoid(ellPrior))) = ln(w / (1 - w)) - ellPrior`.
 */
export function exactBernoulliKLLogitGradW(w: number, ellPrior: number): number {
  const wc = clamp(w, W_EPS, 1.0 - W_EPS);
  return Math.log(wc / (1.0 - wc)) - ellPrior;
}

/**
 * Open-addressed per-agent fixed-slot sparse Markov-blanket coupling channel.
 */
export class SparseCouplingChannel {
  public readonly id: string;
  public readonly nAgents: number;
  public readonly slotCapacity: number;
  public readonly slotMask: number;
  public readonly memoryMode: SparseTrustMemoryMode;

  public cutoffRadius: number;
  public priorLogitBias: number;
  public igWeight: number;
  public sigmaSoc2: number;
  /** Atlas Tile 01 counterfactual toggle: when true, all inter-agent communication is severed. */
  public commCut: boolean;

  /** Flat `nAgents * slotCapacity` open-addressed peer IDs (`-1` = empty slot). */
  public readonly slotPeer: Int32Array;
  /** Flat `nAgents * slotCapacity` trust logits `ell_ij`. */
  public readonly slotEll: Float64Array;
  /** Flat `nAgents * slotCapacity` trust weights `W_ij = sigmoid(ell_ij)`. */
  public readonly slotW: Float64Array;
  /** Flat `nAgents * slotCapacity` touch timestamps for LRU eviction. */
  public readonly slotLastStep: Int32Array;
  /** Number of currently active slots per agent. */
  public readonly activeCounts: Int32Array;

  private stepClock = 0;
  private readonly kernelOut: KernelEvalOut = { k: 0, dKFactor: 0 };

  constructor(config: SparseCouplingConfig) {
    if (!Number.isInteger(config.nAgents) || config.nAgents < 1) {
      throw new Error(`SparseCouplingChannel requires integer nAgents >= 1, got ${config.nAgents}.`);
    }
    if (!Number.isFinite(config.cutoffRadius) || config.cutoffRadius <= 0) {
      throw new Error(
        `SparseCouplingChannel requires finite cutoffRadius > 0, got ${config.cutoffRadius}.`,
      );
    }

    this.id = config.id ?? "t0_sparse_markov_blanket_trust_kl";
    this.nAgents = config.nAgents;
    this.slotCapacity = nextPow2(Math.max(4, Math.floor(config.slotCapacity ?? 64)));
    this.slotMask = this.slotCapacity - 1;
    this.cutoffRadius = config.cutoffRadius;
    this.priorLogitBias = config.priorLogitBias ?? -0.15;
    this.igWeight = config.igWeight ?? 1.0;
    this.sigmaSoc2 = config.sigmaSoc2 ?? 1.0;
    this.commCut = config.commCut ?? false;
    this.memoryMode = config.memoryMode ?? "spatial_lru";

    const totalSlots = this.nAgents * this.slotCapacity;
    this.slotPeer = new Int32Array(totalSlots);
    this.slotPeer.fill(-1);
    this.slotEll = new Float64Array(totalSlots);
    this.slotW = new Float64Array(totalSlots);
    this.slotLastStep = new Int32Array(totalSlots);
    this.activeCounts = new Int32Array(this.nAgents);
  }

  /** Advance internal LRU logical clock once per simulation step. */
  public tickClock(): void {
    this.stepClock += 1;
  }

  /** Clear all stored trust slots across all agents. */
  public clear(): void {
    this.slotPeer.fill(-1);
    this.slotEll.fill(0);
    this.slotW.fill(0);
    this.slotLastStep.fill(0);
    this.activeCounts.fill(0);
    this.stepClock = 0;
  }

  /**
   * Toggle Atlas Tile 01 `commCut`.
   * When enabled, `effectiveWeight()`, `lookupWeight()`, and Option-A social VFE/gradients
   * vanish identically without allocating.
   */
  public setCommCut(cut: boolean): void {
    this.commCut = cut;
  }

  /** Compute exact 2D Bayesian Information Gain prior logit `ell_prior(i <- j)`. */
  public priorLogit(sigma2I: number, sigma2J: number): number {
    if (this.igWeight === 0) return this.priorLogitBias;
    const igIJ = sparseBayesianInfoGain2D(sigma2I, sigma2J, this.sigmaSoc2);
    const igJI = sparseBayesianInfoGain2D(sigma2J, sigma2I, this.sigmaSoc2);
    return this.priorLogitBias + this.igWeight * (igIJ - igJI);
  }

  /** Prior trust probability `pi_ij = sigmoid(priorLogit(i <- j))`. */
  public priorProb(sigma2I: number, sigma2J: number): number {
    return sigmoid(this.priorLogit(sigma2I, sigma2J));
  }

  /** O(1) lookup of global flat slot index for `(i -> j)`, or `-1` if absent. */
  public findSlot(i: number, j: number): number {
    if (i === j) return -1;
    const cap = this.slotCapacity;
    const mask = this.slotMask;
    const base = i * cap;
    const start = hashPeer(j, mask);
    const peers = this.slotPeer;
    for (let probe = 0; probe < cap; probe++) {
      const idx = base + ((start + probe) & mask);
      const p = peers[idx]!;
      if (p === j) return idx;
      if (p === -1) return -1;
    }
    return -1;
  }

  /**
   * Remove local slot `localPos` from agent `i`'s open-addressed table using Knuth Algorithm R
   * backward-shift deletion so subsequent O(1) linear-probe lookups stay exact with zero tombstones.
   */
  public removeSlotAt(i: number, localPos: number): void {
    const cap = this.slotCapacity;
    const mask = this.slotMask;
    const base = i * cap;
    const peers = this.slotPeer;

    if (peers[base + localPos] === -1) return;

    peers[base + localPos] = -1;
    this.activeCounts[i] = Math.max(0, this.activeCounts[i]! - 1);

    let hole = localPos;
    for (let step = 1; step < cap; step++) {
      const cur = (localPos + step) & mask;
      const peer = peers[base + cur]!;
      if (peer === -1) break;
      const natural = hashPeer(peer, mask);
      if (((hole - natural) & mask) < ((cur - natural) & mask)) {
        peers[base + hole] = peer;
        this.slotEll[base + hole] = this.slotEll[base + cur]!;
        this.slotW[base + hole] = this.slotW[base + cur]!;
        this.slotLastStep[base + hole] = this.slotLastStep[base + cur]!;
        hole = cur;
      }
    }
    peers[base + hole] = -1;
    this.slotEll[base + hole] = 0;
    this.slotW[base + hole] = 0;
    this.slotLastStep[base + hole] = 0;
  }

  /**
   * O(1) lookup or insert for `(i -> j)`.
   * Initializes new slots from analytical `ellPrior` (`W = sigmoid(ellPrior)`).
   * If agent `i`'s slot table is full, evicts the least-recently-used slot cleanly via
   * backward-shift deletion before inserting `j`.
   */
  public getOrInsertSlot(i: number, j: number, ellPrior: number): number {
    if (i === j) return -1;
    const cap = this.slotCapacity;
    const mask = this.slotMask;
    const base = i * cap;
    const start = hashPeer(j, mask);
    const peers = this.slotPeer;

    let oldestLocal = 0;
    let oldestTick = Infinity;

    for (let probe = 0; probe < cap; probe++) {
      const local = (start + probe) & mask;
      const idx = base + local;
      const p = peers[idx]!;
      if (p === j) {
        this.slotLastStep[idx] = this.stepClock;
        return idx;
      }
      if (p === -1) {
        const clampedEll = clamp(ellPrior, -10.0, 10.0);
        peers[idx] = j;
        this.slotEll[idx] = clampedEll;
        this.slotW[idx] = sigmoid(clampedEll);
        this.slotLastStep[idx] = this.stepClock;
        this.activeCounts[i] = this.activeCounts[i]! + 1;
        return idx;
      }
      const tick = this.slotLastStep[idx]!;
      if (tick < oldestTick) {
        oldestTick = tick;
        oldestLocal = local;
      }
    }

    // Table full: evict LRU victim via backward-shift deletion, then insert at first open probe
    this.removeSlotAt(i, oldestLocal);
    for (let probe = 0; probe < cap; probe++) {
      const local = (start + probe) & mask;
      const idx = base + local;
      if (peers[idx] === -1) {
        const clampedEll = clamp(ellPrior, -10.0, 10.0);
        peers[idx] = j;
        this.slotEll[idx] = clampedEll;
        this.slotW[idx] = sigmoid(clampedEll);
        this.slotLastStep[idx] = this.stepClock;
        this.activeCounts[i] = this.activeCounts[i]! + 1;
        return idx;
      }
    }
    return -1;
  }

  /** Set trust weight directly for global slot index `slotIdx` (syncing `slotEll = logit(w)`). */
  public setSlotWeight(slotIdx: number, weight: number): void {
    const wc = clamp(weight, W_EPS, 1.0 - W_EPS);
    this.slotW[slotIdx] = wc;
    this.slotEll[slotIdx] = Math.log(wc / (1.0 - wc));
  }

  /** Set trust logit directly for global slot index `slotIdx` (syncing `slotW = sigmoid(ell)`). */
  public setSlotLogit(slotIdx: number, ell: number): void {
    this.slotEll[slotIdx] = ell;
    this.slotW[slotIdx] = sigmoid(ell);
  }

  /** O(1) read-only lookup for incoming trust `W[j -> i]` (returns `0` under `commCut`). */
  public lookupWeight(j: number, i: number, fallbackPriorW = 0.0): number {
    if (this.commCut || i === j) return 0.0;
    const idx = this.findSlot(j, i);
    return idx >= 0 ? this.slotW[idx]! : fallbackPriorW;
  }

  /** Effective directed trust `W[i -> j]` (`0` when `commCut === true`, `i === j`, or absent). */
  public effectiveWeight(i: number, j: number): number {
    if (this.commCut || i === j) return 0.0;
    const idx = this.findSlot(i, j);
    return idx >= 0 ? this.slotW[idx]! : 0.0;
  }

  /** Iterate over all active trust slots of agent `i` (independent of spatial distance). */
  public forEachActiveSlot(
    i: number,
    cb: (localSlot: number, globalSlot: number, peerId: number, w: number, ell: number) => void,
  ): void {
    const cap = this.slotCapacity;
    const base = i * cap;
    const peers = this.slotPeer;
    const weights = this.slotW;
    const logits = this.slotEll;
    for (let s = 0; s < cap; s++) {
      const idx = base + s;
      const peer = peers[idx]!;
      if (peer !== -1) {
        cb(s, idx, peer, weights[idx]!, logits[idx]!);
      }
    }
  }

  /**
   * Populate and refresh in-range neighbor slots for all agents from a {@link SpatialIndex2D}.
   * Out-of-range slots remain intact (Option-A fixed slot-set / LRU relational memory).
   */
  public syncNeighborsFromIndex(
    index: SpatialIndex2D,
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    sigma2: ArrayLike<number>,
    rCut = this.cutoffRadius,
  ): void {
    this.tickClock();
    const n = Math.min(this.nAgents, index.agentCount);
    for (let i = 0; i < n; i++) {
      const sigI = sigma2[i]!;
      index.forEachNeighbor(i, x, y, rCut, (j) => {
        const ellPrior = this.priorLogit(sigI, sigma2[j]!);
        this.getOrInsertSlot(i, j, ellPrior);
      });
    }
  }

  /**
   * Evict out-of-range slots for agent `i` whose Bernoulli KL divergence has relaxed below `klTol`
   * (default `1e-9`), keeping slot-table occupancy bounded without introducing energy jumps.
   */
  public evictRelaxedOutOfRange(
    i: number,
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    sigma2: ArrayLike<number>,
    klTol = 1e-9,
  ): number {
    const cap = this.slotCapacity;
    const base = i * cap;
    const xi = x[i]!;
    const yi = y[i]!;
    const sigI = sigma2[i]!;
    const rCut2 = this.cutoffRadius * this.cutoffRadius;
    let evicted = 0;

    // Scan backwards / re-check slot index after backward-shift deletion
    let s = 0;
    while (s < cap) {
      const idx = base + s;
      const peer = this.slotPeer[idx]!;
      if (peer === -1) {
        s += 1;
        continue;
      }
      const dx = xi - x[peer]!;
      const dy = yi - y[peer]!;
      if (dx * dx + dy * dy >= rCut2) {
        const ellPrior = this.priorLogit(sigI, sigma2[peer]!);
        const kl = exactBernoulliKLLogit(this.slotW[idx]!, ellPrior);
        if (kl < klTol) {
          this.removeSlotAt(i, s);
          evicted += 1;
          continue; // Re-inspect same index `s` because backward-shift may have moved an entry here
        }
      }
      s += 1;
    }
    return evicted;
  }

  /**
   * Evaluate ONLY the Option-A fixed active slot-set Bernoulli KL prior for agent `i`
   * (summed over all active slots `S_i`, independent of `d_ij < rCut`) and optionally
   * write exact analytical `dKL/dW` into `outSlotGradW[localSlot]`.
   */
  public evalOptionAKLAndGrad(
    i: number,
    sigma2: ArrayLike<number>,
    outSlotGradW?: Float64Array,
    scale = 1.0,
  ): number {
    const cap = this.slotCapacity;
    if (outSlotGradW !== undefined) {
      outSlotGradW.fill(0, 0, cap);
    }
    if (this.commCut) return 0.0;

    const base = i * cap;
    const peers = this.slotPeer;
    const weights = this.slotW;
    const sigI = sigma2[i]!;
    let klSum = 0.0;

    for (let s = 0; s < cap; s++) {
      const idx = base + s;
      const peer = peers[idx]!;
      if (peer === -1) continue;
      const w = weights[idx]!;
      const ellPrior = this.priorLogit(sigI, sigma2[peer]!);
      klSum += exactBernoulliKLLogit(w, ellPrior);
      if (outSlotGradW !== undefined) {
        outSlotGradW[s] = scale * exactBernoulliKLLogitGradW(w, ellPrior);
      }
    }

    return scale * klSum;
  }

  /**
   * Evaluate the complete **Option-A Fixed Active Slot-Set** Social Belief BMS + Bernoulli KL
   * free energy and exact analytical gradients for agent `i`:
   *   `F_i = (1 / Z0) * sum_{s in S_i} [ K(d_ij^2) * piBms * (W_ij * psi(e_ij) + (1 - W_ij) * eOut) + klWeight * KL(W_ij || pi_ij) ]`
   *
   * Because `KL` is summed over the fixed slot set `S_i` regardless of `d_ij < rCut` and `K` is
   * a C2 compact kernel, all analytical derivatives (`dFdx, dFdy, dFdbx, dFdby, slotGradW, slotGradEll`)
   * match central finite differences to `< 1e-9` right across `d = rCut +/- 5e-7`.
   */
  public evalOptionASocialVfeAndGrad(
    i: number,
    state: OptionASocialStateView,
    kernel: CompactKernel2D,
    params: OptionASocialParams,
    out: OptionASocialGradOut,
  ): number {
    const cap = this.slotCapacity;
    out.energy = 0;
    out.pairEnergy = 0;
    out.klEnergy = 0;
    out.dFdx = 0;
    out.dFdy = 0;
    out.dFdbx = 0;
    out.dFdby = 0;
    if (out.slotGradW !== undefined) out.slotGradW.fill(0, 0, cap);
    if (out.slotGradEll !== undefined) out.slotGradEll.fill(0, 0, cap);

    if (this.commCut) return 0.0;

    const piBms = params.piBms ?? 1.0;
    const c0 = params.c0 ?? 0.65;
    const eOut = params.eOut ?? 0.12;
    const klWeight = params.klWeight ?? 1.0;
    const z0 = params.normZ ?? Math.max(1, this.activeCounts[i]!);
    const invZ0 = 1.0 / z0;
    const invC02 = 1.0 / (c0 * c0);
    const halfInvC02 = 0.5 * invC02;

    const xi = state.x[i]!;
    const yi = state.y[i]!;
    const bix = state.bx[i]!;
    const biy = state.by[i]!;
    const sigI = state.sigma2[i]!;

    const base = i * cap;
    const peers = this.slotPeer;
    const weights = this.slotW;
    const kOut = this.kernelOut;

    let pairSum = 0.0;
    let klSum = 0.0;
    let gx = 0.0;
    let gy = 0.0;
    let gbx = 0.0;
    let gby = 0.0;

    for (let s = 0; s < cap; s++) {
      const idx = base + s;
      const j = peers[idx]!;
      if (j === -1) continue;

      const w = weights[idx]!;
      const ellPrior = this.priorLogit(sigI, state.sigma2[j]!);

      // 1. Unweighted Option-A Bernoulli KL over fixed slot set S_i (independent of d_ij < rCut)
      klSum += klWeight * exactBernoulliKLLogit(w, ellPrior);
      let dFdW = klWeight * exactBernoulliKLLogitGradW(w, ellPrior);

      // 2. Spatially-gated compact C2 pairwise epistemic BMS energy
      const dx = xi - state.x[j]!;
      const dy = yi - state.y[j]!;
      const d2 = dx * dx + dy * dy;

      if (d2 < kernel.cutoffRadius2) {
        kernel.evalAndGradFactor(d2, kOut);
        const k = kOut.k;
        const dKFactor = kOut.dKFactor;

        const dbx = bix - state.sx[j]!;
        const dby = biy - state.sy[j]!;
        const err = (dbx * dbx + dby * dby) * halfInvC02;
        const psi = welschPotential(err);
        const psiPrime = welschWeight(err);

        const ePair = piBms * (w * psi + (1.0 - w) * eOut);
        pairSum += k * ePair;

        const posScale = dKFactor * ePair;
        gx += posScale * dx;
        gy += posScale * dy;

        const belScale = k * piBms * w * psiPrime * invC02;
        gbx += belScale * dbx;
        gby += belScale * dby;

        dFdW += k * piBms * (psi - eOut);
      }

      const scaledDFdW = invZ0 * dFdW;
      if (out.slotGradW !== undefined) {
        out.slotGradW[s] = scaledDFdW;
      }
      if (out.slotGradEll !== undefined) {
        out.slotGradEll[s] = w * (1.0 - w) * scaledDFdW;
      }
    }

    out.pairEnergy = invZ0 * pairSum;
    out.klEnergy = invZ0 * klSum;
    out.energy = out.pairEnergy + out.klEnergy;
    out.dFdx = invZ0 * gx;
    out.dFdy = invZ0 * gy;
    out.dFdbx = invZ0 * gbx;
    out.dFdby = invZ0 * gby;
    return out.energy;
  }

  /**
   * Exact Fisher natural-gradient logit step for agent `i`'s active trust slots:
   *   `dell_s / dt = -rate * slotGradW[s]`
   * Zero allocations; no-op when `commCut === true`.
   */
  public stepTrustFromSlotGrad(
    i: number,
    slotGradW: ArrayLike<number>,
    dt: number,
    rate = 2.0,
    logitMin = -10.0,
    logitMax = 10.0,
  ): void {
    if (this.commCut) return;
    const cap = this.slotCapacity;
    const base = i * cap;
    const peers = this.slotPeer;
    const logits = this.slotEll;
    const weights = this.slotW;

    for (let s = 0; s < cap; s++) {
      const idx = base + s;
      if (peers[idx] === -1) continue;
      const nextEll = clamp(logits[idx]! - dt * rate * slotGradW[s]!, logitMin, logitMax);
      logits[idx] = nextEll;
      weights[idx] = sigmoid(nextEll);
    }
  }

  /**
   * Collect up to `maxEdges` strongest active directed edges `(src, dst, weight)` above `minWeight`
   * into caller-supplied typed arrays (ready for `WorldFrameSoA` binary encoding or WebGL2 LOD).
   */
  public collectTopKEdges(
    maxEdges: number,
    outSrc: Uint32Array,
    outDst: Uint32Array,
    outWeight: Float32Array,
    minWeight = 0.2,
  ): number {
    if (this.commCut || maxEdges <= 0) return 0;
    const limit = Math.min(maxEdges, outSrc.length, outDst.length, outWeight.length);
    let count = 0;
    let minIdx = 0;
    let minVal = Infinity;

    const cap = this.slotCapacity;
    const peers = this.slotPeer;
    const weights = this.slotW;

    for (let i = 0; i < this.nAgents; i++) {
      const base = i * cap;
      for (let s = 0; s < cap; s++) {
        const idx = base + s;
        const j = peers[idx]!;
        if (j === -1) continue;
        const w = weights[idx]!;
        if (w < minWeight) continue;

        if (count < limit) {
          outSrc[count] = i;
          outDst[count] = j;
          outWeight[count] = w;
          if (w < minVal) {
            minVal = w;
            minIdx = count;
          }
          count += 1;
        } else if (w > minVal) {
          outSrc[minIdx] = i;
          outDst[minIdx] = j;
          outWeight[minIdx] = w;
          // Refresh minimum in fixed-size top-K buffer
          minVal = outWeight[0]!;
          minIdx = 0;
          for (let k = 1; k < limit; k++) {
            const wk = outWeight[k]!;
            if (wk < minVal) {
              minVal = wk;
              minIdx = k;
            }
          }
        }
      }
    }
    return count;
  }

  /** Emit a `T0_PURE_AIF` provenance descriptor for the sparse Markov-blanket channel. */
  public describeProvenance(notes?: string): ProvenanceTermDescriptor {
    return {
      id: this.id,
      label: "Sparse Option-A Markov-Blanket Trust Channel",
      equation: "sum_{j in S_i} [ K_C2(d_ij) * E_pair(i, j) + KL(W_ij || sigmoid(ell_prior)) ]",
      provenance: "T0_PURE_AIF",
      dof: 1,
      exactGrad: true,
      notes:
        notes ??
        "Open-addressed O(N*C) sparse trust channel with Option-A fixed active slot-set Bernoulli KL and commCut falsification toggle.",
    };
  }
}
