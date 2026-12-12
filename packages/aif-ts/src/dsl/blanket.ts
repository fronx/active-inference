/**
 * Markov-Blanket Coupling Channel (`CouplingChannel`) with built-in `commCut` counterfactual toggle.
 *
 * Models directed pairwise epistemic trust `W_ij in (0, 1)` across `N` agents coupled through:
 * - Gaussian spatial sensing kernel `K(d_ij) = exp(-d_ij^2 / (2 * senseRadius^2))`
 * - Exact 2D Gaussian Bayesian Information Gain prior:
 *     `IG_2D(i <- j) = ln(1 + sigma_i^2 / (sigma_j^2 + sigma_soc^2))`
 *     `pi_ij = sigmoid(ell_0 + igWeight * (IG_2D(i <- j) - IG_2D(j <- i)))`
 * - Exact Bernoulli KL prior `KL(W_ij || pi_ij)` and its exact derivative `dKL/dW_ij`
 * - First-class `commCut` counterfactual switch (Atlas Tile 01 falsification):
 *   severs all inter-agent trust & message channels (`effectiveWeight = 0`) cleanly while
 *   leaving physical/empirical world observation channels intact.
 */

import type { ProvenanceTermDescriptor } from "./energy.js";
import { sigmoid } from "./population.js";

export interface CouplingChannelConfig {
  readonly nAgents: number;
  /** Spatial Gaussian sensing radius `r_sense` (default: 0.45) */
  readonly senseRadius?: number;
  /** Baseline trust logit prior `ell_0` (default: -0.15) */
  readonly priorLogitBias?: number;
  /** Weight on exact 2D Bayesian Information Gain asymmetry (default: 1.0) */
  readonly igWeight?: number;
  /** Social-certainty skepticism noise floor `sigma_soc^2 > 0` (default: 1.0) */
  readonly sigmaSoc2?: number;
  /** Initial off-diagonal trust weight in `(0, 1)` (default: 0.5) */
  readonly initialTrust?: number;
  /** Atlas Tile 01 counterfactual toggle: sever all inter-agent communication (`W_ij = 0`) */
  readonly commCut?: boolean;
  /** Optional ledger term ID */
  readonly id?: string;
}

export interface MutualOtheringSummary {
  readonly meanWithinTrust: number;
  readonly meanCrossTrust: number;
  readonly mutualOtheringIndex: number;
}

const W_EPS = 1e-7;

function clampProb(p: number): number {
  return p < W_EPS ? W_EPS : p > 1.0 - W_EPS ? 1.0 - W_EPS : p;
}

/**
 * Exact 2D Gaussian Bayesian Information Gain `IG_2D(i <- j) = ln(1 + sig_i^2 / (sig_j^2 + sig_soc^2))`.
 * Because 2D isotropic covariance scales det by squared precision, the 0.5 * 2 factors cancel exactly.
 */
export function bayesianInfoGain2D(
  sigma2Listener: number,
  sigma2Speaker: number,
  sigmaSoc2: number,
): number {
  const denom = Math.max(sigma2Speaker + sigmaSoc2, 1e-9);
  return Math.log1p(Math.max(sigma2Listener, 0) / denom);
}

/**
 * Exact Bernoulli KL divergence `KL(Bern(w) || Bern(p)) = w*ln(w/p) + (1-w)*ln((1-w)/(1-p))`
 * parameterized directly by prior probability `p in (0, 1)`.
 */
export function bernoulliKLProb(w: number, p: number): number {
  const wc = clampProb(w);
  const pc = clampProb(p);
  return wc * Math.log(wc / pc) + (1.0 - wc) * Math.log((1.0 - wc) / (1.0 - pc));
}

/**
 * Exact partial derivative `d KL(Bern(w) || Bern(p)) / dw = logit(w) - logit(p)`.
 */
export function dBernoulliKLProbDw(w: number, p: number): number {
  const wc = clampProb(w);
  const pc = clampProb(p);
  return Math.log(wc / (1.0 - wc)) - Math.log(pc / (1.0 - pc));
}

/**
 * Directed pairwise Markov-blanket trust & message channel with built-in `commCut` toggle.
 */
export class CouplingChannel {
  readonly id: string;
  readonly nAgents: number;
  senseRadius: number;
  priorLogitBias: number;
  igWeight: number;
  sigmaSoc2: number;
  /** Atlas Tile 01 counterfactual toggle: when true, all inter-agent communication is severed. */
  commCut: boolean;

  /** Flattened `N x N` directed trust matrix `W[i * N + j]` (`i` trusts `j`) */
  readonly weights: Float64Array;

  constructor(config: CouplingChannelConfig) {
    if (!Number.isInteger(config.nAgents) || config.nAgents < 1) {
      throw new Error(`CouplingChannel requires integer nAgents >= 1, got ${config.nAgents}.`);
    }
    this.id = config.id ?? "t0_markov_blanket_trust_kl";
    this.nAgents = config.nAgents;
    this.senseRadius = config.senseRadius ?? 0.45;
    this.priorLogitBias = config.priorLogitBias ?? -0.15;
    this.igWeight = config.igWeight ?? 1.0;
    this.sigmaSoc2 = config.sigmaSoc2 ?? 1.0;
    this.commCut = config.commCut ?? false;

    const initW = clampProb(config.initialTrust ?? 0.5);
    this.weights = new Float64Array(this.nAgents * this.nAgents);
    for (let i = 0; i < this.nAgents; i++) {
      for (let j = 0; j < this.nAgents; j++) {
        this.weights[i * this.nAgents + j] = i === j ? 0.0 : this.commCut ? 0.0 : initW;
      }
    }
  }

  /** Set `commCut` counterfactual toggle. When enabled, immediately zeroes active trust weights. */
  setCommCut(cut: boolean): void {
    this.commCut = cut;
    if (cut) {
      this.weights.fill(0.0);
    }
  }

  /** Spatial sensing kernel `K(d_ij) = exp(-d_ij^2 / (2 * senseRadius^2))`. */
  spatialKernel(dx: number, dy: number): number {
    const r = this.senseRadius;
    return Math.exp(-(dx * dx + dy * dy) / (2.0 * r * r));
  }

  /** Effective directed trust `W_ij` (identically `0` when `commCut === true` or `i === j`). */
  effectiveWeight(i: number, j: number): number {
    if (this.commCut || i === j) return 0.0;
    return this.weights[i * this.nAgents + j]!;
  }

  /** Set raw directed trust weight `W_ij` (clamped strictly inside `(0, 1)` for `i !== j`). */
  setWeight(i: number, j: number, value: number): void {
    if (i === j) return;
    this.weights[i * this.nAgents + j] = this.commCut ? 0.0 : clampProb(value);
  }

  /** Compute exact Bayesian Information Gain prior logit `ell_prior(i <- j)`. */
  priorLogit(sigma2I: number, sigma2J: number): number {
    if (this.igWeight === 0) return this.priorLogitBias;
    const igIJ = bayesianInfoGain2D(sigma2I, sigma2J, this.sigmaSoc2);
    const igJI = bayesianInfoGain2D(sigma2J, sigma2I, this.sigmaSoc2);
    return this.priorLogitBias + this.igWeight * (igIJ - igJI);
  }

  /** Prior trust probability `pi_ij = sigmoid(priorLogit(i <- j))`. */
  priorProb(sigma2I: number, sigma2J: number): number {
    return sigmoid(this.priorLogit(sigma2I, sigma2J));
  }

  /**
   * Natural-gradient / logit-space relaxation step on `W_ij` given `dF/dW_ij`:
   *   `d(logit W_ij) / dt = -rate * dF/dW_ij`.
   * Under `commCut === true`, all weights remain pinned at `0`.
   */
  stepTrustFromGrad(
    i: number,
    dFdW: ArrayLike<number>,
    dt: number,
    rate = 2.0,
  ): void {
    if (this.commCut) {
      for (let j = 0; j < this.nAgents; j++) {
        this.weights[i * this.nAgents + j] = 0.0;
      }
      return;
    }
    for (let j = 0; j < this.nAgents; j++) {
      if (j === i) continue;
      const idx = i * this.nAgents + j;
      const w = clampProb(this.weights[idx]!);
      const logit = Math.log(w / (1.0 - w));
      const nextLogit = Math.max(-10.0, Math.min(10.0, logit - dt * rate * dFdW[j]!));
      this.weights[idx] = clampProb(sigmoid(nextLogit));
    }
  }

  /** Total incoming trust received by agent `i` from all peers (`sum_{j != i} W_ji`). */
  inTrust(i: number): number {
    if (this.commCut) return 0.0;
    let sum = 0;
    for (let j = 0; j < this.nAgents; j++) {
      if (j !== i) sum += this.weights[j * this.nAgents + i]!;
    }
    return sum;
  }

  /** Total outgoing trust extended by agent `i` to all peers (`sum_{j != i} W_ij`). */
  outTrust(i: number): number {
    if (this.commCut) return 0.0;
    let sum = 0;
    for (let j = 0; j < this.nAgents; j++) {
      if (j !== i) sum += this.weights[i * this.nAgents + j]!;
    }
    return sum;
  }

  /** Mean off-diagonal directed trust across the population. */
  meanTrust(): number {
    if (this.commCut || this.nAgents < 2) return 0.0;
    let sum = 0;
    const count = this.nAgents * (this.nAgents - 1);
    for (let i = 0; i < this.nAgents; i++) {
      for (let j = 0; j < this.nAgents; j++) {
        if (i !== j) sum += this.weights[i * this.nAgents + j]!;
      }
    }
    return sum / count;
  }

  /** Compare mean within-group trust against cross-group trust for a given partition. */
  mutualOthering(groupIds: ArrayLike<number>): MutualOtheringSummary {
    let withinSum = 0;
    let withinCount = 0;
    let crossSum = 0;
    let crossCount = 0;
    for (let i = 0; i < this.nAgents; i++) {
      for (let j = 0; j < this.nAgents; j++) {
        if (i === j) continue;
        const w = this.effectiveWeight(i, j);
        if (groupIds[i] === groupIds[j]) {
          withinSum += w;
          withinCount += 1;
        } else {
          crossSum += w;
          crossCount += 1;
        }
      }
    }
    const meanWithinTrust = withinCount > 0 ? withinSum / withinCount : 0;
    const meanCrossTrust = crossCount > 0 ? crossSum / crossCount : 0;
    return {
      meanWithinTrust,
      meanCrossTrust,
      mutualOtheringIndex: Math.max(0, meanWithinTrust - meanCrossTrust),
    };
  }

  /** Emit a `T0_PURE_AIF` provenance descriptor for the Markov-blanket trust KL channel. */
  describeProvenance(notes?: string): ProvenanceTermDescriptor {
    return {
      id: this.id,
      label: "Markov-Blanket Bayesian Information Gain Trust Prior",
      equation: "KL(W_ij || sigmoid(ell_0 + igWeight * (IG_2D(i<-j) - IG_2D(j<-i))))",
      provenance: "T0_PURE_AIF",
      dof: 1,
      exactGrad: true,
      notes:
        notes ??
        "Exact 2D Gaussian log-determinant mutual information trust prior with built-in commCut falsification toggle.",
    };
  }
}
