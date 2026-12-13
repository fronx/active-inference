/**
 * Neighborhood & Trust Topology Abstractions for Spirit Realm Level 1c.
 *
 * Encapsulates ALL dense (`N x N` CouplingChannel) vs. sparse
 * (`SpatialIndex2D` + `Wendland C2` + `SparseCouplingChannel`) storage/aliasing
 * behind zero-allocation cursor visitors so VFE terms and state updates never
 * inline index arithmetic or sparse-vs-dense branching.
 *
 * Strictly zero imports from `../engine/*`.
 */

import {
  bernoulliKL,
  bernoulliKLGrad,
  bayesianInfoGain,
  clamp,
  sigmoid,
} from "../../../../packages/aif-ts/src/math/kalman.js";
import { Vec2 } from "../../../../packages/aif-ts/src/math/vec2.js";
import {
  exactBernoulliKLLogit,
  exactBernoulliKLLogitGradW,
} from "../../../../packages/aif-ts/src/spatial/sparseChannel.js";
import {
  type Level1cAgentState,
  type Level1cState,
  PRIOR_LOGIT_BIAS,
} from "./constants.js";

/** Reused per-edge view yielded by `forEachTrustedPeer` (zero heap allocation). */
export interface PeerLink {
  readonly peerIndex: number;
  readonly gradSlot: number;
  readonly w: number;
  readonly inRange: boolean;
  readonly k: number;
  readonly dKFactor: number;
  readonly disp: Vec2;
  readonly distSq: number;
  kl(ellPrior: number): number;
  klGradW(ellPrior: number): number;
}

const _scratchDisp = new Vec2();
const _denseLink = {
  peerIndex: -1,
  gradSlot: -1,
  w: 0,
  inRange: true,
  k: 0,
  dKFactor: 0,
  disp: new Vec2(),
  distSq: 0,
  kl(ellPrior: number): number {
    return bernoulliKL(this.w, ellPrior);
  },
  klGradW(ellPrior: number): number {
    return bernoulliKLGrad(this.w, ellPrior);
  },
};

const _sparseLink = {
  peerIndex: -1,
  gradSlot: -1,
  w: 0,
  inRange: false,
  k: 0,
  dKFactor: 0,
  disp: new Vec2(),
  distSq: 0,
  kl(ellPrior: number): number {
    return exactBernoulliKLLogit(this.w, ellPrior);
  },
  klGradW(ellPrior: number): number {
    return exactBernoulliKLLogitGradW(this.w, ellPrior);
  },
};

/** Asymmetric Bayesian Info-Gain prior logit from agent `a` toward `peer`. */
export function infoGainPriorLogit(a: Level1cAgentState, peer: Level1cAgentState): number {
  const igIJ = bayesianInfoGain(a.sigma2, peer.sigma2, a.sigmaSoc2, 2);
  const igJI = bayesianInfoGain(peer.sigma2, a.sigma2, a.sigmaSoc2, 2);
  return clamp(PRIOR_LOGIT_BIAS + a.igWeight * (igIJ - igJI), -5.5, 5.5);
}

export function syncFlatAgentArrays(state: Level1cState): void {
  const agents = state.agents;
  const n = agents.length;
  const px = state.posX;
  const py = state.posY;
  const sg = state.sig2Arr;
  for (let i = 0; i < n; i++) {
    const a = agents[i]!;
    px[i] = a.x;
    py[i] = a.y;
    sg[i] = a.sigma2;
  }
}

/** Iterates all active social trust slots for agent `i`, hiding dense vs sparse layout. */
export function forEachTrustedPeer(
  state: Level1cState,
  i: number,
  cb: (peer: Level1cAgentState, link: PeerLink) => void,
): void {
  const P = state.params;
  if (P.commCut) return;
  const agents = state.agents;
  const a = agents[i]!;

  if (!state.sparseMode) {
    const ch = state.channel!;
    const n = agents.length;
    const rowOff = i * n;
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = agents[j]!;
      _denseLink.peerIndex = j;
      _denseLink.gradSlot = j;
      _denseLink.disp.subInto(a.pos, b.pos);
      _denseLink.distSq = _denseLink.disp.normSq();
      const k = ch.spatialKernel(_denseLink.disp.x, _denseLink.disp.y);
      _denseLink.inRange = true;
      _denseLink.k = k;
      _denseLink.dKFactor = -k * invRs2;
      _denseLink.w = clamp(ch.weights[rowOff + j]!, 1e-7, 1 - 1e-7);
      cb(b, _denseLink);
    }
    return;
  }

  const sp = state.sparseChannel!;
  const kernel = state.socialKernel!;
  const kOut = state.kernelOut;
  const cap = sp.slotCapacity;
  const base = i * cap;
  const peers = sp.slotPeer;
  const weights = sp.slotW;
  for (let s = 0; s < cap; s++) {
    const idx = base + s;
    const j = peers[idx]!;
    if (j === -1) continue;
    const b = agents[j]!;
    _sparseLink.peerIndex = j;
    _sparseLink.gradSlot = s;
    _sparseLink.w = weights[idx]!;
    _sparseLink.disp.subInto(a.pos, b.pos);
    const d2 = _sparseLink.disp.normSq();
    _sparseLink.distSq = d2;
    if (d2 < kernel.cutoffRadius2) {
      kernel.evalAndGradFactor(d2, kOut);
      _sparseLink.inRange = true;
      _sparseLink.k = kOut.k;
      _sparseLink.dKFactor = kOut.dKFactor;
    } else {
      _sparseLink.inRange = false;
      _sparseLink.k = 0;
      _sparseLink.dKFactor = 0;
    }
    cb(b, _sparseLink);
  }
}

/** Iterates peers `j` that actively listen to agent `i` (`w_ji > 0`) for social reach `R_soc`. */
export function forEachInfluencedPeer(
  state: Level1cState,
  i: number,
  cb: (peer: Level1cAgentState, k: number, dKFactor: number, wji: number, disp: Vec2) => void,
): void {
  const P = state.params;
  if (P.commCut) return;
  const agents = state.agents;
  const a = agents[i]!;

  if (!state.sparseMode) {
    const ch = state.channel!;
    const n = agents.length;
    const invRs2 = 1 / (P.senseRadius * P.senseRadius);
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = agents[j]!;
      _scratchDisp.subInto(a.pos, b.pos);
      const k = ch.spatialKernel(_scratchDisp.x, _scratchDisp.y);
      const wji = ch.weights[j * n + i]!;
      cb(b, k, -k * invRs2, wji, _scratchDisp);
    }
    return;
  }

  const idx = state.spatialIndex!;
  const kernel = state.socialKernel!;
  const sp = state.sparseChannel!;
  const kOut = state.kernelOut;
  idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, kernel.cutoffRadius, (j, dx, dy, d2) => {
    kernel.evalAndGradFactor(d2, kOut);
    if (kOut.k <= 0) return;
    const wji = sp.lookupWeight(j, i, 0);
    if (wji <= 0) return;
    _scratchDisp.set(dx, dy);
    cb(agents[j]!, kOut.k, kOut.dKFactor, wji, _scratchDisp);
  });
}

/** Iterates nearby peer bodies within `queryRadius` (sparse-index accelerated when active). */
export function forEachNearbyBody(
  state: Level1cState,
  i: number,
  queryRadius: number,
  cb: (peer: Level1cAgentState, disp: Vec2, dist: number) => void,
): void {
  const agents = state.agents;
  const a = agents[i]!;

  if (!state.sparseMode) {
    const n = agents.length;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = agents[j]!;
      _scratchDisp.subInto(a.pos, b.pos);
      const d = _scratchDisp.norm();
      if (d < queryRadius) {
        cb(b, _scratchDisp, d);
      }
    }
    return;
  }

  const idx = state.spatialIndex!;
  idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, queryRadius, (j, dx, dy, d2) => {
    _scratchDisp.set(dx, dy);
    cb(agents[j]!, _scratchDisp, Math.sqrt(d2));
  });
}

/** Iterates neighbors capable of occluding agent `i`'s visual horizon. */
export function forEachOcclusionNeighbor(
  state: Level1cState,
  i: number,
  cb: (disp: Vec2, distSq: number, kOcc: number, dKOccFactor: number) => void,
): void {
  const agents = state.agents;
  const a = agents[i]!;

  if (!state.sparseMode) {
    const invRw2 = 1 / (state.params.worldRadius * state.params.worldRadius);
    const inv2rw2 = 0.5 * invRw2;
    const n = agents.length;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = agents[j]!;
      if (!b.alive) continue;
      _scratchDisp.subInto(a.pos, b.pos);
      const d2 = _scratchDisp.normSq();
      const kOcc = Math.exp(-d2 * inv2rw2);
      cb(_scratchDisp, d2, kOcc, -invRw2 * kOcc);
    }
    return;
  }

  const idx = state.spatialIndex!;
  const occK = state.occKernel!;
  const kOut = state.kernelOut;
  idx.forEachNeighborAt(a.x, a.y, i, state.posX, state.posY, occK.cutoffRadius, (j, dx, dy, d2) => {
    if (!agents[j]!.alive) return;
    occK.evalAndGradFactor(d2, kOut);
    if (kOut.k <= 0) return;
    _scratchDisp.set(dx, dy);
    cb(_scratchDisp, d2, kOut.k, kOut.dKFactor);
  });
}

/** Initializes or resets peer trust logits `ell` & weights `W` from current beliefs and proximity. */
export function reinitTrustFromState(state: Level1cState): void {
  const P = state.params;
  const agents = state.agents;
  const n = agents.length;

  if (!state.sparseMode) {
    const ch = state.channel!;
    const ell = state.ell!;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      for (let j = 0; j < n; j++) {
        const idx = i * n + j;
        if (i === j) {
          ell[idx] = 0;
          ch.weights[idx] = 0;
          continue;
        }
        if (P.commCut) {
          ell[idx] = -12;
          ch.weights[idx] = 0;
          continue;
        }
        const b = agents[j]!;
        const K = ch.spatialKernel(a.x - b.x, a.y - b.y);
        const errB = 0.5 * a.piBms * a.belief.distSqTo(b.speech);
        const ellPrior = infoGainPriorLogit(a, b);
        const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
        ell[idx] = ell0;
        ch.weights[idx] = sigmoid(ell0);
      }
    }
    return;
  }

  syncFlatAgentArrays(state);
  const idx = state.spatialIndex!;
  const sp = state.sparseChannel!;
  const kernel = state.socialKernel!;
  idx.rebuild(state.posX, state.posY, n);
  sp.clear();
  if (P.commCut) return;

  sp.syncNeighborsFromIndex(idx, state.posX, state.posY, state.sig2Arr, kernel.cutoffRadius);
  const cap = sp.slotCapacity;
  for (let i = 0; i < n; i++) {
    const a = agents[i]!;
    const base = i * cap;
    for (let s = 0; s < cap; s++) {
      const slotIdx = base + s;
      const j = sp.slotPeer[slotIdx]!;
      if (j === -1) continue;
      const b = agents[j]!;
      const K = kernel.eval(a.pos.distSqTo(b.pos));
      const errB = 0.5 * a.piBms * a.belief.distSqTo(b.speech);
      const ellPrior = infoGainPriorLogit(a, b);
      const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
      sp.setSlotLogit(slotIdx, ell0);
    }
  }
}
