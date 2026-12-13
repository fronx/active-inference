/**
 * Initialization, Preset Layouts, Interactive Manipulation & FD Accessors
 * for Spirit Realm Level 1c.
 *
 * Strictly zero imports from `../engine/*`.
 */

import { CouplingChannel } from "../../../../packages/aif-ts/src/dsl/blanket.js";
import { clamp, logit, sigmoid } from "../../../../packages/aif-ts/src/math/kalman.js";
import type { CoordinateAccessor } from "../../../../packages/aif-ts/src/workbench/verifyGradients.js";
import { expandNamedLayout } from "../level1cLayoutLoader.js";
import { DEFAULT_INITIAL_VITALITY, SOLO_INITIAL_VITALITY } from "../level1cNeeds.js";
import {
  GATE_LOGIT_MAX,
  GATE_LOGIT_MIN,
  LEVEL1C_SPARSE_THRESHOLD,
  Level1cAgent,
  PRIOR_LOGIT_BIAS,
  computeArenaBounds,
  type Level1cAgentGrad,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cParams,
  type Level1cSpawnAgentSpec,
  type Level1cState,
} from "./constants.js";
import type { Level1cRuntime } from "./integrators.js";
import { infoGainPriorLogit, reinitTrustFromState } from "./topology.js";
import { recommendedArenaRadius } from "./worldField.js";

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function applyPresetLayout(agents: Level1cAgentState[], P: Level1cParams): void {
  const placements = expandNamedLayout(P.presetLayout, agents.length);
  if (!placements) return;

  for (let i = 0; i < placements.length && i < agents.length; i++) {
    const a = agents[i]!;
    const pl = placements[i]!;
    a.pos.set(pl.x, pl.y);
    a.vel.set(pl.vx, pl.vy);
    a.belief.set(pl.bx, pl.by);
    a.anchor.set(pl.bx, pl.by);
    a.speech.set(pl.bx, pl.by);
    if (pl.sigma2 !== undefined) a.sigma2 = pl.sigma2;
    if (pl.groupTag !== undefined) a.groupTag = pl.groupTag;
    if (pl.overrides) {
      Object.assign(a, pl.overrides);
      if (pl.pinOverrides) {
        a.overrides = { ...(pl.overrides as Partial<Level1cAgentOverrides>) };
      }
    }
    if (pl.syncGateFromG0 && pl.overrides?.g0 !== undefined) {
      a.gateLogit = clamp(logit(pl.overrides.g0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
      a.gate = sigmoid(a.gateLogit);
    } else if (pl.gateLogit !== undefined) {
      a.gateLogit = clamp(pl.gateLogit, GATE_LOGIT_MIN, GATE_LOGIT_MAX);
      a.gate = sigmoid(a.gateLogit);
    }
  }
}

export function createInitialAgents(P: Level1cParams, rand: () => number): Level1cAgentState[] {
  const N = P.nAgents;
  const perm = Array.from({ length: N }, (_, idx) => idx);
  for (let k = N - 1; k > 0; k--) {
    const swap = Math.floor(rand() * (k + 1));
    const tmp = perm[k]!;
    perm[k] = perm[swap]!;
    perm[swap] = tmp;
  }

  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const q0 = clamp(logit(P.g0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
  const gInit = sigmoid(q0);
  const bounds = computeArenaBounds(P.arenaRadius, P.arenaAspect);
  const scaleX = bounds.isRect ? bounds.halfX / Math.max(P.arenaRadius, 1e-4) : 1;
  const scaleY = bounds.isRect ? bounds.halfY / Math.max(P.arenaRadius, 1e-4) : 1;
  const agents: Level1cAgentState[] = [];

  for (let i = 0; i < N; i++) {
    const slot = perm[i]!;
    const spreadR = P.arenaRadius > 1.2 ? P.arenaRadius * 0.88 : 0.5;
    const rad =
      N === 1
        ? 0
        : P.arenaRadius > 1.2
          ? spreadR * Math.sqrt((slot + 0.5) / N)
          : 0.09 + spreadR * Math.sqrt((slot + 0.5) / N);
    const ang = slot * goldenAngle + (rand() - 0.5) * 0.2;
    const x = Math.cos(ang) * rad * scaleX;
    const y = Math.sin(ang) * rad * scaleY;
    const heading = ang + Math.PI * 0.5 + (rand() - 0.5) * 0.45;
    const sp0 = P.cruiseSpeed * (0.7 + 0.4 * rand());
    const bAng = (slot / Math.max(1, N)) * Math.PI * 2 + (rand() - 0.5) * 0.22;
    const bMag = 0.68 + 0.22 * rand();
    const bx = Math.cos(bAng) * bMag;
    const by = Math.sin(bAng) * bMag;
    const u = (slot + 0.5) / Math.max(1, N) - 0.5;
    const ePref = clamp(P.ePref + u * 2 * P.ePrefSpread, 0.05, 0.95);

    agents.push(
      new Level1cAgent({
        id: i,
        x,
        y,
        vx: Math.cos(heading) * sp0,
        vy: Math.sin(heading) * sp0,
        bx,
        by,
        b0x: bx,
        b0y: by,
        sx: bx,
        sy: by,
        sigma2: 0.26,
        pinnedSigma2: null,
        gateLogit: q0,
        gate: gInit,
        geomExposure: 1.0,
        effExposure: gInit,
        actionAim: 1 / (1 + 0.26 / 0.3),
        totalBeliefPrec: P.piSelf + P.piWorld * gInit,
        authJacobian: 1.0,
        worldResp: 0,
        socialResp: 0,
        responsiveness: 0,
        empowerment: 0,
        agencyDeficit: 0,
        vPref: P.cruiseSpeed,
        worldErr: 0,
        freeEnergy: 0,
        maskGap: 0,
        piBms: P.piBms,
        eOut: P.eOut,
        piConformity: P.piConformity,
        igWeight: P.igWeight,
        g0: P.g0,
        ePref,
        sigmaSoc2: P.sigmaSoc2,
        piAuth: P.piAuth,
        piSelf: P.piSelf,
        c0: P.c0,
        vitality: N === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY,
        groupTag: null,
        overrides: {},
      }),
    );
  }

  applyPresetLayout(agents, P);
  return agents;
}

export function paintWorldFieldOnState(
  state: Level1cState,
  runtime: Level1cRuntime,
  wx: number,
  wy: number,
  bx: number,
  by: number,
  radius = 0.24,
  strength = 0.45,
): void {
  const fld = state.field;
  const r = Math.max(0.06, radius);
  const inv2r2 = 1 / (2 * r * r);
  const alphaMax = clamp(strength, 0.05, 0.95);
  const tx = clamp(bx, -1.15, 1.15);
  const ty = clamp(by, -1.15, 1.15);
  for (let g = 0; g < fld.cellCount; g++) {
    const dx = fld.cellX[g]! - wx;
    const dy = fld.cellY[g]! - wy;
    const w = Math.exp(-(dx * dx + dy * dy) * inv2r2) * alphaMax;
    if (w < 0.01) continue;
    fld.zx[g] = fld.zx[g]! + w * (tx - fld.zx[g]!);
    fld.zy[g] = fld.zy[g]! + w * (ty - fld.zy[g]!);
    fld.envX[g] = fld.envX[g]! + w * 0.5 * (tx - fld.envX[g]!);
    fld.envY[g] = fld.envY[g]! + w * 0.5 * (ty - fld.envY[g]!);
  }
  runtime.updateGeometryAndFieldState();
}

export function addAgentsToState(
  state: Level1cState,
  runtime: Level1cRuntime,
  specs: readonly Level1cSpawnAgentSpec[],
): number[] {
  if (specs.length === 0 || state.sparseMode || !state.channel || !state.ell || !runtime.nEll) {
    return [];
  }
  const prevN = state.agents.length;
  const available = Math.max(0, LEVEL1C_SPARSE_THRESHOLD - prevN);
  const toAdd = specs.slice(0, available);
  if (toAdd.length === 0) return [];

  const nextN = prevN + toAdd.length;
  const P = state.params;
  const oldCh = state.channel;
  const oldEll = state.ell;
  const addedIds: number[] = [];

  for (let k = 0; k < toAdd.length; k++) {
    const sp = toAdd[k]!;
    const id = prevN + k;
    const ov: Partial<Level1cAgentOverrides> = sp.overrides ? { ...sp.overrides } : {};
    const g0i = clamp(ov.g0 ?? P.g0, 0.04, 0.96);
    const q0 = clamp(sp.gateLogit ?? logit(g0i), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
    const gInit = sigmoid(q0);
    const sigma2 = clamp(sp.sigma2 ?? 0.24, 0.015, 0.9);
    const piSelf = ov.piSelf ?? P.piSelf;

    const agent = new Level1cAgent({
      id,
      x: sp.x,
      y: sp.y,
      vx: sp.vx ?? 0,
      vy: sp.vy ?? 0,
      bx: sp.bx,
      by: sp.by,
      b0x: sp.b0x ?? sp.bx,
      b0y: sp.b0y ?? sp.by,
      sx: sp.sx ?? sp.bx,
      sy: sp.sy ?? sp.by,
      sigma2,
      pinnedSigma2: null,
      gateLogit: q0,
      gate: gInit,
      geomExposure: 1.0,
      effExposure: gInit,
      actionAim: 1 / (1 + sigma2 / 0.3),
      totalBeliefPrec: piSelf + P.piWorld * gInit,
      authJacobian: 1.0,
      worldResp: 0,
      socialResp: 0,
      responsiveness: 0,
      empowerment: 0,
      agencyDeficit: 0,
      vPref: P.cruiseSpeed,
      worldErr: 0,
      freeEnergy: 0,
      maskGap: 0,
      piBms: ov.piBms ?? P.piBms,
      eOut: ov.eOut ?? P.eOut,
      piConformity: ov.piConformity ?? P.piConformity,
      igWeight: ov.igWeight ?? P.igWeight,
      g0: g0i,
      ePref: ov.ePref ?? P.ePref,
      sigmaSoc2: ov.sigmaSoc2 ?? P.sigmaSoc2,
      piAuth: ov.piAuth ?? P.piAuth,
      piSelf,
      c0: ov.c0 ?? P.c0,
      vitality: DEFAULT_INITIAL_VITALITY,
      groupTag: sp.groupTag ?? null,
      overrides: ov,
    });
    state.agents.push(agent);
    addedIds.push(id);
  }

  const nextChannel = new CouplingChannel({
    nAgents: nextN,
    senseRadius: P.senseRadius,
    priorLogitBias: PRIOR_LOGIT_BIAS,
    igWeight: P.igWeight,
    sigmaSoc2: P.sigmaSoc2,
    initialTrust: 0.5,
    commCut: P.commCut,
  });
  const nextEll = new Float64Array(nextN * nextN);
  const agents = state.agents;

  for (let i = 0; i < nextN; i++) {
    const a = agents[i]!;
    for (let j = 0; j < nextN; j++) {
      const nextIdx = i * nextN + j;
      if (i === j) {
        nextEll[nextIdx] = 0;
        nextChannel.weights[nextIdx] = 0;
        continue;
      }
      if (P.commCut) {
        nextEll[nextIdx] = -12;
        nextChannel.weights[nextIdx] = 0;
        continue;
      }
      if (i < prevN && j < prevN) {
        const oldIdx = i * prevN + j;
        nextEll[nextIdx] = oldEll[oldIdx]!;
        nextChannel.weights[nextIdx] = oldCh.weights[oldIdx]!;
        continue;
      }
      const b = agents[j]!;
      const K = nextChannel.spatialKernel(a.x - b.x, a.y - b.y);
      const errB = 0.5 * a.piBms * a.belief.distSqTo(b.speech);
      const ellPrior = infoGainPriorLogit(a, b);
      const ell0 = clamp(ellPrior + K * (a.c0 - errB), -5.5, 5.5);
      nextEll[nextIdx] = ell0;
      nextChannel.weights[nextIdx] = sigmoid(ell0);
    }
  }

  state.channel = nextChannel;
  state.ell = nextEll;
  state.posX = new Float64Array(nextN);
  state.posY = new Float64Array(nextN);
  state.sig2Arr = new Float64Array(nextN);
  state.agentRefX = new Float64Array(nextN);
  state.agentRefY = new Float64Array(nextN);
  state.agentRefBaseC = new Float64Array(nextN);

  runtime.resizeDenseBuffers(nextN);

  const expandedArena = Math.max(P.arenaRadius, recommendedArenaRadius(nextN, P.bodyRadius));
  state.params = { ...P, nAgents: nextN, arenaRadius: expandedArena };
  runtime.updateGeometryAndFieldState();
  return addedIds;
}

export function triggerDidacticEventOnState(
  state: Level1cState,
  runtime: Level1cRuntime,
  rng: () => number,
  setParamsInPlace: (patch: Partial<Level1cParams>) => void,
  kind: "wedge" | "expose_apex",
): { readonly focalId: number | null; readonly patchUpdated: boolean } {
  const agents = state.agents;
  const n = agents.length;
  if (n === 0) return { focalId: null, patchUpdated: false };

  if (kind === "wedge") {
    const binary = state.params.gBinary > 0.35;
    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      if (binary) {
        const sign = a.x >= 0 ? 1 : -1;
        a.belief.set(sign * 0.85, (rng() - 0.5) * 0.14);
      } else {
        const k = i % 3;
        const ang = (k * 2 * Math.PI) / 3 + 0.2;
        a.belief.set(Math.cos(ang) * 0.82, Math.sin(ang) * 0.82);
      }
      a.anchor.copy(a.belief);
      a.speech.copy(a.belief);
    }
    reinitTrustFromState(state);
    runtime.updateGeometryAndFieldState();
    return { focalId: null, patchUpdated: false };
  }

  let focalIdx = 0;
  let bestScore = -Infinity;
  const ch = state.channel;
  for (let i = 0; i < n; i++) {
    const a = agents[i]!;
    let inTrust = 0;
    if (ch && !state.params.commCut) {
      for (let j = 0; j < n; j++) {
        if (j !== i) inTrust += ch.weights[j * n + i]!;
      }
    }
    const score = inTrust / Math.max(1, n - 1) + 0.6 / Math.max(0.02, a.sigma2);
    if (score > bestScore) {
      bestScore = score;
      focalIdx = i;
    }
  }

  const focal = agents[focalIdx]!;
  focal.sigma2 = clamp(Math.max(focal.sigma2 + 0.18, 0.26), 0.015, 0.9);
  focal.gateLogit = clamp(Math.max(focal.gateLogit, 1.0), GATE_LOGIT_MIN, GATE_LOGIT_MAX);
  focal.gate = sigmoid(focal.gateLogit);
  const bLen = focal.belief.norm();
  const patchBx = bLen > 0.1 ? -(focal.bx / bLen) * 0.88 : -0.88;
  const patchBy = bLen > 0.1 ? -(focal.by / bLen) * 0.88 : 0.0;
  setParamsInPlace({
    patchActive: true,
    patchX: focal.x,
    patchY: focal.y,
    patchRadius: 0.22,
    patchStrength: 3.4,
    patchBx,
    patchBy,
  });
  return { focalId: focal.id, patchUpdated: true };
}

/**
 * Create coordinate accessors across ALL 10 coordinate groups (`bx, by, sx, sy, x, y, vx, vy, g, W`)
 * for exact finite-difference verification via `aif-ts` `verifyGradients()`.
 */
export function level1cAgentAccessors(
  state: Level1cState,
  agentIndex: number,
  includeTrust = true,
): CoordinateAccessor<Level1cState, Level1cAgentGrad>[] {
  const accessors: CoordinateAccessor<Level1cState, Level1cAgentGrad>[] = [
    { name: `a[${agentIndex}].bx`, get: (s) => s.agents[agentIndex]!.bx, set: (s, v) => { s.agents[agentIndex]!.bx = v; }, analyticGrad: (g) => g.dFdbx },
    { name: `a[${agentIndex}].by`, get: (s) => s.agents[agentIndex]!.by, set: (s, v) => { s.agents[agentIndex]!.by = v; }, analyticGrad: (g) => g.dFdby },
    { name: `a[${agentIndex}].sx`, get: (s) => s.agents[agentIndex]!.sx, set: (s, v) => { s.agents[agentIndex]!.sx = v; }, analyticGrad: (g) => g.dFdsx },
    { name: `a[${agentIndex}].sy`, get: (s) => s.agents[agentIndex]!.sy, set: (s, v) => { s.agents[agentIndex]!.sy = v; }, analyticGrad: (g) => g.dFdsy },
    { name: `a[${agentIndex}].x`, get: (s) => s.agents[agentIndex]!.x, set: (s, v) => { s.agents[agentIndex]!.x = v; }, analyticGrad: (g) => g.dFdx },
    { name: `a[${agentIndex}].y`, get: (s) => s.agents[agentIndex]!.y, set: (s, v) => { s.agents[agentIndex]!.y = v; }, analyticGrad: (g) => g.dFdy },
    { name: `a[${agentIndex}].vx`, get: (s) => s.agents[agentIndex]!.vx, set: (s, v) => { s.agents[agentIndex]!.vx = v; }, analyticGrad: (g) => g.dFdvx },
    { name: `a[${agentIndex}].vy`, get: (s) => s.agents[agentIndex]!.vy, set: (s, v) => { s.agents[agentIndex]!.vy = v; }, analyticGrad: (g) => g.dFdvy },
    { name: `a[${agentIndex}].g`, get: (s) => s.agents[agentIndex]!.gate, set: (s, v) => { s.agents[agentIndex]!.gate = v; }, analyticGrad: (g) => g.dFdg },
  ];

  if (includeTrust) {
    if (!state.sparseMode && state.channel) {
      const n = state.agents.length;
      for (let j = 0; j < n; j++) {
        if (j === agentIndex) continue;
        const peer = j;
        accessors.push({
          name: `W[${agentIndex},${peer}]`,
          get: (s) => s.channel!.weights[agentIndex * n + peer]!,
          set: (s, v) => { s.channel!.weights[agentIndex * n + peer] = v; },
          analyticGrad: (g) => g.dFdW[peer]!,
        });
      }
    } else if (state.sparseMode && state.sparseChannel) {
      const sp = state.sparseChannel;
      const base = agentIndex * sp.slotCapacity;
      for (let s = 0; s < sp.slotCapacity; s++) {
        const slotIdx = base + s;
        const peer = sp.slotPeer[slotIdx]!;
        if (peer === -1) continue;
        const localSlot = s;
        accessors.push({
          name: `W_slot[${agentIndex},${localSlot}->${peer}]`,
          get: (st) => st.sparseChannel!.slotW[slotIdx]!,
          set: (st, v) => { st.sparseChannel!.slotW[slotIdx] = v; },
          analyticGrad: (g) => g.dFdW[localSlot]!,
        });
      }
    }
  }

  return accessors;
}
