/**
 * State Construction & Parameter Synchronization Helpers for Spirit Realm Level 1c.
 *
 * Isolates dense (`N x N`) vs. sparse (`SpatialIndex2D` + `Wendland C2` + `SparseCouplingChannel`)
 * initialization and live parameter/override mutations from `level1cModel.ts`.
 *
 * Strictly zero imports from `../engine/*`.
 */

import { CouplingChannel } from "../../../../packages/aif-ts/src/dsl/blanket.js";
import { SpatialGridField } from "../../../../packages/aif-ts/src/dsl/field.js";
import { wendlandC2Kernel } from "../../../../packages/aif-ts/src/spatial/kernels.js";
import { SparseCouplingChannel } from "../../../../packages/aif-ts/src/spatial/sparseChannel.js";
import { SpatialIndex2D } from "../../../../packages/aif-ts/src/spatial/spatialHash.js";
import {
  createInitialResourceGrid,
  DEFAULT_INITIAL_VITALITY,
  recommendedResourceGridDim,
  SOLO_INITIAL_VITALITY,
} from "../level1cNeeds.js";
import {
  DEFAULT_LEVEL1C_PARAMS,
  LEVEL1C_DEFAULT_GRID_HALF,
  LEVEL1C_SPARSE_THRESHOLD,
  OCC_RAYS,
  PRIOR_LOGIT_BIAS,
  SPARSE_SLOT_CAPACITY,
  computeArenaBounds,
  type Level1cAgentOverrides,
  type Level1cParams,
  type Level1cState,
} from "./constants.js";
import type { Level1cRuntime } from "./integrators.js";
import { createInitialAgents, mulberry32 } from "./sandboxTools.js";
import { reinitTrustFromState } from "./topology.js";
import {
  level1cEnvBaselineAt,
  level1cLambdaAt,
  recommendedGridN,
  syncFieldTerrainAndEnv,
} from "./worldField.js";

const OVERRIDE_KEYS: ReadonlyArray<keyof Level1cAgentOverrides> = [
  "piBms",
  "c0",
  "eOut",
  "igWeight",
  "sigmaSoc2",
  "piConformity",
  "piAuth",
  "g0",
  "ePref",
  "piSelf",
];

/** Construct the initial `Level1cState` (field, dense/sparse topology, agents, resource sites). */
export function createLevel1cState(
  overrides: Partial<Level1cParams>,
  seed: number,
): { readonly state: Level1cState; readonly rng: () => number } {
  const normalizedOverrides: Partial<Level1cParams> =
    overrides.nAgents !== undefined && overrides.presetLayout === undefined
      ? { ...overrides, presetLayout: "default" }
      : overrides;
  const params: Level1cParams = {
    ...DEFAULT_LEVEL1C_PARAMS,
    ...normalizedOverrides,
  };

  const n = Math.max(1, Math.round(params.nAgents));
  const finalParams: Level1cParams = { ...params, nAgents: n };
  const sparseMode = n > LEVEL1C_SPARSE_THRESHOLD;

  const rng = mulberry32(seed);
  const rand = mulberry32(seed);
  const grainPhase1 = rand() * Math.PI * 2;
  const grainPhase2 = rand() * Math.PI * 2;
  const grainPhase3 = rand() * Math.PI * 2;

  const bounds = computeArenaBounds(finalParams.arenaRadius, finalParams.arenaAspect);
  const baseHalf =
    finalParams.arenaRadius <= 1.0
      ? LEVEL1C_DEFAULT_GRID_HALF
      : Math.max(LEVEL1C_DEFAULT_GRID_HALF, finalParams.arenaRadius * 1.12);
  const halfExtent = bounds.isRect
    ? Math.max(baseHalf, Math.max(finalParams.arenaRadius, bounds.maxHalf) * 1.1)
    : baseHalf;

  const stateRef: { current: Level1cState | null } = { current: null };

  const field = new SpatialGridField({
    id: "t1_mutable_world_field",
    gridN: recommendedGridN(finalParams.arenaRadius),
    halfExtent,
    worldRadius: finalParams.worldRadius,
    lambdaFn: (cx, cy) => level1cLambdaAt(stateRef.current?.params ?? finalParams, cx, cy),
    envBaselineFn: (cx, cy, t) => {
      const st = stateRef.current;
      return level1cEnvBaselineAt(
        st?.params ?? finalParams,
        cx,
        cy,
        t,
        st?.grainPhase1 ?? grainPhase1,
        st?.grainPhase2 ?? grainPhase2,
        st?.grainPhase3 ?? grainPhase3,
      );
    },
  });

  const channel = !sparseMode
    ? new CouplingChannel({
        nAgents: n,
        senseRadius: finalParams.senseRadius,
        priorLogitBias: PRIOR_LOGIT_BIAS,
        igWeight: finalParams.igWeight,
        sigmaSoc2: finalParams.sigmaSoc2,
        initialTrust: 0.5,
        commCut: finalParams.commCut,
      })
    : null;

  const rSocialCut = Math.max(0.24, finalParams.senseRadius * 2.2);
  const rOccCut = Math.max(0.32, finalParams.worldRadius * 2.2);
  const socialKernel = sparseMode ? wendlandC2Kernel(rSocialCut) : null;
  const occKernel = sparseMode ? wendlandC2Kernel(rOccCut) : null;
  const spatialIndex = sparseMode
    ? new SpatialIndex2D({
        cellSize: Math.max(rSocialCut, rOccCut),
        initialCapacity: n,
        halfExtent: Math.max(Math.max(finalParams.arenaRadius, bounds.maxHalf) * 1.2, 1.2),
      })
    : null;
  const sparseChannel = sparseMode
    ? new SparseCouplingChannel({
        nAgents: n,
        slotCapacity: SPARSE_SLOT_CAPACITY,
        cutoffRadius: rSocialCut,
        priorLogitBias: PRIOR_LOGIT_BIAS,
        igWeight: finalParams.igWeight,
        sigmaSoc2: finalParams.sigmaSoc2,
        commCut: finalParams.commCut,
        memoryMode: "spatial_lru",
      })
    : null;

  const state: Level1cState = {
    params: finalParams,
    agents: createInitialAgents(finalParams, rand),
    field,
    sparseMode,
    channel,
    ell: !sparseMode ? new Float64Array(n * n) : null,
    sparseChannel,
    spatialIndex,
    socialKernel,
    occKernel,
    posX: new Float64Array(n),
    posY: new Float64Array(n),
    sig2Arr: new Float64Array(n),
    agentRefX: new Float64Array(n),
    agentRefY: new Float64Array(n),
    agentRefBaseC: new Float64Array(n),
    tauRay: new Float64Array(OCC_RAYS),
    dTauRayDx: new Float64Array(OCC_RAYS),
    dTauRayDy: new Float64Array(OCC_RAYS),
    kernelOut: { k: 0, dKFactor: 0 },
    grainPhase1,
    grainPhase2,
    grainPhase3,
    resourceGrid: createInitialResourceGrid(
      finalParams.arenaRadius,
      42,
      finalParams.arenaAspect,
      recommendedResourceGridDim(n, finalParams.arenaRadius, finalParams.arenaAspect),
    ),
    time: 0,
    stepCount: 0,
  };
  stateRef.current = state;

  return { state, rng };
}

/** Toggle `commCut` counterfactual channel severing and reinitialize trust if restored. */
export function applyCommCut(state: Level1cState, runtime: Level1cRuntime, cut: boolean): void {
  const wasCut = state.params.commCut;
  state.params = { ...state.params, commCut: cut };
  if (state.channel) {
    state.channel.setCommCut(cut);
    if (!cut && wasCut) reinitTrustFromState(state);
  }
  if (state.sparseChannel) {
    state.sparseChannel.setCommCut(cut);
    if (!cut && wasCut) reinitTrustFromState(state);
  }
  runtime.updateGeometryAndFieldState();
}

/** Apply global parameter updates live without resetting agent coordinates or world field state. */
export function applyParamsInPlace(
  state: Level1cState,
  runtime: Level1cRuntime,
  patch: Partial<Level1cParams>,
): void {
  const prev = state.params;
  const next: Level1cParams = { ...prev, ...patch };
  state.params = next;

  for (const a of state.agents) {
    for (const k of OVERRIDE_KEYS) {
      if (patch[k] !== undefined && a.overrides[k] === undefined) {
        (a as unknown as Record<string, number>)[k] = next[k];
      }
    }
  }

  if (state.channel) {
    state.channel.senseRadius = next.senseRadius;
    state.channel.igWeight = next.igWeight;
    state.channel.sigmaSoc2 = next.sigmaSoc2;
  }
  if (state.sparseChannel) {
    const rSocialCut = Math.max(0.24, next.senseRadius * 2.2);
    const rOccCut = Math.max(0.32, next.worldRadius * 2.2);
    state.sparseChannel.cutoffRadius = rSocialCut;
    state.sparseChannel.igWeight = next.igWeight;
    state.sparseChannel.sigmaSoc2 = next.sigmaSoc2;
    if (
      patch.senseRadius !== undefined ||
      patch.worldRadius !== undefined ||
      patch.arenaRadius !== undefined ||
      patch.arenaAspect !== undefined
    ) {
      const nextBounds = computeArenaBounds(next.arenaRadius, next.arenaAspect);
      state.socialKernel = wendlandC2Kernel(rSocialCut);
      state.occKernel = wendlandC2Kernel(rOccCut);
      state.spatialIndex = new SpatialIndex2D({
        cellSize: Math.max(rSocialCut, rOccCut),
        initialCapacity: state.agents.length,
        halfExtent: Math.max(Math.max(next.arenaRadius, nextBounds.maxHalf) * 1.2, 1.2),
      });
    }
  }

  if (
    patch.terrainMode !== undefined ||
    patch.lambdaBase !== undefined ||
    patch.lambdaLow !== undefined ||
    patch.lambdaHigh !== undefined ||
    patch.arenaRadius !== undefined ||
    patch.envAmp !== undefined ||
    patch.envGrainMode !== undefined ||
    patch.envGrainAngle !== undefined
  ) {
    syncFieldTerrainAndEnv(state);
  }

  if (patch.commCut !== undefined && patch.commCut !== prev.commCut) {
    applyCommCut(state, runtime, patch.commCut);
    return;
  }

  if (
    patch.needsEnabled !== undefined &&
    Boolean(patch.needsEnabled) !== Boolean(prev.needsEnabled)
  ) {
    const initVit =
      state.agents.length === 1 ? SOLO_INITIAL_VITALITY : DEFAULT_INITIAL_VITALITY;
    for (const a of state.agents) {
      a.alive = true;
      a.vitality = initVit;
    }
    if (next.needsEnabled) {
      state.resourceGrid = createInitialResourceGrid(
        next.arenaRadius,
        42,
        next.arenaAspect,
        recommendedResourceGridDim(state.agents.length, next.arenaRadius, next.arenaAspect),
      );
    }
  } else if (next.needsEnabled) {
    const nextBounds = computeArenaBounds(next.arenaRadius, next.arenaAspect);
    const targetHalfExt = Math.max(next.arenaRadius, nextBounds.maxHalf) * 1.1;
    const curHalfExt = state.resourceGrid.halfExtent;
    const aspectOutgrew =
      patch.arenaAspect !== undefined &&
      (nextBounds.maxHalf > curHalfExt * 0.98 ||
        Math.abs(targetHalfExt - curHalfExt) > curHalfExt * 0.25);
    if (patch.arenaRadius !== undefined || aspectOutgrew) {
      state.resourceGrid = createInitialResourceGrid(
        next.arenaRadius,
        42,
        next.arenaAspect,
        recommendedResourceGridDim(state.agents.length, next.arenaRadius, next.arenaAspect),
      );
    }
  }

  runtime.updateGeometryAndFieldState();
}

/** Apply per-agent trait overrides on the selected agent IDs. */
export function applyAgentOverrides(
  state: Level1cState,
  runtime: Level1cRuntime,
  ids: readonly number[],
  patch: Partial<Record<keyof Level1cAgentOverrides, number | null>>,
): void {
  const P = state.params;
  for (const id of ids) {
    const a = state.agents[id];
    if (!a) continue;
    for (const k of OVERRIDE_KEYS) {
      if (!(k in patch)) continue;
      const val = patch[k];
      if (val === null || val === undefined) {
        delete a.overrides[k];
        (a as unknown as Record<string, number>)[k] = P[k];
      } else {
        a.overrides[k] = val;
        (a as unknown as Record<string, number>)[k] = val;
      }
    }
  }
  runtime.updateGeometryAndFieldState();
}

/** Clear all per-agent trait overrides back to the shared parameter values. */
export function resetAllAgentOverrides(state: Level1cState, runtime: Level1cRuntime): void {
  const P = state.params;
  for (const a of state.agents) {
    a.overrides = {};
    for (const k of OVERRIDE_KEYS) {
      (a as unknown as Record<string, number>)[k] = P[k];
    }
  }
  runtime.updateGeometryAndFieldState();
}
