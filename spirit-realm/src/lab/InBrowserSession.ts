/**
 * Layer-2/3 In-Browser Simulation Session (`InBrowserSession`).
 *
 * Runs Spirit Realm **Level 1c** (`Level1cModel` built strictly on `packages/aif-ts/` —
 * `CompositeFreeEnergy`, `SpatialGridField`, `CouplingChannel`, and Tier-1 `SpatialIndex2D`
 * + `wendlandC2Kernel` + `SparseCouplingChannel` for `N > 120` crowds) to emit zero-copy
 * `WorldFrameSoA`, live `describeProvenance()` summaries, `evalTermBreakdown()` per-term
 * energy/force vectors, and on-demand central-FD gradient verification (`verifyGradients()`).
 *
 * Strictly ZERO imports from `../engine/*`.
 */

import type { EnergyBreakdown } from "../../../packages/aif-ts/src/dsl/energy.js";
import type {
  ModelSpecMetadata,
  ParameterSchema,
  PresetSpec,
  ProvenanceSummary,
  SessionTransportKind,
  SimulationSession,
  UiTermBreakdown,
  WorldFrame,
  WorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import { encodeBinaryReplayStream } from "../../../packages/aif-ts/src/runtime/replaySession.js";
import {
  buildProvenanceSummary,
  createWorldFrameSoA,
  summarizeWorldFrameSoA,
  toUiTermBreakdown,
  worldFrameSoAToAgents,
  worldFrameSoAToEdges,
  type MutableWorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/session.js";
import type { GradientVerificationReport } from "../../../packages/aif-ts/src/workbench/verifyGradients.js";
import {
  DEFAULT_LEVEL1C_PARAMS,
  LEVEL1C_MODEL_SPEC,
  LEVEL1C_PARAMETER_SCHEMA,
  LEVEL1C_PRESETS,
  LEVEL1C_VERIFIED_PHENOMENA,
  Level1cModel,
  recommendedArenaRadius,
  recommendedGridN,
  type Level1cAgentGrad,
  type Level1cParams,
} from "../models/level1cModel.js";

export type InBrowserLabParams = Level1cParams;

export const DEFAULT_IN_BROWSER_PARAMS: InBrowserLabParams = DEFAULT_LEVEL1C_PARAMS;
export const IN_BROWSER_PARAMETER_SCHEMA: ParameterSchema<InBrowserLabParams> =
  LEVEL1C_PARAMETER_SCHEMA;
export const IN_BROWSER_PRESETS: readonly PresetSpec<InBrowserLabParams>[] = LEVEL1C_PRESETS;
export const IN_BROWSER_MODEL_SPEC: ModelSpecMetadata<InBrowserLabParams> = LEVEL1C_MODEL_SPEC;

const MAX_EXTRACTED_EDGES = 6_000;
const EDGE_WEIGHT_THRESHOLD = 0.08;

function gradEuclideanNorm(g: Level1cAgentGrad): number {
  let s =
    g.dFdbx * g.dFdbx +
    g.dFdby * g.dFdby +
    g.dFdsx * g.dFdsx +
    g.dFdsy * g.dFdsy +
    g.dFdx * g.dFdx +
    g.dFdy * g.dFdy +
    g.dFdvx * g.dFdvx +
    g.dFdvy * g.dFdvy +
    g.dFdg * g.dFdg;
  for (let i = 0; i < g.dFdW.length; i++) {
    const w = g.dFdW[i]!;
    s += w * w;
  }
  return Math.sqrt(s);
}

function cloneSoAFrame(src: WorldFrameSoA): WorldFrameSoA {
  return {
    frameId: src.frameId,
    t: src.t,
    count: src.count,
    x: new Float32Array(src.x),
    y: new Float32Array(src.y),
    vx: new Float32Array(src.vx),
    vy: new Float32Array(src.vy),
    bx: new Float32Array(src.bx),
    by: new Float32Array(src.by),
    sx: new Float32Array(src.sx),
    sy: new Float32Array(src.sy),
    sigma2: new Float32Array(src.sigma2),
    empowerment: new Float32Array(src.empowerment),
    maskGap: new Float32Array(src.maskGap),
    gate: new Float32Array(src.gate),
    ...(src.grid
      ? {
          grid: {
            gridN: src.grid.gridN,
            ...(src.grid.halfExtent !== undefined ? { halfExtent: src.grid.halfExtent } : {}),
            zx: new Float32Array(src.grid.zx),
            zy: new Float32Array(src.grid.zy),
            lambda: new Float32Array(src.grid.lambda),
            alpha: new Float32Array(src.grid.alpha),
          },
        }
      : {}),
    edgeCount: src.edgeCount,
    ...(src.edgeSrc ? { edgeSrc: new Uint32Array(src.edgeSrc.subarray(0, src.edgeCount)) } : {}),
    ...(src.edgeDst ? { edgeDst: new Uint32Array(src.edgeDst.subarray(0, src.edgeCount)) } : {}),
    ...(src.edgeWeight
      ? { edgeWeight: new Float32Array(src.edgeWeight.subarray(0, src.edgeCount)) }
      : {}),
    ...(src.arenaRadius !== undefined ? { arenaRadius: src.arenaRadius } : {}),
    ...(src.commCutActive !== undefined ? { commCutActive: src.commCutActive } : {}),
  };
}

export interface InBrowserSessionOptions {
  readonly initialParams?: Partial<InBrowserLabParams>;
  readonly aosThreshold?: number;
  readonly seed?: number;
}

export class InBrowserSession implements SimulationSession<InBrowserLabParams, WorldFrame> {
  public readonly transport: SessionTransportKind = "in-browser-ts";
  public readonly spec: ModelSpecMetadata<InBrowserLabParams> = IN_BROWSER_MODEL_SPEC;

  private params: InBrowserLabParams;
  private model: Level1cModel;
  private soa: MutableWorldFrameSoA;
  private readonly disabledTerms = new Set<string>();
  private readonly aosThreshold: number;
  private seed: number;
  private frameId = 0;

  constructor(options: InBrowserSessionOptions = {}) {
    this.aosThreshold = options.aosThreshold ?? 300;
    this.seed = options.seed ?? 42;
    this.model = new Level1cModel(options.initialParams, this.seed);
    this.params = this.model.state.params;
    this.soa = this.allocateSoA(this.model.state.agents.length, this.model.state.field.gridN);
    this.syncSoAFromModel();
  }

  public getParams(): Readonly<InBrowserLabParams> {
    return this.params;
  }

  public setParams(patch: Partial<InBrowserLabParams>): void {
    const prevN = this.model.state.agents.length;
    const prevWorldRadius = this.params.worldRadius;
    const prevArenaRadius = this.params.arenaRadius;

    const nextN =
      patch.nAgents !== undefined ? Math.max(1, Math.round(patch.nAgents)) : prevN;
    const autoArena =
      patch.nAgents !== undefined && patch.arenaRadius === undefined
        ? recommendedArenaRadius(nextN, patch.bodyRadius ?? this.params.bodyRadius)
        : undefined;
    const normalizedPatch: Partial<InBrowserLabParams> = {
      ...patch,
      ...(patch.nAgents !== undefined ? { nAgents: nextN } : {}),
      ...(autoArena !== undefined ? { arenaRadius: autoArena } : {}),
      ...(patch.nAgents !== undefined && patch.presetLayout === undefined
        ? { presetLayout: "default" }
        : {}),
    };
    const nextArena = normalizedPatch.arenaRadius ?? prevArenaRadius;
    const arenaCrossedGridScale =
      recommendedGridN(nextArena) !== this.model.state.field.gridN ||
      (normalizedPatch.arenaRadius !== undefined &&
        ((prevArenaRadius <= 1.0 && nextArena > 1.0) ||
          (prevArenaRadius > 1.0 && nextArena <= 1.0) ||
          Math.abs(nextArena - prevArenaRadius) > 0.35));

    const needsRebuild =
      nextN !== prevN ||
      (patch.worldRadius !== undefined && patch.worldRadius !== prevWorldRadius) ||
      arenaCrossedGridScale;

    if (needsRebuild) {
      this.params = { ...this.params, ...normalizedPatch };
      this.rebuildModel();
      return;
    }

    this.model.setParamsInPlace(normalizedPatch);
    this.params = this.model.state.params;
    this.syncSoAFromModel();
  }

  public applyPreset(presetId: string): void {
    const preset = this.spec.presets.find((p) => p.id === presetId);
    if (!preset) return;
    this.params = { ...DEFAULT_IN_BROWSER_PARAMS, ...preset.params };
    this.rebuildModel();
  }

  public reset(seed?: number): void {
    if (seed !== undefined) {
      this.seed = seed;
    }
    this.rebuildModel();
  }

  public step(dt: number): void {
    const clampedDt = Math.max(0, Math.min(dt, 0.05));
    if (clampedDt <= 0) return;

    this.model.step(clampedDt);
    this.frameId += 1;
    this.syncSoAFromModel();
  }

  public setTermEnabled(termId: string, enabled: boolean): void {
    if (enabled) {
      this.disabledTerms.delete(termId);
    } else {
      this.disabledTerms.add(termId);
    }
    this.model.setTermEnabled(termId, enabled);
  }

  public setCommCut(cut: boolean): void {
    this.model.setCommCut(cut);
    this.params = this.model.state.params;
    this.syncSoAFromModel();
  }

  public getProvenance(): ProvenanceSummary {
    return buildProvenanceSummary(this.model.energy, {
      modelId: this.spec.id,
      modelLabel: this.spec.label,
      phase: "REDUCE",
      verifiedPhenomena: LEVEL1C_VERIFIED_PHENOMENA,
      hasCommCut: true,
      commCutActive: this.model.state.params.commCut,
    });
  }

  public getEnergyBreakdown(targetId: number | null = 0): EnergyBreakdown {
    return this.model.evalBreakdown(this.resolveAgentIndex(targetId));
  }

  public getTermBreakdown(targetId: number | null = 0): UiTermBreakdown {
    const idx = this.resolveAgentIndex(targetId);
    const report = this.model.evalTermBreakdown(idx);
    return toUiTermBreakdown(report, idx, {
      spatialForce: (g) => [-g.dFdx, -g.dFdy] as const,
      beliefForce: (g) => [-g.dFdbx, -g.dFdby] as const,
      gradNorm: gradEuclideanNorm,
    });
  }

  public verifyLiveGradients(targetId = 0): GradientVerificationReport {
    const idx = this.resolveAgentIndex(targetId);
    return this.model.verifyAgentGradients(idx, {
      eps: 1e-6,
      tol: 1e-6,
      checkPerTerm: true,
      includeTrust: true,
    });
  }

  public getFrame(): WorldFrame {
    const soa = this.soa;
    const includeAoS = soa.count <= this.aosThreshold;
    const commCutActive = this.model.state.params.commCut;
    const regimeTag = commCutActive
      ? "commCut (solo)"
      : soa.count > 300
        ? "WebGL2 crowd (Tier-1)"
        : this.model.state.sparseMode
          ? "Tier-1 sparse"
          : "Level 1c · aif-ts";
    const metrics = summarizeWorldFrameSoA(soa, regimeTag);

    return {
      t: soa.t,
      frameId: soa.frameId,
      arenaRadius: this.params.arenaRadius,
      commCutActive,
      soa,
      agents: includeAoS ? worldFrameSoAToAgents(soa) : [],
      edges: includeAoS && !commCutActive ? worldFrameSoAToEdges(soa) : [],
      metrics,
    };
  }

  /**
   * Capture `frameCount` consecutive frames into a locked `AIFR` `.bin` replay buffer
   * playable by `BinaryReplaySession` (zero backend required).
   */
  public recordReplayBuffer(frameCount = 40, dt = 0.03): ArrayBuffer {
    const snapshotFrames: WorldFrameSoA[] = [];
    for (let f = 0; f < frameCount; f++) {
      this.step(dt);
      snapshotFrames.push(cloneSoAFrame(this.soa));
    }
    return encodeBinaryReplayStream(snapshotFrames, {
      modelId: this.spec.id,
      label: `${this.spec.label} (Recorded Replay)`,
      arenaRadius: this.params.arenaRadius,
      gridHalfExtent: this.model.state.field.halfExtent,
      fps: 30,
      commCutActive: this.model.state.params.commCut,
      params: this.params as unknown as Record<string, unknown>,
      provenance: this.getProvenance(),
    });
  }

  // -------------------------------------------------------------------------
  // Internals: SoA Buffer Allocation & Zero-Copy Synchronization
  // -------------------------------------------------------------------------

  private resolveAgentIndex(targetId: number | null): number {
    const n = this.model.state.agents.length;
    if (n === 0) return 0;
    if (targetId === null || targetId < 0 || targetId >= n) return 0;
    return targetId;
  }

  private allocateSoA(n: number, gridN: number): MutableWorldFrameSoA {
    return createWorldFrameSoA(n, {
      frameId: this.frameId,
      t: 0,
      gridN,
      gridHalfExtent: this.model.state.field.halfExtent,
      edgeCapacity: MAX_EXTRACTED_EDGES,
      arenaRadius: this.params.arenaRadius,
      commCutActive: this.params.commCut,
    });
  }

  private rebuildModel(): void {
    this.model = new Level1cModel(this.params, this.seed, this.disabledTerms);
    this.params = this.model.state.params;
    this.frameId = 0;
    this.soa = this.allocateSoA(this.model.state.agents.length, this.model.state.field.gridN);
    this.syncSoAFromModel();
  }

  private syncSoAFromModel(): void {
    const st = this.model.state;
    const { agents, field, time } = st;
    const n = agents.length;
    const soa = this.soa;

    soa.frameId = this.frameId;
    soa.t = time;
    soa.arenaRadius = st.params.arenaRadius;
    soa.commCutActive = st.params.commCut;

    for (let i = 0; i < n; i++) {
      const a = agents[i]!;
      soa.x[i] = a.x;
      soa.y[i] = a.y;
      soa.vx[i] = a.vx;
      soa.vy[i] = a.vy;
      soa.bx[i] = a.bx;
      soa.by[i] = a.by;
      soa.sx[i] = a.sx;
      soa.sy[i] = a.sy;
      soa.sigma2[i] = a.sigma2;
      soa.empowerment[i] = a.empowerment;
      soa.maskGap[i] = a.maskGap;
      soa.gate[i] = a.gate;
    }

    // Sync SpatialGridField into Float32 texture channels
    if (soa.grid) {
      const cells = field.cellCount;
      for (let g = 0; g < cells; g++) {
        const lam = field.lambda[g]!;
        const cg = field.gridC[g]!;
        soa.grid.zx[g] = field.zx[g]!;
        soa.grid.zy[g] = field.zy[g]!;
        soa.grid.lambda[g] = lam;
        soa.grid.alpha[g] = cg / (lam + cg + 1e-12);
      }
    }

    // Extract active Markov-blanket trust edges cleanly (zero under commCut)
    const edgeSrc = soa.edgeSrc;
    const edgeDst = soa.edgeDst;
    const edgeWeight = soa.edgeWeight;
    const maxEdges = edgeSrc ? edgeSrc.length : 0;
    let edgeCount = 0;

    if (!st.params.commCut && edgeSrc && edgeDst && edgeWeight && maxEdges > 0) {
      if (!st.sparseMode && st.channel) {
        const ch = st.channel;
        for (let i = 0; i < n && edgeCount < maxEdges; i++) {
          const ai = agents[i]!;
          const rowOff = i * n;
          for (let j = 0; j < n; j++) {
            if (j === i) continue;
            const w = ch.weights[rowOff + j]!;
            if (w < EDGE_WEIGHT_THRESHOLD) continue;
            const aj = agents[j]!;
            const k = ch.spatialKernel(ai.x - aj.x, ai.y - aj.y);
            const kw = w * k;
            if (kw >= EDGE_WEIGHT_THRESHOLD) {
              edgeSrc[edgeCount] = i;
              edgeDst[edgeCount] = j;
              edgeWeight[edgeCount] = kw;
              edgeCount += 1;
              if (edgeCount >= maxEdges) break;
            }
          }
        }
      } else if (st.sparseMode && st.sparseChannel && st.socialKernel) {
        const sp = st.sparseChannel;
        const kernel = st.socialKernel;
        const rCut2 = kernel.cutoffRadius2;
        const cap = sp.slotCapacity;
        const peers = sp.slotPeer;
        const weights = sp.slotW;
        for (let i = 0; i < n && edgeCount < maxEdges; i++) {
          const ai = agents[i]!;
          const base = i * cap;
          for (let s = 0; s < cap; s++) {
            const slotIdx = base + s;
            const j = peers[slotIdx]!;
            if (j === -1) continue;
            const w = weights[slotIdx]!;
            if (w < EDGE_WEIGHT_THRESHOLD) continue;
            const aj = agents[j]!;
            const dx = ai.x - aj.x;
            const dy = ai.y - aj.y;
            const d2 = dx * dx + dy * dy;
            if (d2 >= rCut2) continue;
            const kw = w * kernel.eval(d2);
            if (kw >= EDGE_WEIGHT_THRESHOLD) {
              edgeSrc[edgeCount] = i;
              edgeDst[edgeCount] = j;
              edgeWeight[edgeCount] = kw;
              edgeCount += 1;
              if (edgeCount >= maxEdges) break;
            }
          }
        }
      }
    }

    soa.edgeCount = edgeCount;
  }
}
