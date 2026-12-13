/**
 * Transport-agnostic runtime contracts for Layer-1 -> Layer-2 -> Layer-3 boundaries
 * and binary/WebSocket frame streaming (`WorldFrameSoA`).
 *
 * Zero DOM, zero React, zero Node-only dependencies — runs identically in browsers,
 * Web Workers, and Node.js.
 */

import type {
  EnergyBreakdown,
  ProvenanceTermDescriptor,
  ProvenanceTier,
  TermBreakdownReport,
} from "../dsl/energy.js";
import type { FreeEnergyTrace, SimulationResult } from "../core/types.js";
import type { BehavioralProbe } from "../workbench/ablation.js";
import type { MilestoneScore } from "../workbench/ledger.js";
import type { GradientVerificationReport } from "../workbench/verifyGradients.js";

// ---------------------------------------------------------------------------
// Binary Wire Format Constants (Locked Byte-for-Byte Across TS & Python)
// ---------------------------------------------------------------------------

/** Little-endian uint32 magic for a single `WorldFrameSoA` binary frame ("AIF1"). */
export const AIF_FRAME_MAGIC = 0x41494631 as const;
/** Binary wire frame schema version. */
export const AIF_FRAME_VERSION = 1 as const;
/** Fixed binary frame header length in bytes (little-endian). */
export const AIF_FRAME_HEADER_BYTES = 32 as const;

/** Bitmask flags stored in uint16 `flags` header field (byte offset 6). */
export const AIF_FRAME_FLAG_HAS_GRID = 1 << 0; // 0x0001
export const AIF_FRAME_FLAG_HAS_EDGES = 1 << 1; // 0x0002
export const AIF_FRAME_FLAG_QUANTIZED_INT16 = 1 << 2; // 0x0004

/** Exact contiguous order of the 12 per-agent Float32 SoA channels (48 B/agent). */
export const AIF_AGENT_FIELD_NAMES = [
  "x",
  "y",
  "vx",
  "vy",
  "bx",
  "by",
  "sx",
  "sy",
  "sigma2",
  "empowerment",
  "maskGap",
  "gate",
] as const;

export type AgentSoAFieldName = (typeof AIF_AGENT_FIELD_NAMES)[number];
export const AIF_AGENT_FIELD_COUNT = 12 as const;

/** Exact contiguous order of the 4 SpatialGridField Float32 channels. */
export const AIF_GRID_CHANNEL_NAMES = ["zx", "zy", "lambda", "alpha"] as const;
export type GridChannelName = (typeof AIF_GRID_CHANNEL_NAMES)[number];
export const AIF_GRID_CHANNEL_COUNT = 4 as const;

/** Little-endian uint32 magic for a multi-frame `.bin` replay container ("AIFR"). */
export const AIF_REPLAY_MAGIC = 0x41494652 as const;
/** Binary replay container schema version. */
export const AIF_REPLAY_VERSION = 1 as const;
/** Fixed binary replay container header length in bytes (little-endian). */
export const AIF_REPLAY_HEADER_BYTES = 16 as const;

// ---------------------------------------------------------------------------
// Execution Mode & Transport Kind
// ---------------------------------------------------------------------------

export type ModelExecutionMode = "realtime-vfe" | "continuous-adem" | "discrete-mdp";

export type SessionTransportKind =
  | "in-browser-ts"
  | "in-browser-wasm"
  | "in-browser-webgpu"
  | "ws-python-lab"
  | "static-bin-replay";

export interface TransportSessionOptions {
  readonly transport: SessionTransportKind;
  /** Required only for `"ws-python-lab"` (e.g. `"ws://127.0.0.1:8765/sim"`). */
  readonly wsUrl?: string;
  /** Required only for `"static-bin-replay"`. */
  readonly replayUrl?: string;
}

// ---------------------------------------------------------------------------
// Declarative Parameter Schema & Presets
// ---------------------------------------------------------------------------

/** Declarative parameter descriptor rendered by Layer-3 SchemaSidebar (no UI math). */
export type ParameterField<TParams = Record<string, unknown>> =
  | {
      readonly key: keyof TParams & string;
      readonly kind: "number";
      readonly label: string;
      readonly group: string;
      readonly min: number;
      readonly max: number;
      readonly step: number;
      /** `"log"` lets SchemaSidebar render log-spaced precision/variance dials declaratively. */
      readonly scale?: "linear" | "log";
      readonly leftHint?: string;
      readonly rightHint?: string;
      readonly unit?: string;
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    }
  | {
      readonly key: keyof TParams & string;
      readonly kind: "boolean";
      readonly label: string;
      readonly group: string;
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    }
  | {
      readonly key: keyof TParams & string;
      readonly kind: "enum";
      readonly label: string;
      readonly group: string;
      readonly options: readonly { readonly value: string; readonly label: string }[];
      readonly description?: string;
      readonly provenance?: ProvenanceTier;
    };

export type ParameterSchema<TParams = Record<string, unknown>> = readonly ParameterField<TParams>[];

export interface PresetSpec<TParams = Record<string, unknown>> {
  readonly id: string;
  readonly label: string;
  readonly summary: string;
  readonly params: Partial<TParams>;
  readonly warmupSteps?: number;
  readonly glideDurationSec?: number;
}

// ---------------------------------------------------------------------------
// Live Provenance & Term Breakdown Inspection Contracts
// ---------------------------------------------------------------------------

/** Live provenance payload derived straight from `CompositeFreeEnergy.describeProvenance()`. */
export interface ProvenanceSummary {
  readonly modelId: string;
  readonly modelLabel: string;
  readonly terms: readonly ProvenanceTermDescriptor[];
  readonly score: MilestoneScore;
  readonly disabledTermIds: readonly string[];
  readonly hasCommCut: boolean;
  readonly commCutActive: boolean;
}

/** Normalized scalar/vector summary of one term for pure UI rendering (JSON-safe). */
export interface UiTermForceSummary {
  readonly id: string;
  readonly label: string;
  readonly equation: string;
  readonly equationLatex?: string;
  readonly equationMathML?: string;
  readonly equationWhereMathML?: readonly { readonly name: string; readonly mathml: string }[];
  readonly provenance: ProvenanceTier;
  readonly dof: number;
  readonly constants?: Readonly<Record<string, number>>;
  readonly exactGrad: boolean;
  readonly enabled: boolean;
  readonly energy: number;
  /** Optional 2D spatial/belief force arrows (`-grad F_k`) for WorldCanvas overlay. */
  readonly spatialForce?: readonly [number, number];
  readonly beliefForce?: readonly [number, number];
  readonly gradNorm?: number;
}

export interface UiTermBreakdown {
  readonly targetId: number | null;
  readonly totalEnergy: number;
  readonly byTier: Record<ProvenanceTier, number>;
  readonly hasGraftDebt: boolean;
  readonly terms: readonly UiTermForceSummary[];
}

// ---------------------------------------------------------------------------
// Visual Frame Contracts (`WorldFrameSoA`, `WorldFrame`, `BatchTraceFrame`)
// ---------------------------------------------------------------------------

/** Zero-copy Float32 SpatialGridField payload matching the binary wire layout. */
export interface WorldGridFieldSoA {
  readonly gridN: number;
  readonly halfExtent?: number;
  /** Sculpted world vector field `(zx, zy)` of length `gridN * gridN`. */
  readonly zx: Float32Array;
  readonly zy: Float32Array;
  /** Terrain stubbornness `lambda` of length `gridN * gridN`. */
  readonly lambda: Float32Array;
  /** Controllability `alpha` of length `gridN * gridN`. */
  readonly alpha: Float32Array;
}

/**
 * Zero-copy Struct-of-Arrays frame shared across Tier-1 TS, Tier-2 WASM,
 * Tier-3 WebGPU, Tier-4 Local Python Binary-WebSocket, and `.bin` replay.
 */
export interface WorldFrameSoA {
  readonly frameId: number;
  readonly t: number;
  readonly count: number;
  /** 12 contiguous Float32Array channels (48 B/agent uncompressed). */
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly bx: Float32Array;
  readonly by: Float32Array;
  readonly sx: Float32Array;
  readonly sy: Float32Array;
  readonly sigma2: Float32Array;
  readonly empowerment: Float32Array;
  readonly maskGap: Float32Array;
  readonly gate: Float32Array;
  /** Optional `SpatialGridField` Float32 texture channels (`gridN * gridN` each). */
  readonly grid?: WorldGridFieldSoA;
  /** Number of sparse top-K edges stored in `edgeSrc`, `edgeDst`, `edgeWeight`. */
  readonly edgeCount: number;
  readonly edgeSrc?: Uint32Array;
  readonly edgeDst?: Uint32Array;
  readonly edgeWeight?: Float32Array;
  /** Optional arena radius / commCut metadata populated by local or WS sessions. */
  readonly arenaRadius?: number;
  readonly commCutActive?: boolean;
}

/** Float64 grid layer used by classic Layer-2 adapters and Canvas 2D. */
export interface WorldGridLayer {
  readonly gridN: number;
  readonly halfExtent: number;
  readonly lambda: Float64Array;
  readonly zx: Float64Array;
  readonly zy: Float64Array;
  readonly envX: Float64Array;
  readonly envY: Float64Array;
  readonly alpha: Float64Array;
}

export interface WorldAgentNode {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  readonly bx: number;
  readonly by: number;
  readonly sx: number;
  readonly sy: number;
  readonly sigma2: number;
  readonly freeEnergy: number;
  readonly maskGap: number;
  readonly empowerment?: number;
  readonly gateOpenness?: number;
  readonly collectiveId?: number;
  readonly roleBadge?: string;
  readonly trail?: readonly { readonly x: number; readonly y: number }[];
}

export interface WorldEdge {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  readonly asymmetric?: boolean;
}

export interface WorldHull {
  readonly id: number;
  readonly label: string;
  readonly memberIds: readonly number[];
  readonly boundaryIds: readonly number[];
  readonly meanBx: number;
  readonly meanBy: number;
  readonly insulation: number;
  readonly turnoverRatio: number;
  readonly status: "forming" | "established" | "thriving" | "fading";
}

export interface WorldOverlayEntity {
  readonly id: string;
  readonly kind: "patch" | "beacon_reality" | "beacon_predator" | "influence" | "niche";
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly bx: number;
  readonly by: number;
  readonly draggable: boolean;
}

export interface WorldMetricSummary {
  readonly regimeLabel: string;
  readonly meanFreeEnergy: number;
  readonly beliefConsensus: number;
  readonly meanMaskGap: number;
  readonly meanTrust: number;
  readonly extra: Readonly<Record<string, number>>;
}

/** Unified 60fps visual frame passed from any Layer-2 or Transport session to `WorldCanvas`. */
export interface WorldFrame {
  readonly t: number;
  readonly frameId?: number;
  readonly arenaRadius: number;
  readonly commCutActive: boolean;
  /** Zero-copy typed-array SoA view for WebGL2 Instanced Rendering, Workers, WS & `.bin` replay. */
  readonly soa?: WorldFrameSoA;
  /** Optional AoS agent array for small-N Canvas 2D rendering or debugging. */
  readonly agents: readonly WorldAgentNode[];
  readonly edges: readonly WorldEdge[];
  readonly gridField?: WorldGridLayer;
  readonly hulls?: readonly WorldHull[];
  readonly overlays?: readonly WorldOverlayEntity[];
  readonly metrics: WorldMetricSummary;
}

/** Unified batch output for batch explorer charts wrapping `aif-ts` results. */
export interface BatchTraceFrame<TExtra = Record<string, unknown>> {
  readonly result: SimulationResult;
  readonly freeEnergy: FreeEnergyTrace;
  readonly elapsedMs: number;
  readonly provenance: ProvenanceSummary;
  readonly series: Readonly<Record<string, Float64Array>>;
  readonly extra: TExtra;
}

// ---------------------------------------------------------------------------
// Session & Model Specification Contracts
// ---------------------------------------------------------------------------

/** Semantic user interactions forwarded from Layer 3 without exposing engine methods. */
export type SessionInteraction =
  | {
      readonly kind: "drag_agent_pos";
      readonly agentId: number | null;
      readonly x?: number;
      readonly y?: number;
    }
  | {
      readonly kind: "drag_agent_belief";
      readonly agentId: number | null;
      readonly bx?: number;
      readonly by?: number;
      readonly pin?: boolean;
    }
  | {
      readonly kind: "move_overlay";
      readonly overlayId: string;
      readonly x: number;
      readonly y: number;
    }
  | {
      readonly kind: "agent_action";
      readonly agentIds: readonly number[];
      readonly action: string;
    }
  | {
      readonly kind: "trigger_event";
      readonly eventId: string;
      readonly targetId?: number;
    };

export interface ModelSpecMetadata<TParams = Record<string, unknown>> {
  readonly id: string;
  readonly label: string;
  readonly levelBadge: string;
  readonly mode: ModelExecutionMode;
  readonly defaults: Readonly<TParams>;
  readonly parameters: ParameterSchema<TParams>;
  readonly presets: readonly PresetSpec<TParams>[];
  readonly supportedActions?: readonly { readonly id: string; readonly label: string }[];
}

/**
 * Uniform Layer-2 / Transport -> Layer-3 session contract.
 * Layer-3 React components hold ONLY a `SimulationSession` — never an engine class.
 */
export interface SimulationSession<TParams = Record<string, unknown>, TFrame = WorldFrame> {
  readonly spec: ModelSpecMetadata<TParams>;
  readonly transport?: SessionTransportKind;

  getParams(): Readonly<TParams>;
  setParams(patch: Partial<TParams>): void;
  applyPreset(presetId: string): void;
  reset(seed?: number): void;

  /** Advance real-time VFE models by `dt` seconds, or pull latest streamed frame. */
  step(dt: number): void;
  /** Execute a full trajectory solve for batch ADEM / MDP models. */
  solveBatch?(): SimulationResult;

  /** Live scientific introspection & interactive causal interventions. */
  setTermEnabled(termId: string, enabled: boolean): void;
  setCommCut?(cut: boolean): void;
  getProvenance(): ProvenanceSummary;
  getEnergyBreakdown(targetId?: number | null): EnergyBreakdown;
  getRawTermBreakdown?<G = Float64Array>(targetId?: number | null): TermBreakdownReport<G>;
  getTermBreakdown(targetId?: number | null): UiTermBreakdown;
  verifyLiveGradients?(targetId?: number): GradientVerificationReport;

  /** Normalized visual output (reused buffers safe for 60fps imperative canvas/WebGL2 draw). */
  getFrame(): TFrame;
  interact?(cmd: SessionInteraction): void;
  dispose?(): void;
}

/** Layer-2 declarative model registration entry (consumable by both UI and CI tests). */
export interface ModelSpec<TParams, TState, TFrame = WorldFrame>
  extends ModelSpecMetadata<TParams> {
  createSession(initialParams?: Partial<TParams>, seed?: number): SimulationSession<TParams, TFrame>;
  readonly probes?: readonly BehavioralProbe[];
  readonly _stateType?: TState;
}

// ---------------------------------------------------------------------------
// Tier-4 WebSocket JSON Control & Inspection Protocol
// ---------------------------------------------------------------------------

/** Client -> Python Tier-4 WebSocket JSON control commands. */
export type WsClientMessage =
  | { readonly type: "hello" }
  | { readonly type: "setParams"; readonly params: Readonly<Record<string, unknown>> }
  | { readonly type: "applyPreset"; readonly presetId: string }
  | { readonly type: "setTermEnabled"; readonly termId: string; readonly enabled: boolean }
  | { readonly type: "setCommCut"; readonly cut: boolean }
  | { readonly type: "inspectAgent"; readonly agentId: number | null }
  | { readonly type: "verifyGradients"; readonly agentId?: number }
  | { readonly type: "pause" }
  | { readonly type: "resume" }
  | { readonly type: "step"; readonly steps?: number; readonly dt?: number }
  | { readonly type: "reset"; readonly seed?: number }
  | { readonly type: "exportReplay"; readonly maxFrames?: number };

/** Python Tier-4 -> Client WebSocket JSON status/inspection responses. */
export type WsServerMessage =
  | {
      readonly type: "hello";
      readonly spec: ModelSpecMetadata<Record<string, unknown>>;
      readonly provenance: ProvenanceSummary;
      readonly params: Readonly<Record<string, unknown>>;
      readonly paused: boolean;
      readonly commCutActive: boolean;
      readonly arenaRadius?: number;
    }
  | {
      readonly type: "state";
      readonly params: Readonly<Record<string, unknown>>;
      readonly provenance: ProvenanceSummary;
      readonly paused: boolean;
      readonly commCutActive: boolean;
      readonly arenaRadius?: number;
      readonly metrics?: WorldMetricSummary;
    }
  | {
      readonly type: "termBreakdown";
      readonly breakdown: UiTermBreakdown;
    }
  | {
      readonly type: "gradientVerification";
      readonly report: GradientVerificationReport;
    }
  | {
      readonly type: "metrics";
      readonly frameId: number;
      readonly t: number;
      readonly metrics: WorldMetricSummary;
    }
  | {
      readonly type: "replayExported";
      readonly frameCount: number;
      readonly byteLength: number;
      readonly path?: string;
      readonly base64?: string;
    }
  | {
      readonly type: "error";
      readonly message: string;
      readonly code?: string;
    };
