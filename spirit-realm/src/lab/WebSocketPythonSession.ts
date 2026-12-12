/**
 * Tier-4 Local Binary-WebSocket Python + JAX Streaming Session Client (`WebSocketPythonSession`).
 *
 * Speaks the locked `aif-ts/runtime` binary `WorldFrameSoA` wire protocol (`AIF1`) and
 * JSON control/inspect protocol (`WsClientMessage` / `WsServerMessage`) to `python/src/aif/streaming/ws_server.py`.
 *
 * Strictly zero `../engine/*` imports. Accepts an optional injectable `WebSocketFactory`
 * for deterministic unit testing without a live socket.
 */

import type { EnergyBreakdown } from "../../../packages/aif-ts/src/dsl/energy.js";
import { decodeWorldFrameBinary } from "../../../packages/aif-ts/src/runtime/binaryFrame.js";
import type {
  ModelSpecMetadata,
  ProvenanceSummary,
  SessionTransportKind,
  SimulationSession,
  UiTermBreakdown,
  WorldFrame,
  WorldFrameSoA,
  WorldMetricSummary,
  WsClientMessage,
  WsServerMessage,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import {
  createWorldFrameSoA,
  summarizeWorldFrameSoA,
  worldFrameSoAToAgents,
  worldFrameSoAToEdges,
} from "../../../packages/aif-ts/src/runtime/session.js";
import type { GradientVerificationReport } from "../../../packages/aif-ts/src/workbench/verifyGradients.js";

export type WsConnectionStatus = "idle" | "connecting" | "connected" | "closed" | "error";

/** Minimal WebSocket surface shared by browser `WebSocket` and test doubles. */
export interface WebSocketLike {
  binaryType: string;
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { readonly data: unknown }) => void) | null;
  send(data: string | ArrayBuffer | ArrayBufferView): void;
  close(code?: number, reason?: string): void;
}

export type WebSocketFactory = (url: string) => WebSocketLike;

export interface WebSocketPythonSessionOptions {
  readonly wsUrl?: string;
  readonly autoConnect?: boolean;
  readonly webSocketFactory?: WebSocketFactory;
  readonly aosThreshold?: number;
  readonly onUpdate?: () => void;
}

const WS_OPEN = 1;

const DEFAULT_WS_SPEC: ModelSpecMetadata<Record<string, unknown>> = {
  id: "python_jax_field",
  label: "Tier-4 Local Python + JAX Field",
  levelBadge: "JAX·WS",
  mode: "realtime-vfe",
  defaults: {
    nAgents: 256,
    piWorld: 1.2,
    piBms: 3.0,
    piConformity: 2.2,
    sigmaSoc2: 0.8,
    etaW: 1.5,
    commCut: false,
  },
  parameters: [
    {
      key: "piWorld",
      kind: "number",
      label: "World Precision (Π_w)",
      group: "World",
      min: 0,
      max: 4,
      step: 0.05,
      provenance: "T0_PURE_AIF",
    },
    {
      key: "piBms",
      kind: "number",
      label: "Social BMS Precision",
      group: "Social",
      min: 0,
      max: 6,
      step: 0.1,
      provenance: "T0_PURE_AIF",
    },
    {
      key: "piConformity",
      kind: "number",
      label: "Speech Conformity (Π_c)",
      group: "Social",
      min: 0,
      max: 5,
      step: 0.1,
      provenance: "T0_PURE_AIF",
    },
    {
      key: "sigmaSoc2",
      kind: "number",
      label: "Epistemic Skepticism (σ_soc²)",
      group: "Social",
      min: 0.02,
      max: 3.0,
      step: 0.02,
      scale: "log",
      provenance: "T0_PURE_AIF",
    },
    {
      key: "etaW",
      kind: "number",
      label: "World Crafting Rate (η_w)",
      group: "World",
      min: 0,
      max: 4,
      step: 0.05,
      provenance: "T1_WORLD_PHYSICS",
    },
    {
      key: "commCut",
      kind: "boolean",
      label: "Cut Communication (commCut)",
      group: "Counterfactual",
      provenance: "T0_PURE_AIF",
    },
  ],
  presets: [],
};

const EMPTY_PROVENANCE: ProvenanceSummary = {
  modelId: "python_jax_field",
  modelLabel: "Tier-4 Local Python + JAX Field",
  terms: [],
  score: {
    counts: {
      T0_PURE_AIF: 0,
      T1_WORLD_PHYSICS: 0,
      T2_REGIME_PRIOR: 0,
      T3_GRAFT_DEBT: 0,
    },
    dofByTier: {
      T0_PURE_AIF: 0,
      T1_WORLD_PHYSICS: 0,
      T2_REGIME_PRIOR: 0,
      T3_GRAFT_DEBT: 0,
    },
    totalTerms: 0,
    totalDof: 0,
    graftDebtScore: 0,
    effectiveComplexity: 0,
    vfePurityRatio: 0,
    exactGradShare: 1,
    phenomenaCount: 0,
  },
  disabledTermIds: [],
  hasCommCut: true,
  commCutActive: false,
};

function defaultWebSocketFactory(url: string): WebSocketLike {
  if (typeof WebSocket === "undefined") {
    throw new Error("WebSocket is not available in this runtime.");
  }
  return new WebSocket(url) as unknown as WebSocketLike;
}

export class WebSocketPythonSession
  implements SimulationSession<Record<string, unknown>, WorldFrame>
{
  public readonly transport: SessionTransportKind = "ws-python-lab";
  public spec: ModelSpecMetadata<Record<string, unknown>> = DEFAULT_WS_SPEC;

  private wsUrl: string;
  private readonly wsFactory: WebSocketFactory;
  private readonly aosThreshold: number;
  private readonly listeners = new Set<() => void>();

  private ws: WebSocketLike | null = null;
  private status: WsConnectionStatus = "idle";
  private lastError: string | null = null;
  private paused = false;
  private commCutActive = false;
  private arenaRadius = 1.0;

  private params: Record<string, unknown> = { ...DEFAULT_WS_SPEC.defaults };
  private provenance: ProvenanceSummary = EMPTY_PROVENANCE;
  private latestBreakdown: UiTermBreakdown | null = null;
  private latestGradReport: GradientVerificationReport | null = null;
  private latestMetrics: WorldMetricSummary | null = null;
  private lastReplayExport: {
    readonly frameCount: number;
    readonly byteLength: number;
    readonly path?: string;
    readonly base64?: string;
  } | null = null;

  // Double-buffered SoA frame references: incoming frames swap into `pendingSoa` and
  // are latched cleanly on `step()` or immediately readable via `getFrame()`.
  private activeSoa: WorldFrameSoA = createWorldFrameSoA(0, { arenaRadius: 1.0 });
  private pendingSoa: WorldFrameSoA | null = null;
  private framesReceived = 0;
  private inspectedAgentId: number | null = 0;
  private readonly pendingOutbound: WsClientMessage[] = [];

  constructor(options: WebSocketPythonSessionOptions = {}) {
    this.wsUrl = options.wsUrl ?? "ws://127.0.0.1:8765/sim";
    this.wsFactory = options.webSocketFactory ?? defaultWebSocketFactory;
    this.aosThreshold = options.aosThreshold ?? 300;
    if (options.onUpdate) {
      this.listeners.add(options.onUpdate);
    }
    if (options.autoConnect ?? true) {
      this.connect();
    }
  }

  public get url(): string {
    return this.wsUrl;
  }

  public getStatus(): WsConnectionStatus {
    return this.status;
  }

  public getLastError(): string | null {
    return this.lastError;
  }

  public getFramesReceived(): number {
    return this.framesReceived;
  }

  public isPaused(): boolean {
    return this.paused;
  }

  public getLatestGradReport(): GradientVerificationReport | null {
    return this.latestGradReport;
  }

  public getLastReplayExport() {
    return this.lastReplayExport;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public connect(nextUrl?: string): void {
    if (nextUrl) {
      this.wsUrl = nextUrl;
    }
    this.disconnect();
    this.status = "connecting";
    this.lastError = null;
    this.emitUpdate();

    let socket: WebSocketLike;
    try {
      socket = this.wsFactory(this.wsUrl);
    } catch (err) {
      this.status = "error";
      this.lastError = err instanceof Error ? err.message : String(err);
      this.emitUpdate();
      return;
    }

    socket.binaryType = "arraybuffer";
    this.ws = socket;

    socket.onopen = () => {
      if (this.ws !== socket) return;
      this.status = "connected";
      this.lastError = null;
      this.sendMessage({ type: "hello" });
      while (this.pendingOutbound.length > 0) {
        const msg = this.pendingOutbound.shift()!;
        this.sendMessage(msg);
      }
      this.emitUpdate();
    };

    socket.onmessage = (ev) => {
      if (this.ws !== socket) return;
      this.handleIncomingData(ev.data);
    };

    socket.onerror = () => {
      if (this.ws !== socket) return;
      this.status = "error";
      this.lastError = `WebSocket connection error (${this.wsUrl})`;
      this.emitUpdate();
    };

    socket.onclose = () => {
      if (this.ws !== socket) return;
      if (this.status !== "error") {
        this.status = "closed";
      }
      this.emitUpdate();
    };
  }

  public disconnect(): void {
    const existing = this.ws;
    this.ws = null;
    if (existing) {
      existing.onopen = null;
      existing.onmessage = null;
      existing.onerror = null;
      existing.onclose = null;
      try {
        existing.close(1000, "client disconnect");
      } catch {
        // Ignore close errors on already-closed sockets
      }
    }
  }

  public dispose(): void {
    this.disconnect();
    this.listeners.clear();
  }

  public sendMessage(msg: WsClientMessage): void {
    if (this.ws && this.ws.readyState === WS_OPEN) {
      this.ws.send(JSON.stringify(msg));
    } else if (msg.type !== "hello") {
      this.pendingOutbound.push(msg);
      if (this.pendingOutbound.length > 32) {
        this.pendingOutbound.shift();
      }
    }
  }

  // -------------------------------------------------------------------------
  // SimulationSession Contract
  // -------------------------------------------------------------------------

  public getParams(): Readonly<Record<string, unknown>> {
    return this.params;
  }

  public setParams(patch: Partial<Record<string, unknown>>): void {
    this.params = { ...this.params, ...patch };
    if (typeof patch.commCut === "boolean") {
      this.commCutActive = patch.commCut;
    }
    this.sendMessage({ type: "setParams", params: patch });
    this.emitUpdate();
  }

  public applyPreset(presetId: string): void {
    const preset = this.spec.presets.find((p) => p.id === presetId);
    if (preset) {
      this.params = { ...this.params, ...preset.params };
    }
    this.sendMessage({ type: "applyPreset", presetId });
    this.emitUpdate();
  }

  public reset(seed?: number): void {
    this.sendMessage(seed !== undefined ? { type: "reset", seed } : { type: "reset" });
  }

  /**
   * Non-blocking pull of the latest arrived binary `WorldFrameSoA` frame so 60 FPS RAF
   * never stalls on network jitter.
   */
  public step(dt = 0): void {
    void dt;
    if (this.pendingSoa !== null) {
      this.activeSoa = this.pendingSoa;
      this.pendingSoa = null;
    }
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
    this.sendMessage({ type: paused ? "pause" : "resume" });
    this.emitUpdate();
  }

  public requestStep(steps = 1, dt?: number): void {
    this.sendMessage(
      dt !== undefined ? { type: "step", steps, dt } : { type: "step", steps },
    );
  }

  public setTermEnabled(termId: string, enabled: boolean): void {
    const disabled = new Set(this.provenance.disabledTermIds);
    if (enabled) {
      disabled.delete(termId);
    } else {
      disabled.add(termId);
    }
    this.provenance = {
      ...this.provenance,
      disabledTermIds: Array.from(disabled),
    };
    if (this.latestBreakdown) {
      this.latestBreakdown = {
        ...this.latestBreakdown,
        terms: this.latestBreakdown.terms.map((t) =>
          t.id === termId ? { ...t, enabled, energy: enabled ? t.energy : 0 } : t,
        ),
      };
    }
    this.sendMessage({ type: "setTermEnabled", termId, enabled });
    this.emitUpdate();
  }

  public setCommCut(cut: boolean): void {
    this.commCutActive = cut;
    this.params = { ...this.params, commCut: cut };
    this.provenance = { ...this.provenance, commCutActive: cut };
    this.sendMessage({ type: "setCommCut", cut });
    this.emitUpdate();
  }

  public requestInspectAgent(agentId: number | null): void {
    this.inspectedAgentId = agentId;
    this.sendMessage({ type: "inspectAgent", agentId });
  }

  public requestVerifyGradients(agentId?: number): void {
    this.sendMessage(
      agentId !== undefined
        ? { type: "verifyGradients", agentId }
        : { type: "verifyGradients" },
    );
  }

  public requestExportReplay(maxFrames?: number): void {
    this.sendMessage(
      maxFrames !== undefined
        ? { type: "exportReplay", maxFrames }
        : { type: "exportReplay" },
    );
  }

  public getProvenance(): ProvenanceSummary {
    return this.provenance;
  }

  public getEnergyBreakdown(): EnergyBreakdown {
    const bd = this.latestBreakdown;
    if (!bd) {
      return {
        total: 0,
        byTerm: {},
        byTier: {
          T0_PURE_AIF: 0,
          T1_WORLD_PHYSICS: 0,
          T2_REGIME_PRIOR: 0,
          T3_GRAFT_DEBT: 0,
        },
      };
    }
    const byTerm: Record<string, number> = {};
    for (const t of bd.terms) {
      byTerm[t.id] = t.enabled ? t.energy : 0;
    }
    return {
      total: bd.totalEnergy,
      byTerm,
      byTier: { ...bd.byTier },
    };
  }

  public getTermBreakdown(targetId: number | null = null): UiTermBreakdown {
    if (targetId !== this.inspectedAgentId) {
      this.requestInspectAgent(targetId);
    }
    if (this.latestBreakdown) {
      return this.latestBreakdown;
    }
    return {
      targetId,
      totalEnergy: 0,
      byTier: {
        T0_PURE_AIF: 0,
        T1_WORLD_PHYSICS: 0,
        T2_REGIME_PRIOR: 0,
        T3_GRAFT_DEBT: 0,
      },
      hasGraftDebt: false,
      terms: [],
    };
  }

  public getFrame(): WorldFrame {
    // Latch newest frame immediately if step() has not yet been called
    const soa = this.pendingSoa ?? this.activeSoa;
    const includeAoS = soa.count <= this.aosThreshold;
    const metrics = this.latestMetrics ?? summarizeWorldFrameSoA(soa, "python-ws");
    return {
      t: soa.t,
      frameId: soa.frameId,
      arenaRadius: soa.arenaRadius ?? this.arenaRadius,
      commCutActive: this.commCutActive,
      soa,
      agents: includeAoS ? worldFrameSoAToAgents(soa) : [],
      edges: includeAoS && !this.commCutActive ? worldFrameSoAToEdges(soa) : [],
      metrics,
    };
  }

  // -------------------------------------------------------------------------
  // Incoming Wire Handlers (Binary WorldFrameSoA + JSON Control/Inspect)
  // -------------------------------------------------------------------------

  private handleIncomingData(data: unknown): void {
    if (typeof data === "string") {
      this.handleJsonMessage(data);
      return;
    }
    if (data instanceof ArrayBuffer || ArrayBuffer.isView(data)) {
      this.handleBinaryFrame(data);
      return;
    }
    if (typeof Blob !== "undefined" && data instanceof Blob) {
      void data.arrayBuffer().then((buf) => {
        this.handleBinaryFrame(buf);
      });
    }
  }

  private handleBinaryFrame(payload: ArrayBuffer | ArrayBufferView): void {
    try {
      const decoded = decodeWorldFrameBinary(payload, {
        zeroCopy: true,
        arenaRadius: this.arenaRadius,
        commCutActive: this.commCutActive,
      });
      this.pendingSoa = decoded;
      this.framesReceived += 1;
      // Latch immediately for consumers calling getFrame() before next RAF step
      this.activeSoa = decoded;
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : String(err);
      this.emitUpdate();
    }
  }

  private handleJsonMessage(raw: string): void {
    let parsed: WsServerMessage;
    try {
      parsed = JSON.parse(raw) as WsServerMessage;
    } catch (err) {
      this.lastError = `Malformed WS JSON: ${err instanceof Error ? err.message : String(err)}`;
      this.emitUpdate();
      return;
    }

    switch (parsed.type) {
      case "hello":
        this.spec = parsed.spec;
        this.provenance = parsed.provenance;
        this.params = { ...parsed.params };
        this.paused = parsed.paused;
        this.commCutActive = parsed.commCutActive;
        if (parsed.arenaRadius !== undefined) {
          this.arenaRadius = parsed.arenaRadius;
        }
        this.emitUpdate();
        break;
      case "state":
        this.params = { ...parsed.params };
        this.provenance = parsed.provenance;
        this.paused = parsed.paused;
        this.commCutActive = parsed.commCutActive;
        if (parsed.arenaRadius !== undefined) {
          this.arenaRadius = parsed.arenaRadius;
        }
        if (parsed.metrics !== undefined) {
          this.latestMetrics = parsed.metrics;
        }
        this.emitUpdate();
        break;
      case "termBreakdown":
        this.latestBreakdown = parsed.breakdown;
        this.emitUpdate();
        break;
      case "gradientVerification":
        this.latestGradReport = parsed.report;
        this.emitUpdate();
        break;
      case "metrics":
        this.latestMetrics = parsed.metrics;
        this.emitUpdate();
        break;
      case "replayExported":
        this.lastReplayExport = {
          frameCount: parsed.frameCount,
          byteLength: parsed.byteLength,
          ...(parsed.path !== undefined ? { path: parsed.path } : {}),
          ...(parsed.base64 !== undefined ? { base64: parsed.base64 } : {}),
        };
        this.emitUpdate();
        break;
      case "error":
        this.lastError = parsed.code ? `[${parsed.code}] ${parsed.message}` : parsed.message;
        this.emitUpdate();
        break;
    }
  }

  private emitUpdate(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }
}
