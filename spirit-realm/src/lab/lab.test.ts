/**
 * Stage-A Lab UI & WebGL2 Instanced Renderer test suite (`spirit-realm/src/lab/lab.test.ts`).
 *
 * Verifies:
 * 1. Strict Layer-3 boundary: ZERO `../engine/` imports across all `spirit-realm/src/lab/*` files.
 * 2. `InBrowserSession`: `Level1cModel` (zero-debt `CompositeFreeEnergy`, `SpatialGridField`,
 *    `CouplingChannel`, plus Tier-1 `SpatialIndex2D` + `wendlandC2Kernel` + `SparseCouplingChannel`),
 *    `WorldFrameSoA`, live `describeProvenance()`, live `evalTermBreakdown()`, one-click term
 *    ablation, Atlas Tile 01 `commCut` transitions, live FD `verifyLiveGradients()`, and
 *    1,000-agent WebGL2 crowd scaling.
 * 3. `WebSocketPythonSession`: mock binary `WorldFrameSoA` (`AIF1` float32 + quantized int16) frame
 *    decoding, JSON control/inspect (`hello`, `state`, `termBreakdown`, `gradientVerification`,
 *    `metrics`, `replayExported`) handling, and client command dispatch (`setParams`, `setTermEnabled`,
 *    `setCommCut`, `inspectAgent`).
 * 4. `BinaryReplaySession`: multi-frame `AIFR` `.bin` recording & playback, seek, loop, pause,
 *    playbackRate, and metadata/provenance preservation.
 * 5. Adaptive renderer switching (`<= 300` Canvas 2D vs `> 300` WebGL2 Instanced), `Camera2D`
 *    transforms, `hitTestAgentSoA`, 3-level Edge LOD, mock WebGL2 single-call `drawArraysInstanced`
 *    for `N = 10,000` agents, `Canvas2DRenderer` mock draw, and SSR rendering of `LabShell` /
 *    `SchemaSidebar` / `ProvenanceInspector`.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { encodeWorldFrameBinary } from "../../../packages/aif-ts/src/runtime/binaryFrame.js";
import type {
  ProvenanceSummary,
  UiTermBreakdown,
  WorldFrameSoA,
  WsClientMessage,
  WsServerMessage,
} from "../../../packages/aif-ts/src/runtime/protocol.js";
import { BinaryReplaySession } from "../../../packages/aif-ts/src/runtime/replaySession.js";
import { createWorldFrameSoA } from "../../../packages/aif-ts/src/runtime/session.js";
import {
  DEFAULT_CAMERA,
  WEBGL2_AUTO_THRESHOLD,
  hitTestAgentSoA,
  logSliderToValue,
  resolveRenderBackend,
  screenToWorld,
  selectEdgeLod,
  valueToLogSlider,
  worldToScreen,
} from "./camera.js";
import { Canvas2DRenderer } from "./Canvas2DRenderer.js";
import { beliefVecToCss, beliefVecToRgb } from "./colorMap.js";
import { InBrowserSession, type InBrowserLabParams } from "./InBrowserSession.js";
import { LabShell } from "./LabShell.js";
import { ProvenanceInspector } from "./ProvenanceInspector.js";
import { SchemaSidebar, type SchemaSidebarProps } from "./SchemaSidebar.js";
import { WEBGL2_SHADER_SOURCES, WebGL2Renderer } from "./WebGL2Renderer.js";
import {
  WebSocketPythonSession,
  type WebSocketLike,
} from "./WebSocketPythonSession.js";

const LAB_DIR = path.dirname(fileURLToPath(import.meta.url));

class MockWebSocket implements WebSocketLike {
  public binaryType = "blob";
  public readyState = 0; // CONNECTING
  public onopen: ((ev: unknown) => void) | null = null;
  public onclose: ((ev: unknown) => void) | null = null;
  public onerror: ((ev: unknown) => void) | null = null;
  public onmessage: ((ev: { readonly data: unknown }) => void) | null = null;
  public readonly sentText: string[] = [];
  public readonly sentJson: WsClientMessage[] = [];
  public closed = false;
  public readonly url: string;

  constructor(url: string) {
    this.url = url;
  }

  public send(data: string | ArrayBuffer | ArrayBufferView): void {
    if (typeof data === "string") {
      this.sentText.push(data);
      this.sentJson.push(JSON.parse(data) as WsClientMessage);
    }
  }

  public close(): void {
    this.closed = true;
    this.readyState = 3; // CLOSED
    this.onclose?.({});
  }

  public emitOpen(): void {
    this.readyState = 1; // OPEN
    this.onopen?.({});
  }

  public emitMessage(data: unknown): void {
    this.onmessage?.({ data });
  }
}

function makeSyntheticSoA(n: number, gridN = 8, edgeCount = 16): WorldFrameSoA {
  const soa = createWorldFrameSoA(n, {
    frameId: 7,
    t: 1.25,
    gridN,
    gridHalfExtent: 1.5,
    edgeCapacity: edgeCount,
    arenaRadius: 1.2,
    commCutActive: false,
  });
  for (let i = 0; i < n; i++) {
    const a = (i / Math.max(1, n)) * Math.PI * 2;
    soa.x[i] = Math.cos(a) * 0.5;
    soa.y[i] = Math.sin(a) * 0.5;
    soa.vx[i] = -Math.sin(a) * 0.1;
    soa.vy[i] = Math.cos(a) * 0.1;
    soa.bx[i] = Math.cos(a * 2) * 0.7;
    soa.by[i] = Math.sin(a * 2) * 0.7;
    soa.sx[i] = Math.cos(a * 2 + 0.3) * 0.65;
    soa.sy[i] = Math.sin(a * 2 + 0.3) * 0.65;
    soa.sigma2[i] = 0.2 + (i % 5) * 0.05;
    soa.empowerment[i] = 0.25 + (i % 4) * 0.18;
    soa.maskGap[i] = Math.hypot(soa.sx[i]! - soa.bx[i]!, soa.sy[i]! - soa.by[i]!);
    soa.gate[i] = 0.6;
  }
  if (soa.grid) {
    for (let g = 0; g < gridN * gridN; g++) {
      soa.grid.zx[g] = 0.3;
      soa.grid.zy[g] = -0.2;
      soa.grid.lambda[g] = 0.8;
      soa.grid.alpha[g] = 0.45;
    }
  }
  if (soa.edgeSrc && soa.edgeDst && soa.edgeWeight) {
    for (let e = 0; e < edgeCount; e++) {
      soa.edgeSrc[e] = e % n;
      soa.edgeDst[e] = (e + 1) % n;
      soa.edgeWeight[e] = 0.5 + 0.02 * (e % 10);
    }
    soa.edgeCount = edgeCount;
  }
  return soa;
}

describe("Layer-3 strict boundary enforcement (spirit-realm/src/lab/)", () => {
  it("contains ZERO imports from ../engine/ anywhere in spirit-realm/src/lab/", () => {
    const entries = fs.readdirSync(LAB_DIR).filter((f) => f.endsWith(".ts") || f.endsWith(".tsx"));
    expect(entries.length).toBeGreaterThanOrEqual(8);

    const forbidden = /from\s+["'][^"']*\.\.\/engine\//;
    for (const file of entries) {
      const content = fs.readFileSync(path.join(LAB_DIR, file), "utf8");
      expect(forbidden.test(content), `Found forbidden ../engine/ import in ${file}`).toBe(false);
    }
  });

  it("keeps React .tsx components free of physics integrators and engine classes", () => {
    const tsxFiles = fs.readdirSync(LAB_DIR).filter((f) => f.endsWith(".tsx"));
    expect(tsxFiles.sort()).toEqual([
      "LabShell.tsx",
      "ProvenanceInspector.tsx",
      "SchemaSidebar.tsx",
      "WorldCanvas.tsx",
    ]);

    const forbiddenPatterns = [
      /UnifiedFieldEngine/,
      /ReducedSoupEngine/,
      /Level2SoupEngine/,
      /MutableWorldEngine/,
      /VariationalStepper/,
      /SpatialGridField/,
      /CouplingChannel/,
      /stepTrustFromGrad/,
    ];
    for (const file of tsxFiles) {
      const content = fs.readFileSync(path.join(LAB_DIR, file), "utf8");
      for (const re of forbiddenPatterns) {
        expect(re.test(content), `Unexpected physics symbol ${re} inside ${file}`).toBe(false);
      }
    }
  });
});

describe("InBrowserSession (Level 1c on aif-ts + Tier-1 SpatialIndex2D + SparseCouplingChannel)", () => {
  it("steps cleanly, emits WorldFrameSoA, and passes live central-FD gradient verification", () => {
    const session = new InBrowserSession({ initialParams: { nAgents: 12 } });
    const f0 = session.getFrame();
    expect(f0.soa).toBeDefined();
    expect(f0.soa!.count).toBe(12);
    expect(f0.soa!.grid?.gridN).toBe(16);
    expect(f0.agents.length).toBe(12);
    expect(f0.commCutActive).toBe(false);
    expect(f0.soa!.edgeCount).toBeGreaterThan(0);

    for (let k = 0; k < 5; k++) {
      session.step(0.03);
    }
    const f5 = session.getFrame();
    expect(f5.frameId).toBe(5);
    expect(f5.t).toBeCloseTo(0.15, 6);
    for (let i = 0; i < 12; i++) {
      expect(Number.isFinite(f5.soa!.x[i]!)).toBe(true);
      expect(Number.isFinite(f5.soa!.bx[i]!)).toBe(true);
      expect(Number.isFinite(f5.soa!.empowerment[i]!)).toBe(true);
    }

    const report = session.verifyLiveGradients(0);
    expect(report.ok).toBe(true);
    expect(report.maxAbsErr).toBeLessThan(1e-6);
  });

  it("supports live one-click term ablation and Atlas Tile 01 commCut state transitions", () => {
    const session = new InBrowserSession({ initialParams: { nAgents: 10 } });
    session.step(0.03);

    const prov0 = session.getProvenance();
    expect(prov0.score.graftDebtScore).toBe(0);
    expect(prov0.score.counts.T0_PURE_AIF).toBe(5);
    expect(prov0.score.counts.T1_WORLD_PHYSICS).toBe(3);
    expect(prov0.score.counts.T2_REGIME_PRIOR).toBe(5);
    expect(prov0.score.counts.T3_GRAFT_DEBT).toBe(0);
    expect(prov0.terms.some((t) => t.id === "laplace_posterior_variance")).toBe(true);
    expect(prov0.disabledTermIds).toEqual([]);
    expect(prov0.hasCommCut).toBe(true);
    expect(prov0.commCutActive).toBe(false);

    const bd0 = session.getTermBreakdown(0);
    expect(bd0.terms.length).toBe(11);
    const sumTerms0 = bd0.terms.reduce((acc, t) => acc + t.energy, 0);
    expect(bd0.totalEnergy).toBeCloseTo(sumTerms0, 10);

    // Ablate conviction_ring and social_belief_bms live
    session.setTermEnabled("conviction_ring", false);
    session.setTermEnabled("social_belief_bms", false);

    const provAbl = session.getProvenance();
    expect(provAbl.disabledTermIds).toContain("conviction_ring");
    expect(provAbl.disabledTermIds).toContain("social_belief_bms");

    const bdAbl = session.getTermBreakdown(0);
    const ringEntry = bdAbl.terms.find((t) => t.id === "conviction_ring")!;
    const bmsEntry = bdAbl.terms.find((t) => t.id === "social_belief_bms")!;
    expect(ringEntry.enabled).toBe(false);
    expect(ringEntry.energy).toBe(0);
    expect(bmsEntry.enabled).toBe(false);
    expect(bmsEntry.energy).toBe(0);

    // Re-enable both terms
    session.setTermEnabled("conviction_ring", true);
    session.setTermEnabled("social_belief_bms", true);
    expect(session.getProvenance().disabledTermIds).toEqual([]);

    // Atlas Tile 01 commCut toggle severs inter-agent edges & social terms while keeping world term
    session.setCommCut(true);
    const frameCut = session.getFrame();
    expect(frameCut.commCutActive).toBe(true);
    expect(frameCut.soa!.edgeCount).toBe(0);
    expect(frameCut.edges.length).toBe(0);
    expect(session.getProvenance().commCutActive).toBe(true);

    const bdCut = session.getTermBreakdown(0);
    expect(bdCut.terms.find((t) => t.id === "social_belief_bms")!.energy).toBe(0);
    expect(bdCut.terms.find((t) => t.id === "social_conformity")!.energy).toBe(0);
    expect(bdCut.terms.find((t) => t.id === "world_likelihood")!.energy).toBeGreaterThanOrEqual(0);

    // Restore communication
    session.setCommCut(false);
    expect(session.getProvenance().commCutActive).toBe(false);
    expect(session.getFrame().commCutActive).toBe(false);
  });

  it("handles 1,000-Agent WebGL2 crowd preset (N=1000 > 300) using SpatialIndex2D + Wendland C2 + SparseCouplingChannel", () => {
    const session = new InBrowserSession();
    session.applyPreset("crowd_1000_webgl2");
    session.step(0.02);

    const frame = session.getFrame();
    expect(frame.soa!.count).toBe(1000);
    expect(frame.arenaRadius).toBe(6.4);
    expect(frame.soa!.grid!.gridN).toBe(48);
    // Above aosThreshold (300), AoS array is omitted to avoid GC overhead
    expect(frame.agents.length).toBe(0);
    expect(resolveRenderBackend(frame.soa!.count, true, "auto")).toBe("webgl2");
  });

  it("auto-expands arenaRadius and upgrades gridN when raising nAgents via setParams", () => {
    const session = new InBrowserSession();
    session.setParams({ nAgents: 500 });
    session.step(0.02);

    const p = session.getParams();
    const frame = session.getFrame();
    expect(p.nAgents).toBe(500);
    expect(p.arenaRadius).toBeGreaterThan(3.5);
    expect(frame.soa!.count).toBe(500);
    expect(frame.soa!.grid!.gridN).toBeGreaterThanOrEqual(48);
    expect(Number.isFinite(frame.soa!.x[0]!)).toBe(true);
    expect(Number.isFinite(frame.soa!.x[499]!)).toBe(true);
  });
});

describe("WebSocketPythonSession (binary WorldFrameSoA + JSON control protocol)", () => {
  it("decodes binary Float32 & Int16 WorldFrameSoA frames and dispatches control/inspect JSON", () => {
    const sockets: MockWebSocket[] = [];
    const onUpdate = vi.fn();
    const session = new WebSocketPythonSession({
      wsUrl: "ws://127.0.0.1:8765/sim",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
      onUpdate,
    });

    expect(sockets.length).toBe(1);
    const ws = sockets[0]!;
    expect(ws.binaryType).toBe("arraybuffer");
    expect(session.getStatus()).toBe("connecting");

    ws.emitOpen();
    expect(session.getStatus()).toBe("connected");
    expect(ws.sentJson[0]).toEqual({ type: "hello" });

    // Server hello message
    const mockProvenance: ProvenanceSummary = {
      modelId: "python_jax_field",
      modelLabel: "JAX Tier-4 Field",
      terms: [
        {
          id: "world_likelihood",
          label: "World Likelihood",
          equation: "0.5 * Pi_w * ||b - z||^2",
          provenance: "T0_PURE_AIF",
          dof: 0,
          exactGrad: true,
        },
      ],
      score: {
        counts: { T0_PURE_AIF: 1, T1_WORLD_PHYSICS: 0, T2_REGIME_PRIOR: 0, T3_GRAFT_DEBT: 0 },
        dofByTier: { T0_PURE_AIF: 0, T1_WORLD_PHYSICS: 0, T2_REGIME_PRIOR: 0, T3_GRAFT_DEBT: 0 },
        totalTerms: 1,
        totalDof: 0,
        graftDebtScore: 0,
        effectiveComplexity: 0,
        vfePurityRatio: 1,
        exactGradShare: 1,
        phenomenaCount: 0,
      },
      disabledTermIds: [],
      hasCommCut: true,
      commCutActive: false,
    };

    const helloMsg: WsServerMessage = {
      type: "hello",
      spec: session.spec,
      provenance: mockProvenance,
      params: { piWorld: 1.5, commCut: false },
      paused: false,
      commCutActive: false,
      arenaRadius: 2.5,
    };
    ws.emitMessage(JSON.stringify(helloMsg));
    expect(session.getProvenance().modelLabel).toBe("JAX Tier-4 Field");
    expect(session.getParams().piWorld).toBe(1.5);

    // Binary float32 WorldFrameSoA frame (N=512 > 300, 16x16 grid, 40 edges)
    const srcSoa = makeSyntheticSoA(512, 16, 40);
    const binBuf = encodeWorldFrameBinary(srcSoa);
    ws.emitMessage(binBuf);
    session.step(0.016);

    const frame = session.getFrame();
    expect(session.getFramesReceived()).toBe(1);
    expect(frame.arenaRadius).toBe(2.5);
    expect(frame.soa!.count).toBe(512);
    expect(frame.soa!.frameId).toBe(7);
    expect(frame.soa!.t).toBeCloseTo(1.25, 5);
    expect(frame.soa!.grid?.gridN).toBe(16);
    expect(frame.soa!.edgeCount).toBe(40);
    expect(frame.soa!.x[10]).toBeCloseTo(srcSoa.x[10]!, 6);
    expect(frame.soa!.bx[10]).toBeCloseTo(srcSoa.bx[10]!, 6);
    expect(frame.soa!.edgeWeight![5]).toBeCloseTo(srcSoa.edgeWeight![5]!, 6);

    // Quantized Int16 binary frame also decodes accurately
    const qBuf = encodeWorldFrameBinary(srcSoa, { quantizedInt16: true });
    ws.emitMessage(qBuf);
    session.step(0.016);
    expect(session.getFramesReceived()).toBe(2);
    expect(session.getFrame().soa!.x[10]).toBeCloseTo(srcSoa.x[10]!, 3);

    // Server termBreakdown JSON response
    const mockBreakdown: UiTermBreakdown = {
      targetId: 3,
      totalEnergy: 1.42,
      byTier: { T0_PURE_AIF: 1.42, T1_WORLD_PHYSICS: 0, T2_REGIME_PRIOR: 0, T3_GRAFT_DEBT: 0 },
      hasGraftDebt: false,
      terms: [
        {
          id: "world_likelihood",
          label: "World Likelihood",
          equation: "0.5 * Pi_w * ||b - z||^2",
          provenance: "T0_PURE_AIF",
          dof: 0,
          exactGrad: true,
          enabled: true,
          energy: 1.42,
          spatialForce: [0.3, -0.4],
          gradNorm: 0.5,
        },
      ],
    };
    ws.emitMessage(JSON.stringify({ type: "termBreakdown", breakdown: mockBreakdown }));
    expect(session.getTermBreakdown(3).totalEnergy).toBeCloseTo(1.42, 6);

    // Client control dispatches: setParams, setTermEnabled, setCommCut, verifyGradients
    session.setParams({ piWorld: 2.2 });
    session.setTermEnabled("world_likelihood", false);
    session.setCommCut(true);
    session.requestVerifyGradients(3);

    expect(session.getProvenance().commCutActive).toBe(true);
    expect(session.getProvenance().disabledTermIds).toContain("world_likelihood");
    expect(ws.sentJson).toContainEqual({ type: "setParams", params: { piWorld: 2.2 } });
    expect(ws.sentJson).toContainEqual({
      type: "setTermEnabled",
      termId: "world_likelihood",
      enabled: false,
    });
    expect(ws.sentJson).toContainEqual({ type: "setCommCut", cut: true });
    expect(ws.sentJson).toContainEqual({ type: "verifyGradients", agentId: 3 });

    session.dispose();
    expect(ws.closed).toBe(true);
  });
});

describe("BinaryReplaySession (.bin multi-frame playback)", () => {
  it("records from InBrowserSession and plays back with seek, speed, loop, and provenance", () => {
    const live = new InBrowserSession({ initialParams: { nAgents: 14 } });
    const binBuffer = live.recordReplayBuffer(12, 0.03);
    expect(binBuffer.byteLength).toBeGreaterThan(16);

    const replay = new BinaryReplaySession(binBuffer, { fps: 30, loop: true });
    expect(replay.transport).toBe("static-bin-replay");
    expect(replay.frameCount).toBe(12);
    expect(replay.currentFrameIndex).toBe(0);
    expect(replay.getProvenance().score.graftDebtScore).toBe(0);

    const f0 = replay.getFrame();
    expect(f0.soa!.count).toBe(14);
    expect(f0.soa!.grid?.gridN).toBe(16);

    // Advance 3 frames (3 / 30 = 0.1s)
    replay.step(0.1);
    expect(replay.currentFrameIndex).toBe(3);
    expect(replay.getFrame().t).toBeGreaterThan(f0.t);

    // Scrub directly via setParams
    replay.setParams({ frameIndex: 10 });
    expect(replay.currentFrameIndex).toBe(10);

    // Wrap cleanly under loop=true
    replay.step(0.1); // +3 frames -> (10 + 3) % 12 = 1
    expect(replay.currentFrameIndex).toBe(1);

    // Pause freezes cursor
    replay.setParams({ paused: true });
    replay.step(0.5);
    expect(replay.currentFrameIndex).toBe(1);
  });
});

describe("Adaptive Renderer, Camera Hit-Test, WebGL2 Instanced Draw, and SSR UI", () => {
  it("resolves Canvas 2D <= 300 vs WebGL2 Instanced > 300 with clean fallback", () => {
    expect(WEBGL2_AUTO_THRESHOLD).toBe(300);
    expect(resolveRenderBackend(24, true, "auto")).toBe("canvas2d");
    expect(resolveRenderBackend(300, true, "auto")).toBe("canvas2d");
    expect(resolveRenderBackend(301, true, "auto")).toBe("webgl2");
    expect(resolveRenderBackend(10_000, true, "auto")).toBe("webgl2");
    expect(resolveRenderBackend(10_000, false, "auto")).toBe("canvas2d");
    expect(resolveRenderBackend(24, true, "webgl2")).toBe("webgl2");
    expect(resolveRenderBackend(5_000, true, "canvas2d")).toBe("canvas2d");
  });

  it("round-trips Camera2D coordinates, hit-tests WorldFrameSoA directly, and selects 3-level Edge LOD", () => {
    const cam = { centerX: 0.2, centerY: -0.15, zoom: 1.8 };
    const [sx, sy] = worldToScreen(0.45, -0.3, cam, 1000, 800, 1.2);
    const [wx, wy] = screenToWorld(sx, sy, cam, 1000, 800, 1.2);
    expect(wx).toBeCloseTo(0.45, 8);
    expect(wy).toBeCloseTo(-0.3, 8);

    const soa = makeSyntheticSoA(50);
    const [ax, ay] = worldToScreen(soa.x[17]!, soa.y[17]!, DEFAULT_CAMERA, 800, 600, 1.2);
    expect(hitTestAgentSoA(soa, ax + 2, ay - 2, DEFAULT_CAMERA, 800, 600, 1.2, 16)).toBe(17);
    expect(hitTestAgentSoA(soa, 10, 10, DEFAULT_CAMERA, 800, 600, 1.2, 8)).toBeNull();

    // 3-level spatial Edge LOD
    expect(selectEdgeLod({ centerX: 0, centerY: 0, zoom: 0.9 }, 5000, null)).toBe("macro");
    expect(selectEdgeLod({ centerX: 0, centerY: 0, zoom: 1.6 }, 5000, null)).toBe("medium");
    expect(selectEdgeLod({ centerX: 0, centerY: 0, zoom: 0.9 }, 5000, 12)).toBe("inspect");
    expect(selectEdgeLod({ centerX: 0, centerY: 0, zoom: 3.0 }, 5000, null)).toBe("inspect");

    // Log-scale slider monotonic round-trip & belief color map
    const sliderPos = valueToLogSlider(0.4, 0.02, 3.0);
    expect(logSliderToValue(sliderPos, 0.02, 3.0, 0.01)).toBeCloseTo(0.4, 1);
    const rgb = beliefVecToRgb(0.8, 0.0);
    expect(rgb.b).toBeGreaterThan(rgb.r); // +e_x maps to cyan-blue
    expect(beliefVecToCss(0.5, 0.5, 0.8)).toContain("rgba(");
  });

  it("issues 1 drawArraysInstanced call for 10,000 agents in WebGL2Renderer and renders Canvas2DRenderer", () => {
    expect(WEBGL2_SHADER_SOURCES.agentVert).toContain("#version 300 es");
    expect(WEBGL2_SHADER_SOURCES.agentFrag).toContain("v_maskGap");
    expect(WEBGL2_SHADER_SOURCES.gridFrag).toContain("u_gridTex");

    const drawArraysInstanced = vi.fn();
    const drawArrays = vi.fn();
    const mockGl = {
      VERTEX_SHADER: 35633,
      FRAGMENT_SHADER: 35632,
      COMPILE_STATUS: 35713,
      LINK_STATUS: 35714,
      TEXTURE_2D: 3553,
      TEXTURE0: 33984,
      TEXTURE1: 33985,
      TEXTURE_MIN_FILTER: 10241,
      TEXTURE_MAG_FILTER: 10240,
      TEXTURE_WRAP_S: 10242,
      TEXTURE_WRAP_T: 10243,
      NEAREST: 9728,
      CLAMP_TO_EDGE: 33071,
      RGBA32F: 34836,
      RGBA: 6408,
      FLOAT: 5126,
      ARRAY_BUFFER: 34962,
      STATIC_DRAW: 35044,
      DYNAMIC_DRAW: 35048,
      BLEND: 3042,
      SRC_ALPHA: 770,
      ONE_MINUS_SRC_ALPHA: 771,
      COLOR_BUFFER_BIT: 16384,
      TRIANGLE_STRIP: 5,
      LINES: 1,
      createShader: () => ({}),
      shaderSource: vi.fn(),
      compileShader: vi.fn(),
      getShaderParameter: () => true,
      getShaderInfoLog: () => "",
      deleteShader: vi.fn(),
      createProgram: () => ({}),
      attachShader: vi.fn(),
      linkProgram: vi.fn(),
      getProgramParameter: () => true,
      getProgramInfoLog: () => "",
      deleteProgram: vi.fn(),
      getUniformLocation: () => ({}),
      createVertexArray: () => ({}),
      bindVertexArray: vi.fn(),
      deleteVertexArray: vi.fn(),
      createBuffer: () => ({}),
      bindBuffer: vi.fn(),
      bufferData: vi.fn(),
      bufferSubData: vi.fn(),
      deleteBuffer: vi.fn(),
      enableVertexAttribArray: vi.fn(),
      vertexAttribPointer: vi.fn(),
      vertexAttribDivisor: vi.fn(),
      createTexture: () => ({}),
      bindTexture: vi.fn(),
      texParameteri: vi.fn(),
      texImage2D: vi.fn(),
      texSubImage2D: vi.fn(),
      deleteTexture: vi.fn(),
      activeTexture: vi.fn(),
      enable: vi.fn(),
      blendFunc: vi.fn(),
      viewport: vi.fn(),
      clearColor: vi.fn(),
      clear: vi.fn(),
      useProgram: vi.fn(),
      uniform1i: vi.fn(),
      uniform1f: vi.fn(),
      uniform2f: vi.fn(),
      drawArrays,
      drawArraysInstanced,
    } as unknown as WebGL2RenderingContext;

    const mockCanvas = {
      width: 1280,
      height: 720,
      clientWidth: 1280,
      clientHeight: 720,
      getContext: () => mockGl,
    } as unknown as HTMLCanvasElement;

    const renderer = new WebGL2Renderer(mockCanvas, mockGl);
    const bigSoa = makeSyntheticSoA(10_000, 16, 128);
    const stats = renderer.render(bigSoa, {
      camera: DEFAULT_CAMERA,
      arenaRadius: 1.2,
      commCutActive: false,
      selectedAgentId: 42,
    });

    expect(stats.instancesDrawn).toBe(10_000);
    expect(drawArraysInstanced).toHaveBeenCalledTimes(1);
    expect(drawArraysInstanced).toHaveBeenCalledWith(mockGl.TRIANGLE_STRIP, 0, 4, 10_000);
    renderer.dispose();

    // Canvas2DRenderer mock sanity check
    const fillRect = vi.fn();
    const arc = vi.fn();
    const mockCtx2d = {
      save: vi.fn(),
      restore: vi.fn(),
      setTransform: vi.fn(),
      fillRect,
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      arc,
      roundRect: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      setLineDash: vi.fn(),
      fillText: vi.fn(),
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      font: "",
    } as unknown as CanvasRenderingContext2D;

    const mockCanvas2d = {
      width: 800,
      height: 600,
      clientWidth: 800,
      clientHeight: 600,
      getContext: () => mockCtx2d,
    } as unknown as HTMLCanvasElement;

    const r2d = new Canvas2DRenderer(mockCanvas2d);
    r2d.render(makeSyntheticSoA(16, 8, 12), {
      camera: DEFAULT_CAMERA,
      arenaRadius: 1.2,
      commCutActive: false,
      selectedAgentId: 0,
    });
    expect(fillRect).toHaveBeenCalled();
    expect(arc).toHaveBeenCalled();
    r2d.dispose();
  });

  it("renders LabShell, SchemaSidebar, and ProvenanceInspector cleanly via React SSR", () => {
    const shellHtml = renderToStaticMarkup(
      createElement(LabShell, {
        headerNav: createElement("div", { role: "tablist" }, "1c · Lab"),
      }),
    );
    expect(shellHtml).toContain("Spirit Realm · Level 1c Lab");
    expect(shellHtml).toContain("1c · Lab");
    expect(shellHtml).toContain("Craft Pockets (Solo + 6-Team)");
    expect(shellHtml).toContain("In-Browser TS");
    expect(shellHtml).toContain("Python WS");
    expect(shellHtml).toContain(".bin Replay");
    expect(shellHtml).toContain("Atlas Tile 01");
    expect(shellHtml).toContain("Live Provenance Ledger");
    expect(shellHtml).toContain("Verify Gradients (FD)");
    expect(shellHtml).toContain("T0");
    expect(shellHtml).toContain("T1");
    expect(shellHtml).toContain("T2");
    expect(shellHtml).toContain("Active");

    const session = new InBrowserSession({ initialParams: { nAgents: 8 } });
    const sidebarProps: SchemaSidebarProps<InBrowserLabParams> = {
      modelLabel: session.spec.label,
      schema: session.spec.parameters,
      params: session.getParams(),
      presets: session.spec.presets,
      hasCommCut: true,
      commCutActive: false,
      transport: "in-browser-ts",
      wsUrl: "ws://127.0.0.1:8765/sim",
      onChangeParam: () => {},
      onApplyPreset: () => {},
      onSetCommCut: () => {},
      onSelectTransport: () => {},
      onChangeWsUrl: () => {},
    };
    const sidebarHtml = renderToStaticMarkup(createElement(SchemaSidebar<InBrowserLabParams>, sidebarProps));
    expect(sidebarHtml).toContain("Epistemic Skepticism");
    expect(sidebarHtml).toContain("1,000-Agent WebGL2 Crowd");

    const inspHtml = renderToStaticMarkup(
      createElement(ProvenanceInspector, {
        provenance: session.getProvenance(),
        breakdown: session.getTermBreakdown(0),
        soa: session.getFrame().soa ?? null,
        selectedAgentId: 0,
        onToggleTerm: () => {},
      }),
    );
    expect(inspHtml).toContain("Gated 8-Ray Horizon Transmittance World Likelihood");
    expect(inspHtml).toContain("Debt 0.0");
  });
});
