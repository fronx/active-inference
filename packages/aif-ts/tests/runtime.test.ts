import { describe, expect, it } from "vitest";
import { createRng } from "../src/core/types.js";
import { CompositeFreeEnergy, defineEnergyTerm } from "../src/dsl/energy.js";
import {
  AIF_FRAME_FLAG_HAS_EDGES,
  AIF_FRAME_FLAG_HAS_GRID,
  AIF_FRAME_FLAG_QUANTIZED_INT16,
  AIF_FRAME_HEADER_BYTES,
  AIF_FRAME_MAGIC,
  AIF_FRAME_VERSION,
  AIF_REPLAY_MAGIC,
  BinaryReplaySession,
  buildProvenanceSummary,
  computeBinaryFrameByteLength,
  createWorldFrameSoA,
  decodeBinaryFrameHeader,
  decodeBinaryReplayStream,
  decodeWorldFrameBinary,
  encodeBinaryReplayStream,
  encodeWorldFrameBinary,
  summarizeWorldFrameSoA,
  toUiTermBreakdown,
  worldFrameSoAToAgents,
  worldFrameSoAToEdges,
  type WorldFrameSoA,
} from "../src/runtime/index.js";

function makeSyntheticFrame(
  n: number,
  frameId: number,
  t: number,
  gridN = 0,
  edgeCount = 0,
  seed = 1234,
): WorldFrameSoA {
  const rng = createRng(seed + frameId * 31);
  const frame = createWorldFrameSoA(n, {
    frameId,
    t,
    gridN,
    gridHalfExtent: 1.5,
    edgeCapacity: edgeCount,
    arenaRadius: 1.5,
    commCutActive: false,
  });

  for (let i = 0; i < n; i++) {
    frame.x[i] = (rng() - 0.5) * 3.0;
    frame.y[i] = (rng() - 0.5) * 3.0;
    frame.vx[i] = (rng() - 0.5) * 0.4;
    frame.vy[i] = (rng() - 0.5) * 0.4;
    frame.bx[i] = (rng() - 0.5) * 2.0;
    frame.by[i] = (rng() - 0.5) * 2.0;
    frame.sx[i] = frame.bx[i]! + (rng() - 0.5) * 0.2;
    frame.sy[i] = frame.by[i]! + (rng() - 0.5) * 0.2;
    frame.sigma2[i] = 0.05 + rng() * 1.5;
    frame.empowerment[i] = rng() * 2.5;
    frame.maskGap[i] = Math.hypot(frame.sx[i]! - frame.bx[i]!, frame.sy[i]! - frame.by[i]!);
    frame.gate[i] = 0.1 + rng() * 0.85;
  }

  if (frame.grid !== undefined) {
    const cells = gridN * gridN;
    for (let g = 0; g < cells; g++) {
      frame.grid.zx[g] = (rng() - 0.5) * 1.2;
      frame.grid.zy[g] = (rng() - 0.5) * 1.2;
      frame.grid.lambda[g] = 0.2 + rng() * 2.0;
      frame.grid.alpha[g] = rng();
    }
  }

  if (edgeCount > 0 && frame.edgeSrc && frame.edgeDst && frame.edgeWeight) {
    frame.edgeCount = edgeCount;
    for (let e = 0; e < edgeCount; e++) {
      frame.edgeSrc[e] = e % Math.max(1, n);
      frame.edgeDst[e] = (e * 7 + 1) % Math.max(1, n);
      frame.edgeWeight[e] = 0.1 + rng() * 0.9;
    }
  }

  return frame;
}

describe("Runtime: Binary WorldFrameSoA Wire Format", () => {
  it("encodes the exact locked 32-byte little-endian header and exact payload sizes", () => {
    const frame = makeSyntheticFrame(17, 42, 1.25, 8, 25);
    const buf = encodeWorldFrameBinary(frame);

    const expectedBytes = 32 + 12 * 17 * 4 + 4 * 64 * 4 + 25 * 12;
    expect(buf.byteLength).toBe(expectedBytes);
    expect(
      computeBinaryFrameByteLength(
        17,
        8,
        25,
        AIF_FRAME_FLAG_HAS_GRID | AIF_FRAME_FLAG_HAS_EDGES,
      ),
    ).toBe(expectedBytes);

    const view = new DataView(buf);
    const bytes = new Uint8Array(buf);

    // Little-endian uint32 0x41494631 -> bytes [0x31, 0x46, 0x49, 0x41]
    expect(view.getUint32(0, true)).toBe(AIF_FRAME_MAGIC);
    expect([bytes[0], bytes[1], bytes[2], bytes[3]]).toEqual([0x31, 0x46, 0x49, 0x41]);
    expect(view.getUint16(4, true)).toBe(AIF_FRAME_VERSION);
    expect(view.getUint16(6, true)).toBe(AIF_FRAME_FLAG_HAS_GRID | AIF_FRAME_FLAG_HAS_EDGES);
    expect(view.getUint32(8, true)).toBe(42);
    expect(view.getFloat32(12, true)).toBeCloseTo(1.25, 6);
    expect(view.getUint32(16, true)).toBe(17);
    expect(view.getUint32(20, true)).toBe(8);
    expect(view.getUint32(24, true)).toBe(25);
    expect(view.getUint32(28, true)).toBe(0);

    const header = decodeBinaryFrameHeader(buf);
    expect(header.magic).toBe(AIF_FRAME_MAGIC);
    expect(header.version).toBe(1);
    expect(header.hasGrid).toBe(true);
    expect(header.hasEdges).toBe(true);
    expect(header.quantizedInt16).toBe(false);
    expect(header.frameId).toBe(42);
    expect(header.t).toBeCloseTo(1.25, 6);
    expect(header.agentCount).toBe(17);
    expect(header.gridN).toBe(8);
    expect(header.edgeCount).toBe(25);
    expect(header.expectedByteLength).toBe(expectedBytes);
  });

  it("round-trips all 12 agent channels, 4 grid channels, and sparse edges bit-for-bit", () => {
    const src = makeSyntheticFrame(64, 7, 3.5, 12, 40);
    const buf = encodeWorldFrameBinary(src);

    // Zero-copy decode on aligned ArrayBuffer
    const decoded = decodeWorldFrameBinary(buf, { gridHalfExtent: 1.5, arenaRadius: 1.5 });
    expect(decoded.x.buffer).toBe(buf);
    expect(decoded.frameId).toBe(7);
    expect(decoded.t).toBe(Math.fround(3.5));
    expect(decoded.count).toBe(64);
    expect(decoded.edgeCount).toBe(40);
    expect(decoded.grid?.gridN).toBe(12);
    expect(decoded.grid?.halfExtent).toBe(1.5);

    expect(Array.from(decoded.x)).toEqual(Array.from(src.x));
    expect(Array.from(decoded.y)).toEqual(Array.from(src.y));
    expect(Array.from(decoded.vx)).toEqual(Array.from(src.vx));
    expect(Array.from(decoded.vy)).toEqual(Array.from(src.vy));
    expect(Array.from(decoded.bx)).toEqual(Array.from(src.bx));
    expect(Array.from(decoded.by)).toEqual(Array.from(src.by));
    expect(Array.from(decoded.sx)).toEqual(Array.from(src.sx));
    expect(Array.from(decoded.sy)).toEqual(Array.from(src.sy));
    expect(Array.from(decoded.sigma2)).toEqual(Array.from(src.sigma2));
    expect(Array.from(decoded.empowerment)).toEqual(Array.from(src.empowerment));
    expect(Array.from(decoded.maskGap)).toEqual(Array.from(src.maskGap));
    expect(Array.from(decoded.gate)).toEqual(Array.from(src.gate));

    expect(Array.from(decoded.grid!.zx)).toEqual(Array.from(src.grid!.zx));
    expect(Array.from(decoded.grid!.zy)).toEqual(Array.from(src.grid!.zy));
    expect(Array.from(decoded.grid!.lambda)).toEqual(Array.from(src.grid!.lambda));
    expect(Array.from(decoded.grid!.alpha)).toEqual(Array.from(src.grid!.alpha));

    expect(Array.from(decoded.edgeSrc!)).toEqual(Array.from(src.edgeSrc!));
    expect(Array.from(decoded.edgeDst!)).toEqual(Array.from(src.edgeDst!));
    expect(Array.from(decoded.edgeWeight!)).toEqual(Array.from(src.edgeWeight!));

    // Detached copy mode
    const copied = decodeWorldFrameBinary(buf, { zeroCopy: false });
    expect(copied.x.buffer).not.toBe(buf);
    expect(Array.from(copied.x)).toEqual(Array.from(src.x));

    // Unaligned Uint8Array slice (byteOffset = 3)
    const padded = new Uint8Array(buf.byteLength + 7);
    padded.set(new Uint8Array(buf), 3);
    const unalignedView = new Uint8Array(padded.buffer, 3, buf.byteLength);
    const fromUnaligned = decodeWorldFrameBinary(unalignedView);
    expect(Array.from(fromUnaligned.x)).toEqual(Array.from(src.x));
    expect(Array.from(fromUnaligned.edgeWeight!)).toEqual(Array.from(src.edgeWeight!));
  });

  it("supports optional Int16 quantized mode with bounded error and half agent payload", () => {
    const src = makeSyntheticFrame(500, 11, 2.0, 0, 0);
    const buf = encodeWorldFrameBinary(src, { quantizedInt16: true });

    const expectedBytes = AIF_FRAME_HEADER_BYTES + 96 + 12 * 500 * 2;
    expect(buf.byteLength).toBe(expectedBytes);
    const header = decodeBinaryFrameHeader(buf);
    expect(header.flags & AIF_FRAME_FLAG_QUANTIZED_INT16).toBe(AIF_FRAME_FLAG_QUANTIZED_INT16);
    expect(header.quantizedInt16).toBe(true);

    const decoded = decodeWorldFrameBinary(buf);
    let maxErr = 0;
    for (let i = 0; i < src.count; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs(decoded.x[i]! - src.x[i]!),
        Math.abs(decoded.bx[i]! - src.bx[i]!),
        Math.abs(decoded.sigma2[i]! - src.sigma2[i]!),
        Math.abs(decoded.gate[i]! - src.gate[i]!),
      );
    }
    // 16-bit quantization over span <= 3.0 gives max error <= 3.0 / (2 * 65535) ~= 2.3e-5
    expect(maxErr).toBeLessThan(1e-4);
  });

  it("rejects malformed magic, unsupported version, and truncated buffers", () => {
    const src = makeSyntheticFrame(8, 0, 0);
    const buf = encodeWorldFrameBinary(src);

    // Truncated header
    expect(() => decodeWorldFrameBinary(buf.slice(0, 16))).toThrow(/truncated/i);
    // Truncated payload
    expect(() => decodeWorldFrameBinary(buf.slice(0, buf.byteLength - 4))).toThrow(/truncated/i);

    // Bad magic
    const badMagic = buf.slice(0);
    new DataView(badMagic).setUint32(0, 0xdeadbeef, true);
    expect(() => decodeWorldFrameBinary(badMagic)).toThrow(/magic/i);

    // Bad version
    const badVer = buf.slice(0);
    new DataView(badVer).setUint16(4, 99, true);
    expect(() => decodeWorldFrameBinary(badVer)).toThrow(/version/i);
  });
});

describe("Runtime: Multi-Frame .bin Replay Stream & BinaryReplaySession", () => {
  it("round-trips AIFR container streams with JSON metadata and zero-copy 4-byte aligned frames", () => {
    const frames = [
      makeSyntheticFrame(20, 0, 0.0, 4, 10, 100),
      makeSyntheticFrame(20, 1, 0.05, 4, 12, 101),
      makeSyntheticFrame(20, 2, 0.1, 4, 8, 102),
      makeSyntheticFrame(20, 3, 0.15, 4, 0, 103),
    ];

    const bin = encodeBinaryReplayStream(frames, {
      modelId: "level_1c_jax",
      label: "JAX 10k Lab Replay",
      arenaRadius: 2.5,
      gridHalfExtent: 2.5,
      fps: 20,
      commCutActive: false,
    });

    expect(new DataView(bin).getUint32(0, true)).toBe(AIF_REPLAY_MAGIC);

    const stream = decodeBinaryReplayStream(bin);
    expect(stream.frames.length).toBe(4);
    expect(stream.metadata.modelId).toBe("level_1c_jax");
    expect(stream.metadata.arenaRadius).toBe(2.5);
    expect(stream.metadata.fps).toBe(20);

    for (let f = 0; f < frames.length; f++) {
      // Every embedded AIF1 frame must be 4-byte aligned for zero-copy Float32Array slicing
      expect(stream.frameOffsets[f]! % 4).toBe(0);
      expect(stream.frames[f]!.x.buffer).toBe(bin);
      expect(stream.frames[f]!.frameId).toBe(f);
      expect(Array.from(stream.frames[f]!.x)).toEqual(Array.from(frames[f]!.x));
      expect(stream.frames[f]!.edgeCount).toBe(frames[f]!.edgeCount);
    }
  });

  it("also decodes raw concatenated AIF1 binary frames without an AIFR header", () => {
    const f0 = encodeWorldFrameBinary(makeSyntheticFrame(10, 0, 0.0));
    const f1 = encodeWorldFrameBinary(makeSyntheticFrame(10, 1, 0.1));
    const combined = new Uint8Array(f0.byteLength + f1.byteLength);
    combined.set(new Uint8Array(f0), 0);
    combined.set(new Uint8Array(f1), f0.byteLength);

    const stream = decodeBinaryReplayStream(combined);
    expect(stream.frames.length).toBe(2);
    expect(stream.frames[0]!.frameId).toBe(0);
    expect(stream.frames[1]!.frameId).toBe(1);
  });

  it("plays, loops, pauses, scrubs, and exposes SimulationSession frames via BinaryReplaySession", () => {
    const frames = [
      makeSyntheticFrame(12, 0, 0.0, 4, 6, 500),
      makeSyntheticFrame(12, 1, 0.1, 4, 6, 501),
      makeSyntheticFrame(12, 2, 0.2, 4, 6, 502),
    ];
    const bin = encodeBinaryReplayStream(frames, {
      modelId: "replay_test",
      arenaRadius: 1.5,
      fps: 10,
    });

    const session = new BinaryReplaySession(bin);
    expect(session.transport).toBe("static-bin-replay");
    expect(session.frameCount).toBe(3);
    expect(session.currentFrameIndex).toBe(0);

    const wf0 = session.getFrame();
    expect(wf0.soa?.count).toBe(12);
    expect(wf0.agents.length).toBe(12);
    expect(wf0.edges.length).toBe(6);
    expect(wf0.arenaRadius).toBe(1.5);

    // At 10 fps, dt = 0.1s advances exactly 1 frame
    session.step(0.1);
    expect(session.currentFrameIndex).toBe(1);
    session.step(0.1);
    expect(session.currentFrameIndex).toBe(2);
    // Looping wraps back to frame 0
    session.step(0.1);
    expect(session.currentFrameIndex).toBe(0);

    // Non-looping clamps at last frame
    session.setParams({ loop: false });
    session.step(0.5);
    expect(session.currentFrameIndex).toBe(2);

    // Pause prevents advancement
    session.seek(0);
    session.pause();
    session.step(0.5);
    expect(session.currentFrameIndex).toBe(0);

    // Seek by timestamp
    session.seekTime(0.11);
    expect(session.currentFrameIndex).toBe(1);

    session.reset();
    expect(session.currentFrameIndex).toBe(0);
  });
});

describe("Runtime: Provenance & Term Breakdown Helpers", () => {
  it("builds live ProvenanceSummary and UiTermBreakdown directly from CompositeFreeEnergy", () => {
    const worldTerm = defineEnergyTerm<Float64Array, undefined>({
      id: "world_likelihood",
      label: "World Likelihood",
      provenance: "T0_PURE_AIF",
      dof: 0,
      equation: "0.5 * (x^2 + y^2)",
      eval: (s) => 0.5 * (s[0]! * s[0]! + s[1]! * s[1]!),
      grad: (s, _c, out) => {
        out[0] = out[0]! + s[0]!;
        out[1] = out[1]! + s[1]!;
      },
    });
    const ringTerm = defineEnergyTerm<Float64Array, undefined>({
      id: "conviction_ring",
      label: "Conviction Ring",
      provenance: "T2_REGIME_PRIOR",
      dof: 1,
      equation: "0.25 * (bx^2 + by^2 - 1)^2",
      eval: (s) => {
        const d = s[2]! * s[2]! + s[3]! * s[3]! - 1;
        return 0.25 * d * d;
      },
      grad: (s, _c, out) => {
        const d = s[2]! * s[2]! + s[3]! * s[3]! - 1;
        out[2] = out[2]! + d * s[2]!;
        out[3] = out[3]! + d * s[3]!;
      },
    });

    const composite = new CompositeFreeEnergy([worldTerm, ringTerm], [], {
      id: "proto_vfe",
      label: "Proto VFE",
    });
    composite.disable("conviction_ring");

    const prov = buildProvenanceSummary(composite, {
      hasCommCut: true,
      commCutActive: false,
      maxGradErr: 1e-10,
    });
    expect(prov.modelId).toBe("proto_vfe");
    expect(prov.disabledTermIds).toEqual(["conviction_ring"]);
    expect(prov.score.graftDebtScore).toBe(0);
    expect(prov.score.counts.T0_PURE_AIF).toBe(1);
    expect(prov.score.counts.T2_REGIME_PRIOR).toBe(0);
    expect(prov.terms.length).toBe(2);

    const state = Float64Array.from([0.6, -0.8, 0.5, 0.0]);
    const rawReport = composite.evalTermBreakdown(state, undefined, {
      createGrad: () => new Float64Array(4),
    });
    const uiBreakdown = toUiTermBreakdown(rawReport, 3, {
      spatialForce: (g) => [-g[0]!, -g[1]!],
      beliefForce: (g) => [-g[2]!, -g[3]!],
    });
    expect(uiBreakdown.targetId).toBe(3);
    expect(uiBreakdown.hasGraftDebt).toBe(false);
    expect(uiBreakdown.totalEnergy).toBeCloseTo(0.5, 12);
    expect(uiBreakdown.terms[0]!.spatialForce).toEqual([-0.6, 0.8]);
    expect(uiBreakdown.terms[0]!.gradNorm).toBeCloseTo(1.0, 12);
    expect(uiBreakdown.terms[1]!.enabled).toBe(false);

    // Also test AoS/summary helpers
    const soa = makeSyntheticFrame(5, 0, 0, 0, 3);
    expect(worldFrameSoAToAgents(soa).length).toBe(5);
    expect(worldFrameSoAToEdges(soa).length).toBe(3);
    const metrics = summarizeWorldFrameSoA(soa);
    expect(metrics.extra.agentCount).toBe(5);
    expect(metrics.beliefConsensus).toBeGreaterThanOrEqual(0);
    expect(metrics.beliefConsensus).toBeLessThanOrEqual(1);
  });
});
