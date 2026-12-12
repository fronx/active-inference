/**
 * Static `.bin` multi-frame binary replay stream encoder, decoder, and read-only
 * {@link SimulationSession} (`BinaryReplaySession`).
 *
 * Replay Container Format ("AIFR", little-endian, 4-byte aligned for zero-copy views):
 * - 16-byte stream header (Python `struct` format: `"<IHHII"`):
 *     - offset  0 (uint32, 4B): `magic`          = `0x41494652` ("AIFR")
 *     - offset  4 (uint16, 2B): `version`        = `1`
 *     - offset  6 (uint16, 2B): `flags`          = `0`
 *     - offset  8 (uint32, 4B): `frameCount`
 *     - offset 12 (uint32, 4B): `metaByteLength` (exact UTF-8 JSON bytes)
 * - Optional UTF-8 JSON metadata (`metaByteLength` bytes) padded with 0..3 zero bytes
 *   to 4-byte alignment (`16 + align4(metaByteLength)`).
 * - Followed by `frameCount` back-to-back `AIF1` binary `WorldFrameSoA` frames.
 *
 * `decodeBinaryReplayStream()` also transparently accepts raw back-to-back `AIF1` frames
 * (without an `AIFR` container header) so captured WebSocket binary dumps play directly.
 */

import type { EnergyBreakdown } from "../dsl/energy.js";
import {
  decodeBinaryFrameHeader,
  decodeWorldFrameBinary,
  encodeWorldFrameBinary,
  type DecodeBinaryFrameOptions,
  type EncodeBinaryFrameOptions,
} from "./binaryFrame.js";
import {
  AIF_FRAME_HEADER_BYTES,
  AIF_FRAME_MAGIC,
  AIF_REPLAY_HEADER_BYTES,
  AIF_REPLAY_MAGIC,
  AIF_REPLAY_VERSION,
  type ModelSpecMetadata,
  type ProvenanceSummary,
  type SessionTransportKind,
  type SimulationSession,
  type UiTermBreakdown,
  type WorldFrame,
  type WorldFrameSoA,
} from "./protocol.js";
import {
  summarizeWorldFrameSoA,
  worldFrameSoAToAgents,
  worldFrameSoAToEdges,
} from "./session.js";

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

function align4(n: number): number {
  return (n + 3) & ~3;
}

export interface BinaryReplayMetadata {
  readonly modelId?: string;
  readonly label?: string;
  readonly arenaRadius?: number;
  readonly gridHalfExtent?: number;
  readonly fps?: number;
  readonly commCutActive?: boolean;
  readonly params?: Readonly<Record<string, unknown>>;
  readonly provenance?: ProvenanceSummary;
}

export interface BinaryReplayStream {
  readonly metadata: BinaryReplayMetadata;
  readonly frames: readonly WorldFrameSoA[];
  /** Byte offset of each `AIF1` frame relative to the start of the decoded input buffer. */
  readonly frameOffsets: Uint32Array;
  readonly totalByteLength: number;
}

/**
 * Encode a sequence of {@link WorldFrameSoA} frames into a self-describing `.bin` replay stream
 * (`AIFR` container header + aligned JSON metadata + concatenated `AIF1` frames).
 */
export function encodeBinaryReplayStream(
  frames: readonly WorldFrameSoA[],
  metadata: BinaryReplayMetadata = {},
  options: EncodeBinaryFrameOptions = {},
): ArrayBuffer {
  const metaJson = Object.keys(metadata).length > 0 ? JSON.stringify(metadata) : "";
  const metaBytes = metaJson.length > 0 ? TEXT_ENCODER.encode(metaJson) : new Uint8Array(0);
  const metaPadded = align4(metaBytes.byteLength);

  const encodedFrames = new Array<ArrayBuffer>(frames.length);
  let framesTotalBytes = 0;
  for (let i = 0; i < frames.length; i++) {
    const buf = encodeWorldFrameBinary(frames[i]!, options);
    encodedFrames[i] = buf;
    framesTotalBytes += buf.byteLength;
  }

  const totalBytes = AIF_REPLAY_HEADER_BYTES + metaPadded + framesTotalBytes;
  const outBuffer = new ArrayBuffer(totalBytes);
  const outView = new DataView(outBuffer);
  const outBytes = new Uint8Array(outBuffer);

  // 16-byte AIFR stream header
  outView.setUint32(0, AIF_REPLAY_MAGIC, true);
  outView.setUint16(4, AIF_REPLAY_VERSION, true);
  outView.setUint16(6, 0, true);
  outView.setUint32(8, frames.length >>> 0, true);
  outView.setUint32(12, metaBytes.byteLength >>> 0, true);

  let offset = AIF_REPLAY_HEADER_BYTES;
  if (metaBytes.byteLength > 0) {
    outBytes.set(metaBytes, offset);
  }
  offset += metaPadded;

  for (let i = 0; i < encodedFrames.length; i++) {
    const frameBytes = new Uint8Array(encodedFrames[i]!);
    outBytes.set(frameBytes, offset);
    offset += frameBytes.byteLength;
  }

  return outBuffer;
}

/**
 * Decode a static `.bin` multi-frame replay buffer (either an `AIFR` container or raw
 * back-to-back `AIF1` binary frames) into zero-copy {@link WorldFrameSoA} slices.
 */
export function decodeBinaryReplayStream(
  input: ArrayBuffer | ArrayBufferView,
  options: DecodeBinaryFrameOptions = {},
): BinaryReplayStream {
  const buffer = input instanceof ArrayBuffer ? input : input.buffer;
  const baseOffset = input instanceof ArrayBuffer ? 0 : input.byteOffset;
  const totalByteLength = input instanceof ArrayBuffer ? input.byteLength : input.byteLength;

  if (totalByteLength < 4) {
    throw new Error(`Binary replay buffer too short (${totalByteLength} bytes).`);
  }

  const view = new DataView(buffer, baseOffset, totalByteLength);
  const magic = view.getUint32(0, true);

  let metadata: BinaryReplayMetadata = {};
  let expectedCount: number | null = null;
  let relOffset = 0;

  if (magic === AIF_REPLAY_MAGIC) {
    if (totalByteLength < AIF_REPLAY_HEADER_BYTES) {
      throw new Error(
        `AIFR replay header truncated: expected ${AIF_REPLAY_HEADER_BYTES} bytes, got ${totalByteLength}.`,
      );
    }
    const version = view.getUint16(4, true);
    if (version !== AIF_REPLAY_VERSION) {
      throw new Error(
        `Unsupported AIFR replay version: expected ${AIF_REPLAY_VERSION}, got ${version}.`,
      );
    }
    expectedCount = view.getUint32(8, true);
    const metaByteLength = view.getUint32(12, true);
    const metaPadded = align4(metaByteLength);
    if (AIF_REPLAY_HEADER_BYTES + metaPadded > totalByteLength) {
      throw new Error(
        `AIFR replay metadata exceeds buffer length (${AIF_REPLAY_HEADER_BYTES + metaPadded} > ${totalByteLength}).`,
      );
    }
    if (metaByteLength > 0) {
      const metaSlice = new Uint8Array(
        buffer,
        baseOffset + AIF_REPLAY_HEADER_BYTES,
        metaByteLength,
      );
      const parsed: unknown = JSON.parse(TEXT_DECODER.decode(metaSlice));
      if (parsed !== null && typeof parsed === "object") {
        metadata = parsed as BinaryReplayMetadata;
      }
    }
    relOffset = AIF_REPLAY_HEADER_BYTES + metaPadded;
  } else if (magic !== AIF_FRAME_MAGIC) {
    throw new Error(
      `Invalid binary replay magic: expected 0x${AIF_REPLAY_MAGIC.toString(16)} ("AIFR") or 0x${AIF_FRAME_MAGIC.toString(16)} ("AIF1"), got 0x${magic.toString(16)}.`,
    );
  }

  const frameDecodeOpts: DecodeBinaryFrameOptions = {
    zeroCopy: options.zeroCopy ?? true,
    ...(options.gridHalfExtent !== undefined
      ? { gridHalfExtent: options.gridHalfExtent }
      : metadata.gridHalfExtent !== undefined
        ? { gridHalfExtent: metadata.gridHalfExtent }
        : {}),
    ...(options.arenaRadius !== undefined
      ? { arenaRadius: options.arenaRadius }
      : metadata.arenaRadius !== undefined
        ? { arenaRadius: metadata.arenaRadius }
        : {}),
    ...(options.commCutActive !== undefined
      ? { commCutActive: options.commCutActive }
      : metadata.commCutActive !== undefined
        ? { commCutActive: metadata.commCutActive }
        : {}),
  };

  const frames: WorldFrameSoA[] = [];
  const offsets: number[] = [];

  while (relOffset < totalByteLength) {
    if (expectedCount !== null && frames.length >= expectedCount) {
      break;
    }
    if (totalByteLength - relOffset < AIF_FRAME_HEADER_BYTES) {
      throw new Error(
        `Truncated trailing frame header at byte offset ${relOffset} (${totalByteLength - relOffset} bytes remaining).`,
      );
    }
    const frameSlice = new Uint8Array(buffer, baseOffset + relOffset, totalByteLength - relOffset);
    const header = decodeBinaryFrameHeader(frameSlice);
    if (relOffset + header.expectedByteLength > totalByteLength) {
      throw new Error(
        `Truncated frame #${frames.length} at byte offset ${relOffset}: expected ${header.expectedByteLength} bytes, only ${totalByteLength - relOffset} available.`,
      );
    }
    const exactSlice = new Uint8Array(buffer, baseOffset + relOffset, header.expectedByteLength);
    offsets.push(relOffset);
    frames.push(decodeWorldFrameBinary(exactSlice, frameDecodeOpts));
    relOffset += header.expectedByteLength;
  }

  if (expectedCount !== null && frames.length !== expectedCount) {
    throw new Error(
      `AIFR replay stream declared ${expectedCount} frames, but buffer contained ${frames.length}.`,
    );
  }

  return {
    metadata,
    frames,
    frameOffsets: Uint32Array.from(offsets),
    totalByteLength,
  };
}

export interface BinaryReplayParams {
  readonly playbackRate: number;
  readonly loop: boolean;
  readonly paused: boolean;
  readonly frameIndex: number;
}

export interface BinaryReplaySessionOptions {
  readonly fps?: number;
  readonly playbackRate?: number;
  readonly loop?: boolean;
  readonly paused?: boolean;
  /** Populate AoS `WorldFrame.agents` only when `agentCount <= aosThreshold` (default: `300`). */
  readonly aosThreshold?: number;
  readonly decodeOptions?: DecodeBinaryFrameOptions;
}

const DEFAULT_REPLAY_PROVENANCE: ProvenanceSummary = {
  modelId: "static_bin_replay",
  modelLabel: "Static Binary Replay (.bin)",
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
  hasCommCut: false,
  commCutActive: false,
};

/**
 * Read-only {@link SimulationSession} playing back recorded `.bin` multi-frame
 * {@link WorldFrameSoA} streams at arbitrary playback rates with frame/time scrubbing.
 */
export class BinaryReplaySession implements SimulationSession<BinaryReplayParams, WorldFrame> {
  public readonly transport: SessionTransportKind = "static-bin-replay";
  public readonly spec: ModelSpecMetadata<BinaryReplayParams>;
  public readonly stream: BinaryReplayStream;

  private readonly fps: number;
  private readonly aosThreshold: number;
  private playbackRate: number;
  private loop: boolean;
  private paused: boolean;
  private cursor = 0;
  private fractionalFrames = 0;

  constructor(
    source: ArrayBuffer | ArrayBufferView | BinaryReplayStream,
    options: BinaryReplaySessionOptions = {},
  ) {
    this.stream =
      source instanceof ArrayBuffer || ArrayBuffer.isView(source)
        ? decodeBinaryReplayStream(source, options.decodeOptions)
        : source;

    this.fps = Math.max(1e-3, options.fps ?? this.stream.metadata.fps ?? 30);
    this.aosThreshold = options.aosThreshold ?? 300;
    this.playbackRate = options.playbackRate ?? 1.0;
    this.loop = options.loop ?? true;
    this.paused = options.paused ?? false;

    const maxFrameIdx = Math.max(0, this.stream.frames.length - 1);
    const defaults: BinaryReplayParams = {
      playbackRate: this.playbackRate,
      loop: this.loop,
      paused: this.paused,
      frameIndex: 0,
    };

    this.spec = {
      id: this.stream.metadata.modelId ?? "static_bin_replay",
      label: this.stream.metadata.label ?? "Static Binary Replay (.bin)",
      levelBadge: "REPLAY",
      mode: "realtime-vfe",
      defaults,
      parameters: [
        {
          key: "frameIndex",
          kind: "number",
          label: "Frame Scrub",
          group: "Playback",
          min: 0,
          max: maxFrameIdx,
          step: 1,
        },
        {
          key: "playbackRate",
          kind: "number",
          label: "Playback Speed",
          group: "Playback",
          min: 0.1,
          max: 4.0,
          step: 0.1,
          unit: "x",
        },
        {
          key: "loop",
          kind: "boolean",
          label: "Loop Playback",
          group: "Playback",
        },
        {
          key: "paused",
          kind: "boolean",
          label: "Paused",
          group: "Playback",
        },
      ],
      presets: [
        {
          id: "normal",
          label: "1x Loop",
          summary: "Normal speed looping playback from start",
          params: { playbackRate: 1.0, loop: true, paused: false, frameIndex: 0 },
        },
        {
          id: "slow_motion",
          label: "0.25x Slow-Mo",
          summary: "Quarter-speed inspection playback",
          params: { playbackRate: 0.25, loop: true, paused: false },
        },
      ],
    };
  }

  public get frameCount(): number {
    return this.stream.frames.length;
  }

  public get currentFrameIndex(): number {
    return this.cursor;
  }

  public play(): void {
    this.paused = false;
  }

  public pause(): void {
    this.paused = true;
  }

  public seek(frameIndex: number): void {
    const n = this.stream.frames.length;
    if (n === 0) {
      this.cursor = 0;
      this.fractionalFrames = 0;
      return;
    }
    const clamped = Math.max(0, Math.min(n - 1, Math.floor(frameIndex)));
    this.cursor = clamped;
    this.fractionalFrames = 0;
  }

  public seekTime(t: number): void {
    const frames = this.stream.frames;
    if (frames.length === 0) return;
    let best = 0;
    let bestDiff = Math.abs(frames[0]!.t - t);
    for (let i = 1; i < frames.length; i++) {
      const d = Math.abs(frames[i]!.t - t);
      if (d < bestDiff) {
        bestDiff = d;
        best = i;
      }
    }
    this.seek(best);
  }

  public getParams(): Readonly<BinaryReplayParams> {
    return {
      playbackRate: this.playbackRate,
      loop: this.loop,
      paused: this.paused,
      frameIndex: this.cursor,
    };
  }

  public setParams(patch: Partial<BinaryReplayParams>): void {
    if (patch.playbackRate !== undefined && Number.isFinite(patch.playbackRate)) {
      this.playbackRate = Math.max(0, patch.playbackRate);
    }
    if (patch.loop !== undefined) {
      this.loop = Boolean(patch.loop);
    }
    if (patch.paused !== undefined) {
      this.paused = Boolean(patch.paused);
    }
    if (patch.frameIndex !== undefined && Number.isFinite(patch.frameIndex)) {
      this.seek(patch.frameIndex);
    }
  }

  public applyPreset(presetId: string): void {
    const preset = this.spec.presets.find((p) => p.id === presetId);
    if (preset !== undefined) {
      this.setParams(preset.params);
    }
  }

  public reset(): void {
    this.seek(0);
  }

  public step(dt: number): void {
    const n = this.stream.frames.length;
    if (n <= 1 || this.paused || dt <= 0 || this.playbackRate <= 0) return;

    this.fractionalFrames += dt * this.fps * this.playbackRate;
    const advance = Math.floor(this.fractionalFrames);
    if (advance <= 0) return;
    this.fractionalFrames -= advance;

    const next = this.cursor + advance;
    if (this.loop) {
      this.cursor = next % n;
    } else if (next >= n - 1) {
      this.cursor = n - 1;
      this.fractionalFrames = 0;
    } else {
      this.cursor = next;
    }
  }

  public setTermEnabled(_termId: string, _enabled: boolean): void {
    // Static replay is read-only; term ablations require a live simulation backend.
  }

  public getProvenance(): ProvenanceSummary {
    return this.stream.metadata.provenance ?? DEFAULT_REPLAY_PROVENANCE;
  }

  public getEnergyBreakdown(): EnergyBreakdown {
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

  public getTermBreakdown(targetId: number | null = null): UiTermBreakdown {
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

  /** Return the current decoded zero-copy {@link WorldFrameSoA}. */
  public getSoAFrame(): WorldFrameSoA {
    const frame = this.stream.frames[this.cursor];
    if (frame === undefined) {
      return {
        frameId: 0,
        t: 0,
        count: 0,
        x: new Float32Array(0),
        y: new Float32Array(0),
        vx: new Float32Array(0),
        vy: new Float32Array(0),
        bx: new Float32Array(0),
        by: new Float32Array(0),
        sx: new Float32Array(0),
        sy: new Float32Array(0),
        sigma2: new Float32Array(0),
        empowerment: new Float32Array(0),
        maskGap: new Float32Array(0),
        gate: new Float32Array(0),
        edgeCount: 0,
      };
    }
    return frame;
  }

  public getFrame(): WorldFrame {
    const soa = this.getSoAFrame();
    const arenaRadius = soa.arenaRadius ?? this.stream.metadata.arenaRadius ?? 1.0;
    const commCutActive = soa.commCutActive ?? this.stream.metadata.commCutActive ?? false;
    const includeAoS = soa.count <= this.aosThreshold;
    return {
      t: soa.t,
      frameId: soa.frameId,
      arenaRadius,
      commCutActive,
      soa,
      agents: includeAoS ? worldFrameSoAToAgents(soa) : [],
      edges: includeAoS ? worldFrameSoAToEdges(soa) : [],
      metrics: summarizeWorldFrameSoA(soa, "replay"),
    };
  }
}
