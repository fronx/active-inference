/**
 * Byte-for-byte binary wire encoder and decoder for {@link WorldFrameSoA}.
 *
 * Wire layout (all fields little-endian, 4-byte aligned throughout):
 *
 * 1. Fixed 32-byte Header (Python `struct` format: `"<IHHIfIIII"`):
 *    - offset  0 (uint32, 4B): `magic`      = `0x41494631` ("AIF1")
 *    - offset  4 (uint16, 2B): `version`    = `1`
 *    - offset  6 (uint16, 2B): `flags`      = bit0: hasGrid, bit1: hasEdges, bit2: quantizedInt16
 *    - offset  8 (uint32, 4B): `frameId`
 *    - offset 12 (float32,4B): `t`
 *    - offset 16 (uint32, 4B): `agentCount` (`N`)
 *    - offset 20 (uint32, 4B): `gridN`      (grid cells = `gridN * gridN`, 0 when `!hasGrid`)
 *    - offset 24 (uint32, 4B): `edgeCount`  (`E`, 0 when `!hasEdges`)
 *    - offset 28 (uint32, 4B): `reserved`   = `0`
 *
 * 2. Agent SoA Payload (starts at byte 32; 12 contiguous channels in exact order):
 *    `x, y, vx, vy, bx, by, sx, sy, sigma2, empowerment, maskGap, gate`
 *    - If `quantizedInt16 == 0` (default): `12 * N` IEEE-754 LE `float32` (`48 * N` bytes).
 *    - If `quantizedInt16 == 1`: 12 `(min: float32, scale: float32)` pairs (96 bytes) followed by
 *      `12 * N` LE `int16` (`24 * N` bytes), decoded via `min + (q + 32768) * scale`.
 *
 * 3. Optional `SpatialGridField` Payload (iff `hasGrid && gridN > 0`):
 *    4 contiguous `float32` channels of length `G = gridN * gridN` (`16 * G` bytes):
 *    `zx, zy, lambda, alpha`
 *
 * 4. Optional Top-K Sparse Edge Payload (iff `hasEdges && edgeCount > 0`):
 *    - `edgeSrc`    : `edgeCount` LE `uint32`  (`4 * E` bytes)
 *    - `edgeDst`    : `edgeCount` LE `uint32`  (`4 * E` bytes)
 *    - `edgeWeight` : `edgeCount` LE `float32` (`4 * E` bytes)
 *    Total edge bytes: `12 * E`.
 */

import {
  AIF_AGENT_FIELD_COUNT,
  AIF_AGENT_FIELD_NAMES,
  AIF_FRAME_FLAG_HAS_EDGES,
  AIF_FRAME_FLAG_HAS_GRID,
  AIF_FRAME_FLAG_QUANTIZED_INT16,
  AIF_FRAME_HEADER_BYTES,
  AIF_FRAME_MAGIC,
  AIF_FRAME_VERSION,
  AIF_GRID_CHANNEL_COUNT,
  type WorldFrameSoA,
  type WorldGridFieldSoA,
} from "./protocol.js";

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;
const QUANT_HEADER_BYTES = AIF_AGENT_FIELD_COUNT * 8; // 12 * (min: f32, scale: f32) = 96 bytes

export interface BinaryFrameHeader {
  readonly magic: number;
  readonly version: number;
  readonly flags: number;
  readonly hasGrid: boolean;
  readonly hasEdges: boolean;
  readonly quantizedInt16: boolean;
  readonly frameId: number;
  readonly t: number;
  readonly agentCount: number;
  readonly gridN: number;
  readonly edgeCount: number;
  readonly reserved: number;
  readonly expectedByteLength: number;
}

export interface EncodeBinaryFrameOptions {
  /** Quantize the 12 agent channels to per-channel affine Int16 (default: `false`). */
  readonly quantizedInt16?: boolean;
  /** Override `reserved` header uint32 (default: `0`). */
  readonly reserved?: number;
}

export interface DecodeBinaryFrameOptions {
  /**
   * When `true` (default) and the input is uncompressed, little-endian, and 4-byte aligned,
   * returns zero-copy typed-array views over the input `ArrayBuffer`.
   * Set to `false` to always allocate detached copies.
   */
  readonly zeroCopy?: boolean;
  /** Optional `halfExtent` metadata to attach to decoded `grid`. */
  readonly gridHalfExtent?: number;
  /** Optional `arenaRadius` metadata to attach to decoded frame. */
  readonly arenaRadius?: number;
  /** Optional `commCutActive` metadata to attach to decoded frame. */
  readonly commCutActive?: boolean;
}

/**
 * Compute exact total byte length of a binary `WorldFrameSoA` frame from header dimensions.
 */
export function computeBinaryFrameByteLength(
  agentCount: number,
  gridN: number,
  edgeCount: number,
  flags: number,
): number {
  const quantized = (flags & AIF_FRAME_FLAG_QUANTIZED_INT16) !== 0;
  const hasGrid = (flags & AIF_FRAME_FLAG_HAS_GRID) !== 0 && gridN > 0;
  const hasEdges = (flags & AIF_FRAME_FLAG_HAS_EDGES) !== 0 && edgeCount > 0;

  const agentBytes = quantized
    ? QUANT_HEADER_BYTES + AIF_AGENT_FIELD_COUNT * agentCount * 2
    : AIF_AGENT_FIELD_COUNT * agentCount * 4;
  const gridBytes = hasGrid ? AIF_GRID_CHANNEL_COUNT * gridN * gridN * 4 : 0;
  const edgeBytes = hasEdges ? edgeCount * 12 : 0;

  return AIF_FRAME_HEADER_BYTES + agentBytes + gridBytes + edgeBytes;
}

function toBufferSlice(input: ArrayBuffer | ArrayBufferView): {
  buffer: ArrayBufferLike;
  byteOffset: number;
  byteLength: number;
} {
  if (input instanceof ArrayBuffer) {
    return { buffer: input, byteOffset: 0, byteLength: input.byteLength };
  }
  return {
    buffer: input.buffer,
    byteOffset: input.byteOffset,
    byteLength: input.byteLength,
  };
}

/**
 * Parse and validate only the 32-byte binary frame header without decoding payload arrays.
 */
export function decodeBinaryFrameHeader(input: ArrayBuffer | ArrayBufferView): BinaryFrameHeader {
  const { buffer, byteOffset, byteLength } = toBufferSlice(input);
  if (byteLength < AIF_FRAME_HEADER_BYTES) {
    throw new Error(
      `Binary WorldFrameSoA truncated: expected at least ${AIF_FRAME_HEADER_BYTES} bytes, got ${byteLength}.`,
    );
  }
  const view = new DataView(buffer, byteOffset, AIF_FRAME_HEADER_BYTES);
  const magic = view.getUint32(0, true);
  if (magic !== AIF_FRAME_MAGIC) {
    throw new Error(
      `Invalid WorldFrameSoA magic: expected 0x${AIF_FRAME_MAGIC.toString(16)}, got 0x${magic.toString(16)}.`,
    );
  }
  const version = view.getUint16(4, true);
  if (version !== AIF_FRAME_VERSION) {
    throw new Error(
      `Unsupported WorldFrameSoA wire version: expected ${AIF_FRAME_VERSION}, got ${version}.`,
    );
  }
  const flags = view.getUint16(6, true);
  const frameId = view.getUint32(8, true);
  const t = view.getFloat32(12, true);
  const agentCount = view.getUint32(16, true);
  const gridN = view.getUint32(20, true);
  const edgeCount = view.getUint32(24, true);
  const reserved = view.getUint32(28, true);

  const hasGrid = (flags & AIF_FRAME_FLAG_HAS_GRID) !== 0 && gridN > 0;
  const hasEdges = (flags & AIF_FRAME_FLAG_HAS_EDGES) !== 0 && edgeCount > 0;
  const quantizedInt16 = (flags & AIF_FRAME_FLAG_QUANTIZED_INT16) !== 0;

  const expectedByteLength = computeBinaryFrameByteLength(agentCount, gridN, edgeCount, flags);

  return {
    magic,
    version,
    flags,
    hasGrid,
    hasEdges,
    quantizedInt16,
    frameId,
    t,
    agentCount,
    gridN,
    edgeCount,
    reserved,
    expectedByteLength,
  };
}

function writeFloat32ArrayLE(
  dstBuffer: ArrayBuffer,
  dstView: DataView,
  byteOffset: number,
  src: Float32Array,
  count: number,
): number {
  if (IS_LITTLE_ENDIAN) {
    new Float32Array(dstBuffer, byteOffset, count).set(
      src.length === count ? src : src.subarray(0, count),
    );
  } else {
    for (let i = 0; i < count; i++) {
      dstView.setFloat32(byteOffset + i * 4, src[i]!, true);
    }
  }
  return byteOffset + count * 4;
}

function writeUint32ArrayLE(
  dstBuffer: ArrayBuffer,
  dstView: DataView,
  byteOffset: number,
  src: Uint32Array,
  count: number,
): number {
  if (IS_LITTLE_ENDIAN) {
    new Uint32Array(dstBuffer, byteOffset, count).set(
      src.length === count ? src : src.subarray(0, count),
    );
  } else {
    for (let i = 0; i < count; i++) {
      dstView.setUint32(byteOffset + i * 4, src[i]!, true);
    }
  }
  return byteOffset + count * 4;
}

function readFloat32ArrayLE(
  buffer: ArrayBufferLike,
  view: DataView,
  absByteOffset: number,
  relByteOffset: number,
  count: number,
  allowZeroCopy: boolean,
): Float32Array {
  if (allowZeroCopy && IS_LITTLE_ENDIAN && (absByteOffset & 3) === 0) {
    return new Float32Array(buffer, absByteOffset, count);
  }
  const out = new Float32Array(count);
  if (IS_LITTLE_ENDIAN && (absByteOffset & 3) === 0) {
    out.set(new Float32Array(buffer, absByteOffset, count));
  } else {
    for (let i = 0; i < count; i++) {
      out[i] = view.getFloat32(relByteOffset + i * 4, true);
    }
  }
  return out;
}

function readUint32ArrayLE(
  buffer: ArrayBufferLike,
  view: DataView,
  absByteOffset: number,
  relByteOffset: number,
  count: number,
  allowZeroCopy: boolean,
): Uint32Array {
  if (allowZeroCopy && IS_LITTLE_ENDIAN && (absByteOffset & 3) === 0) {
    return new Uint32Array(buffer, absByteOffset, count);
  }
  const out = new Uint32Array(count);
  if (IS_LITTLE_ENDIAN && (absByteOffset & 3) === 0) {
    out.set(new Uint32Array(buffer, absByteOffset, count));
  } else {
    for (let i = 0; i < count; i++) {
      out[i] = view.getUint32(relByteOffset + i * 4, true);
    }
  }
  return out;
}

/**
 * Encode a {@link WorldFrameSoA} into the locked little-endian binary wire format.
 */
export function encodeWorldFrameBinary(
  frame: WorldFrameSoA,
  options: EncodeBinaryFrameOptions = {},
): ArrayBuffer {
  const n = frame.count >>> 0;
  const grid = frame.grid;
  const hasGrid = grid !== undefined && grid.gridN > 0;
  const gridN = hasGrid ? grid.gridN >>> 0 : 0;
  const gridCells = gridN * gridN;

  const edgeCount = frame.edgeCount >>> 0;
  const hasEdges =
    edgeCount > 0 &&
    frame.edgeSrc !== undefined &&
    frame.edgeDst !== undefined &&
    frame.edgeWeight !== undefined;
  const effectiveEdgeCount = hasEdges ? edgeCount : 0;

  const quantized = options.quantizedInt16 === true;
  let flags = 0;
  if (hasGrid) flags |= AIF_FRAME_FLAG_HAS_GRID;
  if (hasEdges) flags |= AIF_FRAME_FLAG_HAS_EDGES;
  if (quantized) flags |= AIF_FRAME_FLAG_QUANTIZED_INT16;

  // Validate source array lengths upfront
  const agentChannels: readonly Float32Array[] = [
    frame.x,
    frame.y,
    frame.vx,
    frame.vy,
    frame.bx,
    frame.by,
    frame.sx,
    frame.sy,
    frame.sigma2,
    frame.empowerment,
    frame.maskGap,
    frame.gate,
  ];
  for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
    if (agentChannels[c]!.length < n) {
      throw new Error(
        `WorldFrameSoA channel "${AIF_AGENT_FIELD_NAMES[c]}" has length ${agentChannels[c]!.length} < agentCount ${n}.`,
      );
    }
  }
  if (hasGrid && grid !== undefined) {
    if (
      grid.zx.length < gridCells ||
      grid.zy.length < gridCells ||
      grid.lambda.length < gridCells ||
      grid.alpha.length < gridCells
    ) {
      throw new Error(
        `WorldFrameSoA grid channels must each have length >= gridN^2 (${gridCells}).`,
      );
    }
  }
  if (hasEdges) {
    if (
      frame.edgeSrc!.length < effectiveEdgeCount ||
      frame.edgeDst!.length < effectiveEdgeCount ||
      frame.edgeWeight!.length < effectiveEdgeCount
    ) {
      throw new Error(
        `WorldFrameSoA edge arrays must each have length >= edgeCount (${effectiveEdgeCount}).`,
      );
    }
  }

  const totalBytes = computeBinaryFrameByteLength(n, gridN, effectiveEdgeCount, flags);
  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);

  // 1. Fixed 32-byte little-endian header
  view.setUint32(0, AIF_FRAME_MAGIC, true);
  view.setUint16(4, AIF_FRAME_VERSION, true);
  view.setUint16(6, flags, true);
  view.setUint32(8, frame.frameId >>> 0, true);
  view.setFloat32(12, frame.t, true);
  view.setUint32(16, n, true);
  view.setUint32(20, gridN, true);
  view.setUint32(24, effectiveEdgeCount, true);
  view.setUint32(28, (options.reserved ?? 0) >>> 0, true);

  let offset: number = AIF_FRAME_HEADER_BYTES;

  // 2. Agent SoA payload
  if (!quantized) {
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      offset = writeFloat32ArrayLE(buffer, view, offset, agentChannels[c]!, n);
    }
  } else {
    const mins = new Float32Array(AIF_AGENT_FIELD_COUNT);
    const scales = new Float32Array(AIF_AGENT_FIELD_COUNT);
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      const ch = agentChannels[c]!;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = ch[i]!;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
        lo = 0;
        hi = 0;
      }
      const minF32 = Math.fround(lo);
      const span = Math.fround(hi) - minF32;
      const scaleF32 = span > 0 ? Math.fround(span / 65535) : 0;
      mins[c] = minF32;
      scales[c] = scaleF32;
      view.setFloat32(offset, minF32, true);
      view.setFloat32(offset + 4, scaleF32, true);
      offset += 8;
    }
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      const ch = agentChannels[c]!;
      const minVal = mins[c]!;
      const scaleVal = scales[c]!;
      const invScale = scaleVal > 0 ? 1.0 / scaleVal : 0.0;
      for (let i = 0; i < n; i++) {
        let u = invScale > 0 ? Math.round((ch[i]! - minVal) * invScale) : 0;
        if (u < 0) u = 0;
        else if (u > 65535) u = 65535;
        view.setInt16(offset + i * 2, u - 32768, true);
      }
      offset += n * 2;
    }
  }

  // 3. Optional SpatialGridField payload
  if (hasGrid && grid !== undefined) {
    offset = writeFloat32ArrayLE(buffer, view, offset, grid.zx, gridCells);
    offset = writeFloat32ArrayLE(buffer, view, offset, grid.zy, gridCells);
    offset = writeFloat32ArrayLE(buffer, view, offset, grid.lambda, gridCells);
    offset = writeFloat32ArrayLE(buffer, view, offset, grid.alpha, gridCells);
  }

  // 4. Optional top-K sparse edge payload
  if (hasEdges) {
    offset = writeUint32ArrayLE(buffer, view, offset, frame.edgeSrc!, effectiveEdgeCount);
    offset = writeUint32ArrayLE(buffer, view, offset, frame.edgeDst!, effectiveEdgeCount);
    offset = writeFloat32ArrayLE(buffer, view, offset, frame.edgeWeight!, effectiveEdgeCount);
  }

  return buffer;
}

/**
 * Decode a binary `WorldFrameSoA` buffer (zero-copy when aligned, little-endian, uncompressed).
 */
export function decodeWorldFrameBinary(
  input: ArrayBuffer | ArrayBufferView,
  options: DecodeBinaryFrameOptions = {},
): WorldFrameSoA {
  const { buffer, byteOffset, byteLength } = toBufferSlice(input);
  const header = decodeBinaryFrameHeader(input);

  if (byteLength < header.expectedByteLength) {
    throw new Error(
      `Binary WorldFrameSoA payload truncated: expected ${header.expectedByteLength} bytes, got ${byteLength}.`,
    );
  }

  const allowZeroCopy = options.zeroCopy ?? true;
  const view = new DataView(buffer, byteOffset, header.expectedByteLength);
  const n = header.agentCount;
  let relOffset: number = AIF_FRAME_HEADER_BYTES;

  const channels = new Array<Float32Array>(AIF_AGENT_FIELD_COUNT);
  if (!header.quantizedInt16) {
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      channels[c] = readFloat32ArrayLE(
        buffer,
        view,
        byteOffset + relOffset,
        relOffset,
        n,
        allowZeroCopy,
      );
      relOffset += n * 4;
    }
  } else {
    const mins = new Float32Array(AIF_AGENT_FIELD_COUNT);
    const scales = new Float32Array(AIF_AGENT_FIELD_COUNT);
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      mins[c] = view.getFloat32(relOffset, true);
      scales[c] = view.getFloat32(relOffset + 4, true);
      relOffset += 8;
    }
    for (let c = 0; c < AIF_AGENT_FIELD_COUNT; c++) {
      const out = new Float32Array(n);
      const minVal = mins[c]!;
      const scaleVal = scales[c]!;
      for (let i = 0; i < n; i++) {
        const q = view.getInt16(relOffset + i * 2, true);
        out[i] = minVal + (q + 32768) * scaleVal;
      }
      channels[c] = out;
      relOffset += n * 2;
    }
  }

  let grid: WorldGridFieldSoA | undefined;
  if (header.hasGrid) {
    const gridCells = header.gridN * header.gridN;
    const zx = readFloat32ArrayLE(
      buffer,
      view,
      byteOffset + relOffset,
      relOffset,
      gridCells,
      allowZeroCopy,
    );
    relOffset += gridCells * 4;
    const zy = readFloat32ArrayLE(
      buffer,
      view,
      byteOffset + relOffset,
      relOffset,
      gridCells,
      allowZeroCopy,
    );
    relOffset += gridCells * 4;
    const lambda = readFloat32ArrayLE(
      buffer,
      view,
      byteOffset + relOffset,
      relOffset,
      gridCells,
      allowZeroCopy,
    );
    relOffset += gridCells * 4;
    const alpha = readFloat32ArrayLE(
      buffer,
      view,
      byteOffset + relOffset,
      relOffset,
      gridCells,
      allowZeroCopy,
    );
    relOffset += gridCells * 4;
    grid = {
      gridN: header.gridN,
      ...(options.gridHalfExtent !== undefined ? { halfExtent: options.gridHalfExtent } : {}),
      zx,
      zy,
      lambda,
      alpha,
    };
  }

  let edgeSrc: Uint32Array | undefined;
  let edgeDst: Uint32Array | undefined;
  let edgeWeight: Float32Array | undefined;
  if (header.hasEdges) {
    const e = header.edgeCount;
    edgeSrc = readUint32ArrayLE(buffer, view, byteOffset + relOffset, relOffset, e, allowZeroCopy);
    relOffset += e * 4;
    edgeDst = readUint32ArrayLE(buffer, view, byteOffset + relOffset, relOffset, e, allowZeroCopy);
    relOffset += e * 4;
    edgeWeight = readFloat32ArrayLE(
      buffer,
      view,
      byteOffset + relOffset,
      relOffset,
      e,
      allowZeroCopy,
    );
    relOffset += e * 4;
  }

  return {
    frameId: header.frameId,
    t: header.t,
    count: n,
    x: channels[0]!,
    y: channels[1]!,
    vx: channels[2]!,
    vy: channels[3]!,
    bx: channels[4]!,
    by: channels[5]!,
    sx: channels[6]!,
    sy: channels[7]!,
    sigma2: channels[8]!,
    empowerment: channels[9]!,
    maskGap: channels[10]!,
    gate: channels[11]!,
    ...(grid !== undefined ? { grid } : {}),
    edgeCount: header.hasEdges ? header.edgeCount : 0,
    ...(edgeSrc !== undefined ? { edgeSrc, edgeDst, edgeWeight } : {}),
    ...(options.arenaRadius !== undefined ? { arenaRadius: options.arenaRadius } : {}),
    ...(options.commCutActive !== undefined ? { commCutActive: options.commCutActive } : {}),
  };
}
