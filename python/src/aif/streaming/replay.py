"""Multi-frame `.bin` binary replay stream recorder & reader (`AIFR` container).

Byte-for-byte compatible with `packages/aif-ts/src/runtime/replaySession.ts`
(`encodeBinaryReplayStream` / `decodeBinaryReplayStream` / `BinaryReplaySession`):

- 16-byte little-endian stream header (`struct.Struct("<IHHII")`):
    - offset  0 (uint32, 4B): `magic`          = `0x41494652` ("AIFR")
    - offset  4 (uint16, 2B): `version`        = `1`
    - offset  6 (uint16, 2B): `flags`          = `0`
    - offset  8 (uint32, 4B): `frameCount`
    - offset 12 (uint32, 4B): `metaByteLength` (exact UTF-8 JSON bytes)
- Optional UTF-8 JSON metadata (`metaByteLength` bytes) padded with 0..3 zero bytes
  to 4-byte alignment (`16 + align4(metaByteLength)`).
- Followed by `frameCount` back-to-back `AIF1` binary `WorldFrameSoA` frames.

`decode_binary_replay_stream()` also transparently accepts raw back-to-back `AIF1`
frames without an `AIFR` header.
"""

from __future__ import annotations

import json
import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aif.streaming.protocol import (
    AIF_FRAME_HEADER_BYTES,
    AIF_FRAME_MAGIC,
    WorldFrameSoA,
    decode_binary_frame_header,
    decode_world_frame_binary,
    encode_world_frame_binary,
)

AIF_REPLAY_MAGIC: int = 0x41494652  # "AIFR" as uint32 LE
AIF_REPLAY_VERSION: int = 1
AIF_REPLAY_HEADER_BYTES: int = 16

REPLAY_HEADER_STRUCT = struct.Struct("<IHHII")
assert REPLAY_HEADER_STRUCT.size == AIF_REPLAY_HEADER_BYTES


def _align4(n: int) -> int:
    return (n + 3) & ~3


@dataclass(frozen=True)
class BinaryReplayStream:
    """Decoded multi-frame `.bin` replay stream matching `aif-ts` `BinaryReplayStream`."""

    metadata: dict[str, Any]
    frames: list[WorldFrameSoA]
    frame_offsets: list[int]
    total_byte_length: int


def encode_binary_replay_stream(
    frames: list[WorldFrameSoA] | tuple[WorldFrameSoA, ...] | list[bytes],
    metadata: dict[str, Any] | None = None,
    *,
    quantized_int16: bool = False,
) -> bytes:
    """Encode `WorldFrameSoA` frames (or pre-encoded `AIF1` byte frames) into an `AIFR` `.bin` blob."""
    meta_dict = metadata or {}
    if meta_dict:
        meta_bytes = json.dumps(meta_dict, separators=(",", ":"), allow_nan=False).encode("utf-8")
    else:
        meta_bytes = b""
    meta_padded = _align4(len(meta_bytes))
    pad = b"\x00" * (meta_padded - len(meta_bytes))

    encoded_frames: list[bytes] = []
    for item in frames:
        if isinstance(item, (bytes, bytearray, memoryview)):
            raw = bytes(item)
            # Validate header so corrupt chunks cannot slip into an AIFR container
            decode_binary_frame_header(raw)
            encoded_frames.append(raw)
        else:
            encoded_frames.append(encode_world_frame_binary(item, quantized_int16=quantized_int16))

    header = REPLAY_HEADER_STRUCT.pack(
        AIF_REPLAY_MAGIC,
        AIF_REPLAY_VERSION,
        0,
        len(encoded_frames) & 0xFFFFFFFF,
        len(meta_bytes) & 0xFFFFFFFF,
    )
    return b"".join([header, meta_bytes, pad, *encoded_frames])


def decode_binary_replay_stream(
    data: bytes | bytearray | memoryview,
    *,
    copy: bool = True,
) -> BinaryReplayStream:
    """Decode an `AIFR` `.bin` container or raw back-to-back `AIF1` frames."""
    buf = memoryview(data)
    total = buf.nbytes
    if total < 4:
        raise ValueError(f"Binary replay buffer too short ({total} bytes).")

    (magic,) = struct.unpack_from("<I", buf, 0)
    metadata: dict[str, Any] = {}
    expected_count: int | None = None
    offset = 0

    if magic == AIF_REPLAY_MAGIC:
        if total < AIF_REPLAY_HEADER_BYTES:
            raise ValueError(
                f"AIFR replay header truncated: expected {AIF_REPLAY_HEADER_BYTES} bytes, got {total}."
            )
        _, version, _flags, expected_count, meta_len = REPLAY_HEADER_STRUCT.unpack_from(buf, 0)
        if version != AIF_REPLAY_VERSION:
            raise ValueError(
                f"Unsupported AIFR replay version: expected {AIF_REPLAY_VERSION}, got {version}."
            )
        meta_padded = _align4(meta_len)
        if AIF_REPLAY_HEADER_BYTES + meta_padded > total:
            raise ValueError(
                f"AIFR replay metadata exceeds buffer length "
                f"({AIF_REPLAY_HEADER_BYTES + meta_padded} > {total})."
            )
        if meta_len > 0:
            raw_meta = bytes(buf[AIF_REPLAY_HEADER_BYTES : AIF_REPLAY_HEADER_BYTES + meta_len])
            parsed = json.loads(raw_meta.decode("utf-8"))
            if isinstance(parsed, dict):
                metadata = parsed
        offset = AIF_REPLAY_HEADER_BYTES + meta_padded
    elif magic != AIF_FRAME_MAGIC:
        raise ValueError(
            f"Invalid binary replay magic: expected 0x{AIF_REPLAY_MAGIC:08x} ('AIFR') or "
            f"0x{AIF_FRAME_MAGIC:08x} ('AIF1'), got 0x{magic:08x}."
        )

    grid_half_extent = (
        float(metadata["gridHalfExtent"]) if "gridHalfExtent" in metadata else None
    )
    arena_radius = float(metadata["arenaRadius"]) if "arenaRadius" in metadata else None
    comm_cut_active = bool(metadata["commCutActive"]) if "commCutActive" in metadata else None

    frames: list[WorldFrameSoA] = []
    offsets: list[int] = []

    while offset < total:
        if expected_count is not None and len(frames) >= expected_count:
            break
        remaining = total - offset
        if remaining < AIF_FRAME_HEADER_BYTES:
            raise ValueError(
                f"Truncated trailing frame header at byte offset {offset} ({remaining} bytes remaining)."
            )
        header = decode_binary_frame_header(buf[offset:])
        if offset + header.expected_byte_length > total:
            raise ValueError(
                f"Truncated frame #{len(frames)} at byte offset {offset}: "
                f"expected {header.expected_byte_length} bytes, only {remaining} available."
            )
        frame_slice = buf[offset : offset + header.expected_byte_length]
        offsets.append(offset)
        frames.append(
            decode_world_frame_binary(
                frame_slice,
                copy=copy,
                grid_half_extent=grid_half_extent,
                arena_radius=arena_radius,
                comm_cut_active=comm_cut_active,
            )
        )
        offset += header.expected_byte_length

    if expected_count is not None and len(frames) != expected_count:
        raise ValueError(
            f"AIFR replay stream declared {expected_count} frames, but buffer contained {len(frames)}."
        )

    return BinaryReplayStream(
        metadata=metadata,
        frames=frames,
        frame_offsets=offsets,
        total_byte_length=total,
    )


class BinaryReplayRecorder:
    """Bounded in-memory `.bin` frame recorder for live WebSocket & offline JAX runs."""

    def __init__(
        self,
        *,
        max_frames: int = 600,
        metadata: dict[str, Any] | None = None,
        quantized_int16: bool = False,
    ) -> None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        self.max_frames = int(max_frames)
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self.quantized_int16 = bool(quantized_int16)
        self._raw_frames: deque[bytes] = deque(maxlen=self.max_frames)

    def __len__(self) -> int:
        return len(self._raw_frames)

    def record(self, frame: WorldFrameSoA | bytes) -> bytes:
        """Append one `WorldFrameSoA` (or already-encoded `AIF1` frame bytes) to the ring buffer."""
        if isinstance(frame, (bytes, bytearray, memoryview)):
            raw = bytes(frame)
        else:
            raw = encode_world_frame_binary(frame, quantized_int16=self.quantized_int16)
        self._raw_frames.append(raw)
        return raw

    def clear(self) -> None:
        self._raw_frames.clear()

    def to_bytes(
        self,
        *,
        metadata: dict[str, Any] | None = None,
        max_frames: int | None = None,
    ) -> bytes:
        """Export recorded frames (optionally the most recent `max_frames`) as an `AIFR` `.bin` blob."""
        frames_list = list(self._raw_frames)
        if max_frames is not None and max_frames > 0:
            frames_list = frames_list[-int(max_frames) :]
        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        return encode_binary_replay_stream(frames_list, metadata=merged_meta)

    def save(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
        max_frames: int | None = None,
    ) -> int:
        """Write an `AIFR` `.bin` replay file to disk and return its byte length."""
        blob = self.to_bytes(metadata=metadata, max_frames=max_frames)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        return len(blob)


class BinaryReplayReader:
    """Convenience reader over an `AIFR` or raw `AIF1` `.bin` replay file."""

    def __init__(self, stream: BinaryReplayStream) -> None:
        self._stream = stream

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, *, copy: bool = True) -> BinaryReplayReader:
        return cls(decode_binary_replay_stream(data, copy=copy))

    @classmethod
    def from_file(cls, path: str | Path, *, copy: bool = True) -> BinaryReplayReader:
        raw = Path(path).read_bytes()
        return cls.from_bytes(raw, copy=copy)

    @property
    def metadata(self) -> dict[str, Any]:
        return self._stream.metadata

    @property
    def frame_offsets(self) -> list[int]:
        return self._stream.frame_offsets

    @property
    def total_byte_length(self) -> int:
        return self._stream.total_byte_length

    def __len__(self) -> int:
        return len(self._stream.frames)

    def __getitem__(self, index: int) -> WorldFrameSoA:
        return self._stream.frames[index]

    def __iter__(self):
        return iter(self._stream.frames)
