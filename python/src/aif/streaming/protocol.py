"""Byte-for-byte binary `WorldFrameSoA` wire protocol and JSON control/inspect schemas.

Locked byte-for-byte against `packages/aif-ts/src/runtime/{protocol,binaryFrame}.ts`:

1. Fixed 32-byte little-endian header (`struct.Struct("<IHHIfIIII")`):
   - offset  0 (uint32, 4B): `magic`      = `0x41494631` ("AIF1")
   - offset  4 (uint16, 2B): `version`    = `1`
   - offset  6 (uint16, 2B): `flags`      = bit0: hasGrid, bit1: hasEdges, bit2: quantizedInt16
   - offset  8 (uint32, 4B): `frameId`
   - offset 12 (float32,4B): `t`
   - offset 16 (uint32, 4B): `agentCount` (`N`)
   - offset 20 (uint32, 4B): `gridN`      (grid cells = `gridN * gridN`, 0 when `!hasGrid`)
   - offset 24 (uint32, 4B): `edgeCount`  (`E`, 0 when `!hasEdges`)
   - offset 28 (uint32, 4B): `reserved`   = `0`

2. Agent SoA payload (byte 32+, exact 12-channel order):
   `x, y, vx, vy, bx, by, sx, sy, sigma2, empowerment, maskGap, gate`
   - `quantizedInt16 == 0`: `12 * N` LE `float32` (`48 * N` B).
   - `quantizedInt16 == 1`: 12 `(min: f32, scale: f32)` pairs (96 B) + `12 * N` LE `int16`
     (`24 * N` B), decoded via `min + (q + 32768) * scale`.

3. Optional `SpatialGridField` payload (`(flags & 1) and gridN > 0`):
   4 contiguous LE `float32` arrays of length `gridN^2` in order `zx, zy, lambda, alpha`.

4. Optional top-K sparse edge payload (`(flags & 2) and edgeCount > 0`):
   `edgeSrc: uint32[E]`, `edgeDst: uint32[E]`, `edgeWeight: float32[E]` (`12 * E` B).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from aif.streaming.jax_field import JaxFieldConfig, JaxSocialFieldEngine

# ---------------------------------------------------------------------------
# Locked Binary Wire Constants
# ---------------------------------------------------------------------------

AIF_FRAME_MAGIC: int = 0x41494631  # "AIF1" as uint32 LE
AIF_FRAME_VERSION: int = 1
AIF_FRAME_HEADER_BYTES: int = 32

AIF_FRAME_FLAG_HAS_GRID: int = 1 << 0  # 0x0001
AIF_FRAME_FLAG_HAS_EDGES: int = 1 << 1  # 0x0002
AIF_FRAME_FLAG_QUANTIZED_INT16: int = 1 << 2  # 0x0004

AIF_AGENT_FIELD_NAMES: tuple[str, ...] = (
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
)
_AGENT_ATTR_NAMES: tuple[str, ...] = (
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
    "mask_gap",
    "gate",
)
AIF_AGENT_FIELD_COUNT: int = 12

AIF_GRID_CHANNEL_NAMES: tuple[str, ...] = ("zx", "zy", "lambda", "alpha")
AIF_GRID_CHANNEL_COUNT: int = 4

HEADER_STRUCT = struct.Struct("<IHHIfIIII")
QUANT_HEADER_BYTES: int = AIF_AGENT_FIELD_COUNT * 8  # 96 B

assert HEADER_STRUCT.size == AIF_FRAME_HEADER_BYTES


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinaryFrameHeader:
    """Decoded 32-byte little-endian binary frame header."""

    magic: int
    version: int
    flags: int
    has_grid: bool
    has_edges: bool
    quantized_int16: bool
    frame_id: int
    t: float
    agent_count: int
    grid_n: int
    edge_count: int
    reserved: int
    expected_byte_length: int


@dataclass
class WorldGridFieldSoA:
    """Zero-copy Float32 SpatialGridField channels matching `aif-ts` `WorldGridFieldSoA`."""

    grid_n: int
    zx: np.ndarray
    zy: np.ndarray
    lambda_: np.ndarray
    alpha: np.ndarray
    half_extent: float | None = None


@dataclass
class WorldFrameSoA:
    """Packed Struct-of-Arrays simulation frame matching `aif-ts` `WorldFrameSoA`."""

    frame_id: int
    t: float
    count: int
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    bx: np.ndarray
    by: np.ndarray
    sx: np.ndarray
    sy: np.ndarray
    sigma2: np.ndarray
    empowerment: np.ndarray
    mask_gap: np.ndarray
    gate: np.ndarray
    grid: WorldGridFieldSoA | None = None
    edge_count: int = 0
    edge_src: np.ndarray | None = None
    edge_dst: np.ndarray | None = None
    edge_weight: np.ndarray | None = None
    arena_radius: float | None = None
    comm_cut_active: bool | None = None


# ---------------------------------------------------------------------------
# Binary Frame Size, Header, Encode & Decode
# ---------------------------------------------------------------------------


def compute_binary_frame_byte_length(
    agent_count: int,
    grid_n: int,
    edge_count: int,
    flags: int,
) -> int:
    """Compute exact wire byte length of an `AIF1` binary `WorldFrameSoA` frame."""
    quantized = (flags & AIF_FRAME_FLAG_QUANTIZED_INT16) != 0
    has_grid = (flags & AIF_FRAME_FLAG_HAS_GRID) != 0 and grid_n > 0
    has_edges = (flags & AIF_FRAME_FLAG_HAS_EDGES) != 0 and edge_count > 0

    agent_bytes = (
        QUANT_HEADER_BYTES + AIF_AGENT_FIELD_COUNT * agent_count * 2
        if quantized
        else AIF_AGENT_FIELD_COUNT * agent_count * 4
    )
    grid_bytes = AIF_GRID_CHANNEL_COUNT * grid_n * grid_n * 4 if has_grid else 0
    edge_bytes = edge_count * 12 if has_edges else 0
    return AIF_FRAME_HEADER_BYTES + agent_bytes + grid_bytes + edge_bytes


def decode_binary_frame_header(data: bytes | bytearray | memoryview) -> BinaryFrameHeader:
    """Parse and validate the fixed 32-byte `AIF1` little-endian header."""
    buf = memoryview(data)
    if buf.nbytes < AIF_FRAME_HEADER_BYTES:
        raise ValueError(
            f"Binary WorldFrameSoA truncated: expected at least {AIF_FRAME_HEADER_BYTES} bytes, "
            f"got {buf.nbytes}."
        )
    magic, version, flags, frame_id, t, agent_count, grid_n, edge_count, reserved = (
        HEADER_STRUCT.unpack_from(buf, 0)
    )
    if magic != AIF_FRAME_MAGIC:
        raise ValueError(
            f"Invalid WorldFrameSoA magic: expected 0x{AIF_FRAME_MAGIC:08x}, got 0x{magic:08x}."
        )
    if version != AIF_FRAME_VERSION:
        raise ValueError(
            f"Unsupported WorldFrameSoA wire version: expected {AIF_FRAME_VERSION}, got {version}."
        )
    has_grid = (flags & AIF_FRAME_FLAG_HAS_GRID) != 0 and grid_n > 0
    has_edges = (flags & AIF_FRAME_FLAG_HAS_EDGES) != 0 and edge_count > 0
    quantized = (flags & AIF_FRAME_FLAG_QUANTIZED_INT16) != 0
    expected = compute_binary_frame_byte_length(agent_count, grid_n, edge_count, flags)
    return BinaryFrameHeader(
        magic=magic,
        version=version,
        flags=flags,
        has_grid=has_grid,
        has_edges=has_edges,
        quantized_int16=quantized,
        frame_id=frame_id,
        t=float(t),
        agent_count=agent_count,
        grid_n=grid_n,
        edge_count=edge_count,
        reserved=reserved,
        expected_byte_length=expected,
    )


def _as_le_f32(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype="<f4").ravel()
    if a.size < expected_len:
        raise ValueError(f"Channel {name!r} has length {a.size} < expected {expected_len}.")
    return a[:expected_len]


def _as_le_u32(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype="<u4").ravel()
    if a.size < expected_len:
        raise ValueError(f"Array {name!r} has length {a.size} < expected {expected_len}.")
    return a[:expected_len]


def encode_world_frame_binary(
    frame: WorldFrameSoA,
    *,
    quantized_int16: bool = False,
    reserved: int = 0,
) -> bytes:
    """Encode a `WorldFrameSoA` into the exact little-endian `AIF1` wire format."""
    n = int(frame.count)
    if n < 0:
        raise ValueError(f"agent count must be >= 0, got {n}")

    has_grid = frame.grid is not None and frame.grid.grid_n > 0
    grid_n = int(frame.grid.grid_n) if has_grid and frame.grid is not None else 0
    grid_cells = grid_n * grid_n

    has_edges = (
        int(frame.edge_count) > 0
        and frame.edge_src is not None
        and frame.edge_dst is not None
        and frame.edge_weight is not None
    )
    edge_count = int(frame.edge_count) if has_edges else 0

    flags = 0
    if has_grid:
        flags |= AIF_FRAME_FLAG_HAS_GRID
    if has_edges:
        flags |= AIF_FRAME_FLAG_HAS_EDGES
    if quantized_int16:
        flags |= AIF_FRAME_FLAG_QUANTIZED_INT16

    channels = [
        _as_le_f32(getattr(frame, attr), n, wire_name)
        for attr, wire_name in zip(_AGENT_ATTR_NAMES, AIF_AGENT_FIELD_NAMES, strict=True)
    ]

    parts: list[bytes] = [
        HEADER_STRUCT.pack(
            AIF_FRAME_MAGIC,
            AIF_FRAME_VERSION,
            flags,
            int(frame.frame_id) & 0xFFFFFFFF,
            float(frame.t),
            n & 0xFFFFFFFF,
            grid_n & 0xFFFFFFFF,
            edge_count & 0xFFFFFFFF,
            int(reserved) & 0xFFFFFFFF,
        )
    ]

    if not quantized_int16:
        for ch in channels:
            parts.append(ch.tobytes())
    else:
        q_meta = np.empty((AIF_AGENT_FIELD_COUNT, 2), dtype="<f4")
        q_arrays: list[np.ndarray] = []
        for idx, ch in enumerate(channels):
            if n == 0:
                min_f32 = np.float32(0.0)
                scale_f32 = np.float32(0.0)
                q_arr = np.empty(0, dtype="<i2")
            else:
                lo = float(np.min(ch))
                hi = float(np.max(ch))
                if not (np.isfinite(lo) and np.isfinite(hi)):
                    lo, hi = 0.0, 0.0
                min_f32 = np.float32(lo)
                span = np.float32(hi) - min_f32
                scale_f32 = np.float32(float(span) / 65535.0) if float(span) > 0.0 else np.float32(0.0)
                if float(scale_f32) > 0.0:
                    inv_scale = 1.0 / float(scale_f32)
                    u = np.rint((ch.astype(np.float64) - float(min_f32)) * inv_scale)
                    u = np.clip(u, 0.0, 65535.0).astype(np.int32)
                    q_arr = (u - 32768).astype("<i2")
                else:
                    q_arr = np.full(n, -32768, dtype="<i2")
            q_meta[idx, 0] = min_f32
            q_meta[idx, 1] = scale_f32
            q_arrays.append(q_arr)
        parts.append(q_meta.tobytes())
        for q_arr in q_arrays:
            parts.append(q_arr.tobytes())

    if has_grid and frame.grid is not None:
        parts.append(_as_le_f32(frame.grid.zx, grid_cells, "grid.zx").tobytes())
        parts.append(_as_le_f32(frame.grid.zy, grid_cells, "grid.zy").tobytes())
        parts.append(_as_le_f32(frame.grid.lambda_, grid_cells, "grid.lambda").tobytes())
        parts.append(_as_le_f32(frame.grid.alpha, grid_cells, "grid.alpha").tobytes())

    if has_edges:
        assert frame.edge_src is not None and frame.edge_dst is not None and frame.edge_weight is not None
        parts.append(_as_le_u32(frame.edge_src, edge_count, "edgeSrc").tobytes())
        parts.append(_as_le_u32(frame.edge_dst, edge_count, "edgeDst").tobytes())
        parts.append(_as_le_f32(frame.edge_weight, edge_count, "edgeWeight").tobytes())

    return b"".join(parts)


def decode_world_frame_binary(
    data: bytes | bytearray | memoryview,
    *,
    copy: bool = True,
    grid_half_extent: float | None = None,
    arena_radius: float | None = None,
    comm_cut_active: bool | None = None,
) -> WorldFrameSoA:
    """Decode an `AIF1` binary `WorldFrameSoA` buffer into NumPy float32/uint32 arrays."""
    buf = memoryview(data)
    header = decode_binary_frame_header(buf)
    if buf.nbytes < header.expected_byte_length:
        raise ValueError(
            f"Binary WorldFrameSoA payload truncated: expected {header.expected_byte_length} bytes, "
            f"got {buf.nbytes}."
        )

    n = header.agent_count
    offset = AIF_FRAME_HEADER_BYTES

    def take_f32(count: int) -> np.ndarray:
        nonlocal offset
        arr = np.frombuffer(buf, dtype="<f4", count=count, offset=offset)
        offset += count * 4
        return np.array(arr, dtype=np.float32, copy=copy)

    def take_u32(count: int) -> np.ndarray:
        nonlocal offset
        arr = np.frombuffer(buf, dtype="<u4", count=count, offset=offset)
        offset += count * 4
        return np.array(arr, dtype=np.uint32, copy=copy)

    channels: list[np.ndarray] = []
    if not header.quantized_int16:
        for _ in range(AIF_AGENT_FIELD_COUNT):
            channels.append(take_f32(n))
    else:
        q_meta = np.frombuffer(buf, dtype="<f4", count=AIF_AGENT_FIELD_COUNT * 2, offset=offset).reshape(
            AIF_AGENT_FIELD_COUNT, 2
        )
        offset += QUANT_HEADER_BYTES
        for c in range(AIF_AGENT_FIELD_COUNT):
            q_vals = np.frombuffer(buf, dtype="<i2", count=n, offset=offset)
            offset += n * 2
            min_v = float(q_meta[c, 0])
            scale_v = float(q_meta[c, 1])
            dequant = (min_v + (q_vals.astype(np.float64) + 32768.0) * scale_v).astype(np.float32)
            channels.append(dequant)

    grid: WorldGridFieldSoA | None = None
    if header.has_grid:
        g_cells = header.grid_n * header.grid_n
        zx = take_f32(g_cells)
        zy = take_f32(g_cells)
        lam = take_f32(g_cells)
        alpha = take_f32(g_cells)
        grid = WorldGridFieldSoA(
            grid_n=header.grid_n,
            zx=zx,
            zy=zy,
            lambda_=lam,
            alpha=alpha,
            half_extent=grid_half_extent,
        )

    edge_src: np.ndarray | None = None
    edge_dst: np.ndarray | None = None
    edge_weight: np.ndarray | None = None
    edge_count = 0
    if header.has_edges:
        edge_count = header.edge_count
        edge_src = take_u32(edge_count)
        edge_dst = take_u32(edge_count)
        edge_weight = take_f32(edge_count)

    return WorldFrameSoA(
        frame_id=header.frame_id,
        t=header.t,
        count=n,
        x=channels[0],
        y=channels[1],
        vx=channels[2],
        vy=channels[3],
        bx=channels[4],
        by=channels[5],
        sx=channels[6],
        sy=channels[7],
        sigma2=channels[8],
        empowerment=channels[9],
        mask_gap=channels[10],
        gate=channels[11],
        grid=grid,
        edge_count=edge_count,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_weight=edge_weight,
        arena_radius=arena_radius,
        comm_cut_active=comm_cut_active,
    )


def world_frame_from_engine(
    engine: JaxSocialFieldEngine,
    *,
    include_grid: bool = True,
    include_edges: bool = True,
    max_edges: int = 512,
) -> WorldFrameSoA:
    """Build a `WorldFrameSoA` snapshot directly from a `JaxSocialFieldEngine`."""
    snap = engine.snapshot_soa_arrays(
        include_grid=include_grid,
        include_edges=include_edges,
        max_edges=max_edges,
    )
    grid: WorldGridFieldSoA | None = None
    if include_grid and snap["grid_n"] > 0:
        grid = WorldGridFieldSoA(
            grid_n=int(snap["grid_n"]),
            zx=snap["grid_zx"],
            zy=snap["grid_zy"],
            lambda_=snap["grid_lambda"],
            alpha=snap["grid_alpha"],
            half_extent=engine.half_extent,
        )
    edge_count = int(snap["edge_count"])
    return WorldFrameSoA(
        frame_id=int(snap["frame_id"]),
        t=float(snap["t"]),
        count=int(snap["count"]),
        x=snap["x"],
        y=snap["y"],
        vx=snap["vx"],
        vy=snap["vy"],
        bx=snap["bx"],
        by=snap["by"],
        sx=snap["sx"],
        sy=snap["sy"],
        sigma2=snap["sigma2"],
        empowerment=snap["empowerment"],
        mask_gap=snap["mask_gap"],
        gate=snap["gate"],
        grid=grid,
        edge_count=edge_count,
        edge_src=snap.get("edge_src") if edge_count > 0 else None,
        edge_dst=snap.get("edge_dst") if edge_count > 0 else None,
        edge_weight=snap.get("edge_weight") if edge_count > 0 else None,
        arena_radius=engine.config.arena_radius,
        comm_cut_active=engine.config.comm_cut,
    )


# ---------------------------------------------------------------------------
# JSON WebSocket Control & Inspection Schemas (Matching `aif-ts` `WsClientMessage` / `WsServerMessage`)
# ---------------------------------------------------------------------------

WS_CLIENT_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "hello",
        "setParams",
        "applyPreset",
        "setTermEnabled",
        "setCommCut",
        "inspectAgent",
        "verifyGradients",
        "pause",
        "resume",
        "step",
        "reset",
        "exportReplay",
    }
)

WS_SERVER_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "hello",
        "state",
        "termBreakdown",
        "gradientVerification",
        "metrics",
        "replayExported",
        "error",
    }
)

JAX_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "balanced_field",
        "label": "Balanced Social Field",
        "summary": "Equilibrium between empirical world sensing, social consensus, and identity.",
        "params": {
            "piWorld": 1.2,
            "piBms": 3.0,
            "piConformity": 2.2,
            "piAuth": 1.4,
            "kRing": 1.6,
            "commCut": False,
        },
    },
    {
        "id": "pimo_masking",
        "label": "PIMO Conformity Pressure",
        "summary": "High social conformity pressure vs personal identity anchor induces speech masking.",
        "params": {
            "piWorld": 0.8,
            "piSelf": 0.9,
            "piAuth": 0.7,
            "piConformity": 4.2,
            "piBms": 2.6,
            "commCut": False,
        },
    },
    {
        "id": "empirical_comm_cut",
        "label": "Atlas Tile 01: commCut",
        "summary": "Severs all inter-agent Markov-blanket trust channels while keeping world crafting active.",
        "params": {
            "piWorld": 1.8,
            "etaW": 2.2,
            "commCut": True,
        },
    },
)


def default_jax_model_spec_metadata(
    config: JaxFieldConfig,
    *,
    precision: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Build Layer-1 `ModelSpecMetadata` for Layer-3 `SchemaSidebar` over WebSocket."""
    prec_tag = "f32" if precision == "float32" else "f64" if precision == "float64" else str(config.precision)
    backend_tag = f" {backend.upper()}" if backend else ""
    return {
        "id": "jax_social_field_tier4",
        "label": "Tier-4 JAX Social Field (Local Python)",
        "levelBadge": f"Tier-4 JAX{backend_tag} {prec_tag}",
        "mode": "realtime-vfe",
        "defaults": config.to_wire_dict(),
        "parameters": [
            {
                "key": "piWorld",
                "kind": "number",
                "label": "World Precision (Pi_w)",
                "group": "Sensory & World",
                "min": 0.0,
                "max": 5.0,
                "step": 0.1,
                "provenance": "T0_PURE_AIF",
            },
            {
                "key": "etaW",
                "kind": "number",
                "label": "World Crafting Rate (eta_W)",
                "group": "Sensory & World",
                "min": 0.0,
                "max": 4.0,
                "step": 0.1,
                "provenance": "T1_WORLD_PHYSICS",
            },
            {
                "key": "lambdaBase",
                "kind": "number",
                "label": "World Stubbornness (lambda)",
                "group": "Sensory & World",
                "min": 0.1,
                "max": 3.0,
                "step": 0.1,
                "provenance": "T1_WORLD_PHYSICS",
            },
            {
                "key": "piBms",
                "kind": "number",
                "label": "Social BMS Precision (Pi_bms)",
                "group": "Social Coupling",
                "min": 0.0,
                "max": 6.0,
                "step": 0.1,
                "provenance": "T0_PURE_AIF",
            },
            {
                "key": "piConformity",
                "kind": "number",
                "label": "Speech Conformity (Pi_c)",
                "group": "Social Coupling",
                "min": 0.0,
                "max": 6.0,
                "step": 0.1,
                "provenance": "T0_PURE_AIF",
            },
            {
                "key": "piAuth",
                "kind": "number",
                "label": "Authenticity Precision (Pi_auth)",
                "group": "Social Coupling",
                "min": 0.1,
                "max": 5.0,
                "step": 0.1,
                "provenance": "T0_PURE_AIF",
            },
            {
                "key": "kRing",
                "kind": "number",
                "label": "Conviction Ring Prior (k_ring)",
                "group": "Regime Priors",
                "min": 0.0,
                "max": 4.0,
                "step": 0.1,
                "provenance": "T2_REGIME_PRIOR",
            },
            {
                "key": "commCut",
                "kind": "boolean",
                "label": "commCut (Sever Social Channels)",
                "group": "Counterfactuals",
                "provenance": "T0_PURE_AIF",
            },
        ],
        "presets": list(JAX_PRESETS),
    }


def parse_client_message(raw_text: str) -> dict[str, Any]:
    """Parse and validate a JSON `WsClientMessage` from a WebSocket text frame."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON control message: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Control message must be a JSON object.")
    msg_type = parsed.get("type")
    if not isinstance(msg_type, str) or msg_type not in WS_CLIENT_MESSAGE_TYPES:
        raise ValueError(f"Unsupported client message type: {msg_type!r}")
    return parsed


def encode_server_message(payload: dict[str, Any]) -> str:
    """Serialize and validate a `WsServerMessage` dict to compact JSON text."""
    msg_type = payload.get("type")
    if not isinstance(msg_type, str) or msg_type not in WS_SERVER_MESSAGE_TYPES:
        raise ValueError(f"Unsupported server message type: {msg_type!r}")
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)
