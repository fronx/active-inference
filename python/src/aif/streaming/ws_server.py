"""Zero-dependency Python stdlib `asyncio` RFC-6455 WebSocket streaming server.

Streams packed little-endian binary `WorldFrameSoA` (`AIF1`) frames over RFC-6455
binary WebSocket frames while handling JSON control & inspection commands
(`WsClientMessage` / `WsServerMessage` from `aif.streaming.protocol`) over text frames.

Requires zero third-party networking libraries (`websockets`, `fastapi`, etc. are NOT used):
implemented cleanly using stdlib `asyncio`, `hashlib`, `base64`, `secrets`, and `struct`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import secrets
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aif.streaming.jax_field import JaxFieldConfig, JaxSocialFieldEngine
from aif.streaming.protocol import (
    JAX_PRESETS,
    default_jax_model_spec_metadata,
    encode_server_message,
    encode_world_frame_binary,
    parse_client_message,
    world_frame_from_engine,
)
from aif.streaming.replay import BinaryReplayRecorder

# ---------------------------------------------------------------------------
# RFC-6455 Constants & Framing Codec
# ---------------------------------------------------------------------------

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OPCODE_CONTINUATION = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA

_MAX_HTTP_HEADER_BYTES = 16 * 1024
_MAX_WS_PAYLOAD_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap


def compute_ws_accept_key(client_key: str) -> str:
    """Compute RFC-6455 `Sec-WebSocket-Accept` from `Sec-WebSocket-Key`."""
    digest = hashlib.sha1((client_key.strip() + _WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _xor_mask(payload: bytes, mask_key: bytes) -> bytes:
    """Fast RFC-6455 4-byte XOR masking/unmasking."""
    n = len(payload)
    if n == 0:
        return b""
    if n <= 256:
        m0, m1, m2, m3 = mask_key[0], mask_key[1], mask_key[2], mask_key[3]
        out = bytearray(n)
        for i in range(n):
            r = i & 3
            out[i] = payload[i] ^ (m0 if r == 0 else m1 if r == 1 else m2 if r == 2 else m3)
        return bytes(out)
    arr = np.frombuffer(payload, dtype=np.uint8)
    mask = np.frombuffer(mask_key, dtype=np.uint8)
    # Broadcast XOR over full 4-byte chunks + tail without allocating large mask copies
    full = (n // 4) * 4
    out_arr = np.empty(n, dtype=np.uint8)
    if full > 0:
        np.bitwise_xor(arr[:full].reshape(-1, 4), mask[None, :], out=out_arr[:full].reshape(-1, 4))
    if full < n:
        np.bitwise_xor(arr[full:], mask[: n - full], out=out_arr[full:])
    return out_arr.tobytes()


def encode_ws_frame(
    opcode: int,
    payload: bytes = b"",
    *,
    fin: bool = True,
    masked: bool = False,
    mask_key: bytes | None = None,
) -> bytes:
    """Encode a single RFC-6455 WebSocket frame (supports 7-bit, 16-bit, and 64-bit lengths)."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if masked else 0x00

    if length < 126:
        header = bytes([b0, mask_bit | length])
    elif length <= 0xFFFF:
        header = struct.pack("!BBH", b0, mask_bit | 126, length)
    else:
        header = struct.pack("!BBQ", b0, mask_bit | 127, length)

    if not masked:
        return header + payload

    key = mask_key if mask_key is not None else secrets.token_bytes(4)
    if len(key) != 4:
        raise ValueError("RFC-6455 mask_key must be exactly 4 bytes.")
    return header + key + _xor_mask(payload, key)


@dataclass(frozen=True)
class WebSocketFrame:
    """Single decoded RFC-6455 frame."""

    fin: bool
    opcode: int
    payload: bytes
    masked: bool


async def read_ws_frame(
    reader: asyncio.StreamReader,
    *,
    require_masked: bool = False,
    max_payload_bytes: int = _MAX_WS_PAYLOAD_BYTES,
) -> WebSocketFrame:
    """Read and decode one RFC-6455 frame from an `asyncio.StreamReader`."""
    head = await reader.readexactly(2)
    b0, b1 = head[0], head[1]
    fin = (b0 & 0x80) != 0
    opcode = b0 & 0x0F
    masked = (b1 & 0x80) != 0
    length = b1 & 0x7F

    if require_masked and not masked:
        raise ValueError("RFC-6455 violation: client frame must be masked.")

    if length == 126:
        (length,) = struct.unpack("!H", await reader.readexactly(2))
    elif length == 127:
        (length,) = struct.unpack("!Q", await reader.readexactly(8))

    if length > max_payload_bytes:
        raise ValueError(f"WebSocket frame payload too large ({length} > {max_payload_bytes}).")

    mask_key = await reader.readexactly(4) if masked else b""
    raw_payload = await reader.readexactly(length) if length > 0 else b""
    payload = _xor_mask(raw_payload, mask_key) if masked else raw_payload
    return WebSocketFrame(fin=fin, opcode=opcode, payload=payload, masked=masked)


async def read_ws_message(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    require_masked: bool = False,
    is_client: bool = False,
    max_payload_bytes: int = _MAX_WS_PAYLOAD_BYTES,
) -> tuple[int, bytes] | None:
    """Read one complete (possibly fragmented) RFC-6455 message; auto-replies to Ping.

    Returns `(opcode, payload)` for `OPCODE_TEXT` or `OPCODE_BINARY`, or `None` on Close/EOF.
    """
    fragments: list[bytes] = []
    msg_opcode: int | None = None
    total_len = 0

    while True:
        try:
            frame = await read_ws_frame(
                reader,
                require_masked=require_masked,
                max_payload_bytes=max_payload_bytes,
            )
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            return None

        if frame.opcode == OPCODE_CLOSE:
            # Echo close frame politely and signal disconnect
            try:
                writer.write(encode_ws_frame(OPCODE_CLOSE, frame.payload[:2], masked=is_client))
                await writer.drain()
            except OSError:
                pass
            return None

        if frame.opcode == OPCODE_PING:
            writer.write(encode_ws_frame(OPCODE_PONG, frame.payload, masked=is_client))
            await writer.drain()
            continue

        if frame.opcode == OPCODE_PONG:
            continue

        if frame.opcode in (OPCODE_TEXT, OPCODE_BINARY):
            if msg_opcode is not None:
                raise ValueError("Unexpected new data opcode during fragmented WebSocket message.")
            msg_opcode = frame.opcode
        elif frame.opcode == OPCODE_CONTINUATION:
            if msg_opcode is None:
                raise ValueError("Unexpected continuation frame without initial data frame.")
        else:
            raise ValueError(f"Unsupported RFC-6455 opcode: 0x{frame.opcode:x}")

        total_len += len(frame.payload)
        if total_len > max_payload_bytes:
            raise ValueError(f"Reassembled WebSocket message exceeds {max_payload_bytes} bytes.")
        fragments.append(frame.payload)

        if frame.fin:
            return msg_opcode, b"".join(fragments)


async def perform_server_handshake(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> str:
    """Validate an HTTP/1.1 WebSocket Upgrade request and reply with 101 Switching Protocols.

    Returns the requested URL path (e.g. `"/sim"` or `"/"`).
    """
    try:
        raw_req = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
        raise ValueError(f"Incomplete or oversized HTTP upgrade header: {exc}") from exc

    if len(raw_req) > _MAX_HTTP_HEADER_BYTES:
        raise ValueError("HTTP upgrade header too large.")

    lines = raw_req.decode("iso-8859-1").split("\r\n")
    if not lines or len(lines[0].split(" ")) < 2:
        raise ValueError("Malformed HTTP request line.")
    req_parts = lines[0].split(" ")
    method, path = req_parts[0], req_parts[1]
    if method != "GET":
        writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n")
        await writer.drain()
        raise ValueError(f"WebSocket upgrade requires GET, got {method!r}")

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    ws_key = headers.get("sec-websocket-key")
    upgrade = headers.get("upgrade", "").lower()
    if not ws_key or "websocket" not in upgrade:
        writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
        await writer.drain()
        raise ValueError("Missing Sec-WebSocket-Key or Upgrade: websocket header.")

    accept = compute_ws_accept_key(ws_key)
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    ).encode("ascii")
    writer.write(response)
    await writer.drain()
    return path


# ---------------------------------------------------------------------------
# Zero-Dependency Async RFC-6455 Client (for tests & Python tooling)
# ---------------------------------------------------------------------------


class AsyncWebSocketClient:
    """Minimal RFC-6455 async WebSocket client built purely on Python stdlib `asyncio`."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._closed = False

    @classmethod
    async def connect(
        cls,
        host: str,
        port: int,
        path: str = "/sim",
        *,
        limit: int = _MAX_WS_PAYLOAD_BYTES,
    ) -> AsyncWebSocketClient:
        reader, writer = await asyncio.open_connection(host, port, limit=limit)
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        expected_accept = compute_ws_accept_key(key)
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(req)
        await writer.drain()

        raw_resp = await reader.readuntil(b"\r\n\r\n")
        lines = raw_resp.decode("iso-8859-1").split("\r\n")
        if not lines or " 101 " not in lines[0]:
            writer.close()
            await writer.wait_closed()
            raise ConnectionError(f"WebSocket handshake failed: {lines[0] if lines else 'empty'}")

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get("sec-websocket-accept") != expected_accept:
            writer.close()
            await writer.wait_closed()
            raise ConnectionError("Invalid Sec-WebSocket-Accept returned by server.")

        return cls(reader, writer)

    async def send_text(self, text: str) -> None:
        self._writer.write(encode_ws_frame(OPCODE_TEXT, text.encode("utf-8"), masked=True))
        await self._writer.drain()

    async def send_json(self, obj: dict[str, Any]) -> None:
        import json

        await self.send_text(json.dumps(obj, separators=(",", ":")))

    async def send_binary(self, data: bytes) -> None:
        self._writer.write(encode_ws_frame(OPCODE_BINARY, data, masked=True))
        await self._writer.drain()

    async def send_ping(self, payload: bytes = b"ping") -> None:
        self._writer.write(encode_ws_frame(OPCODE_PING, payload, masked=True))
        await self._writer.drain()

    async def recv(self, timeout: float | None = 5.0) -> tuple[int, bytes] | None:
        coro = read_ws_message(self._reader, self._writer, require_masked=False, is_client=True)
        if timeout is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=timeout)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), masked=True))
            await self._writer.drain()
        except OSError:
            pass
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except OSError:
            pass

    async def __aenter__(self) -> AsyncWebSocketClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()


# ---------------------------------------------------------------------------
# Tier-4 Binary-WebSocket Streaming Server
# ---------------------------------------------------------------------------


class _ClientConn:
    __slots__ = ("reader", "writer", "write_lock", "inspected_agent_id", "closed")

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.write_lock = asyncio.Lock()
        self.inspected_agent_id: int | None = None
        self.closed = False

    async def send_frame(self, opcode: int, payload: bytes) -> bool:
        if self.closed:
            return False
        async with self.write_lock:
            if self.closed:
                return False
            try:
                self.writer.write(encode_ws_frame(opcode, payload, masked=False))
                await self.writer.drain()
                return True
            except (ConnectionError, OSError):
                self.closed = True
                return False

    async def send_json(self, msg: dict[str, Any]) -> bool:
        raw = encode_server_message(msg).encode("utf-8")
        return await self.send_frame(OPCODE_TEXT, raw)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.writer.write(encode_ws_frame(OPCODE_CLOSE, struct.pack("!H", 1000), masked=False))
            await self.writer.drain()
        except OSError:
            pass
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except OSError:
            pass


class Tier4WebSocketServer:
    """Async RFC-6455 binary + JSON streaming server for `JaxSocialFieldEngine`."""

    def __init__(
        self,
        engine: JaxSocialFieldEngine | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        target_fps: float = 30.0,
        include_grid: bool = True,
        include_edges: bool = True,
        max_edges: int = 512,
        quantized_int16: bool = False,
        start_paused: bool = False,
        replay_max_frames: int = 600,
        replay_dir: str | Path | None = None,
        metrics_every_n_frames: int = 8,
    ) -> None:
        self.engine = engine if engine is not None else JaxSocialFieldEngine()
        self.host = host
        self._requested_port = int(port)
        self.port: int = int(port)
        self.target_fps = max(1.0, float(target_fps))
        self.include_grid = bool(include_grid)
        self.include_edges = bool(include_edges)
        self.max_edges = int(max_edges)
        self.quantized_int16 = bool(quantized_int16)
        self.paused = bool(start_paused)
        self.replay_dir = Path(replay_dir) if replay_dir is not None else None
        self.metrics_every_n_frames = max(1, int(metrics_every_n_frames))

        self.recorder = BinaryReplayRecorder(
            max_frames=replay_max_frames,
            metadata=self._replay_metadata(),
            quantized_int16=self.quantized_int16,
        )
        self._presets_by_id: dict[str, dict[str, Any]] = {p["id"]: p for p in JAX_PRESETS}
        self._clients: set[_ClientConn] = set()
        self._engine_lock = asyncio.Lock()
        self._server: asyncio.AbstractServer | None = None
        self._sim_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

        # Record frame 0 immediately so replay export is never empty
        self._latest_frame_bytes = self._encode_and_record_current_frame()

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/sim"

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def _replay_metadata(self) -> dict[str, Any]:
        return {
            "modelId": "jax_social_field_tier4",
            "label": "Tier-4 JAX Social Field Replay",
            "arenaRadius": self.engine.config.arena_radius,
            "gridHalfExtent": self.engine.half_extent,
            "fps": self.target_fps,
            "commCutActive": self.engine.config.comm_cut,
            "device": self.engine.device,
            "backend": self.engine.backend,
            "precision": self.engine.precision,
            "params": self.engine.config.to_wire_dict(),
            "provenance": self.engine.describe_provenance(),
        }

    def _encode_current_frame(self) -> bytes:
        frame = world_frame_from_engine(
            self.engine,
            include_grid=self.include_grid,
            include_edges=self.include_edges,
            max_edges=self.max_edges,
        )
        return encode_world_frame_binary(frame, quantized_int16=self.quantized_int16)

    def _encode_and_record_current_frame(self) -> bytes:
        raw = self._encode_current_frame()
        self.recorder.record(raw)
        return raw

    def _hello_payload(self) -> dict[str, Any]:
        return {
            "type": "hello",
            "spec": default_jax_model_spec_metadata(
                self.engine.config,
                precision=self.engine.precision,
                backend=self.engine.backend,
            ),
            "provenance": self.engine.describe_provenance(),
            "params": self.engine.config.to_wire_dict(),
            "paused": self.paused,
            "commCutActive": self.engine.config.comm_cut,
            "arenaRadius": self.engine.config.arena_radius,
            "device": self.engine.device,
            "backend": self.engine.backend,
            "precision": self.engine.precision,
        }

    def _state_payload(self) -> dict[str, Any]:
        return {
            "type": "state",
            "params": self.engine.config.to_wire_dict(),
            "provenance": self.engine.describe_provenance(),
            "paused": self.paused,
            "commCutActive": self.engine.config.comm_cut,
            "arenaRadius": self.engine.config.arena_radius,
            "device": self.engine.device,
            "backend": self.engine.backend,
            "precision": self.engine.precision,
            "metrics": self.engine.world_metric_summary(),
        }

    def _metrics_payload(self) -> dict[str, Any]:
        return {
            "type": "metrics",
            "frameId": self.engine.frame_id,
            "t": float(self.engine.time),
            "metrics": self.engine.world_metric_summary(),
        }

    async def start(self) -> None:
        """Start listening for RFC-6455 WebSocket connections and launch the sim loop."""
        if self._server is not None:
            return
        self._stop_event.clear()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self._requested_port,
            limit=_MAX_WS_PAYLOAD_BYTES,
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        self._sim_task = asyncio.create_task(self._simulation_loop())

    async def stop(self) -> None:
        """Stop the simulation loop, disconnect clients cleanly, and close the socket."""
        self._stop_event.set()
        if self._sim_task is not None:
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
            self._sim_task = None

        clients = list(self._clients)
        self._clients.clear()
        await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def __aenter__(self) -> Tier4WebSocketServer:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    async def _broadcast_binary(self, payload: bytes) -> None:
        if not self._clients:
            return
        dead: list[_ClientConn] = []
        for client in list(self._clients):
            ok = await client.send_frame(OPCODE_BINARY, payload)
            if not ok:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    async def _broadcast_json(self, msg: dict[str, Any]) -> None:
        if not self._clients:
            return
        raw = encode_server_message(msg).encode("utf-8")
        dead: list[_ClientConn] = []
        for client in list(self._clients):
            ok = await client.send_frame(OPCODE_TEXT, raw)
            if not ok:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    async def _simulation_loop(self) -> None:
        period = 1.0 / self.target_fps
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            if not self.paused and self._clients:
                async with self._engine_lock:
                    self.engine.step()
                    frame_bytes = self._encode_and_record_current_frame()
                    self._latest_frame_bytes = frame_bytes
                    send_metrics = (self.engine.frame_id % self.metrics_every_n_frames) == 0
                    metrics_msg = self._metrics_payload() if send_metrics else None
                await self._broadcast_binary(frame_bytes)
                if metrics_msg is not None:
                    await self._broadcast_json(metrics_msg)
            elapsed = time.perf_counter() - t0
            sleep_s = max(0.001, period - elapsed)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
            except TimeoutError:
                pass

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            await perform_server_handshake(reader, writer)
        except (ValueError, ConnectionError, OSError):
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return

        client = _ClientConn(reader, writer)
        self._clients.add(client)
        try:
            async with self._engine_lock:
                hello_msg = self._hello_payload()
                initial_frame = self._latest_frame_bytes
            await client.send_json(hello_msg)
            await client.send_frame(OPCODE_BINARY, initial_frame)

            while not self._stop_event.is_set() and not client.closed:
                msg = await read_ws_message(reader, writer, require_masked=True, is_client=False)
                if msg is None:
                    break
                opcode, payload = msg
                if opcode == OPCODE_TEXT:
                    await self._handle_text_command(client, payload.decode("utf-8", errors="replace"))
        except Exception as exc:  # pragma: no cover - defensive socket guard
            await client.send_json({"type": "error", "message": str(exc), "code": "INTERNAL"})
        finally:
            self._clients.discard(client)
            await client.close()

    async def _handle_text_command(self, client: _ClientConn, raw_text: str) -> None:
        try:
            cmd = parse_client_message(raw_text)
        except ValueError as exc:
            await client.send_json({"type": "error", "message": str(exc), "code": "BAD_COMMAND"})
            return

        msg_type = cmd["type"]

        if msg_type == "hello":
            async with self._engine_lock:
                hello = self._hello_payload()
            await client.send_json(hello)
            return

        if msg_type == "pause":
            self.paused = True
            async with self._engine_lock:
                state = self._state_payload()
            await self._broadcast_json(state)
            return

        if msg_type == "resume":
            self.paused = False
            async with self._engine_lock:
                state = self._state_payload()
            await self._broadcast_json(state)
            return

        if msg_type == "setParams":
            patch = cmd.get("params")
            if not isinstance(patch, dict):
                await client.send_json(
                    {"type": "error", "message": "setParams requires a 'params' object.", "code": "BAD_PARAMS"}
                )
                return
            async with self._engine_lock:
                self.engine.set_params(patch)
                state = self._state_payload()
                frame_bytes = self._encode_current_frame()
                self._latest_frame_bytes = frame_bytes
            await self._broadcast_json(state)
            await self._broadcast_binary(frame_bytes)
            return

        if msg_type == "applyPreset":
            preset_id = cmd.get("presetId")
            preset = self._presets_by_id.get(str(preset_id))
            if preset is None:
                await client.send_json(
                    {"type": "error", "message": f"Unknown presetId: {preset_id!r}", "code": "UNKNOWN_PRESET"}
                )
                return
            async with self._engine_lock:
                self.engine.set_params(dict(preset["params"]))
                state = self._state_payload()
                frame_bytes = self._encode_current_frame()
                self._latest_frame_bytes = frame_bytes
            await self._broadcast_json(state)
            await self._broadcast_binary(frame_bytes)
            return

        if msg_type == "setTermEnabled":
            term_id = cmd.get("termId")
            enabled = cmd.get("enabled")
            if not isinstance(term_id, str) or not isinstance(enabled, bool):
                await client.send_json(
                    {
                        "type": "error",
                        "message": "setTermEnabled requires string 'termId' and bool 'enabled'.",
                        "code": "BAD_TERM",
                    }
                )
                return
            async with self._engine_lock:
                try:
                    self.engine.set_term_enabled(term_id, enabled)
                except ValueError as exc:
                    await client.send_json({"type": "error", "message": str(exc), "code": "UNKNOWN_TERM"})
                    return
                state = self._state_payload()
                breakdown = (
                    self.engine.eval_term_breakdown(client.inspected_agent_id)
                    if client.inspected_agent_id is not None
                    else None
                )
            await self._broadcast_json(state)
            if breakdown is not None:
                await client.send_json({"type": "termBreakdown", "breakdown": breakdown})
            return

        if msg_type == "setCommCut":
            cut = cmd.get("cut")
            if not isinstance(cut, bool):
                await client.send_json(
                    {"type": "error", "message": "setCommCut requires bool 'cut'.", "code": "BAD_COMMCUT"}
                )
                return
            async with self._engine_lock:
                self.engine.set_comm_cut(cut)
                state = self._state_payload()
                frame_bytes = self._encode_current_frame()
                self._latest_frame_bytes = frame_bytes
            await self._broadcast_json(state)
            await self._broadcast_binary(frame_bytes)
            return

        if msg_type == "inspectAgent":
            agent_id = cmd.get("agentId")
            if agent_id is None:
                client.inspected_agent_id = None
                return
            try:
                idx = int(agent_id)
                async with self._engine_lock:
                    breakdown = self.engine.eval_term_breakdown(idx)
                client.inspected_agent_id = idx
            except (TypeError, ValueError, IndexError) as exc:
                await client.send_json({"type": "error", "message": str(exc), "code": "BAD_AGENT"})
                return
            await client.send_json({"type": "termBreakdown", "breakdown": breakdown})
            return

        if msg_type == "verifyGradients":
            agent_id = cmd.get("agentId", 0)
            try:
                idx = int(agent_id)
                async with self._engine_lock:
                    report = self.engine.verify_gradients(idx)
            except (TypeError, ValueError, IndexError) as exc:
                await client.send_json({"type": "error", "message": str(exc), "code": "BAD_AGENT"})
                return
            await client.send_json({"type": "gradientVerification", "report": report})
            return

        if msg_type == "step":
            steps = max(1, min(100, int(cmd.get("steps", 1))))
            dt_opt = cmd.get("dt")
            dt_val = float(dt_opt) if dt_opt is not None else None
            async with self._engine_lock:
                frame_bytes = self._latest_frame_bytes
                for _ in range(steps):
                    self.engine.step(dt_val)
                    frame_bytes = self._encode_and_record_current_frame()
                self._latest_frame_bytes = frame_bytes
                metrics_msg = self._metrics_payload()
            await self._broadcast_binary(frame_bytes)
            await self._broadcast_json(metrics_msg)
            return

        if msg_type == "reset":
            seed_opt = cmd.get("seed")
            seed_val = int(seed_opt) if seed_opt is not None else None
            async with self._engine_lock:
                self.engine.reset(seed=seed_val)
                self.recorder.clear()
                frame_bytes = self._encode_and_record_current_frame()
                self._latest_frame_bytes = frame_bytes
                state = self._state_payload()
            await self._broadcast_json(state)
            await self._broadcast_binary(frame_bytes)
            return

        if msg_type == "exportReplay":
            max_frames_opt = cmd.get("maxFrames")
            max_frames = int(max_frames_opt) if max_frames_opt is not None else None
            async with self._engine_lock:
                meta = self._replay_metadata()
                blob = self.recorder.to_bytes(metadata=meta, max_frames=max_frames)
                frame_count = (
                    min(len(self.recorder), max_frames)
                    if max_frames is not None and max_frames > 0
                    else len(self.recorder)
                )
            resp: dict[str, Any] = {
                "type": "replayExported",
                "frameCount": frame_count,
                "byteLength": len(blob),
            }
            if self.replay_dir is not None:
                self.replay_dir.mkdir(parents=True, exist_ok=True)
                out_path = self.replay_dir / f"replay_f{self.engine.frame_id}_{len(blob)}b.bin"
                out_path.write_bytes(blob)
                resp["path"] = str(out_path)
            # Inline base64 when payload is compact (<= 4 MiB) so browsers can download immediately
            if len(blob) <= 4 * 1024 * 1024:
                resp["base64"] = base64.b64encode(blob).decode("ascii")
            await client.send_json(resp)
            return


async def _run_cli(args: argparse.Namespace) -> None:
    cfg = JaxFieldConfig(
        n_agents=args.agents,
        k_max=args.k_max,
        grid_n=args.grid_n,
        arena_radius=args.arena_radius,
        half_extent=max(1.0, args.arena_radius * 1.15),
        precision=args.precision,
    )
    engine = JaxSocialFieldEngine(cfg)
    server = Tier4WebSocketServer(
        engine,
        host=args.host,
        port=args.port,
        target_fps=args.fps,
        quantized_int16=args.quantized,
        replay_dir=args.replay_dir,
    )
    await server.start()
    print(
        f"[aif.streaming] Tier-4 JAX WebSocket server listening on {server.ws_url} "
        f"(N={cfg.n_agents}, device={engine.device}, precision={engine.precision})"
    )
    try:
        await asyncio.Event().wait()
    finally:
        await server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-4 Local Binary-WebSocket Python + JAX Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--agents", type=int, default=64)
    parser.add_argument("--k-max", type=int, default=32)
    parser.add_argument("--grid-n", type=int, default=16)
    parser.add_argument("--arena-radius", type=float, default=0.9)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--precision", choices=("auto", "float64", "float32"), default="auto")
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--replay-dir", default=None)
    asyncio.run(_run_cli(parser.parse_args()))


if __name__ == "__main__":
    main()
