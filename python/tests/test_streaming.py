"""Fast test suite for Tier-4 Local Binary-WebSocket Python + JAX Streaming Backend.

Covers:
1. Exact `jax.grad` (`float64`) vs central finite differences (`< 1e-8`) across all
   coordinates and trust slots, including a peer straddling `d = r_cut +- 5e-7`
   (Wendland C^2 compact kernel + Option-A fixed active slot-set KL).
2. Uniform 2D counting-sort spatial hash exact parity vs brute-force O(N^2) neighbors.
3. Atlas Tile 01 `commCut` counterfactual falsification (social channels severed cleanly
   while empirical world sensing & crafting remain active).
4. Per-term energy/gradient breakdown `eval_term_breakdown(agent_id)` consistency,
   `T0`/`T1`/`T2` provenance metadata (zero `T3_GRAFT_DEBT`), and live term ablation.
5. `SpatialGridField` exponential-Euler PDE accuracy (full-grid & local-stencil paths).
6. Binary `WorldFrameSoA` (`AIF1`) round-trip (uncompressed float32 + quantized int16 +
   optional grid/edges + error validation).
7. `.bin` multi-frame `AIFR` replay stream round-trip (memory, disk, raw `AIF1` fallback).
8. Cross-language byte-for-byte interop: Python-encoded `AIF1` frames and `AIFR` `.bin`
   streams decoded directly by `packages/aif-ts` `decodeWorldFrameBinary()` &
   `decodeBinaryReplayStream()`, and TS-encoded frames decoded in Python.
9. Live localhost loopback stdlib `asyncio` RFC-6455 WebSocket integration test covering
   streaming binary frames and all JSON control/inspect commands.
10. Quick `N = 1000` compiled JAX step sanity check.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aif.streaming import (
    AIF_FRAME_FLAG_HAS_EDGES,
    AIF_FRAME_FLAG_HAS_GRID,
    AIF_FRAME_FLAG_QUANTIZED_INT16,
    AIF_FRAME_HEADER_BYTES,
    AIF_FRAME_MAGIC,
    AIF_FRAME_VERSION,
    AIF_REPLAY_MAGIC,
    OPCODE_BINARY,
    OPCODE_PING,
    OPCODE_TEXT,
    AsyncWebSocketClient,
    BinaryReplayReader,
    BinaryReplayRecorder,
    JaxFieldConfig,
    JaxSocialFieldEngine,
    Tier4WebSocketServer,
    WorldFrameSoA,
    build_spatial_hash_candidates,
    compute_binary_frame_byte_length,
    compute_ws_accept_key,
    decode_binary_frame_header,
    decode_binary_replay_stream,
    decode_world_frame_binary,
    encode_binary_replay_stream,
    encode_world_frame_binary,
    encode_ws_frame,
    resolve_precision,
    wendland_c2_kernel,
    world_frame_from_engine,
)
from aif.streaming.ws_server import OPCODE_CONTINUATION, read_ws_message

REPO_ROOT = Path(__file__).resolve().parents[2]
AIF_TS_RUNTIME_INDEX = REPO_ROOT / "packages" / "aif-ts" / "src" / "runtime" / "index.ts"
ESBUILD_BIN = REPO_ROOT / "spirit-realm" / "node_modules" / ".bin" / "esbuild"


# ---------------------------------------------------------------------------
# 1. Wendland C^2 Kernel & Exact `jax.grad` vs Central FD Straddling r_cut
# ---------------------------------------------------------------------------


def test_wendland_c2_exact_grad_including_origin_and_cutoff() -> None:
    """Wendland C^2 `jax.grad` is exact and NaN-free at d=0, interior, and straddling r_cut."""
    resolved, _, _ = resolve_precision("float64")
    assert resolved == "float64"
    r_cut = 0.65
    val_and_grad = jax.value_and_grad(lambda xy: wendland_c2_kernel(xy[0], xy[1], r_cut))

    # Singularity-free at d = 0
    k0, g0 = val_and_grad(jnp.array([0.0, 0.0], dtype=jnp.float64))
    assert float(k0) == pytest.approx(1.0, abs=1e-14)
    assert np.all(np.isfinite(np.asarray(g0)))
    assert float(g0[0]) == pytest.approx(0.0, abs=1e-14)
    assert float(g0[1]) == pytest.approx(0.0, abs=1e-14)

    # Interior and cutoff-straddling points checked against central FD
    eps = 1e-6
    test_radii = [0.12, 0.35, r_cut - 5e-7, r_cut, r_cut + 5e-7, r_cut + 0.1]
    for rad in test_radii:
        xy = jnp.array([rad * 0.8, rad * 0.6], dtype=jnp.float64)
        _, g = val_and_grad(xy)
        assert np.all(np.isfinite(np.asarray(g)))
        for axis in (0, 1):
            delta = jnp.array([eps if axis == 0 else 0.0, eps if axis == 1 else 0.0], dtype=jnp.float64)
            fd = float(wendland_c2_kernel(*(xy + delta), r_cut) - wendland_c2_kernel(*(xy - delta), r_cut)) / (
                2.0 * eps
            )
            assert abs(float(g[axis]) - fd) < 1e-9, f"Wendland FD mismatch at r={rad}, axis={axis}"


def test_jax_grad_vs_central_fd_straddling_rcut_and_option_a_kl() -> None:
    """Full VFE `jax.grad` matches central FD `< 1e-8` with a peer straddling `r_cut +- 5e-7`."""
    cfg = JaxFieldConfig(
        n_agents=16,
        k_max=16,
        grid_n=10,
        sense_cutoff=0.65,
        body_radius=0.14,
        arena_radius=0.90,
        seed=7,
    )
    eng = JaxSocialFieldEngine(cfg)
    eng.step()

    # Place agent 0 slightly outside arena_radius so U_arena is active,
    # peer 1 straddling d = r_cut - 5e-7 along +x (FD stencil [x-1e-6, x+1e-6] crosses r_cut!),
    # peer 2 strictly outside r_cut yet held in Option-A slot_peer[0] with W != pi_prior,
    # peer 3 inside body_radius so U_body is active.
    eng.x[0], eng.y[0] = 0.94, 0.05
    eng.x[1], eng.y[1] = eng.x[0] - (cfg.sense_cutoff - 5e-7), eng.y[0]
    eng.x[2], eng.y[2] = eng.x[0] - (cfg.sense_cutoff + 0.18), eng.y[0] + 0.04
    eng.x[3], eng.y[3] = eng.x[0] - 0.08, eng.y[0] + 0.03

    # Lock Option-A active slot set explicitly containing peers 1, 2, 3 plus others
    eng.slot_peer[0, :6] = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    eng.slot_peer[0, 6:] = cfg.n_agents
    eng.slot_w[0, :6] = np.array([0.78, 0.22, 0.61, 0.45, 0.83, 0.31], dtype=np.float64)

    report = eng.verify_gradients(agent_id=0, eps=1e-6, tolerance=1e-8)
    assert report["ok"] is True, f"Gradient check failed: {report['worstCoord']} err={report['maxAbsErr']}"
    assert report["maxAbsErr"] < 1e-8
    assert len(report["coords"]) == 9 + 6

    # Verify Option-A out-of-range peer 2 has exact non-zero KL gradient dF/dW[0,2]
    w2_check = next(c for c in report["coords"] if c["name"] == "W[0,2]")
    assert abs(w2_check["analytic"]) > 1e-3
    assert w2_check["absErr"] < 1e-9


# ---------------------------------------------------------------------------
# 2. Uniform 2D Spatial Hash Parity vs Brute-Force O(N^2)
# ---------------------------------------------------------------------------


def test_spatial_hash_exact_parity_with_bruteforce() -> None:
    """Counting-sort 2D spatial hash returns the exact same neighbor set as O(N^2) brute force."""
    rng = np.random.default_rng(123)
    n = 64
    r_search = 0.45
    x = rng.uniform(-1.5, 1.5, size=n)
    y = rng.uniform(-1.5, 1.5, size=n)

    cand, d2 = build_spatial_hash_candidates(x, y, r_search)
    for i in range(n):
        hash_set = {int(j) for j, dist2 in zip(cand[i], d2[i], strict=True) if j < n and math.isfinite(dist2)}
        brute_set = {
            j
            for j in range(n)
            if j != i and ((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) < (r_search * r_search)
        }
        assert hash_set == brute_set, f"Spatial hash mismatch for agent {i}"


# ---------------------------------------------------------------------------
# 3. Atlas Tile 01 `commCut` Counterfactual Falsification
# ---------------------------------------------------------------------------


def test_comm_cut_falsification_severs_social_preserves_world() -> None:
    """`commCut=True` zeroes social energy/grads/trust/edges while keeping world crafting active."""
    base_kwargs: dict[str, Any] = dict(n_agents=16, k_max=16, grid_n=10, seed=19)
    eng_social = JaxSocialFieldEngine(JaxFieldConfig(comm_cut=False, **base_kwargs))
    eng_cut = JaxSocialFieldEngine(JaxFieldConfig(comm_cut=True, **base_kwargs))

    for _ in range(18):
        eng_social.step()
        eng_cut.step()

    bd_cut = eng_cut.eval_term_breakdown(0, include_full_grad=True)
    by_id = {t["id"]: t for t in bd_cut["terms"]}
    assert by_id["social_belief_bms"]["energy"] == 0.0
    assert by_id["social_belief_bms"]["gradNorm"] == 0.0
    assert by_id["social_conformity"]["energy"] == 0.0
    assert by_id["social_conformity"]["gradNorm"] == 0.0
    assert by_id["world_likelihood"]["energy"] >= 0.0

    s_social = eng_social.summarize()
    s_cut = eng_cut.summarize()
    assert s_cut["meanTrust"] == 0.0
    assert s_social["meanTrust"] > 0.2
    assert s_cut["worldDepth"] > 1e-3  # Empirical world crafting remains active under commCut
    assert s_social["beliefConsensus"] > s_cut["beliefConsensus"]

    # Edges vanish under commCut, reappear cleanly when commCut is lifted
    e_src, e_dst, e_w = eng_cut.extract_top_k_edges()
    assert e_src.size == 0 and e_dst.size == 0 and e_w.size == 0

    eng_cut.set_comm_cut(False)
    eng_cut.step()
    assert eng_cut.summarize()["meanTrust"] > 0.0
    assert eng_cut.extract_top_k_edges()[2].size > 0


# ---------------------------------------------------------------------------
# 4. Per-Term Breakdown Consistency, Provenance & Live Ablation
# ---------------------------------------------------------------------------


def test_term_breakdown_consistency_provenance_and_live_ablation() -> None:
    """Per-term energies/grads sum exactly to total VFE/grad; T0/T1/T2 provenance has zero T3 debt."""
    eng = JaxSocialFieldEngine(JaxFieldConfig(n_agents=16, k_max=16, grid_n=10, seed=11))
    eng.step()

    prov = eng.describe_provenance()
    assert prov["hasCommCut"] is True
    assert prov["score"]["graftDebtScore"] == 0.0
    assert prov["score"]["counts"]["T3_GRAFT_DEBT"] == 0
    assert prov["score"]["counts"]["T0_PURE_AIF"] == 6
    assert prov["score"]["counts"]["T1_WORLD_PHYSICS"] == 2  # bounds + aux linear world field PDE
    assert prov["score"]["counts"]["T2_REGIME_PRIOR"] == 1
    assert prov["score"]["exactGradShare"] == pytest.approx(1.0)

    bd = eng.eval_term_breakdown(0, include_full_grad=True)
    assert bd["hasGraftDebt"] is False
    assert bd["activeCount"] == 8
    assert bd["disabledCount"] == 0

    sum_term_e = sum(t["energy"] for t in bd["terms"] if t["enabled"])
    sum_tier_e = sum(bd["byTier"].values())
    assert sum_term_e == pytest.approx(bd["totalEnergy"], abs=1e-12)
    assert sum_tier_e == pytest.approx(bd["totalEnergy"], abs=1e-12)

    total_e, total_g = eng.eval_agent_vfe_and_grad(0)
    assert total_e == pytest.approx(bd["totalEnergy"], abs=1e-12)
    for term in bd["terms"]:
        assert term["spatialForce"][0] == pytest.approx(-term["grad"]["x"], abs=1e-12)
        assert term["beliefForce"][1] == pytest.approx(-term["grad"]["by"], abs=1e-12)

    # Live ablation of conviction_ring
    eng.set_term_enabled("conviction_ring", False)
    bd_ablated = eng.eval_term_breakdown(0)
    ring_entry = next(t for t in bd_ablated["terms"] if t["id"] == "conviction_ring")
    assert ring_entry["enabled"] is False
    assert ring_entry["energy"] == 0.0
    assert ring_entry["gradNorm"] == 0.0
    assert bd_ablated["activeCount"] == 7
    assert bd_ablated["disabledCount"] == 1
    assert "conviction_ring" in eng.describe_provenance()["disabledTermIds"]

    # Gradient verification still passes < 1e-8 with term ablated
    rep_ablated = eng.verify_gradients(0, tolerance=1e-8)
    assert rep_ablated["ok"] is True
    assert rep_ablated["maxAbsErr"] < 1e-8


# ---------------------------------------------------------------------------
# 5. SpatialGridField Exponential-Euler PDE Accuracy (Full + Local Stencil)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_n,world_cutoff", [(8, 0.90), (24, 0.35)])
def test_spatial_grid_field_exponential_euler_accuracy(grid_n: int, world_cutoff: float) -> None:
    """Linear T1 world PDE converges monotonically to analytical equilibrium in both full & stencil modes."""
    cfg = JaxFieldConfig(
        n_agents=4,
        k_max=4,
        grid_n=grid_n,
        half_extent=1.0,
        world_cutoff=world_cutoff,
        lambda_base=0.8,
        env_bx=0.0,
        env_by=0.0,
        eta_w=2.0,
        comm_cut=True,
    )
    eng = JaxSocialFieldEngine(cfg)
    # Place 1 static source at origin speaking (1.0, -0.5)
    eng.x[:] = 0.0
    eng.y[:] = 0.0
    eng.sx[:] = 1.0
    eng.sy[:] = -0.5
    eng.gate_logit[:] = 0.0  # sigmoid = 0.5 -> coupling_w = 1.0 per agent

    dt = 0.25
    coupling_w = jnp.full((cfg.n_agents,), cfg.eta_w * 0.5, dtype=jnp.float64)
    new_zx, new_zy, new_c, new_alpha = eng._step_world_field(
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(eng.x, dtype=jnp.float64),
        jnp.asarray(eng.y, dtype=jnp.float64),
        jnp.asarray(eng.sx, dtype=jnp.float64),
        jnp.asarray(eng.sy, dtype=jnp.float64),
        coupling_w,
        jnp.asarray(eng.grid_zx, dtype=jnp.float64),
        jnp.asarray(eng.grid_zy, dtype=jnp.float64),
        jnp.asarray(eng.grid_env_x, dtype=jnp.float64),
        jnp.asarray(eng.grid_env_y, dtype=jnp.float64),
        jnp.asarray(eng.grid_lambda, dtype=jnp.float64),
        eng.cell_x,
        eng.cell_y,
        jnp.asarray(world_cutoff, dtype=jnp.float64),
    )

    # Compare against independent analytical closed form over every cell
    cx = np.asarray(eng.cell_x)
    cy = np.asarray(eng.cell_y)
    k_ref = np.asarray(wendland_c2_kernel(jnp.asarray(-cx), jnp.asarray(-cy), world_cutoff))
    c_expected = cfg.n_agents * (cfg.eta_w * 0.5) * k_ref
    total_rate = cfg.lambda_base + c_expected
    alpha_expected = c_expected / total_rate
    decay = np.exp(-total_rate * dt)
    zx_expected = (c_expected * 1.0 / total_rate) * (1.0 - decay)
    zy_expected = (c_expected * (-0.5) / total_rate) * (1.0 - decay)

    assert np.allclose(np.asarray(new_c), c_expected, atol=1e-12)
    assert np.allclose(np.asarray(new_alpha), alpha_expected, atol=1e-12)
    assert np.allclose(np.asarray(new_zx), zx_expected, atol=1e-12)
    assert np.allclose(np.asarray(new_zy), zy_expected, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Binary `WorldFrameSoA` (`AIF1`) Round-Trip & Error Handling
# ---------------------------------------------------------------------------


def test_binary_frame_roundtrip_float32_and_quantized_int16() -> None:
    """`AIF1` encode/decode preserves exact bytes/header in f32 and accurate ranges in int16."""
    eng = JaxSocialFieldEngine(JaxFieldConfig(n_agents=20, k_max=16, grid_n=8, seed=5))
    eng.step()
    eng.step()

    frame = world_frame_from_engine(eng, include_grid=True, include_edges=True, max_edges=32)
    raw = encode_world_frame_binary(frame)

    hdr = decode_binary_frame_header(raw)
    assert hdr.magic == AIF_FRAME_MAGIC
    assert hdr.version == AIF_FRAME_VERSION
    assert hdr.has_grid is True
    assert hdr.has_edges is True
    assert hdr.quantized_int16 is False
    assert hdr.flags == (AIF_FRAME_FLAG_HAS_GRID | AIF_FRAME_FLAG_HAS_EDGES)
    assert hdr.frame_id == 2
    assert hdr.agent_count == 20
    assert hdr.grid_n == 8
    assert hdr.edge_count == frame.edge_count
    assert len(raw) == compute_binary_frame_byte_length(20, 8, frame.edge_count, hdr.flags)
    assert len(raw) == AIF_FRAME_HEADER_BYTES + 48 * 20 + 16 * 64 + 12 * frame.edge_count

    dec = decode_world_frame_binary(raw)
    assert dec.frame_id == frame.frame_id
    assert dec.count == frame.count
    assert dec.t == pytest.approx(frame.t, rel=1e-6)
    for attr in ("x", "y", "vx", "vy", "bx", "by", "sx", "sy", "sigma2", "empowerment", "mask_gap", "gate"):
        assert np.array_equal(getattr(dec, attr), getattr(frame, attr))
    assert dec.grid is not None and frame.grid is not None
    assert np.array_equal(dec.grid.zx, frame.grid.zx)
    assert np.array_equal(dec.grid.zy, frame.grid.zy)
    assert np.array_equal(dec.grid.lambda_, frame.grid.lambda_)
    assert np.array_equal(dec.grid.alpha, frame.grid.alpha)
    assert dec.edge_src is not None and frame.edge_src is not None
    assert np.array_equal(dec.edge_src, frame.edge_src)
    assert np.array_equal(dec.edge_dst, frame.edge_dst)
    assert np.array_equal(dec.edge_weight, frame.edge_weight)

    # Quantized Int16 round-trip
    raw_q = encode_world_frame_binary(frame, quantized_int16=True)
    hdr_q = decode_binary_frame_header(raw_q)
    assert hdr_q.quantized_int16 is True
    assert (hdr_q.flags & AIF_FRAME_FLAG_QUANTIZED_INT16) != 0
    assert len(raw_q) < len(raw)
    dec_q = decode_world_frame_binary(raw_q)
    for attr in ("x", "y", "bx", "by", "sx", "sy", "sigma2", "gate"):
        orig = getattr(frame, attr)
        span = max(1e-6, float(np.max(orig) - np.min(orig)))
        assert np.allclose(getattr(dec_q, attr), orig, atol=span / 65535.0 + 1e-5)

    # Grid-less, edge-less frame
    minimal = world_frame_from_engine(eng, include_grid=False, include_edges=False)
    raw_min = encode_world_frame_binary(minimal)
    assert len(raw_min) == 32 + 48 * 20
    dec_min = decode_world_frame_binary(raw_min)
    assert dec_min.grid is None
    assert dec_min.edge_count == 0

    # Validation errors on bad magic / truncated payload
    with pytest.raises(ValueError, match="magic"):
        decode_binary_frame_header(b"BAD!" + raw[4:])
    with pytest.raises(ValueError, match="truncated"):
        decode_world_frame_binary(raw[:-4])


# ---------------------------------------------------------------------------
# 7. Multi-Frame `.bin` (`AIFR`) Replay Stream Round-Trip
# ---------------------------------------------------------------------------


def test_binary_replay_roundtrip_and_raw_concat_fallback(tmp_path: Path) -> None:
    """`AIFR` `.bin` recorder & reader preserve aligned metadata, offsets, and frames."""
    eng = JaxSocialFieldEngine(JaxFieldConfig(n_agents=16, k_max=12, grid_n=8, seed=9))
    recorder = BinaryReplayRecorder(
        max_frames=10,
        metadata={
            "modelId": "jax_social_field_tier4",
            "arenaRadius": eng.config.arena_radius,
            "gridHalfExtent": eng.half_extent,
            "fps": 30,
        },
    )
    frames: list[WorldFrameSoA] = []
    for _ in range(5):
        eng.step()
        f = world_frame_from_engine(eng, include_grid=True, include_edges=True, max_edges=24)
        frames.append(f)
        recorder.record(f)

    out_file = tmp_path / "tier4_replay.bin"
    byte_len = recorder.save(out_file)
    raw_blob = out_file.read_bytes()
    assert byte_len == len(raw_blob)
    assert int.from_bytes(raw_blob[:4], "little") == AIF_REPLAY_MAGIC

    reader = BinaryReplayReader.from_file(out_file)
    assert len(reader) == 5
    assert reader.metadata["modelId"] == "jax_social_field_tier4"
    assert all(off % 4 == 0 for off in reader.frame_offsets)
    for orig, loaded in zip(frames, reader, strict=True):
        assert loaded.frame_id == orig.frame_id
        assert np.array_equal(loaded.x, orig.x)
        assert np.array_equal(loaded.bx, orig.bx)
        assert loaded.grid is not None and orig.grid is not None
        assert np.array_equal(loaded.grid.zx, orig.grid.zx)

    # Raw back-to-back AIF1 frames (without AIFR container header) also decode cleanly
    raw_concat = b"".join(encode_world_frame_binary(f) for f in frames[:3])
    stream_raw = decode_binary_replay_stream(raw_concat)
    assert len(stream_raw.frames) == 3
    assert stream_raw.metadata == {}
    assert stream_raw.frame_offsets[0] == 0
    assert np.array_equal(stream_raw.frames[2].x, frames[2].x)


# ---------------------------------------------------------------------------
# 8. Cross-Language Interop: Python <-> `packages/aif-ts` `decodeWorldFrameBinary()`
# ---------------------------------------------------------------------------


def test_cross_language_python_to_aif_ts_binary_and_replay_decode(tmp_path: Path) -> None:
    """Python-encoded `AIF1` frames & `AIFR` `.bin` streams decode identically in `packages/aif-ts`."""
    if not (AIF_TS_RUNTIME_INDEX.exists() and ESBUILD_BIN.exists() and shutil.which("node")):
        pytest.skip("aif-ts runtime or node/esbuild not available")

    # Bundle aif-ts runtime to a temporary ESM module (~30 ms)
    bundle_mjs = tmp_path / "aif_ts_runtime.mjs"
    subprocess.run(
        [
            str(ESBUILD_BIN),
            str(AIF_TS_RUNTIME_INDEX),
            "--bundle",
            "--platform=node",
            "--format=esm",
            f"--outfile={bundle_mjs}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    eng = JaxSocialFieldEngine(JaxFieldConfig(n_agents=16, k_max=12, grid_n=6, seed=31))
    eng.step()
    frame1 = world_frame_from_engine(eng, include_grid=True, include_edges=True, max_edges=20)
    eng.step()
    frame2 = world_frame_from_engine(eng, include_grid=True, include_edges=True, max_edges=20)

    f32_path = tmp_path / "frame_f32.bin"
    q16_path = tmp_path / "frame_q16.bin"
    replay_path = tmp_path / "stream.bin"
    ts_reencoded_path = tmp_path / "ts_reencoded.bin"

    f32_bytes = encode_world_frame_binary(frame1, quantized_int16=False)
    q16_bytes = encode_world_frame_binary(frame1, quantized_int16=True)
    replay_bytes = encode_binary_replay_stream(
        [frame1, frame2],
        metadata={"modelId": "py_tier4_interop", "arenaRadius": 0.9, "gridHalfExtent": 1.0},
    )
    f32_path.write_bytes(f32_bytes)
    q16_path.write_bytes(q16_bytes)
    replay_path.write_bytes(replay_bytes)

    node_script = tmp_path / "verify_interop.mjs"
    node_script.write_text(
        f"""
import fs from "node:fs";
import {{
  decodeWorldFrameBinary,
  encodeWorldFrameBinary,
  decodeBinaryReplayStream,
}} from {json.dumps(str(bundle_mjs))};

const f32Buf = fs.readFileSync({json.dumps(str(f32_path))});
const f32 = decodeWorldFrameBinary(f32Buf);

// Re-encode in TS and write back for Python byte-for-byte comparison
const tsEncoded = Buffer.from(encodeWorldFrameBinary(f32));
fs.writeFileSync({json.dumps(str(ts_reencoded_path))}, tsEncoded);

const q16Buf = fs.readFileSync({json.dumps(str(q16_path))});
const q16 = decodeWorldFrameBinary(q16Buf);

const replayBuf = fs.readFileSync({json.dumps(str(replay_path))});
const replay = decodeBinaryReplayStream(replayBuf);

console.log(JSON.stringify({{
  f32: {{
    frameId: f32.frameId,
    t: f32.t,
    count: f32.count,
    x0: f32.x[0],
    yLast: f32.y[f32.count - 1],
    bx3: f32.bx[3],
    maskGap5: f32.maskGap[5],
    gate0: f32.gate[0],
    gridN: f32.grid?.gridN ?? 0,
    gridZx0: f32.grid?.zx[0] ?? null,
    gridAlphaLast: f32.grid?.alpha[f32.grid.alpha.length - 1] ?? null,
    edgeCount: f32.edgeCount,
    edgeSrc0: f32.edgeSrc?.[0] ?? null,
    edgeDst0: f32.edgeDst?.[0] ?? null,
    edgeWeight0: f32.edgeWeight?.[0] ?? null,
  }},
  q16: {{
    frameId: q16.frameId,
    count: q16.count,
    x0: q16.x[0],
    bx3: q16.bx[3],
    gridN: q16.grid?.gridN ?? 0,
    edgeCount: q16.edgeCount,
  }},
  replay: {{
    modelId: replay.metadata.modelId,
    frameCount: replay.frames.length,
    frame1Id: replay.frames[0].frameId,
    frame2Id: replay.frames[1].frameId,
    frame2X0: replay.frames[1].x[0],
    offsetsAligned: Array.from(replay.frameOffsets).every((o) => (o & 3) === 0),
  }},
}}));
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        ["node", str(node_script)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    # Verify TS decoded exact float32 values from Python-encoded AIF1 frame
    assert out["f32"]["frameId"] == frame1.frame_id
    assert out["f32"]["count"] == frame1.count
    assert out["f32"]["t"] == pytest.approx(frame1.t, rel=1e-6)
    assert out["f32"]["x0"] == pytest.approx(float(frame1.x[0]), abs=1e-7)
    assert out["f32"]["yLast"] == pytest.approx(float(frame1.y[-1]), abs=1e-7)
    assert out["f32"]["bx3"] == pytest.approx(float(frame1.bx[3]), abs=1e-7)
    assert out["f32"]["maskGap5"] == pytest.approx(float(frame1.mask_gap[5]), abs=1e-7)
    assert out["f32"]["gate0"] == pytest.approx(float(frame1.gate[0]), abs=1e-7)
    assert out["f32"]["gridN"] == 6
    assert frame1.grid is not None
    assert out["f32"]["gridZx0"] == pytest.approx(float(frame1.grid.zx[0]), abs=1e-7)
    assert out["f32"]["gridAlphaLast"] == pytest.approx(float(frame1.grid.alpha[-1]), abs=1e-7)
    assert out["f32"]["edgeCount"] == frame1.edge_count
    assert frame1.edge_src is not None and frame1.edge_dst is not None and frame1.edge_weight is not None
    assert out["f32"]["edgeSrc0"] == int(frame1.edge_src[0])
    assert out["f32"]["edgeDst0"] == int(frame1.edge_dst[0])
    assert out["f32"]["edgeWeight0"] == pytest.approx(float(frame1.edge_weight[0]), abs=1e-7)

    # Byte-for-byte identical between Python encoder and TypeScript encoder!
    assert ts_reencoded_path.read_bytes() == f32_bytes

    # Verify TS decoded Python quantized Int16 frame accurately
    assert out["q16"]["frameId"] == frame1.frame_id
    assert out["q16"]["x0"] == pytest.approx(float(frame1.x[0]), abs=1e-4)
    assert out["q16"]["bx3"] == pytest.approx(float(frame1.bx[3]), abs=1e-4)
    assert out["q16"]["edgeCount"] == frame1.edge_count

    # Verify TS decoded Python AIFR .bin replay stream
    assert out["replay"]["modelId"] == "py_tier4_interop"
    assert out["replay"]["frameCount"] == 2
    assert out["replay"]["frame1Id"] == frame1.frame_id
    assert out["replay"]["frame2Id"] == frame2.frame_id
    assert out["replay"]["frame2X0"] == pytest.approx(float(frame2.x[0]), abs=1e-7)
    assert out["replay"]["offsetsAligned"] is True


# ---------------------------------------------------------------------------
# 9. Live Localhost Loopback Stdlib Asyncio RFC-6455 WebSocket Test
# ---------------------------------------------------------------------------


def test_rfc6455_helpers() -> None:
    """RFC-6455 §1.3 test vector, 16/64-bit lengths, and fragmented message reassembly."""
    # Exact RFC-6455 §1.3 canonical test vector
    assert compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

    # Medium payload (126..65535 bytes uses 16-bit extended length)
    med = b"\xcd" * 1024
    wire_med = encode_ws_frame(OPCODE_BINARY, med, masked=False)
    assert wire_med[1] == 126
    assert int.from_bytes(wire_med[2:4], "big") == 1024
    assert len(wire_med) == 4 + 1024

    # Large payload framing (> 65535 bytes uses 64-bit extended length)
    big = b"\xab" * 70_000
    wire = encode_ws_frame(OPCODE_BINARY, big, masked=False)
    assert wire[0] == (0x80 | OPCODE_BINARY)
    assert wire[1] == 127
    assert int.from_bytes(wire[2:10], "big") == 70_000
    assert len(wire) == 10 + 70_000

    # Fragmented masked client message with interleaved ping frame (RFC-6455 §5.4)
    async def check_fragmented() -> None:
        reader = asyncio.StreamReader()
        written: list[bytes] = []

        class _DummyWriter:
            def write(self, data: bytes) -> None:
                written.append(data)

            async def drain(self) -> None:
                return None

        reader.feed_data(encode_ws_frame(OPCODE_TEXT, b'{"type":', fin=False, masked=True))
        reader.feed_data(encode_ws_frame(OPCODE_PING, b"ok", fin=True, masked=True))
        reader.feed_data(encode_ws_frame(OPCODE_CONTINUATION, b'"hello"}', fin=True, masked=True))
        reader.feed_eof()

        res = await read_ws_message(reader, _DummyWriter(), require_masked=True, is_client=False)  # type: ignore[arg-type]
        assert res == (OPCODE_TEXT, b'{"type":"hello"}')
        # Verify server echoed Pong frame for interleaved Ping
        assert len(written) == 1 and (written[0][0] & 0x0F) == 0xA and written[0][2:] == b"ok"

    asyncio.run(check_fragmented())


def test_live_loopback_websocket_streaming_and_control_commands(tmp_path: Path) -> None:
    """End-to-end live loopback RFC-6455 binary + JSON control/inspect WebSocket integration."""

    async def run_scenario() -> None:
        eng = JaxSocialFieldEngine(JaxFieldConfig(n_agents=16, k_max=12, grid_n=8, seed=21))
        server = Tier4WebSocketServer(
            eng,
            host="127.0.0.1",
            port=0,
            target_fps=60.0,
            start_paused=True,
            replay_dir=tmp_path,
            metrics_every_n_frames=2,
        )

        async def recv_until_json_type(
            client: AsyncWebSocketClient, expected_type: str, max_msgs: int = 12
        ) -> tuple[dict[str, Any], list[bytes]]:
            binaries: list[bytes] = []
            for _ in range(max_msgs):
                item = await client.recv(timeout=5.0)
                assert item is not None, f"Connection closed while waiting for {expected_type}"
                op, payload = item
                if op == OPCODE_BINARY:
                    binaries.append(payload)
                elif op == OPCODE_TEXT:
                    msg = json.loads(payload.decode("utf-8"))
                    if msg.get("type") == expected_type:
                        return msg, binaries
            raise AssertionError(f"Did not receive JSON message type={expected_type!r}")

        async with server:
            assert server.port > 0
            async with await AsyncWebSocketClient.connect("127.0.0.1", server.port, "/sim") as client:
                # 1. Initial hello + frame 0 binary snapshot
                op1, p1 = await client.recv(timeout=5.0) or (0, b"")
                assert op1 == OPCODE_TEXT
                hello = json.loads(p1.decode("utf-8"))
                assert hello["type"] == "hello"
                assert hello["paused"] is True
                assert hello["precision"] in ("float64", "float32")
                assert isinstance(hello["device"], str) and len(hello["device"]) > 0
                assert isinstance(hello["backend"], str) and len(hello["backend"]) > 0
                assert hello["provenance"]["score"]["graftDebtScore"] == 0.0
                assert len(hello["spec"]["parameters"]) >= 6

                op2, p2 = await client.recv(timeout=5.0) or (0, b"")
                assert op2 == OPCODE_BINARY
                f0 = decode_world_frame_binary(p2)
                assert f0.frame_id == 0
                assert f0.count == 16
                assert f0.grid is not None and f0.grid.grid_n == 8

                # 2. Step 3 times -> receive binary frame 3 + metrics
                await client.send_json({"type": "step", "steps": 3})
                metrics_msg, step_bins = await recv_until_json_type(client, "metrics")
                assert metrics_msg["frameId"] == 3
                assert len(step_bins) >= 1
                f3 = decode_world_frame_binary(step_bins[-1])
                assert f3.frame_id == 3 and f3.t > 0.0

                # 3. inspectAgent -> receive exact per-term breakdown
                await client.send_json({"type": "inspectAgent", "agentId": 0})
                bd_msg, _ = await recv_until_json_type(client, "termBreakdown")
                bd = bd_msg["breakdown"]
                assert bd["targetId"] == 0
                assert bd["hasGraftDebt"] is False
                assert len(bd["terms"]) == 8

                # 4. verifyGradients -> live jax.grad FD check < 1e-8
                await client.send_json({"type": "verifyGradients", "agentId": 0})
                grad_msg, _ = await recv_until_json_type(client, "gradientVerification")
                assert grad_msg["report"]["ok"] is True
                assert grad_msg["report"]["maxAbsErr"] < 1e-8

                # 5. setTermEnabled -> ablate conviction_ring live & auto-push refreshed breakdown
                await client.send_json(
                    {"type": "setTermEnabled", "termId": "conviction_ring", "enabled": False}
                )
                st_msg, _ = await recv_until_json_type(client, "state")
                assert "conviction_ring" in st_msg["provenance"]["disabledTermIds"]
                bd2_msg, _ = await recv_until_json_type(client, "termBreakdown")
                ring_t = next(t for t in bd2_msg["breakdown"]["terms"] if t["id"] == "conviction_ring")
                assert ring_t["enabled"] is False and ring_t["energy"] == 0.0

                # 6. setParams + applyPreset + setCommCut
                await client.send_json({"type": "setParams", "params": {"piWorld": 2.4}})
                st_p, _ = await recv_until_json_type(client, "state")
                assert st_p["params"]["piWorld"] == pytest.approx(2.4)
                assert st_p["precision"] == hello["precision"]
                assert st_p["device"] == hello["device"]

                await client.send_json({"type": "applyPreset", "presetId": "pimo_masking"})
                st_pre, _ = await recv_until_json_type(client, "state")
                assert st_pre["params"]["piConformity"] == pytest.approx(4.2)

                await client.send_json({"type": "setCommCut", "cut": True})
                st_c, _ = await recv_until_json_type(client, "state")
                assert st_c["commCutActive"] is True
                # Next binary frame reflects commCut -> 0 trust edges
                op_c, bin_c = await client.recv(timeout=5.0) or (0, b"")
                assert op_c == OPCODE_BINARY
                assert decode_world_frame_binary(bin_c).edge_count == 0

                # 7. resume -> live streaming binary frames -> pause
                await client.send_json({"type": "resume"})
                st_r, _ = await recv_until_json_type(client, "state")
                assert st_r["paused"] is False
                streamed_frame: WorldFrameSoA | None = None
                for _ in range(10):
                    item = await client.recv(timeout=5.0)
                    assert item is not None
                    if item[0] == OPCODE_BINARY:
                        cand = decode_world_frame_binary(item[1])
                        if cand.frame_id > 3:
                            streamed_frame = cand
                            break
                assert streamed_frame is not None and streamed_frame.frame_id >= 4

                await client.send_json({"type": "pause"})
                st_pause, _ = await recv_until_json_type(client, "state")
                assert st_pause["paused"] is True

                # 8. exportReplay -> valid AIFR .bin payload both inline base64 and on disk
                await client.send_json({"type": "exportReplay"})
                exp_msg, _ = await recv_until_json_type(client, "replayExported")
                assert exp_msg["frameCount"] >= 4
                assert "base64" in exp_msg and "path" in exp_msg
                decoded_replay = decode_binary_replay_stream(base64.b64decode(exp_msg["base64"]))
                assert len(decoded_replay.frames) == exp_msg["frameCount"]
                assert Path(exp_msg["path"]).exists()

                # 9. Ping + bad command resilience + reset
                await client.send_ping(b"hi")
                await client.send_text('{"type":"unknownCommand"}')
                err_msg, _ = await recv_until_json_type(client, "error")
                assert err_msg["code"] == "BAD_COMMAND"

                await client.send_json({"type": "reset", "seed": 99})
                st_rst, _ = await recv_until_json_type(client, "state")
                assert st_rst["params"]["seed"] == 99

    asyncio.run(run_scenario())


# ---------------------------------------------------------------------------
# 10. Dual Precision (`float32`) Metal/GPU-Ready Path Test
# ---------------------------------------------------------------------------


def test_float32_precision_mode_stepping_breakdown_commcut_and_wire() -> None:
    """`precision='float32'` runs strictly in f32 with finite steps, breakdown, commCut & AIF1 wire."""
    cfg = JaxFieldConfig(
        n_agents=24,
        k_max=16,
        grid_n=10,
        precision="float32",
        seed=17,
    )
    eng = JaxSocialFieldEngine(cfg)
    assert eng.precision == "float32"
    assert eng.x.dtype == np.float32
    assert eng.cell_x.dtype == jnp.float32
    info = eng.runtime_info()
    assert info["precision"] == "float32"
    assert len(info["device"]) > 0

    for _ in range(5):
        eng.step()

    assert eng.frame_id == 5
    assert eng.x.dtype == np.float32
    assert np.all(np.isfinite(eng.x))
    assert np.all(np.isfinite(eng.bx))
    assert np.all(np.isfinite(eng.grid_zx))
    assert np.all(np.isfinite(eng.free_energy))

    bd = eng.eval_term_breakdown(0)
    assert bd["hasGraftDebt"] is False
    assert len(bd["terms"]) == 8
    sum_e = sum(t["energy"] for t in bd["terms"] if t["enabled"])
    assert sum_e == pytest.approx(bd["totalEnergy"], abs=1e-5)

    # commCut toggle cleanly severs social terms and edges in float32 mode
    eng.set_comm_cut(True)
    eng.step()
    bd_cut = eng.eval_term_breakdown(0)
    by_id = {t["id"]: t for t in bd_cut["terms"]}
    assert by_id["social_belief_bms"]["energy"] == 0.0
    assert by_id["social_conformity"]["energy"] == 0.0
    assert eng.extract_top_k_edges()[2].size == 0

    # Binary AIF1 wire round-trip
    frame = world_frame_from_engine(eng, include_grid=True, include_edges=True)
    raw = encode_world_frame_binary(frame)
    dec = decode_world_frame_binary(raw)
    assert dec.count == 24
    assert np.array_equal(dec.x, frame.x)
    assert np.array_equal(dec.bx, frame.bx)


# ---------------------------------------------------------------------------
# 11. Quick N = 1000 Compiled Step Sanity Check
# ---------------------------------------------------------------------------


def test_n1000_compiled_step_sanity() -> None:
    """Quick N = 1000 JIT-compiled thermodynamic-density step completes cleanly and stays finite."""
    cfg = JaxFieldConfig(
        n_agents=1000,
        k_max=16,
        grid_n=32,
        arena_radius=3.5,
        half_extent=4.0,
        sense_cutoff=0.45,
        world_cutoff=0.60,
        seed=42,
    )
    eng = JaxSocialFieldEngine(cfg)
    eng.step()
    eng.step()

    assert eng.frame_id == 2
    assert np.all(np.isfinite(eng.x))
    assert np.all(np.isfinite(eng.bx))
    assert np.all(np.isfinite(eng.grid_zx))

    # Pack full N=1000 frame -> verify exact expected binary wire size
    frame = world_frame_from_engine(eng, include_grid=True, include_edges=True, max_edges=256)
    raw = encode_world_frame_binary(frame)
    hdr = decode_binary_frame_header(raw)
    assert hdr.agent_count == 1000
    assert hdr.grid_n == 32
    assert len(raw) == 32 + 48 * 1000 + 16 * (32 * 32) + 12 * frame.edge_count
