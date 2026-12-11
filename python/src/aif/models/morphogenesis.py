"""Multi-agent morphogenesis model (port of Friston et al. 2015 / DEM_morphogenesis.m)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.adapters.continuous import ContinuousModel
from aif.core.layout import StateLayout
from aif.math.linalg import spm_softmax
from aif.solvers.adem import ADEMOptions


def _xp(*vals: Any) -> Any:
    for v in vals:
        if type(v).__module__.startswith("jax"):
            import jax.numpy as jnp

            return jnp
    return np


@dataclass(frozen=True)
class MorphogenesisParams:
    """Target morphology (P.position, P.signal, P.sense) and cell count."""

    position: NDArray[np.float64]  # (2, n_cells)
    signal: NDArray[np.float64]  # (4, n_cells)
    sense: NDArray[np.float64]  # (4, n_cells)

    @property
    def n_cells(self) -> int:
        return int(self.position.shape[1])

    @property
    def n_signals(self) -> int:
        return int(self.signal.shape[0])


def morphogenesis_sense(
    position: Any,
    signal: Any,
    y: Any | None = None,
    *,
    decay: float = 1.0,
) -> Any:
    """Compute exponentially decayed spatial signal concentrations (NumPy & JAX safe).

    Uses a zero-safe Euclidean norm so ``d/dp ||p_i - p_i|| = 0`` cleanly under JAX autodiff.
    """
    xp = _xp(position, signal, y)
    pos = xp.asarray(position, dtype=xp.float64)  # (2, n_src)
    sig = xp.asarray(signal, dtype=xp.float64)  # (m, n_src)
    pts = pos if y is None else xp.asarray(y, dtype=xp.float64)  # (2, n_dst)

    # Pairwise squared distances: (n_dst, n_src)
    diff = pts[:, :, None] - pos[:, None, :]  # (2, n_dst, n_src)
    sq_dist = xp.sum(diff * diff, axis=0)
    safe_sq = xp.where(sq_dist > 0.0, sq_dist, 1.0)
    dist = xp.where(sq_dist > 0.0, xp.sqrt(safe_sq), 0.0)
    weights = xp.exp(-decay * dist)  # (n_dst, n_src)
    return sig @ weights.T  # (m, n_dst)


def target_morphology(layout: Literal[2, 4] = 2) -> MorphogenesisParams:
    """Build the target morphology ``P`` matching ``DEM_morphogenesis.m`` (L=2: 8 cells, L=4: 16 cells)."""
    if layout == 2:
        target = np.array(
            [
                [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                [2, 0, 0, 0, 0, 0, 4, 0, 4, 0, 3],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=int,
        )
    elif layout == 4:
        target = np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 4, 0, 1, 0, 0],
                [0, 0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=int,
        )
    else:
        raise ValueError(f"Unsupported morphogenesis target layout: {layout!r} (expected 2 or 4).")

    # Extract in Fortran column-major order matching MATLAB's [y, x] = find(p(:, :, 1))
    channels = np.stack(
        [
            (target > 0).astype(np.float64),
            ((target == 2) | (target == 1)).astype(np.float64),
            ((target == 3) | (target == 1)).astype(np.float64),
            (target == 4).astype(np.float64),
        ],
        axis=0,
    )
    flat_mask = channels[0].ravel(order="F") > 0
    rows, cols = np.indices(target.shape)
    yy = (rows.ravel(order="F")[flat_mask] + 1).astype(np.float64)
    xx = (cols.ravel(order="F")[flat_mask] + 1).astype(np.float64)
    coords = np.column_stack([xx, yy])
    position = (coords - np.mean(coords, axis=0, keepdims=True)).T / 2.0

    signal = np.vstack([channels[i].ravel(order="F")[flat_mask] for i in range(4)])
    sense = np.asarray(morphogenesis_sense(position, signal), dtype=np.float64)
    return MorphogenesisParams(position=position, signal=signal, sense=sense)


def _softmax_xp(logits: Any, xp: Any) -> Any:
    if xp is np:
        return spm_softmax(logits)
    shifted = logits - xp.max(logits, axis=0, keepdims=True)
    ex = xp.exp(shifted)
    return ex / xp.sum(ex, axis=0, keepdims=True)


def build_morphogenesis_model(
    *,
    layout: Literal[2, 4] = 2,
    timesteps: int = 32,
    initial_identity_logits: ArrayLike | None = None,
    seed: int = 0,
) -> ContinuousModel:
    """Build the multi-agent morphogenesis model via ``ContinuousModel``."""
    P = target_morphology(layout)
    n = P.n_cells
    m = P.n_signals

    if initial_identity_logits is not None:
        logits0 = np.asarray(initial_identity_logits, dtype=np.float64).reshape(n, n)
    else:
        logits0 = np.random.default_rng(seed).standard_normal((n, n)) / 8.0

    obs_layout = StateLayout.from_shapes({"position": (2, n), "signal": (m, n), "sense": (m, n)}, order="F")
    act_layout = StateLayout.from_shapes({"position": (2, n), "signal": (m, n)}, order="F")
    bel_layout = StateLayout.from_shapes({"identityLogits": (n, n)}, order="F")

    # Initial expectations and actions at t = 0 (signalStrength = 0)
    id_belief0 = spm_softmax(logits0)
    init_pos = P.position @ id_belief0
    init_sig = P.signal @ id_belief0
    init_obs = {"position": init_pos, "signal": init_sig, "sense": np.zeros((m, n), dtype=np.float64)}
    init_act = {"position": init_pos, "signal": init_sig}

    # Action restriction matrix R: each cell's actions only affect its own position/signal/sense
    R = obs_layout.build_restriction(
        act_layout,
        {
            ("position", "position"): np.kron(np.eye(n), np.ones((2, 2))),
            ("signal", "signal"): np.kron(np.eye(n), np.ones((m, m))),
            ("sense", "position"): np.kron(np.eye(n), np.ones((m, 2))),
            ("sense", "signal"): np.kron(np.eye(n), np.ones((m, m))),
        },
    )

    def observe(
        x: dict[str, Any], v: dict[str, Any], action: dict[str, Any], params: Any, t: float
    ) -> dict[str, Any]:
        xp = _xp(action["position"], action["signal"], t)
        strength = 1.0 - xp.exp(-2.0 * t)
        pos = action["position"]
        sig = action["signal"]
        sense = strength * morphogenesis_sense(pos, sig)
        return {"position": pos, "signal": sig, "sense": sense}

    def expect(
        x: dict[str, Any], beliefs: dict[str, Any], params: MorphogenesisParams, t: float
    ) -> dict[str, Any]:
        xp = _xp(beliefs["identityLogits"], t)
        strength = 1.0 - xp.exp(-2.0 * t)
        id_belief = _softmax_xp(beliefs["identityLogits"], xp)
        pos_p = xp.asarray(params.position, dtype=xp.float64)
        sig_p = xp.asarray(params.signal, dtype=xp.float64)
        sns_p = xp.asarray(params.sense, dtype=xp.float64)
        return {
            "position": pos_p @ id_belief,
            "signal": sig_p @ id_belief,
            "sense": strength * (sns_p @ id_belief),
        }

    return ContinuousModel(
        name=f"morphogenesis:L{layout}",
        timesteps=timesteps,
        observations=obs_layout,
        beliefs=bel_layout,
        actions=act_layout,
        observe=observe,
        expect=expect,
        process_params=P,
        model_params=P,
        initial_observations=init_obs,
        initial_expected_observations=init_obs,
        initial_beliefs={"identityLogits": logits0},
        initial_actions=init_act,
        cause_priors=np.zeros((n * n, timesteps), dtype=np.float64),
        exogenous_input=np.zeros((1, timesteps), dtype=np.float64),
        sensory_precision=float(np.exp(3.0)),
        prior_precision=float(np.exp(-2.0)),
        process_obs_precision=float(np.exp(16.0)),
        process_cause_precision=float(np.exp(16.0)),
        action_precision=float(np.exp(2.0)),
        restriction_matrix=R,
        options=ADEMOptions(d=1, n=2, s=1.0),
        vectorized=False,
    )
