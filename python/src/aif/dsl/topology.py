"""Population roles, precision helpers, and NumPy/JAX-safe social & spatial field primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def xp_for(*vals: Any) -> Any:
    """Return ``jax.numpy`` if any argument is a JAX array/tracer, else ``numpy``."""
    for v in vals:
        if type(v).__module__.startswith("jax"):
            import jax.numpy as jnp

            return jnp
    return np


def sigmoid(x: Any, xp: Any | None = None) -> Any:
    """Numerically smooth logistic sigmoid (NumPy & JAX safe)."""
    ns = xp if xp is not None else xp_for(x)
    return 1.0 / (1.0 + ns.exp(-x))


def softplus(x: Any, scale: float = 4.0, xp: Any | None = None) -> Any:
    """Overflow-safe smooth softplus ``log(1 + exp(scale * x)) / scale`` (NumPy & JAX safe)."""
    ns = xp if xp is not None else xp_for(x)
    sx = scale * x
    return (ns.maximum(sx, 0.0) + ns.log1p(ns.exp(-ns.abs(sx)))) / scale


def inv_sigmoid(y: float) -> float:
    """Inverse logistic sigmoid clamped strictly inside ``(0, 1)``."""
    yc = min(max(float(y), 1e-4), 1.0 - 1e-4)
    return float(np.log(yc / (1.0 - yc)))


def inv_softplus(y: float, scale: float = 4.0) -> float:
    """Inverse smooth softplus clamped strictly positive."""
    yc = max(float(y), float(np.exp(-8.0)))
    return float(np.log(np.exp(scale * yc) - 1.0) / scale)


@dataclass(frozen=True)
class LogPrec:
    """Explicit log-precision marker so ``LogPrec(3.0)`` compiles cleanly to ``exp(3.0)``."""

    value: float

    def to_precision(self) -> float:
        return float(np.exp(self.value))


@dataclass(frozen=True)
class RoleSpec:
    """Per-agent vector builder keyed by named population roles (supports scalars or ``LogPrec``)."""

    default: float | LogPrec
    overrides: Mapping[str, float | LogPrec] = field(default_factory=dict)

    def resolve(self, population: Population, *, as_precision: bool = False) -> NDArray[np.float64]:
        def _conv(val: float | LogPrec) -> float:
            if isinstance(val, LogPrec):
                return val.to_precision()
            return float(val)

        out = np.full(population.size, _conv(self.default), dtype=np.float64)
        for role_name, val in self.overrides.items():
            idx = population.indices(role_name)
            out[idx] = _conv(val)
        return out


def by_role(default: float | LogPrec, **overrides: float | LogPrec) -> RoleSpec:
    """Declaratively build a per-agent value/precision vector by named population role."""
    return RoleSpec(default=default, overrides=overrides)


RoleIndex = int | slice | Sequence[int]


@dataclass(frozen=True)
class Population:
    """Named multi-agent population with role slices and topology helpers."""

    size: int
    roles: Mapping[str, RoleIndex] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError(f"Population size must be >= 1, got {self.size}.")
        for role_name in self.roles:
            self.indices(role_name)

    def indices(self, role: str) -> NDArray[np.intp]:
        """Resolve a named role into validated 1D integer agent indices."""
        if role not in self.roles:
            raise KeyError(f"Unknown population role {role!r}. Available: {list(self.roles)}.")
        spec = self.roles[role]
        all_idx = np.arange(self.size, dtype=np.intp)
        if isinstance(spec, int):
            idx = np.array([all_idx[spec]], dtype=np.intp)
        elif isinstance(spec, slice):
            idx = all_idx[spec]
        else:
            idx = np.asarray([all_idx[int(i)] for i in spec], dtype=np.intp)
        return idx

    def vector(self, default: float | LogPrec, **overrides: float | LogPrec) -> NDArray[np.float64]:
        """Materialize a 1D per-agent vector immediately."""
        return by_role(default, **overrides).resolve(self)

    def describe(self) -> dict[str, Any]:
        return {
            "size": int(self.size),
            "roles": {k: self.indices(k).tolist() for k in self.roles},
        }


def resolve_vector(
    spec: float | int | LogPrec | RoleSpec | ArrayLike | None,
    size: int,
    *,
    population: Population | None = None,
    default: float = 0.0,
) -> NDArray[np.float64]:
    """Resolve scalar, ``LogPrec``, ``RoleSpec``, or array into a 1D float64 vector of length ``size``."""
    if spec is None:
        return np.full(size, float(default), dtype=np.float64)
    if isinstance(spec, LogPrec):
        return np.full(size, spec.to_precision(), dtype=np.float64)
    if isinstance(spec, RoleSpec):
        if population is None:
            raise ValueError("RoleSpec requires the ContinuousSystem to have a Population.")
        vec = spec.resolve(population)
        if vec.size != size:
            raise ValueError(f"RoleSpec length {vec.size} does not match expected size {size}.")
        return vec
    if isinstance(spec, (int, float, np.floating, np.integer)):
        return np.full(size, float(spec), dtype=np.float64)
    arr = np.asarray(spec, dtype=np.float64).reshape(-1)
    if arr.size == 1 and size > 1:
        return np.full(size, float(arr[0]), dtype=np.float64)
    if arr.size != size:
        raise ValueError(f"Vector length {arr.size} does not match expected size {size}.")
    return arr


# ---------------------------------------------------------------------------
# NumPy & JAX-safe collective field primitives
# ---------------------------------------------------------------------------


def weighted_mean(values: Any, weights: Any, *, eps: float = 1e-4, xp: Any | None = None) -> Any:
    """Weighted scalar mean ``sum(w * v) / (sum(w) + eps)`` (NumPy & JAX safe)."""
    ns = xp if xp is not None else xp_for(values, weights)
    w_pos = ns.maximum(weights, 0.0)
    return ns.sum(w_pos * values) / (ns.sum(w_pos) + eps)


def leave_one_out_mean(values: Any, weights: Any, *, eps: float = 1e-4, xp: Any | None = None) -> Any:
    """Per-agent leave-one-out weighted peer mean ``s_bar_{-i}`` (NumPy & JAX safe)."""
    ns = xp if xp is not None else xp_for(values, weights)
    n = int(values.shape[0])
    w_pos = ns.maximum(weights, 0.0)
    off_diag = 1.0 - ns.eye(n, dtype=ns.float64)
    w_mat = off_diag * w_pos[None, :]
    return (w_mat @ values) / (ns.sum(w_mat, axis=1) + eps)


def weighted_rms_spread(
    values: Any,
    weights: Any,
    *,
    smooth_eps: float = 0.05,
    eps: float = 1e-4,
    xp: Any | None = None,
) -> Any:
    """Smooth weighted RMS spread around the weighted mean (zero-safe under JAX autodiff)."""
    ns = xp if xp is not None else xp_for(values, weights)
    w_pos = ns.maximum(weights, 0.0)
    w_sum = ns.sum(w_pos) + eps
    mean = ns.sum(w_pos * values) / w_sum
    var = ns.sum(w_pos * (values - mean) ** 2) / w_sum
    return ns.sqrt(var + smooth_eps * smooth_eps) - smooth_eps


def spatial_field(
    positions: Any,
    signals: Any,
    *,
    targets: Any | None = None,
    decay: float = 1.0,
    xp: Any | None = None,
) -> Any:
    """Exponentially decayed Euclidean signal field (zero-safe norm for JAX autodiff)."""
    ns = xp if xp is not None else xp_for(positions, signals, targets)
    pos = ns.asarray(positions, dtype=ns.float64)
    sig = ns.asarray(signals, dtype=ns.float64)
    pts = pos if targets is None else ns.asarray(targets, dtype=ns.float64)

    diff = pts[:, :, None] - pos[:, None, :]
    sq_dist = ns.sum(diff * diff, axis=0)
    safe_sq = ns.where(sq_dist > 0.0, sq_dist, 1.0)
    dist = ns.where(sq_dist > 0.0, ns.sqrt(safe_sq), 0.0)
    weights = ns.exp(-decay * dist)
    return sig @ weights.T
