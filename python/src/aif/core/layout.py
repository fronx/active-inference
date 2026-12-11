"""Compiled named-field <-> flat-vector layout (zero-overhead replacement for spm_vec/spm_unvec)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class FieldSpec:
    """Metadata for a single named tensor field inside a flat state vector."""

    name: str
    shape: tuple[int, ...] = ()
    default: float = 0.0

    @property
    def size(self) -> int:
        return int(prod(self.shape)) if self.shape else 1


class StateLayout:
    """Bijective schema mapping between named tensor dicts and flat 1D vectors.

    Compiles contiguous slices once at construction time so ``pack()`` and ``unpack()``
    avoid recursive struct traversal. Defaults to column-major (``order='F'``) for
    exact compatibility with SPM12 Kronecker products and restriction matrices.
    """

    def __init__(
        self,
        fields: Sequence[FieldSpec],
        *,
        order: Literal["F", "C"] = "F",
    ) -> None:
        self.order: Literal["F", "C"] = order
        self._fields: tuple[FieldSpec, ...] = tuple(fields)
        self._by_name: dict[str, FieldSpec] = {}
        self._slices: dict[str, slice] = {}

        offset = 0
        for spec in self._fields:
            if spec.name in self._by_name:
                raise ValueError(f"Duplicate field name in StateLayout: {spec.name!r}")
            self._by_name[spec.name] = spec
            self._slices[spec.name] = slice(offset, offset + spec.size)
            offset += spec.size
        self._size = offset

    @classmethod
    def from_shapes(
        cls,
        shapes: Mapping[str, tuple[int, ...] | int],
        *,
        order: Literal["F", "C"] = "F",
    ) -> StateLayout:
        specs: list[FieldSpec] = []
        for name, raw_shape in shapes.items():
            if isinstance(raw_shape, int):
                shape = () if raw_shape == 1 else (raw_shape,)
            else:
                shape = tuple(int(d) for d in raw_shape)
            specs.append(FieldSpec(name=name, shape=shape))
        return cls(specs, order=order)

    @classmethod
    def from_names(
        cls,
        names: Sequence[str],
        *,
        order: Literal["F", "C"] = "F",
    ) -> StateLayout:
        return cls([FieldSpec(name=n, shape=()) for n in names], order=order)

    @classmethod
    def from_template(
        cls,
        template: Mapping[str, ArrayLike | float],
        *,
        order: Literal["F", "C"] = "F",
    ) -> StateLayout:
        specs: list[FieldSpec] = []
        for name, val in template.items():
            arr = np.asarray(val, dtype=np.float64)
            specs.append(FieldSpec(name=name, shape=arr.shape))
        return cls(specs, order=order)

    @classmethod
    def empty(cls, *, order: Literal["F", "C"] = "F") -> StateLayout:
        return cls([], order=order)

    @property
    def size(self) -> int:
        return self._size

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self._fields)

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return self._fields

    def slice_of(self, name: str) -> slice:
        return self._slices[name]

    def shape_of(self, name: str) -> tuple[int, ...]:
        return self._by_name[name].shape

    def zeros(self) -> NDArray[np.float64]:
        return np.zeros((self._size,), dtype=np.float64)

    def defaults(self) -> NDArray[np.float64]:
        if self._size == 0:
            return np.zeros((0,), dtype=np.float64)
        out = np.empty((self._size,), dtype=np.float64)
        for spec in self._fields:
            out[self._slices[spec.name]] = spec.default
        return out

    def pack(self, values: Mapping[str, Any], *, xp: Any = np) -> Any:
        """Pack a dict of named arrays/scalars into a flat 1D vector (supports NumPy & JAX)."""
        if self._size == 0:
            return xp.zeros((0,), dtype=xp.float64)

        parts: list[Any] = []
        for spec in self._fields:
            if spec.name not in values:
                raise KeyError(f"Missing required field {spec.name!r} for StateLayout.")
            arr = xp.asarray(values[spec.name], dtype=xp.float64)
            if spec.shape == ():
                flat = xp.reshape(arr, (1,))
            else:
                if arr.shape != spec.shape:
                    raise ValueError(f"Field {spec.name!r} has shape {arr.shape}, expected {spec.shape}.")
                if self.order == "F" and arr.ndim > 1:
                    flat = xp.reshape(xp.swapaxes(arr, 0, -1) if arr.ndim == 2 else xp.transpose(arr), (-1,))
                else:
                    flat = xp.reshape(arr, (-1,))
            parts.append(flat)
        return xp.concatenate(parts, axis=0)

    def unpack(self, vec: Any) -> dict[str, Any]:
        """Unpack a flat 1D vector into a dict of named arrays/scalars (supports NumPy & JAX)."""
        if self._size == 0:
            return {}
        if vec.shape != (self._size,):
            vec = vec.reshape((self._size,))
        out: dict[str, Any] = {}
        for spec in self._fields:
            sl = self._slices[spec.name]
            chunk = vec[sl]
            if spec.shape == ():
                out[spec.name] = chunk[0]
            elif len(spec.shape) == 1:
                out[spec.name] = chunk
            elif self.order == "F":
                # Reverse-shape reshape + transpose works identically in NumPy and JAX
                out[spec.name] = chunk.reshape(spec.shape[::-1]).T
            else:
                out[spec.name] = chunk.reshape(spec.shape)
        return out

    def unpack_trajectory(self, traj: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Unpack a ``(size, T)`` trajectory matrix into ``{name: (*shape, T)}``."""
        arr = np.asarray(traj, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != self._size:
            raise ValueError(f"Expected trajectory shape ({self._size}, T), got {arr.shape}.")
        T = arr.shape[1]
        out: dict[str, NDArray[np.float64]] = {}
        for spec in self._fields:
            chunk = arr[self._slices[spec.name], :]  # (spec.size, T)
            if spec.shape == ():
                out[spec.name] = chunk[0, :]
            else:
                out[spec.name] = chunk.reshape((*spec.shape, T), order=self.order)
        return out

    def build_restriction(
        self,
        action_layout: StateLayout,
        blocks: Mapping[tuple[str, str], ArrayLike],
    ) -> NDArray[np.float64]:
        """Build an ``(obs.size, act.size)`` action restriction matrix from named ``(obs, act)`` blocks."""
        R = np.zeros((self._size, action_layout.size), dtype=np.float64)
        for (obs_name, act_name), block in blocks.items():
            r_sl = self.slice_of(obs_name)
            c_sl = action_layout.slice_of(act_name)
            blk = np.asarray(block, dtype=np.float64)
            expected = (self._by_name[obs_name].size, action_layout._by_name[act_name].size)
            if blk.shape != expected:
                raise ValueError(
                    f"Restriction block ({obs_name!r}, {act_name!r}) has shape {blk.shape}, expected {expected}."
                )
            R[r_sl, c_sl] = blk
        return R
