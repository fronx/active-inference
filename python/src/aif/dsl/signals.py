"""Composable smooth exogenous signal streams compiled into ``DEM.C`` / ``DEM.U``.

Using explicit signal streams instead of hidden wall-clock state ensures ``temporal_embed``
computes exact generalized time derivatives for continuous active inference models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Signal(ABC):
    """Base class for time-varying exogenous signals evaluated on normalized ``t in [0, 1]``."""

    @abstractmethod
    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        """Evaluate the signal on ``timesteps`` evenly spaced samples in ``[0, 1]``."""

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this signal."""
        return {"type": type(self).__name__}

    def __add__(self, other: Signal | float) -> Signal:
        rhs = other if isinstance(other, Signal) else ConstantSignal(float(other))
        return BinarySignal("add", self, rhs)

    def __radd__(self, other: float) -> Signal:
        return ConstantSignal(float(other)) + self

    def __sub__(self, other: Signal | float) -> Signal:
        rhs = other if isinstance(other, Signal) else ConstantSignal(float(other))
        return BinarySignal("sub", self, rhs)

    def __rsub__(self, other: float) -> Signal:
        return ConstantSignal(float(other)) - self

    def __mul__(self, other: Signal | float) -> Signal:
        rhs = other if isinstance(other, Signal) else ConstantSignal(float(other))
        return BinarySignal("mul", self, rhs)

    def __rmul__(self, other: float) -> Signal:
        return ConstantSignal(float(other)) * self

    def __neg__(self) -> Signal:
        return ConstantSignal(-1.0) * self


@dataclass(frozen=True)
class ConstantSignal(Signal):
    """Constant exogenous value over the full horizon."""

    value: float = 0.0

    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        return np.full(int(timesteps), float(self.value), dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        return {"type": "ConstantSignal", "value": float(self.value)}


@dataclass(frozen=True)
class SigmoidStep(Signal):
    """Smooth logistic step from ``baseline`` to ``baseline + target`` around ``onset``."""

    target: float
    onset: float = 0.25
    steepness: float = 14.0
    baseline: float = 0.0

    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        t = np.linspace(0.0, 1.0, int(timesteps), dtype=np.float64)
        step = 1.0 / (1.0 + np.exp(-float(self.steepness) * (t - float(self.onset))))
        return np.asarray(float(self.baseline) + float(self.target) * step, dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        return {
            "type": "SigmoidStep",
            "target": float(self.target),
            "onset": float(self.onset),
            "steepness": float(self.steepness),
            "baseline": float(self.baseline),
        }


@dataclass(frozen=True)
class GaussianPulses(Signal):
    """Sum of smooth Gaussian pulses over normalized time ``t in [0, 1]``."""

    centers: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
    amplitude: float = 1.0
    width: float = 0.05
    baseline: float = 0.0

    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        t = np.linspace(0.0, 1.0, int(timesteps), dtype=np.float64)
        out = np.full_like(t, float(self.baseline))
        denom = 2.0 * float(self.width) ** 2
        for c in self.centers:
            out = out + float(self.amplitude) * np.exp(-((t - float(c)) ** 2) / denom)
        return np.asarray(out, dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        return {
            "type": "GaussianPulses",
            "centers": [float(c) for c in self.centers],
            "amplitude": float(self.amplitude),
            "width": float(self.width),
            "baseline": float(self.baseline),
        }


@dataclass(frozen=True)
class CustomSignal(Signal):
    """Signal defined by an arbitrary function ``fn(t_grid) -> array``."""

    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    label: str = "custom"

    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        t = np.linspace(0.0, 1.0, int(timesteps), dtype=np.float64)
        arr = np.asarray(self.fn(t), dtype=np.float64).reshape(-1)
        if arr.size != int(timesteps):
            raise ValueError(f"CustomSignal '{self.label}' returned {arr.size} samples, expected {timesteps}.")
        return arr

    def describe(self) -> dict[str, Any]:
        return {"type": "CustomSignal", "label": self.label}


@dataclass(frozen=True)
class BinarySignal(Signal):
    """Arithmetic combination of two signals."""

    op: str
    left: Signal
    right: Signal

    def evaluate(self, timesteps: int) -> NDArray[np.float64]:
        a = self.left.evaluate(timesteps)
        b = self.right.evaluate(timesteps)
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return a * b
        raise ValueError(f"Unsupported signal op: {self.op!r}")

    def describe(self) -> dict[str, Any]:
        return {"type": f"Signal({self.op})", "left": self.left.describe(), "right": self.right.describe()}


def as_signal(spec: Signal | float | int | NDArray[np.float64]) -> Signal:
    """Coerce a scalar, array, or ``Signal`` into a ``Signal``."""
    if isinstance(spec, Signal):
        return spec
    if isinstance(spec, (int, float, np.floating, np.integer)):
        return ConstantSignal(float(spec))
    arr = np.asarray(spec, dtype=np.float64).reshape(-1)
    return CustomSignal(fn=lambda t, _arr=arr: _arr[: t.size], label="array")
