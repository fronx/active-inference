"""Unified result envelopes and adapter protocol shared across discrete and continuous models."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from aif.solvers.adem import ADEMResult
from aif.solvers.mdp_vb_x import MDPResult


def _to_json_value(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_value(v) for v in obj]
    return obj


@dataclass
class FreeEnergyTrace:
    """Variational (and optional expected) free energy trace over a simulation."""

    variational: NDArray[np.float64]  # (T,) negative free energy (J for ADEM, H for MDP)
    total: float
    expected_by_policy: NDArray[np.float64] | None = None  # (Np, T) for discrete G
    variational_by_policy: NDArray[np.float64] | None = None  # (Np, T) for discrete F

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "variational": _to_json_value(self.variational),
            "total": float(self.total),
        }
        if self.expected_by_policy is not None:
            out["expected_by_policy"] = _to_json_value(self.expected_by_policy)
        if self.variational_by_policy is not None:
            out["variational_by_policy"] = _to_json_value(self.variational_by_policy)
        return out


@dataclass
class SimulationResult:
    """Unified simulation result emitted by both continuous and discrete adapters."""

    paradigm: Literal["continuous", "discrete"]
    timesteps: int
    observations: dict[str, NDArray[Any]]
    beliefs: dict[str, NDArray[np.float64]]
    actions: dict[str, NDArray[Any]]
    free_energy: FreeEnergyTrace
    raw: ADEMResult | MDPResult
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "paradigm": self.paradigm,
            "timesteps": int(self.timesteps),
            "observations": _to_json_value(self.observations),
            "beliefs": _to_json_value(self.beliefs),
            "actions": _to_json_value(self.actions),
            "free_energy": self.free_energy.to_json_dict(),
            "metadata": _to_json_value(self.metadata),
        }


@dataclass
class MultiTrialResult:
    """Ordered sequence of ``SimulationResult`` objects from a multi-trial discrete run."""

    trials: list[SimulationResult]

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, index: int) -> SimulationResult:
        return self.trials[index]

    def __iter__(self) -> Iterator[SimulationResult]:
        return iter(self.trials)

    def to_json_dict(self) -> dict[str, Any]:
        return {"trials": [t.to_json_dict() for t in self.trials]}


@runtime_checkable
class ActiveInferenceAdapter(Protocol):
    """Protocol implemented by discrete and continuous model adapters."""

    @property
    def paradigm(self) -> Literal["continuous", "discrete"]: ...

    def compile(self) -> Any: ...

    def solve(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        **kwargs: Any,
    ) -> SimulationResult | MultiTrialResult: ...
