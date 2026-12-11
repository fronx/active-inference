"""Unified core abstractions: StateLayout, SimulationResult, and solve()."""

from aif.core.layout import FieldSpec, StateLayout
from aif.core.runner import solve
from aif.core.types import (
    ActiveInferenceAdapter,
    FreeEnergyTrace,
    MultiTrialResult,
    SimulationResult,
)

__all__ = [
    "ActiveInferenceAdapter",
    "FieldSpec",
    "FreeEnergyTrace",
    "MultiTrialResult",
    "SimulationResult",
    "StateLayout",
    "solve",
]
