"""Discrete and continuous active inference model adapters."""

from aif.adapters.continuous import ContinuousAdapter, ContinuousModel
from aif.adapters.discrete import DiscreteAdapter, DiscreteModel, FactorSpec, ModalitySpec

__all__ = [
    "ContinuousAdapter",
    "ContinuousModel",
    "DiscreteAdapter",
    "DiscreteModel",
    "FactorSpec",
    "ModalitySpec",
]
