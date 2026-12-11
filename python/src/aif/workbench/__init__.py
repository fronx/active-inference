"""Active Inference diagnostics, bifurcation sweeps, and behavioral contracts."""

from aif.workbench.contracts import (
    assert_bistable,
    assert_diagnostics_ok,
    assert_shared_physics,
)
from aif.workbench.diagnostics import DiagnosticIssue, DiagnosticReport, diagnose
from aif.workbench.sweeps import HysteresisResult, SweepResult, hysteresis_sweep, sweep_1d

__all__ = [
    "DiagnosticIssue",
    "DiagnosticReport",
    "HysteresisResult",
    "SweepResult",
    "assert_bistable",
    "assert_diagnostics_ok",
    "assert_shared_physics",
    "diagnose",
    "hysteresis_sweep",
    "sweep_1d",
]
