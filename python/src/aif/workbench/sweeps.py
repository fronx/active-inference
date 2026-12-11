"""1D parameter sweeps and two-branch hysteresis (bimodal membrane) phase probes."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from aif.adapters.continuous import ContinuousModel
from aif.core.types import SimulationResult
from aif.math.diff import DiffKind


@dataclass(frozen=True)
class SweepResult:
    """Results of a 1D parameter sweep over a continuous Active Inference model."""

    param_name: str
    values: list[float]
    metrics: dict[str, list[float]]
    elapsed_ms: float

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "paramName": self.param_name,
            "values": self.values,
            "metrics": self.metrics,
            "elapsedMs": round(self.elapsed_ms, 2),
        }


@dataclass(frozen=True)
class HysteresisResult:
    """Two-branch phase sweep comparing attractors from contrasting initial conditions."""

    param_name: str
    values: list[float]
    branch_a_label: str
    branch_b_label: str
    branch_a: dict[str, list[float]]
    branch_b: dict[str, list[float]]
    gap_metric: str
    gaps: list[float]
    bistable_indices: list[int]
    bistable_range: tuple[float, float] | None
    elapsed_ms: float

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "paramName": self.param_name,
            "values": self.values,
            "branchALabel": self.branch_a_label,
            "branchBLabel": self.branch_b_label,
            "branchA": self.branch_a,
            "branchB": self.branch_b,
            "gapMetric": self.gap_metric,
            "gaps": self.gaps,
            "bistableIndices": self.bistable_indices,
            "bistableRange": list(self.bistable_range) if self.bistable_range is not None else None,
            "elapsedMs": round(self.elapsed_ms, 2),
        }


def sweep_1d(
    build_model: Callable[[float], ContinuousModel],
    values: Sequence[float],
    extract_metrics: Callable[[SimulationResult], dict[str, float]],
    *,
    param_name: str = "param",
    diff: DiffKind = "finite_diff",
) -> SweepResult:
    """Evaluate a 1D parameter sweep and collect scalar summary metrics per point."""
    t0 = time.perf_counter()
    vals = [float(v) for v in values]
    metrics_acc: dict[str, list[float]] = {}

    for v in vals:
        model = build_model(v)
        res = model.solve(diff=diff)
        row = extract_metrics(res)
        for k, val in row.items():
            metrics_acc.setdefault(k, []).append(float(val))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SweepResult(
        param_name=param_name,
        values=vals,
        metrics=metrics_acc,
        elapsed_ms=elapsed_ms,
    )


def hysteresis_sweep(
    build_branch_a: Callable[[float], ContinuousModel],
    build_branch_b: Callable[[float], ContinuousModel],
    values: Sequence[float],
    extract_metrics: Callable[[SimulationResult], dict[str, float]],
    *,
    param_name: str = "param",
    branch_a_label: str = "Start Inside",
    branch_b_label: str = "Start Outside",
    gap_metric: str = "standing",
    bistable_threshold: float = 0.35,
    diff: DiffKind = "finite_diff",
) -> HysteresisResult:
    """Compare two initial-condition branches across a 1D parameter grid to map bistable hysteresis."""
    t0 = time.perf_counter()
    res_a = sweep_1d(build_branch_a, values, extract_metrics, param_name=param_name, diff=diff)
    res_b = sweep_1d(build_branch_b, values, extract_metrics, param_name=param_name, diff=diff)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if gap_metric not in res_a.metrics or gap_metric not in res_b.metrics:
        raise KeyError(
            f"gap_metric {gap_metric!r} missing from extracted metrics ({list(res_a.metrics)})."
        )

    arr_a = np.asarray(res_a.metrics[gap_metric], dtype=np.float64)
    arr_b = np.asarray(res_b.metrics[gap_metric], dtype=np.float64)
    gaps = np.abs(arr_a - arr_b)
    bistable_idx = [int(i) for i, g in enumerate(gaps) if g >= bistable_threshold]
    bistable_range = (
        (res_a.values[bistable_idx[0]], res_a.values[bistable_idx[-1]]) if bistable_idx else None
    )

    return HysteresisResult(
        param_name=param_name,
        values=res_a.values,
        branch_a_label=branch_a_label,
        branch_b_label=branch_b_label,
        branch_a=res_a.metrics,
        branch_b=res_b.metrics,
        gap_metric=gap_metric,
        gaps=[float(g) for g in gaps],
        bistable_indices=bistable_idx,
        bistable_range=bistable_range,
        elapsed_ms=elapsed_ms,
    )
