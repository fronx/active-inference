"""Executable behavioral contracts turning qualitative Active Inference intuitions into assertions."""

from __future__ import annotations

from collections.abc import Mapping

from aif.adapters.continuous import ContinuousModel
from aif.workbench.diagnostics import DiagnosticReport, diagnose
from aif.workbench.sweeps import HysteresisResult


def assert_shared_physics(models: Mapping[str, ContinuousModel]) -> None:
    """Assert that every regime in ``models`` shares identical observe/expect/dynamics functions."""
    if not models:
        raise ValueError("assert_shared_physics requires at least one model.")
    items = list(models.items())
    ref_name, ref = items[0]
    for name, m in items[1:]:
        assert m.observe is ref.observe, f"Regime {name!r} has different observe() from {ref_name!r}."
        assert m.expect is ref.expect, f"Regime {name!r} has different expect() from {ref_name!r}."
        assert m.process_dynamics is ref.process_dynamics, (
            f"Regime {name!r} has different process_dynamics() from {ref_name!r}."
        )
        assert m.model_dynamics is ref.model_dynamics, (
            f"Regime {name!r} has different model_dynamics() from {ref_name!r}."
        )
    for name, m in items:
        assert m.process_params == m.model_params, (
            f"Regime {name!r} breaks strict shared physics (process_params != model_params)."
        )


def assert_diagnostics_ok(model: ContinuousModel, *, check_jax: bool = False) -> DiagnosticReport:
    """Run ``diagnose(model)`` and assert zero error-level guardrail violations."""
    report = diagnose(model, check_jax=check_jax)
    errors = [i for i in report.issues if i.severity == "error"]
    assert report.ok, f"Diagnostics failed for '{model.name}': {[e.message for e in errors]}"
    return report


def assert_bistable(
    hysteresis: HysteresisResult,
    *,
    min_gap: float = 0.35,
    min_points: int = 1,
) -> None:
    """Assert that a two-branch hysteresis sweep exhibits a genuine bistable window."""
    qualifying = [i for i, g in enumerate(hysteresis.gaps) if g >= min_gap]
    assert len(qualifying) >= min_points, (
        f"Expected at least {min_points} bistable point(s) with |Δ{hysteresis.gap_metric}| >= {min_gap}, "
        f"found {len(qualifying)} (max gap = {max(hysteresis.gaps, default=0.0):.3f})."
    )
