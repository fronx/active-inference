"""Compile-time physics guardrails and Jacobian diagnostics for continuous Active Inference models.

Catches classic SPM12/ADEM footguns before running a full integration:
- Non-finite initial process/model evaluations
- Action restriction matrices ``R`` masking out pure-dynamics actions (SPM12 masks only order 0)
- Dead/uncontrolled actions with zero ``U`` precision or zero Jacobian reachability
- Excessive state damping on motor-integrator plants that can flip order-2 ``dV/da`` signs
- Non-finite JAX autodiff Jacobians (e.g. unguarded ``sqrt(0)``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from aif.adapters.continuous import ContinuousModel
from aif.math.diff import DiffKind, JaxAutodiffBackend, resolve_diff_backend

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class DiagnosticIssue:
    """A single diagnostic finding emitted by ``diagnose(model)``."""

    severity: Severity
    code: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DiagnosticReport:
    """Structured diagnostic report for a compiled ``ContinuousModel``."""

    model_name: str
    ok: bool
    issues: list[DiagnosticIssue]
    checks: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "modelName": self.model_name,
            "ok": self.ok,
            "errorCount": sum(1 for i in self.issues if i.severity == "error"),
            "warningCount": sum(1 for i in self.issues if i.severity == "warning"),
            "infoCount": sum(1 for i in self.issues if i.severity == "info"),
            "issues": [i.to_json_dict() for i in self.issues],
            "checks": self.checks,
        }


def _safe_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        eq = a == b
        if isinstance(eq, np.ndarray):
            return bool(np.all(eq))
        return bool(eq)
    except Exception:
        return False


def diagnose(
    model: ContinuousModel,
    *,
    diff: DiffKind = "finite_diff",
    check_jax: bool = False,
) -> DiagnosticReport:
    """Run static and Jacobian guardrails on a ``ContinuousModel``."""
    issues: list[DiagnosticIssue] = []
    prob = model.compile()
    G0 = prob.G[0]
    G1 = prob.G[1]
    M0 = prob.M[0]
    M1 = prob.M[1]
    diff_backend = resolve_diff_backend(diff)

    xG0 = np.asarray(G0.x, dtype=np.float64).reshape(-1) if G0.x is not None else np.zeros((0,), dtype=np.float64)
    xM0 = np.asarray(M0.x, dtype=np.float64).reshape(-1) if M0.x is not None else np.zeros((0,), dtype=np.float64)
    vM0 = np.asarray(M1.v, dtype=np.float64).reshape(-1) if M1.v is not None else np.zeros((0,), dtype=np.float64)
    a0 = np.asarray(G1.a, dtype=np.float64).reshape(-1) if G1.a is not None else np.zeros((0,), dtype=np.float64)
    c0 = np.asarray(prob.C, dtype=np.float64)[:, 0] if np.asarray(prob.C).ndim == 2 else np.asarray(prob.C).reshape(-1)

    ny = int(G0.v.size) if G0.v is not None else 0
    na = int(a0.size)

    # 1. Shared-physics check
    params_shared = _safe_equal(model.process_params, model.model_params)
    states_shared = xG0.shape == xM0.shape and bool(np.allclose(xG0, xM0))
    if not params_shared:
        issues.append(
            DiagnosticIssue(
                severity="info",
                code="WORLD_MODEL_PARAMS_DIFFER",
                message="process_params differs from model_params (expected only for explicit world interventions).",
            )
        )

    # 2. Initial finiteness check
    assert G0.g is not None and M0.g is not None
    y_g = np.asarray(G0.g(xG0, c0, a0, G0.pE, 0.0), dtype=np.float64).reshape(-1)
    y_m = np.asarray(M0.g(xM0, vM0, M0.pE, 0.0), dtype=np.float64).reshape(-1)
    f_g = (
        np.asarray(G0.f(xG0, c0, a0, G0.pE, 0.0), dtype=np.float64).reshape(-1)
        if G0.f is not None and xG0.size > 0
        else np.zeros((0,), dtype=np.float64)
    )
    f_m = (
        np.asarray(M0.f(xM0, vM0, M0.pE, 0.0), dtype=np.float64).reshape(-1)
        if M0.f is not None and xM0.size > 0
        else np.zeros((0,), dtype=np.float64)
    )
    init_finite = all(bool(np.all(np.isfinite(arr))) for arr in (y_g, y_m, f_g, f_m))
    if not init_finite:
        issues.append(
            DiagnosticIssue(
                severity="error",
                code="INITIAL_NONFINITE",
                message="Non-finite values returned by initial observe/expect/dynamics evaluation at t=0.",
            )
        )

    # 3. Action reachability, R-mask order-0 guardrail, and motor-damping sign check
    adapter = model.adapter()
    act_names = adapter.action_layout.names
    R_mat = np.asarray(G0.R, dtype=np.float64) if G0.R is not None else None
    if G0.U is None:
        U_diag = np.zeros(ny, dtype=np.float64)
    elif np.ndim(G0.U) == 0:
        U_diag = np.full(ny, float(G0.U), dtype=np.float64)
    elif np.ndim(G0.U) == 1:
        U_diag = np.asarray(G0.U, dtype=np.float64)
    else:
        U_diag = np.diag(np.asarray(G0.U, dtype=np.float64))

    reachable_actions = 0
    if na > 0 and init_finite:
        # Probe at both a0 and an asymmetric active point so thresholded/spread-coupled actions register
        a_probe = a0 + 0.5 + 0.35 * np.sin(np.arange(na, dtype=np.float64) + 1.0)
        dg_da_0, _ = diff_backend.jacobian(lambda a: G0.g(xG0, c0, a, G0.pE, 0.5), a0)
        dg_da_p, _ = diff_backend.jacobian(lambda a: G0.g(xG0, c0, a, G0.pE, 0.5), a_probe)
        dg_da = np.maximum(np.abs(dg_da_0), np.abs(dg_da_p))

        if G0.f is not None and xG0.size > 0:
            df_da_0, _ = diff_backend.jacobian(lambda a: G0.f(xG0, c0, a, G0.pE, 0.5), a0)
            df_da_p, _ = diff_backend.jacobian(lambda a: G0.f(xG0, c0, a, G0.pE, 0.5), a_probe)
            df_da = np.maximum(np.abs(df_da_0), np.abs(df_da_p))
            df_dx, _ = diff_backend.jacobian(lambda x: G0.f(x, c0, a0, G0.pE, 0.5), xG0)
        else:
            df_da = np.zeros((0, na), dtype=np.float64)
            df_dx = np.zeros((0, 0), dtype=np.float64)

        for field_name in act_names:
            cols = adapter.action_layout.slice_of(field_name)
            g_sens_raw = float(np.max(dg_da[:, cols])) if dg_da.size else 0.0
            f_sens = float(np.max(df_da[:, cols])) if df_da.size else 0.0

            if R_mat is not None and R_mat.shape == (ny, na):
                r_cols = R_mat[:, cols]
                g_sens_masked = float(np.max(dg_da[:, cols] * np.abs(r_cols))) if dg_da.size else 0.0
                active_u_rows = np.any(r_cols != 0.0, axis=1)
                max_u = float(np.max(U_diag[active_u_rows])) if np.any(active_u_rows) else 0.0
            else:
                g_sens_masked = g_sens_raw
                max_u = float(np.max(U_diag)) if U_diag.size else 0.0

            if R_mat is not None and g_sens_masked < 1e-10 and f_sens > 1e-6:
                issues.append(
                    DiagnosticIssue(
                        severity="error",
                        code="R_MASKS_ORDER1_ACTION",
                        message=(
                            f"Action '{field_name}' drives hidden states (df/da={f_sens:.2e}) but has zero "
                            "order-0 dg/da under restriction matrix R. Because SPM12 masks only generalized "
                            "order 0, this action will stay frozen at 0."
                        ),
                        detail={"action": field_name, "df_da": f_sens, "dg_da_masked": g_sens_masked},
                    )
                )
            elif g_sens_masked < 1e-10 and f_sens < 1e-10:
                issues.append(
                    DiagnosticIssue(
                        severity="warning",
                        code="DEAD_ACTION",
                        message=f"Action '{field_name}' has zero Jacobian sensitivity in both observe() and process_dynamics().",
                        detail={"action": field_name},
                    )
                )
            elif max_u <= 0.0:
                issues.append(
                    DiagnosticIssue(
                        severity="info",
                        code="INACTIVE_ACTION_PRECISION",
                        message=f"Action '{field_name}' currently has zero action precision U (inert in this regime).",
                        detail={"action": field_name},
                    )
                )
            else:
                reachable_actions += 1

            # Motor-integrator damping check (when dg/da == 0, strong df/dx damping can invert order-2 dV/da)
            if R_mat is None and g_sens_raw < 1e-10 and f_sens > 1e-6 and df_dx.size > 0:
                driven_states = np.any(df_da[:, cols] > 1e-6, axis=1)
                damping = np.diag(df_dx)[driven_states]
                if damping.size > 0 and float(np.min(damping)) < -0.5 and (prob.options.n or 2) >= 2:
                    issues.append(
                        DiagnosticIssue(
                            severity="warning",
                            code="MOTOR_DAMPING_SIGN_RISK",
                            message=(
                                f"Pure state-driven action '{field_name}' has strong state damping "
                                f"(min df/dx={float(np.min(damping)):.2f} < -0.5), which can flip generalized "
                                "order-2 dV/da signs in spm_ADEM. Prefer weak motor-integrator damping (-x/16)."
                            ),
                            detail={"action": field_name, "min_df_dx": float(np.min(damping))},
                        )
                    )

    # 4. Optional JAX autodiff gradient check
    jax_checked = False
    jax_ok: bool | None = None
    if check_jax and init_finite:
        jax_checked = True
        try:
            jax_be = JaxAutodiffBackend()
            mats = [
                jax_be.jacobian(lambda v: M0.g(xM0, v, M0.pE, 0.5), vM0)[0],
            ]
            if xM0.size > 0:
                mats.append(jax_be.jacobian(lambda x: M0.g(x, vM0, M0.pE, 0.5), xM0)[0])
            if na > 0:
                mats.append(jax_be.jacobian(lambda a: G0.g(xG0, c0, a, G0.pE, 0.5), a0)[0])
            if xG0.size > 0 and G0.f is not None:
                mats.append(jax_be.jacobian(lambda x: G0.f(x, c0, a0, G0.pE, 0.5), xG0)[0])
                if na > 0:
                    mats.append(jax_be.jacobian(lambda a: G0.f(xG0, c0, a, G0.pE, 0.5), a0)[0])
            jax_ok = all(bool(np.all(np.isfinite(m))) for m in mats)
            if not jax_ok:
                issues.append(
                    DiagnosticIssue(
                        severity="error",
                        code="JAX_GRAD_NONFINITE",
                        message="JAX autodiff produced NaN/Inf in at least one model/process Jacobian at t=0.5.",
                    )
                )
        except Exception as exc:
            jax_ok = False
            issues.append(
                DiagnosticIssue(
                    severity="error",
                    code="JAX_COMPILE_FAILED",
                    message=f"JAX autodiff failed on model callables: {exc}",
                )
            )

    has_error = any(i.severity == "error" for i in issues)
    checks = {
        "initialFinite": init_finite,
        "sharedPhysicsParams": params_shared,
        "sharedInitialStates": states_shared,
        "observationsDim": ny,
        "beliefsDim": int(vM0.size),
        "actionsDim": na,
        "reachableActionGroups": reachable_actions,
        "totalActionGroups": len(act_names),
        "usesRestrictionMatrix": R_mat is not None,
        "jaxChecked": jax_checked,
        "jaxFinite": jax_ok,
    }
    return DiagnosticReport(model_name=model.name, ok=not has_error, issues=issues, checks=checks)
