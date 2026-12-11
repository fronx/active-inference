"""Persistent multi-model stdin/stdout JSON-lines worker for the Active Inference Web Explorer.

Run via::

    python -u -m aif.workers.explorer

Dispatches requests by ``payload.get("task", "psychology")``:
- ``"psychology"``: Psychology v2 simulation (same payload/response as ``aif.workers.psychology``).
- ``"cult"``: Multi-agent Cult / Murmuration / Collective Membrane simulation + DSL anatomy + diagnostics.
- ``"cult_sweep"``: Two-branch bimodal membrane hysteresis phase sweep across edge reality precision.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, cast

import numpy as np

from aif import SimulationResult, solve
from aif.models.cult import (
    CultRegime,
    EdgeRole,
    build_cult_model,
    cult_regime_spec,
    cult_system,
    extract_cult_traces,
)
from aif.workbench import diagnose, hysteresis_sweep
from aif.workers.psychology import run_request as run_psychology_request

_VALID_REGIMES: set[str] = {
    "murmuration",
    "open_community",
    "echo_chamber",
    "cult",
    "internalized_cult",
}
_VALID_ROLES: set[str] = {"conformist", "doubter", "whistleblower"}


def _opt_float(payload: dict[str, Any], key: str) -> float | None:
    val = payload.get(key)
    return None if val is None else float(val)


def _round_list(arr: np.ndarray, digits: int = 4) -> list[Any]:
    return np.round(arr, digits).tolist()


def run_cult_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run a single Cult Dynamics / Murmuration simulation with diagnostics and DSL anatomy."""
    regime_raw = str(payload.get("regime", "internalized_cult"))
    if regime_raw not in _VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime_raw!r}. Expected one of {sorted(_VALID_REGIMES)}.")
    regime = cast(CultRegime, regime_raw)
    spec = cult_regime_spec(regime)

    role_raw = payload.get("edgeRole")
    edge_role: EdgeRole | None = None
    if role_raw is not None:
        if str(role_raw) not in _VALID_ROLES:
            raise ValueError(f"Unknown edgeRole {role_raw!r}. Expected one of {sorted(_VALID_ROLES)}.")
        edge_role = cast(EdgeRole, str(role_raw))

    n_agents = int(payload.get("nAgents", 8))
    timesteps = int(payload.get("N", 48))
    if not (4 <= n_agents <= 12):
        raise ValueError(f"nAgents must be between 4 and 12, got {n_agents}.")
    if not (16 <= timesteps <= 96):
        raise ValueError(f"N must be between 16 and 96, got {timesteps}.")

    edge_reality_prec = _opt_float(payload, "edgeRealityPrecision")
    edge_init_standing = float(payload.get("edgeInitialStanding", 1.0))
    core_reality_prec = _opt_float(payload, "coreRealityPrecision")
    social_prec = _opt_float(payload, "socialPrecision")
    police_act_prec = _opt_float(payload, "policeActionPrecision")
    membrane_prec = _opt_float(payload, "membranePrecision")
    reality_shock = bool(payload.get("realityShock", True))

    t0 = time.perf_counter()
    model = build_cult_model(
        regime,
        n_agents=n_agents,
        timesteps=timesteps,
        edge_role=edge_role,
        edge_reality_precision=edge_reality_prec,
        edge_initial_standing=edge_init_standing,
        reality_shock=reality_shock,
        core_reality_precision=core_reality_prec,
        social_precision=social_prec,
        police_action_precision=police_act_prec,
        membrane_precision=membrane_prec,
    )
    diag = diagnose(model, diff="finite_diff", check_jax=False)
    res = solve(model, diff="finite_diff")
    assert isinstance(res, SimulationResult)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    tr = extract_cult_traces(res, regime=regime)
    roles = ["leader" if (i == 0 and spec.has_leader) else ("edge" if i == n_agents - 1 else "core") for i in range(n_agents)]

    return {
        "timesteps": list(range(1, timesteps + 1)),
        "elapsedMs": round(elapsed_ms, 2),
        "nAgents": n_agents,
        "regime": regime,
        "hasLeader": spec.has_leader,
        "roles": roles,
        "reality": _round_list(tr["reality"]),
        "doctrine": _round_list(tr["doctrine"]),
        "consensus": _round_list(tr["consensus"]),
        "coreBelief": _round_list(tr["core_belief"]),
        "corePolicing": _round_list(tr["core_policing"]),
        "edgeBelief": _round_list(tr["edge_belief"]),
        "edgeExpression": _round_list(tr["edge_expression"]),
        "edgeStanding": _round_list(tr["edge_standing"]),
        "edgePrefFals": _round_list(tr["edge_preference_falsification"]),
        "rawDissent": _round_list(tr["raw_dissent"]),
        "freeEnergy": _round_list(tr["free_energy"]),
        "agents": {
            "belief": _round_list(tr["belief"]),
            "expression": _round_list(tr["expression"]),
            "standing": _round_list(tr["standing"]),
            "policing": _round_list(tr["policing"]),
            "prefFals": _round_list(tr["preference_falsification"]),
        },
        "diagnostics": diag.to_json_dict(),
        "dslAnatomy": cult_system(n_agents=n_agents).describe(),
    }


def run_cult_sweep_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run a two-branch bimodal membrane hysteresis phase sweep across edge reality precision."""
    regime_raw = str(payload.get("regime", "internalized_cult"))
    if regime_raw not in _VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime_raw!r}. Expected one of {sorted(_VALID_REGIMES)}.")
    regime = cast(CultRegime, regime_raw)

    n_agents = int(payload.get("nAgents", 8))
    timesteps = int(payload.get("N", 36))
    steps = int(payload.get("steps", 11))
    min_pe = float(payload.get("minEdgePrec", 1.0))
    max_pe = float(payload.get("maxEdgePrec", 5.5))

    if not (5 <= steps <= 21):
        raise ValueError(f"steps must be between 5 and 21, got {steps}.")
    if not (16 <= timesteps <= 64):
        raise ValueError(f"N for sweep must be between 16 and 64, got {timesteps}.")

    core_reality_prec = _opt_float(payload, "coreRealityPrecision")
    social_prec = _opt_float(payload, "socialPrecision")
    police_act_prec = _opt_float(payload, "policeActionPrecision")
    membrane_prec = _opt_float(payload, "membranePrecision")
    reality_shock = bool(payload.get("realityShock", True))

    grid = [round(float(v), 3) for v in np.linspace(min_pe, max_pe, steps)]

    def build_branch(pe: float, w0: float):
        return build_cult_model(
            regime,
            n_agents=n_agents,
            timesteps=timesteps,
            edge_reality_precision=pe,
            edge_initial_standing=w0,
            reality_shock=reality_shock,
            core_reality_precision=core_reality_prec,
            social_precision=social_prec,
            police_action_precision=police_act_prec,
            membrane_precision=membrane_prec,
        )

    def extract(res: SimulationResult) -> dict[str, float]:
        tr = extract_cult_traces(res, regime=regime)
        return {
            "standing": round(float(tr["edge_standing"][-1]), 4),
            "edgeBelief": round(float(tr["edge_belief"][-1]), 4),
            "edgeExpression": round(float(tr["edge_expression"][-1]), 4),
            "prefFals": round(float(tr["edge_preference_falsification"][-1]), 4),
            "coreBelief": round(float(tr["core_belief"][-1]), 4),
            "peakPolicing": round(float(np.max(tr["policing"][1:-1])), 4),
        }

    hyst = hysteresis_sweep(
        lambda pe: build_branch(pe, 1.0),
        lambda pe: build_branch(pe, 0.05),
        grid,
        extract,
        param_name="edgeRealityPrecision",
        branch_a_label="Start Inside (w₀ = 1.0)",
        branch_b_label="Start Outside (w₀ = 0.05)",
        gap_metric="standing",
        bistable_threshold=0.35,
        diff="finite_diff",
    )
    return hyst.to_json_dict()


def run_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an incoming explorer worker request by ``task``."""
    task = str(payload.get("task", "psychology"))
    if task == "psychology":
        return run_psychology_request(payload)
    if task == "cult":
        return run_cult_request(payload)
    if task == "cult_sweep":
        return run_cult_sweep_request(payload)
    raise ValueError(f"Unknown explorer task {task!r}. Expected 'psychology', 'cult', or 'cult_sweep'.")


def main() -> None:
    print("__READY__", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("Request payload must be a JSON object.")
            result = run_request(payload)
            print(json.dumps(result, separators=(",", ":")), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
