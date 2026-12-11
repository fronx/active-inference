"""Behavioral, structural, and JAX-parity tests for the multi-agent cult dynamics model."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from aif.math.diff import FiniteDiffBackend
from aif.models.cult import (
    CultRegime,
    build_cult_model,
    extract_cult_traces,
)
from aif.solvers.adem import solve_adem

HAS_JAX = importlib.util.find_spec("jax") is not None


def test_cult_strict_shared_physics_across_all_regimes() -> None:
    """All five regimes must run on identical world/mind equations with shared G/M parameters."""
    regimes: tuple[CultRegime, ...] = (
        "murmuration",
        "open_community",
        "echo_chamber",
        "cult",
        "internalized_cult",
    )
    models = {r: build_cult_model(r, timesteps=12) for r in regimes}
    ref = models["cult"]

    for r, m in models.items():
        assert m.observe is ref.observe, f"{r} must share observe()"
        assert m.expect is ref.expect, f"{r} must share expect()"
        assert m.process_dynamics is ref.process_dynamics, f"{r} must share process_dynamics()"
        assert m.model_dynamics is ref.model_dynamics, f"{r} must share model_dynamics()"
        assert m.process_params == m.model_params, f"{r} must satisfy process_params == model_params"


def test_murmuration_sentinel_turns_blind_interior_flock() -> None:
    """In a flat non-policing swarm, 1 boundary sentinel steers blind interior agents to reality."""
    res = build_cult_model("murmuration", edge_role="whistleblower").solve()
    tr = extract_cult_traces(res, regime="murmuration")

    assert tr["core_belief"][-1] < -0.90
    assert tr["edge_belief"][-1] < -1.00
    assert float(np.max(tr["policing"])) < 0.02
    assert tr["edge_standing"][-1] > 0.95
    assert tr["reality_error"][-1] < 0.25


def test_open_community_tracks_reality_inclusively() -> None:
    """An open community updates smoothly to reality shock with high standing and zero policing."""
    res = build_cult_model("open_community").solve()
    tr = extract_cult_traces(res, regime="open_community")

    assert tr["core_belief"][-1] < -1.05
    assert tr["edge_standing"][-1] > 0.95
    assert float(np.max(tr["policing"])) < 0.02


def test_echo_chamber_vs_self_policing_cult_whistleblower_immunization() -> None:
    """Echo chambers shift when a whistleblower speaks; self-policing cults eject and stay immunized."""
    echo_ins = extract_cult_traces(
        build_cult_model("echo_chamber", edge_role="conformist").solve(), regime="echo_chamber"
    )
    echo_wh = extract_cult_traces(
        build_cult_model("echo_chamber", edge_role="whistleblower").solve(), regime="echo_chamber"
    )
    cult_ins = extract_cult_traces(
        build_cult_model("cult", edge_role="conformist").solve(), regime="cult"
    )
    cult_wh = extract_cult_traces(
        build_cult_model("cult", edge_role="whistleblower").solve(), regime="cult"
    )

    # Insulated echo chamber and cult both lock onto leader doctrine quietly
    assert echo_ins["core_belief"][-1] > 1.05
    assert cult_ins["core_belief"][-1] > 1.05
    assert float(np.max(cult_ins["policing"])) < 0.02

    # Echo chamber whistleblower retains standing (no policing) and pulls core toward reality
    assert float(np.max(echo_wh["policing"])) < 0.02
    assert echo_wh["edge_standing"][-1] > 0.80
    assert echo_ins["core_belief"][-1] - echo_wh["core_belief"][-1] > 0.25

    # Cult whistleblower triggers policing surge, gets excommunicated, snaps to reality, core stays immunized
    assert float(np.max(cult_wh["policing"][1:-1])) > 0.25
    assert cult_wh["edge_standing"][-1] < 0.05
    assert cult_wh["edge_belief"][-1] < -1.05
    assert cult_wh["edge_preference_falsification"][-1] < 0.05
    assert cult_wh["core_belief"][-1] > 1.05
    assert cult_wh["core_belief"][-1] > echo_wh["core_belief"][-1] + 0.20
    # Once excommunicated, weighted dissent vanishes and peer policing subsides
    assert cult_wh["core_policing"][-1] < 0.10


def test_bimodal_collective_membrane_hysteresis_in_cult() -> None:
    """Identical sub-threshold doubter exhibits bistability depending on side of the collective membrane."""
    inside = extract_cult_traces(
        build_cult_model("cult", edge_role="doubter", edge_initial_standing=1.0).solve(),
        regime="cult",
    )
    outside = extract_cult_traces(
        build_cult_model("cult", edge_role="doubter", edge_initial_standing=0.05).solve(),
        regime="cult",
    )

    # Starting inside: membrane tension pulls public speech inward (preference falsification), standing stays high
    assert inside["edge_standing"][-1] > 0.70
    assert inside["edge_expression"][-1] > 0.50
    assert inside["edge_preference_falsification"][-1] > 0.40

    # Starting outside: group has zero leverage, agent snaps freely to reality with zero preference falsification
    assert outside["edge_standing"][-1] < 0.05
    assert outside["edge_belief"][-1] < -1.05
    assert outside["edge_expression"][-1] < -1.05
    assert outside["edge_preference_falsification"][-1] < 0.05


def test_internalized_cult_social_morphogenesis_pimo_and_disfellowshipping() -> None:
    """Leaderless internalized-spirit cult maintains orthodoxy, traps PIMO doubters, and ejects whistleblowers."""
    ins_model = build_cult_model("internalized_cult", edge_role="conformist")
    assert ins_model.process_params.leader_weight == 1.0  # symmetric peer network (no central leader)

    ins = extract_cult_traces(ins_model.solve(), regime="internalized_cult")
    pimo = extract_cult_traces(
        build_cult_model("internalized_cult", edge_role="doubter", edge_initial_standing=1.0).solve(),
        regime="internalized_cult",
    )
    outside = extract_cult_traces(
        build_cult_model("internalized_cult", edge_role="doubter", edge_initial_standing=0.05).solve(),
        regime="internalized_cult",
    )
    wh = extract_cult_traces(
        build_cult_model("internalized_cult", edge_role="whistleblower", edge_initial_standing=1.0).solve(),
        regime="internalized_cult",
    )

    # Insulated leaderless collective maintains orthodoxy quietly via shared internalized spirit
    assert ins["core_belief"][-1] > 1.00
    assert float(np.max(ins["policing"])) < 0.02

    # Sub-threshold doubter becomes PIMO: privately believes reality (< 0), publicly professes orthodoxy (> 0)
    assert pimo["edge_belief"][-1] < -0.20
    assert pimo["edge_expression"][-1] > 0.10
    assert pimo["edge_preference_falsification"][-1] > 0.50
    assert pimo["edge_standing"][-1] > 0.85

    # Same doubter starting outside stays free outside (bimodal membrane hysteresis)
    assert outside["edge_standing"][-1] < 0.05
    assert outside["edge_belief"][-1] < -0.80
    assert outside["edge_preference_falsification"][-1] < 0.05

    # Whistleblower breaches membrane -> strong peer policing surge -> disfellowshipping -> policing subsides
    assert float(np.max(wh["policing"][1:-1])) > 0.80
    assert wh["edge_standing"][-1] < 0.05
    assert wh["core_policing"][-1] < 0.10
    assert wh["edge_belief"][-1] < -0.95
    assert wh["edge_preference_falsification"][-1] < 0.05
    # Ejecting the whistleblower leaves the collective core MORE orthodox than keeping the PIMO doubter
    assert wh["core_belief"][-1] > pimo["core_belief"][-1] + 0.20


@pytest.mark.skipif(not HAS_JAX, reason="JAX optional dependency not installed")
def test_cult_jax_autodiff_parity() -> None:
    """Cult model is fully JAX-differentiable and matches fine finite differences with zero NaNs."""
    model = build_cult_model("internalized_cult", edge_role="whistleblower", timesteps=18)
    prob = model.compile()

    res_jax = solve_adem(prob, diff="jax")
    res_fd = solve_adem(prob, diff=FiniteDiffBackend(dx=1e-8))

    assert np.all(np.isfinite(res_jax.qU.v[1]))
    assert np.all(np.isfinite(res_jax.qU.a[1]))
    assert np.all(np.isfinite(res_jax.pU.x[0]))
    np.testing.assert_allclose(res_jax.qU.v[1], res_fd.qU.v[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(res_jax.qU.a[1], res_fd.qU.a[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(res_jax.pU.x[0], res_fd.pU.x[0], rtol=1e-4, atol=1e-5)
