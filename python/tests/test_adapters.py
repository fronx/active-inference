"""Tests for Layer 3 unified core abstractions and discrete/continuous model adapters."""

import json

import numpy as np
import pytest

from aif import (
    ADEMOptions,
    ContinuousModel,
    DiscreteModel,
    MultiTrialResult,
    SimulationResult,
    StateLayout,
    solve,
)


def test_state_layout_roundtrip_and_fortran_order() -> None:
    layout = StateLayout.from_shapes({"pos": (2, 3), "sig": (4, 3), "scalar": ()}, order="F")
    assert layout.size == 6 + 12 + 1

    pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    sig = np.arange(12.0).reshape(4, 3)
    vec = layout.pack({"pos": pos, "sig": sig, "scalar": 7.5})

    # Verify Fortran column-major contiguous packing: [1, 4, 2, 5, 3, 6]
    np.testing.assert_allclose(vec[:6], np.array([1.0, 4.0, 2.0, 5.0, 3.0, 6.0]))
    unpacked = layout.unpack(vec)
    np.testing.assert_allclose(unpacked["pos"], pos)
    np.testing.assert_allclose(unpacked["sig"], sig)
    assert float(unpacked["scalar"]) == 7.5

    # Trajectory unpacking (size, T) -> (*shape, T)
    traj = np.column_stack([vec, vec * 2.0])
    u_traj = layout.unpack_trajectory(traj)
    assert u_traj["pos"].shape == (2, 3, 2)
    assert u_traj["scalar"].shape == (2,)
    np.testing.assert_allclose(u_traj["pos"][:, :, 1], pos * 2.0)


def test_state_layout_restriction_matrix_and_validation() -> None:
    obs = StateLayout.from_shapes({"position": (2, 2), "sense": (2, 2)}, order="F")
    act = StateLayout.from_shapes({"position": (2, 2)}, order="F")
    R = obs.build_restriction(
        act, {("position", "position"): np.eye(4), ("sense", "position"): np.ones((4, 4))}
    )
    assert R.shape == (8, 4)
    np.testing.assert_allclose(R[:4, :], np.eye(4))
    np.testing.assert_allclose(R[4:, :], np.ones((4, 4)))


def test_continuous_adapter_unified_api_and_strict_R() -> None:
    model = ContinuousModel(
        name="simple_tracker",
        timesteps=12,
        observations={"y": ()},
        beliefs={"target": ()},
        actions={"effort": ()},
        process_states={"pos": ()},
        model_states={"pos": ()},
        observe=lambda x, v, a, P, t: {"y": x["pos"]},
        expect=lambda x, v, P, t: {"y": x["pos"]},
        process_dynamics=lambda x, v, a, P, t: {"pos": -0.5 * x["pos"] + 0.8 * a["effort"]},
        model_dynamics=lambda x, v, P, t: {"pos": -0.5 * x["pos"] + 0.8 * v["target"]},
        initial_process_states={"pos": 0.0},
        initial_model_states={"pos": 0.0},
        initial_beliefs={"target": 1.0},
        initial_actions={"effort": 0.0},
        cause_priors=np.ones((1, 12)),
        sensory_precision=float(np.exp(4.0)),
        prior_precision=float(np.exp(2.0)),
        options=ADEMOptions(d=2, n=3, s=1.0),
    )

    res = solve(model, diff="finite_diff")
    assert isinstance(res, SimulationResult)
    assert res.paradigm == "continuous"
    assert res.timesteps == 12
    assert "y" in res.observations and "target" in res.beliefs and "effort" in res.actions
    assert res.observations["y"][-1] > res.observations["y"][0]

    # JSON exportability
    serialized = json.dumps(res.to_json_dict())
    assert '"continuous"' in serialized

    # Verify strict R shape validation catches mismatches loudly
    bad_model = ContinuousModel(
        timesteps=8,
        observations={"a": (), "b": ()},
        beliefs={"v": ()},
        actions={"u": ()},
        observe=lambda x, v, a, P, t: {"a": a["u"], "b": a["u"]},
        expect=lambda x, v, P, t: {"a": v["v"], "b": v["v"]},
        restriction_matrix=np.ones((1, 1)),  # wrong: obs has 2 dims, not 1
    )
    with pytest.raises(ValueError, match="restriction_matrix shape"):
        bad_model.compile()


def test_continuous_adapter_named_dict_with_jax() -> None:
    pytest.importorskip("jax")
    model = ContinuousModel(
        timesteps=10,
        observations={"y": ()},
        beliefs={"v": ()},
        actions={"a": ()},
        observe=lambda x, v, a, P, t: {"y": 0.8 * a["a"]},
        expect=lambda x, v, P, t: {"y": 0.8 * v["v"]},
        initial_beliefs={"v": 0.0},
        initial_actions={"a": 0.0},
        cause_priors=np.ones((1, 10)),
        options=ADEMOptions(d=1, n=2, s=1.0),
    )
    res_fd = solve(model, diff="finite_diff")
    res_jax = solve(model, diff="jax")
    assert isinstance(res_fd, SimulationResult) and isinstance(res_jax, SimulationResult)
    np.testing.assert_allclose(res_jax.observations["y"], res_fd.observations["y"], rtol=1e-5, atol=1e-6)


def test_discrete_adapter_unified_api_and_validation() -> None:
    m = DiscreteModel(name="two_state_demo", tau=4.0)
    m.add_factor("loc", states=["left", "right"], actions=["go_left", "go_right"])
    m.add_modality("obs", outcomes=["saw_left", "saw_right"])
    m.set_likelihood("obs", np.array([[0.95, 0.05], [0.05, 0.95]]))

    B = np.zeros((2, 2, 2))
    B[:, :, 0] = np.array([[1.0, 1.0], [0.0, 0.0]])  # go_left
    B[:, :, 1] = np.array([[0.0, 0.0], [1.0, 1.0]])  # go_right
    m.set_transition("loc", B)
    m.set_preferences("obs", np.array([0.0, 4.0]))
    m.set_prior("loc", np.array([1.0, 0.0]), concentration=np.array([4.0, 1.0]))
    m.set_policies(
        [
            {"loc": ["go_left", "go_left"]},
            {"loc": ["go_right", "go_right"]},
        ]
    )
    m.set_initial_state({"loc": "left"})

    res = solve(m, seed=0)
    assert isinstance(res, SimulationResult)
    assert res.paradigm == "discrete"
    assert res.timesteps == 3
    assert res.metadata["action_labels"]["loc"] == ["go_right", "go_right"]
    assert res.metadata["observation_labels"]["obs"][-1] == "saw_right"
    assert json.loads(json.dumps(res.to_json_dict()))["paradigm"] == "discrete"

    # Multi-trial via with_trials
    m.with_trials([{"initial_state": {"loc": "left"}}, {"initial_state": {"loc": "left"}}])
    mt = solve(m, seed=0)
    assert isinstance(mt, MultiTrialResult) and len(mt) == 2

    # Shape validation error
    with pytest.raises(ValueError, match="shape"):
        m.set_likelihood("obs", np.eye(3))
