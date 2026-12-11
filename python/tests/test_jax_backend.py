"""Optional JAX autodiff parity tests for Psychology and Morphogenesis models."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aif import SimulationResult, solve
from aif.math import FiniteDiffBackend
from aif.models import build_morphogenesis_model, build_psychology_model

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

pytest.importorskip("jax")


def test_psychology_jax_matches_fine_finite_diff() -> None:
    model = build_psychology_model("healthy")
    res_fd_fine = solve(model, diff=FiniteDiffBackend(dx=1e-8))
    res_jax = solve(model, diff="jax")
    assert isinstance(res_fd_fine, SimulationResult) and isinstance(res_jax, SimulationResult)

    # Exact JAX autodiff agrees tightly with fine finite differences (dx = 1e-8)
    np.testing.assert_allclose(
        res_jax.observations["mobilization"],
        res_fd_fine.observations["mobilization"],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_jax.observations["reward"],
        res_fd_fine.observations["reward"],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_jax.beliefs["efficacy"],
        res_fd_fine.beliefs["efficacy"],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_jax.actions["drive"],
        res_fd_fine.actions["drive"],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_jax.free_energy.variational,
        res_fd_fine.free_energy.variational,
        rtol=1e-5,
        atol=1e-5,
    )


def test_morphogenesis_jax_matches_fine_finite_diff() -> None:
    ref = loadmat(FIXTURES / "morphogenesis.mat")
    model = build_morphogenesis_model(
        layout=2,
        timesteps=int(ref["N"].item()),
        initial_identity_logits=ref["identityLogits0"],
    )
    res_fd_fine = solve(model, diff=FiniteDiffBackend(dx=1e-8))
    res_jax = solve(model, diff="jax")
    assert isinstance(res_fd_fine, SimulationResult) and isinstance(res_jax, SimulationResult)

    np.testing.assert_allclose(
        res_jax.observations["position"], res_fd_fine.observations["position"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        res_jax.observations["signal"], res_fd_fine.observations["signal"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        res_jax.free_energy.variational, res_fd_fine.free_energy.variational, rtol=1e-5, atol=1e-5
    )
