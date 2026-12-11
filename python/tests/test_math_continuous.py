"""Parity tests for continuous SPM12 math primitives against Octave fixtures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aif.math import (
    FiniteDiffBackend,
    JaxAutodiffBackend,
    RegularizedStep,
    delay_operator,
    generalized_precision,
    local_linearize,
    spm_inv,
    spm_logdet,
    spm_svd,
    temporal_embed,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture(scope="module")
def mc() -> dict[str, np.ndarray]:
    return loadmat(FIXTURES / "math_continuous.mat")


def test_generalized_precision_gaussian_and_1f(mc: dict[str, np.ndarray]) -> None:
    R4, V4 = generalized_precision(4, 1.0, "Gaussian")
    np.testing.assert_allclose(R4, mc["R_gauss_4_1"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V4, mc["V_gauss_4_1"], rtol=1e-12, atol=1e-12)

    R3, V3 = generalized_precision(3, 0.5, "Gaussian")
    np.testing.assert_allclose(R3, mc["R_gauss_3_05"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V3, mc["V_gauss_3_05"], rtol=1e-12, atol=1e-12)

    R1f, V1f = generalized_precision(4, 1.0, "1/f")
    np.testing.assert_allclose(R1f, mc["R_1f_4_1"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V1f, mc["V_1f_4_1"], rtol=1e-12, atol=1e-12)


def test_delay_operator(mc: dict[str, np.ndarray]) -> None:
    np.testing.assert_allclose(delay_operator(4, -0.5), mc["T_4_neg05"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(delay_operator(3, 0.25), mc["T_3_025"], rtol=1e-12, atol=1e-12)


def test_temporal_embed(mc: dict[str, np.ndarray]) -> None:
    Y = mc["Y_embed"]
    for key, n, t, dt in [
        ("embed_t1", 4, 1, 1.0),
        ("embed_t8", 4, 8, 1.0),
        ("embed_t16", 4, 16, 1.0),
        ("embed_dt05_t5", 3, 5, 0.5),
    ]:
        got = np.column_stack(temporal_embed(Y, n, t, dt))
        np.testing.assert_allclose(got, mc[key], rtol=1e-11, atol=1e-11)


def test_local_linearize(mc: dict[str, np.ndarray]) -> None:
    J = mc["J_dx"]
    f = mc["f_dx"].ravel()
    np.testing.assert_allclose(local_linearize(J, f, 1.0), mc["dx_t1"].ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(local_linearize(J, f, 0.25), mc["dx_t025"].ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(local_linearize(J, f, np.inf), mc["dx_tinf"].ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        local_linearize(J, f, RegularizedStep(2.0)), mc["dx_reg2"].ravel(), rtol=1e-12, atol=1e-12
    )


def test_spm_inv_and_logdet_and_svd(mc: dict[str, np.ndarray]) -> None:
    np.testing.assert_allclose(spm_inv(mc["A_spd"]), mc["inv_spd"], rtol=1e-12, atol=1e-12)
    # A_rankdef has cond ~ 5 / exp(-32) ~ 4e14, so 1 ULP in LAPACK elimination shifts the
    # inverse by ~1.4%. Verify both the exact regularized residual and Octave agreement.
    inv_rd = spm_inv(mc["A_rankdef"])
    tol = float(np.exp(-32.0))
    np.testing.assert_allclose((mc["A_rankdef"] + np.eye(3) * tol) @ inv_rd, np.eye(3), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(inv_rd, mc["inv_rankdef"], rtol=2e-2, atol=1e-6)
    np.testing.assert_allclose(
        spm_logdet(mc["A_spd"]), float(mc["logdet_spd"].item()), rtol=1e-12, atol=1e-12
    )
    # A_rankdef's 2x2 block [[1, 2], [2, 4]] has an analytical zero singular value whose
    # LAPACK roundoff (~1.1e-16..2e-16) straddles SPM12's hard TOL=1e-16 cutoff.
    np.testing.assert_allclose(
        spm_logdet(mc["A_rankdef"]), float(mc["logdet_rankdef"].item()), rtol=2e-2, atol=1e-6
    )
    np.testing.assert_allclose(spm_logdet(np.diag([2.0, 0.0, 3.0])), np.log(6.0), rtol=1e-12)
    np.testing.assert_allclose(
        spm_logdet(mc["A_asym"]), float(mc["logdet_asym"].item()), rtol=1e-12, atol=1e-12
    )

    U, S, V = spm_svd(mc["A_spd"])
    np.testing.assert_allclose(np.diag(S), np.diag(mc["svd_S"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U @ S @ V.T, mc["A_spd"], rtol=1e-12, atol=1e-12)


def test_diff_backends_agree() -> None:
    def fn_np(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + np.sin(x[1]), x[0] * x[1] - np.exp(-x[2])])

    x0 = np.array([0.7, -0.4, 0.3])
    J_exact = np.array(
        [
            [2.0 * x0[0], np.cos(x0[1]), 0.0],
            [x0[1], x0[0], np.exp(-x0[2])],
        ]
    )

    fd = FiniteDiffBackend()
    J_fd, f0 = fd.jacobian(fn_np, x0)
    np.testing.assert_allclose(f0, fn_np(x0), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(J_fd, J_exact, rtol=1e-3, atol=1e-3)

    jax_mod = pytest.importorskip("jax")
    jnp = jax_mod.numpy

    def fn_jax(x):
        return jnp.array([x[0] ** 2 + jnp.sin(x[1]), x[0] * x[1] - jnp.exp(-x[2])])

    jb = JaxAutodiffBackend()
    J_jax, f0_jax = jb.jacobian(fn_jax, x0)
    np.testing.assert_allclose(f0_jax, fn_np(x0), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(J_jax, J_exact, rtol=1e-14, atol=1e-14)
