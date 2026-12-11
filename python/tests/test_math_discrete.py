"""Parity tests for discrete SPM12 tensor & Dirichlet math primitives against Octave fixtures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aif.math import (
    col_norm,
    dirichlet_novelty,
    expected_info_gain,
    kl_dirichlet,
    spm_softmax,
    tensor_cross,
    tensor_dot,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture(scope="module")
def md() -> dict[str, np.ndarray]:
    return loadmat(FIXTURES / "math_discrete.mat")


def test_softmax(md: dict[str, np.ndarray]) -> None:
    np.testing.assert_allclose(spm_softmax(md["X_sm"]), md["softmax_default"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(spm_softmax(md["X_sm"], 2.5), md["softmax_k2"], rtol=1e-12, atol=1e-12)


def test_tensor_dot_and_cross(md: dict[str, np.ndarray]) -> None:
    A1 = md["A1"]
    x1 = md["x1"].ravel()
    x2 = md["x2"].ravel()
    o1 = md["o1"].ravel()

    np.testing.assert_allclose(tensor_dot(A1, [x1, x2]), md["dot_A1_x"].ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tensor_dot(A1, o1), md["dot_A1_o"], rtol=1e-12, atol=1e-12)
    L = tensor_dot(A1, o1)
    np.testing.assert_allclose(
        tensor_dot(L, [x1, x2], omit_axis=0), md["dot_L_omit1"].ravel(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        tensor_dot(L, [x1, x2], omit_axis=1), md["dot_L_omit2"].ravel(), rtol=1e-12, atol=1e-12
    )

    np.testing.assert_allclose(tensor_cross(x1, x2), md["cross_x1_x2"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tensor_cross(o1, x1, x2), md["cross_o1_x"], rtol=1e-12, atol=1e-12)


def test_expected_info_gain(md: dict[str, np.ndarray]) -> None:
    got = expected_info_gain([md["A1"], md["A2"]], [md["x1"].ravel(), md["x2"].ravel()])
    np.testing.assert_allclose(got, float(md["G_info_gain"].item()), rtol=1e-12, atol=1e-12)


def test_kl_dirichlet(md: dict[str, np.ndarray]) -> None:
    got = kl_dirichlet(md["q_dir"], md["p_dir"])
    np.testing.assert_allclose(got, float(md["kl_dir"].item()), rtol=1e-12, atol=1e-12)


def test_col_norm_and_dirichlet_novelty() -> None:
    A = np.array([[2.0, 0.0], [2.0, 0.0]])
    normed = col_norm(A)
    np.testing.assert_allclose(normed, np.array([[0.5, 0.5], [0.5, 0.5]]))

    a = np.array([[1.0, 2.0], [3.0, 2.0]])
    w = dirichlet_novelty(a)
    expected = 0.5 * (1.0 / np.sum(a + 1e-16, axis=0, keepdims=True) - 1.0 / (a + 1e-16))
    np.testing.assert_allclose(w, expected, rtol=1e-14, atol=1e-14)
