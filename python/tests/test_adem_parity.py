"""Parity tests for continuous ADEM solver against Octave SPM12 fixtures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aif.solvers.adem import ADEMOptions, ADEMProblem, ModelLevel, ProcessLevel, solve_adem

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _build_synthetic_problem(N: int) -> ADEMProblem:
    M = [
        ModelLevel(
            f=lambda x, v, P, t: -0.5 * x + 0.8 * v,
            g=lambda x, v, P, t: np.array([x[0], 0.5 * x[0] + 0.5 * v[0]]),
            x=np.array([0.1]),
            v=np.array([0.1, 0.05]),
            V=float(np.exp(4.0)),
            W=float(np.exp(2.0)),
            pE=0.0,
            pC=0.0,
        ),
        ModelLevel(
            v=np.array([0.0]),
            V=float(np.exp(0.0)),
        ),
    ]
    G = [
        ProcessLevel(
            f=lambda x, v, a, P, t: -0.5 * x + 0.6 * a,
            g=lambda x, v, a, P, t: np.array([x[0], 0.5 * x[0] + 0.3 * a[0]]),
            x=np.array([0.1]),
            v=np.array([0.1, 0.05]),
            V=float(np.exp(16.0)),
            W=float(np.exp(16.0)),
            U=float(np.exp(2.0)),
            pE=0.0,
        ),
        ProcessLevel(
            a=np.array([0.0]),
            v=np.array([0.0]),
            V=float(np.exp(16.0)),
        ),
    ]
    return ADEMProblem(
        M=M,
        G=G,
        C=np.zeros((1, N)),
        U=np.ones((1, N)),
        options=ADEMOptions(d=2, n=3, s=1.0),
    )


def test_synthetic_adem_parity_finite_diff() -> None:
    ref = loadmat(FIXTURES / "synthetic_adem.mat")
    N = int(ref["N"].item())
    res = solve_adem(_build_synthetic_problem(N), diff="finite_diff")

    np.testing.assert_allclose(res.qU.v[0], ref["qU_v1"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.qU.v[1], ref["qU_v2"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.qU.x[0], ref["qU_x1"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.qU.a[1], ref["qU_a2"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.pU.v[0], ref["pU_v1"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.pU.x[0], ref["pU_x1"], rtol=1e-7, atol=1e-8)
    assert res.J is not None
    np.testing.assert_allclose(res.J, ref["J"].ravel(), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res.F, ref["F"].ravel(), rtol=1e-7, atol=1e-8)


def test_synthetic_adem_parity_jax() -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    ref = loadmat(FIXTURES / "synthetic_adem.mat")
    N = int(ref["N"].item())

    M = [
        ModelLevel(
            f=lambda x, v, P, t: -0.5 * x + 0.8 * v,
            g=lambda x, v, P, t: jnp.array([x[0], 0.5 * x[0] + 0.5 * v[0]]),
            x=np.array([0.1]),
            v=np.array([0.1, 0.05]),
            V=float(np.exp(4.0)),
            W=float(np.exp(2.0)),
            pE=0.0,
            pC=0.0,
        ),
        ModelLevel(v=np.array([0.0]), V=float(np.exp(0.0))),
    ]
    G = [
        ProcessLevel(
            f=lambda x, v, a, P, t: -0.5 * x + 0.6 * a,
            g=lambda x, v, a, P, t: jnp.array([x[0], 0.5 * x[0] + 0.3 * a[0]]),
            x=np.array([0.1]),
            v=np.array([0.1, 0.05]),
            V=float(np.exp(16.0)),
            W=float(np.exp(16.0)),
            U=float(np.exp(2.0)),
            pE=0.0,
        ),
        ProcessLevel(a=np.array([0.0]), v=np.array([0.0]), V=float(np.exp(16.0))),
    ]
    prob = ADEMProblem(M=M, G=G, C=np.zeros((1, N)), U=np.ones((1, N)), options=ADEMOptions(d=2, n=3, s=1.0))
    res = solve_adem(prob, diff="jax")
    np.testing.assert_allclose(res.qU.v[0], ref["qU_v1"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(res.qU.v[1], ref["qU_v2"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(res.qU.a[1], ref["qU_a2"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(res.pU.v[0], ref["pU_v1"], rtol=1e-6, atol=1e-7)
