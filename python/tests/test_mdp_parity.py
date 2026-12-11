"""Parity and behavioral tests for discrete MDP_VB_X solver against Octave fixtures."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from aif.solvers.mdp_vb_x import MDPProblem, MDPResult, solve_mdp_vb_x

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_tmaze_32_trials_deterministic_parity() -> None:
    """Replay all 32 trials with Octave's recorded (s, o, u) and verify tight parity."""
    ref = loadmat(FIXTURES / "tmaze_mdp.mat")
    n_trials = int(ref["n_trials"].item())

    A = [ref["A1"], ref["A2"]]
    B = [ref["B1"], ref["B2"]]
    C = [ref["C1"], ref["C2"]]
    d_init = [ref["d1_init"].ravel(), ref["d2_init"].ravel()]
    V = ref["V"].astype(np.int64) - 1  # convert 1-based SPM policies to 0-based
    tau = float(ref["tau"].item())

    trials: list[MDPProblem] = []
    for k in range(n_trials):
        trials.append(
            MDPProblem(
                A=A,
                B=B,
                C=C,
                d=[arr.copy() for arr in d_init],
                V=V,
                s=ref["s"][:, :, k].astype(np.int64) - 1,
                o=ref["o"][:, :, k].astype(np.int64) - 1,
                u=ref["u"][:, :, k].astype(np.int64) - 1,
                tau=tau,
            )
        )

    results = solve_mdp_vb_x(trials)
    assert isinstance(results, list) and len(results) == n_trials

    for k, res in enumerate(results):
        np.testing.assert_allclose(res.X[0], ref["X1"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.X[1], ref["X2"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.R, ref["R"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.P, ref["P"][:, :, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.F, ref["F"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.G, ref["G"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.H, ref["H"][:, :, k].ravel(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.w, ref["w"][:, :, k].ravel(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.wn, ref["wn"][:, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.dn, ref["dn"][:, k], rtol=1e-10, atol=1e-10)
        assert res.d is not None and res.Fd is not None
        np.testing.assert_allclose(res.d[0], ref["d1"][:, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.d[1], ref["d2"][:, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.Fd, ref["Fd"][:, k], rtol=1e-10, atol=1e-10)


def test_tmaze_closed_loop_epistemic_foraging() -> None:
    """Closed-loop run (no fixed o/u) exhibits cue-seeking then context-exploiting behavior."""
    ref = loadmat(FIXTURES / "tmaze_mdp.mat")
    A = [ref["A1"], ref["A2"]]
    B = [ref["B1"], ref["B2"]]
    C = [ref["C1"], ref["C2"]]
    d_init = [ref["d1_init"].ravel(), ref["d2_init"].ravel()]
    V = ref["V"].astype(np.int64) - 1

    trials = []
    for k in range(16):
        ctx = 1 if k in (0, 2) else 0
        trials.append(
            MDPProblem(A=A, B=B, C=C, d=[arr.copy() for arr in d_init], V=V, s=np.array([0, ctx]), tau=12.0)
        )

    results = solve_mdp_vb_x(trials, rng=np.random.default_rng(42))
    assert isinstance(results, list)

    # Trial 0 has uniform context prior d2=[2, 2]: agent must first visit cue arm (action 3),
    # learn context=1 (reward right), and then claim right arm (action 2).
    assert results[0].u[0, 0] == 3
    assert results[0].u[0, 1] == 2
    assert results[0].X[1][1, 2] > 0.95

    # After repeated context=0 trials, prior d2 shifts strongly toward context 0 and agent
    # exploits directly or consistently obtains positive reward (outcome 1 in modality 1).
    assert results[-1].d is not None
    assert results[-1].d[1][0] > results[-1].d[1][1]
    positive_rewards = sum(1 for r in results if 1 in r.o[1, :])
    assert positive_rewards >= 14


def test_hmm_mode_filtering() -> None:
    """HMM mode (probabilistic O, no policies) infers latent trajectory accurately."""
    A = [np.array([[0.9, 0.1], [0.1, 0.9]])]
    B = [np.array([[0.85, 0.15], [0.15, 0.85]])]
    D = [np.array([0.5, 0.5])]
    O = [np.array([[0.95, 0.9, 0.1, 0.05], [0.05, 0.1, 0.9, 0.95]])]

    res = solve_mdp_vb_x(MDPProblem(A=A, B=B, D=D, O=O))
    assert isinstance(res, MDPResult)
    assert res.s.size == 0
    assert res.X[0][0, 0] > 0.85
    assert res.X[0][0, 1] > 0.80  # smoothed slightly down by upcoming switch at t=2
    assert res.X[0][1, 2] > 0.80
    assert res.X[0][1, 3] > 0.85
