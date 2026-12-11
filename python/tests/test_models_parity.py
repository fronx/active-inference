"""End-to-end numerical parity tests for all three v1 reference models against Octave/SPM12."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aif import MultiTrialResult, SimulationResult, solve
from aif.models import (
    build_morphogenesis_model,
    build_tmaze_model,
    target_morphology,
)
from aif.models.psychology_legacy import build_psychology_model as build_legacy_psychology_model
from aif.models.psychology_legacy import extract_psychology_traces as extract_legacy_psychology_traces

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.mark.parametrize("regime", ["healthy", "depressed", "manic"])
def test_psychology_regime_parity(regime: str) -> None:
    """Verify exact numerical parity of Psychology model across Healthy, Depressed, and Manic."""
    mat = loadmat(FIXTURES / "psychology_regimes.mat", squeeze_me=False, struct_as_record=False)
    ref = mat[regime][0, 0]

    model = build_legacy_psychology_model(regime)  # type: ignore[arg-type]
    res = solve(model, diff="finite_diff")
    assert isinstance(res, SimulationResult)
    assert res.paradigm == "continuous"
    assert res.timesteps == int(ref.N.item())

    raw = res.raw
    np.testing.assert_allclose(raw.qU.v[0], ref.qU_v1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.qU.v[1], ref.qU_v2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.qU.x[0], ref.qU_x1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.qU.a[1], ref.qU_a2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.pU.v[0], ref.pU_v1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.pU.x[0], ref.pU_x1, rtol=1e-5, atol=1e-6)
    assert raw.J is not None
    np.testing.assert_allclose(raw.J, ref.J.ravel(), rtol=1e-5, atol=1e-5)

    # Also verify extracted physiological traces match psychology_extract.m
    traces = extract_legacy_psychology_traces(res, model.process_params)
    ref_tr = ref.traces[0, 0]
    for key in [
        "energy",
        "feltEnergy",
        "reward",
        "fatigue",
        "reserves",
        "activation",
        "fatigueState",
        "capacity",
        "actionTarget",
        "opportunity",
    ]:
        np.testing.assert_allclose(traces[key], getattr(ref_tr, key).ravel(), rtol=1e-5, atol=1e-6)


def test_morphogenesis_parity() -> None:
    """Verify exact 32-step parity of multi-agent Morphogenesis (Friston et al. 2015)."""
    ref = loadmat(FIXTURES / "morphogenesis.mat")

    P = target_morphology(layout=2)
    np.testing.assert_allclose(P.position, ref["P_position"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(P.signal, ref["P_signal"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(P.sense, ref["P_sense"], rtol=1e-12, atol=1e-12)

    model = build_morphogenesis_model(
        layout=2,
        timesteps=int(ref["N"].item()),
        initial_identity_logits=ref["identityLogits0"],
    )
    prob = model.compile()
    assert prob.G[0].R is not None
    np.testing.assert_allclose(prob.G[0].R, ref["R"], rtol=1e-12, atol=1e-12)

    res = solve(model, diff="finite_diff")
    assert isinstance(res, SimulationResult)
    assert res.paradigm == "continuous"
    assert res.observations["position"].shape == (2, P.n_cells, 32)
    assert res.observations["signal"].shape == (4, P.n_cells, 32)
    assert res.beliefs["identityLogits"].shape == (P.n_cells, P.n_cells, 32)

    raw = res.raw
    np.testing.assert_allclose(raw.qU.v[0], ref["qU_v1"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.qU.v[1], ref["qU_v2"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.qU.a[1], ref["qU_a2"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(raw.pU.v[0], ref["pU_v1"], rtol=1e-5, atol=1e-6)
    assert raw.J is not None
    np.testing.assert_allclose(raw.J, ref["J"].ravel(), rtol=1e-5, atol=1e-5)


def test_tmaze_adapter_32_trial_parity_and_closed_loop() -> None:
    """Verify DiscreteModel T-maze matches Octave fixture 1:1 and runs closed-loop."""
    ref = loadmat(FIXTURES / "tmaze_mdp.mat")
    n_trials = int(ref["n_trials"].item())

    overrides = [
        {
            "states": ref["s"][:, :, k].astype(np.int64) - 1,
            "outcomes": ref["o"][:, :, k].astype(np.int64) - 1,
            "actions": ref["u"][:, :, k].astype(np.int64) - 1,
        }
        for k in range(n_trials)
    ]
    model = build_tmaze_model(trial_overrides=overrides)
    mt = solve(model)
    assert isinstance(mt, MultiTrialResult) and len(mt) == n_trials

    for k, res in enumerate(mt):
        assert res.paradigm == "discrete"
        np.testing.assert_allclose(res.beliefs["position"], ref["X1"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res.beliefs["context"], ref["X2"][:, :, k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            res.metadata["policy_posteriors"], ref["R"][:, :, k], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res.free_energy.variational, ref["H"][:, :, k].ravel(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res.metadata["learned_d"]["context"], ref["d2"][:, k], rtol=1e-10, atol=1e-10
        )

    # Closed-loop run through the declarative adapter
    closed = solve(build_tmaze_model(n_trials=8), seed=7)
    assert isinstance(closed, MultiTrialResult) and len(closed) == 8
    assert closed[0].metadata["action_labels"]["position"] == ["go_cue", "go_right"]
    assert "positive" in closed[0].metadata["observation_labels"]["interoceptive"]
