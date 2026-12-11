"""Behavioral, structural, and numerical stability tests for Psychology v2."""

import numpy as np

from aif import SimulationResult, solve
from aif.models import (
    build_psychology_model,
    build_psychology_therapy_model,
    extract_psychology_traces,
)


def test_strict_shared_physics_across_regimes() -> None:
    """All regimes must share identical body/model parameters and identical initial body state."""
    healthy = build_psychology_model("healthy")
    depressed = build_psychology_model("depressed")
    manic = build_psychology_model("manic")

    assert healthy.process_params == depressed.process_params == manic.process_params
    assert healthy.model_params == depressed.model_params == manic.model_params
    assert healthy.process_params == healthy.model_params
    np.testing.assert_array_equal(healthy.initial_process_states, depressed.initial_process_states)
    np.testing.assert_array_equal(healthy.initial_process_states, manic.initial_process_states)
    np.testing.assert_array_equal(healthy.initial_model_states, depressed.initial_model_states)
    np.testing.assert_array_equal(healthy.initial_model_states, manic.initial_model_states)


def test_regime_separation_and_stability() -> None:
    """Verify healthy pacing, depressed withdrawal/atrophy, and manic surge/burnout."""
    results = {reg: solve(build_psychology_model(reg)) for reg in ("healthy", "depressed", "manic")}
    traces = {reg: extract_psychology_traces(res) for reg, res in results.items()}

    for reg, res in results.items():
        assert isinstance(res, SimulationResult)
        tr = traces[reg]
        # Numerical stability: no free-energy explosion or runaway belief/state divergence
        assert np.all(np.isfinite(tr["freeEnergy"]))
        assert np.max(tr["freeEnergy"]) < 150.0
        assert np.max(np.abs(tr["efficacy"])) < 4.0

    h, d, m = traces["healthy"], traces["depressed"], traces["manic"]

    # 1. Clear mobilization ordering: depressed < healthy < manic (both mean and peak)
    assert d["mobilization"].mean() < 0.6 * h["mobilization"].mean()
    assert h["mobilization"].mean() < 0.5 * m["mobilization"].mean()
    assert d["mobilization"].max() < h["mobilization"].max() < m["mobilization"].max()

    # 2. Healthy locks onto opportunity peaks (fixing v1's backwards trough-spiking bug!)
    corr_h = float(np.corrcoef(h["mobilization"], h["opportunity"])[0, 1])
    assert corr_h > 0.70

    # 3. Healthy achieves highest total reward and sustainable physiology
    assert h["reward"].sum() > d["reward"].sum()
    assert h["reward"].sum() > m["reward"].sum()
    assert h["reserves"].min() > 0.70
    assert h["fatigue"].max() < 0.45
    assert h["capacity"][-1] >= 1.00

    # 4. Depressed suffers chronic-underuse capacity atrophy without burnout
    assert d["capacity"][-1] < 0.75
    assert d["fatigue"].max() < h["fatigue"].max()

    # 5. Manic surges early (beats healthy early reward), then depletes reserves & crashes
    assert m["reward"][:16].sum() > h["reward"][:16].sum()
    assert m["reward"][32:].sum() < 0.6 * h["reward"][32:].sum()
    assert m["reserves"].min() < 0.15
    assert m["fatigue"].max() > 0.70
    assert m["capacity"][-1] < 0.55


def test_therapy_as_precision_intervention_recovers_both_regimes() -> None:
    """Restoring healthy precision & neutral prior rescues depressed and manic starting beliefs."""
    healthy = extract_psychology_traces(solve(build_psychology_model("healthy")))
    from_dep = extract_psychology_traces(solve(build_psychology_therapy_model("depressed")))
    from_man = extract_psychology_traces(solve(build_psychology_therapy_model("manic")))

    # Beliefs genuinely move from ±2.0 back onto the healthy realistic equilibrium
    assert from_dep["efficacy"][0] == -2.0
    assert from_man["efficacy"][0] == +2.0
    assert abs(from_dep["efficacy"][-1] - healthy["efficacy"][-1]) < 0.15
    assert abs(from_man["efficacy"][-1] - healthy["efficacy"][-1]) < 0.15

    # Physiology and total reward recover to healthy levels
    assert from_dep["reward"].sum() > 0.9 * healthy["reward"].sum()
    assert from_man["reward"].sum() > 0.9 * healthy["reward"].sum()
    assert from_dep["capacity"][-1] >= 1.00
    assert from_man["capacity"][-1] >= 1.00


def test_healthy_tracks_environment_while_dysregulated_ignores_it() -> None:
    """Healthy agent monotonically adapts beliefs & mobilization across barren/normal/rich worlds."""
    barren = extract_psychology_traces(solve(build_psychology_model("healthy", world_reward_scale=0.5)))
    normal = extract_psychology_traces(solve(build_psychology_model("healthy", world_reward_scale=1.0)))
    rich = extract_psychology_traces(solve(build_psychology_model("healthy", world_reward_scale=1.4)))

    assert barren["efficacy"][12:].mean() < normal["efficacy"][12:].mean() < rich["efficacy"][12:].mean()
    assert barren["mobilization"].mean() < normal["mobilization"].mean() < rich["mobilization"].mean()

    # Dysregulated regimes remain locked regardless of world reward scale
    dep_rich = extract_psychology_traces(solve(build_psychology_model("depressed", world_reward_scale=1.4)))
    man_barren = extract_psychology_traces(solve(build_psychology_model("manic", world_reward_scale=0.5)))
    assert abs(dep_rich["efficacy"][-1] - (-2.0)) < 0.1
    assert abs(man_barren["efficacy"][-1] - (+2.0)) < 0.1
