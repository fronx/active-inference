"""Tests for the declarative Active Inference DSL, solver guardrails, and hysteresis workbench."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from aif.dsl import (
    ContinuousSystem,
    CustomSignal,
    Intervention,
    LogPrec,
    Regime,
    SigmoidStep,
    sigmoid,
    softplus,
)
from aif.models.cult import build_cult_model, cult_system, extract_cult_traces
from aif.models.psychology import (
    PsychologyParams,
    _shared_body_rhs,
    build_psychology_model,
    initial_body_state,
    psychology_opportunity_stream,
)
from aif.solvers.adem import ADEMOptions
from aif.workbench import (
    assert_bistable,
    assert_diagnostics_ok,
    assert_shared_physics,
    diagnose,
    hysteresis_sweep,
)

HAS_JAX = importlib.util.find_spec("jax") is not None


def test_cult_dsl_anatomy_and_diagnostics() -> None:
    """cult_system() exposes full DSL anatomy and passes all solver diagnostics."""
    sys = cult_system(n_agents=8)
    desc = sys.describe()

    assert desc["name"] == "cult_dynamics"
    assert desc["population"]["size"] == 8
    assert set(desc["population"]["roles"]) == {"leader", "core", "edge"}
    assert len(desc["regimes"]) == 5

    channels_by_name = {c["name"]: c for c in desc["channels"]}
    assert channels_by_name["social"]["gate"] == "standing"
    assert channels_by_name["risk"]["controlledBy"] == "speak"
    assert channels_by_name["dissent"]["controlledBy"] == "police"

    models = {
        r: build_cult_model(r, timesteps=16)  # type: ignore[arg-type]
        for r in ("murmuration", "open_community", "echo_chamber", "cult", "internalized_cult")
    }
    assert_shared_physics(models)
    report = assert_diagnostics_ok(models["internalized_cult"], check_jax=HAS_JAX)
    assert report.checks["usesRestrictionMatrix"] is True
    assert report.checks["reachableActionGroups"] == 2


def test_dsl_psychology_v2_exact_parity() -> None:
    """Psychology v2 expressed in ContinuousSystem matches build_psychology_model to machine precision."""
    P = PsychologyParams()
    x0 = initial_body_state(P)
    opp_sig = CustomSignal(lambda t: psychology_opportunity_stream(t.size, P), label="opportunity_waves")

    def body_derived(ctx):
        xp = ctx.xp
        s = P.softplus_scale
        r = softplus(ctx.x["reserves_raw"], s, xp)
        f = softplus(ctx.x["fatigue_raw"], s, xp)
        e = P.e_max * sigmoid(ctx.x["mobilization_raw"], xp)
        c = softplus(ctx.x["capacity_raw"], s, xp)
        en = r * e
        opp = ctx.v["opportunity"][0] if "opportunity" in ctx.v and getattr(ctx.v["opportunity"], "ndim", 0) > 0 else ctx.v["opportunity"]
        dr, df, dc = _shared_body_rhs(r, f, e, c, en, opp, P, xp)
        return {
            "r": r,
            "f": f,
            "e": e,
            "c": c,
            "en": en,
            "opp": opp,
            "dr_raw": dr / xp.maximum(sigmoid(s * ctx.x["reserves_raw"], xp), 0.05),
            "df_raw": df / xp.maximum(sigmoid(s * ctx.x["fatigue_raw"], xp), 0.05),
            "dc_raw": dc / xp.maximum(sigmoid(s * ctx.x["capacity_raw"], xp), 0.05),
        }

    def proc_mob_flow(ctx):
        return P.action_gain * ctx.a["drive"] - ctx.x["mobilization_raw"] / 16.0

    def mod_mob_flow(ctx):
        d = ctx.derived
        xp = ctx.xp
        eta = sigmoid(ctx.b["efficacy"], xp)
        x_target = (
            P.b0
            + P.w_opp * (0.15 + 1.70 * eta) * d["opp"]
            + P.w_eff * (eta - 0.5)
            - P.w_fat * (1.30 - 0.90 * eta) * d["f"]
            - P.w_res * softplus(d["c"] - d["r"], P.softplus_scale, xp)
        )
        return (x_target - ctx.x["mobilization_raw"]) / P.tau_e

    def reward_proc(ctx):
        d = ctx.derived
        return d["opp"] * ctx.params.world_reward_scale * (P.k_reward * d["en"] / (P.K_reward + d["en"])) - P.fat_reward_pen * d["f"]

    def reward_mod(ctx):
        d = ctx.derived
        eta = sigmoid(ctx.b["efficacy"], ctx.xp)
        believed_gain = 0.4 + 1.2 * eta
        return d["opp"] * believed_gain * (P.k_reward * d["en"] / (P.K_reward + d["en"])) - P.fat_reward_pen * d["f"]

    sys = ContinuousSystem(
        "psychology_v2_dsl",
        params=P,
        options=ADEMOptions(d=2, n=3, s=0.5),
        action_prior_precision=LogPrec(-4.0),
        use_restriction_matrix=False,
    )
    sys.exogenous("opportunity", opp_sig)
    sys.derive_process(body_derived)
    sys.derive_model(body_derived)

    sys.state("reserves_raw", initial=float(x0[0]), process_dynamics=lambda ctx: ctx.derived["dr_raw"], state_precision=LogPrec(3.0))
    sys.state("fatigue_raw", initial=float(x0[1]), process_dynamics=lambda ctx: ctx.derived["df_raw"], state_precision=LogPrec(3.0))
    sys.state(
        "mobilization_raw",
        initial=float(x0[2]),
        process_dynamics=proc_mob_flow,
        model_dynamics=mod_mob_flow,
        state_precision=LogPrec(0.5),
    )
    sys.state("capacity_raw", initial=float(x0[3]), process_dynamics=lambda ctx: ctx.derived["dc_raw"], state_precision=LogPrec(3.0))

    sys.belief("efficacy", initial=0.0, prior=0.0, prior_precision=LogPrec(-1.5))
    sys.belief("opportunity", initial=float(opp_sig.evaluate(24)[0]), prior=opp_sig, prior_precision=LogPrec(8.0))
    sys.action("drive", initial=0.0)

    sys.channel(
        "mobilization",
        observe=lambda ctx: ctx.derived["e"],
        expect=lambda ctx: ctx.derived["e"],
        sensory_precision=LogPrec(4.5),
        action_precision=LogPrec(5.0),
    )
    sys.channel("reward", observe=reward_proc, expect=reward_mod, sensory_precision=LogPrec(4.5))
    sys.channel("fatigue", observe=lambda ctx: ctx.derived["f"], expect=lambda ctx: ctx.derived["f"], sensory_precision=LogPrec(4.0))
    sys.channel("reserves", observe=lambda ctx: ctx.derived["r"], expect=lambda ctx: ctx.derived["r"], sensory_precision=LogPrec(4.0))
    sys.channel("opportunity", observe=lambda ctx: ctx.derived["opp"], expect=lambda ctx: ctx.derived["opp"], sensory_precision=LogPrec(6.0))

    sys.regime(Regime("healthy"))
    sys.regime(
        Regime(
            "depressed",
            initial_beliefs={"efficacy": -2.0},
            cause_priors={"efficacy": -2.0},
            prior_precisions={"efficacy": LogPrec(4.0)},
            sensory_precisions={"reward": LogPrec(1.5), "fatigue": LogPrec(1.0), "reserves": LogPrec(1.0)},
        )
    )

    for reg in ("healthy", "depressed"):
        dsl_model = sys.compile(regime=reg, timesteps=24)
        ref_model = build_psychology_model(reg, timesteps=24)  # type: ignore[arg-type]
        assert_diagnostics_ok(dsl_model, check_jax=HAS_JAX)
        res_dsl = dsl_model.solve()
        res_ref = ref_model.solve()
        np.testing.assert_allclose(res_dsl.beliefs["efficacy"], res_ref.beliefs["efficacy"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res_dsl.observations["mobilization"], res_ref.observations["mobilization"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(res_dsl.actions["drive"], res_ref.actions["drive"], rtol=1e-10, atol=1e-10)


def test_diagnostics_catches_r_mask_and_damping_footguns() -> None:
    """diagnose() must flag SPM12 order-0 R-masking errors and strong motor-damping warnings."""
    # Footgun 1: Action drives hidden state ONLY (dg/da == 0) while restriction matrix R is enabled
    broken_r = ContinuousSystem("broken_r_mask", use_restriction_matrix=True, options=ADEMOptions(d=2, n=3, s=0.5))
    broken_r.exogenous("target", SigmoidStep(1.0))
    broken_r.state("pos", initial=0.0, process_dynamics=lambda ctx: 0.5 * ctx.a["push"] - ctx.x["pos"] / 16.0, model_dynamics=0.0)
    broken_r.belief("goal", initial=0.0)
    broken_r.action("push", initial=0.0)
    broken_r.channel(
        "pos_obs",
        observe=lambda ctx: ctx.x["pos"],
        expect=lambda ctx: ctx.b["goal"],
        controlled_by="push",
        action_precision=LogPrec(3.0),
    )
    rep_r = diagnose(broken_r.compile(timesteps=12))
    assert not rep_r.ok
    assert any(i.code == "R_MASKS_ORDER1_ACTION" for i in rep_r.issues)

    # Footgun 2: Pure motor-integrator plant (R=None) with excessive negative damping df/dx = -2.5
    strong_damp = ContinuousSystem("strong_damping", use_restriction_matrix=False, options=ADEMOptions(d=2, n=3, s=0.5))
    strong_damp.exogenous("target", SigmoidStep(1.0))
    strong_damp.state("pos", initial=0.0, process_dynamics=lambda ctx: 0.5 * ctx.a["push"] - 2.5 * ctx.x["pos"], model_dynamics=0.0)
    strong_damp.belief("goal", initial=0.0)
    strong_damp.action("push", initial=0.0)
    strong_damp.channel(
        "pos_obs",
        observe=lambda ctx: ctx.x["pos"],
        expect=lambda ctx: ctx.b["goal"],
        action_precision=LogPrec(3.0),
    )
    rep_d = diagnose(strong_damp.compile(timesteps=12))
    assert any(i.code == "MOTOR_DAMPING_SIGN_RISK" and i.severity == "warning" for i in rep_d.issues)


@pytest.mark.skipif(not HAS_JAX, reason="JAX optional dependency not installed")
def test_diagnostics_catches_jax_nan_gradient() -> None:
    """diagnose(check_jax=True) flags unguarded sqrt(x^2) NaN gradients at x=0."""
    bad_jax = ContinuousSystem("bad_jax_sqrt", use_restriction_matrix=False)
    bad_jax.belief("b", initial=0.0)
    bad_jax.action("a", initial=0.0)
    bad_jax.channel(
        "dist",
        observe=lambda ctx: ctx.xp.sqrt(ctx.a["a"] * ctx.a["a"]),
        expect=lambda ctx: ctx.b["b"],
        action_precision=LogPrec(2.0),
    )
    rep = diagnose(bad_jax.compile(timesteps=10), check_jax=True)
    assert not rep.ok
    assert any(i.code == "JAX_GRAD_NONFINITE" for i in rep.issues)


def test_hysteresis_sweep_detects_bimodal_membrane() -> None:
    """hysteresis_sweep() discovers the bimodal collective membrane window on internalized_cult."""
    grid = [2.0, 3.6, 4.2, 5.4]

    def extract(res):
        tr = extract_cult_traces(res, regime="internalized_cult")
        return {
            "standing": float(tr["edge_standing"][-1]),
            "edgeBelief": float(tr["edge_belief"][-1]),
            "edgeExpression": float(tr["edge_expression"][-1]),
            "prefFals": float(tr["edge_preference_falsification"][-1]),
        }

    hyst = hysteresis_sweep(
        lambda pe: build_cult_model(
            "internalized_cult",
            edge_reality_precision=pe,
            edge_initial_standing=1.0,
            timesteps=36,
        ),
        lambda pe: build_cult_model(
            "internalized_cult",
            edge_reality_precision=pe,
            edge_initial_standing=0.05,
            timesteps=36,
        ),
        grid,
        extract,
        param_name="edge_reality_precision",
        gap_metric="standing",
        bistable_threshold=0.4,
    )
    assert_bistable(hyst, min_gap=0.4, min_points=1)
    assert hyst.bistable_range is not None
    payload = hyst.to_json_dict()
    assert payload["bistableRange"] is not None
    assert len(payload["branchA"]["standing"]) == len(grid)


def test_intervention_world_params_triggers_info_not_error() -> None:
    """Explicit Intervention(world_params=...) splits PG/PM cleanly and reports info-level diagnostic."""
    sys = cult_system(n_agents=6)
    model = sys.compile(
        regime="cult",
        intervention=Intervention(name="custom_world", world_params={"ostrac_rate": 3.0}),
        timesteps=12,
    )
    rep = diagnose(model)
    assert rep.ok
    assert any(i.code == "WORLD_MODEL_PARAMS_DIFFER" and i.severity == "info" for i in rep.issues)
