"""First-principles continuous active inference psychology model (v2).

Models self-efficacy beliefs and effort regulation under a **strict shared-physics thesis**:
every regime (``healthy``, ``depressed``, ``manic``, or therapy interventions) runs on the
**exact same body dynamics (G)**, **exact same generative model equations (M)**, and
**exact same initial physiological state**. Only the chronic self-efficacy prior ``U`` and
the precision balance (sensory evidence precision vs. prior belief precision) vary.

Key architectural fixes over the v1 Octave prototype (preserved in ``psychology_legacy``):
1. ``opportunity(t)`` enters via the exogenous cause channel ``C`` / ``U`` instead of hidden
   ``global t``, giving generalized coordinates exact smooth temporal derivatives.
2. Friston's motor-integrator plant (``dx_e/dt = action_gain * a - x_e / 16``) paired with a
   proprioceptive reflex arc (``G(1).U`` on mobilization) prevents sign flips at pulse troughs
   and removes the fatigue-as-desired-setpoint paradox.
3. Latent belief ``efficacy`` (``theta``) enters strictly through bounded ``eta = sigmoid(theta)``
   so loose healthy priors stay numerically well-conditioned without belief/state blowup.
4. Balanced recovery/fatigue/allostatic-capacity physics make healthy pacing sustainable while
   producing genuine downstream underuse atrophy in depression and overuse burnout in mania.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aif.adapters.continuous import ContinuousModel
from aif.core.layout import StateLayout
from aif.core.types import SimulationResult
from aif.solvers.adem import ADEMOptions

PsychologyRegime = Literal["healthy", "depressed", "manic"]


def _xp(*vals: Any) -> Any:
    for v in vals:
        if type(v).__module__.startswith("jax"):
            import jax.numpy as jnp

            return jnp
    return np


def _sigmoid(x: Any, xp: Any) -> Any:
    return 1.0 / (1.0 + xp.exp(-x))


def _softplus(x: Any, scale: float, xp: Any) -> Any:
    # Numerically overflow-safe softplus supporting both NumPy and JAX
    sx = scale * x
    return (xp.maximum(sx, 0.0) + xp.log1p(xp.exp(-xp.abs(sx)))) / scale


def _inv_softplus(y: float, scale: float) -> float:
    yc = max(float(y), float(np.exp(-8.0)))
    return float(np.log(np.exp(scale * yc) - 1.0) / scale)


def _inv_sigmoid(y: float) -> float:
    yc = min(max(float(y), 1e-4), 1.0 - 1e-4)
    return float(np.log(yc / (1.0 - yc)))


@dataclass(frozen=True)
class PsychologyParams:
    """Shared physiological and self-model parameters (identical across all regimes)."""

    softplus_scale: float = 4.0
    e_max: float = 1.25
    tau_e: float = 0.70
    action_gain: float = 2.0

    # Opportunity wave stream (exogenous cause C)
    opportunity_base: float = 0.08
    opportunity_amp: float = 0.90
    opportunity_width: float = 0.048
    opportunity_centers: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)

    # Shared body dynamics (reserves, fatigue, slow allostatic capacity)
    k_rec: float = 0.45
    k_spend: float = 0.38
    k_fat: float = 0.34
    beta_strain: float = 1.35
    k_decay: float = 0.38

    k_homeo: float = 0.03
    c_base: float = 1.00
    k_build: float = 0.045
    k_atrophy: float = 0.055
    k_damage: float = 0.075
    moderate_center: float = 0.26
    moderate_width: float = 0.14
    underuse_threshold: float = 0.12
    underuse_scale: float = 0.035
    overuse_fatigue_threshold: float = 0.42
    overuse_fatigue_scale: float = 0.08

    # Reward and derived subjective vitality readout
    k_reward: float = 1.60
    K_reward: float = 0.40
    fat_reward_pen: float = 0.06
    world_reward_scale: float = 1.00  # 1.0 = calibrated world; <1 barren, >1 rich
    felt_energy_opp_boost: float = 0.12
    felt_energy_fat_pen: float = 0.20

    # Shared mobilization policy parameters in M(1).f (modulated ONLY by belief eta = sigmoid(theta))
    b0: float = -2.05
    w_opp: float = 3.10
    w_eff: float = 3.00
    w_fat: float = 1.35
    w_res: float = 0.85

    # Shared initial body state
    reserves0: float = 0.85
    fatigue0: float = 0.12
    mobilization0: float = 0.14
    capacity0: float = 1.00


@dataclass(frozen=True)
class PsychologyRegimeSpec:
    """Belief prior and precision parameters distinguishing regimes on the same shared model."""

    efficacy_prior: float  # Chronic prior U on logit self-efficacy theta (0 = realistic)
    prior_precision_exp: float  # M(2).V[0, 0] = exp(prior_precision_exp)
    sensory_precision_exp: float  # Scales exteroceptive/interoceptive evidence trust
    timesteps: int = 48


def psychology_regime_spec(regime: PsychologyRegime = "healthy") -> PsychologyRegimeSpec:
    """Return canonical belief prior and precision balance for a named regime."""
    if regime == "healthy":
        return PsychologyRegimeSpec(
            efficacy_prior=0.0,
            prior_precision_exp=-1.5,
            sensory_precision_exp=3.0,
        )
    if regime == "depressed":
        return PsychologyRegimeSpec(
            efficacy_prior=-2.0,
            prior_precision_exp=4.0,
            sensory_precision_exp=0.0,
        )
    if regime == "manic":
        return PsychologyRegimeSpec(
            efficacy_prior=2.0,
            prior_precision_exp=4.0,
            sensory_precision_exp=0.0,
        )
    raise ValueError(f"Unknown psychology regime: {regime!r}")


def psychology_opportunity_stream(
    timesteps: int, params: PsychologyParams | None = None
) -> NDArray[np.float64]:
    """Generate the smooth exogenous opportunity stream ``C(t)`` of length ``timesteps``."""
    P = params if params is not None else PsychologyParams()
    tau = np.arange(1, timesteps + 1, dtype=np.float64) / float(timesteps)
    centers = np.asarray(P.opportunity_centers, dtype=np.float64)
    d = (tau[:, None] - centers[None, :]) / P.opportunity_width
    pulse = np.sum(np.exp(-0.5 * (d**2)), axis=1)
    return P.opportunity_base + P.opportunity_amp * (1.0 - np.exp(-pulse))


def initial_body_state(params: PsychologyParams | None = None) -> NDArray[np.float64]:
    """Shared latent starting body coordinates ``[r_raw, f_raw, e_raw, c_raw]``."""
    P = params if params is not None else PsychologyParams()
    return np.array(
        [
            _inv_softplus(P.reserves0, P.softplus_scale),
            _inv_softplus(P.fatigue0, P.softplus_scale),
            _inv_sigmoid(P.mobilization0 / P.e_max),
            _inv_softplus(P.capacity0, P.softplus_scale),
        ],
        dtype=np.float64,
    )


def _unpack_body(x: Any, P: PsychologyParams, xp: Any) -> tuple[Any, Any, Any, Any, Any]:
    s = P.softplus_scale
    reserves = _softplus(x[0], s, xp)
    fatigue = _softplus(x[1], s, xp)
    mobilization = P.e_max * _sigmoid(x[2], xp)
    capacity = _softplus(x[3], s, xp)
    energy = reserves * mobilization
    return reserves, fatigue, mobilization, capacity, energy


def _shared_body_rhs(
    reserves: Any,
    fatigue: Any,
    mobilization: Any,
    capacity: Any,
    energy: Any,
    opp: Any,
    P: PsychologyParams,
    xp: Any,
) -> tuple[Any, Any, Any]:
    rest = xp.maximum(1.0 - mobilization / P.e_max, 0.0)
    dr = P.k_rec * (capacity - reserves) * rest - P.k_spend * energy

    availability = reserves / xp.maximum(capacity, 0.1)
    strain = 1.0 + P.beta_strain * energy / xp.maximum(availability, 0.25)
    df = P.k_fat * energy * strain - P.k_decay * (0.30 + 0.70 * rest) * fatigue

    moderate = opp * xp.exp(-((energy - P.moderate_center) ** 2) / (2.0 * (P.moderate_width**2)))
    underuse = opp * _sigmoid((P.underuse_threshold - energy) / P.underuse_scale, xp)
    overuse = _sigmoid((fatigue - P.overuse_fatigue_threshold) / P.overuse_fatigue_scale, xp)
    dc = (
        P.k_homeo * (P.c_base - capacity)
        + P.k_build * moderate
        - P.k_atrophy * underuse
        - P.k_damage * overuse
    )
    return dr, df, dc


def _process_f(x: Any, v: Any, a: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, a)
    opp = v[0]
    r, f, mob, c, en = _unpack_body(x, P, xp)
    dr, df, dc = _shared_body_rhs(r, f, mob, c, en, opp, P, xp)
    s = P.softplus_scale
    dx0 = dr / xp.maximum(_sigmoid(s * x[0], xp), 0.05)
    dx1 = df / xp.maximum(_sigmoid(s * x[1], xp), 0.05)
    dx2 = P.action_gain * a[0] - x[2] / 16.0
    dx3 = dc / xp.maximum(_sigmoid(s * x[3], xp), 0.05)
    return xp.stack([dx0, dx1, dx2, dx3])


def _process_g(x: Any, v: Any, a: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, a)
    opp = v[0]
    r, f, mob, _c, en = _unpack_body(x, P, xp)
    reward = opp * P.world_reward_scale * (P.k_reward * en / (P.K_reward + en)) - P.fat_reward_pen * f
    return xp.stack([mob, reward, f, r, opp])


def _model_f(x: Any, v: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v)
    theta, opp = v[0], v[1]
    eta = _sigmoid(theta, xp)
    r, f, mob, c, en = _unpack_body(x, P, xp)
    dr, df, dc = _shared_body_rhs(r, f, mob, c, en, opp, P, xp)

    s = P.softplus_scale
    x_target = (
        P.b0
        + P.w_opp * (0.15 + 1.70 * eta) * opp
        + P.w_eff * (eta - 0.5)
        - P.w_fat * (1.30 - 0.90 * eta) * f
        - P.w_res * _softplus(c - r, s, xp)
    )
    dx0 = dr / xp.maximum(_sigmoid(s * x[0], xp), 0.05)
    dx1 = df / xp.maximum(_sigmoid(s * x[1], xp), 0.05)
    dx2 = (x_target - x[2]) / P.tau_e
    dx3 = dc / xp.maximum(_sigmoid(s * x[3], xp), 0.05)
    return xp.stack([dx0, dx1, dx2, dx3])


def _model_g(x: Any, v: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v)
    theta, opp = v[0], v[1]
    eta = _sigmoid(theta, xp)
    r, f, mob, _c, en = _unpack_body(x, P, xp)
    # Believed return-on-effort multiplier: equals 1.0 at theta = 0 (eta = 0.5)
    believed_gain = 0.4 + 1.2 * eta
    reward = opp * believed_gain * (P.k_reward * en / (P.K_reward + en)) - P.fat_reward_pen * f
    return xp.stack([mob, reward, f, r, opp])


def build_psychology_model(
    regime: PsychologyRegime = "healthy",
    *,
    timesteps: int | None = None,
    efficacy_prior: float | None = None,
    initial_efficacy: float | None = None,
    prior_precision_exp: float | None = None,
    sensory_precision_exp: float | None = None,
    world_reward_scale: float | None = None,
    params: PsychologyParams | None = None,
    name: str | None = None,
) -> ContinuousModel:
    """Build the v2 continuous Psychology active inference model.

    Both ``G`` and ``M`` share identical physiological parameters and initial body states;
    only ``efficacy_prior``, ``initial_efficacy``, ``prior_precision_exp``, and
    ``sensory_precision_exp`` vary across regimes (plus optional ``world_reward_scale`` on ``G``
    to test environmental adaptation).
    """
    spec = psychology_regime_spec(regime)
    N = spec.timesteps if timesteps is None else int(timesteps)
    th_prior = spec.efficacy_prior if efficacy_prior is None else float(efficacy_prior)
    th_init = th_prior if initial_efficacy is None else float(initial_efficacy)
    m2v = spec.prior_precision_exp if prior_precision_exp is None else float(prior_precision_exp)
    m1v = spec.sensory_precision_exp if sensory_precision_exp is None else float(sensory_precision_exp)

    PM = params if params is not None else PsychologyParams()
    PG = PM if world_reward_scale is None else replace(PM, world_reward_scale=float(world_reward_scale))

    opp = psychology_opportunity_stream(N, PG)
    x0 = initial_body_state(PG)

    # Proprioceptive reflex arc: action minimizes proprioceptive mobilization prediction error
    action_U = np.diag([np.exp(5.0), 0.0, 0.0, 0.0, 0.0])
    # Sensory precision: proprioception + opportunity accurate; M1V governs reward & interoception trust
    sensory_V = np.diag(
        [
            np.exp(4.5),
            np.exp(m1v + 1.5),
            np.exp(m1v + 1.0),
            np.exp(m1v + 1.0),
            np.exp(6.0),
        ]
    )
    # State transition precision: strong on physical body laws (r, f, c), moderate on policy slack (e)
    state_W = np.diag([np.exp(3.0), np.exp(3.0), np.exp(0.5), np.exp(3.0)])
    # Prior precision: M2V controls rigidity of self-efficacy belief; external opportunity tightly anchored
    prior_V = np.diag([np.exp(m2v), np.exp(8.0)])

    obs_layout = StateLayout.from_names(["mobilization", "reward", "fatigue", "reserves", "opportunity"])
    bel_layout = StateLayout.from_names(["efficacy", "opportunity"])
    act_layout = StateLayout.from_names(["drive"])
    state_layout = StateLayout.from_names(["reserves_raw", "fatigue_raw", "mobilization_raw", "capacity_raw"])
    exog_layout = StateLayout.from_names(["opportunity"])

    y_proc0 = np.asarray(_process_g(x0, np.array([opp[0]]), np.zeros((1,)), PG, 0.0), dtype=np.float64)
    y_mod0 = np.asarray(_model_g(x0, np.array([th_init, opp[0]]), PM, 0.0), dtype=np.float64)

    return ContinuousModel(
        name=name or f"psychology_v2:{regime}",
        timesteps=N,
        observations=obs_layout,
        beliefs=bel_layout,
        actions=act_layout,
        process_states=state_layout,
        model_states=state_layout,
        exogenous_causes=exog_layout,
        observe=_process_g,
        expect=_model_g,
        process_dynamics=_process_f,
        model_dynamics=_model_f,
        process_params=PG,
        model_params=PM,
        initial_observations=y_proc0,
        initial_expected_observations=y_mod0,
        initial_beliefs=np.array([th_init, opp[0]], dtype=np.float64),
        initial_actions=np.zeros((1,), dtype=np.float64),
        initial_process_states=x0,
        initial_model_states=x0,
        cause_priors=np.vstack([np.full(N, th_prior, dtype=np.float64), opp]),
        exogenous_input=opp[None, :],
        sensory_precision=sensory_V,
        state_precision=state_W,
        prior_precision=prior_V,
        process_obs_precision=float(np.exp(16.0)),
        process_state_precision=float(np.exp(16.0)),
        process_cause_precision=float(np.exp(16.0)),
        action_precision=action_U,
        action_prior_precision=float(np.exp(-4.0)),
        restriction_matrix=None,
        options=ADEMOptions(d=2, n=3, s=0.5),
        vectorized=True,
    )


def build_psychology_therapy_model(
    starting_regime: Literal["depressed", "manic"],
    *,
    timesteps: int = 48,
    world_reward_scale: float = 1.0,
) -> ContinuousModel:
    """Build a precision-intervention therapy model starting from a dysregulated belief state.

    Starts from the dysregulated regime's initial belief ``theta_0`` while restoring healthy
    precision balance (loose prior, high sensory trust) and neutral chronic prior ``U = 0``.
    """
    start_spec = psychology_regime_spec(starting_regime)
    healthy_spec = psychology_regime_spec("healthy")
    return build_psychology_model(
        "healthy",
        timesteps=timesteps,
        initial_efficacy=start_spec.efficacy_prior,
        efficacy_prior=healthy_spec.efficacy_prior,
        prior_precision_exp=healthy_spec.prior_precision_exp,
        sensory_precision_exp=healthy_spec.sensory_precision_exp,
        world_reward_scale=world_reward_scale,
        name=f"psychology_v2:therapy_from_{starting_regime}",
    )


def extract_psychology_traces(
    result: SimulationResult,
    params: PsychologyParams | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Extract physiological, belief, and derived subjective-vitality trajectories."""
    P = params if params is not None else PsychologyParams()
    x_proc = result.raw.pU.x[0]  # (4, N)
    s = P.softplus_scale

    reserves = _softplus(x_proc[0], s, np)
    fatigue = _softplus(x_proc[1], s, np)
    mobilization = P.e_max * _sigmoid(x_proc[2], np)
    capacity = _softplus(x_proc[3], s, np)
    energy = reserves * mobilization
    opp = result.observations["opportunity"]
    efficacy = result.beliefs["efficacy"]
    efficacy_prob = _sigmoid(efficacy, np)
    felt_energy = np.maximum(
        mobilization + P.felt_energy_opp_boost * opp - P.felt_energy_fat_pen * fatigue,
        0.0,
    )

    return {
        "efficacy": efficacy,
        "efficacyProb": efficacy_prob,
        "mobilization": mobilization,
        "activation": mobilization,
        "energy": energy,
        "feltEnergy": felt_energy,
        "reward": result.observations["reward"],
        "fatigue": fatigue,
        "reserves": reserves,
        "capacity": capacity,
        "opportunity": opp,
        "actionDrive": result.actions["drive"],
        "freeEnergy": -result.free_energy.variational,
    }
