"""Continuous active inference psychology model (port of psychology/dem_psychology_core.m).

Models energy expenditure, reserves, fatigue, and capacity under three precision regimes:
- ``healthy``: loose prior, high sensory precision — beliefs adapt from evidence
- ``depressed``: rigid low-efficacy prior, low sensory precision — self-confirming withdrawal
- ``manic``: rigid high-efficacy prior, low sensory precision — sustained overexertion
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
    return xp.log1p(xp.exp(scale * x)) / scale


def _clamp01(x: float) -> float:
    return float(min(max(x, 1e-4), 1.0 - 1e-4))


def _inv_sigmoid(y: float) -> float:
    yc = _clamp01(y)
    return float(np.log(yc / (1.0 - yc)))


def _inv_softplus(y: float, scale: float) -> float:
    yc = max(float(y), float(np.exp(-8.0)))
    return float(np.log(np.exp(scale * yc) - 1.0) / scale)


@dataclass(frozen=True)
class PsychologyParams:
    """Parameters shared by the physical body (PG) and self-model (PM)."""

    softplus_scale: float = 2.6
    activation_max: float = 1.55

    opportunity_base: float = 0.04
    opportunity_amp: float = 0.96
    opportunity_width: float = 0.045
    opportunity_centers: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
    opportunity_belief_base: float = 0.18

    reserve_recover: float = 0.48
    reserve_spend: float = 0.95
    fatigue_build: float = 0.88
    fatigue_decay: float = 0.14
    activation_tau: float = 0.40
    activation_baseline: float = -1.45
    activation_opportunity: float = 2.10
    activation_fatigue_drag: float = 1.80
    activation_reserve_drag: float = 1.35
    action_activation_gain: float = 2.05

    capacity_baseline: float = 1.05
    capacity_homeostasis: float = 0.05
    capacity_build: float = 0.02
    capacity_atrophy: float = 0.12
    capacity_damage: float = 0.18
    moderate_use_center: float = 0.30
    moderate_use_width: float = 0.10
    underuse_threshold: float = 0.10
    underuse_scale: float = 0.04
    overuse_threshold: float = 0.40
    overuse_scale: float = 0.06

    reward_fatigue_penalty: float = 0.09
    observed_fatigue_load: float = 0.24
    felt_energy_opportunity_boost: float = 0.12
    felt_energy_fatigue_penalty: float = 0.14

    # Model-only mobilization & belief-blending weights
    model_drive_energy: float = 0.55
    model_drive_reward: float = 1.30
    model_drive_fatigue: float = 1.90
    model_drive_imbalance: float = 1.40
    belief_weight_energy: float = 0.38
    belief_weight_reward: float = 0.54
    belief_weight_fatigue: float = 0.04


def psychology_regime_bias(belief_prior: ArrayLike) -> float:
    """Continuous regime score: negative = depressed-like, positive = manic-like."""
    bp = np.asarray(belief_prior, dtype=np.float64).reshape(-1)
    return float(0.80 * (bp[0] - 1.0) + 1.10 * (bp[1] - 0.5) - 0.90 * (bp[2] - 0.3))


def psychology_regime_params(
    regime: PsychologyRegime = "healthy",
) -> tuple[int, NDArray[np.float64], float, float]:
    """Return ``(N, belief_prior, M2V_exp, M1V_exp)`` matching ``psychology_params.m``."""
    N = 48
    if regime == "healthy":
        return N, np.array([1.0, 0.5, 0.3], dtype=np.float64), -2.0, 3.0
    if regime == "depressed":
        return N, np.array([0.6, 0.2, 0.8], dtype=np.float64), 4.0, 0.0
    if regime == "manic":
        return N, np.array([1.4, 0.8, 0.2], dtype=np.float64), 4.0, 0.0
    raise ValueError(f"Unknown psychology regime: {regime!r}")


def psychology_defaults(
    belief_prior: ArrayLike | None = None,
) -> tuple[PsychologyParams, PsychologyParams, NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(PG, PM, xG0, xM0)`` matching ``psychology_defaults.m``."""
    bp = (
        np.array([1.0, 0.5, 0.3], dtype=np.float64)
        if belief_prior is None
        else np.asarray(belief_prior, dtype=np.float64)
    )
    bias = psychology_regime_bias(bp)
    mania_bias = max(bias, 0.0)
    depression_bias = max(-bias, 0.0)

    PG = PsychologyParams()
    PM = replace(
        PG,
        activation_baseline=PG.activation_baseline + 0.25 * mania_bias - 1.20 * depression_bias,
        activation_opportunity=PG.activation_opportunity
        * float(np.exp(0.35 * mania_bias - 1.10 * depression_bias)),
        activation_fatigue_drag=PG.activation_fatigue_drag
        * float(np.exp(-0.25 * mania_bias + 1.20 * depression_bias)),
        activation_reserve_drag=PG.activation_reserve_drag
        * float(np.exp(-0.12 * mania_bias + 0.55 * depression_bias)),
        model_drive_energy=0.55 * float(np.exp(0.15 * mania_bias - 0.45 * depression_bias)),
        model_drive_reward=1.30 * float(np.exp(0.45 * mania_bias - 1.20 * depression_bias)),
        model_drive_fatigue=1.90 * float(np.exp(-0.45 * mania_bias + 1.30 * depression_bias)),
    )

    capacity0 = 1.00
    reserves0 = 0.82
    fatigue0 = 0.12
    activation0 = 0.10

    capacityM = capacity0 * float(np.exp(0.10 * bias))
    reservesM = reserves0 * float(np.exp(0.08 * bias))
    fatigueM = fatigue0 * float(np.exp(-0.18 * bias))
    activationM = activation0 + 0.10 * mania_bias - 0.30 * depression_bias

    xG0 = np.array(
        [
            _inv_softplus(reserves0, PG.softplus_scale),
            _inv_softplus(fatigue0, PG.softplus_scale),
            _inv_sigmoid(activation0 / PG.activation_max),
            _inv_softplus(capacity0, PG.softplus_scale),
        ],
        dtype=np.float64,
    )
    xM0 = np.array(
        [
            _inv_softplus(reservesM, PM.softplus_scale),
            _inv_softplus(fatigueM, PM.softplus_scale),
            _inv_sigmoid(_clamp01(activationM / PM.activation_max)),
            _inv_softplus(capacityM, PM.softplus_scale),
        ],
        dtype=np.float64,
    )
    return PG, PM, xG0, xM0


def psychology_opportunity(P: PsychologyParams, tau: Any, xp: Any = np) -> Any:
    """Deterministic stream of opportunities over normalized time ``tau`` in ``[0, 1]``."""
    centers = xp.asarray(P.opportunity_centers, dtype=xp.float64)
    d = (tau - centers) / P.opportunity_width
    pulse_mass = xp.sum(xp.exp(-0.5 * (d**2)))
    return P.opportunity_base + P.opportunity_amp * (1.0 - xp.exp(-pulse_mass))


def _unpack_latent_state(
    x: Any,
    P: PsychologyParams,
    action_shift: Any,
    tau: Any,
    xp: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    opp = psychology_opportunity(P, tau, xp=xp)
    reserves = _softplus(x[0], P.softplus_scale, xp)
    fatigue_state = _softplus(x[1], P.softplus_scale, xp)
    activation = P.activation_max * _sigmoid(x[2] + action_shift, xp)
    capacity = _softplus(x[3], P.softplus_scale, xp)
    energy = reserves * activation
    body_availability = xp.minimum(reserves / xp.maximum(capacity, float(np.exp(-8.0))), 1.0)

    state = {
        "reserves": reserves,
        "fatigueState": fatigue_state,
        "activation": activation,
        "capacity": capacity,
        "energy": energy,
        "opportunity": opp,
        "bodyAvailability": body_availability,
    }
    obs = {
        "energy": energy,
        "feltEnergy": xp.maximum(
            activation
            + P.felt_energy_opportunity_boost * opp
            - P.felt_energy_fatigue_penalty * fatigue_state,
            0.0,
        ),
        "reward": opp * (energy / (1.0 + energy)) - P.reward_fatigue_penalty * fatigue_state,
        "fatigue": fatigue_state + P.observed_fatigue_load * (energy**2),
        "opportunity": opp,
    }
    return state, obs


def _psychology_observe_vec(x: Any, v: Any, a: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, a, t)
    st0, _ = _unpack_latent_state(x, P, 0.0, t, xp)
    shift = P.action_activation_gain * a[0] * st0["bodyAvailability"]
    _, obs = _unpack_latent_state(x, P, shift, t, xp)
    return xp.stack([obs["energy"], obs["feltEnergy"], obs["reward"], obs["fatigue"], obs["opportunity"]])


def _psychology_expect_vec(x: Any, v: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, t)
    _, obs = _unpack_latent_state(x, P, 0.0, t, xp)
    availability = P.opportunity_belief_base + (1.0 - P.opportunity_belief_base) * obs["opportunity"]
    return xp.stack(
        [
            obs["energy"],
            (1.0 - P.belief_weight_energy) * obs["feltEnergy"] + P.belief_weight_energy * availability * v[0],
            (1.0 - P.belief_weight_reward) * obs["reward"]
            + P.belief_weight_reward * obs["opportunity"] * v[1],
            (1.0 - P.belief_weight_fatigue) * obs["fatigue"] + P.belief_weight_fatigue * v[2],
            obs["opportunity"],
        ]
    )


def _shared_body_derivatives(
    x: Any, state: dict[str, Any], target_activation: Any, P: PsychologyParams, xp: Any
) -> Any:
    rest = xp.maximum(1.0 - state["activation"] / P.activation_max, 0.0)
    moderate = state["opportunity"] * xp.exp(
        -((state["energy"] - P.moderate_use_center) ** 2) / (2.0 * (P.moderate_use_width**2))
    )
    underuse = state["opportunity"] * _sigmoid(
        (P.underuse_threshold - state["energy"]) / P.underuse_scale, xp
    )
    overuse = state["opportunity"] * _sigmoid((state["energy"] - P.overuse_threshold) / P.overuse_scale, xp)

    dx0 = (
        P.reserve_recover * (state["capacity"] - state["reserves"]) * rest - P.reserve_spend * state["energy"]
    )
    dx1 = P.fatigue_build * state["energy"] - P.fatigue_decay * rest * state["fatigueState"]
    dx2 = (target_activation - x[2]) / P.activation_tau
    dx3 = (
        P.capacity_homeostasis * (P.capacity_baseline - state["capacity"])
        + P.capacity_build * moderate
        - P.capacity_atrophy * underuse
        - P.capacity_damage * overuse
    )
    return xp.stack([dx0, dx1, dx2, dx3])


def _psychology_process_f_vec(x: Any, v: Any, a: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, a, t)
    st0, _ = _unpack_latent_state(x, P, 0.0, t, xp)
    shift = P.action_activation_gain * a[0] * st0["bodyAvailability"]
    state, _ = _unpack_latent_state(x, P, shift, t, xp)
    target_activation = (
        P.activation_baseline
        + P.activation_opportunity * state["opportunity"]
        - P.activation_fatigue_drag * state["fatigueState"]
        - P.activation_reserve_drag * _softplus(state["capacity"] - state["reserves"], P.softplus_scale, xp)
    )
    return _shared_body_derivatives(x, state, target_activation, P, xp)


def _psychology_model_f_vec(x: Any, v: Any, P: PsychologyParams, t: float) -> Any:
    xp = _xp(x, v, t)
    state, _ = _unpack_latent_state(x, P, 0.0, t, xp)
    imbalance = _softplus(v[2] - v[1], P.softplus_scale, xp)
    target_activation = (
        P.activation_baseline
        + P.activation_opportunity * state["opportunity"]
        + P.model_drive_energy * v[0]
        + P.model_drive_reward * v[1]
        - P.model_drive_fatigue * v[2]
        - P.model_drive_imbalance * imbalance
        - P.activation_fatigue_drag * state["fatigueState"]
        - P.activation_reserve_drag * _softplus(state["capacity"] - state["reserves"], P.softplus_scale, xp)
    )
    return _shared_body_derivatives(x, state, target_activation, P, xp)


def build_psychology_model(
    regime: PsychologyRegime = "healthy",
    *,
    timesteps: int | None = None,
    belief_prior: ArrayLike | None = None,
    prior_precision_exp: float | None = None,
    sensory_precision_exp: float | None = None,
) -> ContinuousModel:
    """Build the continuous Psychology active inference model via ``ContinuousModel``.

    Note: ``dem_psychology_core.m`` passed ``G(1).R = ones(4, 1)`` against a 5D observation
    vector, causing SPM12's ``try/catch`` to fall back to unrestricted ``R = 1``. We pass
    ``restriction_matrix=None`` explicitly here for exact behavioral parity.
    """
    N_def, bp_def, m2v_def, m1v_def = psychology_regime_params(regime)
    N = N_def if timesteps is None else int(timesteps)
    bp = bp_def if belief_prior is None else np.asarray(belief_prior, dtype=np.float64).reshape(3)
    m2v = m2v_def if prior_precision_exp is None else float(prior_precision_exp)
    m1v = m1v_def if sensory_precision_exp is None else float(sensory_precision_exp)

    PG, PM, xG0, xM0 = psychology_defaults(bp)
    y0 = np.asarray(_psychology_observe_vec(xG0, np.zeros((1,)), np.zeros((1,)), PG, 0.0), dtype=np.float64)

    obs_layout = StateLayout.from_names(["energy", "feltEnergy", "reward", "fatigue", "opportunity"])
    state_layout = StateLayout.from_names(["reserves_raw", "fatigue_raw", "activation_raw", "capacity_raw"])
    belief_layout = StateLayout.from_names(["expected_energy", "expected_reward", "expected_fatigue"])
    action_layout = StateLayout.from_names(["energy"])

    return ContinuousModel(
        name=f"psychology:{regime}",
        timesteps=N,
        observations=obs_layout,
        beliefs=belief_layout,
        actions=action_layout,
        process_states=state_layout,
        model_states=state_layout,
        observe=_psychology_observe_vec,
        expect=_psychology_expect_vec,
        process_dynamics=_psychology_process_f_vec,
        model_dynamics=_psychology_model_f_vec,
        process_params=PG,
        model_params=PM,
        initial_observations=y0,
        initial_expected_observations=y0,
        initial_beliefs=bp,
        initial_actions=np.zeros((1,), dtype=np.float64),
        initial_process_states=xG0,
        initial_model_states=xM0,
        cause_priors=np.tile(bp[:, None], (1, N)),
        exogenous_input=np.zeros((1, N), dtype=np.float64),
        sensory_precision=float(np.exp(m1v)),
        state_precision=float(np.exp(1.0)),
        prior_precision=float(np.exp(m2v)),
        process_obs_precision=float(np.exp(16.0)),
        process_state_precision=float(np.exp(16.0)),
        process_cause_precision=float(np.exp(16.0)),
        action_precision=float(np.exp(2.0)),
        restriction_matrix=None,
        options=ADEMOptions(d=2, n=3, s=1.0),
        vectorized=True,
    )


def extract_psychology_traces(
    result: SimulationResult,
    params: PsychologyParams | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Extract interpretable physiological & belief traces (port of ``psychology_extract.m``)."""
    PG = params if params is not None else PsychologyParams()
    raw = result.raw
    N = result.timesteps
    x_proc = raw.pU.x[0]  # (4, N)
    a_act = raw.qU.a[1]  # (1, N)

    reserves = np.zeros((N,), dtype=np.float64)
    activation = np.zeros((N,), dtype=np.float64)
    fatigue_state = np.zeros((N,), dtype=np.float64)
    capacity = np.zeros((N,), dtype=np.float64)
    opportunity = np.zeros((N,), dtype=np.float64)

    for idx in range(N):
        tau = (idx + 1) / N
        st0, _ = _unpack_latent_state(x_proc[:, idx], PG, 0.0, tau, np)
        shift = PG.action_activation_gain * float(a_act[0, idx]) * float(st0["bodyAvailability"])
        st, _ = _unpack_latent_state(x_proc[:, idx], PG, shift, tau, np)
        reserves[idx] = float(st["reserves"])
        activation[idx] = float(st["activation"])
        fatigue_state[idx] = float(st["fatigueState"])
        capacity[idx] = float(st["capacity"])
        opportunity[idx] = float(st["opportunity"])

    return {
        "beliefs": raw.qU.v[1],
        "actionTarget": result.actions["energy"],
        "energy": result.observations["energy"],
        "feltEnergy": result.observations["feltEnergy"],
        "reward": result.observations["reward"],
        "fatigue": result.observations["fatigue"],
        "reserves": reserves,
        "activation": activation,
        "effort": activation,
        "fatigueState": fatigue_state,
        "capacity": capacity,
        "opportunity": opportunity,
    }
