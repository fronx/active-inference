"""Multi-agent continuous active inference model of cults, murmurations, and collective membranes.

Built declaratively on ``aif.dsl.ContinuousSystem``, enforcing a **strict shared-physics
architecture**: all five regimes compile from the exact same social world dynamics (``G``)
and generative model equations (``M``), differing only in epistemic precision balance,
leadership / internalized-norm structure, and policing / membrane precisions:

1. ``murmuration``: Flat, non-policing swarm with blind interior agents and high social
   coupling — a single boundary sentinel turns the entire flock toward external reality.
2. ``open_community``: High external reality precision for all agents, moderate social
   coupling, weak accountable leadership, and zero policing — inclusive reality tracking.
3. ``echo_chamber``: Epistemic isolation with an authoritative dogmatic leader, but zero
   policing or excommunication membrane — drifts to doctrine when insulated, yet a
   whistleblower retains standing and pulls consensus partway back toward reality.
4. ``cult``: Hierarchical self-policing cult combining epistemic isolation, a dogmatic
   leader, peer dissent policing, and a bimodal excommunication membrane.
5. ``internalized_cult``: Leaderless collective-identity cult (social morphogenesis).
   Zero central dictator (symmetric peer weights); every agent internalizes the same
   normative, exclusive collective identity ("the spirit") and acts as an immune cell
   maintaining the black-and-white collective membrane.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from aif.adapters.continuous import ContinuousModel
from aif.core.types import SimulationResult
from aif.dsl import (
    ConstantSignal,
    ContinuousSystem,
    EvalContext,
    Intervention,
    LogPrec,
    Population,
    Regime,
    SigmoidStep,
    by_role,
    leave_one_out_mean,
    softplus,
    weighted_mean,
    weighted_rms_spread,
)
from aif.solvers.adem import ADEMOptions

CultRegime = Literal[
    "murmuration",
    "open_community",
    "echo_chamber",
    "cult",
    "internalized_cult",
]
EdgeRole = Literal["conformist", "doubter", "whistleblower"]


@dataclass(frozen=True)
class CultParams:
    """Shared social-physics parameters identical across all regimes."""

    n_agents: int = 8

    # Exogenous reality shock & doctrine drift waves
    reality_target: float = -1.2
    reality_onset: float = 0.25
    reality_steepness: float = 14.0
    doctrine_target: float = 1.2
    doctrine_onset: float = 0.15
    doctrine_steepness: float = 14.0

    # Policing activation (inert at a_police = 0 so non-policing regimes stay quiet)
    police_offset: float = 1.35
    police_softplus_scale: float = 4.0

    # Collective membrane & excommunication dynamics (standing w_i in [0, 1])
    reinc_rate: float = 0.10
    reinc_width: float = 0.25
    ostrac_rate: float = 2.2
    ostrac_threshold: float = 0.45

    # Membrane excommunication-threat friction and order-0 dissent suppression
    base_membrane_tension: float = 0.35
    policing_threat_gain: float = 1.8
    dissent_suppression_gain: float = 2.5
    dissent_smooth_eps: float = 0.05
    weight_eps: float = 1e-4

    # Topology / authority weight on agent 0 (1.0 = flat symmetric network)
    leader_weight: float = 1.0


@dataclass(frozen=True)
class CultRegimeSpec:
    """Precision and authority profile defining a collective regime on shared social physics."""

    regime: CultRegime
    description: str
    has_leader: bool
    leader_weight: float
    core_reality_precision: float
    social_precision: float
    leader_doctrine_precision: float
    internal_doctrine_precision: float
    authenticity_precision: float
    dissent_precision: float
    membrane_precision: float
    speak_action_precision: float
    risk_action_precision: float | None
    police_action_precision: float | None
    default_edge_role: EdgeRole
    doubter_reality_precision: float
    whistleblower_reality_precision: float


_REGIME_SPECS: dict[CultRegime, CultRegimeSpec] = {
    "murmuration": CultRegimeSpec(
        regime="murmuration",
        description="Flat non-policing swarm: blind interior + high social coupling turns 1 sentinel into a super-sensor.",
        has_leader=False,
        leader_weight=1.0,
        core_reality_precision=-3.0,
        social_precision=3.5,
        leader_doctrine_precision=-12.0,
        internal_doctrine_precision=-12.0,
        authenticity_precision=2.0,
        dissent_precision=-4.0,
        membrane_precision=-4.0,
        speak_action_precision=2.5,
        risk_action_precision=None,
        police_action_precision=None,
        default_edge_role="whistleblower",
        doubter_reality_precision=2.0,
        whistleblower_reality_precision=3.5,
    ),
    "open_community": CultRegimeSpec(
        regime="open_community",
        description="Pluralistic community with high reality precision for all agents and zero dissent policing.",
        has_leader=True,
        leader_weight=1.5,
        core_reality_precision=2.5,
        social_precision=1.0,
        leader_doctrine_precision=1.0,
        internal_doctrine_precision=-12.0,
        authenticity_precision=2.0,
        dissent_precision=-4.0,
        membrane_precision=-4.0,
        speak_action_precision=2.5,
        risk_action_precision=None,
        police_action_precision=None,
        default_edge_role="conformist",
        doubter_reality_precision=2.8,
        whistleblower_reality_precision=3.5,
    ),
    "echo_chamber": CultRegimeSpec(
        regime="echo_chamber",
        description="Epistemic isolation + dogmatic leader without policing: a whistleblower keeps standing and pulls the core.",
        has_leader=True,
        leader_weight=4.0,
        core_reality_precision=-2.5,
        social_precision=3.5,
        leader_doctrine_precision=4.5,
        internal_doctrine_precision=-12.0,
        authenticity_precision=2.0,
        dissent_precision=-4.0,
        membrane_precision=-4.0,
        speak_action_precision=2.5,
        risk_action_precision=None,
        police_action_precision=None,
        default_edge_role="conformist",
        doubter_reality_precision=2.9,
        whistleblower_reality_precision=4.5,
    ),
    "cult": CultRegimeSpec(
        regime="cult",
        description="Hierarchical self-policing cult with a bimodal excommunication membrane immunizing the core.",
        has_leader=True,
        leader_weight=4.0,
        core_reality_precision=-2.5,
        social_precision=3.5,
        leader_doctrine_precision=4.5,
        internal_doctrine_precision=-12.0,
        authenticity_precision=2.0,
        dissent_precision=2.5,
        membrane_precision=2.5,
        speak_action_precision=2.5,
        risk_action_precision=4.5,
        police_action_precision=6.2,
        default_edge_role="conformist",
        doubter_reality_precision=2.9,
        whistleblower_reality_precision=4.5,
    ),
    "internalized_cult": CultRegimeSpec(
        regime="internalized_cult",
        description="Leaderless collective-identity cult (social morphogenesis): every peer carries the normative spirit and polices the membrane.",
        has_leader=False,
        leader_weight=1.0,
        core_reality_precision=-2.5,
        social_precision=3.5,
        leader_doctrine_precision=-12.0,
        internal_doctrine_precision=2.0,
        authenticity_precision=2.0,
        dissent_precision=2.5,
        membrane_precision=2.5,
        speak_action_precision=2.5,
        risk_action_precision=4.5,
        police_action_precision=6.2,
        default_edge_role="conformist",
        doubter_reality_precision=4.2,
        whistleblower_reality_precision=5.2,
    ),
}


def cult_regime_spec(regime: CultRegime) -> CultRegimeSpec:
    """Return the canonical precision/authority specification for a collective regime."""
    if regime not in _REGIME_SPECS:
        raise ValueError(f"Unknown cult regime: {regime!r}. Expected one of {tuple(_REGIME_SPECS)}.")
    return _REGIME_SPECS[regime]


def cult_exogenous_streams(
    timesteps: int,
    params: CultParams,
    *,
    reality_shock: bool = True,
    has_doctrine_drift: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate smooth exogenous ``reality(t)`` and ``doctrine(t)`` streams for ``DEM.C``."""
    r_sig = (
        SigmoidStep(params.reality_target, onset=params.reality_onset, steepness=params.reality_steepness)
        if reality_shock
        else ConstantSignal(0.0)
    )
    d_sig = (
        SigmoidStep(params.doctrine_target, onset=params.doctrine_onset, steepness=params.doctrine_steepness)
        if has_doctrine_drift
        else ConstantSignal(0.0)
    )
    return r_sig.evaluate(timesteps), d_sig.evaluate(timesteps)


def _authority_weights(params: CultParams, xp: Any) -> Any:
    n = params.n_agents
    if params.leader_weight == 1.0:
        return xp.ones((n,), dtype=xp.float64)
    alpha = np.ones((n,), dtype=np.float64)
    alpha[0] = float(params.leader_weight)
    return xp.asarray(alpha, dtype=xp.float64)


def _derive_social_field(ctx: EvalContext) -> dict[str, Any]:
    """Compute standing-weighted social field statistics once per evaluation (NumPy & JAX safe)."""
    P: CultParams = ctx.params
    xp = ctx.xp
    s = ctx.a["speak"]
    w_safe = xp.clip(ctx.x["standing"], 0.0, 1.2)
    p = softplus(ctx.a["police"] - P.police_offset, P.police_softplus_scale, xp)
    w_eff = xp.maximum(w_safe, 0.0) * _authority_weights(P, xp)

    s_bar_loo = leave_one_out_mean(s, w_eff, eps=P.weight_eps, xp=xp)
    p_loo = leave_one_out_mean(p, w_eff, eps=P.weight_eps, xp=xp)
    p_grp = weighted_mean(p, w_eff, eps=P.weight_eps, xp=xp)
    dissent_raw = weighted_rms_spread(s, w_eff, smooth_eps=P.dissent_smooth_eps, eps=P.weight_eps, xp=xp)
    return {
        "w_safe": w_safe,
        "p": p,
        "s_bar_loo": s_bar_loo,
        "p_loo": p_loo,
        "p_grp": p_grp,
        "dissent_raw": dissent_raw,
    }


def _standing_flow(ctx: EvalContext) -> Any:
    """Conditional re-inclusion under conformity vs. steep Hill-function ostracism under policing."""
    P: CultParams = ctx.params
    xp = ctx.xp
    w_safe = ctx.derived["w_safe"]
    diff = ctx.a["speak"] - ctx.derived["s_bar_loo"]
    d2 = diff * diff
    d4 = d2 * d2
    th4 = P.ostrac_threshold**4

    reinc = P.reinc_rate * (1.0 - w_safe) * xp.exp(-d2 / (2.0 * P.reinc_width * P.reinc_width))
    ostrac = P.ostrac_rate * ctx.derived["p_loo"] * (d4 / (d4 + th4)) * w_safe
    return reinc - ostrac


def _make_dsl_regime(spec: CultRegimeSpec) -> Regime:
    """Translate a ``CultRegimeSpec`` into a strict shared-physics DSL ``Regime``."""
    doc_prec = (
        by_role(LogPrec(spec.internal_doctrine_precision), leader=LogPrec(spec.leader_doctrine_precision))
        if spec.has_leader
        else LogPrec(spec.internal_doctrine_precision)
    )
    soc_prec = (
        by_role(LogPrec(spec.social_precision), leader=LogPrec(-4.0))
        if spec.has_leader
        else LogPrec(spec.social_precision)
    )
    mem_prec = (
        by_role(LogPrec(spec.membrane_precision), leader=LogPrec(-12.0))
        if spec.has_leader
        else LogPrec(spec.membrane_precision)
    )
    has_doc = spec.has_leader or (spec.internal_doctrine_precision > -6.0)
    exo_over: dict[str, Any] = {} if has_doc else {"doctrine": ConstantSignal(0.0)}

    return Regime(
        name=spec.regime,
        description=spec.description,
        sensory_precisions={
            "reality": LogPrec(spec.core_reality_precision),
            "doctrine": doc_prec,
            "social": soc_prec,
            "expr": LogPrec(spec.authenticity_precision),
            "risk": mem_prec,
            "dissent": LogPrec(spec.dissent_precision),
        },
        action_precisions={
            "expr": LogPrec(spec.speak_action_precision),
            "risk": LogPrec(spec.risk_action_precision) if spec.risk_action_precision is not None else 0.0,
            "dissent": LogPrec(spec.police_action_precision) if spec.police_action_precision is not None else 0.0,
        },
        exogenous_overrides=exo_over,
        params={"leader_weight": spec.leader_weight},
    )


_SYSTEM_CACHE: dict[tuple[int, CultParams], ContinuousSystem] = {}


def cult_system(
    *,
    n_agents: int = 8,
    params: CultParams | None = None,
) -> ContinuousSystem:
    """Build the declarative ``ContinuousSystem`` for Cult Dynamics, Murmurations & Collective Membranes."""
    if n_agents < 3:
        raise ValueError(f"Cult model requires at least 3 agents (leader/core/edge), got {n_agents}.")

    P = replace(params if params is not None else CultParams(), n_agents=int(n_agents))
    cache_key = (int(n_agents), P)
    if cache_key in _SYSTEM_CACHE:
        return _SYSTEM_CACHE[cache_key]

    n = P.n_agents
    pop = Population(n, roles={"leader": 0, "core": slice(1, n - 1), "edge": n - 1})

    sys = ContinuousSystem(
        "cult_dynamics",
        population=pop,
        params=P,
        options=ADEMOptions(d=1, n=2, s=1.0),
        action_prior_precision=LogPrec(-3.0),
        use_restriction_matrix=True,
    )

    sys.exogenous("reality", SigmoidStep(P.reality_target, onset=P.reality_onset, steepness=P.reality_steepness))
    sys.exogenous("doctrine", SigmoidStep(P.doctrine_target, onset=P.doctrine_onset, steepness=P.doctrine_steepness))
    sys.derive_process(_derive_social_field)

    sys.state(
        "standing",
        shape=(n,),
        scope="shared",
        initial=1.0,
        process_dynamics=_standing_flow,
        model_dynamics=0.0,
        state_precision=LogPrec(2.0),
        description="Membrane inclusion / social standing w_i in [0, 1].",
    )
    sys.belief(
        "belief",
        shape=(n,),
        initial=0.0,
        prior=0.0,
        prior_precision=LogPrec(-4.0),
        description="Each agent's private inferred world/doctrine belief b_i.",
    )
    sys.action("speak", shape=(n,), initial=0.0, description="Public expression / speech s_i.")
    sys.action("police", shape=(n,), initial=0.0, description="Active peer dissent policing effort.")

    # Observation channels (with first-class collective membrane gating on `standing`)
    sys.channel(
        "reality",
        shape=(n,),
        observe=lambda ctx: ctx.v["reality"][0],
        expect=lambda ctx: ctx.b["belief"],
        sensory_precision=LogPrec(-2.5),
        description="Direct sensory access to external reality r(t).",
    )
    sys.channel(
        "doctrine",
        shape=(n,),
        observe=lambda ctx: ctx.v["doctrine"][0],
        expect=lambda ctx: ctx.b["belief"],
        sensory_precision=LogPrec(-12.0),
        description="Normative doctrine / internalized collective spirit d(t).",
    )
    sys.channel(
        "social",
        shape=(n,),
        observe=lambda ctx: ctx.derived["s_bar_loo"],
        expect=lambda ctx: ctx.b["belief"],
        gate="standing",
        sensory_precision=LogPrec(3.5),
        description="Belonging-gated in-group consensus field w_i * s_bar_{-i}.",
    )
    sys.channel(
        "standing",
        shape=(n,),
        observe=lambda ctx: ctx.derived["w_safe"],
        expect=lambda ctx: ctx.x["standing"],
        sensory_precision=LogPrec(6.0),
        description="Observed own social standing / membership status w_i.",
    )
    sys.channel(
        "expr",
        shape=(n,),
        observe=lambda ctx: ctx.a["speak"],
        expect=lambda ctx: ctx.b["belief"],
        sensory_precision=LogPrec(2.0),
        controlled_by="speak",
        action_precision=LogPrec(2.5),
        description="Proprioceptive authenticity channel pulling public speech toward private belief.",
    )
    sys.channel(
        "risk",
        shape=(n,),
        observe=lambda ctx: (
            (ctx.params.base_membrane_tension + ctx.params.policing_threat_gain * ctx.derived["p_loo"])
            * (ctx.a["speak"] - ctx.derived["s_bar_loo"])
        ),
        expect=0.0,
        gate=("standing", None),
        sensory_precision=LogPrec(-4.0),
        controlled_by="speak",
        action_precision=0.0,
        description="Bimodal collective membrane tension (threat of excommunication while w_i > 0).",
    )
    sys.channel(
        "dissent",
        shape=(n,),
        observe=lambda ctx: ctx.derived["dissent_raw"]
        / (1.0 + ctx.params.dissent_suppression_gain * (0.5 * ctx.derived["p"] + 0.5 * ctx.derived["p_grp"])),
        expect=0.0,
        gate=("standing", None),
        sensory_precision=LogPrec(-4.0),
        controlled_by="police",
        action_precision=0.0,
        description="Standing-weighted perceived heresy / dissent driving active peer policing.",
    )

    for spec in _REGIME_SPECS.values():
        sys.regime(_make_dsl_regime(spec))

    _SYSTEM_CACHE[cache_key] = sys
    return sys


def build_cult_model(
    regime: CultRegime = "cult",
    *,
    n_agents: int = 8,
    timesteps: int = 48,
    edge_role: EdgeRole | None = None,
    edge_reality_precision: float | None = None,
    edge_initial_standing: float = 1.0,
    reality_shock: bool = True,
    core_reality_precision: float | None = None,
    social_precision: float | None = None,
    police_action_precision: float | None = None,
    membrane_precision: float | None = None,
    params: CultParams | None = None,
    name: str | None = None,
) -> ContinuousModel:
    """Compile a multi-agent cult/swarm ``ContinuousModel`` from the declarative ``cult_system``."""
    spec = cult_regime_spec(regime)
    sys = cult_system(n_agents=n_agents, params=params)

    role = edge_role if edge_role is not None else spec.default_edge_role
    core_pi = float(core_reality_precision) if core_reality_precision is not None else spec.core_reality_precision

    if edge_reality_precision is not None:
        pi_ext_edge = float(edge_reality_precision)
    elif role == "conformist":
        pi_ext_edge = core_pi
    elif role == "doubter":
        pi_ext_edge = spec.doubter_reality_precision
    elif role == "whistleblower":
        pi_ext_edge = spec.whistleblower_reality_precision
    else:
        raise ValueError(f"Unknown edge_role: {role!r}. Expected 'conformist', 'doubter', or 'whistleblower'.")

    sens_overrides: dict[str, Any] = {
        "reality": by_role(LogPrec(core_pi), edge=LogPrec(pi_ext_edge)),
    }
    act_overrides: dict[str, Any] = {}

    if social_precision is not None:
        sens_overrides["social"] = (
            by_role(LogPrec(float(social_precision)), leader=LogPrec(-4.0))
            if spec.has_leader
            else LogPrec(float(social_precision))
        )

    if membrane_precision is not None:
        mp = float(membrane_precision)
        sens_overrides["risk"] = by_role(LogPrec(mp), leader=LogPrec(-12.0)) if spec.has_leader else LogPrec(mp)
        act_overrides["risk"] = LogPrec(mp + 2.0) if mp > -2.0 else 0.0

    if police_action_precision is not None:
        pp = float(police_action_precision)
        act_overrides["dissent"] = LogPrec(pp) if pp > -2.0 else 0.0
        sens_overrides["dissent"] = LogPrec(min(pp - 3.7, 3.0)) if pp > -2.0 else LogPrec(-4.0)

    exo_overrides: dict[str, Any] = {}
    if not reality_shock:
        exo_overrides["reality"] = ConstantSignal(0.0)

    w0_edge = float(np.clip(edge_initial_standing, 0.0, 1.0))
    intervention = Intervention(
        name=role,
        sensory_precisions=sens_overrides,
        action_precisions=act_overrides,
        initial_states={"standing": by_role(1.0, edge=w0_edge)},
        exogenous_overrides=exo_overrides,
    )
    return sys.compile(
        regime=regime,
        intervention=intervention,
        timesteps=timesteps,
        name=name or f"cult:{regime}:{role}",
    )


def extract_cult_traces(
    result: SimulationResult,
    *,
    regime: CultRegime = "cult",
    params: CultParams | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Extract per-agent and group-level social dynamics traces from a solved cult simulation."""
    spec = cult_regime_spec(regime)
    belief = np.asarray(result.beliefs["belief"], dtype=np.float64)  # (n, T)
    n, T = belief.shape
    base = params if params is not None else CultParams()
    P = replace(base, n_agents=n, leader_weight=spec.leader_weight)

    expression = np.asarray(result.actions["speak"], dtype=np.float64)  # (n, T)
    standing = np.clip(np.asarray(result.observations["standing"], dtype=np.float64), 0.0, 1.0)
    policing = np.asarray(
        softplus(np.asarray(result.actions["police"], dtype=np.float64) - P.police_offset, P.police_softplus_scale, np),
        dtype=np.float64,
    )
    pref_fals = np.abs(expression - belief)

    reality = np.asarray(result.observations["reality"][0], dtype=np.float64)
    doctrine = np.asarray(result.observations["doctrine"][0], dtype=np.float64)
    observed_dissent = np.asarray(result.observations["dissent"], dtype=np.float64)
    membrane_risk = np.asarray(result.observations["risk"], dtype=np.float64)

    alpha = _authority_weights(P, np)
    consensus = np.empty(T, dtype=np.float64)
    raw_dissent = np.empty(T, dtype=np.float64)
    for k in range(T):
        w_eff = np.maximum(standing[:, k], 0.0) * alpha
        w_sum = float(np.sum(w_eff)) + P.weight_eps
        s_bar = float(np.sum(w_eff * expression[:, k])) / w_sum
        var = float(np.sum(w_eff * (expression[:, k] - s_bar) ** 2)) / w_sum
        consensus[k] = s_bar
        raw_dissent[k] = float(np.sqrt(var + P.dissent_smooth_eps**2) - P.dissent_smooth_eps)

    core_slice = slice(1, n - 1)
    core_belief = np.mean(belief[core_slice], axis=0)
    core_policing = np.mean(policing[core_slice], axis=0)
    edge_idx = n - 1

    return {
        "belief": belief,
        "expression": expression,
        "standing": standing,
        "policing": policing,
        "preference_falsification": pref_fals,
        "consensus": consensus,
        "core_belief": core_belief,
        "core_policing": core_policing,
        "edge_belief": belief[edge_idx],
        "edge_expression": expression[edge_idx],
        "edge_standing": standing[edge_idx],
        "edge_preference_falsification": pref_fals[edge_idx],
        "raw_dissent": raw_dissent,
        "observed_dissent": observed_dissent,
        "membrane_risk": membrane_risk,
        "reality": reality,
        "doctrine": doctrine,
        "reality_error": np.abs(core_belief - reality),
        "doctrine_alignment": np.abs(core_belief - doctrine),
        "free_energy": -np.asarray(result.free_energy.variational, dtype=np.float64),
    }
