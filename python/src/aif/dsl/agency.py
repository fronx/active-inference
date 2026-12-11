"""Overlapping-agency vector primitive for multi-scale Active Inference.

Models a biological substrate immersed in ``M`` overlapping, partially aligned agencies
over a shared ``K``-dimensional latent belief/action space (e.g., eschatology vs.
long-term life investment). Strict tree hierarchy is not hardcoded; it emerges purely as
a degenerate corner of force-alignment space where one agency expands to full-rank
precision dominance across every axis while severing rival memberships and attenuating
individual self-precision.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aif.adapters.continuous import ContinuousModel
from aif.core.types import SimulationResult
from aif.dsl.signals import SigmoidStep
from aif.dsl.space import EuclideanSpace, InnerProductSpace
from aif.dsl.system import ContinuousSystem, EvalContext
from aif.dsl.topology import LogPrec
from aif.solvers.adem import ADEMOptions


@dataclass(frozen=True)
class AgencySpec:
    """Declarative specification of one agency acting on a shared ``InnerProductSpace``."""

    name: str
    direction: Any  # Target attractor (vector in R^K or sentence encodable by ``space.encode``)
    axis_precisions: tuple[float, ...]  # Linear precision weights Pi_{m, k} >= 0 along each axis
    initial_membership: float = 1.0  # Starting membrane coupling w_m(0) in [0, 1]
    exclusivity: float = 0.0  # Jealousy rate suppressing misaligned rival collective memberships
    policing_gain: float = 0.0  # Boundary ostracism rate when public expression deviates on claimed axes
    membrane_threat: float = 0.0  # Inward conformity pull on public expression while w_m > 0
    is_embodied: bool = False  # True for biological Self (w_m fixed at 1.0; cannot be excommunicated)
    color: str = "#2563eb"
    description: str = ""

    def normalized_subspace(self) -> NDArray[np.float64]:
        """Return normalized per-axis claim weights in ``[0, 1]`` (max entry = 1 if nonzero)."""
        p = np.maximum(np.asarray(self.axis_precisions, dtype=np.float64), 0.0)
        p_max = float(np.max(p)) if p.size else 0.0
        if p_max <= 1e-12:
            return np.zeros_like(p)
        return p / p_max


@dataclass(frozen=True)
class AgencyPhysicsParams:
    """Shared continuous-time physics governing all overlapping agencies."""

    n_dims: int
    n_agencies: int
    space: InnerProductSpace
    subspace_weights: tuple[tuple[float, ...], ...]  # (M, K) normalized claim weights
    policing_gains: tuple[float, ...]  # (M,)
    exclusivities: tuple[float, ...]  # (M,)
    membrane_threats: tuple[float, ...]  # (M,)
    embodied_mask: tuple[float, ...]  # (M,) 1.0 if embodied else 0.0
    reinc_rate: float = 0.14
    reinc_width: float = 0.30
    ostrac_rate: float = 1.65
    ostrac_threshold: float = 0.42
    jealousy_rate: float = 0.95
    weight_eps: float = 1e-4


def _agency_derived(ctx: EvalContext) -> dict[str, Any]:
    """Compute per-agency targets, clipped memberships, and pairwise conflict once per call."""
    P: AgencyPhysicsParams = ctx.params
    xp = ctx.xp
    m_cnt = P.n_agencies
    k_dim = P.n_dims

    w_safe = xp.clip(ctx.x["membership"], 0.0, 1.2)
    # Assemble (M, K) target matrix mu from exogenous streams
    mu_rows = [xp.stack([ctx.v[f"mu_{m}_{k}"][0] for k in range(k_dim)]) for m in range(m_cnt)]
    mu = xp.stack(mu_rows)  # (M, K)
    return {"w_safe": w_safe, "mu": mu}


def _membership_flow(ctx: EvalContext) -> Any:
    """Conditional re-inclusion vs. subspace-scoped ostracism and rival exclusivity."""
    P: AgencyPhysicsParams = ctx.params
    xp = ctx.xp
    s = ctx.a["speak"]  # (K,)
    w = ctx.derived["w_safe"]  # (M,)
    mu = ctx.derived["mu"]  # (M, K)

    sub = xp.asarray(P.subspace_weights, dtype=xp.float64)  # (M, K)
    sub_sum = xp.sum(sub, axis=1) + P.weight_eps  # (M,)
    pol = xp.asarray(P.policing_gains, dtype=xp.float64)  # (M,)
    excl = xp.asarray(P.exclusivities, dtype=xp.float64)  # (M,)
    emb = xp.asarray(P.embodied_mask, dtype=xp.float64)  # (M,)

    # Weighted squared mismatch of public speech s against each agency's claimed subspace
    space: InnerProductSpace = P.space
    d2 = space.squared_distance(s[None, :], mu, weights=sub, xp=xp) / sub_sum  # (M,)
    d4 = d2 * d2
    th4 = P.ostrac_threshold**4

    reinc = P.reinc_rate * (1.0 - w) * xp.exp(-d2 / (2.0 * P.reinc_width * P.reinc_width))
    ostrac = P.ostrac_rate * pol * (d4 / (d4 + th4)) * w

    # Pairwise directional conflict via pluggable space geometry (0 when aligned, 1 when opposed)
    conflict = space.conflict(mu[:, None, :], mu[None, :, :], xp=xp)  # (M, M)
    off_diag = 1.0 - xp.eye(P.n_agencies, dtype=xp.float64)

    # Active exclusive agency m' suppresses misaligned rival collective m proportionally to w_{m'}^2
    attacker = excl * (w * w)  # (M,)
    jealousy = P.jealousy_rate * ((conflict * off_diag) @ attacker) * w  # (M,)

    # Embodied Self cannot be excommunicated or severed by rival exclusivity
    return (1.0 - emb) * (reinc - ostrac - jealousy)


class OverlappingAgencySystem:
    """Declarative builder for ``M`` overlapping vector agencies on a shared ``K``-dim substrate.

    Compiles cleanly down to ``aif.dsl.ContinuousSystem`` -> ``ContinuousModel`` -> ``solve_adem``.
    """

    def __init__(
        self,
        name: str,
        *,
        axes: Sequence[str] | None = None,
        space: InnerProductSpace | None = None,
        agencies: Sequence[AgencySpec],
        authenticity_precision: float = 2.0,
        speak_action_precision: float = 2.5,
        ramp_onset: float = 0.10,
        ramp_steepness: float = 12.0,
        physics: AgencyPhysicsParams | None = None,
    ) -> None:
        if space is not None:
            resolved_space: InnerProductSpace = space
        elif axes is not None:
            resolved_space = EuclideanSpace(axes=tuple(axes))
        else:
            raise ValueError("OverlappingAgencySystem requires either `space` or `axes`.")

        if resolved_space.dim < 2:
            raise ValueError(f"OverlappingAgencySystem requires at least 2 axes, got {resolved_space.dim}.")
        if len(agencies) < 2:
            raise ValueError(f"OverlappingAgencySystem requires at least 2 agencies, got {len(agencies)}.")

        k_dim = resolved_space.dim
        encoded_agencies: list[AgencySpec] = []
        for ag in agencies:
            vec = tuple(float(v) for v in resolved_space.encode(ag.direction))
            if len(ag.axis_precisions) != k_dim:
                raise ValueError(
                    f"Agency {ag.name!r} has axis_precisions dim {len(ag.axis_precisions)}, expected {k_dim}."
                )
            encoded_agencies.append(replace(ag, direction=vec))

        self.name = name
        self.space = resolved_space
        self.axes = resolved_space.axis_labels
        self.agencies = tuple(encoded_agencies)
        self.authenticity_precision = float(authenticity_precision)
        self.speak_action_precision = float(speak_action_precision)
        self.ramp_onset = float(ramp_onset)
        self.ramp_steepness = float(ramp_steepness)

        base_phys = (
            physics
            if physics is not None
            else AgencyPhysicsParams(
                n_dims=k_dim,
                n_agencies=len(self.agencies),
                space=resolved_space,
                subspace_weights=tuple(tuple(float(v) for v in ag.normalized_subspace()) for ag in self.agencies),
                policing_gains=tuple(float(ag.policing_gain) for ag in self.agencies),
                exclusivities=tuple(float(ag.exclusivity) for ag in self.agencies),
                membrane_threats=tuple(float(ag.membrane_threat) for ag in self.agencies),
                embodied_mask=tuple(1.0 if ag.is_embodied else 0.0 for ag in self.agencies),
            )
        )
        self.physics = replace(
            base_phys,
            n_dims=k_dim,
            n_agencies=len(self.agencies),
            space=resolved_space,
            subspace_weights=tuple(tuple(float(v) for v in ag.normalized_subspace()) for ag in self.agencies),
            policing_gains=tuple(float(ag.policing_gain) for ag in self.agencies),
            exclusivities=tuple(float(ag.exclusivity) for ag in self.agencies),
            membrane_threats=tuple(float(ag.membrane_threat) for ag in self.agencies),
            embodied_mask=tuple(1.0 if ag.is_embodied else 0.0 for ag in self.agencies),
        )

    def to_continuous_system(self) -> ContinuousSystem:
        """Lower this overlapping-agency specification into a standard ``ContinuousSystem``."""
        k_dim = len(self.axes)
        m_cnt = len(self.agencies)

        sys = ContinuousSystem(
            self.name,
            params=self.physics,
            options=ADEMOptions(d=1, n=2, s=1.0),
            action_prior_precision=LogPrec(-3.5),
            use_restriction_matrix=True,
        )

        # Smooth exogenous attractor vectors mu_m(t)
        for m, ag in enumerate(self.agencies):
            for k in range(k_dim):
                sys.exogenous(
                    f"mu_{m}_{k}",
                    SigmoidStep(ag.direction[k], onset=self.ramp_onset, steepness=self.ramp_steepness),
                )

        sys.derive_process(_agency_derived)

        w0 = np.array(
            [1.0 if ag.is_embodied else float(np.clip(ag.initial_membership, 0.0, 1.0)) for ag in self.agencies],
            dtype=np.float64,
        )
        sys.state(
            "membership",
            shape=(m_cnt,),
            scope="shared",
            initial=w0,
            process_dynamics=_membership_flow,
            model_dynamics=0.0,
            state_precision=LogPrec(2.0),
            description="Dynamic Markov-blanket membership couplings w_m in [0, 1] across agencies.",
        )
        sys.belief(
            "belief",
            shape=(k_dim,),
            initial=0.0,
            prior=0.0,
            prior_precision=LogPrec(-4.0),
            description="Private K-dimensional belief/intent vector b.",
        )
        sys.action(
            "speak",
            shape=(k_dim,),
            initial=0.0,
            description="Public K-dimensional expression / allocation vector s.",
        )

        # Direct membership observation
        sys.channel(
            "membership",
            shape=(m_cnt,),
            observe=lambda ctx: ctx.derived["w_safe"],
            expect=lambda ctx: ctx.x["membership"],
            sensory_precision=LogPrec(6.0),
            description="Observed membrane coupling strength w_m across every agency.",
        )

        # Proprioceptive authenticity channel (pulls s toward private b)
        sys.channel(
            "expr",
            shape=(k_dim,),
            observe=lambda ctx: ctx.a["speak"],
            expect=lambda ctx: ctx.b["belief"],
            sensory_precision=LogPrec(self.authenticity_precision),
            controlled_by="speak",
            action_precision=LogPrec(self.speak_action_precision),
            description="Authenticity force aligning public speech/action s with private belief b.",
        )

        # Per-agency precision-weighted attractor & membrane threat channels
        for m, ag in enumerate(self.agencies):
            prec_vec = np.maximum(np.asarray(ag.axis_precisions, dtype=np.float64), 1e-6)
            sub_sqrt = np.sqrt(ag.normalized_subspace())

            def _obs_agency(ctx: EvalContext, _m: int = m) -> Any:
                return ctx.derived["w_safe"][_m] * ctx.derived["mu"][_m]

            def _exp_agency(ctx: EvalContext, _m: int = m) -> Any:
                return ctx.x["membership"][_m] * ctx.b["belief"]

            sys.channel(
                f"agency_{ag.name}",
                shape=(k_dim,),
                observe=_obs_agency,
                expect=_exp_agency,
                sensory_precision=prec_vec,
                description=f"Standing-gated anisotropic attractor pull from agency '{ag.name}'.",
            )

            if ag.membrane_threat > 0.0:
                def _obs_threat(
                    ctx: EvalContext,
                    _m: int = m,
                    _sub_sqrt: NDArray[np.float64] = sub_sqrt,
                    _thr: float = float(ag.membrane_threat),
                ) -> Any:
                    xp = ctx.xp
                    sw = xp.asarray(_sub_sqrt, dtype=xp.float64)
                    return ctx.derived["w_safe"][_m] * _thr * sw * (ctx.a["speak"] - ctx.derived["mu"][_m])

                threat_prec = np.full(k_dim, float(np.exp(2.0)), dtype=np.float64)
                threat_u = np.full(k_dim, float(np.exp(3.2)), dtype=np.float64)
                sys.channel(
                    f"threat_{ag.name}",
                    shape=(k_dim,),
                    observe=_obs_threat,
                    expect=0.0,
                    sensory_precision=threat_prec,
                    controlled_by="speak",
                    action_precision=threat_u,
                    description=f"Bimodal membrane conformity threat from '{ag.name}' along its claimed subspace.",
                )

        return sys

    def compile(self, *, timesteps: int = 40, name: str | None = None) -> ContinuousModel:
        """Compile directly to a ``ContinuousModel`` ready for ``solve()`` or ``diagnose()``."""
        return self.to_continuous_system().compile(timesteps=timesteps, name=name or self.name)

    def describe(self) -> dict[str, Any]:
        """Return JSON-serializable anatomy of axes, agencies, and compiled DSL channels."""
        return {
            "name": self.name,
            "axes": list(self.axes),
            "agencies": [
                {
                    "name": ag.name,
                    "direction": [float(v) for v in ag.direction],
                    "axisPrecisions": [float(v) for v in ag.axis_precisions],
                    "initialMembership": float(ag.initial_membership),
                    "exclusivity": float(ag.exclusivity),
                    "policingGain": float(ag.policing_gain),
                    "membraneThreat": float(ag.membrane_threat),
                    "isEmbodied": ag.is_embodied,
                    "color": ag.color,
                    "description": ag.description,
                }
                for ag in self.agencies
            ],
            "dsl": self.to_continuous_system().describe(),
        }

    def extract_traces(self, result: SimulationResult) -> dict[str, Any]:
        """Extract vector trajectories, alignment cosines, residual guilt F_min, and Hierarchy Index H."""
        belief = np.asarray(result.beliefs["belief"], dtype=np.float64)  # (K, T)
        expression = np.asarray(result.actions["speak"], dtype=np.float64)  # (K, T)
        membership = np.clip(np.asarray(result.observations["membership"], dtype=np.float64), 0.0, 1.0)  # (M, T)
        pimo_gap = np.linalg.norm(expression - belief, axis=0)  # (T,)
        free_energy = -np.asarray(result.free_energy.variational, dtype=np.float64)

        k_dim, T = belief.shape
        m_cnt = len(self.agencies)
        prec_mat = np.array(
            [np.maximum(np.asarray(ag.axis_precisions, dtype=np.float64), 1e-6) for ag in self.agencies],
            dtype=np.float64,
        )  # (M, K)
        dir_mat = np.array([ag.direction for ag in self.agencies], dtype=np.float64)  # (M, K)
        emb_flags = np.array([ag.is_embodied for ag in self.agencies], dtype=bool)

        # Compute time-varying residual guilt F_min(t), Hierarchy Index H(t), and final axis shares
        residual_guilt = np.zeros(T, dtype=np.float64)
        hierarchy_index = np.zeros(T, dtype=np.float64)
        rank_dominance = np.zeros(T, dtype=np.float64)
        final_axis_shares = np.zeros((m_cnt, k_dim), dtype=np.float64)

        ramp = 1.0 / (1.0 + np.exp(-self.ramp_steepness * (np.linspace(0.0, 1.0, T) - self.ramp_onset)))

        for t_idx in range(T):
            w_t = membership[:, t_idx]  # (M,)
            eff_p = (w_t[:, None] ** 2) * prec_mat  # (M, K)
            p_tot = np.sum(eff_p, axis=0) + 1e-9  # (K,)
            shares = eff_p / p_tot[None, :]  # (M, K)
            if t_idx == T - 1:
                final_axis_shares = shares

            # Irreducible residual free energy between all pairs of active agencies
            mu_t = dir_mat * ramp[t_idx]  # (M, K)
            f_min = 0.0
            for i in range(m_cnt):
                for j in range(i + 1, m_cnt):
                    harm = (eff_p[i] * eff_p[j]) / (eff_p[i] + eff_p[j] + 1e-9)
                    diff = mu_t[i] - mu_t[j]
                    f_min += 0.5 * float(np.sum(harm * diff * diff))
            residual_guilt[t_idx] = f_min

            # Dominant agency & strict-hierarchy tree-collapse index H in [0, 1]
            # Pick highest total effective precision agency
            totals = np.sum(eff_p, axis=1)
            top = int(np.argmax(totals))
            min_axis_share = float(np.min(shares[top]))
            rank_dominance[t_idx] = min_axis_share

            # Rival non-embodied collective suppression
            rival_w = [float(w_t[j]) for j in range(m_cnt) if j != top and not emb_flags[j]]
            excl_factor = 1.0 - max(rival_w) if rival_w else 1.0
            hierarchy_index[t_idx] = min_axis_share * (0.5 + 0.5 * excl_factor)

        # Pairwise cosine alignments & subspace precision overlaps (at t = T - 1)
        w_end = membership[:, -1]
        eff_p_end = (w_end[:, None] ** 2) * prec_mat
        pairwise: list[dict[str, Any]] = []
        for i in range(m_cnt):
            for j in range(i + 1, m_cnt):
                cos_val = float(self.space.cosine_similarity(dir_mat[i], dir_mat[j], xp=np))
                ov_num = float(np.sum(np.sqrt(eff_p_end[i] * eff_p_end[j])))
                ov_den = float(np.sqrt(np.sum(eff_p_end[i]) * np.sum(eff_p_end[j])) + 1e-9)
                pairwise.append(
                    {
                        "pair": [self.agencies[i].name, self.agencies[j].name],
                        "cosine": round(cos_val, 4),
                        "subspaceOverlap": round(ov_num / ov_den, 4),
                    }
                )

        # Dominant agency name at end
        top_end = int(np.argmax(np.sum(eff_p_end, axis=1)))

        return {
            "belief": belief,
            "expression": expression,
            "membership": membership,
            "pimo_gap": pimo_gap,
            "residual_guilt": residual_guilt,
            "hierarchy_index": hierarchy_index,
            "rank_dominance": rank_dominance,
            "final_axis_shares": final_axis_shares,
            "effective_precisions_end": eff_p_end,
            "dominant_agency": self.agencies[top_end].name,
            "pairwise": pairwise,
            "free_energy": free_energy,
        }
