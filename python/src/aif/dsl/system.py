"""Declarative continuous Active Inference DSL compiling to ``ContinuousModel``.

Separates **shared World/Mind physics** (``ContinuousSystem``) from **precision/prior
regimes** (``Regime``) and **counterfactual perturbations** (``Intervention``), while
making Markov-blanket channel gating (``gate=...``), exogenous signal streams, and
decentralized action restriction matrices (``controlled_by=...``) first-class concepts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.adapters.continuous import ContinuousModel
from aif.core.layout import StateLayout
from aif.dsl.signals import Signal, as_signal
from aif.dsl.topology import LogPrec, Population, RoleSpec, resolve_vector, xp_for
from aif.solvers.adem import ADEMOptions

ValueOrPrec = float | int | LogPrec | RoleSpec | ArrayLike
StateScope = Literal["shared", "process", "model"]

_DEFAULT_ACTION_PRIOR_PREC = LogPrec(-3.0)
_DEFAULT_PROCESS_PREC = LogPrec(16.0)
_DEFAULT_STATE_PREC = LogPrec(2.0)
_DEFAULT_PRIOR_PREC = LogPrec(-2.0)
_DEFAULT_SENSORY_PREC = LogPrec(2.0)


def _normalize_shape(shape: tuple[int, ...] | int) -> tuple[int, ...]:
    if isinstance(shape, int):
        return () if shape == 1 else (shape,)
    return tuple(int(d) for d in shape)


def _shape_size(shape: tuple[int, ...]) -> int:
    return int(np.prod(shape)) if shape else 1


def _coerce_array(val: Any, shape: tuple[int, ...], xp: Any) -> Any:
    if isinstance(val, (int, float, np.floating, np.integer)):
        if not shape:
            return xp.asarray(float(val), dtype=xp.float64)
        return xp.full(shape, float(val), dtype=xp.float64)
    arr = xp.asarray(val, dtype=xp.float64)
    if shape and arr.shape == ():
        return xp.full(shape, arr, dtype=xp.float64)
    return arr


def _merge_params(base: Any, overrides: Any) -> Any:
    if overrides is None:
        return base
    if isinstance(overrides, Mapping):
        if base is None:
            return dict(overrides)
        if is_dataclass(base):
            return replace(base, **overrides)
        if isinstance(base, dict):
            merged = dict(base)
            merged.update(overrides)
            return merged
        raise TypeError(f"Cannot apply dict overrides to params of type {type(base).__name__}.")
    return overrides


@dataclass(frozen=True)
class EvalContext:
    """Evaluation context passed to DSL dynamics and observation callables (NumPy & JAX safe)."""

    x: dict[str, Any]
    v: dict[str, Any]
    a: dict[str, Any]
    params: Any
    t: float
    xp: Any
    derived: dict[str, Any] = field(default_factory=dict)

    @property
    def b(self) -> dict[str, Any]:
        """Alias for ``v`` (beliefs in ``M`` or exogenous causes in ``G``)."""
        return self.v


@dataclass(frozen=True)
class StateSpec:
    name: str
    shape: tuple[int, ...]
    scope: StateScope
    initial: ValueOrPrec
    process_dynamics: Callable[[EvalContext], Any] | float | None
    model_dynamics: Callable[[EvalContext], Any] | float | None
    state_precision: ValueOrPrec
    description: str = ""


@dataclass(frozen=True)
class BeliefSpec:
    name: str
    shape: tuple[int, ...]
    initial: ValueOrPrec
    prior: Signal | ValueOrPrec
    prior_precision: ValueOrPrec
    description: str = ""


@dataclass(frozen=True)
class ActionSpec:
    name: str
    shape: tuple[int, ...]
    initial: ValueOrPrec
    description: str = ""


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    shape: tuple[int, ...]
    observe: Callable[[EvalContext], Any] | float
    expect: Callable[[EvalContext], Any] | float
    sensory_precision: ValueOrPrec
    action_precision: ValueOrPrec | None
    controlled_by: str | Mapping[str, ArrayLike] | None
    gate: str | tuple[str | None, str | None] | None
    gate_clip: tuple[float, float] | None
    description: str = ""


@dataclass(frozen=True)
class Regime:
    """Strict shared-physics regime profile: varies only precisions, priors, and shared parameters."""

    name: str
    description: str = ""
    sensory_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    action_precisions: Mapping[str, ValueOrPrec | None] = field(default_factory=dict)
    prior_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    state_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    cause_priors: Mapping[str, Signal | ValueOrPrec] = field(default_factory=dict)
    initial_beliefs: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    initial_states: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    exogenous_overrides: Mapping[str, Signal | float] = field(default_factory=dict)
    params: Any = None


@dataclass(frozen=True)
class Intervention:
    """Counterfactual perturbation layered on top of a ``Regime`` (shocks, therapy, boundary side)."""

    name: str = "intervention"
    description: str = ""
    sensory_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    action_precisions: Mapping[str, ValueOrPrec | None] = field(default_factory=dict)
    prior_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    state_precisions: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    cause_priors: Mapping[str, Signal | ValueOrPrec] = field(default_factory=dict)
    initial_beliefs: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    initial_states: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    initial_process_states: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    initial_model_states: Mapping[str, ValueOrPrec] = field(default_factory=dict)
    exogenous_overrides: Mapping[str, Signal | float] = field(default_factory=dict)
    params: Any = None
    world_params: Any = None


def _eval_expr(expr: Callable[[EvalContext], Any] | float, ctx: EvalContext, shape: tuple[int, ...]) -> Any:
    raw = expr(ctx) if callable(expr) else expr
    return _coerce_array(raw, shape, ctx.xp)


def _apply_gate(
    val: Any,
    gate_state: str | None,
    ctx: EvalContext,
    gate_clip: tuple[float, float] | None,
) -> Any:
    if gate_state is None:
        return val
    g = ctx.x[gate_state]
    if gate_clip is not None:
        g = ctx.xp.clip(g, gate_clip[0], gate_clip[1])
    return g * val


class ContinuousSystem:
    """Declarative continuous Active Inference system builder.

    Compiles high-level declarations of exogenous signals, latent states, beliefs,
    actions, membrane-gated observation channels, and shared-physics regimes directly
    into an executable ``ContinuousModel``.
    """

    def __init__(
        self,
        name: str,
        *,
        population: Population | None = None,
        params: Any = None,
        options: ADEMOptions | None = None,
        action_prior_precision: float | LogPrec = _DEFAULT_ACTION_PRIOR_PREC,
        process_obs_precision: float | LogPrec = _DEFAULT_PROCESS_PREC,
        process_state_precision: float | LogPrec = _DEFAULT_PROCESS_PREC,
        process_cause_precision: float | LogPrec = _DEFAULT_PROCESS_PREC,
        use_restriction_matrix: bool = True,
        order: Literal["C", "F"] = "C",
    ) -> None:
        self.name = name
        self.population = population
        self.params = params
        self.options = options if options is not None else ADEMOptions(d=1, n=2, s=1.0)
        self.action_prior_precision = (
            action_prior_precision.to_precision()
            if isinstance(action_prior_precision, LogPrec)
            else float(action_prior_precision)
        )
        self.process_obs_precision = (
            process_obs_precision.to_precision()
            if isinstance(process_obs_precision, LogPrec)
            else float(process_obs_precision)
        )
        self.process_state_precision = (
            process_state_precision.to_precision()
            if isinstance(process_state_precision, LogPrec)
            else float(process_state_precision)
        )
        self.process_cause_precision = (
            process_cause_precision.to_precision()
            if isinstance(process_cause_precision, LogPrec)
            else float(process_cause_precision)
        )
        self.use_restriction_matrix = bool(use_restriction_matrix)
        self.order: Literal["C", "F"] = order

        self._exogenous: dict[str, Signal] = {}
        self._states: dict[str, StateSpec] = {}
        self._beliefs: dict[str, BeliefSpec] = {}
        self._actions: dict[str, ActionSpec] = {}
        self._channels: dict[str, ChannelSpec] = {}
        self._regimes: dict[str, Regime] = {}
        self._process_derivers: list[Callable[[EvalContext], Mapping[str, Any]]] = []
        self._model_derivers: list[Callable[[EvalContext], Mapping[str, Any]]] = []

    def exogenous(self, name: str, signal: Signal | float = 0.0) -> ContinuousSystem:
        """Register a named scalar exogenous world stream compiled into ``DEM.C``."""
        self._exogenous[name] = as_signal(signal)
        return self

    def derive_process(self, fn: Callable[[EvalContext], Mapping[str, Any]]) -> ContinuousSystem:
        """Register a shared world-side helper evaluated once per ``observe`` / ``f_proc`` call."""
        self._process_derivers.append(fn)
        return self

    def derive_model(self, fn: Callable[[EvalContext], Mapping[str, Any]]) -> ContinuousSystem:
        """Register a shared mind-side helper evaluated once per ``expect`` / ``f_mod`` call."""
        self._model_derivers.append(fn)
        return self

    def state(
        self,
        name: str,
        *,
        shape: tuple[int, ...] | int = 1,
        scope: StateScope = "shared",
        initial: ValueOrPrec = 0.0,
        process_dynamics: Callable[[EvalContext], Any] | float | None = 0.0,
        model_dynamics: Callable[[EvalContext], Any] | float | None = None,
        state_precision: ValueOrPrec = _DEFAULT_STATE_PREC,
        description: str = "",
    ) -> ContinuousSystem:
        """Declare a continuous hidden state in the world (``G``), mind (``M``), or both."""
        m_dyn = process_dynamics if (model_dynamics is None and scope == "shared") else model_dynamics
        self._states[name] = StateSpec(
            name=name,
            shape=_normalize_shape(shape),
            scope=scope,
            initial=initial,
            process_dynamics=process_dynamics,
            model_dynamics=m_dyn,
            state_precision=state_precision,
            description=description,
        )
        return self

    def belief(
        self,
        name: str,
        *,
        shape: tuple[int, ...] | int = 1,
        initial: ValueOrPrec = 0.0,
        prior: Signal | ValueOrPrec = 0.0,
        prior_precision: ValueOrPrec = _DEFAULT_PRIOR_PREC,
        description: str = "",
    ) -> ContinuousSystem:
        """Declare a latent cause belief inferred by the generative model ``M``."""
        self._beliefs[name] = BeliefSpec(
            name=name,
            shape=_normalize_shape(shape),
            initial=initial,
            prior=prior,
            prior_precision=prior_precision,
            description=description,
        )
        return self

    def action(
        self,
        name: str,
        *,
        shape: tuple[int, ...] | int = 1,
        initial: ValueOrPrec = 0.0,
        description: str = "",
    ) -> ContinuousSystem:
        """Declare a continuous motor/social action driven by free-energy minimization."""
        self._actions[name] = ActionSpec(
            name=name,
            shape=_normalize_shape(shape),
            initial=initial,
            description=description,
        )
        return self

    def channel(
        self,
        name: str,
        *,
        shape: tuple[int, ...] | int = 1,
        observe: Callable[[EvalContext], Any] | float,
        expect: Callable[[EvalContext], Any] | float,
        sensory_precision: ValueOrPrec = _DEFAULT_SENSORY_PREC,
        controlled_by: str | Mapping[str, ArrayLike] | None = None,
        action_precision: ValueOrPrec | None = None,
        gate: str | tuple[str | None, str | None] | None = None,
        gate_clip: tuple[float, float] | None = (0.0, 1.2),
        description: str = "",
    ) -> ContinuousSystem:
        """Declare an observation channel (optionally membrane-gated and action-controlled)."""
        self._channels[name] = ChannelSpec(
            name=name,
            shape=_normalize_shape(shape),
            observe=observe,
            expect=expect,
            sensory_precision=sensory_precision,
            action_precision=action_precision,
            controlled_by=controlled_by,
            gate=gate,
            gate_clip=gate_clip,
            description=description,
        )
        return self

    def regime(self, regime: Regime) -> ContinuousSystem:
        """Register a named shared-physics regime on this system."""
        self._regimes[regime.name] = regime
        return self

    @property
    def regimes(self) -> dict[str, Regime]:
        return dict(self._regimes)

    def _resolve_gate(self, gate: str | tuple[str | None, str | None] | None) -> tuple[str | None, str | None]:
        if gate is None:
            return None, None
        if isinstance(gate, str):
            return gate, gate
        return gate[0], gate[1]

    def _build_process_ctx(
        self, x: dict[str, Any], v: dict[str, Any], a: dict[str, Any], P: Any, t: float
    ) -> EvalContext:
        sample_vals = [*x.values(), *v.values(), *a.values()]
        xp = xp_for(*sample_vals)
        derived: dict[str, Any] = {}
        ctx = EvalContext(x=x, v=v, a=a, params=P, t=t, xp=xp, derived=derived)
        for fn in self._process_derivers:
            derived.update(fn(ctx))
        return ctx

    def _build_model_ctx(self, x: dict[str, Any], b: dict[str, Any], P: Any, t: float) -> EvalContext:
        sample_vals = [*x.values(), *b.values()]
        xp = xp_for(*sample_vals)
        derived: dict[str, Any] = {}
        ctx = EvalContext(x=x, v=b, a={}, params=P, t=t, xp=xp, derived=derived)
        for fn in self._model_derivers:
            derived.update(fn(ctx))
        return ctx

    def _make_shared_callables(
        self,
        proc_states: list[StateSpec],
        mod_states: list[StateSpec],
        channels: list[ChannelSpec],
    ) -> tuple[
        Callable[..., dict[str, Any]],
        Callable[..., dict[str, Any]],
        Callable[..., dict[str, Any]] | None,
        Callable[..., dict[str, Any]] | None,
    ]:
        # Build reusable closures bound to the system's physics (identical across all regimes!)
        def observe(x: dict[str, Any], v: dict[str, Any], a: dict[str, Any], P: Any, t: float) -> dict[str, Any]:
            ctx = self._build_process_ctx(x, v, a, P, t)
            out: dict[str, Any] = {}
            for ch in channels:
                val = _eval_expr(ch.observe, ctx, ch.shape)
                g_proc, _ = self._resolve_gate(ch.gate)
                out[ch.name] = _apply_gate(val, g_proc, ctx, ch.gate_clip)
            return out

        def expect(x: dict[str, Any], b: dict[str, Any], P: Any, t: float) -> dict[str, Any]:
            ctx = self._build_model_ctx(x, b, P, t)
            out: dict[str, Any] = {}
            for ch in channels:
                val = _eval_expr(ch.expect, ctx, ch.shape)
                _, g_mod = self._resolve_gate(ch.gate)
                out[ch.name] = _apply_gate(val, g_mod, ctx, None)
            return out

        f_proc: Callable[..., dict[str, Any]] | None = None
        if proc_states:

            def _f_proc(x: dict[str, Any], v: dict[str, Any], a: dict[str, Any], P: Any, t: float) -> dict[str, Any]:
                ctx = self._build_process_ctx(x, v, a, P, t)
                return {
                    st.name: _eval_expr(st.process_dynamics if st.process_dynamics is not None else 0.0, ctx, st.shape)
                    for st in proc_states
                }

            f_proc = _f_proc

        f_mod: Callable[..., dict[str, Any]] | None = None
        if mod_states:

            def _f_mod(x: dict[str, Any], b: dict[str, Any], P: Any, t: float) -> dict[str, Any]:
                ctx = self._build_model_ctx(x, b, P, t)
                return {
                    st.name: _eval_expr(st.model_dynamics if st.model_dynamics is not None else 0.0, ctx, st.shape)
                    for st in mod_states
                }

            f_mod = _f_mod

        return observe, expect, f_proc, f_mod

    def compile(
        self,
        regime: str | Regime | None = None,
        *,
        intervention: Intervention | None = None,
        timesteps: int = 48,
        options: ADEMOptions | None = None,
        name: str | None = None,
    ) -> ContinuousModel:
        """Compile this declarative system + regime + intervention into a ``ContinuousModel``."""
        if not self._channels:
            raise ValueError(f"ContinuousSystem '{self.name}' has no observation channels declared.")
        if not self._beliefs:
            raise ValueError(f"ContinuousSystem '{self.name}' has no beliefs declared.")

        reg_obj: Regime | None
        if isinstance(regime, str):
            if regime not in self._regimes:
                raise KeyError(f"Unknown regime {regime!r}. Registered: {list(self._regimes)}.")
            reg_obj = self._regimes[regime]
        else:
            reg_obj = regime

        T = int(timesteps)
        pop = self.population

        proc_states = [s for s in self._states.values() if s.scope in ("shared", "process")]
        mod_states = [s for s in self._states.values() if s.scope in ("shared", "model")]
        beliefs = list(self._beliefs.values())
        actions = list(self._actions.values())
        channels = list(self._channels.values())

        obs_layout = StateLayout.from_shapes({c.name: c.shape for c in channels}, order=self.order)
        bel_layout = StateLayout.from_shapes({b.name: b.shape for b in beliefs}, order=self.order)
        act_layout = StateLayout.from_shapes({a.name: a.shape for a in actions}, order=self.order)
        px_layout = StateLayout.from_shapes({s.name: s.shape for s in proc_states}, order=self.order)
        mx_layout = StateLayout.from_shapes({s.name: s.shape for s in mod_states}, order=self.order)
        ex_names = list(self._exogenous) if self._exogenous else ["_zero"]
        ex_layout = StateLayout.from_shapes({k: (1,) for k in ex_names}, order=self.order)

        # Shared callables (cached per system structure so regimes share identical function objects!)
        cache_key = (
            tuple(s.name for s in proc_states),
            tuple(s.name for s in mod_states),
            tuple(c.name for c in channels),
        )
        if not hasattr(self, "_cached_callables") or self._cached_callables[0] != cache_key:
            self._cached_callables = (cache_key, self._make_shared_callables(proc_states, mod_states, channels))
        observe, expect, f_proc, f_mod = self._cached_callables[1]

        # Resolve parameters (regime applies identically to both G and M; only world_params splits G)
        shared_p = _merge_params(self.params, reg_obj.params if reg_obj else None)
        shared_p = _merge_params(shared_p, intervention.params if intervention else None)
        proc_p = _merge_params(shared_p, intervention.world_params if intervention else None)
        mod_p = shared_p

        # Helper for layered overrides: system default -> regime -> intervention
        def _layered(
            default_val: Any,
            reg_map: Mapping[str, Any] | None,
            int_map: Mapping[str, Any] | None,
            key: str,
        ) -> Any:
            val = default_val
            if reg_map is not None and key in reg_map:
                val = reg_map[key]
            if int_map is not None and key in int_map:
                val = int_map[key]
            return val

        # Exogenous streams C
        if self._exogenous:
            c_rows = []
            for ex_name, base_sig in self._exogenous.items():
                sig_spec = _layered(
                    base_sig,
                    reg_obj.exogenous_overrides if reg_obj else None,
                    intervention.exogenous_overrides if intervention else None,
                    ex_name,
                )
                c_rows.append(as_signal(sig_spec).evaluate(T))
            C = np.vstack(c_rows)
        else:
            C = np.zeros((1, T), dtype=np.float64)

        # Sensory & action precisions
        sens_dict: dict[str, NDArray[np.float64]] = {}
        act_prec_dict: dict[str, NDArray[np.float64]] = {}
        for ch in channels:
            sz = _shape_size(ch.shape)
            sp = _layered(
                ch.sensory_precision,
                reg_obj.sensory_precisions if reg_obj else None,
                intervention.sensory_precisions if intervention else None,
                ch.name,
            )
            sens_dict[ch.name] = resolve_vector(sp, sz, population=pop).reshape(ch.shape)

            ap = _layered(
                ch.action_precision,
                reg_obj.action_precisions if reg_obj else None,
                intervention.action_precisions if intervention else None,
                ch.name,
            )
            act_prec_dict[ch.name] = resolve_vector(ap, sz, population=pop, default=0.0).reshape(ch.shape)

        sensory_prec = np.diag(obs_layout.pack(sens_dict))
        action_prec = np.diag(obs_layout.pack(act_prec_dict))

        # State transition precisions (M(1).W)
        if mod_states:
            st_prec_dict = {}
            for st in mod_states:
                sz = _shape_size(st.shape)
                wp = _layered(
                    st.state_precision,
                    reg_obj.state_precisions if reg_obj else None,
                    intervention.state_precisions if intervention else None,
                    st.name,
                )
                st_prec_dict[st.name] = resolve_vector(wp, sz, population=pop).reshape(st.shape)
            state_prec: Any = np.diag(mx_layout.pack(st_prec_dict))
        else:
            state_prec = float(np.exp(1.0))

        # Belief prior precisions (M(2).V) & time-varying cause priors (DEM.U)
        pr_prec_dict: dict[str, NDArray[np.float64]] = {}
        u_blocks: list[NDArray[np.float64]] = []
        for bel in beliefs:
            sz = _shape_size(bel.shape)
            pp = _layered(
                bel.prior_precision,
                reg_obj.prior_precisions if reg_obj else None,
                intervention.prior_precisions if intervention else None,
                bel.name,
            )
            pr_prec_dict[bel.name] = resolve_vector(pp, sz, population=pop).reshape(bel.shape)

            u_spec = _layered(
                bel.prior,
                reg_obj.cause_priors if reg_obj else None,
                intervention.cause_priors if intervention else None,
                bel.name,
            )
            if isinstance(u_spec, Signal):
                sig_vals = u_spec.evaluate(T)  # (T,)
                u_blocks.append(np.tile(sig_vals.reshape(1, T), (sz, 1)))
            else:
                vec = resolve_vector(u_spec, sz, population=pop)
                u_blocks.append(np.tile(vec.reshape(sz, 1), (1, T)))

        prior_prec = np.diag(bel_layout.pack(pr_prec_dict))
        U = np.vstack(u_blocks)

        # Initial conditions
        init_px: dict[str, NDArray[np.float64]] = {}
        for st in proc_states:
            sz = _shape_size(st.shape)
            val = _layered(
                st.initial,
                reg_obj.initial_states if reg_obj else None,
                intervention.initial_states if intervention else None,
                st.name,
            )
            if intervention is not None and st.name in intervention.initial_process_states:
                val = intervention.initial_process_states[st.name]
            init_px[st.name] = resolve_vector(val, sz, population=pop).reshape(st.shape)

        init_mx: dict[str, NDArray[np.float64]] = {}
        for st in mod_states:
            sz = _shape_size(st.shape)
            val = _layered(
                st.initial,
                reg_obj.initial_states if reg_obj else None,
                intervention.initial_states if intervention else None,
                st.name,
            )
            if intervention is not None and st.name in intervention.initial_model_states:
                val = intervention.initial_model_states[st.name]
            init_mx[st.name] = resolve_vector(val, sz, population=pop).reshape(st.shape)

        init_bel: dict[str, NDArray[np.float64]] = {}
        for bel in beliefs:
            sz = _shape_size(bel.shape)
            val = _layered(
                bel.initial,
                reg_obj.initial_beliefs if reg_obj else None,
                intervention.initial_beliefs if intervention else None,
                bel.name,
            )
            init_bel[bel.name] = resolve_vector(val, sz, population=pop).reshape(bel.shape)

        init_act: dict[str, NDArray[np.float64]] = {
            a.name: resolve_vector(a.initial, _shape_size(a.shape), population=pop).reshape(a.shape) for a in actions
        }

        # Automatically build decentralized action restriction matrix R from controlled_by declarations
        R_mat: NDArray[np.float64] | None = None
        if self.use_restriction_matrix and actions:
            blocks: dict[tuple[str, str], NDArray[np.float64]] = {}
            for ch in channels:
                if ch.controlled_by is None:
                    continue
                if isinstance(ch.controlled_by, str):
                    act_name = ch.controlled_by
                    if act_name not in self._actions:
                        raise KeyError(
                            f"Channel '{ch.name}' references unknown action '{act_name}'. "
                            f"Declared actions: {list(self._actions)}."
                        )
                    ch_sz = _shape_size(ch.shape)
                    act_sz = _shape_size(self._actions[act_name].shape)
                    if ch_sz == act_sz:
                        blocks[(ch.name, act_name)] = np.eye(ch_sz, dtype=np.float64)
                    else:
                        blocks[(ch.name, act_name)] = np.ones((ch_sz, act_sz), dtype=np.float64)
                else:
                    for act_name, mat in ch.controlled_by.items():
                        blocks[(ch.name, act_name)] = np.asarray(mat, dtype=np.float64)
            if blocks:
                R_mat = obs_layout.build_restriction(act_layout, blocks)

        model_name = name
        if model_name is None:
            parts = [self.name]
            if reg_obj is not None:
                parts.append(reg_obj.name)
            if intervention is not None:
                parts.append(intervention.name)
            model_name = ":".join(parts)

        return ContinuousModel(
            name=model_name,
            timesteps=T,
            observations=obs_layout,
            process_states=px_layout if proc_states else None,
            model_states=mx_layout if mod_states else None,
            beliefs=bel_layout,
            actions=act_layout,
            exogenous_causes=ex_layout,
            observe=observe,
            expect=expect,
            process_dynamics=f_proc,
            model_dynamics=f_mod,
            process_params=proc_p,
            model_params=mod_p,
            initial_process_states=init_px if proc_states else None,
            initial_model_states=init_mx if mod_states else None,
            initial_beliefs=init_bel,
            initial_actions=init_act,
            exogenous_input=C,
            cause_priors=U,
            sensory_precision=sensory_prec,
            state_precision=state_prec,
            prior_precision=prior_prec,
            process_obs_precision=self.process_obs_precision,
            process_state_precision=self.process_state_precision,
            process_cause_precision=self.process_cause_precision,
            action_precision=action_prec,
            action_prior_precision=self.action_prior_precision,
            restriction_matrix=R_mat,
            options=options if options is not None else self.options,
            vectorized=False,
        )

    def describe(self) -> dict[str, Any]:
        """Return a structured JSON-serializable anatomy of this declarative Active Inference system."""
        return {
            "name": self.name,
            "population": self.population.describe() if self.population is not None else None,
            "exogenous": {k: sig.describe() for k, sig in self._exogenous.items()},
            "states": [
                {
                    "name": s.name,
                    "shape": list(s.shape),
                    "scope": s.scope,
                    "description": s.description,
                }
                for s in self._states.values()
            ],
            "beliefs": [
                {
                    "name": b.name,
                    "shape": list(b.shape),
                    "description": b.description,
                }
                for b in self._beliefs.values()
            ],
            "actions": [
                {
                    "name": a.name,
                    "shape": list(a.shape),
                    "description": a.description,
                }
                for a in self._actions.values()
            ],
            "channels": [
                {
                    "name": c.name,
                    "shape": list(c.shape),
                    "gate": c.gate if not isinstance(c.gate, tuple) else list(c.gate),
                    "controlledBy": (
                        c.controlled_by
                        if isinstance(c.controlled_by, str) or c.controlled_by is None
                        else list(c.controlled_by.keys())
                    ),
                    "description": c.description,
                }
                for c in self._channels.values()
            ],
            "regimes": [
                {"name": r.name, "description": r.description}
                for r in self._regimes.values()
            ],
        }
