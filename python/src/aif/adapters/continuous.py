"""Ergonomic adapter for continuous active inference models backed by ``solve_adem``."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.core.layout import StateLayout
from aif.core.types import FreeEnergyTrace, SimulationResult
from aif.math.diff import DiffKind
from aif.solvers.adem import (
    ADEMOptions,
    ADEMProblem,
    ADEMResult,
    ModelLevel,
    ProcessLevel,
    solve_adem,
)


def _as_layout(spec: StateLayout | Mapping[str, tuple[int, ...] | int] | None) -> StateLayout:
    if spec is None:
        return StateLayout.empty()
    if isinstance(spec, StateLayout):
        return spec
    return StateLayout.from_shapes(spec)


def _array_namespace(*values: Any) -> Any:
    for v in values:
        if type(v).__module__.startswith("jax"):
            import jax.numpy as jnp

            return jnp
    return np


def _pack_initial(layout: StateLayout, init: Mapping[str, Any] | ArrayLike | None) -> NDArray[np.float64]:
    if layout.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if init is None:
        return layout.defaults()
    if isinstance(init, Mapping):
        return np.asarray(layout.pack(init), dtype=np.float64)
    arr = np.asarray(init, dtype=np.float64).reshape(-1, order=layout.order)
    if arr.size != layout.size:
        raise ValueError(f"Initial vector size {arr.size} does not match layout size {layout.size}.")
    return arr


@dataclass
class ContinuousModel:
    """Declarative continuous active inference specification ("World" vs. "Mind").

    By default (``vectorized=False``), user callables receive and return named dicts
    according to their ``StateLayout``s and receive explicit normalized time ``t``:
    - ``observe(x, v, a, P, t) -> dict[str, Array]``
    - ``expect(x, v, P, t) -> dict[str, Array]``
    - ``process_dynamics(x, v, a, P, t) -> dict[str, Array]`` (optional)
    - ``model_dynamics(x, v, P, t) -> dict[str, Array]`` (optional)

    When ``vectorized=True``, callables operate directly on flat 1D arrays (maximum speed
    for high-dimensional models) while outputs are still unpacked into named dicts.
    """

    timesteps: int
    observations: StateLayout | Mapping[str, tuple[int, ...] | int]
    beliefs: StateLayout | Mapping[str, tuple[int, ...] | int]
    actions: StateLayout | Mapping[str, tuple[int, ...] | int]
    observe: Callable[..., Any]
    expect: Callable[..., Any]
    process_dynamics: Callable[..., Any] | None = None
    model_dynamics: Callable[..., Any] | None = None
    process_states: StateLayout | Mapping[str, tuple[int, ...] | int] | None = None
    model_states: StateLayout | Mapping[str, tuple[int, ...] | int] | None = None
    exogenous_causes: StateLayout | Mapping[str, tuple[int, ...] | int] | None = None
    # Parameters & initial conditions
    process_params: Any = None
    model_params: Any = None
    model_param_cov: ArrayLike | float | None = None
    initial_observations: Mapping[str, Any] | ArrayLike | None = None
    initial_expected_observations: Mapping[str, Any] | ArrayLike | None = None
    initial_beliefs: Mapping[str, Any] | ArrayLike | None = None
    initial_actions: Mapping[str, Any] | ArrayLike | None = None
    initial_process_states: Mapping[str, Any] | ArrayLike | None = None
    initial_model_states: Mapping[str, Any] | ArrayLike | None = None
    # Time-varying priors / exogenous causes
    cause_priors: ArrayLike | None = None  # U: (nv, T) or (nv,) broadcast across T
    exogenous_input: ArrayLike | None = None  # C: (nc_G, T)
    # Precisions
    sensory_precision: ArrayLike | float = float(np.exp(3.0))  # M(1).V
    state_precision: ArrayLike | float = float(np.exp(1.0))  # M(1).W
    prior_precision: ArrayLike | float = float(np.exp(-2.0))  # M(2).V
    process_obs_precision: ArrayLike | float = float(np.exp(16.0))  # G(1).V
    process_state_precision: ArrayLike | float = float(np.exp(16.0))  # G(1).W
    process_cause_precision: ArrayLike | float = float(np.exp(16.0))  # G(2).V
    action_precision: ArrayLike | float = float(np.exp(2.0))  # G(1).U
    action_prior_precision: float = float(np.exp(-2.0))  # G(1).aP
    restriction_matrix: ArrayLike | None = None  # G(1).R: (ny, na) or None (unrestricted)
    # Solver & adapter options
    options: ADEMOptions = field(default_factory=ADEMOptions)
    vectorized: bool = False
    name: str = "continuous_model"
    # Optional analytical Jacobians (operating on flat vectors)
    process_gx: Callable[..., Any] | None = None
    process_gv: Callable[..., Any] | None = None
    process_ga: Callable[..., Any] | None = None
    process_fx: Callable[..., Any] | None = None
    process_fv: Callable[..., Any] | None = None
    process_fa: Callable[..., Any] | None = None
    model_gx: Callable[..., Any] | None = None
    model_gv: Callable[..., Any] | None = None
    model_gp: Callable[..., Any] | None = None
    model_fx: Callable[..., Any] | None = None
    model_fv: Callable[..., Any] | None = None
    model_fp: Callable[..., Any] | None = None

    @property
    def paradigm(self) -> Literal["continuous"]:
        return "continuous"

    def adapter(self) -> ContinuousAdapter:
        return ContinuousAdapter(self)

    def compile(self) -> ADEMProblem:
        return self.adapter().compile()

    def solve(
        self,
        *,
        diff: DiffKind = "finite_diff",
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> SimulationResult:
        return self.adapter().solve(diff=diff, seed=seed, rng=rng)


class ContinuousAdapter:
    """Compiles a ``ContinuousModel`` (or raw ``ADEMProblem``) to/from ``solve_adem``."""

    def __init__(
        self,
        model: ContinuousModel | None = None,
        *,
        problem: ADEMProblem | None = None,
        obs_layout: StateLayout | None = None,
        belief_layout: StateLayout | None = None,
        action_layout: StateLayout | None = None,
        process_state_layout: StateLayout | None = None,
        model_state_layout: StateLayout | None = None,
        name: str = "continuous_model",
    ) -> None:
        if model is None and problem is None:
            raise ValueError("ContinuousAdapter requires either `model` or `problem`.")
        self._model = model
        self._raw_problem = problem
        self._name = model.name if model is not None else name

        if model is not None:
            self.obs_layout = _as_layout(model.observations)
            self.belief_layout = _as_layout(model.beliefs)
            self.action_layout = _as_layout(model.actions)
            self.process_state_layout = _as_layout(model.process_states)
            self.model_state_layout = _as_layout(model.model_states)
            self.exog_layout = (
                _as_layout(model.exogenous_causes)
                if model.exogenous_causes is not None
                else StateLayout.from_names(["c"])
            )
        else:
            self.obs_layout = obs_layout or StateLayout.empty()
            self.belief_layout = belief_layout or StateLayout.empty()
            self.action_layout = action_layout or StateLayout.empty()
            self.process_state_layout = process_state_layout or StateLayout.empty()
            self.model_state_layout = model_state_layout or StateLayout.empty()
            self.exog_layout = StateLayout.empty()

    @classmethod
    def from_spm_spec(
        cls,
        problem: ADEMProblem,
        *,
        obs_layout: StateLayout | None = None,
        belief_layout: StateLayout | None = None,
        action_layout: StateLayout | None = None,
        process_state_layout: StateLayout | None = None,
        model_state_layout: StateLayout | None = None,
        name: str = "spm_adem_model",
    ) -> ContinuousAdapter:
        """Wrap a low-level ``ADEMProblem`` directly into the unified adapter interface."""
        return cls(
            problem=problem,
            obs_layout=obs_layout,
            belief_layout=belief_layout,
            action_layout=action_layout,
            process_state_layout=process_state_layout,
            model_state_layout=model_state_layout,
            name=name,
        )

    @property
    def paradigm(self) -> Literal["continuous"]:
        return "continuous"

    def compile(self) -> ADEMProblem:
        if self._raw_problem is not None:
            return self._raw_problem
        assert self._model is not None
        m = self._model

        obs_l = self.obs_layout
        bel_l = self.belief_layout
        act_l = self.action_layout
        px_l = self.process_state_layout
        mx_l = self.model_state_layout
        ex_l = self.exog_layout

        # Wrap named-dict user functions into flat-vector solver callables (JAX-compatible)
        if m.vectorized:
            g_proc = m.observe
            g_mod = m.expect
            f_proc = m.process_dynamics
            f_mod = m.model_dynamics
        else:

            def g_proc(x: Any, v: Any, a: Any, P: Any, t: float) -> Any:
                xp = _array_namespace(x, v, a)
                res = m.observe(px_l.unpack(x), ex_l.unpack(v), act_l.unpack(a), P, t)
                return obs_l.pack(res, xp=xp) if isinstance(res, Mapping) else res

            def g_mod(x: Any, v: Any, P: Any, t: float) -> Any:
                xp = _array_namespace(x, v)
                res = m.expect(mx_l.unpack(x), bel_l.unpack(v), P, t)
                return obs_l.pack(res, xp=xp) if isinstance(res, Mapping) else res

            if m.process_dynamics is not None:
                _pd = m.process_dynamics

                def f_proc(x: Any, v: Any, a: Any, P: Any, t: float) -> Any:
                    xp = _array_namespace(x, v, a)
                    res = _pd(px_l.unpack(x), ex_l.unpack(v), act_l.unpack(a), P, t)
                    return px_l.pack(res, xp=xp) if isinstance(res, Mapping) else res
            else:
                f_proc = None

            if m.model_dynamics is not None:
                _md = m.model_dynamics

                def f_mod(x: Any, v: Any, P: Any, t: float) -> Any:
                    xp = _array_namespace(x, v)
                    res = _md(mx_l.unpack(x), bel_l.unpack(v), P, t)
                    return mx_l.pack(res, xp=xp) if isinstance(res, Mapping) else res
            else:
                f_mod = None

        xG0 = _pack_initial(px_l, m.initial_process_states)
        xM0 = _pack_initial(mx_l, m.initial_model_states)
        vM0 = _pack_initial(bel_l, m.initial_beliefs)
        aG0 = _pack_initial(act_l, m.initial_actions)
        vG_top = ex_l.zeros()

        y_proc0 = (
            _pack_initial(obs_l, m.initial_observations)
            if m.initial_observations is not None
            else np.asarray(g_proc(xG0, vG_top, aG0, m.process_params, 0.0), dtype=np.float64).reshape(-1)
        )
        y_mod0 = (
            _pack_initial(obs_l, m.initial_expected_observations)
            if m.initial_expected_observations is not None
            else np.asarray(g_mod(xM0, vM0, m.model_params, 0.0), dtype=np.float64).reshape(-1)
        )

        # Validate restriction matrix upfront unless spm_compat_R=True
        R_mat: NDArray[np.float64] | None = None
        if m.restriction_matrix is not None:
            R_mat = np.asarray(m.restriction_matrix, dtype=np.float64)
            if R_mat.shape != (obs_l.size, act_l.size) and not m.options.spm_compat_R:
                raise ValueError(
                    f"restriction_matrix shape {R_mat.shape} does not match "
                    f"(observations={obs_l.size}, actions={act_l.size})."
                )

        N = int(m.timesteps)
        if m.exogenous_input is None:
            C = np.zeros((ex_l.size, N), dtype=np.float64)
        else:
            C = np.asarray(m.exogenous_input, dtype=np.float64)
            if C.ndim == 1:
                C = np.tile(C.reshape(-1, 1), (1, N))

        if m.cause_priors is None:
            U = np.zeros((bel_l.size, N), dtype=np.float64)
        else:
            U = np.asarray(m.cause_priors, dtype=np.float64)
            if U.ndim == 1:
                U = np.tile(U.reshape(-1, 1), (1, N))

        G = [
            ProcessLevel(
                g=g_proc,
                f=f_proc,
                x=xG0,
                v=y_proc0,
                V=m.process_obs_precision,
                W=m.process_state_precision,
                U=m.action_precision,
                R=R_mat,
                aP=m.action_prior_precision,
                pE=m.process_params,
                gx=m.process_gx,
                gv=m.process_gv,
                ga=m.process_ga,
                fx=m.process_fx,
                fv=m.process_fv,
                fa=m.process_fa,
            ),
            ProcessLevel(
                a=aG0,
                v=vG_top,
                V=m.process_cause_precision,
            ),
        ]
        M = [
            ModelLevel(
                g=g_mod,
                f=f_mod,
                x=xM0,
                v=y_mod0,
                V=m.sensory_precision,
                W=m.state_precision,
                pE=m.model_params,
                pC=m.model_param_cov,
                gx=m.model_gx,
                gv=m.model_gv,
                gp=m.model_gp,
                fx=m.model_fx,
                fv=m.model_fv,
                fp=m.model_fp,
            ),
            ModelLevel(
                v=vM0,
                V=m.prior_precision,
            ),
        ]
        return ADEMProblem(M=M, G=G, C=C, U=U, options=m.options)

    def _unpack_result(self, res: ADEMResult, elapsed: float) -> SimulationResult:
        n_steps = res.Y.shape[1]

        observations = (
            self.obs_layout.unpack_trajectory(res.pU.v[0])
            if self.obs_layout.size == res.pU.v[0].shape[0] and self.obs_layout.size > 0
            else {"y": res.pU.v[0]}
        )
        expected_obs = (
            self.obs_layout.unpack_trajectory(res.qU.v[0])
            if self.obs_layout.size == res.qU.v[0].shape[0] and self.obs_layout.size > 0
            else {"y": res.qU.v[0]}
        )
        beliefs = (
            self.belief_layout.unpack_trajectory(res.qU.v[1])
            if len(res.qU.v) > 1
            and self.belief_layout.size == res.qU.v[1].shape[0]
            and self.belief_layout.size > 0
            else {f"v{i}": arr for i, arr in enumerate(res.qU.v[1:], start=1)}
        )
        actions = (
            self.action_layout.unpack_trajectory(res.qU.a[1])
            if len(res.qU.a) > 1
            and self.action_layout.size == res.qU.a[1].shape[0]
            and self.action_layout.size > 0
            else {"a": res.qU.a[-1]}
        )

        metadata: dict[str, Any] = {
            "name": self._name,
            "elapsed_sec": elapsed,
            "expected_observations": expected_obs,
        }
        if res.pU.x and res.pU.x[0].shape[0] > 0:
            metadata["process_states"] = (
                self.process_state_layout.unpack_trajectory(res.pU.x[0])
                if self.process_state_layout.size == res.pU.x[0].shape[0]
                else {"x": res.pU.x[0]}
            )
        if res.qU.x and res.qU.x[0].shape[0] > 0:
            metadata["model_states"] = (
                self.model_state_layout.unpack_trajectory(res.qU.x[0])
                if self.model_state_layout.size == res.qU.x[0].shape[0]
                else {"x": res.qU.x[0]}
            )

        fe_trace = res.J if res.J is not None else np.full((n_steps,), float(res.F[-1]), dtype=np.float64)
        return SimulationResult(
            paradigm="continuous",
            timesteps=n_steps,
            observations=observations,
            beliefs=beliefs,
            actions=actions,
            free_energy=FreeEnergyTrace(
                variational=fe_trace,
                total=float(res.F[-1]),
            ),
            raw=res,
            metadata=metadata,
        )

    def solve(
        self,
        *,
        diff: DiffKind = "finite_diff",
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> SimulationResult:
        if rng is None and seed is not None:
            rng = np.random.default_rng(seed)
        prob = self.compile()
        t0 = time.perf_counter()
        res = solve_adem(prob, diff=diff, rng=rng)
        elapsed = time.perf_counter() - t0
        return self._unpack_result(res, elapsed)
