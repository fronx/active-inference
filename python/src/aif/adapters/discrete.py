"""Ergonomic adapter for discrete factorized POMDP models backed by ``solve_mdp_vb_x``."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.core.types import FreeEnergyTrace, MultiTrialResult, SimulationResult
from aif.solvers.mdp_vb_x import MDPOptions, MDPProblem, MDPResult, solve_mdp_vb_x


@dataclass(frozen=True)
class FactorSpec:
    """Named hidden state factor with state labels and controllable action labels."""

    name: str
    states: tuple[str, ...]
    actions: tuple[str, ...]

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    def state_index(self, state: str | int) -> int:
        if isinstance(state, (int, np.integer)):
            idx = int(state)
            if not (0 <= idx < self.n_states):
                raise IndexError(
                    f"State index {idx} out of range for factor {self.name!r} (0..{self.n_states - 1})."
                )
            return idx
        try:
            return self.states.index(state)
        except ValueError as exc:
            raise ValueError(
                f"Unknown state {state!r} for factor {self.name!r}; expected one of {self.states}."
            ) from exc

    def action_index(self, action: str | int) -> int:
        if isinstance(action, (int, np.integer)):
            idx = int(action)
            if not (0 <= idx < self.n_actions):
                raise IndexError(
                    f"Action index {idx} out of range for factor {self.name!r} (0..{self.n_actions - 1})."
                )
            return idx
        try:
            return self.actions.index(action)
        except ValueError as exc:
            raise ValueError(
                f"Unknown action {action!r} for factor {self.name!r}; expected one of {self.actions}."
            ) from exc


@dataclass(frozen=True)
class ModalitySpec:
    """Named sensory outcome modality with outcome labels."""

    name: str
    outcomes: tuple[str, ...]

    @property
    def n_outcomes(self) -> int:
        return len(self.outcomes)

    def outcome_index(self, outcome: str | int) -> int:
        if isinstance(outcome, (int, np.integer)):
            idx = int(outcome)
            if not (0 <= idx < self.n_outcomes):
                raise IndexError(
                    f"Outcome index {idx} out of range for modality {self.name!r} (0..{self.n_outcomes - 1})."
                )
            return idx
        try:
            return self.outcomes.index(outcome)
        except ValueError as exc:
            raise ValueError(
                f"Unknown outcome {outcome!r} for modality {self.name!r}; expected one of {self.outcomes}."
            ) from exc


class DiscreteModel:
    """Declarative builder for named factorized POMDPs (compiled to ``MDPProblem``)."""

    def __init__(
        self,
        *,
        name: str = "discrete_model",
        alpha: float = 512.0,
        beta: float = 1.0,
        zeta: float = 3.0,
        eta: float = 1.0,
        tau: float = 4.0,
        chi: float = 1.0 / 64.0,
        erp: float = 4.0,
        n_iter: int = 16,
    ) -> None:
        self.name = name
        self.alpha = alpha
        self.beta = beta
        self.zeta = zeta
        self.eta = eta
        self.tau = tau
        self.chi = chi
        self.erp = erp
        self.n_iter = n_iter

        self._factors: list[FactorSpec] = []
        self._factor_idx: dict[str, int] = {}
        self._modalities: list[ModalitySpec] = []
        self._modality_idx: dict[str, int] = {}

        self._A: dict[str, NDArray[np.float64]] = {}
        self._a: dict[str, NDArray[np.float64]] = {}
        self._B: dict[str, NDArray[np.float64]] = {}
        self._b: dict[str, NDArray[np.float64]] = {}
        self._C: dict[str, NDArray[np.float64]] = {}
        self._c: dict[str, NDArray[np.float64]] = {}
        self._D: dict[str, NDArray[np.float64]] = {}
        self._d: dict[str, NDArray[np.float64]] = {}
        self._E: NDArray[np.float64] | None = None
        self._e: NDArray[np.float64] | None = None

        self._V: NDArray[np.int64] | None = None
        self._U: NDArray[np.int64] | None = None
        self._T: int | None = None
        self._s: NDArray[np.int64] | None = None
        self._o: NDArray[np.int64] | None = None
        self._u: NDArray[np.int64] | None = None
        self._O: dict[str, NDArray[np.float64]] | None = None
        self._trial_overrides: list[dict[str, Any]] | None = None

    @property
    def paradigm(self) -> Literal["discrete"]:
        return "discrete"

    @property
    def factors(self) -> tuple[FactorSpec, ...]:
        return tuple(self._factors)

    @property
    def modalities(self) -> tuple[ModalitySpec, ...]:
        return tuple(self._modalities)

    def add_factor(
        self,
        name: str,
        states: Sequence[str],
        actions: Sequence[str] | None = None,
    ) -> DiscreteModel:
        if name in self._factor_idx:
            raise ValueError(f"Duplicate hidden state factor: {name!r}")
        act_tuple = tuple(actions) if actions is not None else ("stay",)
        self._factor_idx[name] = len(self._factors)
        self._factors.append(FactorSpec(name=name, states=tuple(states), actions=act_tuple))
        return self

    def add_modality(self, name: str, outcomes: Sequence[str]) -> DiscreteModel:
        if name in self._modality_idx:
            raise ValueError(f"Duplicate outcome modality: {name!r}")
        self._modality_idx[name] = len(self._modalities)
        self._modalities.append(ModalitySpec(name=name, outcomes=tuple(outcomes)))
        return self

    def set_likelihood(
        self,
        modality: str,
        A: ArrayLike,
        *,
        concentration: ArrayLike | None = None,
    ) -> DiscreteModel:
        spec = self._modalities[self._modality_idx[modality]]
        expected = (spec.n_outcomes, *(f.n_states for f in self._factors))
        arr = np.asarray(A, dtype=np.float64)
        if arr.shape != expected:
            raise ValueError(f"Likelihood A[{modality!r}] has shape {arr.shape}, expected {expected}.")
        self._A[modality] = arr.copy()
        if concentration is not None:
            a_arr = np.asarray(concentration, dtype=np.float64)
            if a_arr.shape != expected:
                raise ValueError(
                    f"Concentration a[{modality!r}] has shape {a_arr.shape}, expected {expected}."
                )
            self._a[modality] = a_arr.copy()
        return self

    def set_transition(
        self,
        factor: str,
        B: ArrayLike,
        *,
        concentration: ArrayLike | None = None,
    ) -> DiscreteModel:
        spec = self._factors[self._factor_idx[factor]]
        arr = np.asarray(B, dtype=np.float64)
        if arr.ndim == 2 and spec.n_actions == 1:
            arr = arr[:, :, None]
        expected = (spec.n_states, spec.n_states, spec.n_actions)
        if arr.shape != expected:
            raise ValueError(f"Transition B[{factor!r}] has shape {arr.shape}, expected {expected}.")
        self._B[factor] = arr.copy()
        if concentration is not None:
            b_arr = np.asarray(concentration, dtype=np.float64)
            if b_arr.ndim == 2 and spec.n_actions == 1:
                b_arr = b_arr[:, :, None]
            if b_arr.shape != expected:
                raise ValueError(f"Concentration b[{factor!r}] has shape {b_arr.shape}, expected {expected}.")
            self._b[factor] = b_arr.copy()
        return self

    def set_preferences(
        self,
        modality: str,
        C: ArrayLike,
        *,
        concentration: ArrayLike | None = None,
    ) -> DiscreteModel:
        spec = self._modalities[self._modality_idx[modality]]
        arr = np.asarray(C, dtype=np.float64)
        if arr.shape[0] != spec.n_outcomes:
            raise ValueError(f"Preferences C[{modality!r}] leading dim {arr.shape[0]} != {spec.n_outcomes}.")
        self._C[modality] = arr.copy()
        if concentration is not None:
            c_arr = np.asarray(concentration, dtype=np.float64)
            if c_arr.shape[0] != spec.n_outcomes:
                raise ValueError(
                    f"Concentration c[{modality!r}] leading dim {c_arr.shape[0]} != {spec.n_outcomes}."
                )
            self._c[modality] = c_arr.copy()
        return self

    def set_prior(
        self,
        factor: str,
        D: ArrayLike | None = None,
        *,
        concentration: ArrayLike | None = None,
    ) -> DiscreteModel:
        spec = self._factors[self._factor_idx[factor]]
        if D is not None:
            arr = np.asarray(D, dtype=np.float64).reshape(-1)
            if arr.size != spec.n_states:
                raise ValueError(f"Prior D[{factor!r}] has size {arr.size}, expected {spec.n_states}.")
            self._D[factor] = arr.copy()
        if concentration is not None:
            d_arr = np.asarray(concentration, dtype=np.float64).reshape(-1)
            if d_arr.size != spec.n_states:
                raise ValueError(
                    f"Concentration d[{factor!r}] has size {d_arr.size}, expected {spec.n_states}."
                )
            self._d[factor] = d_arr.copy()
        return self

    def set_policy_prior(
        self,
        E: ArrayLike | None = None,
        *,
        concentration: ArrayLike | None = None,
    ) -> DiscreteModel:
        if E is not None:
            self._E = np.asarray(E, dtype=np.float64).reshape(-1).copy()
        if concentration is not None:
            self._e = np.asarray(concentration, dtype=np.float64).reshape(-1).copy()
        return self

    def set_policies(
        self,
        policies: ArrayLike | Sequence[Mapping[str, Sequence[str | int]]],
        *,
        horizon: int | None = None,
    ) -> DiscreteModel:
        """Set sequential policies ``V`` either as a 0-based array ``(T-1, Np, Nf)`` or named dicts."""
        Nf = len(self._factors)
        if isinstance(policies, Sequence) and policies and isinstance(policies[0], Mapping):
            first = policies[0]
            first_seq = next(iter(first.values()))
            n_moves = len(first_seq)
            Np = len(policies)
            V = np.zeros((n_moves, Np, Nf), dtype=np.int64)
            for p_idx, pol in enumerate(policies):
                for f_idx, fspec in enumerate(self._factors):
                    if fspec.name in pol:
                        seq = pol[fspec.name]
                        if len(seq) != n_moves:
                            raise ValueError(
                                f"Policy {p_idx} factor {fspec.name!r} has length {len(seq)} != {n_moves}."
                            )
                        for mv, act in enumerate(seq):
                            V[mv, p_idx, f_idx] = fspec.action_index(act)
                    elif fspec.n_actions == 1:
                        V[:, p_idx, f_idx] = 0
                    else:
                        raise KeyError(
                            f"Policy {p_idx} missing action sequence for controllable factor {fspec.name!r}."
                        )
            self._V = V
        else:
            V_arr = np.asarray(policies, dtype=np.int64)
            if V_arr.ndim == 2:
                V_arr = V_arr[:, :, None]
            if V_arr.ndim != 3 or V_arr.shape[2] != Nf:
                raise ValueError(f"Policies V must have shape (T-1, Np, Nf={Nf}), got {V_arr.shape}.")
            self._V = V_arr.copy()

        self._U = None
        if horizon is not None:
            self._T = int(horizon)
        return self

    def set_all_policies(self, *, horizon: int) -> DiscreteModel:
        """Expand all combinations of actions across all factors for ``horizon - 1`` moves."""
        n_moves = int(horizon) - 1
        per_step = list(product(*(range(f.n_actions) for f in self._factors)))
        all_seqs = list(product(per_step, repeat=n_moves))
        V = np.zeros((n_moves, len(all_seqs), len(self._factors)), dtype=np.int64)
        for p_idx, seq in enumerate(all_seqs):
            for mv, act_tuple in enumerate(seq):
                V[mv, p_idx, :] = act_tuple
        self._V = V
        self._U = None
        self._T = int(horizon)
        return self

    def set_initial_state(self, state: Mapping[str, str | int] | ArrayLike) -> DiscreteModel:
        if isinstance(state, Mapping):
            vec = np.array([f.state_index(state[f.name]) for f in self._factors], dtype=np.int64)
        else:
            vec = np.asarray(state, dtype=np.int64).reshape(-1)
        self._s = vec
        return self

    def set_fixed_trajectory(
        self,
        *,
        states: ArrayLike | None = None,
        outcomes: ArrayLike | None = None,
        actions: ArrayLike | None = None,
    ) -> DiscreteModel:
        if states is not None:
            self._s = np.asarray(states, dtype=np.int64).copy()
        if outcomes is not None:
            self._o = np.asarray(outcomes, dtype=np.int64).copy()
        if actions is not None:
            self._u = np.asarray(actions, dtype=np.int64).copy()
        return self

    def set_probabilistic_observations(self, observations: Mapping[str, ArrayLike]) -> DiscreteModel:
        """Configure HMM-mode probabilistic observation likelihoods ``O``."""
        self._O = {m: np.asarray(observations[m], dtype=np.float64).copy() for m in observations}
        return self

    def with_trials(self, trials: Sequence[Mapping[str, Any]]) -> DiscreteModel:
        """Define a multi-trial sequence by specifying per-trial overrides (e.g., ``initial_state``)."""
        self._trial_overrides = [dict(tr) for tr in trials]
        return self

    def adapter(self) -> DiscreteAdapter:
        return DiscreteAdapter(self)

    def compile(self) -> MDPProblem | list[MDPProblem]:
        return self.adapter().compile()

    def solve(
        self,
        *,
        options: MDPOptions | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> SimulationResult | MultiTrialResult:
        return self.adapter().solve(options=options, seed=seed, rng=rng)


class DiscreteAdapter:
    """Compiles a ``DiscreteModel`` to ``MDPProblem``(s) and unpacks named ``SimulationResult``s."""

    def __init__(self, model: DiscreteModel) -> None:
        self._model = model

    @property
    def paradigm(self) -> Literal["discrete"]:
        return "discrete"

    def _compile_one(self, override: Mapping[str, Any] | None = None) -> MDPProblem:
        m = self._model
        ov = override or {}

        A_list = [m._A[mod.name].copy() for mod in m._modalities]
        B_list = [m._B[fac.name].copy() for fac in m._factors]

        C_list = [m._C[mod.name].copy() for mod in m._modalities] if m._C else None
        D_list = (
            [
                m._D[fac.name].copy() if fac.name in m._D else np.ones((fac.n_states,), dtype=np.float64)
                for fac in m._factors
            ]
            if m._D
            else None
        )

        a_list = [m._a[mod.name].copy() for mod in m._modalities] if m._a else None
        b_list = [m._b[fac.name].copy() for fac in m._factors] if m._b else None
        c_list = [m._c[mod.name].copy() for mod in m._modalities] if m._c else None
        d_list = [m._d[fac.name].copy() for fac in m._factors] if m._d else None
        O_list = [m._O[mod.name].copy() for mod in m._modalities] if m._O is not None else None

        s_val = m._s.copy() if m._s is not None else None
        if "initial_state" in ov:
            init_s = ov["initial_state"]
            if isinstance(init_s, Mapping):
                s_val = np.array([f.state_index(init_s[f.name]) for f in m._factors], dtype=np.int64)
            else:
                s_val = np.asarray(init_s, dtype=np.int64).copy()
        if "states" in ov:
            s_val = np.asarray(ov["states"], dtype=np.int64).copy()

        o_val = (
            np.asarray(ov["outcomes"], dtype=np.int64).copy()
            if "outcomes" in ov
            else (m._o.copy() if m._o is not None else None)
        )
        u_val = (
            np.asarray(ov["actions"], dtype=np.int64).copy()
            if "actions" in ov
            else (m._u.copy() if m._u is not None else None)
        )

        return MDPProblem(
            A=A_list,
            B=B_list,
            C=C_list,
            D=D_list,
            E=m._E.copy() if m._E is not None else None,
            V=m._V.copy() if m._V is not None else None,
            U=m._U.copy() if m._U is not None else None,
            T=m._T,
            a=a_list,
            b=b_list,
            c=c_list,
            d=d_list,
            e=m._e.copy() if m._e is not None else None,
            s=s_val,
            o=o_val,
            u=u_val,
            O=O_list,
            alpha=m.alpha,
            beta=m.beta,
            zeta=m.zeta,
            eta=m.eta,
            tau=m.tau,
            chi=m.chi,
            erp=m.erp,
            n_iter=m.n_iter,
        )

    def compile(self) -> MDPProblem | list[MDPProblem]:
        m = self._model
        if not m._factors or not m._modalities:
            raise ValueError("DiscreteModel must define at least one factor and one modality.")
        for mod in m._modalities:
            if mod.name not in m._A:
                raise ValueError(f"Missing likelihood A for modality {mod.name!r}.")
        for fac in m._factors:
            if fac.name not in m._B:
                raise ValueError(f"Missing transition B for factor {fac.name!r}.")

        if m._trial_overrides is not None:
            return [self._compile_one(ov) for ov in m._trial_overrides]
        return self._compile_one()

    def _unpack_one(self, res: MDPResult, elapsed: float) -> SimulationResult:
        m = self._model
        observations: dict[str, NDArray[Any]] = {}
        observation_labels: dict[str, list[str]] = {}
        for g, mod in enumerate(m._modalities):
            if res.o.size > 0:
                observations[mod.name] = res.o[g, :]
                observation_labels[mod.name] = [mod.outcomes[int(idx)] for idx in res.o[g, :]]
            else:
                observations[mod.name] = np.column_stack(res.O[g])

        beliefs = {fac.name: res.X[f] for f, fac in enumerate(m._factors)}
        actions: dict[str, NDArray[Any]] = {}
        action_labels: dict[str, list[str]] = {}
        true_states: dict[str, NDArray[np.int64]] = {}
        for f, fac in enumerate(m._factors):
            if res.u.size > 0:
                actions[fac.name] = res.u[f, :]
                action_labels[fac.name] = [fac.actions[int(idx)] for idx in res.u[f, :]]
            else:
                actions[fac.name] = np.zeros((0,), dtype=np.int64)
                action_labels[fac.name] = []
            if res.s.size > 0:
                true_states[fac.name] = res.s[f, :]

        metadata: dict[str, Any] = {
            "name": m.name,
            "elapsed_sec": elapsed,
            "observation_labels": observation_labels,
            "action_labels": action_labels,
            "true_states": true_states,
            "policy_posteriors": res.R,
            "action_probs": res.P,
            "precision": res.w,
            "dopamine": res.dn,
        }
        if res.d is not None:
            metadata["learned_d"] = {fac.name: res.d[f] for f, fac in enumerate(m._factors)}
        if res.a is not None:
            metadata["learned_a"] = {mod.name: res.a[g] for g, mod in enumerate(m._modalities)}
        if res.b is not None:
            metadata["learned_b"] = {fac.name: res.b[f] for f, fac in enumerate(m._factors)}

        return SimulationResult(
            paradigm="discrete",
            timesteps=res.T,
            observations=observations,
            beliefs=beliefs,
            actions=actions,
            free_energy=FreeEnergyTrace(
                variational=res.H,
                total=float(np.sum(res.H)),
                expected_by_policy=res.G,
                variational_by_policy=res.F,
            ),
            raw=res,
            metadata=metadata,
        )

    def solve(
        self,
        *,
        options: MDPOptions | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> SimulationResult | MultiTrialResult:
        if rng is None and seed is not None:
            rng = np.random.default_rng(seed)
        compiled = self.compile()
        t0 = time.perf_counter()
        raw_out = solve_mdp_vb_x(compiled, options=options, rng=rng)
        elapsed = time.perf_counter() - t0
        if isinstance(raw_out, list):
            return MultiTrialResult(
                trials=[self._unpack_one(r, elapsed / max(len(raw_out), 1)) for r in raw_out]
            )
        return self._unpack_one(raw_out, elapsed)
