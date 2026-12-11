"""Differentiation backends for continuous active inference (finite-diff, analytical, JAX)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

VectorFn = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@runtime_checkable
class DiffBackend(Protocol):
    """Computes Jacobians and mixed second derivatives of flat-vector functions."""

    def jacobian(
        self,
        fn: VectorFn,
        x: NDArray[np.float64],
        *,
        f0: NDArray[np.float64] | None = None,
        basis: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(df/dx, f(x))`` (or ``df/dy`` where ``dx = basis @ dy``)."""
        ...

    def mixed_second_derivative(
        self,
        fn_xy: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        y_basis: NDArray[np.float64] | None = None,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """Return ``([d/dy_k (df/dx) for k], df/dx)`` for bilinear parameter-state terms."""
        ...


class FiniteDiffBackend:
    """Forward finite-difference backend matching ``spm_diff`` (``dx = exp(-8)``)."""

    def __init__(self, dx: float = float(np.exp(-8.0))) -> None:
        self.dx = dx

    def jacobian(
        self,
        fn: VectorFn,
        x: NDArray[np.float64],
        *,
        f0: NDArray[np.float64] | None = None,
        basis: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x_vec = np.asarray(x, dtype=np.float64).reshape(-1)
        base = np.asarray(fn(x_vec) if f0 is None else f0, dtype=np.float64).reshape(-1)
        out_dim = base.size

        if basis is not None:
            V = np.asarray(basis, dtype=np.float64)
            n_cols = V.shape[1]
            if n_cols == 0 or out_dim == 0:
                return np.zeros((out_dim, n_cols), dtype=np.float64), base
            J = np.empty((out_dim, n_cols), dtype=np.float64)
            for i in range(n_cols):
                perturbed = x_vec + V[:, i] * self.dx
                fi = np.asarray(fn(perturbed), dtype=np.float64).reshape(-1)
                J[:, i] = (fi - base) / self.dx
            return J, base

        in_dim = x_vec.size
        if in_dim == 0 or out_dim == 0:
            return np.zeros((out_dim, in_dim), dtype=np.float64), base

        J = np.empty((out_dim, in_dim), dtype=np.float64)
        perturbed = x_vec.copy()
        for i in range(in_dim):
            orig = perturbed[i]
            perturbed[i] = orig + self.dx
            fi = np.asarray(fn(perturbed), dtype=np.float64).reshape(-1)
            J[:, i] = (fi - base) / self.dx
            perturbed[i] = orig
        return J, base

    def mixed_second_derivative(
        self,
        fn_xy: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        y_basis: NDArray[np.float64] | None = None,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        x_vec = np.asarray(x, dtype=np.float64).reshape(-1)
        y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
        J0, _ = self.jacobian(lambda xv: fn_xy(xv, y_vec), x_vec)
        if y_basis is not None:
            V = np.asarray(y_basis, dtype=np.float64)
            n_cols = V.shape[1]
            hess_slices: list[NDArray[np.float64]] = []
            for k in range(n_cols):
                yk = y_vec + V[:, k] * self.dx
                Jk, _ = self.jacobian(lambda xv, _y=yk: fn_xy(xv, _y), x_vec)
                hess_slices.append((Jk - J0) / self.dx)
            return hess_slices, J0

        hess_slices = []
        yk = y_vec.copy()
        for k in range(y_vec.size):
            orig = yk[k]
            yk[k] = orig + self.dx
            y_pert = yk.copy()
            Jk, _ = self.jacobian(lambda xv, _y=y_pert: fn_xy(xv, _y), x_vec)
            hess_slices.append((Jk - J0) / self.dx)
            yk[k] = orig
        return hess_slices, J0


class AnalyticalBackend:
    """Uses analytical Jacobian overrides when supplied, falling back to finite differences."""

    def __init__(self, fallback: DiffBackend | None = None) -> None:
        self.fallback = fallback if fallback is not None else FiniteDiffBackend()

    def jacobian(
        self,
        fn: VectorFn,
        x: NDArray[np.float64],
        *,
        f0: NDArray[np.float64] | None = None,
        basis: NDArray[np.float64] | None = None,
        analytic_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x_vec = np.asarray(x, dtype=np.float64).reshape(-1)
        if analytic_fn is not None:
            base = np.asarray(fn(x_vec) if f0 is None else f0, dtype=np.float64).reshape(-1)
            J = np.asarray(analytic_fn(x_vec), dtype=np.float64)
            if basis is not None:
                J = J @ np.asarray(basis, dtype=np.float64)
            return J, base
        return self.fallback.jacobian(fn, x_vec, f0=f0, basis=basis)

    def mixed_second_derivative(
        self,
        fn_xy: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        y_basis: NDArray[np.float64] | None = None,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        return self.fallback.mixed_second_derivative(fn_xy, x, y, y_basis=y_basis)


class JaxAutodiffBackend:
    """Automatic differentiation backend using ``jax.jacfwd`` (requires optional ``[jax]``)."""

    def __init__(self, *, jit: bool = True) -> None:
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:
            raise ImportError(
                "JaxAutodiffBackend requires the optional [jax] dependency: "
                "install with `uv sync --extra jax` or `pip install aif[jax]`."
            ) from exc
        jax.config.update("jax_enable_x64", True)
        self._jax = jax
        self._jnp = jnp
        self._jit = jit

    def compile_jacobian(self, fn: Callable[..., Any], argnum: int = 0) -> Callable[..., NDArray[np.float64]]:
        """Compile a reusable JIT-accelerated Jacobian wrt ``argnum`` for stable callables."""
        jfn = self._jax.jacfwd(fn, argnums=argnum)
        compiled = self._jax.jit(jfn) if self._jit else jfn

        def _wrapped(*args: Any) -> NDArray[np.float64]:
            jax_args = [self._jnp.asarray(a, dtype=self._jnp.float64) for a in args]
            return np.asarray(compiled(*jax_args), dtype=np.float64)

        return _wrapped

    def jacobian(
        self,
        fn: VectorFn,
        x: NDArray[np.float64],
        *,
        f0: NDArray[np.float64] | None = None,
        basis: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x_vec = np.asarray(x, dtype=np.float64).reshape(-1)
        x_jax = self._jnp.asarray(x_vec)
        base = (
            np.asarray(fn(x_jax), dtype=np.float64).reshape(-1)
            if f0 is None
            else np.asarray(f0, dtype=np.float64).reshape(-1)
        )
        out_dim = base.size

        if basis is not None:
            V = np.asarray(basis, dtype=np.float64)
            if V.shape[1] == 0 or out_dim == 0:
                return np.zeros((out_dim, V.shape[1]), dtype=np.float64), base
            V_jax = self._jnp.asarray(V)
            J_raw = self._jax.jacfwd(lambda q: fn(x_jax + V_jax @ q))(
                self._jnp.zeros((V.shape[1],), dtype=self._jnp.float64)
            )
            return np.asarray(J_raw, dtype=np.float64).reshape(out_dim, V.shape[1]), base

        if x_vec.size == 0 or out_dim == 0:
            return np.zeros((out_dim, x_vec.size), dtype=np.float64), base

        J_raw = self._jax.jacfwd(fn)(x_jax)
        return np.asarray(J_raw, dtype=np.float64).reshape(out_dim, x_vec.size), base

    def mixed_second_derivative(
        self,
        fn_xy: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        y_basis: NDArray[np.float64] | None = None,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        x_jax = self._jnp.asarray(np.asarray(x, dtype=np.float64).reshape(-1))
        y_jax = self._jnp.asarray(np.asarray(y, dtype=np.float64).reshape(-1))
        jac_x = self._jax.jacfwd(fn_xy, argnums=0)
        J0 = np.asarray(jac_x(x_jax, y_jax), dtype=np.float64)
        if y_basis is not None:
            V_jax = self._jnp.asarray(np.asarray(y_basis, dtype=np.float64))
            n_cols = V_jax.shape[1]
            if n_cols == 0:
                return [], J0
            H = np.asarray(
                self._jax.jacfwd(lambda q: jac_x(x_jax, y_jax + V_jax @ q))(
                    self._jnp.zeros((n_cols,), dtype=self._jnp.float64)
                ),
                dtype=np.float64,
            )
            return [H[..., k] for k in range(n_cols)], J0

        if y_jax.size == 0:
            return [], J0
        H = np.asarray(self._jax.jacfwd(jac_x, argnums=1)(x_jax, y_jax), dtype=np.float64)
        return [H[..., k] for k in range(int(y_jax.size))], J0


DiffKind = Literal["finite_diff", "analytical", "jax"] | DiffBackend


def resolve_diff_backend(spec: DiffKind = "finite_diff") -> DiffBackend:
    """Resolve a string backend name or pass through a DiffBackend instance."""
    if isinstance(spec, str):
        if spec == "finite_diff":
            return FiniteDiffBackend()
        if spec == "analytical":
            return AnalyticalBackend()
        if spec == "jax":
            return JaxAutodiffBackend()
        raise ValueError(f"Unknown diff backend: {spec!r}")
    return spec
