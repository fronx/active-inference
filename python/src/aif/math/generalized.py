"""Generalized-coordinate operators and local-linearization integrator (SPM DEM math)."""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse, special
from scipy.sparse.linalg import expm_multiply

from aif.math.linalg import spm_logdet


@dataclass(frozen=True)
class RegularizedStep:
    """Wrapper matching SPM12's `{t}` cell-argument regularization mode in spm_dx."""

    value: float | NDArray[np.float64]


def generalized_precision(
    n: int,
    s: float | None,
    form: Literal["Gaussian", "1/f"] = "Gaussian",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Precision and covariance of temporal derivatives of a smooth process (port of spm_DEM_R).

    Args:
        n: Truncation order (number of generalized coordinates, i.e., E.n + 1).
        s: Temporal smoothness (s.d. of Gaussian kernel in time bins).
        form: Autocorrelation form, either ``'Gaussian'`` or ``'1/f'``.

    Returns:
        Tuple ``(R, V)`` of ``(n, n)`` precision and covariance matrices.
    """
    if n == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, empty.copy()
    if s is None:
        zeros = np.zeros((n, n), dtype=np.float64)
        return zeros, zeros.copy()
    if s == 0.0:
        s = float(np.exp(-8.0))

    r = np.zeros(2 * n - 1, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    if form == "Gaussian":
        x = np.sqrt(2.0) * s
        r[0::2] = np.cumprod(1.0 - 2.0 * k) / (x ** (2.0 * k))
    elif form == "1/f":
        x = 8.0 * (s**2)
        r[0::2] = ((-1.0) ** k) * special.gamma(2.0 * k + 1.0) / (x ** (2.0 * k))
    else:
        raise ValueError(f"Unknown autocorrelation form: {form!r}")

    V = np.empty((n, n), dtype=np.float64)
    sign = 1.0
    for i in range(n):
        V[i, :] = sign * r[i : i + n]
        sign = -sign

    R = np.linalg.inv(V)
    return R, V


def delay_operator(n: int, dt: float) -> NDArray[np.float64]:
    """Temporal delay operator in generalized coordinates (port of spm_DEM_T)."""
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    D = np.eye(n, n, k=1, dtype=np.float64) * dt
    return linalg.expm(D)


def temporal_embed(
    Y: ArrayLike,
    n: int,
    t: float,
    dt: float = 1.0,
    d: float | ArrayLike = 0.0,
) -> list[NDArray[np.float64]]:
    """Embed time-series matrix Y (q x N) into n generalized derivatives at 1-based bin t.

    Faithful port of ``spm_DEM_embed(Y, n, t, dt, d)``.
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr.reshape(1, -1)
    q, N = Y_arr.shape
    out = [np.zeros((q,), dtype=np.float64) for _ in range(n)]
    if q == 0 or n == 0:
        return out

    d_arr = np.atleast_1d(np.asarray(d, dtype=np.float64))
    idx_1_to_n = np.arange(1, n + 1, dtype=np.float64)
    facts = np.array([factorial(j) for j in range(n)], dtype=np.float64)

    for p_idx, delay_val in enumerate(d_arr):
        s = (t - float(delay_val)) / dt
        k = idx_1_to_n + np.trunc(s - (n + 1.0) / 2.0)
        x = s - float(np.min(k)) + 1.0
        k_clamped = np.clip(k, 1.0, float(N)).astype(int) - 1

        T = np.empty((n, n), dtype=np.float64)
        for i in range(n):
            delta = (float(i + 1) - x) * dt
            for j in range(n):
                T[i, j] = (delta**j) / facts[j]
        E = np.linalg.inv(T)

        if d_arr.size == q:
            window = Y_arr[p_idx, k_clamped]
            embedded = E @ window
            for i in range(n):
                out[i][p_idx] = embedded[i]
        else:
            window = Y_arr[:, k_clamped]  # (q, n)
            for i in range(n):
                out[i] = window @ E[i, :]
            return out

    return out


def local_linearize(
    dfdx: ArrayLike | sparse.spmatrix,
    f: ArrayLike,
    t: float | RegularizedStep | NDArray[np.float64] = np.inf,
    *,
    nmax: int = 512,
) -> NDArray[np.float64]:
    """Local linearization update ``dx = (expm(dfdx * t) - I) @ inv(dfdx) @ f`` (port of spm_dx)."""
    f_vec = np.asarray(f, dtype=np.float64).reshape(-1)
    n = f_vec.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    is_sparse_input = sparse.issparse(dfdx)
    J_dense = dfdx.toarray().astype(np.float64) if is_sparse_input else np.asarray(dfdx, dtype=np.float64)
    if J_dense.ndim == 0:
        J_dense = J_dense.reshape(1, 1)

    t_val: float | NDArray[np.float64]
    if isinstance(t, RegularizedStep):
        raw = t.value
        if np.ndim(raw) == 0:
            t_val = float(np.exp(float(raw) - spm_logdet(J_dense) / n))
        else:
            raw_arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            diag_neg = -np.diag(J_dense)
            with np.errstate(divide="ignore", invalid="ignore"):
                t_val = np.exp(raw_arr - np.log(diag_neg))
    else:
        t_val = t if isinstance(t, np.ndarray) else float(t)

    if float(np.min(t_val)) > float(np.exp(16.0)):
        dx = -np.linalg.pinv(J_dense) @ f_vec
        return np.real(dx).astype(np.float64)

    if np.ndim(t_val) == 0:
        t_scalar = float(t_val)
        tf = t_scalar * f_vec
        tJ_sparse = dfdx.tocsc() * t_scalar if is_sparse_input else None
        tJ_dense = None if is_sparse_input and n > nmax else J_dense * t_scalar
    else:
        t_diag = np.asarray(t_val, dtype=np.float64).reshape(-1)
        tf = t_diag * f_vec
        tJ_dense = t_diag[:, None] * J_dense
        tJ_sparse = sparse.csc_matrix(tJ_dense) if n > nmax else None

    if n <= nmax:
        aug = np.zeros((n + 1, n + 1), dtype=np.float64)
        aug[1:, 0] = tf
        aug[1:, 1:] = tJ_dense
        exp_aug = linalg.expm(aug)
        dx = exp_aug[1:, 0]
    else:
        top = sparse.csc_matrix((1, n + 1), dtype=np.float64)
        left = sparse.csc_matrix(tf.reshape(n, 1))
        right = tJ_sparse if tJ_sparse is not None else sparse.csc_matrix(tJ_dense)
        aug_sp = sparse.vstack([top, sparse.hstack([left, right], format="csc")], format="csc")
        e0 = np.zeros(n + 1, dtype=np.float64)
        e0[0] = 1.0
        dx = expm_multiply(aug_sp, e0)[1:]

    return np.real(dx).astype(np.float64)


def smooth_innovations(
    level_precisions_v: list[NDArray[np.float64]],
    level_precisions_w: list[NDArray[np.float64]],
    n_steps: int,
    smoothness: float,
    dt: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Generate temporally smooth hierarchical innovations (port of spm_DEM_z)."""
    if rng is None:
        rng = np.random.default_rng(0)

    s = smoothness + float(np.exp(-16.0))
    t_grid = np.arange(n_steps, dtype=np.float64) * dt
    col0 = np.exp(-(t_grid**2) / (2.0 * (s**2)))
    K = linalg.toeplitz(col0)
    norms = np.sqrt(np.diag(K @ K.T))
    K = K * (1.0 / norms)[None, :]

    z_list: list[NDArray[np.float64]] = []
    w_list: list[NDArray[np.float64]] = []
    high_prec = float(np.exp(16.0))

    for Pv, Pw in zip(level_precisions_v, level_precisions_w, strict=True):
        l_dim = Pv.shape[0]
        if l_dim == 0:
            z_list.append(np.zeros((0, n_steps), dtype=np.float64))
        else:
            p_norm = float(np.linalg.norm(Pv, ord=1))
            if p_norm == 0.0:
                z_list.append(rng.standard_normal((l_dim, n_steps)) @ K)
            elif p_norm >= high_prec:
                z_list.append(np.zeros((l_dim, n_steps), dtype=np.float64))
            else:
                cov_sqrt = np.real(linalg.sqrtm(np.linalg.inv(Pv)))
                z_list.append(cov_sqrt @ rng.standard_normal((l_dim, n_steps)) @ K)

        n_dim = Pw.shape[0]
        if n_dim == 0:
            w_list.append(np.zeros((0, n_steps), dtype=np.float64))
        else:
            p_norm = float(np.linalg.norm(Pw, ord=1))
            if p_norm == 0.0:
                w_list.append(rng.standard_normal((n_dim, n_steps)) @ K * dt)
            elif p_norm >= high_prec:
                w_list.append(np.zeros((n_dim, n_steps), dtype=np.float64))
            else:
                cov_sqrt = np.real(linalg.sqrtm(np.linalg.inv(Pw)))
                w_list.append(cov_sqrt @ rng.standard_normal((n_dim, n_steps)) @ K * dt)

    return z_list, w_list
