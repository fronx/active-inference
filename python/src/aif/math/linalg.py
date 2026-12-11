"""Linear algebra utilities matching SPM12 numerical stabilization."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse


def _to_dense_2d(A: ArrayLike) -> NDArray[np.float64]:
    if sparse.issparse(A):
        arr = A.toarray().astype(np.float64, copy=False)
    else:
        arr = np.asarray(A, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return np.diag(arr)
    return arr


def spm_speye(m: int, n: int | None = None, k: int = 0) -> sparse.csc_matrix:
    """Sparse leading-diagonal matrix with ones on diagonal k (port of spm_speye)."""
    if n is None:
        n = m
    if m == 0 or n == 0:
        return sparse.csc_matrix((m, n), dtype=np.float64)
    return sparse.eye(m, n, k=k, format="csc", dtype=np.float64)


def spm_inv(A: ArrayLike, tol: float | None = None) -> NDArray[np.float64]:
    """Stabilized inverse for ill-conditioned matrices (port of spm_inv)."""
    arr = A.toarray().astype(np.float64) if sparse.issparse(A) else np.asarray(A, dtype=np.float64)
    if arr.size == 0:
        if arr.ndim == 2:
            return np.zeros((arr.shape[1], arr.shape[0]), dtype=np.float64)
        return np.zeros((0, 0), dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    m, n = arr.shape
    if tol is None:
        inf_norm = float(np.linalg.norm(arr, ord=np.inf))
        tol = max(float(np.spacing(inf_norm)) * max(m, n), float(np.exp(-32.0)))
    eye = np.eye(m, n, dtype=np.float64)
    return np.linalg.inv(arr + eye * tol)


def spm_logdet(C: ArrayLike) -> float:
    """Log-determinant of a positive (semi-)definite or general matrix (port of spm_logdet)."""
    arr = C.toarray().astype(np.float64) if sparse.issparse(C) else np.asarray(C, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = np.diag(arr)

    diag = np.diag(arr)
    keep = np.flatnonzero(diag != 0.0)
    if keep.size == 0:
        return 0.0
    sub = arr[np.ix_(keep, keep)]
    if np.any(np.isnan(sub)):
        return float("nan")

    tol = 1e-16
    off_diag = sub - np.diag(np.diag(sub))
    if np.any(off_diag != 0.0):
        if float(np.max(np.abs(sub - sub.T))) > tol:
            s = np.linalg.svd(sub, compute_uv=False)
        else:
            try:
                L = np.linalg.cholesky(sub)
                return float(2.0 * np.sum(np.log(np.diag(L))))
            except np.linalg.LinAlgError:
                s = np.linalg.svd(sub, compute_uv=False)
    else:
        s = np.diag(sub)

    valid = s[(s > tol) & (s < 1.0 / tol)]
    if valid.size == 0:
        return 0.0
    return float(np.sum(np.log(valid)))


def spm_svd(
    X: ArrayLike, u: float = 1e-6
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Truncated SVD dropping zero rows/cols and small normalized eigenvalues (port of spm_svd)."""
    if u >= 1.0:
        u = u - 1e-6
    if u <= 0.0:
        u = 64.0 * float(np.finfo(np.float64).eps)

    arr = _to_dense_2d(X)
    M, N = arr.shape
    p = np.flatnonzero(np.any(arr != 0.0, axis=1))
    q = np.flatnonzero(np.any(arr != 0.0, axis=0))
    if p.size == 0 or q.size == 0:
        return (
            np.zeros((M, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((N, 0), dtype=np.float64),
        )

    sub = arr[np.ix_(p, q)]
    m, n = sub.shape
    off_diag_nz = np.any(sub != np.diag(np.diag(sub)) if m == n else True)

    if off_diag_nz:
        U_sub, s_vals, Vt_sub = np.linalg.svd(sub, full_matrices=False)
        V_sub = Vt_sub.T
        s2 = s_vals**2
        total = float(np.sum(s2))
        if total == 0.0:
            keep = np.array([], dtype=int)
        else:
            keep = np.flatnonzero((s2 * s2.size / total) > u)
        U_k = U_sub[:, keep]
        V_k = V_sub[:, keep]
        S_k = np.diag(s_vals[keep])
    else:
        diag_vals = np.diag(sub)
        order = np.argsort(-diag_vals)
        s_vals = diag_vals[order]
        eye_m = np.eye(m, n, dtype=np.float64)
        U_sub = eye_m[:, order]
        V_sub = eye_m[:, order]
        s2 = s_vals**2
        total = float(np.sum(s2))
        if total == 0.0:
            keep = np.array([], dtype=int)
        else:
            keep = np.flatnonzero((s2 * s2.size / total) > u)
        U_k = U_sub[:, keep]
        V_k = V_sub[:, keep]
        S_k = np.diag(s_vals[keep])

    k = keep.size
    U_out = np.zeros((M, k), dtype=np.float64)
    V_out = np.zeros((N, k), dtype=np.float64)
    if k > 0:
        U_out[p, :] = U_k
        V_out[q, :] = V_k
    return U_out, S_k, V_out


def spm_softmax(x: ArrayLike, k: float = 1.0) -> NDArray[np.float64]:
    """Numerically stable softmax over axis 0 (port of spm_softmax)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return np.array(1.0, dtype=np.float64)
    if arr.shape[0] < 2:
        return np.ones_like(arr, dtype=np.float64)
    scaled = arr * k if k != 1.0 else arr
    shifted = scaled - np.max(scaled, axis=0, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=0, keepdims=True)
