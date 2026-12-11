"""Multidimensional tensor contractions and Dirichlet utilities (SPM MDP math)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special


def spm_log(x: ArrayLike, eps: float = 1e-16) -> NDArray[np.float64]:
    """Elementwise log with small floor (port of spm_log in spm_MDP_VB_X)."""
    return np.log(np.asarray(x, dtype=np.float64) + eps)


def col_norm(A: ArrayLike) -> NDArray[np.float64]:
    """Normalize probability columns along axis 0; zero-sum columns become uniform (spm_norm)."""
    arr = np.asarray(A, dtype=np.float64).copy()
    if arr.size == 0:
        return arr
    col_sums = np.sum(arr, axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = arr / col_sums
    uniform = 1.0 / arr.shape[0]
    out = np.where(np.isnan(out) | np.isinf(out), uniform, out)
    return out


def dirichlet_novelty(a: ArrayLike) -> NDArray[np.float64]:
    """Parameter novelty weight 0.5 * (1/sum(a, 0) - 1/a) (port of spm_wnorm)."""
    arr = np.asarray(a, dtype=np.float64) + 1e-16
    return 0.5 * (1.0 / np.sum(arr, axis=0, keepdims=True) - 1.0 / arr)


def tensor_dot(
    X: ArrayLike,
    x: ArrayLike | Sequence[ArrayLike],
    omit_axis: int | None = None,
) -> NDArray[np.float64]:
    """Multidimensional inner product over trailing (or leading) axes (port of spm_dot).

    Conventions matching ``spm_dot(X, x, [i])``:
    - If ``x`` is a single 1D array (not a list/tuple), contract over axis 0 of ``X``.
    - If ``x`` is a list/tuple of ``k`` 1D vectors, contract over the trailing ``k`` axes
      of ``X`` (i.e., axes ``X.ndim - k .. X.ndim - 1``).
    - If ``omit_axis`` (0-based index into ``x``) is provided, skip contracting that
      vector and leave its axis intact in the output.
    """
    arr = np.asarray(X, dtype=np.float64)
    if isinstance(x, (list, tuple)):
        vecs = [np.asarray(v, dtype=np.float64).reshape(-1) for v in x]
        dims = list(range(arr.ndim - len(vecs), arr.ndim))
    else:
        vecs = [np.asarray(x, dtype=np.float64).reshape(-1)]
        dims = [0]

    if omit_axis is not None:
        dims = [d for idx, d in enumerate(dims) if idx != omit_axis]
        vecs = [v for idx, v in enumerate(vecs) if idx != omit_axis]

    # Contract from highest axis downward so remaining axis indices stay valid.
    res = arr
    for axis, vec in sorted(zip(dims, vecs, strict=True), key=lambda item: item[0], reverse=True):
        res = np.tensordot(res, vec, axes=([axis], [0]))

    return np.asarray(res, dtype=np.float64)


def tensor_cross(*arrays: ArrayLike | Sequence[ArrayLike]) -> NDArray[np.float64]:
    """Multidimensional outer product (port of spm_cross)."""
    flat: list[NDArray[np.float64]] = []
    for item in arrays:
        if isinstance(item, (list, tuple)):
            for sub in item:
                flat.append(np.asarray(sub, dtype=np.float64))
        else:
            flat.append(np.asarray(item, dtype=np.float64))

    if not flat:
        return np.array(1.0, dtype=np.float64)

    res = flat[0]
    for nxt in flat[1:]:
        res = np.multiply.outer(res, nxt)
    return np.asarray(res, dtype=np.float64)


def expected_info_gain(
    A_list: Sequence[ArrayLike],
    qx_list: Sequence[ArrayLike],
) -> float:
    """Bayesian surprise / mutual information I(O; S) (port of spm_MDP_G).

    Note: matches ``spm_MDP_G.m``'s ``exp(-16)`` log floor and support threshold.
    """
    eps = float(np.exp(-16.0))
    qx = tensor_cross(list(qx_list)).ravel(order="C")
    active = np.flatnonzero(qx > eps)
    if active.size == 0:
        return 0.0

    # Flatten each A[g] to (No_g, prod(Ns)) in matching C-order.
    A_flat = [np.asarray(Ag, dtype=np.float64).reshape(np.asarray(Ag).shape[0], -1) for Ag in A_list]

    G = 0.0
    qo: NDArray[np.float64] | None = None
    for idx in active:
        po = A_flat[0][:, idx]
        for Ag in A_flat[1:]:
            po = np.multiply.outer(po, Ag[:, idx]).ravel()
        w = float(qx[idx])
        if qo is None:
            qo = w * po
        else:
            qo = qo + w * po
        G += w * float(po @ np.log(po + eps))

    assert qo is not None
    G -= float(qo @ np.log(qo + eps))
    return float(G)


def spm_betaln(z: ArrayLike) -> NDArray[np.float64]:
    """Log multivariate beta function over axis 0, skipping exact zeros (port of spm_betaln)."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim == 1:
        nz = arr[arr != 0.0]
        if nz.size == 0:
            return np.array(0.0, dtype=np.float64)
        return np.array(
            float(np.sum(special.gammaln(nz)) - special.gammaln(np.sum(nz))),
            dtype=np.float64,
        )

    lead = arr.shape[0]
    rest = arr.shape[1:]
    flat = arr.reshape(lead, -1)
    out = np.empty(flat.shape[1], dtype=np.float64)
    for col in range(flat.shape[1]):
        nz = flat[:, col]
        nz = nz[nz != 0.0]
        out[col] = 0.0 if nz.size == 0 else float(np.sum(special.gammaln(nz)) - special.gammaln(np.sum(nz)))
    return out.reshape((1, *rest))


def spm_psi(A: ArrayLike) -> NDArray[np.float64]:
    """Normalized digamma psi(A) - psi(sum(A, axis=0)) (port of spm_psi)."""
    arr = np.asarray(A, dtype=np.float64)
    return special.digamma(arr) - special.digamma(np.sum(arr, axis=0, keepdims=True))


def kl_dirichlet(q: ArrayLike, p: ArrayLike) -> float:
    """KL divergence KL(Dir(q) || Dir(p)) summed over columns (port of spm_KL_dir)."""
    q_arr = np.asarray(q, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    d = spm_betaln(p_arr) - spm_betaln(q_arr) - np.sum((p_arr - q_arr) * spm_psi(q_arr + 1.0 / 32.0), axis=0)
    return float(np.sum(d))
