"""Faithful Python port of SPM12's Active Dynamic Expectation Maximization solver (spm_ADEM).

Implements generalized-coordinates active variational filtering (D-step), parameter estimation
(E-step), and ReML precision hyperparameter estimation (M-step), eliminating SPM's recursive
``spm_vec``/``spm_unvec`` struct packing and mutable ``global t`` state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from aif.math.diff import (
    DiffBackend,
    DiffKind,
    JaxAutodiffBackend,
    resolve_diff_backend,
)
from aif.math.generalized import (
    RegularizedStep,
    delay_operator,
    generalized_precision,
    local_linearize,
    smooth_innovations,
    temporal_embed,
)
from aif.math.linalg import spm_inv, spm_logdet, spm_svd

# Function signatures (explicit normalized time t in (0, 1], or 0.0 during setup)
ProcessFn = Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Any, float], NDArray[np.float64]
]
ModelFn = Callable[[NDArray[np.float64], NDArray[np.float64], Any, float], NDArray[np.float64]]


def _as_1d(arr: ArrayLike | None) -> NDArray[np.float64]:
    if arr is None:
        return np.zeros((0,), dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return a.reshape(-1, order="F")


def _expand_precision(val: ArrayLike | float | None, dim: int, default_diag: float) -> NDArray[np.float64]:
    if dim == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if val is None:
        return np.eye(dim, dtype=np.float64) * default_diag
    arr = val.toarray() if sparse.issparse(val) else np.asarray(val, dtype=np.float64)
    if arr.size == 0:
        return np.eye(dim, dtype=np.float64) * default_diag
    if arr.ndim == 0:
        return np.eye(dim, dtype=np.float64) * float(arr.item())
    if arr.ndim == 1:
        if arr.size == dim:
            return np.diag(arr)
        return np.eye(dim, dtype=np.float64) * float(arr[0])
    if arr.shape == (dim, dim):
        return arr.astype(np.float64, copy=False)
    if arr.shape == (dim, 1) or arr.shape == (1, dim):
        return np.diag(arr.reshape(-1))
    return np.eye(dim, dtype=np.float64) * float(arr.ravel()[0])


def _zero_process_f(
    x: NDArray[np.float64],
    v: NDArray[np.float64],
    a: NDArray[np.float64],
    P: Any,
    t: float,
) -> NDArray[np.float64]:
    return np.zeros((0,), dtype=np.float64)


def _zero_model_f(
    x: NDArray[np.float64],
    v: NDArray[np.float64],
    P: Any,
    t: float,
) -> NDArray[np.float64]:
    return np.zeros((0,), dtype=np.float64)


def _blkdiag_dense(blocks: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    non_empty = [b for b in blocks if b.shape[0] > 0 or b.shape[1] > 0]
    if not non_empty:
        return np.zeros((0, 0), dtype=np.float64)
    rows = sum(b.shape[0] for b in blocks)
    cols = sum(b.shape[1] for b in blocks)
    out = np.zeros((rows, cols), dtype=np.float64)
    r = 0
    c = 0
    for b in blocks:
        rb, cb = b.shape
        if rb > 0 and cb > 0:
            out[r : r + rb, c : c + cb] = b
        r += rb
        c += cb
    return out


def _place_block_grid(
    grid: list[list[NDArray[np.float64] | None]],
    row_sizes: list[int],
    col_sizes: list[int],
) -> NDArray[np.float64]:
    total_r = sum(row_sizes)
    total_c = sum(col_sizes)
    out = np.zeros((total_r, total_c), dtype=np.float64)
    r_off = 0
    for i, rs in enumerate(row_sizes):
        c_off = 0
        for j, cs in enumerate(col_sizes):
            blk = grid[i][j]
            if blk is not None and rs > 0 and cs > 0:
                out[r_off : r_off + rs, c_off : c_off + cs] = blk
            c_off += cs
        r_off += rs
    return out


@dataclass
class ProcessLevel:
    """One hierarchical level of the generative process ``G`` (the world)."""

    g: ProcessFn | None = None
    f: ProcessFn | None = None
    x: ArrayLike | None = None
    v: ArrayLike | None = None
    a: ArrayLike | None = None
    pE: Any = None
    V: ArrayLike | float | None = None
    W: ArrayLike | float | None = None
    U: ArrayLike | float | None = None
    R: ArrayLike | None = None
    aP: float | None = None
    # Optional analytical Jacobians
    gx: ProcessFn | None = None
    gv: ProcessFn | None = None
    ga: ProcessFn | None = None
    fx: ProcessFn | None = None
    fv: ProcessFn | None = None
    fa: ProcessFn | None = None


@dataclass
class ModelLevel:
    """One hierarchical level of the generative model ``M`` (the agent's mind)."""

    g: ModelFn | None = None
    f: ModelFn | None = None
    x: ArrayLike | None = None
    v: ArrayLike | None = None
    pE: Any = None
    pC: ArrayLike | float | None = None
    P: Any = None
    V: ArrayLike | float | None = None
    W: ArrayLike | float | None = None
    xP: ArrayLike | float | None = None
    Q: list[ArrayLike] = field(default_factory=list)
    R: list[ArrayLike] = field(default_factory=list)
    hE: ArrayLike | float | None = None
    hC: ArrayLike | float | None = None
    gE: ArrayLike | float | None = None
    gC: ArrayLike | float | None = None
    # Optional analytical Jacobians
    gx: ModelFn | None = None
    gv: ModelFn | None = None
    gp: ModelFn | None = None
    fx: ModelFn | None = None
    fv: ModelFn | None = None
    fp: ModelFn | None = None


@dataclass
class ADEMOptions:
    """Numerical & generalized-coordinate options mirroring ``M(1).E``."""

    d: int | None = None
    n: int | None = None
    s: float | None = None
    dt: float = 1.0
    linear: int = 0
    nE: int = 16
    nM: int = 8
    Ta: float | None = None
    Ty: float | None = None
    form: Literal["Gaussian", "1/f"] = "Gaussian"
    spm_compat_R: bool = False


@dataclass
class ADEMProblem:
    """Complete continuous active inference problem specification (mirroring SPM's ``DEM``)."""

    M: list[ModelLevel]
    G: list[ProcessLevel]
    C: ArrayLike
    U: ArrayLike | None = None
    options: ADEMOptions = field(default_factory=ADEMOptions)


@dataclass
class ADEMPosteriorStates:
    """Conditional expectations and covariances ``qU``."""

    v: list[NDArray[np.float64]]
    x: list[NDArray[np.float64]]
    z: list[NDArray[np.float64]]
    w: list[NDArray[np.float64]]
    a: list[NDArray[np.float64]]
    C: list[NDArray[np.float64]]
    S: list[NDArray[np.float64]]


@dataclass
class ADEMProcessStates:
    """True generative process trajectories ``pU``."""

    v: list[NDArray[np.float64]]
    x: list[NDArray[np.float64]]
    z: list[NDArray[np.float64]]
    w: list[NDArray[np.float64]]
    C: list[NDArray[np.float64]]
    S: list[NDArray[np.float64]]


@dataclass
class ADEMResult:
    """Complete output of ``solve_adem`` mirroring SPM12's returned ``DEM`` struct."""

    qU: ADEMPosteriorStates
    pU: ADEMProcessStates
    Y: NDArray[np.float64]
    F: NDArray[np.float64]
    J: NDArray[np.float64] | None
    qP_P: list[NDArray[np.float64]]
    qP_C: NDArray[np.float64]
    qH_h: NDArray[np.float64]
    qH_C: NDArray[np.float64]


@dataclass
class _CompiledProcessLevel:
    g: ProcessFn | None
    f: ProcessFn
    x: NDArray[np.float64]
    v: NDArray[np.float64]
    a: NDArray[np.float64]
    pE: Any
    l_dim: int
    m_dim: int
    n_dim: int
    k_dim: int
    V: NDArray[np.float64]
    W: NDArray[np.float64]
    U: NDArray[np.float64]
    R: NDArray[np.float64] | None
    aP: float
    gx: ProcessFn | None
    gv: ProcessFn | None
    ga: ProcessFn | None
    fx: ProcessFn | None
    fv: ProcessFn | None
    fa: ProcessFn | None


@dataclass
class _CompiledModelLevel:
    g: ModelFn | None
    f: ModelFn
    x: NDArray[np.float64]
    v: NDArray[np.float64]
    pE: Any
    pE_vec: NDArray[np.float64]
    pC: NDArray[np.float64]
    P_init: NDArray[np.float64] | None
    l_dim: int
    m_dim: int
    n_dim: int
    p_dim: int
    V: NDArray[np.float64]
    W: NDArray[np.float64]
    xP: NDArray[np.float64]
    Q: list[NDArray[np.float64]]
    R: list[NDArray[np.float64]]
    hE: NDArray[np.float64]
    hC: NDArray[np.float64]
    gE: NDArray[np.float64]
    gC: NDArray[np.float64]
    gx: ModelFn | None
    gv: ModelFn | None
    gp: ModelFn | None
    fx: ModelFn | None
    fv: ModelFn | None
    fp: ModelFn | None


def _compile_process(levels: list[ProcessLevel]) -> list[_CompiledProcessLevel]:
    raw = list(levels)
    if raw[-1].g is not None:
        raw.append(ProcessLevel())
    nl = len(raw)

    # Top level inputs
    v_top = _as_1d(raw[-1].v)
    a_list = [_as_1d(lv.a) for lv in raw]

    compiled: list[_CompiledProcessLevel | None] = [None] * nl
    # Top level
    top = raw[-1]
    top_l = v_top.size
    compiled[-1] = _CompiledProcessLevel(
        g=None,
        f=_zero_process_f,
        x=np.zeros((0,), dtype=np.float64),
        v=v_top,
        a=a_list[-1],
        pE=top.pE,
        l_dim=top_l,
        m_dim=0,
        n_dim=0,
        k_dim=a_list[-1].size,
        V=_expand_precision(top.V, top_l, float(np.exp(32.0))),
        W=np.zeros((0, 0), dtype=np.float64),
        U=np.zeros((0, 0), dtype=np.float64),
        R=None,
        aP=float(np.exp(-2.0)) if top.aP is None else float(top.aP),
        gx=None,
        gv=None,
        ga=None,
        fx=None,
        fv=None,
        fa=None,
    )

    v_curr = v_top
    a_above = a_list[-1]
    for i in range(nl - 2, -1, -1):
        lv = raw[i]
        if lv.g is None:
            raise ValueError(f"ProcessLevel[{i}] must define g(x, v, a, P, t).")
        x_i = _as_1d(lv.x)
        f_fn = lv.f if lv.f is not None else _zero_process_f
        f_val = _as_1d(f_fn(x_i, v_curr, a_above, lv.pE, 0.0))
        if f_val.size != x_i.size:
            raise ValueError(f"ProcessLevel[{i}].f returned {f_val.size} elements, expected {x_i.size}.")
        m_i = v_curr.size
        v_eval = _as_1d(lv.g(x_i, v_curr, a_above, lv.pE, 0.0))
        v_i = _as_1d(lv.v) if lv.v is not None else v_eval
        if v_i.size != v_eval.size:
            v_i = v_eval
        l_i = v_i.size
        n_i = x_i.size
        a_i = a_list[i]
        k_i = a_i.size

        U_mat = (
            _expand_precision(lv.U, l_i, float(np.exp(2.0))) if i == 0 else np.zeros((0, 0), dtype=np.float64)
        )
        R_mat = None if lv.R is None else np.asarray(lv.R, dtype=np.float64)

        compiled[i] = _CompiledProcessLevel(
            g=lv.g,
            f=f_fn,
            x=x_i,
            v=v_i,
            a=a_i,
            pE=lv.pE,
            l_dim=l_i,
            m_dim=m_i,
            n_dim=n_i,
            k_dim=k_i,
            V=_expand_precision(lv.V, l_i, float(np.exp(32.0))),
            W=_expand_precision(lv.W, n_i, float(np.exp(32.0))),
            U=U_mat,
            R=R_mat,
            aP=float(np.exp(-2.0)) if lv.aP is None else float(lv.aP),
            gx=lv.gx,
            gv=lv.gv,
            ga=lv.ga,
            fx=lv.fx,
            fv=lv.fv,
            fa=lv.fa,
        )
        v_curr = v_i
        a_above = a_i

    return [c for c in compiled if c is not None]


def _extract_pE_vec(pE: Any, pC: ArrayLike | float | None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if pC is None:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    pC_arr = pC.toarray() if sparse.issparse(pC) else np.asarray(pC, dtype=np.float64)
    if pC_arr.size == 0 or (pC_arr.ndim == 0 and float(pC_arr.item()) == 0.0) or not np.any(pC_arr):
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    pE_vec = _as_1d(pE)
    np_dim = pE_vec.size
    if pC_arr.ndim == 0:
        pC_mat = np.eye(np_dim, dtype=np.float64) * float(pC_arr.item())
    elif pC_arr.ndim == 1:
        pC_mat = np.diag(pC_arr)
    else:
        pC_mat = pC_arr.astype(np.float64, copy=False)
    if pC_mat.shape != (np_dim, np_dim):
        raise ValueError(f"ModelLevel.pC shape {pC_mat.shape} incompatible with pE size {np_dim}.")
    return pE_vec, pC_mat


def _compile_model(levels: list[ModelLevel]) -> list[_CompiledModelLevel]:
    raw = list(levels)
    if raw[-1].g is not None:
        raw.append(ModelLevel())
    nl = len(raw)

    v_top = _as_1d(raw[-1].v)
    compiled: list[_CompiledModelLevel | None] = [None] * nl

    def _build_hyper(
        comps: list[ArrayLike],
        e_in: ArrayLike | float | None,
        c_in: ArrayLike | float | None,
        dim: int,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
        comp_mats = [np.asarray(c.toarray() if sparse.issparse(c) else c, dtype=np.float64) for c in comps]
        e_vec = _as_1d(e_in)
        if e_vec.size == 0 and len(comp_mats) > 0:
            e_vec = np.zeros((len(comp_mats),), dtype=np.float64)
        if len(comp_mats) > e_vec.size:
            e_vec = np.full((len(comp_mats),), float(e_vec[0]), dtype=np.float64)
        elif len(comp_mats) < e_vec.size:
            comp_mats = [np.eye(dim, dtype=np.float64)]
            e_vec = e_vec[:1]
        n_h = len(comp_mats)
        c_mat = _expand_precision(c_in, n_h, 1.0)
        return comp_mats, e_vec, c_mat

    top = raw[-1]
    top_l = v_top.size
    top_Q, top_hE, top_hC = _build_hyper(top.Q, top.hE, top.hC, top_l)
    top_V_default = 1.0 if top_hE.size == 0 else 0.0
    compiled[-1] = _CompiledModelLevel(
        g=None,
        f=_zero_model_f,
        x=np.zeros((0,), dtype=np.float64),
        v=v_top,
        pE=top.pE,
        pE_vec=np.zeros((0,), dtype=np.float64),
        pC=np.zeros((0, 0), dtype=np.float64),
        P_init=None,
        l_dim=top_l,
        m_dim=0,
        n_dim=0,
        p_dim=0,
        V=_expand_precision(top.V, top_l, top_V_default),
        W=np.zeros((0, 0), dtype=np.float64),
        xP=np.zeros((0, 0), dtype=np.float64),
        Q=top_Q,
        R=[],
        hE=top_hE,
        hC=top_hC,
        gE=np.zeros((0,), dtype=np.float64),
        gC=np.zeros((0, 0), dtype=np.float64),
        gx=None,
        gv=None,
        gp=None,
        fx=None,
        fv=None,
        fp=None,
    )

    v_curr = v_top
    for i in range(nl - 2, -1, -1):
        lv = raw[i]
        if lv.g is None:
            raise ValueError(f"ModelLevel[{i}] must define g(x, v, P, t).")
        x_i = _as_1d(lv.x)
        f_fn = lv.f if lv.f is not None else _zero_model_f
        f_val = _as_1d(f_fn(x_i, v_curr, lv.pE, 0.0))
        if f_val.size != x_i.size:
            raise ValueError(f"ModelLevel[{i}].f returned {f_val.size} elements, expected {x_i.size}.")
        m_i = v_curr.size
        v_eval = _as_1d(lv.g(x_i, v_curr, lv.pE, 0.0))
        v_i = _as_1d(lv.v) if lv.v is not None else v_eval
        if v_i.size != v_eval.size:
            v_i = v_eval
        l_i = v_i.size
        n_i = x_i.size

        pE_vec, pC_mat = _extract_pE_vec(lv.pE, lv.pC)
        P_init = _as_1d(lv.P) if lv.P is not None and pE_vec.size > 0 else None

        Q_i, hE_i, hC_i = _build_hyper(lv.Q, lv.hE, lv.hC, l_i)
        R_i, gE_i, gC_i = _build_hyper(lv.R, lv.gE, lv.gC, n_i)
        V_default = 1.0 if hE_i.size == 0 else 0.0
        W_default = 1.0 if gE_i.size == 0 else 0.0

        compiled[i] = _CompiledModelLevel(
            g=lv.g,
            f=f_fn,
            x=x_i,
            v=v_i,
            pE=lv.pE,
            pE_vec=pE_vec,
            pC=pC_mat,
            P_init=P_init,
            l_dim=l_i,
            m_dim=m_i,
            n_dim=n_i,
            p_dim=0,  # filled after spm_svd
            V=_expand_precision(lv.V, l_i, V_default),
            W=_expand_precision(lv.W, n_i, W_default),
            xP=_expand_precision(lv.xP, n_i, 0.0),
            Q=Q_i,
            R=R_i,
            hE=hE_i,
            hC=hC_i,
            gE=gE_i,
            gC=gC_i,
            gx=lv.gx,
            gv=lv.gv,
            gp=lv.gp,
            fx=lv.fx,
            fv=lv.fv,
            fp=lv.fp,
        )
        v_curr = v_i

    return [c for c in compiled if c is not None]


def _split_vec(vec: NDArray[np.float64], sizes: list[int]) -> list[NDArray[np.float64]]:
    out: list[NDArray[np.float64]] = []
    off = 0
    for s in sizes:
        out.append(vec[off : off + s])
        off += s
    return out


def _concat_vecs(vecs: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    if not vecs:
        return np.zeros((0,), dtype=np.float64)
    return (
        np.concatenate([v.reshape(-1) for v in vecs])
        if any(v.size for v in vecs)
        else np.zeros((0,), dtype=np.float64)
    )


def _adem_diff(
    G: list[_CompiledProcessLevel],
    pu_v: list[NDArray[np.float64]],
    pu_x: list[NDArray[np.float64]],
    pu_a: list[NDArray[np.float64]],
    pu_z: list[NDArray[np.float64]],
    pu_w: list[NDArray[np.float64]],
    n_ord: int,
    t_norm: float,
    diff: DiffBackend,
) -> tuple[
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
]:
    """Port of ``spm_ADEM_diff(G, pu)``."""
    nl = len(G)
    l_sizes = [lv.l_dim for lv in G]
    n_sizes = [lv.n_dim for lv in G]
    k_sizes = [lv.k_dim for lv in G]

    vi = _split_vec(pu_v[0], l_sizes)
    xi = _split_vec(pu_x[0], n_sizes)
    ai = _split_vec(pu_a[0], k_sizes)
    zi = _split_vec(pu_z[0], l_sizes)

    dgdvi: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]
    dgdxi: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]
    dgdai: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]
    dfdvi: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]
    dfdxi: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]
    dfdai: list[list[NDArray[np.float64] | None]] = [[None] * nl for _ in range(nl)]

    vi[nl - 1] = zi[nl - 1].copy()
    fi: list[NDArray[np.float64]] = [np.zeros((0,), dtype=np.float64)] * (nl - 1)

    for i in range(nl - 2, -1, -1):
        lv = G[i]
        assert lv.g is not None
        x_i = xi[i]
        v_next = vi[i + 1]
        a_next = ai[i + 1]
        P_i = lv.pE

        g0 = _as_1d(lv.g(x_i, v_next, a_next, P_i, t_norm))
        f0 = _as_1d(lv.f(x_i, v_next, a_next, P_i, t_norm))

        if lv.gx is not None:
            dgdx = np.asarray(lv.gx(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.l_dim, lv.n_dim
            )
        else:
            dgdx, _ = diff.jacobian(
                lambda xv, _lv=lv, _v=v_next, _a=a_next, _P=P_i: _lv.g(xv, _v, _a, _P, t_norm), x_i, f0=g0
            )

        if lv.fx is not None:
            dfdx = np.asarray(lv.fx(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.n_dim, lv.n_dim
            )
        else:
            dfdx, _ = diff.jacobian(
                lambda xv, _lv=lv, _v=v_next, _a=a_next, _P=P_i: _lv.f(xv, _v, _a, _P, t_norm), x_i, f0=f0
            )

        if lv.gv is not None:
            dgdv = np.asarray(lv.gv(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.l_dim, lv.m_dim
            )
        else:
            dgdv, _ = diff.jacobian(
                lambda vv, _lv=lv, _x=x_i, _a=a_next, _P=P_i: _lv.g(_x, vv, _a, _P, t_norm), v_next, f0=g0
            )

        if lv.fv is not None:
            dfdv = np.asarray(lv.fv(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.n_dim, lv.m_dim
            )
        else:
            dfdv, _ = diff.jacobian(
                lambda vv, _lv=lv, _x=x_i, _a=a_next, _P=P_i: _lv.f(_x, vv, _a, _P, t_norm), v_next, f0=f0
            )

        if lv.ga is not None:
            dgda = np.asarray(lv.ga(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.l_dim, k_sizes[i + 1]
            )
        else:
            dgda, _ = diff.jacobian(
                lambda av, _lv=lv, _x=x_i, _v=v_next, _P=P_i: _lv.g(_x, _v, av, _P, t_norm), a_next, f0=g0
            )

        if lv.fa is not None:
            dfda = np.asarray(lv.fa(x_i, v_next, a_next, P_i, t_norm), dtype=np.float64).reshape(
                lv.n_dim, k_sizes[i + 1]
            )
        else:
            dfda, _ = diff.jacobian(
                lambda av, _lv=lv, _x=x_i, _v=v_next, _P=P_i: _lv.f(_x, _v, av, _P, t_norm), a_next, f0=f0
            )

        fi[i] = f0
        vi[i] = g0 + zi[i]

        dgdxi[i][i] = dgdx
        dgdvi[i][i + 1] = dgdv
        dgdai[i][i + 1] = dgda
        dfdxi[i][i] = dfdx
        dfdvi[i][i + 1] = dfdv
        dfdai[i][i + 1] = dfda

    dg = {
        "da": _place_block_grid(dgdai, l_sizes, k_sizes),
        "dv": _place_block_grid(dgdvi, l_sizes, l_sizes),
        "dx": _place_block_grid(dgdxi, l_sizes, n_sizes),
    }
    df = {
        "da": _place_block_grid(dfdai, n_sizes, k_sizes),
        "dv": _place_block_grid(dfdvi, n_sizes, l_sizes),
        "dx": _place_block_grid(dfdxi, n_sizes, n_sizes),
    }

    new_v = [v.copy() for v in pu_v]
    new_x = [x.copy() for x in pu_x]
    new_v[0] = _concat_vecs(vi)
    if n_ord >= 2:
        new_x[1] = _concat_vecs(fi) + pu_w[0]
        for k in range(1, n_ord - 1):
            new_v[k] = dg["dv"] @ new_v[k] + dg["dx"] @ new_x[k] + dg["da"] @ pu_a[k] + pu_z[k]
            new_x[k + 1] = df["dv"] @ new_v[k] + df["dx"] @ new_x[k] + df["da"] @ pu_a[k] + pu_w[k]
        new_v[n_ord - 1] = (
            dg["dv"] @ new_v[n_ord - 1]
            + dg["dx"] @ new_x[n_ord - 1]
            + dg["da"] @ pu_a[n_ord - 1]
            + pu_z[n_ord - 1]
        )

    return new_v, new_x, dg, df


@dataclass
class _ModelDerivatives:
    dedy: NDArray[np.float64]
    dedc: NDArray[np.float64]
    dfdy: NDArray[np.float64]
    dfdc: NDArray[np.float64]
    dgdx: NDArray[np.float64]
    dgdv: NDArray[np.float64]
    dfdx: NDArray[np.float64]
    dfdv: NDArray[np.float64]
    dgdp: NDArray[np.float64]
    dfdp: NDArray[np.float64]
    dgdxp: list[NDArray[np.float64]]
    dgdvp: list[NDArray[np.float64]]
    dfdxp: list[NDArray[np.float64]]
    dfdvp: list[NDArray[np.float64]]
    x_ref: NDArray[np.float64] | None = None
    v_ref: NDArray[np.float64] | None = None


def _dem_eval_diff(
    x_levels: list[NDArray[np.float64]],
    v_levels: list[NDArray[np.float64]],
    qp_p: list[NDArray[np.float64]],
    qp_u: list[NDArray[np.float64]],
    M: list[_CompiledModelLevel],
    t_norm: float,
    diff: DiffBackend,
    bilinear: bool = True,
) -> _ModelDerivatives:
    """Port of ``spm_DEM_eval_diff``."""
    nl = len(M)
    ne = sum(lv.l_dim for lv in M)
    nx = sum(lv.n_dim for lv in M)
    ny = M[0].l_dim
    nc = M[-1].l_dim
    np_total = sum(lv.p_dim for lv in M[:-1])

    l_sizes = [lv.l_dim for lv in M]
    m_sizes = [lv.m_dim for lv in M[:-1]]
    n_sizes = [lv.n_dim for lv in M[:-1]]
    p_sizes = [lv.p_dim for lv in M[:-1]]

    dg_dv_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl)]
    dg_dx_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl)]
    dg_dp_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl)]
    df_dv_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl - 1)]
    df_dx_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl - 1)]
    df_dp_grid: list[list[NDArray[np.float64] | None]] = [[None] * (nl - 1) for _ in range(nl - 1)]

    dgdxp_all: list[NDArray[np.float64]] = []
    dgdvp_all: list[NDArray[np.float64]] = []
    dfdxp_all: list[NDArray[np.float64]] = []
    dfdvp_all: list[NDArray[np.float64]] = []

    for i in range(nl - 1):
        lv = M[i]
        assert lv.g is not None
        x_i = x_levels[i]
        v_i = v_levels[i]
        q_i = qp_p[i]
        u_i = qp_u[i]
        p_cur = lv.pE if lv.p_dim == 0 else lv.pE_vec + u_i @ q_i

        def _g_with_q(
            xv: NDArray[np.float64], vv: NDArray[np.float64], qv: NDArray[np.float64], _lv=lv, _u=u_i
        ) -> NDArray[np.float64]:
            p_val = _lv.pE if _lv.p_dim == 0 else _lv.pE_vec + _u @ qv
            return _as_1d(_lv.g(xv, vv, p_val, t_norm))

        def _f_with_q(
            xv: NDArray[np.float64], vv: NDArray[np.float64], qv: NDArray[np.float64], _lv=lv, _u=u_i
        ) -> NDArray[np.float64]:
            p_val = _lv.pE if _lv.p_dim == 0 else _lv.pE_vec + _u @ qv
            return _as_1d(_lv.f(xv, vv, p_val, t_norm))

        g0 = _as_1d(lv.g(x_i, v_i, p_cur, t_norm))
        f0 = _as_1d(lv.f(x_i, v_i, p_cur, t_norm))

        if bilinear and np_total > 0 and lv.p_dim > 0:
            dgdxp_i, dgdx = diff.mixed_second_derivative(
                lambda xv, qv, _v=v_i, _fn=_g_with_q: _fn(xv, _v, qv), x_i, q_i
            )
            dgdvp_i, dgdv = diff.mixed_second_derivative(
                lambda vv, qv, _x=x_i, _fn=_g_with_q: _fn(_x, vv, qv), v_i, q_i
            )
            dfdxp_i, dfdx = diff.mixed_second_derivative(
                lambda xv, qv, _v=v_i, _fn=_f_with_q: _fn(xv, _v, qv), x_i, q_i
            )
            dfdvp_i, dfdv = diff.mixed_second_derivative(
                lambda vv, qv, _x=x_i, _fn=_f_with_q: _fn(_x, vv, qv), v_i, q_i
            )
        else:
            if lv.gx is not None:
                dgdx = np.asarray(lv.gx(x_i, v_i, p_cur, t_norm), dtype=np.float64).reshape(
                    lv.l_dim, lv.n_dim
                )
            else:
                dgdx, _ = diff.jacobian(
                    lambda xv, _lv=lv, _v=v_i, _p=p_cur: _lv.g(xv, _v, _p, t_norm), x_i, f0=g0
                )

            if lv.gv is not None:
                dgdv = np.asarray(lv.gv(x_i, v_i, p_cur, t_norm), dtype=np.float64).reshape(
                    lv.l_dim, lv.m_dim
                )
            else:
                dgdv, _ = diff.jacobian(
                    lambda vv, _lv=lv, _x=x_i, _p=p_cur: _lv.g(_x, vv, _p, t_norm), v_i, f0=g0
                )

            if lv.fx is not None:
                dfdx = np.asarray(lv.fx(x_i, v_i, p_cur, t_norm), dtype=np.float64).reshape(
                    lv.n_dim, lv.n_dim
                )
            else:
                dfdx, _ = diff.jacobian(
                    lambda xv, _lv=lv, _v=v_i, _p=p_cur: _lv.f(xv, _v, _p, t_norm), x_i, f0=f0
                )

            if lv.fv is not None:
                dfdv = np.asarray(lv.fv(x_i, v_i, p_cur, t_norm), dtype=np.float64).reshape(
                    lv.n_dim, lv.m_dim
                )
            else:
                dfdv, _ = diff.jacobian(
                    lambda vv, _lv=lv, _x=x_i, _p=p_cur: _lv.f(_x, vv, _p, t_norm), v_i, f0=f0
                )

            dgdxp_i = []
            dgdvp_i = []
            dfdxp_i = []
            dfdvp_i = []

        if lv.p_dim > 0:
            if lv.gp is not None:
                dgdp = np.asarray(lv.gp(x_i, v_i, p_cur, t_norm), dtype=np.float64) @ u_i
            else:
                dgdp, _ = diff.jacobian(lambda qv, _x=x_i, _v=v_i, _fn=_g_with_q: _fn(_x, _v, qv), q_i, f0=g0)
            if lv.fp is not None:
                dfdp = np.asarray(lv.fp(x_i, v_i, p_cur, t_norm), dtype=np.float64) @ u_i
            else:
                dfdp, _ = diff.jacobian(lambda qv, _x=x_i, _v=v_i, _fn=_f_with_q: _fn(_x, _v, qv), q_i, f0=f0)
        else:
            dgdp = np.zeros((lv.l_dim, 0), dtype=np.float64)
            dfdp = np.zeros((lv.n_dim, 0), dtype=np.float64)

        dg_dv_grid[i + 1][i] = -np.eye(lv.m_dim, dtype=np.float64)
        dg_dx_grid[i][i] = dgdx
        dg_dv_grid[i][i] = dgdv
        df_dx_grid[i][i] = dfdx
        df_dv_grid[i][i] = dfdv
        df_dp_grid[i][i] = dfdp
        dg_dp_grid[i][i] = dgdp

        if bilinear and lv.p_dim > 0:
            for k in range(lv.p_dim):
                g_xp = [[None] * (nl - 1) for _ in range(nl)]
                g_vp = [[None] * (nl - 1) for _ in range(nl)]
                f_xp = [[None] * (nl - 1) for _ in range(nl - 1)]
                f_vp = [[None] * (nl - 1) for _ in range(nl - 1)]
                g_xp[i][i] = dgdxp_i[k]
                g_vp[i][i] = dgdvp_i[k]
                f_xp[i][i] = dfdxp_i[k]
                f_vp[i][i] = dfdvp_i[k]
                dgdxp_all.append(_place_block_grid(g_xp, l_sizes, n_sizes))
                dgdvp_all.append(_place_block_grid(g_vp, l_sizes, m_sizes))
                dfdxp_all.append(_place_block_grid(f_xp, n_sizes, n_sizes))
                dfdvp_all.append(_place_block_grid(f_vp, n_sizes, m_sizes))

    return _ModelDerivatives(
        dedy=np.eye(ne, ny, dtype=np.float64),
        dedc=-np.eye(ne, nc, k=nc - ne, dtype=np.float64),
        dfdy=np.zeros((nx, ny), dtype=np.float64),
        dfdc=np.zeros((nx, nc), dtype=np.float64),
        dgdx=_place_block_grid(dg_dx_grid, l_sizes, n_sizes),
        dgdv=_place_block_grid(dg_dv_grid, l_sizes, m_sizes),
        dfdx=_place_block_grid(df_dx_grid, n_sizes, n_sizes),
        dfdv=_place_block_grid(df_dv_grid, n_sizes, m_sizes),
        dgdp=_place_block_grid(dg_dp_grid, l_sizes, p_sizes),
        dfdp=_place_block_grid(df_dp_grid, n_sizes, p_sizes),
        dgdxp=dgdxp_all,
        dgdvp=dgdvp_all,
        dfdxp=dfdxp_all,
        dfdvp=dfdvp_all,
    )


def _dem_eval(
    M: list[_CompiledModelLevel],
    qu_x: list[NDArray[np.float64]],
    qu_v: list[NDArray[np.float64]],
    qu_y: list[NDArray[np.float64]],
    qu_u: list[NDArray[np.float64]],
    qp_p: list[NDArray[np.float64]],
    qp_u: list[NDArray[np.float64]],
    n_ord: int,
    d_ord: int,
    linear_mode: int,
    t_norm: float,
    diff: DiffBackend,
    cache: dict[str, _ModelDerivatives],
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Port of ``spm_DEM_eval(M, qu, qp)`` with explicit per-E-step cache."""
    nl = len(M)
    ne = sum(lv.l_dim for lv in M)
    nx = sum(lv.n_dim for lv in M)
    np_total = sum(lv.p_dim for lv in M[:-1])

    v_levels = _split_vec(qu_v[0], [lv.m_dim for lv in M[:-1]])
    x_levels = _split_vec(qu_x[0], [lv.n_dim for lv in M[:-1]])

    f_vals: list[NDArray[np.float64]] = []
    g_vals: list[NDArray[np.float64]] = []
    for i in range(nl - 1):
        lv = M[i]
        assert lv.g is not None
        p_cur = lv.pE if lv.p_dim == 0 else lv.pE_vec + qp_u[i] @ qp_p[i]
        f_vals.append(_as_1d(lv.f(x_levels[i], v_levels[i], p_cur, t_norm)))
        g_vals.append(_as_1d(lv.g(x_levels[i], v_levels[i], p_cur, t_norm)))

    if linear_mode == 0:
        D = _dem_eval_diff(x_levels, v_levels, qp_p, qp_u, M, t_norm, diff, bilinear=True)
    elif linear_mode == 1:
        if "D" not in cache:
            D = _dem_eval_diff(x_levels, v_levels, qp_p, qp_u, M, t_norm, diff, bilinear=True)
            D.x_ref = qu_x[0].copy()
            D.v_ref = qu_v[0].copy()
            cache["D"] = D
        else:
            D_base = cache["D"]
            assert D_base.x_ref is not None and D_base.v_ref is not None
            dx = qu_x[0] - D_base.x_ref
            dv = qu_v[0] - D_base.v_ref
            dgdp = D_base.dgdp.copy()
            dfdp = D_base.dfdp.copy()
            for p_idx in range(np_total):
                dgdp[:, p_idx] = D_base.dgdp[:, p_idx] + D_base.dgdxp[p_idx] @ dx + D_base.dgdvp[p_idx] @ dv
                if nx > 0:
                    dfdp[:, p_idx] = (
                        D_base.dfdp[:, p_idx] + D_base.dfdxp[p_idx] @ dx + D_base.dfdvp[p_idx] @ dv
                    )
            D = _ModelDerivatives(
                dedy=D_base.dedy,
                dedc=D_base.dedc,
                dfdy=D_base.dfdy,
                dfdc=D_base.dfdc,
                dgdx=D_base.dgdx,
                dgdv=D_base.dgdv,
                dfdx=D_base.dfdx,
                dfdv=D_base.dfdv,
                dgdp=dgdp,
                dfdp=dfdp,
                dgdxp=D_base.dgdxp,
                dgdvp=D_base.dgdvp,
                dfdxp=D_base.dfdxp,
                dfdvp=D_base.dfdvp,
            )
    elif linear_mode == 4:
        if "D" not in cache:
            D = _dem_eval_diff(x_levels, v_levels, qp_p, qp_u, M, t_norm, diff, bilinear=True)
            cache["D"] = D
        else:
            D_prev = cache["D"]
            D_new = _dem_eval_diff(x_levels, v_levels, qp_p, qp_u, M, t_norm, diff, bilinear=False)
            D = _ModelDerivatives(
                dedy=D_new.dedy,
                dedc=D_new.dedc,
                dfdy=D_new.dfdy,
                dfdc=D_new.dfdc,
                dgdx=D_new.dgdx,
                dgdv=D_new.dgdv,
                dfdx=D_new.dfdx,
                dfdv=D_new.dfdv,
                dgdp=D_new.dgdp,
                dfdp=D_new.dfdp,
                dgdxp=D_prev.dgdxp,
                dgdvp=D_prev.dgdvp,
                dfdxp=D_prev.dfdxp,
                dfdvp=D_prev.dfdvp,
            )
    else:
        raise NotImplementedError(f"ADEMOptions.linear={linear_mode} is not supported; use 0, 1, or 4.")

    # Generalized prediction errors Ev (length n*ne) and Ex (length n*nx)
    Ev = [np.zeros((ne,), dtype=np.float64) for _ in range(n_ord)]
    Ex = [np.zeros((nx,), dtype=np.float64) for _ in range(n_ord)]

    Ev[0] = _concat_vecs([qu_y[0], qu_v[0]]) - _concat_vecs([*g_vals, qu_u[0]])
    for i in range(1, n_ord):
        Ev[i] = D.dedy @ qu_y[i] + D.dedc @ qu_u[i] - D.dgdx @ qu_x[i] - D.dgdv @ qu_v[i]

    if n_ord >= 2 and nx > 0:
        Ex[0] = qu_x[1] - _concat_vecs(f_vals)
        for i in range(1, n_ord - 1):
            Ex[i] = qu_x[i + 1] - D.dfdx @ qu_x[i] - D.dfdv @ qu_v[i]

    E = _concat_vecs([*Ev, *Ex])

    # Parameter error derivatives across generalized orders
    dgdp_blocks = [D.dgdp]
    dfdp_blocks = [D.dfdp]
    for i in range(1, n_ord):
        g_i = np.zeros_like(D.dgdp)
        f_i = np.zeros_like(D.dfdp)
        for p_idx in range(np_total):
            g_i[:, p_idx] = D.dgdxp[p_idx] @ qu_x[i] + D.dgdvp[p_idx] @ qu_v[i]
            if nx > 0:
                f_i[:, p_idx] = D.dfdxp[p_idx] @ qu_x[i] + D.dfdvp[p_idx] @ qu_v[i]
        dgdp_blocks.append(g_i)
        dfdp_blocks.append(f_i)

    I_nn = np.eye(n_ord, n_ord, dtype=np.float64)
    I_nd = np.eye(n_ord, d_ord, dtype=np.float64)
    I_nn_shift = np.eye(n_ord, n_ord, k=1, dtype=np.float64)

    dedy_k = np.kron(I_nn, D.dedy)
    dedc_k = np.kron(I_nd, D.dedc)
    dfdy_k = np.kron(I_nn, D.dfdy)
    dfdc_k = np.kron(I_nd, D.dfdc)
    dgdx_k = np.kron(I_nn, D.dgdx)
    dgdv_k = np.kron(I_nd, D.dgdv)
    dfdv_k = np.kron(I_nd, D.dfdv)
    dfdx_k = np.kron(I_nn, D.dfdx) - np.kron(I_nn_shift, np.eye(nx, dtype=np.float64))

    dE_dy = np.vstack([dedy_k, dfdy_k])
    dE_dc = np.vstack([dedc_k, dfdc_k])
    dE_dp = (
        -np.vstack([*dgdp_blocks, *dfdp_blocks])
        if np_total > 0
        else np.zeros((n_ord * (ne + nx), 0), dtype=np.float64)
    )
    dE_du = -np.block([[dgdx_k, dgdv_k], [dfdx_k, dfdv_k]])

    dE_dup: list[NDArray[np.float64]] = []
    for p_idx in range(np_total):
        gxp = np.kron(I_nn, D.dgdxp[p_idx])
        gvp = np.kron(I_nd, D.dgdvp[p_idx])
        fxp = np.kron(I_nn, D.dfdxp[p_idx])
        fvp = np.kron(I_nd, D.dfdvp[p_idx])
        dE_dup.append(-np.block([[gxp, gvp], [fxp, fvp]]))

    # spm_cell_swap: dE.dpu[u_idx] has shape (n_err, np_total) with col p = dE_dup[p][:, u_idx]
    nu = dE_du.shape[1]
    dE_dpu: list[NDArray[np.float64]] = []
    if np_total > 0:
        stacked = np.stack(dE_dup, axis=-1)  # (n_err, nu, np_total)
        dE_dpu = [stacked[:, u_idx, :] for u_idx in range(nu)]

    return E, {
        "dy": dE_dy,
        "dc": dE_dc,
        "dp": dE_dp,
        "du": dE_du,
        "dup": dE_dup,
        "dpu": dE_dpu,
    }


def solve_adem(
    problem: ADEMProblem,
    *,
    diff: DiffKind = "finite_diff",
    rng: np.random.Generator | None = None,
) -> ADEMResult:
    """Solve a continuous active inference problem via generalized filtering (port of spm_ADEM)."""
    diff_backend = resolve_diff_backend(diff)
    M = _compile_model(problem.M)
    G = _compile_process(problem.G)

    # Pre-compile reusable JIT Jacobians once per level when using JAX autodiff
    if isinstance(diff_backend, JaxAutodiffBackend):
        for i in range(len(G) - 1):
            lv_g = G[i]
            assert lv_g.g is not None
            P_g = lv_g.pE
            if lv_g.gx is None and lv_g.n_dim > 0:
                _jgx = diff_backend.compile_jacobian(
                    lambda x, v, a, t, _fn=lv_g.g, _P=P_g: _fn(x, v, a, _P, t), argnum=0
                )
                lv_g.gx = lambda x, v, a, P, t, _j=_jgx: _j(x, v, a, t)
            if lv_g.gv is None and lv_g.m_dim > 0:
                _jgv = diff_backend.compile_jacobian(
                    lambda x, v, a, t, _fn=lv_g.g, _P=P_g: _fn(x, v, a, _P, t), argnum=1
                )
                lv_g.gv = lambda x, v, a, P, t, _j=_jgv: _j(x, v, a, t)
            if lv_g.ga is None and G[i + 1].k_dim > 0:
                _jga = diff_backend.compile_jacobian(
                    lambda x, v, a, t, _fn=lv_g.g, _P=P_g: _fn(x, v, a, _P, t), argnum=2
                )
                lv_g.ga = lambda x, v, a, P, t, _j=_jga: _j(x, v, a, t)
            if lv_g.n_dim > 0:
                if lv_g.fx is None:
                    _jfx = diff_backend.compile_jacobian(
                        lambda x, v, a, t, _fn=lv_g.f, _P=P_g: _fn(x, v, a, _P, t), argnum=0
                    )
                    lv_g.fx = lambda x, v, a, P, t, _j=_jfx: _j(x, v, a, t)
                if lv_g.fv is None and lv_g.m_dim > 0:
                    _jfv = diff_backend.compile_jacobian(
                        lambda x, v, a, t, _fn=lv_g.f, _P=P_g: _fn(x, v, a, _P, t), argnum=1
                    )
                    lv_g.fv = lambda x, v, a, P, t, _j=_jfv: _j(x, v, a, t)
                if lv_g.fa is None and G[i + 1].k_dim > 0:
                    _jfa = diff_backend.compile_jacobian(
                        lambda x, v, a, t, _fn=lv_g.f, _P=P_g: _fn(x, v, a, _P, t), argnum=2
                    )
                    lv_g.fa = lambda x, v, a, P, t, _j=_jfa: _j(x, v, a, t)

        for i in range(len(M) - 1):
            lv_m = M[i]
            assert lv_m.g is not None
            if lv_m.pC.size == 0 or not np.any(lv_m.pC):
                P_m = lv_m.pE
                if lv_m.gx is None and lv_m.n_dim > 0:
                    _jmx = diff_backend.compile_jacobian(
                        lambda x, v, t, _fn=lv_m.g, _P=P_m: _fn(x, v, _P, t), argnum=0
                    )
                    lv_m.gx = lambda x, v, P, t, _j=_jmx: _j(x, v, t)
                if lv_m.gv is None and lv_m.m_dim > 0:
                    _jmv = diff_backend.compile_jacobian(
                        lambda x, v, t, _fn=lv_m.g, _P=P_m: _fn(x, v, _P, t), argnum=1
                    )
                    lv_m.gv = lambda x, v, P, t, _j=_jmv: _j(x, v, t)
                if lv_m.n_dim > 0:
                    if lv_m.fx is None:
                        _jmfx = diff_backend.compile_jacobian(
                            lambda x, v, t, _fn=lv_m.f, _P=P_m: _fn(x, v, _P, t), argnum=0
                        )
                        lv_m.fx = lambda x, v, P, t, _j=_jmfx: _j(x, v, t)
                    if lv_m.fv is None and lv_m.m_dim > 0:
                        _jmfv = diff_backend.compile_jacobian(
                            lambda x, v, t, _fn=lv_m.f, _P=P_m: _fn(x, v, _P, t), argnum=1
                        )
                        lv_m.fv = lambda x, v, P, t, _j=_jmfv: _j(x, v, t)

    nl = len(M)
    if len(G) != nl:
        raise ValueError(f"Hierarchy depth mismatch: M has {nl} levels, G has {len(G)} levels.")

    C_arr = np.asarray(problem.C, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    if C_arr.shape[0] != G[-1].l_dim and C_arr.shape[1] == G[-1].l_dim:
        C_arr = C_arr.T
    if C_arr.shape[0] != G[-1].l_dim:
        raise ValueError(f"C shape {C_arr.shape} incompatible with G[-1].l_dim={G[-1].l_dim}.")
    nY = C_arr.shape[1]

    if problem.U is None:
        U_arr = np.zeros((M[-1].l_dim, nY), dtype=np.float64)
    else:
        U_arr = np.asarray(problem.U, dtype=np.float64)
        if U_arr.ndim == 1:
            U_arr = U_arr.reshape(1, -1)
        if U_arr.shape[0] != M[-1].l_dim and U_arr.shape[1] == M[-1].l_dim:
            U_arr = U_arr.T
        if U_arr.shape != (M[-1].l_dim, nY):
            raise ValueError(f"U shape {U_arr.shape} incompatible with (M[-1].l_dim={M[-1].l_dim}, nY={nY}).")

    nx = sum(lv.n_dim for lv in M)
    nv = sum(lv.m_dim for lv in M)
    ny = M[0].l_dim
    nc = M[-1].l_dim

    gr = sum(lv.l_dim for lv in G)
    ga = sum(lv.k_dim for lv in G)
    gx = sum(lv.n_dim for lv in G)
    gy = G[0].l_dim
    na = ga

    opts = problem.options
    E_n = opts.n if opts.n is not None else (6 if nx > 0 else 0)
    E_d = opts.d if opts.d is not None else (2 if nx > 0 else 0)
    E_d = min(E_d, E_n)
    E_s = opts.s if opts.s is not None else (0.5 if nx > 0 else 0.0)
    dt = float(opts.dt)

    d_ord = E_d + 1
    n_ord = E_n + 1
    nu = nv * d_ord + nx * n_ord

    if nY < E_n:
        raise ValueError(f"Time-series length N={nY} must be >= embedding order E.n={E_n}.")

    # Generalized precision (roughness)
    iV, _ = generalized_precision(n_ord, E_s, form=opts.form)
    iG_time, _ = generalized_precision(n_ord, E_s, form=opts.form)

    if opts.Ta is not None:
        nG = float(np.linalg.norm(iG_time))
        iG_time = iG_time @ delay_operator(n_ord, -opts.Ta)
        iG_time = iG_time * (nG / float(np.linalg.norm(iG_time)))

    Ty_mat: NDArray[np.float64] | None = None
    if opts.Ty is not None:
        Ty_mat = np.kron(delay_operator(n_ord, -opts.Ty), np.eye(ny, dtype=np.float64))

    # ReML precision components Q
    q0_blocks = [np.zeros((lv.l_dim, lv.l_dim), dtype=np.float64) for lv in M]
    r0_blocks = [np.zeros((lv.n_dim, lv.n_dim), dtype=np.float64) for lv in M]
    Q0_zero = np.kron(iV, _blkdiag_dense(q0_blocks))
    R0_zero = np.kron(iV, _blkdiag_dense(r0_blocks))
    Q_comps: list[NDArray[np.float64]] = []
    for i, lv in enumerate(M):
        for q_comp in lv.Q:
            qb = [b.copy() for b in q0_blocks]
            qb[i] = q_comp
            Q_comps.append(_blkdiag_dense([np.kron(iV, _blkdiag_dense(qb)), R0_zero]))
        for r_comp in lv.R:
            rb = [b.copy() for b in r0_blocks]
            rb[i] = r_comp
            Q_comps.append(_blkdiag_dense([Q0_zero, np.kron(iV, _blkdiag_dense(rb))]))

    # Fixed precisions Qp
    Q0_fix = np.kron(iV, _blkdiag_dense([lv.V for lv in M]))
    R0_fix = np.kron(iV, _blkdiag_dense([lv.W for lv in M]))
    Qp = _blkdiag_dense([Q0_fix, R0_fix])
    nh = len(Q_comps)

    # Empirical prior mask iR (matches spm_ADEM.m lines 251-252)
    iR_diag = np.concatenate([np.zeros(ny), np.ones(nv), np.ones(nx)])
    iR = np.kron(np.eye(n_ord, dtype=np.float64), np.diag(iR_diag))

    # Action precision gain iG
    q0_act = [b.copy() for b in q0_blocks]
    q0_act[0] = G[0].U
    iG = _blkdiag_dense(
        [np.kron(iG_time, _blkdiag_dense(q0_act)), np.kron(iG_time, _blkdiag_dense(r0_blocks))]
    )

    # Action restriction matrix R
    R_mask: NDArray[np.float64] | float
    if G[0].R is None:
        R_mask = 1.0
    else:
        R_raw = G[0].R
        if R_raw.shape == (ny, na):
            R_base = np.zeros((gr, na), dtype=np.float64)
            R_base[:ny, :] = R_raw
            R_mask = np.kron(np.eye(n_ord, 1, k=0, dtype=np.float64), R_base)
        elif opts.spm_compat_R:
            R_mask = 1.0
        else:
            raise ValueError(
                f"G[0].R shape {R_raw.shape} does not match (ny={ny}, na={na}). "
                "Pass R=None for unrestricted actions or set options.spm_compat_R=True."
            )

    aP = G[0].aP
    xP = _blkdiag_dense([lv.xP for lv in M])
    Px = np.kron(iV[:n_ord, :n_ord], np.eye(nx, dtype=np.float64) * float(np.exp(-8.0)) + xP)
    Pv = np.kron(iV[:d_ord, :d_ord], np.eye(nv, dtype=np.float64) * float(np.exp(-8.0)))
    Pa = np.eye(na, dtype=np.float64) * aP
    Pu = _blkdiag_dense([Px, Pv])

    # Hyperpriors
    ph_h = _concat_vecs([*[lv.hE for lv in M], *[lv.gE for lv in M]])
    ph_c = _blkdiag_dense([*[lv.hC for lv in M], *[lv.gC for lv in M]])
    qh_h = ph_h.copy()
    qh_c = ph_c.copy()
    ph_ic = spm_inv(ph_c)

    # Reduced parameter basis via spm_svd
    qp_u: list[NDArray[np.float64]] = []
    qp_p: list[NDArray[np.float64]] = []
    qp_e_list: list[NDArray[np.float64]] = []
    pp_c_blocks: list[NDArray[np.float64]] = []
    for i in range(nl - 1):
        lv = M[i]
        u_i, _, _ = spm_svd(lv.pC)
        lv.p_dim = u_i.shape[1]
        qp_u.append(u_i)
        p_zero = np.zeros((lv.p_dim,), dtype=np.float64)
        qp_p.append(p_zero)
        pp_c_blocks.append(u_i.T @ lv.pC @ u_i if lv.p_dim > 0 else np.zeros((0, 0), dtype=np.float64))
        if lv.P_init is not None and lv.p_dim > 0:
            qp_e_list.append(p_zero + u_i.T @ (lv.P_init - lv.pE_vec))
        else:
            qp_e_list.append(p_zero.copy())

    Up = _blkdiag_dense(qp_u)
    np_total = sum(lv.p_dim for lv in M[:-1])
    pp_c = _blkdiag_dense(pp_c_blocks)
    pp_ic = spm_inv(pp_c)
    qp_e = _concat_vecs(qp_e_list)
    qp_c = np.zeros((np_total, np_total), dtype=np.float64)

    # Generalized derivative shift operators
    Dx_q = np.kron(np.eye(n_ord, n_ord, k=1, dtype=np.float64), np.eye(nx, dtype=np.float64))
    Dv_q = np.kron(np.eye(d_ord, d_ord, k=1, dtype=np.float64), np.eye(nv, dtype=np.float64))
    Dc_q = np.kron(np.eye(d_ord, d_ord, k=1, dtype=np.float64), np.eye(nc, dtype=np.float64))
    Da_q = np.zeros((na, na), dtype=np.float64)
    Du = _blkdiag_dense([Dx_q, Dv_q])
    Dq = _blkdiag_dense([Dx_q, Dv_q, Dc_q, Da_q])

    Dx_p = np.kron(np.eye(n_ord, n_ord, k=1, dtype=np.float64), np.eye(gx, dtype=np.float64))
    Dv_p = np.kron(np.eye(n_ord, n_ord, k=1, dtype=np.float64), np.eye(gr, dtype=np.float64))
    Dp = _blkdiag_dense([Dv_p, Dx_p, Dv_p, Dx_p])
    dfdw = np.kron(np.eye(n_ord, dtype=np.float64), np.eye(gx, dtype=np.float64))
    dydv = np.kron(np.eye(n_ord, dtype=np.float64), np.eye(gy, gr, dtype=np.float64))

    dVdc = np.zeros((d_ord * nc,), dtype=np.float64)
    dWdu = np.zeros((nu,), dtype=np.float64)
    dWduu = np.zeros((nu, nu), dtype=np.float64)

    nE = 1 if (np_total == 0 and nh == 0) else opts.nE
    nM = opts.nM

    # Process innovations
    z_list, w_list = smooth_innovations(
        [lv.V for lv in G],
        [lv.W for lv in G],
        nY,
        E_s,
        dt=dt,
        rng=rng,
    )
    z_list[-1] = C_arr + z_list[-1]
    Z_mat = (
        np.vstack([z for z in z_list if z.shape[0] > 0]) if gr > 0 else np.zeros((0, nY), dtype=np.float64)
    )
    W_mat = (
        np.vstack([w for w in w_list if w.shape[0] > 0]) if gx > 0 else np.zeros((0, nY), dtype=np.float64)
    )
    a0_vec = _concat_vecs([lv.a for lv in G])

    # Initial generalized state templates
    def _init_states() -> dict[str, list[NDArray[np.float64]]]:
        qu_x = [np.zeros((nx,), dtype=np.float64) for _ in range(n_ord)]
        qu_v = [np.zeros((nv,), dtype=np.float64) for _ in range(n_ord)]
        qu_a = [np.zeros((na,), dtype=np.float64)]
        qu_y = [np.zeros((ny,), dtype=np.float64) for _ in range(n_ord)]
        qu_u = [np.zeros((nc,), dtype=np.float64) for _ in range(n_ord)]
        pu_v = [np.zeros((gr,), dtype=np.float64) for _ in range(n_ord)]
        pu_x = [np.zeros((gx,), dtype=np.float64) for _ in range(n_ord)]
        pu_z = [np.zeros((gr,), dtype=np.float64) for _ in range(n_ord)]
        pu_w = [np.zeros((gx,), dtype=np.float64) for _ in range(n_ord)]

        qu_x[0] = _concat_vecs([lv.x for lv in M[:-1]])
        qu_v[0] = _concat_vecs([lv.v for lv in M[1:]])
        qu_a[0] = a0_vec.copy()
        pu_x[0] = _concat_vecs([lv.x for lv in G])
        pu_v[0] = _concat_vecs([lv.v for lv in G])
        return {
            "qu_x": qu_x,
            "qu_v": qu_v,
            "qu_a": qu_a,
            "qu_y": qu_y,
            "qu_u": qu_u,
            "pu_v": pu_v,
            "pu_x": pu_x,
            "pu_z": pu_z,
            "pu_w": pu_w,
        }

    st = _init_states()
    te = 2.0
    F_hist: list[float] = []
    F_best = -np.inf
    J_trace: NDArray[np.float64] | None = np.zeros((nY,), dtype=np.float64) if nE == 1 else None

    best_QU: ADEMPosteriorStates | None = None
    best_PU: ADEMProcessStates | None = None
    best_qp_e = qp_e.copy()
    best_qp_c = qp_c.copy()
    best_qh_h = qh_h.copy()
    best_qh_c = qh_c.copy()

    # Keep saved step-0 states across E-steps (matching spm_ADEM.m lines 433-436)
    first_qu_snapshot: dict[str, list[NDArray[np.float64]]] | None = None
    prev_actions_all: list[NDArray[np.float64]] = []

    g_l_sizes = [lv.l_dim for lv in G]
    g_n_sizes = [lv.n_dim for lv in G]
    g_k_sizes = [lv.k_dim for lv in G]
    m_l_sizes = [lv.l_dim for lv in M]
    m_n_sizes = [lv.n_dim for lv in M[:-1]]
    m_m_sizes = [lv.m_dim for lv in M[:-1]]

    I_n_1_shift = np.eye(n_ord, 1, k=1, dtype=np.float64)
    I_n_n_shift = np.eye(n_ord, n_ord, k=1, dtype=np.float64)
    I_n_1_zero = np.eye(n_ord, 1, k=0, dtype=np.float64)
    I_n_n_zero = np.eye(n_ord, n_ord, k=0, dtype=np.float64)

    for iE in range(nE):
        eval_cache: dict[str, _ModelDerivatives] = {}

        dFdp = np.zeros((np_total,), dtype=np.float64)
        dFdpp = np.zeros((np_total, np_total), dtype=np.float64)
        EE = np.zeros((Qp.shape[0], Qp.shape[0]), dtype=np.float64)
        ECE = np.zeros((Qp.shape[0], Qp.shape[0]), dtype=np.float64)
        EiSE = 0.0
        qp_ic = np.zeros((np_total, np_total), dtype=np.float64)
        Hqu_c = 0.0

        iS = Qp.copy()
        for h_idx in range(nh):
            iS = iS + Q_comps[h_idx] * float(np.exp(qh_h[h_idx]))
        iP = iR @ iS @ iR

        if first_qu_snapshot is not None:
            st = {k: [arr.copy() for arr in v] for k, v in first_qu_snapshot.items()}

        step_qE: list[NDArray[np.float64]] = []
        step_qC: list[NDArray[np.float64]] = []
        step_pC: list[NDArray[np.float64]] = []
        step_qU: list[dict[str, list[NDArray[np.float64]]]] = []
        step_pU: list[dict[str, list[NDArray[np.float64]]]] = []

        # D-Step over nY samples
        for iY in range(1, nY + 1):
            t_norm = iY / nY

            # Action history A (na x len) matching spm_ADEM.m line 448
            if iY == 1 and not prev_actions_all:
                A_mat = a0_vec.reshape(na, 1) if na > 0 else np.zeros((0, 1), dtype=np.float64)
            elif iE == 0:
                cols = [s["qu_a"][0] for s in step_qU] + [st["qu_a"][0]]
                A_mat = np.column_stack(cols) if na > 0 else np.zeros((0, len(cols)), dtype=np.float64)
            else:
                cols = [s["qu_a"][0] for s in step_qU] + prev_actions_all[len(step_qU) :] + [st["qu_a"][0]]
                A_mat = np.column_stack(cols) if na > 0 else np.zeros((0, len(cols)), dtype=np.float64)

            st["pu_z"] = temporal_embed(Z_mat, n_ord, iY, dt=1.0)
            st["pu_w"] = temporal_embed(W_mat, n_ord, iY, dt=1.0)
            pu_a = temporal_embed(A_mat, n_ord, iY, dt=1.0)
            st["qu_u"] = temporal_embed(U_arr, n_ord, iY, dt=1.0)

            # Evaluate generative process
            st["pu_v"], st["pu_x"], dg, df = _adem_diff(
                G,
                st["pu_v"],
                st["pu_x"],
                pu_a,
                st["pu_z"],
                st["pu_w"],
                n_ord,
                t_norm,
                diff_backend,
            )

            # Pass level-0 process response to qu.y
            for k in range(n_ord):
                st["qu_y"][k] = st["pu_v"][k][:gy].copy()

            if Ty_mat is not None:
                y_flat = Ty_mat @ _concat_vecs(st["qu_y"])
                st["qu_y"] = [y_flat[k * ny : (k + 1) * ny] for k in range(n_ord)]

            # Evaluate generative model
            E_vec, dE = _dem_eval(
                M,
                st["qu_x"],
                st["qu_v"],
                st["qu_y"],
                st["qu_u"],
                qp_p,
                qp_u,
                n_ord,
                d_ord,
                opts.linear,
                t_norm,
                diff_backend,
                eval_cache,
            )

            # Conditional covariances
            dE_du = dE["du"]
            qu_c = spm_inv(dE_du.T @ iS @ dE_du + Pu)
            pu_c = spm_inv(dE_du.T @ iP @ dE_du + Pu)
            Hqu_c += spm_logdet(qu_c)

            # Save snapshot BEFORE D-step integration (matching spm_ADEM.m lines 488-492)
            step_qE.append(E_vec.copy())
            step_qC.append(qu_c)
            step_pC.append(pu_c)
            step_qU.append(
                {
                    "qu_x": [arr.copy() for arr in st["qu_x"]],
                    "qu_v": [arr.copy() for arr in st["qu_v"]],
                    "qu_y": [arr.copy() for arr in st["qu_y"]],
                    "qu_u": [arr.copy() for arr in st["qu_u"]],
                    "qu_a": [arr.copy() for arr in st["qu_a"]],
                }
            )
            step_pU.append(
                {
                    "pu_v": [arr.copy() for arr in st["pu_v"]],
                    "pu_x": [arr.copy() for arr in st["pu_x"]],
                    "pu_z": [arr.copy() for arr in st["pu_z"]],
                    "pu_w": [arr.copy() for arr in st["pu_w"]],
                }
            )
            if iY == 1 and first_qu_snapshot is None:
                first_qu_snapshot = {k: [arr.copy() for arr in v] for k, v in st.items()}

            if nh > 0:
                ECEu = dE_du @ qu_c @ dE_du.T
                ECEp = dE["dp"] @ qp_c @ dE["dp"].T if np_total > 0 else 0.0
                ECE = ECE + ECEu + ECEp

            # Parameter uncertainty correction
            if np_total > 0:
                dE_dpu = dE["dpu"]
                n_err = E_vec.size
                CJp = np.empty((np_total * n_err, nu), dtype=np.float64)
                dEdpu_mat = np.empty((np_total * n_err, nu), dtype=np.float64)
                for u_idx in range(nu):
                    CJp[:, u_idx] = (qp_c @ dE_dpu[u_idx].T @ iS).reshape(-1, order="F")
                    dEdpu_mat[:, u_idx] = dE_dpu[u_idx].T.reshape(-1, order="F")
                dWdu = CJp.T @ dE["dp"].T.reshape(-1, order="F")
                dWduu = CJp.T @ dEdpu_mat

            # Tensor products for process Jacobian
            Dgda = np.kron(I_n_1_shift, dg["da"])
            Dgdv = np.kron(I_n_n_shift, dg["dv"])
            Dgdx = np.kron(I_n_n_shift, dg["dx"])
            dfda_k = np.kron(I_n_1_zero, df["da"])
            dfdv_k = np.kron(I_n_n_zero, df["dv"])
            dfdx_k = np.kron(I_n_n_zero, df["dx"])
            dgda_k = np.kron(I_n_1_zero, dg["da"])
            dgdx_k = np.kron(I_n_n_zero, dg["dx"])

            if gx > 0:
                Dfdx = np.zeros((n_ord * gx, n_ord * gx), dtype=np.float64)
                df_pow = np.eye(gx, dtype=np.float64)
                for k_pow in range(1, n_ord + 1):
                    Dfdx += np.kron(np.eye(n_ord, n_ord, k=-k_pow, dtype=np.float64), df_pow)
                    df_pow = df_pow @ df["dx"]
            else:
                Dfdx = np.zeros((0, 0), dtype=np.float64)

            dE_dv = dE["dy"] @ dydv
            dE_da = dE_dv @ ((dgda_k + dgdx_k @ Dfdx @ dfda_k) * R_mask)

            # First & second derivatives of variational free energy
            qu_xv = _concat_vecs([*st["qu_x"][:n_ord], *st["qu_v"][:d_ord]])
            dVdu = -dE_du.T @ (iS @ E_vec) - Pu @ qu_xv - 0.5 * dWdu
            dVda = -dE_da.T @ (iG @ E_vec) - Pa @ st["qu_a"][0]

            dVduu = -dE_du.T @ iS @ dE_du - Pu - 0.5 * dWduu
            dVdaa = -dE_da.T @ iG @ dE_da - Pa
            dVduv = -dE_du.T @ iS @ dE_dv
            dVduc = -dE_du.T @ iS @ dE["dc"]
            dVdua = -dE_du.T @ iS @ dE_da
            dVdav = -dE_da.T @ iG @ dE_dv
            dVdau = -dE_da.T @ iG @ dE_du
            dVdac = -dE_da.T @ iG @ dE["dc"]

            # Assemble joint D-step state, gradient, and variational flow Jacobian
            p_vec = _concat_vecs(
                [*st["pu_v"][:n_ord], *st["pu_x"][:n_ord], *st["pu_z"][:n_ord], *st["pu_w"][:n_ord]]
            )
            q_vec = _concat_vecs(
                [*st["qu_x"][:n_ord], *st["qu_v"][:d_ord], *st["qu_u"][:d_ord], st["qu_a"][0]]
            )
            u_vec = _concat_vecs([p_vec, q_vec])

            dFdu = _concat_vecs([Dp @ p_vec, _concat_vecs([dVdu, dVdc, dVda]) + Dq @ q_vec])

            blk_sizes = [n_ord * gr, n_ord * gx, n_ord * gr, n_ord * gx, nu, d_ord * nc, na]
            grid: list[list[NDArray[np.float64] | None]] = [
                [Dgdv, Dgdx, Dv_p, None, None, None, Dgda],
                [dfdv_k, dfdx_k, None, dfdw, None, None, dfda_k],
                [None, None, Dv_p, None, None, None, None],
                [None, None, None, Dx_p, None, None, None],
                [dVduv, None, None, None, Du + dVduu, dVduc, dVdua],
                [None, None, None, None, None, Dc_q, None],
                [dVdav, None, None, None, dVdau, dVdac, dVdaa],
            ]
            dFduu = _place_block_grid(grid, blk_sizes, blk_sizes)

            du = local_linearize(dFduu, dFdu, dt)
            u_new = u_vec + du

            # Unpack updated states (preserving pu.z, pu.w, qu.u untouched)
            parts = _split_vec(u_new, blk_sizes)
            st["pu_v"] = [parts[0][k * gr : (k + 1) * gr] for k in range(n_ord)]
            st["pu_x"] = [parts[1][k * gx : (k + 1) * gx] for k in range(n_ord)]
            qu_x_new = parts[4][: n_ord * nx]
            qu_v_new = parts[4][n_ord * nx :]
            st["qu_x"] = [qu_x_new[k * nx : (k + 1) * nx] for k in range(n_ord)]
            for k in range(d_ord):
                st["qu_v"][k] = qu_v_new[k * nv : (k + 1) * nv]
            st["qu_a"] = [parts[6]]

            # Accumulate E-step gradients
            if np_total > 0:
                n_err = E_vec.size
                CJu = np.empty((nu * n_err, np_total), dtype=np.float64)
                dEdup_mat = np.empty((nu * n_err, np_total), dtype=np.float64)
                for p_idx in range(np_total):
                    CJu[:, p_idx] = (qu_c @ dE["dup"][p_idx].T @ iS).reshape(-1, order="F")
                    dEdup_mat[:, p_idx] = dE["dup"][p_idx].T.reshape(-1, order="F")
                dWdp = CJu.T @ dE_du.T.reshape(-1, order="F")
                dWdpp = CJu.T @ dEdup_mat
                dFdp = dFdp - 0.5 * dWdp - dE["dp"].T @ (iS @ E_vec)
                dFdpp = dFdpp - 0.5 * dWdpp - dE["dp"].T @ iS @ dE["dp"]
                qp_ic = qp_ic + dE["dp"].T @ iS @ dE["dp"]

            EiSE += float(E_vec @ (iS @ E_vec))
            if nh > 0:
                EE = EE + np.outer(E_vec, E_vec)

            if nE == 1 and J_trace is not None:
                # Exact spm_ADEM.m lines 630-632
                J_trace[iY - 1] = -0.5 * float(E_vec @ (iS @ E_vec)) + spm_logdet(qu_c) + 0.5 * spm_logdet(iS)

        prev_actions_all = [s["qu_a"][0].copy() for s in step_qU]

        # E-step: parameter update
        dFdp = dFdp - pp_ic @ qp_e
        dFdpp = dFdpp - pp_ic
        qp_ic = qp_ic + pp_ic
        qp_c = spm_inv(qp_ic)
        dp = (
            local_linearize(dFdpp, dFdp, RegularizedStep(te))
            if np_total > 0
            else np.zeros((0,), dtype=np.float64)
        )
        qp_e = qp_e + dp
        qp_p = _split_vec(qp_e, [lv.p_dim for lv in M[:-1]])

        # M-step: hyperparameter ReML updates
        mh = np.zeros((nh,), dtype=np.float64)
        qh_e = qh_h - ph_h
        for _ in range(nM):
            if nh == 0:
                break
            iS = Qp.copy()
            for h_idx in range(nh):
                iS = iS + Q_comps[h_idx] * float(np.exp(qh_h[h_idx]))
            S_mat = spm_inv(iS)
            dS = ECE + EE - S_mat * nY

            dPdh = [Q_comps[h_idx] * float(np.exp(qh_h[h_idx])) for h_idx in range(nh)]
            dFdh = np.array(
                [-0.5 * float(np.trace(dPdh[h_idx] @ dS)) for h_idx in range(nh)], dtype=np.float64
            )
            dFdhh = np.empty((nh, nh), dtype=np.float64)
            for h1 in range(nh):
                for h2 in range(nh):
                    dFdhh[h1, h2] = -0.5 * float(np.trace(dPdh[h1] @ S_mat @ dPdh[h2] @ S_mat) * nY)

            qh_e = qh_h - ph_h
            dFdh = dFdh - ph_ic @ qh_e
            dFdhh = dFdhh - ph_ic

            dh = local_linearize(dFdhh, dFdh)
            qh_h = qh_h + dh
            mh = mh + dh
            qh_c = -spm_inv(dFdhh)
            if float(dFdh @ dh) < 1e-2 or float(np.sum(np.abs(dh))) < float(np.exp(-8.0)):
                break

        # Objective L (negative free energy)
        L = (
            -0.5 * EiSE
            - 0.5 * float(qp_e @ (pp_ic @ qp_e))
            - 0.5 * float(qh_e @ (ph_ic @ qh_e))
            + 0.5 * Hqu_c
            + 0.5 * spm_logdet(qp_c)
            + 0.5 * spm_logdet(qh_c)
            - 0.5 * spm_logdet(pp_c)
            - 0.5 * spm_logdet(ph_c)
            + 0.5 * spm_logdet(iS) * nY
            - 0.5 * n_ord * ny * nY * float(np.log(2.0 * np.pi))
        )

        if L > F_best or iE < 2:
            # Pack per-level trajectories matching spm_ADEM.m lines 728-774
            PU_v = [np.zeros((s, nY), dtype=np.float64) for s in g_l_sizes]
            PU_z = [np.zeros((s, nY), dtype=np.float64) for s in g_l_sizes]
            PU_x = [np.zeros((s, nY), dtype=np.float64) for s in g_n_sizes]
            PU_w = [np.zeros((s, nY), dtype=np.float64) for s in g_n_sizes]
            QU_a = [np.zeros((s, nY), dtype=np.float64) for s in g_k_sizes]

            QU_v = [np.zeros((s, nY), dtype=np.float64) for s in m_l_sizes]
            QU_z = [np.zeros((s, nY), dtype=np.float64) for s in m_l_sizes]
            QU_x = [np.zeros((s, nY), dtype=np.float64) for s in m_n_sizes]
            QU_w = [np.zeros((s, nY), dtype=np.float64) for s in m_n_sizes]

            QU_S: list[NDArray[np.float64]] = []
            PU_S: list[NDArray[np.float64]] = []
            QU_C: list[NDArray[np.float64]] = []
            PU_C: list[NDArray[np.float64]] = []

            for t_idx in range(nY):
                a_lv = _split_vec(step_qU[t_idx]["qu_a"][0], g_k_sizes)
                pv_lv = _split_vec(step_pU[t_idx]["pu_v"][0], g_l_sizes)
                px_lv = _split_vec(step_pU[t_idx]["pu_x"][0], g_n_sizes)
                pz_lv = _split_vec(step_pU[t_idx]["pu_z"][0], g_l_sizes)
                pw_lv = _split_vec(step_pU[t_idx]["pu_w"][0], g_n_sizes)
                for lv_i in range(nl):
                    PU_v[lv_i][:, t_idx] = pv_lv[lv_i]
                    PU_z[lv_i][:, t_idx] = pz_lv[lv_i]
                    PU_x[lv_i][:, t_idx] = px_lv[lv_i]
                    PU_w[lv_i][:, t_idx] = pw_lv[lv_i]
                    QU_a[lv_i][:, t_idx] = a_lv[lv_i]

                qv_lv = _split_vec(step_qU[t_idx]["qu_v"][0], m_m_sizes)
                qx_lv = _split_vec(step_qU[t_idx]["qu_x"][0], m_n_sizes)
                qz_lv = _split_vec(step_qE[t_idx][: ny + nv], m_l_sizes)
                qw_lv = _split_vec(step_qE[t_idx][(ny + nv) * n_ord : (ny + nv) * n_ord + nx], m_n_sizes)
                for lv_i in range(nl - 1):
                    QU_v[lv_i + 1][:, t_idx] = qv_lv[lv_i]
                    QU_z[lv_i][:, t_idx] = qz_lv[lv_i]
                    QU_x[lv_i][:, t_idx] = qx_lv[lv_i]
                    QU_w[lv_i][:, t_idx] = qw_lv[lv_i]
                QU_v[0][:, t_idx] = step_qU[t_idx]["qu_y"][0] - qz_lv[0]
                QU_z[nl - 1][:, t_idx] = qz_lv[nl - 1]

                QU_S.append(step_qC[t_idx][:nx, :nx])
                PU_S.append(step_pC[t_idx][:nx, :nx])
                QU_C.append(step_qC[t_idx][nx * n_ord : nx * n_ord + nv, nx * n_ord : nx * n_ord + nv])
                PU_C.append(step_pC[t_idx][nx * n_ord : nx * n_ord + nv, nx * n_ord : nx * n_ord + nv])

            best_QU = ADEMPosteriorStates(v=QU_v, x=QU_x, z=QU_z, w=QU_w, a=QU_a, C=QU_C, S=QU_S)
            best_PU = ADEMProcessStates(v=PU_v, x=PU_x, z=PU_z, w=PU_w, C=PU_C, S=PU_S)
            best_qp_e = qp_e.copy()
            best_qp_c = qp_c.copy()
            best_qh_h = qh_h.copy()
            best_qh_c = qh_c.copy()

            F_best = L
            F_hist.append(L)
            te = min(te + 1.0, 8.0)
        else:
            qp_e = best_qp_e.copy()
            qp_c = best_qp_c.copy()
            qh_h = best_qh_h.copy()
            qh_c = best_qh_c.copy()
            F_hist.append(F_best)
            te = min(te - 1.0, 0.0)

        if float(np.sum(np.abs(dp))) < float(np.exp(-8.0)) and float(np.sum(np.abs(mh))) < float(
            np.exp(-8.0)
        ):
            break

    assert best_QU is not None and best_PU is not None
    pE_all = _concat_vecs([lv.pE_vec for lv in M[:-1]])
    qP_flat = (Up @ best_qp_e + pE_all) if np_total > 0 else pE_all
    qP_P = _split_vec(qP_flat, [lv.pE_vec.size for lv in M[:-1]])
    qP_C = Up @ best_qp_c @ Up.T if np_total > 0 else np.zeros((0, 0), dtype=np.float64)

    return ADEMResult(
        qU=best_QU,
        pU=best_PU,
        Y=best_PU.v[0],
        F=np.asarray(F_hist, dtype=np.float64),
        J=J_trace,
        qP_P=qP_P,
        qP_C=qP_C,
        qH_h=best_qh_h,
        qH_C=best_qh_c,
    )
