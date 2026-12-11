"""Faithful Python port of SPM12's discrete active inference solver (spm_MDP_VB_X).

Implements factorized POMDP variational message passing (VMP), expected free energy (EFE)
evaluation with epistemic & parameter-novelty terms, variational policy precision updates
(with simulated phasic dopamine traces), Dirichlet parameter learning (a, b, c, d, e),
HMM mode, multi-trial sequences, and multi-agent models.

Indexing convention: all state, outcome, and action indices are **0-based** in Python,
with ``-1`` (or ``None``) indicating an unspecified entry to be sampled by the generative process.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.math.linalg import spm_softmax
from aif.math.tensors import (
    col_norm,
    dirichlet_novelty,
    expected_info_gain,
    kl_dirichlet,
    spm_log,
    spm_psi,
    tensor_cross,
    tensor_dot,
)


@dataclass
class MDPOptions:
    """Solver options mirroring ``OPTIONS`` in ``spm_MDP_VB_X``."""

    gamma_fixed: bool = False  # OPTIONS.gamma: fix precision w = 1 / beta
    update_D: bool | list[bool] = False  # OPTIONS.D: post-dict initial states across trials


@dataclass
class MDPProblem:
    """Single-trial (or single-agent) discrete POMDP specification (0-based indices).

    Tensor conventions:
    - ``A[g]``: shape ``(No_g, Ns_0, ..., Ns_{Nf-1})`` — likelihood P(o_g | s)
    - ``B[f]``: shape ``(Ns_f, Ns_f, Nu_f)`` (or ``(Ns_f, Ns_f)`` if ``Nu_f == 1``) — P(s'_f | s_f, u_f)
    - ``C[g]``: shape ``(No_g, T)`` or ``(No_g,)`` — log prior preferences
    - ``D[f]``: shape ``(Ns_f,)`` — prior over initial hidden states
    - ``E``: shape ``(Np,)`` — prior over policies
    - ``V``: shape ``(T - 1, Np, Nf)`` — 0-based allowable action sequences
    - ``U``: shape ``(Np, Nf)`` or ``(1, Np, Nf)`` — 0-based repeatable action policies (requires ``T``)
    - ``a, b, c, d, e``: optional Dirichlet concentration parameters enabling learning
    - ``s``: optional true state indices ``(Nf,)`` or ``(Nf, T)`` (0-based; ``-1`` = sample)
    - ``o``: optional true outcome indices ``(Ng, T)`` (0-based; ``-1`` = sample)
    - ``u``: optional fixed actions ``(Nf, T - 1)`` (0-based; ``-1`` = sample)
    - ``O``: optional probabilistic observations ``list[(No_g, T)]`` (for HMM mode)
    """

    A: list[ArrayLike]
    B: list[ArrayLike]
    C: list[ArrayLike] | None = None
    D: list[ArrayLike] | None = None
    E: ArrayLike | None = None
    V: ArrayLike | None = None
    U: ArrayLike | None = None
    T: int | None = None
    # Optional Dirichlet concentration parameters
    a: list[ArrayLike] | None = None
    b: list[ArrayLike] | None = None
    c: list[ArrayLike] | None = None
    d: list[ArrayLike] | None = None
    e: ArrayLike | None = None
    # Optional fixed/initial trajectories (0-based; -1 means unset)
    s: ArrayLike | None = None
    o: ArrayLike | None = None
    u: ArrayLike | None = None
    O: list[ArrayLike] | None = None
    # Hyperparameters matching spm_MDP_VB_X defaults
    alpha: float = 512.0
    beta: float = 1.0
    zeta: float = 3.0
    eta: float = 1.0
    tau: float = 4.0
    chi: float = 1.0 / 64.0
    erp: float = 4.0
    n_iter: int = 16  # Ni
    # Optional hierarchical/multi-agent fields
    factor: list[int] | None = None


@dataclass
class MDPResult:
    """Output of ``solve_mdp_vb_x`` mirroring SPM12's returned ``MDP`` struct."""

    T: int
    s: NDArray[np.int64]  # (Nf, T) 0-based states (empty in HMM mode)
    o: NDArray[np.int64]  # (Ng, T) 0-based outcomes (empty in HMM mode)
    u: NDArray[np.int64]  # (Nf, T - 1) 0-based actions (empty in HMM mode)
    O: list[list[NDArray[np.float64]]]  # [g][t] outcome probability vectors
    P: NDArray[np.float64]  # (*Nu, T - 1) marginal action probabilities
    R: NDArray[np.float64]  # (Np, T) posterior over policies
    Q: list[NDArray[np.float64]]  # [f]: (Ns_f, S, Np) policy-conditioned state beliefs
    X: list[NDArray[np.float64]]  # [f]: (Ns_f, S) BMA hidden state beliefs
    C: list[NDArray[np.float64]]  # [g]: normalized log preferences
    F: NDArray[np.float64]  # (Np, T) negative variational free energy per policy
    G: NDArray[np.float64]  # (Np, T) negative expected free energy per policy
    H: NDArray[np.float64]  # (T,) total negative free energy over time
    w: NDArray[np.float64]  # (T,) expected policy precision
    wn: NDArray[np.float64]  # (T * Ni,) precision trajectory across iterations
    dn: NDArray[np.float64]  # (T * Ni,) simulated phasic dopamine response
    un: NDArray[np.float64]  # (Np, T * Ni) policy belief trajectory
    xn: list[NDArray[np.float64]]  # [f]: (Ni, Ns_f, T, T) neuronal state encoding
    vn: list[NDArray[np.float64]]  # [f]: (Ni, Ns_f, T, T) neuronal prediction errors
    rt: NDArray[np.float64]  # (T,) wall-clock inference time per step
    # Learned Dirichlet parameters & complexities (present if supplied)
    a: list[NDArray[np.float64]] | None = None
    b: list[NDArray[np.float64]] | None = None
    c: list[NDArray[np.float64]] | None = None
    d: list[NDArray[np.float64]] | None = None
    e: NDArray[np.float64] | None = None
    Fa: NDArray[np.float64] | None = None
    Fb: NDArray[np.float64] | None = None
    Fc: NDArray[np.float64] | None = None
    Fd: NDArray[np.float64] | None = None
    Fe: float | None = None


def _sample_categorical(probs: NDArray[np.float64], rng: np.random.Generator) -> int:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    cdf = np.cumsum(p)
    u = float(rng.random())
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, p.size - 1)


def _normalize_B(B_list: list[ArrayLike]) -> list[NDArray[np.float64]]:
    out: list[NDArray[np.float64]] = []
    for Bf in B_list:
        arr = np.asarray(Bf, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Each B[f] must have shape (Ns, Ns, Nu), got {arr.shape}.")
        normed = np.empty_like(arr)
        for j in range(arr.shape[2]):
            normed[:, :, j] = col_norm(arr[:, :, j])
        out.append(normed)
    return out


def _normalize_A(A_list: list[ArrayLike], Ns: list[int]) -> list[NDArray[np.float64]]:
    out: list[NDArray[np.float64]] = []
    for g, Ag in enumerate(A_list):
        arr = np.asarray(Ag, dtype=np.float64)
        expected_tail = tuple(Ns)
        if arr.shape[1:] != expected_tail:
            raise ValueError(
                f"A[{g}] state dimensions {arr.shape[1:]} do not match B factor sizes {expected_tail}."
            )
        out.append(col_norm(arr))
    return out


def _resolve_policies(
    prob: MDPProblem,
    Nu: list[int],
    Nf: int,
) -> tuple[int, NDArray[np.int64], bool, bool]:
    """Resolve horizon T, policy array V (T-1, Np, Nf), HMM flag, and moving-policy U flag."""
    has_U = prob.U is not None
    has_V = prob.V is not None

    if has_U:
        U_arr = np.asarray(prob.U, dtype=np.int64)
        if U_arr.ndim == 3 and U_arr.shape[0] == 1:
            U_arr = U_arr[0]
        if U_arr.ndim == 1:
            U_arr = U_arr.reshape(-1, 1)
        if U_arr.ndim != 2 or U_arr.shape[1] != Nf:
            raise ValueError(f"U must have shape (Np, Nf={Nf}), got {U_arr.shape}.")
        is_hmm = U_arr.shape[0] < 2 and prob.O is not None and prob.o is None
        T = int(prob.T) if prob.T is not None else 2
        V = U_arr[None, :, :].copy()  # (1, Np, Nf)
        return T, V, is_hmm, True

    if has_V:
        V_arr = np.asarray(prob.V, dtype=np.int64)
        if V_arr.ndim == 2:
            V_arr = V_arr[:, :, None]
        if V_arr.ndim != 3 or V_arr.shape[2] != Nf:
            raise ValueError(f"V must have shape (T-1, Np, Nf={Nf}), got {V_arr.shape}.")
        is_hmm = V_arr.shape[1] < 2 and prob.O is not None and prob.o is None
        T = int(prob.T) if prob.T is not None else int(V_arr.shape[0] + 1)
        if V_arr.shape[0] > T - 1:
            V_arr = V_arr[: T - 1, :, :]
        return T, V_arr.copy(), is_hmm, False

    if prob.O is not None and prob.o is None:
        T = int(np.asarray(prob.O[0]).shape[1])
        V = np.zeros((max(T - 1, 1), 1, Nf), dtype=np.int64)
        return T, V, True, False

    # Default moving policy U = Cartesian product of all controls (spm_MDP_check lines 98-112)
    grids = np.meshgrid(*[np.arange(nu, dtype=np.int64) for nu in Nu], indexing="ij")
    U_default = np.column_stack([g.ravel(order="F") for g in grids])
    T = int(prob.T) if prob.T is not None else 2
    V = U_default[None, :, :]
    return T, V, False, True


def _solve_single_trial(
    prob: MDPProblem,
    options: MDPOptions,
    rng: np.random.Generator,
) -> MDPResult:
    B_proc = _normalize_B(prob.B)
    Nf = len(B_proc)
    Ns = [Bf.shape[0] for Bf in B_proc]
    Nu = [Bf.shape[2] for Bf in B_proc]

    A_proc = _normalize_A(prob.A, Ns)
    Ng = len(A_proc)
    No = [Ag.shape[0] for Ag in A_proc]

    T, V_arr, is_hmm, moving_U = _resolve_policies(prob, Nu, Nf)
    if moving_U:
        options = replace(options, gamma_fixed=True)
    U_base = V_arr[0].copy() if moving_U else None
    if moving_U and T > 1:
        # Allocate full policy matrix V of shape (T-1, Np, Nf), populated as steps progress
        V_full = np.zeros((T - 1, V_arr.shape[1], Nf), dtype=np.int64)
        V_full[0] = V_arr[0]
        V_arr = V_full

    Np = V_arr.shape[1]
    S = V_arr.shape[0] + 1 if V_arr.shape[0] > 0 else 1
    Ni = int(prob.n_iter)

    # Validate action indices in V
    for f in range(Nf):
        if V_arr.size > 0 and (int(np.min(V_arr[:, :, f])) < 0 or int(np.max(V_arr[:, :, f])) >= Nu[f]):
            raise ValueError(f"Policy action index out of bounds for factor {f} (Nu={Nu[f]}).")

    # Likelihood model (A vs Dirichlet a)
    has_a = prob.a is not None
    A_mod: list[NDArray[np.float64]] = []
    a_cur: list[NDArray[np.float64]] | None = (
        [np.asarray(ag, dtype=np.float64).copy() for ag in prob.a] if has_a else None
    )
    pA: list[NDArray[np.float64]] | None = [ag.copy() for ag in a_cur] if a_cur is not None else None
    wA: list[NDArray[np.float64]] | None = (
        [dirichlet_novelty(ag) * (ag > 0) for ag in a_cur] if a_cur is not None else None
    )
    for g in range(Ng):
        A_mod.append(col_norm(a_cur[g]) if a_cur is not None else A_proc[g])

    # Transition model (B vs Dirichlet b)
    has_b = prob.b is not None
    b_cur: list[NDArray[np.float64]] | None = None
    pB: list[NDArray[np.float64]] | None = None
    if has_b and prob.b is not None:
        b_cur = []
        for bf in prob.b:
            arr = np.asarray(bf, dtype=np.float64).copy()
            if arr.ndim == 2:
                arr = arr[:, :, None]
            b_cur.append(arr)
        pB = [bf.copy() for bf in b_cur]

    sB: list[NDArray[np.float64]] = []
    rB: list[NDArray[np.float64]] = []
    for f in range(Nf):
        src = b_cur[f] if (b_cur is not None and not is_hmm) else B_proc[f]
        sf = np.empty_like(src)
        rf = np.empty_like(src)
        for j in range(Nu[f]):
            sf[:, :, j] = col_norm(src[:, :, j])
            rf[:, :, j] = col_norm(src[:, :, j].T)
        sB.append(sf)
        rB.append(rf)

    # Initial state priors (D vs Dirichlet d)
    has_d = prob.d is not None
    d_cur: list[NDArray[np.float64]] | None = (
        [np.asarray(df, dtype=np.float64).reshape(-1).copy() for df in prob.d]
        if (has_d and prob.d is not None)
        else None
    )
    pD: list[NDArray[np.float64]] | None = [df.copy() for df in d_cur] if d_cur is not None else None
    wD: list[NDArray[np.float64]] | None = (
        [dirichlet_novelty(df) for df in d_cur] if d_cur is not None else None
    )

    D_mod: list[NDArray[np.float64]] = []
    D_proc: list[NDArray[np.float64]] = []
    for f in range(Nf):
        if d_cur is not None:
            D_mod.append(col_norm(d_cur[f]))
        elif prob.D is not None:
            D_mod.append(col_norm(np.asarray(prob.D[f], dtype=np.float64).reshape(-1)))
        else:
            D_mod.append(np.full((Ns[f],), 1.0 / Ns[f], dtype=np.float64))

        if prob.D is not None:
            D_proc.append(col_norm(np.asarray(prob.D[f], dtype=np.float64).reshape(-1)))
        else:
            D_proc.append(np.full((Ns[f],), 1.0 / Ns[f], dtype=np.float64))

    # Policy priors (E vs Dirichlet e)
    has_e = prob.e is not None
    e_cur: NDArray[np.float64] | None = (
        np.asarray(prob.e, dtype=np.float64).reshape(-1).copy() if has_e else None
    )
    pE_pol: NDArray[np.float64] | None = e_cur.copy() if e_cur is not None else None
    if e_cur is not None:
        E_pol = col_norm(e_cur)
    elif prob.E is not None:
        E_pol = col_norm(np.asarray(prob.E, dtype=np.float64).reshape(-1))
    else:
        E_pol = np.full((Np,), 1.0 / Np, dtype=np.float64)
    qE = spm_log(E_pol)

    # Prior preferences (C vs Dirichlet c)
    has_c = prob.c is not None
    c_cur: list[NDArray[np.float64]] | None = None
    pC_pref: list[NDArray[np.float64]] | None = None
    if has_c and prob.c is not None:
        c_cur = []
        pC_pref = []
        for g in range(Ng):
            cg = np.asarray(prob.c[g], dtype=np.float64).copy()
            if cg.ndim == 1:
                cg = np.tile(cg[:, None], (1, T))
            elif cg.shape[1] == 1:
                cg = np.tile(cg, (1, T))
            c_cur.append(cg)
            pC_pref.append(cg.copy())

    C_mod: list[NDArray[np.float64]] = []
    for g in range(Ng):
        if c_cur is not None:
            Cg = spm_psi(c_cur[g] + 1.0 / 32.0)
        elif prob.C is not None:
            Cg = np.asarray(prob.C[g], dtype=np.float64).copy()
            if Cg.ndim == 1:
                Cg = np.tile(Cg[:, None], (1, T))
            elif Cg.shape[1] == 1:
                Cg = np.tile(Cg, (1, T))
        else:
            Cg = np.zeros((No[g], T), dtype=np.float64)
        C_mod.append(spm_log(spm_softmax(Cg)))

    # Initialize state/policy/precision arrays
    x_bel = [np.full((Ns[f], S, Np), 1.0 / Ns[f], dtype=np.float64) for f in range(Nf)]
    for f in range(Nf):
        for k in range(Np):
            x_bel[f][:, 0, k] = D_mod[f]
    X_bma = [np.zeros((Ns[f], S), dtype=np.float64) for f in range(Nf)]
    for f in range(Nf):
        X_bma[f][:, 0] = D_mod[f]

    xn = [np.full((Ni, Ns[f], S, T, Np), 1.0 / Ns[f], dtype=np.float64) for f in range(Nf)]
    vn = [np.zeros((Ni, Ns[f], S, T, Np), dtype=np.float64) for f in range(Nf)]

    P_act = np.zeros((*Nu, max(T - 1, 0)), dtype=np.float64)
    u_pol = np.ones((Np, T), dtype=np.float64) if Np == 1 else np.zeros((Np, T), dtype=np.float64)
    un = np.zeros((Np, T * Ni), dtype=np.float64)
    w_prec = np.zeros((T,), dtype=np.float64)
    wn = np.zeros((T * Ni,), dtype=np.float64)
    F_rec = np.zeros((Np, T), dtype=np.float64)
    G_rec = np.zeros((Np, T), dtype=np.float64)
    H_rec = np.zeros((T,), dtype=np.float64)
    rt = np.zeros((T,), dtype=np.float64)

    # Pre-specified true states s, outcomes o, and actions u (-1 = unset)
    s_true = np.full((Nf, T), -1, dtype=np.int64)
    if prob.s is not None:
        s_in = np.asarray(prob.s, dtype=np.int64)
        if s_in.ndim == 1:
            s_true[: s_in.size, 0] = s_in
        else:
            s_true[: s_in.shape[0], : min(s_in.shape[1], T)] = s_in[:, : min(s_in.shape[1], T)]

    o_true = np.full((Ng, T), -1, dtype=np.int64)
    if prob.o is not None:
        o_in = np.asarray(prob.o, dtype=np.int64)
        if o_in.ndim == 1:
            o_true[: o_in.size, 0] = o_in
        else:
            o_true[: o_in.shape[0], : min(o_in.shape[1], T)] = o_in[:, : min(o_in.shape[1], T)]

    u_true = np.full((Nf, max(T - 1, 0)), -1, dtype=np.int64)
    if prob.u is not None and T > 1:
        u_in = np.asarray(prob.u, dtype=np.int64)
        if u_in.ndim == 1:
            u_true[: u_in.size, 0] = u_in
        else:
            u_true[: u_in.shape[0], : min(u_in.shape[1], T - 1)] = u_in[:, : min(u_in.shape[1], T - 1)]

    O_obs: list[list[NDArray[np.float64]]] = [
        [np.zeros((No[g],), dtype=np.float64) for _ in range(T)] for g in range(Ng)
    ]
    L_lik: list[NDArray[np.float64]] = []

    plausible = np.arange(Np, dtype=np.int64)
    qb = float(prob.beta)
    w_prec[0] = 1.0 / qb

    alpha = float(prob.alpha)
    beta = float(prob.beta)
    zeta = float(prob.zeta)
    eta = float(prob.eta)
    tau = float(prob.tau)
    chi = float(prob.chi)
    erp = float(prob.erp)

    T_eff = T
    for t in range(T):
        if not is_hmm:
            # Sample true hidden states if unset
            for f in range(Nf):
                if s_true[f, t] < 0:
                    if t > 0:
                        ps = B_proc[f][:, s_true[f, t - 1], u_true[f, t - 1]]
                    else:
                        ps = D_proc[f]
                    s_true[f, t] = _sample_categorical(ps, rng)

            # Sample true outcomes if unset
            for g in range(Ng):
                if o_true[g, t] < 0:
                    state_idx = tuple(int(s_true[f, t]) for f in range(Nf))
                    po = A_proc[g][(slice(None), *state_idx)]
                    o_true[g, t] = _sample_categorical(po, rng)

        # Build outcome likelihood vectors O_obs[g][t]
        for g in range(Ng):
            if is_hmm and prob.O is not None:
                O_obs[g][t] = np.asarray(prob.O[g], dtype=np.float64)[:, t].copy()
            else:
                vec = np.zeros((No[g],), dtype=np.float64)
                vec[o_true[g, t]] = 1.0
                O_obs[g][t] = vec

        # Joint state likelihood across modalities
        L_t: NDArray[np.float64] = np.ones(tuple(Ns), dtype=np.float64)
        for g in range(Ng):
            L_t = L_t * tensor_dot(A_mod[g], O_obs[g][t])
        L_lik.append(L_t)

        # Variational updates (in HMM mode only run at final step t == T - 1)
        if (not is_hmm) or (t == T_eff - 1):
            if (not moving_U) and t > 0:
                with np.errstate(divide="ignore"):
                    log_u_prev = np.log(u_pol[plausible, t - 1])
                plausible = plausible[(log_u_prev - float(np.max(log_u_prev))) > -zeta]

            t_start = time.perf_counter()
            for f in range(Nf):
                x_bel[f] = spm_softmax(spm_log(x_bel[f]) / erp)

            R_horizon = (t + 1) if moving_U else S
            F_cur = np.zeros((Np,), dtype=np.float64)
            G_prev = np.zeros((Np,), dtype=np.float64)

            for k_idx in plausible:
                k = int(k_idx)
                dF = 1.0
                for it in range(Ni):
                    F_cur[k] = 0.0
                    for j in range(S):
                        xq_j = [x_bel[f][:, j, k].copy() for f in range(Nf)] if j <= t else None
                        for f in range(Nf):
                            sx = x_bel[f][:, j, k].copy()
                            qL = np.zeros((Ns[f],), dtype=np.float64)
                            v_grad = np.zeros((Ns[f],), dtype=np.float64)

                            # Exact spm_MDP_VB_X.m line 822: (dF > exp(-8)) || (i_1based > 4)
                            if (dF > float(np.exp(-8.0))) or ((it + 1) > 4):
                                if j <= t:
                                    assert xq_j is not None
                                    qL = spm_log(tensor_dot(L_lik[j], xq_j, omit_axis=f).reshape(-1))
                                qx = spm_log(sx)

                                # Forward message
                                if j == 0:
                                    px = spm_log(D_mod[f])
                                else:
                                    px = spm_log(sB[f][:, :, int(V_arr[j - 1, k, f])] @ x_bel[f][:, j - 1, k])
                                v_grad = v_grad + px + qL - qx

                                # Backward message (j < R_horizon - 1 in 0-based == j_1based < R)
                                if j < R_horizon - 1:
                                    px = spm_log(rB[f][:, :, int(V_arr[j, k, f])] @ x_bel[f][:, j + 1, k])
                                    v_grad = v_grad + px + qL - qx

                                # Negative variational free energy contribution
                                if j == 0 or j == S - 1:
                                    F_cur[k] += float(sx @ (0.5 * v_grad))
                                else:
                                    F_cur[k] += float(sx @ (0.5 * v_grad - ((Nf - 1) / Nf) * qL))

                                v_grad = v_grad - float(np.mean(v_grad))
                                sx = spm_softmax(qx + v_grad / tau)
                            else:
                                F_cur[k] = G_prev[k]

                            x_bel[f][:, j, k] = sx
                            if xq_j is not None:
                                xq_j[f] = sx
                            xn[f][it, :, j, t, k] = sx
                            vn[f][it, :, j, t, k] = v_grad

                    if it > 0:
                        dF = float(F_cur[k] - G_prev[k])
                    G_prev = F_cur.copy()

            # Expected free energy Q[k] for each plausible policy
            Q_efe = np.zeros((Np,), dtype=np.float64)
            qu = np.ones((plausible.size,), dtype=np.float64)
            pu = np.ones((plausible.size,), dtype=np.float64)

            if Np > 1:
                for k_idx in plausible:
                    k = int(k_idx)
                    if wD is not None:
                        for f in range(Nf):
                            Q_efe[k] -= float(wD[f] @ x_bel[f][:, 0, k])

                    for j in range(t, S):
                        xq_jk = [x_bel[f][:, j, k] for f in range(Nf)]
                        Q_efe[k] += expected_info_gain(A_mod, xq_jk)
                        for g in range(Ng):
                            qo = tensor_dot(A_mod[g], xq_jk).reshape(-1)
                            Q_efe[k] += float(qo @ C_mod[g][:, j])
                            if wA is not None:
                                Q_efe[k] -= float(tensor_dot(wA[g], [qo, *xq_jk]))

                if t > 0:
                    w_prec[t] = w_prec[t - 1]
                for it in range(Ni):
                    qu = spm_softmax(qE[plausible] + w_prec[t] * Q_efe[plausible] + F_cur[plausible])
                    pu = spm_softmax(qE[plausible] + w_prec[t] * Q_efe[plausible])
                    if options.gamma_fixed:
                        w_prec[t] = 1.0 / beta
                    else:
                        eg = float((qu - pu) @ Q_efe[plausible])
                        dFdg = qb - beta + eg
                        qb = qb - 0.5 * dFdg
                        w_prec[t] = 1.0 / qb

                    n_idx = t * Ni + it
                    wn[n_idx] = w_prec[t]
                    un[plausible, n_idx] = qu
                    u_pol[plausible, t] = qu

            # Bayesian model average of hidden states over policies
            for f in range(Nf):
                for j in range(S):
                    X_bma[f][:, j] = x_bel[f][:, j, :] @ u_pol[:, t]

            rt[t] = time.perf_counter() - t_start
            F_rec[:, t] = F_cur
            G_rec[:, t] = Q_efe
            H_rec[t] = float(qu @ F_cur[plausible] - qu @ (spm_log(qu) - spm_log(pu)))

            # Hierarchical early stopping (when prob.factor is set)
            if prob.factor is not None:
                ent = sum(float(X_bma[f][:, 0] @ spm_log(X_bma[f][:, 0])) for f in prob.factor)
                if ent > -chi:
                    T_eff = t + 1

            # Action selection
            if t < T_eff - 1:
                Pu = np.zeros(tuple(Nu), dtype=np.float64)
                for k in range(Np):
                    act_tuple = tuple(int(V_arr[t, k, f]) for f in range(Nf))
                    Pu[act_tuple] += float(u_pol[k, t])

                Pu_flat = Pu.ravel(order="F")
                with np.errstate(divide="ignore"):
                    Pu_soft = spm_softmax(alpha * np.log(Pu_flat))
                Pu = Pu_soft.reshape(tuple(Nu), order="F")
                P_act[(..., t)] = Pu

                if np.any(u_true[:, t] < 0):
                    flat_idx = _sample_categorical(Pu_soft, rng)
                    chosen = np.unravel_index(flat_idx, tuple(Nu), order="F")
                    for f in range(Nf):
                        u_true[f, t] = int(chosen[f])

                if moving_U and U_base is not None:
                    for f in range(Nf):
                        V_arr[t, :, f] = u_true[f, t]
                    if t + 1 < T_eff - 1:
                        V_arr[t + 1, :, :] = U_base
                    for f in range(Nf):
                        x_bel[f][:, :, :] = 1.0 / Ns[f]

        if t == T_eff - 1:
            break

    # Truncate to T_eff if early-stopped
    if T_eff < T:
        s_true = s_true[:, :T_eff]
        o_true = o_true[:, :T_eff]
        u_true = u_true[:, : max(T_eff - 1, 0)]
        O_obs = [row[:T_eff] for row in O_obs]
        P_act = P_act[(..., slice(0, max(T_eff - 1, 0)))]
        u_pol = u_pol[:, :T_eff]
        F_rec = F_rec[:, :T_eff]
        G_rec = G_rec[:, :T_eff]
        H_rec = H_rec[:T_eff]
        w_prec = w_prec[:T_eff]
        wn = wn[: T_eff * Ni]
        un = un[:, : T_eff * Ni]
        rt = rt[:T_eff]
        xn = [arr[:, :, :T_eff, :T_eff, :] for arr in xn]
        vn = [arr[:, :, :T_eff, :T_eff, :] for arr in vn]

    # Dirichlet parameter learning
    for t in range(T_eff):
        if a_cur is not None:
            for g in range(Ng):
                da = tensor_cross(O_obs[g][t], *[X_bma[f][:, t] for f in range(Nf)])
                da = da * (a_cur[g] > 0)
                a_cur[g] = a_cur[g] + da * eta

        if b_cur is not None and t > 0:
            for f in range(Nf):
                for k in range(Np):
                    act_k = int(V_arr[t - 1, k, f])
                    db = float(u_pol[k, t]) * np.outer(x_bel[f][:, t, k], x_bel[f][:, t - 1, k])
                    db = db * (b_cur[f][:, :, act_k] > 0)
                    b_cur[f][:, :, act_k] = b_cur[f][:, :, act_k] + db * eta

        if c_cur is not None:
            for g in range(Ng):
                dc = O_obs[g][t] * (c_cur[g][:, t] > 0)
                c_cur[g][:, t] = c_cur[g][:, t] + dc * eta

    if d_cur is not None:
        for f in range(Nf):
            mask = d_cur[f] > 0
            # Exact spm_MDP_VB_X.m line 1153: no eta factor on d
            d_cur[f][mask] = d_cur[f][mask] + X_bma[f][mask, 0]

    if e_cur is not None:
        e_cur = e_cur + eta * u_pol[:, T_eff - 1]

    # Parameter complexity free energies
    Fa = (
        np.array([-kl_dirichlet(a_cur[g], pA[g]) for g in range(Ng)], dtype=np.float64)
        if (a_cur is not None and pA is not None)
        else None
    )
    Fb = (
        np.array([-kl_dirichlet(b_cur[f], pB[f]) for f in range(Nf)], dtype=np.float64)
        if (b_cur is not None and pB is not None)
        else None
    )
    Fc = (
        np.array([-kl_dirichlet(c_cur[g], pC_pref[g]) for g in range(Ng)], dtype=np.float64)
        if (c_cur is not None and pC_pref is not None)
        else None
    )
    Fd = (
        np.array([-kl_dirichlet(d_cur[f], pD[f]) for f in range(Nf)], dtype=np.float64)
        if (d_cur is not None and pD is not None)
        else None
    )
    Fe = -kl_dirichlet(e_cur, pE_pol) if (e_cur is not None and pE_pol is not None) else None

    # Simulated phasic dopamine response
    if Np > 1 and wn.size > 1:
        dn = 8.0 * np.gradient(wn) + wn / 8.0
    else:
        dn = np.zeros((0,), dtype=np.float64)
        wn = np.zeros((0,), dtype=np.float64)

    # BMA neuronal trajectories over policies
    Xn_bma = [np.zeros((Ni, Ns[f], S, T_eff), dtype=np.float64) for f in range(Nf)]
    Vn_bma = [np.zeros((Ni, Ns[f], S, T_eff), dtype=np.float64) for f in range(Nf)]
    for f in range(Nf):
        for t_i in range(T_eff):
            for k in range(Np):
                Xn_bma[f][:, :, :, t_i] += xn[f][:, :, :, t_i, k] * float(u_pol[k, t_i])
                Vn_bma[f][:, :, :, t_i] += vn[f][:, :, :, t_i, k] * float(u_pol[k, t_i])

    if moving_U:
        u_pol = u_pol[:, : max(T_eff - 1, 0)]
        if un.shape[1] >= Ni:
            un = un[:, : un.shape[1] - Ni]

    if is_hmm:
        s_out = np.zeros((Nf, 0), dtype=np.int64)
        o_out = np.zeros((Ng, 0), dtype=np.int64)
        u_out = np.zeros((Nf, 0), dtype=np.int64)
    else:
        s_out = s_true
        o_out = o_true
        u_out = u_true

    return MDPResult(
        T=T_eff,
        s=s_out,
        o=o_out,
        u=u_out,
        O=O_obs,
        P=P_act,
        R=u_pol,
        Q=x_bel,
        X=X_bma,
        C=C_mod,
        F=F_rec,
        G=G_rec,
        H=H_rec,
        w=w_prec,
        wn=wn,
        dn=dn,
        un=un,
        xn=Xn_bma,
        vn=Vn_bma,
        rt=rt,
        a=a_cur,
        b=b_cur,
        c=c_cur,
        d=d_cur,
        e=e_cur,
        Fa=Fa,
        Fb=Fb,
        Fc=Fc,
        Fd=Fd,
        Fe=Fe,
    )


def solve_mdp_vb_x(
    problem: MDPProblem | list[MDPProblem],
    *,
    options: MDPOptions | None = None,
    rng: np.random.Generator | None = None,
) -> MDPResult | list[MDPResult]:
    """Solve a single-trial or multi-trial discrete POMDP (port of ``spm_MDP_VB_X``)."""
    opts = options if options is not None else MDPOptions()
    gen = rng if rng is not None else np.random.default_rng(0)

    if isinstance(problem, MDPProblem):
        return _solve_single_trial(problem, opts, gen)

    # Sequence of trials with Dirichlet learning propagation (spm_MDP_update)
    results: list[MDPResult] = []
    for idx, trial in enumerate(problem):
        cur = trial
        if idx > 0:
            prev = results[idx - 1]
            updates: dict[str, object] = {}
            if prev.a is not None:
                updates["a"] = [arr.copy() for arr in prev.a]
            if prev.b is not None:
                updates["b"] = [arr.copy() for arr in prev.b]
            if prev.c is not None:
                updates["c"] = [arr.copy() for arr in prev.c]
            if prev.d is not None:
                updates["d"] = [arr.copy() for arr in prev.d]
            if prev.e is not None:
                updates["e"] = prev.e.copy()

            if opts.update_D:
                Nf = len(cur.B)
                flags = [True] * Nf if isinstance(opts.update_D, bool) else list(opts.update_D)
                base_D = (
                    [np.asarray(df, dtype=np.float64).copy() for df in cur.D]
                    if cur.D is not None
                    else [np.ones((np.asarray(bf).shape[0],), dtype=np.float64) for bf in cur.B]
                )
                for f in range(Nf):
                    if flags[f]:
                        base_D[f] = prev.X[f][:, 0].copy()
                updates["D"] = base_D

            cur = replace(cur, **updates)

        results.append(_solve_single_trial(cur, opts, gen))
    return results
