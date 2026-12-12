"""JAX-accelerated multi-agent Active Inference field engine (Tier 4 backend).

Implements the exact scaling-RFC physics (`docs/research/scaling-10k-nodes.md` §§3–5):
- `jax_enable_x64=True` (`float64` internal state, energies, and automatic gradients)
- Uniform 2D counting-sort spatial hash producing a fixed-capacity `(N, K_max)` neighbor
  and persistent LRU trust-slot table (padded with sentinel `N`)
- Wendland C^2 compactly supported radial kernel (singularity-free at `d = 0`,
  `K = K' = K'' = 0` at `d = r_cut`)
- Option-A fixed active slot-set Bernoulli KL prior (summed over all active slots
  independent of `d < r_cut`, guaranteeing zero gradient kinks straddling `r_cut`)
- Atlas Tile 01 `commCut` counterfactual toggle cleanly severing inter-agent channels
  while keeping empirical world sensing & crafting intact
- Pure `T1_WORLD_PHYSICS` `SpatialGridField` with exact exponential-Euler PDE updates
  and local Wendland C^2 stencils
- Automatic exact `jax.value_and_grad` vectorized over all `N` agents plus per-term
  energy & gradient breakdown `eval_term_breakdown(agent_id)` with `T0`/`T1`/`T2`
  provenance metadata (zero `T3_GRAFT_DEBT` terms)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

PrecisionMode = Literal["auto", "float64", "float32"]
ResolvedPrecision = Literal["float64", "float32"]

PROVENANCE_TIERS: tuple[str, ...] = (
    "T0_PURE_AIF",
    "T1_WORLD_PHYSICS",
    "T2_REGIME_PRIOR",
    "T3_GRAFT_DEBT",
)

_W_EPS_F64 = 1e-7
_W_EPS_F32 = 1e-6
_W_EPS = _W_EPS_F64


def detect_jax_backend_and_device() -> tuple[str, str]:
    """Return `(backend_platform, device_label)` for the active default JAX device."""
    backend = str(jax.default_backend()).lower()
    try:
        devices = jax.devices()
        if devices:
            dev = devices[0]
            platform = getattr(dev, "platform", None)
            if platform:
                backend = str(platform).lower()
            return backend, str(dev)
    except Exception:
        pass
    return backend, backend


def resolve_precision(precision: PrecisionMode) -> tuple[ResolvedPrecision, str, str]:
    """Resolve `precision` (`'auto'` -> `'float32'` on Metal/GPU, `'float64'` on CPU).

    Enables `jax_enable_x64=True` ONLY when `float64` is selected (never forced at import
    time or on Metal GPUs lacking hardware `f64`).
    """
    if precision not in ("auto", "float64", "float32"):
        raise ValueError(f"precision must be 'auto', 'float64', or 'float32', got {precision!r}")
    backend, device_str = detect_jax_backend_and_device()
    if precision == "auto":
        resolved: ResolvedPrecision = "float64" if backend == "cpu" else "float32"
    else:
        resolved = precision

    if resolved == "float64":
        if backend == "metal":
            raise ValueError(
                "precision='float64' is not supported on Apple Metal GPU backend; "
                "use precision='float32' or 'auto' (or JAX_PLATFORMS=cpu for float64)."
            )
        jax.config.update("jax_enable_x64", True)
    return resolved, backend, device_str


@dataclass(frozen=True)
class TermProvenance:
    """Structured provenance descriptor mirroring `aif-ts` `ProvenanceTermDescriptor`."""

    id: str
    label: str
    equation: str
    provenance: str
    dof: int
    exact_grad: bool = True
    phenomena: tuple[str, ...] = ()
    notes: str = ""

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "equation": self.equation,
            "provenance": self.provenance,
            "dof": self.dof,
            "exactGrad": self.exact_grad,
            "phenomena": list(self.phenomena),
            **({"notes": self.notes} if self.notes else {}),
        }


TERM_REGISTRY: tuple[TermProvenance, ...] = (
    TermProvenance(
        id="world_likelihood",
        label="Gated Mutable World Field Likelihood",
        equation="0.5 * Pi_w * sig(q_i) * sum_g dA * K_W2(x_i, g) * ||b_i - z_g||^2",
        provenance="T0_PURE_AIF",
        dof=0,
        phenomena=("empirical_tracking", "world_actualization"),
    ),
    TermProvenance(
        id="sensory_gate_kl",
        label="Active Sensory Gate Bernoulli KL Prior",
        equation="kappa_g * KL(sig(q_i) || g_0)",
        provenance="T0_PURE_AIF",
        dof=0,
        phenomena=("empirical_tracking",),
    ),
    TermProvenance(
        id="identity_anchor",
        label="Personal Identity Anchor Prior",
        equation="0.5 * Pi_self * ||b_i - b0_i||^2",
        provenance="T0_PURE_AIF",
        dof=0,
        phenomena=("pimo_masking",),
    ),
    TermProvenance(
        id="authenticity_cost",
        label="Speech-Belief Authenticity Precision",
        equation="0.5 * Pi_auth * ||s_i - b_i||^2",
        provenance="T0_PURE_AIF",
        dof=0,
        phenomena=("world_actualization", "pimo_masking"),
    ),
    TermProvenance(
        id="social_belief_bms",
        label="Markov-Blanket BMS Belief Coupling, Velocity Alignment & Option-A IG_2D Trust KL",
        equation="(1/Z_0) * sum_{j in S_i} [K_W2(d_ij) * (W_ij*(E_b+E_v-C_0) + (1-W_ij)*E_out*psi) + KL(W_ij || pi_ij)]",
        provenance="T0_PURE_AIF",
        dof=1,
        phenomena=("social_consensus", "comm_cut_falsification"),
    ),
    TermProvenance(
        id="social_conformity",
        label="Trusted-Peer Public Speech Conformity Precision",
        equation="(Pi_c / 2Z_0) * sum_{j in S_i} K_W2(d_ij) * W_ij * ||s_i - s_j||^2",
        provenance="T0_PURE_AIF",
        dof=0,
        phenomena=("pimo_masking", "social_consensus"),
    ),
    TermProvenance(
        id="arena_and_body_bounds",
        label="Solid-Body Exclusion, Arena Boundary & Kinetic Damping",
        equation="U_body(d < r_body) + U_arena(r > R) + 0.5 * k_v * ||v_i||^2",
        provenance="T1_WORLD_PHYSICS",
        dof=3,
        phenomena=("social_consensus", "world_actualization"),
    ),
    TermProvenance(
        id="conviction_ring",
        label="Isotropic 2D Stance-Conviction Ring Prior",
        equation="0.25 * k_ring * (||b_i||^2 - r_0^2)^2",
        provenance="T2_REGIME_PRIOR",
        dof=1,
        phenomena=("conviction_vividity",),
    ),
)

AUX_WORLD_FIELD_PROVENANCE = TermProvenance(
    id="t1_mutable_world_field",
    label="Pure Linear Mutable World Field Substrate dz_g/dt",
    equation="dz_g/dt = -lambda_g * (z_g - z_{g,env}(t)) + sum_k c_{kg} * (s_k - z_g)",
    provenance="T1_WORLD_PHYSICS",
    dof=0,
    exact_grad=True,
    notes="Exact exponential-Euler linear world PDE with compact Wendland C^2 local stencil.",
)

TERM_ID_TO_INDEX: dict[str, int] = {term.id: idx for idx, term in enumerate(TERM_REGISTRY)}
NUM_TERMS = len(TERM_REGISTRY)

# Mapping from camelCase wire parameter keys (matching aif-ts SocialFieldParams) to snake_case.
_CAMEL_TO_SNAKE: dict[str, str] = {
    "nAgents": "n_agents",
    "kMax": "k_max",
    "gridN": "grid_n",
    "halfExtent": "half_extent",
    "piWorld": "pi_world",
    "piSelf": "pi_self",
    "piAuth": "pi_auth",
    "piBms": "pi_bms",
    "piConformity": "pi_conformity",
    "c0": "c0",
    "eOut": "e_out",
    "velAlign": "vel_align",
    "kRing": "k_ring",
    "ringR0": "ring_r0",
    "kappaG": "kappa_g",
    "g0": "g0",
    "senseRadius": "sense_cutoff",
    "senseCutoff": "sense_cutoff",
    "bodyRadius": "body_radius",
    "arenaRadius": "arena_radius",
    "kBody": "k_body",
    "kArena": "k_arena",
    "kVelDamp": "k_vel_damp",
    "etaW": "eta_w",
    "worldRadius": "world_radius",
    "worldCutoff": "world_cutoff",
    "lambdaBase": "lambda_base",
    "envBx": "env_bx",
    "envBy": "env_by",
    "sigmaSoc2": "sigma_soc2",
    "igWeight": "ig_weight",
    "priorLogitBias": "prior_logit_bias",
    "z0": "z0",
    "commCut": "comm_cut",
    "dt": "dt",
    "seed": "seed",
    "precision": "precision",
}

_PARAM_VEC_FIELDS: tuple[str, ...] = (
    "pi_world",
    "pi_self",
    "pi_auth",
    "pi_bms",
    "pi_conformity",
    "c0",
    "e_out",
    "vel_align",
    "k_ring",
    "ring_r0",
    "kappa_g",
    "g0",
    "sense_cutoff",
    "world_cutoff",
    "body_radius",
    "arena_radius",
    "k_body",
    "k_arena",
    "k_vel_damp",
    "eta_w",
    "sigma_soc2",
    "ig_weight",
    "prior_logit_bias",
    "z0",
)


@dataclass
class JaxFieldConfig:
    """Configuration for the JAX Tier-4 multi-agent Active Inference field engine."""

    n_agents: int = 32
    k_max: int = 32
    grid_n: int = 16
    half_extent: float = 1.0
    pi_world: float = 1.2
    pi_self: float = 0.25
    pi_auth: float = 1.4
    pi_bms: float = 3.0
    pi_conformity: float = 2.2
    c0: float = 0.65
    e_out: float = 0.12
    vel_align: float = 1.2
    k_ring: float = 1.6
    ring_r0: float = 0.78
    kappa_g: float = 0.2
    g0: float = 0.65
    sense_cutoff: float = 0.65
    world_radius: float = 0.30
    world_cutoff: float = 0.90
    body_radius: float = 0.14
    arena_radius: float = 0.90
    k_body: float = 24.0
    k_arena: float = 8.0
    k_vel_damp: float = 1.5
    eta_w: float = 1.5
    lambda_base: float = 0.6
    env_bx: float = 0.25
    env_by: float = 0.0
    sigma_soc2: float = 0.8
    ig_weight: float = 1.0
    prior_logit_bias: float = -0.1
    z0: float = 6.0
    comm_cut: bool = False
    dt: float = 0.04
    seed: int = 42
    precision: PrecisionMode = "auto"

    def __post_init__(self) -> None:
        if self.n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {self.n_agents}")
        if self.k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {self.k_max}")
        if self.grid_n < 2:
            raise ValueError(f"grid_n must be >= 2, got {self.grid_n}")
        if self.sense_cutoff <= 0.0 or self.world_cutoff <= 0.0:
            raise ValueError("sense_cutoff and world_cutoff must be > 0")
        if self.half_extent <= 0.0 or self.lambda_base <= 0.0:
            raise ValueError("half_extent and lambda_base must be > 0")
        if self.precision not in ("auto", "float64", "float32"):
            raise ValueError(
                f"precision must be 'auto', 'float64', or 'float32', got {self.precision!r}"
            )

    def to_param_vector(self, dtype: Any = jnp.float64) -> jnp.ndarray:
        return jnp.array([float(getattr(self, f)) for f in _PARAM_VEC_FIELDS], dtype=dtype)

    def to_wire_dict(self) -> dict[str, Any]:
        """Return camelCase parameter dictionary compatible with `aif-ts` schemas."""
        return {
            "nAgents": self.n_agents,
            "kMax": self.k_max,
            "gridN": self.grid_n,
            "halfExtent": self.half_extent,
            "piWorld": self.pi_world,
            "piSelf": self.pi_self,
            "piAuth": self.pi_auth,
            "piBms": self.pi_bms,
            "piConformity": self.pi_conformity,
            "c0": self.c0,
            "eOut": self.e_out,
            "velAlign": self.vel_align,
            "kRing": self.k_ring,
            "ringR0": self.ring_r0,
            "kappaG": self.kappa_g,
            "g0": self.g0,
            "senseRadius": self.sense_cutoff,
            "senseCutoff": self.sense_cutoff,
            "worldRadius": self.world_radius,
            "worldCutoff": self.world_cutoff,
            "bodyRadius": self.body_radius,
            "arenaRadius": self.arena_radius,
            "kBody": self.k_body,
            "kArena": self.k_arena,
            "kVelDamp": self.k_vel_damp,
            "etaW": self.eta_w,
            "lambdaBase": self.lambda_base,
            "envBx": self.env_bx,
            "envBy": self.env_by,
            "sigmaSoc2": self.sigma_soc2,
            "igWeight": self.ig_weight,
            "priorLogitBias": self.prior_logit_bias,
            "z0": self.z0,
            "commCut": self.comm_cut,
            "dt": self.dt,
            "seed": self.seed,
            "precision": self.precision,
        }


# ---------------------------------------------------------------------------
# Pure JAX mathematical kernels (NaN-free double-where C^2 differentiability)
# ---------------------------------------------------------------------------


def wendland_c2_kernel(dx: jnp.ndarray, dy: jnp.ndarray, r_cut: jnp.ndarray | float) -> jnp.ndarray:
    """Wendland C^2 compact radial kernel: (1 - u)^4 (4u + 1) for u = d / r_cut < 1, else 0.

    Uses the double-where pattern so reverse-mode `jax.grad` is exact and NaN-free
    at both `d = 0` and `d = r_cut`.
    """
    d2 = dx * dx + dy * dy
    inv_r2 = 1.0 / (r_cut * r_cut)
    u2 = d2 * inv_r2
    strictly_inside = (u2 > 0.0) & (u2 < 1.0)
    safe_u2 = jnp.where(strictly_inside, u2, 1.0)
    u = jnp.where(u2 <= 0.0, 0.0, jnp.where(u2 < 1.0, jnp.sqrt(safe_u2), 1.0))
    one_minus_u = jnp.maximum(0.0, 1.0 - u)
    one_m_u2 = one_minus_u * one_minus_u
    return jnp.where(u2 < 1.0, (one_m_u2 * one_m_u2) * (4.0 * u + 1.0), 0.0)


def _clamp_prob(p: jnp.ndarray, eps: float = _W_EPS) -> jnp.ndarray:
    return jnp.clip(p, eps, 1.0 - eps)


def bernoulli_kl_prob(w: jnp.ndarray, p: jnp.ndarray, eps: float = _W_EPS) -> jnp.ndarray:
    """Exact Bernoulli KL divergence KL(Bern(w) || Bern(p))."""
    wc = _clamp_prob(w, eps)
    pc = _clamp_prob(p, eps)
    return wc * jnp.log(wc / pc) + (1.0 - wc) * jnp.log((1.0 - wc) / (1.0 - pc))


def bayesian_info_gain_2d(
    sigma2_listener: jnp.ndarray,
    sigma2_speaker: jnp.ndarray,
    sigma_soc2: jnp.ndarray,
) -> jnp.ndarray:
    """Exact 2D Gaussian Bayesian Information Gain: ln(1 + sig_i^2 / (sig_j^2 + sig_soc^2))."""
    denom = jnp.maximum(sigma2_speaker + sigma_soc2, 1e-9)
    return jnp.log1p(jnp.maximum(sigma2_listener, 0.0) / denom)


def trust_prior_prob(
    sigma2_i: jnp.ndarray,
    sigma2_j: jnp.ndarray,
    prior_logit_bias: jnp.ndarray,
    ig_weight: jnp.ndarray,
    sigma_soc2: jnp.ndarray,
) -> jnp.ndarray:
    """Prior trust probability pi_ij = sigmoid(ell_0 + ig_weight * (IG(i<-j) - IG(j<-i)))."""
    ig_ij = bayesian_info_gain_2d(sigma2_i, sigma2_j, sigma_soc2)
    ig_ji = bayesian_info_gain_2d(sigma2_j, sigma2_i, sigma_soc2)
    return jax.nn.sigmoid(prior_logit_bias + ig_weight * (ig_ij - ig_ji))


def _trust_prior_prob_np(
    sigma2_i: np.ndarray,
    sigma2_j: np.ndarray,
    prior_logit_bias: float,
    ig_weight: float,
    sigma_soc2: float,
) -> np.ndarray:
    denom_ij = np.maximum(sigma2_j + sigma_soc2, 1e-9)
    denom_ji = np.maximum(sigma2_i + sigma_soc2, 1e-9)
    ig_ij = np.log1p(np.maximum(sigma2_i, 0.0) / denom_ij)
    ig_ji = np.log1p(np.maximum(sigma2_j, 0.0) / denom_ji)
    ell = prior_logit_bias + ig_weight * (ig_ij - ig_ji)
    ell = np.clip(ell, -30.0, 30.0)
    return np.clip(1.0 / (1.0 + np.exp(-ell)), _W_EPS, 1.0 - _W_EPS)


# ---------------------------------------------------------------------------
# Vectorized counting-sort 2D spatial hash (NumPy, O(N * k), zero Python loops)
# ---------------------------------------------------------------------------


def build_spatial_hash_candidates(
    x: np.ndarray,
    y: np.ndarray,
    r_search: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 3x3-cell neighbor candidates via a counting-sort 2D uniform spatial hash.

    Returns `(cand_ids, cand_d2)` of shape `(N, M)` where invalid / self / out-of-range
    entries have `cand_ids == N` and `cand_d2 == np.inf`.
    """
    n = int(x.shape[0])
    if n <= 1:
        return np.full((n, 1), n, dtype=np.int32), np.full((n, 1), np.inf, dtype=np.float64)

    min_x = float(x.min())
    max_x = float(x.max())
    min_y = float(y.min())
    max_y = float(y.max())
    span = max(max_x - min_x, max_y - min_y, r_search)
    # Keep grid dimension <= 256 while ensuring cell_size >= r_search so a 3x3 stencil is exact.
    cell_size = max(float(r_search), span / 255.0, 1e-6)

    gx = np.floor((x - min_x) / cell_size).astype(np.int32)
    gy = np.floor((y - min_y) / cell_size).astype(np.int32)
    nx = int(gx.max()) + 1
    ny = int(gy.max()) + 1
    n_cells = nx * ny

    cid = gy * nx + gx
    counts = np.bincount(cid, minlength=n_cells)
    max_occ = int(counts.max())

    order = np.argsort(cid, kind="stable").astype(np.int32)
    sorted_cid = cid[order]
    starts = np.zeros(n_cells, dtype=np.int32)
    if n_cells > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    rank = np.arange(n, dtype=np.int32) - starts[sorted_cid]

    cell_agents = np.full((n_cells, max_occ), n, dtype=np.int32)
    cell_agents[sorted_cid, rank] = order

    dx_off = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int32)
    dy_off = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    ncx = gx[:, None] + dx_off[None, :]
    ncy = gy[:, None] + dy_off[None, :]
    in_grid = (ncx >= 0) & (ncx < nx) & (ncy >= 0) & (ncy < ny)
    safe_cid = np.where(in_grid, ncy * nx + ncx, 0)

    cand = cell_agents[safe_cid]  # (N, 9, max_occ)
    cand = np.where(in_grid[:, :, None], cand, n).reshape(n, 9 * max_occ)

    self_ids = np.arange(n, dtype=np.int32)[:, None]
    valid = (cand < n) & (cand != self_ids)
    safe_c = np.where(valid, cand, 0)
    dx = x[:, None] - x[safe_c]
    dy = y[:, None] - y[safe_c]
    d2 = np.where(valid, dx * dx + dy * dy, np.inf)

    in_range = d2 < (r_search * r_search)
    cand_out = np.where(in_range, cand, n).astype(np.int32)
    d2_out = np.where(in_range, d2, np.inf)
    return cand_out, d2_out


# ---------------------------------------------------------------------------
# Compiled JAX single-agent VFE, vmap step, and local-stencil world field PDE
# ---------------------------------------------------------------------------


def _eval_world_error_stencil(
    x_i: jnp.ndarray,
    y_i: jnp.ndarray,
    bx_i: jnp.ndarray,
    by_i: jnp.ndarray,
    grid_zx: jnp.ndarray,
    grid_zy: jnp.ndarray,
    cell_x: jnp.ndarray,
    cell_y: jnp.ndarray,
    cell_area: float,
    half_extent: float,
    delta: float,
    grid_n: int,
    world_cutoff: jnp.ndarray,
    stencil_offsets: jnp.ndarray | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute `(weighted_sq_err, total_kernel_weight)` for agent `i` using Wendland C^2."""
    if stencil_offsets is None:
        dx = x_i - cell_x
        dy = y_i - cell_y
        k_w = wendland_c2_kernel(dx, dy, world_cutoff)
        w = cell_area * k_w
        ex = bx_i - grid_zx
        ey = by_i - grid_zy
        sq = ex * ex + ey * ey
        return jnp.sum(w * sq), jnp.sum(w)

    # Local stencil: stop_gradient on integer anchor; K_W2 = K_W2' = K_W2'' = 0 on outer ring.
    gx0 = jax.lax.stop_gradient(jnp.floor((x_i + half_extent) / delta).astype(jnp.int32))
    gy0 = jax.lax.stop_gradient(jnp.floor((y_i + half_extent) / delta).astype(jnp.int32))
    gx = gx0 + stencil_offsets[:, 0]
    gy = gy0 + stencil_offsets[:, 1]
    in_bounds = (gx >= 0) & (gx < grid_n) & (gy >= 0) & (gy < grid_n)
    safe_idx = jnp.where(in_bounds, gy * grid_n + gx, 0)

    dx = x_i - cell_x[safe_idx]
    dy = y_i - cell_y[safe_idx]
    k_w = jnp.where(in_bounds, wendland_c2_kernel(dx, dy, world_cutoff), 0.0)
    w = cell_area * k_w
    ex = bx_i - grid_zx[safe_idx]
    ey = by_i - grid_zy[safe_idx]
    sq = ex * ex + ey * ey
    return jnp.sum(w * sq), jnp.sum(w)


def _make_compiled_kernels(
    n_agents: int,
    grid_n: int,
    half_extent: float,
    stencil_radius: int | None,
    jnp_dtype: Any = jnp.float64,
    prob_eps: float = _W_EPS_F64,
) -> tuple[Any, Any, Any, Any]:
    """Compile `(vmap_vfe_and_grad, single_agent_breakdown, world_pde_step, local_alpha_fn)`."""
    delta = (2.0 * half_extent) / grid_n
    cell_area = delta * delta

    if stencil_radius is not None and (2 * stencil_radius + 1) < grid_n:
        offs = np.arange(-stencil_radius, stencil_radius + 1, dtype=np.int32)
        oy, ox = np.meshgrid(offs, offs, indexing="ij")
        stencil_offsets: jnp.ndarray | None = jnp.asarray(
            np.stack([ox.ravel(), oy.ravel()], axis=1), dtype=jnp.int32
        )
    else:
        stencil_offsets = None

    def single_agent_term_energies(
        coords: tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
        ],
        b0_x: jnp.ndarray,
        b0_y: jnp.ndarray,
        sigma2_i: jnp.ndarray,
        peer_idx: jnp.ndarray,
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_vx: jnp.ndarray,
        all_vy: jnp.ndarray,
        all_sx: jnp.ndarray,
        all_sy: jnp.ndarray,
        all_sigma2: jnp.ndarray,
        grid_zx: jnp.ndarray,
        grid_zy: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        p: jnp.ndarray,
        comm_cut_flag: jnp.ndarray,
    ) -> jnp.ndarray:
        x_i, y_i, vx_i, vy_i, bx_i, by_i, sx_i, sy_i, q_i, w_slots = coords

        pi_world = p[0]
        pi_self = p[1]
        pi_auth = p[2]
        pi_bms = p[3]
        pi_conf = p[4]
        c0 = p[5]
        e_out = p[6]
        vel_align = p[7]
        k_ring = p[8]
        ring_r0 = p[9]
        kappa_g = p[10]
        g0 = p[11]
        sense_cutoff = p[12]
        world_cutoff = p[13]
        body_radius = p[14]
        arena_radius = p[15]
        k_body = p[16]
        k_arena = p[17]
        k_vel_damp = p[18]
        sigma_soc2 = p[20]
        ig_weight = p[21]
        prior_logit_bias = p[22]
        z0 = p[23]

        gate = jax.nn.sigmoid(q_i)
        inv_z0 = 1.0 / z0
        social_active = 1.0 - comm_cut_flag

        # Term 0: world_likelihood (T0_PURE_AIF)
        w_sq_err, _ = _eval_world_error_stencil(
            x_i,
            y_i,
            bx_i,
            by_i,
            grid_zx,
            grid_zy,
            cell_x,
            cell_y,
            cell_area,
            half_extent,
            delta,
            grid_n,
            world_cutoff,
            stencil_offsets,
        )
        f_world = 0.5 * pi_world * gate * w_sq_err

        # Term 1: sensory_gate_kl (T0_PURE_AIF)
        f_gate = kappa_g * bernoulli_kl_prob(gate, g0, prob_eps)

        # Term 2: identity_anchor (T0_PURE_AIF)
        d_b0x = bx_i - b0_x
        d_b0y = by_i - b0_y
        f_identity = 0.5 * pi_self * (d_b0x * d_b0x + d_b0y * d_b0y)

        # Term 3: authenticity_cost (T0_PURE_AIF)
        d_sbx = sx_i - bx_i
        d_sby = sy_i - by_i
        f_auth = 0.5 * pi_auth * (d_sbx * d_sbx + d_sby * d_sby)

        # Gather fixed-capacity slot peers (sentinel N masked cleanly)
        valid = (peer_idx >= 0) & (peer_idx < n_agents)
        safe_j = jnp.where(valid, peer_idx, 0)
        dx_j = x_i - all_x[safe_j]
        dy_j = y_i - all_y[safe_j]
        k_ij = jnp.where(valid, wendland_c2_kernel(dx_j, dy_j, sense_cutoff), 0.0)

        # Term 4: social_belief_bms (T0_PURE_AIF, Option-A fixed active slot-set KL!)
        dbx_j = bx_i - all_sx[safe_j]
        dby_j = by_i - all_sy[safe_j]
        err_b = 0.5 * pi_bms * (dbx_j * dbx_j + dby_j * dby_j)
        dvx_j = vx_i - all_vx[safe_j]
        dvy_j = vy_i - all_vy[safe_j]
        err_v = 0.5 * vel_align * (dvx_j * dvx_j + dvy_j * dvy_j)
        e_in = err_b + err_v - c0
        psi = 1.0 - jnp.exp(-err_b)

        w_clamped = _clamp_prob(w_slots, prob_eps)
        pi_prior = trust_prior_prob(
            sigma2_i, all_sigma2[safe_j], prior_logit_bias, ig_weight, sigma_soc2
        )
        # CRITICAL Option-A: KL is summed over ALL valid slots in S_i independent of d < r_cut!
        slot_kl = jnp.where(valid, bernoulli_kl_prob(w_clamped, pi_prior, prob_eps), 0.0)
        pair_term = k_ij * (w_clamped * e_in + (1.0 - w_clamped) * e_out * psi)
        f_bms = social_active * inv_z0 * jnp.sum(pair_term + slot_kl)

        # Term 5: social_conformity (T0_PURE_AIF)
        dsx_j = sx_i - all_sx[safe_j]
        dsy_j = sy_i - all_sy[safe_j]
        err_s = 0.5 * pi_conf * (dsx_j * dsx_j + dsy_j * dsy_j)
        f_conf = social_active * inv_z0 * jnp.sum(k_ij * w_clamped * err_s)

        # Term 6: arena_and_body_bounds (T1_WORLD_PHYSICS)
        f_damp = 0.5 * k_vel_damp * (vx_i * vx_i + vy_i * vy_i)
        d2_j = dx_j * dx_j + dy_j * dy_j
        in_body = valid & (d2_j > 0.0) & (d2_j < body_radius * body_radius)
        safe_d2 = jnp.where(in_body, d2_j, 1.0)
        d_body = jnp.where(in_body, jnp.sqrt(safe_d2), body_radius)
        pen_body = jnp.where(in_body, body_radius - d_body, 0.0)
        f_body = 0.5 * k_body * jnp.sum(pen_body * pen_body)

        r2 = x_i * x_i + y_i * y_i
        out_arena = r2 > arena_radius * arena_radius
        safe_r2 = jnp.where(out_arena, r2, 1.0)
        r_a = jnp.where(out_arena, jnp.sqrt(safe_r2), arena_radius)
        pen_arena = jnp.where(out_arena, r_a - arena_radius, 0.0)
        f_arena = 0.5 * k_arena * pen_arena * pen_arena
        f_bounds = f_damp + f_body + f_arena

        # Term 7: conviction_ring (T2_REGIME_PRIOR)
        b_diff = bx_i * bx_i + by_i * by_i - ring_r0 * ring_r0
        f_ring = 0.25 * k_ring * b_diff * b_diff

        return jnp.stack(
            [f_world, f_gate, f_identity, f_auth, f_bms, f_conf, f_bounds, f_ring],
            axis=0,
        )

    def single_agent_total_vfe(
        coords: tuple[jnp.ndarray, ...],
        b0_x: jnp.ndarray,
        b0_y: jnp.ndarray,
        sigma2_i: jnp.ndarray,
        peer_idx: jnp.ndarray,
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_vx: jnp.ndarray,
        all_vy: jnp.ndarray,
        all_sx: jnp.ndarray,
        all_sy: jnp.ndarray,
        all_sigma2: jnp.ndarray,
        grid_zx: jnp.ndarray,
        grid_zy: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        p: jnp.ndarray,
        term_mask: jnp.ndarray,
        comm_cut_flag: jnp.ndarray,
    ) -> jnp.ndarray:
        terms = single_agent_term_energies(
            coords,
            b0_x,
            b0_y,
            sigma2_i,
            peer_idx,
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_sx,
            all_sy,
            all_sigma2,
            grid_zx,
            grid_zy,
            cell_x,
            cell_y,
            p,
            comm_cut_flag,
        )
        return jnp.dot(terms, term_mask)

    _single_val_and_grad = jax.value_and_grad(single_agent_total_vfe, argnums=0)

    @jax.jit
    def vmap_vfe_and_grad(
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_vx: jnp.ndarray,
        all_vy: jnp.ndarray,
        all_bx: jnp.ndarray,
        all_by: jnp.ndarray,
        all_sx: jnp.ndarray,
        all_sy: jnp.ndarray,
        all_q: jnp.ndarray,
        all_w: jnp.ndarray,
        all_b0x: jnp.ndarray,
        all_b0y: jnp.ndarray,
        all_sigma2: jnp.ndarray,
        all_peers: jnp.ndarray,
        grid_zx: jnp.ndarray,
        grid_zy: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        p: jnp.ndarray,
        term_mask: jnp.ndarray,
        comm_cut_flag: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, ...]]:
        coords_batch = (
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_bx,
            all_by,
            all_sx,
            all_sy,
            all_q,
            all_w,
        )
        return jax.vmap(
            _single_val_and_grad,
            in_axes=(
                (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                0,
                0,
                0,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )(
            coords_batch,
            all_b0x,
            all_b0y,
            all_sigma2,
            all_peers,
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_sx,
            all_sy,
            all_sigma2,
            grid_zx,
            grid_zy,
            cell_x,
            cell_y,
            p,
            term_mask,
            comm_cut_flag,
        )

    _single_term_jac = jax.jacrev(single_agent_term_energies, argnums=0)

    @jax.jit
    def single_agent_breakdown(
        coords: tuple[jnp.ndarray, ...],
        b0_x: jnp.ndarray,
        b0_y: jnp.ndarray,
        sigma2_i: jnp.ndarray,
        peer_idx: jnp.ndarray,
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_vx: jnp.ndarray,
        all_vy: jnp.ndarray,
        all_sx: jnp.ndarray,
        all_sy: jnp.ndarray,
        all_sigma2: jnp.ndarray,
        grid_zx: jnp.ndarray,
        grid_zy: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        p: jnp.ndarray,
        comm_cut_flag: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, ...]]:
        energies = single_agent_term_energies(
            coords,
            b0_x,
            b0_y,
            sigma2_i,
            peer_idx,
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_sx,
            all_sy,
            all_sigma2,
            grid_zx,
            grid_zy,
            cell_x,
            cell_y,
            p,
            comm_cut_flag,
        )
        grads = _single_term_jac(
            coords,
            b0_x,
            b0_y,
            sigma2_i,
            peer_idx,
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_sx,
            all_sy,
            all_sigma2,
            grid_zx,
            grid_zy,
            cell_x,
            cell_y,
            p,
            comm_cut_flag,
        )
        return energies, grads

    @jax.jit
    def step_world_field_pde(
        dt: jnp.ndarray,
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_sx: jnp.ndarray,
        all_sy: jnp.ndarray,
        coupling_w: jnp.ndarray,
        grid_zx: jnp.ndarray,
        grid_zy: jnp.ndarray,
        grid_env_x: jnp.ndarray,
        grid_env_y: jnp.ndarray,
        grid_lambda: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        world_cutoff: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Exact exponential-Euler update for the pure linear T1 SpatialGridField PDE."""
        n_cells = grid_n * grid_n
        if stencil_offsets is None:
            dx = all_x[:, None] - cell_x[None, :]
            dy = all_y[:, None] - cell_y[None, :]
            c_kg = coupling_w[:, None] * wendland_c2_kernel(dx, dy, world_cutoff)
            c_sum = jnp.sum(c_kg, axis=0)
            s_x = jnp.sum(c_kg * all_sx[:, None], axis=0)
            s_y = jnp.sum(c_kg * all_sy[:, None], axis=0)
        else:
            gx0 = jnp.floor((all_x + half_extent) / delta).astype(jnp.int32)
            gy0 = jnp.floor((all_y + half_extent) / delta).astype(jnp.int32)
            gx = gx0[:, None] + stencil_offsets[None, :, 0]
            gy = gy0[:, None] + stencil_offsets[None, :, 1]
            in_bounds = (gx >= 0) & (gx < grid_n) & (gy >= 0) & (gy < grid_n)
            safe_idx = jnp.where(in_bounds, gy * grid_n + gx, 0)
            dx = all_x[:, None] - cell_x[safe_idx]
            dy = all_y[:, None] - cell_y[safe_idx]
            c_kg = jnp.where(
                in_bounds,
                coupling_w[:, None] * wendland_c2_kernel(dx, dy, world_cutoff),
                0.0,
            )
            flat_idx = safe_idx.ravel()
            c_flat = c_kg.ravel()
            c_sum = jnp.zeros((n_cells,), dtype=jnp_dtype).at[flat_idx].add(c_flat)
            s_x = (
                jnp.zeros((n_cells,), dtype=jnp_dtype)
                .at[flat_idx]
                .add((c_kg * all_sx[:, None]).ravel())
            )
            s_y = (
                jnp.zeros((n_cells,), dtype=jnp_dtype)
                .at[flat_idx]
                .add((c_kg * all_sy[:, None]).ravel())
            )

        total_rate = grid_lambda + c_sum
        eq_x = (grid_lambda * grid_env_x + s_x) / total_rate
        eq_y = (grid_lambda * grid_env_y + s_y) / total_rate
        decay = jnp.exp(-total_rate * dt)
        new_zx = eq_x + (grid_zx - eq_x) * decay
        new_zy = eq_y + (grid_zy - eq_y) * decay
        alpha = c_sum / total_rate
        return new_zx, new_zy, c_sum, alpha

    @jax.jit
    def compute_quasistatic_diagnostics(
        all_x: jnp.ndarray,
        all_y: jnp.ndarray,
        all_q: jnp.ndarray,
        all_w: jnp.ndarray,
        all_peers: jnp.ndarray,
        grid_alpha: jnp.ndarray,
        cell_x: jnp.ndarray,
        cell_y: jnp.ndarray,
        p: jnp.ndarray,
        comm_cut_flag: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Update quasistatic posterior variance `sigma2` and local world/social empowerment."""
        pi_world = p[0]
        pi_self = p[1]
        pi_bms = p[3]
        sense_cutoff = p[12]
        world_cutoff = p[13]
        z0 = p[23]
        social_active = 1.0 - comm_cut_flag

        def per_agent(x_i, y_i, q_i, w_i, peer_i):
            gate = jax.nn.sigmoid(q_i)
            if stencil_offsets is None:
                k_w = wendland_c2_kernel(x_i - cell_x, y_i - cell_y, world_cutoff)
                w_cell = cell_area * k_w
                w_tot = jnp.sum(w_cell)
                alpha_loc = jnp.sum(w_cell * grid_alpha) / jnp.maximum(w_tot, 1e-12)
            else:
                gx0 = jnp.floor((x_i + half_extent) / delta).astype(jnp.int32)
                gy0 = jnp.floor((y_i + half_extent) / delta).astype(jnp.int32)
                gx = gx0 + stencil_offsets[:, 0]
                gy = gy0 + stencil_offsets[:, 1]
                in_bounds = (gx >= 0) & (gx < grid_n) & (gy >= 0) & (gy < grid_n)
                safe_idx = jnp.where(in_bounds, gy * grid_n + gx, 0)
                k_w = jnp.where(
                    in_bounds,
                    wendland_c2_kernel(x_i - cell_x[safe_idx], y_i - cell_y[safe_idx], world_cutoff),
                    0.0,
                )
                w_cell = cell_area * k_w
                w_tot = jnp.sum(w_cell)
                alpha_loc = jnp.sum(w_cell * grid_alpha[safe_idx]) / jnp.maximum(w_tot, 1e-12)

            valid = (peer_i >= 0) & (peer_i < n_agents)
            safe_j = jnp.where(valid, peer_i, 0)
            k_ij = jnp.where(
                valid, wendland_c2_kernel(x_i - all_x[safe_j], y_i - all_y[safe_j], sense_cutoff), 0.0
            )
            soc_prec = social_active * (pi_bms / z0) * jnp.sum(k_ij * _clamp_prob(w_i, prob_eps))
            total_prec = pi_self + pi_world * gate * w_tot + soc_prec
            sigma2_new = jnp.clip(1.0 / jnp.maximum(total_prec, 0.5), 0.02, 2.0)
            return sigma2_new, jnp.clip(alpha_loc, 0.0, 1.0)

        return jax.vmap(per_agent)(all_x, all_y, all_q, all_w, all_peers)

    return vmap_vfe_and_grad, single_agent_breakdown, step_world_field_pde, compute_quasistatic_diagnostics


# ---------------------------------------------------------------------------
# Stateful Tier-4 Engine Wrapper
# ---------------------------------------------------------------------------


class JaxSocialFieldEngine:
    """JIT-compiled JAX multi-agent Active Inference field engine (`float64` / `float32`)."""

    def __init__(
        self,
        config: JaxFieldConfig | None = None,
        disabled_terms: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.config = config if config is not None else JaxFieldConfig()
        self.precision, self.backend, self.device = resolve_precision(self.config.precision)
        self._jnp_dtype: Any = jnp.float64 if self.precision == "float64" else jnp.float32
        self._np_dtype: Any = np.float64 if self.precision == "float64" else np.float32
        self._prob_eps: float = _W_EPS_F64 if self.precision == "float64" else _W_EPS_F32

        self.disabled_terms: set[str] = set()
        if disabled_terms:
            for tid in disabled_terms:
                if tid not in TERM_ID_TO_INDEX:
                    raise ValueError(f"Unknown term id: {tid!r}")
                self.disabled_terms.add(tid)

        # Build static spatial grid coordinates
        self.grid_n = self.config.grid_n
        self.half_extent = self.config.half_extent
        self.delta = (2.0 * self.half_extent) / self.grid_n
        self.cell_area = self.delta * self.delta

        coords_1d = -self.half_extent + (np.arange(self.grid_n, dtype=self._np_dtype) + 0.5) * self.delta
        cy, cx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        self.cell_x = jnp.asarray(cx.ravel(), dtype=self._jnp_dtype)
        self.cell_y = jnp.asarray(cy.ravel(), dtype=self._jnp_dtype)

        stencil_r = int(math.ceil(self.config.world_cutoff / self.delta)) + 1
        (
            self._vmap_vfe_and_grad,
            self._single_breakdown,
            self._step_world_field,
            self._compute_diagnostics,
        ) = _make_compiled_kernels(
            n_agents=self.config.n_agents,
            grid_n=self.grid_n,
            half_extent=self.half_extent,
            stencil_radius=stencil_r,
            jnp_dtype=self._jnp_dtype,
            prob_eps=self._prob_eps,
        )

        self.frame_id: int = 0
        self.time: float = 0.0
        self._step_counter: int = 0

        # Allocate state via deterministic reset()
        self.x: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.y: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.vx: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.vy: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.bx: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.by: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.b0x: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.b0y: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.sx: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.sy: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.gate_logit: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.sigma2: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.empowerment: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.free_energy: np.ndarray = np.empty(0, dtype=self._np_dtype)

        self.slot_peer: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self.slot_w: np.ndarray = np.empty((0, 0), dtype=self._np_dtype)
        self.slot_last_seen: np.ndarray = np.empty((0, 0), dtype=np.int32)

        self.grid_lambda: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_env_x: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_env_y: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_zx: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_zy: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_c: np.ndarray = np.empty(0, dtype=self._np_dtype)
        self.grid_alpha: np.ndarray = np.empty(0, dtype=self._np_dtype)

        self.reset(seed=self.config.seed)

    @property
    def n_agents(self) -> int:
        return self.config.n_agents

    @property
    def k_max(self) -> int:
        return self.config.k_max

    @property
    def comm_cut(self) -> bool:
        return self.config.comm_cut

    def runtime_info(self) -> dict[str, str]:
        """Return active JAX runtime backend, device label, and resolved precision."""
        return {
            "backend": self.backend,
            "device": self.device,
            "precision": self.precision,
        }

    def _term_mask_jnp(self) -> jnp.ndarray:
        mask = np.ones(NUM_TERMS, dtype=self._np_dtype)
        for tid in self.disabled_terms:
            mask[TERM_ID_TO_INDEX[tid]] = 0.0
        return jnp.asarray(mask, dtype=self._jnp_dtype)

    def reset(self, seed: int | None = None) -> None:
        """Deterministically initialize agent states, spatial-hash slots, and grid field."""
        if seed is not None:
            self.config.seed = int(seed)
        rng = np.random.default_rng(self.config.seed)
        n = self.n_agents
        k_max = self.k_max
        r_arena = self.config.arena_radius

        # Fibonacci-disk spatial layout with slight deterministic jitter for uniform density.
        dt_np = self._np_dtype
        idx = np.arange(n, dtype=np.float64)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        radii = 0.78 * r_arena * np.sqrt((idx + 0.5) / n)
        angles = idx * golden_angle + rng.uniform(-0.08, 0.08, size=n)
        self.x = (radii * np.cos(angles)).astype(dt_np)
        self.y = (radii * np.sin(angles)).astype(dt_np)
        self.vx = (-0.05 * np.sin(angles)).astype(dt_np)
        self.vy = (0.05 * np.cos(angles)).astype(dt_np)

        # Spread initial beliefs across a wedge around +e_x so consensus vs commCut is stark.
        b_angles = -0.95 + (1.9 * idx) / max(1, n - 1) + rng.uniform(-0.05, 0.05, size=n)
        self.bx = (0.55 * np.cos(b_angles)).astype(dt_np)
        self.by = (0.55 * np.sin(b_angles)).astype(dt_np)
        self.b0x = self.bx.copy()
        self.b0y = self.by.copy()
        self.sx = self.bx.copy()
        self.sy = self.by.copy()
        self.gate_logit = np.full(n, 0.6, dtype=dt_np)
        self.sigma2 = (0.15 + 0.08 * (np.arange(n) % 3)).astype(dt_np)
        self.empowerment = np.zeros(n, dtype=dt_np)
        self.free_energy = np.zeros(n, dtype=dt_np)

        # Initialize world grid field to environmental baseline
        n_cells = self.grid_n * self.grid_n
        self.grid_lambda = np.full(n_cells, self.config.lambda_base, dtype=dt_np)
        self.grid_env_x = np.full(n_cells, self.config.env_bx, dtype=dt_np)
        self.grid_env_y = np.full(n_cells, self.config.env_by, dtype=dt_np)
        self.grid_zx = self.grid_env_x.copy()
        self.grid_zy = self.grid_env_y.copy()
        self.grid_c = np.zeros(n_cells, dtype=dt_np)
        self.grid_alpha = np.zeros(n_cells, dtype=dt_np)

        # Initial vectorized spatial-hash neighbor population
        self.slot_peer = np.full((n, k_max), n, dtype=np.int32)
        self.slot_w = np.full((n, k_max), 0.55, dtype=dt_np)
        self.slot_last_seen = np.full((n, k_max), -1, dtype=np.int32)

        self.frame_id = 0
        self.time = 0.0
        self._step_counter = 0

        self._init_slots_from_spatial_hash()
        if self.config.comm_cut:
            self.slot_w.fill(0.0)

    def _init_slots_from_spatial_hash(self) -> None:
        """Vectorized initial build of `(slot_peer, slot_w)` from 2D spatial hash."""
        n = self.n_agents
        k_max = self.k_max
        r_search = max(self.config.sense_cutoff, self.config.body_radius) * 1.05
        cand, d2 = build_spatial_hash_candidates(self.x, self.y, r_search)
        m = cand.shape[1]
        take = min(k_max, m)
        order = np.argsort(d2, axis=1)[:, :take]
        rows = np.arange(n, dtype=np.int32)[:, None]
        chosen_peers = cand[rows, order]
        chosen_d2 = d2[rows, order]
        valid = (chosen_peers < n) & np.isfinite(chosen_d2)

        self.slot_peer[:, :take] = np.where(valid, chosen_peers, n)
        self.slot_last_seen[:, :take] = np.where(valid, 0, -1)
        safe_j = np.where(valid, chosen_peers, 0)
        pi_init = _trust_prior_prob_np(
            self.sigma2[:, None],
            self.sigma2[safe_j],
            self.config.prior_logit_bias,
            self.config.ig_weight,
            self.config.sigma_soc2,
        )
        # Blend slightly toward 0.55 on fresh initialization (matching SocialFieldProto)
        init_w = np.clip(0.5 * pi_init + 0.5 * 0.55, _W_EPS, 1.0 - _W_EPS)
        self.slot_w[:, :take] = np.where(valid, init_w, 0.5)

    def refresh_neighbors(self) -> None:
        """Merge newly entering spatial-hash neighbors into persistent Option-A LRU slots.

        Existing remembered peers outside `r_cut` stay in `slot_peer` (allowing Option-A
        slot-set KL to smoothly relax their trust toward `pi_ij`) until either relaxed
        (`|W - pi| < 1e-5`) or evicted LRU to make room for a new in-range peer.
        """
        n = self.n_agents
        k_max = self.k_max
        step_now = self._step_counter
        r_cut = self.config.sense_cutoff
        r_search = max(r_cut, self.config.body_radius) * 1.05
        r_cut2 = r_cut * r_cut

        # Update last_seen for existing slots and free fully-relaxed out-of-range slots
        valid_slot = (self.slot_peer >= 0) & (self.slot_peer < n)
        safe_peer = np.where(valid_slot, self.slot_peer, 0)
        dx_s = self.x[:, None] - self.x[safe_peer]
        dy_s = self.y[:, None] - self.y[safe_peer]
        d2_s = np.where(valid_slot, dx_s * dx_s + dy_s * dy_s, np.inf)
        in_cut_slot = valid_slot & (d2_s < r_cut2)
        self.slot_last_seen = np.where(in_cut_slot, step_now, self.slot_last_seen)

        # Safely evict out-of-range slots whose trust has already relaxed to pi_prior (KL ~ 0)
        if not self.config.comm_cut:
            pi_s = _trust_prior_prob_np(
                self.sigma2[:, None],
                self.sigma2[safe_peer],
                self.config.prior_logit_bias,
                self.config.ig_weight,
                self.config.sigma_soc2,
            )
            relaxed_out = valid_slot & (~in_cut_slot) & (np.abs(self.slot_w - pi_s) < 1e-5)
            self.slot_peer = np.where(relaxed_out, n, self.slot_peer)
            self.slot_last_seen = np.where(relaxed_out, -1, self.slot_last_seen)

        # Discover current in-range candidates via uniform 2D spatial hash
        cand, d2 = build_spatial_hash_candidates(self.x, self.y, r_search)
        in_range = (cand < n) & np.isfinite(d2)

        # Vectorized membership test against existing slots: O(N * M * K_max) with O(N * M) mem
        already = np.zeros_like(in_range, dtype=bool)
        for k in range(k_max):
            already |= cand == self.slot_peer[:, k : k + 1]

        new_rows, new_cols = np.nonzero(in_range & (~already))
        if new_rows.size == 0:
            return

        for idx in range(new_rows.size):
            i = int(new_rows[idx])
            j = int(cand[i, int(new_cols[idx])])
            peers_i = self.slot_peer[i]
            # Avoid duplicates if a candidate appeared twice
            if np.any(peers_i == j):
                continue
            empty_locs = np.nonzero(peers_i >= n)[0]
            if empty_locs.size > 0:
                slot = int(empty_locs[0])
            else:
                # Evict LRU slot (preferring out-of-range oldest last_seen)
                slot = int(np.argmin(self.slot_last_seen[i]))
            self.slot_peer[i, slot] = j
            self.slot_last_seen[i, slot] = step_now
            if self.config.comm_cut:
                self.slot_w[i, slot] = 0.0
            else:
                pi_ij = float(
                    _trust_prior_prob_np(
                        np.asarray(self.sigma2[i]),
                        np.asarray(self.sigma2[j]),
                        self.config.prior_logit_bias,
                        self.config.ig_weight,
                        self.config.sigma_soc2,
                    )
                )
                self.slot_w[i, slot] = pi_ij

    def set_params(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Apply live parameter updates (accepts both snake_case and camelCase keys)."""
        structural_changed = False
        for raw_key, value in patch.items():
            key = _CAMEL_TO_SNAKE.get(raw_key, raw_key)
            if not hasattr(self.config, key):
                continue
            if key == "comm_cut":
                self.set_comm_cut(bool(value))
                continue
            if key in ("n_agents", "k_max", "grid_n", "half_extent", "precision"):
                # Structural changes require rebuilding arrays/compiled shapes; skip in-place mutation
                if getattr(self.config, key) != value:
                    structural_changed = True
                continue
            current = getattr(self.config, key)
            if isinstance(current, bool):
                setattr(self.config, key, bool(value))
            elif isinstance(current, int):
                setattr(self.config, key, int(value))
            else:
                setattr(self.config, key, float(value))
            if key == "world_radius" and "world_cutoff" not in patch and "worldCutoff" not in patch:
                self.config.world_cutoff = 3.0 * float(value)
            if key == "lambda_base":
                self.grid_lambda.fill(max(1e-6, float(value)))
            if key == "env_bx":
                self.grid_env_x.fill(float(value))
            if key == "env_by":
                self.grid_env_y.fill(float(value))
        return {
            "params": self.config.to_wire_dict(),
            "structuralIgnored": structural_changed,
        }

    def set_term_enabled(self, term_id: str, enabled: bool) -> None:
        """Enable or disable a VFE term live with zero XLA recompilation."""
        if term_id not in TERM_ID_TO_INDEX:
            raise ValueError(f"Unknown term id: {term_id!r}")
        if enabled:
            self.disabled_terms.discard(term_id)
        else:
            self.disabled_terms.add(term_id)

    def set_comm_cut(self, cut: bool) -> None:
        """Toggle Atlas Tile 01 `commCut` counterfactual switch cleanly."""
        cut_bool = bool(cut)
        prev = self.config.comm_cut
        self.config.comm_cut = cut_bool
        if cut_bool:
            self.slot_w.fill(0.0)
        elif prev and not cut_bool:
            # Re-seed active slots from analytical Bayesian IG prior when commCut is lifted
            valid = (self.slot_peer >= 0) & (self.slot_peer < self.n_agents)
            safe_j = np.where(valid, self.slot_peer, 0)
            pi_restored = _trust_prior_prob_np(
                self.sigma2[:, None],
                self.sigma2[safe_j],
                self.config.prior_logit_bias,
                self.config.ig_weight,
                self.config.sigma_soc2,
            )
            self.slot_w = np.where(valid, pi_restored, 0.5).astype(self._np_dtype)

    def step(self, dt: float | None = None, *, refresh_hash: bool = True) -> None:
        """Advance all agents and the linear mutable world field by `dt` via exact `jax.grad`."""
        dt_val = float(self.config.dt if dt is None else dt)
        if dt_val < 0.0 or not math.isfinite(dt_val):
            raise ValueError(f"dt must be finite and >= 0, got {dt_val}")

        if refresh_hash:
            self.refresh_neighbors()

        dt_jnp = self._jnp_dtype
        dt_np = self._np_dtype
        p_vec = self.config.to_param_vector(dtype=dt_jnp)
        term_mask = self._term_mask_jnp()
        comm_cut_flag = jnp.asarray(1.0 if self.config.comm_cut else 0.0, dtype=dt_jnp)

        all_x = jnp.asarray(self.x, dtype=dt_jnp)
        all_y = jnp.asarray(self.y, dtype=dt_jnp)
        all_vx = jnp.asarray(self.vx, dtype=dt_jnp)
        all_vy = jnp.asarray(self.vy, dtype=dt_jnp)
        all_bx = jnp.asarray(self.bx, dtype=dt_jnp)
        all_by = jnp.asarray(self.by, dtype=dt_jnp)
        all_sx = jnp.asarray(self.sx, dtype=dt_jnp)
        all_sy = jnp.asarray(self.sy, dtype=dt_jnp)
        all_q = jnp.asarray(self.gate_logit, dtype=dt_jnp)
        all_w = jnp.asarray(self.slot_w, dtype=dt_jnp)
        all_b0x = jnp.asarray(self.b0x, dtype=dt_jnp)
        all_b0y = jnp.asarray(self.b0y, dtype=dt_jnp)
        all_sigma2 = jnp.asarray(self.sigma2, dtype=dt_jnp)
        all_peers = jnp.asarray(self.slot_peer, dtype=jnp.int32)
        grid_zx = jnp.asarray(self.grid_zx, dtype=dt_jnp)
        grid_zy = jnp.asarray(self.grid_zy, dtype=dt_jnp)

        energies, grads = self._vmap_vfe_and_grad(
            all_x,
            all_y,
            all_vx,
            all_vy,
            all_bx,
            all_by,
            all_sx,
            all_sy,
            all_q,
            all_w,
            all_b0x,
            all_b0y,
            all_sigma2,
            all_peers,
            grid_zx,
            grid_zy,
            self.cell_x,
            self.cell_y,
            p_vec,
            term_mask,
            comm_cut_flag,
        )
        g_x, g_y, g_vx, g_vy, g_bx, g_by, g_sx, g_sy, g_q, g_w = grads

        # Variational gradient-flow integration (matching SocialFieldProto rates)
        new_bx = all_bx - dt_val * 0.9 * g_bx
        new_by = all_by - dt_val * 0.9 * g_by
        new_sx = all_sx - dt_val * 1.4 * g_sx
        new_sy = all_sy - dt_val * 1.4 * g_sy
        new_vx = all_vx - dt_val * (0.45 * g_x + g_vx)
        new_vy = all_vy - dt_val * (0.45 * g_y + g_vy)
        new_x = all_x + dt_val * new_vx
        new_y = all_y + dt_val * new_vy
        new_q = jnp.clip(all_q - dt_val * 1.5 * g_q, -4.0, 4.0)

        if self.config.comm_cut:
            new_w = jnp.zeros_like(all_w)
        else:
            valid = (all_peers >= 0) & (all_peers < self.n_agents)
            wc = _clamp_prob(all_w, self._prob_eps)
            logit_w = jnp.log(wc / (1.0 - wc))
            next_logit = jnp.clip(logit_w - dt_val * 2.5 * g_w, -10.0, 10.0)
            new_w = jnp.where(valid, _clamp_prob(jax.nn.sigmoid(next_logit), self._prob_eps), 0.5)

        # Advance pure linear T1 SpatialGridField PDE via exact exponential-Euler
        coupling_w = self.config.eta_w * jax.nn.sigmoid(new_q)
        new_zx, new_zy, new_c, new_alpha = self._step_world_field(
            jnp.asarray(dt_val, dtype=dt_jnp),
            new_x,
            new_y,
            new_sx,
            new_sy,
            coupling_w,
            grid_zx,
            grid_zy,
            jnp.asarray(self.grid_env_x, dtype=dt_jnp),
            jnp.asarray(self.grid_env_y, dtype=dt_jnp),
            jnp.asarray(self.grid_lambda, dtype=dt_jnp),
            self.cell_x,
            self.cell_y,
            p_vec[13],
        )

        new_sigma2, new_emp = self._compute_diagnostics(
            new_x,
            new_y,
            new_q,
            new_w,
            all_peers,
            new_alpha,
            self.cell_x,
            self.cell_y,
            p_vec,
            comm_cut_flag,
        )

        # Pull updated arrays back to mutable host NumPy state
        self.x = np.array(new_x, dtype=dt_np, copy=True)
        self.y = np.array(new_y, dtype=dt_np, copy=True)
        self.vx = np.array(new_vx, dtype=dt_np, copy=True)
        self.vy = np.array(new_vy, dtype=dt_np, copy=True)
        self.bx = np.array(new_bx, dtype=dt_np, copy=True)
        self.by = np.array(new_by, dtype=dt_np, copy=True)
        self.sx = np.array(new_sx, dtype=dt_np, copy=True)
        self.sy = np.array(new_sy, dtype=dt_np, copy=True)
        self.gate_logit = np.array(new_q, dtype=dt_np, copy=True)
        self.slot_w = np.array(new_w, dtype=dt_np, copy=True)
        self.sigma2 = np.array(new_sigma2, dtype=dt_np, copy=True)
        self.empowerment = np.array(new_emp, dtype=dt_np, copy=True)
        self.free_energy = np.array(energies, dtype=dt_np, copy=True)
        self.grid_zx = np.array(new_zx, dtype=dt_np, copy=True)
        self.grid_zy = np.array(new_zy, dtype=dt_np, copy=True)
        self.grid_c = np.array(new_c, dtype=dt_np, copy=True)
        self.grid_alpha = np.array(new_alpha, dtype=dt_np, copy=True)

        self.time += dt_val
        self.frame_id += 1
        self._step_counter += 1

    def eval_agent_vfe_and_grad(self, agent_id: int) -> tuple[float, dict[str, Any]]:
        """Evaluate total active VFE and exact `jax.grad` for a single agent (holding slots fixed)."""
        i = self._check_agent_id(agent_id)
        bd = self.eval_term_breakdown(i, include_full_grad=True)
        total_grad: dict[str, Any] = {
            "x": 0.0,
            "y": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "bx": 0.0,
            "by": 0.0,
            "sx": 0.0,
            "sy": 0.0,
            "gate_logit": 0.0,
            "slot_w": np.zeros(self.k_max, dtype=np.float64),
        }
        for entry in bd["terms"]:
            if not entry["enabled"]:
                continue
            g = entry["grad"]
            for k in ("x", "y", "vx", "vy", "bx", "by", "sx", "sy", "gate_logit"):
                total_grad[k] += g[k]
            total_grad["slot_w"] += np.asarray(g["slot_w"], dtype=np.float64)
        return float(bd["totalEnergy"]), total_grad

    def eval_term_breakdown(
        self,
        agent_id: int,
        *,
        include_full_grad: bool = False,
    ) -> dict[str, Any]:
        """Compute exact per-term energy and `jax.grad` breakdown with T0/T1/T2 provenance."""
        i = self._check_agent_id(agent_id)
        dt_jnp = self._jnp_dtype
        p_vec = self.config.to_param_vector(dtype=dt_jnp)
        comm_cut_flag = jnp.asarray(1.0 if self.config.comm_cut else 0.0, dtype=dt_jnp)
        coords_i = (
            jnp.asarray(self.x[i], dtype=dt_jnp),
            jnp.asarray(self.y[i], dtype=dt_jnp),
            jnp.asarray(self.vx[i], dtype=dt_jnp),
            jnp.asarray(self.vy[i], dtype=dt_jnp),
            jnp.asarray(self.bx[i], dtype=dt_jnp),
            jnp.asarray(self.by[i], dtype=dt_jnp),
            jnp.asarray(self.sx[i], dtype=dt_jnp),
            jnp.asarray(self.sy[i], dtype=dt_jnp),
            jnp.asarray(self.gate_logit[i], dtype=dt_jnp),
            jnp.asarray(self.slot_w[i], dtype=dt_jnp),
        )
        energies_j, grads_j = self._single_breakdown(
            coords_i,
            jnp.asarray(self.b0x[i], dtype=dt_jnp),
            jnp.asarray(self.b0y[i], dtype=dt_jnp),
            jnp.asarray(self.sigma2[i], dtype=dt_jnp),
            jnp.asarray(self.slot_peer[i], dtype=jnp.int32),
            jnp.asarray(self.x, dtype=dt_jnp),
            jnp.asarray(self.y, dtype=dt_jnp),
            jnp.asarray(self.vx, dtype=dt_jnp),
            jnp.asarray(self.vy, dtype=dt_jnp),
            jnp.asarray(self.sx, dtype=dt_jnp),
            jnp.asarray(self.sy, dtype=dt_jnp),
            jnp.asarray(self.sigma2, dtype=dt_jnp),
            jnp.asarray(self.grid_zx, dtype=dt_jnp),
            jnp.asarray(self.grid_zy, dtype=dt_jnp),
            self.cell_x,
            self.cell_y,
            p_vec,
            comm_cut_flag,
        )

        energies = np.asarray(energies_j, dtype=np.float64)
        gx, gy, gvx, gvy, gbx, gby, gsx, gsy, gq, gw = [
            np.asarray(arr, dtype=np.float64) for arr in grads_j
        ]

        by_tier: dict[str, float] = {tier: 0.0 for tier in PROVENANCE_TIERS}
        total_energy = 0.0
        active_count = 0
        disabled_count = 0
        has_graft_debt = False
        term_entries: list[dict[str, Any]] = []

        for idx, meta in enumerate(TERM_REGISTRY):
            enabled = meta.id not in self.disabled_terms
            if not enabled:
                disabled_count += 1
                entry: dict[str, Any] = {
                    "id": meta.id,
                    "label": meta.label,
                    "equation": meta.equation,
                    "provenance": meta.provenance,
                    "dof": meta.dof,
                    "exactGrad": meta.exact_grad,
                    "enabled": False,
                    "energy": 0.0,
                    "spatialForce": [0.0, 0.0],
                    "beliefForce": [0.0, 0.0],
                    "gradNorm": 0.0,
                }
                if include_full_grad:
                    entry["grad"] = {
                        "x": 0.0,
                        "y": 0.0,
                        "vx": 0.0,
                        "vy": 0.0,
                        "bx": 0.0,
                        "by": 0.0,
                        "sx": 0.0,
                        "sy": 0.0,
                        "gate_logit": 0.0,
                        "slot_w": [0.0] * self.k_max,
                    }
                term_entries.append(entry)
                continue

            active_count += 1
            if meta.provenance == "T3_GRAFT_DEBT":
                has_graft_debt = True
            e_val = float(energies[idx])
            total_energy += e_val
            by_tier[meta.provenance] += e_val

            g_sq = (
                float(gx[idx] ** 2 + gy[idx] ** 2 + gvx[idx] ** 2 + gvy[idx] ** 2)
                + float(gbx[idx] ** 2 + gby[idx] ** 2 + gsx[idx] ** 2 + gsy[idx] ** 2)
                + float(gq[idx] ** 2)
                + float(np.sum(gw[idx] ** 2))
            )
            entry = {
                "id": meta.id,
                "label": meta.label,
                "equation": meta.equation,
                "provenance": meta.provenance,
                "dof": meta.dof,
                "exactGrad": meta.exact_grad,
                "enabled": True,
                "energy": e_val,
                "spatialForce": [float(-gx[idx]), float(-gy[idx])],
                "beliefForce": [float(-gbx[idx]), float(-gby[idx])],
                "gradNorm": math.sqrt(g_sq),
            }
            if include_full_grad:
                entry["grad"] = {
                    "x": float(gx[idx]),
                    "y": float(gy[idx]),
                    "vx": float(gvx[idx]),
                    "vy": float(gvy[idx]),
                    "bx": float(gbx[idx]),
                    "by": float(gby[idx]),
                    "sx": float(gsx[idx]),
                    "sy": float(gsy[idx]),
                    "gate_logit": float(gq[idx]),
                    "slot_w": [float(v) for v in gw[idx]],
                }
            term_entries.append(entry)

        return {
            "targetId": i,
            "totalEnergy": total_energy,
            "byTier": by_tier,
            "activeCount": active_count,
            "disabledCount": disabled_count,
            "hasGraftDebt": has_graft_debt,
            "commCutActive": self.config.comm_cut,
            "terms": term_entries,
        }

    def describe_provenance(self) -> dict[str, Any]:
        """Return JSON-safe `ProvenanceSummary` matching `aif-ts` `MilestoneScore` contracts."""
        active_terms = [t for t in TERM_REGISTRY if t.id not in self.disabled_terms]
        all_descriptors = [t.to_wire_dict() for t in active_terms]
        all_descriptors.append(AUX_WORLD_FIELD_PROVENANCE.to_wire_dict())

        counts = {tier: 0 for tier in PROVENANCE_TIERS}
        dof_by_tier = {tier: 0 for tier in PROVENANCE_TIERS}
        phenomena_set: set[str] = set()
        agent_terms = 0
        exact_grad_agent_terms = 0

        for desc in all_descriptors:
            tier = str(desc["provenance"])
            dof = int(desc["dof"])
            counts[tier] += 1
            dof_by_tier[tier] += dof
            if tier != "T1_WORLD_PHYSICS":
                agent_terms += 1
                if desc["exactGrad"]:
                    exact_grad_agent_terms += 1
            for ph in desc.get("phenomena", ()):
                phenomena_set.add(str(ph))

        total_terms = len(all_descriptors)
        total_dof = sum(dof_by_tier.values())
        graft_debt_score = counts["T3_GRAFT_DEBT"] * 3.0 + dof_by_tier["T3_GRAFT_DEBT"] * 0.5
        effective_complexity = (
            0.5 * counts["T1_WORLD_PHYSICS"]
            + 1.0 * counts["T2_REGIME_PRIOR"]
            + 3.0 * counts["T3_GRAFT_DEBT"]
            + 0.25 * (dof_by_tier["T2_REGIME_PRIOR"] + dof_by_tier["T3_GRAFT_DEBT"])
        )
        vfe_purity_ratio = (
            float((counts["T0_PURE_AIF"] + counts["T1_WORLD_PHYSICS"]) / total_terms)
            if total_terms > 0
            else 0.0
        )
        exact_grad_share = (
            float(exact_grad_agent_terms / agent_terms) if agent_terms > 0 else 1.0
        )

        return {
            "modelId": "jax_social_field_tier4",
            "modelLabel": "Tier-4 JAX Multi-Agent Active Inference Field",
            "terms": all_descriptors,
            "disabledTermIds": sorted(self.disabled_terms),
            "hasCommCut": True,
            "commCutActive": self.config.comm_cut,
            "score": {
                "counts": counts,
                "dofByTier": dof_by_tier,
                "totalTerms": total_terms,
                "totalDof": total_dof,
                "graftDebtScore": graft_debt_score,
                "effectiveComplexity": effective_complexity,
                "vfePurityRatio": vfe_purity_ratio,
                "exactGradShare": exact_grad_share,
                "phenomenaCount": len(phenomena_set),
            },
        }

    def verify_gradients(
        self,
        agent_id: int = 0,
        *,
        eps: float | None = None,
        tolerance: float | None = None,
        rel_tol: float = 0.0,
    ) -> dict[str, Any]:
        """Verify `jax.grad` against central finite differences (`GradientVerificationReport`)."""
        i = self._check_agent_id(agent_id)
        if eps is None:
            eps = 1e-6 if self.precision == "float64" else 1e-3
        if tolerance is None:
            tolerance = 1e-8 if self.precision == "float64" else 5e-2
        _, analytic = self.eval_agent_vfe_and_grad(i)

        def eval_scalar() -> float:
            val, _ = self.eval_agent_vfe_and_grad(i)
            return val

        coords: list[dict[str, Any]] = []
        scalar_arrays: tuple[tuple[str, np.ndarray], ...] = (
            ("x", self.x),
            ("y", self.y),
            ("vx", self.vx),
            ("vy", self.vy),
            ("bx", self.bx),
            ("by", self.by),
            ("sx", self.sx),
            ("sy", self.sy),
            ("gate_logit", self.gate_logit),
        )

        max_abs_err = 0.0
        max_rel_err = 0.0
        worst_coord = f"a[{i}].x"
        all_passed = True

        for name, arr in scalar_arrays:
            orig = float(arr[i])
            arr[i] = orig + eps
            f_plus = eval_scalar()
            arr[i] = orig - eps
            f_minus = eval_scalar()
            arr[i] = orig
            fd = (f_plus - f_minus) / (2.0 * eps)
            ana = float(analytic[name])
            err = abs(ana - fd)
            scale = max(1.0, abs(ana), abs(fd))
            r_err = err / scale
            passed = math.isfinite(err) and err < (tolerance + rel_tol * scale)
            if err > max_abs_err:
                max_abs_err = err
                worst_coord = f"a[{i}].{name}"
            if r_err > max_rel_err:
                max_rel_err = r_err
            if not passed:
                all_passed = False
            coords.append(
                {
                    "name": f"a[{i}].{name}",
                    "analytic": ana,
                    "numeric": fd,
                    "absErr": err,
                    "relErr": r_err,
                    "passed": passed,
                }
            )

        for slot in range(self.k_max):
            peer = int(self.slot_peer[i, slot])
            if peer < 0 or peer >= self.n_agents:
                continue
            orig = float(self.slot_w[i, slot])
            step_w = min(eps, 0.25 * min(orig - self._prob_eps, 1.0 - self._prob_eps - orig))
            if step_w <= 0.0:
                continue
            self.slot_w[i, slot] = orig + step_w
            f_plus = eval_scalar()
            self.slot_w[i, slot] = orig - step_w
            f_minus = eval_scalar()
            self.slot_w[i, slot] = orig
            fd = (f_plus - f_minus) / (2.0 * step_w)
            ana = float(analytic["slot_w"][slot])
            err = abs(ana - fd)
            scale = max(1.0, abs(ana), abs(fd))
            r_err = err / scale
            passed = math.isfinite(err) and err < (tolerance + rel_tol * scale)
            if err > max_abs_err:
                max_abs_err = err
                worst_coord = f"W[{i},{peer}]"
            if r_err > max_rel_err:
                max_rel_err = r_err
            if not passed:
                all_passed = False
            coords.append(
                {
                    "name": f"W[{i},{peer}]",
                    "analytic": ana,
                    "numeric": fd,
                    "absErr": err,
                    "relErr": r_err,
                    "passed": passed,
                }
            )

        return {
            "ok": all_passed,
            "maxAbsErr": max_abs_err,
            "maxRelErr": max_rel_err,
            "worstCoord": worst_coord,
            "tol": tolerance,
            "relTol": rel_tol,
            "eps": eps,
            "coords": coords,
        }

    def extract_top_k_edges(
        self,
        max_edges: int = 512,
        min_weight: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract up to `max_edges` strongest in-range directed trust edges as SoA arrays."""
        if self.config.comm_cut or max_edges <= 0:
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
            )

        n = self.n_agents
        valid = (self.slot_peer >= 0) & (self.slot_peer < n)
        safe_j = np.where(valid, self.slot_peer, 0)
        dx = self.x[:, None] - self.x[safe_j]
        dy = self.y[:, None] - self.y[safe_j]
        in_range = valid & ((dx * dx + dy * dy) < (self.config.sense_cutoff**2))
        mask = in_range & (self.slot_w >= min_weight)
        src_i, slot_k = np.nonzero(mask)
        if src_i.size == 0:
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
            )
        dst_j = self.slot_peer[src_i, slot_k]
        weights = self.slot_w[src_i, slot_k]
        if weights.size > max_edges:
            top_idx = np.argpartition(weights, -max_edges)[-max_edges:]
            order = top_idx[np.argsort(weights[top_idx])[::-1]]
            src_i = src_i[order]
            dst_j = dst_j[order]
            weights = weights[order]
        return (
            src_i.astype(np.uint32, copy=False),
            dst_j.astype(np.uint32, copy=False),
            weights.astype(np.float32, copy=False),
        )

    def snapshot_soa_arrays(
        self,
        *,
        include_grid: bool = True,
        include_edges: bool = True,
        max_edges: int = 512,
    ) -> dict[str, Any]:
        """Build `float32` SoA snapshot arrays ready for binary wire packing."""
        mask_gap = np.hypot(self.sx - self.bx, self.sy - self.by)
        gate = 1.0 / (1.0 + np.exp(-np.clip(self.gate_logit, -30.0, 30.0)))

        out: dict[str, Any] = {
            "frame_id": self.frame_id,
            "t": float(self.time),
            "count": self.n_agents,
            "x": self.x.astype(np.float32),
            "y": self.y.astype(np.float32),
            "vx": self.vx.astype(np.float32),
            "vy": self.vy.astype(np.float32),
            "bx": self.bx.astype(np.float32),
            "by": self.by.astype(np.float32),
            "sx": self.sx.astype(np.float32),
            "sy": self.sy.astype(np.float32),
            "sigma2": self.sigma2.astype(np.float32),
            "empowerment": self.empowerment.astype(np.float32),
            "mask_gap": mask_gap.astype(np.float32),
            "gate": gate.astype(np.float32),
        }

        if include_grid:
            out["grid_n"] = self.grid_n
            out["grid_zx"] = self.grid_zx.astype(np.float32)
            out["grid_zy"] = self.grid_zy.astype(np.float32)
            out["grid_lambda"] = self.grid_lambda.astype(np.float32)
            out["grid_alpha"] = self.grid_alpha.astype(np.float32)
        else:
            out["grid_n"] = 0

        if include_edges:
            e_src, e_dst, e_w = self.extract_top_k_edges(max_edges=max_edges)
            out["edge_src"] = e_src
            out["edge_dst"] = e_dst
            out["edge_weight"] = e_w
            out["edge_count"] = int(e_w.size)
        else:
            out["edge_count"] = 0

        return out

    def summarize(self) -> dict[str, float]:
        """Compute concise behavioral summary metrics (consensus, trust, world depth, mask gap)."""
        mag = np.hypot(self.bx, self.by)
        nonzero = mag > 1e-8
        ux = np.where(nonzero, self.bx / np.where(nonzero, mag, 1.0), 0.0)
        uy = np.where(nonzero, self.by / np.where(nonzero, mag, 1.0), 0.0)
        consensus = float(math.hypot(float(ux.mean()), float(uy.mean())))
        mask_gap = float(np.hypot(self.sx - self.bx, self.sy - self.by).mean())

        valid = (self.slot_peer >= 0) & (self.slot_peer < self.n_agents)
        if self.config.comm_cut or not np.any(valid):
            mean_trust = 0.0
        else:
            mean_trust = float(self.slot_w[valid].mean())

        world_disp = np.hypot(self.grid_zx - self.grid_env_x, self.grid_zy - self.grid_env_y)
        world_depth = float(np.sqrt(np.mean(world_disp * world_disp)))

        return {
            "time": float(self.time),
            "frameId": float(self.frame_id),
            "meanBeliefMag": float(mag.mean()),
            "beliefConsensus": consensus,
            "meanMaskGap": mask_gap,
            "meanTrust": mean_trust,
            "worldDepth": world_depth,
            "meanFreeEnergy": float(self.free_energy.mean()) if self.free_energy.size else 0.0,
        }

    def world_metric_summary(self) -> dict[str, Any]:
        """Return JSON-safe `WorldMetricSummary` matching `aif-ts` runtime protocol."""
        s = self.summarize()
        if self.config.comm_cut:
            regime = "commCut (empirical solo)"
        elif s["meanMaskGap"] > 0.18:
            regime = "PIMO masking"
        elif s["beliefConsensus"] > 0.85:
            regime = "consensus"
        else:
            regime = "pluralistic field"
        return {
            "regimeLabel": regime,
            "meanFreeEnergy": s["meanFreeEnergy"],
            "beliefConsensus": s["beliefConsensus"],
            "meanMaskGap": s["meanMaskGap"],
            "meanTrust": s["meanTrust"],
            "extra": {
                "worldDepth": s["worldDepth"],
                "meanBeliefMag": s["meanBeliefMag"],
                "time": s["time"],
                "frameId": s["frameId"],
            },
        }

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    def _check_agent_id(self, agent_id: int) -> int:
        i = int(agent_id)
        if i < 0 or i >= self.n_agents:
            raise IndexError(f"agent_id {i} out of range [0, {self.n_agents})")
        return i
