"""Core mathematical primitives for continuous and discrete active inference."""

from aif.math.diff import (
    AnalyticalBackend,
    DiffBackend,
    FiniteDiffBackend,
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
from aif.math.linalg import spm_inv, spm_logdet, spm_softmax, spm_speye, spm_svd
from aif.math.tensors import (
    col_norm,
    dirichlet_novelty,
    expected_info_gain,
    kl_dirichlet,
    spm_betaln,
    spm_log,
    spm_psi,
    tensor_cross,
    tensor_dot,
)

__all__ = [
    "AnalyticalBackend",
    "DiffBackend",
    "FiniteDiffBackend",
    "JaxAutodiffBackend",
    "RegularizedStep",
    "col_norm",
    "delay_operator",
    "dirichlet_novelty",
    "expected_info_gain",
    "generalized_precision",
    "kl_dirichlet",
    "local_linearize",
    "resolve_diff_backend",
    "smooth_innovations",
    "spm_betaln",
    "spm_inv",
    "spm_log",
    "spm_logdet",
    "spm_psi",
    "spm_softmax",
    "spm_speye",
    "spm_svd",
    "temporal_embed",
    "tensor_cross",
    "tensor_dot",
]
