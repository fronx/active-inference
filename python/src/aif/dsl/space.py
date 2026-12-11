"""Pluggable geometric & memetic latent-space type class (``InnerProductSpace``).

Allows Active Inference models (such as ``OverlappingAgencySystem``) to operate
uniformly over Euclidean coordinates, custom metric tensors, or projected LLM
sentence-embedding manifolds — requiring only ``encode``, ``inner_product``,
``squared_distance``, ``cosine_similarity``, and ``conflict``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aif.dsl.topology import xp_for


@runtime_checkable
class InnerProductSpace(Protocol):
    """Type class for continuous belief/memetic spaces supporting distance & alignment."""

    @property
    def dim(self) -> int: ...

    @property
    def axis_labels(self) -> tuple[str, ...]: ...

    def encode(self, item: Any) -> NDArray[np.float64]:
        """Map a domain value (vector, sentence, or concept) into ``R^dim``."""
        ...

    def inner_product(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        """Compute (optionally weighted) inner product ``<u, v>`` (NumPy & JAX safe)."""
        ...

    def squared_distance(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        """Compute (optionally weighted) squared distance ``||u - v||^2`` (NumPy & JAX safe)."""
        ...

    def cosine_similarity(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        """Compute smooth cosine alignment ``<u, v> / (||u|| ||v||)`` (NumPy & JAX safe)."""
        ...

    def conflict(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        """Directional conflict in ``[0, 1]``: ``0`` when aligned, ``1`` when opposed."""
        ...


@dataclass(frozen=True)
class EuclideanSpace:
    """Standard (or positive-weighted metric) Euclidean inner-product space over ``R^K``."""

    axes: tuple[str, ...]
    metric: tuple[float, ...] | None = None
    eps: float = 1e-4

    def __post_init__(self) -> None:
        if len(self.axes) < 1:
            raise ValueError("EuclideanSpace requires at least 1 axis.")
        if self.metric is not None and len(self.metric) != len(self.axes):
            raise ValueError(f"Metric length {len(self.metric)} does not match dim {len(self.axes)}.")

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def axis_labels(self) -> tuple[str, ...]:
        return self.axes

    def encode(self, item: Any) -> NDArray[np.float64]:
        arr = np.asarray(item, dtype=np.float64).reshape(-1)
        if arr.size != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {arr.size}.")
        return arr

    def _effective_weights(self, weights: Any | None, xp: Any) -> Any | None:
        if self.metric is None:
            return weights
        m = xp.asarray(self.metric, dtype=xp.float64)
        return m if weights is None else m * weights

    def inner_product(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        ns = xp if xp is not None else xp_for(u, v, weights)
        w = self._effective_weights(weights, ns)
        prod = u * v if w is None else w * u * v
        return ns.sum(prod, axis=-1)

    def squared_distance(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        ns = xp if xp is not None else xp_for(u, v, weights)
        diff = u - v
        w = self._effective_weights(weights, ns)
        sq = diff * diff if w is None else w * diff * diff
        return ns.sum(sq, axis=-1)

    def cosine_similarity(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        ns = xp if xp is not None else xp_for(u, v)
        dot = self.inner_product(u, v, xp=ns)
        nu = ns.sqrt(self.inner_product(u, u, xp=ns) + self.eps)
        nv = ns.sqrt(self.inner_product(v, v, xp=ns) + self.eps)
        return ns.clip(dot / (nu * nv), -1.0, 1.0)

    def conflict(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        return 0.5 * (1.0 - self.cosine_similarity(u, v, xp=xp))


class EmbeddingSubspace:
    """Projected semantic subspace over any LLM/sentence embedding model.

    Projects high-dimensional embeddings ``embed_fn(text) -> R^D`` onto an orthonormal
    ``K``-dimensional semantic basis (e.g. via SVD over prototype belief statements),
    preserving inner-product & cosine geometry while keeping ``solve_adem`` fast, and
    providing ``decode_nearest(coord)`` to read continuous belief/speech trajectories
    back into natural-language belief statements.
    """

    def __init__(
        self,
        *,
        embed_fn: Callable[[str], ArrayLike],
        basis: NDArray[np.float64],  # (K, D) orthonormal rows
        mean: NDArray[np.float64],  # (D,)
        axis_labels: Sequence[str] | None = None,
        prototypes: Sequence[tuple[str, NDArray[np.float64]]] = (),
        scale: float = 1.0,
    ) -> None:
        self._embed_fn = embed_fn
        self.basis = np.asarray(basis, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.scale = float(scale)
        k = int(self.basis.shape[0])
        labels = tuple(axis_labels) if axis_labels is not None else tuple(f"sem_{i}" for i in range(k))
        if len(labels) != k:
            raise ValueError(f"Expected {k} axis labels, got {len(labels)}.")
        self._base = EuclideanSpace(axes=labels)
        self._prototypes: list[tuple[str, NDArray[np.float64]]] = [
            (text, np.asarray(vec, dtype=np.float64).reshape(k)) for text, vec in prototypes
        ]

    @classmethod
    def from_sentences(
        cls,
        sentences: Sequence[str],
        embed_fn: Callable[[str], ArrayLike],
        *,
        dim: int = 2,
        axis_labels: Sequence[str] | None = None,
        target_radius: float = 1.0,
    ) -> EmbeddingSubspace:
        """Fit a ``dim``-dimensional semantic subspace from prototype belief statements via SVD."""
        if len(sentences) < dim:
            raise ValueError(f"Need at least {dim} prototype sentences to fit a {dim}D subspace.")
        raw = np.vstack([np.asarray(embed_fn(s), dtype=np.float64).reshape(1, -1) for s in sentences])
        mean = np.mean(raw, axis=0)
        centered = raw - mean[None, :]
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        basis = vt[:dim, :]  # (dim, D)
        proj = centered @ basis.T  # (N, dim)
        max_norm = float(np.max(np.linalg.norm(proj, axis=1)))
        scale = float(target_radius / max_norm) if max_norm > 1e-12 else 1.0
        scaled_proj = proj * scale
        prototypes = [(sentences[i], scaled_proj[i]) for i in range(len(sentences))]
        return cls(
            embed_fn=embed_fn,
            basis=basis,
            mean=mean,
            axis_labels=axis_labels,
            prototypes=prototypes,
            scale=scale,
        )

    @property
    def dim(self) -> int:
        return self._base.dim

    @property
    def axis_labels(self) -> tuple[str, ...]:
        return self._base.axis_labels

    def encode(self, item: Any) -> NDArray[np.float64]:
        """Encode either a natural-language sentence (via ``embed_fn``) or a raw coordinate vector."""
        if isinstance(item, str):
            emb = np.asarray(self._embed_fn(item), dtype=np.float64).reshape(-1)
            return ((emb - self.mean) @ self.basis.T) * self.scale
        return self._base.encode(item)

    def decode_nearest(self, coord: ArrayLike, *, top_k: int = 3) -> list[tuple[str, float]]:
        """Return the ``top_k`` nearest prototype belief sentences by cosine similarity."""
        if not self._prototypes:
            return []
        vec = self._base.encode(coord)
        scored = [
            (text, float(self._base.cosine_similarity(vec, pvec)))
            for text, pvec in self._prototypes
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, int(top_k))]

    def inner_product(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        return self._base.inner_product(u, v, weights=weights, xp=xp)

    def squared_distance(
        self, u: Any, v: Any, *, weights: Any | None = None, xp: Any | None = None
    ) -> Any:
        return self._base.squared_distance(u, v, weights=weights, xp=xp)

    def cosine_similarity(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        return self._base.cosine_similarity(u, v, xp=xp)

    def conflict(self, u: Any, v: Any, *, xp: Any | None = None) -> Any:
        return self._base.conflict(u, v, xp=xp)
