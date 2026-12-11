"""Tests for the pluggable InnerProductSpace type class, OverlappingAgencySystem, and Hierarchy Playground."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from aif.dsl import (
    AgencySpec,
    EmbeddingSubspace,
    EuclideanSpace,
    InnerProductSpace,
    OverlappingAgencySystem,
)
from aif.math.diff import FiniteDiffBackend
from aif.models.agency import (
    AGENCY_PRESETS,
    AgencyPlaygroundParams,
    build_agency_system,
    compute_hierarchy_phase_map,
    solve_agency_playground,
)
from aif.solvers.adem import solve_adem
from aif.workbench import assert_diagnostics_ok

HAS_JAX = importlib.util.find_spec("jax") is not None


def test_all_five_force_alignment_regimes() -> None:
    """All five overlapping-agency configurations produce distinct, principled dynamics."""
    results = {}
    for name in AGENCY_PRESETS:
        sys, _res, tr = solve_agency_playground(name)
        assert_diagnostics_ok(sys.compile(timesteps=12), check_jax=HAS_JAX)
        results[name] = tr

    # 1. Orthogonal pluralism: low hierarchy index, low subspace overlap, all memberships intact
    orth = results["orthogonal_pluralism"]
    assert orth["hierarchy_index"][-1] < 0.15
    assert orth["membership"][1, -1] > 0.95 and orth["membership"][2, -1] > 0.95
    assert orth["pimo_gap"][-1] < 0.05

    # 2. Aligned community: positive inner product, near-zero residual guilt, zero PIMO
    aligned = results["aligned_community"]
    assert aligned["pairwise"][0]["cosine"] > 0.70
    assert aligned["residual_guilt"][-1] < 0.50
    assert aligned["pimo_gap"][-1] < 0.05
    assert aligned["hierarchy_index"][-1] < 0.25

    # 3. Last-days + 30-year mortgage compartmentalization: top-right paradox quadrant (+x, +y)
    comp = results["last_days_mortgage"]
    assert comp["belief"][0, -1] > 0.45  # believes "last days" on X
    assert comp["belief"][1, -1] > 0.45  # still builds long-term life plan on Y
    assert comp["final_axis_shares"][1, 0] > 0.75  # Cult owns worldview (X)
    assert comp["final_axis_shares"][0, 1] > 0.75  # Self owns life plan (Y)
    assert comp["hierarchy_index"][-1] < 0.25

    # 4. Competing membranes: totalistic scope vs grounded Self -> high guilt & 2D PIMO split
    pimo = results["competing_membranes"]
    assert pimo["residual_guilt"][-1] > 5.0
    assert pimo["pimo_gap"][-1] > 0.35
    assert pimo["hierarchy_index"][-1] < 0.50

    # 5. Strict tree hierarchy: degenerate corner — full-rank Cult dominance + Ally severed
    hier = results["strict_hierarchy"]
    assert hier["hierarchy_index"][-1] > 0.80
    assert hier["final_axis_shares"][1, 0] > 0.85
    assert hier["final_axis_shares"][1, 1] > 0.85
    assert hier["membership"][2, -1] < 0.15  # outside Ally severed
    assert hier["belief"][0, -1] > 0.65 and hier["belief"][1, -1] < -0.35


def test_hierarchy_is_a_proper_subset_of_force_space() -> None:
    """2D (scope x subsumption) phase map shows strict hierarchy occupies only the top-right corner."""
    pm = compute_hierarchy_phase_map(grid_size=5, timesteps=24)
    assert 0.05 <= pm["hierarchyFraction"] <= 0.45

    by_coord = {(c["xi"], c["yi"]): c for c in pm["cells"]}
    assert by_coord[(0, 0)]["hierarchyIndex"] < 0.15  # bottom-left: orthogonal/pluralistic
    assert by_coord[(4, 4)]["hierarchyIndex"] > 0.80  # top-right: strict tree hierarchy
    assert by_coord[(4, 0)]["hierarchyIndex"] < 0.35  # bottom-right: totalism without subsumption != tree


def test_bimodal_membrane_flip_in_overlapping_agency() -> None:
    """Starting inside vs. outside the cult membrane yields distinct attractors at identical forces."""
    base = AGENCY_PRESETS["competing_membranes"]
    _, _, tr_in = solve_agency_playground(base)
    out_params = AgencyPlaygroundParams(**{**base.__dict__, "cult_initial_membership": 0.05})
    _, _, tr_out = solve_agency_playground(out_params)

    assert tr_in["membership"][1, -1] > 0.70
    assert tr_out["membership"][1, -1] < 0.10
    assert tr_out["belief"][0, -1] < -0.60  # freed to empirical reality on X
    assert tr_out["pimo_gap"][-1] < 0.05  # zero PIMO once outside


def test_pluggable_embedding_subspace_for_memetic_beliefs() -> None:
    """EmbeddingSubspace satisfies InnerProductSpace and runs ADEM directly on sentence beliefs."""
    # Deterministic semantic concept embedder (simulating a high-dim LLM embedding model)
    vocab_vectors = {
        "armageddon": np.array([1.0, -0.5, 0.8, 0.2, -0.4, 0.6]),
        "last": np.array([0.9, -0.4, 0.7, 0.1, -0.3, 0.5]),
        "obey": np.array([0.8, -0.8, 0.6, -0.2, -0.5, 0.4]),
        "devotion": np.array([0.7, -0.9, 0.5, -0.1, -0.6, 0.3]),
        "mortgage": np.array([-0.2, 1.0, -0.4, 0.6, 0.7, -0.3]),
        "career": np.array([-0.4, 0.9, -0.5, 0.8, 0.6, -0.2]),
        "degree": np.array([-0.5, 0.9, -0.6, 0.7, 0.5, -0.4]),
        "science": np.array([-1.0, 0.5, -0.8, 0.4, 0.6, -0.5]),
        "evidence": np.array([-0.9, 0.4, -0.7, 0.5, 0.7, -0.6]),
        "family": np.array([-0.6, 0.8, -0.4, 0.5, 0.8, -0.4]),
    }

    def toy_llm_embed(text: str) -> np.ndarray:
        words = [w.strip(".,!?").lower() for w in text.split()]
        vec = np.zeros(6, dtype=np.float64)
        for w in words:
            if w in vocab_vectors:
                vec += vocab_vectors[w]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-9 else vec

    s_cult = "Armageddon is imminent in these last days; obey with total devotion."
    s_self = "Trust science and evidence; pursue a degree, career, and mortgage."
    s_comp = "Armageddon is near in the last days, yet plan a mortgage and career."
    s_ally = "Love family and trust evidence for a healthy career."

    space = EmbeddingSubspace.from_sentences(
        [s_cult, s_self, s_comp, s_ally],
        toy_llm_embed,
        dim=2,
        axis_labels=("dogma_axis", "life_axis"),
    )
    assert isinstance(space, InnerProductSpace)
    assert isinstance(EuclideanSpace(("a", "b")), InnerProductSpace)

    # Agencies declared directly from English belief sentences!
    sys = OverlappingAgencySystem(
        "memetic_pimo",
        space=space,
        agencies=[
            AgencySpec(name="Self", direction=s_self, axis_precisions=(18.0, 18.0), is_embodied=True),
            AgencySpec(
                name="Cult",
                direction=s_cult,
                axis_precisions=(8.0, 8.0),
                policing_gain=0.4,
                membrane_threat=2.8,
            ),
            AgencySpec(name="Ally", direction=s_ally, axis_precisions=(8.0, 8.0)),
        ],
    )
    res = sys.compile(timesteps=32).solve()
    tr = sys.extract_traces(res)

    # Decode continuous private belief vs public speech back to nearest belief sentences!
    private_nearest = space.decode_nearest(tr["belief"][:, -1], top_k=1)[0][0]
    public_nearest = space.decode_nearest(tr["expression"][:, -1], top_k=1)[0][0]
    assert private_nearest in (s_self, s_ally)
    assert public_nearest == s_cult
    assert tr["pimo_gap"][-1] > 0.30


@pytest.mark.skipif(not HAS_JAX, reason="JAX optional dependency not installed")
def test_agency_jax_autodiff_parity() -> None:
    """OverlappingAgencySystem matches fine finite differences under JAX autodiff."""
    sys = build_agency_system("competing_membranes")
    prob = sys.compile(timesteps=18).compile()
    res_jax = solve_adem(prob, diff="jax")
    res_fd = solve_adem(prob, diff=FiniteDiffBackend(dx=1e-8))

    assert np.all(np.isfinite(res_jax.qU.v[1]))
    np.testing.assert_allclose(res_jax.qU.v[1], res_fd.qU.v[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(res_jax.qU.a[1], res_fd.qU.a[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(res_jax.pU.x[0], res_fd.pU.x[0], rtol=1e-4, atol=1e-5)
