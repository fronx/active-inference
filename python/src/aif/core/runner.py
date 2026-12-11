"""Unified top-level solve() entry point across discrete and continuous models."""

from __future__ import annotations

from typing import Any

import numpy as np

from aif.core.types import ActiveInferenceAdapter, MultiTrialResult, SimulationResult
from aif.solvers.adem import ADEMProblem, ADEMResult, solve_adem
from aif.solvers.mdp_vb_x import MDPProblem, MDPResult, solve_mdp_vb_x


def solve(
    model: ActiveInferenceAdapter | ADEMProblem | MDPProblem | list[MDPProblem],
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    **kwargs: Any,
) -> SimulationResult | MultiTrialResult | ADEMResult | MDPResult | list[MDPResult]:
    """Solve any adapted model (continuous or discrete) or low-level solver problem."""
    if rng is None and seed is not None:
        rng = np.random.default_rng(seed)

    if isinstance(model, ActiveInferenceAdapter):
        return model.solve(rng=rng, **kwargs)
    if isinstance(model, ADEMProblem):
        return solve_adem(model, rng=rng, **kwargs)
    if isinstance(model, MDPProblem) or (
        isinstance(model, list) and model and isinstance(model[0], MDPProblem)
    ):
        return solve_mdp_vb_x(model, rng=rng, **kwargs)

    raise TypeError(
        f"Unsupported model type {type(model).__name__!r}. Expected a ContinuousAdapter, "
        "DiscreteAdapter, ContinuousModel, DiscreteModel, ADEMProblem, or MDPProblem."
    )
