"""Three-arm T-maze epistemic foraging POMDP (port of DEM_demo_MDP_X.m)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from aif.adapters.discrete import DiscreteModel


def build_tmaze_model(
    *,
    n_trials: int = 32,
    reward_prob: float = 0.98,
    utility: float = 6.0,
    tau: float = 12.0,
    context_right_trials: Sequence[int] = (0, 2),
    trial_overrides: Sequence[Mapping[str, Any]] | None = None,
) -> DiscreteModel:
    """Build the 3-arm T-maze epistemic foraging model via ``DiscreteModel``.

    Matches ``spm12/toolbox/DEM/DEM_demo_MDP_X.m``:
    - Factors: ``position`` (start, left, right, cue) and ``context`` (reward_left, reward_right)
    - Modalities: ``exteroceptive`` (5 location/cue outcomes) and ``interoceptive`` (neutral, pos, neg)
    - 10 allowable 2-step policies, Dirichlet learning on initial state priors ``d``
    """
    m = DiscreteModel(name="tmaze", tau=tau)
    m.add_factor(
        "position",
        states=["start", "left", "right", "cue"],
        actions=["go_start", "go_left", "go_right", "go_cue"],
    )
    m.add_factor("context", states=["reward_left", "reward_right"], actions=["stay"])

    m.add_modality("exteroceptive", outcomes=["start", "left", "right", "cue_left", "cue_right"])
    m.add_modality("interoceptive", outcomes=["neutral", "positive", "negative"])

    a = float(reward_prob)
    b = 1.0 - a

    A_ext = np.zeros((5, 4, 2), dtype=np.float64)
    A_ext[:, :, 0] = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    A_ext[:, :, 1] = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    A_int = np.zeros((3, 4, 2), dtype=np.float64)
    A_int[:, :, 0] = np.array([[1, 0, 0, 1], [0, a, b, 0], [0, b, a, 0]], dtype=np.float64)
    A_int[:, :, 1] = np.array([[1, 0, 0, 1], [0, b, a, 0], [0, a, b, 0]], dtype=np.float64)

    m.set_likelihood("exteroceptive", A_ext)
    m.set_likelihood("interoceptive", A_int)

    # Absorbing upper arms (left=1, right=2) once entered
    B_pos = np.zeros((4, 4, 4), dtype=np.float64)
    B_pos[:, :, 0] = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=np.float64)
    B_pos[:, :, 1] = np.array([[0, 0, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=np.float64)
    B_pos[:, :, 2] = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]], dtype=np.float64)
    B_pos[:, :, 3] = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]], dtype=np.float64)
    m.set_transition("position", B_pos)
    m.set_transition("context", np.eye(2, dtype=np.float64))

    C_ext = np.array([[-1, -1, -1], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float64)
    C_int = np.array(
        [[0, 0, 0], [utility, utility, utility], [-utility, -utility, -utility]],
        dtype=np.float64,
    )
    m.set_preferences("exteroceptive", C_ext)
    m.set_preferences("interoceptive", C_int)

    m.set_prior("position", concentration=np.array([128.0, 1.0, 1.0, 1.0]))
    m.set_prior("context", concentration=np.array([2.0, 2.0]))

    # 10 allowable 2-step policies matching DEM_demo_MDP_X.m
    named_policies = [
        {"position": ["go_start", "go_start"]},
        {"position": ["go_start", "go_left"]},
        {"position": ["go_start", "go_right"]},
        {"position": ["go_start", "go_cue"]},
        {"position": ["go_left", "go_left"]},
        {"position": ["go_right", "go_right"]},
        {"position": ["go_cue", "go_start"]},
        {"position": ["go_cue", "go_left"]},
        {"position": ["go_cue", "go_right"]},
        {"position": ["go_cue", "go_cue"]},
    ]
    m.set_policies(named_policies)
    m.set_initial_state({"position": "start", "context": "reward_left"})

    if trial_overrides is not None:
        m.with_trials(trial_overrides)
    elif n_trials > 1:
        right_set = set(context_right_trials)
        trials = [
            {
                "initial_state": {
                    "position": "start",
                    "context": "reward_right" if k in right_set else "reward_left",
                }
            }
            for k in range(n_trials)
        ]
        m.with_trials(trials)

    return m
