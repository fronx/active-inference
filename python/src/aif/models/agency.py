"""Interactive 2D overlapping-agency force-alignment model ("Hierarchy as a Subset").

Demonstrates how strict tree hierarchy is merely one degenerate corner of force-alignment
space over a shared biological substrate with three overlapping agencies:

- ``Self`` (embodied individual): empirical reality + long-term personal life plan
- ``Cult`` (collective identity): tunable angle, subspace rank (scope), exclusivity, policing
- ``Ally`` (outside family/world): rival non-exclusive collective

Axes:
- ``worldview`` (X): ``-1`` = Empirical Reality / Open Future, ``+1`` = "Last Days" Dogma
- ``life_plan`` (Y): ``+1`` = Long-Term Life Plan (30-Yr Mortgage), ``-1`` = Total Devotion

All five canonical configurations run on the exact same ``OverlappingAgencySystem`` physics:
1. ``orthogonal_pluralism``: Cult claims only theology (X), Self/Ally own life plans (Y).
2. ``aligned_community``: Positive inner product across all three agencies (synergy).
3. ``last_days_mortgage``: Anisotropic compartmentalization (believes "last days" on X while
   building a long-term life plan on Y).
4. ``competing_membranes``: Totalistic scope clashes with grounded Self & Ally (peak PIMO & guilt).
5. ``strict_hierarchy``: Degenerate tree limit — full-rank Cult + severed Ally + attenuated Self.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from aif.core.types import SimulationResult
from aif.dsl.agency import AgencySpec, OverlappingAgencySystem
from aif.math.diff import DiffKind

AgencyPresetName = Literal[
    "orthogonal_pluralism",
    "aligned_community",
    "last_days_mortgage",
    "competing_membranes",
    "strict_hierarchy",
]


@dataclass(frozen=True)
class AgencyPlaygroundParams:
    """Continuous force-alignment parameters mapping all overlapping-agency regimes."""

    cult_angle_deg: float = -30.0  # Direction of Cult vector in 2D (worldview, life_plan)
    cult_scope: float = 0.25  # 0 = narrow theology-only (rank 1); 1 = totalistic full-rank (rank 2)
    self_attenuation: float = 0.0  # 0 = grounded body/mind; 1 = "heart is treacherous" suppression
    cult_exclusivity: float = 0.20  # 0 = pluralistic; 1 = actively severs misaligned Ally/Family
    cult_policing: float = 0.55  # 0 = open; 1 = strong boundary policing & membrane threat
    ally_strength: float = 0.35  # 0 = isolated; 1 = strong rival Family/World support
    cult_initial_membership: float = 1.0  # 1.0 = Start Inside; 0.05 = Start Outside
    ally_initial_membership: float = 1.0
    timesteps: int = 40


AGENCY_PRESETS: dict[AgencyPresetName, AgencyPlaygroundParams] = {
    "orthogonal_pluralism": AgencyPlaygroundParams(
        cult_angle_deg=0.0,
        cult_scope=0.0,
        self_attenuation=0.0,
        cult_exclusivity=0.0,
        cult_policing=0.0,
        ally_strength=0.15,
        cult_initial_membership=1.0,
        ally_initial_membership=1.0,
        timesteps=40,
    ),
    "aligned_community": AgencyPlaygroundParams(
        cult_angle_deg=128.0,
        cult_scope=0.70,
        self_attenuation=0.0,
        cult_exclusivity=0.0,
        cult_policing=0.0,
        ally_strength=0.65,
        cult_initial_membership=1.0,
        ally_initial_membership=1.0,
        timesteps=40,
    ),
    "last_days_mortgage": AgencyPlaygroundParams(
        cult_angle_deg=-28.0,
        cult_scope=0.25,
        self_attenuation=0.0,
        cult_exclusivity=0.20,
        cult_policing=0.55,
        ally_strength=0.35,
        cult_initial_membership=1.0,
        ally_initial_membership=1.0,
        timesteps=40,
    ),
    "competing_membranes": AgencyPlaygroundParams(
        cult_angle_deg=-35.0,
        cult_scope=1.0,
        self_attenuation=0.0,
        cult_exclusivity=0.0,
        cult_policing=0.75,
        ally_strength=0.45,
        cult_initial_membership=1.0,
        ally_initial_membership=1.0,
        timesteps=40,
    ),
    "strict_hierarchy": AgencyPlaygroundParams(
        cult_angle_deg=-35.0,
        cult_scope=1.0,
        self_attenuation=0.92,
        cult_exclusivity=0.95,
        cult_policing=0.90,
        ally_strength=0.50,
        cult_initial_membership=1.0,
        ally_initial_membership=1.0,
        timesteps=40,
    ),
}


def agency_preset(name: AgencyPresetName) -> AgencyPlaygroundParams:
    """Return canonical force-alignment parameters for a named preset."""
    if name not in AGENCY_PRESETS:
        raise ValueError(f"Unknown agency preset: {name!r}. Expected one of {tuple(AGENCY_PRESETS)}.")
    return AGENCY_PRESETS[name]


def build_agency_system(
    params: AgencyPlaygroundParams | AgencyPresetName = "last_days_mortgage",
    *,
    name: str | None = None,
) -> OverlappingAgencySystem:
    """Build the 2D Self × Cult × Ally ``OverlappingAgencySystem`` for a force-alignment point."""
    p = agency_preset(params) if isinstance(params, str) else params

    rad = math.radians(float(p.cult_angle_deg))
    cult_dir = (1.10 * math.cos(rad), 1.10 * math.sin(rad))
    self_dir = (-0.85, 0.95)
    ally_dir = (-0.95, 0.85)

    # Embodied Self: low direct precision on abstract eschatology (X), high precision on material life (Y),
    # attenuated exponentially by doctrinal self-distrust ("the heart is treacherous").
    self_scale = math.exp(-3.4 * float(np.clip(p.self_attenuation, 0.0, 1.0)))
    self_prec = (1.2 * self_scale, 15.0 * self_scale)

    # Cult: high precision on eschatology (X); scope controls expansion onto life-plan axis (Y)
    scope = float(np.clip(p.cult_scope, 0.0, 1.0))
    cult_prec_x = 16.0
    cult_prec_y = math.exp(-3.2 + 5.95 * scope)  # 0.04 (orthogonal) -> 15.6 (full-rank totalism)
    cult_prec = (cult_prec_x, cult_prec_y)

    # Ally / Outside Family: pluralistic rival collective supporting reality & long-term life
    ally_s = float(np.clip(p.ally_strength, 0.0, 1.0))
    ally_base = 0.05 + 11.0 * (ally_s * ally_s)
    ally_prec = (0.70 * ally_base, 1.05 * ally_base)

    pol = float(np.clip(p.cult_policing, 0.0, 1.0))
    excl = float(np.clip(p.cult_exclusivity, 0.0, 1.0))

    agencies = (
        AgencySpec(
            name="Self",
            direction=self_dir,
            axis_precisions=self_prec,
            initial_membership=1.0,
            exclusivity=0.0,
            policing_gain=0.0,
            membrane_threat=0.0,
            is_embodied=True,
            color="#2563eb",
            description="Embodied individual self: direct reality access (weak on eschatology) & long-term life survival.",
        ),
        AgencySpec(
            name="Cult",
            direction=cult_dir,
            axis_precisions=cult_prec,
            initial_membership=float(np.clip(p.cult_initial_membership, 0.0, 1.0)),
            exclusivity=1.8 * excl,
            policing_gain=1.6 * pol,
            membrane_threat=1.9 * pol,
            is_embodied=False,
            color="#dc2626",
            description="Collective normative identity with tunable subspace rank (scope), exclusivity, and membrane threat.",
        ),
        AgencySpec(
            name="Ally",
            direction=ally_dir,
            axis_precisions=ally_prec,
            initial_membership=float(np.clip(p.ally_initial_membership, 0.0, 1.0)),
            exclusivity=0.0,
            policing_gain=0.0,
            membrane_threat=0.0,
            is_embodied=False,
            color="#059669",
            description="Outside family, friends, or secular community overlapping on the same biological substrate.",
        ),
    )

    label = name or (f"agency:{params}" if isinstance(params, str) else "agency:custom")
    return OverlappingAgencySystem(
        label,
        axes=("worldview", "life_plan"),
        agencies=agencies,
    )


def classify_agency_regime(traces: dict[str, Any]) -> tuple[str, str]:
    """Classify the emergent force-alignment configuration into a readable phase & tone."""
    h_end = float(traces["hierarchy_index"][-1])
    guilt_end = float(traces["residual_guilt"][-1])
    pimo_end = float(traces["pimo_gap"][-1])
    b_end = traces["belief"][:, -1]
    w_cult = float(traces["membership"][1, -1])
    w_ally = float(traces["membership"][2, -1])
    cos_sc = float(traces["pairwise"][0]["cosine"])  # Self vs Cult

    if w_cult < 0.20:
        return "Excommunicated / Free", "blue"
    if h_end >= 0.72 and w_ally < 0.35:
        return "Strict Hierarchy (Tree Collapse)", "red"
    if cos_sc > 0.55 and guilt_end < 1.0:
        return "Aligned Synergy", "green"
    if pimo_end > 0.35 and guilt_end > 2.5:
        return "Competing Membranes (PIMO Crisis)", "purple"
    if b_end[0] > 0.30 and b_end[1] > 0.30:
        if float(traces["pairwise"][0]["subspaceOverlap"]) < 0.26 and w_ally > 0.80:
            return "Orthogonal Pluralism", "teal"
        return "Compartmentalized (Last Days + Life Plan)", "amber"
    if h_end >= 0.60:
        return "Near-Hierarchical Dominance", "red"
    return "Overlapping Tension", "neutral"


def solve_agency_playground(
    params: AgencyPlaygroundParams | AgencyPresetName = "last_days_mortgage",
    *,
    diff: DiffKind = "finite_diff",
) -> tuple[OverlappingAgencySystem, SimulationResult, dict[str, Any]]:
    """Compile, solve, and extract geometric diagnostics for an overlapping-agency configuration."""
    p = agency_preset(params) if isinstance(params, str) else params
    sys = build_agency_system(params)
    model = sys.compile(timesteps=p.timesteps)
    res = model.solve(diff=diff)
    traces = sys.extract_traces(res)
    regime_label, regime_tone = classify_agency_regime(traces)
    traces["regime_label"] = regime_label
    traces["regime_tone"] = regime_tone
    return sys, res, traces


def compute_hierarchy_phase_map(
    base_params: AgencyPlaygroundParams | None = None,
    *,
    grid_size: int = 7,
    timesteps: int = 28,
    diff: DiffKind = "finite_diff",
) -> dict[str, Any]:
    """Map a 2D (cultScope × subsumption) grid showing hierarchy as a corner subset of force space.

    X-axis: ``cultScope`` (subspace rank expansion from orthogonal 0.0 to full-rank 1.0).
    Y-axis: ``subsumption`` (joint ``selfAttenuation`` and ``cultExclusivity`` from 0.0 to 1.0).
    """
    t0 = time.perf_counter()
    bp = base_params if base_params is not None else AGENCY_PRESETS["last_days_mortgage"]
    scopes = [round(float(v), 3) for v in np.linspace(0.0, 1.0, grid_size)]
    subsumptions = [round(float(v), 3) for v in np.linspace(0.0, 1.0, grid_size)]

    cells: list[dict[str, Any]] = []
    hierarchy_count = 0
    for yi, sub in enumerate(subsumptions):
        for xi, sc in enumerate(scopes):
            pt = AgencyPlaygroundParams(
                cult_angle_deg=bp.cult_angle_deg,
                cult_scope=sc,
                self_attenuation=sub,
                cult_exclusivity=sub,
                cult_policing=max(bp.cult_policing, 0.70),
                ally_strength=max(bp.ally_strength, 0.55),
                cult_initial_membership=1.0,
                ally_initial_membership=1.0,
                timesteps=timesteps,
            )
            _, _, tr = solve_agency_playground(pt, diff=diff)
            h_val = float(tr["hierarchy_index"][-1])
            if h_val >= 0.72:
                hierarchy_count += 1
            cells.append(
                {
                    "xi": xi,
                    "yi": yi,
                    "cultScope": sc,
                    "subsumption": sub,
                    "hierarchyIndex": round(h_val, 3),
                    "residualGuilt": round(float(tr["residual_guilt"][-1]), 3),
                    "pimoGap": round(float(tr["pimo_gap"][-1]), 3),
                    "wCult": round(float(tr["membership"][1, -1]), 3),
                    "wAlly": round(float(tr["membership"][2, -1]), 3),
                    "beliefX": round(float(tr["belief"][0, -1]), 3),
                    "beliefY": round(float(tr["belief"][1, -1]), 3),
                    "regimeLabel": tr["regime_label"],
                    "regimeTone": tr["regime_tone"],
                }
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "xLabel": "Cult Subspace Rank (Scope)",
        "yLabel": "Subsumption (Heart Attenuation + Exclusivity)",
        "scopes": scopes,
        "subsumptions": subsumptions,
        "cells": cells,
        "hierarchyFraction": round(hierarchy_count / max(len(cells), 1), 3),
        "elapsedMs": round(elapsed_ms, 2),
    }
