"""Persistent stdin/stdout JSON-lines worker for the Psychology v2 model.

Run via::

    python -u -m aif.workers.psychology

Protocol:
- Emits ``__READY__`` once imports are warm and the worker is accepting requests.
- Reads one JSON object per line on stdin with fields:
  ``efficacyPrior``, ``initialEfficacy``, ``M2V``, ``M1V``, ``worldRewardScale``, ``N``.
- Writes one JSON object per line on stdout containing the full trajectory payload
  (or ``{"error": "..."}`` if validation or solving fails).
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from aif import SimulationResult, solve
from aif.models.psychology import (
    PsychologyParams,
    build_psychology_model,
    extract_psychology_traces,
)


def run_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a JSON request dict, run Psychology v2, and return a JSON-ready dict."""
    efficacy_prior = float(payload.get("efficacyPrior", 0.0))
    initial_efficacy = float(payload.get("initialEfficacy", efficacy_prior))
    m2v = float(payload.get("M2V", -1.5))
    m1v = float(payload.get("M1V", 3.0))
    world_reward_scale = float(payload.get("worldRewardScale", 1.0))
    timesteps = int(payload.get("N", 48))

    if not (8 <= timesteps <= 256):
        raise ValueError(f"N must be between 8 and 256, got {timesteps}.")
    if not (0.1 <= world_reward_scale <= 3.0):
        raise ValueError(f"worldRewardScale must be between 0.1 and 3.0, got {world_reward_scale}.")

    t0 = time.perf_counter()
    model = build_psychology_model(
        "healthy",
        timesteps=timesteps,
        efficacy_prior=efficacy_prior,
        initial_efficacy=initial_efficacy,
        prior_precision_exp=m2v,
        sensory_precision_exp=m1v,
        world_reward_scale=world_reward_scale,
    )
    res = solve(model, diff="finite_diff")
    assert isinstance(res, SimulationResult)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    params = model.process_params if isinstance(model.process_params, PsychologyParams) else PsychologyParams()
    tr = extract_psychology_traces(res, params)
    believed_gain = 0.4 + 1.2 * tr["efficacyProb"]

    return {
        "timesteps": list(range(1, timesteps + 1)),
        "elapsedMs": round(elapsed_ms, 2),
        "freeEnergy": tr["freeEnergy"].tolist(),
        "efficacy": tr["efficacy"].tolist(),
        "efficacyProb": tr["efficacyProb"].tolist(),
        "believedGain": believed_gain.tolist(),
        "mobilization": tr["mobilization"].tolist(),
        "energy": tr["energy"].tolist(),
        "feltEnergy": tr["feltEnergy"].tolist(),
        "reward": tr["reward"].tolist(),
        "fatigue": tr["fatigue"].tolist(),
        "reserves": tr["reserves"].tolist(),
        "capacity": tr["capacity"].tolist(),
        "opportunity": tr["opportunity"].tolist(),
        "actionDrive": tr["actionDrive"].tolist(),
    }


def main() -> None:
    print("__READY__", flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("Request payload must be a JSON object.")
            result = run_request(payload)
            print(json.dumps(result, separators=(",", ":")), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
