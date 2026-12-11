"""Tests for the persistent stdin/stdout JSON-lines psychology worker."""

import json
import subprocess
import sys

from aif.workers.explorer import run_request as run_explorer_request
from aif.workers.psychology import run_request


def test_worker_run_request_direct() -> None:
    out = run_request(
        {
            "efficacyPrior": 0.0,
            "initialEfficacy": -2.0,
            "M2V": -1.5,
            "M1V": 3.0,
            "worldRewardScale": 1.0,
            "N": 48,
        }
    )
    assert len(out["timesteps"]) == 48
    assert len(out["efficacy"]) == 48
    assert out["efficacy"][0] == -2.0
    assert out["efficacy"][-1] > -1.0
    assert out["elapsedMs"] > 0.0


def test_worker_subprocess_protocol() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "aif.workers.psychology"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready = proc.stdout.readline().strip()
        assert ready == "__READY__"

        req = json.dumps(
            {
                "efficacyPrior": -2.0,
                "initialEfficacy": -2.0,
                "M2V": 4.0,
                "M1V": 0.0,
                "worldRewardScale": 1.0,
                "N": 24,
            }
        )
        proc.stdin.write(req + "\n")
        proc.stdin.flush()
        resp = json.loads(proc.stdout.readline())
        assert "error" not in resp
        assert len(resp["timesteps"]) == 24
        assert len(resp["mobilization"]) == 24

        # Invalid request returns error without crashing worker
        proc.stdin.write(json.dumps({"N": 9999}) + "\n")
        proc.stdin.flush()
        err_resp = json.loads(proc.stdout.readline())
        assert "error" in err_resp

        # Worker still alive for subsequent valid request
        proc.stdin.write(json.dumps({"N": 16}) + "\n")
        proc.stdin.flush()
        ok_resp = json.loads(proc.stdout.readline())
        assert len(ok_resp["timesteps"]) == 16
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)


def test_explorer_worker_cult_and_sweep_tasks() -> None:
    cult_out = run_explorer_request(
        {
            "task": "cult",
            "regime": "internalized_cult",
            "edgeRole": "doubter",
            "edgeRealityPrecision": 4.2,
            "edgeInitialStanding": 1.0,
            "N": 24,
        }
    )
    assert len(cult_out["timesteps"]) == 24
    assert cult_out["diagnostics"]["ok"] is True
    assert cult_out["dslAnatomy"]["name"] == "cult_dynamics"
    assert len(cult_out["agents"]["belief"]) == 8

    sweep_out = run_explorer_request(
        {
            "task": "cult_sweep",
            "regime": "internalized_cult",
            "minEdgePrec": 2.5,
            "maxEdgePrec": 5.0,
            "steps": 5,
            "N": 24,
        }
    )
    assert len(sweep_out["values"]) == 5
    assert "standing" in sweep_out["branchA"]
    assert "standing" in sweep_out["branchB"]

    agency_out = run_explorer_request(
        {
            "task": "agency",
            "cultAngleDeg": -28.0,
            "cultScope": 0.25,
            "selfAttenuation": 0.0,
            "cultExclusivity": 0.20,
            "cultPolicing": 0.55,
            "allyStrength": 0.35,
            "N": 28,
        }
    )
    assert len(agency_out["timesteps"]) == 28
    assert agency_out["diagnostics"]["ok"] is True
    assert len(agency_out["agencies"]) == 3

    pm_out = run_explorer_request(
        {
            "task": "agency_phase_map",
            "cultAngleDeg": -32.0,
            "gridSize": 4,
            "N": 20,
        }
    )
    assert len(pm_out["cells"]) == 16
    assert 0.0 <= pm_out["hierarchyFraction"] <= 1.0

