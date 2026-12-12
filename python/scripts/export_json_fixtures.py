#!/usr/bin/env python3
"""Export SPM12/Octave golden .mat fixtures to pure JSON for packages/aif-ts/fixtures/.

Reads:  python/fixtures/{math_continuous,math_discrete,synthetic_adem,tmaze_mdp,psychology_regimes,morphogenesis}.mat
Writes: packages/aif-ts/fixtures/*.json

Conversion conventions:
- MATLAB `(1, 1)` numeric scalars are unwrapped to JSON numbers.
- Multi-element arrays preserve their exact MATLAB/NumPy shape as nested JSON arrays
  with full IEEE-754 float64 round-trip precision.
- MATLAB structs (e.g. `psychology_regimes.mat` regimes and `traces`) are recursively
  converted into plain JSON objects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

FIXTURE_NAMES = (
    "math_continuous",
    "math_discrete",
    "synthetic_adem",
    "tmaze_mdp",
    "psychology_regimes",
    "morphogenesis",
)


def _convert_mat_value(val: Any) -> Any:
    """Recursively convert scipy.io.loadmat objects into JSON-serializable Python primitives."""
    # MATLAB struct loaded with struct_as_record=False
    if hasattr(val, "_fieldnames"):
        return {field: _convert_mat_value(getattr(val, field)) for field in val._fieldnames}

    if isinstance(val, np.ndarray):
        if val.dtype == object:
            if val.size == 1:
                return _convert_mat_value(val.flat[0])
            return [_convert_mat_value(item) for item in val.flat]
        if val.size == 1 and val.ndim <= 2 and all(d == 1 for d in val.shape):
            scalar = val.item()
            if isinstance(scalar, (np.floating, float)):
                return float(scalar)
            if isinstance(scalar, (np.integer, int)):
                return int(scalar)
            return scalar
        return val.tolist()

    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return val


def export_all(repo_root: Path) -> None:
    src_dir = repo_root / "python" / "fixtures"
    dst_dir = repo_root / "packages" / "aif-ts" / "fixtures"
    dst_dir.mkdir(parents=True, exist_ok=True)

    for name in FIXTURE_NAMES:
        mat_path = src_dir / f"{name}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing source MATLAB fixture: {mat_path}")
        raw = loadmat(mat_path, squeeze_me=False, struct_as_record=False)
        payload = {
            key: _convert_mat_value(val)
            for key, val in sorted(raw.items())
            if not key.startswith("__")
        }
        out_path = dst_dir / f"{name}.json"
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"), allow_nan=False)
            fh.write("\n")
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Exported {out_path.relative_to(repo_root)} ({len(payload)} keys, {size_kb:.1f} KiB)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    export_all(root)
