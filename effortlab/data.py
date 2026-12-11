"""Public software-effort datasets: download, verify, standardise.

The files are NOT redistributed in this repo. `fetch` downloads them from a commit-pinned public mirror and checks
a SHA-256 per file (data/UPSTREAM.json)."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

UPSTREAM = Path("data/UPSTREAM.json")
CACHE = Path("data/cache")

# name -> (file, size column, effort column, size unit, effort unit, human estimate column or None)
DATASETS = {
    "desharnais": ("desharnais.arff", "PointsAdjust", "Effort", "adjusted function points", "hours", None),
    "maxwell": ("maxwell.arff", "size_D", "effort_D", "function points", "hours", None),
    "miyazaki94": ("miyazaki94.arff", "KLOC", "MM", "KLOC", "person-months", None),
    "nasa93": ("nasa93.arff", "equivphyskloc", "act_effort", "KLOC", "person-months", None),
    "china": ("china.arff", "AFP", "Effort", "adjusted function points", "hours", None),
    "kitchenham": ("kitchenham.arff", "Adjusted.function.points", "Actual.effort", "adjusted function points", "hours", "First.estimate"),
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(force: bool = False) -> list[Path]:
    meta = json.loads(UPSTREAM.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for name, want in meta["files"].items():
        dest = CACHE / name
        if not (dest.exists() and not force and sha256(dest) == want):
            req = urllib.request.Request(meta["base_url"] + name, headers={"User-Agent": "effort-lab"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
            got = sha256(dest)
            if got != want:
                dest.unlink()
                raise SystemExit(f"Checksum mismatch for {name}: expected {want}, got {got}")
        out.append(dest)
    return out


def load(name: str) -> pd.DataFrame:
    """Standardised frame: size, effort, and human (the original first estimate) when the dataset has one."""
    fname, size_c, eff_c, _, _, human_c = DATASETS[name]
    path = CACHE / fname
    if not path.exists():
        fetch()
    d, _ = arff.loadarff(path)
    raw = pd.DataFrame(d)
    out = pd.DataFrame({"size": raw[size_c].astype(float), "effort": raw[eff_c].astype(float)})
    if human_c:
        out["human"] = raw[human_c].astype(float)
    keep = out.notna().all(axis=1) & (out["size"] > 0) & (out["effort"] > 0)
    if human_c:
        keep &= out["human"] > 0
    return out[keep].reset_index(drop=True)
