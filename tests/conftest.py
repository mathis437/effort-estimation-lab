import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def synthetic(n=120, sigma=0.5, slope=0.9, seed=0, human_sigma=None):
    rng = np.random.default_rng(seed)
    size = np.exp(rng.normal(5, 1, n))
    effort = np.exp(1.0 + slope * np.log(size) + rng.normal(0, sigma, n))
    df = pd.DataFrame({"size": size, "effort": effort})
    if human_sigma is not None:
        df["human"] = effort * np.exp(rng.normal(0, human_sigma, n))
    return df


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Scratch repo layout so locks, logs and reports never touch the real ones."""
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "data" / "UPSTREAM.json", tmp_path / "data" / "UPSTREAM.json")
    shutil.copy(ROOT / "plan.json", tmp_path / "plan.json")
    monkeypatch.chdir(tmp_path)
    return tmp_path
