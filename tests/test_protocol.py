import json

import pytest

from effortlab import data, protocol
from tests.conftest import synthetic

TUNING = ["desharnais", "maxwell", "miyazaki94", "nasa93"]
FROZEN = ["china", "kitchenham"]


@pytest.fixture
def fake_data(monkeypatch):
    loaded = []
    sets = {n: synthetic(n=60, sigma=0.5, seed=i) for i, n in enumerate(TUNING)}
    sets["china"] = synthetic(n=90, sigma=0.5, seed=11)
    sets["kitchenham"] = synthetic(n=80, sigma=0.5, seed=12, human_sigma=0.6)

    def fake_load(name):
        loaded.append(name)
        return sets[name].copy()
    monkeypatch.setattr(data, "load", fake_load)
    return loaded


def test_tuning_never_touches_the_frozen_datasets(sandbox, fake_data):
    protocol.tune()
    assert set(fake_data) == set(TUNING)


def test_freeze_needs_tuning_and_writes_the_primary_into_the_plan(sandbox, fake_data):
    with pytest.raises(FileNotFoundError):
        protocol.freeze()
    t = protocol.tune()
    lock = protocol.freeze()
    assert json.loads((sandbox / "plan.json").read_text())["primary_model"] == t["primary_model"] == lock["primary_model"]


def test_frozen_analysis_is_refused_without_a_lock(sandbox, fake_data):
    with pytest.raises(SystemExit, match="no lock"):
        protocol.evaluate_frozen()


def test_full_flow_scores_the_frozen_sets_once(sandbox, fake_data):
    protocol.tune()
    protocol.freeze()
    out = protocol.evaluate_frozen()
    assert set(out["datasets"]) == set(FROZEN)
    with pytest.raises(SystemExit, match="already scored"):
        protocol.evaluate_frozen()
    protocol.evaluate_frozen(allow_repeat=True)
    events = [e for e in protocol._events("frozen")]
    assert [e["repeat"] for e in events] == [False, True]
    assert protocol.reproduce() is True


def test_plan_edit_after_lock_is_refused(sandbox, fake_data):
    protocol.tune()
    protocol.freeze()
    p = json.loads((sandbox / "plan.json").read_text())
    p["question"] = "changed"
    (sandbox / "plan.json").write_text(json.dumps(p))
    with pytest.raises(SystemExit, match="changed since the lock"):
        protocol.evaluate_frozen()


def test_data_hash_change_after_lock_is_refused(sandbox, fake_data):
    protocol.tune()
    protocol.freeze()
    up = json.loads((sandbox / "data" / "UPSTREAM.json").read_text())
    up["files"]["china.arff"] = "0" * 64
    (sandbox / "data" / "UPSTREAM.json").write_text(json.dumps(up))
    with pytest.raises(SystemExit, match="changed since the lock"):
        protocol.evaluate_frozen()


def test_ninety_percent_accuracy_is_not_supported_on_noisy_data(sandbox, fake_data):
    protocol.tune()
    protocol.freeze()
    d = protocol.evaluate_frozen()["decisions"]
    assert all(not v["supported"] for v in d["D1"].values())
    assert d["D5"]["china"]["factor_90"] > 1.5


def test_decisions_cover_the_human_benchmark_only_on_kitchenham(sandbox, fake_data):
    protocol.tune()
    protocol.freeze()
    d = protocol.evaluate_frozen()["decisions"]
    assert "human_pred10" in d["D1"]["kitchenham"] and "human_pred10" not in d["D1"]["china"]
    assert d["D4"]["verdict"] in {"no detectable difference", "model closer to actual", "human closer to actual"}


def test_model_beats_human_when_the_human_is_much_noisier(sandbox, fake_data, monkeypatch):
    sets = {n: synthetic(n=60, sigma=0.3, seed=i) for i, n in enumerate(TUNING)}
    sets["china"] = synthetic(n=90, sigma=0.3, seed=11)
    sets["kitchenham"] = synthetic(n=120, sigma=0.3, seed=12, human_sigma=1.2)
    monkeypatch.setattr(data, "load", lambda n: sets[n].copy())
    protocol.tune()
    protocol.freeze()
    d = protocol.evaluate_frozen()["decisions"]
    assert d["D4"]["verdict"] == "model closer to actual"


def test_close_tolerates_float_noise_but_not_real_changes():
    assert protocol._close({"a": [1.0, 2.0]}, {"a": [1.0 + 1e-9, 2.0]})
    assert not protocol._close({"a": [1.0]}, {"a": [1.1]})
