"""The committed lock must match the committed code, and the log must show one scoring of the frozen datasets."""
import json
from pathlib import Path

from effortlab import protocol

ROOT = Path(__file__).resolve().parents[1]


def test_lock_matches_committed_files():
    lock = json.loads((ROOT / "frozen" / "lock.json").read_text())
    assert lock["plan_sha"] == protocol._sha(ROOT / "plan.json")
    for p in protocol.LOCKED_CODE:
        assert lock["code_sha"][p.name] == protocol._sha(p), p.name
    assert lock["data_sha256"] == json.loads((ROOT / "data" / "UPSTREAM.json").read_text())["files"]
    assert json.loads((ROOT / "plan.json").read_text())["primary_model"] == lock["primary_model"]


def test_access_log_order_tune_freeze_frozen():
    events = [json.loads(x) for x in (ROOT / "frozen" / "access_log.jsonl").read_text().splitlines() if x.strip()]
    names = [e["event"] for e in events]
    assert names.count("freeze") == 1 and names.count("frozen") == 1
    i, j = names.index("freeze"), names.index("frozen")
    assert i < j
    assert all(e["event"] != "tune" for e in events[i:]), "tuning after the freeze"
    assert not events[j]["repeat"]


def test_committed_report_names_the_locked_primary_model():
    rep = json.loads((ROOT / "reports" / "frozen.json").read_text())
    assert rep["decisions"]["primary_model"] == json.loads((ROOT / "frozen" / "lock.json").read_text())["primary_model"]


def test_no_raw_data_is_committed():
    assert not list((ROOT / "data").glob("*.arff")) and not list((ROOT / "data").glob("*.csv*"))
