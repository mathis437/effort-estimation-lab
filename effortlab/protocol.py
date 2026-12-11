"""Pre-registered evaluation: tune on four datasets, lock, then score two frozen datasets once."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from . import conformal, data, metrics, models

FROZEN = Path("frozen")
LOCK = FROZEN / "lock.json"
LOG = FROZEN / "access_log.jsonl"
PLAN = Path("plan.json")
REPORTS = Path("reports")
LEVELS = (0.8, 0.9)
LOCKED_CODE = [Path(models.__file__), Path(conformal.__file__), Path(metrics.__file__), Path(__file__)]


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _log(event: str, **kw):
    FROZEN.mkdir(exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **kw}) + "\n")


def _events(name):
    return [e for e in map(json.loads, LOG.read_text().splitlines()) if e["event"] == name] if LOG.exists() else []


def evaluate_dataset(name: str, model_names=None) -> dict:
    df = data.load(name)
    out = {"n": len(df), "size_unit": data.DATASETS[name][3], "effort_unit": data.DATASETS[name][4], "models": {}}
    for m in model_names or models.MODELS:
        ev = conformal.loo_evaluate(m, df["size"], df["effort"], LEVELS)
        rec = {"point": metrics.point_metrics(ev["pred"], df["effort"])}
        for l in LEVELS:
            rec[f"interval_{int(l * 100)}"] = metrics.interval_metrics(df["effort"], ev["lo"][l], ev["hi"][l])
        rec["_log_err"] = np.log(ev["pred"] / df["effort"]).tolist()
        out["models"][m] = rec
    if "human" in df:
        out["human_estimate"] = metrics.point_metrics(df["human"], df["effort"])
        out["_human_log_err"] = np.log(df["human"] / df["effort"]).tolist()
    return out


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if not k.startswith("_")}
    return d


def tune() -> dict:
    plan = json.loads(PLAN.read_text())
    res = {n: evaluate_dataset(n) for n in plan["datasets"]["tuning"]}
    ranks = {m: [] for m in models.MODELS}
    for n, r in res.items():
        order = sorted(models.MODELS, key=lambda m: (r["models"][m]["point"]["median_abs_log_error"], models.MODELS.index(m)))
        for pos, m in enumerate(order, 1):
            ranks[m].append(pos)
    mean_rank = {m: float(np.mean(v)) for m, v in ranks.items()}
    primary = sorted(models.MODELS, key=lambda m: (mean_rank[m], models.MODELS.index(m)))[0]
    out = {"datasets": {n: _strip(r) for n, r in res.items()}, "ranks": ranks, "mean_rank": mean_rank, "primary_model": primary}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "tuning.json").write_text(json.dumps(out, indent=1))
    _log("tune", primary=primary)
    return out


def freeze() -> dict:
    if LOCK.exists():
        raise SystemExit("Refused: the plan is already locked.")
    tuning = json.loads((REPORTS / "tuning.json").read_text())
    plan = json.loads(PLAN.read_text())
    plan["primary_model"] = tuning["primary_model"]
    PLAN.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    lock = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "plan_sha": _sha(PLAN),
            "code_sha": {p.name: _sha(p) for p in LOCKED_CODE}, "data_sha256": json.loads(data.UPSTREAM.read_text())["files"],
            "levels": list(LEVELS), "primary_model": plan["primary_model"]}
    FROZEN.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    _log("freeze", plan_sha=lock["plan_sha"], primary=lock["primary_model"])
    return lock


def _verify_lock():
    if not LOCK.exists():
        raise SystemExit("Refused: no lock. Tune, then freeze.")
    lock = json.loads(LOCK.read_text())
    bad = [] if lock["plan_sha"] == _sha(PLAN) else ["plan"]
    bad += [p.name for p in LOCKED_CODE if lock["code_sha"][p.name] != _sha(p)]
    if lock["data_sha256"] != json.loads(data.UPSTREAM.read_text())["files"]:
        bad.append("data_sha256")
    if bad:
        raise SystemExit(f"Refused: changed since the lock: {bad}")
    return lock


def _holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def frozen_analysis() -> dict:
    lock = _verify_lock()
    plan = json.loads(PLAN.read_text())
    primary = lock["primary_model"]
    base = "median_productivity"
    res = {n: evaluate_dataset(n) for n in plan["datasets"]["frozen"]}
    decisions = {"primary_model": primary, "D1": {}, "D2": {}, "D3": {}, "D4": {}, "D5": {}}
    names = list(res)
    raw_p = []
    for n in names:
        r = res[n]["models"][primary]
        decisions["D1"][n] = {"primary_pred10": r["point"]["pred10"], "supported": bool(r["point"]["pred10"] >= 0.9)}
        if "human_estimate" in res[n]:
            decisions["D1"][n]["human_pred10"] = res[n]["human_estimate"]["pred10"]
        decisions["D2"][n] = {f"nominal_{int(l * 100)}": {
            "coverage": r[f"interval_{int(l * 100)}"]["coverage"], "wilson95": r[f"interval_{int(l * 100)}"]["coverage_wilson95"],
            "honest": bool(r[f"interval_{int(l * 100)}"]["coverage_wilson95"][1] >= l)} for l in LEVELS}
        decisions["D5"][n] = {"factor_80": r["point"]["factor_80"], "factor_90": r["point"]["factor_90"],
                              "median_width_ratio_80": r["interval_80"]["median_width_ratio"], "median_width_ratio_90": r["interval_90"]["median_width_ratio"]}
        if primary != base:
            w = metrics.paired_wilcoxon(res[n]["models"][primary]["_log_err"], res[n]["models"][base]["_log_err"])
            decisions["D3"][n] = {"median_abs_log_error_primary": r["point"]["median_abs_log_error"],
                                  "median_abs_log_error_baseline": res[n]["models"][base]["point"]["median_abs_log_error"], **w}
            raw_p.append(w["p_value"])
    if raw_p:
        for n, hp in zip(names, _holm(raw_p)):
            d = decisions["D3"][n]
            d["holm_p"] = hp
            d["primary_better"] = bool(hp < 0.05 and d["median_abs_log_error_primary"] < d["median_abs_log_error_baseline"])
    else:
        decisions["D3"] = "not applicable: the primary model is the baseline"
    if "_human_log_err" in res.get("kitchenham", {}):
        k = res["kitchenham"]
        w = metrics.paired_wilcoxon(k["models"][primary]["_log_err"], k["_human_log_err"])
        mp, mh = k["models"][primary]["point"]["median_abs_log_error"], k["human_estimate"]["median_abs_log_error"]
        decisions["D4"] = {"median_abs_log_error_model": mp, "median_abs_log_error_human": mh, **w,
                           "verdict": "no detectable difference" if w["p_value"] >= 0.05 else ("model closer to actual" if w["median_diff"] < 0 else "human closer to actual")}
    return {"datasets": {n: _strip(r) for n, r in res.items()}, "decisions": decisions}


def evaluate_frozen(allow_repeat: bool = False) -> dict:
    repeat = bool(_events("frozen"))
    if repeat and not allow_repeat:
        raise SystemExit("Refused: the frozen datasets were already scored once. Use --allow-repeat to log a repeat.")
    out = frozen_analysis()
    _log("frozen", repeat=repeat, primary=out["decisions"]["primary_model"])
    (REPORTS / "frozen.json").write_text(json.dumps(out, indent=1))
    return out


def _close(a, b, rel=1e-6) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], rel) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, (bool, str)) or a is None:
        return a == b
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def reproduce() -> bool:
    committed = json.loads((REPORTS / "frozen.json").read_text())
    fresh = json.loads(json.dumps(frozen_analysis()))
    ok = _close(committed, fresh)
    _log("reproduce", identical=ok)
    return ok
