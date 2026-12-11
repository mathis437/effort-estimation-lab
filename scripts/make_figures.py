"""Figures and demo data from the committed frozen report (recomputes the per-project errors, deterministic)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effortlab import data, protocol

D = Path("docs"); D.mkdir(exist_ok=True)
INK, MUTED, BLUE, ORANGE, GREEN, GREY, RED = "#1f2328", "#6b7280", "#2563eb", "#d97706", "#059669", "#9ca3af", "#dc2626"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold"})
frozen = json.loads(Path("reports/frozen.json").read_text())
primary = frozen["decisions"]["primary_model"]
BASE = "median_productivity"
labels = {primary: "locked model (3 nearest analogues)", BASE: "rule of thumb (median hours per point)"}

res = {n: protocol.evaluate_dataset(n, [primary, BASE]) for n in ("china", "kitchenham")}
df = {n: data.load(n) for n in res}

# Figure 1: predicted vs actual, with the band that holds 90% of projects
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
for a, n, title in zip(ax, ("china", "kitchenham"), ("China, 499 projects", "Kitchenham, 145 projects")):
    act = df[n]["effort"].to_numpy()
    pred = act * np.exp(-np.array(res[n]["models"][BASE]["_log_err"]))
    a.loglog(act, pred, ".", color=BLUE, alpha=.45, ms=4, label="rule of thumb (leave-one-out)")
    if n == "kitchenham":
        a.loglog(act, df[n]["human"], ".", color=ORANGE, alpha=.7, ms=4, label="original human estimate")
    lo, hi = act.min(), act.max()
    xs = np.array([lo, hi])
    f = frozen["datasets"][n]["models"][BASE]["point"]["factor_90"]
    a.plot(xs, xs, color=INK, lw=1)
    a.plot(xs, xs * f, color=BLUE, lw=1, ls="--"); a.plot(xs, xs / f, color=BLUE, lw=1, ls="--")
    if n == "kitchenham":
        fh = frozen["datasets"][n]["human_estimate"]["factor_90"]
        a.plot(xs, xs * fh, color=ORANGE, lw=1, ls="--"); a.plot(xs, xs / fh, color=ORANGE, lw=1, ls="--")
    a.set_xlabel("actual effort (hours)"); a.set_ylabel("predicted effort (hours)"); a.set_title(title)
    a.legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.5, 0.012, "Dashed lines: the band that contains 90% of projects. Black line: perfect prediction.", fontsize=9, color=MUTED, ha="center")
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(D / "fig_predicted_vs_actual.png"); plt.close(fig)

# Figure 2: how often within a tolerance, and the range you must announce
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
series = [("rule of thumb", lambda n: res[n]["models"][BASE]["point"], GREY), ("locked model", lambda n: res[n]["models"][primary]["point"], BLUE),
          ("human estimate", lambda n: frozen["datasets"]["kitchenham"]["human_estimate"], ORANGE)]
x = np.arange(3); w = .25
for k, (lab, getter, col) in enumerate(series):
    vals = [getter("kitchenham")["pred10"], getter("kitchenham")["pred25"], getter("kitchenham")["pred50"]]
    ax[0].bar(x + (k - 1) * w, [100 * v for v in vals], w, color=col, label=lab)
ax[0].axhline(90, color=RED, ls=":", lw=1); ax[0].text(2.45, 91.5, "90% claim", color=RED, fontsize=8, ha="right")
ax[0].set_xticks(x); ax[0].set_xticklabels(["within 10%", "within 25%", "within 50%"]); ax[0].set_ylabel("% of projects"); ax[0].set_ylim(0, 112)
ax[0].set_title("Kitchenham: how often the estimate is close"); ax[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
names = ["China\n(rule of thumb)", "Kitchenham\n(rule of thumb)", "Kitchenham\n(human)"]
f90 = [frozen["datasets"]["china"]["models"][BASE]["point"]["factor_90"], frozen["datasets"]["kitchenham"]["models"][BASE]["point"]["factor_90"],
       frozen["datasets"]["kitchenham"]["human_estimate"]["factor_90"]]
ax[1].bar(range(3), f90, color=[GREY, GREY, ORANGE])
for i, v in enumerate(f90):
    ax[1].text(i, v + 0.1, f"÷ × {v:.1f}", ha="center", fontsize=9)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(names, fontsize=8); ax[1].set_ylabel("factor around the estimate"); ax[1].set_ylim(0, max(f90) * 1.2)
ax[1].set_title("Range that holds 9 times out of 10")
fig.tight_layout(); fig.savefig(D / "fig_claims.png"); plt.close(fig)

# Demo data: absolute log errors, rounded, per dataset and method
demo = {"datasets": {}, "decisions": frozen["decisions"]}
for n in res:
    rec = {"n": len(df[n]), "size_unit": frozen["datasets"][n]["size_unit"], "effort_unit": frozen["datasets"][n]["effort_unit"],
           "methods": {BASE: sorted(round(abs(v), 4) for v in res[n]["models"][BASE]["_log_err"]),
                       primary: sorted(round(abs(v), 4) for v in res[n]["models"][primary]["_log_err"])}}
    if n == "kitchenham":
        rec["methods"]["human"] = sorted(round(abs(v), 4) for v in res[n]["_human_log_err"])
    demo["datasets"][n] = rec
demo["labels"] = {BASE: "Rule of thumb", primary: "Locked model", "human": "Human estimate"}
(D / "demo_data.json").write_text(json.dumps(demo, separators=(",", ":")))
print("ok", (D / "demo_data.json").stat().st_size)
