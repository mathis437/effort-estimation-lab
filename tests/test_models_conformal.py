import numpy as np
import pytest

from effortlab import conformal, metrics, models
from tests.conftest import synthetic


@pytest.mark.parametrize("n", [30, 31, 8])
@pytest.mark.parametrize("name", models.MODELS)
def test_fast_loo_matches_brute_force(name, n):
    rng = np.random.default_rng(n)
    x = rng.normal(5, 1, n)
    y = 1 + 0.9 * x + rng.normal(0, 0.4, n)
    if name == "analogy_k5" and n <= 5:
        pytest.skip("k too large")
    a, b = models.loo_pairs(name, x, y, 4.6), models.brute_loo_pairs(name, x, y, 4.6)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_fast_loo_handles_tied_sizes():
    x = np.array([3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0])
    y = x * 0.8 + np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.05, 0.0, 0.2, -0.3])
    for name in ["median_productivity", "loglog_ols", "analogy_k2"]:
        a, b = models.loo_pairs(name, x, y, 4.0), models.brute_loo_pairs(name, x, y, 4.0)
        assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_ols_recovers_the_true_line():
    df = synthetic(n=400, sigma=0.05, seed=1)
    x, y = np.log(df["size"]), np.log(df["effort"])
    assert abs(models.predict("loglog_ols", x, y, 5.0) - (1.0 + 0.9 * 5.0)) < 0.05


def test_intervals_cover_near_nominal_on_lognormal_noise():
    df = synthetic(n=200, sigma=0.6, seed=2)
    ev = conformal.loo_evaluate("loglog_ols", df["size"], df["effort"])
    c80 = metrics.interval_metrics(df["effort"], ev["lo"][0.8], ev["hi"][0.8])["coverage"]
    c90 = metrics.interval_metrics(df["effort"], ev["lo"][0.9], ev["hi"][0.9])["coverage"]
    assert 0.72 <= c80 <= 0.92 and 0.84 <= c90 <= 0.98 and c90 >= c80


def test_wider_noise_means_wider_intervals_and_bigger_factor():
    lo, hi = synthetic(n=150, sigma=0.2, seed=3), synthetic(n=150, sigma=0.9, seed=3)
    w = []
    for df in (lo, hi):
        ev = conformal.loo_evaluate("loglog_ols", df["size"], df["effort"], (0.9,))
        w.append(np.median(ev["hi"][0.9] / ev["lo"][0.9]))
    assert w[1] > 2 * w[0]


def test_empirical_factor_matches_theory_for_gaussian_log_noise():
    sigma = 0.5
    df = synthetic(n=600, sigma=sigma, seed=4)
    ev = conformal.loo_evaluate("loglog_ols", df["size"], df["effort"], (0.9,))
    f90 = metrics.point_metrics(ev["pred"], df["effort"])["factor_90"]
    assert abs(np.log(f90) - 1.645 * sigma) < 0.15


def test_interval_is_unbounded_when_there_are_too_few_points():
    df = synthetic(n=6, seed=5)
    ev = conformal.loo_evaluate("loglog_ols", df["size"], df["effort"], (0.9,))
    assert not np.isfinite(ev["hi"][0.9]).all() or not np.isfinite(ev["lo"][0.9]).all()


def test_point_prediction_is_out_of_sample():
    df = synthetic(n=50, sigma=0.01, seed=6)
    ev = conformal.loo_evaluate("analogy_k1", df["size"], df["effort"], (0.8,))
    # k=1 analogy never predicts a project from itself, so it cannot be exact
    assert not np.allclose(ev["pred"], df["effort"])


def test_wilson_interval_and_pred_metrics():
    lo, hi = metrics.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    m = metrics.point_metrics([100, 110, 200, 51], [100, 100, 100, 100])
    assert m["pred10"] == 0.5 and m["pred25"] == 0.5 and m["pred50"] == 0.75


def test_paired_wilcoxon_direction():
    a = np.log(np.full(40, 1.1)) * np.linspace(0.5, 1.0, 40)
    b = np.log(np.full(40, 1.5)) * np.linspace(0.5, 1.0, 40)
    r = metrics.paired_wilcoxon(a, b)
    assert r["median_diff"] < 0 and r["p_value"] < 0.001
