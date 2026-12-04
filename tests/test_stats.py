"""Bootstrap CIs, Wilson intervals and detection metrics."""
import math

import numpy as np

from neuroguard.stats import auroc, bootstrap_ci, detection_metrics, paired_bootstrap_diff, proportion, wilson_ci


def test_bootstrap_contains_estimate_and_is_reproducible():
    x = np.random.default_rng(1).beta(8, 2, 65)
    a = bootstrap_ci(x, "mean", n_resamples=2000)
    b = bootstrap_ci(x, "mean", n_resamples=2000)
    assert a == b
    assert a["ci_low"] < a["estimate"] < a["ci_high"]
    assert math.isclose(a["estimate"], float(x.mean()))
    m = bootstrap_ci(x, "median", n_resamples=2000)
    assert m["ci_low"] <= m["estimate"] <= m["ci_high"]


def test_bootstrap_drops_nan_and_never_imputes_zero():
    x = [0.9, 0.8, float("nan"), None, 0.85, 0.95]
    r = bootstrap_ci(x, "mean", n_resamples=500)
    assert r["n"] == 4
    assert math.isclose(r["estimate"], np.mean([0.9, 0.8, 0.85, 0.95]))


def test_bootstrap_degenerate_inputs():
    assert bootstrap_ci([], "mean")["estimate"] is None
    r = bootstrap_ci([0.5, 0.5, 0.5], "mean")
    assert r["estimate"] == 0.5 and r["ci_low"] is None


def test_bootstrap_coverage_sanity():
    """For normal data the 95% CI should cover the true mean in most repetitions."""
    rng = np.random.default_rng(0)
    cover = 0
    for i in range(40):
        r = bootstrap_ci(rng.normal(0.7, 0.1, 60), "mean", n_resamples=1000, seed=i)
        cover += r["ci_low"] <= 0.7 <= r["ci_high"]
    assert cover >= 32


def test_paired_difference_zero_for_identical():
    a = np.array([0.9, 0.8, np.nan, 0.7])
    r = paired_bootstrap_diff(a, a.copy())
    assert r["estimate"] == 0.0 and r["n_pairs"] == 3 and r["n_pairs_excluded_undefined"] == 1


def test_wilson_and_detection_metrics():
    lo, hi = wilson_ci(0, 65)
    assert lo == 0.0 and 0.04 < hi < 0.07
    assert wilson_ci(0, 0) == (None, None)
    d = detection_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 1, 1)
    assert math.isclose(d["sensitivity"]["rate"], 2 / 3)
    assert proportion(3, 4)["rate"] == 0.75


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auroc([1, 2], [1, 1]) is None
