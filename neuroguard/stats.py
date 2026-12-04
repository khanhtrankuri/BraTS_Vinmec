"""Statistics for the evaluation suite: bootstrap CIs, Wilson intervals, detection metrics.

Conventions:

* Undefined (NaN) per-case values are dropped before resampling and reported in ``n``.
  They are never replaced by 0.
* Bootstrap CIs resample **patients** (the per-case values) with replacement. The
  default is ``config.BOOTSTRAP_RESAMPLES`` resamples with a fixed seed, so results are
  reproducible. Both percentile and BCa (bias-corrected and accelerated, Efron 1987)
  intervals are computed; BCa is the primary interval reported.
* Binary detection metrics use Wilson score intervals.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from . import config

_STATS = {"mean": np.mean, "median": np.median}
_ND = NormalDist()


def _clean(values) -> np.ndarray:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    return arr[np.isfinite(arr)]


def _stat_along(samples: np.ndarray, stat: str) -> np.ndarray:
    return np.mean(samples, axis=1) if stat == "mean" else np.median(samples, axis=1)


def bootstrap_ci(values, stat: str = "mean", n_resamples: int | None = None, alpha: float = 0.05,
                 seed: int | None = None) -> dict:
    """Bootstrap CI of ``stat`` ('mean' or 'median') over finite values."""
    if stat not in _STATS:
        raise ValueError(f"unsupported statistic {stat!r}")
    x = _clean(values)
    n = int(x.size)
    out = {"stat": stat, "n": n, "estimate": None, "ci_low": None, "ci_high": None, "method": "BCa bootstrap",
           "percentile_ci_low": None, "percentile_ci_high": None, "n_resamples": 0, "alpha": alpha}
    if n == 0:
        out["method"] = "not computed (no defined values)"
        return out
    est = float(_STATS[stat](x))
    out["estimate"] = est
    if n < 3 or np.all(x == x[0]):
        out["method"] = "not computed (n < 3 or zero variance)"
        return out
    B = int(n_resamples or config.BOOTSTRAP_RESAMPLES)
    rng = np.random.default_rng(config.BOOTSTRAP_SEED if seed is None else seed)
    idx = rng.integers(0, n, size=(B, n))
    boot = _stat_along(x[idx], stat)
    lo_p, hi_p = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    out.update(percentile_ci_low=float(lo_p), percentile_ci_high=float(hi_p), n_resamples=B)
    # BCa
    prop = np.mean(boot < est)
    if prop <= 0 or prop >= 1:
        out.update(ci_low=float(lo_p), ci_high=float(hi_p), method="percentile bootstrap (BCa undefined)")
        return out
    z0 = _ND.inv_cdf(prop)
    jack = np.array([_STATS[stat](np.delete(x, i)) for i in range(n)])
    d = jack.mean() - jack
    denom = 6.0 * (np.sum(d ** 2) ** 1.5)
    a = float(np.sum(d ** 3) / denom) if denom > 0 else 0.0
    qs = []
    for z_a in (_ND.inv_cdf(alpha / 2), _ND.inv_cdf(1 - alpha / 2)):
        adj = z0 + (z0 + z_a) / (1 - a * (z0 + z_a))
        qs.append(min(max(_ND.cdf(adj), 0.0), 1.0))
    lo, hi = np.quantile(boot, qs)
    out.update(ci_low=float(lo), ci_high=float(hi), acceleration=a, bias_correction=float(z0))
    return out


def paired_bootstrap_diff(a, b, stat: str = "mean", n_resamples: int | None = None, alpha: float = 0.05,
                          seed: int | None = None) -> dict:
    """CI of stat(a - b) over pairs where both values are finite (same patients)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same length")
    ok = np.isfinite(a) & np.isfinite(b)
    res = bootstrap_ci((a - b)[ok], stat=stat, n_resamples=n_resamples, alpha=alpha, seed=seed)
    res["n_pairs"] = int(ok.sum())
    res["n_pairs_excluded_undefined"] = int((~ok).sum())
    return res


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    z = _ND.inv_cdf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None, "ci_low": lo, "ci_high": hi,
            "method": "Wilson score 95% CI"}


def detection_metrics(flagged, positive) -> dict:
    """Sensitivity / specificity / PPV / NPV of a binary flag against a binary truth."""
    f = np.asarray(flagged, dtype=bool)
    t = np.asarray(positive, dtype=bool)
    tp, fp = int((f & t).sum()), int((f & ~t).sum())
    fn, tn = int((~f & t).sum()), int((~f & ~t).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": int(f.size),
        "sensitivity": proportion(tp, tp + fn), "specificity": proportion(tn, tn + fp),
        "false_alarm_rate": proportion(fp, fp + tn), "ppv": proportion(tp, tp + fp), "npv": proportion(tn, tn + fn),
        "flag_rate": proportion(int(f.sum()), int(f.size)),
    }


def auroc(scores, positive) -> float | None:
    """Rank-based AUROC (Mann-Whitney U / n1 n0), ties counted as 0.5. None if undefined."""
    s = np.asarray(scores, dtype=float)
    t = np.asarray(positive, dtype=bool)
    ok = np.isfinite(s)
    s, t = s[ok], t[ok]
    n1, n0 = int(t.sum()), int((~t).sum())
    if n1 == 0 or n0 == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
