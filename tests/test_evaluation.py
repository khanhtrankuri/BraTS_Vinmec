import math

import numpy as np
import pytest
import torch

from neuroguard.evaluation import evaluate_segmentation, hd95, region_metrics, summarize


def cube(shape, lo, hi):
    m = np.zeros(shape, bool)
    m[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return m


def test_dice_and_volume_errors():
    p = cube((20, 20, 20), (0, 0, 0), (10, 10, 10))
    r = cube((20, 20, 20), (0, 0, 5), (10, 10, 15))
    m = region_metrics(p, r, (1, 1, 1), 1.0)
    assert abs(m["dice"] - 0.5) < 1e-12
    assert abs(m["sensitivity"] - 0.5) < 1e-12 and abs(m["precision"] - 0.5) < 1e-12
    assert m["abs_volume_error_cm3"] == 0 and m["rel_volume_error_pct"] == 0


def test_edge_cases_not_zero_filled():
    z = np.zeros((8, 8, 8), bool)
    c = cube((8, 8, 8), (2, 2, 2), (5, 5, 5))
    both = region_metrics(z, z, (1, 1, 1), 1.0)
    assert math.isnan(both["dice"]) and math.isnan(both["hd95_mm"]) and both["both_empty"]
    pe = region_metrics(z, c, (1, 1, 1), 1.0)
    assert pe["dice"] == 0 and math.isnan(pe["hd95_mm"]) and pe["sensitivity"] == 0 and math.isnan(pe["precision"])
    re_ = region_metrics(c, z, (1, 1, 1), 1.0)
    assert re_["dice"] == 0 and math.isnan(re_["hd95_mm"]) and math.isnan(re_["sensitivity"])
    assert math.isnan(re_["rel_volume_error_pct"])
    assert "HD95 undefined" in pe["notes"]


def test_hd95_known_shift_and_spacing():
    p = cube((30, 30, 30), (5, 5, 5), (15, 15, 15))
    r = cube((30, 30, 30), (8, 5, 5), (18, 15, 15))  # shifted 3 voxels on axis 0
    h, _ = hd95(p, r, (1, 1, 1))
    assert abs(h - 3.0) < 1e-6
    h2, _ = hd95(p, r, (2.0, 1, 1))
    assert abs(h2 - 6.0) < 1e-6
    assert hd95(p, p, (1, 1, 1))[0] == 0.0


def test_hd95_matches_monai():
    from monai.metrics import compute_hausdorff_distance
    rng = np.random.default_rng(3)
    from scipy import ndimage
    p = ndimage.binary_dilation(rng.uniform(size=(40, 40, 30)) > 0.995, iterations=3)
    r = ndimage.binary_dilation(rng.uniform(size=(40, 40, 30)) > 0.995, iterations=3)
    sp = (1.0, 1.0, 1.5)
    ours, _ = hd95(p, r, sp)
    t = lambda a: torch.from_numpy(a[None, None].astype(np.float32))  # noqa: E731
    ref = float(compute_hausdorff_distance(t(p), t(r), percentile=95, spacing=sp)[0, 0])
    assert abs(ours - ref) < 1e-3, (ours, ref)


def test_region_evaluation_and_invalid_labels():
    seg = np.zeros((10, 10, 10), np.uint8)
    seg[2:8, 2:8, 2:8] = 2
    seg[3:6, 3:6, 3:6] = 1
    m = evaluate_segmentation(seg, seg, np.eye(4))
    assert all(m[r]["dice"] == 1.0 for r in ("WT", "TC"))
    assert math.isnan(m["ET"]["dice"]) and m["ET"]["both_empty"]
    bad = seg.copy()
    bad[0, 0, 0] = 3
    with pytest.raises(ValueError, match="outside BraTS ontology"):
        evaluate_segmentation(seg, bad, np.eye(4))


def test_summarize_ignores_nan():
    s = summarize([1.0, float("nan"), 3.0])
    assert s["n_valid"] == 2 and s["mean"] == 2.0
    assert summarize([float("nan")])["mean"] is None
