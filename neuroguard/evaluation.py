"""Region-based segmentation metrics (WT / TC / ET) against a verified reference.

Edge-case conventions (documented, never silently replaced by 0):

* Both masks empty            -> Dice = NaN ("both empty: not applicable"); HD95 = NaN.
                                 (The BraTS challenge assigns Dice=1 here; we report N/A
                                 and expose ``both_empty`` so either convention can be applied.)
* Reference empty, pred not   -> Dice = 0, HD95 = NaN, Sensitivity = NaN, Precision = 0.
* Pred empty, reference not   -> Dice = 0, HD95 = NaN, Sensitivity = 0, Precision = NaN.
* Relative volume error       -> NaN when the reference volume is 0.
* NSD (Normalized Surface Dice, Nikolov et al. 2021) at tolerance tau = config.NSD_TOLERANCE_MM:
  fraction of both surfaces lying within tau of the other surface,
  (|{d(S_p->S_r) <= tau}| + |{d(S_r->S_p) <= tau}|) / (|S_p| + |S_r|), using the same voxel surfaces and
  physical-spacing distances as HD95. Both empty -> NaN; exactly one empty -> 0. Cross-checked against
  MONAI ``compute_surface_dice`` in the tests.

HD95 = max(P95 of distances from pred surface to ref surface, P95 of ref->pred), in mm,
using the physical voxel spacing (same definition as MONAI ``compute_hausdorff_distance``
with ``percentile=95``, verified in tests).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import config
from .measurements import voxel_spacing, voxel_volume_mm3
from .postprocessing import labels_to_regions

NAN = float("nan")


def _surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~eroded


def _crop_to_union(a: np.ndarray, b: np.ndarray, margin: int = 2):
    idx = np.argwhere(a | b)
    lo = np.maximum(idx.min(axis=0) - margin, 0)
    hi = np.minimum(idx.max(axis=0) + margin + 1, a.shape)
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    return a[sl], b[sl]


def surface_distances(a: np.ndarray, b: np.ndarray, spacing) -> np.ndarray:
    """Distances (mm) from each surface voxel of ``a`` to the nearest surface voxel of ``b``."""
    sa, sb = _surface(a), _surface(b)
    dt = ndimage.distance_transform_edt(~sb, sampling=spacing)
    return dt[sa]


def _bidirectional_distances(pred: np.ndarray, ref: np.ndarray, spacing):
    """Surface distances pred->ref and ref->pred (mm), computed on the union bounding box."""
    p, r = _crop_to_union(pred, ref, margin=int(math.ceil(2)))
    # Cropping is safe for distances: both surfaces lie inside the union bounding box,
    # and the EDT is computed to the nearest surface voxel which is inside the crop.
    return surface_distances(p, r, spacing), surface_distances(r, p, spacing)


def hd95(pred: np.ndarray, ref: np.ndarray, spacing, distances=None) -> tuple[float, str]:
    if not pred.any() and not ref.any():
        return NAN, "both masks empty"
    if not pred.any():
        return NAN, "prediction empty (reference non-empty)"
    if not ref.any():
        return NAN, "reference empty (prediction non-empty)"
    d_pr, d_rp = distances if distances is not None else _bidirectional_distances(pred, ref, spacing)
    return float(max(np.percentile(d_pr, 95), np.percentile(d_rp, 95))), ""


def nsd(pred: np.ndarray, ref: np.ndarray, spacing, tolerance_mm: float | None = None, distances=None) -> tuple[float, str]:
    """Normalized Surface Dice at ``tolerance_mm`` (default config.NSD_TOLERANCE_MM)."""
    tau = config.NSD_TOLERANCE_MM if tolerance_mm is None else float(tolerance_mm)
    if not pred.any() and not ref.any():
        return NAN, "both masks empty"
    if not pred.any() or not ref.any():
        return 0.0, ""
    d_pr, d_rp = distances if distances is not None else _bidirectional_distances(pred, ref, spacing)
    return float(((d_pr <= tau).sum() + (d_rp <= tau).sum()) / (d_pr.size + d_rp.size)), ""


def region_metrics(pred: np.ndarray, ref: np.ndarray, spacing, voxel_vol_mm3: float) -> dict:
    p, r = pred.astype(bool), ref.astype(bool)
    tp = int((p & r).sum())
    fp = int((p & ~r).sum())
    fn = int((~p & r).sum())
    np_, nr = tp + fp, tp + fn
    notes = []
    both_empty = np_ == 0 and nr == 0
    if both_empty:
        dice = NAN
        notes.append("both empty: Dice not applicable (BraTS convention would be 1.0)")
    else:
        dice = 2 * tp / (np_ + nr)
    sens = tp / nr if nr > 0 else NAN
    if nr == 0:
        notes.append("reference empty: sensitivity undefined")
    prec = tp / np_ if np_ > 0 else NAN
    if np_ == 0:
        notes.append("prediction empty: precision undefined")
    dists = _bidirectional_distances(p, r, spacing) if (p.any() and r.any()) else None
    h, hnote = hd95(p, r, spacing, distances=dists)
    if hnote:
        notes.append(f"HD95 undefined: {hnote}")
    n_sd, nnote = nsd(p, r, spacing, distances=dists)
    if nnote:
        notes.append(f"NSD undefined: {nnote}")
    pv, rv = np_ * voxel_vol_mm3 / 1000.0, nr * voxel_vol_mm3 / 1000.0
    return {
        "dice": dice, "hd95_mm": h, "nsd": n_sd, "nsd_tolerance_mm": config.NSD_TOLERANCE_MM, "sensitivity": sens, "precision": prec,
        "pred_volume_cm3": pv, "ref_volume_cm3": rv,
        "abs_volume_error_cm3": abs(pv - rv),
        "signed_volume_error_cm3": pv - rv,
        "rel_volume_error_pct": (100.0 * (pv - rv) / rv) if rv > 0 else NAN,
        "tp": tp, "fp": fp, "fn": fn, "both_empty": both_empty,
        "notes": "; ".join(notes),
    }


def evaluate_segmentation(pred_seg: np.ndarray, ref_seg: np.ndarray, affine: np.ndarray) -> dict:
    """Evaluate exclusive-label prediction vs reference (both already on the same grid)."""
    if pred_seg.shape != ref_seg.shape:
        raise ValueError(f"shape mismatch: pred {pred_seg.shape} vs ref {ref_seg.shape}")
    bad = set(np.unique(ref_seg).tolist()) - set(config.VALID_LABEL_VALUES)
    if bad:
        raise ValueError(f"reference contains labels outside BraTS ontology: {sorted(bad)}")
    spacing = voxel_spacing(affine)
    vv = voxel_volume_mm3(affine)
    pr, rr = labels_to_regions(pred_seg), labels_to_regions(ref_seg)
    return {r: region_metrics(pr[r], rr[r], spacing, vv) for r in config.REGIONS}


def flatten_metrics(metrics: dict) -> dict:
    row = {}
    for r in config.REGIONS:
        for k in ("dice", "hd95_mm", "nsd", "sensitivity", "precision", "pred_volume_cm3", "ref_volume_cm3",
                  "abs_volume_error_cm3", "rel_volume_error_pct", "both_empty", "notes"):
            row[f"{r}_{k}"] = metrics[r][k]
    return row


def summarize(values) -> dict:
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if arr.size == 0:
        return {"n_valid": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    return {"n_valid": int(arr.size), "mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max())}


INDEPENDENCE_STATUS = "Retrospective reference-label comparison — independent test status unverified"
LEAKAGE_WARNING = (
    "The pretrained MONAI model was trained on BraTS 2018 training data. All 65 BraTS-TCGA-LGG patients were "
    "incorporated into the BraTS training data (2017 onward), so these patients may have been seen during model "
    "training. Patient-level non-overlap with the model's training split has NOT been established; results must not "
    "be interpreted as independent external validation."
)
