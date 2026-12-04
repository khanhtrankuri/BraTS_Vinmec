"""Probability -> BraTS label conversion and NIfTI export.

Bundle postprocessing (configs/inference.json)::

    Activationsd(sigmoid=True)
    AsDiscreted(threshold=0.5)          # x >= 0.5
    Lambdad(func=lambda x: torch.where(x[[2]] > 0, 4, torch.where(x[[0]] > 0, 1, torch.where(x[[1]] > 0, 2, 0))))

with channels 0=TC, 1=WT, 2=ET. Precedence: ET -> 4, else TC -> 1, else WT -> 2.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from . import config


def binarize(probs: np.ndarray, threshold: float = config.PRED_THRESHOLD) -> np.ndarray:
    """[3, X, Y, Z] probabilities -> boolean masks (>= threshold, as MONAI AsDiscrete)."""
    if probs.ndim != 4 or probs.shape[0] != 3:
        raise ValueError(f"expected [3, X, Y, Z] probabilities, got {probs.shape}")
    return probs >= threshold


def channels_to_labels(binary: np.ndarray) -> np.ndarray:
    """Boolean [TC, WT, ET] masks -> exclusive BraTS label map (uint8)."""
    tc, wt, et = binary[0], binary[1], binary[2]
    return np.where(et, 4, np.where(tc, 1, np.where(wt, 2, 0))).astype(np.uint8)


def labels_to_regions(seg: np.ndarray) -> dict[str, np.ndarray]:
    """Nested BraTS evaluation regions from an exclusive label map."""
    return {"WT": seg > 0, "TC": np.isin(seg, (1, 4)), "ET": seg == 4}


def nested_consistency(binary: np.ndarray) -> dict:
    """How well raw thresholded channels respect ET ⊆ TC ⊆ WT (before label precedence)."""
    tc, wt, et = binary[0], binary[1], binary[2]
    tc_n, et_n = int(tc.sum()), int(et.sum())
    tc_out = int((tc & ~wt).sum())
    et_out_tc = int((et & ~tc).sum())
    et_out_wt = int((et & ~wt).sum())
    return {
        "raw_voxels": {"TC": tc_n, "WT": int(wt.sum()), "ET": et_n},
        "tc_outside_wt_voxels": tc_out,
        "tc_outside_wt_fraction": (tc_out / tc_n) if tc_n else 0.0,
        "et_outside_tc_voxels": et_out_tc,
        "et_outside_tc_fraction": (et_out_tc / et_n) if et_n else 0.0,
        "et_outside_wt_voxels": et_out_wt,
        "note": "Label precedence (ET>TC>WT) makes the exported map nested by construction; these numbers describe the raw channels.",
    }


def save_segmentation(seg: np.ndarray, reference_img_path: Path | str, out_path: Path | str) -> Path:
    """Save a uint8 label map with the exact affine/qform/sform of the reference image."""
    ref = nib.load(str(reference_img_path))
    if tuple(seg.shape) != tuple(ref.shape[:3]):
        raise ValueError(f"segmentation shape {seg.shape} != reference image shape {ref.shape}")
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.uint8)
    img = nib.Nifti1Image(seg.astype(np.uint8), ref.affine, header=hdr)
    q, qcode = ref.get_qform(coded=True)
    s, scode = ref.get_sform(coded=True)
    img.set_qform(q if q is not None else ref.affine, int(qcode) if q is not None else 1)
    img.set_sform(s if s is not None else ref.affine, int(scode) if s is not None else 1)
    img.header["scl_slope"], img.header["scl_inter"] = 1.0, 0.0
    img.header["descrip"] = b"NeuroGuard3D AI segmentation (research)"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(out_path))
    return out_path


def verify_exported_segmentation(path: Path | str, expected_shape, expected_affine, expected_seg: np.ndarray | None = None) -> dict:
    """Reopen the exported NIfTI and verify shape, affine and label values."""
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    values = sorted(int(v) for v in np.unique(data))
    checks = {
        "shape_ok": tuple(img.shape) == tuple(expected_shape),
        "affine_ok": bool(np.allclose(img.affine, expected_affine, atol=1e-5)),
        "labels_ok": set(values) <= set(config.VALID_LABEL_VALUES),
        "dtype": str(data.dtype),
    }
    if expected_seg is not None:
        checks["content_ok"] = bool(np.array_equal(data, expected_seg))
    checks.update({"label_values": values, "shape": list(img.shape), "path": str(path)})
    checks["ok"] = all(v for k, v in checks.items() if k.endswith("_ok"))
    return checks
