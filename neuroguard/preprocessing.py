"""Model-input construction following the MONAI bundle's ``configs/inference.json``.

Bundle preprocessing::

    LoadImaged(keys="image", image_only=False)      # 4 files -> channel-stacked, no reorientation
    NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True)

We reproduce it with nibabel (same reader backend, same voxel order) and MONAI's own
``NormalizeIntensity`` transform, so each channel is z-scored using the mean/std of
its own nonzero (brain) voxels; background stays 0. ``tests/test_preprocessing.py``
verifies equivalence against the bundle transforms on real data.
"""
from __future__ import annotations

import numpy as np
from monai.transforms import NormalizeIntensity

from . import config
from .data_loader import Volume
from .dataset_validation import geometry_compatible

PREPROCESSING_VERSION = "bundle-0.5.4:LoadImaged(nibabel,no-reorient)+NormalizeIntensityd(nonzero=True,channel_wise=True)"


def stack_modalities(volumes: dict[str, Volume]) -> np.ndarray:
    """Stack volumes into [C, X, Y, Z] in MODEL_CHANNEL_ORDER after geometry checks."""
    order = config.MODEL_CHANNEL_ORDER
    missing = [m for m in order if m not in volumes]
    if missing:
        raise ValueError(f"missing modalities for model input: {missing}")
    ref = volumes[order[0]]
    for m in order[1:]:
        ok, msg = geometry_compatible(ref.shape, ref.affine, volumes[m].shape, volumes[m].affine)
        if not ok:
            raise ValueError(f"spatial validation failed ({m} vs {order[0]}): {msg}")
    arr = np.stack([np.asarray(volumes[m].data, dtype=np.float32) for m in order], axis=0)
    if not np.all(np.isfinite(arr)):
        raise ValueError("input contains NaN/Inf values")
    return arr


def normalize(image: np.ndarray) -> np.ndarray:
    """Channel-wise z-score over nonzero voxels (MONAI NormalizeIntensity, bundle settings)."""
    out = NormalizeIntensity(nonzero=True, channel_wise=True)(image)
    out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
    return out.astype(np.float32, copy=False)


def channel_statistics(image: np.ndarray) -> list[dict]:
    stats = []
    for c, m in enumerate(config.MODEL_CHANNEL_ORDER):
        ch = image[c]
        nz = ch[ch != 0]
        stats.append({
            "channel": c, "modality": m, "nonzero_voxels": int(nz.size),
            "mean_nonzero": float(nz.mean()) if nz.size else None,
            "std_nonzero": float(nz.std()) if nz.size else None,
        })
    return stats


def build_model_input(volumes: dict[str, Volume]) -> tuple[np.ndarray, dict]:
    """Return normalized [4, X, Y, Z] float32 array and preprocessing metadata."""
    raw = stack_modalities(volumes)
    ref = volumes[config.MODEL_CHANNEL_ORDER[0]]
    meta = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "channel_order": list(config.MODEL_CHANNEL_ORDER),
        "source_files": {m: str(volumes[m].path) for m in config.MODEL_CHANNEL_ORDER},
        "input_shape_cxyz": list(raw.shape),
        "voxel_spacing_mm": list(ref.zooms),
        "orientation_axcodes": list(ref.axcodes),
        "affine": ref.affine.tolist(),
        "reorientation": "none (on-disk voxel order, as in bundle LoadImaged)",
        "resampling": "none",
        "normalization": {"transform": "monai.transforms.NormalizeIntensity", "nonzero": True, "channel_wise": True},
        "raw_channel_stats": channel_statistics(raw),
    }
    norm = normalize(raw)
    meta["normalized_channel_stats"] = channel_statistics(norm)
    return norm, meta
