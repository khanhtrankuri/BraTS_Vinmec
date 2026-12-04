"""Quantitative tumour measurements from an exclusive BraTS label map.

Regions are NESTED (ET ⊆ TC ⊆ WT): WT, TC and ET volumes must never be summed.
The disjoint sub-regions are NCR/NET (label 1), ED (label 2) and ET (label 4); their
volumes do sum to WT. Physical voxel volume comes from |det(affine[:3,:3])| and is
never assumed to be 1 mm³. Measurements always use the full-resolution mask (never the
simplified visualisation mesh).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config
from .postprocessing import labels_to_regions

STRUCTURE_26 = np.ones((3, 3, 3), dtype=bool)


def voxel_volume_mm3(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(np.asarray(affine)[:3, :3])))


def voxel_spacing(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))


def connected_components(mask: np.ndarray, min_voxels: int = 1) -> dict:
    if not mask.any():
        return {"n_components": 0, "n_components_ge_min": 0, "component_sizes_voxels": []}
    lab, n = ndimage.label(mask, structure=STRUCTURE_26)
    sizes = np.bincount(lab.ravel())[1:]
    sizes_sorted = sorted((int(s) for s in sizes), reverse=True)
    return {"n_components": int(n), "n_components_ge_min": int((sizes >= min_voxels).sum()),
            "component_sizes_voxels": sizes_sorted[:20]}


def region_measurements(mask: np.ndarray, affine: np.ndarray) -> dict:
    vv = voxel_volume_mm3(affine)
    sp = voxel_spacing(affine)
    n = int(mask.sum())
    out = {"voxel_count": n, "volume_mm3": n * vv, "volume_cm3": n * vv / 1000.0}
    if n == 0:
        out.update({"bbox_voxel_min": None, "bbox_voxel_max": None, "bbox_size_voxels": None, "bbox_size_mm": None,
                    "centroid_voxel": None, "centroid_world_mm": None, "n_components": 0, "component_sizes_voxels": []})
        return out
    idx = np.argwhere(mask)
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    size_vox = hi - lo + 1
    centroid = idx.mean(axis=0)
    world = (np.asarray(affine) @ np.append(centroid, 1.0))[:3]
    cc = connected_components(mask, config.QC_THRESHOLDS["min_component_voxels"])
    out.update({
        "bbox_voxel_min": lo.tolist(), "bbox_voxel_max": hi.tolist(), "bbox_size_voxels": size_vox.tolist(),
        "bbox_size_mm": (size_vox * sp).round(2).tolist(),
        "centroid_voxel": centroid.round(2).tolist(), "centroid_world_mm": world.round(2).tolist(),
        "n_components": cc["n_components"], "n_components_ge_min": cc["n_components_ge_min"],
        "component_sizes_voxels": cc["component_sizes_voxels"],
    })
    return out


def measure_segmentation(seg: np.ndarray, affine: np.ndarray, brain_mask: np.ndarray | None = None) -> dict:
    regions = labels_to_regions(seg)
    vv = voxel_volume_mm3(affine)
    res = {
        "voxel_volume_mm3": vv,
        "voxel_spacing_mm": voxel_spacing(affine).round(4).tolist(),
        "label_values": sorted(int(v) for v in np.unique(seg)),
        "regions": {r: region_measurements(regions[r], affine) for r in config.REGIONS},
        "subregions_exclusive": {},
        "definitions": {
            "WT": "labels {1,2,4} - whole tumour (contains TC and ET)",
            "TC": "labels {1,4} - tumour core (contains ET)",
            "ET": "label 4 - enhancing tumour",
            "note": "Regions are nested; do not sum WT+TC+ET. Exclusive sub-regions NCR/NET+ED+ET sum to WT.",
        },
    }
    for lab, name in ((1, "NCR_NET"), (2, "ED"), (4, "ET")):
        n = int((seg == lab).sum())
        res["subregions_exclusive"][name] = {"label": lab, "voxel_count": n, "volume_cm3": n * vv / 1000.0}
    wt = res["regions"]["WT"]["volume_cm3"]
    tc = res["regions"]["TC"]["volume_cm3"]
    et = res["regions"]["ET"]["volume_cm3"]
    res["proportions"] = {
        "TC_over_WT": tc / wt if wt > 0 else None,
        "ET_over_WT": et / wt if wt > 0 else None,
        "ET_over_TC": et / tc if tc > 0 else None,
        "ED_over_WT": res["subregions_exclusive"]["ED"]["volume_cm3"] / wt if wt > 0 else None,
    }
    if brain_mask is not None:
        bv = int(brain_mask.sum()) * vv / 1000.0
        res["brain_volume_cm3"] = bv
        res["WT_over_brain"] = wt / bv if bv > 0 else None
    return res


def flatten_measurements(m: dict) -> dict:
    """Flat dict for CSV export."""
    row = {"voxel_volume_mm3": m["voxel_volume_mm3"]}
    for r in config.REGIONS:
        rm = m["regions"][r]
        row[f"{r}_voxels"] = rm["voxel_count"]
        row[f"{r}_volume_cm3"] = round(rm["volume_cm3"], 4)
        row[f"{r}_components"] = rm["n_components"]
        bb = rm.get("bbox_size_mm")
        row[f"{r}_bbox_mm"] = "x".join(f"{v:g}" for v in bb) if bb else ""
        c = rm.get("centroid_world_mm")
        row[f"{r}_centroid_world_mm"] = "(" + ", ".join(f"{v:g}" for v in c) + ")" if c else ""
    for k, v in m["subregions_exclusive"].items():
        row[f"{k}_volume_cm3"] = round(v["volume_cm3"], 4)
    for k, v in m["proportions"].items():
        row[k] = None if v is None else round(v, 4)
    if "brain_volume_cm3" in m:
        row["brain_volume_cm3"] = round(m["brain_volume_cm3"], 2)
    return row
