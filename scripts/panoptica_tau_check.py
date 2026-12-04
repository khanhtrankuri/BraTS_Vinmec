#!/usr/bin/env python
"""Run panoptica's BraTS config (+NSD) on a few BraTS-Africa predictions and record the NSD tolerance tau it uses.

    python scripts/panoptica_tau_check.py [--n-cases 3] [--pred-dir outputs/brats_africa_eval/predictions]

panoptica 2.1.7 ships no GoAT config. This uses panoptica_evaluator_BRATS.yaml with !Metric NSD added to the
instance and global metric lists. The copy is written to outputs/goat_finetune/panoptica_tau/; the package file is not changed.
The tau passed to the global NSD function is recorded by wrapping it. The instance NSD tau is derived from the same
rule panoptica applies (threshold=None -> min(voxelspacing)). It is reported alongside our pooled NSD at
config.NSD_TOLERANCE_MM.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from neuroguard.evaluation import nsd as our_nsd  # noqa: E402

OUT = ROOT / "outputs" / "goat_finetune" / "panoptica_tau"
REGIONS = {"WT": ([1, 2, 4], [1, 2, 3]), "TC": ([1, 4], [1, 3]), "ET": ([4], [3])}  # (prediction 2018, reference 2023)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cases", type=int, default=3)
    ap.add_argument("--pred-dir", type=Path, default=ROOT / "outputs" / "brats_africa_eval" / "predictions")
    ap.add_argument("--manifest", type=Path, default=ROOT / "outputs" / "brats_africa_eval" / "manifests" / "dataset_manifest.csv")
    a = ap.parse_args()
    import panoptica
    import panoptica.metrics.normalized_surface_dice as nsdmod
    from panoptica import Panoptica_Evaluator
    OUT.mkdir(parents=True, exist_ok=True)
    y = (Path(panoptica.__file__).parent / "configs" / "panoptica_evaluator_BRATS.yaml").read_text()
    y = y.replace("instance_metrics: [!Metric DSC, !Metric IOU, !Metric ASSD, !Metric RVD]",
                  "instance_metrics: [!Metric DSC, !Metric IOU, !Metric ASSD, !Metric RVD, !Metric NSD]")
    y = y.replace("global_metrics: [!Metric DSC, !Metric RVD, !Metric IOU]", "global_metrics: [!Metric DSC, !Metric RVD, !Metric IOU, !Metric NSD]")
    cfg = OUT / "panoptica_evaluator_BRATS_plus_NSD.yaml"
    cfg.write_text(y)
    used: list[float] = []
    orig = nsdmod._compute_normalized_surface_dice

    def spy(reference, prediction, voxelspacing=None, connectivity=1, threshold=None, *args, **kw):
        used.append(float(threshold if threshold is not None else (min(voxelspacing) if voxelspacing is not None else 0.5)))
        return orig(reference, prediction, voxelspacing, connectivity, threshold, *args, **kw)
    nsdmod._compute_normalized_surface_dice = spy
    ev = Panoptica_Evaluator.load_from_config(str(cfg))
    man = pd.read_csv(a.manifest)
    man = man[man.case_id.map(lambda c: (a.pred_dir / c / "segmentation_pred.nii.gz").exists())].head(a.n_cases)
    rows = []
    for _, row in man.iterrows():
        gi = nib.load(str(ROOT / row.seg_path))
        sp = tuple(float(z) for z in gi.header.get_zooms()[:3])
        g = np.asanyarray(gi.dataobj)
        p = np.asanyarray(nib.load(str(a.pred_dir / row.case_id / "segmentation_pred.nii.gz")).dataobj)
        for r, (pl, gl) in REGIONS.items():
            P, G = np.isin(p, pl).astype(np.uint8), np.isin(g, gl).astype(np.uint8)
            used.clear()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ev.evaluate(P, G, voxelspacing=sp, verbose=False)
            d = (list(res.values())[0] if isinstance(res, dict) else res).to_dict()
            rows.append({"case": row.case_id, "region": r, "voxel_spacing": sp,
                         "tau_global_nsd_used": sorted(set(used)), "tau_instance_nsd_rule": min(sp),
                         "panoptica_sq_nsd": d.get("sq_nsd"), "panoptica_global_bin_nsd": d.get("global_bin_nsd"),
                         "ours_nsd_pooled": our_nsd(P > 0, G > 0, sp)[0]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "panoptica_nsd_tau_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
