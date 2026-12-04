#!/usr/bin/env python
"""Verify that the demonstration case has a complete, valid, real AI result.

    python scripts/verify_demo.py --case-id TCGA-CS-4942 [--rerun]

Checks every expected output file exists, re-opens the NIfTI (shape/affine/labels),
confirms provenance matches the model registry and that AI inference was actually run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import find_case  # noqa: E402
from neuroguard.model_registry import load_registry  # noqa: E402

FILES = ["segmentation_pred.nii.gz", "inference_metrics.json", "preprocessing_metadata.json", "model_provenance.json",
         "inference_log.txt", "measurements.json", "measurements.csv", "qc.json", "evaluation.json", "run_manifest.json",
         "report.html", "overlay_triplanar.png"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", default="TCGA-CS-4942")
    ap.add_argument("--rerun", action="store_true", help="re-run real inference before verifying")
    args = ap.parse_args()
    case = find_case(config.DATASET_DIR, args.case_id)
    if case is None:
        print(f"FAIL: case {args.case_id} not found in {config.DATASET_DIR}")
        return 1
    out = config.CASES_OUTPUT_DIR / args.case_id
    if args.rerun or not (out / "segmentation_pred.nii.gz").exists():
        from neuroguard.model import load_model
        from neuroguard.pipeline import run_case
        run_case(case, load_model(config.MODEL_BUNDLE_DIR, device="cuda:0"), out)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    for f in FILES:
        check((out / f).exists(), f"file {f}")
    m = json.loads((out / "inference_metrics.json").read_text())
    check(m.get("ai_inference_performed") is True, "AI inference was performed (not a reference-mask demo)")
    check(str(m.get("device", "")).startswith("cuda"), f"ran on GPU ({m.get('gpu_name')})")
    seg = nib.load(str(out / "segmentation_pred.nii.gz"))
    src = nib.load(str(case.modalities["t1ce"]))
    check(seg.shape == src.shape, f"segmentation shape {seg.shape}")
    check(np.allclose(seg.affine, src.affine), "segmentation affine equals input MRI affine")
    vals = set(np.unique(np.asanyarray(seg.dataobj)).tolist())
    check(vals <= {0, 1, 2, 4} and len(vals) > 1, f"label values {sorted(vals)}")
    prov = json.loads((out / "model_provenance.json").read_text())
    reg = load_registry()
    check(reg is not None and prov["checkpoint_sha256"] == reg["checkpoint_sha256"], "checkpoint SHA256 matches registry")
    qc = json.loads((out / "qc.json").read_text())
    check(qc["overall_status"] in ("PASS", "REVIEW"), f"QC status {qc['overall_status']}")
    html = (out / "report.html").read_text(encoding="utf-8")
    check("Research-use prototype" in html, "report contains research-use disclaimer")
    print("DEMO VERIFIED" if ok else "DEMO VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
