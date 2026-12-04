#!/usr/bin/env python
"""Technical-QC detection test on controlled corruptions of ONE copied BraTS-Africa case.

    python scripts/qc_fixtures_brats_africa.py [--case-id BraTS-SSA-00002-000]

The official dataset is never touched. Fixtures are written to
outputs/brats_africa_eval/qc_fixtures/<fault>/ and scored against NeuroGuard's existing technical
QC (input_checks / output_checks, QC_VERSION) plus the evaluation pipeline's export and label checks.
Technical faults have a known correct answer: they must yield FAIL (or an explicit pipeline rejection).
False alarms are counted on the clean outputs of the full run (qc.json of every evaluated case).

This measures technical fault detection only. It says nothing about detecting low-Dice
segmentations (no prediction-error detection experiment is run here).
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard.measurements import measure_segmentation  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402
from neuroguard.postprocessing import save_segmentation, verify_exported_segmentation  # noqa: E402
from neuroguard.quality_control import QC_VERSION, input_checks, output_checks, qc_report  # noqa: E402
from neuroguard.dataset_validation import validate_case  # noqa: E402

OUT = ROOT / "outputs" / "brats_africa_eval"


def copy_case(src_dir: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src_dir, dst)
    return dst


def f(d: Path, suf: str) -> Path:
    return next(d.glob(f"*-{suf}.nii.gz"))


def rewrite(p: Path, fn):
    img = nib.load(str(p))
    data, aff = fn(np.asarray(img.get_fdata(dtype=np.float32)), img.affine.copy())
    nib.save(nib.Nifti1Image(data, aff), str(p))


INPUT_FAULTS = {
    "missing_modality_t2f": lambda d: f(d, "t2f").unlink(),
    "corrupted_gzip_t1n": lambda d: f(d, "t1n").write_bytes(f(d, "t1n").read_bytes()[: 200_000]),
    "non_nifti_bytes_t2w": lambda d: f(d, "t2w").write_bytes(gzip.compress(b"not a nifti file" * 1000)),
    "shape_mismatch_t2w": lambda d: rewrite(f(d, "t2w"), lambda a, A: (a[:, :, :-5], A)),
    "affine_shift_2mm_t1n": lambda d: rewrite(f(d, "t1n"), lambda a, A: (a, A + np.pad(np.array([[0, 0, 0, 2.0]]), ((0, 3), (0, 0))))),
    "affine_flip_t2f": lambda d: rewrite(f(d, "t2f"), lambda a, A: (a, A @ np.diag([-1.0, 1, 1, 1]))),
    "nan_values_t1c": lambda d: rewrite(f(d, "t1c"), lambda a, A: (np.where(np.arange(a.size).reshape(a.shape) % 997 == 0, np.nan, a).astype(np.float32), A)),
    "empty_volume_t2f": lambda d: rewrite(f(d, "t2f"), lambda a, A: (np.zeros_like(a), A)),
}


def score_input(d: Path) -> dict:
    cases = ba.discover_africa_cases(d)
    if not cases:
        return {"detected": True, "how": "discovery: no case found", "qc": None}
    v = validate_case(cases[0].files, check_label=False)
    qc = qc_report(input_checks(v), [])
    fails = [c["name"] for c in qc["checks"] if c["status"] == "FAIL"]
    return {"detected": bool(fails) or v.status == "INVALID", "how": f"input QC FAIL: {fails}; validation={v.status}",
            "qc": qc["input_status"]}


def output_faults(src: Path, pred_path: Path, work: Path) -> list[dict]:
    """Output-side faults applied to a copy of a real prediction."""
    rows = []
    ref_img = nib.load(str(f(src, "t1c")))
    pred = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
    brain = np.asanyarray(ref_img.dataobj) != 0

    def run(name, seg, export_path=None, expect="FAIL"):
        if export_path is None:
            export_path = save_segmentation(seg, f(src, "t1c"), work / name / "segmentation_pred.nii.gz")
        exp = verify_exported_segmentation(export_path, ref_img.shape, ref_img.affine)
        meas = measure_segmentation(seg, ref_img.affine, brain_mask=brain)
        qc = qc_report([], output_checks(seg, meas, ref_img.shape if seg.shape == ref_img.shape else seg.shape, exp, None,
                                         {"checkpoint_sha256": "x", "checkpoint_is_registered_pretrained": True}))
        non_pass = {c["name"]: c["status"] for c in qc["checks"] if c["status"] != "PASS"}
        harmonize_rejects = False
        try:
            ba.pred2018_regions(seg)
        except ba.LabelError:
            harmonize_rejects = True
        detected = (qc["output_status"] == "FAIL") if expect == "FAIL" else (qc["output_status"] != "PASS")
        rows.append({"fault": name, "family": "output", "expected": expect, "qc_status": qc["output_status"],
                     "detected": bool(detected or harmonize_rejects), "how": f"{non_pass}; harmonization rejects={harmonize_rejects}"})

    bad = pred.copy()
    idx = np.argwhere(pred > 0)[:50]
    bad[tuple(idx.T)] = 3
    run("invalid_output_label_3", bad)
    run("empty_segmentation", np.zeros_like(pred), expect="REVIEW")
    # export geometry error: write prediction with a shifted affine
    p = work / "export_affine_error" / "segmentation_pred.nii.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    A = ref_img.affine.copy()
    A[0, 3] += 3
    nib.save(nib.Nifti1Image(pred, A), str(p))
    run("export_affine_error", pred, export_path=p)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", default="BraTS-SSA-00002-000")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    a = ap.parse_args()
    man = pd.read_csv(a.output_dir / "manifests" / "dataset_manifest.csv").set_index("case_id")
    src = ROOT / man.loc[a.case_id, "case_dir"]
    work = a.output_dir / "qc_fixtures"
    work.mkdir(parents=True, exist_ok=True)
    sha_before = {p.name: ba.sha256_file(p) for p in src.iterdir()}
    rows = []
    d = copy_case(src, work / "clean_control" / a.case_id)
    r = score_input(d)
    rows.append({"fault": "clean_control", "family": "control", "expected": "PASS", "qc_status": r["qc"],
                 "detected": r["detected"], "how": r["how"]})
    for name, fn in INPUT_FAULTS.items():
        d = copy_case(src, work / name / a.case_id)
        fn(d)
        r = score_input(d)
        rows.append({"fault": name, "family": "input", "expected": "FAIL", "qc_status": r["qc"], "detected": r["detected"], "how": r["how"]})
    rows += output_faults(src, a.output_dir / "predictions" / a.case_id / "segmentation_pred.nii.gz", work)
    assert {p.name: ba.sha256_file(p) for p in src.iterdir()} == sha_before, "official dataset modified!"
    df = pd.DataFrame(rows)
    df.to_csv(work / "qc_fixture_results.csv", index=False)
    faults = df[df.family != "control"]
    # false alarms on the clean full run
    clean = []
    for q in sorted((a.output_dir / "predictions").glob("*/qc.json")):
        qc = json.loads(q.read_text())
        clean.append({"case_id": q.parent.name, "input": qc["input_status"], "output": qc["output_status"],
                      "fail_checks": [c["name"] for c in qc["checks"] if c["status"] == "FAIL"],
                      "review_checks": [c["name"] for c in qc["checks"] if c["status"] == "REVIEW"]})
    cdf = pd.DataFrame(clean)
    summary = {
        "qc_version": QC_VERSION, "source_case": a.case_id, "official_files_unchanged": True,
        "n_faults": int(len(faults)), "n_detected": int(faults.detected.sum()),
        "detection_sensitivity": float(faults.detected.mean()) if len(faults) else None,
        "missed_faults": faults[~faults.detected].fault.tolist(),
        "clean_control_false_alarm": bool(df[df.family == "control"].detected.any()),
        "clean_run_cases": int(len(cdf)), "clean_run_any_FAIL": int((cdf.fail_checks.str.len() > 0).sum()) if len(cdf) else None,
        "clean_run_REVIEW_cases": int((cdf.review_checks.str.len() > 0).sum()) if len(cdf) else None,
        "clean_run_review_check_counts": pd.Series([c for l in cdf.review_checks for c in l]).value_counts().to_dict() if len(cdf) else {},
        "note": ("Technical fault detection only. REVIEW flags on clean cases are heuristic warnings (not failures); "
                 "QC is not a confidence estimate and was not tested as a low-Dice detector."),
    }
    write_json(work / "qc_fixture_summary.json", summary)
    print(df[["fault", "family", "expected", "qc_status", "detected"]].to_string(index=False))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
