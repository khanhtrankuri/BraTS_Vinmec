#!/usr/bin/env python
"""Audit BraTS 2024 GoAT training data, check overlap with BraTS-Africa, and define the 80/20 split.

    python scripts/prepare_goat.py [--zip MICCAI2024-BraTS-GoAT-TrainingData-With-GroundTruth.zip] [--workers 16]

Steps
  1. Safe extraction (no absolute paths, '..' or symlinks) into data/raw/BraTS-GoAT/extracted/. The ZIP is not modified.
  2. Per-case validation (4 modalities, readable, geometry, NaN/Inf, labels within {0,1,2,3}, nesting), reusing
     neuroguard.brats_africa.validate_africa_case.
  3. Overlap check GoAT <-> BraTS-Africa (the evaluation test set). Hash = SHA256 of the voxel data after
     reorientation to the closest canonical (RAS) orientation, as float32, so re-saved, re-typed or axis-flipped copies
     of the same scan still match. Exact hashes come from T1c, FLAIR and seg. A content signature (brain voxel count +
     reference label counts) also flags near-duplicates. Overlapping GoAT cases are EXCLUDED from train/val, so the
     Africa test set stays untouched.
  4. Patient-level 80/20 train/val split of the remaining valid GoAT cases (seeded; written once, never redefined).

Outputs: outputs/goat_finetune/manifests/{goat_manifest.csv, goat_audit.json, overlap_goat_africa.csv, split_goat.csv}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard import config  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402

GOAT_ROOT = ROOT / "data" / "raw" / "BraTS-GoAT"
OUT = ROOT / "outputs" / "goat_finetune" / "manifests"
AFRICA_MANIFEST = ROOT / "outputs" / "brats_africa_eval" / "manifests" / "dataset_manifest.csv"
SPLIT_SEED = 20261205
VAL_FRACTION = 0.2


def canon_hash(path: Path) -> str:
    img = nib.as_closest_canonical(nib.load(str(path)))
    a = np.ascontiguousarray(img.get_fdata(dtype=np.float32))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def case_signature(t1c: Path, seg: Path) -> dict:
    brain = int((np.asanyarray(nib.load(str(t1c)).dataobj) != 0).sum())
    s = np.asanyarray(nib.load(str(seg)).dataobj).astype(np.int16)
    return {"brain_voxels": brain, **{f"lab{k}": int((s == k).sum()) for k in (1, 2, 3)}}


def audit_one(args):
    """Validate one case and compute its hashes/signature (runs in a worker process)."""
    files, dataset = args
    from neuroguard.data_loader import CaseFiles
    cid = files["case_id"]
    cf = CaseFiles(case_id=cid, patient_id=cid, session_id="", directory=Path(files["dir"]),
                   modalities={k: Path(v) for k, v in files["mods"].items()},
                   labels={ba.LABEL_KIND: Path(files["seg"])} if files.get("seg") else {}, errors=list(files["errors"]))
    case = ba.AfricaCase(cf, ba.UNKNOWN, "", files.get("unrecognized", []))
    row = {"case_id": cid, "dataset": dataset, "case_dir": config.relpath(files["dir"])}
    try:
        v = ba.validate_africa_case(case)
        row.update({"image_status": v.image_status, "ref_status": v.ref_status, "ref_message": v.ref_message,
                    "shape": "x".join(map(str, v.shape)) if v.shape else "",
                    "spacing": "x".join(f"{z:g}" for z in v.spacing) if v.spacing else "",
                    "orientation": "".join(v.axcodes) if v.axcodes else "", "label_values": json.dumps(v.ref_label_values),
                    "wt_voxels": v.ref_wt_voxels, "et_present": v.ref_et_present,
                    "messages": " | ".join(v.errors + v.warnings)})
        if v.image_status != "INVALID" and cf.labels:
            row.update({"h_t1c": canon_hash(cf.modalities["t1ce"]), "h_t2f": canon_hash(cf.modalities["flair"]),
                        "h_seg": canon_hash(cf.labels[ba.LABEL_KIND]), **case_signature(cf.modalities["t1ce"], cf.labels[ba.LABEL_KIND])})
    except Exception as exc:  # recorded, never silently dropped
        row.update({"image_status": "INVALID", "ref_status": "invalid", "messages": f"{type(exc).__name__}: {exc}"})
    return row


def to_jobs(cases, dataset):
    jobs = []
    for c in cases:
        f = c.files
        jobs.append(({"case_id": c.case_id, "dir": str(f.directory), "mods": {k: str(p) for k, p in f.modalities.items()},
                      "seg": str(f.labels[ba.LABEL_KIND]) if ba.LABEL_KIND in f.labels else None, "errors": f.errors,
                      "unrecognized": c.unrecognized}, dataset))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=ROOT / "MICCAI2024-BraTS-GoAT-TrainingData-With-GroundTruth.zip")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    extracted = GOAT_ROOT / "extracted"
    src = {"dataset": "BraTS 2024 GoAT (Generalizability Across Tumors) training data with ground truth",
           "archive": str(a.zip.relative_to(ROOT)) if a.zip.is_relative_to(ROOT) else str(a.zip)}
    if a.zip.exists():
        from prepare_dataset import safe_extract
        print(f"hashing {a.zip.name} …")
        src.update(archive_size_bytes=a.zip.stat().st_size, archive_sha256=ba.sha256_file(a.zip))
        n = safe_extract(a.zip, extracted)
        print(f"extracted {n} new files -> {extracted.relative_to(ROOT)}")
    goat = ba.discover_africa_cases(extracted)
    africa = ba.discover_africa_cases(ROOT / "data" / "raw" / "BraTS-Africa" / "extracted")
    print(f"discovered GoAT {len(goat)} cases, BraTS-Africa {len(africa)} cases; auditing with {a.workers} workers …")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(audit_one, to_jobs(goat, "GoAT") + to_jobs(africa, "BraTS-Africa"), chunksize=4))
    df = pd.DataFrame(rows)
    g, af = df[df.dataset == "GoAT"].copy(), df[df.dataset == "BraTS-Africa"].copy()

    # ---- overlap ----
    ov = []
    for key in ("h_t1c", "h_t2f", "h_seg"):
        amap = af.dropna(subset=[key]).groupby(key).case_id.apply(list).to_dict()
        for _, r in g.dropna(subset=[key]).iterrows():
            for acid in amap.get(r[key], []):
                ov.append({"goat_case": r.case_id, "africa_case": acid, "match": f"exact_{key[2:]}"})
    sig_cols = ["brain_voxels", "lab1", "lab2", "lab3"]
    asig = {tuple(int(x) for x in r[sig_cols]): r.case_id for _, r in af.dropna(subset=sig_cols).iterrows()}
    for _, r in g.dropna(subset=sig_cols).iterrows():
        k = tuple(int(x) for x in r[sig_cols])
        if k in asig:
            ov.append({"goat_case": r.case_id, "africa_case": asig[k], "match": "signature(brain voxels + label counts)"})
    ovdf = pd.DataFrame(ov, columns=["goat_case", "africa_case", "match"]).drop_duplicates()
    ovdf.to_csv(OUT / "overlap_goat_africa.csv", index=False)
    overlapping = set(ovdf.goat_case)

    # ---- eligibility + split ----
    g["overlaps_africa"] = g.case_id.isin(overlapping)
    g["eligible"] = (g.image_status != "INVALID") & (g.ref_status == "valid") & ~g.overlaps_africa
    g.drop(columns=[c for c in g.columns if c.startswith("h_")]).to_csv(OUT / "goat_manifest.csv", index=False)
    split_path = OUT / "split_goat.csv"
    if split_path.exists():
        print("split_goat.csv exists -> kept (not redefined)")
        split = pd.read_csv(split_path)
    else:
        elig = sorted(g.loc[g.eligible, "case_id"])
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(len(elig))
        n_val = int(round(VAL_FRACTION * len(elig)))
        val = {elig[i] for i in perm[:n_val]}
        split = pd.DataFrame({"case_id": elig, "split": ["val" if c in val else "train" for c in elig]})
        split.to_csv(split_path, index=False)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": src,
        "goat_cases": int(len(g)), "goat_image_status": g.image_status.value_counts().to_dict(),
        "goat_reference_status": g.ref_status.value_counts().to_dict(),
        "goat_label_values_union": sorted({int(x) for v in g.label_values.dropna() for x in json.loads(v)}),
        "goat_shape": g["shape"].value_counts().to_dict(), "goat_spacing": g.spacing.value_counts().to_dict(),
        "goat_orientation": g.orientation.value_counts().to_dict(),
        "goat_et_present": int((g.et_present == True).sum()), "goat_et_absent": int((g.et_present == False).sum()),  # noqa: E712
        "goat_empty_reference": int((g.wt_voxels == 0).sum()),
        "goat_invalid_cases": g.loc[g.image_status == "INVALID", ["case_id", "messages"]].to_dict("records"),
        "goat_invalid_reference": g.loc[g.ref_status != "valid", ["case_id", "ref_message"]].to_dict("records"),
        "duplicate_ids": sorted(g.case_id[g.case_id.duplicated()].unique()),
        "within_goat_exact_duplicates_t1c": int(g.h_t1c.dropna().duplicated().sum()),
        "overlap_with_africa": {"n_goat_cases": len(overlapping), "n_africa_cases": int(ovdf.africa_case.nunique()),
                                "by_match_type": ovdf.match.value_counts().to_dict(),
                                "method": "SHA256 of canonical-orientation float32 voxel data (T1c, FLAIR, seg) + content signature"},
        "africa_cases_audited": int(len(af)),
        "split": {"seed": SPLIT_SEED, "val_fraction": VAL_FRACTION, "unit": "patient (case)",
                  "counts": split.split.value_counts().to_dict(),
                  "excluded_from_split": int((~g.eligible).sum()),
                  "note": "BraTS-Africa is the external test set; GoAT cases overlapping it are excluded from train/val."},
    }
    write_json(OUT / "goat_audit.json", audit)
    print(json.dumps({k: audit[k] for k in ("goat_cases", "goat_image_status", "goat_reference_status", "goat_label_values_union",
                                             "goat_shape", "goat_spacing", "goat_orientation", "goat_et_present", "goat_et_absent",
                                             "goat_empty_reference", "within_goat_exact_duplicates_t1c", "overlap_with_africa", "split")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
