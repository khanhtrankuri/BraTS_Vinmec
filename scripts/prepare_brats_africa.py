#!/usr/bin/env python
"""Locate / extract / audit BraTS-Africa and write the dataset, cohort and split manifests.

Acquisition routes:

1. Official TCIA package "Radiology Images and Segmentations - BraTS 2023 Challenge"
   (~1.6 GB ZIP, IBM Aspera; see --help-download). Put the ZIP under data/raw/BraTS-Africa/archive/:
       python scripts/prepare_brats_africa.py --archive "data/raw/BraTS-Africa/archive/PKG - BraTS-Africa.zip"
2. Already-extracted files anywhere under --dataset-dir (searched recursively).
3. TCIA unreachable (as on this host): pinned third-party HF upload of the same package
   (used with the data owner's approval). It is SHA256-checked and documented as unofficial:
       python scripts/prepare_brats_africa.py --from-hf-mirror

Optional: --metadata-file <TCIA "Scanner and Diagnosis Information" csv/xlsx>.

The raw archive and the extracted images/masks are never modified.

Outputs (default outputs/brats_africa_eval/manifests/):
  dataset_manifest.csv, cohort_manifest.csv, split_manifest.csv, dataset_audit.json,
  source_file_sha256.csv, dataset_source.json, challenge_release_crosscheck.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402
from prepare_dataset import safe_extract  # noqa: E402  (path-traversal / symlink safe ZIP extraction)

DEFAULT_ROOT = ROOT / "data" / "raw" / "BraTS-Africa"
DEFAULT_OUT = ROOT / "outputs" / "brats_africa_eval"
SPLIT_SEED = 20261205

HELP_DOWNLOAD = f"""
BraTS-Africa must be downloaded from TCIA. There is no direct HTTP URL; the package is delivered with IBM Aspera.

  1. Open {ba.DATASET_URL} (DOI https://doi.org/{ba.DATASET_DOI}).
  2. Under "Data Access" download:
       a) "Radiology Images and Segmentations - BraTS 2023 Challenge" (NIfTI, ~1.6 GB).
          The Aspera download produces "PKG - BraTS-Africa.zip" or an extracted "PKG - BraTS-Africa/" folder.
       b) "Scanner and Diagnosis Information" (spreadsheet, ~17 KB).
     Accept TCIA's data usage policy ({ba.DATASET_LICENSE}). Some TCIA data now requires logging in to TCIA.
  3. Copy them to this machine:
       data/raw/BraTS-Africa/archive/PKG - BraTS-Africa.zip      (or extracted folder under data/raw/BraTS-Africa/)
       data/raw/BraTS-Africa/metadata/<scanner_and_diagnosis>.xlsx|csv
  4. Run:
       python scripts/prepare_brats_africa.py --metadata-file data/raw/BraTS-Africa/metadata/<file>
"""


def rel(p) -> str:
    if p is None:
        return ""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def find_archives(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.zip") if p.is_file() and "africa" in p.name.lower() and ".cache" not in p.parts)


def find_metadata(root: Path) -> Path | None:
    md = root / "metadata"
    if md.is_dir():
        c = sorted(p for p in md.iterdir() if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
        if c:
            return c[0]
    return None


def download_mirror(dest_dir: Path) -> Path:
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download
    dest_dir.mkdir(parents=True, exist_ok=True)
    m = ba.MIRROR
    print(f"Downloading {m['repo_id']}@{m['revision'][:10]} '{m['filename']}' -> {dest_dir}")
    return Path(hf_hub_download(m["repo_id"], m["filename"], repo_type="dataset", revision=m["revision"], local_dir=str(dest_dir)))


def challenge_crosscheck(cases: list[ba.AfricaCase], online: bool) -> dict:
    """Compare the package with an independent redistribution of the official BraTS 2023 SSA *training* release.

    Purpose: (a) a byte-level check of the package against an independent source, and (b) recovering the
    documented challenge-training membership, used to define the future fine-tuning pool. Membership comes
    from the release folder name plus byte-identical files; nothing is inferred from the case IDs.
    """
    info = dict(ba.CHALLENGE_TRAINING_MIRROR, performed=False)
    if not online:
        info["reason"] = "skipped (--offline)"
        return info
    try:
        from huggingface_hub import HfApi
        sib = HfApi().dataset_info(info["repo_id"], revision=info["revision"], files_metadata=True).siblings
    except Exception as exc:
        info["reason"] = f"could not query {info['repo_id']}: {type(exc).__name__}: {exc}"
        return info
    remote = {}
    for f in sib:
        parts = f.rfilename.split("/")
        if len(parts) == 3 and parts[0] == info["release_folder"] and f.lfs is not None:
            remote[parts[2]] = (parts[1], f.lfs.sha256)
    local = {}
    for c in cases:
        for p in list(c.files.modalities.values()) + list(c.files.labels.values()):
            local[p.name] = (c.case_id, p)
    matched, mismatched, missing_local = [], [], []
    for name, (cid, sha) in sorted(remote.items()):
        if name not in local:
            missing_local.append(name)
            continue
        (matched if ba.sha256_file(local[name][1]) == sha else mismatched).append(name)
    train_ids = sorted({remote[n][0] for n in remote})
    fully_identical = sorted(cid for cid in train_ids
                             if all(n in matched for n, (c2, _) in remote.items() if c2 == cid))
    info.update(performed=True, remote_files=len(remote), remote_cases=len(train_ids), files_byte_identical=len(matched),
                files_mismatched=mismatched, remote_files_missing_locally=missing_local,
                training_release_case_ids=train_ids, training_cases_all_files_identical=fully_identical)
    return info


def make_split(cohort_df: pd.DataFrame, xcheck: dict) -> tuple[pd.DataFrame, dict]:
    """Patient-level partition, defined BEFORE any evaluation outcome is inspected.

    Rule (pre-specified):
      * presumed_glioma cases that are in the official BraTS 2023 SSA challenge training release ->
        future_finetune_pool (labels were public in 2023).
      * every other presumed_glioma case (challenge validation/test cases, labels released later via TCIA) ->
        reserved_holdout_test (untouched for a future fine-tuned-vs-baseline comparison).
      * other_cns_neoplasm / unknown -> exploratory_out_of_scope (not part of the glioma split).
    If the challenge membership cannot be recovered, use a seeded random 60/40 split of the glioma cases.
    """
    df = cohort_df[["case_id", "cohort"]].copy()
    train = set(xcheck.get("training_cases_all_files_identical") or [])
    rule = "official BraTS 2023 SSA challenge training release membership (byte-identical files)"
    if not xcheck.get("performed") or not train:
        rng = np.random.default_rng(SPLIT_SEED)
        g = sorted(df.loc[df.cohort == ba.GLIOMA, "case_id"])
        perm = rng.permutation(len(g))
        train = {g[i] for i in perm[: int(round(0.6 * len(g)))]}
        rule = f"seeded random 60/40 split of glioma cases (seed {SPLIT_SEED}); challenge membership unavailable"
    df["in_brats2023_ssa_challenge_training_release"] = df.case_id.isin(set(xcheck.get("training_release_case_ids") or []))

    def part(r):
        if r.cohort != ba.GLIOMA:
            return "exploratory_out_of_scope"
        return "future_finetune_pool" if r.case_id in train else "reserved_holdout_test"
    df["split"] = df.apply(part, axis=1)
    meta = {"rule": rule, "seed": SPLIT_SEED, "defined_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "defined_before_evaluation": True, "counts": df.split.value_counts().to_dict(),
            "holdout_note": ("The zero-shot baseline is evaluated ONCE on all cases, including reserved_holdout_test. "
                             "Its per-case results on reserved_holdout_test must not be used for later architecture, "
                             "checkpoint, threshold or hyperparameter selection.")}
    return df, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT, help="BraTS-Africa root (archive/, extracted/, metadata/)")
    ap.add_argument("--archive", type=Path, help="local ZIP to extract (default: search dataset root)")
    ap.add_argument("--from-hf-mirror", action="store_true", help="download the pinned unofficial mirror ZIP (TCIA unreachable)")
    ap.add_argument("--metadata-file", type=Path, help="TCIA 'Scanner and Diagnosis Information' csv/xlsx")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--offline", action="store_true", help="skip the online challenge-release cross-check")
    ap.add_argument("--help-download", action="store_true")
    args = ap.parse_args()
    if args.help_download:
        print(HELP_DOWNLOAD)
        return 0
    root = args.dataset_root.resolve()
    mdir = args.output_dir / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    extracted = root / "extracted"
    source: dict = {"dataset": ba.DATASET_NAME, "doi": ba.DATASET_DOI, "official_url": ba.DATASET_URL,
                    "paper_doi": ba.DATASET_PAPER_DOI, "license": ba.DATASET_LICENSE, "citation": ba.DATASET_CITATION,
                    "description_from_datacite": ba.DATASET_DESCRIPTION}

    # 1. locate / acquire archive
    if args.from_hf_mirror and not find_archives(root):
        download_mirror(root / "archive")
    archives = [args.archive.resolve()] if args.archive else find_archives(root)
    archive_info = []
    for a in archives:
        print(f"Archive: {a}  -> hashing")
        digest = ba.sha256_file(a)
        known = digest == ba.MIRROR["sha256"]
        archive_info.append({"path": rel(a), "size_bytes": a.stat().st_size, "sha256": digest,
                             "matches_pinned_mirror_sha256": known})
        print(f"  sha256 {digest} ({'matches pinned mirror' if known else 'unknown archive - treated as user-supplied'})")
        n = safe_extract(a, extracted)
        print(f"  extracted {n} new files -> {rel(extracted)}")
    if any(x["matches_pinned_mirror_sha256"] for x in archive_info):
        source.update({"acquisition": "unofficial Hugging Face upload of the TCIA package (TCIA unreachable from this host; "
                                      "used with the data owner's approval)", "mirror": ba.MIRROR,
                       "verification": "archive SHA256 equals the pinned upload and a second independent upload; "
                                       "NOT byte-compared with a TCIA download"})
    elif archive_info:
        source["acquisition"] = "user-supplied archive"
    else:
        source["acquisition"] = "pre-extracted files found under dataset root"
    source["archives"] = archive_info

    # 2. discovery
    search_root = extracted if extracted.exists() else root
    cases = ba.discover_africa_cases(search_root)
    if not cases:
        print(f"No BraTS-2023-style cases found under {search_root}.\n{HELP_DOWNLOAD}")
        write_json(mdir / "dataset_source.json", {**source, "status": "BLOCKED: no data found"})
        return 2
    print(f"Discovered {len(cases)} case folders")

    # 3. metadata
    meta_path = args.metadata_file or find_metadata(root)
    meta_df, meta_info = ba.load_metadata(meta_path)
    print(f"Metadata: {'loaded ' + str(meta_info.get('n_rows')) + ' rows' if meta_info['loaded'] else meta_info.get('reason')}")

    # 4. validation + checksums
    rows, cohort_rows, sha_rows, audits = [], [], [], []
    for i, c in enumerate(cases, 1):
        v = ba.validate_africa_case(c)
        audits.append(v.to_dict())
        mrow = meta_df.loc[c.case_id].to_dict() if meta_df is not None and c.case_id in meta_df.index else None
        cohort, csrc, cnote = ba.assign_cohort(c.package_group, mrow)
        for key, p in sorted(c.files.modalities.items()) + sorted(c.files.labels.items()):
            sha_rows.append({"case_id": c.case_id, "file": rel(p), "kind": key, "size_bytes": p.stat().st_size,
                             "sha256": ba.sha256_file(p)})
        eligible_inf = v.image_status != "INVALID" and c.files.modalities_complete
        eligible_eval = eligible_inf and v.ref_status == "valid"
        excl = []
        if not c.files.modalities_complete:
            excl.append("missing modalities: " + ",".join(c.files.missing_modalities))
        excl += v.errors
        if v.ref_status != "valid":
            excl.append(f"reference {v.ref_status}: {v.ref_message}")
        row = {
            "case_id": c.case_id, "case_dir": rel(c.files.directory), "package_folder": c.package_folder,
            "package_group": c.package_group, "cohort": cohort, "cohort_source": csrc,
            **{f"{suf}_path": rel(c.files.modalities.get(key)) for suf, key in ba.MODALITY_MAP.items()},
            "seg_path": rel(c.files.labels.get(ba.LABEL_KIND)),
            "shape": "x".join(map(str, v.shape)) if v.shape else "",
            "spacing_mm": "x".join(f"{z:g}" for z in v.spacing) if v.spacing else "",
            "orientation": "".join(v.axcodes) if v.axcodes else "",
            "dtype_t1c": v.dtypes.get("t1ce"), "dtype_t2f": v.dtypes.get("flair"),
            "intensity_max_t1c": v.intensity.get("t1ce", {}).get("max"),
            "intensity_max_t2f": v.intensity.get("flair", {}).get("max"),
            "modalities_complete": c.files.modalities_complete,
            "image_validation_status": v.image_status,
            "reference_status": v.ref_status, "reference_label_values": json.dumps(v.ref_label_values),
            "reference_wt_voxels": v.ref_wt_voxels, "reference_et_present": v.ref_et_present,
            "eligible_inference": eligible_inf, "eligible_metrics": eligible_eval,
            "meta_center": (mrow or {}).get("meta_center"), "meta_manufacturer": (mrow or {}).get("meta_manufacturer"),
            "meta_scanner_model": (mrow or {}).get("meta_scanner_model"),
            "meta_field_strength": (mrow or {}).get("meta_field_strength"),
            "messages": " | ".join(excl + v.warnings),
        }
        rows.append(row)
        cohort_rows.append({"case_id": c.case_id, "cohort": cohort, "cohort_source": csrc, "package_folder": c.package_folder,
                            "metadata_matched": mrow is not None, "metadata_diagnosis": (mrow or {}).get("meta_diagnosis"),
                            "note": cnote})
        if i % 20 == 0:
            print(f"  validated {i}/{len(cases)}")
    df = pd.DataFrame(rows)
    cohort_df = pd.DataFrame(cohort_rows)
    df.to_csv(mdir / "dataset_manifest.csv", index=False)
    cohort_df.to_csv(mdir / "cohort_manifest.csv", index=False)
    pd.DataFrame(sha_rows).to_csv(mdir / "source_file_sha256.csv", index=False)
    write_json(mdir / "dataset_validation_details.json", audits)

    # 5. challenge release cross-check + pre-specified split
    xcheck = challenge_crosscheck(cases, online=not args.offline)
    write_json(mdir / "challenge_release_crosscheck.json", xcheck)
    split_path = mdir / "split_manifest.csv"
    if split_path.exists():
        print(f"Split manifest already exists ({rel(split_path)}); NOT redefined (keeps the pre-specified partition).")
        split_meta = json.loads((mdir / "split_definition.json").read_text())
    else:
        split_df, split_meta = make_split(cohort_df, xcheck)
        split_df.to_csv(split_path, index=False)
        write_json(mdir / "split_definition.json", split_meta)

    # 6. audit summary
    dup_ids = sorted(df.case_id[df.case_id.duplicated()].unique().tolist())
    label_vals = sorted({int(x) for a in audits for x in (a["ref_label_values"] or [])})
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "search_root": rel(search_root), "case_folders_discovered": len(df), "unique_case_ids": int(df.case_id.nunique()),
        "duplicate_case_ids": dup_ids,
        "cohort_counts": df.cohort.value_counts().to_dict(), "cohort_source_counts": df.cohort_source.value_counts().to_dict(),
        "package_folder_counts": df.package_folder.value_counts().to_dict(),
        "modalities_complete": int(df.modalities_complete.sum()),
        "image_validation_status": df.image_validation_status.value_counts().to_dict(),
        "reference_status": df.reference_status.value_counts().to_dict(),
        "reference_label_values_union": label_vals,
        "reference_et_present": int((df.reference_et_present == True).sum()),  # noqa: E712
        "reference_et_absent": int((df.reference_et_present == False).sum()),  # noqa: E712
        "eligible_inference": int(df.eligible_inference.sum()), "eligible_metrics": int(df.eligible_metrics.sum()),
        "shape_distribution": df["shape"].value_counts().to_dict(), "spacing_distribution": df.spacing_mm.value_counts().to_dict(),
        "orientation_distribution": df.orientation.value_counts().to_dict(),
        "dtype_t1c_distribution": df.dtype_t1c.value_counts().to_dict(),
        "metadata": meta_info, "split": split_meta,
        "challenge_crosscheck": {k: v for k, v in xcheck.items() if k not in ("training_release_case_ids", "training_cases_all_files_identical")},
        "published_counts_for_reference": {"total": 146, "glioma": 95, "other_neoplasms": 51},
    }
    write_json(mdir / "dataset_audit.json", audit)
    source.update({"prepared_at_utc": audit["generated_at_utc"], "extracted_dir": rel(extracted),
                   "n_files_hashed": len(sha_rows), "metadata_file": meta_info.get("path"), "metadata_loaded": meta_info["loaded"]})
    write_json(mdir / "dataset_source.json", source)
    print(json.dumps({k: audit[k] for k in ("case_folders_discovered", "cohort_counts", "reference_status", "image_validation_status",
                                             "reference_label_values_union", "eligible_metrics", "shape_distribution",
                                             "spacing_distribution", "orientation_distribution")}, indent=1, default=str))
    print("split:", split_meta["counts"], "|", split_meta["rule"])
    print(f"Wrote manifests to {rel(mdir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
