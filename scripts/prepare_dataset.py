#!/usr/bin/env python
"""Locate / extract / verify the BraTS-TCGA-LGG dataset and build the manifest + QC summary.

Supported acquisition routes (in order of preference):

1. Official TCIA archive (manual browser/Aspera download, see --help-download):
       python scripts/prepare_dataset.py --zip /path/to/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations.zip
2. Already-extracted data anywhere under --dataset-dir (nested folders are fine):
       python scripts/prepare_dataset.py
3. Fallback when TCIA is unreachable: CC BY 3.0 redistribution of the same files on
   Hugging Face (MedOtter/BraTS-TCGA, LGG subset), pinned revision + SHA256 verified:
       python scripts/prepare_dataset.py --from-hf-mirror

The original files are never modified.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.dataset_validation import build_manifest, qc_summary  # noqa: E402
from neuroguard.model_registry import sha256_file  # noqa: E402
from neuroguard.pipeline import DATASET_SOURCE_PATH, write_json  # noqa: E402

HF_MIRROR_REPO = "MedOtter/BraTS-TCGA"
HF_MIRROR_REVISION = "adbd2a9ec15b665e2bb0105fcc08d25aa9069aae"
HF_MIRROR_PATTERNS = ["dataset/lgg/**", "TCGA_LGG_radiomicFeatures.csv", "README.md"]

DOWNLOAD_INSTRUCTIONS = f"""
BraTS-TCGA-LGG must be downloaded manually from TCIA (no direct HTTP URL is published):

  1. Open {config.DATASET_URL} in a browser.
  2. In the "Data Access" table, download the processed training data
     ("Processed images with segmentations ... Training set", NIfTI, ZIP, ~536 MB).
     TCIA currently delivers this through IBM Aspera Connect (install the browser plug-in
     when prompted). Accept the data usage policy (CC BY 3.0, cite DOI {config.DATASET_DOI}).
  3. Copy the ZIP to this machine, e.g.  data/raw/  , then run:
        python scripts/prepare_dataset.py --zip data/raw/<downloaded>.zip
  4. If TCIA cannot be reached from this network, use --from-hf-mirror (same files,
     third-party CC BY 3.0 redistribution, SHA256-verified against the pinned revision).
"""


def safe_extract(zip_path: Path, dest: Path) -> int:
    """Extract a ZIP refusing absolute paths, '..' traversal and symlinks."""
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"corrupted member in archive: {bad}")
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path in archive: {name}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError(f"symlink in archive refused: {name}")
            target = (dest / name).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"path escapes destination: {name}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                continue  # already extracted
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    # nested zips (TCIA archives sometimes contain per-cohort zips)
    for inner in list(dest.rglob("*.zip")):
        sub = inner.with_suffix("")
        if not sub.exists():
            n += safe_extract(inner, sub)
    return n


def download_hf_mirror(dataset_dir: Path) -> dict:
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, snapshot_download
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_MIRROR_REPO}@{HF_MIRROR_REVISION[:10]} (LGG subset) -> {dataset_dir}")
    for attempt in range(3):
        try:
            snapshot_download(HF_MIRROR_REPO, repo_type="dataset", revision=HF_MIRROR_REVISION,
                              allow_patterns=HF_MIRROR_PATTERNS, local_dir=str(dataset_dir), max_workers=4)
            break
        except Exception as exc:  # transient network errors
            print(f"  attempt {attempt + 1} failed: {exc}")
            if attempt == 2:
                raise
    return verify_hf_mirror(dataset_dir)


def verify_hf_mirror(dataset_dir: Path) -> dict:
    """Compare SHA256 of every local LGG file with the LFS SHA256 at the pinned revision."""
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(HF_MIRROR_REPO, revision=HF_MIRROR_REVISION, files_metadata=True)
    expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.startswith("dataset/lgg/") and s.lfs}
    bad, missing = [], []
    for rel, sha in sorted(expected.items()):
        p = dataset_dir / rel
        if not p.exists():
            missing.append(rel)
        elif sha256_file(p) != sha:
            bad.append(rel)
    print(f"SHA256 verification: {len(expected) - len(bad) - len(missing)}/{len(expected)} OK, {len(bad)} mismatched, {len(missing)} missing")
    return {"files_expected": len(expected), "sha256_mismatch": bad, "missing": missing, "verified": not bad and not missing}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, default=config.DATASET_DIR, help="dataset root (searched recursively)")
    ap.add_argument("--zip", type=Path, help="TCIA ZIP archive to extract into --dataset-dir")
    ap.add_argument("--from-hf-mirror", action="store_true", help="download the CC BY 3.0 HF redistribution (fallback)")
    ap.add_argument("--verify-mirror", action="store_true", help="re-verify SHA256 of an existing HF-mirror download")
    ap.add_argument("--help-download", action="store_true", help="print manual TCIA download instructions")
    args = ap.parse_args()

    if args.help_download:
        print(DOWNLOAD_INSTRUCTIONS)
        return 0
    ds = args.dataset_dir.resolve()
    source = json.loads(DATASET_SOURCE_PATH.read_text()) if DATASET_SOURCE_PATH.exists() else {}

    if args.zip:
        if not args.zip.is_file():
            print(f"ZIP not found: {args.zip}")
            return 2
        print(f"Extracting {args.zip} -> {ds}")
        n = safe_extract(args.zip, ds)
        source = {"source": "TCIA official archive (manual download)", "archive": str(args.zip.resolve()),
                  "archive_sha256": sha256_file(args.zip), "extracted_files": n}
    elif args.from_hf_mirror or args.verify_mirror:
        ver = download_hf_mirror(ds) if args.from_hf_mirror else verify_hf_mirror(ds)
        source = {"source": f"Hugging Face redistribution {HF_MIRROR_REPO} (CC BY 3.0) - TCIA unreachable from this host",
                  "repository": f"https://huggingface.co/datasets/{HF_MIRROR_REPO}", "revision": HF_MIRROR_REVISION,
                  "subset": "dataset/lgg (BraTS-TCGA-LGG)", "sha256_verification": ver,
                  "note": "Third-party mirror of the TCIA BraTS-TCGA-LGG NIfTI release; file-level SHA256 verified against the "
                          "pinned mirror revision, not against the TCIA archive itself."}
        if not ver["verified"]:
            print("ERROR: mirror verification failed")
            write_json(DATASET_SOURCE_PATH, source)
            return 3

    if not ds.exists() or not any(ds.rglob("*.nii*")):
        print(f"No NIfTI data found under {ds}.")
        print(DOWNLOAD_INSTRUCTIONS)
        return 1

    if not source:
        source = {"source": "pre-existing local copy (origin not recorded)", "path": str(ds)}
    source["prepared_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    source["dataset_dir"] = str(ds)
    config.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    write_json(DATASET_SOURCE_PATH, source)

    print(f"Scanning {ds} ...")
    df, validations = build_manifest(ds)
    if df.empty:
        print("No cases discovered (file naming not recognised).")
        return 1
    df.to_csv(config.MANIFEST_PATH, index=False)
    summary = qc_summary(df, validations)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.DATASET_QC_SUMMARY_PATH, index=False)
    write_json(config.MANIFEST_DIR / "dataset_validation_details.json", [v.to_dict() for v in validations])
    print(f"Manifest: {config.MANIFEST_PATH} ({len(df)} cases)")
    print(f"QC summary: {config.DATASET_QC_SUMMARY_PATH}")
    print(summary.to_string(index=False))
    bad = df[df.validation_status != "VALID"]
    if len(bad):
        print("\nCases with warnings/errors:")
        for _, r in bad.iterrows():
            print(f"  {r.case_id}: {r.validation_status} - {r.validation_message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
