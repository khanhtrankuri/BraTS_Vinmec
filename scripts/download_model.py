#!/usr/bin/env python
"""Download (or verify a copied) MONAI BraTS bundle and write assets/model_registry.json.

    python scripts/download_model.py                       # download pinned revision + register
    python scripts/download_model.py --skip-download       # bundle copied manually (offline machine)

Offline machines: copy the whole ``assets/monai_bundle`` directory from a machine with
internet access, then run with --skip-download --revision <sha> to register it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.model_registry import build_registry_entry, load_registry, write_registry  # noqa: E402

DEFAULT_REVISION = "370f7f9d062745fbac445e7fe6d6616d35df04ec"  # verified on 2026-12-04
REQUIRED = ["configs/inference.json", "configs/metadata.json", "models/model.pt"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle-dir", type=Path, default=config.MODEL_BUNDLE_DIR)
    ap.add_argument("--repo-id", default=config.EXPECTED_MODEL_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="HF commit SHA to pin")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing registry with different provenance")
    args = ap.parse_args()

    if not args.skip_download:
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(args.repo_id, revision=args.revision, files_metadata=True)
        print(f"Downloading {args.repo_id}@{info.sha} -> {args.bundle_dir}")
        snapshot_download(args.repo_id, revision=info.sha, local_dir=str(args.bundle_dir))
        lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
        args.revision = info.sha
    else:
        lfs = {}
    missing = [f for f in REQUIRED if not (args.bundle_dir / f).exists()]
    if missing:
        print(f"Bundle incomplete, missing: {missing}")
        return 1
    entry = build_registry_entry(args.bundle_dir, args.repo_id, args.revision)
    if lfs.get("models/model.pt") and lfs["models/model.pt"] != entry["checkpoint_sha256"]:
        print(f"ERROR: checkpoint SHA256 {entry['checkpoint_sha256']} != HF LFS {lfs['models/model.pt']}")
        return 2
    if lfs:
        entry["checkpoint_sha256_matches_hf_lfs"] = True
    else:
        prev = load_registry()
        entry["checkpoint_sha256_matches_hf_lfs"] = bool(prev and prev.get("checkpoint_sha256") == entry["checkpoint_sha256"]) or None
    write_registry(entry, force=args.force)
    print(f"Registry: {config.MODEL_REGISTRY_PATH}")
    print(f"  model     : {entry['model_name']} v{entry['model_version']}")
    print(f"  revision  : {entry['repository_revision']}")
    print(f"  sha256    : {entry['checkpoint_sha256']}")
    print(f"  inference : {entry['inference_settings']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
