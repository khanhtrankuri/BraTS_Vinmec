#!/usr/bin/env python
"""Verify patient-level overlap between BraTS-TCGA-LGG cases and the model's BraTS 2018 training data.

    python scripts/verify_training_overlap.py --name-mapping /path/to/name_mapping.csv
    python scripts/verify_training_overlap.py          # no mapping: records UNVERIFIED status + blocker

``name_mapping.csv`` (columns BraTS_2018_subject_ID, TCGA_TCIA_subject_ID, Grade, ...) ships with the
BraTS 2019/2020 training data (registration required; not redistributable here). With it, this script
writes per-case membership and the reconstructed fold of the bundle's 200/42/43 split, and re-computes
Dice per fold from outputs/evaluation/per_case_metrics.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import discover_cases  # noqa: E402
from neuroguard.evaluation import LEAKAGE_WARNING  # noqa: E402
from neuroguard.overlap import load_name_mapping, overlap_table  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402
from neuroguard.stats import bootstrap_ci  # noqa: E402

ATTEMPTS = [
    "TCIA (official source): TCP connect to cancerimagingarchive.net times out from this host",
    "Hugging Face BraTS 2020 redistributions (e.g. Babai12345/BRATS-2020): archive hosted on the HF CDN (us.aws.cdn.hf.co) "
    "which presents a self-signed certificate in its chain on this network; TLS verification was NOT disabled",
    "GitHub repositories found via API search (BraTS2020 / BraTS2019 survival & segmentation repos): none contained name_mapping.csv",
    "Kaggle BraTS2020 datasets: require an authenticated Kaggle account (not available)",
    "MONAI bundle: ships prepare_datalist.py but no datalist.json, so the actual training split is not published",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name-mapping", type=Path, help="BraTS name_mapping.csv (BraTS 2019/2020 training data)")
    ap.add_argument("--output-dir", type=Path, default=config.SUITE_OUTPUT_DIR / "overlap")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    case_ids = [c.case_id for c in discover_cases(config.DATASET_DIR)]
    base = {
        "question": "Were the evaluated BraTS-TCGA-LGG patients part of the data used to train the pretrained model?",
        "collection_level_evidence": (
            "Documented: the BraTS-TCGA-LGG segmentations (Bakas et al., Sci Data 2017) were incorporated into the BraTS "
            "2017+ training data, and the model card states training on BraTS 2018 training data (285 subjects, own "
            "200/42/43 split). Overlap at collection level is therefore expected."),
        "leakage_warning": LEAKAGE_WARNING,
        "n_cases": len(case_ids),
    }
    if not args.name_mapping:
        base.update(status="UNVERIFIED", patient_level_overlap="not established (mapping file unavailable)",
                    blocker="No BraTS name_mapping.csv available in this environment", attempts=ATTEMPTS,
                    how_to_resolve="Obtain name_mapping.csv from the BraTS 2019/2020 training data and rerun with --name-mapping.",
                    consequence="All metrics must be reported as retrospective reference-label comparison, NOT independent external validation.")
        write_json(out / "overlap_status.json", base)
        print(f"Overlap status: UNVERIFIED — {base['blocker']}. Wrote {out / 'overlap_status.json'}")
        return 0
    mapping = load_name_mapping(args.name_mapping)
    df, summary = overlap_table(case_ids, mapping)
    df.to_csv(out / "overlap_per_case.csv", index=False)
    pc = config.EVAL_OUTPUT_DIR / "per_case_metrics.csv"
    by_fold = {}
    if pc.exists():
        m = pd.read_csv(pc).merge(df, on="case_id", how="left")
        for fold, g in m.groupby(m["reconstructed_bundle_fold"].fillna("not_in_brats2018")):
            by_fold[fold] = {r: bootstrap_ci(pd.to_numeric(g[f"{r}_dice"], errors="coerce").tolist(), "mean") for r in config.REGIONS}
    base.update(status="VERIFIED" if summary["n_in_brats2018_training_set"] == 0 else "OVERLAP_CONFIRMED",
                mapping_file=str(args.name_mapping), **summary, dice_by_reconstructed_fold=by_fold)
    write_json(out / "overlap_status.json", base)
    print(df["reconstructed_bundle_fold"].value_counts(dropna=False).to_string())
    print(f"{summary['n_in_brats2018_training_set']}/{len(df)} cases are BraTS 2018 training subjects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
