#!/usr/bin/env python
"""Prepare and score comparisons against external segmentation tools (e.g. Raidionics) on the same cases.

    python scripts/compare_external.py status                       # is Raidionics available?
    python scripts/compare_external.py stage-raidionics [--cases ...] [--model-folder DIR]
    python scripts/compare_external.py run-raidionics [--execute]   # dry run unless --execute
    python scripts/compare_external.py compare --method raidionics [--mapping configs/raidionics/region_mapping.json]
    python scripts/compare_external.py compare --method folder --name X --pred-root DIR --mapping MAP.json
    python scripts/compare_external.py selftest                     # NeuroGuard vs itself: all paired differences must be 0

Outputs go to outputs/evaluation_suite/external/<method>/. Only regions that the mapping declares
compatible are scored. All others are reported as not comparable.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.comparators import (RAIDIONICS_DEFAULT_MAPPING, FolderPredictions, RaidionicsAdapter,  # noqa: E402
                                    RegionMapping, compare_methods)
from neuroguard.data_loader import discover_cases  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402

ROOT = config.SUITE_OUTPUT_DIR / "external"
MAPPING_DEFAULT = config.PROJECT_ROOT / "configs" / "raidionics" / "region_mapping.json"


def _cases(ids):
    cases = [c for c in discover_cases(config.DATASET_DIR) if c.modalities_complete]
    return [c for c in cases if not ids or c.case_id in set(ids)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    s = sub.add_parser("stage-raidionics")
    s.add_argument("--cases", nargs="*")
    s.add_argument("--model-folder", type=Path)
    s.add_argument("--pipeline-filename", type=Path)
    r = sub.add_parser("run-raidionics")
    r.add_argument("--execute", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--method", choices=["raidionics", "folder"], required=True)
    c.add_argument("--name", default="external")
    c.add_argument("--pred-root", type=Path)
    c.add_argument("--pattern", default="")
    c.add_argument("--mapping", type=Path)
    c.add_argument("--cases", nargs="*")
    sub.add_parser("selftest")
    args = ap.parse_args()
    rd = RaidionicsAdapter()
    if args.cmd == "status":
        ok, msg = rd.available()
        status = {"raidionics_available": ok, "detail": msg, "executed_in_this_project": False,
                  "interface": "stage -> run (external) -> compare", "mapping_file": str(MAPPING_DEFAULT),
                  "mapping_verified": RegionMapping.from_json(MAPPING_DEFAULT).verified if MAPPING_DEFAULT.exists() else False}
        (ROOT / "raidionics").mkdir(parents=True, exist_ok=True)
        write_json(ROOT / "raidionics" / "status.json", status)
        print(status)
        return 0
    if args.cmd == "stage-raidionics":
        rd = RaidionicsAdapter(model_folder=args.model_folder, pipeline_filename=args.pipeline_filename)
        rows = rd.stage(_cases(args.cases), ROOT / "raidionics")
        print(f"staged {len(rows)} cases under {ROOT / 'raidionics'} (inputs are symlinks to the original files)")
        return 0
    if args.cmd == "run-raidionics":
        res = rd.run(ROOT / "raidionics", execute=args.execute)
        write_json(ROOT / "raidionics" / "run_log.json", res)
        print(f"{len(res)} commands; executed: {sum(r['executed'] for r in res)}; first: {res[0] if res else None}")
        return 0
    if args.cmd == "compare":
        if args.method == "raidionics":
            method, root = rd, ROOT / "raidionics"
            mapping = RegionMapping.from_json(args.mapping or MAPPING_DEFAULT) if (args.mapping or MAPPING_DEFAULT).exists() else RAIDIONICS_DEFAULT_MAPPING
        else:
            if not args.pred_root or not args.mapping:
                ap.error("--pred-root and --mapping are required for --method folder")
            method, root, mapping = FolderPredictions(args.name, args.pattern), args.pred_root, RegionMapping.from_json(args.mapping)
        df, summary = compare_methods(_cases(args.cases), method, root, mapping)
        out = ROOT / method.name
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "paired_per_case.csv", index=False)
        write_json(out / "comparison_summary.json", summary)
        print(f"compared {summary['n_compared']}/{summary['n_cases']} cases; regions: "
              f"{ {k: v.get('comparable') for k, v in summary['regions'].items()} }")
        return 0
    if args.cmd == "selftest":
        mapping = RegionMapping("neuroguard_selftest", {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]},
                                rationale={"all": "identity mapping of NeuroGuard's own BraTS labels"}, verified=True)
        method = FolderPredictions("neuroguard_selftest", "segmentation_pred")
        df, summary = compare_methods(_cases(None), method, config.CASES_OUTPUT_DIR, mapping)
        out = ROOT / "selftest"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "paired_per_case.csv", index=False)
        diffs = {r: summary["regions"][r]["dice"]["paired_mean_difference_neuroguard_minus_external"] for r in config.REGIONS}
        passed = all((d["estimate"] == 0.0) for d in diffs.values())
        summary["selftest_passed"] = passed
        write_json(out / "comparison_summary.json", summary)
        print(f"selftest on {summary['n_compared']} cases: paired Dice differences "
              f"{ {r: d['estimate'] for r, d in diffs.items()} } -> {'PASS' if passed else 'FAIL'}")
        return 0 if passed else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
