#!/usr/bin/env python
"""Print discovery, header, geometry and label information for one case (or list all cases).

    python scripts/inspect_data.py                 # list discovered cases
    python scripts/inspect_data.py TCGA-CS-4942    # detailed report for one case
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import discover_cases, find_case  # noqa: E402
from neuroguard.dataset_validation import validate_case  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        cases = discover_cases(config.DATASET_DIR)
        print(f"{len(cases)} cases under {config.DATASET_DIR}")
        for c in cases:
            print(f"  {c.case_id:<28} session={c.session_id:<11} modalities={'OK' if c.modalities_complete else c.missing_modalities} "
                  f"labels={sorted(c.labels)}")
        return 0
    case = find_case(config.DATASET_DIR, sys.argv[1])
    if case is None:
        print(f"case {sys.argv[1]} not found")
        return 1
    v = validate_case(case).to_dict()
    for m, p in case.modalities.items():
        print(f"{m:>6}: {p}")
    for k, p in case.labels.items():
        print(f"label {k}: {p}")
    print(json.dumps({k: v[k] for k in ("status", "shape", "voxel_spacing", "axcodes", "affine_valid", "label_type",
                                        "label_values", "label_message", "errors", "warnings")}, indent=2, default=str))
    for m, s in v["image_stats"].items():
        print(f"{m:>6}: dtype={s['dtype']} range=[{s['min']:.0f}, {s['max']:.0f}] nonzero={s['nonzero_voxels']} "
              f"mean_nz={s['mean_nonzero']:.1f} NaN={s['nan_count']} Inf={s['inf_count']} qform={s['qform_code']} sform={s['sform_code']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
