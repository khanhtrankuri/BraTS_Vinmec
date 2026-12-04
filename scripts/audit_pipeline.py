#!/usr/bin/env python
"""Audit dataset discovery, modality ordering, NIfTI affines, label ontology and model provenance.

    python scripts/audit_pipeline.py                # full audit (re-hashes all source files)
    python scripts/audit_pipeline.py --offline      # use local hash snapshot instead of HF metadata

Writes outputs/evaluation_suite/audit/{audit.json, audit_summary.csv}. Read-only on source data.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.audit import run_audit  # noqa: E402
from neuroguard.pipeline import environment_info, write_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="do not query the HF mirror metadata for reference hashes")
    ap.add_argument("--output-dir", type=Path, default=config.SUITE_OUTPUT_DIR / "audit")
    args = ap.parse_args()
    t0 = time.perf_counter()
    res = run_audit(check_remote=not args.offline)
    res["runtime_s"] = round(time.perf_counter() - t0, 1)
    res["environment"] = environment_info()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "audit.json", res)
    df = pd.DataFrame([{k: i[k] for k in ("id", "area", "title", "status", "detail")} for i in res["items"]])
    df.to_csv(args.output_dir / "audit_summary.csv", index=False)
    with pd.option_context("display.max_colwidth", 140, "display.width", 250):
        print(df[["id", "status", "title", "detail"]].to_string(index=False))
    print(f"\nOverall: {res['overall']} {res['counts']} ({res['runtime_s']} s)")
    return 1 if res["overall"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
