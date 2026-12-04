#!/usr/bin/env python
"""Run pretrained inference for every valid case in the manifest (model loaded once).

    python scripts/run_batch_inference.py                 # skip cases already processed
    python scripts/run_batch_inference.py --force         # recompute everything
    python scripts/run_batch_inference.py --cases TCGA-CS-4942 TCGA-CS-4944
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import discover_cases  # noqa: E402
from neuroguard.inference import InferenceSettings  # noqa: E402
from neuroguard.model import load_model  # noqa: E402
from neuroguard.pipeline import load_case_result, run_case  # noqa: E402


def run_batch(case_ids=None, force=False, device="cuda:0", dataset_dir=config.DATASET_DIR,
              model_dir=config.MODEL_BUNDLE_DIR, out_root=config.CASES_OUTPUT_DIR, export_stl=True) -> pd.DataFrame:
    cases = discover_cases(dataset_dir)
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.case_id in wanted]
    model = None
    settings = InferenceSettings.from_bundle(model_dir)
    rows = []
    for i, case in enumerate(cases, 1):
        out = Path(out_root) / case.case_id
        if not force and load_case_result(out) is not None:
            rows.append({"case_id": case.case_id, "status": "cached", "output_dir": config.relpath(out)})
            continue
        if model is None:
            model = load_model(model_dir, device=device)
        t0 = time.perf_counter()
        try:
            rec = run_case(case, model, out, settings=settings, export_stl=export_stl)
            m = rec["inference_metrics"]
            rows.append({"case_id": case.case_id, "status": "ok", "output_dir": config.relpath(out),
                         "inference_time_s": m["inference_time_s"], "total_case_time_s": m["total_case_time_s"],
                         "peak_vram_bytes": m["peak_vram_bytes"], "qc": rec["qc"]["overall_status"]})
            print(f"[{i}/{len(cases)}] {case.case_id}: ok ({time.perf_counter() - t0:.1f}s, QC {rec['qc']['overall_status']})")
        except Exception as exc:
            rows.append({"case_id": case.case_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "output_dir": config.relpath(out)})
            print(f"[{i}/{len(cases)}] {case.case_id}: FAILED {exc}")
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", help="subset of case IDs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-stl", action="store_true")
    args = ap.parse_args()
    df = run_batch(args.cases, args.force, args.device, export_stl=not args.no_stl)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.OUTPUT_DIR / "batch_inference_log.csv", index=False)
    print(df["status"].value_counts().to_string())
    return 0 if not (df["status"] == "failed").any() else 1


if __name__ == "__main__":
    raise SystemExit(main())
