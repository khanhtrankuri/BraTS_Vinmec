#!/usr/bin/env python
"""Technical QC stress test on copies of real BraTS-TCGA-LGG cases.

    python scripts/qc_stress_test.py --tag qc-v1                       # full run
    python scripts/qc_stress_test.py --tag smoke --n-fault-cases 1 --n-degradation-cases 1
    python scripts/qc_stress_test.py --analyze-only --tag qc-v1

Steps:

1. Apply technical faults, mask faults, controls and graded degradations to scratch copies.
   The source dataset is never modified.
2. Run each copy through the production validation, inference and QC path.
3. Write ``stress_runs.csv`` and ``stress_summary.json`` to ``outputs/evaluation_suite/stress/<tag>/``.

The analysis keeps two questions apart:

(a) Deterministic technical QC: does each fault with a known correct answer get detected,
    and how often does clean data raise a false alarm?
(b) Prediction-error detection: does the output QC flag segmentations that are actually poor?
    A poor segmentation is pre-specified as WT Dice < 0.80 against the original reference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import discover_cases  # noqa: E402
from neuroguard.pipeline import environment_info, write_json  # noqa: E402
from neuroguard.quality_control import QC_VERSION  # noqa: E402
from neuroguard.stats import auroc, detection_metrics, proportion  # noqa: E402
from neuroguard.stress import perturbation_catalog, run_perturbation, select_cases  # noqa: E402

FAULT_KINDS = ("technical_fault", "mask_fault")
DEG_KINDS = ("degradation", "control")


def clean_baseline(cases_dir: Path) -> pd.DataFrame:
    """QC + Dice of the unmodified batch-inference outputs (all cases)."""
    rows = []
    for d in sorted(Path(cases_dir).iterdir()):
        q, e = d / "qc.json", d / "evaluation.json"
        if not q.exists():
            continue
        qc = json.loads(q.read_text())
        ev = json.loads(e.read_text()) if e.exists() else {}
        row = {"case_id": d.name, "perturbation": "none (batch output)", "kind": "clean", "family": "clean",
               "input_qc": qc["input_status"], "output_qc": qc["output_status"], "overall_qc": qc["overall_status"],
               "output_flags": ";".join(f"{c['name']}:{c['status']}" for c in qc["checks"] if c["category"] != "input" and c["status"] != "PASS"),
               "input_flags": ";".join(f"{c['name']}:{c['status']}" for c in qc["checks"] if c["category"] == "input" and c["status"] != "PASS")}
        if ev.get("performed"):
            for r in config.REGIONS:
                row[f"{r}_dice"] = ev["metrics"][r]["dice"]
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(runs: pd.DataFrame, clean: pd.DataFrame) -> dict:
    fd = config.FAILURE_DEFINITION
    out = {"qc_version": sorted(runs["qc_version"].dropna().unique().tolist()) if "qc_version" in runs else [],
           "failure_definition": f"{fd['region']} Dice < {fd['dice_below']} vs original reference (pre-specified)",
           "n_runs": int(len(runs))}
    # ---- (a) deterministic technical QC --------------------------------------------
    faults = runs[runs["kind"].isin(FAULT_KINDS)]
    per = []
    for pid, g in faults.groupby("perturbation", sort=False):
        scored_here = g["expected"].iloc[0] != "NONE"
        det = g["detected"].map(lambda x: str(x).lower() == "true") if scored_here else pd.Series(False, index=g.index)
        crashed = g["outcome"].astype(str).str.startswith("crashed")
        per.append({"perturbation": pid, "kind": g["kind"].iloc[0], "family": g["family"].iloc[0], "expected": g["expected"].iloc[0],
                    "n": int(len(g)), "scored": scored_here, "detected": int(det.sum()) if scored_here else None,
                    "detection": proportion(int(det.sum()), len(g)) if scored_here else None,
                    "crashed": int(crashed.sum()),
                    "silent_pass": int(((g["outcome"] == "passed") & ~det).sum()),
                    "outcomes": g["outcome"].value_counts().to_dict(),
                    "label_outcomes": g["label_outcome"].value_counts().to_dict() if "label_outcome" in g else {},
                    "typical_flags": (g["input_flags"].fillna("") + ";" + g.get("output_flags", pd.Series("", index=g.index)).fillna("")).str.strip(";").mode().iloc[0]
                    if len(g) else ""})
    out["technical_faults"] = per
    scored = faults[faults["expected"].isin(["FAIL", "REVIEW", "EXCLUDE_REFERENCE", "WARN_REFERENCE"])]
    k = int(scored["detected"].map(lambda x: str(x).lower() == "true").sum())
    out["technical_detection_overall"] = proportion(k, len(scored))
    out["fault_types_fully_detected"] = sum(1 for p in per if p["scored"] and p["detected"] == p["n"])
    out["fault_types_scored"] = sum(1 for p in per if p["expected"] != "NONE")
    # false alarms on clean / control data
    fa = {}
    if len(clean):
        fa["clean_input_qc_non_pass"] = proportion(int((clean["input_qc"] != "PASS").sum()), len(clean))
        fa["clean_overall_qc_non_pass"] = proportion(int((clean["overall_qc"] != "PASS").sum()), len(clean))
        fa["clean_output_flags"] = clean.loc[clean["overall_qc"] != "PASS", ["case_id", "output_flags", "input_flags"]].to_dict("records")
    ctrl = runs[runs["kind"] == "control"]
    if len(ctrl):
        fa["control_input_qc_non_pass"] = proportion(int((ctrl["input_qc"] != "PASS").sum()), len(ctrl))
        fa["control_overall_qc_non_pass"] = proportion(int((ctrl["overall_qc"] != "PASS").sum()), len(ctrl))
    out["false_alarms"] = fa
    # determinism / invariance controls vs clean batch output
    inv = []
    if len(ctrl) and len(clean):
        base = clean.set_index("case_id")
        for _, r in ctrl.iterrows():
            if r["case_id"] in base.index and pd.notna(r.get("WT_dice")):
                inv.append({"perturbation": r["perturbation"], "case_id": r["case_id"],
                            **{f"{rg}_dice_diff": float(r[f"{rg}_dice"] - base.loc[r["case_id"], f"{rg}_dice"])
                               if pd.notna(r.get(f"{rg}_dice")) and pd.notna(base.loc[r["case_id"], f"{rg}_dice"]) else None
                               for rg in config.REGIONS}})
    out["control_invariance"] = {
        "n": len(inv),
        "max_abs_dice_diff": {rg: (max((abs(x[f"{rg}_dice_diff"]) for x in inv if x[f"{rg}_dice_diff"] is not None), default=None))
                              for rg in config.REGIONS},
        "by_perturbation": pd.DataFrame(inv).groupby("perturbation")[[f"{rg}_dice_diff" for rg in config.REGIONS]]
        .agg(lambda s: float(np.nanmax(np.abs(s.astype(float)))) if s.notna().any() else None).to_dict("index") if inv else {}}
    # ---- (b) prediction-error detection ---------------------------------------------
    col = f"{fd['region']}_dice"
    deg = runs[runs["kind"].isin(DEG_KINDS) & runs[col].notna()].copy()
    deg["source"] = "stress"
    cl = clean[clean[col].notna()].copy()
    cl["source"] = "clean"
    pool = pd.concat([cl, deg], ignore_index=True)
    pool["poor"] = pool[col] < fd["dice_below"]
    res = {}
    for name, sub in (("clean_cases_only", pool[pool["source"] == "clean"]), ("degraded_and_control_runs", pool[pool["source"] == "stress"]),
                      ("pooled", pool)):
        flag_out = sub["output_qc"].isin(["REVIEW", "FAIL"])
        flag_any = sub["overall_qc"].isin(["REVIEW", "FAIL"])
        res[name] = {"n": int(len(sub)), "n_poor": int(sub["poor"].sum()),
                     "output_qc_flag": detection_metrics(flag_out, sub["poor"]),
                     "any_qc_flag": detection_metrics(flag_any, sub["poor"]),
                     "silent_failures": int((sub["poor"] & ~flag_any).sum())}
    out["prediction_error_detection"] = res
    # per-degradation effect sizes (paired with clean Dice of the same case)
    base = clean.set_index("case_id")
    eff = []
    for pid, g in runs[runs["kind"].isin(DEG_KINDS)].groupby("perturbation", sort=False):
        rec = {"perturbation": pid, "family": g["family"].iloc[0], "severity": g["severity"].iloc[0],
               "severity_label": g["severity_label"].iloc[0] if "severity_label" in g else "", "n": int(len(g)),
               "input_qc_flag_rate": float(g["input_qc"].isin(["REVIEW", "FAIL"]).mean()),
               "output_qc_flag_rate": float(g["output_qc"].isin(["REVIEW", "FAIL"]).mean()) if "output_qc" in g else None,
               "poor_rate": float((g[col] < fd["dice_below"]).mean())}
        for rg in config.REGIONS:
            d = g.set_index("case_id")[f"{rg}_dice"].astype(float)
            b = base.reindex(d.index)[f"{rg}_dice"].astype(float)
            rec[f"{rg}_dice_median"] = float(np.nanmedian(d)) if d.notna().any() else None
            delta = (d - b).dropna()
            rec[f"{rg}_delta_dice_median"] = float(delta.median()) if len(delta) else None
            rec[f"{rg}_delta_dice_min"] = float(delta.min()) if len(delta) else None
        eff.append(rec)
    out["degradation_effects"] = eff
    # continuous signal check: does predicted WT volume deviation or flags rank poor cases? (AUROC of #flags)
    pool["n_output_flags"] = pool["output_flags"].fillna("").apply(lambda s: len([x for x in s.split(";") if x]))
    out["auroc_n_output_flags_vs_poor"] = auroc(pool["n_output_flags"], pool["poor"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=f"qc-v{QC_VERSION}")
    ap.add_argument("--n-fault-cases", type=int, default=10)
    ap.add_argument("--n-degradation-cases", type=int, default=20)
    ap.add_argument("--only", nargs="*", help="perturbation ids to run (default: all)")
    ap.add_argument("--kinds", nargs="*", default=None, help="restrict to kinds (technical_fault mask_fault control degradation)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--keep-workdirs", action="store_true")
    args = ap.parse_args()
    out = config.SUITE_OUTPUT_DIR / "stress" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "stress_runs.csv"
    if not args.analyze_only:
        from neuroguard.inference import InferenceSettings
        from neuroguard.model import load_model
        cases = [c for c in discover_cases(config.DATASET_DIR) if c.modalities_complete and c.preferred_label()[0]]
        fault_cases = select_cases(cases, args.n_fault_cases)
        deg_cases = select_cases(cases, args.n_degradation_cases)
        cat = perturbation_catalog()
        if args.only:
            cat = [p for p in cat if p.id in set(args.only)]
        if args.kinds:
            cat = [p for p in cat if p.kind in set(args.kinds)]
        model = load_model(config.MODEL_BUNDLE_DIR, device=args.device)
        settings = InferenceSettings.from_bundle(config.MODEL_BUNDLE_DIR)
        work = out / "_work"
        jobs = [(c, p) for p in cat for c in (fault_cases if p.kind in FAULT_KINDS else deg_cases)]
        print(f"{len(jobs)} runs: {len(cat)} perturbations; {len(fault_cases)} fault cases, {len(deg_cases)} degradation cases")
        rows, t0 = [], time.perf_counter()
        for i, (c, p) in enumerate(jobs, 1):
            seed = config.SEED * 1000003 + i  # deterministic per job
            r = run_perturbation(c, p, model, work, seed=seed,
                                 settings=settings, keep=args.keep_workdirs)
            rows.append(r)
            print(f"[{i}/{len(jobs)}] {c.case_id} {p.id}: {r.get('outcome')} (detected={r.get('detected')}, "
                  f"WT Dice={r.get('WT_dice', float('nan')):.3f}) {r['runtime_s']:.1f}s", flush=True)
            if i % 20 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(runs_csv, index=False)
        try:
            work.rmdir()
        except OSError:
            pass
        meta = {"tag": args.tag, "qc_version": QC_VERSION, "fault_cases": [c.case_id for c in fault_cases],
                "degradation_cases": [c.case_id for c in deg_cases], "n_runs": len(rows),
                "runtime_s": round(time.perf_counter() - t0, 1), "environment": environment_info(),
                "catalog": [{"id": p.id, "kind": p.kind, "family": p.family, "description": p.description,
                             "expected": p.expected, "severity": p.severity} for p in cat],
                "note": "Synthetic perturbations of real cases for software testing only; not patient data."}
        write_json(out / "stress_meta.json", meta)
    runs = pd.read_csv(runs_csv)
    clean = clean_baseline(config.CASES_OUTPUT_DIR)
    clean.to_csv(out / "clean_baseline.csv", index=False)
    summary = analyze(runs, clean)
    meta_p = out / "stress_meta.json"
    if meta_p.exists():
        summary["meta"] = {k: v for k, v in json.loads(meta_p.read_text()).items() if k != "environment"}
    write_json(out / "stress_summary.json", summary)
    print(json.dumps({"technical_detection_overall": summary["technical_detection_overall"],
                      "fault_types_fully_detected": f"{summary['fault_types_fully_detected']}/{summary['fault_types_scored']}",
                      "false_alarms": {k: v for k, v in summary["false_alarms"].items() if k != "clean_output_flags"},
                      "prediction_error_detection_pooled": {k: summary["prediction_error_detection"]["pooled"][k]
                                                            for k in ("n", "n_poor", "silent_failures")}}, indent=1, default=str))
    for p in summary["technical_faults"]:
        print(f"  {p['perturbation']:<22} expected {p['expected']:<17} detected {p['detected'] if p['scored'] else 'n/a'}/{p['n']}  "
              f"outcomes {p['outcomes']} labels {p['label_outcomes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
