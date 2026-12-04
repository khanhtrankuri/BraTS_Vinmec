#!/usr/bin/env python
"""Run the complete, reproducible NeuroGuard evaluation suite end to end.

    python scripts/run_evaluation_suite.py                       # everything (~1 h on RTX 4090)
    python scripts/run_evaluation_suite.py --skip stress benchmark
    python scripts/run_evaluation_suite.py --name-mapping name_mapping.csv

Steps (each logged to outputs/evaluation_suite/logs/<step>.log):
  audit -> batch (fresh GPU inference, all cases) -> evaluation (+bootstrap CIs) -> overlap
  -> stress (QC stress test) -> benchmark (cold/warm) -> external (Raidionics status + self-test)
  -> tests (pytest, junit xml) -> report (Vietnamese)
A failing step is recorded and the suite continues; the manifest lists every step's exit code.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from neuroguard import config  # noqa: E402

PY = sys.executable


def _shown(cmd):
    """Command as logged: interpreter shown as 'python', no absolute machine paths."""
    return ["python" if c == PY else config.relativize_text(str(c)) for c in cmd]


def steps(args) -> list[tuple[str, list[str]]]:
    s = [("audit", [PY, "scripts/audit_pipeline.py"] + (["--offline"] if args.offline else [])),
         ("batch", [PY, "scripts/run_batch_inference.py"] + ([] if args.reuse_predictions else ["--force"])),
         ("evaluation", [PY, "scripts/evaluate_dataset.py"]),
         ("overlap", [PY, "scripts/verify_training_overlap.py"] + (["--name-mapping", str(args.name_mapping)] if args.name_mapping else [])),
         ("stress", [PY, "scripts/qc_stress_test.py", "--n-fault-cases", str(args.n_fault_cases),
                     "--n-degradation-cases", str(args.n_degradation_cases)]),
         ("benchmark", [PY, "scripts/benchmark_suite.py", "--cold-runs", str(args.cold_runs)]),
         ("external", [PY, "scripts/compare_external.py", "status"]),
         ("external_selftest", [PY, "scripts/compare_external.py", "selftest"]),
         ("tests", [PY, "-m", "pytest", "-q", "--junitxml", str(config.SUITE_OUTPUT_DIR / "tests" / "pytest_junit.xml")]),
         ("report", [PY, "scripts/build_evaluation_report.py"])]
    return [x for x in s if x[0] not in set(args.skip or [])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip", nargs="*", help="step names to skip")
    ap.add_argument("--reuse-predictions", action="store_true", help="do not force re-inference in the batch step")
    ap.add_argument("--name-mapping", type=Path)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--n-fault-cases", type=int, default=10)
    ap.add_argument("--n-degradation-cases", type=int, default=20)
    ap.add_argument("--cold-runs", type=int, default=3)
    args = ap.parse_args()
    logs = config.SUITE_OUTPUT_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (config.SUITE_OUTPUT_DIR / "tests").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "steps": []}
    for name, cmd in steps(args):
        t0 = time.perf_counter()
        print(f"==> {name}: {' '.join(_shown(cmd))}", flush=True)
        with open(logs / f"{name}.log", "w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        dt = time.perf_counter() - t0
        manifest["steps"].append({"step": name, "command": " ".join(_shown(cmd)), "exit_code": rc, "runtime_s": round(dt, 1),
                                  "log": str(logs / f"{name}.log")})
        print(f"    exit {rc} in {dt:.0f}s", flush=True)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    mpath = config.SUITE_OUTPUT_DIR / "suite_manifest.json"
    # merge with earlier runs: latest record per step wins, earlier records kept under "history"
    prev = json.loads(mpath.read_text()) if mpath.exists() else {"steps": []}
    latest = {s["step"]: dict(s, run_started_utc=prev.get("started_utc")) for s in prev.get("steps", [])}
    history = prev.get("history", [])
    for s in manifest["steps"]:
        if s["step"] in latest:
            history.append(latest[s["step"]])
        latest[s["step"]] = dict(s, run_started_utc=manifest["started_utc"])
    order = [n for n, _ in steps(argparse.Namespace(**{**vars(args), "skip": []}))]
    merged = {"updated_utc": manifest["finished_utc"], "started_utc": manifest["started_utc"],
              "steps": sorted(latest.values(), key=lambda s: order.index(s["step"]) if s["step"] in order else 99), "history": history}
    mpath.write_text(json.dumps(merged, indent=2))
    bad = [s["step"] for s in manifest["steps"] if s["exit_code"] != 0]
    print("failed steps: " + (", ".join(bad) if bad else "none"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
