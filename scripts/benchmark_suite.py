#!/usr/bin/env python
"""Cold-start and warm per-stage benchmark of the NeuroGuard pipeline on the local GPU.

    python scripts/benchmark_suite.py                         # 3 cold processes + warm run over all cases
    python scripts/benchmark_suite.py --cold-runs 5 --warm-cases 20 --demo-repeats 20

Cold start: each run is a fresh Python process. It measures imports, CUDA context
creation, model load and the first case. Process start is timed by the parent.
Warm: one process, 2 warm-up runs that are excluded, then every selected case once
plus the demo case ``--demo-repeats`` times.

Every GPU interval is bracketed by ``torch.cuda.synchronize()``. Peak memory comes from
``torch.cuda.max_memory_allocated/reserved``. NVML is not used: it is broken on this
host because of a driver/library mismatch. The OS page cache cannot be dropped without
root, so "cold" means a cold process and GPU context, not cold disk reads.
Output goes to outputs/evaluation_suite/benchmark/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T_PROCESS_START = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STAGES = ["nifti_load_s", "preprocess_s", "h2d_inference_s", "d2h_sigmoid_s", "postprocess_s", "export_verify_s",
          "measure_qc_s", "total_case_s"]


def run_case_timed(case, model, settings, tmpdir: Path) -> dict:
    import numpy as np
    import torch
    from neuroguard import config
    from neuroguard.data_loader import load_case_images
    from neuroguard.inference import run_inference
    from neuroguard.measurements import measure_segmentation
    from neuroguard.postprocessing import binarize, channels_to_labels, nested_consistency, save_segmentation, verify_exported_segmentation
    from neuroguard.preprocessing import build_model_input
    from neuroguard.quality_control import output_checks

    t = {}
    t0 = time.perf_counter()
    vols = load_case_images(case)
    t["nifti_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    image, _ = build_model_input(vols)
    t["preprocess_s"] = time.perf_counter() - t0
    res = run_inference(model, image, settings)
    t["h2d_inference_s"], t["d2h_sigmoid_s"] = res.inference_time_s, res.transfer_time_s
    t0 = time.perf_counter()
    binary = binarize(res.probabilities)
    seg = channels_to_labels(binary)
    nested = nested_consistency(binary)
    t["postprocess_s"] = time.perf_counter() - t0
    ref = vols[config.MODEL_CHANNEL_ORDER[0]]
    t0 = time.perf_counter()
    p = save_segmentation(seg, ref.path, tmpdir / f"{case.case_id}_bench.nii.gz")
    exp = verify_exported_segmentation(p, ref.shape, ref.affine, seg)
    t["export_verify_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    brain = np.any(np.stack([v.data != 0 for v in vols.values()]), axis=0)
    meas = measure_segmentation(seg, ref.affine, brain_mask=brain)
    output_checks(seg, meas, ref.shape, exp, nested, model.provenance())
    t["measure_qc_s"] = time.perf_counter() - t0
    t["total_case_s"] = sum(t[k] for k in STAGES[:-1])
    p.unlink(missing_ok=True)
    t.update(case_id=case.case_id, precision=res.precision, fallback=res.fallback_used,
             peak_vram_allocated_MiB=res.peak_vram_bytes / 2**20 if res.peak_vram_bytes else None,
             peak_vram_reserved_MiB=res.peak_vram_reserved_bytes / 2**20 if res.peak_vram_reserved_bytes else None,
             wt_voxels=int((seg > 0).sum()))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return t


def cold_child(case_id: str, device: str, tmpdir: Path) -> dict:
    t_imp0 = time.perf_counter()
    import torch
    import monai  # noqa: F401
    from neuroguard import config
    from neuroguard.data_loader import find_case
    from neuroguard.inference import InferenceSettings
    from neuroguard.model import load_model
    t_import = time.perf_counter() - t_imp0
    t0 = time.perf_counter()
    torch.cuda.init()
    torch.zeros(1, device=device)
    torch.cuda.synchronize()
    t_cuda = time.perf_counter() - t0
    t0 = time.perf_counter()
    model = load_model(config.MODEL_BUNDLE_DIR, device=device)
    torch.cuda.synchronize()
    t_model = time.perf_counter() - t0
    settings = InferenceSettings.from_bundle(config.MODEL_BUNDLE_DIR)
    case = find_case(config.DATASET_DIR, case_id)
    first = run_case_timed(case, model, settings, tmpdir)
    second = run_case_timed(case, model, settings, tmpdir)
    return {"interpreter_to_main_s": T_MAIN - T_PROCESS_START, "imports_s": t_import, "cuda_context_s": t_cuda,
            "model_load_s": t_model, "first_case": first, "second_case": second,
            "time_to_first_result_in_process_s": (time.perf_counter() - T_PROCESS_START) - second["total_case_s"]}


def summarize(vals):
    import numpy as np
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", default="TCGA-CS-4942")
    ap.add_argument("--cold-runs", type=int, default=3)
    ap.add_argument("--warm-cases", type=int, default=0, help="0 = all cases")
    ap.add_argument("--demo-repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--_cold-child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    from neuroguard import config
    out = args.output_dir or (config.SUITE_OUTPUT_DIR / "benchmark")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    tmp.mkdir(exist_ok=True)

    if args._cold_child:
        print("COLD_JSON " + json.dumps(cold_child(args.case_id, args.device, tmp)))
        return 0

    import pandas as pd
    import torch
    if not torch.cuda.is_available():
        print("CUDA not available - benchmark requires a GPU")
        return 1
    # ---------------- cold starts (fresh processes) ----------------
    cold = []
    for i in range(args.cold_runs):
        t0 = time.perf_counter()
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        proc = subprocess.run([sys.executable, __file__, "--_cold-child", "--case-id", args.case_id, "--device", args.device,
                               "--output-dir", str(out)], capture_output=True, text=True, env=env)
        wall = time.perf_counter() - t0
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("COLD_JSON ")), None)
        if proc.returncode != 0 or line is None:
            print(proc.stderr[-2000:])
            raise RuntimeError(f"cold-start child {i} failed")
        rec = json.loads(line[len("COLD_JSON "):])
        rec["process_wall_s"] = wall
        cold.append(rec)
        print(f"cold run {i}: process wall {wall:.2f}s, model load {rec['model_load_s']:.2f}s, "
              f"first case {rec['first_case']['total_case_s']:.2f}s (inference {rec['first_case']['h2d_inference_s']:.3f}s), "
              f"second case {rec['second_case']['total_case_s']:.2f}s")
    # ---------------- warm, per stage ----------------
    from neuroguard.data_loader import discover_cases, find_case
    from neuroguard.inference import InferenceSettings
    from neuroguard.model import load_model
    from neuroguard.pipeline import environment_info, write_json
    model = load_model(config.MODEL_BUNDLE_DIR, device=args.device)
    settings = InferenceSettings.from_bundle(config.MODEL_BUNDLE_DIR)
    settings.amp = not args.no_amp
    demo = find_case(config.DATASET_DIR, args.case_id)
    for _ in range(2):
        run_case_timed(demo, model, settings, tmp)  # warm-up (excluded)
    cases = [c for c in discover_cases(config.DATASET_DIR) if c.modalities_complete]
    if args.warm_cases:
        cases = cases[: args.warm_cases]
    rows = []
    for c in cases:
        r = run_case_timed(c, model, settings, tmp)
        r["run"] = "all_cases"
        rows.append(r)
    for k in range(args.demo_repeats):
        r = run_case_timed(demo, model, settings, tmp)
        r["run"] = f"demo_repeat_{k}"
        rows.append(r)
    df = pd.DataFrame(rows)
    tag = "fp32" if args.no_amp else "amp"
    df.to_csv(out / f"warm_stage_timings_{tag}.csv", index=False)
    pd.json_normalize(cold).to_csv(out / f"cold_start_{tag}.csv", index=False)
    allc, dem = df[df.run == "all_cases"], df[df.run.str.startswith("demo")]
    summary = {
        "gpu": torch.cuda.get_device_name(0), "precision": rows[0]["precision"], "demo_case": args.case_id,
        "cold_start": {
            "n_processes": len(cold),
            "process_wall_s": summarize([c["process_wall_s"] for c in cold]),
            "imports_s": summarize([c["imports_s"] for c in cold]),
            "cuda_context_s": summarize([c["cuda_context_s"] for c in cold]),
            "model_load_s": summarize([c["model_load_s"] for c in cold]),
            "first_case": {s: summarize([c["first_case"][s] for c in cold]) for s in STAGES},
            "second_case_same_process": {s: summarize([c["second_case"][s] for c in cold]) for s in STAGES},
            "first_case_peak_vram_allocated_MiB": summarize([c["first_case"]["peak_vram_allocated_MiB"] for c in cold]),
        },
        "warm_all_cases": {"n_cases": int(len(allc)), **{s: summarize(allc[s].tolist()) for s in STAGES},
                           "peak_vram_allocated_MiB": summarize(allc["peak_vram_allocated_MiB"].tolist()),
                           "peak_vram_reserved_MiB": summarize(allc["peak_vram_reserved_MiB"].tolist()),
                           "fallbacks_used": int(allc["fallback"].notna().sum())},
        "warm_demo_repeats": {"n": int(len(dem)), **{s: summarize(dem[s].tolist()) for s in STAGES},
                              "deterministic_output": bool(dem["wt_voxels"].nunique() == 1)},
        "notes": ["Every GPU interval synchronised; h2d_inference_s includes the host-to-device copy of the input tensor.",
                  "Cold = fresh process + CUDA context; OS file cache not dropped (no root), so disk reads may be warm.",
                  "NVML unavailable (driver/library mismatch); memory from torch.cuda allocator statistics.",
                  "Measured on this machine only; no comparison with other GPUs is implied."],
        "environment": environment_info(),
    }
    write_json(out / f"benchmark_summary_{tag}.json", summary)
    try:
        tmp.rmdir()
    except OSError:
        pass
    w = summary["warm_all_cases"]
    print(json.dumps({"cold_model_load_s": summary["cold_start"]["model_load_s"]["median"],
                      "cold_first_case_total_s": summary["cold_start"]["first_case"]["total_case_s"]["median"],
                      "warm_inference_median_s": w["h2d_inference_s"]["median"], "warm_total_median_s": w["total_case_s"]["median"],
                      "peak_vram_alloc_max_MiB": w["peak_vram_allocated_MiB"]["max"]}, indent=1))
    return 0


T_MAIN = time.perf_counter()
if __name__ == "__main__":
    raise SystemExit(main())
