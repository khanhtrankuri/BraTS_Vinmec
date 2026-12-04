#!/usr/bin/env python
"""Lightweight GPU performance benchmark (run in a fresh process to capture cold start).

    python scripts/benchmark.py --case-id TCGA-CS-4942 --repeats 10

Every GPU timing is bracketed by torch.cuda.synchronize(). Run 0 is the cold start
(first CUDA kernels / cuDNN autotuning); runs 1..N are warm. Results -> outputs/benchmark/.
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
import torch  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import find_case, load_case_images  # noqa: E402
from neuroguard.inference import InferenceSettings, run_inference  # noqa: E402
from neuroguard.model import load_model  # noqa: E402
from neuroguard.pipeline import environment_info  # noqa: E402
from neuroguard.postprocessing import binarize, channels_to_labels  # noqa: E402
from neuroguard.preprocessing import build_model_input  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", default="TCGA-CS-4942")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "benchmark")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA not available - benchmark requires a GPU")
        return 1
    case = find_case(config.DATASET_DIR, args.case_id)
    dev = torch.device(args.device)

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    model = load_model(config.MODEL_BUNDLE_DIR, device=args.device)
    torch.cuda.synchronize(dev)
    model_load = time.perf_counter() - t0
    settings = InferenceSettings.from_bundle(config.MODEL_BUNDLE_DIR)
    settings.amp = not args.no_amp

    rows = []
    for i in range(args.repeats + 1):
        t0 = time.perf_counter()
        image, _ = build_model_input(load_case_images(case))
        t_pre = time.perf_counter() - t0
        res = run_inference(model, image, settings)
        t0 = time.perf_counter()
        seg = channels_to_labels(binarize(res.probabilities))
        t_post = time.perf_counter() - t0
        rows.append({"run": i, "phase": "cold" if i == 0 else "warm", "load_and_preprocess_s": t_pre,
                     "gpu_inference_s": res.inference_time_s, "d2h_sigmoid_s": res.transfer_time_s, "postprocess_s": t_post,
                     "total_case_s": t_pre + res.inference_time_s + res.transfer_time_s + t_post,
                     "peak_vram_allocated_MiB": res.peak_vram_bytes / 2**20, "peak_vram_reserved_MiB": res.peak_vram_reserved_bytes / 2**20,
                     "precision": res.precision, "wt_voxels": int((seg > 0).sum())})
        print(f"run {i} ({rows[-1]['phase']}): inference {res.inference_time_s:.3f}s, total {rows[-1]['total_case_s']:.2f}s")
    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = "fp32" if args.no_amp else "amp"
    df.to_csv(args.output_dir / f"benchmark_{tag}.csv", index=False)
    warm = df[df.phase == "warm"]
    summary = {
        "case_id": args.case_id, "gpu": torch.cuda.get_device_name(dev), "precision": rows[0]["precision"],
        "model_load_time_s_cold": model_load, "cold_gpu_inference_s": float(df.loc[0, "gpu_inference_s"]),
        "warm_gpu_inference_s": {"mean": float(warm.gpu_inference_s.mean()), "std": float(warm.gpu_inference_s.std()),
                                 "min": float(warm.gpu_inference_s.min()), "max": float(warm.gpu_inference_s.max())},
        "warm_preprocess_s_mean": float(warm.load_and_preprocess_s.mean()),
        "warm_postprocess_s_mean": float(warm.postprocess_s.mean()),
        "warm_total_case_s_mean": float(warm.total_case_s.mean()),
        "peak_vram_allocated_MiB": float(df.peak_vram_allocated_MiB.max()),
        "peak_vram_reserved_MiB": float(df.peak_vram_reserved_MiB.max()),
        "repeats_warm": int(len(warm)), "deterministic_output": bool(df.wt_voxels.nunique() == 1),
        "environment": environment_info(),
        "note": "Measured on this machine only; no comparison with other GPUs is implied.",
    }
    (args.output_dir / f"benchmark_{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
