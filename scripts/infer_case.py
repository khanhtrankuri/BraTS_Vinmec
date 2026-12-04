#!/usr/bin/env python
"""Run pretrained SegResNet inference on one BraTS-TCGA-LGG case.

    python scripts/infer_case.py --case-dir data/raw/BraTS-TCGA-LGG/dataset/lgg/TCGA-CS-4942 \
        --model-dir assets/monai_bundle --output-dir outputs/cases/TCGA-CS-4942 --device cuda:0

or by case ID (looked up under $DATASET_DIR):

    python scripts/infer_case.py --case-id TCGA-CS-4942
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import case_from_dir, find_case  # noqa: E402
from neuroguard.inference import InferenceSettings  # noqa: E402
from neuroguard.model import load_model, sanity_forward  # noqa: E402
from neuroguard.pipeline import run_case  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--case-dir", type=Path, help="directory containing one case's NIfTI files")
    g.add_argument("--case-id", help="case ID to look up under --dataset-dir")
    ap.add_argument("--dataset-dir", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--model-dir", type=Path, default=config.MODEL_BUNDLE_DIR)
    ap.add_argument("--checkpoint", type=Path, default=None, help="optional alternative checkpoint (same architecture)")
    ap.add_argument("--output-dir", type=Path, default=None, help="default: $OUTPUT_DIR/cases/<case_id>")
    ap.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--no-stl", action="store_true", help="skip STL mesh export")
    ap.add_argument("--print-model", action="store_true", help="print the network architecture")
    args = ap.parse_args()

    case = case_from_dir(args.case_dir) if args.case_dir else find_case(args.dataset_dir, args.case_id)
    if case is None:
        print(f"Case {args.case_id} not found under {args.dataset_dir}")
        return 1
    out = args.output_dir or (config.CASES_OUTPUT_DIR / case.case_id)

    model = load_model(args.model_dir, device=args.device, checkpoint_path=args.checkpoint)
    if args.print_model:
        print(model.network)
    print(f"Model loaded in {model.load_time_s:.2f}s on {model.device}: {model.n_parameters:,} params "
          f"({model.n_trainable_parameters:,} trainable); checkpoint {model.checkpoint_path.name} sha256={model.checkpoint_sha256[:16]}…"
          f" registered={model.checkpoint_is_registered}")
    print(f"Sanity forward (random tensor, software check only): {sanity_forward(model)}")
    settings = InferenceSettings.from_bundle(args.model_dir)
    if args.no_amp:
        settings.amp = False
    t0 = time.perf_counter()
    rec = run_case(case, model, out, settings=settings, export_stl=not args.no_stl)
    m = rec["inference_metrics"]
    print(json.dumps({
        "case_id": case.case_id, "output_dir": str(out), "gpu": m["gpu_name"], "precision": m["precision"],
        "input_shape": m["input_shape_bcxyz"], "output_shape": m["output_shape"], "labels": m["output_label_values"],
        "inference_time_s": round(m["inference_time_s"], 3), "total_case_time_s": round(m["total_case_time_s"], 2),
        "peak_vram_MiB": round(m["peak_vram_bytes"] / 2**20, 1) if m["peak_vram_bytes"] else None,
        "volumes_cm3": {r: round(rec["measurements"]["regions"][r]["volume_cm3"], 2) for r in config.REGIONS},
        "dice": {r: (round(rec["evaluation"]["metrics"][r]["dice"], 4) if rec["evaluation"]["metrics"][r]["dice"] == rec["evaluation"]["metrics"][r]["dice"] else None)
                 for r in config.REGIONS} if rec["evaluation"].get("performed") else None,
        "qc": rec["qc"]["overall_status"], "wall_time_s": round(time.perf_counter() - t0, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
