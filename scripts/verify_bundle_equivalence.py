#!/usr/bin/env python
"""Cross-check NeuroGuard's pipeline against the official MONAI bundle components.

The bundle's own ``preprocessing``, ``network_def``, ``inferer`` and ``postprocessing``
(Activationsd -> Invertd -> AsDiscreted -> Lambdad -> SaveImaged) are instantiated from
``configs/inference.json`` with ``monai.bundle.ConfigParser`` and run on one case in a
subprocess, optionally against a different MONAI installation (``--bundle-monai-path``).
NeuroGuard runs in this process with the project's MONAI. Input tensors and final label
maps are compared voxel-wise.

Why a separate MONAI: bundle v0.5.4 targets MONAI 1.4.0. From MONAI 1.5/1.6 on,
``NormalizeIntensity`` is invertible, so the bundle's ``Invertd`` step de-normalizes the
probability map and every voxel passes the 0.5 threshold (all-ET output). NeuroGuard
does not use ``Invertd`` (the bundle has no spatial transforms to invert), so it
reproduces the bundle's intended MONAI-1.4 behaviour. Prepare the reference install with:

    pip install --no-deps --target .cache/monai140 monai==1.4.0
    python scripts/verify_bundle_equivalence.py --case-id TCGA-CS-4942 --bundle-monai-path .cache/monai140
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def bundle_worker(bundle_dir: str, files: list[str], device: str, out_npz: str) -> None:
    """Runs inside the subprocess (possibly with another MONAI version)."""
    import monai
    import nibabel as nib
    import numpy as np
    import torch
    from monai.bundle import ConfigParser

    td = tempfile.mkdtemp(prefix="ng_bundle_")
    parser = ConfigParser()
    parser.read_config(os.path.join(bundle_dir, "configs", "inference.json"))
    parser["bundle_root"] = bundle_dir
    parser["output_dir"] = td
    pre = parser.get_parsed_content("preprocessing")
    net = parser.get_parsed_content("network_def").to(device)
    net.load_state_dict(torch.load(os.path.join(bundle_dir, "models", "model.pt"), map_location="cpu", weights_only=True), strict=True)
    net.eval()
    inferer = parser.get_parsed_content("inferer")
    post = parser.get_parsed_content("postprocessing")
    data = pre({"image": files})
    img = data["image"]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        pred = inferer(img.unsqueeze(0).to(device), net)
    # emulate SupervisedEvaluator decollation: pred inherits the image's meta / applied operations
    from monai.data import MetaTensor
    data["pred"] = MetaTensor(pred[0].float().cpu(), meta=dict(img.meta), applied_operations=list(img.applied_operations))
    data = post(data)
    saved = sorted(Path(td).rglob("*.nii.gz"))
    seg = np.asarray(data["pred"]).squeeze().astype(np.uint8)
    saved_arr = np.asanyarray(nib.load(str(saved[0])).dataobj).squeeze() if saved else np.zeros(0)
    saved_aff = nib.load(str(saved[0])).affine if saved else np.zeros((4, 4))
    np.savez_compressed(out_npz, image=np.asarray(img), seg=seg, saved=saved_arr, saved_affine=saved_aff,
                        monai_version=monai.__version__)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", default="TCGA-CS-4942")
    ap.add_argument("--dataset-dir", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bundle-monai-path", default=None, help="site dir holding the MONAI version for the bundle run")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--_worker", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker:
        bundle_worker(args._worker[0], json.loads(args._worker[1]), args._worker[2], args._worker[3])
        return 0

    import monai
    import nibabel as nib  # noqa: F401
    import numpy as np

    from neuroguard import config
    from neuroguard.data_loader import find_case, load_case_images
    from neuroguard.inference import InferenceSettings, run_inference
    from neuroguard.model import load_model
    from neuroguard.postprocessing import binarize, channels_to_labels
    from neuroguard.preprocessing import build_model_input

    dataset_dir = args.dataset_dir or config.DATASET_DIR
    model_dir = (args.model_dir or config.MODEL_BUNDLE_DIR).resolve()
    json_out = args.json_out or (config.OUTPUT_DIR / "bundle_equivalence.json")
    case = find_case(dataset_dir, args.case_id)
    files = [str(case.modalities[m]) for m in config.MODEL_CHANNEL_ORDER]

    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "bundle.npz")
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        if args.bundle_monai_path:
            env["PYTHONPATH"] = str(Path(args.bundle_monai_path).resolve())  # accept project-relative paths; resolved at runtime only
        cmd = [sys.executable, __file__, "--_worker", str(model_dir), json.dumps(files), args.device, npz]
        subprocess.run(cmd, check=True, env=env, cwd=td)
        b = np.load(npz)
        b_img, b_seg, b_saved, b_aff = b["image"], b["seg"], b["saved"], b["saved_affine"]
        bundle_monai = str(b["monai_version"])

    model = load_model(model_dir, device=args.device)
    vols = load_case_images(case)
    n_img, _ = build_model_input(vols)
    res = run_inference(model, n_img, InferenceSettings.from_bundle(model_dir))
    n_seg = channels_to_labels(binarize(res.probabilities))

    input_maxdiff = float(np.max(np.abs(b_img - n_img)))
    agree = float((b_seg == n_seg).mean())
    result = {
        "case_id": args.case_id, "bundle_monai_version": bundle_monai, "neuroguard_monai_version": monai.__version__,
        "normalized_input_max_abs_diff": input_maxdiff,
        "bundle_label_values": sorted(int(v) for v in np.unique(b_seg)),
        "neuroguard_label_values": sorted(int(v) for v in np.unique(n_seg)),
        "label_map_voxel_agreement": agree, "label_map_differing_voxels": int((b_seg != n_seg).sum()),
        "region_voxels_bundle": {"WT": int((b_seg > 0).sum()), "TC": int(np.isin(b_seg, (1, 4)).sum()), "ET": int((b_seg == 4).sum())},
        "region_voxels_neuroguard": {"WT": int((n_seg > 0).sum()), "TC": int(np.isin(n_seg, (1, 4)).sum()), "ET": int((n_seg == 4).sum())},
        "bundle_saved_file_equals_bundle_pred": bool(b_saved.shape == b_seg.shape and np.array_equal(b_saved, b_seg)),
        "bundle_saved_affine_matches_input": bool(np.allclose(b_aff, vols["t1ce"].affine, atol=1e-5)),
        "note": "Residual differences, if any, come from non-deterministic fp16 GPU kernels (cudnn.benchmark) between runs.",
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if (input_maxdiff < 1e-4 and agree > 0.9999) else 1


if __name__ == "__main__":
    raise SystemExit(main())
