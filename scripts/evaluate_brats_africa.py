#!/usr/bin/env python
"""Zero-shot evaluation of the frozen MONAI brats_mri_segmentation SegResNet on BraTS-Africa.

No training, fine-tuning or parameter update happens anywhere in this script. Labels are only
read after the prediction has been written to disk.

Typical sequence:
    python scripts/prepare_brats_africa.py                              # audit + manifests + split
    python scripts/evaluate_brats_africa.py --dry-run                   # validation only
    python scripts/evaluate_brats_africa.py --max-cases 1               # smoke test
    python scripts/evaluate_brats_africa.py --cohort all                # full run (resumes valid cache)
    python scripts/evaluate_brats_africa.py --protocol orientation_harmonized \
        --output-dir outputs/brats_africa_eval/sensitivity_orientation  # pre-specified sensitivity analysis
    python scripts/evaluate_brats_africa.py --metrics-only              # recompute metrics only (e.g. after adding NSD)
    python scripts/analyze_brats_africa.py                              # statistics, figures, reports

Protocols (pre-specified before any result was inspected; see config/evaluation_config.json):
  official_raw            PRIMARY. Bundle behaviour: LoadImaged without reorientation; on-disk voxel order.
  orientation_harmonized  SENSITIVITY. Lossless axis flips into the BraTS 2018 training voxel layout (LPS)
                          before inference, exact inverse flips after; no interpolation.

Cached predictions are reused only when the checkpoint SHA256, the protocol/config hash and the SHA256 of
all four input files match the cached inference.json, and the saved mask's SHA256 is unchanged.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard import config  # noqa: E402
from neuroguard.data_loader import CaseFiles, load_label, load_nifti  # noqa: E402
from neuroguard.dataset_validation import validate_case  # noqa: E402
from neuroguard.inference import InferenceSettings, run_inference  # noqa: E402
from neuroguard.measurements import measure_segmentation  # noqa: E402
from neuroguard.model import load_model  # noqa: E402
from neuroguard.model_registry import read_bundle_configs, sha256_file  # noqa: E402
from neuroguard.pipeline import environment_info, write_json  # noqa: E402
from neuroguard.postprocessing import (binarize, channels_to_labels, nested_consistency, save_segmentation,  # noqa: E402
                                       verify_exported_segmentation)
from neuroguard.preprocessing import PREPROCESSING_VERSION, build_model_input  # noqa: E402
from neuroguard.quality_control import QC_VERSION, input_checks, output_checks, qc_report  # noqa: E402

CODE_VERSION = "brats_africa_eval-1.0"
SEG_NAME = "segmentation_pred.nii.gz"
TRAINING_LAYOUT = ("L", "P", "S")  # BraTS 2018 / BraTS-TCGA voxel layout (verified on the TCGA-LGG files)
PROTOCOLS = ("official_raw", "orientation_harmonized")
COHORT_ARG = {"all": None, "glioma": ba.GLIOMA, "other": ba.OTHER, "unknown": ba.UNKNOWN}
DEFAULT_OUT = ROOT / "outputs" / "brats_africa_eval"


# --------------------------------------------------------------------------------------
# Orientation harmonization (sensitivity protocol only)
# --------------------------------------------------------------------------------------
def layout_transform(affine: np.ndarray, target=TRAINING_LAYOUT) -> np.ndarray:
    return nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), nib.orientations.axcodes2ornt(target))


def to_layout(arr: np.ndarray, ornt: np.ndarray) -> np.ndarray:
    """Apply an axis permutation/flip to [C, X, Y, Z] or [X, Y, Z] arrays (lossless)."""
    if arr.ndim == 4:
        return np.stack([nib.orientations.apply_orientation(a, ornt) for a in arr])
    return nib.orientations.apply_orientation(arr, ornt)


def invert_layout(arr: np.ndarray, ornt: np.ndarray, original_shape) -> np.ndarray:
    """Exact inverse of :func:`to_layout` for a [X, Y, Z] label map."""
    out = nib.orientations.apply_orientation(arr, _ornt_inverse(ornt))
    if tuple(out.shape) != tuple(original_shape):
        raise ValueError(f"inverse reorientation produced {out.shape}, expected {original_shape}")
    return np.ascontiguousarray(out)


def _ornt_inverse(ornt: np.ndarray) -> np.ndarray:
    """Inverse of an orientation transform (as used by nibabel apply_orientation)."""
    inv = np.zeros_like(ornt)
    for in_ax, (out_ax, flip) in enumerate(ornt):
        inv[int(out_ax)] = [in_ax, flip]
    return inv


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def make_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("brats_africa_eval")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    lg.addHandler(fh)
    lg.addHandler(sh)
    return lg


def case_files_from_row(row: pd.Series) -> CaseFiles:
    mods = {key: ROOT / row[f"{suf}_path"] for suf, key in ba.MODALITY_MAP.items() if isinstance(row.get(f"{suf}_path"), str)}
    labels = {ba.LABEL_KIND: ROOT / row["seg_path"]} if isinstance(row.get("seg_path"), str) else {}
    cid = row["case_id"]
    return CaseFiles(case_id=cid, patient_id=cid, session_id=cid.rsplit("-", 1)[-1], directory=ROOT / row["case_dir"],
                     modalities=mods, labels=labels)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def eval_config(args, settings: InferenceSettings, model, bundle_inf: dict) -> dict:
    return {
        "code_version": CODE_VERSION,
        "protocol": args.protocol,
        "protocol_definitions": {
            "official_raw": "PRIMARY - bundle LoadImaged (nibabel, no reorientation) + NormalizeIntensityd(nonzero, channel_wise)",
            "orientation_harmonized": "SENSITIVITY - lossless flips into BraTS 2018 voxel layout LPS before inference; exact inverse after",
        },
        "protocol_rationale": (
            "Geometry audit (before inference): 144/146 BraTS-Africa files carry RAS headers whose voxel arrays are flipped in x/y "
            "relative to the BraTS 2018/TCGA (LPS) layout; 2/146 are LPS. Headers are physically consistent. The bundle does not "
            "reorient, and training used RandFlipd(p=0.5) on all three axes, so the literal bundle behaviour is the primary protocol; "
            "the harmonized layout is a pre-specified sensitivity analysis, never used for selection."),
        "pre_specified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_channel_order": {"0": "t1c (T1ce)", "1": "t1n (T1)", "2": "t2w (T2)", "3": "t2f (FLAIR)"},
        "preprocessing_version": PREPROCESSING_VERSION,
        "normalization": {"transform": "NormalizeIntensity", "nonzero": True, "channel_wise": True},
        "inference": {"roi_size": list(settings.roi_size), "sw_batch_size": settings.sw_batch_size, "overlap": settings.overlap,
                      "blend_mode": settings.mode, "amp_fp16": settings.amp, "inference_mode": True, "batch_size": 1,
                      "roi_fallback_allowed": False, "oom_policy": "retry with CPU output stitching (identical windows); else case failure"},
        "postprocessing": {"activation": "sigmoid", "threshold": config.PRED_THRESHOLD, "comparison": ">=",
                           "label_mapping": bundle_inf.get("postprocessing", {}).get("transforms", [{}])[-1].get("func"),
                           "extra_postprocessing": "none"},
        "label_harmonization": ba.REGION_DEFINITIONS,
        "empty_mask_convention": ba.EMPTY_CONVENTION,
        "hd95": "max(P95 pred->ref, P95 ref->pred) surface distances, mm, physical spacing from the NIfTI affine",
        "nsd": {"definition": "Normalized Surface Dice (Nikolov et al. 2021): fraction of both voxel surfaces within tau of the "
                              "other surface; same surfaces/distances as HD95; both empty -> N/A, one empty -> 0",
                "tolerance_mm": config.NSD_TOLERANCE_MM},
        "volume": "voxel count x |det(affine[:3,:3])| / 1000 (cm3)",
        "checkpoint_sha256": model.checkpoint_sha256,
        "qc_version": QC_VERSION,
        "training_layout_axcodes": list(TRAINING_LAYOUT),
    }


def flatten_case(cid: str, metrics: dict) -> dict:
    row = {}
    for r in config.REGIONS:
        m = metrics[r]
        for k in ("dice", "dice_brats_convention", "hd95_mm", "nsd", "sensitivity", "precision", "pred_volume_cm3", "ref_volume_cm3",
                  "signed_volume_error_cm3", "abs_volume_error_cm3", "rel_volume_error_pct", "tp", "fp", "fn",
                  "both_empty", "ref_present", "pred_present"):
            row[f"{r}_{k}"] = m[k]
    return row


# --------------------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------------------
def process_case(row, model, settings, args, cfg_hash, out_root: Path, log) -> tuple[dict, dict, dict | None]:
    cid = row["case_id"]
    base = {"case_id": cid, "cohort": row["cohort"], "split": row.get("split"), "orientation_header": row.get("orientation")}
    bench = {"case_id": cid, "cohort": row["cohort"], "cached": False, "inference_attempted": False}
    stage = "setup"
    pdir = out_root / "predictions" / cid
    t_case = time.perf_counter()
    dev = model.device
    try:
        case = case_files_from_row(row)
        stage = "input_hashing"
        input_sha = {m: sha256_file(p) for m, p in sorted(case.modalities.items())}
        cache_key = {"checkpoint_sha256": model.checkpoint_sha256, "config_hash": cfg_hash, "input_sha256": input_sha}
        cached = None
        inf_json = pdir / "inference.json"
        if not args.force and inf_json.exists() and (pdir / SEG_NAME).exists():
            prev = json.loads(inf_json.read_text())
            if prev.get("cache_key") == cache_key and prev.get("segmentation_sha256") == sha256_file(pdir / SEG_NAME):
                cached = prev
            else:
                log.info("  %s: cache invalid (model/config/input changed) -> rerun", cid)

        stage = "validation"
        t0 = time.perf_counter()
        validation = validate_case(case, check_label=False)
        t_val = time.perf_counter() - t0
        if validation.status == "INVALID":
            raise ValueError("input validation failed: " + "; ".join(validation.errors))
        in_qc = input_checks(validation)

        if cached is None and args.metrics_only:
            raise RuntimeError("--metrics-only: no valid cached prediction (model/config/input changed or missing)")
        if cached is None:
            stage = "loading"
            t0 = time.perf_counter()
            vols = {m: load_nifti(p) for m, p in case.modalities.items()}
            t_load = time.perf_counter() - t0
            stage = "preprocessing"
            t0 = time.perf_counter()
            image, pre_meta = build_model_input(vols)
            ref_vol = vols["t1ce"]
            affine, shape = ref_vol.affine, ref_vol.shape
            ornt = None
            if args.protocol == "orientation_harmonized":
                ornt = layout_transform(affine)
                image = np.ascontiguousarray(to_layout(image, ornt))
            t_pre = time.perf_counter() - t0
            stage = "inference"
            bench["inference_attempted"] = True
            res = run_inference(model, image, settings, allow_roi_fallback=False)
            stage = "postprocessing"
            sync(dev)
            t0 = time.perf_counter()
            binary = binarize(res.probabilities)
            nested = nested_consistency(binary)
            seg = channels_to_labels(binary)
            del binary
            if ornt is not None:
                seg = invert_layout(seg, ornt, shape)
            pdir.mkdir(parents=True, exist_ok=True)
            seg_path = save_segmentation(seg, ref_vol.path, pdir / SEG_NAME)
            export = verify_exported_segmentation(seg_path, shape, affine, seg)
            t_post = time.perf_counter() - t0
            if not export["ok"]:
                raise RuntimeError(f"exported segmentation failed reload verification: {export}")
            timings = {"validation_s": t_val, "loading_s": t_load, "preprocessing_s": t_pre,
                       "inference_s": res.inference_time_s, "output_transfer_sigmoid_s": res.transfer_time_s,
                       "postprocessing_export_s": t_post}
            gpu = {"peak_allocated_bytes": res.peak_vram_bytes, "peak_reserved_bytes": res.peak_vram_reserved_bytes,
                   "device": res.device, "gpu_name": res.gpu_name, "precision": res.precision, "fallback_used": res.fallback_used}
            brain = np.any(np.stack([v.data != 0 for v in vols.values()]), axis=0)
            del vols, image
        else:
            bench["cached"] = True
            seg_path = pdir / SEG_NAME
            ref_img = nib.load(str(case.modalities["t1ce"]))
            affine, shape = np.asarray(ref_img.affine), tuple(ref_img.shape)
            export = verify_exported_segmentation(seg_path, shape, affine)
            if not export["ok"]:
                raise RuntimeError(f"cached segmentation failed reload verification: {export}")
            seg = np.asanyarray(nib.load(str(seg_path)).dataobj).astype(np.uint8)
            timings, gpu, nested, pre_meta = cached["timings"], cached["gpu"], cached.get("nested_consistency"), cached.get("preprocessing")
            brain = np.asanyarray(ref_img.dataobj) != 0
            for p in case.modalities.values():
                brain |= np.asanyarray(nib.load(str(p)).dataobj) != 0

        # ---- evaluation (labels read only now, from disk, after the prediction exists) ----
        stage = "evaluation"
        t0 = time.perf_counter()
        pred_img = nib.load(str(seg_path))
        pred = np.asanyarray(pred_img.dataobj).astype(np.uint8)
        meas = measure_segmentation(pred, pred_img.affine, brain_mask=brain)
        eval_record = {"performed": False}
        metrics_row = {}
        if row.get("eligible_metrics") and case.labels.get(ba.LABEL_KIND):
            ref_lab = load_label(case.labels[ba.LABEL_KIND])
            ref_sha_before = sha256_file(ref_lab.path)
            metrics = ba.evaluate_harmonized(pred, ref_lab.data, pred_img.affine, ref_lab.affine)
            if sha256_file(ref_lab.path) != ref_sha_before:
                raise RuntimeError("reference mask changed during evaluation")
            eval_record = {"performed": True, "reference_path": str(ref_lab.path), "reference_sha256": ref_sha_before,
                           "reference_label_values": sorted(int(v) for v in np.unique(ref_lab.data)), "metrics": metrics}
            metrics_row = flatten_case(cid, metrics)
        t_eval = time.perf_counter() - t0
        out_qc = output_checks(pred, meas, shape, export, nested, model.provenance())
        qc = qc_report(in_qc, out_qc)
        total = time.perf_counter() - t_case

        if cached is None:
            write_json(pdir / "inference.json", {
                "case_id": cid, "protocol": args.protocol, "cache_key": cache_key,
                "segmentation_sha256": sha256_file(seg_path), "timings": timings, "gpu": gpu,
                "inference_settings": res.settings, "preprocessing": pre_meta, "nested_consistency": nested,
                "orientation_transform": None if ornt is None else ornt.tolist(),
                "output_label_values": export["label_values"], "export_check": export,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
        write_json(pdir / "qc.json", qc)
        write_json(pdir / "evaluation.json", {**eval_record, "measurements_pred": meas})

        timings = dict(timings)
        timings["evaluation_s"] = t_eval
        timings["total_case_wall_s"] = total
        bench.update({**{k: v for k, v in timings.items()}, "peak_allocated_mib": (gpu.get("peak_allocated_bytes") or 0) / 2**20,
                      "peak_reserved_mib": (gpu.get("peak_reserved_bytes") or 0) / 2**20, "precision": gpu.get("precision"),
                      "fallback_used": gpu.get("fallback_used"), "status": "success"})
        rec = {**base, "status": "success", "pred_label_values": json.dumps(export["label_values"]),
               "metrics_computed": bool(metrics_row), "qc_overall": qc["overall_status"],
               "qc_flags": "; ".join(c["name"] for c in qc["checks"] if c["status"] != "PASS"),
               "pred_wt_components": meas["regions"]["WT"]["n_components"],
               "pred_wt_components_ge10": meas["regions"]["WT"].get("n_components_ge_min", 0),
               **metrics_row}
        return rec, bench, None
    except Exception as exc:
        log.error("  %s FAILED at %s: %s", cid, stage, exc)
        bench.update({"status": "failed", "total_case_wall_s": time.perf_counter() - t_case})
        fail = {"case_id": cid, "cohort": row["cohort"], "stage": stage, "error": config.relativize_text(f"{type(exc).__name__}: {exc}"),
                "inference_attempted": bench["inference_attempted"], "traceback": config.relativize_text(traceback.format_exc(limit=3))}
        return {**base, "status": "failed", "failure_stage": stage, "metrics_computed": False}, bench, fail


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_OUT / "manifests" / "dataset_manifest.csv",
                    help="dataset manifest from prepare_brats_africa.py")
    ap.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "raw" / "BraTS-Africa",
                    help="dataset root; if no manifest exists yet, run prepare_brats_africa.py on it first")
    ap.add_argument("--model-dir", type=Path, default=config.MODEL_BUNDLE_DIR)
    ap.add_argument("--checkpoint", type=Path, help="alternative weights (same architecture), e.g. a fine-tuned model; "
                                                    "default = the registered pretrained bundle checkpoint")
    ap.add_argument("--metadata-file", type=Path, help="optional TCIA metadata; passed to prepare step if manifest missing")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cohort", choices=list(COHORT_ARG), default="all")
    ap.add_argument("--protocol", choices=PROTOCOLS, default="official_raw")
    ap.add_argument("--cases", nargs="*", help="explicit case IDs (debugging)")
    ap.add_argument("--max-cases", type=int, help="limit number of cases (debugging)")
    ap.add_argument("--force", action="store_true", help="ignore cached predictions and rerun inference")
    ap.add_argument("--no-resume", action="store_true", help="alias of --force")
    ap.add_argument("--dry-run", action="store_true", help="validate manifest, model and cache status; no inference")
    ap.add_argument("--metrics-only", action="store_true",
                    help="recompute metrics from VALID cached predictions only (no GPU inference); keeps gpu_benchmark.csv "
                         "and run_summary.json; a case without a valid cache is recorded as failed")
    ap.add_argument("--no-amp", action="store_true", help="fp32 inference (deviation from bundle; recorded)")
    args = ap.parse_args()
    args.force = args.force or args.no_resume
    out = args.output_dir.resolve()
    for sub in ("config", "manifests", "predictions", "metrics", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    log = make_logger(out / "logs" / "evaluation.log")
    t_run = time.perf_counter()
    log.info("=== BraTS-Africa zero-shot evaluation | protocol=%s | %s", args.protocol, datetime.now(timezone.utc).isoformat(timespec="seconds"))

    if not args.manifest.exists():
        cmd = [sys.executable, str(ROOT / "scripts" / "prepare_brats_africa.py"), "--dataset-root", str(args.dataset_dir),
               "--output-dir", str(DEFAULT_OUT)] + (["--metadata-file", str(args.metadata_file)] if args.metadata_file else [])
        log.info("manifest missing -> running %s", " ".join(cmd))
        import subprocess
        if subprocess.call(cmd) != 0 or not args.manifest.exists():
            log.error("BLOCKED: dataset preparation failed; see prepare_brats_africa.py --help-download")
            return 2
    man = pd.read_csv(args.manifest)
    split_path = args.manifest.parent / "split_manifest.csv"
    if split_path.exists():
        man = man.merge(pd.read_csv(split_path)[["case_id", "split"]], on="case_id", how="left")
    if out != DEFAULT_OUT.resolve():  # keep a copy of the manifests next to sensitivity outputs
        man.to_csv(out / "manifests" / "dataset_manifest.csv", index=False)
    sel = man
    if COHORT_ARG[args.cohort]:
        sel = sel[sel.cohort == COHORT_ARG[args.cohort]]
    if args.cases:
        sel = sel[sel.case_id.isin(args.cases)]
    excluded = man[~man.eligible_inference.astype(bool)]
    sel_elig = sel[sel.eligible_inference.astype(bool)]
    if args.max_cases:
        sel_elig = sel_elig.head(args.max_cases)
    incl = man[["case_id", "cohort"]].copy()
    incl["eligible_inference"] = man.eligible_inference
    incl["eligible_metrics"] = man.eligible_metrics
    incl["selected_this_run"] = man.case_id.isin(sel_elig.case_id)
    incl["exclusion_reason"] = np.where(man.eligible_inference, np.where(man.eligible_metrics, "", "no valid reference"),
                                        man.messages.fillna(""))
    incl.to_csv(out / "manifests" / "inclusion_exclusion.csv", index=False)
    log.info("manifest: %d cases | selected %d (cohort=%s) | ineligible %d", len(man), len(sel_elig), args.cohort, len(excluded))

    # ---- model (cold start) ----
    ckpt = args.checkpoint.resolve() if args.checkpoint else args.model_dir / "models" / "model.pt"
    sha_before = sha256_file(ckpt)
    sync_dev = torch.device(args.device) if args.device.startswith("cuda") else None
    t0 = time.perf_counter()
    model = load_model(args.model_dir, device=args.device, checkpoint_path=args.checkpoint)
    for p in model.network.parameters():
        p.requires_grad_(False)
    model.network.eval()
    if sync_dev is not None:
        torch.cuda.synchronize(sync_dev)
    cold_load_s = time.perf_counter() - t0
    digest_before = ba.state_dict_digest(model.network)
    bundle_inf, bundle_meta = read_bundle_configs(args.model_dir)
    settings = InferenceSettings.from_bundle(args.model_dir)
    if args.no_amp:
        settings.amp = False
    cfg = eval_config(args, settings, model, bundle_inf)
    cfg_for_hash = {k: v for k, v in cfg.items() if k not in ("pre_specified_at_utc", "protocol_rationale", "nsd")}
    cfg_hash = ba.config_hash(cfg_for_hash)
    cfg["config_hash"] = cfg_hash
    cfg_path = out / "config" / "evaluation_config.json"
    if cfg_path.exists():  # keep the original pre-specification timestamp
        old = json.loads(cfg_path.read_text())
        if old.get("config_hash") == cfg_hash:
            cfg["pre_specified_at_utc"] = old.get("pre_specified_at_utc", cfg["pre_specified_at_utc"])
            cfg["nsd_added_at_utc"] = old.get("nsd_added_at_utc") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(cfg_path, cfg)
    env = environment_info()
    write_json(out / "config" / "environment.json", env)
    log.info("model loaded in %.2fs (cold) | sha256 %s | registered=%s | trainable params=%d | config hash %s",
             cold_load_s, sha_before[:16], model.checkpoint_is_registered,
             sum(p.numel() for p in model.network.parameters() if p.requires_grad), cfg_hash[:12])

    if args.dry_run:
        status = []
        for _, row in sel_elig.iterrows():
            pdir = out / "predictions" / row.case_id
            c = case_files_from_row(row)
            missing = [str(p) for p in list(c.modalities.values()) + list(c.labels.values()) if not p.exists()]
            st = "missing-files" if missing else "ok"
            if (pdir / "inference.json").exists():
                prev = json.loads((pdir / "inference.json").read_text())
                st += "|cache:" + ("valid-config" if prev.get("cache_key", {}).get("config_hash") == cfg_hash
                                   and prev["cache_key"].get("checkpoint_sha256") == sha_before else "stale")
            status.append({"case_id": row.case_id, "cohort": row.cohort, "dry_run_status": st})
        pd.DataFrame(status).to_csv(out / "logs" / "dry_run_status.csv", index=False)
        log.info("DRY RUN: %s", pd.Series([s["dry_run_status"] for s in status]).value_counts().to_dict())
        return 0

    # ---- warm-up (cold first inference on the first case; excluded from warm statistics) ----
    cold_first = None
    if len(sel_elig) and model.device.type == "cuda" and not args.metrics_only:
        row0 = sel_elig.iloc[0]
        c0 = case_files_from_row(row0)
        img0, _ = build_model_input({m: load_nifti(p) for m, p in c0.modalities.items()})
        r0 = run_inference(model, img0, settings, allow_roi_fallback=False)
        cold_first = {"case_id": row0.case_id, "inference_s": r0.inference_time_s, "peak_allocated_mib": (r0.peak_vram_bytes or 0) / 2**20}
        del img0, r0
        log.info("warm-up (cold first inference) %.3fs on %s", cold_first["inference_s"], cold_first["case_id"])

    recs, benches, fails = [], [], []
    for i, (_, row) in enumerate(sel_elig.iterrows(), 1):
        rec, bench, fail = process_case(row, model, settings, args, cfg_hash, out, log)
        recs.append(rec)
        benches.append(bench)
        if fail:
            fails.append(fail)
        if rec["status"] == "success" and rec.get("metrics_computed"):
            log.info("[%3d/%d] %s %-18s Dice WT %.3f TC %.3f ET %s | inf %.3fs%s", i, len(sel_elig), row.case_id, row.cohort,
                     rec["WT_dice"], rec["TC_dice"], "n/a" if pd.isna(rec["ET_dice"]) else f"{rec['ET_dice']:.3f}",
                     bench.get("inference_s", float("nan")), " (cached)" if bench["cached"] else "")
        elif rec["status"] == "success":
            log.info("[%3d/%d] %s inference ok, no metrics", i, len(sel_elig), row.case_id)

    # ineligible cases stay in the audit trail
    for _, row in excluded.iterrows():
        if COHORT_ARG[args.cohort] and row.cohort != COHORT_ARG[args.cohort]:
            continue
        recs.append({"case_id": row.case_id, "cohort": row.cohort, "split": row.get("split"), "status": "excluded",
                     "failure_stage": "eligibility", "metrics_computed": False})
        fails.append({"case_id": row.case_id, "cohort": row.cohort, "stage": "eligibility", "error": row.messages,
                      "inference_attempted": False, "traceback": ""})

    # ---- integrity after evaluation ----
    sha_after = sha256_file(ckpt)
    digest_after = ba.state_dict_digest(model.network)
    integrity = {"checkpoint_sha256_before": sha_before, "checkpoint_sha256_after": sha_after,
                 "checkpoint_unchanged": sha_before == sha_after, "in_memory_weights_digest_before": digest_before,
                 "in_memory_weights_digest_after": digest_after, "in_memory_weights_unchanged": digest_before == digest_after,
                 "model_training_flag": bool(model.network.training),
                 "trainable_parameters": int(sum(p.numel() for p in model.network.parameters() if p.requires_grad)),
                 "optimizer_created": False, "backward_called": False}

    metrics_dir = out / "metrics"
    per_case = pd.DataFrame(recs)
    meta_cols = [c for c in man.columns if c.startswith("meta_")] + ["package_folder", "spacing_mm", "reference_et_present"]
    per_case = per_case.merge(man[["case_id"] + meta_cols], on="case_id", how="left")
    run_scope = {"cohort": args.cohort, "cases": args.cases, "max_cases": args.max_cases}
    partial = bool(args.cases or args.max_cases)
    suffix = "_partial" if partial else ""
    per_case.to_csv(metrics_dir / f"per_case_metrics{suffix}.csv", index=False)
    bench_df = pd.DataFrame(benches)
    if not args.metrics_only:
        bench_df.to_csv(metrics_dir / f"gpu_benchmark{suffix}.csv", index=False)
        if not partial:
            bench_df.to_csv(out / "gpu_benchmark.csv", index=False)
    pd.DataFrame(fails, columns=["case_id", "cohort", "stage", "error", "inference_attempted", "traceback"]).to_csv(
        out / "logs" / f"failures{suffix}.csv", index=False)

    succ = bench_df[bench_df.status == "success"] if len(bench_df) else bench_df
    fresh = succ[~succ.cached] if len(succ) else succ
    prov = {
        "model_name": model.registry.get("model_name"), "model_version": model.registry.get("model_version"),
        "model_repository": model.registry.get("source_repository"), "repository_revision": model.registry.get("repository_revision"),
        "checkpoint_path": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
        "checkpoint_size_bytes": ckpt.stat().st_size, "checkpoint_registered_pretrained": model.checkpoint_is_registered,
        "integrity": integrity, "architecture": model.network_def, "n_parameters": model.n_parameters,
        "monai_version": env.get("monai"), "torch_version": env.get("torch"), "cuda_version": env.get("torch_cuda_build"),
        "cudnn": env.get("cudnn"), "gpu": env.get("gpu_name"), "gpu_total_memory_gib": (env.get("gpu_total_memory_bytes") or 0) / 2**30,
        "training_data": model.registry.get("training_data"), "bundle_monai_version": model.registry.get("bundle_monai_version"),
        "preprocessing": cfg["normalization"], "preprocessing_version": PREPROCESSING_VERSION, "protocol": args.protocol,
        "inference_parameters": cfg["inference"], "postprocessing": cfg["postprocessing"],
        "input_channel_order": cfg["input_channel_order"], "output_channels": list(config.OUTPUT_CHANNELS),
        "intended_use": model.registry.get("intended_use"),
    }
    write_json(out / "config" / "model_provenance.json", prov)
    run_summary = {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "scope": run_scope, "partial_run": partial,
        "protocol": args.protocol, "n_selected": int(len(sel_elig)), "n_success": int((per_case.status == "success").sum()),
        "n_failed": int((per_case.status == "failed").sum()), "n_excluded": int((per_case.status == "excluded").sum()),
        "n_cached": int(succ.cached.sum()) if len(succ) else 0, "cold_model_load_s": cold_load_s, "cold_first_inference": cold_first,
        "total_run_wall_s": time.perf_counter() - t_run, "integrity": integrity,
        "warm_inference_s": ({"n": int(len(fresh)), "mean": float(fresh.inference_s.mean()), "median": float(fresh.inference_s.median()),
                              "p95": float(fresh.inference_s.quantile(0.95))} if len(fresh) else None),
    }
    if args.metrics_only:
        run_summary["mode"] = "metrics-only recomputation from cached predictions (no inference; benchmark unchanged)"
        write_json(out / "logs" / f"metrics_only_summary{suffix}.json", run_summary)
    else:
        write_json(out / "logs" / f"run_summary{suffix}.json", run_summary)
    log.info("done: %d success, %d failed, %d excluded, %d cached | checkpoint unchanged=%s | weights unchanged=%s | %.1fs",
             run_summary["n_success"], run_summary["n_failed"], run_summary["n_excluded"], run_summary["n_cached"],
             integrity["checkpoint_unchanged"], integrity["in_memory_weights_unchanged"], run_summary["total_run_wall_s"])
    if not (integrity["checkpoint_unchanged"] and integrity["in_memory_weights_unchanged"]):
        log.error("INTEGRITY FAILURE: model weights changed")
        return 3
    return 0 if run_summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
