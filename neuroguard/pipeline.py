"""End-to-end case processing shared by the CLI scripts, tests and the Streamlit app.

validate -> load -> preprocess -> infer -> postprocess -> export (+reload check)
-> measure -> evaluate (if verified reference) -> QC -> files + HTML report
"""
from __future__ import annotations

import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from . import config
from .data_loader import LABEL_PROVENANCE, CaseFiles, load_case_images, load_label
from .dataset_validation import validate_case
from .evaluation import INDEPENDENCE_STATUS, LEAKAGE_WARNING, evaluate_segmentation, flatten_metrics
from .inference import InferenceSettings, run_inference
from .measurements import flatten_measurements, measure_segmentation
from .model import LoadedModel
from .postprocessing import binarize, channels_to_labels, nested_consistency, save_segmentation, verify_exported_segmentation
from .preprocessing import build_model_input
from .quality_control import input_checks, output_checks, qc_report
from .reporting import build_case_report
from . import visualization as viz

SEG_NAME = "segmentation_pred.nii.gz"
DATASET_SOURCE_PATH = config.MANIFEST_DIR / "dataset_source.json"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return config.relpath(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _clean_nans(o):
    """NaN -> null, and absolute project paths -> project-relative (outputs stay portable)."""
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, str):
        return config.relativize_text(o)
    if isinstance(o, Path):
        return config.relpath(o)
    if isinstance(o, dict):
        return {k: _clean_nans(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nans(v) for v in o]
    return o


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_clean_nans(obj), indent=2, default=_json_default, ensure_ascii=False))


def environment_info() -> dict:
    import monai
    import torch
    info = {
        "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "monai": monai.__version__,
        "numpy": np.__version__, "nibabel": nib.__version__, "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": p.name, "gpu_total_memory_bytes": int(p.total_memory),
                     "gpu_compute_capability": f"{p.major}.{p.minor}", "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES")})
    return info


def dataset_provenance() -> dict:
    base = {"dataset": config.DATASET_NAME, "doi": config.DATASET_DOI, "official_url": config.DATASET_URL,
            "citation": config.DATASET_CITATION}
    if DATASET_SOURCE_PATH.exists():
        base.update(json.loads(DATASET_SOURCE_PATH.read_text()))
    return base


def _make_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"neuroguard.case.{log_path.parent.name}.{id(log_path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(sh)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


def make_report_images(mri_flair: np.ndarray, seg: np.ndarray, affine: np.ndarray, ref: np.ndarray | None,
                       measurements: dict, case_id: str) -> dict[str, bytes]:
    mri_ras, seg_ras = viz.to_ras(mri_flair, affine), viz.to_ras(seg, affine)
    zooms = viz.ras_zooms(affine)
    c = measurements["regions"]["WT"].get("centroid_voxel")
    if c is None and ref is not None and (ref > 0).any():
        c = np.argwhere(ref > 0).mean(axis=0).tolist()
    center = viz.voxel_to_ras_index(c, affine, seg.shape) if c is not None else [s // 2 for s in mri_ras.shape]
    images = {"triplanar": viz.triplanar_png(mri_ras, seg_ras, zooms, center, f"{case_id} — FLAIR + AI segmentation")}
    if ref is not None:
        images["comparison"] = viz.triplanar_png(mri_ras, seg_ras, zooms, center, f"{case_id} — AI (top) vs reference (bottom)",
                                                 ref_ras=viz.to_ras(ref, affine))
    return images


def evaluate_against_reference(validation, seg: np.ndarray, affine: np.ndarray) -> tuple[dict, np.ndarray | None]:
    if not validation.label_path:
        return {"performed": False, "reason": "no reference segmentation available"}, None
    if not validation.label_compatible:
        return {"performed": False, "reason": f"reference label excluded: {validation.label_message}"}, None
    ref = load_label(validation.label_path).data.astype(np.uint8)
    metrics = evaluate_segmentation(seg, ref, affine)
    return {
        "performed": True, "reference_path": validation.label_path, "reference_type": validation.label_type,
        "reference_provenance": LABEL_PROVENANCE.get(validation.label_type, validation.label_type),
        "reference_manually_verified": validation.label_type == "GlistrBoost_ManuallyCorrected",
        "reference_label_values": validation.label_values, "metrics": metrics,
        "independence_status": INDEPENDENCE_STATUS, "leakage_warning": LEAKAGE_WARNING,
        "conventions": (f"Dice=NaN if both empty; HD95=NaN if either empty; NSD@{config.NSD_TOLERANCE_MM:g}mm NaN if both empty, "
                        "0 if exactly one empty; rel. volume error NaN if reference empty"),
    }, ref


def run_case(case: CaseFiles, model: LoadedModel, output_dir: Path | str, settings: InferenceSettings | None = None,
             export_stl: bool = True, progress=None) -> dict:
    """Run the full pipeline on one case and write all outputs into ``output_dir``."""
    progress = progress or (lambda step, frac: None)
    t_start = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = _make_logger(out / "inference_log.txt")
    warnings: list[str] = list(model.warnings)
    try:
        log.info("Case %s (session %s) -> %s", case.case_id, case.session_id, config.relpath(out))
        progress("Validating input", 0.05)
        t0 = time.perf_counter()
        validation = validate_case(case)
        in_qc = input_checks(validation)
        t_validate = time.perf_counter() - t0
        log.info("Validation status: %s (%s)", validation.status, "; ".join(validation.errors + validation.warnings) or "ok")
        if validation.status == "INVALID":
            raise ValueError(f"input validation failed: {'; '.join(validation.errors)}")
        warnings.extend(validation.warnings)

        progress("Loading & preprocessing MRI", 0.15)
        t0 = time.perf_counter()
        vols = load_case_images(case)
        image, pre_meta = build_model_input(vols)
        t_pre = time.perf_counter() - t0
        ref_vol = vols[config.MODEL_CHANNEL_ORDER[0]]
        affine, shape = ref_vol.affine, ref_vol.shape
        log.info("Input tensor [1, %s] built in %.2fs", ", ".join(map(str, image.shape)), t_pre)

        progress("Running AI inference on GPU", 0.35)
        settings = settings or InferenceSettings()
        res = run_inference(model, image, settings)
        warnings.extend(res.warnings)
        log.info("Inference %.3fs on %s (%s), peak VRAM %s MiB", res.inference_time_s, res.gpu_name or res.device, res.precision,
                 f"{res.peak_vram_bytes / 2**20:.0f}" if res.peak_vram_bytes else "n/a")

        progress("Post-processing & export", 0.65)
        t0 = time.perf_counter()
        binary = binarize(res.probabilities)
        seg = channels_to_labels(binary)
        nested = nested_consistency(binary)
        prob_summary = {r: {"max": float(res.probabilities[i].max()), "voxels_ge_0.5": int(binary[i].sum())}
                        for i, r in enumerate(config.OUTPUT_CHANNELS)}
        del binary
        seg_path = save_segmentation(seg, ref_vol.path, out / SEG_NAME)
        export_check = verify_exported_segmentation(seg_path, shape, affine, seg)
        t_post = time.perf_counter() - t0
        log.info("Saved %s; reload check ok=%s labels=%s", seg_path.name, export_check["ok"], export_check["label_values"])

        progress("Measuring & evaluating", 0.75)
        brain = np.any(np.stack([v.data != 0 for v in vols.values()]), axis=0)
        meas = measure_segmentation(seg, affine, brain_mask=brain)
        evaluation, ref = evaluate_against_reference(validation, seg, affine)
        if evaluation["performed"]:
            log.info("Dice WT/TC/ET = %s", ", ".join(f"{evaluation['metrics'][r]['dice']:.3f}" for r in config.REGIONS))
        else:
            log.info("Evaluation not performed: %s", evaluation["reason"])

        provenance = model.provenance()
        out_qc = output_checks(seg, meas, shape, export_check, nested, provenance)
        qc = qc_report(in_qc, out_qc)
        log.info("QC overall: %s", qc["overall_status"])

        stl_path = None
        if export_stl and meas["regions"]["WT"]["voxel_count"] > 0:
            try:
                meshes = {r: viz.mask_mesh(m, affine, step=1) for r, m in
                          {"WT": seg > 0, "TC": np.isin(seg, (1, 4)), "ET": seg == 4}.items()}
                stl_path = viz.export_stl(meshes, out / "segmentation_mesh.stl")
            except Exception as exc:  # STL is optional
                warnings.append(f"STL export failed: {exc}")

        progress("Writing report", 0.9)
        total = time.perf_counter() - t_start
        inference_metrics = {
            "case_id": case.case_id, "ai_inference_performed": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "input_shape_bcxyz": [1, *image.shape], "output_shape": list(seg.shape),
            "output_label_values": export_check["label_values"], "gpu_name": res.gpu_name, "device": res.device,
            "precision": res.precision, "inference_settings": res.settings, "fallback_used": res.fallback_used,
            "model_load_time_s": model.load_time_s, "validation_time_s": t_validate, "preprocessing_time_s": t_pre,
            "inference_time_s": res.inference_time_s, "output_transfer_time_s": res.transfer_time_s,
            "postprocessing_export_time_s": t_post, "total_case_time_s": total,
            "peak_vram_bytes": res.peak_vram_bytes, "peak_vram_reserved_bytes": res.peak_vram_reserved_bytes,
            "probability_summary": prob_summary, "nested_consistency": nested, "warnings": warnings,
        }
        record = {
            "case_id": case.case_id, "session_id": case.session_id,
            "inference_metrics": inference_metrics, "preprocessing_metadata": pre_meta,
            "model_provenance": provenance, "measurements": meas, "qc": qc, "evaluation": evaluation,
            "dataset_provenance": dataset_provenance(), "validation": validation.to_dict(),
        }
        write_json(out / "inference_metrics.json", inference_metrics)
        write_json(out / "preprocessing_metadata.json", pre_meta)
        write_json(out / "model_provenance.json", provenance)
        write_json(out / "measurements.json", meas)
        pd.DataFrame([{"case_id": case.case_id, **flatten_measurements(meas)}]).to_csv(out / "measurements.csv", index=False)
        write_json(out / "qc.json", qc)
        write_json(out / "evaluation.json", evaluation)
        if evaluation["performed"]:
            pd.DataFrame([{"case_id": case.case_id, **flatten_metrics(evaluation["metrics"])}]).to_csv(out / "evaluation.csv", index=False)
        write_json(out / "input_validation.json", validation.to_dict())
        write_json(out / "run_manifest.json", {
            "case_id": case.case_id, "session_id": case.session_id, "environment": environment_info(),
            "dataset": dataset_provenance(), "input_files": {m: str(p) for m, p in case.modalities.items()},
            "reference_label": validation.label_path, "model": provenance,
            "preprocessing_version": pre_meta["preprocessing_version"], "inference_settings": res.settings,
            "threshold": config.PRED_THRESHOLD, "evaluation_settings": evaluation.get("conventions"),
            "seed": config.SEED, "determinism_note": "GPU trilinear upsampling / cuDNN kernels may be non-deterministic",
            "outputs": sorted(p.name for p in out.iterdir()),
        })
        images = make_report_images(vols["flair"].data, seg, affine, ref, meas, case.case_id)
        (out / "overlay_triplanar.png").write_bytes(images["triplanar"])
        report_html = build_case_report(case.case_id, record, images)
        (out / "report.html").write_text(report_html, encoding="utf-8")
        config.REPORTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (config.REPORTS_OUTPUT_DIR / f"{case.case_id}_report.html").write_text(report_html, encoding="utf-8")
        record["paths"] = {"segmentation": str(seg_path), "report": str(out / "report.html"),
                           "stl": str(stl_path) if stl_path else None, "output_dir": str(out)}
        log.info("Done in %.2fs", time.perf_counter() - t_start)
        progress("Done", 1.0)
        return record
    except Exception as exc:
        log.exception("Case failed: %s", exc)
        raise
    finally:
        _close_logger(log)


def load_case_result(output_dir: Path | str) -> dict | None:
    """Reload a previously computed case result (no inference)."""
    out = Path(output_dir)
    if not (out / SEG_NAME).exists() or not (out / "inference_metrics.json").exists():
        return None
    rec = {}
    for key, fn in (("inference_metrics", "inference_metrics.json"), ("preprocessing_metadata", "preprocessing_metadata.json"),
                    ("model_provenance", "model_provenance.json"), ("measurements", "measurements.json"),
                    ("qc", "qc.json"), ("evaluation", "evaluation.json"), ("validation", "input_validation.json")):
        p = out / fn
        rec[key] = json.loads(p.read_text()) if p.exists() else None
    rec["paths"] = {"segmentation": str(out / SEG_NAME), "report": str(out / "report.html") if (out / "report.html").exists() else None,
                    "stl": str(out / "segmentation_mesh.stl") if (out / "segmentation_mesh.stl").exists() else None,
                    "output_dir": str(out)}
    return rec
