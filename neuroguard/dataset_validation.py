"""Per-case input validation, reference-label verification and dataset manifest."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from . import config
from .data_loader import LABEL_PROVENANCE, CaseFiles, discover_cases, load_label


@dataclass
class ImageStats:
    path: str
    shape: tuple
    dtype: str
    zooms: tuple
    axcodes: tuple
    qform_code: int
    sform_code: int
    min: float
    max: float
    mean_nonzero: float
    std_nonzero: float
    p1_nonzero: float
    p99_nonzero: float
    nonzero_voxels: int
    nonzero_fraction: float
    nan_count: int
    inf_count: int
    readable: bool = True
    error: str = ""
    affine_ok: bool = True
    affine_error: str = ""


def affine_problems(affine: np.ndarray, zooms=None) -> str:
    """Return '' if the voxel-to-world matrix is usable, else a description of the defect."""
    A = np.asarray(affine, dtype=float)
    if A.shape != (4, 4) or not np.all(np.isfinite(A)):
        return "affine contains NaN/Inf"
    det = float(np.linalg.det(A[:3, :3]))
    if abs(det) < 1e-6:
        return f"affine is singular (det {det:.3g})"
    col = np.sqrt((A[:3, :3] ** 2).sum(axis=0))
    if np.any(col < 0.1) or np.any(col > 20.0):
        return f"implausible voxel size from affine {np.round(col, 3).tolist()} mm"
    return ""


def image_stats(path: Path) -> tuple[ImageStats, np.ndarray | None, np.ndarray | None]:
    """Read one image and compute header/intensity statistics. Returns (stats, data, affine)."""
    try:
        img = nib.load(str(path))
        data = img.get_fdata(dtype=np.float32)
        affine = np.asarray(img.affine, dtype=np.float64)
    except Exception as exc:  # corrupted / unreadable file
        return ImageStats(str(path), (), "", (), (), 0, 0, *(np.nan,) * 6, 0, 0.0, 0, 0, False, f"{type(exc).__name__}: {exc}"), None, None
    finite = np.isfinite(data)
    nz = data[finite & (data != 0)]
    aff_err = affine_problems(affine)
    axc = tuple(c if c is not None else "?" for c in nib.aff2axcodes(affine)) if not aff_err else ("?", "?", "?")
    stats = ImageStats(
        path=str(path),
        shape=tuple(int(s) for s in data.shape),
        dtype=str(img.get_data_dtype()),
        zooms=tuple(round(float(z), 6) for z in img.header.get_zooms()[:3]),
        axcodes=axc,
        qform_code=int(img.header["qform_code"]),
        sform_code=int(img.header["sform_code"]),
        min=float(np.min(data[finite])) if finite.any() else np.nan,
        max=float(np.max(data[finite])) if finite.any() else np.nan,
        mean_nonzero=float(nz.mean(dtype=np.float64)) if nz.size else np.nan,
        std_nonzero=float(nz.std(dtype=np.float64)) if nz.size else np.nan,
        p1_nonzero=float(np.percentile(nz, 1)) if nz.size else np.nan,
        p99_nonzero=float(np.percentile(nz, 99)) if nz.size else np.nan,
        nonzero_voxels=int(nz.size),
        nonzero_fraction=float(nz.size / data.size) if data.size else 0.0,
        nan_count=int(np.isnan(data).sum()),
        inf_count=int(np.isinf(data).sum()),
        affine_ok=not aff_err,
        affine_error=aff_err,
    )
    return stats, data, affine


def geometry_compatible(shape_a, affine_a, shape_b, affine_b, atol: float | None = None) -> tuple[bool, str]:
    """Spatial compatibility: identical voxel grid AND same voxel-to-world mapping."""
    atol = config.QC_THRESHOLDS["affine_atol_mm"] if atol is None else atol
    if tuple(shape_a[:3]) != tuple(shape_b[:3]):
        return False, f"shape mismatch {tuple(shape_a)} vs {tuple(shape_b)}"
    diff = float(np.max(np.abs(np.asarray(affine_a) - np.asarray(affine_b))))
    if not np.isfinite(diff):
        return False, "affine contains NaN/Inf"
    if diff > atol:
        return False, f"affine mismatch (max abs diff {diff:.4g} > {atol})"
    if nib.aff2axcodes(affine_a) != nib.aff2axcodes(affine_b):
        return False, "orientation mismatch"
    return True, f"compatible (max affine diff {diff:.2g})"


@dataclass
class CaseValidation:
    case_id: str
    session_id: str
    modalities_complete: bool
    missing_modalities: list[str]
    affine_valid: bool
    geometry_message: str
    shape: tuple | None
    voxel_spacing: tuple | None
    axcodes: tuple | None
    image_stats: dict[str, dict] = field(default_factory=dict)
    label_path: str | None = None
    label_type: str | None = None
    label_provenance: str | None = None
    label_values: list[int] | None = None
    label_compatible: bool = False
    label_message: str = ""
    available_label_types: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.errors:
            return "INVALID"
        if self.warnings:
            return "VALID_WITH_WARNINGS"
        return "VALID"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status
        return d


def verify_reference_label(label_path: Path, ref_shape, ref_affine) -> tuple[bool, list[int], str]:
    """Check that a reference mask uses the BraTS ontology {0,1,2,4} on the image grid."""
    try:
        lab = load_label(label_path)
    except Exception as exc:
        return False, [], f"unreadable label: {exc}"
    values = sorted(int(v) for v in np.unique(lab.data))
    ok_geom, msg = geometry_compatible(ref_shape, ref_affine, lab.shape, lab.affine)
    if not ok_geom:
        return False, values, f"label geometry incompatible with images: {msg}"
    bad = sorted(set(values) - set(config.VALID_LABEL_VALUES))
    if bad:
        return False, values, (
            f"unexpected label values {bad}; ontology ambiguous (e.g. legacy label 3) - excluded from evaluation "
            "until a documented mapping is verified")
    return True, values, "BraTS ontology {0,1,2,4} verified; geometry compatible"


def reference_plausibility(label_path: Path, case: CaseFiles) -> list[str]:
    """Content warnings for a reference mask that passed the ontology/geometry checks (QC >= 1.1)."""
    out = []
    lab = load_label(label_path).data
    tumour = lab > 0
    if not tumour.any():
        return ["reference mask contains no tumour labels (all background); Dice/sensitivity will be degenerate"]
    if "flair" in case.modalities:
        try:
            brain = np.asanyarray(nib.load(str(case.modalities["flair"])).dataobj) != 0
            if brain.shape == lab.shape:
                frac = float((tumour & ~brain).sum() / tumour.sum())
                if frac > config.QC_THRESHOLDS["reference_outside_brain_max_frac"]:
                    out.append(f"reference mask: {frac:.1%} of tumour voxels lie outside the brain (possible misregistration)")
        except Exception:
            pass
    return out


def validate_case(case: CaseFiles, check_label: bool = True) -> CaseValidation:
    v = CaseValidation(
        case_id=case.case_id, session_id=case.session_id, modalities_complete=case.modalities_complete,
        missing_modalities=case.missing_modalities, affine_valid=False, geometry_message="",
        shape=None, voxel_spacing=None, axcodes=None, available_label_types=sorted(case.labels),
    )
    v.errors.extend(case.errors)
    if not case.modalities_complete:
        v.errors.append(f"missing modalities: {', '.join(case.missing_modalities)}")
    ref = None
    geom_ok = True
    for m in config.MODALITIES:
        if m not in case.modalities:
            continue
        stats, data, affine = image_stats(case.modalities[m])
        v.image_stats[m] = asdict(stats)
        if not stats.readable:
            v.errors.append(f"{m}: unreadable ({stats.error})")
            geom_ok = False
            continue
        if len(stats.shape) != 3:
            v.errors.append(f"{m}: expected 3D volume, got shape {stats.shape}")
            geom_ok = False
            continue
        if not stats.affine_ok:
            v.errors.append(f"{m}: invalid voxel-to-world affine ({stats.affine_error})")
            geom_ok = False
            continue
        if stats.nan_count or stats.inf_count:
            v.errors.append(f"{m}: contains {stats.nan_count} NaN and {stats.inf_count} Inf voxels")
        if stats.nonzero_voxels == 0:
            v.errors.append(f"{m}: empty volume (all zeros)")
        elif stats.nonzero_fraction < config.QC_THRESHOLDS["intensity_nonzero_min_frac"]:
            v.warnings.append(f"{m}: only {stats.nonzero_fraction:.3%} nonzero voxels")
        if ref is None:
            ref = (m, stats.shape, affine, stats.zooms, stats.axcodes)
        else:
            ok, msg = geometry_compatible(ref[1], ref[2], stats.shape, affine)
            if not ok:
                geom_ok = False
                v.errors.append(f"{m} vs {ref[0]}: {msg}")
    if ref is not None:
        v.shape, v.voxel_spacing, v.axcodes = ref[1], ref[3], ref[4]
        if any(abs(z - 1.0) > 1e-3 for z in ref[3]):
            v.warnings.append(f"voxel spacing {ref[3]} differs from the 1 mm isotropic spacing the model was trained on")
    v.affine_valid = bool(ref is not None and geom_ok and case.modalities_complete)
    v.geometry_message = "all modalities share voxel grid and affine" if v.affine_valid else "geometry not verified"

    label_path, label_type = case.preferred_label()
    if label_path is not None:
        v.label_path, v.label_type = str(label_path), label_type
        v.label_provenance = LABEL_PROVENANCE.get(label_type, label_type)
        if label_type == "GlistrBoost":
            v.warnings.append("only automated GLISTRboost reference available (not manually corrected)")
        if check_label and ref is not None:
            ok, values, msg = verify_reference_label(label_path, ref[1], ref[2])
            v.label_compatible, v.label_values, v.label_message = ok, values, msg
            if not ok:
                v.warnings.append(f"reference label excluded: {msg}")
            else:
                v.warnings.extend(reference_plausibility(label_path, case))
    else:
        v.label_message = "no reference segmentation found"
    return v


MANIFEST_COLUMNS = [
    "case_id", "session_id", "t1_path", "t1ce_path", "t2_path", "flair_path",
    "reference_mask_path", "reference_mask_type", "shape", "voxel_spacing", "affine_valid",
    "modalities_complete", "label_available", "validation_status", "validation_message",
]


def build_manifest(dataset_dir: Path, project_root: Path | None = None) -> tuple[pd.DataFrame, list[CaseValidation]]:
    project_root = project_root or config.PROJECT_ROOT
    cases = discover_cases(dataset_dir)
    rows, validations = [], []

    def rel(p):
        if p is None:
            return ""
        p = Path(p)
        try:
            return str(p.resolve().relative_to(project_root.resolve()))
        except ValueError:
            return str(p)

    for case in cases:
        v = validate_case(case)
        validations.append(v)
        msgs = v.errors + v.warnings + ([v.label_message] if v.label_message else [])
        rows.append({
            "case_id": case.case_id,
            "session_id": case.session_id,
            "t1_path": rel(case.modalities.get("t1")),
            "t1ce_path": rel(case.modalities.get("t1ce")),
            "t2_path": rel(case.modalities.get("t2")),
            "flair_path": rel(case.modalities.get("flair")),
            "reference_mask_path": rel(v.label_path) if v.label_path else "",
            "reference_mask_type": v.label_type or "",
            "shape": "x".join(map(str, v.shape)) if v.shape else "",
            "voxel_spacing": "x".join(f"{z:g}" for z in v.voxel_spacing) if v.voxel_spacing else "",
            "affine_valid": v.affine_valid,
            "modalities_complete": v.modalities_complete,
            "label_available": bool(v.label_path) and v.label_compatible,
            "validation_status": v.status,
            "validation_message": " | ".join(msgs),
        })
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), validations


def qc_summary(df: pd.DataFrame, validations: list[CaseValidation]) -> pd.DataFrame:
    """Dataset-level QC summary as a (metric, value) table."""
    label_values = sorted({int(x) for v in validations for x in (v.label_values or [])})
    n_manual = sum(1 for v in validations if "GlistrBoost_ManuallyCorrected" in v.available_label_types)
    n_auto_only = sum(1 for v in validations if v.available_label_types == ["GlistrBoost"])
    shapes = df["shape"].value_counts().to_dict() if len(df) else {}
    spacings = df["voxel_spacing"].value_counts().to_dict() if len(df) else {}
    invalid_files = [f"{v.case_id}:{e}" for v in validations for e in v.errors if "unreadable" in e]
    rows = [
        ("total_discovered_cases", len(validations)),
        ("unique_patients", len({v.case_id.split('_')[0] for v in validations})),
        ("cases_all_4_modalities", int(df["modalities_complete"].sum()) if len(df) else 0),
        ("cases_missing_sequences", int((~df["modalities_complete"].astype(bool)).sum()) if len(df) else 0),
        ("cases_geometry_valid", int(df["affine_valid"].sum()) if len(df) else 0),
        ("cases_with_reference_segmentation", sum(1 for v in validations if v.label_path)),
        ("cases_with_manually_corrected_segmentation", n_manual),
        ("cases_with_only_automated_glistrboost", n_auto_only),
        ("cases_with_compatible_reference_label", sum(1 for v in validations if v.label_compatible)),
        ("cases_invalid", sum(1 for v in validations if v.status == "INVALID")),
        ("invalid_or_corrupted_files", "; ".join(invalid_files) if invalid_files else "none"),
        ("shape_distribution", json.dumps(shapes)),
        ("voxel_spacing_distribution", json.dumps(spacings)),
        ("orientation_distribution", json.dumps(pd.Series(["".join(v.axcodes) for v in validations if v.axcodes]).value_counts().to_dict())),
        ("unique_reference_label_values", json.dumps(label_values)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])
