"""BraTS-Africa (BraTS 2023 SSA naming) support: discovery, cohorts, label harmonization, metrics.

This module adds BraTS 2023-style data to NeuroGuard without changing the BraTS-TCGA-LGG
path (``data_loader`` / ``dataset_validation``), which stays as it was.

File naming (verified on the extracted TCIA package)::

    <...>/95_Glioma/BraTS-SSA-00002-000/BraTS-SSA-00002-000-{t1c,t1n,t2w,t2f,seg}.nii.gz
    <...>/51_OtherNeoplasms/BraTS-SSA-00xxx-000/...

Modality -> model channel mapping. This is an explicit table, not alphabetical sorting.
The model's channel order comes from bundle metadata ``channel_def``:
0 T1c, 1 T1, 2 T2, 3 FLAIR.

=====  =========================  =============  =============
file   meaning                    internal key   model channel
=====  =========================  =============  =============
t1c    T1 contrast-enhanced       t1ce           0
t1n    T1 native (non-contrast)   t1             1
t2w    T2-weighted                t2             2
t2f    T2-FLAIR                   flair          3
=====  =========================  =============  =============

Label conventions:

* Model output (bundle Lambdad, BraTS 2018): 0 bg, 1 NCR/NET, 2 ED, 4 ET.
* BraTS 2023 reference: 0 bg, 1 NCR (necrotic core), 2 SNFH (surrounding FLAIR
  hyperintensity / edema), 3 ET (enhancing tumour).

Both are converted to the nested evaluation regions before any metric is computed:

    pred:  WT = {1,2,4}  TC = {1,4}  ET = {4}
    ref :  WT = {1,2,3}  TC = {1,3}  ET = {3}
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data_loader import CaseFiles, load_label
from .dataset_validation import geometry_compatible, validate_case
from .evaluation import region_metrics
from .measurements import voxel_spacing, voxel_volume_mm3
from .postprocessing import labels_to_regions

# --------------------------------------------------------------------------------------
# Dataset constants
# --------------------------------------------------------------------------------------
DATASET_NAME = "BraTS-Africa"
DATASET_DOI = "10.7937/v8h6-8x67"
DATASET_URL = "https://www.cancerimagingarchive.net/collection/BraTS-Africa/"
DATASET_PAPER_DOI = "10.1148/ryai.240528"
DATASET_LICENSE = "CC BY 4.0 (TCIA DataCite record also lists the 'NIH Controlled Data Access Policy')"
DATASET_CITATION = (
    "Adewole M, et al. The BraTS-Africa Dataset: Expanding the Brain Tumor Segmentation Data to Capture African "
    "Populations. Radiology: Artificial Intelligence (2025). doi:10.1148/ryai.240528. Data: TCIA doi:10.7937/v8h6-8x67"
)
# Facts from the DataCite record of doi:10.7937/v8h6-8x67 (retrieved 2026-12-05)
DATASET_DESCRIPTION = (
    "95 patients with glioma + 51 with other brain neoplasms; retrospective pre-operative mpMRI (T1, T1CE, T2, "
    "T2-FLAIR) from six diagnostic centres in Nigeria, acquired on 1.5T MRI between January 2010 and December 2022, "
    "pre-processed with the BraTS protocol; expert-annotated tumour sub-regions for all 146 cases."
)

# Unofficial mirror used on this host (TCIA unreachable). Approved by the user; see README.
MIRROR = {
    "repository": "https://huggingface.co/datasets/krohn/brats-africa",
    "repo_id": "krohn/brats-africa",
    "revision": "92a31dc194ce879447cf2cd4da88b477319873fe",
    "filename": "PKG - BraTS-Africa.zip",
    "size_bytes": 1687608118,
    "sha256": "eb2c34fa0f1a2380b37a8f84ed67f3429b7beebc01f532f2be9c734bc317b290",
    "independent_copy_same_sha256": "https://huggingface.co/datasets/Astride1/brats-africa (8fc1ab44ade844da9268faaa74740d036e9e544f)",
}
# Independent redistribution of the official BraTS 2023 SSA challenge *training* release
CHALLENGE_TRAINING_MIRROR = {
    "repo_id": "MedOtter/brats2023-ssa",
    "revision": "76608935145af0fb74a74b68f041471aa494f0f6",
    "release_folder": "ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2",
}

MODALITY_MAP = {"t1c": "t1ce", "t1n": "t1", "t2w": "t2", "t2f": "flair"}
MODALITY_MEANING = {"t1c": "T1 contrast-enhanced", "t1n": "T1 native", "t2w": "T2-weighted", "t2f": "T2-FLAIR"}
SEG_SUFFIX = "seg"
LABEL_KIND = "BraTS2023_seg"

# BraTS 2023+ IDs: BraTS-SSA-00002-000 (with timepoint) and BraTS-GoAT-00000 (GoAT 2024, no timepoint)
CASE_ID_RE = re.compile(r"^BraTS-[A-Za-z]+-\d{5}(?:-\d{3})?$")
FILE_RE = re.compile(r"^(?P<case>BraTS-[A-Za-z]+-\d{5}(?:-\d{3})?)-(?P<suffix>[A-Za-z0-9]+)\.nii(\.gz)?$")

# Cohorts
GLIOMA, OTHER, UNKNOWN = "presumed_glioma", "other_cns_neoplasm", "unknown_diagnosis"
COHORTS = (GLIOMA, OTHER, UNKNOWN)
PACKAGE_GROUP_RE = {GLIOMA: re.compile(r"^\d+_glioma$", re.I), OTHER: re.compile(r"^\d+_otherneoplasms?$", re.I)}

# Labels
REF2023_LABELS = {0: "Background", 1: "NCR (necrotic tumour core)", 2: "SNFH (surrounding FLAIR hyperintensity / edema)",
                  3: "ET (enhancing tumour)"}
PRED2018_LABELS = dict(config.BRATS_LABELS)
REF2023_VALID = frozenset(REF2023_LABELS)
PRED2018_VALID = frozenset(PRED2018_LABELS)
REGION_DEFINITIONS = {
    "prediction_BraTS2018": {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]},
    "reference_BraTS2023": {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]},
}

# Documented empty-mask convention (identical to neuroguard.evaluation)
EMPTY_CONVENTION = {
    "both_empty": "Dice = N/A (excluded from mean; BraTS-challenge convention of 1.0 reported separately), HD95 = N/A",
    "ref_empty_pred_nonempty": "Dice = 0, HD95 = N/A, sensitivity = N/A, precision = 0 -> case counted as ET false positive",
    "ref_nonempty_pred_empty": "Dice = 0, HD95 = N/A, sensitivity = 0, precision = N/A -> case counted as ET missed",
    "relative_volume_error": "N/A when reference volume is 0",
    "small_et": "no minimum-size rule: any ET voxel counts as ET present (reference and prediction alike)",
}
BRATS_HD95_EMPTY_PENALTY_MM = 373.13  # BraTS 2023 convention for one-empty cases; reported only as a sensitivity variant


class LabelError(ValueError):
    pass


# --------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------
@dataclass
class AfricaCase:
    files: CaseFiles
    package_group: str            # GLIOMA / OTHER / UNKNOWN from the official package folder
    package_folder: str           # e.g. "95_Glioma"
    unrecognized: list[str] = field(default_factory=list)

    @property
    def case_id(self) -> str:
        return self.files.case_id


def _package_group(path: Path, root: Path) -> tuple[str, str]:
    try:
        parts = path.resolve().relative_to(root.resolve()).parts
    except ValueError:
        parts = path.parts
    for p in parts:
        for cohort, rx in PACKAGE_GROUP_RE.items():
            if rx.match(p):
                return cohort, p
    return UNKNOWN, ""


def classify_africa_file(name: str) -> tuple[str, str, str] | None:
    """Return (case_id, kind, key) with kind 'modality' | 'label' | 'unknown', or None if not BraTS-2023 style."""
    m = FILE_RE.match(name)
    if not m:
        return None
    case, suffix = m.group("case"), m.group("suffix").lower()
    if suffix in MODALITY_MAP:
        return case, "modality", MODALITY_MAP[suffix]
    if suffix == SEG_SUFFIX:
        return case, "label", LABEL_KIND
    return case, "unknown", suffix


def discover_africa_cases(root: Path | str) -> list[AfricaCase]:
    """Recursively discover BraTS-2023-style cases. Duplicate case IDs are flagged, never merged."""
    root = Path(root)
    if not root.exists():
        return []
    by_dir: dict[tuple[str, Path], CaseFiles] = {}
    unknown: dict[tuple[str, Path], list[str]] = {}
    for path in sorted(root.rglob("*.nii*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        parsed = classify_africa_file(path.name)
        if parsed is None:
            continue
        cid, kind, key = parsed
        k = (cid, path.parent)
        cf = by_dir.setdefault(k, CaseFiles(case_id=cid, patient_id=cid, session_id=cid.rsplit("-", 1)[-1], directory=path.parent))
        if kind == "unknown":
            unknown.setdefault(k, []).append(path.name)
            continue
        if path.parent.name != cid:
            cf.errors.append(f"file {path.name} is not inside a folder named {cid} (found in {path.parent.name})")
        target = cf.modalities if kind == "modality" else cf.labels
        if key in target:
            cf.errors.append(f"duplicate {kind} '{key}': {target[key].name} and {path.name}")
            continue
        target[key] = path
    # duplicate case IDs in different directories -> error on every copy
    counts: dict[str, int] = {}
    for (cid, _d) in by_dir:
        counts[cid] = counts.get(cid, 0) + 1
    out = []
    for (cid, d), cf in by_dir.items():
        if counts[cid] > 1:
            others = [str(dd) for (c2, dd) in by_dir if c2 == cid and dd != d]
            cf.errors.append(f"duplicate case ID {cid} also found in: {others}")
        grp, folder = _package_group(d, root)
        out.append(AfricaCase(cf, grp, folder, unknown.get((cid, d), [])))
    return sorted(out, key=lambda c: (c.case_id, str(c.files.directory)))


# --------------------------------------------------------------------------------------
# Metadata (official scanner/diagnosis spreadsheet; optional)
# --------------------------------------------------------------------------------------
METADATA_ID_CANDIDATES = ("bratsid", "brats_id", "brats id", "subject id", "subject_id", "case_id", "caseid", "patient id",
                          "patientid", "id")
DIAGNOSIS_CANDIDATES = ("diagnosis", "dx", "tumor type", "tumour type", "histology", "category", "group")
CENTER_CANDIDATES = ("center", "centre", "site", "institution", "location", "study location", "hospital")
MANUFACTURER_CANDIDATES = ("manufacturer", "scanner manufacturer", "vendor", "scanner vendor")
MODEL_CANDIDATES = ("scanner model", "model", "scanner type", "scanner", "machine")
FIELD_CANDIDATES = ("field strength", "magnetic field strength", "tesla")


def _find_col(cols: list[str], candidates) -> str | None:
    low = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:
        for lc, c in low.items():
            if cand in lc:
                return c
    return None


def diagnosis_to_cohort(text) -> str:
    """Map a free-text diagnosis from the official metadata to a cohort. Unknown when unclear."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return UNKNOWN
    t = str(text).strip().lower()
    if not t or t in {"na", "n/a", "unknown", "-"}:
        return UNKNOWN
    if re.search(r"other|non[- ]?glioma|meningioma|metasta|lymphoma|schwannoma|pituitary|adenoma|medullo|craniophar", t):
        return OTHER
    if re.search(r"gliom|glioblastoma|\bgbm\b|astrocytoma|oligodendro|ependymoma|\blgg\b|\bhgg\b", t):
        return GLIOMA
    return UNKNOWN


def load_metadata(path: Path | str | None) -> tuple[pd.DataFrame | None, dict]:
    """Load the TCIA scanner/diagnosis sheet (csv/xlsx). Returns (df indexed by case_id, info)."""
    info: dict = {"path": str(path) if path else None, "loaded": False}
    if not path:
        info["reason"] = "no metadata file supplied"
        return None, info
    path = Path(path)
    if not path.exists():
        info["reason"] = f"metadata file not found: {path}"
        return None, info
    try:
        if path.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
    except Exception as exc:
        info["reason"] = f"could not read metadata: {type(exc).__name__}: {exc}"
        return None, info
    cols = list(df.columns)
    idc = _find_col(cols, METADATA_ID_CANDIDATES)
    if idc is None:
        info["reason"] = f"no case-ID column among {cols}"
        return None, info
    mapping = {"diagnosis": _find_col(cols, DIAGNOSIS_CANDIDATES), "center": _find_col(cols, CENTER_CANDIDATES),
               "manufacturer": _find_col(cols, MANUFACTURER_CANDIDATES), "scanner_model": _find_col(cols, MODEL_CANDIDATES),
               "field_strength": _find_col(cols, FIELD_CANDIDATES)}
    out = pd.DataFrame({"case_id": df[idc].astype(str).str.strip()})
    for k, c in mapping.items():
        out[f"meta_{k}"] = df[c] if c is not None else None
    dup = out["case_id"][out["case_id"].duplicated()].tolist()
    info.update({"loaded": True, "n_rows": int(len(df)), "id_column": idc, "column_mapping": mapping,
                 "duplicate_ids": dup, "sha256": sha256_file(path)})
    out = out.drop_duplicates("case_id", keep=False).set_index("case_id")
    return out, info


def assign_cohort(package_group: str, meta_row: dict | None) -> tuple[str, str, str]:
    """Return (cohort, source, note). Metadata wins if present; inconsistency -> UNKNOWN (reported)."""
    meta_cohort = diagnosis_to_cohort(meta_row.get("meta_diagnosis")) if meta_row else UNKNOWN
    if meta_row and meta_cohort != UNKNOWN:
        if package_group != UNKNOWN and package_group != meta_cohort:
            return UNKNOWN, "conflict", f"metadata says {meta_cohort} but package folder says {package_group}"
        return meta_cohort, "metadata_spreadsheet", ""
    if package_group != UNKNOWN:
        return package_group, "official_package_folder", "diagnosis group taken from the TCIA package folder name"
    return UNKNOWN, "none", "no metadata and no package grouping"


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------
def check_label_values(values, valid, what: str) -> None:
    bad = sorted(set(int(v) for v in values) - set(valid))
    if bad:
        raise LabelError(f"{what} contains unexpected label values {bad}; allowed {sorted(valid)}")


def ref2023_regions(ref: np.ndarray) -> dict[str, np.ndarray]:
    """BraTS 2023 exclusive labels -> nested WT/TC/ET masks (raises on unexpected labels)."""
    check_label_values(np.unique(ref), REF2023_VALID, "BraTS 2023 reference")
    return {"WT": np.isin(ref, (1, 2, 3)), "TC": np.isin(ref, (1, 3)), "ET": ref == 3}


def pred2018_regions(pred: np.ndarray) -> dict[str, np.ndarray]:
    """BraTS 2018 exclusive labels (model output) -> nested WT/TC/ET masks."""
    check_label_values(np.unique(pred), PRED2018_VALID, "model prediction")
    r = labels_to_regions(pred)
    return {"WT": np.isin(pred, (1, 2, 4)), "TC": r["TC"], "ET": r["ET"]}


def nesting_ok(regions: dict[str, np.ndarray]) -> bool:
    return bool(not (regions["ET"] & ~regions["TC"]).any() and not (regions["TC"] & ~regions["WT"]).any())


def evaluate_harmonized(pred_seg: np.ndarray, ref_seg: np.ndarray, pred_affine: np.ndarray, ref_affine: np.ndarray) -> dict:
    """WT/TC/ET metrics after harmonizing the 2018 prediction and the 2023 reference.

    Refuses to score when the voxel grids differ (shape or affine). Nothing is resampled.
    """
    ok, msg = geometry_compatible(pred_seg.shape, pred_affine, ref_seg.shape, ref_affine)
    if not ok:
        raise ValueError(f"prediction/reference geometry incompatible: {msg}")
    pr, rr = pred2018_regions(pred_seg), ref2023_regions(ref_seg)
    if not nesting_ok(pr) or not nesting_ok(rr):
        raise ValueError("nested region relationship ET ⊆ TC ⊆ WT violated")
    spacing = voxel_spacing(ref_affine)
    vv = voxel_volume_mm3(ref_affine)
    out = {r: region_metrics(pr[r], rr[r], spacing, vv) for r in config.REGIONS}
    for r in config.REGIONS:
        m = out[r]
        m["dice_brats_convention"] = 1.0 if m["both_empty"] else m["dice"]
        m["ref_present"] = m["tp"] + m["fn"] > 0
        m["pred_present"] = m["tp"] + m["fp"] > 0
    return out


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class AfricaValidation:
    case_id: str
    image_status: str                 # VALID / VALID_WITH_WARNINGS / INVALID (images only)
    errors: list[str]
    warnings: list[str]
    shape: tuple | None
    spacing: tuple | None
    axcodes: tuple | None
    affine: list | None
    dtypes: dict
    intensity: dict
    ref_path: str | None
    ref_status: str                   # valid / missing / invalid
    ref_message: str
    ref_label_values: list[int] | None
    ref_label_counts: dict | None
    ref_wt_voxels: int | None
    ref_et_present: bool | None

    def to_dict(self) -> dict:
        return asdict(self)


def validate_africa_case(case: AfricaCase) -> AfricaValidation:
    """Image validation (reusing NeuroGuard's validate_case) + BraTS 2023 reference validation."""
    v = validate_case(case.files, check_label=False)
    errors = list(v.errors)
    warnings = [w for w in v.warnings]
    if case.unrecognized:
        warnings.append(f"unrecognized files ignored: {case.unrecognized}")
    t1c = v.image_stats.get("t1ce", {})
    affine = None
    if case.files.modalities.get("t1ce") is not None and v.affine_valid:
        import nibabel as nib
        affine = np.asarray(nib.load(str(case.files.modalities["t1ce"])).affine).tolist()
    dtypes = {m: s.get("dtype") for m, s in v.image_stats.items()}
    intensity = {m: {"min": s.get("min"), "max": s.get("max"), "p99_nonzero": s.get("p99_nonzero"),
                     "nonzero_fraction": s.get("nonzero_fraction"), "nan": s.get("nan_count"), "inf": s.get("inf_count")}
                 for m, s in v.image_stats.items()}
    ref_path = case.files.labels.get(LABEL_KIND)
    ref_status, ref_msg, values, counts, wt_vox, et_present = "missing", "no reference segmentation found", None, None, None, None
    if ref_path is not None:
        try:
            lab = load_label(ref_path)
            vals, cnts = np.unique(lab.data, return_counts=True)
            values = [int(x) for x in vals]
            counts = {int(a): int(b) for a, b in zip(vals, cnts)}
            if v.shape is None or affine is None:
                ref_status, ref_msg = "invalid", "image geometry not verified; reference cannot be checked"
            else:
                ok, gmsg = geometry_compatible(v.shape, np.asarray(affine), lab.shape, lab.affine)
                if not ok:
                    ref_status, ref_msg = "invalid", f"reference geometry incompatible with images: {gmsg}"
                else:
                    try:
                        check_label_values(values, REF2023_VALID, "reference")
                        regs = ref2023_regions(lab.data)
                        if not nesting_ok(regs):
                            raise LabelError("nested relationship violated")
                        wt_vox = int(regs["WT"].sum())
                        et_present = bool(regs["ET"].any())
                        ref_status, ref_msg = "valid", "BraTS 2023 labels within {0,1,2,3}; geometry identical to images"
                        if wt_vox == 0:
                            warnings.append("reference contains no tumour voxels")
                    except LabelError as exc:
                        ref_status, ref_msg = "invalid", str(exc)
        except Exception as exc:
            ref_status, ref_msg = "invalid", f"unreadable reference: {type(exc).__name__}: {exc}"
    status = "INVALID" if errors else ("VALID_WITH_WARNINGS" if warnings else "VALID")
    return AfricaValidation(case.case_id, status, errors, warnings, v.shape, v.voxel_spacing, v.axcodes, affine, dtypes,
                            intensity, str(ref_path) if ref_path else None, ref_status, ref_msg, values, counts, wt_vox,
                            et_present)


# --------------------------------------------------------------------------------------
# Reproducibility helpers
# --------------------------------------------------------------------------------------
def config_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def state_dict_digest(module) -> str:
    """SHA256 over all parameter/buffer tensors (in-memory weight identity check)."""
    import torch
    h = hashlib.sha256()
    for k, t in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().to("cpu", torch.float32 if t.is_floating_point() else t.dtype).contiguous().numpy().tobytes())
    return h.hexdigest()
