"""Case discovery and NIfTI loading.

Discovery is filename based and conservative:

* Files are grouped by (patient_id, session_id) parsed from the filename, so scans from
  different acquisition dates are never mixed into one case.
* Modality suffixes are matched *exactly* (case-insensitive) after the session token, so
  ``_t1`` is never confused with ``_t1Gd`` / ``_t1ce``.
* Duplicated modalities within one session are reported as an error rather than
  silently picking one.
* Arbitrarily nested directory layouts are supported (recursive search).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from . import config

NIFTI_RE = re.compile(r"\.nii(\.gz)?$", re.IGNORECASE)
# TCGA naming: TCGA-CS-4942_1997.02.22_t1Gd.nii.gz
TCGA_RE = re.compile(
    r"^(?P<patient>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})_(?P<session>\d{4}\.\d{2}\.\d{2})_(?P<suffix>.+?)\.nii(\.gz)?$",
    re.IGNORECASE,
)
# Generic BraTS-style naming: <ID>_<suffix>.nii.gz (e.g. BraTS19_2013_10_1_t1ce.nii.gz)
GENERIC_RE = re.compile(r"^(?P<patient>.+)_(?P<suffix>[^_]+?)\.nii(\.gz)?$", re.IGNORECASE)

MODALITY_SUFFIXES = {
    "t1": "t1",
    "t1gd": "t1ce", "t1ce": "t1ce", "t1c": "t1ce", "t1-gd": "t1ce", "t1post": "t1ce",
    "t2": "t2",
    "flair": "flair", "t2flair": "flair", "t2-flair": "flair",
}
LABEL_SUFFIXES = {
    "glistrboost_manuallycorrected": "GlistrBoost_ManuallyCorrected",
    "glistrboost": "GlistrBoost",
    "seg": "BraTS_seg",
}
# Provenance description for each reference label type
LABEL_PROVENANCE = {
    "GlistrBoost_ManuallyCorrected": "GLISTRboost automated segmentation, manually corrected/approved by expert neuroradiologist",
    "GlistrBoost": "GLISTRboost automated segmentation (NOT manually verified)",
    "BraTS_seg": "BraTS challenge reference segmentation",
}
LABEL_PREFERENCE = ("GlistrBoost_ManuallyCorrected", "BraTS_seg", "GlistrBoost")


@dataclass
class CaseFiles:
    case_id: str
    patient_id: str
    session_id: str
    directory: Path
    modalities: dict[str, Path] = field(default_factory=dict)
    labels: dict[str, Path] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    unrecognized: list[Path] = field(default_factory=list)

    @property
    def modalities_complete(self) -> bool:
        return all(m in self.modalities for m in config.MODALITIES)

    @property
    def missing_modalities(self) -> list[str]:
        return [m for m in config.MODALITIES if m not in self.modalities]

    def preferred_label(self) -> tuple[Path | None, str | None]:
        for kind in LABEL_PREFERENCE:
            if kind in self.labels:
                return self.labels[kind], kind
        return None, None


def classify_file(name: str) -> tuple[str, str, str, str] | None:
    """Return (patient_id, session_id, kind, key) or None.

    kind is "modality" or "label"; key is the modality key or label type.
    """
    if not NIFTI_RE.search(name):
        return None
    m = TCGA_RE.match(name)
    if m:
        patient, session, suffix = m.group("patient").upper(), m.group("session"), m.group("suffix")
    else:
        m = GENERIC_RE.match(name)
        if not m:
            return None
        patient, session, suffix = m.group("patient"), "", m.group("suffix")
    s = suffix.lower()
    if s in MODALITY_SUFFIXES:
        return patient, session, "modality", MODALITY_SUFFIXES[s]
    if s in LABEL_SUFFIXES:
        return patient, session, "label", LABEL_SUFFIXES[s]
    return None


def discover_cases(root: Path | str) -> list[CaseFiles]:
    """Recursively discover cases under ``root``."""
    root = Path(root)
    if not root.exists():
        return []
    cases: dict[tuple[str, str], CaseFiles] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not NIFTI_RE.search(path.name) or path.name.startswith("."):
            continue
        parsed = classify_file(path.name)
        if parsed is None:
            continue
        patient, session, kind, key = parsed
        ckey = (patient, session)
        if ckey not in cases:
            cases[ckey] = CaseFiles(case_id=patient, patient_id=patient, session_id=session, directory=path.parent)
        case = cases[ckey]
        if path.parent != case.directory:
            case.errors.append(f"Files of {patient}/{session} are spread across directories: {case.directory} and {path.parent}")
        target = case.modalities if kind == "modality" else case.labels
        if key in target and target[key] != path:
            case.errors.append(f"Duplicate {kind} '{key}': {target[key].name} and {path.name}")
            continue
        target[key] = path
    # Disambiguate case IDs when a patient has several sessions
    by_patient: dict[str, list[CaseFiles]] = {}
    for c in cases.values():
        by_patient.setdefault(c.patient_id, []).append(c)
    for plist in by_patient.values():
        if len(plist) > 1:
            for c in plist:
                c.case_id = f"{c.patient_id}_{c.session_id}" if c.session_id else c.case_id
    return sorted(cases.values(), key=lambda c: c.case_id)


def find_case(root: Path | str, case_id: str) -> CaseFiles | None:
    for c in discover_cases(root):
        if c.case_id == case_id:
            return c
    return None


def case_from_dir(case_dir: Path | str) -> CaseFiles:
    """Discover exactly one case inside ``case_dir``."""
    found = discover_cases(case_dir)
    if not found:
        raise FileNotFoundError(f"No recognisable MRI NIfTI files found in {case_dir}")
    if len(found) > 1:
        ids = ", ".join(c.case_id for c in found)
        raise ValueError(f"{case_dir} contains multiple cases/sessions ({ids}); point to a single case directory")
    return found[0]


# --------------------------------------------------------------------------------------
# NIfTI loading
# --------------------------------------------------------------------------------------
@dataclass
class Volume:
    path: Path
    data: np.ndarray            # float32 (images) or as-stored (labels)
    affine: np.ndarray
    header: nib.Nifti1Header
    zooms: tuple[float, ...]
    axcodes: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.data.shape)


def load_nifti(path: Path | str, dtype=np.float32, mmap: bool = False) -> Volume:
    """Load a NIfTI file without any reorientation or resampling.

    The voxel array is kept in on-disk index order, matching MONAI's NibabelReader as used
    by the bundle's ``LoadImaged`` (which also does not reorient).
    """
    path = Path(path)
    img = nib.load(str(path), mmap=mmap)
    if dtype is None:
        data = np.asanyarray(img.dataobj)  # stored values (scaling applied if scl_slope set)
    else:
        data = np.asarray(img.get_fdata(dtype=np.float32), dtype=dtype)
    affine = np.asarray(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    axcodes = tuple(nib.aff2axcodes(affine))
    return Volume(path=path, data=data, affine=affine, header=img.header, zooms=zooms, axcodes=axcodes)


def load_label(path: Path | str) -> Volume:
    """Load a label map, returning integer voxel values (rounded if stored as float)."""
    vol = load_nifti(path, dtype=None)
    data = np.asarray(vol.data)
    if np.issubdtype(data.dtype, np.floating):
        if not np.all(np.isfinite(data)):
            raise ValueError(f"Label map {path} contains NaN/Inf")
        rounded = np.rint(data)
        if np.max(np.abs(rounded - data)) > 1e-3:
            raise ValueError(f"Label map {path} contains non-integer values")
        data = rounded
    vol.data = data.astype(np.int16)
    return vol


def load_case_images(case: CaseFiles) -> dict[str, Volume]:
    if not case.modalities_complete:
        raise ValueError(f"Case {case.case_id} is missing modalities: {case.missing_modalities}")
    return {m: load_nifti(case.modalities[m]) for m in config.MODALITIES}
