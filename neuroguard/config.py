"""Central configuration for NeuroGuard 3D.

Paths are resolved from environment variables (optionally loaded from a local
``.env`` file) with project-relative defaults. Model-specific inference values are
NOT hard-coded here as truth: they are read from the downloaded MONAI bundle's
``configs/inference.json`` by :mod:`neuroguard.model_registry`; the constants below
are only the expected reference values used for verification.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing env vars take precedence."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def relpath(p) -> str:
    """Project-relative POSIX path for anything inside PROJECT_ROOT (other paths are returned unchanged).

    Used for every path written to outputs/manifests, so the project folder can be moved or copied.
    """
    if p is None or p == "":
        return "" if p == "" else None
    path = Path(p)
    try:
        r = path.resolve().relative_to(PROJECT_ROOT.resolve()) if path.is_absolute() else path
    except ValueError:
        return str(p)
    return r.as_posix() or "."


def resolve(p) -> Path:
    """Absolute path for a stored (project-relative or absolute) path; independent of the current directory."""
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


_ROOT_STR = str(PROJECT_ROOT.resolve())


def relativize_text(text: str) -> str:
    """Replace absolute project paths inside free text (log lines, error messages, tracebacks) by relative ones."""
    if not isinstance(text, str) or _ROOT_STR not in text:
        return text
    return text.replace(_ROOT_STR + "/", "").replace(_ROOT_STR, ".")


DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = _path_from_env("DATASET_DIR", DATA_DIR / "raw" / "BraTS-TCGA-LGG")
MANIFEST_DIR = DATA_DIR / "manifests"
MANIFEST_PATH = MANIFEST_DIR / "dataset_manifest.csv"
MODEL_BUNDLE_DIR = _path_from_env("MODEL_BUNDLE_DIR", PROJECT_ROOT / "assets" / "monai_bundle")
MODEL_REGISTRY_PATH = PROJECT_ROOT / "assets" / "model_registry.json"
OUTPUT_DIR = _path_from_env("OUTPUT_DIR", PROJECT_ROOT / "outputs")
CASES_OUTPUT_DIR = OUTPUT_DIR / "cases"
EVAL_OUTPUT_DIR = OUTPUT_DIR / "evaluation"
REPORTS_OUTPUT_DIR = OUTPUT_DIR / "reports"
DATASET_QC_SUMMARY_PATH = OUTPUT_DIR / "dataset_qc_summary.csv"
SUITE_OUTPUT_DIR = OUTPUT_DIR / "evaluation_suite"   # audit, stress test, benchmark, external, report

# --------------------------------------------------------------------------------------
# Dataset conventions
# --------------------------------------------------------------------------------------
DATASET_NAME = "BraTS-TCGA-LGG"
DATASET_DOI = "10.7937/K9/TCIA.2017.GJQ7R0EF"
DATASET_URL = "https://www.cancerimagingarchive.net/analysis-result/brats-tcga-lgg/"
DATASET_CITATION = (
    "Bakas S, et al. Advancing The Cancer Genome Atlas glioma MRI collections with expert "
    "segmentation labels and radiomic features. Scientific Data 4:170117 (2017). "
    "doi:10.1038/sdata.2017.117"
)

# Internal modality keys. Model channel order (MONAI bundle metadata channel_def):
# 0: T1c (T1-Gd), 1: T1, 2: T2, 3: FLAIR
MODALITIES = ("t1ce", "t1", "t2", "flair")
MODEL_CHANNEL_ORDER = ("t1ce", "t1", "t2", "flair")
MODALITY_DISPLAY = {"t1ce": "T1-Gd (T1ce)", "t1": "T1", "t2": "T2", "flair": "FLAIR"}

# BraTS exclusive label ontology (verified against Bakas et al. 2017 / BraTS docs)
BRATS_LABELS = {0: "Background", 1: "NCR/NET (necrotic / non-enhancing core)", 2: "Edema (ED)", 4: "Enhancing tumor (ET)"}
VALID_LABEL_VALUES = frozenset(BRATS_LABELS)

# Nested evaluation regions
REGIONS = ("WT", "TC", "ET")
REGION_NAMES = {"WT": "Whole Tumor", "TC": "Tumor Core", "ET": "Enhancing Tumor"}
REGION_NAMES_VI = {"WT": "Toàn bộ khối u (WT)", "TC": "Lõi u (TC)", "ET": "U ngấm thuốc (ET)"}
# Consistent region colours (RGB 0-255) across 2D, 3D, charts and reports.
# Validated categorical slots 1-3 (dark mode, all-pairs CVD-safe): blue / orange / aqua.
REGION_COLORS = {"WT": (51, 140, 237), "TC": (231, 102, 36), "ET": (0, 168, 136)}
LABEL_COLORS = {2: (51, 140, 237), 1: (231, 102, 36), 4: (0, 168, 136)}  # ED / NCR-NET / ET

# --------------------------------------------------------------------------------------
# Expected model reference values (verified at runtime against the bundle config)
# --------------------------------------------------------------------------------------
EXPECTED_MODEL_REPO = "MONAI/brats_mri_segmentation"
EXPECTED_NETWORK = {
    "_target_": "SegResNet",
    "blocks_down": [1, 2, 2, 4],
    "blocks_up": [1, 1, 1],
    "init_filters": 16,
    "in_channels": 4,
    "out_channels": 3,
    "dropout_prob": 0.2,
}
OUTPUT_CHANNELS = ("TC", "WT", "ET")  # bundle metadata pred channel_def
# Normalized Surface Dice tolerance (mm). Pre-specified before NSD results were seen: 1 mm = one voxel of the
# BraTS 1 mm grid, the strictest commonly used tolerance. Not tuned on any evaluation result.
NSD_TOLERANCE_MM = 1.0
PRED_THRESHOLD = 0.5  # bundle postprocessing AsDiscreted(threshold=0.5) -> x >= 0.5

# --------------------------------------------------------------------------------------
# QC heuristics (engineering thresholds, NOT clinically validated)
# --------------------------------------------------------------------------------------
QC_THRESHOLDS = {
    "affine_atol_mm": 1e-3,            # max abs difference between affines of modalities
    "min_brain_voxels": 100_000,        # nonzero voxels expected in a skull-stripped brain
    "min_wt_volume_cm3": 0.5,           # smaller WT than this -> REVIEW
    "max_wt_volume_cm3": 400.0,         # larger WT than this -> REVIEW
    "max_wt_brain_fraction": 0.5,       # WT > 50% of brain volume -> REVIEW
    "max_components_review": 5,         # more WT components than this -> REVIEW
    "min_component_voxels": 10,         # components smaller than this are counted as "tiny"
    "nested_violation_fraction": 0.01,  # >1% of TC outside WT / ET outside TC (raw channels) ...
    "nested_violation_min_voxels": 100, # ... AND more than this many voxels -> REVIEW
    "intensity_nonzero_min_frac": 0.02, # fraction of nonzero voxels per modality
    "reference_outside_brain_max_frac": 0.05,  # reference tumour voxels outside the brain mask (QC >= 1.1)
}

SEED = 0
BOOTSTRAP_SEED = 20261204
BOOTSTRAP_RESAMPLES = 10_000
# Pre-specified definition of a "segmentation failure" used to score prediction-error detection
# (fixed before the stress test was run; engineering definition, not a clinical one).
FAILURE_DEFINITION = {"region": "WT", "dice_below": 0.80}
