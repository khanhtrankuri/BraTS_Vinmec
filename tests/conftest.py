import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuroguard import config  # noqa: E402
from neuroguard.data_loader import find_case  # noqa: E402

REAL_CASE_ID = "TCGA-CS-4942"
LPS_AFFINE = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 239.0], [0, 0, 1.0, 0], [0, 0, 0, 1]])


def write_nifti(path: Path, data, affine=LPS_AFFINE, dtype=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=dtype) if dtype else np.asarray(data)
    nib.save(nib.Nifti1Image(arr, affine), str(path))
    return path


@pytest.fixture
def make_case(tmp_path):
    """Synthetic software-test case (NOT medical data) with TCGA-style file names."""
    def _make(case="TCGA-AA-0001", session="2000.01.01", shape=(32, 32, 24), affines=None, labels=True, subdir="nested/x"):
        d = tmp_path / subdir / case
        rng = np.random.default_rng(0)
        brain = np.zeros(shape, bool)
        brain[4:-4, 4:-4, 3:-3] = True
        affines = affines or {}
        for suf in ("t1", "t1Gd", "t2", "flair"):
            img = np.where(brain, rng.uniform(100, 1000, shape), 0).astype(np.int16)
            write_nifti(d / f"{case}_{session}_{suf}.nii.gz", img, affines.get(suf, LPS_AFFINE))
        if labels:
            seg = np.zeros(shape, np.uint8)
            seg[10:20, 10:20, 8:16] = 2
            seg[12:18, 12:18, 10:14] = 1
            seg[14:16, 14:16, 11:13] = 4
            write_nifti(d / f"{case}_{session}_GlistrBoost.nii.gz", seg)
            write_nifti(d / f"{case}_{session}_GlistrBoost_ManuallyCorrected.nii.gz", seg)
        return d
    return _make


@pytest.fixture(scope="session")
def real_case():
    case = find_case(config.DATASET_DIR, REAL_CASE_ID)
    if case is None or not case.modalities_complete:
        pytest.skip(f"real dataset case {REAL_CASE_ID} not available under {config.DATASET_DIR}")
    return case


@pytest.fixture(scope="session")
def bundle_dir():
    if not (config.MODEL_BUNDLE_DIR / "models" / "model.pt").exists():
        pytest.skip("MONAI bundle not available")
    return config.MODEL_BUNDLE_DIR
