"""QC stress-test harness: faults are detected, and source data is never modified.

Uses a real dataset case (skipped if absent) but only faults that are rejected before inference,
so no GPU/model is required here; the full GPU stress test is scripts/qc_stress_test.py.
"""
import hashlib

import pytest

from neuroguard.stress import perturbation_catalog, run_perturbation, select_cases

VALIDATION_LEVEL_FAULTS = ["missing_flair", "corrupt_gzip_t2", "random_bytes_t1", "truncated_nii_flair", "affine_shift_t2",
                           "affine_flip_t1", "affine_singular_all", "affine_nonfinite_all", "shape_mismatch_t2", "volume_4d_flair",
                           "nan_flair", "inf_t1", "zero_t1ce"]


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_catalog_ids_unique_and_expectations_valid():
    cat = perturbation_catalog()
    ids = [p.id for p in cat]
    assert len(ids) == len(set(ids))
    assert {p.expected for p in cat} <= {"FAIL", "REVIEW", "EXCLUDE_REFERENCE", "WARN_REFERENCE", "NONE"}
    assert {p.kind for p in cat} == {"technical_fault", "mask_fault", "degradation", "control"}


def test_select_cases_deterministic():
    xs = [type("C", (), {"case_id": f"c{i:02d}"})() for i in range(65)]
    a, b = select_cases(xs, 10), select_cases(list(reversed(xs)), 10)
    assert [c.case_id for c in a] == [c.case_id for c in b] and len(a) == 10
    assert a[0].case_id == "c00" and a[-1].case_id == "c64"


@pytest.mark.parametrize("pid", VALIDATION_LEVEL_FAULTS)
def test_fault_rejected_before_inference_and_source_untouched(real_case, tmp_path, pid):
    pert = {p.id: p for p in perturbation_catalog()}[pid]
    files = list(real_case.modalities.values()) + [real_case.preferred_label()[0]]
    before = {str(f): _sha(f) for f in files}
    row = run_perturbation(real_case, pert, model=None, work_root=tmp_path, seed=1)
    assert row["outcome"] == "rejected", row
    assert row["detected"] is True
    assert {str(f): _sha(f) for f in files} == before  # originals unchanged
    assert not any(tmp_path.iterdir())  # scratch copy removed


@pytest.mark.parametrize("pid,expected_label", [("mask_label3", "excluded"), ("mask_corrupt", "excluded"),
                                                ("mask_affine_shift", "excluded"), ("mask_empty", "accepted_with_warning")])
def test_mask_faults_handled_at_validation(real_case, tmp_path, pid, expected_label):
    """Mask handling is decided during validation (before any model use)."""
    from neuroguard.data_loader import case_from_dir
    from neuroguard.dataset_validation import validate_case
    from neuroguard.stress import PerturbContext
    import numpy as np
    pert = {p.id: p for p in perturbation_catalog()}[pid]
    ctx = PerturbContext(real_case, tmp_path, np.random.default_rng(0))
    pert.apply(ctx)
    v = validate_case(case_from_dir(ctx.finalize()))
    got = "excluded" if not v.label_compatible else ("accepted_with_warning" if any("no tumour" in w for w in v.warnings) else "accepted")
    assert got == expected_label, (v.label_message, v.warnings)
