import numpy as np

from neuroguard.data_loader import case_from_dir
from neuroguard.dataset_validation import validate_case
from neuroguard.measurements import measure_segmentation
from neuroguard.quality_control import FAIL, PASS, REVIEW, input_checks, output_checks, overall_status, qc_report

PROV = {"checkpoint_sha256": "ab" * 32, "checkpoint_is_registered_pretrained": True}
EXPORT_OK = {"ok": True, "shape_ok": True, "affine_ok": True, "labels_ok": True, "content_ok": True}


def names(checks):
    return {c.name: c.status for c in checks}


def test_input_checks_pass_and_missing(make_case):
    d = make_case("TCGA-AA-0020")
    checks = names(input_checks(validate_case(case_from_dir(d))))
    assert checks["modalities_present"] == PASS and checks["spatial_alignment"] == PASS
    next(d.glob("*_flair.nii.gz")).unlink()
    checks = names(input_checks(validate_case(case_from_dir(d))))
    assert checks["modalities_present"] == FAIL


def test_empty_segmentation_review():
    seg = np.zeros((20, 20, 20), np.uint8)
    c = output_checks(seg, measure_segmentation(seg, np.eye(4)), seg.shape, EXPORT_OK, None, PROV)
    assert names(c)["empty_segmentation"] == REVIEW


def test_bad_labels_and_shape_fail():
    seg = np.zeros((20, 20, 20), np.uint8)
    seg[5:10, 5:10, 5:10] = 3
    c = names(output_checks(seg, measure_segmentation(seg, np.eye(4)), (20, 20, 21), EXPORT_OK, None, PROV))
    assert c["label_values"] == FAIL and c["output_dimensions"] == FAIL


def test_many_components_review_and_missing_provenance():
    seg = np.zeros((40, 40, 40), np.uint8)
    for i in range(7):
        seg[i * 5:i * 5 + 3, 2:5, 2:5] = 2
    c = output_checks(seg, measure_segmentation(seg, np.eye(4)), seg.shape, None, None, None)
    n = names(c)
    assert n["wt_connected_components"] == REVIEW
    assert n["nifti_export"] == FAIL and n["model_provenance"] == FAIL
    assert overall_status(c) == FAIL
    rep = qc_report([], c)
    assert rep["overall_status"] == FAIL and "not clinically validated" in rep["disclaimer"]
