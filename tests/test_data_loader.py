import numpy as np
import pytest

from neuroguard.data_loader import case_from_dir, classify_file, discover_cases, load_label, load_nifti


@pytest.mark.parametrize("name,expected", [
    ("TCGA-CS-4942_1997.02.22_t1.nii.gz", ("modality", "t1")),
    ("TCGA-CS-4942_1997.02.22_t1Gd.nii.gz", ("modality", "t1ce")),
    ("TCGA-CS-4942_1997.02.22_t2.nii.gz", ("modality", "t2")),
    ("TCGA-CS-4942_1997.02.22_flair.nii.gz", ("modality", "flair")),
    ("TCGA-CS-4942_1997.02.22_GlistrBoost.nii.gz", ("label", "GlistrBoost")),
    ("TCGA-CS-4942_1997.02.22_GlistrBoost_ManuallyCorrected.nii.gz", ("label", "GlistrBoost_ManuallyCorrected")),
    ("BraTS19_2013_10_1_t1ce.nii.gz", ("modality", "t1ce")),
    ("BraTS19_2013_10_1_seg.nii.gz", ("label", "BraTS_seg")),
])
def test_classify_file(name, expected):
    parsed = classify_file(name)
    assert parsed is not None and parsed[2:] == expected


def test_t1_never_confused_with_t1gd():
    assert classify_file("TCGA-CS-4942_1997.02.22_t1.nii.gz")[3] == "t1"
    assert classify_file("TCGA-CS-4942_1997.02.22_t1Gd.nii.gz")[3] == "t1ce"
    assert classify_file("TCGA-CS-4942_1997.02.22_t1_extra.nii.gz") is None
    assert classify_file("notes.txt") is None


def test_discovery_nested_and_preferred_label(make_case, tmp_path):
    make_case("TCGA-AA-0001", subdir="a/b/c")
    make_case("TCGA-AA-0002", subdir="d")
    cases = discover_cases(tmp_path)
    assert [c.case_id for c in cases] == ["TCGA-AA-0001", "TCGA-AA-0002"]
    c = cases[0]
    assert c.modalities_complete and not c.errors
    path, kind = c.preferred_label()
    assert kind == "GlistrBoost_ManuallyCorrected" and "ManuallyCorrected" in path.name


def test_multiple_sessions_not_mixed(make_case, tmp_path):
    make_case("TCGA-AA-0003", session="2000.01.01", subdir="s1")
    make_case("TCGA-AA-0003", session="2001.05.05", subdir="s2")
    cases = discover_cases(tmp_path)
    assert len(cases) == 2
    assert {c.case_id for c in cases} == {"TCGA-AA-0003_2000.01.01", "TCGA-AA-0003_2001.05.05"}
    for c in cases:
        assert all(c.session_id in p.name for p in c.modalities.values())


def test_missing_modality_reported(make_case):
    d = make_case("TCGA-AA-0004")
    next(d.glob("*_t2.nii.gz")).unlink()
    c = case_from_dir(d)
    assert not c.modalities_complete and c.missing_modalities == ["t2"]


def test_load_nifti_preserves_voxel_order(make_case):
    d = make_case("TCGA-AA-0005")
    v = load_nifti(next(d.glob("*_flair.nii.gz")))
    assert v.shape == (32, 32, 24) and v.data.dtype == np.float32
    assert v.axcodes == ("L", "P", "S")
    lab = load_label(next(d.glob("*_GlistrBoost.nii.gz")))
    assert set(np.unique(lab.data)) == {0, 1, 2, 4}


def test_real_case_modalities(real_case):
    assert real_case.modalities_complete
    assert real_case.modalities["t1"].name.endswith("_t1.nii.gz")
    assert real_case.modalities["t1ce"].name.endswith("_t1Gd.nii.gz")
    v = load_nifti(real_case.modalities["flair"])
    assert v.shape == (240, 240, 155)
