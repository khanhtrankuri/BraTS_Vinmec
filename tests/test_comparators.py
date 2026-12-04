"""External-method comparison interface (geometry guard, region mapping, paired self-test)."""
import numpy as np

from neuroguard.comparators import RAIDIONICS_DEFAULT_MAPPING, FolderPredictions, RaidionicsAdapter, RegionMapping, compare_methods, import_external_regions
from tests.conftest import LPS_AFFINE, write_nifti


def test_import_rejects_wrong_grid(tmp_path):
    p = write_nifti(tmp_path / "ext.nii.gz", np.ones((8, 8, 8), np.uint8))
    regs, msg = import_external_regions(p, RAIDIONICS_DEFAULT_MAPPING, (8, 8, 9), LPS_AFFINE)
    assert regs is None and "geometry" in msg
    shifted = LPS_AFFINE.copy()
    shifted[0, 3] += 1
    regs, msg = import_external_regions(p, RAIDIONICS_DEFAULT_MAPPING, (8, 8, 8), shifted)
    assert regs is None


def test_mapping_only_declared_regions(tmp_path):
    lab = np.zeros((8, 8, 8), np.uint8)
    lab[2:5, 2:5, 2:5] = 1
    p = write_nifti(tmp_path / "ext.nii.gz", lab)
    regs, msg = import_external_regions(p, RAIDIONICS_DEFAULT_MAPPING, (8, 8, 8), LPS_AFFINE)
    assert msg == "ok" and set(regs) == {"WT"} and regs["WT"].sum() == 27
    assert not RAIDIONICS_DEFAULT_MAPPING.verified
    assert set(RAIDIONICS_DEFAULT_MAPPING.not_comparable) == {"TC", "ET"}


def test_mapping_json_roundtrip(tmp_path):
    RAIDIONICS_DEFAULT_MAPPING.to_json(tmp_path / "m.json")
    assert RegionMapping.from_json(tmp_path / "m.json") == RAIDIONICS_DEFAULT_MAPPING


def test_raidionics_staging_uses_symlinks(real_case, tmp_path):
    rows = RaidionicsAdapter().stage([real_case], tmp_path)
    staged = tmp_path / "inputs" / real_case.case_id / "T0"
    links = list(staged.iterdir())
    assert len(links) == 2 and all(p.is_symlink() for p in links)
    assert (tmp_path / "configs" / f"{real_case.case_id}_main_config.ini").exists() and rows[0]["case_id"] == real_case.case_id


def test_selftest_identical_predictions_give_zero_difference(real_case):
    from neuroguard import config
    if not (config.CASES_OUTPUT_DIR / real_case.case_id / "segmentation_pred.nii.gz").exists():
        import pytest
        pytest.skip("NeuroGuard prediction not available")
    m = RegionMapping("self", {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]}, verified=True)
    df, summ = compare_methods([real_case], FolderPredictions("self", "segmentation_pred"), config.CASES_OUTPUT_DIR, m)
    assert df.loc[0, "status"] == "compared"
    for r in ("WT", "TC", "ET"):
        a, b = df.loc[0, f"{r}_dice_neuroguard"], df.loc[0, f"{r}_dice_self"]
        assert a == b or (np.isnan(a) and np.isnan(b))
