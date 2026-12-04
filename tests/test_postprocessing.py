import nibabel as nib
import numpy as np
import torch

from neuroguard.postprocessing import (binarize, channels_to_labels, labels_to_regions, nested_consistency,
                                       save_segmentation, verify_exported_segmentation)
from tests.conftest import LPS_AFFINE, write_nifti


def bundle_lambda(x):
    # verbatim from configs/inference.json postprocessing Lambdad
    return torch.where(x[[2]] > 0, 4, torch.where(x[[0]] > 0, 1, torch.where(x[[1]] > 0, 2, 0)))


def test_label_conversion_matches_bundle_lambda():
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 1, (3, 9, 9, 9)).astype(np.float32)
    probs[:, 0, 0, 0] = 0.5  # exactly at threshold -> positive (AsDiscrete uses >=)
    ours = channels_to_labels(binarize(probs))
    ref = bundle_lambda(torch.from_numpy(binarize(probs).astype(np.float32)))[0].numpy()
    np.testing.assert_array_equal(ours, ref)
    assert ours[0, 0, 0] == 4


def test_precedence():
    b = np.zeros((3, 4, 1, 1), bool)
    b[1, 0] = True                 # WT only -> 2
    b[[0, 1], 1] = True            # TC + WT -> 1
    b[:, 2] = True                 # all -> 4
    b[2, 3] = True                 # ET only (inconsistent) -> 4
    assert channels_to_labels(b).ravel().tolist() == [2, 1, 4, 4]


def test_nested_regions():
    seg = np.array([0, 1, 2, 4])
    r = labels_to_regions(seg)
    assert r["WT"].tolist() == [False, True, True, True]
    assert r["TC"].tolist() == [False, True, False, True]
    assert r["ET"].tolist() == [False, False, False, True]
    assert np.all(r["ET"] <= r["TC"]) and np.all(r["TC"] <= r["WT"])


def test_nested_consistency_counts():
    b = np.zeros((3, 10, 1, 1), bool)
    b[1, :5] = True     # WT 5
    b[0, 3:7] = True    # TC 4, 2 outside WT
    c = nested_consistency(b)
    assert c["tc_outside_wt_voxels"] == 2 and abs(c["tc_outside_wt_fraction"] - 0.5) < 1e-9


def test_export_preserves_geometry(tmp_path):
    aff = LPS_AFFINE.copy()
    aff[:3, :3] *= np.array([0.9, 1.1, 2.0])
    ref_path = write_nifti(tmp_path / "ref_t1Gd.nii.gz", np.ones((8, 9, 10), np.int16), aff)
    seg = np.zeros((8, 9, 10), np.uint8)
    seg[2:4, 2:5, 3:6] = 4
    seg[1, 1, 1] = 2
    out = save_segmentation(seg, ref_path, tmp_path / "pred.nii.gz")
    chk = verify_exported_segmentation(out, (8, 9, 10), aff, seg)
    assert chk["ok"] and chk["label_values"] == [0, 2, 4]
    img = nib.load(str(out))
    assert img.get_data_dtype() == np.uint8
    np.testing.assert_allclose(img.affine, nib.load(str(ref_path)).affine)
    assert nib.aff2axcodes(img.affine) == ("L", "P", "S")
