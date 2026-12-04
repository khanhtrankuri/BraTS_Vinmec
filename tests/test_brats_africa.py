"""Tests for the BraTS-Africa evaluation path (synthetic software fixtures + real data/GPU where available)."""
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from neuroguard import brats_africa as ba
from neuroguard import config
from tests.conftest import ROOT, write_nifti

sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_brats_africa as eva  # noqa: E402

RAS = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 239.0], [0, 0, 1.0, 0], [0, 0, 0, 1]])
EVAL_OUT = ROOT / "outputs" / "brats_africa_eval"
REAL_MANIFEST = EVAL_OUT / "manifests" / "dataset_manifest.csv"


def make_africa_case(root: Path, cid="BraTS-SSA-00001-000", group="95_Glioma", shape=(24, 24, 16), affine=RAS,
                     skip=(), seg=True, extra=()):
    d = root / "PKG - BraTS-Africa" / "BraTS-Africa" / group / cid
    rng = np.random.default_rng(1)
    brain = np.zeros(shape, bool)
    brain[3:-3, 3:-3, 2:-2] = True
    for suf in ("t1c", "t1n", "t2w", "t2f"):
        if suf in skip:
            continue
        write_nifti(d / f"{cid}-{suf}.nii.gz", np.where(brain, rng.uniform(50, 900, shape), 0).astype(np.float32), affine)
    if seg:
        s = np.zeros(shape, np.uint8)
        s[8:16, 8:16, 5:11] = 2
        s[10:14, 10:14, 6:10] = 1
        s[11:13, 11:13, 7:9] = 3
        write_nifti(d / f"{cid}-seg.nii.gz", s, affine)
    for name in extra:
        write_nifti(d / name, np.zeros(shape, np.uint8), affine)
    return d


# ------------------------------------------------------------------ dataset
def test_modality_mapping_is_explicit_not_alphabetical():
    assert ba.MODALITY_MAP == {"t1c": "t1ce", "t1n": "t1", "t2w": "t2", "t2f": "flair"}
    assert config.MODEL_CHANNEL_ORDER == ("t1ce", "t1", "t2", "flair")
    order = [next(k for k, v in ba.MODALITY_MAP.items() if v == m) for m in config.MODEL_CHANNEL_ORDER]
    assert order == ["t1c", "t1n", "t2w", "t2f"] != sorted(order)
    meta = json.loads((config.MODEL_BUNDLE_DIR / "configs" / "metadata.json").read_text()) \
        if (config.MODEL_BUNDLE_DIR / "configs" / "metadata.json").exists() else None
    if meta:
        cd = meta["network_data_format"]["inputs"]["image"]["channel_def"]
        assert [cd[str(i)].lower() for i in range(4)] == ["t1c", "t1", "t2", "flair"]


def test_recursive_discovery_and_package_groups(tmp_path):
    make_africa_case(tmp_path, "BraTS-SSA-00001-000", "95_Glioma")
    make_africa_case(tmp_path, "BraTS-SSA-00002-000", "51_OtherNeoplasms")
    make_africa_case(tmp_path / "deep" / "er", "BraTS-SSA-00003-000", "misc")
    cases = {c.case_id: c for c in ba.discover_africa_cases(tmp_path)}
    assert set(cases) == {"BraTS-SSA-00001-000", "BraTS-SSA-00002-000", "BraTS-SSA-00003-000"}
    assert cases["BraTS-SSA-00001-000"].package_group == ba.GLIOMA
    assert cases["BraTS-SSA-00002-000"].package_group == ba.OTHER
    assert cases["BraTS-SSA-00003-000"].package_group == ba.UNKNOWN
    c = cases["BraTS-SSA-00001-000"].files
    assert c.modalities["t1ce"].name.endswith("-t1c.nii.gz") and c.modalities["t1"].name.endswith("-t1n.nii.gz")
    assert c.modalities["flair"].name.endswith("-t2f.nii.gz") and c.labels[ba.LABEL_KIND].name.endswith("-seg.nii.gz")


def test_missing_sequence_detected(tmp_path):
    make_africa_case(tmp_path, skip=("t2f",))
    (case,) = ba.discover_africa_cases(tmp_path)
    assert case.files.missing_modalities == ["flair"]
    v = ba.validate_africa_case(case)
    assert v.image_status == "INVALID" and any("missing" in e for e in v.errors)


def test_duplicate_case_ids_flagged(tmp_path):
    make_africa_case(tmp_path, "BraTS-SSA-00009-000", "95_Glioma")
    make_africa_case(tmp_path, "BraTS-SSA-00009-000", "51_OtherNeoplasms")
    cases = ba.discover_africa_cases(tmp_path)
    assert len(cases) == 2 and all(any("duplicate case ID" in e for e in c.files.errors) for c in cases)


def test_unknown_suffix_not_used_as_modality(tmp_path):
    make_africa_case(tmp_path, extra=("BraTS-SSA-00001-000-t1.nii.gz",))
    (case,) = ba.discover_africa_cases(tmp_path)
    assert "t1" in case.unrecognized[0] and case.files.modalities["t1"].name.endswith("-t1n.nii.gz")


def test_metadata_matching_and_unknown(tmp_path):
    p = tmp_path / "meta.csv"
    pd.DataFrame({"BraTS ID": ["BraTS-SSA-00001-000", "BraTS-SSA-00002-000", "BraTS-SSA-00003-000"],
                  "Diagnosis": ["Glioblastoma", "Meningioma", ""], "Site": ["A", "B", "C"],
                  "Manufacturer": ["GE", "Siemens", "Toshiba"]}).to_csv(p, index=False)
    df, info = ba.load_metadata(p)
    assert info["loaded"] and info["column_mapping"]["center"] == "Site"
    assert ba.assign_cohort(ba.UNKNOWN, df.loc["BraTS-SSA-00001-000"].to_dict())[0] == ba.GLIOMA
    assert ba.assign_cohort(ba.UNKNOWN, df.loc["BraTS-SSA-00002-000"].to_dict())[0] == ba.OTHER
    assert ba.assign_cohort(ba.UNKNOWN, df.loc["BraTS-SSA-00003-000"].to_dict())[0] == ba.UNKNOWN
    # package folder used when metadata is missing; conflicts become unknown (never silently resolved)
    assert ba.assign_cohort(ba.GLIOMA, None)[:2] == (ba.GLIOMA, "official_package_folder")
    assert ba.assign_cohort(ba.GLIOMA, df.loc["BraTS-SSA-00002-000"].to_dict())[:2] == (ba.UNKNOWN, "conflict")
    assert ba.load_metadata(None)[0] is None and ba.load_metadata(tmp_path / "nope.xlsx")[0] is None


def test_diagnosis_not_inferred_from_case_id():
    assert ba.diagnosis_to_cohort("BraTS-SSA-00001-000") == ba.UNKNOWN
    assert ba.diagnosis_to_cohort(None) == ba.UNKNOWN


# ------------------------------------------------------------------ labels
def test_label_conventions():
    pred = np.array([0, 1, 2, 4])
    ref = np.array([0, 1, 2, 3])
    p, r = ba.pred2018_regions(pred), ba.ref2023_regions(ref)
    assert p["ET"].tolist() == [False, False, False, True]          # BraTS 2018 ET = 4
    assert r["ET"].tolist() == [False, False, False, True]          # BraTS 2023 ET = 3
    assert p["WT"].tolist() == r["WT"].tolist() == [False, True, True, True]
    assert p["TC"].tolist() == r["TC"].tolist() == [False, True, False, True]
    assert ba.nesting_ok(p) and ba.nesting_ok(r)


def test_invalid_labels_rejected():
    with pytest.raises(ba.LabelError):
        ba.ref2023_regions(np.array([0, 1, 4]))       # 4 is not a BraTS 2023 label
    with pytest.raises(ba.LabelError):
        ba.pred2018_regions(np.array([0, 3]))         # 3 is not a model output label
    with pytest.raises(ba.LabelError):
        ba.ref2023_regions(np.array([0, 5]))


def test_invalid_reference_labels_flagged_in_validation(tmp_path):
    d = make_africa_case(tmp_path)
    seg = d / "BraTS-SSA-00001-000-seg.nii.gz"
    arr = np.asanyarray(nib.load(str(seg)).dataobj).copy()
    arr[0, 0, 0] = 4
    write_nifti(seg, arr, RAS)
    (case,) = ba.discover_africa_cases(tmp_path)
    v = ba.validate_africa_case(case)
    assert v.ref_status == "invalid" and "unexpected label" in v.ref_message


# ------------------------------------------------------------------ evaluation
def _pair():
    ref = np.zeros((20, 20, 20), np.uint8)
    ref[5:15, 5:15, 5:15] = 2
    ref[7:13, 7:13, 7:13] = 1
    ref[9:11, 9:11, 9:11] = 3
    pred = np.where(ref == 3, 4, ref).astype(np.uint8)
    return pred, ref


def test_perfect_prediction_dice_one():
    pred, ref = _pair()
    m = ba.evaluate_harmonized(pred, ref, np.eye(4), np.eye(4))
    for r in config.REGIONS:
        assert m[r]["dice"] == pytest.approx(1.0) and m[r]["hd95_mm"] == pytest.approx(0.0)
        assert m[r]["sensitivity"] == 1 and m[r]["precision"] == 1 and m[r]["abs_volume_error_cm3"] == 0


def test_non_overlapping_dice_zero():
    ref = np.zeros((20, 20, 20), np.uint8)
    ref[2:6, 2:6, 2:6] = 2
    pred = np.zeros_like(ref)
    pred[12:16, 12:16, 12:16] = 2
    m = ba.evaluate_harmonized(pred, ref, np.eye(4), np.eye(4))
    assert m["WT"]["dice"] == 0 and m["WT"]["hd95_mm"] > 10 and m["WT"]["sensitivity"] == 0 and m["WT"]["precision"] == 0


def test_empty_mask_conventions():
    pred, ref = _pair()
    ref_noet = np.where(ref == 3, 1, ref).astype(np.uint8)
    pred_noet = np.where(pred == 4, 1, pred).astype(np.uint8)
    both = ba.evaluate_harmonized(pred_noet, ref_noet, np.eye(4), np.eye(4))["ET"]
    assert np.isnan(both["dice"]) and both["both_empty"] and both["dice_brats_convention"] == 1.0 and np.isnan(both["hd95_mm"])
    fp = ba.evaluate_harmonized(pred, ref_noet, np.eye(4), np.eye(4))["ET"]
    assert fp["dice"] == 0 and np.isnan(fp["hd95_mm"]) and np.isnan(fp["sensitivity"]) and fp["precision"] == 0
    assert not fp["ref_present"] and fp["pred_present"] and np.isnan(fp["rel_volume_error_pct"])
    fn = ba.evaluate_harmonized(pred_noet, ref, np.eye(4), np.eye(4))["ET"]
    assert fn["dice"] == 0 and np.isnan(fn["hd95_mm"]) and fn["sensitivity"] == 0 and np.isnan(fn["precision"])


def test_volume_and_hd95_use_physical_spacing():
    pred, ref = _pair()
    aff = np.diag([2.0, 1.0, 0.5, 1.0])
    m = ba.evaluate_harmonized(pred, ref, aff, aff)
    assert m["WT"]["ref_volume_cm3"] == pytest.approx(1000 * 2 * 1 * 0.5 / 1000)
    ref2 = np.zeros((30, 30, 30), np.uint8)
    ref2[10:20, 10:20, 10:20] = 2
    pred2 = np.zeros_like(ref2)
    pred2[13:23, 10:20, 10:20] = 2  # shifted 3 voxels along axis 0
    h1 = ba.evaluate_harmonized(pred2, ref2, np.eye(4), np.eye(4))["WT"]["hd95_mm"]
    h2 = ba.evaluate_harmonized(pred2, ref2, np.diag([2.0, 1, 1, 1]), np.diag([2.0, 1, 1, 1]))["WT"]["hd95_mm"]
    assert h1 == pytest.approx(3.0) and h2 == pytest.approx(6.0)


def test_shape_and_affine_mismatch_detected():
    pred, ref = _pair()
    with pytest.raises(ValueError, match="geometry"):
        ba.evaluate_harmonized(pred[:-1], ref, np.eye(4), np.eye(4))
    shifted = np.eye(4)
    shifted[0, 3] = 2.0
    with pytest.raises(ValueError, match="affine"):
        ba.evaluate_harmonized(pred, ref, np.eye(4), shifted)


def test_reference_mask_not_modified(tmp_path):
    pred, ref = _pair()
    p = write_nifti(tmp_path / "ref.nii.gz", ref, RAS)
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    arr = np.asanyarray(nib.load(str(p)).dataobj)
    ba.evaluate_harmonized(pred, arr, RAS, RAS)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before and np.array_equal(arr, ref)


def test_orientation_harmonization_roundtrip():
    x = np.random.default_rng(0).random((4, 6, 5, 3)).astype(np.float32)
    o = eva.layout_transform(RAS)
    y = eva.to_layout(x, o)
    assert np.array_equal(y[0], x[0, ::-1, ::-1, :])
    lab = (x[0] > 0.5).astype(np.uint8)
    assert np.array_equal(eva.invert_layout(eva.to_layout(lab, o), o, lab.shape), lab)


# ------------------------------------------------------------------ real data / inference
@pytest.fixture(scope="module")
def real_manifest():
    if not REAL_MANIFEST.exists():
        pytest.skip("BraTS-Africa manifest not available")
    return pd.read_csv(REAL_MANIFEST)


def test_real_manifest_counts_and_labels(real_manifest):
    m = real_manifest
    assert m.case_id.is_unique
    assert set(m.cohort) <= set(ba.COHORTS)
    for vals in m.reference_label_values.dropna():
        assert set(json.loads(vals)) <= {0, 1, 2, 3}
    assert (m.modalities_complete == True).all()  # noqa: E712


def test_real_checkpoint_frozen_inference(real_manifest, bundle_dir):
    import torch
    from neuroguard.data_loader import load_nifti
    from neuroguard.inference import InferenceSettings, run_inference
    from neuroguard.model import load_model
    from neuroguard.postprocessing import binarize, channels_to_labels, save_segmentation, verify_exported_segmentation
    from neuroguard.preprocessing import build_model_input
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    ckpt = bundle_dir / "models" / "model.pt"
    sha = ba.sha256_file(ckpt)
    model = load_model(bundle_dir, device="cuda:0")
    for p in model.network.parameters():
        p.requires_grad_(False)
    d0 = ba.state_dict_digest(model.network)
    row = real_manifest.iloc[0]
    case = eva.case_files_from_row(row)
    img, _ = build_model_input({m: load_nifti(p) for m, p in case.modalities.items()})
    res = run_inference(model, img, InferenceSettings.from_bundle(bundle_dir), allow_roi_fallback=False)
    seg = channels_to_labels(binarize(res.probabilities))
    assert set(np.unique(seg).tolist()) <= {0, 1, 2, 4}
    assert not model.network.training and all(not p.requires_grad for p in model.network.parameters())
    assert all(p.grad is None for p in model.network.parameters())
    assert ba.state_dict_digest(model.network) == d0 and ba.sha256_file(ckpt) == sha
    out = save_segmentation(seg, case.modalities["t1ce"], Path(pytest.importorskip("tempfile").mkdtemp()) / "s.nii.gz")
    ref = nib.load(str(case.modalities["t1ce"]))
    assert verify_exported_segmentation(out, ref.shape, ref.affine, seg)["ok"]


# ------------------------------------------------------------------ reporting
@pytest.fixture(scope="module")
def results():
    p = EVAL_OUT / "metrics" / "per_case_metrics.csv"
    if not p.exists():
        pytest.skip("full evaluation results not available")
    return pd.read_csv(p)


def test_per_case_metrics_cover_all_cases(results, real_manifest):
    assert set(results.case_id) == set(real_manifest.case_id)   # failed/excluded cases stay in the audit trail
    assert set(results.status) <= {"success", "failed", "excluded"}
    fails = pd.read_csv(EVAL_OUT / "logs" / "failures.csv")
    assert set(fails.case_id) == set(results.case_id[results.status != "success"])


def test_summary_denominators(results):
    p = EVAL_OUT / "metrics" / "primary_glioma_summary.json"
    if not p.exists():
        pytest.skip("analysis not run")
    s = json.loads(p.read_text())
    g = results[(results.cohort == ba.GLIOMA) & (results.status == "success")]
    for r in config.REGIONS:
        vals = g[f"{r}_dice"].dropna()
        assert s["regions"][r]["dice"]["n_valid"] == len(vals)
        assert s["regions"][r]["dice"]["mean"] == pytest.approx(vals.mean())
        assert s["regions"][r]["dice"]["median"] == pytest.approx(vals.median())
        assert s["regions"][r]["hd95_mm"]["n_valid"] == g[f"{r}_hd95_mm"].notna().sum()
    et = s["et_analysis"]
    assert et["et_positive_reference_cases"] + et["et_negative_reference_cases"] == len(g)


def test_figures_reflect_metrics(results):
    fig = EVAL_OUT / "figures" / "dice_boxplot.png"
    cap = EVAL_OUT / "figures" / "captions.json"
    if not fig.exists():
        pytest.skip("figures not generated")
    c = json.loads(cap.read_text())["dice_boxplot.png"]
    g = results[(results.cohort == ba.GLIOMA) & (results.status == "success")]
    ns = [int(g[f"{r}_dice"].notna().sum()) for r in config.REGIONS]
    assert f"Glioma n={ns}" in c


def test_saved_predictions_reopen_with_valid_labels(results, real_manifest):
    m = real_manifest.set_index("case_id")
    for cid in results[results.status == "success"].case_id.head(5):
        img = nib.load(str(EVAL_OUT / "predictions" / cid / "segmentation_pred.nii.gz"))
        ref = nib.load(str(ROOT / m.loc[cid, "t1c_path"]))
        assert img.shape == ref.shape and np.allclose(img.affine, ref.affine)
        assert set(np.unique(np.asanyarray(img.dataobj)).tolist()) <= {0, 1, 2, 4}
        assert img.get_data_dtype() == np.uint8


# ------------------------------------------------------------------ NSD (Normalized Surface Dice)
def test_nsd_perfect_and_tolerance():
    from neuroguard.evaluation import nsd
    pred, ref = _pair()
    m = ba.evaluate_harmonized(pred, ref, np.eye(4), np.eye(4))
    assert all(m[r]["nsd"] == pytest.approx(1.0) for r in config.REGIONS)
    assert m["WT"]["nsd_tolerance_mm"] == config.NSD_TOLERANCE_MM == 1.0
    r = np.zeros((30, 30, 30), bool)
    r[10:20, 10:20, 10:20] = True
    shifted = np.roll(r, 3, axis=0)                       # 3-voxel shift
    assert nsd(shifted, r, (1, 1, 1), 3.0)[0] == pytest.approx(1.0)   # within tolerance everywhere
    assert nsd(shifted, r, (1, 1, 1), 1.0)[0] < 1.0
    # physical spacing: the same shift is 1.5 mm at 0.5 mm voxels -> fully within 2 mm, not within 1 mm
    assert nsd(shifted, r, (0.5, 0.5, 0.5), 2.0)[0] == pytest.approx(1.0)
    assert nsd(shifted, r, (0.5, 0.5, 0.5), 1.0)[0] < 1.0


def test_nsd_empty_conventions():
    from neuroguard.evaluation import nsd
    e = np.zeros((10, 10, 10), bool)
    f = e.copy()
    f[3:6, 3:6, 3:6] = True
    assert np.isnan(nsd(e, e, (1, 1, 1))[0])
    assert nsd(f, e, (1, 1, 1))[0] == 0.0 and nsd(e, f, (1, 1, 1))[0] == 0.0


def test_nsd_matches_monai():
    import torch
    from monai.metrics import compute_surface_dice
    from neuroguard.evaluation import nsd
    rng = np.random.default_rng(3)
    r = np.zeros((40, 36, 28), bool)
    r[8:30, 10:28, 6:22] = True
    p = np.roll(r, 2, axis=1)
    p[rng.random(p.shape) < 0.002] = True
    t = lambda x: torch.from_numpy(np.stack([~x, x])[None].astype(np.float32))  # noqa: E731
    for sp in ((1.0, 1.0, 1.0), (2.0, 1.0, 0.5), (0.8, 0.8, 3.0)):
        for tau in (1.0, 2.0):
            ref_val = float(compute_surface_dice(t(p), t(r), [tau], spacing=list(sp))[0, 0])
            assert nsd(p, r, sp, tau)[0] == pytest.approx(ref_val, abs=1e-6)


def test_nsd_in_saved_results(results):
    for r in config.REGIONS:
        col = results.loc[results.status == "success", f"{r}_nsd"]
        assert col.notna().all() and col.between(0, 1).all()
