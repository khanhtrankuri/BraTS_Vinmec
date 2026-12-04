import numpy as np
import pytest

from neuroguard import config
from neuroguard.data_loader import case_from_dir, load_case_images
from neuroguard.dataset_validation import validate_case
from neuroguard.preprocessing import build_model_input, normalize, stack_modalities
from tests.conftest import LPS_AFFINE


def test_channel_order_matches_bundle_metadata(bundle_dir):
    import json
    meta = json.loads((bundle_dir / "configs" / "metadata.json").read_text())
    cd = meta["network_data_format"]["inputs"]["image"]["channel_def"]
    names = {"t1ce": "T1c", "t1": "T1", "t2": "T2", "flair": "FLAIR"}
    assert [names[m] for m in config.MODEL_CHANNEL_ORDER] == [cd[str(i)] for i in range(4)]


def test_stack_order(make_case):
    c = case_from_dir(make_case("TCGA-AA-0010"))
    vols = load_case_images(c)
    arr = stack_modalities(vols)
    assert arr.shape == (4, 32, 32, 24)
    for i, m in enumerate(config.MODEL_CHANNEL_ORDER):
        np.testing.assert_array_equal(arr[i], vols[m].data)


def test_normalization_channelwise_nonzero():
    rng = np.random.default_rng(1)
    x = np.zeros((4, 10, 10, 10), np.float32)
    x[:, 2:8, 2:8, 2:8] = rng.normal([[[[10]]], [[[100]]], [[[1000]]], [[[5]]]], 3, (4, 6, 6, 6))
    y = normalize(x)
    for c in range(4):
        nz = x[c] != 0
        assert abs(y[c][nz].mean()) < 1e-4 and abs(y[c][nz].std() - 1) < 1e-3
        assert np.all(y[c][~nz] == 0)


def test_geometry_mismatch_rejected(make_case):
    shifted = LPS_AFFINE.copy()
    shifted[0, 3] += 2.0  # same shape, different world position
    c = case_from_dir(make_case("TCGA-AA-0011", affines={"t2": shifted}))
    v = validate_case(c)
    assert v.status == "INVALID" and not v.affine_valid
    with pytest.raises(ValueError, match="spatial validation failed"):
        stack_modalities(load_case_images(c))


def test_equivalent_to_bundle_transforms(real_case, bundle_dir):
    """Our input tensor must equal the bundle's LoadImaged + NormalizeIntensityd output."""
    from monai.bundle import ConfigParser
    p = ConfigParser()
    p.read_config(str(bundle_dir / "configs" / "inference.json"))
    pre = p.get_parsed_content("preprocessing")
    files = [str(real_case.modalities[m]) for m in config.MODEL_CHANNEL_ORDER]
    ref = np.asarray(pre({"image": files})["image"])
    ours, meta = build_model_input(load_case_images(real_case))
    assert ours.shape == ref.shape == (4, 240, 240, 155)
    np.testing.assert_allclose(ours, ref, atol=1e-5)
    assert meta["channel_order"] == list(config.MODEL_CHANNEL_ORDER)
