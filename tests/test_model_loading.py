import pytest
import torch

from neuroguard import config
from neuroguard.model import ModelLoadError, build_network, extract_state_dict, load_model, sanity_forward
from neuroguard.model_registry import load_registry, read_bundle_configs, sha256_file


def test_bundle_architecture_matches_reference(bundle_dir):
    inf, _ = read_bundle_configs(bundle_dir)
    assert inf["network_def"] == config.EXPECTED_NETWORK


def test_build_network_and_strict_load(bundle_dir):
    inf, _ = read_bundle_configs(bundle_dir)
    net = build_network(inf["network_def"])
    sd = extract_state_dict(torch.load(str(bundle_dir / "models" / "model.pt"), map_location="cpu", weights_only=True))
    net.load_state_dict(sd, strict=True)
    assert sum(p.numel() for p in net.parameters()) == 4_702_227


def test_incompatible_architecture_fails_strict(bundle_dir):
    nd = dict(config.EXPECTED_NETWORK, init_filters=8)
    net = build_network(nd)
    sd = extract_state_dict(torch.load(str(bundle_dir / "models" / "model.pt"), map_location="cpu", weights_only=True))
    with pytest.raises(RuntimeError):
        net.load_state_dict(sd, strict=True)


def test_wrapped_checkpoint_extraction():
    sd = {"a": torch.zeros(1)}
    assert extract_state_dict({"model": sd}) is sd
    with pytest.raises(ModelLoadError):
        extract_state_dict({"foo": 1})


def test_registry_sha_matches(bundle_dir):
    reg = load_registry()
    assert reg is not None, "run scripts/download_model.py"
    assert reg["checkpoint_sha256"] == sha256_file(bundle_dir / "models" / "model.pt")
    assert reg["inference_settings"]["roi_size"] == [240, 240, 160]


def test_load_model_eval_mode_and_forward(bundle_dir):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    m = load_model(bundle_dir, device=dev)
    assert not m.network.training, "dropout must be disabled (eval mode)"
    assert m.checkpoint_is_registered
    assert next(m.network.parameters()).device.type == torch.device(dev).type
    r = sanity_forward(m, size=32)
    assert r["ok"] and r["output_shape"] == [1, 3, 32, 32, 32]


def test_cuda_device_is_detected():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    assert torch.cuda.device_count() >= 1
