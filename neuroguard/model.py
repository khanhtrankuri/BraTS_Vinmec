"""SegResNet construction and checkpoint loading.

Architecture parameters are read from the bundle's ``configs/inference.json``
(``network_def``) and checked against the expected reference configuration. Weights are
loaded with ``torch.load(weights_only=True)`` and ``load_state_dict(strict=True)``; any
missing/unexpected keys raise an error rather than being silently ignored.

A fine-tuned checkpoint can replace the pretrained weights later by passing
``checkpoint_path`` (same architecture) - see README "Future fine-tuning".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from monai.networks.nets import SegResNet

from . import config
from .model_registry import load_registry, read_bundle_configs, sha256_file, verify_against_registry

SUPPORTED_NETWORKS = {"SegResNet": SegResNet}


class ModelLoadError(RuntimeError):
    pass


def resolve_device(device: str | None = None) -> torch.device:
    if device in (None, "auto"):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ModelLoadError(f"device {device} requested but CUDA is not available")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ModelLoadError(f"device {device} requested but only {torch.cuda.device_count()} CUDA device(s) visible")
    return dev


def build_network(network_def: dict) -> torch.nn.Module:
    nd = dict(network_def)
    target = nd.pop("_target_", None)
    if target not in SUPPORTED_NETWORKS:
        raise ModelLoadError(f"unsupported network _target_ {target!r}; expected one of {list(SUPPORTED_NETWORKS)}")
    for key in ("blocks_down", "blocks_up"):
        if key in nd:
            nd[key] = tuple(nd[key])
    return SUPPORTED_NETWORKS[target](**nd)


def extract_state_dict(ckpt) -> dict:
    """Bundle checkpoints may be a plain state_dict or wrapped (e.g. {'model': sd})."""
    if isinstance(ckpt, dict) and ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "network", "net"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return extract_state_dict(ckpt[key])
    raise ModelLoadError(f"unrecognised checkpoint structure: {type(ckpt).__name__} with keys {list(ckpt)[:5] if isinstance(ckpt, dict) else '-'}")


@dataclass
class LoadedModel:
    network: torch.nn.Module
    device: torch.device
    network_def: dict
    checkpoint_path: Path
    checkpoint_sha256: str
    checkpoint_is_registered: bool
    registry: dict | None
    n_parameters: int
    n_trainable_parameters: int
    load_time_s: float
    warnings: list[str] = field(default_factory=list)

    def provenance(self) -> dict:
        reg = self.registry or {}
        return {
            "model_name": reg.get("model_name"),
            "model_version": reg.get("model_version"),
            "source_repository": reg.get("source_repository"),
            "repository_revision": reg.get("repository_revision"),
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_is_registered_pretrained": self.checkpoint_is_registered,
            "architecture": self.network_def,
            "n_parameters": self.n_parameters,
            "input_modality_order": list(config.MODEL_CHANNEL_ORDER),
            "output_channels": list(config.OUTPUT_CHANNELS),
            "training_data": reg.get("training_data"),
            "weights_status": "official pretrained (no fine-tuning)" if self.checkpoint_is_registered else "custom checkpoint (not the registered pretrained weights)",
        }


def load_model(bundle_dir: Path | str = config.MODEL_BUNDLE_DIR, device: str | None = None,
               checkpoint_path: Path | str | None = None, registry_path: Path | str = config.MODEL_REGISTRY_PATH) -> LoadedModel:
    t0 = time.perf_counter()
    bundle_dir = Path(bundle_dir)
    if not (bundle_dir / "configs" / "inference.json").exists():
        raise ModelLoadError(f"MONAI bundle not found at {bundle_dir} (run scripts/download_model.py)")
    inf, _ = read_bundle_configs(bundle_dir)
    network_def = inf["network_def"]
    warnings = []
    if network_def != config.EXPECTED_NETWORK:
        warnings.append(f"bundle network_def differs from reference configuration: {network_def}")
    registry = load_registry(registry_path)
    ckpt_path = Path(checkpoint_path) if checkpoint_path else bundle_dir / "models" / "model.pt"
    if not ckpt_path.exists():
        raise ModelLoadError(f"checkpoint not found: {ckpt_path}")
    digest = sha256_file(ckpt_path)
    registered = bool(registry and registry.get("checkpoint_sha256") == digest)
    if checkpoint_path is None:
        ok, problems = verify_against_registry(bundle_dir, registry)
        if not ok:
            raise ModelLoadError("model provenance verification failed: " + "; ".join(problems))
    elif not registered:
        warnings.append("custom checkpoint in use - not the registered pretrained weights")

    dev = resolve_device(device)
    net = build_network(network_def)
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(f"failed to load checkpoint {ckpt_path} with weights_only=True: {exc}") from exc
    sd = extract_state_dict(ckpt)
    result = net.load_state_dict(sd, strict=True)  # raises on missing/unexpected keys
    if result.missing_keys or result.unexpected_keys:  # defensive; strict=True already raises
        raise ModelLoadError(f"checkpoint mismatch: missing={result.missing_keys} unexpected={result.unexpected_keys}")
    out_ch = net.conv_final[-1].conv.out_channels if hasattr(net, "conv_final") else None
    if out_ch is not None and out_ch != len(config.OUTPUT_CHANNELS):
        raise ModelLoadError(f"network has {out_ch} output channels, expected {len(config.OUTPUT_CHANNELS)}")
    net = net.to(dev).eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    n_params = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return LoadedModel(net, dev, network_def, ckpt_path, digest, registered, registry, n_params, n_train,
                       time.perf_counter() - t0, warnings)


def sanity_forward(model: LoadedModel, size: int = 64) -> dict:
    """Internal software check on a random tensor (NOT clinical data)."""
    x = torch.randn(1, network_in_channels(model), size, size, size, device=model.device)
    with torch.inference_mode():
        y = model.network(x)
    ok = tuple(y.shape) == (1, len(config.OUTPUT_CHANNELS), size, size, size) and bool(torch.isfinite(y).all())
    return {"input_shape": list(x.shape), "output_shape": list(y.shape), "finite": bool(torch.isfinite(y).all()), "ok": ok,
            "note": "random tensor software check only - not medical data"}


def network_in_channels(model: LoadedModel) -> int:
    return int(model.network_def.get("in_channels", 4))
