"""Model provenance registry (assets/model_registry.json).

The registry is written once from the downloaded bundle (scripts/download_model.py) and
then *verified* on every model load: checkpoint SHA256 and architecture must match.
Values are never silently changed; re-registration requires an explicit ``--force``.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_bundle_configs(bundle_dir: Path) -> tuple[dict, dict]:
    bundle_dir = Path(bundle_dir)
    inf = json.loads((bundle_dir / "configs" / "inference.json").read_text())
    meta = json.loads((bundle_dir / "configs" / "metadata.json").read_text())
    return inf, meta


def inference_settings(inference_cfg: dict) -> dict:
    """Extract the inferer/postprocessing settings actually configured in the bundle."""
    inferer = inference_cfg.get("inferer", {})
    post = inference_cfg.get("postprocessing", {}).get("transforms", [])
    threshold = next((t.get("threshold") for t in post if t.get("_target_") == "AsDiscreted"), None)
    sigmoid = any(t.get("_target_") == "Activationsd" and t.get("sigmoid") for t in post)
    lam = next((t.get("func") for t in post if t.get("_target_") == "Lambdad"), None)
    pre = inference_cfg.get("preprocessing", {}).get("transforms", [])
    norm = next((t for t in pre if t.get("_target_") == "NormalizeIntensityd"), {})
    return {
        "inferer": inferer.get("_target_"),
        "roi_size": inferer.get("roi_size"),
        "sw_batch_size": inferer.get("sw_batch_size"),
        "overlap": inferer.get("overlap"),
        "amp": bool(inference_cfg.get("amp", False)),
        "sigmoid": sigmoid,
        "threshold": threshold,
        "label_mapping_func": lam,
        "normalize_nonzero": norm.get("nonzero"),
        "normalize_channel_wise": norm.get("channel_wise"),
    }


def build_registry_entry(bundle_dir: Path, repo_id: str = config.EXPECTED_MODEL_REPO, revision: str | None = None) -> dict:
    bundle_dir = Path(bundle_dir)
    inf, meta = read_bundle_configs(bundle_dir)
    ckpt = bundle_dir / "models" / "model.pt"
    try:
        rel_ckpt = str(ckpt.resolve().relative_to(config.PROJECT_ROOT))
    except ValueError:
        rel_ckpt = str(ckpt)
    return {
        "model_name": meta.get("name"),
        "model_version": meta.get("version"),
        "task": meta.get("task"),
        "source_repository": f"https://huggingface.co/{repo_id}",
        "repository_id": repo_id,
        "repository_revision": revision,
        "checkpoint_path": rel_ckpt,
        "checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_size_bytes": ckpt.stat().st_size,
        "architecture": inf.get("network_def"),
        "input_modality_order": [meta["network_data_format"]["inputs"]["image"]["channel_def"][str(i)] for i in range(4)],
        "input_modality_keys": list(config.MODEL_CHANNEL_ORDER),
        "preprocessing": inf.get("preprocessing"),
        "preprocessing_version": "bundle-" + str(meta.get("version")),
        "inference_settings": inference_settings(inf),
        "output_channels": [meta["network_data_format"]["outputs"]["pred"]["channel_def"][str(i)] for i in range(3)],
        "output_label_convention": "ET(ch2)>=0.5 -> 4; else TC(ch0)>=0.5 -> 1; else WT(ch1)>=0.5 -> 2; else 0 (bundle Lambdad)",
        "training_data": meta.get("data_source"),
        "reported_validation_dice": meta.get("eval_metrics"),
        "intended_use": meta.get("intended_use"),
        "bundle_monai_version": meta.get("monai_version"),
        "bundle_pytorch_version": meta.get("pytorch_version"),
        "license": "Apache-2.0 (bundle code/weights, see assets/monai_bundle/LICENSE)",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_registry(entry: dict, path: Path = config.MODEL_REGISTRY_PATH, force: bool = False) -> None:
    path = Path(path)
    if path.exists() and not force:
        current = json.loads(path.read_text())
        same = all(current.get(k) == entry.get(k) for k in ("checkpoint_sha256", "architecture", "repository_revision"))
        if not same:
            raise RuntimeError(f"{path} exists with different provenance; refusing to overwrite without force=True")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry, indent=2))


def load_registry(path: Path = config.MODEL_REGISTRY_PATH) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def verify_against_registry(bundle_dir: Path, registry: dict | None) -> tuple[bool, list[str]]:
    """Check the bundle on disk against the registry. Returns (ok, problems)."""
    problems = []
    if registry is None:
        return False, ["model registry missing (run scripts/download_model.py)"]
    bundle_dir = Path(bundle_dir)
    ckpt = bundle_dir / "models" / "model.pt"
    if not ckpt.exists():
        return False, [f"checkpoint not found: {ckpt}"]
    digest = sha256_file(ckpt)
    if digest != registry.get("checkpoint_sha256"):
        problems.append(f"checkpoint SHA256 {digest} != registered {registry.get('checkpoint_sha256')}")
    inf, _ = read_bundle_configs(bundle_dir)
    if inf.get("network_def") != registry.get("architecture"):
        problems.append("bundle network_def differs from registered architecture")
    return not problems, problems
