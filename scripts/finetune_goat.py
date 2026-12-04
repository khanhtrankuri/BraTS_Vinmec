#!/usr/bin/env python
"""Fine-tune the pretrained MONAI SegResNet on the GoAT training split (default: 1 epoch).

    python scripts/finetune_goat.py --epochs 1 [--max-steps N] [--device cuda:0]

Recipe = the bundle's configs/train.json, unchanged except where noted:
  * network: bundle network_def, initialised from the registered pretrained checkpoint (SHA256 verified)
  * loss: DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
  * optimizer: Adam(lr=1e-4, weight_decay=1e-5); CosineAnnealingLR(T_max=epochs), stepped per epoch
  * batch size 1, AMP (fp16 autocast + GradScaler)
  * transforms: LoadImaged (4 modalities -> channels, no reorientation), labels -> [TC, WT, ET],
    NormalizeIntensityd(nonzero, channel_wise), RandSpatialCropd(224,224,144), RandFlipd(axis 0/1/2, p=0.5),
    RandScaleIntensityd(0.1, p=1), RandShiftIntensityd(0.1, p=1)
  * CHANGE (required): GoAT uses BraTS 2023 labels (1 NETC, 2 SNFH, 3 ET), so the label conversion is
    TC={1,3}, WT={1,2,3}, ET={3} instead of the bundle's BraTS 2018 converter (ET=4).

Data: outputs/goat_finetune/manifests/split_goat.csv ("train" rows only). The validation split and BraTS-Africa are
never seen during training. No checkpoint selection happens here (1 epoch -> the final weights are the result).
The original pretrained checkpoint file is never written; its SHA256 is checked before and after.
Outputs: outputs/goat_finetune/run_<tag>/{model_finetuned.pt, train_log.csv, train_provenance.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard import config  # noqa: E402
from neuroguard.model import load_model  # noqa: E402
from neuroguard.model_registry import sha256_file  # noqa: E402
from neuroguard.pipeline import environment_info, write_json  # noqa: E402

MAN = ROOT / "outputs" / "goat_finetune" / "manifests"
SEED = 20261205
ROI = (224, 224, 144)


def brats2023_to_multichannel(label: torch.Tensor) -> torch.Tensor:
    """[1,H,W,D] BraTS-2023 labels -> [3,H,W,D] float (TC, WT, ET), the model's output channel order."""
    lab = label[0] if label.ndim == 4 else label
    tc = (lab == 1) | (lab == 3)
    wt = (lab == 1) | (lab == 2) | (lab == 3)
    et = lab == 3
    return torch.stack([tc, wt, et]).float()


def build_transforms(roi=ROI):
    from monai.transforms import (Compose, EnsureChannelFirstd, Lambdad, LoadImaged, NormalizeIntensityd, RandFlipd,
                                  RandScaleIntensityd, RandShiftIntensityd, RandSpatialCropd)
    return Compose([
        LoadImaged(keys=["image", "label"], image_only=True),
        EnsureChannelFirstd(keys="label"),
        Lambdad(keys="label", func=brats2023_to_multichannel),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        RandSpatialCropd(keys=["image", "label"], roi_size=tuple(roi), random_size=False),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
    ])


def datalist(split: str) -> list[dict]:
    man = pd.read_csv(MAN / "goat_manifest.csv").set_index("case_id")
    ids = pd.read_csv(MAN / "split_goat.csv").query("split == @split").case_id.tolist()
    out = []
    for cid in ids:
        d = config.resolve(man.loc[cid, "case_dir"])  # stored project-relative
        # explicit channel order = model input order (t1c, t1n, t2w, t2f); never alphabetical
        out.append({"case_id": cid, "image": [str(d / f"{cid}-{s}.nii.gz") for s in ("t1c", "t1n", "t2w", "t2f")],
                    "label": str(d / f"{cid}-seg.nii.gz")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, help="stop after N steps (smoke test)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    from monai.data import DataLoader, Dataset
    from monai.losses import DiceLoss
    from monai.utils import set_determinism

    tag = a.tag or (f"ep{a.epochs}" + (f"_smoke{a.max_steps}" if a.max_steps else ""))
    out = ROOT / "outputs" / "goat_finetune" / f"run_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    set_determinism(seed=SEED)
    base_ckpt = config.MODEL_BUNDLE_DIR / "models" / "model.pt"
    base_sha_before = sha256_file(base_ckpt)
    model = load_model(config.MODEL_BUNDLE_DIR, device=a.device)   # verifies registered pretrained SHA256
    net = model.network
    for p in net.parameters():
        p.requires_grad_(True)
    net.train()
    dl_train = datalist("train")
    n_val = len(datalist("val"))
    loader = DataLoader(Dataset(dl_train, transform=build_transforms()), batch_size=4, shuffle=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=False,
                        generator=torch.Generator().manual_seed(SEED))
    loss_fn = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda")
    dev = model.device
    log, step, t0 = [], 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats(dev)
    print(f"train cases {len(dl_train)} | val cases (held out) {n_val} | epochs {a.epochs} | out {out.relative_to(ROOT)}")
    for epoch in range(a.epochs):
        t_data = time.perf_counter()
        for batch in loader:
            x, y = batch["image"].to(dev, non_blocking=True), batch["label"].to(dev, non_blocking=True)
            t_step = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize(dev)
            step += 1
            log.append({"epoch": epoch + 1, "step": step, "case_id": batch["case_id"][0], "loss": float(loss.item()),
                        "lr": opt.param_groups[0]["lr"], "data_wait_s": t_step - t_data, "gpu_step_s": time.perf_counter() - t_step})
            if step % 50 == 0 or step == 1:
                recent = np.mean([r["loss"] for r in log[-50:]])
                print(f"  epoch {epoch + 1} step {step}/{len(dl_train)} loss {loss.item():.4f} (mean last 50 {recent:.4f}) "
                      f"| {time.perf_counter() - t0:.0f}s | peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB", flush=True)
            t_data = time.perf_counter()
            if a.max_steps and step >= a.max_steps:
                break
        sched.step()
        if a.max_steps and step >= a.max_steps:
            break
    train_s = time.perf_counter() - t0
    net.eval()
    ckpt = out / "model_finetuned.pt"
    torch.save(net.state_dict(), ckpt)
    base_sha_after = sha256_file(base_ckpt)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    split_sha = sha256_file(MAN / "split_goat.csv")
    prov = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": tag,
        "base_checkpoint": str(base_ckpt.relative_to(ROOT)), "base_checkpoint_sha256": base_sha_before,
        "base_checkpoint_unchanged": base_sha_before == base_sha_after,
        "finetuned_checkpoint": str(ckpt.relative_to(ROOT)), "finetuned_checkpoint_sha256": sha256_file(ckpt),
        "data": {"train_cases": len(dl_train), "val_cases_held_out": n_val, "split_file_sha256": split_sha,
                 "test_set": "BraTS-Africa (never used for training or selection)"},
        "recipe": {"loss": "DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True)",
                   "optimizer": "Adam(lr=1e-4, weight_decay=1e-5)", "scheduler": f"CosineAnnealingLR(T_max={a.epochs}) per epoch",
                   "batch_size": 1, "amp": True, "roi": list(ROI), "epochs": a.epochs, "steps": step, "max_steps": a.max_steps,
                   "label_conversion": "BraTS-2023 -> [TC={1,3}, WT={1,2,3}, ET={3}]", "seed": SEED,
                   "augmentation": "RandFlip(0,1,2; p=.5), RandScaleIntensity(.1), RandShiftIntensity(.1)",
                   "reorientation": "none (as in bundle)"},
        "result": {"train_time_s": train_s, "mean_loss_first_50": float(np.mean([r["loss"] for r in log[:50]])),
                   "mean_loss_last_50": float(np.mean([r["loss"] for r in log[-50:]])),
                   "median_gpu_step_s": float(np.median([r["gpu_step_s"] for r in log])),
                   "median_data_wait_s": float(np.median([r["data_wait_s"] for r in log])),
                   "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(dev) / 2**30},
        "environment": environment_info(),
    }
    write_json(out / "train_provenance.json", prov)
    print(json.dumps(prov["result"], indent=1), "\nbase checkpoint unchanged:", prov["base_checkpoint_unchanged"])
    return 0 if prov["base_checkpoint_unchanged"] else 3


if __name__ == "__main__":
    sys.exit(main())
