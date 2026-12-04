#!/usr/bin/env python
"""Multi-GPU (DDP) fine-tuning of the MONAI SegResNet on GoAT, intended for a 5 x H200 node.

Launch with torchrun (one process per GPU), e.g. via scripts/train_h200.sh:

    NGPU=5 scripts/train_h200.sh --epochs 50 --tag h200_ep50
    # equivalent:
    torchrun --standalone --nproc_per_node=5 scripts/train_h200_ddp.py --epochs 50 --tag h200_ep50
    # resume after interruption:
    NGPU=5 scripts/train_h200.sh --epochs 50 --tag h200_ep50 --resume outputs/goat_finetune/h200_ep50/checkpoint_last.pt

What is the same as scripts/finetune_goat.py (bundle configs/train.json recipe)
  * network = bundle SegResNet, initialised from the registered pretrained checkpoint (SHA256 verified, never written)
  * DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True); Adam(lr, weight_decay=1e-5);
    CosineAnnealingLR(T_max=epochs) stepped per epoch
  * identical training transforms, BraTS-2023 label conversion (TC={1,3}, WT={1,2,3}, ET={3}), crop 224x224x144
  * data = GoAT "train" rows of outputs/goat_finetune/manifests/split_goat.csv

What DDP / H200 changes (all recorded in train_provenance.json)
  * effective batch = batch_size_per_gpu x n_gpus (default 1 x 5 = 5). lr is NOT scaled automatically (--lr, default 1e-4).
  * AMP precision: --amp bf16 (default; H200 native, no GradScaler) | fp16 (as bundle, with GradScaler) | none
  * TF32 matmul/conv enabled by default (--no-tf32 to disable)
  * SegResNet uses GroupNorm -> no SyncBatchNorm needed

Model selection (pre-specified): every --val-interval epochs, full-volume evaluation on the GoAT "val" split with the
SAME inference/post-processing as the evaluation pipeline (sliding window 240x240x160, overlap 0.5, sigmoid >= 0.5,
exclusive labels) and the same metrics (Dice, HD95, NSD@config.NSD_TOLERANCE_MM). The selection score is the mean of
WT/TC/ET Dice. The best epoch is saved as model_best.pt. BraTS-Africa is never touched here: evaluate the final
model_best.pt on it ONCE with scripts/evaluate_brats_africa.py --checkpoint.

Outputs: outputs/goat_finetune/<tag>/{model_best.pt, model_last.pt, checkpoint_last.pt, train_log.csv,
         val_history.csv, val_per_case_epoch<N>.csv, train_provenance.json}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    tqdm = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard import config  # noqa: E402
from neuroguard.model import build_network, load_model  # noqa: E402
from neuroguard.model_registry import read_bundle_configs, sha256_file  # noqa: E402
from neuroguard.pipeline import environment_info, write_json  # noqa: E402

from finetune_goat import ROI, build_transforms, datalist  # noqa: E402  (identical data + transforms)

SEED = 20261205
SELECTION_METRIC = "mean_dice_WT_TC_ET"


# --------------------------------------------------------------------------------------
# distributed helpers
# --------------------------------------------------------------------------------------
def setup_dist(backend: str):
    if "RANK" not in os.environ:                       # plain `python` launch -> single process
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", local % torch.cuda.device_count())
    torch.cuda.set_device(dev)
    kw = {"device_id": dev} if backend == "nccl" else {}
    dist.init_process_group(backend=backend, rank=rank, world_size=world, timeout=timedelta(minutes=60), **kw)
    return rank, world, local, dev


def is_main(rank: int) -> bool:
    return rank == 0


PROGRESS = {"enabled": True}


def log0(rank, *a):
    if is_main(rank):
        msg = " ".join(str(x) for x in a)
        if tqdm is not None and PROGRESS["enabled"]:
            tqdm.write(msg, file=sys.stdout)          # does not break an active progress bar
            sys.stdout.flush()
        else:
            print(msg, flush=True)


def progress(rank, total, desc, unit):
    """tqdm bar on rank 0 only (no-op elsewhere / when disabled / when tqdm is missing)."""
    if tqdm is None or not PROGRESS["enabled"] or not is_main(rank):
        return None
    tty = sys.stdout.isatty()
    return tqdm(total=total, desc=desc, unit=unit, dynamic_ncols=True, file=sys.stdout, leave=True,
                mininterval=0.5 if tty else 30.0,              # piped / nohup logs: few updates, no log spam
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}")


def gather_rows(rows: list, world: int) -> list:
    out = [None] * world
    dist.all_gather_object(out, rows)
    return [r for part in out for r in part]


def all_mean(x: float, dev) -> float:
    t = torch.tensor([x], device=dev, dtype=torch.float64)
    dist.all_reduce(t)
    return float(t.item() / dist.get_world_size())


# --------------------------------------------------------------------------------------
# validation (same inference + metrics as scripts/evaluate_brats_africa.py)
# --------------------------------------------------------------------------------------
def validate(net, val_items: list[dict], rank: int, world: int, dev, amp_dtype, roi, overlap) -> pd.DataFrame:
    from monai.inferers import sliding_window_inference
    from neuroguard.data_loader import load_label, load_nifti
    from neuroguard.postprocessing import binarize, channels_to_labels
    from neuroguard.preprocessing import build_model_input
    keys = {"t1ce": 0, "t1": 1, "t2": 2, "flair": 3}
    rows = []
    shard = val_items[rank::world]                               # shard cases across GPUs
    bar = progress(rank, len(shard), f"val (GPU0 shard of {len(val_items)})", "case")
    net.eval()
    with torch.inference_mode():
        for item in shard:
            vols = {m: load_nifti(item["image"][i]) for m, i in keys.items()}
            img, _ = build_model_input(vols)                     # exact evaluation preprocessing
            x = torch.from_numpy(img)[None].to(dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = sliding_window_inference(x, roi, 1, net, overlap=overlap, mode="constant")
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()
            seg = channels_to_labels(binarize(probs))
            ref = load_label(item["label"])
            m = ba.evaluate_harmonized(seg, ref.data, vols["t1ce"].affine, ref.affine)
            row = {"case_id": item["case_id"]}
            for r in config.REGIONS:
                row.update({f"{r}_dice": m[r]["dice"], f"{r}_hd95_mm": m[r]["hd95_mm"], f"{r}_nsd": m[r]["nsd"]})
            rows.append(row)
            if bar is not None:
                bar.set_postfix_str(f"Dice WT/TC/ET {row['WT_dice']:.3f}/{row['TC_dice']:.3f}/{row['ET_dice']:.3f}", refresh=False)
                bar.update(1)
    if bar is not None:
        bar.close()
    net.train()
    return pd.DataFrame(gather_rows(rows, world))


def summarize_val(df: pd.DataFrame) -> dict:
    s = {"n_cases": int(len(df))}
    for r in config.REGIONS:
        for k in ("dice", "hd95_mm", "nsd"):
            s[f"{r}_{k}_mean"] = float(pd.to_numeric(df[f"{r}_{k}"], errors="coerce").mean())
    s[SELECTION_METRIC] = float(np.mean([s[f"{r}_dice_mean"] for r in config.REGIONS]))
    return s


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4, help="NOT auto-scaled with the number of GPUs")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4, help="per GPU (effective batch = batch x n_gpus)")
    ap.add_argument("--workers", type=int, default=8, help="DataLoader workers per GPU process")
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    ap.add_argument("--no-tf32", action="store_true")
    ap.add_argument("--init", choices=("pretrained", "scratch"), default="pretrained")
    ap.add_argument("--roi", type=int, nargs=3, default=list(ROI), help="training crop (default = bundle 224 224 144)")
    ap.add_argument("--val-interval", type=int, default=5, help="validate every N epochs (and after the last epoch)")
    ap.add_argument("--val-max-cases", type=int, help="limit validation cases (smoke tests only)")
    ap.add_argument("--max-steps", type=int, help="limit optimizer steps per epoch (smoke tests only)")
    ap.add_argument("--resume", type=Path, help="checkpoint_last.pt to resume from")
    ap.add_argument("--backend", default="nccl", help="nccl (multi-GPU) | gloo (debug, e.g. several ranks on one GPU)")
    ap.add_argument("--no-progress", action="store_true", help="disable tqdm bars (plain log lines every 50 steps)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    PROGRESS["enabled"] = not a.no_progress
    rank, world, local, dev = setup_dist(a.backend)
    torch.backends.cuda.matmul.allow_tf32 = not a.no_tf32
    torch.backends.cudnn.allow_tf32 = not a.no_tf32
    torch.backends.cudnn.benchmark = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    from monai.data import DataLoader, Dataset
    from monai.losses import DiceLoss
    from monai.utils import set_determinism
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler
    set_determinism(seed=a.seed + rank)                       # different augmentation stream per rank, reproducible

    tag = a.tag or f"ddp{world}_ep{a.epochs}"
    out = ROOT / "outputs" / "goat_finetune" / tag
    if is_main(rank):
        out.mkdir(parents=True, exist_ok=True)
    base_ckpt = config.MODEL_BUNDLE_DIR / "models" / "model.pt"
    base_sha_before = sha256_file(base_ckpt)

    # ---- model ----
    if a.init == "pretrained":
        net = load_model(config.MODEL_BUNDLE_DIR, device=str(dev)).network   # verifies registered SHA256
    else:
        net = build_network(read_bundle_configs(config.MODEL_BUNDLE_DIR)[0]["network_def"]).to(dev)
    for p in net.parameters():
        p.requires_grad_(True)
    net.train()
    model = DDP(net, device_ids=[dev.index] if a.backend == "nccl" else None, output_device=dev.index if a.backend == "nccl" else None)

    # ---- data ----
    train_items, val_items = datalist("train"), datalist("val")
    if a.val_max_cases:
        val_items = val_items[: a.val_max_cases]
    sampler = DistributedSampler(train_items, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=False)
    loader = DataLoader(Dataset(train_items, transform=build_transforms(a.roi)), batch_size=a.batch_size, sampler=sampler,
                        num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0,
                        prefetch_factor=4 if a.workers > 0 else None)
    steps_per_epoch = math.ceil(len(train_items) / (world * a.batch_size))

    loss_fn = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16")
    inf = read_bundle_configs(config.MODEL_BUNDLE_DIR)[0]["inferer"]
    val_roi, val_overlap = tuple(inf["roi_size"]), float(inf["overlap"])

    start_epoch, best, history = 0, -1.0, []
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"], ck["best"], ck["history"]
        old_epochs = ck.get("args", {}).get("epochs", a.epochs)
        if old_epochs != a.epochs:
            # Cosine schedule was defined for the old run length: continue on the cosine curve of the NEW length
            # (closed form at the resume epoch), otherwise lr could already be ~0.
            sched.T_max = a.epochs
            for g, base_lr in zip(opt.param_groups, sched.base_lrs):
                g["lr"] = sched.eta_min + (base_lr - sched.eta_min) * (1 + math.cos(math.pi * start_epoch / a.epochs)) / 2
            log0(rank, f"WARNING: --epochs changed on resume ({old_epochs} -> {a.epochs}); cosine schedule re-based, "
                       f"lr now {opt.param_groups[0]['lr']:.3g}")
        log0(rank, f"resumed from {config.relpath(a.resume)} at epoch {start_epoch} (best {best:.4f})")

    log0(rank, f"world {world} x {torch.cuda.get_device_name(dev)} | train {len(train_items)} | val {len(val_items)} | "
               f"epochs {a.epochs} | steps/epoch {steps_per_epoch} | batch/GPU {a.batch_size} (effective {a.batch_size * world}) | "
               f"lr {a.lr} | amp {a.amp} | tf32 {not a.no_tf32} | roi {a.roi} | out {config.relpath(out)}")
    train_log = []
    t_run = time.perf_counter()
    for epoch in range(start_epoch, a.epochs):
        sampler.set_epoch(epoch)
        t_ep, losses, step = time.perf_counter(), [], 0
        torch.cuda.reset_peak_memory_stats(dev)
        bar = progress(rank, min(steps_per_epoch, a.max_steps or steps_per_epoch), f"epoch {epoch + 1}/{a.epochs}", "step")
        for batch in loader:
            x, y = batch["image"].to(dev, non_blocking=True), batch["label"].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = loss_fn(model(x), y)
            if a.amp == "fp16":
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            losses.append(float(loss.detach()))
            step += 1
            if bar is not None:
                bar.set_postfix_str(f"loss(50) {np.mean(losses[-50:]):.4f} lr {opt.param_groups[0]['lr']:.2e} "
                                    f"mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f}G", refresh=False)
                bar.update(1)
            elif step % 50 == 0:
                log0(rank, f"  epoch {epoch + 1} step {step}/{steps_per_epoch} loss(rank0, last 50) {np.mean(losses[-50:]):.4f} "
                           f"| {time.perf_counter() - t_ep:.0f}s")
            if a.max_steps and step >= a.max_steps:
                break
        if bar is not None:
            bar.close()
        sched.step()
        ep_loss = all_mean(float(np.mean(losses)) if losses else float("nan"), dev)
        ep_time = time.perf_counter() - t_ep
        peak = torch.cuda.max_memory_allocated(dev) / 2**30
        rec = {"epoch": epoch + 1, "mean_loss_all_ranks": ep_loss, "steps": step, "epoch_time_s": ep_time,
               "lr_next": opt.param_groups[0]["lr"], "peak_alloc_gib_rank0": peak}
        log0(rank, f"epoch {epoch + 1}/{a.epochs} loss {ep_loss:.4f} | {ep_time:.0f}s | peak {peak:.1f} GiB/GPU")

        do_val = (epoch + 1) % a.val_interval == 0 or epoch + 1 == a.epochs
        if do_val:
            t_v = time.perf_counter()
            vdf = validate(model.module, val_items, rank, world, dev, amp_dtype, val_roi, val_overlap)
            vs = summarize_val(vdf)
            torch.cuda.empty_cache()                         # release validation buffers before training resumes
            rec.update({"val_time_s": time.perf_counter() - t_v, **{f"val_{k}": v for k, v in vs.items()}})
            improved = vs[SELECTION_METRIC] > best
            if improved:
                best = vs[SELECTION_METRIC]
            if is_main(rank):
                vdf.to_csv(out / f"val_per_case_epoch{epoch + 1}.csv", index=False)
                if improved:
                    torch.save(model.module.state_dict(), out / "model_best.pt")
                log0(rank, f"  val (n={vs['n_cases']}) Dice WT/TC/ET {vs['WT_dice_mean']:.4f}/{vs['TC_dice_mean']:.4f}/"
                           f"{vs['ET_dice_mean']:.4f} | NSD {vs['WT_nsd_mean']:.3f}/{vs['TC_nsd_mean']:.3f}/{vs['ET_nsd_mean']:.3f} "
                           f"| {SELECTION_METRIC} {vs[SELECTION_METRIC]:.4f}{'  * new best' if improved else ''} "
                           f"| {rec['val_time_s']:.0f}s")
        history.append(rec)
        train_log.append(rec)
        if is_main(rank):
            torch.save(model.module.state_dict(), out / "model_last.pt")
            torch.save({"model": model.module.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best, "history": history,
                        "args": vars(a) | {"resume": str(a.resume) if a.resume else None}}, out / "checkpoint_last.pt")
            pd.DataFrame(history).to_csv(out / "val_history.csv", index=False)
        dist.barrier()

    if is_main(rank):
        base_sha_after = sha256_file(base_ckpt)
        best_row = max((h for h in history if f"val_{SELECTION_METRIC}" in h), key=lambda h: h[f"val_{SELECTION_METRIC}"], default=None)
        prov = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": tag,
            "base_checkpoint": config.relpath(base_ckpt), "base_checkpoint_sha256": base_sha_before,
            "base_checkpoint_unchanged": base_sha_before == base_sha_after, "init": a.init,
            "model_best": config.relpath(out / "model_best.pt") if (out / "model_best.pt").exists() else None,
            "model_best_sha256": sha256_file(out / "model_best.pt") if (out / "model_best.pt").exists() else None,
            "best_epoch": best_row["epoch"] if best_row else None, "best_" + SELECTION_METRIC: best,
            "selection": f"max {SELECTION_METRIC} on GoAT val split (pre-specified); BraTS-Africa never used",
            "distributed": {"world_size": world, "backend": a.backend, "gpu": torch.cuda.get_device_name(dev),
                            "batch_per_gpu": a.batch_size, "effective_batch": a.batch_size * world,
                            "sampler": "DistributedSampler(shuffle, seed)", "norm": "GroupNorm (no SyncBN needed)"},
            "recipe": {"loss": "DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True)",
                       "optimizer": f"Adam(lr={a.lr}, weight_decay={a.weight_decay})", "scheduler": f"CosineAnnealingLR(T_max={a.epochs})",
                       "amp": a.amp, "tf32": not a.no_tf32, "roi": list(a.roi), "epochs": a.epochs, "seed": a.seed,
                       "max_steps_per_epoch": a.max_steps, "val_interval": a.val_interval, "val_max_cases": a.val_max_cases,
                       "label_conversion": "BraTS-2023 -> [TC={1,3}, WT={1,2,3}, ET={3}]",
                       "val_inference": {"roi": list(val_roi), "overlap": val_overlap, "threshold": config.PRED_THRESHOLD}},
            "data": {"train_cases": len(train_items), "val_cases": len(val_items),
                     "split_file_sha256": sha256_file(ROOT / "outputs" / "goat_finetune" / "manifests" / "split_goat.csv")},
            "total_time_s": time.perf_counter() - t_run, "history": history, "environment": environment_info(),
        }
        write_json(out / "train_provenance.json", prov)
        log0(rank, json.dumps({k: prov[k] for k in ("best_epoch", "best_" + SELECTION_METRIC, "model_best", "base_checkpoint_unchanged",
                                                    "total_time_s")}, indent=1))
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
