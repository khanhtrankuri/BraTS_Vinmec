#!/usr/bin/env python
"""Paired comparison: pretrained baseline vs fine-tuned model (Dice, HD95, NSD) on GoAT-val and BraTS-Africa.

    python scripts/compare_finetune.py --tag ep1

Inputs (per_case_metrics.csv written by evaluate_brats_africa.py):
  GoAT val  : outputs/goat_finetune/eval_goat_val_baseline/   vs  outputs/goat_finetune/eval_goat_val_<tag>/
  BraTS-Africa (test): outputs/brats_africa_eval/            vs  outputs/goat_finetune/eval_africa_<tag>/
Statistics: per-patient paired differences (fine-tuned - baseline); BCa bootstrap 95% CI of the mean difference
(config.BOOTSTRAP_RESAMPLES, fixed seed); Wilcoxon signed-rank p (descriptive, no multiplicity correction).
Cases where a metric is undefined (N/A) in either model are dropped pairwise; n is reported.
Outputs: outputs/goat_finetune/comparison_<tag>.csv, comparison_<tag>.md, figures/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sstats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from neuroguard import config  # noqa: E402
from neuroguard.stats import paired_bootstrap_diff  # noqa: E402

FT = ROOT / "outputs" / "goat_finetune"
METRICS = (("dice", "Dice", True), ("hd95_mm", "HD95 (mm)", False), ("nsd", f"NSD@{config.NSD_TOLERANCE_MM:g}mm", True))
REGIONS = config.REGIONS


def load(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    return d[d.status == "success"].set_index("case_id")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="ep1")
    a = ap.parse_args()
    sets = {
        "GoAT-val (in-distribution, n≈270)": (FT / "eval_goat_val_baseline", FT / f"eval_goat_val_{a.tag}", None),
        "BraTS-Africa glioma (test, primary)": (ROOT / "outputs" / "brats_africa_eval", FT / f"eval_africa_{a.tag}", "presumed_glioma"),
        "BraTS-Africa other neoplasms (test, exploratory)": (ROOT / "outputs" / "brats_africa_eval", FT / f"eval_africa_{a.tag}", "other_cns_neoplasm"),
    }
    rows = []
    for name, (bdir, fdir, cohort) in sets.items():
        b, f = load(bdir / "metrics" / "per_case_metrics.csv"), load(fdir / "metrics" / "per_case_metrics.csv")
        if cohort:
            b, f = b[b.cohort == cohort], f[f.cohort == cohort]
        ids = b.index.intersection(f.index)
        for r in REGIONS:
            for key, lab, higher_better in METRICS:
                x, y = b.loc[ids, f"{r}_{key}"].astype(float), f.loc[ids, f"{r}_{key}"].astype(float)
                ok = x.notna() & y.notna()
                d = paired_bootstrap_diff(y.values, x.values)
                w = sstats.wilcoxon(y[ok], x[ok]).pvalue if ok.sum() > 5 and (y[ok] != x[ok]).any() else np.nan
                diff = d["estimate"]
                better = None if diff is None or d["ci_low"] is None else (
                    "improved" if ((d["ci_low"] > 0) if higher_better else (d["ci_high"] < 0)) else
                    "worse" if ((d["ci_high"] < 0) if higher_better else (d["ci_low"] > 0)) else "no clear change")
                rows.append({"dataset": name, "region": r, "metric": lab, "n_pairs": int(ok.sum()),
                             "baseline_mean": x[ok].mean(), "finetuned_mean": y[ok].mean(),
                             "baseline_median": x[ok].median(), "finetuned_median": y[ok].median(),
                             "mean_diff": diff, "ci_low": d["ci_low"], "ci_high": d["ci_high"], "wilcoxon_p": w,
                             "verdict_95ci": better})
    df = pd.DataFrame(rows)
    df.to_csv(FT / f"comparison_{a.tag}.csv", index=False)
    run_dir = FT / f"run_{a.tag}" if (FT / f"run_{a.tag}").exists() else FT / a.tag   # single-GPU | DDP (train_h200_ddp.py)
    prov = json.loads((run_dir / "train_provenance.json").read_text())
    if (run_dir / "train_log.csv").exists():
        log = pd.read_csv(run_dir / "train_log.csv")
    else:                                     # DDP run: one row per epoch
        log = pd.read_csv(run_dir / "val_history.csv").rename(columns={"epoch": "step", "mean_loss_all_ranks": "loss"})
    figd = FT / "figures"
    figd.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(log.step, log.loss, color="#c9d4e3", lw=0.8, label="per step")
    ax.plot(log.step, log.loss.rolling(50, min_periods=1).mean(), color="#338CED", lw=2, label="rolling mean (50)")
    ax.set_xlabel("step (1 case / step)" if "result" in prov else "epoch (mean loss over all GPUs)")
    ax.set_ylabel("Dice loss")
    ax.set_title(f"Fine-tuning loss — {a.tag} ({len(log)} steps)", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figd / f"train_loss_{a.tag}.png", dpi=150)
    plt.close(fig)

    def f(v, nd=3):
        return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"
    if "result" in prov:   # single-GPU run
        train_line = (f"- Train: {prov['data']['train_cases']} GoAT cases, {prov['recipe']['steps']} steps, {prov['recipe']['epochs']} epoch(s), "
                      f"{prov['result']['train_time_s'] / 60:.1f} min, peak {prov['result']['peak_cuda_allocated_gib']:.1f} GiB; "
                      f"loss first 50 steps {prov['result']['mean_loss_first_50']:.4f} -> last 50 {prov['result']['mean_loss_last_50']:.4f}.")
        ft_ckpt, ft_sha = prov["finetuned_checkpoint"], prov["finetuned_checkpoint_sha256"]
    else:                  # DDP run
        train_line = (f"- Train (DDP x{prov['distributed']['world_size']} {prov['distributed']['gpu']}): {prov['data']['train_cases']} GoAT "
                      f"cases, {prov['recipe']['epochs']} epochs, {prov['total_time_s'] / 3600:.2f} h; best epoch {prov['best_epoch']} "
                      f"(GoAT-val mean Dice {prov['best_mean_dice_WT_TC_ET']:.4f}).")
        ft_ckpt, ft_sha = prov["model_best"], prov["model_best_sha256"]
    md = [f"# Fine-tuning {a.tag}: baseline (pretrained) vs fine-tuned — Dice / HD95 / NSD", "", train_line,
          f"- Base checkpoint SHA256 `{prov['base_checkpoint_sha256'][:16]}…` unchanged: {prov['base_checkpoint_unchanged']}; "
          f"fine-tuned `{ft_ckpt}` SHA256 `{(ft_sha or '')[:16]}…`.",
          "- Paired per-patient differences (fine-tuned − baseline), BCa bootstrap 95% CI. HD95: negative = better.", ""]
    for name in sets:
        md += [f"## {name}", "", "| Region | Metric | n | Baseline mean | Fine-tuned mean | Δ mean [95% CI] | Wilcoxon p | Verdict |",
               "|---|---|---|---|---|---|---|---|"]
        for _, r in df[df.dataset == name].iterrows():
            nd = 2 if "HD95" in r.metric else 3
            md.append(f"| {r.region} | {r.metric} | {r.n_pairs} | {f(r.baseline_mean, nd)} | {f(r.finetuned_mean, nd)} | "
                      f"{f(r.mean_diff, nd)} [{f(r.ci_low, nd)}, {f(r.ci_high, nd)}] | {f(r.wilcoxon_p, 4)} | {r.verdict_95ci} |")
        md.append("")
    (FT / f"comparison_{a.tag}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
