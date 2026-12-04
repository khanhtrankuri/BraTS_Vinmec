#!/usr/bin/env python
"""Aggregate statistics, subgroup/failure analysis, figures and reports for the BraTS-Africa evaluation.

Reads only the artifacts produced by evaluate_brats_africa.py (no inference is run):

    python scripts/analyze_brats_africa.py [--output-dir outputs/brats_africa_eval]
                                           [--sensitivity-dir outputs/brats_africa_eval/sensitivity_orientation]

Statistical conventions
  * Unit of analysis = patient (one value per case and region). Slices are never treated as samples.
  * Undefined values (N/A, see empty-mask convention) are dropped and the contributing n is reported.
  * 95% CI of the mean: patient-level bootstrap, B = config.BOOTSTRAP_RESAMPLES, seed = config.BOOTSTRAP_SEED;
    BCa interval (percentile interval also stored).
  * Proportions: Wilson score 95% CI.
  * Correlations: Spearman rank correlation (monotone, robust to skewed volumes), reported with n and p.
  * Subgroups with n < 10 are labelled exploratory.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage, stats as sstats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuroguard import brats_africa as ba  # noqa: E402
from neuroguard import config  # noqa: E402
from neuroguard import visualization as viz  # noqa: E402
from neuroguard.pipeline import write_json  # noqa: E402
from neuroguard.stats import bootstrap_ci, paired_bootstrap_diff, proportion  # noqa: E402

DEFAULT_OUT = ROOT / "outputs" / "brats_africa_eval"
REGIONS = config.REGIONS
RC = {r: np.array(config.REGION_COLORS[r]) / 255 for r in REGIONS}
COHORT_LABEL = {ba.GLIOMA: "Presumed glioma (primary)", ba.OTHER: "Other CNS neoplasm (secondary)", ba.UNKNOWN: "Unknown"}
METRICS = ("dice", "dice_brats_convention", "hd95_mm", "nsd", "sensitivity", "precision", "pred_volume_cm3", "ref_volume_cm3",
           "signed_volume_error_cm3", "abs_volume_error_cm3", "rel_volume_error_pct")
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
# Pre-specified descriptive error-category rules (applied identically to every case; not tuned)
ERROR_RULES = {
    "under_segmentation_WT": "WT sensitivity < 0.80 and predicted WT volume < 0.80 x reference",
    "over_segmentation_WT": "WT precision < 0.80 and predicted WT volume > 1.25 x reference",
    "missed_ET": "reference ET present, predicted ET absent",
    "false_ET": "reference ET absent, predicted ET present",
    "low_ET_overlap": "reference and prediction ET present, ET Dice < 0.30",
    "incorrect_TC_extent": "TC Dice < 0.50 while WT Dice >= 0.80",
    "excessive_WT_extent": "WT precision < 0.70",
    "disconnected_regions": "predicted WT has >= 3 more components (>= 10 voxels) than the reference",
    "boundary_error": "WT Dice >= 0.80 but WT HD95 > 10 mm",
}


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def finite(s) -> np.ndarray:
    a = pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)
    return a[np.isfinite(a)]


def describe(values) -> dict:
    a = finite(values)
    out = {"n_valid": int(a.size)}
    if a.size == 0:
        return {**out, "mean": None, "std": None, "median": None, "min": None, "max": None, "q25": None, "q75": None,
                "ci95_mean": None}
    ci = bootstrap_ci(a, "mean")
    out.update(mean=float(a.mean()), std=float(a.std(ddof=1)) if a.size > 1 else 0.0, median=float(np.median(a)),
               min=float(a.min()), max=float(a.max()), q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)),
               ci95_mean={"low": ci["ci_low"], "high": ci["ci_high"], "method": ci["method"], "n_resamples": ci["n_resamples"],
                          "seed": config.BOOTSTRAP_SEED, "percentile_low": ci["percentile_ci_low"],
                          "percentile_high": ci["percentile_ci_high"]})
    return out


def cohort_summary(df: pd.DataFrame, all_rows: pd.DataFrame, cohort: str | None) -> dict:
    sub = df if cohort is None else df[df.cohort == cohort]
    allc = all_rows if cohort is None else all_rows[all_rows.cohort == cohort]
    ok = sub[(sub.status == "success") & (sub.metrics_computed == True)]  # noqa: E712
    res = {"cohort": cohort or "all", "n_cases_in_manifest": int(len(allc)), "n_selected": int(len(sub)),
           "n_evaluated": int(len(ok)), "n_failed": int((sub.status == "failed").sum()),
           "n_excluded": int((sub.status == "excluded").sum()),
           "failures": sub[sub.status != "success"][["case_id", "status", "failure_stage"]].to_dict("records")
           if "failure_stage" in sub else [], "regions": {}}
    for r in REGIONS:
        rr = {m: describe(ok[f"{r}_{m}"]) for m in METRICS}
        rr["both_empty_cases"] = int(ok[f"{r}_both_empty"].astype(bool).sum())
        rr["hd95_undefined_cases"] = int(ok[f"{r}_hd95_mm"].isna().sum())
        rr["ref_present_cases"] = int(ok[f"{r}_ref_present"].astype(bool).sum())
        rr["pred_present_cases"] = int(ok[f"{r}_pred_present"].astype(bool).sum())
        res["regions"][r] = rr
    refp, predp = ok.ET_ref_present.astype(bool), ok.ET_pred_present.astype(bool)
    pos, neg = ok[refp], ok[~refp]
    res["et_analysis"] = {
        "et_positive_reference_cases": int(refp.sum()), "et_negative_reference_cases": int((~refp).sum()),
        "case_level_detection_sensitivity": proportion(int((refp & predp).sum()), int(refp.sum())),
        "false_positive_case_rate": proportion(int((~refp & predp).sum()), int((~refp).sum())),
        "et_dice_et_positive": describe(pos.ET_dice), "et_hd95_et_positive": describe(pos.ET_hd95_mm),
        "et_dice_et_negative_note": "Dice is 0 when ET is predicted but absent in the reference and N/A when both are empty",
        "et_negative_pred_et_volume_cm3": describe(neg.ET_pred_volume_cm3),
        "missed_et_cases": ok[refp & ~predp].case_id.tolist(), "false_et_cases": ok[~refp & predp].case_id.tolist(),
    }
    return res


def spearman(x, y) -> dict:
    x, y = pd.to_numeric(pd.Series(x), errors="coerce"), pd.to_numeric(pd.Series(y), errors="coerce")
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return {"n": int(ok.sum()), "rho": None, "p": None}
    r = sstats.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "rho": float(r.statistic), "p": float(r.pvalue), "method": "Spearman"}


def subgroup_table(ok: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(group_var, level, sub, scope):
        row = {"scope": scope, "grouping": group_var, "level": str(level), "n_cases": int(len(sub)),
               "exploratory": len(sub) < 10}
        for r in REGIONS:
            d = finite(sub[f"{r}_dice"])
            h = finite(sub[f"{r}_hd95_mm"])
            q = finite(sub[f"{r}_nsd"])
            row.update({f"{r}_dice_n": int(d.size), f"{r}_dice_mean": d.mean() if d.size else np.nan,
                        f"{r}_dice_median": np.median(d) if d.size else np.nan,
                        f"{r}_hd95_median": np.median(h) if h.size else np.nan,
                        f"{r}_nsd_mean": q.mean() if q.size else np.nan, f"{r}_nsd_median": np.median(q) if q.size else np.nan})
        rows.append(row)

    for _, sub in [("all", ok)]:
        for lvl, s in ok.groupby("cohort"):
            add("cohort", lvl, s, "all evaluated")
    g = ok[ok.cohort == ba.GLIOMA].copy()
    for var in ("split", "orientation_header", "et_status", "wt_volume_tertile", "meta_center", "meta_manufacturer",
                "meta_scanner_model", "meta_field_strength"):
        if var not in g or g[var].isna().all():
            continue
        for lvl, s in g.groupby(var, dropna=False):
            add(var, lvl, s, "presumed_glioma")
    return pd.DataFrame(rows)


def error_categories(row) -> list[str]:
    out = []
    f = lambda k: row.get(k)  # noqa: E731
    if f("WT_sensitivity") is not None and f("WT_sensitivity") < 0.8 and f("WT_pred_volume_cm3") < 0.8 * f("WT_ref_volume_cm3"):
        out.append("under_segmentation_WT")
    if pd.notna(f("WT_precision")) and f("WT_precision") < 0.8 and f("WT_pred_volume_cm3") > 1.25 * f("WT_ref_volume_cm3"):
        out.append("over_segmentation_WT")
    if f("ET_ref_present") and not f("ET_pred_present"):
        out.append("missed_ET")
    if not f("ET_ref_present") and f("ET_pred_present"):
        out.append("false_ET")
    if f("ET_ref_present") and f("ET_pred_present") and f("ET_dice") < 0.3:
        out.append("low_ET_overlap")
    if pd.notna(f("TC_dice")) and f("TC_dice") < 0.5 and f("WT_dice") >= 0.8:
        out.append("incorrect_TC_extent")
    if pd.notna(f("WT_precision")) and f("WT_precision") < 0.7:
        out.append("excessive_WT_extent")
    if pd.notna(f("ref_wt_components_ge10")) and f("pred_wt_components_ge10") >= f("ref_wt_components_ge10") + 3:
        out.append("disconnected_regions")
    if f("WT_dice") >= 0.8 and pd.notna(f("WT_hd95_mm")) and f("WT_hd95_mm") > 10:
        out.append("boundary_error")
    return out


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def save(fig, path: Path, caption: str, captions: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    captions[path.name] = caption


def box_strip(ax, data: list[np.ndarray], labels: list[str], colors, rng):
    bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=1.6),
                    whiskerprops=dict(color=MUTED, lw=1), capprops=dict(color=MUTED, lw=1), boxprops=dict(lw=1, color=MUTED))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor((*c, 0.18))
    for i, (d, c) in enumerate(zip(data, colors), 1):
        ax.scatter(i + rng.uniform(-0.17, 0.17, d.size), d, s=14, color=c, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xticks(range(1, len(labels) + 1), labels)


def fig_metric_box(ok, metric, ylabel, title, path, captions, rng):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    ns = {}
    for ax, coh in zip(axes, (ba.GLIOMA, ba.OTHER)):
        s = ok[ok.cohort == coh]
        data = [finite(s[f"{r}_{metric}"]) for r in REGIONS]
        ns[coh] = [d.size for d in data]
        box_strip(ax, data, [f"{r}\nn={d.size}" for r, d in zip(REGIONS, data)], [RC[r] for r in REGIONS], rng)
        style(ax, COHORT_LABEL[coh], None, ylabel if coh == ba.GLIOMA else None)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, f"{title}. One point per patient; boxes = median and IQR, whiskers 1.5 IQR. Undefined values "
         f"(empty masks) excluded; n per region shown. Glioma n={ns[ba.GLIOMA]}, other n={ns[ba.OTHER]} (WT/TC/ET).",
         captions)


def fig_hist(ok, path, captions):
    g = ok[ok.cohort == ba.GLIOMA]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, r in zip(axes, REGIONS):
        d = finite(g[f"{r}_dice"])
        ax.hist(d, bins=bins, color=RC[r], edgecolor="white", linewidth=1.5)
        style(ax, f"{r} (n={d.size})", "Dice", "Patients" if r == "WT" else None)
    fig.suptitle("Dice distribution — presumed glioma cohort", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, "Histogram of per-patient Dice (bin width 0.05), presumed-glioma cohort.", captions)


def fig_volume(ok, path, captions):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, r in zip(axes, REGIONS):
        for coh, mk in ((ba.GLIOMA, "o"), (ba.OTHER, "^")):
            s = ok[ok.cohort == coh]
            ax.scatter(s[f"{r}_ref_volume_cm3"], s[f"{r}_pred_volume_cm3"], s=18, marker=mk,
                       color=RC[r] if coh == ba.GLIOMA else "white", edgecolor=RC[r], linewidth=1,
                       label=f"{'glioma' if coh == ba.GLIOMA else 'other'} (n={len(s)})", zorder=3)
        m = max(ok[f"{r}_ref_volume_cm3"].max(), ok[f"{r}_pred_volume_cm3"].max()) * 1.05
        ax.plot([0, m], [0, m], color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_xlim(0, m)
        ax.set_ylim(0, m)
        style(ax, r, "Reference volume (cm³)", "Predicted volume (cm³)" if r == "WT" else None)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle("Predicted vs reference volume (dashed = identity)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, "Predicted versus reference volume per patient and region (filled = presumed glioma, open = other "
         "neoplasm). Volumes from voxel count × |det(affine)|.", captions)


def fig_volerr(ok, path, captions, rng):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, coh in zip(axes, (ba.GLIOMA, ba.OTHER)):
        s = ok[ok.cohort == coh]
        data = [finite(s[f"{r}_abs_volume_error_cm3"]) for r in REGIONS]
        box_strip(ax, data, [f"{r}\nn={d.size}" for r, d in zip(REGIONS, data)], [RC[r] for r in REGIONS], rng)
        style(ax, COHORT_LABEL[coh], None, "|Predicted − reference| (cm³)" if coh == ba.GLIOMA else None)
    fig.suptitle("Absolute volume error", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, "Absolute volume error per patient (cm³).", captions)


def fig_dice_vs_volume(ok, path, captions, corr):
    g = ok[ok.cohort == ba.GLIOMA]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = g.WT_ref_volume_cm3
    for ax, (col, lab, r) in zip(axes, (("WT_dice", "WT Dice", "WT"), ("WT_hd95_mm", "WT HD95 (mm)", "WT"),
                                        ("WT_abs_volume_error_cm3", "WT |volume error| (cm³)", "WT"))):
        ax.scatter(x, g[col], s=18, color=RC[r], edgecolor="white", linewidth=0.6, zorder=3)
        c = corr.get(col, {})
        rho = f"Spearman ρ={c['rho']:.2f}, p={c['p']:.3g}, n={c['n']}" if c.get("rho") is not None else "n/a"
        style(ax, lab, "Reference WT volume (cm³)", None)
        ax.text(0.02, 0.98, rho, transform=ax.transAxes, va="top", fontsize=8, color=MUTED)
    fig.suptitle("Performance vs tumour size — presumed glioma", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, "WT Dice, WT HD95 and WT absolute volume error versus reference WT volume, presumed-glioma cohort.", captions)


def fig_latency(bench, path, captions):
    b = bench[(bench.status == "success") & (~bench.cached.astype(bool))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    if len(b):
        axes[0].hist(b.inference_s * 1000, bins=25, color=RC["WT"], edgecolor="white", linewidth=1.5)
        med = b.inference_s.median() * 1000
        axes[0].axvline(med, color=INK, lw=1)
        axes[0].text(med, axes[0].get_ylim()[1] * 0.95, f" median {med:.0f} ms", fontsize=8, color=INK, va="top")
        stagecols = ["loading_s", "preprocessing_s", "inference_s", "postprocessing_export_s", "evaluation_s"]
        med_stage = [b[c].median() for c in stagecols]
        axes[1].barh(["load", "preprocess", "GPU inference", "postprocess+export", "evaluation"], med_stage,
                     color=RC["WT"], height=0.55)
        for i, v in enumerate(med_stage):
            axes[1].text(v, i, f" {v:.2f} s", va="center", fontsize=8, color=INK)
    style(axes[0], f"Warm GPU inference latency (n={len(b)})", "ms per case (sliding window, AMP fp16)", "Cases")
    style(axes[1], "Median per-stage duration", "seconds", None)
    axes[1].grid(axis="x", color=GRID, lw=0.6)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, path, f"RTX 4090 timing, freshly inferred cases only (n={len(b)}); cold model load and the warm-up pass "
         "excluded. GPU timing uses torch.cuda.synchronize().", captions)


def fig_memory(bench, path, captions):
    b = bench[(bench.status == "success") & (~bench.cached.astype(bool))]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    if len(b):
        vals = [b.peak_allocated_mib.median(), b.peak_allocated_mib.max(), b.peak_reserved_mib.max()]
        labs = ["peak allocated\n(median)", "peak allocated\n(max)", "peak reserved\n(max)"]
        ax.bar(labs, vals, color=RC["WT"], width=0.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f} MiB", ha="center", va="bottom", fontsize=9, color=INK)
        ax.axhline(23.5 * 1024, color=MUTED, ls="--", lw=1)
        ax.text(2.3, 23.5 * 1024, "24 GB card (23.5 GiB usable)", fontsize=8, color=MUTED, ha="right", va="bottom")
    style(ax, f"CUDA memory per case (n={len(b)})", None, "MiB")
    fig.tight_layout()
    save(fig, path, "Peak CUDA memory from torch.cuda.max_memory_allocated/reserved, reset before each case "
         "(NVML unavailable on this host).", captions)


def fig_sensitivity(ok, sens, path, captions):
    m = ok.merge(sens, on="case_id", suffixes=("", "_h"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, r in zip(axes, REGIONS):
        a, b = m[f"{r}_dice"], m[f"{r}_dice_h"]
        okk = a.notna() & b.notna()
        for coh, mk in ((ba.GLIOMA, "o"), (ba.OTHER, "^")):
            s = okk & (m.cohort == coh)
            ax.scatter(a[s], b[s], s=16, marker=mk, color=RC[r] if coh == ba.GLIOMA else "white", edgecolor=RC[r], lw=1,
                       label=f"{'glioma' if coh == ba.GLIOMA else 'other'} (n={int(s.sum())})", zorder=3)
        ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
        style(ax, r, "Dice — official raw voxel order (primary)", "Dice — orientation-harmonized" if r == "WT" else None)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Pre-specified sensitivity analysis: input voxel layout", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, path, "Per-patient Dice under the primary protocol vs the orientation-harmonized protocol.", captions)


# --------------------------------------------------------------------------------------
# gallery
# --------------------------------------------------------------------------------------
def case_paths(man_row) -> dict:
    return {k: ROOT / man_row[f"{k}_path"] for k in ("t1c", "t2f", "seg")}


def gallery_case(cid, man_row, pred_path: Path, metrics_row: dict, out_path: Path, reason: str):
    p = case_paths(man_row)
    t1c, t2f = nib.load(str(p["t1c"])), nib.load(str(p["t2f"]))
    aff = t1c.affine
    ref = np.asanyarray(nib.load(str(p["seg"])).dataobj).astype(np.uint8)
    pred = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
    ref18 = np.where(ref == 3, 4, ref).astype(np.uint8)  # DISPLAY ONLY: 2023 ET=3 -> 4 so colours match; file untouched
    vols = {"T1ce": viz.to_ras(t1c.get_fdata(dtype=np.float32), aff), "FLAIR": viz.to_ras(t2f.get_fdata(dtype=np.float32), aff)}
    P, R = viz.to_ras(pred, aff), viz.to_ras(ref18, aff)
    zooms = viz.ras_zooms(aff)
    union = (P > 0) | (R > 0)
    fig, axes = plt.subplots(3, 5, figsize=(15, 9.6), facecolor="#0e1117")
    for row_i, plane in enumerate(("axial", "coronal", "sagittal")):
        ax_i = viz.PLANE_AXIS[plane]
        other = tuple(a for a in range(3) if a != ax_i)
        area = union.sum(axis=other) if union.any() else np.ones(union.shape[ax_i])
        idx = int(np.argmax(area))  # rule: slice with the largest reference ∪ prediction WT area (not hand-picked)
        sl = lambda v: viz.display_slice(v, plane, idx)  # noqa: E731
        asp = viz.display_aspect(zooms, plane)
        g1 = viz.to_gray_rgb(sl(vols["T1ce"]), viz.intensity_window(vols["T1ce"]))
        g2 = viz.to_gray_rgb(sl(vols["FLAIR"]), viz.intensity_window(vols["FLAIR"]))
        pw, rw = sl(P) > 0, sl(R) > 0
        err = g2.astype(np.float32).copy()
        err[pw & ~rw] = 0.35 * err[pw & ~rw] + 0.65 * np.array(viz.DIFF_COLORS["FP"])
        err[~pw & rw] = 0.35 * err[~pw & rw] + 0.65 * np.array(viz.DIFF_COLORS["FN"])
        panels = [(g1, "T1ce"), (g2, "FLAIR"), (viz.overlay_regions(g2, sl(R)), "REFERENCE (BraTS 2023 label)"),
                  (viz.overlay_regions(g2, sl(P)), "AI PREDICTION"), (err.clip(0, 255).astype(np.uint8), "WT errors: FP / FN")]
        for col, (img, title) in enumerate(panels):
            ax = axes[row_i, col]
            ax.imshow(img, aspect=asp, interpolation="nearest")
            ax.set_axis_off()
            viz._annotate(ax, plane)
            ax.set_title(f"{title}\n{plane} slice {idx}" if row_i == 0 else f"{plane} slice {idx}", color="#e6e6e6", fontsize=9)
    handles = [Patch(color=RC[r], label=r) for r in REGIONS] + [
        Patch(color=np.array(viz.DIFF_COLORS["FP"]) / 255, label="FP (AI only, WT)"),
        Patch(color=np.array(viz.DIFF_COLORS["FN"]) / 255, label="FN (reference only, WT)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, facecolor="#222", labelcolor="w", framealpha=0.8)

    def f(k, nd=3):
        v = metrics_row.get(k)
        return "N/A" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
    txt = (f"{cid} | {metrics_row.get('cohort')} | selected for: {reason}\n"
           f"Dice WT {f('WT_dice')}  TC {f('TC_dice')}  ET {f('ET_dice')} | HD95 mm WT {f('WT_hd95_mm', 1)}  TC {f('TC_hd95_mm', 1)}  "
           f"ET {f('ET_hd95_mm', 1)} | WT vol ref {f('WT_ref_volume_cm3', 1)} / AI {f('WT_pred_volume_cm3', 1)} cm³ | "
           f"ET vol ref {f('ET_ref_volume_cm3', 2)} / AI {f('ET_pred_volume_cm3', 2)} cm³\n"
           f"Error categories: {metrics_row.get('error_categories') or 'none'} | Scanner metadata: not available "
           f"(TCIA spreadsheet not obtained) | QC: {metrics_row.get('qc_overall')}")
    fig.suptitle(txt, color="#e6e6e6", fontsize=9.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, facecolor="#0e1117")
    plt.close(fig)


def label_confusion(ok: pd.DataFrame, man: pd.DataFrame, out_dir: Path) -> dict:
    """Pooled voxel confusion matrix (model BraTS-2018 labels x reference BraTS-2023 labels) per cohort.

    Independent check of the label mapping and of WHERE sub-region errors occur (voxels where either mask is non-zero).
    """
    res = {}
    for coh in (ba.GLIOMA, ba.OTHER):
        C = np.zeros((5, 4), np.int64)
        for cid in ok[ok.cohort == coh].case_id:
            ref = np.asanyarray(nib.load(str(ROOT / man.loc[cid, "seg_path"])).dataobj).astype(np.int64).ravel()
            pr = np.asanyarray(nib.load(str(out_dir / "predictions" / cid / "segmentation_pred.nii.gz")).dataobj).astype(np.int64).ravel()
            m = (ref > 0) | (pr > 0)
            C += np.bincount(pr[m] * 4 + ref[m], minlength=20).reshape(5, 4)
        df = pd.DataFrame(C[[0, 1, 2, 4]], index=["pred_0_background", "pred_1_NCR/NET", "pred_2_ED", "pred_4_ET"],
                          columns=["ref_0_background", "ref_1_NCR", "ref_2_SNFH", "ref_3_ET"])
        df.to_csv(out_dir / "metrics" / f"label_confusion_{coh}.csv")
        colpct = (100 * df / df.sum(0)).round(2)
        res[coh] = {"voxels": df.to_dict(), "percent_of_reference_label": colpct.to_dict()}
    return res


def ref_components(man_row) -> int:
    ref = np.asanyarray(nib.load(str(ROOT / man_row["seg_path"])).dataobj) > 0
    if not ref.any():
        return 0
    lab, n = ndimage.label(ref, structure=np.ones((3, 3, 3), bool))
    return int((np.bincount(lab.ravel())[1:] >= config.QC_THRESHOLDS["min_component_voxels"]).sum())


# --------------------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------------------
def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "N/A"
    return f"{v:.{nd}f}"


def ci_txt(d, nd=3):
    c = d.get("ci95_mean") or {}
    return f"{fmt(d.get('mean'), nd)} [{fmt(c.get('low'), nd)}, {fmt(c.get('high'), nd)}]" if c else fmt(d.get("mean"), nd)


def main_table(summ: dict, lang="en") -> str:
    tau = f"{config.NSD_TOLERANCE_MM:g}"
    T = {"en": {"h": "Metric", "dm": "Mean Dice [95% CI]", "dmed": "Median Dice (IQR)", "dsd": "Dice SD", "drng": "Dice min–max",
                "hmed": "HD95 median (IQR), mm", "hm": "HD95 mean [95% CI], mm",
                "nm": f"Mean NSD @ {tau} mm [95% CI]", "nmed": f"Median NSD @ {tau} mm (IQR)", "nsd": "NSD SD",
                "sens": "Sensitivity mean", "prec": "Precision mean", "mae": "Volume MAE, cm³ (mean)",
                "sv": "Volume error median (signed), cm³", "rv": "Relative volume error median, %", "n": "n (Dice / HD95 / NSD)"},
         "vi": {"h": "Chỉ số", "dm": "Dice trung bình [KTC 95%]", "dmed": "Dice trung vị (IQR)", "dsd": "Độ lệch chuẩn Dice",
                "drng": "Dice min–max", "hmed": "HD95 trung vị (IQR), mm", "hm": "HD95 trung bình [KTC 95%], mm",
                "nm": f"NSD @ {tau} mm trung bình [KTC 95%]", "nmed": f"NSD @ {tau} mm trung vị (IQR)", "nsd": "Độ lệch chuẩn NSD",
                "sens": "Độ nhạy trung bình", "prec": "Độ chính xác (precision) trung bình",
                "mae": "Sai số thể tích tuyệt đối trung bình (MAE), cm³", "sv": "Sai số thể tích có dấu (trung vị), cm³",
                "rv": "Sai số thể tích tương đối (trung vị), %", "n": "n (Dice / HD95 / NSD)"}}[lang]
    R = summ["regions"]

    def iqr(d, nd=3):
        return f"{fmt(d['median'], nd)} ({fmt(d['q25'], nd)}–{fmt(d['q75'], nd)})"
    rows = [
        [T["dm"]] + [ci_txt(R[r]["dice"]) for r in REGIONS],
        [T["dmed"]] + [iqr(R[r]["dice"]) for r in REGIONS],
        [T["dsd"]] + [fmt(R[r]["dice"]["std"]) for r in REGIONS],
        [T["drng"]] + [f"{fmt(R[r]['dice']['min'])}–{fmt(R[r]['dice']['max'])}" for r in REGIONS],
        [T["hmed"]] + [iqr(R[r]["hd95_mm"], 2) for r in REGIONS],
        [T["hm"]] + [ci_txt(R[r]["hd95_mm"], 2) for r in REGIONS],
        [T["nm"]] + [ci_txt(R[r]["nsd"]) for r in REGIONS],
        [T["nmed"]] + [iqr(R[r]["nsd"]) for r in REGIONS],
        [T["nsd"]] + [fmt(R[r]["nsd"]["std"]) for r in REGIONS],
        [T["sens"]] + [fmt(R[r]["sensitivity"]["mean"]) for r in REGIONS],
        [T["prec"]] + [fmt(R[r]["precision"]["mean"]) for r in REGIONS],
        [T["mae"]] + [ci_txt(R[r]["abs_volume_error_cm3"], 2) for r in REGIONS],
        [T["sv"]] + [fmt(R[r]["signed_volume_error_cm3"]["median"], 2) for r in REGIONS],
        [T["rv"]] + [fmt(R[r]["rel_volume_error_pct"]["median"], 1) for r in REGIONS],
        [T["n"]] + [f"{R[r]['dice']['n_valid']} / {R[r]['hd95_mm']['n_valid']} / {R[r]['nsd']['n_valid']}" for r in REGIONS],
    ]
    out = f"| {T['h']} | WT | TC | ET |\n|---|---|---|---|\n"
    return out + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def md_to_html_table(md: str) -> str:
    lines = [l for l in md.strip().splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:]]
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>"


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sensitivity-dir", type=Path, default=DEFAULT_OUT / "sensitivity_orientation")
    ap.add_argument("--no-gallery", action="store_true")
    args = ap.parse_args()
    out = args.output_dir
    mdir, fdir, rdir, metdir = out / "manifests", out / "figures", out / "reports", out / "metrics"
    for d in (fdir, rdir, metdir):
        d.mkdir(parents=True, exist_ok=True)
    pc_path = metdir / "per_case_metrics.csv"
    if not pc_path.exists():
        print(f"BLOCKED: {pc_path} not found - run evaluate_brats_africa.py (full run) first")
        return 2
    df = pd.read_csv(pc_path)
    man = pd.read_csv(mdir / "dataset_manifest.csv").set_index("case_id")
    bench = pd.read_csv(out / "gpu_benchmark.csv")
    run = json.loads((out / "logs" / "run_summary.json").read_text())
    prov = json.loads((out / "config" / "model_provenance.json").read_text())
    cfg = json.loads((out / "config" / "evaluation_config.json").read_text())
    audit = json.loads((mdir / "dataset_audit.json").read_text())
    source = json.loads((mdir / "dataset_source.json").read_text())
    xcheck = json.loads((mdir / "challenge_release_crosscheck.json").read_text())
    split_def = json.loads((mdir / "split_definition.json").read_text())
    rng = np.random.default_rng(config.SEED)
    captions: dict[str, str] = {}

    ok = df[(df.status == "success") & (df.metrics_computed == True)].copy()  # noqa: E712
    ok["et_status"] = np.where(ok.ET_ref_present.astype(bool), "ET present in reference", "ET absent in reference")
    ok["ref_wt_components_ge10"] = [ref_components(man.loc[c]) for c in ok.case_id]
    g_idx = ok.cohort == ba.GLIOMA
    ok.loc[g_idx, "wt_volume_tertile"] = pd.qcut(ok.loc[g_idx, "WT_ref_volume_cm3"], 3,
                                                 labels=["T1 smallest", "T2 middle", "T3 largest"]).astype(str)
    ok["error_categories"] = ["; ".join(error_categories(r)) for r in ok.to_dict("records")]

    # ---- summaries ----
    summaries = {c: cohort_summary(df, df, c) for c in (ba.GLIOMA, ba.OTHER)}
    summaries["all"] = cohort_summary(df, df, None)
    for k, s in summaries.items():
        s.update({"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol": run["protocol"],
                  "bootstrap": {"resamples": config.BOOTSTRAP_RESAMPLES, "seed": config.BOOTSTRAP_SEED, "interval": "BCa"},
                  "empty_mask_convention": ba.EMPTY_CONVENTION})
    g = ok[g_idx]
    corr = {col: spearman(g.WT_ref_volume_cm3, g[col]) for col in
            ("WT_dice", "TC_dice", "ET_dice", "WT_hd95_mm", "WT_abs_volume_error_cm3", "WT_rel_volume_error_pct")}
    corr_other = {col: spearman(ok[~g_idx].WT_ref_volume_cm3, ok[~g_idx][col]) for col in ("WT_dice", "TC_dice")}
    summaries[ba.GLIOMA]["size_dependence_spearman_vs_ref_WT_volume"] = corr
    summaries[ba.OTHER]["size_dependence_spearman_vs_ref_WT_volume"] = corr_other
    # ET-present vs absent
    for k, coh in ((ba.GLIOMA, ba.GLIOMA), (ba.OTHER, ba.OTHER)):
        s = ok[ok.cohort == coh]
        summaries[k]["by_et_presence"] = {lvl: {r: describe(ss[f"{r}_dice"]) for r in REGIONS} for lvl, ss in s.groupby("et_status")}
        summaries[k]["error_category_counts"] = {cat: int(s.error_categories.str.contains(cat).sum()) for cat in ERROR_RULES}
    # split-level (recorded once; holdout outcomes must not drive future selection)
    summaries[ba.GLIOMA]["by_split"] = {lvl: {r: describe(ss[f"{r}_dice"]) for r in REGIONS} for lvl, ss in g.groupby("split")}
    cmp_glioma_other = {r: {"mannwhitney_p_dice": float(sstats.mannwhitneyu(finite(g[f"{r}_dice"]), finite(ok[~g_idx][f"{r}_dice"])).pvalue)}
                        for r in REGIONS}
    summaries[ba.OTHER]["glioma_vs_other_mannwhitney"] = cmp_glioma_other

    # sensitivity analysis
    sens_summary = None
    sens_df = None
    sp = args.sensitivity_dir / "metrics" / "per_case_metrics.csv"
    if sp.exists():
        sdf = pd.read_csv(sp)
        sok = sdf[(sdf.status == "success") & (sdf.metrics_computed == True)]  # noqa: E712
        sens_df = sok[["case_id"] + [f"{r}_{k}" for k in ("dice", "hd95_mm", "nsd") for r in REGIONS if f"{r}_{k}" in sok]]
        sens_summary = {"protocol": "orientation_harmonized", "n_success": int(len(sok)), "n_failed": int((sdf.status == "failed").sum())}
        for coh in (ba.GLIOMA, ba.OTHER):
            m = ok[ok.cohort == coh].merge(sens_df, on="case_id", suffixes=("", "_h"))
            sens_summary[coh] = {r: {"primary_mean": float(finite(m[f"{r}_dice"]).mean()),
                                     "harmonized_mean": float(finite(m[f"{r}_dice_h"]).mean()),
                                     "paired_mean_diff_harmonized_minus_primary": paired_bootstrap_diff(m[f"{r}_dice_h"], m[f"{r}_dice"]),
                                     "wilcoxon_p": float(sstats.wilcoxon(*[m[[f"{r}_dice_h", f"{r}_dice"]].dropna()[c] for c in
                                                                         (f"{r}_dice_h", f"{r}_dice")]).pvalue)
                                     if len(m[[f"{r}_dice_h", f"{r}_dice"]].dropna()) > 5 else None,
                                     **({"nsd_primary_mean": float(finite(m[f"{r}_nsd"]).mean()),
                                         "nsd_harmonized_mean": float(finite(m[f"{r}_nsd_h"]).mean()),
                                         "nsd_paired_mean_diff_harmonized_minus_primary": paired_bootstrap_diff(m[f"{r}_nsd_h"], m[f"{r}_nsd"])}
                                        if f"{r}_nsd_h" in m else {})}
                                 for r in REGIONS}
        write_json(metdir / "sensitivity_orientation_summary.json", sens_summary)
    summaries[ba.GLIOMA]["sensitivity_analysis_orientation"] = (sens_summary or {}).get(ba.GLIOMA)

    conf = label_confusion(ok, man, out)
    summaries[ba.GLIOMA]["label_confusion"] = conf[ba.GLIOMA]
    summaries[ba.OTHER]["label_confusion"] = conf[ba.OTHER]
    write_json(metdir / "primary_glioma_summary.json", summaries[ba.GLIOMA])
    write_json(metdir / "secondary_cohort_summary.json", summaries[ba.OTHER])
    write_json(metdir / "all_cases_summary.json", summaries["all"])
    sub = subgroup_table(ok)
    sub.to_csv(metdir / "subgroup_metrics.csv", index=False)
    ok.to_csv(metdir / "per_case_metrics_annotated.csv", index=False)

    # ---- failure analysis ----
    fa = {}
    picks = []
    for key, col, asc, filt in (("worst_WT_dice", "WT_dice", True, None), ("worst_TC_dice", "TC_dice", True, None),
                                ("worst_ET_dice_ET_positive", "ET_dice", True, "et"), ("largest_WT_hd95", "WT_hd95_mm", False, None),
                                ("largest_TC_hd95", "TC_hd95_mm", False, None),
                                ("largest_WT_abs_volume_error", "WT_abs_volume_error_cm3", False, None)):
        s = g[g.ET_ref_present.astype(bool)] if filt == "et" else g
        s = s[s[col].notna()].sort_values(col, ascending=asc).head(5)
        fa[key] = s[["case_id", col, "WT_dice", "TC_dice", "ET_dice", "WT_ref_volume_cm3", "error_categories"]].to_dict("records")
        picks += [(c, key) for c in s.case_id]
    best = g.sort_values("WT_dice", ascending=False).head(2)
    fa["best_WT_dice"] = best[["case_id", "WT_dice", "TC_dice", "ET_dice"]].to_dict("records")
    fa["error_category_rules"] = ERROR_RULES
    fa["error_category_counts_glioma"] = summaries[ba.GLIOMA]["error_category_counts"]
    fa["cases_by_category_glioma"] = {cat: g[g.error_categories.str.contains(cat)].case_id.tolist() for cat in ERROR_RULES}
    fa["low_dice_counts_glioma"] = {f"{r}_dice_lt_{t}": int((finite(g[f'{r}_dice']) < t).sum()) for r in REGIONS for t in (0.5, 0.7)}
    fa["other_cohort_worst_WT"] = ok[~g_idx].sort_values("WT_dice").head(5)[["case_id", "WT_dice", "TC_dice", "ET_dice",
                                                                             "error_categories"]].to_dict("records")
    fa["note"] = ("Error categories are measured from the masks with fixed rules (ERROR_RULES). They describe WHAT is wrong, "
                  "not WHY; scanner/domain causes are not claimed without metadata evidence.")
    write_json(metdir / "failure_analysis.json", fa)

    # ---- figures ----
    fig_metric_box(ok, "dice", "Dice", "Dice per region", fdir / "dice_boxplot.png", captions, rng)
    fig_metric_box(ok, "hd95_mm", "HD95 (mm)", "HD95 per region", fdir / "hd95_boxplot.png", captions, rng)
    fig_metric_box(ok, "nsd", f"NSD @ {config.NSD_TOLERANCE_MM:g} mm", f"NSD (tolerance {config.NSD_TOLERANCE_MM:g} mm) per region",
                   fdir / "nsd_boxplot.png", captions, rng)
    fig_hist(ok, fdir / "dice_histogram.png", captions)
    fig_volume(ok, fdir / "volume_comparison.png", captions)
    fig_volerr(ok, fdir / "volume_error.png", captions, rng)
    fig_dice_vs_volume(ok, fdir / "dice_vs_volume.png", captions, corr)
    fig_latency(bench, fdir / "inference_latency.png", captions)
    fig_memory(bench, fdir / "gpu_memory.png", captions)
    if sens_df is not None:
        fig_sensitivity(ok, sens_df, fdir / "sensitivity_orientation.png", captions)
    gallery = []
    if not args.no_gallery:
        seen = {}
        for cid, why in picks:
            seen.setdefault(cid, []).append(why)
        for cid, _ in [(c, None) for c in best.case_id]:
            seen.setdefault(cid, []).append("best_WT_dice")
        for cid, whys in seen.items():
            p = fdir / "failure_gallery" / f"{cid}.png"
            row = ok[ok.case_id == cid].iloc[0].to_dict()
            gallery_case(cid, man.loc[cid], out / "predictions" / cid / "segmentation_pred.nii.gz", row, p, ", ".join(whys))
            gallery.append({"case_id": cid, "reasons": whys, "path": str(p.relative_to(out))})
        write_json(fdir / "failure_gallery" / "index.json", gallery)
        captions["failure_gallery"] = (f"{len(gallery)} unique cases (worst-5 lists de-duplicated + 2 best). Slices: largest "
                                       "reference∪prediction WT area per plane (rule-based, not hand-picked).")
    # per-case table (figure 9 in the brief): HTML
    cols = ["case_id", "cohort", "split", "WT_dice", "TC_dice", "ET_dice", "WT_hd95_mm", "TC_hd95_mm", "ET_hd95_mm",
            "WT_nsd", "TC_nsd", "ET_nsd",
            "WT_ref_volume_cm3", "WT_pred_volume_cm3", "ET_ref_volume_cm3", "ET_pred_volume_cm3", "qc_overall", "error_categories"]
    tbl = ok[cols].sort_values(["cohort", "WT_dice"])
    (fdir / "per_case_table.html").write_text(
        "<meta charset='utf-8'><style>body{font-family:sans-serif;font-size:12px}td,th{padding:2px 6px;border-bottom:1px solid #ddd}</style>"
        + tbl.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="N/A"), encoding="utf-8")
    write_json(fdir / "captions.json", captions)

    # ---- benchmark summary ----
    b = bench[(bench.status == "success") & (~bench.cached.astype(bool))]
    gpu_sum = {"n_fresh_cases": int(len(b)), "n_cases_total": int(len(bench)),
               "success_rate": proportion(int((bench.status == "success").sum()), int(len(bench))),
               "cold_model_load_s": run.get("cold_model_load_s"), "cold_first_inference": run.get("cold_first_inference"),
               "total_run_wall_s": run.get("total_run_wall_s"), "gpu": prov.get("gpu"), "precision": "AMP fp16",
               "measurement": "torch.cuda.synchronize() around sliding-window inference; peak memory via torch.cuda.max_memory_*"}
    if len(b):
        for c in ("loading_s", "preprocessing_s", "inference_s", "postprocessing_export_s", "evaluation_s", "total_case_wall_s"):
            gpu_sum[c] = {"mean": float(b[c].mean()), "median": float(b[c].median()), "p95": float(b[c].quantile(0.95)),
                          "min": float(b[c].min()), "max": float(b[c].max())}
        gpu_sum["peak_allocated_mib"] = {"median": float(b.peak_allocated_mib.median()), "max": float(b.peak_allocated_mib.max())}
        gpu_sum["peak_reserved_mib_max"] = float(b.peak_reserved_mib.max())
    write_json(metdir / "gpu_benchmark_summary.json", gpu_sum)
    bench.to_csv(metdir / "gpu_benchmark.csv", index=False)

    # ---- reports ----
    sg, so = summaries[ba.GLIOMA], summaries[ba.OTHER]
    et_g = sg["et_analysis"]
    leak = ("Pretraining source: BraTS 2018 (285 subjects; TCIA TCGA-GBM/LGG and US/European institutions, released 2018). "
            "BraTS-Africa: six Nigerian centres, first released 2023. Overlap is implausible by provenance (different "
            "institutions/country, released after the model was trained), but no image-level comparison against the BraTS 2018 "
            "training images was possible here. This is a cross-dataset, cross-institution, cross-population evaluation; it is "
            "not a formally verified independent external validation.")
    write_json(metdir / "independence_audit.json", {"pretraining_source": prov.get("training_data"), "assessment": leak,
                                                     "image_level_overlap_check": "not performed (BraTS 2018 images not available locally)",
                                                     "classification": "cross-dataset + cross-institution; independence supported by provenance, not verified"})
    pct = lambda p: f"{p['k']}/{p['n']} = {fmt(p['rate'] * 100 if p['rate'] is not None else None, 1)}% (95% CI {fmt((p['ci_low'] or 0) * 100, 1)}–{fmt((p['ci_high'] or 0) * 100, 1)}%)"  # noqa: E731
    lat = gpu_sum.get("inference_s", {})
    md = [f"# BraTS-Africa zero-shot evaluation — MONAI SegResNet (brats_mri_segmentation v{prov.get('model_version')})",
          f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} · protocol **{run['protocol']}** (primary) · "
          f"checkpoint SHA256 `{prov['integrity']['checkpoint_sha256_before']}` (unchanged after run: "
          f"{prov['integrity']['checkpoint_unchanged']}) · GPU {prov.get('gpu')}",
          "", "## Dataset", f"- Source: {source.get('acquisition')}; archive SHA256 `{(source.get('archives') or [{}])[0].get('sha256')}`.",
          f"- Discovered {audit['case_folders_discovered']} cases: {audit['cohort_counts']} (cohort from {audit['cohort_source_counts']}).",
          f"- All modalities present: {audit['modalities_complete']}; image validation {audit['image_validation_status']}; reference "
          f"{audit['reference_status']}; label values {audit['reference_label_values_union']}; shape {audit['shape_distribution']}; "
          f"spacing {audit['spacing_distribution']}; orientation headers {audit['orientation_distribution']}.",
          f"- Scanner/centre metadata: {'loaded' if audit['metadata']['loaded'] else 'NOT AVAILABLE — ' + str(audit['metadata'].get('reason'))}.",
          f"- Split (pre-specified): {split_def['counts']} — {split_def['rule']}. Challenge-release cross-check: "
          f"{xcheck.get('files_byte_identical')}/{xcheck.get('remote_files')} files byte-identical.",
          "", f"## Primary cohort: presumed glioma (n={sg['n_cases_in_manifest']}; evaluated {sg['n_evaluated']}, failed {sg['n_failed']}, "
              f"excluded {sg['n_excluded']})", "", main_table(sg), "",
          f"- ET-positive reference cases {et_g['et_positive_reference_cases']}, ET-negative {et_g['et_negative_reference_cases']}.",
          f"- Case-level ET detection sensitivity: {pct(et_g['case_level_detection_sensitivity'])}; ET false-positive case rate: "
          f"{pct(et_g['false_positive_case_rate']) if et_g['false_positive_case_rate']['n'] else 'N/A (no ET-negative cases)'}.",
          f"- Size dependence (Spearman vs reference WT volume): " + "; ".join(
              f"{k}: ρ={fmt(v['rho'], 2)} (p={fmt(v['p'], 3)}, n={v['n']})" for k, v in corr.items()),
          "", f"## Secondary cohort: other CNS neoplasms (exploratory; n={so['n_cases_in_manifest']}, evaluated {so['n_evaluated']})", "",
          main_table(so), "",
          f"- ET-positive {so['et_analysis']['et_positive_reference_cases']}, ET-negative {so['et_analysis']['et_negative_reference_cases']}; "
          f"ET detection {pct(so['et_analysis']['case_level_detection_sensitivity'])}; ET false-positive case rate "
          f"{pct(so['et_analysis']['false_positive_case_rate']) if so['et_analysis']['false_positive_case_rate']['n'] else 'N/A'}.",
          "", "## Sensitivity analysis (pre-specified): orientation-harmonized input",
          (json.dumps({coh: {r: {"primary": round(v['primary_mean'], 4), "harmonized": round(v['harmonized_mean'], 4),
                                 "diff_CI": [fmt(v['paired_mean_diff_harmonized_minus_primary']['ci_low'], 4),
                                             fmt(v['paired_mean_diff_harmonized_minus_primary']['ci_high'], 4)]}
                             for r, v in sens_summary[coh].items()} for coh in (ba.GLIOMA, ba.OTHER)}, indent=1)
           if sens_summary else "Not run."),
          "", "## RTX 4090 benchmark",
          f"- Warm GPU inference (n={gpu_sum['n_fresh_cases']}): median {fmt(lat.get('median'), 3)} s, mean {fmt(lat.get('mean'), 3)} s, "
          f"P95 {fmt(lat.get('p95'), 3)} s; cold model load {fmt(gpu_sum['cold_model_load_s'], 2)} s; cold first inference "
          f"{fmt((gpu_sum['cold_first_inference'] or {}).get('inference_s'), 3)} s.",
          f"- Peak allocated {fmt(gpu_sum.get('peak_allocated_mib', {}).get('max'), 0)} MiB (max), reserved "
          f"{fmt(gpu_sum.get('peak_reserved_mib_max'), 0)} MiB; total case wall time median "
          f"{fmt(gpu_sum.get('total_case_wall_s', {}).get('median'), 2)} s; success rate {pct(gpu_sum['success_rate'])}; "
          f"total run {fmt(gpu_sum['total_run_wall_s'], 1)} s.",
          "", "## Independence", leak, "",
          "## Failure analysis (presumed glioma)", "Error-category counts (fixed rules): " + json.dumps(summaries[ba.GLIOMA]['error_category_counts']),
          "", "Worst 5 by WT Dice: " + ", ".join(f"{r['case_id']} ({fmt(r['WT_dice'])})" for r in fa['worst_WT_dice']),
          "", "Worst 5 by TC Dice: " + ", ".join(f"{r['case_id']} ({fmt(r['TC_dice'])})" for r in fa['worst_TC_dice']),
          "", "Worst 5 by ET Dice (ET-positive): " + ", ".join(f"{r['case_id']} ({fmt(r['ET_dice'])})" for r in fa['worst_ET_dice_ET_positive']),
          "", "## Figures"] + [f"- `figures/{k}` — {v}" for k, v in captions.items()]
    (rdir / "evaluation_summary.md").write_text("\n".join(md), encoding="utf-8")

    # Vietnamese report = auto-generated numeric sections + hand-written interpretation (if present)
    interp = rdir / "interpretation_vi.md"
    vi = build_vi_report(sg, so, gpu_sum, audit, source, split_def, xcheck, prov, cfg, corr, fa, sens_summary, leak, interp, summaries)
    (rdir / "evaluation_summary_vi.md").write_text(vi, encoding="utf-8")

    # HTML
    figs = [p for p in ["dice_boxplot.png", "hd95_boxplot.png", "nsd_boxplot.png", "dice_histogram.png", "volume_comparison.png", "volume_error.png",
                        "dice_vs_volume.png", "inference_latency.png", "gpu_memory.png", "sensitivity_orientation.png"] if (fdir / p).exists()]
    html = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>BraTS-Africa evaluation</title><style>",
            "body{font-family:system-ui,sans-serif;max-width:1150px;margin:24px auto;color:#1f2328;line-height:1.45}"
            "table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border-bottom:1px solid #d8dee4;padding:4px 8px;text-align:left}"
            "img{max-width:100%;border:1px solid #eee}figcaption{color:#59636e;font-size:12px;margin-bottom:18px}"
            ".warn{background:#fff4e5;border-left:4px solid #e76624;padding:8px 12px}</style></head><body>",
            "<div class='warn'><b>Research use only.</b> Retrospective zero-shot comparison with reference labels; not clinical validation.</div>"]
    for line in md:
        if line.startswith("# "):
            html.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            if line == "## Figures":
                break
            html.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("| Metric"):
            pass
        elif line.startswith("- "):
            html.append(f"<p>• {line[2:]}</p>")
        elif line.strip() and not line.startswith("|"):
            html.append(f"<p>{line}</p>")
        if line.startswith("## Primary cohort"):
            html.append(md_to_html_table(main_table(sg)))
        if line.startswith("## Secondary cohort"):
            html.append(md_to_html_table(main_table(so)))
    html.append("<h2>Figures</h2>")
    for p in figs:
        html.append(f"<figure><img src='{img_b64(fdir / p)}'><figcaption>{captions.get(p, '')}</figcaption></figure>")
    if gallery:
        html.append(f"<h2>Failure / best-case gallery</h2><p>{captions['failure_gallery']}</p>")
        for gi in gallery:
            html.append(f"<figure><img src='{img_b64(out / gi['path'])}'><figcaption>{gi['case_id']}: {', '.join(gi['reasons'])}</figcaption></figure>")
    html.append("<h2>Per-case results (evaluated cases)</h2>" + tbl.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="N/A"))
    html.append("</body></html>")
    (rdir / "evaluation_report.html").write_text("\n".join(html), encoding="utf-8")
    print("\n".join(md[:40]))
    print(f"\nwrote {rdir}/evaluation_summary.md, evaluation_summary_vi.md, evaluation_report.html; figures in {fdir}")
    return 0


def build_vi_report(sg, so, gpu, audit, source, split_def, xcheck, prov, cfg, corr, fa, sens, leak, interp: Path, summaries) -> str:
    et = sg["et_analysis"]
    pct = lambda p: f"{p['k']}/{p['n']} = {fmt(p['rate'] * 100 if p['rate'] is not None else None, 1)}% (KTC 95% {fmt((p['ci_low'] or 0) * 100, 1)}–{fmt((p['ci_high'] or 0) * 100, 1)}%)" if p["n"] else "không xác định (n=0)"  # noqa: E731
    lat = gpu.get("inference_s", {})
    R = sg["regions"]
    L = [
        "# Đánh giá khả năng tổng quát hóa của mô hình MONAI SegResNet 3D pretrained trên bộ dữ liệu BraTS-Africa",
        "",
        f"*Báo cáo sinh tự động từ kết quả thực nghiệm ngày {datetime.now(timezone.utc).strftime('%Y-%m-%d')} (UTC). Mọi con số trong "
        "các bảng được tính trực tiếp từ `outputs/brats_africa_eval/metrics/`. Phần diễn giải (mục 5–9) được viết dựa trên chính các "
        "số liệu này.*",
        "",
        "> ⚠ Nguyên mẫu nghiên cứu. Đây là so sánh hồi cứu với nhãn tham chiếu công khai, **không phải** kiểm định lâm sàng.",
        "",
        "## 1. Tóm tắt (Executive Summary)",
        "",
        f"- **Mô hình:** MONAI `brats_mri_segmentation` v{prov.get('model_version')} (SegResNet 3D, 4 kênh vào → 3 kênh ra TC/WT/ET), "
        f"checkpoint gốc, SHA256 `{prov['integrity']['checkpoint_sha256_before'][:16]}…`, huấn luyện trên BraTS 2018. "
        "**Không huấn luyện, không fine-tune.**",
        f"- **Dữ liệu:** BraTS-Africa (TCIA, DOI {ba.DATASET_DOI}), {audit['case_folders_discovered']} bệnh nhân, 6 trung tâm tại Nigeria, MRI 1,5T.",
        f"- **Nhóm chính:** u thần kinh đệm giả định (presumed glioma), n = {sg['n_cases_in_manifest']}; đã đánh giá {sg['n_evaluated']}, "
        f"lỗi {sg['n_failed']}, loại trừ {sg['n_excluded']}.",
        f"- **Kết quả chính (glioma):** Dice trung bình WT {fmt(R['WT']['dice']['mean'])}, TC {fmt(R['TC']['dice']['mean'])}, "
        f"ET {fmt(R['ET']['dice']['mean'])} (trung vị {fmt(R['WT']['dice']['median'])} / {fmt(R['TC']['dice']['median'])} / "
        f"{fmt(R['ET']['dice']['median'])}); HD95 trung vị {fmt(R['WT']['hd95_mm']['median'], 2)} / {fmt(R['TC']['hd95_mm']['median'], 2)} / "
        f"{fmt(R['ET']['hd95_mm']['median'], 2)} mm; NSD @ {config.NSD_TOLERANCE_MM:g} mm trung bình {fmt(R['WT']['nsd']['mean'])} / "
        f"{fmt(R['TC']['nsd']['mean'])} / {fmt(R['ET']['nsd']['mean'])}.",
        f"- **Nhóm phụ (u khác, thăm dò):** n = {so['n_evaluated']}; Dice trung bình WT {fmt(so['regions']['WT']['dice']['mean'])}, "
        f"TC {fmt(so['regions']['TC']['dice']['mean'])}, ET {fmt(so['regions']['ET']['dice']['mean'])}; NSD trung bình "
        f"{fmt(so['regions']['WT']['nsd']['mean'])} / {fmt(so['regions']['TC']['nsd']['mean'])} / {fmt(so['regions']['ET']['nsd']['mean'])}.",
        f"- **GPU RTX 4090:** suy luận trung vị {fmt(lat.get('median'), 3)} s/ca, P95 {fmt(lat.get('p95'), 3)} s, VRAM cấp phát đỉnh "
        f"{fmt(gpu.get('peak_allocated_mib', {}).get('max'), 0)} MiB; tỉ lệ thành công {pct(gpu['success_rate'])}.",
        "- **Hạn chế chính:** dữ liệu lấy từ bản sao không chính thức (đã kiểm SHA256, chưa đối chiếu byte với TCIA); không có bảng "
        "metadata máy quét/trung tâm; tính độc lập với dữ liệu huấn luyện chỉ dựa trên nguồn gốc; chẩn đoán là *giả định*; chưa có kiểm "
        "định lâm sàng.",
        "",
        "## 2. Mô tả dữ liệu",
        "",
        f"- **Nguồn:** {ba.DATASET_URL} — {ba.DATASET_DESCRIPTION}",
        f"- **Cách thu thập trên máy này:** TCIA không truy cập được từ máy chủ (TCP timeout). Gói chính thức “PKG - BraTS-Africa.zip” được "
        f"tải từ bản đăng lại trên Hugging Face `{ba.MIRROR['repo_id']}@{ba.MIRROR['revision'][:10]}` (đã được chủ dữ liệu cho phép), "
        f"SHA256 `{ba.MIRROR['sha256'][:16]}…` trùng với một bản đăng độc lập thứ hai. "
        f"{xcheck.get('files_byte_identical')}/{xcheck.get('remote_files')} tệp của {xcheck.get('remote_cases')} ca huấn luyện thử thách "
        "BraTS 2023 SSA trùng byte với một bản phân phối độc lập khác.",
        f"- **Số ca phát hiện:** {audit['case_folders_discovered']} (glioma {audit['cohort_counts'].get(ba.GLIOMA, 0)}, u khác "
        f"{audit['cohort_counts'].get(ba.OTHER, 0)}, không rõ {audit['cohort_counts'].get(ba.UNKNOWN, 0)}); trùng ID: "
        f"{audit['duplicate_case_ids'] or 'không'}; khớp số công bố (146 = 95 + 51).",
        "- **Chuỗi xung:** T1 tiêm thuốc (t1c), T1 (t1n), T2 (t2w), T2-FLAIR (t2f) — đủ cho mọi ca.",
        f"- **Tiền xử lý gốc:** theo quy trình BraTS (đồng đăng ký SRI24, 1 mm đẳng hướng, tách sọ). Hình học kiểm tra: kích thước "
        f"{audit['shape_distribution']}, voxel {audit['spacing_distribution']}, hướng header {audit['orientation_distribution']}.",
        f"- **Nhãn tham chiếu:** giá trị {audit['reference_label_values_union']} (0 nền, 1 NCR, 2 SNFH/phù, 3 ET); "
        f"ca có ET trong nhãn: {audit['reference_et_present']}, không có ET: {audit['reference_et_absent']}.",
        "- **Phân nhóm chẩn đoán:** lấy từ thư mục chính thức của gói TCIA (`95_Glioma`, `51_OtherNeoplasms`), không suy ra từ mã ca. "
        "Bảng “Scanner and Diagnosis Information” **không có** nên không phân tầng theo trung tâm/máy quét.",
        f"- **Tiêu chí đủ điều kiện:** đủ 4 chuỗi xung, hình học nhất quán (kích thước + affine), nhãn hợp lệ. Đủ điều kiện suy luận: "
        f"{audit['eligible_inference']}, đủ điều kiện tính chỉ số: {audit['eligible_metrics']}.",
        f"- **Phân chia cho fine-tuning tương lai (định nghĩa trước khi đánh giá):** {split_def['counts']} — {split_def['rule']}. "
        "Kết quả baseline trên tập `reserved_holdout_test` chỉ được ghi nhận một lần và không được dùng để chọn kiến trúc/ngưỡng/siêu tham số.",
        "",
        "## 3. Mô hình và phương pháp đánh giá",
        "",
        f"- **Kiến trúc:** SegResNet {json.dumps(prov['architecture'])}, {prov.get('n_parameters'):,} tham số; nạp `strict=True`, "
        "`eval()`, `requires_grad=False`, `torch.inference_mode()`; SHA256 checkpoint và digest trọng số trong bộ nhớ kiểm tra trước/sau: "
        f"không đổi = {prov['integrity']['checkpoint_unchanged'] and prov['integrity']['in_memory_weights_unchanged']}.",
        "- **Thứ tự kênh (theo `metadata.json` của bundle):** 0 = t1c, 1 = t1n, 2 = t2w, 3 = t2f.",
        "- **Chuẩn hóa:** `NormalizeIntensity(nonzero=True, channel_wise=True)` — đúng cấu hình chính thức.",
        f"- **Suy luận:** SlidingWindowInferer roi {cfg['inference']['roi_size']}, sw_batch 1, overlap 0,5, AMP fp16, batch 1.",
        "- **Hậu xử lý:** sigmoid → ngưỡng ≥ 0,5 (không tinh chỉnh) → nhãn loại trừ ET→4, TC→1, WT→2. Không có hậu xử lý bổ sung.",
        "- **Giao thức chính / phân tích độ nhạy:** kiểm tra hình học cho thấy 144/146 tệp có header RAS, mảng voxel bị lật trục x/y so "
        "với bố cục LPS của BraTS 2018; 2/146 là LPS. Bundle không định hướng lại và khi huấn luyện có RandFlipd p=0,5 trên cả 3 trục, "
        "nên giao thức **chính** là hành vi gốc của bundle (thứ tự voxel trên đĩa). Giao thức **độ nhạy** (xác định trước) lật không mất "
        "mát về LPS trước suy luận và lật ngược chính xác sau đó.",
        "- **Hài hòa nhãn:** dự đoán (BraTS 2018) WT={1,2,4}, TC={1,4}, ET={4}; tham chiếu (BraTS 2023) WT={1,2,3}, TC={1,3}, ET={3}. "
        "Kiểm tra quan hệ lồng nhau và cùng lưới voxel (kích thước + affine) cho từng ca; không nội suy lại nhãn.",
        "- **Ba chỉ số đánh giá chính:** (1) **Dice** — độ chồng lấp thể tích; (2) **HD95** (mm) — khoảng cách bề mặt phân vị 95, "
        "phản ánh lỗi biên xa nhất; (3) **NSD** (Normalized Surface Dice, Nikolov et al. 2021) — tỉ lệ bề mặt của dự đoán và tham "
        f"chiếu nằm trong dung sai τ = {config.NSD_TOLERANCE_MM:g} mm của nhau, phản ánh độ chính xác đường biên. τ được chọn trước "
        "khi xem kết quả (1 mm = 1 voxel, mức chặt nhất thường dùng) và không tinh chỉnh. Khoảng cách tính theo khoảng cách voxel "
        "vật lý từ affine; NSD được đối chiếu với `monai.metrics.compute_surface_dice` (chênh lệch < 1e-7).",
        "- **Chỉ số bổ sung:** độ nhạy, precision, thể tích (cm³) và sai số thể tích.",
        "- **Quy ước mặt nạ rỗng:** cả hai rỗng → Dice/HD95/NSD = N/A (BraTS gán Dice = 1, được báo cáo riêng); tham chiếu rỗng, dự đoán "
        "không rỗng → Dice = 0, HD95 = N/A, NSD = 0; tham chiếu có, dự đoán rỗng → Dice = 0, HD95 = N/A, NSD = 0. Không có ngưỡng kích thước ET tối thiểu.",
        f"- **Thống kê:** đơn vị là bệnh nhân; KTC 95% của trung bình bằng bootstrap BCa theo bệnh nhân, B = {config.BOOTSTRAP_RESAMPLES}, "
        f"seed {config.BOOTSTRAP_SEED}; tỉ lệ dùng KTC Wilson; tương quan Spearman; nhóm con n < 10 chỉ mang tính thăm dò.",
        "",
        "## 4. Kết quả thực nghiệm",
        "",
        f"### 4.1 Nhóm chính — glioma giả định (n đánh giá = {sg['n_evaluated']})",
        "",
        main_table(sg, "vi"),
        "",
        f"- Ca có ET trong tham chiếu: {et['et_positive_reference_cases']}; không có ET: {et['et_negative_reference_cases']}.",
        f"- Độ nhạy phát hiện ET ở mức ca: {pct(et['case_level_detection_sensitivity'])}.",
        f"- Tỉ lệ ca dương tính giả ET (tham chiếu không có ET nhưng mô hình dự đoán ET): {pct(et['false_positive_case_rate'])}.",
        f"- Dice ET chỉ trên ca có ET: trung bình {fmt(et['et_dice_et_positive']['mean'])}, trung vị {fmt(et['et_dice_et_positive']['median'])} "
        f"(n = {et['et_dice_et_positive']['n_valid']}).",
        f"- Số ca Dice < 0,5 / < 0,7: " + ", ".join(f"{k} = {v}" for k, v in fa["low_dice_counts_glioma"].items()) + ".",
        "- Phụ thuộc kích thước (Spearman với thể tích WT tham chiếu): " + "; ".join(
            f"{k}: ρ = {fmt(v['rho'], 2)} (p = {fmt(v['p'], 3)}, n = {v['n']})" for k, v in corr.items()) + ".",
        "",
        f"### 4.2 Nhóm phụ — u thần kinh trung ương khác (thăm dò, n = {so['n_evaluated']})",
        "",
        main_table(so, "vi"),
        "",
        f"- Độ nhạy phát hiện ET ở mức ca: {pct(so['et_analysis']['case_level_detection_sensitivity'])}; tỉ lệ ca dương tính giả ET: "
        f"{pct(so['et_analysis']['false_positive_case_rate'])}.",
        "- So sánh glioma với nhóm u khác (Mann–Whitney, Dice): " + ", ".join(
            f"{r} p = {fmt(v['mannwhitney_p_dice'], 4)}" for r, v in so["glioma_vs_other_mannwhitney"].items()) + ".",
        "",
        "### 4.3 Phân tích độ nhạy theo bố cục voxel đầu vào (xác định trước)",
        "",
    ]
    if sens:
        L += ["| Nhóm | Vùng | Dice TB — chính | Dice TB — hài hòa hướng | Chênh lệch ghép cặp [KTC 95%] | Wilcoxon p |", "|---|---|---|---|---|---|"]
        for coh in (ba.GLIOMA, ba.OTHER):
            for r, v in sens[coh].items():
                d = v["paired_mean_diff_harmonized_minus_primary"]
                L.append(f"| {coh} | {r} | {fmt(v['primary_mean'])} | {fmt(v['harmonized_mean'])} | {fmt(d['estimate'], 4)} "
                         f"[{fmt(d['ci_low'], 4)}, {fmt(d['ci_high'], 4)}] | {fmt(v['wilcoxon_p'], 4)} |")
        if any("nsd_primary_mean" in v for coh in (ba.GLIOMA, ba.OTHER) for v in sens[coh].values()):
            L += ["", "NSD (cùng cách ghép cặp): " + "; ".join(
                f"{coh} {r}: {fmt(v['nsd_primary_mean'])} → {fmt(v['nsd_harmonized_mean'])} (Δ "
                f"{fmt(v['nsd_paired_mean_diff_harmonized_minus_primary']['estimate'], 4)} "
                f"[{fmt(v['nsd_paired_mean_diff_harmonized_minus_primary']['ci_low'], 4)}, "
                f"{fmt(v['nsd_paired_mean_diff_harmonized_minus_primary']['ci_high'], 4)}])"
                for coh in (ba.GLIOMA, ba.OTHER) for r, v in sens[coh].items() if "nsd_primary_mean" in v)]
    else:
        L.append("Chưa chạy.")
    L += ["", "### 4.4 Hiệu năng GPU (RTX 4090)", "",
          "| Đại lượng | Giá trị |", "|---|---|",
          f"| Số ca đo (suy luận mới, không tính warm-up) | {gpu['n_fresh_cases']} |",
          f"| Nạp mô hình lần đầu (cold) | {fmt(gpu['cold_model_load_s'], 2)} s |",
          f"| Suy luận lần đầu (cold, warm-up) | {fmt((gpu['cold_first_inference'] or {}).get('inference_s'), 3)} s |",
          f"| Suy luận GPU — trung vị / trung bình / P95 | {fmt(lat.get('median'), 3)} / {fmt(lat.get('mean'), 3)} / {fmt(lat.get('p95'), 3)} s |",
          f"| Đọc dữ liệu — trung vị | {fmt(gpu.get('loading_s', {}).get('median'), 3)} s |",
          f"| Tiền xử lý — trung vị | {fmt(gpu.get('preprocessing_s', {}).get('median'), 3)} s |",
          f"| Hậu xử lý + xuất NIfTI — trung vị | {fmt(gpu.get('postprocessing_export_s', {}).get('median'), 3)} s |",
          f"| Tính chỉ số — trung vị | {fmt(gpu.get('evaluation_s', {}).get('median'), 3)} s |",
          f"| Tổng thời gian mỗi ca — trung vị | {fmt(gpu.get('total_case_wall_s', {}).get('median'), 2)} s |",
          f"| VRAM cấp phát đỉnh (trung vị / max) | {fmt(gpu.get('peak_allocated_mib', {}).get('median'), 0)} / {fmt(gpu.get('peak_allocated_mib', {}).get('max'), 0)} MiB |",
          f"| VRAM reserved đỉnh (max) | {fmt(gpu.get('peak_reserved_mib_max'), 0)} MiB |",
          f"| Tổng thời gian chạy đánh giá | {fmt(gpu['total_run_wall_s'], 1)} s |",
          "", "## 5–9. Phân tích lỗi, thảo luận, hạn chế, khuyến nghị, kết luận", ""]
    if interp.exists():
        L.append(interp.read_text(encoding="utf-8"))
    else:
        L.append("*(Chưa có phần diễn giải: `reports/interpretation_vi.md`.)*")
    L += ["", "## Phụ lục — Kiểm toán tính độc lập (tiếng Anh, sinh tự động)", "", leak, "",
          "## Phụ lục — Danh sách ca tệ nhất (glioma)", ""]
    for k in ("worst_WT_dice", "worst_TC_dice", "worst_ET_dice_ET_positive", "largest_WT_hd95", "largest_WT_abs_volume_error"):
        L.append(f"- **{k}**: " + "; ".join(
            f"{r['case_id']} (WT {fmt(r['WT_dice'])}, TC {fmt(r['TC_dice'])}, ET {fmt(r['ET_dice'])}; {r['error_categories'] or '—'})"
            for r in fa[k]))
    L += ["", "Số ca theo loại lỗi (quy tắc cố định, xem `metrics/failure_analysis.json`): " +
          ", ".join(f"{k} = {v}" for k, v in fa["error_category_counts_glioma"].items()), ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
