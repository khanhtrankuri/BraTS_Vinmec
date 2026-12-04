#!/usr/bin/env python
"""Evaluate saved AI predictions against verified reference labels for all eligible cases.

    python scripts/evaluate_dataset.py --run-missing      # infer cases without predictions first
    python scripts/evaluate_dataset.py                    # evaluate existing predictions only

Metrics are recomputed from the exported NIfTI predictions (not from cached JSON), so the
evaluation covers the actual delivered files. Outputs go to outputs/evaluation/.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from neuroguard import config  # noqa: E402
from neuroguard import visualization as viz  # noqa: E402
from neuroguard.data_loader import LABEL_PROVENANCE, discover_cases, load_label, load_nifti  # noqa: E402
from neuroguard.dataset_validation import geometry_compatible, validate_case  # noqa: E402
from neuroguard.evaluation import INDEPENDENCE_STATUS, LEAKAGE_WARNING, evaluate_segmentation, flatten_metrics, summarize  # noqa: E402
from neuroguard.pipeline import SEG_NAME, dataset_provenance, environment_info, write_json  # noqa: E402
from neuroguard.stats import bootstrap_ci  # noqa: E402

CI_METRICS = ("dice", "hd95_mm", "nsd", "sensitivity", "precision", "abs_volume_error_cm3", "pred_volume_cm3", "ref_volume_cm3")

SURFACE, TEXT, TEXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
METRICS = [("dice", "Dice", None), ("hd95_mm", "HD95 (mm)", None), ("nsd", f"NSD @ {config.NSD_TOLERANCE_MM:g} mm", None), ("abs_volume_error_cm3", "Absolute volume error (cm³)", None)]


def hexc(r):
    return "#%02x%02x%02x" % config.REGION_COLORS[r]


def distribution_figure(df: pd.DataFrame, out: Path) -> None:
    """Small multiples: one panel per metric, regions on the x-axis (labelled), dots + median bar."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.4 * len(METRICS), 4.3), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, (key, label, ref_line) in zip(axes, METRICS):
        ax.set_facecolor(SURFACE)
        ticks = []
        for i, r in enumerate(config.REGIONS):
            vals = pd.to_numeric(df[f"{r}_{key}"], errors="coerce").dropna().to_numpy()
            if vals.size == 0:
                ticks.append(f"{r}\nn=0")
                continue
            x = i + rng.uniform(-0.2, 0.2, vals.size)
            ax.scatter(x, vals, s=26, color=hexc(r), edgecolor=SURFACE, linewidth=1.5, zorder=3)
            med = float(np.median(vals))
            ax.plot([i - 0.32, i + 0.32], [med, med], color=TEXT, linewidth=2, zorder=4)
            ticks.append(f"{r}\nmedian {med:.2f}\nn={vals.size}")
        if ref_line is not None:
            ax.axhline(ref_line, color=TEXT2, linewidth=1, linestyle="--", zorder=1)
        ax.set_xticks(range(3), ticks, color=TEXT, fontsize=8.5)
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(label, color=TEXT, fontsize=11, loc="left")
        ax.tick_params(colors=TEXT2, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Per-case metrics (WT whole tumour · TC tumour core · ET enhancing tumour) — {INDEPENDENCE_STATUS}", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def volume_scatter(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
    for ax, r in zip(axes, config.REGIONS):
        ax.set_facecolor(SURFACE)
        x = pd.to_numeric(df[f"{r}_ref_volume_cm3"], errors="coerce")
        y = pd.to_numeric(df[f"{r}_pred_volume_cm3"], errors="coerce")
        ax.scatter(x, y, s=26, color=hexc(r), edgecolor=SURFACE, linewidth=1.5, zorder=3)
        m = float(np.nanmax([x.max(), y.max(), 1e-3])) * 1.05
        ax.plot([0, m], [0, m], color=TEXT2, linestyle="--", linewidth=1)
        ax.set_xlim(0, m), ax.set_ylim(0, m)
        ax.set_title(f"{r} volume (cm³): AI vs reference", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Reference", color=TEXT2), ax.set_ylabel("AI", color=TEXT2)
        ax.tick_params(colors=TEXT2, labelsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    plt.close(fig)


REGION_SELECT = {"WT": lambda s: s > 0, "TC": lambda s: np.isin(s, (1, 4)), "ET": lambda s: s == 4}


def case_overlay_png(case, pred, ref, affine, flair, region: str = "WT") -> bytes:
    p, r = REGION_SELECT[region](pred), REGION_SELECT[region](ref)
    mri = viz.to_ras(flair, affine)
    pr, rr = viz.to_ras(p.astype(np.uint8), affine), viz.to_ras(r.astype(np.uint8), affine)
    zooms = viz.ras_zooms(affine)
    union = np.argwhere(pr | rr)
    center = union.mean(axis=0).astype(int) if len(union) else np.array(mri.shape) // 2
    win = viz.intensity_window(mri)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), facecolor="#0e1117")
    for ax, plane in zip(axes, viz.PLANES):
        idx = int(center[viz.PLANE_AXIS[plane]])
        base = viz.to_gray_rgb(viz.display_slice(mri, plane, idx), win)
        rgb = viz.overlay_difference(base, viz.display_slice(pr, plane, idx), viz.display_slice(rr, plane, idx))
        ax.imshow(rgb, aspect=viz.display_aspect(zooms, plane), interpolation="nearest")
        ax.set_axis_off()
        viz._annotate(ax, plane)
        ax.set_title(f"{plane} [{idx}] {region}", color="#e6e6e6", fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=np.array(viz.DIFF_COLORS[k]) / 255, label=l) for k, l in
                        (("TP", "AI ∩ Reference"), ("FP", "AI only (FP)"), ("FN", "Reference only (FN)"))],
               loc="lower center", ncol=3, fontsize=8, facecolor="#222", labelcolor="w")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return viz.fig_to_png(fig)


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{v:.{nd}f}" if isinstance(v, float) else html.escape(str(v))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--predictions-dir", type=Path, default=config.CASES_OUTPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=config.EVAL_OUTPUT_DIR)
    ap.add_argument("--run-missing", action="store_true", help="run inference for cases without a saved prediction")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-worst", type=int, default=5)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cases = discover_cases(args.dataset_dir)
    if args.run_missing:
        from run_batch_inference import run_batch
        run_batch(device=args.device, dataset_dir=args.dataset_dir, out_root=args.predictions_dir)

    rows, manifest, failures, perf = [], [], [], []
    cache = {}
    for case in cases:
        entry = {"case_id": case.case_id, "prediction_path": "", "reference_path": "", "reference_type": "",
                 "reference_manually_verified": False, "eligible": False, "status": "", "reason": ""}
        v = validate_case(case)
        pred_path = args.predictions_dir / case.case_id / SEG_NAME
        entry["prediction_path"] = config.relpath(pred_path) if pred_path.exists() else ""
        if v.label_path:
            entry.update(reference_path=config.relpath(v.label_path), reference_type=v.label_type,
                         reference_manually_verified=v.label_type == "GlistrBoost_ManuallyCorrected")
        if v.status == "INVALID":
            entry.update(status="excluded", reason="input validation failed: " + "; ".join(v.errors))
        elif not v.label_path:
            entry.update(status="excluded", reason="no reference label")
        elif not v.label_compatible:
            entry.update(status="excluded", reason=v.label_message)
        elif not pred_path.exists():
            entry.update(status="failed", reason="prediction missing (run with --run-missing)")
        else:
            try:
                pred = load_label(pred_path)
                ref = load_label(v.label_path)
                img = load_nifti(case.modalities["t1ce"], dtype=None, mmap=True)
                ok, msg = geometry_compatible(pred.shape, pred.affine, img.shape, img.affine)
                if not ok:
                    raise ValueError(f"prediction geometry differs from input image: {msg}")
                metrics = evaluate_segmentation(pred.data.astype(np.uint8), ref.data.astype(np.uint8), img.affine)
                rows.append({"case_id": case.case_id, "reference_type": v.label_type,
                             "reference_manually_verified": entry["reference_manually_verified"], **flatten_metrics(metrics)})
                cache[case.case_id] = (case, pred_path, v.label_path)
                entry.update(eligible=True, status="evaluated")
                im = args.predictions_dir / case.case_id / "inference_metrics.json"
                if im.exists():
                    m = json.loads(im.read_text())
                    perf.append({"case_id": case.case_id, "inference_time_s": m.get("inference_time_s"),
                                 "peak_vram_bytes": m.get("peak_vram_bytes"), "total_case_time_s": m.get("total_case_time_s")})
            except Exception as exc:
                entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        if entry["status"] != "evaluated":
            failures.append(entry)
        manifest.append(entry)

    per_case = pd.DataFrame(rows)
    pd.DataFrame(manifest).to_csv(out / "evaluation_manifest.csv", index=False)
    per_case.to_csv(out / "per_case_metrics.csv", index=False)
    if per_case.empty:
        print("No cases could be evaluated. See evaluation_manifest.csv")
        return 1

    def region_summary(df):
        return {r: {k: summarize(pd.to_numeric(df[f"{r}_{k}"], errors="coerce").tolist())
                    for k in ("dice", "hd95_mm", "nsd", "sensitivity", "precision", "abs_volume_error_cm3", "rel_volume_error_pct")}
                for r in config.REGIONS}

    pdf = pd.DataFrame(perf)
    summary = {
        "independence_status": INDEPENDENCE_STATUS, "leakage_warning": LEAKAGE_WARNING,
        "n_cases_discovered": len(cases), "n_cases_evaluated": len(per_case),
        "n_cases_excluded_or_failed": len(failures),
        "n_manually_corrected_references": int(per_case["reference_manually_verified"].sum()),
        "all_references": region_summary(per_case),
        "manually_corrected_references_only": region_summary(per_case[per_case["reference_manually_verified"]]),
        "both_empty_counts": {r: int(per_case[f"{r}_both_empty"].sum()) for r in config.REGIONS},
        "conventions": {
            "dice_both_empty": "NaN (excluded from mean); BraTS challenge convention would give 1.0 - see both_empty_counts",
            "hd95_undefined": "NaN when prediction or reference region is empty (excluded from statistics)",
            "rel_volume_error": "NaN when reference volume is zero", "std": "sample std (ddof=1)",
            "regions": "WT = labels {1,2,4}; TC = {1,4}; ET = {4}",
        },
        "performance": {
            "inference_time_s": summarize(pdf["inference_time_s"].tolist()) if len(pdf) else None,
            "peak_vram_MiB": summarize((pdf["peak_vram_bytes"] / 2**20).tolist()) if len(pdf) else None,
            "total_case_time_s": summarize(pdf["total_case_time_s"].tolist()) if len(pdf) else None,
        },
        "failures": failures, "dataset": dataset_provenance(), "environment": environment_info(),
    }
    # bootstrap 95% CIs (patients resampled; NaN = undefined, dropped and counted)
    ci_rows = []
    for subset, df_s in (("all_references", per_case), ("manually_corrected_only", per_case[per_case["reference_manually_verified"]])):
        for r in config.REGIONS:
            for k in CI_METRICS:
                vals = pd.to_numeric(df_s[f"{r}_{k}"], errors="coerce")
                for stat in ("mean", "median"):
                    b = bootstrap_ci(vals.tolist(), stat=stat)
                    ci_rows.append({"subset": subset, "region": r, "metric": k, "stat": stat, "estimate": b["estimate"],
                                    "ci95_low": b["ci_low"], "ci95_high": b["ci_high"], "percentile_ci95_low": b["percentile_ci_low"],
                                    "percentile_ci95_high": b["percentile_ci_high"], "n_defined": b["n"],
                                    "n_undefined": int(len(df_s) - b["n"]), "method": b["method"], "n_resamples": b["n_resamples"]})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out / "bootstrap_ci.csv", index=False)
    summary["bootstrap"] = {"seed": config.BOOTSTRAP_SEED, "n_resamples": config.BOOTSTRAP_RESAMPLES,
                            "unit": "patient (case) resampling with replacement", "interval": "BCa 95% (percentile also in CSV)"}
    summary["bootstrap_ci"] = {f"{row.subset}|{row.region}|{row.metric}|{row.stat}": {"estimate": row.estimate, "low": row.ci95_low,
                                                                                    "high": row.ci95_high, "n": row.n_defined}
                               for row in ci_df.itertuples()}
    # explicit empty-region accounting
    acc = []
    for r in config.REGIONS:
        pv = pd.to_numeric(per_case[f"{r}_pred_volume_cm3"], errors="coerce")
        rv = pd.to_numeric(per_case[f"{r}_ref_volume_cm3"], errors="coerce")
        acc.append({"region": r, "both_non_empty": int(((pv > 0) & (rv > 0)).sum()),
                    "reference_empty_prediction_non_empty": int(((pv > 0) & (rv == 0)).sum()),
                    "prediction_empty_reference_non_empty": int(((pv == 0) & (rv > 0)).sum()),
                    "both_empty": int(((pv == 0) & (rv == 0)).sum()),
                    "dice_defined": int(pd.to_numeric(per_case[f"{r}_dice"], errors="coerce").notna().sum()),
                    "hd95_defined": int(pd.to_numeric(per_case[f"{r}_hd95_mm"], errors="coerce").notna().sum()),
                    "rule": "Dice N/A if both empty, 0 if exactly one empty; HD95 N/A if either empty"})
    pd.DataFrame(acc).to_csv(out / "empty_region_accounting.csv", index=False)
    summary["empty_region_accounting"] = acc
    write_json(out / "summary_metrics.json", summary)
    distribution_figure(per_case, out / "metric_distributions.png")
    volume_scatter(per_case, out / "volume_agreement.png")

    # worst cases by mean Dice over defined regions
    per_case["mean_dice_defined"] = per_case[[f"{r}_dice" for r in config.REGIONS]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    worst = per_case.sort_values("WT_dice").head(args.n_worst)
    import base64
    # per-region worst lists (Dice ascending among cases where Dice is defined)
    wrows_csv = []
    for r in config.REGIONS:
        d = per_case[pd.to_numeric(per_case[f"{r}_dice"], errors="coerce").notna()].sort_values(f"{r}_dice").head(args.n_worst)
        for rank, (_, row) in enumerate(d.iterrows(), 1):
            wrows_csv.append({"ranking_region": r, "rank": rank, "case_id": row.case_id, "dice": row[f"{r}_dice"],
                              "hd95_mm": row[f"{r}_hd95_mm"], "pred_volume_cm3": row[f"{r}_pred_volume_cm3"],
                              "ref_volume_cm3": row[f"{r}_ref_volume_cm3"], "WT_dice": row.WT_dice, "TC_dice": row.TC_dice,
                              "ET_dice": row.ET_dice, "reference_type": row.reference_type, "notes": row[f"{r}_notes"],
                              "primary_ranking": r == "WT"})
    wdf = pd.DataFrame(wrows_csv)
    wdf.to_csv(out / "worst_cases.csv", index=False)
    for old_png in out.glob("worst_*_overlay.png"):
        old_png.unlink()
    worst_imgs = []
    flair_cache = {}
    for _, w in wdf.iterrows():
        case, pp, rp = cache[w.case_id]
        pred, ref = load_label(pp), load_label(rp)
        if w.case_id not in flair_cache:
            flair_cache = {w.case_id: load_nifti(case.modalities["flair"])}
        flair = flair_cache[w.case_id]
        png = case_overlay_png(case, pred.data, ref.data, flair.affine, flair.data, region=w.ranking_region)
        (out / f"worst_{w.ranking_region}_{w['rank']}_{w.case_id}_overlay.png").write_bytes(png)
        if w.ranking_region == "WT":
            worst_imgs.append((per_case.set_index("case_id").loc[w.case_id].rename(w.case_id), base64.b64encode(png).decode()))

    # HTML report
    def b64(p):
        return base64.b64encode(Path(p).read_bytes()).decode()
    s_all = summary["all_references"]
    srows = "".join(
        f"<tr><td>{r}</td>" + "".join(
            f"<td>{fmt(s_all[r][k]['mean'])} ± {fmt(s_all[r][k]['std'])}<br><span class='s'>median {fmt(s_all[r][k]['median'])} "
            f"[{fmt(s_all[r][k]['min'])}, {fmt(s_all[r][k]['max'])}] n={s_all[r][k]['n_valid']}</span></td>"
            for k in ("dice", "hd95_mm", "nsd", "sensitivity", "precision", "abs_volume_error_cm3", "rel_volume_error_pct")) + "</tr>"
        for r in config.REGIONS)
    cols = ["case_id", "reference_type"] + [f"{r}_{k}" for r in config.REGIONS for k in ("dice", "hd95_mm", "nsd")]
    trows = "".join("<tr>" + "".join(f"<td>{fmt(row[c])}</td>" for c in cols) + "</tr>" for _, row in per_case[cols].iterrows())
    frows = "".join(f"<tr><td>{html.escape(f['case_id'])}</td><td>{html.escape(f['status'])}</td><td>{html.escape(f['reason'])}</td></tr>"
                    for f in failures) or "<tr><td colspan=3>none</td></tr>"
    wrows = "".join(f"<h4>{html.escape(str(r.name))} — WT Dice {fmt(r.WT_dice)}, TC {fmt(r.TC_dice)}, ET {fmt(r.ET_dice)}</h4>"
                    f"<img src='data:image/png;base64,{b}'/>" for r, b in worst_imgs)
    perf_s = summary["performance"]
    cisub = ci_df[(ci_df.subset == "all_references") & ci_df.metric.isin(["dice", "hd95_mm", "abs_volume_error_cm3"])]
    cirows = "".join(f"<tr><td>{c.region}</td><td>{c.metric}</td><td>{c.stat}</td><td>{fmt(c.estimate)}</td>"
                     f"<td>[{fmt(c.ci95_low)}, {fmt(c.ci95_high)}]</td><td>{c.n_defined}</td><td>{c.n_undefined}</td></tr>"
                     for c in cisub.itertuples())
    accrows = "".join(f"<tr><td>{a['region']}</td><td>{a['both_non_empty']}</td><td>{a['reference_empty_prediction_non_empty']}</td>"
                      f"<td>{a['prediction_empty_reference_non_empty']}</td><td>{a['both_empty']}</td></tr>" for a in acc)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>NeuroGuard 3D – Evaluation</title>
<style>body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:#0e1117;color:#e6e6e6;padding:24px 40px}}
h1{{color:#4fc3f7}} h2{{color:#81d4fa;border-bottom:1px solid #333}} table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #333;padding:4px 8px}} th{{background:#1c2230}} .s{{color:#9c9c9c;font-size:11px}}
.warn{{background:#3b331d;border-left:5px solid #f1c40f;padding:10px 14px;margin:14px 0}} img{{max-width:100%}}</style></head><body>
<h1>NeuroGuard 3D — Dataset Evaluation</h1>
<div class="warn"><b>{html.escape(INDEPENDENCE_STATUS)}</b><br>{html.escape(LEAKAGE_WARNING)}</div>
<p>Dataset: {html.escape(config.DATASET_NAME)} — {len(cases)} cases discovered, {len(per_case)} evaluated
({summary['n_manually_corrected_references']} with manually corrected reference, others automated GLISTRboost),
{len(failures)} excluded/failed. Model: MONAI brats_mri_segmentation (pretrained, no fine-tuning).</p>
<p>Conventions: {html.escape(json.dumps(summary['conventions']))}</p>
<h2>Summary (mean ± SD; median [min, max])</h2>
<table><tr><th>Region</th><th>Dice</th><th>HD95 (mm)</th><th>NSD @ {config.NSD_TOLERANCE_MM:g} mm</th><th>Sensitivity</th><th>Precision</th><th>|ΔV| (cm³)</th><th>ΔV (%)</th></tr>{srows}</table>
<p>Performance: inference {fmt((perf_s['inference_time_s'] or {}).get('median'))} s median,
peak VRAM {fmt((perf_s['peak_vram_MiB'] or {}).get('max'), 0)} MiB max (GPU: {html.escape(str(summary['environment'].get('gpu_name')))}).</p>
<h2>Bootstrap 95% confidence intervals (BCa, {config.BOOTSTRAP_RESAMPLES} patient resamples, seed {config.BOOTSTRAP_SEED})</h2>
<table><tr><th>Region</th><th>Metric</th><th>Statistic</th><th>Estimate</th><th>95% CI</th><th>n defined</th><th>n undefined (N/A)</th></tr>{cirows}</table>
<h2>Empty-region accounting</h2>
<table><tr><th>Region</th><th>Both non-empty</th><th>Reference empty, AI non-empty</th><th>AI empty, reference non-empty</th><th>Both empty</th></tr>{accrows}</table>
<h2>Distributions</h2><img src="data:image/png;base64,{b64(out / 'metric_distributions.png')}"/>
<img src="data:image/png;base64,{b64(out / 'volume_agreement.png')}"/>
<h2>Worst cases (lowest WT Dice) — AI vs reference</h2>{wrows}
<h2>Excluded / failed cases</h2><table><tr><th>Case</th><th>Status</th><th>Reason</th></tr>{frows}</table>
<h2>Per-case metrics</h2><table><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr>{trows}</table>
<p class="s">Reference provenance: {html.escape(json.dumps(LABEL_PROVENANCE))}</p></body></html>"""
    (out / "evaluation_report.html").write_text(page, encoding="utf-8")
    print(json.dumps({"evaluated": len(per_case), "excluded_or_failed": len(failures),
                      "dice_mean": {r: s_all[r]["dice"]["mean"] for r in config.REGIONS},
                      "dice_median": {r: s_all[r]["dice"]["median"] for r in config.REGIONS},
                      "hd95_median": {r: s_all[r]["hd95_mm"]["median"] for r in config.REGIONS}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
