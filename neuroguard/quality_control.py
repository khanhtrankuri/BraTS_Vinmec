"""Automated *technical* quality control.

Statuses: PASS / REVIEW / FAIL. Thresholds in ``config.QC_THRESHOLDS`` are engineering
heuristics, NOT clinically validated. QC detects technical anomalies; it is not a
confidence score and never declares a prediction clinically safe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import config

PASS, REVIEW, FAIL = "PASS", "REVIEW", "FAIL"
QC_VERSION = "1.1"  # 1.1: affine validity check, crash-proof orientation, reference plausibility warnings, scale-aware constant-intensity check  # bump whenever a check or threshold changes (recorded in stress-test results)
_RANK = {PASS: 0, REVIEW: 1, FAIL: 2}
QC_DISCLAIMER = ("Technical QC only (engineering heuristics, not clinically validated). "
                 "PASS does not mean the segmentation is clinically correct or safe; specialist review is required.")


@dataclass
class QCCheck:
    name: str
    category: str  # "input" | "output" | "provenance"
    status: str
    explanation: str
    value: object = None
    threshold: object = None


def overall_status(checks: list[QCCheck]) -> str:
    return max((c.status for c in checks), key=_RANK.__getitem__, default=PASS)


def input_checks(validation) -> list[QCCheck]:
    """Checks derived from a :class:`dataset_validation.CaseValidation`."""
    v = validation
    t = config.QC_THRESHOLDS
    checks = [
        QCCheck("modalities_present", "input", PASS if v.modalities_complete else FAIL,
                "All four MRI sequences found" if v.modalities_complete else f"Missing: {', '.join(v.missing_modalities)}",
                value=sorted(set(config.MODALITIES) - set(v.missing_modalities))),
    ]
    unreadable = [m for m, s in v.image_stats.items() if not s.get("readable", True)]
    checks.append(QCCheck("files_readable", "input", FAIL if unreadable else PASS,
                          f"Unreadable: {unreadable}" if unreadable else "All MRI files readable", value=unreadable or None))
    bad_aff = {m: s.get("affine_error") for m, s in v.image_stats.items() if s.get("readable", True) and not s.get("affine_ok", True)}
    checks.append(QCCheck("affine_validity", "input", FAIL if bad_aff else PASS,
                          f"Invalid voxel-to-world matrix: {bad_aff}" if bad_aff else "Affines finite, non-singular, plausible voxel size",
                          value=bad_aff or None, threshold="finite, |det| > 1e-6, voxel size 0.1-20 mm"))
    checks.append(QCCheck("spatial_alignment", "input", PASS if v.affine_valid else FAIL,
                          "Identical voxel grid, affine and orientation across modalities" if v.affine_valid
                          else "Spatial validation failed: " + "; ".join(e for e in v.errors if "vs" in e or "shape" in e),
                          value=v.axcodes and "".join(str(a) for a in v.axcodes), threshold=f"affine atol {t['affine_atol_mm']} mm"))
    nonfinite = {m: s["nan_count"] + s["inf_count"] for m, s in v.image_stats.items() if s.get("readable", True) and (s["nan_count"] or s["inf_count"])}
    checks.append(QCCheck("finite_values", "input", FAIL if nonfinite else PASS,
                          f"NaN/Inf voxels: {nonfinite}" if nonfinite else "No NaN/Inf voxels", value=nonfinite or 0))
    empty = [m for m, s in v.image_stats.items() if s.get("readable", True) and s["nonzero_voxels"] == 0]
    low = {m: s["nonzero_voxels"] for m, s in v.image_stats.items() if s.get("readable", True) and 0 < s["nonzero_voxels"] < t["min_brain_voxels"]}
    st = FAIL if empty else (REVIEW if low else PASS)
    checks.append(QCCheck("non_empty_volumes", "input", st,
                          f"Empty: {empty}" if empty else (f"Few nonzero voxels: {low}" if low else "All volumes contain brain voxels"),
                          value={m: s["nonzero_voxels"] for m, s in v.image_stats.items() if s.get("readable", True)},
                          threshold=f">= {t['min_brain_voxels']} nonzero voxels"))
    # brain-mask consistency between modalities (skull-stripped data should share a mask)
    nz = [s["nonzero_voxels"] for s in v.image_stats.values() if s.get("readable", True) and s["nonzero_voxels"]]
    if len(nz) == 4:
        spread = (max(nz) - min(nz)) / max(nz)
        checks.append(QCCheck("brain_mask_consistency", "input", REVIEW if spread > 0.1 else PASS,
                              f"Relative spread of nonzero voxel counts across modalities: {spread:.2%}",
                              value=round(spread, 4), threshold="<= 10%"))
    # intensity distribution sanity: degenerate (constant) or extreme dynamic range
    odd = {}
    for m, s in v.image_stats.items():
        if not s.get("readable", True) or not s["nonzero_voxels"]:
            continue
        cv = (s["std_nonzero"] / abs(s["mean_nonzero"])) if s["mean_nonzero"] else 0.0
        if not s["std_nonzero"] or s["std_nonzero"] < 1e-6 or cv < 1e-4:  # QC 1.1: scale-aware (coefficient of variation)
            odd[m] = f"constant intensity (CV {cv:.1e})"
        elif s["min"] < 0 and abs(s["min"]) > 0.5 * abs(s["max"]):
            odd[m] = f"large negative intensities (min {s['min']:.3g})"
    checks.append(QCCheck("intensity_distribution", "input", REVIEW if odd else PASS,
                          f"Unexpected intensity distribution: {odd}" if odd else "Intensity distributions plausible (non-constant, non-negative dominated)",
                          value=odd or None))
    if v.voxel_spacing:
        iso = all(abs(z - 1.0) < 1e-3 for z in v.voxel_spacing)
        checks.append(QCCheck("voxel_spacing_matches_training", "input", PASS if iso else REVIEW,
                              "1 mm isotropic as in training data" if iso else "Spacing differs from 1 mm training data; model not validated at this resolution",
                              value=list(v.voxel_spacing), threshold="1x1x1 mm"))
    return checks


def output_checks(seg: np.ndarray, measurements: dict, expected_shape, export_check: dict | None,
                  nested: dict | None, provenance: dict | None) -> list[QCCheck]:
    t = config.QC_THRESHOLDS
    checks = []
    values = sorted(int(x) for x in np.unique(seg))
    bad = sorted(set(values) - set(config.VALID_LABEL_VALUES))
    checks.append(QCCheck("label_values", "output", FAIL if bad else PASS,
                          f"Unexpected labels {bad}" if bad else "Labels within {0,1,2,4}", value=values))
    shape_ok = tuple(seg.shape) == tuple(expected_shape)
    checks.append(QCCheck("output_dimensions", "output", PASS if shape_ok else FAIL,
                          "Output grid equals input grid" if shape_ok else f"Output {seg.shape} != input {tuple(expected_shape)}",
                          value=list(seg.shape)))
    wt = measurements["regions"]["WT"]
    wt_cm3 = wt["volume_cm3"]
    if wt["voxel_count"] == 0:
        checks.append(QCCheck("empty_segmentation", "output", REVIEW,
                              "No tumour voxels predicted. A glioma dataset case is expected to contain tumour; review required.", value=0))
    else:
        checks.append(QCCheck("empty_segmentation", "output", PASS, "Tumour voxels predicted", value=wt["voxel_count"]))
        st = REVIEW if (wt_cm3 < t["min_wt_volume_cm3"] or wt_cm3 > t["max_wt_volume_cm3"]) else PASS
        checks.append(QCCheck("wt_volume_range", "output", st,
                              f"Whole-tumour volume {wt_cm3:.2f} cm³" + (" outside heuristic range" if st == REVIEW else " within heuristic range"),
                              value=round(wt_cm3, 3), threshold=f"[{t['min_wt_volume_cm3']}, {t['max_wt_volume_cm3']}] cm³"))
        frac = measurements.get("WT_over_brain")
        if frac is not None:
            st = REVIEW if frac > t["max_wt_brain_fraction"] else PASS
            checks.append(QCCheck("wt_brain_fraction", "output", st, f"WT occupies {frac:.1%} of brain volume",
                                  value=round(frac, 4), threshold=f"<= {t['max_wt_brain_fraction']:.0%}"))
        ncomp = wt.get("n_components_ge_min", wt["n_components"])
        st = REVIEW if ncomp > t["max_components_review"] else PASS
        checks.append(QCCheck("wt_connected_components", "output", st,
                              f"{wt['n_components']} WT components ({ncomp} with >= {t['min_component_voxels']} voxels)"
                              + ("; multiple disconnected regions - check for false positives" if st == REVIEW else ""),
                              value=wt["n_components"], threshold=f"<= {t['max_components_review']} components >= {t['min_component_voxels']} voxels"))
        if wt["n_components"] > 1 and st == PASS:
            checks[-1].explanation += " (multifocal or small satellite regions present)"
    if nested is not None:
        f, nf = nested["tc_outside_wt_fraction"], nested["tc_outside_wt_voxels"]
        g, ng = nested["et_outside_tc_fraction"], nested["et_outside_tc_voxels"]
        frac_t, vox_t = t["nested_violation_fraction"], t["nested_violation_min_voxels"]
        viol = (f > frac_t and nf > vox_t) or (g > frac_t and ng > vox_t)
        checks.append(QCCheck("raw_channel_nesting", "output", REVIEW if viol else PASS,
                              f"Raw channels: {f:.2%} ({nf} vox) of TC outside WT, {g:.2%} ({ng} vox) of ET outside TC",
                              value={"tc_outside_wt": round(f, 5), "et_outside_tc": round(g, 5), "tc_outside_wt_voxels": nf,
                                     "et_outside_tc_voxels": ng},
                              threshold=f"REVIEW if > {frac_t:.0%} and > {vox_t} voxels"))
    if export_check is not None:
        checks.append(QCCheck("nifti_export", "output", PASS if export_check.get("ok") else FAIL,
                              "Exported NIfTI reopened: shape, affine, labels and content verified" if export_check.get("ok")
                              else f"Export verification failed: {export_check}",
                              value={k: export_check.get(k) for k in ("shape_ok", "affine_ok", "labels_ok", "content_ok")}))
    else:
        checks.append(QCCheck("nifti_export", "output", FAIL, "Export validation not performed"))
    if provenance and provenance.get("checkpoint_sha256"):
        reg = provenance.get("checkpoint_is_registered_pretrained")
        checks.append(QCCheck("model_provenance", "provenance", PASS if reg else REVIEW,
                              "Registered pretrained checkpoint (SHA256 verified)" if reg else "Checkpoint not in model registry",
                              value=provenance["checkpoint_sha256"][:16]))
    else:
        checks.append(QCCheck("model_provenance", "provenance", FAIL, "Model provenance missing"))
    return checks


def qc_report(input_qc: list[QCCheck], output_qc: list[QCCheck]) -> dict:
    allc = input_qc + output_qc
    status = overall_status(allc)
    recs = [f"{c.name}: {c.explanation}" for c in allc if c.status != PASS]
    return {
        "overall_status": status,
        "input_status": overall_status(input_qc),
        "output_status": overall_status(output_qc),
        "checks": [asdict(c) for c in allc],
        "review_recommendations": recs or ["No technical anomalies detected. Specialist review of the segmentation is still required."],
        "disclaimer": QC_DISCLAIMER,
        "thresholds": dict(config.QC_THRESHOLDS),
    }
