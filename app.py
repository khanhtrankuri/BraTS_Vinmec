"""NeuroGuard 3D — Streamlit application (research prototype).

Start:  streamlit run app.py   (binds to 127.0.0.1:8501 via .streamlit/config.toml)
All AI results shown are produced by the real pretrained MONAI SegResNet; cached results are
re-loaded from disk together with their model provenance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from neuroguard import config
from neuroguard import visualization as viz
from neuroguard.data_loader import LABEL_PROVENANCE, discover_cases, load_label, load_nifti
from neuroguard.dataset_validation import validate_case
from neuroguard.measurements import flatten_measurements
from neuroguard.pipeline import SEG_NAME, load_case_result
from neuroguard.reporting import DISCLAIMER_EN, DISCLAIMER_VI

st.set_page_config(page_title="NeuroGuard 3D", page_icon="🧠", layout="wide")

CSS = """
<style>
.block-container{padding-top:3.2rem;}
.ng-title{font-size:2.0rem;font-weight:700;color:#4fc3f7;margin-bottom:0}
.ng-sub{color:#9aa4b1;margin-top:0;margin-bottom:.6rem}
.ng-disc{background:#3b1d1d;border-left:4px solid #e74c3c;padding:.5rem .8rem;border-radius:4px;font-size:.85rem}
.ng-ref{background:#3b331d;border-left:4px solid #f1c40f;padding:.6rem .8rem;border-radius:4px;font-weight:700}
.st-PASS{color:#2ecc71;font-weight:700}.st-REVIEW{color:#f1c40f;font-weight:700}.st-FAIL{color:#e74c3c;font-weight:700}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
SECTIONS = ["A. MRI Viewer", "B. AI Inference", "C. 3D Tumor", "D. Measurements", "E. Quality Control",
            "F. Export"]
STATUS_ICON = {"PASS": "✅", "REVIEW": "⚠️", "FAIL": "⛔"}


# --------------------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cases():
    return {c.case_id: c for c in discover_cases(config.DATASET_DIR)}


@st.cache_resource(show_spinner="Loading pretrained model onto GPU…")
def get_model(device: str):
    from neuroguard.model import load_model
    return load_model(config.MODEL_BUNDLE_DIR, device=device)


@st.cache_data(show_spinner=False)
def gpu_status() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"available": False}
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {"available": True, "name": p.name, "total_gb": total / 2**30, "free_gb": free / 2**30,
            "torch": torch.__version__, "cuda": torch.version.cuda}


@st.cache_resource(max_entries=3, show_spinner="Loading MRI volumes…")
def get_case_volumes(case_id: str):
    case = get_cases()[case_id]
    vols, ras = {}, {}
    for m in config.MODALITIES:
        v = load_nifti(case.modalities[m])
        vols[m] = v
        ras[m] = viz.to_ras(v.data, v.affine)
    aff = vols["t1ce"].affine
    win = {m: viz.intensity_window(ras[m]) for m in ras}
    return {"affine": aff, "shape": vols["t1ce"].shape, "ras": ras, "zooms": viz.ras_zooms(aff), "window": win,
            "brain": np.any(np.stack([r != 0 for r in ras.values()]), axis=0)}


@st.cache_resource(max_entries=6, show_spinner=False)
def get_label_ras(path: str, mtime: float):
    lab = load_label(path)
    return viz.to_ras(lab.data.astype(np.uint8), lab.affine), lab.data.astype(np.uint8)


@st.cache_data(show_spinner=False, max_entries=8)
def viewer_frames(case_id: str, mod: str, seg_key: tuple, opacity: float, regions: tuple, boundary: bool) -> dict:
    """Pre-rendered JPEG slices for the client-side viewer (seg_key = (source, path, mtime) invalidates on change)."""
    from ui import realtime_viewer
    vols = get_case_volumes(case_id)
    seg_ras = get_label_ras(seg_key[1], seg_key[2])[0] if seg_key[1] else None
    return realtime_viewer.render_stack(vols["ras"][mod], vols["window"][mod], seg_ras, opacity, regions, boundary)


@st.cache_data(show_spinner=False)
def get_validation(case_id: str):
    return validate_case(get_cases()[case_id]).to_dict()


@st.cache_data(max_entries=12, show_spinner="Building 3D surfaces (marching cubes)…")
def get_meshes(path: str, mtime: float, step: int, with_brain: bool, case_id: str):
    lab = load_label(path)
    seg, aff = lab.data, lab.affine
    meshes = {r: viz.mask_mesh(m, aff, step=step) for r, m in
              {"WT": seg > 0, "TC": np.isin(seg, (1, 4)), "ET": seg == 4}.items()}
    brain = None
    if with_brain:
        v = load_nifti(get_cases()[case_id].modalities["flair"])
        brain = viz.mask_mesh(v.data != 0, v.affine, step=max(3, step * 2))
    return meshes, brain


def case_out_dir(case_id: str) -> Path:
    return config.CASES_OUTPUT_DIR / case_id


def current_result(case_id: str):
    out = case_out_dir(case_id)
    seg = out / SEG_NAME
    key = (case_id, seg.stat().st_mtime if seg.exists() else None)
    if st.session_state.get("_result_key") != key:
        st.session_state["_result"] = load_case_result(out)
        st.session_state["_result_key"] = key
    return st.session_state["_result"]


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------------------
# Header & sidebar
# --------------------------------------------------------------------------------------
st.markdown("<p class='ng-title'>🧠 NeuroGuard 3D</p><p class='ng-sub'>AI-Powered Brain Tumor MRI Segmentation &amp; "
            "Volumetric Analysis</p>", unsafe_allow_html=True)
st.markdown(f"<div class='ng-disc'>⚠ {DISCLAIMER_EN}<br>{DISCLAIMER_VI}</div>", unsafe_allow_html=True)

cases = get_cases()
if not cases:
    st.error(f"No dataset cases found under `{config.DATASET_DIR}`. Run `python scripts/prepare_dataset.py --help-download`.")
    st.stop()
case_ids = sorted(cases)
with st.sidebar:
    st.markdown("### Navigation")
    section = st.radio("Section", SECTIONS, label_visibility="collapsed", key="section")
    st.markdown("### Case")
    default = case_ids.index("TCGA-CS-4942") if "TCGA-CS-4942" in case_ids else 0
    case_id = st.selectbox("Patient / case", case_ids, index=default, key="case_id")
    res_sb = current_result(case_id)
    st.caption("AI result: " + ("✅ available (cached)" if res_sb else "— not yet computed"))
    g = gpu_status()
    st.markdown("### GPU")
    if g["available"]:
        st.caption(f"{g['name']} · {g['total_gb']:.1f} GB · torch {g['torch']} / CUDA {g['cuda']}")
    else:
        st.caption("CUDA not available — inference will be refused")

case = cases[case_id]
validation = get_validation(case_id)
result = current_result(case_id)


# --------------------------------------------------------------------------------------
# A. MRI viewer
# --------------------------------------------------------------------------------------
def section_viewer():
    vols = get_case_volumes(case_id)
    c0, c1, c2, c3, c4 = st.columns([1.1, 1.2, 1, 1.4, 0.9])
    mod = c0.selectbox("MRI sequence", list(config.MODALITIES), index=3, format_func=config.MODALITY_DISPLAY.get)
    sources = ["None"]
    if result:
        sources.append("AI prediction")
    if validation["label_path"]:
        sources.append("Reference mask")
    src = c1.selectbox("Overlay", sources, index=1 if len(sources) > 1 else 0)
    opacity = c2.slider("Opacity", 0.0, 1.0, 0.45, 0.05)
    regions = c3.multiselect("Regions", list(config.REGIONS), default=list(config.REGIONS))
    boundary = c4.toggle("Contour only", False)
    seg_ras, seg_path = None, None
    if src == "AI prediction":
        p = seg_path = result["paths"]["segmentation"]
        seg_ras, _ = get_label_ras(p, Path(p).stat().st_mtime)
        st.caption(f"AI prediction — {result['model_provenance'].get('model_name')} "
                   f"v{result['model_provenance'].get('model_version')} · checkpoint {result['model_provenance']['checkpoint_sha256'][:12]}…")
    elif src == "Reference mask":
        p = seg_path = validation["label_path"]
        seg_ras, _ = get_label_ras(p, Path(p).stat().st_mtime)
        if not result:
            st.markdown("<div class='ng-ref'>REFERENCE MASK DEMO — NO AI INFERENCE PERFORMED</div>", unsafe_allow_html=True)
        st.caption(f"Reference: {validation['label_type']} — {LABEL_PROVENANCE.get(validation['label_type'])} (not AI output)")
    mri = vols["ras"][mod]
    # default slice: tumour centroid if a mask is shown, else volume centre
    if seg_ras is not None and (seg_ras > 0).any():
        center = np.argwhere(seg_ras > 0).mean(axis=0).astype(int)
    else:
        center = np.array(mri.shape) // 2
    from ui import realtime_viewer
    seg_key = (src, seg_path, Path(seg_path).stat().st_mtime) if seg_path else (src, None, None)
    with st.spinner("Rendering slices for the real-time viewer…"):
        frames = viewer_frames(case_id, mod, seg_key, float(opacity), tuple(regions), bool(boundary))
    start = {p: int(center[viz.PLANE_AXIS[p]]) for p in realtime_viewer.PLANES}
    realtime_viewer.show(frames, vols["zooms"], start, key=f"{case_id}",
                         legend_regions=tuple(regions) if seg_ras is not None else None)
    st.caption("Drag a slider (the image follows in real time), use the arrow keys on a focused slider, or scroll the "
               "mouse wheel over an image.")
    st.caption("Radiological convention: patient right on screen left (R/L/A/P/S/I markers). Display reorients voxel axes to RAS "
               "using the NIfTI affine (flips/transposes only — no interpolation); MRI and mask use the identical transform.")


# --------------------------------------------------------------------------------------
# B. AI inference
# --------------------------------------------------------------------------------------
def section_inference():
    st.subheader("AI segmentation — pretrained MONAI SegResNet (BraTS 2018)")
    if result:
        m = result["inference_metrics"]
        st.success(f"Precomputed AI result available for {case_id} (computed {m.get('timestamp_utc')} on {m.get('gpu_name')}). "
                   "Loaded from disk — no re-inference.")
    force = st.checkbox("Force re-run inference (overwrite cached result)", value=False)
    disabled = bool(result) and not force
    if validation["status"] == "INVALID":
        st.error("Input validation failed — inference disabled: " + "; ".join(validation["errors"]))
        disabled = True
    if not gpu_status()["available"]:
        st.error("CUDA GPU not available — inference disabled.")
        disabled = True
    if st.button("▶ Run AI Segmentation", type="primary", disabled=disabled):
        from neuroguard.inference import InferenceSettings
        from neuroguard.pipeline import run_case
        status = st.status("Running AI pipeline…", expanded=True)
        bar = status.progress(0.0)
        try:
            status.write("Loading model (cached after first load)…")
            model = get_model("cuda:0")
            status.write(f"Model ready on {model.device} ({model.n_parameters:,} params, load {model.load_time_s:.2f}s)")

            def progress(step, frac):
                status.write(step)
                bar.progress(frac)
            rec = run_case(case, model, case_out_dir(case_id), settings=InferenceSettings.from_bundle(config.MODEL_BUNDLE_DIR),
                           progress=progress)
            status.update(label=f"Done — inference {rec['inference_metrics']['inference_time_s']:.2f}s", state="complete")
            st.session_state.pop("_result_key", None)
            get_meshes.clear()
            st.rerun()
        except Exception as exc:
            status.update(label="Inference failed", state="error")
            st.exception(exc)
    if result:
        m = result["inference_metrics"]
        c = st.columns(5)
        c[0].metric("GPU inference", f"{m['inference_time_s']:.2f} s")
        c[1].metric("Total case time", f"{m['total_case_time_s']:.1f} s")
        c[2].metric("Peak VRAM", f"{m['peak_vram_bytes'] / 2**20:.0f} MiB" if m.get("peak_vram_bytes") else "N/A")
        c[3].metric("Precision", m["precision"])
        c[4].metric("QC", result["qc"]["overall_status"])
        st.write(f"Input `{m['input_shape_bcxyz']}` → output `{m['output_shape']}`, labels {m['output_label_values']}; "
                 f"sliding window {m['inference_settings']}")
        if m.get("warnings"):
            for w in m["warnings"]:
                st.warning(w)
        with st.expander("Model provenance"):
            st.json(result["model_provenance"])
        with st.expander("Preprocessing metadata"):
            st.json(result["preprocessing_metadata"])


# --------------------------------------------------------------------------------------
# C. 3D
# --------------------------------------------------------------------------------------
def section_3d():
    options = []
    if result:
        options.append("AI prediction")
    if validation["label_path"]:
        options.append("Reference mask")
    if not options:
        st.info("No segmentation available. Run AI inference first.")
        return
    c1, c2, c3, c4 = st.columns([1.2, 1.6, 1, 1])
    src = c1.selectbox("Segmentation", options)
    regions = c2.multiselect("Visible regions", list(config.REGIONS), default=list(config.REGIONS), key="r3d")
    step = c3.select_slider("Mesh detail (render only)", options=[1, 2, 3], value=2, format_func=lambda s: {1: "full", 2: "medium", 3: "coarse"}[s])
    brain = c4.toggle("Brain context", True)
    if st.button("↺ Reset camera"):
        st.session_state["cam"] = st.session_state.get("cam", 0) + 1
    path = result["paths"]["segmentation"] if src == "AI prediction" else validation["label_path"]
    if src == "Reference mask" and not result:
        st.markdown("<div class='ng-ref'>REFERENCE MASK DEMO — NO AI INFERENCE PERFORMED</div>", unsafe_allow_html=True)
    meshes, brain_mesh = get_meshes(path, Path(path).stat().st_mtime, step, brain, case_id)
    shown = {r: meshes[r] for r in regions}
    if all(v is None for v in shown.values()):
        st.warning("Selected regions are empty — nothing to render.")
    fig = viz.plotly_3d(shown, brain_mesh, title=f"{case_id} — {src}")
    fig.update_layout(uirevision=f"cam{st.session_state.get('cam', 0)}")
    st.plotly_chart(fig, use_container_width=True, key=f"plot3d_{st.session_state.get('cam', 0)}")
    st.caption("World coordinates (mm) from the NIfTI affine (RAS+). Mesh simplification affects rendering only; all "
               "volumes are computed from the full-resolution voxel mask.")


# --------------------------------------------------------------------------------------
# D. Measurements
# --------------------------------------------------------------------------------------
def section_measurements():
    if not result:
        st.info("Run AI inference to obtain measurements.")
        return
    meas = result["measurements"]
    c = st.columns(3)
    for col, r in zip(c, config.REGIONS):
        rm = meas["regions"][r]
        col.metric(config.REGION_NAMES[r] + f" ({r})", f"{rm['volume_cm3']:.2f} cm³")
        col.caption(f"{rm['voxel_count']:,} voxels")
    rows = []
    for r in config.REGIONS:
        rm = meas["regions"][r]
        rows.append({"Region": r, "Volume (cm³)": round(rm["volume_cm3"], 3), "Voxels": rm["voxel_count"],
                     "Components": rm["n_components"],
                     "Bounding box (mm)": " × ".join(f"{v:g}" for v in rm["bbox_size_mm"]) if rm["bbox_size_mm"] else "—",
                     "Centroid world (mm)": ", ".join(f"{v:.1f}" for v in rm["centroid_world_mm"]) if rm["centroid_world_mm"] else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("**Exclusive sub-regions** (these sum to WT)")
    st.dataframe(pd.DataFrame([{"Sub-region": k, "Label": v["label"], "Volume (cm³)": round(v["volume_cm3"], 3)}
                               for k, v in meas["subregions_exclusive"].items()]), hide_index=True)
    p = meas["proportions"]
    st.write(f"Proportions — TC/WT: {fmt(p['TC_over_WT'])}, ET/WT: {fmt(p['ET_over_WT'])}, ET/TC: {fmt(p['ET_over_TC'])}; "
             f"WT/brain: {fmt(meas.get('WT_over_brain'), 4)}; voxel volume {meas['voxel_volume_mm3']:g} mm³ (from |det(affine)|).")
    st.caption(meas["definitions"]["note"])


# --------------------------------------------------------------------------------------
# E. QC
# --------------------------------------------------------------------------------------
def section_qc():
    from neuroguard.quality_control import QC_DISCLAIMER, input_checks
    if result:
        qc = result["qc"]
        st.markdown(f"Overall technical QC: <span class='st-{qc['overall_status']}'>{STATUS_ICON[qc['overall_status']]} "
                    f"{qc['overall_status']}</span> (input {qc['input_status']}, output {qc['output_status']})", unsafe_allow_html=True)
        checks = qc["checks"]
    else:
        st.info("No AI result yet — showing input checks only.")
        from neuroguard.dataset_validation import validate_case as vc
        from dataclasses import asdict
        checks = [asdict(c) for c in input_checks(vc(case))]
    for cat in ("input", "output", "provenance"):
        sub = [c for c in checks if c["category"] == cat]
        if not sub:
            continue
        st.markdown(f"**{cat.capitalize()} checks**")
        st.dataframe(pd.DataFrame([{"Status": f"{STATUS_ICON[c['status']]} {c['status']}", "Check": c["name"], "Explanation": c["explanation"],
                                    "Value": json.dumps(c["value"]) if c["value"] is not None else "",
                                    "Threshold (heuristic)": c["threshold"] or ""} for c in sub]),
                     hide_index=True, use_container_width=True)
    if result:
        st.markdown("**Review recommendations**")
        for r in result["qc"]["review_recommendations"]:
            st.write("• " + r)
    st.caption(QC_DISCLAIMER)


# --------------------------------------------------------------------------------------
# F. Export
# --------------------------------------------------------------------------------------
def section_export():
    if not result:
        st.info("Run AI inference to export results.")
        return
    out = Path(result["paths"]["output_dir"])
    items = [("Predicted segmentation (NIfTI)", SEG_NAME, "application/gzip"),
             ("Quantitative metrics (CSV)", "measurements.csv", "text/csv"),
             ("QC report (JSON)", "qc.json", "application/json"),
             ("Evaluation (CSV)", "evaluation.csv", "text/csv"),
             ("HTML report (Vietnamese)", "report.html", "text/html"),
             ("3D surface (STL, world mm)", "segmentation_mesh.stl", "model/stl"),
             ("Inference metrics (JSON)", "inference_metrics.json", "application/json"),
             ("Run manifest (JSON)", "run_manifest.json", "application/json")]
    cols = st.columns(2)
    for i, (label, fn, mime) in enumerate(items):
        p = out / fn
        col = cols[i % 2]
        if p.exists():
            col.download_button(f"⬇ {label}", p.read_bytes(), file_name=f"{case_id}_{fn}", mime=mime, key=f"dl_{fn}",
                                use_container_width=True)
        else:
            col.button(f"{label} — not available", disabled=True, key=f"na_{fn}", use_container_width=True)
    st.caption(f"Files located in `{out}`. Every export carries model provenance (checkpoint SHA256) in its metadata files.")
    with st.expander("Preview measurements row"):
        st.dataframe(pd.DataFrame([{"case_id": case_id, **flatten_measurements(result["measurements"])}]), hide_index=True)


{
    SECTIONS[0]: section_viewer, SECTIONS[1]: section_inference, SECTIONS[2]: section_3d,
    SECTIONS[3]: section_measurements, SECTIONS[4]: section_qc, SECTIONS[5]: section_export,
}[section]()
