"""Per-case HTML report (Vietnamese user-facing text, self-contained with embedded images)."""
from __future__ import annotations

import base64
import html
import math
from datetime import datetime
from pathlib import Path

from . import config

DISCLAIMER_EN = ("Research-use prototype. AI-generated segmentation requires clinical specialist review. "
                 "Not intended for autonomous diagnosis or treatment planning.")
DISCLAIMER_VI = ("Nguyên mẫu chỉ dùng cho nghiên cứu. Kết quả phân vùng do AI tạo ra bắt buộc phải được bác sĩ chuyên khoa "
                 "xem xét. Không dùng để chẩn đoán tự động hoặc lập kế hoạch điều trị.")

CSS = """
body{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;background:#0e1117;color:#e6e6e6;margin:0;padding:24px 40px;}
h1{color:#4fc3f7;margin-bottom:2px} h2{color:#81d4fa;border-bottom:1px solid #333;padding-bottom:4px;margin-top:28px}
.sub{color:#9aa4b1;margin-top:0} table{border-collapse:collapse;margin:8px 0;font-size:14px}
td,th{border:1px solid #333;padding:5px 10px;text-align:left} th{background:#1c2230}
.disc{background:#3b1d1d;border-left:5px solid #e74c3c;padding:10px 14px;margin:14px 0;border-radius:4px}
.warn{background:#3b331d;border-left:5px solid #f1c40f;padding:10px 14px;margin:14px 0;border-radius:4px}
.PASS{color:#2ecc71;font-weight:600}.REVIEW{color:#f1c40f;font-weight:600}.FAIL{color:#e74c3c;font-weight:600}
img{max-width:100%;border:1px solid #333;border-radius:4px} code{color:#ffcc80}
.small{font-size:12px;color:#9aa4b1}
"""


def _fmt(v, nd=3):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        if math.isnan(v):
            return "N/A"
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def _table(rows, header=None):
    h = "<table>"
    if header:
        h += "<tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in header) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>"
    return h + "</table>"


def _img(png: bytes | None, alt: str) -> str:
    if not png:
        return ""
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}"/>'


def build_case_report(case_id: str, record: dict, images: dict[str, bytes] | None = None) -> str:
    """``record`` is the combined case result dict produced by :mod:`neuroguard.pipeline`."""
    images = images or {}
    prov = record.get("model_provenance", {})
    inf = record.get("inference_metrics", {})
    pre = record.get("preprocessing_metadata", {})
    meas = record.get("measurements", {})
    qc = record.get("qc", {})
    ev = record.get("evaluation")
    ds = record.get("dataset_provenance", {})
    ai_run = bool(inf.get("ai_inference_performed"))
    parts = [f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>NeuroGuard 3D – {html.escape(case_id)}</title>"
             f"<style>{CSS}</style></head><body>"]
    parts.append("<h1>NeuroGuard 3D</h1><p class='sub'>AI-Powered Brain Tumor MRI Segmentation &amp; Volumetric Analysis — "
                 "Báo cáo phân vùng u não trên MRI 3D</p>")
    parts.append(f"<div class='disc'><b>⚠ {html.escape(DISCLAIMER_VI)}</b><br><span class='small'>{html.escape(DISCLAIMER_EN)}</span></div>")
    if not ai_run:
        parts.append("<div class='warn'><b>REFERENCE MASK DEMO — NO AI INFERENCE PERFORMED</b></div>")

    parts.append("<h2>1. Thông tin ca bệnh</h2>")
    parts.append(_table([
        ["Mã ca (case ID)", html.escape(case_id)],
        ["Phiên chụp (session)", _fmt(record.get("session_id"))],
        ["Bộ dữ liệu", html.escape(ds.get("dataset", config.DATASET_NAME))],
        ["Nguồn dữ liệu", html.escape(ds.get("source", ""))],
        ["Thời điểm tạo báo cáo", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]))

    parts.append("<h2>2. Dữ liệu MRI đầu vào</h2>")
    rows = []
    for c in pre.get("raw_channel_stats", []):
        m = c["modality"]
        rows.append([c["channel"], config.MODALITY_DISPLAY.get(m, m), html.escape(Path(pre.get("source_files", {}).get(m, "")).name),
                     c["nonzero_voxels"], _fmt(c["mean_nonzero"], 1), _fmt(c["std_nonzero"], 1)])
    parts.append(_table(rows, ["Kênh", "Chuỗi xung", "Tệp", "Voxel ≠ 0", "Mean (≠0)", "Std (≠0)"]))
    parts.append(_table([
        ["Kích thước (C×X×Y×Z)", " × ".join(map(str, pre.get("input_shape_cxyz", [])))],
        ["Khoảng cách voxel (mm)", " × ".join(f"{z:g}" for z in pre.get("voxel_spacing_mm", []))],
        ["Hướng trục (axcodes)", "".join(pre.get("orientation_axcodes", []))],
        ["Tiền xử lý", html.escape(pre.get("preprocessing_version", ""))],
    ]))

    parts.append("<h2>3. Kết quả phân vùng</h2>")
    if images.get("triplanar"):
        parts.append(_img(images["triplanar"], "tri-planar overlay"))
    rows = []
    for r in config.REGIONS:
        rm = meas.get("regions", {}).get(r, {})
        bb = rm.get("bbox_size_mm")
        rows.append([config.REGION_NAMES_VI[r], rm.get("voxel_count", "N/A"), _fmt(rm.get("volume_cm3"), 2),
                     rm.get("n_components", "N/A"), " × ".join(f"{v:g}" for v in bb) if bb else "N/A"])
    parts.append(_table(rows, ["Vùng", "Số voxel", "Thể tích (cm³)", "Số thành phần liên thông", "Hộp bao (mm)"]))
    sub = meas.get("subregions_exclusive", {})
    if sub:
        parts.append(_table([[k, v["label"], _fmt(v["volume_cm3"], 2)] for k, v in sub.items()],
                            ["Vùng con (không chồng lấn)", "Nhãn", "Thể tích (cm³)"]))
    parts.append("<p class='small'>Các vùng lồng nhau: ET ⊆ TC ⊆ WT — không cộng thể tích WT + TC + ET. "
                 "Các vùng con NCR/NET (1) + ED (2) + ET (4) cộng lại bằng WT. Thể tích tính bằng |det(affine)| × số voxel.</p>")

    parts.append("<h2>4. Kiểm soát chất lượng kỹ thuật (QC)</h2>")
    parts.append(f"<p>Trạng thái tổng: <span class='{qc.get('overall_status', '')}'>{qc.get('overall_status', 'N/A')}</span></p>")
    parts.append(_table([[html.escape(c["name"]), f"<span class='{c['status']}'>{c['status']}</span>", html.escape(str(c["explanation"])),
                          html.escape(str(c.get("threshold") or ""))] for c in qc.get("checks", [])],
                        ["Kiểm tra", "Trạng thái", "Giải thích", "Ngưỡng (heuristic)"]))
    parts.append(f"<p class='small'>{html.escape(qc.get('disclaimer', ''))}</p>")

    parts.append("<h2>5. So sánh với nhãn tham chiếu</h2>")
    if ev and ev.get("metrics"):
        parts.append(f"<div class='warn'><b>{html.escape(ev.get('independence_status', ''))}</b><br>"
                     f"<span class='small'>{html.escape(ev.get('leakage_warning', ''))}</span></div>")
        parts.append(f"<p>Nhãn tham chiếu: <code>{html.escape(str(ev.get('reference_type')))}</code> — {html.escape(str(ev.get('reference_provenance')))}</p>")
        rows = []
        for r in config.REGIONS:
            m = ev["metrics"][r]
            rows.append([r, _fmt(m["dice"]), _fmt(m["hd95_mm"], 2), _fmt(m.get("nsd")), _fmt(m["sensitivity"]), _fmt(m["precision"]),
                         _fmt(m["pred_volume_cm3"], 2), _fmt(m["ref_volume_cm3"], 2), _fmt(m["abs_volume_error_cm3"], 2),
                         _fmt(m["rel_volume_error_pct"], 1), html.escape(m.get("notes", ""))])
        parts.append(_table(rows, ["Vùng", "Dice", "HD95 (mm)", f"NSD @ {config.NSD_TOLERANCE_MM:g} mm", "Sensitivity", "Precision", "V AI (cm³)", "V Ref (cm³)",
                                   "|ΔV| (cm³)", "ΔV (%)", "Ghi chú"]))
        if images.get("comparison"):
            parts.append(_img(images["comparison"], "AI vs reference"))
    else:
        parts.append(f"<p>Không thể đánh giá: {html.escape(str((ev or {}).get('reason', 'không có nhãn tham chiếu tương thích')))}</p>")

    parts.append("<h2>6. Hiệu năng suy luận</h2>")
    if ai_run:
        pv = inf.get("peak_vram_bytes")
        parts.append(_table([
            ["GPU", _fmt(inf.get("gpu_name"))], ["Thiết bị", _fmt(inf.get("device"))], ["Độ chính xác", _fmt(inf.get("precision"))],
            ["Thời gian suy luận GPU (s)", _fmt(inf.get("inference_time_s"), 3)],
            ["Tổng thời gian xử lý ca (s)", _fmt(inf.get("total_case_time_s"), 2)],
            ["VRAM đỉnh (MiB)", _fmt(pv / 2**20, 0) if pv else "N/A"],
            ["Sliding window", html.escape(str(inf.get("inference_settings", {})))],
            ["Fallback", _fmt(inf.get("fallback_used"))],
        ]))
    else:
        parts.append("<p>Không thực hiện suy luận AI.</p>")

    parts.append("<h2>7. Nguồn gốc mô hình &amp; dữ liệu</h2>")
    parts.append(_table([
        ["Mô hình", f"{_fmt(prov.get('model_name'))} v{_fmt(prov.get('model_version'))}"],
        ["Kho mô hình", _fmt(prov.get("source_repository"))], ["Revision", f"<code>{_fmt(prov.get('repository_revision'))}</code>"],
        ["Checkpoint SHA256", f"<code>{_fmt(prov.get('checkpoint_sha256'))}</code>"],
        ["Trạng thái trọng số", _fmt(prov.get("weights_status"))],
        ["Dữ liệu huấn luyện mô hình", _fmt(prov.get("training_data"))],
        ["Thứ tự kênh đầu vào", _fmt(", ".join(prov.get("input_modality_order", [])))],
        ["Trích dẫn bộ dữ liệu", html.escape(config.DATASET_CITATION)],
        ["DOI bộ dữ liệu", config.DATASET_DOI],
    ]))
    parts.append("<p class='small'>Báo cáo không đưa ra khuyến nghị điều trị, phẫu thuật hay tiên lượng. "
                 "Thể tích u đơn thuần không đủ để suy luận tiên lượng.</p>")
    parts.append(f"<div class='disc'>{html.escape(DISCLAIMER_EN)}</div></body></html>")
    return "".join(parts)
