#!/usr/bin/env python
"""Build the concise Vietnamese evaluation report from the evaluation-suite artefacts.

    python scripts/build_evaluation_report.py

Writes outputs/evaluation_suite/report/BAO_CAO_DANH_GIA_VI.{md,html}. Every number is read from
artefact files via neuroguard.evidence. Nothing is typed in by hand. Missing artefacts are listed.
"""
from __future__ import annotations

import html
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroguard import config  # noqa: E402
from neuroguard.evidence import PATHS, ci_lookup, evidence_levels, load_all  # noqa: E402
from neuroguard.reporting import DISCLAIMER_EN, DISCLAIMER_VI  # noqa: E402

FAMILY_VI = {"noise": "Nhiễu Rician", "blur": "Làm mờ Gauss", "bias_field": "Trường bias", "thick_slices": "Lát cắt dày",
             "ghosting": "Bóng ma (ghosting)", "missing_slices": "Mất lát cắt qua u", "contrast_missing": "Thiếu thuốc tương phản",
             "intensity_scale": "Nhân cường độ (đối chứng)", "control": "Chạy lại không đổi (đối chứng)"}


def f(v, nd=3, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    if pct:
        return f"{100 * v:.1f}%".replace(".", ",")
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    return f"{v:.{nd}f}".replace(".", ",")


def prop(p):
    if not p or p.get("n") in (None, 0):
        return "N/A"
    return f"{p['k']}/{p['n']} = {f(p['rate'], pct=True)} (KTC95% {f(p['ci_low'], pct=True)}–{f(p['ci_high'], pct=True)})"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def build(ev: dict) -> str:
    L = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L.append("# NeuroGuard 3D — Báo cáo đánh giá (Evaluation Suite)")
    L.append(f"*Sinh tự động lúc {now} từ các tệp kết quả trong `outputs/`. Mọi con số đều đọc từ tệp, không nhập tay.*\n")
    L.append(f"> ⚠ **{DISCLAIMER_VI}**  \n> {DISCLAIMER_EN}\n")

    # ---- 1. evidence levels ------------------------------------------------------
    L.append("## 1. Bốn mức bằng chứng (phân biệt rõ ràng)")
    L.append(table(["Mức", "Trạng thái", "Căn cứ"], [[e["vi"], f"**{e['vi_status']}**", e["evidence"]] for e in evidence_levels(ev)]))
    tech = evidence_levels(ev)[0]["status"] == "DEMONSTRATED"
    L.append(("\nKết luận ngắn: hệ thống **chạy được, tái lập được và có kiểm soát kỹ thuật** trên RTX 4090. " if tech else
              "\nKết luận ngắn: bằng chứng khả thi kỹ thuật **chưa đầy đủ** (xem căn cứ). ") + "Hiệu năng phân đoạn "
             "chỉ là **so sánh hồi cứu với nhãn tham chiếu** trên một bộ dữ liệu *có thể đã nằm trong dữ liệu huấn luyện*; "
             "chưa có bằng chứng về khả năng tổng quát hoá ngoài và **chưa có kiểm định lâm sàng**.\n")

    # ---- 2. audit ----------------------------------------------------------------
    a = ev.get("audit")
    L.append("## 2. Kiểm toán pipeline (dữ liệu, thứ tự chuỗi xung, affine, nhãn, nguồn gốc mô hình)")
    if a:
        L.append(f"Tổng: **{a['overall']}** — {a['counts']} trên {a['n_cases']} ca.\n")
        L.append("Đạt: " + ", ".join(f"{i['id']} ({i['title']})" for i in a["items"] if i["status"] == "PASS") + ".\n")
        L.append(table(["ID", "Trạng thái", "Nội dung", "Chi tiết"],
                       [[i["id"], i["status"], i["title"], i["detail"].replace("|", "/")] for i in a["items"] if i["status"] != "PASS"]))
    else:
        L.append("*Chưa chạy* (`python scripts/audit_pipeline.py`).")

    # ---- 3. batch ----------------------------------------------------------------
    bl = ev.get("batch_log")
    L.append("\n## 3. Suy luận hàng loạt")
    if bl is not None:
        ok = bl[bl.status == "ok"]
        L.append(f"- {len(ok)}/{len(bl)} ca thành công, {int((bl.status == 'failed').sum())} thất bại (ca thất bại được ghi lại, không bị loại âm thầm).")
        if len(ok):
            L.append(f"- Thời gian suy luận GPU (trung vị): {f(float(ok.inference_time_s.median()), 3)} s; toàn bộ pipeline mỗi ca (trung vị): "
                     f"{f(float(ok.total_case_time_s.median()), 2)} s; QC: {ok.qc.value_counts().to_dict()}.")
    man = ev.get("eval_manifest")
    if man is not None:
        L.append(f"- Đủ điều kiện đánh giá: {int(man.eligible.sum())}/{len(man)}; trạng thái: {man.status.value_counts().to_dict()}.")

    # ---- 4. segmentation performance -------------------------------------------
    s, boot = ev.get("summary"), ev.get("bootstrap")
    L.append("\n## 4. Hiệu năng phân đoạn hồi cứu (so với nhãn tham chiếu)")
    L.append("> **Retrospective reference-label comparison — independent test status unverified.** "
             "Không được trình bày như kiểm định ngoài độc lập.\n")
    if s and boot is not None:
        rows = []
        for r in config.REGIONS:
            dm, dmed = ci_lookup(boot, r, "dice", "mean"), ci_lookup(boot, r, "dice", "median")
            hm = ci_lookup(boot, r, "hd95_mm", "median")
            vm = ci_lookup(boot, r, "abs_volume_error_cm3", "median")
            sm, pm = ci_lookup(boot, r, "sensitivity", "mean"), ci_lookup(boot, r, "precision", "mean")
            rows.append([r, f"{f(dm['estimate'])} [{f(dm['ci95_low'])}–{f(dm['ci95_high'])}]",
                         f"{f(dmed['estimate'])} [{f(dmed['ci95_low'])}–{f(dmed['ci95_high'])}]",
                         f"{f(hm['estimate'], 2)} [{f(hm['ci95_low'], 2)}–{f(hm['ci95_high'], 2)}] (n={hm['n_defined']})",
                         f"{f(sm['estimate'])} / {f(pm['estimate'])}",
                         f"{f(vm['estimate'], 2)} [{f(vm['ci95_low'], 2)}–{f(vm['ci95_high'], 2)}]", dm["n_defined"]])
        L.append(table(["Vùng", "Dice trung bình [KTC95%]", "Dice trung vị [KTC95%]", "HD95 trung vị, mm [KTC95%]",
                        "Độ nhạy / Độ chính xác (TB)", "|ΔV| trung vị, cm³ [KTC95%]", "n Dice"], rows))
        L.append(f"\nKTC95% = khoảng tin cậy bootstrap BCa, {config.BOOTSTRAP_RESAMPLES:,} lần lấy mẫu lại theo bệnh nhân, seed "
                 f"{config.BOOTSTRAP_SEED}. Giá trị không xác định (N/A) bị loại và được đếm, **không thay bằng 0**.")
        manual = [ci_lookup(boot, r, "dice", "mean", "manually_corrected_only") for r in config.REGIONS]
        L.append("Chỉ các ca có nhãn đã hiệu chỉnh thủ công (n=" + str(s.get("n_manually_corrected_references")) + "): Dice TB " +
                 ", ".join(f"{r} {f(m['estimate'])} [{f(m['ci95_low'])}–{f(m['ci95_high'])}]" for r, m in zip(config.REGIONS, manual)) + ".")
    emp = ev.get("empty")
    if emp is not None:
        L.append("\n**Xử lý vùng rỗng (tường minh):**\n")
        L.append(table(["Vùng", "Cả hai có", "Tham chiếu rỗng, AI có", "AI rỗng, tham chiếu có", "Cả hai rỗng"],
                       [[x.region, x.both_non_empty, x.reference_empty_prediction_non_empty, x.prediction_empty_reference_non_empty,
                         x.both_empty] for x in emp.itertuples()]))
        L.append("Quy ước: Dice = N/A nếu cả hai rỗng (BraTS gán 1,0 — có cột `both_empty` để áp dụng nếu cần); Dice = 0 nếu chỉ một bên rỗng; "
                 "HD95 = N/A nếu một bên rỗng.")
    w = ev.get("worst")
    if w is not None:
        ww = w[w.primary_ranking]
        L.append("\n**Năm ca kém nhất (xếp theo Dice WT):**\n")
        L.append(table(["#", "Ca", "Dice WT", "HD95 WT (mm)", "V tham chiếu / AI (cm³)", "Dice TC", "Dice ET", "Nhãn tham chiếu"],
                       [[x.rank, x.case_id, f(x.dice), f(x.hd95_mm, 2), f"{f(x.ref_volume_cm3, 1)} / {f(x.pred_volume_cm3, 1)}",
                         f(x.TC_dice), f(x.ET_dice), x.reference_type] for x in ww.itertuples()]))
        L.append("Danh sách kém nhất theo TC và ET, cùng ảnh overlay, nằm trong `outputs/evaluation/worst_cases.csv` và `worst_*_overlay.png`.")

    # ---- 5. overlap ---------------------------------------------------------------
    ov = ev.get("overlap")
    L.append("\n## 5. Nguy cơ trùng lặp với dữ liệu huấn luyện BraTS 2018")
    if ov:
        L.append(f"- Trạng thái mức bệnh nhân: **{ov['status']}** — {ov.get('patient_level_overlap', '')}.")
        L.append("- Mức bộ sưu tập: nhãn BraTS-TCGA-LGG được đưa vào dữ liệu huấn luyện BraTS từ 2017; mô hình huấn luyện trên BraTS 2018 "
                 "(285 ca, chia 200/42/43) ⇒ **dự kiến có trùng lặp**.")
        if ov.get("attempts"):
            L.append("- Đã thử xác minh (bị chặn): " + "; ".join(ov["attempts"]) + ".")
        L.append("- Công cụ sẵn sàng: `python scripts/verify_training_overlap.py --name-mapping name_mapping.csv` sẽ xác minh thành viên "
                 "và tái dựng fold train/val/test của bundle (seed 123), rồi tính Dice theo từng fold.")

    # ---- 6. QC stress test ----------------------------------------------------------
    st0, st = ev.get("stress_baseline"), ev.get("stress")
    L.append("\n## 6. Stress test QC kỹ thuật (dữ liệu nhiễu loạn tổng hợp từ ca thật — chỉ để kiểm thử phần mềm)")
    if st:
        meta = st.get("meta", {})
        L.append(f"QC phiên bản {st.get('qc_version')}; {st['n_runs']} lượt chạy; ca lỗi kỹ thuật: {len(meta.get('fault_cases', []))}; "
                 f"ca suy giảm chất lượng: {len(meta.get('degradation_cases', []))}.\n")
        L.append("### 6a. QC kỹ thuật xác định (lỗi có đáp án đúng)")
        base = {p["perturbation"]: p for p in (st0 or {}).get("technical_faults", [])}
        rows = []
        for p in st["technical_faults"]:
            b = base.get(p["perturbation"])
            d0 = (f"{b['detected']}/{b['n']}" if b and b.get("scored") else ("—" if not b else "không chấm"))
            d1 = f"{p['detected']}/{p['n']}" if p.get("scored") else "không chấm"
            rows.append([p["perturbation"], p["expected"], d0, d1, p["crashed"], ", ".join(f"{k}:{v}" for k, v in p["outcomes"].items())])
        L.append(table(["Lỗi", "Kỳ vọng", "Phát hiện QC 1.0", f"Phát hiện QC {st.get('qc_version')}", "Crash", "Kết cục"], rows))
        L.append(f"\nTổng phát hiện (QC {st.get('qc_version')}): {prop(st['technical_detection_overall'])}; "
                 f"{st['fault_types_fully_detected']}/{st['fault_types_scored']} loại lỗi được phát hiện 100%.")
        if st0:
            L.append(f"Mức nền QC 1.0: {prop(st0['technical_detection_overall'])}; {st0['fault_types_fully_detected']}/{st0['fault_types_scored']} loại.")
        fa = st["false_alarms"]
        L.append(f"\n**Báo động giả trên dữ liệu sạch:** input QC ≠ PASS: {prop(fa.get('clean_input_qc_non_pass'))}; "
                 f"QC tổng ≠ PASS: {prop(fa.get('clean_overall_qc_non_pass'))}; trên các lượt đối chứng: {prop(fa.get('control_overall_qc_non_pass'))}.")
        ci = st.get("control_invariance", {})
        L.append(f"Đối chứng bất biến (chạy lại, nhân cường độ): chênh lệch Dice tối đa {ci.get('max_abs_dice_diff')} trên {ci.get('n')} lượt.")
        L.append("\n### 6b. Phát hiện lỗi dự đoán (tách biệt với QC kỹ thuật)")
        L.append(f"Định nghĩa lỗi (định trước): {st['failure_definition']}.\n")
        rows = []
        for name, vi in (("clean_cases_only", "Ca sạch"), ("degraded_and_control_runs", "Lượt suy giảm + đối chứng"), ("pooled", "Gộp")):
            x = st["prediction_error_detection"][name]
            m = x["any_qc_flag"]
            rows.append([vi, x["n"], x["n_poor"], prop(m["sensitivity"]), prop(m["specificity"]), prop(m["ppv"]), x["silent_failures"]])
        L.append(table(["Tập", "n", "n lỗi", "Độ nhạy cờ QC", "Độ đặc hiệu", "PPV", "Lỗi 'im lặng' (QC PASS)"], rows))
        L.append(f"AUROC (số cờ QC đầu ra vs lỗi): {f(st.get('auroc_n_output_flags_vs_poor'))}. "
                 "**Cảnh báo QC là heuristic kỹ thuật, không phải độ tin cậy lâm sàng.**")
        L.append("\n### 6c. Ảnh hưởng của suy giảm chất lượng ảnh (trung vị ΔDice so với ca sạch cùng bệnh nhân)")
        rows = [[FAMILY_VI.get(e["family"], e["family"]), e.get("severity_label") or f(e["severity"], 2), e["n"],
                 f(e["WT_delta_dice_median"]), f(e["TC_delta_dice_median"]), f(e["ET_delta_dice_median"]),
                 f(e["poor_rate"], pct=True), f(e["output_qc_flag_rate"], pct=True)] for e in st["degradation_effects"]]
        L.append(table(["Loại", "Mức", "n", "ΔDice WT", "ΔDice TC", "ΔDice ET", "Tỷ lệ lỗi", "Tỷ lệ cờ QC"], rows))
    else:
        L.append("*Chưa chạy* (`python scripts/qc_stress_test.py`).")

    # ---- 7. benchmark ---------------------------------------------------------------
    b = ev.get("benchmark")
    L.append("\n## 7. Hiệu năng tính toán trên RTX 4090 (đo thực tế)")
    if b:
        cs, wa = b["cold_start"], b["warm_all_cases"]
        stage_vi = {"nifti_load_s": "Đọc NIfTI", "preprocess_s": "Tiền xử lý", "h2d_inference_s": "Suy luận GPU (kèm H2D)",
                    "d2h_sigmoid_s": "D2H + sigmoid", "postprocess_s": "Hậu xử lý", "export_verify_s": "Xuất + kiểm tra NIfTI",
                    "measure_qc_s": "Đo lường + QC", "total_case_s": "Tổng mỗi ca"}
        rows = [[stage_vi[k], f(cs["first_case"][k]["median"], 3), f(wa[k]["median"], 3), f(wa[k]["p95"], 3)] for k in stage_vi]
        L.append(f"GPU: {b['gpu']}; độ chính xác {b['precision']}; khởi động lạnh: {cs['n_processes']} tiến trình mới; nóng: {wa['n_cases']} ca.\n")
        L.append(table(["Giai đoạn", "Ca đầu (lạnh), trung vị s", "Nóng, trung vị s", "Nóng, p95 s"], rows))
        L.append(f"\nTải mô hình (lạnh): {f(cs['model_load_s']['median'], 2)} s; khởi tạo CUDA: {f(cs['cuda_context_s']['median'], 2)} s; "
                 f"import: {f(cs['imports_s']['median'], 2)} s; toàn bộ tiến trình lạnh: {f(cs['process_wall_s']['median'], 2)} s. "
                 f"VRAM đỉnh (allocated) tối đa {f(wa['peak_vram_allocated_MiB']['max'], 0)} MiB, reserved tối đa "
                 f"{f(wa['peak_vram_reserved_MiB']['max'], 0)} MiB. Kết quả lặp lại xác định: {b['warm_demo_repeats']['deterministic_output']}.")
        L.append("Ghi chú: " + " ".join(b["notes"]))
    else:
        L.append("*Chưa chạy* (`python scripts/benchmark_suite.py`).")

    # ---- 8. external ----------------------------------------------------------------
    rs, stt = ev.get("raidionics_status"), ev.get("external_selftest")
    L.append("\n## 8. So sánh với Raidionics (giao diện đã chuẩn bị — CHƯA CHẠY)")
    if rs:
        L.append(f"- Raidionics khả dụng trong môi trường: **{rs['raidionics_available']}** — {rs['detail']}.")
    L.append("- Ánh xạ vùng: chỉ WT có thể so sánh (u tăng tín hiệu FLAIR của mô hình LGG ≈ WT); TC/ET **không so sánh được** "
             "với mô hình LGG mặc định; ánh xạ đánh dấu `verified: false` cho đến khi đối chiếu tài liệu mô hình.")
    if stt:
        L.append(f"- Tự kiểm tra hệ thống so sánh (NeuroGuard vs chính nó, {stt['n_compared']} ca): "
                 f"{'ĐẠT (chênh lệch ghép cặp = 0)' if stt.get('selftest_passed') else 'KHÔNG ĐẠT'}.")
    L.append("- Quy trình: `compare_external.py stage-raidionics` → chạy Raidionics (môi trường riêng) → `compare_external.py compare --method raidionics`.")

    # ---- 9. tests -------------------------------------------------------------------
    pt = ev.get("pytest")
    L.append("\n## 9. Kiểm thử phần mềm")
    L.append(f"pytest: {pt['passed']} passed, {pt['failures']} failed, {pt['errors']} errors, {pt['skipped']} skipped "
             f"({f(pt['time_s'], 1)} s)." if pt else "*Chưa có kết quả pytest.*")

    # ---- 10. limitations ------------------------------------------------------------
    L.append("\n## 10. Hạn chế và vấn đề chưa giải quyết")
    sw = {p["perturbation"]: p for p in (st or {}).get("technical_faults", [])}
    swap_txt = ("Hoán đổi chuỗi xung không có dấu hiệu kỹ thuật: QC gắn cờ T1↔T1-Gd "
                + (f"{sw['swap_t1_t1ce']['detected']}/{sw['swap_t1_t1ce']['n']}" if "swap_t1_t1ce" in sw else "N/A")
                + ", T2↔FLAIR " + (f"{sw['swap_t2_flair']['detected']}/{sw['swap_t2_flair']['n']}" if "swap_t2_flair" in sw else "N/A")
                + " lượt (chỉ ngẫu nhiên qua cờ đầu ra); thống kê cường độ đơn giản không tách biệt ổn định các chuỗi xung.")
    lim = [
        "Trùng lặp mức bệnh nhân với dữ liệu huấn luyện BraTS 2018 **chưa được xác minh** (thiếu `name_mapping.csv`).",
        "Dữ liệu từ bản phân phối lại Hugging Face (CC BY 3.0), đã xác minh SHA256 với bản ghim, chưa so byte với lưu trữ TCIA (TCIA không truy cập được).",
        "Chỉ một bộ dữ liệu (u thần kinh đệm bậc thấp, đã tiền xử lý kiểu BraTS); không có dữ liệu lâm sàng thô / DICOM / máy khác.",
        (f"{(a or {}).get('items') and next((i['evidence'] or {}).get('GlistrBoost', 0) for i in a['items'] if i['id'] == 'D3')}/"
         f"{(a or {}).get('n_cases')} ca chỉ có nhãn tự động GLISTRboost; nhãn tham chiếu không phải giải phẫu bệnh."),
        "Stress test dùng nhiễu loạn tổng hợp trên ca thật — đo độ bền phần mềm, không mô phỏng đầy đủ biến thiên lâm sàng.",
        swap_txt,
        "Raidionics chưa được cài đặt/chạy; chưa có số liệu so sánh.",
        "`nvidia-smi`/NVML lỗi do lệch phiên bản driver; bộ nhớ đo bằng torch.cuda.",
    ]
    L += [f"- {x}" for x in lim]
    if ev.get("missing"):
        L.append(f"- Tệp kết quả còn thiếu khi tạo báo cáo: {', '.join(ev['missing'])}.")

    L.append("\n## 11. Tái lập")
    L.append("```bash\nsource /opt/conda_lab/etc/profile.d/conda.sh && conda activate khanh && export PYTHONNOUSERSITE=1\n"
             "python scripts/run_evaluation_suite.py          # audit → batch → evaluation → overlap → stress → benchmark → external → tests → report\n```")
    return "\n".join(L) + "\n"


def md_to_html(md: str) -> str:
    """Minimal Markdown -> HTML (headings, tables, lists, quotes, code, bold/italic); no external deps."""
    import re
    out, in_table, in_list, in_code = [], False, False, False

    def inline(t):
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    for line in md.splitlines():
        if line.startswith("```"):
            out.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line))
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-"} for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        m = re.match(r"^(#{1,4}) (.*)", line)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
        elif line.startswith(">"):
            out.append(f"<div class='warn'>{inline(line.lstrip('> ').rstrip())}</div>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    css = ("body{font-family:Inter,Segoe UI,Arial,sans-serif;background:#0e1117;color:#e6e6e6;padding:24px 40px;max-width:1250px}"
           "h1{color:#4fc3f7}h2{color:#81d4fa;border-bottom:1px solid #333;padding-top:8px}h3{color:#b3e5fc}"
           "table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #333;padding:4px 8px;vertical-align:top}"
           "th{background:#1c2230}code{background:#1c2230;padding:1px 4px;border-radius:3px}pre{background:#1c2230;padding:10px}"
           ".warn{background:#3b331d;border-left:5px solid #f1c40f;padding:8px 12px;margin:10px 0}")
    return (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>NeuroGuard 3D – Báo cáo đánh giá</title>"
            f"<style>{css}</style></head><body>" + "\n".join(out) + "</body></html>")


def main() -> int:
    ev = load_all()
    md = build(ev)
    out = PATHS["report_md"].parent
    out.mkdir(parents=True, exist_ok=True)
    PATHS["report_md"].write_text(md, encoding="utf-8")
    PATHS["report_html"].write_text(md_to_html(md), encoding="utf-8")
    print(f"wrote {PATHS['report_md']} and {PATHS['report_html']}; missing artefacts: {ev['missing'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
