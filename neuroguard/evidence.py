"""Load every evaluation-suite artefact from disk (shared by the Vietnamese report and the dashboard).

Every number shown in the report or the dashboard comes from these files. Nothing is
typed in by hand. A missing artefact shows up as ``None`` together with its expected path.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from . import config
from .quality_control import QC_VERSION

S = config.SUITE_OUTPUT_DIR
E = config.EVAL_OUTPUT_DIR
STRESS_BASELINE_TAG = "qc-v1.0-faults"
STRESS_FINAL_TAG = f"qc-v{QC_VERSION}"

PATHS = {
    "audit": S / "audit" / "audit.json",
    "batch_log": config.OUTPUT_DIR / "batch_inference_log.csv",
    "summary": E / "summary_metrics.json",
    "per_case": E / "per_case_metrics.csv",
    "bootstrap": E / "bootstrap_ci.csv",
    "worst": E / "worst_cases.csv",
    "empty": E / "empty_region_accounting.csv",
    "eval_manifest": E / "evaluation_manifest.csv",
    "overlap": S / "overlap" / "overlap_status.json",
    "stress_baseline": S / "stress" / STRESS_BASELINE_TAG / "stress_summary.json",
    "stress_baseline_runs": S / "stress" / STRESS_BASELINE_TAG / "stress_runs.csv",
    "stress": S / "stress" / STRESS_FINAL_TAG / "stress_summary.json",
    "stress_runs": S / "stress" / STRESS_FINAL_TAG / "stress_runs.csv",
    "stress_clean": S / "stress" / STRESS_FINAL_TAG / "clean_baseline.csv",
    "benchmark": S / "benchmark" / "benchmark_summary_amp.json",
    "benchmark_warm": S / "benchmark" / "warm_stage_timings_amp.csv",
    "raidionics_status": S / "external" / "raidionics" / "status.json",
    "external_selftest": S / "external" / "selftest" / "comparison_summary.json",
    "pytest": S / "tests" / "pytest_junit.xml",
    "report_md": S / "report" / "BAO_CAO_DANH_GIA_VI.md",
    "report_html": S / "report" / "BAO_CAO_DANH_GIA_VI.html",
}


def _json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _csv(p: Path):
    return pd.read_csv(p) if p.exists() else None


def pytest_counts(p: Path) -> dict | None:
    if not p.exists():
        return None
    root = ET.parse(p).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    c = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    c["passed"] = c["tests"] - c["failures"] - c["errors"] - c["skipped"]
    c["time_s"] = sum(float(s.get("time", 0)) for s in suites)
    c["timestamp"] = suites[0].get("timestamp") if suites else None
    return c


def load_all() -> dict:
    ev = {}
    for k, p in PATHS.items():
        if p.suffix == ".json":
            ev[k] = _json(p)
        elif p.suffix == ".csv":
            ev[k] = _csv(p)
    ev["pytest"] = pytest_counts(PATHS["pytest"])
    ev["paths"] = {k: str(v) for k, v in PATHS.items()}
    ev["missing"] = [k for k, p in PATHS.items() if not p.exists() and not k.startswith("report")]
    return ev


def ci_lookup(boot: pd.DataFrame | None, region: str, metric: str, stat: str = "mean", subset: str = "all_references") -> dict | None:
    if boot is None:
        return None
    r = boot[(boot.subset == subset) & (boot.region == region) & (boot.metric == metric) & (boot.stat == stat)]
    return None if r.empty else r.iloc[0].to_dict()


def evidence_levels(ev: dict) -> list[dict]:
    """The four evidence levels and their status, derived only from artefacts on disk."""
    bl = ev.get("batch_log")
    n_ok = int((bl["status"] == "ok").sum()) if bl is not None else 0
    n_all = int(len(bl)) if bl is not None else 0
    audit = ev.get("audit") or {}
    summ = ev.get("summary") or {}
    ov = ev.get("overlap") or {}
    pt = ev.get("pytest") or {}
    tech_ok = bool(n_all and n_ok == n_all and audit.get("counts", {}).get("FAIL", 1) == 0 and pt and pt.get("failures", 1) == 0
                   and pt.get("errors", 1) == 0)
    return [
        {"level": "technical_feasibility", "vi": "Khả thi kỹ thuật", "en": "Technical feasibility",
         "status": "DEMONSTRATED" if tech_ok else "INCOMPLETE",
         "vi_status": "ĐÃ CHỨNG MINH trên máy này" if tech_ok else "CHƯA ĐẦY ĐỦ",
         "evidence": f"{n_ok}/{n_all} ca suy luận GPU thành công; audit {audit.get('counts')}; pytest {pt.get('passed')}/{pt.get('tests')} passed"},
        {"level": "retrospective_performance", "vi": "Hiệu năng phân đoạn hồi cứu", "en": "Retrospective segmentation performance",
         "status": "MEASURED (independence unverified)" if summ else "NOT MEASURED",
         "vi_status": "ĐÃ ĐO — chưa xác minh tính độc lập" if summ else "CHƯA ĐO",
         "evidence": f"{summ.get('n_cases_evaluated')} ca so với nhãn tham chiếu; overlap: {ov.get('status', 'UNVERIFIED')}"},
        {"level": "external_generalization", "vi": "Khả năng tổng quát hoá ngoài (external)", "en": "External generalization",
         "status": "NO EVIDENCE", "vi_status": "CHƯA CÓ BẰNG CHỨNG",
         "evidence": "Không có tập kiểm định độc lập (khác cơ sở, khác máy, đã xác minh không trùng dữ liệu huấn luyện)."},
        {"level": "clinical_validation", "vi": "Kiểm định lâm sàng", "en": "Clinical validation",
         "status": "NOT PERFORMED", "vi_status": "CHƯA THỰC HIỆN",
         "evidence": "Không có nghiên cứu lâm sàng, không đánh giá tác động lên quyết định điều trị, không phê duyệt pháp lý."},
    ]
