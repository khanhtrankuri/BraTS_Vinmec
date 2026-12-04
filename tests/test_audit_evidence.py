"""Pipeline audit on real data (subset) and evidence-level honesty rules."""
from neuroguard import config
from neuroguard.audit import audit_affines, audit_discovery, audit_labels, audit_modality_order
from neuroguard.evidence import evidence_levels


def test_audit_core_items_pass(real_case):
    items, cases = audit_discovery(config.DATASET_DIR)
    assert items[0]["status"] == "PASS"
    sub = [c for c in cases if c.case_id == real_case.case_id]
    order = {i["id"]: i for i in audit_modality_order(sub, config.MODEL_BUNDLE_DIR)}
    assert order["B1"]["status"] == "PASS" and order["B3"]["status"] == "PASS"
    aff = {i["id"]: i for i in audit_affines(sub, config.CASES_OUTPUT_DIR)}
    assert aff["C1"]["status"] == "PASS" and aff["C2"]["status"] == "PASS" and aff["C6"]["status"] == "PASS"
    lab = {i["id"]: i for i in audit_labels(sub)}
    assert lab["D1"]["status"] == "PASS" and lab["D2"]["status"] == "PASS"


def test_evidence_levels_never_overclaim():
    lv = {x["level"]: x for x in evidence_levels({})}
    assert lv["external_generalization"]["status"] == "NO EVIDENCE"
    assert lv["clinical_validation"]["status"] == "NOT PERFORMED"
    assert lv["technical_feasibility"]["status"] == "INCOMPLETE"  # nothing on disk -> not demonstrated
    assert lv["retrospective_performance"]["status"] == "NOT MEASURED"
