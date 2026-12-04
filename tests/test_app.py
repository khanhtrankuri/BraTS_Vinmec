"""Headless Streamlit app test (streamlit.testing.AppTest) - every section must render without exceptions."""
import pytest
import torch
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT

SECTIONS = ["A. MRI Viewer", "B. AI Inference", "C. 3D Tumor", "D. Measurements", "E. Quality Control", "F. Export"]


@pytest.fixture(scope="module")
def app(real_case):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("section", SECTIONS)
def test_sections_render(app, section):
    app.sidebar.radio(key="section").set_value(section).run()
    assert not app.exception, f"{section}: {app.exception}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_run_inference_button_force(app):
    app.sidebar.radio(key="section").set_value("B. AI Inference").run()
    cb = [c for c in app.checkbox if "Force" in c.label][0]
    cb.check().run()
    btn = [b for b in app.button if "Run AI Segmentation" in b.label][0]
    assert not btn.disabled
    btn.click().run()
    assert not app.exception, app.exception
    assert any("GPU inference" in m.label for m in app.metric)


def test_research_sections_removed(app):
    """Clinician UI: research/engineering pages (dataset dashboard, case geometry, reference evaluation,
    evaluation-suite and BraTS-Africa dashboards) are not part of the app."""
    options = app.sidebar.radio(key="section").options
    assert list(options) == SECTIONS
