"""End-to-end test on a REAL case with the REAL pretrained checkpoint on GPU (skipped otherwise)."""
import nibabel as nib
import numpy as np
import pytest
import torch

from neuroguard import config
from neuroguard.inference import InferenceSettings
from neuroguard.model import load_model
from neuroguard.pipeline import SEG_NAME, load_case_result, run_case

EXPECTED_FILES = ["segmentation_pred.nii.gz", "inference_metrics.json", "preprocessing_metadata.json", "model_provenance.json",
                  "inference_log.txt", "measurements.json", "measurements.csv", "qc.json", "evaluation.json", "evaluation.csv",
                  "run_manifest.json", "report.html", "overlay_triplanar.png", "segmentation_mesh.stl"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for the integration test")
def test_end_to_end_real_case(real_case, bundle_dir, tmp_path):
    model = load_model(bundle_dir, device="cuda:0")
    rec = run_case(real_case, model, tmp_path / real_case.case_id, settings=InferenceSettings.from_bundle(bundle_dir))
    out = tmp_path / real_case.case_id
    for f in EXPECTED_FILES:
        assert (out / f).exists(), f"missing output {f}"
    m = rec["inference_metrics"]
    assert m["ai_inference_performed"] and m["device"].startswith("cuda") and m["inference_time_s"] > 0
    assert m["input_shape_bcxyz"] == [1, 4, 240, 240, 155] and m["output_shape"] == [240, 240, 155]
    assert m["peak_vram_bytes"] and m["peak_vram_bytes"] > 0
    img = nib.load(str(out / SEG_NAME))
    src = nib.load(str(real_case.modalities["t1ce"]))
    np.testing.assert_allclose(img.affine, src.affine)
    labels = set(np.unique(np.asanyarray(img.dataobj)).tolist())
    assert labels <= set(config.VALID_LABEL_VALUES) and 0 in labels and len(labels) > 1
    wt = rec["measurements"]["regions"]["WT"]["volume_cm3"]
    assert 1 < wt < 400
    assert rec["qc"]["overall_status"] in ("PASS", "REVIEW")
    ev = rec["evaluation"]
    assert ev["performed"] and ev["metrics"]["WT"]["dice"] > 0.7  # sanity bound, not a benchmark claim
    assert "unverified" in ev["independence_status"]
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Research-use prototype" in html and real_case.case_id in html
    again = load_case_result(out)
    assert again is not None and again["inference_metrics"]["case_id"] == real_case.case_id
