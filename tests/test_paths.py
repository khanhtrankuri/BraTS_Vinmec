"""Portable paths: outputs and manifests store project-relative paths, never absolute machine paths."""
import json
from pathlib import Path

import pytest

from neuroguard import config
from neuroguard.pipeline import write_json
from tests.conftest import ROOT

ABS_ROOT = str(config.PROJECT_ROOT.resolve())


def test_relpath_resolve_roundtrip():
    p = config.PROJECT_ROOT / "outputs" / "cases" / "X" / "a.nii.gz"
    assert config.relpath(p) == "outputs/cases/X/a.nii.gz"
    assert config.resolve("outputs/cases/X/a.nii.gz") == p
    assert config.relpath(config.PROJECT_ROOT) == "."
    assert config.relpath("/usr/lib/x") == "/usr/lib/x"          # outside the project: unchanged
    assert config.resolve("/usr/lib/x") == Path("/usr/lib/x")


def test_relativize_text():
    s = f"Case A -> {ABS_ROOT}/outputs/cases/A; root {ABS_ROOT}"
    assert config.relativize_text(s) == "Case A -> outputs/cases/A; root ."
    assert config.relativize_text("no paths here") == "no paths here"


def test_write_json_relativizes(tmp_path):
    out = tmp_path / "x.json"
    write_json(out, {"p": config.PROJECT_ROOT / "data" / "x.nii.gz", "s": f"{ABS_ROOT}/outputs/y", "n": [f"err in {ABS_ROOT}/scripts/z.py"]})
    d = json.loads(out.read_text())
    assert d == {"p": "data/x.nii.gz", "s": "outputs/y", "n": ["err in scripts/z.py"]}


@pytest.mark.parametrize("pattern", ["outputs/brats_africa_eval/predictions/*/*.json", "outputs/cases/*/*.json",
                                     "outputs/cases/*/inference_log.txt", "outputs/goat_finetune/manifests/*.csv",
                                     "data/manifests/*.json", "outputs/evaluation/*.csv"])
def test_generated_outputs_have_no_absolute_project_paths(pattern):
    files = sorted(ROOT.glob(pattern))
    if not files:
        pytest.skip(f"no files for {pattern}")
    offenders = [str(f.relative_to(ROOT)) for f in files if ABS_ROOT in f.read_text(errors="ignore")]
    assert not offenders, offenders[:5]


def test_stored_relative_paths_resolve_from_any_cwd(tmp_path, monkeypatch):
    man = ROOT / "outputs" / "goat_finetune" / "manifests" / "goat_manifest.csv"
    if not man.exists():
        pytest.skip("GoAT manifest not available")
    import pandas as pd
    monkeypatch.chdir(tmp_path)                                    # simulate running from another directory
    row = pd.read_csv(man).iloc[0]
    assert not Path(row.case_dir).is_absolute()
    assert config.resolve(row.case_dir).is_dir()
