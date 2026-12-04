"""Interfaces for comparing NeuroGuard with external segmentation methods (e.g. Raidionics) on the same cases.

The design has three stages, and only the import/compare stage depends on this repository:

1. **stage**: export the exact NeuroGuard input files of each case into the layout the
   external tool expects, plus that tool's configuration (``ExternalMethod.stage``).
2. **run**: execute the external tool. This happens outside this code base: its own
   environment, models and licence. ``ExternalMethod.run`` only builds and optionally
   launches the documented command.
3. **import + compare**: read the external predictions, map the external labels onto
   NeuroGuard regions using an explicit ``RegionMapping``, verify geometry against the
   original image grid, then score *only the compatible regions* against the same
   reference masks with the same metric code. Paired differences are computed on the
   same patients.

Regions are compared only when the external label definition is declared compatible.
A FLAIR-hyperintensity "tumour" label from an LGG model is compatible with WT
(labels 1, 2, 4). It is NOT compatible with TC or ET. Incompatible regions are
reported as "not comparable", never as 0.
"""
from __future__ import annotations

import configparser
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from . import config
from .data_loader import CaseFiles
from .dataset_validation import geometry_compatible
from .evaluation import region_metrics
from .measurements import voxel_spacing, voxel_volume_mm3
from .postprocessing import labels_to_regions
from .stats import paired_bootstrap_diff


@dataclass
class RegionMapping:
    """How external label values map onto NeuroGuard regions.

    ``regions``: NeuroGuard region -> list of external label values whose union forms that region.
    Regions absent from ``regions`` are not comparable.
    """
    method: str
    regions: dict[str, list[int]]
    rationale: dict[str, str] = field(default_factory=dict)
    not_comparable: dict[str, str] = field(default_factory=dict)
    verified: bool = False   # True only after the mapping was checked against the tool's documentation/output

    @classmethod
    def from_json(cls, path: Path) -> "RegionMapping":
        return cls(**json.loads(Path(path).read_text()))

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


# Default mapping for Raidionics preoperative glioma models. UNVERIFIED until checked against the
# installed model's own label description (Raidionics model folders ship a pipeline/config describing outputs).
RAIDIONICS_DEFAULT_MAPPING = RegionMapping(
    method="raidionics",
    regions={"WT": [1]},
    rationale={"WT": "Raidionics lower-grade-glioma model segments the FLAIR-hyperintense tumour extent; "
                     "closest NeuroGuard equivalent is WT = labels {1,2,4}."},
    not_comparable={"TC": "No tumour-core output for LGG in the default model; HGG/GBM models segment the T1-Gd tumour "
                          "(enhancing + necrotic) which approximates TC, but this must be verified per model before use.",
                    "ET": "No separate enhancing-tumour label in the default preoperative glioma output."},
    verified=False,
)


class ExternalMethod:
    name = "external"

    def available(self) -> tuple[bool, str]:
        return False, "not implemented"

    def stage(self, cases: list[CaseFiles], root: Path) -> list[dict]:
        raise NotImplementedError

    def command(self, root: Path) -> list[list[str]]:
        raise NotImplementedError

    def prediction_path(self, case_id: str, root: Path) -> Path | None:
        raise NotImplementedError


class RaidionicsAdapter(ExternalMethod):
    """Raidionics RADS (https://github.com/dbouget/raidionics_rads_lib, BSD-2-Clause).

    Stages one patient folder per case with the original NeuroGuard input files, symlinked so
    nothing is copied or modified. It also writes a per-case ``main_config.ini`` that follows the
    upstream ``blank_main_config.ini``, stored in ``configs/raidionics/``. BraTS data are already
    skull-stripped and co-registered, so ``use_stripped_data`` and ``use_registered_data`` are
    set to true. The file naming the Raidionics pipeline expects inside the patient folder (e.g.
    T0/ sub-folders, sequence suffixes) must be checked against the installed version before a
    real run. ``verify_layout`` reports what was staged.
    """
    name = "raidionics"
    CLI = "raidionicsrads"
    SEQUENCE_NAMES = {"t1ce": "T1-Gd", "flair": "FLAIR", "t1": "T1", "t2": "T2"}

    def __init__(self, model_folder: Path | None = None, pipeline_filename: Path | None = None, gpu_id: str = "0",
                 sequences: tuple[str, ...] = ("flair", "t1ce")):
        self.model_folder = model_folder
        self.pipeline_filename = pipeline_filename
        self.gpu_id = gpu_id
        self.sequences = sequences

    def available(self) -> tuple[bool, str]:
        exe = shutil.which(self.CLI)
        try:
            import raidionicsrads  # noqa: F401
            mod = True
        except Exception:
            mod = False
        if exe or mod:
            return True, f"found ({exe or 'python module'})"
        return False, ("raidionicsrads not installed in this environment (pip install raidionicsrads; it pulls ANTsPy and "
                       "ONNX runtime, so a separate environment is recommended) and model folder not downloaded")

    def stage(self, cases: list[CaseFiles], root: Path) -> list[dict]:
        root = Path(root)
        rows = []
        for c in cases:
            pdir = root / "inputs" / c.case_id / "T0"
            pdir.mkdir(parents=True, exist_ok=True)
            staged = {}
            for m in self.sequences:
                src = c.modalities[m]
                dst = pdir / f"{c.case_id}_{self.SEQUENCE_NAMES[m]}.nii.gz"
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(os.path.relpath(Path(src).resolve(), dst.parent.resolve()), dst)  # relative link: folder stays movable
                staged[m] = config.relpath(dst)
            outdir = root / "outputs" / c.case_id
            outdir.mkdir(parents=True, exist_ok=True)
            cfg = configparser.ConfigParser()
            cfg["Default"] = {"task": "neuro_diagnosis", "trace": "false", "caller": ""}
            cfg["System"] = {"gpu_id": self.gpu_id, "input_folder": config.relpath(pdir.parent), "output_folder": config.relpath(outdir),
                             "model_folder": str(self.model_folder or ""), "pipeline_filename": str(self.pipeline_filename or "")}
            cfg["Runtime"] = {"reconstruction_method": "thresholding", "reconstruction_order": "resample_first",
                              "use_stripped_data": "true", "use_registered_data": "true"}
            cfg_path = root / "configs" / f"{c.case_id}_main_config.ini"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cfg_path, "w") as f:
                cfg.write(f)
            rows.append({"case_id": c.case_id, "config": config.relpath(cfg_path), "output_folder": config.relpath(outdir), **staged})
        pd.DataFrame(rows).to_csv(root / "staging_manifest.csv", index=False)
        return rows

    def command(self, root: Path) -> list[list[str]]:
        return [[self.CLI, "-c", config.relpath(p), "-v", "info"] for p in sorted((Path(root) / "configs").glob("*_main_config.ini"))]

    def run(self, root: Path, execute: bool = False) -> list[dict]:
        ok, msg = self.available()
        res = []
        for cmd in self.command(root):
            if not execute or not ok:
                res.append({"command": " ".join(cmd), "executed": False, "reason": msg if not ok else "dry run"})
                continue
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=config.PROJECT_ROOT)  # relative paths resolve from the project root
            res.append({"command": " ".join(cmd), "executed": True, "returncode": p.returncode, "stderr_tail": p.stderr[-500:]})
        return res

    def prediction_path(self, case_id: str, root: Path) -> Path | None:
        outdir = Path(root) / "outputs" / case_id
        cands = sorted(p for p in outdir.rglob("*.nii*") if "tumor" in p.name.lower() or "tumour" in p.name.lower())
        return cands[0] if cands else None


class FolderPredictions(ExternalMethod):
    """Generic importer: ``<root>/<case_id>/*<pattern>*.nii[.gz]`` (one label map per case)."""

    def __init__(self, name: str, pattern: str = ""):
        self.name = name
        self.pattern = pattern

    def available(self) -> tuple[bool, str]:
        return True, "folder importer"

    def prediction_path(self, case_id: str, root: Path) -> Path | None:
        d = Path(root) / case_id
        if not d.exists():
            return None
        cands = sorted(p for p in d.glob("*.nii*") if self.pattern in p.name)
        return cands[0] if cands else None


def import_external_regions(pred_path: Path, mapping: RegionMapping, ref_shape, ref_affine) -> tuple[dict | None, str]:
    """Load an external label map and convert it to NeuroGuard region masks (compatible regions only)."""
    img = nib.load(str(pred_path))
    ok, msg = geometry_compatible(ref_shape, ref_affine, img.shape, img.affine)
    if not ok:
        return None, f"geometry incompatible with the NeuroGuard input grid: {msg} (resample in the external tool's output space first)"
    lab = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
    return {r: np.isin(lab, vals) for r, vals in mapping.regions.items()}, "ok"


def compare_methods(cases: list[CaseFiles], method: ExternalMethod, root: Path, mapping: RegionMapping,
                    ng_pred_dir: Path = config.CASES_OUTPUT_DIR) -> tuple[pd.DataFrame, dict]:
    """Score NeuroGuard and the external method on the same cases/reference; paired differences."""
    from .data_loader import load_label
    rows = []
    for c in cases:
        lp, lt = c.preferred_label()
        ng = Path(ng_pred_dir) / c.case_id / "segmentation_pred.nii.gz"
        ext = method.prediction_path(c.case_id, root)
        row = {"case_id": c.case_id, "reference_type": lt, "external_prediction": config.relpath(ext) if ext else ""}
        if lp is None or not ng.exists() or ext is None:
            row["status"] = "missing " + ", ".join(n for n, x in (("reference", lp), ("neuroguard", ng.exists() or None), ("external", ext)) if not x)
            rows.append(row)
            continue
        ref_img = nib.load(str(c.modalities["t1ce"]))
        ref = labels_to_regions(load_label(lp).data)
        ngr = labels_to_regions(load_label(ng).data)
        exr, msg = import_external_regions(ext, mapping, ref_img.shape, ref_img.affine)
        if exr is None:
            row["status"] = msg
            rows.append(row)
            continue
        sp, vv = voxel_spacing(ref_img.affine), voxel_volume_mm3(ref_img.affine)
        for r in config.REGIONS:
            if r not in exr:
                row[f"{r}_comparable"] = False
                continue
            row[f"{r}_comparable"] = True
            a, b = region_metrics(ngr[r], ref[r], sp, vv), region_metrics(exr[r], ref[r], sp, vv)
            for k in ("dice", "hd95_mm", "abs_volume_error_cm3"):
                row[f"{r}_{k}_neuroguard"], row[f"{r}_{k}_{method.name}"] = a[k], b[k]
        row["status"] = "compared"
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = {"method": method.name, "mapping": asdict(mapping), "n_cases": len(cases),
               "n_compared": int((df["status"] == "compared").sum()) if len(df) else 0, "regions": {}}
    for r in config.REGIONS:
        if r not in mapping.regions:
            summary["regions"][r] = {"comparable": False, "reason": mapping.not_comparable.get(r, "no mapped label")}
            continue
        reg = {"comparable": True}
        for k in ("dice", "hd95_mm", "abs_volume_error_cm3"):
            ca, cb = f"{r}_{k}_neuroguard", f"{r}_{k}_{method.name}"
            if ca not in df.columns or cb not in df.columns:
                reg[k] = None
                continue
            a, b = pd.to_numeric(df[ca], errors="coerce"), pd.to_numeric(df[cb], errors="coerce")
            if a.isna().all() or b.isna().all():
                reg[k] = None
                continue
            reg[k] = {"neuroguard_mean": float(np.nanmean(a)), f"{method.name}_mean": float(np.nanmean(b)),
                      "paired_mean_difference_neuroguard_minus_external": paired_bootstrap_diff(a, b, "mean")}
        summary["regions"][r] = reg
    summary["caveats"] = [
        "Region definitions differ between tools; only regions declared compatible in the mapping are compared.",
        f"Mapping verified against the external tool's documentation: {mapping.verified}.",
        "External tools may apply their own preprocessing/resampling; predictions must be on the original image grid.",
        "Same reference masks and same metric code are used for both methods; differences are paired by patient.",
    ]
    return df, summary
