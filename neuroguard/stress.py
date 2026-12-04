"""Technical QC stress test: controlled faults and image degradations applied to copies of real cases.

Nothing here touches the source dataset. Each run builds a scratch case directory where
unchanged files are symlinks to the originals and perturbed files are newly written
copies. The scratch directory is then passed through the production code path:

    validate_case -> input_checks -> (if not INVALID) preprocess -> GPU inference ->
    postprocess -> NIfTI export + reload check -> measurements -> output_checks

Segmentation quality is always scored against the **original, unmodified** reference
mask. The exception is mask faults, where handling of the malformed mask is itself
the thing under test.

Perturbation kinds:

* ``technical_fault`` — a deterministic input defect with a known correct QC answer
  (``expected`` = FAIL, or REVIEW).
* ``mask_fault`` — a malformed reference mask; the expected answer is that the reference
  is excluded from evaluation (or accepted with a warning).
* ``degradation`` — image-quality degradation at graded severity. There is no
  "correct" QC answer here; it is used to measure the effect on Dice and whether the
  output QC flags prediction errors.
* ``control`` — perturbations that should change nothing (clean re-run, global
  intensity scaling under z-score normalisation). Used for false-alarm rates.

All perturbed images are synthetic modifications of real patient data used only for
software testing. They are never presented as patient data.
"""
from __future__ import annotations

import gzip
import os
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np
from scipy import ndimage

from . import config
from .data_loader import CaseFiles, case_from_dir, load_case_images, load_label
from .dataset_validation import validate_case
from .evaluation import evaluate_segmentation
from .inference import InferenceSettings, run_inference
from .measurements import measure_segmentation
from .postprocessing import binarize, channels_to_labels, nested_consistency, save_segmentation, verify_exported_segmentation
from .preprocessing import build_model_input
from .quality_control import QC_VERSION, input_checks, output_checks, overall_status

MODS = config.MODALITIES


@dataclass
class Perturbation:
    id: str
    kind: str                 # technical_fault | mask_fault | degradation | control
    family: str               # grouping for reporting (e.g. "noise")
    description: str
    expected: str             # FAIL | REVIEW | EXCLUDE_REFERENCE | WARN_REFERENCE | NONE
    severity: float | None
    apply: Callable           # apply(ctx) -> None ; ctx is a PerturbContext
    severity_label: str = ""


@dataclass
class PerturbContext:
    case: CaseFiles
    workdir: Path
    rng: np.random.Generator
    files: dict = field(default_factory=dict)    # key ("t1ce", ..., "label") -> destination Path
    _cache: dict = field(default_factory=dict)

    # -- source access -------------------------------------------------------------
    def src(self, key: str) -> Path:
        if key == "label":
            return self.case.preferred_label()[0]
        return self.case.modalities[key]

    def img(self, key: str) -> nib.Nifti1Image:
        if key not in self._cache:
            self._cache[key] = nib.load(str(self.src(key)))
        return self._cache[key]

    def data(self, key: str) -> np.ndarray:
        return np.asarray(self.img(key).get_fdata(dtype=np.float32))

    # -- destination writers --------------------------------------------------------
    def dest(self, key: str, ext: str = ".nii") -> Path:
        name = self.src(key).name
        base = name[:-7] if name.endswith(".nii.gz") else name[:-4]
        return self.workdir / (base + ext)

    def write(self, key: str, data: np.ndarray, affine: np.ndarray | None = None, dtype=np.float32,
              zooms: tuple | None = None) -> Path:
        src = self.img(key)
        hdr = src.header.copy()
        hdr.set_data_dtype(dtype)
        if affine is None:
            img = nib.Nifti1Image(np.asarray(data, dtype=dtype), src.affine, hdr)
        else:
            # build without an affine so nibabel does not try to decompose a singular/NaN matrix
            img = nib.Nifti1Image(np.asarray(data, dtype=dtype), None, hdr)
            img.header.set_sform(affine, code=int(src.header["sform_code"]) or 2)
            try:
                img.header.set_qform(affine, code=int(src.header["qform_code"]) or 1)
            except Exception:  # non-orthogonal / singular / non-finite: keep only the sform
                img.header.set_qform(None, code=0)
            img.update_header()
        if zooms is not None:
            img.header.set_zooms(zooms)
        p = self.dest(key)
        nib.save(img, str(p))
        self.files[key] = p
        return p

    def write_raw(self, key: str, payload: bytes, ext: str = ".nii.gz") -> Path:
        p = self.dest(key, ext)
        p.write_bytes(payload)
        self.files[key] = p
        return p

    def drop(self, key: str) -> None:
        self.files[key] = None

    def finalize(self) -> Path:
        """Symlink every untouched file; return the scratch case directory."""
        keys = list(MODS) + ["label"]
        for key in keys:
            if key in self.files:
                continue
            src = self.src(key)
            if src is None:
                continue
            link = self.workdir / src.name
            if not link.exists():
                os.symlink(src.resolve(), link)
        return self.workdir

    def brain(self, key: str) -> np.ndarray:
        return self.data(key) != 0


# --------------------------------------------------------------------------------------
# Technical faults
# --------------------------------------------------------------------------------------
def _missing(m):
    return lambda ctx: ctx.drop(m)


def _corrupt_gzip(m, frac=0.6):
    def f(ctx):
        b = Path(ctx.src(m)).read_bytes()
        ctx.write_raw(m, b[: int(len(b) * frac)])
    return f


def _random_bytes(m):
    return lambda ctx: ctx.write_raw(m, gzip.compress(ctx.rng.bytes(4096)))


def _truncated_uncompressed(m):
    def f(ctx):
        p = ctx.write(m, ctx.data(m))
        size = p.stat().st_size
        with open(p, "r+b") as fh:
            fh.truncate(int(size * 0.5))
    return f


def _affine_shift(m, mm=2.0):
    def f(ctx):
        A = ctx.img(m).affine.copy()
        A[0, 3] += mm
        ctx.write(m, ctx.data(m), affine=A)
    return f


def _affine_flip(m):
    def f(ctx):
        A = ctx.img(m).affine.copy()
        A[:, 0] *= -1  # first voxel axis now points the other way (LPS -> RPS)
        ctx.write(m, ctx.data(m), affine=A)
    return f


def _affine_all(fn):
    def f(ctx):
        for m in MODS:
            A = fn(ctx.img(m).affine.copy())
            ctx.write(m, ctx.data(m), affine=A)
    return f


def _singular(A):
    A[:3, 2] = 0.0  # third voxel axis collapsed -> det = 0
    return A


def _nonfinite(A):
    A[1, 3] = np.nan
    return A


def _anisotropic(A):
    A[:3, 2] *= 3.0
    return A


def _anisotropic_all(ctx):
    for m in MODS:
        A = _anisotropic(ctx.img(m).affine.copy())
        z = ctx.img(m).header.get_zooms()[:3]
        ctx.write(m, ctx.data(m), affine=A, zooms=(z[0], z[1], z[2] * 3.0))


def _crop(m):
    return lambda ctx: ctx.write(m, ctx.data(m)[:, :, :-1])


def _inject(m, value, n):
    def f(ctx):
        d = ctx.data(m)
        idx = np.flatnonzero(d)
        sel = ctx.rng.choice(idx, size=min(n, idx.size), replace=False)
        d.flat[sel] = value
        ctx.write(m, d)
    return f


def _zero(m):
    return lambda ctx: ctx.write(m, np.zeros_like(ctx.data(m)))


def _constant(m):
    def f(ctx):
        d = ctx.data(m)
        ctx.write(m, np.where(d != 0, 100.0, 0.0).astype(np.float32))
    return f


def _four_d(m):
    def f(ctx):
        d = ctx.data(m)
        ctx.write(m, np.stack([d, d], axis=-1))
    return f


def _swap(a, b):
    def f(ctx):
        da, db = ctx.data(a), ctx.data(b)
        ctx.write(a, db)
        ctx.write(b, da)
    return f


# --------------------------------------------------------------------------------------
# Mask faults
# --------------------------------------------------------------------------------------
def _label_data(ctx):
    return np.rint(np.asanyarray(ctx.img("label").dataobj)).astype(np.int16)


def _mask_label3(ctx):
    lab = _label_data(ctx)
    lab[lab == 1] = 3
    ctx.write("label", lab, dtype=np.uint8)


def _mask_crop(ctx):
    ctx.write("label", _label_data(ctx)[:, :, :-1], dtype=np.uint8)


def _mask_shift(ctx):
    A = ctx.img("label").affine.copy()
    A[2, 3] += 1.0
    ctx.write("label", _label_data(ctx), affine=A, dtype=np.uint8)


def _mask_fractional(ctx):
    lab = _label_data(ctx).astype(np.float32)
    lab[lab == 2] = 1.5
    ctx.write("label", lab, dtype=np.float32)


def _mask_negative(ctx):
    lab = _label_data(ctx)
    lab[lab == 2] = -1
    ctx.write("label", lab, dtype=np.int16)


def _mask_nan(ctx):
    lab = _label_data(ctx).astype(np.float32)
    idx = np.flatnonzero(lab)
    lab.flat[idx[:100]] = np.nan
    ctx.write("label", lab, dtype=np.float32)


def _mask_corrupt(ctx):
    b = Path(ctx.src("label")).read_bytes()
    ctx.write_raw("label", b[: len(b) // 2])


def _mask_empty(ctx):
    ctx.write("label", np.zeros_like(_label_data(ctx)), dtype=np.uint8)


def _mask_shifted_content(ctx):
    """Plausible-looking but misregistered mask: content rolled by 10 voxels, header intact."""
    ctx.write("label", np.roll(_label_data(ctx), 10, axis=0), dtype=np.uint8)


# --------------------------------------------------------------------------------------
# Degradations (applied inside each modality's own nonzero mask)
# --------------------------------------------------------------------------------------
def _per_modality(fn):
    def f(ctx):
        for m in MODS:
            d = ctx.data(m)
            mask = d != 0
            out = fn(d, mask, ctx, m)
            out = np.where(mask, out, 0.0).astype(np.float32)
            out[mask & (out == 0)] = 1e-3  # keep the skull-strip mask unchanged
            ctx.write(m, out)
    return f


def _noise(level):
    def fn(d, mask, ctx, m):
        sigma = level * float(np.percentile(d[mask], 99))
        n1, n2 = ctx.rng.normal(0, sigma, d.shape), ctx.rng.normal(0, sigma, d.shape)
        return np.sqrt((d + n1) ** 2 + n2 ** 2)  # Rician magnitude noise
    return _per_modality(fn)


def _blur(sigma):
    return _per_modality(lambda d, mask, ctx, m: ndimage.gaussian_filter(d, sigma))


def _smooth_field(shape, rng, grid=4):
    coarse = rng.normal(0, 1, (grid, grid, grid))
    mid = ndimage.zoom(coarse, 8, order=3)  # smooth cubic field at 32^3 ...
    f = ndimage.zoom(mid, [s / mid.shape[i] for i, s in enumerate(shape)], order=1)[: shape[0], : shape[1], : shape[2]]  # ... then linear upsampling
    f = (f - f.min()) / max(f.max() - f.min(), 1e-6)
    return 2 * f - 1  # [-1, 1]


def _bias(amplitude):
    return _per_modality(lambda d, mask, ctx, m: d * (1.0 + amplitude * _smooth_field(d.shape, ctx.rng)))


def _thick(factor):
    def fn(d, mask, ctx, m):
        z = d.shape[2]
        out = np.empty_like(d)
        for s in range(0, z, factor):
            out[:, :, s:s + factor] = d[:, :, s:s + factor].mean(axis=2, keepdims=True)
        return out
    return _per_modality(fn)


def _ghost(amplitude):
    return _per_modality(lambda d, mask, ctx, m: d + amplitude * np.roll(d, d.shape[1] // 4, axis=1))


def _slab(n_slices):
    def f(ctx):
        lab = _label_data(ctx)
        zc = int(np.round(np.argwhere(lab > 0)[:, 2].mean())) if (lab > 0).any() else lab.shape[2] // 2
        lo, hi = max(0, zc - n_slices // 2), min(lab.shape[2], zc - n_slices // 2 + n_slices)
        for m in MODS:
            d = ctx.data(m)
            d[:, :, lo:hi] = 0.0
            ctx.write(m, d)
    return f


def _contrast_missing(ctx):
    ctx.write("t1ce", ctx.data("t1"))


def _scale(s):
    def f(ctx):
        for m in MODS:
            ctx.write(m, ctx.data(m) * s)
    return f


def _noop(ctx):
    return None


def perturbation_catalog() -> list[Perturbation]:
    P = Perturbation
    cat = [
        # --- technical faults (deterministic, known correct answer) ---
        P("missing_flair", "technical_fault", "missing_modality", "FLAIR file absent", "FAIL", None, _missing("flair")),
        P("missing_t1ce", "technical_fault", "missing_modality", "T1-Gd file absent", "FAIL", None, _missing("t1ce")),
        P("corrupt_gzip_t2", "technical_fault", "corrupted_file", "T2 .nii.gz truncated to 60% of its bytes", "FAIL", None, _corrupt_gzip("t2")),
        P("random_bytes_t1", "technical_fault", "corrupted_file", "T1 replaced by random bytes (gzip container)", "FAIL", None, _random_bytes("t1")),
        P("truncated_nii_flair", "technical_fault", "corrupted_file", "FLAIR uncompressed .nii with data block cut in half", "FAIL", None, _truncated_uncompressed("flair")),
        P("affine_shift_t2", "technical_fault", "invalid_affine", "T2 affine translated by 2 mm (data unchanged)", "FAIL", None, _affine_shift("t2")),
        P("affine_flip_t1", "technical_fault", "invalid_affine", "T1 affine first axis flipped (LPS -> RPS)", "FAIL", None, _affine_flip("t1")),
        P("affine_singular_all", "technical_fault", "invalid_affine", "All modalities: singular affine (det = 0), consistent across files", "FAIL", None, _affine_all(_singular)),
        P("affine_nonfinite_all", "technical_fault", "invalid_affine", "All modalities: NaN translation in affine", "FAIL", None, _affine_all(_nonfinite)),
        P("shape_mismatch_t2", "technical_fault", "invalid_geometry", "T2 cropped by one slice (240x240x154)", "FAIL", None, _crop("t2")),
        P("volume_4d_flair", "technical_fault", "invalid_geometry", "FLAIR stored as 4D (two identical frames)", "FAIL", None, _four_d("flair")),
        P("anisotropic_all", "technical_fault", "invalid_geometry", "All modalities relabelled 1x1x3 mm spacing", "REVIEW", None, _anisotropic_all),
        P("nan_flair", "technical_fault", "nonfinite_values", "1000 brain voxels of FLAIR set to NaN", "FAIL", None, _inject("flair", np.nan, 1000)),
        P("inf_t1", "technical_fault", "nonfinite_values", "100 brain voxels of T1 set to +Inf", "FAIL", None, _inject("t1", np.inf, 100)),
        P("zero_t1ce", "technical_fault", "degenerate_intensity", "T1-Gd volume all zeros", "FAIL", None, _zero("t1ce")),
        P("constant_t2", "technical_fault", "degenerate_intensity", "T2 brain voxels set to one constant value", "REVIEW", None, _constant("t2")),
        P("swap_t1_t1ce", "technical_fault", "modality_swap", "T1 and T1-Gd contents swapped (file names unchanged)", "REVIEW", None, _swap("t1", "t1ce")),
        P("swap_t2_flair", "technical_fault", "modality_swap", "T2 and FLAIR contents swapped (file names unchanged)", "REVIEW", None, _swap("t2", "flair")),
        # --- mask faults ---
        P("mask_label3", "mask_fault", "mask_ontology", "Reference label 1 recoded as legacy label 3", "EXCLUDE_REFERENCE", None, _mask_label3),
        P("mask_negative", "mask_fault", "mask_ontology", "Reference edema label recoded as -1", "EXCLUDE_REFERENCE", None, _mask_negative),
        P("mask_fractional", "mask_fault", "mask_ontology", "Reference stored as float with 1.5 values", "EXCLUDE_REFERENCE", None, _mask_fractional),
        P("mask_nan", "mask_fault", "mask_ontology", "Reference float mask with 100 NaN voxels", "EXCLUDE_REFERENCE", None, _mask_nan),
        P("mask_shape", "mask_fault", "mask_geometry", "Reference cropped by one slice", "EXCLUDE_REFERENCE", None, _mask_crop),
        P("mask_affine_shift", "mask_fault", "mask_geometry", "Reference affine translated by 1 mm", "EXCLUDE_REFERENCE", None, _mask_shift),
        P("mask_corrupt", "mask_fault", "mask_file", "Reference .nii.gz truncated to half its bytes", "EXCLUDE_REFERENCE", None, _mask_corrupt),
        P("mask_empty", "mask_fault", "mask_content", "Reference mask all zeros (no tumour)", "WARN_REFERENCE", None, _mask_empty),
        P("mask_content_shift", "mask_fault", "mask_content", "Reference content shifted 10 voxels, header intact", "NONE", None, _mask_shifted_content),
        # --- controls ---
        P("clean_rerun", "control", "control", "Unmodified copy (determinism / false-alarm control)", "NONE", None, _noop),
        P("scale_x0.5", "control", "intensity_scale", "All intensities x0.5 (z-score invariant)", "NONE", 0.5, _scale(0.5)),
        P("scale_x10", "control", "intensity_scale", "All intensities x10 (z-score invariant)", "NONE", 10.0, _scale(10.0)),
        # --- degradations ---
        P("contrast_missing", "degradation", "contrast_missing", "T1-Gd replaced by T1 (no contrast agent)", "NONE", 1.0, _contrast_missing),
    ]
    for lvl in (0.05, 0.10, 0.20):
        cat.append(P(f"noise_{lvl:.2f}", "degradation", "noise", f"Rician noise, sigma = {lvl:.0%} of p99", "NONE", lvl, _noise(lvl), f"{lvl:.0%}"))
    for s in (1.0, 2.0, 3.0):
        cat.append(P(f"blur_{s:g}", "degradation", "blur", f"Gaussian blur sigma {s:g} voxels", "NONE", s, _blur(s), f"σ={s:g}"))
    for a in (0.2, 0.4, 0.6):
        cat.append(P(f"bias_{a:.1f}", "degradation", "bias_field", f"Smooth multiplicative bias field ±{a:.0%}", "NONE", a, _bias(a), f"±{a:.0%}"))
    for k in (2, 4, 6):
        cat.append(P(f"thick_{k}", "degradation", "thick_slices", f"Axial slices averaged in blocks of {k} (thick-slice simulation)", "NONE", float(k), _thick(k), f"{k} mm"))
    for a in (0.1, 0.2, 0.4):
        cat.append(P(f"ghost_{a:.1f}", "degradation", "ghosting", f"Motion-like ghost, amplitude {a:.0%}", "NONE", a, _ghost(a), f"{a:.0%}"))
    for n in (5, 15, 30):
        cat.append(P(f"slab_{n}", "degradation", "missing_slices", f"{n} axial slices through the tumour zeroed", "NONE", float(n), _slab(n), f"{n} slices"))
    return cat


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
def classify_outcome(validation_status: str, qc_status: str | None, crashed: bool) -> str:
    if validation_status == "INVALID":
        return "rejected"
    if crashed:
        return "crashed"
    return {"FAIL": "flagged_fail", "REVIEW": "flagged_review", "PASS": "passed"}.get(qc_status or "", "unknown")


def is_detected(expected: str, outcome: str, label_outcome: str | None) -> bool | None:
    if expected == "FAIL":
        return outcome in ("rejected", "flagged_fail")
    if expected == "REVIEW":
        return outcome in ("rejected", "flagged_fail", "flagged_review")
    if expected == "EXCLUDE_REFERENCE":
        return label_outcome == "excluded"
    if expected == "WARN_REFERENCE":
        return label_outcome in ("excluded", "accepted_with_warning")
    return None


def run_perturbation(case: CaseFiles, pert: Perturbation, model, work_root: Path, seed: int,
                     settings: InferenceSettings | None = None, keep: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    wd = Path(work_root) / f"{case.case_id}__{pert.id}"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    row = {"case_id": case.case_id, "perturbation": pert.id, "kind": pert.kind, "family": pert.family,
           "severity": pert.severity, "severity_label": pert.severity_label, "expected": pert.expected,
           "qc_version": QC_VERSION, "seed": seed}
    t0 = time.perf_counter()
    crashed, err = False, ""
    try:
        ctx = PerturbContext(case, wd, rng)
        pert.apply(ctx)
        pcase = case_from_dir(ctx.finalize())
        v = validate_case(pcase)
        in_qc = input_checks(v)
        row.update(validation_status=v.status, input_qc=overall_status(in_qc),
                   input_flags=";".join(f"{c.name}:{c.status}" for c in in_qc if c.status != "PASS"),
                   validation_errors=config.relativize_text(" | ".join(v.errors))[:500], validation_warnings=config.relativize_text(" | ".join(v.warnings))[:500])
        lab_ok = bool(v.label_compatible)
        empty_warn = any("no tumour" in w for w in v.warnings)
        row["label_outcome"] = ("excluded" if not lab_ok else ("accepted_with_warning" if empty_warn else "accepted"))
        row["label_message"] = config.relativize_text(v.label_message)[:300]
        if v.status != "INVALID":
            try:
                vols = load_case_images(pcase)
                image, _ = build_model_input(vols)
                ref_vol = vols[config.MODEL_CHANNEL_ORDER[0]]
                res = run_inference(model, image, settings or InferenceSettings())
                binary = binarize(res.probabilities)
                seg = channels_to_labels(binary)
                nested = nested_consistency(binary)
                seg_path = save_segmentation(seg, ref_vol.path, wd / "segmentation_pred.nii.gz")
                export = verify_exported_segmentation(seg_path, ref_vol.shape, ref_vol.affine, seg)
                brain = np.any(np.stack([vv.data != 0 for vv in vols.values()]), axis=0)
                meas = measure_segmentation(seg, ref_vol.affine, brain_mask=brain)
                out_qc = output_checks(seg, meas, ref_vol.shape, export, nested, model.provenance())
                row.update(output_qc=overall_status(out_qc), overall_qc=overall_status(in_qc + out_qc),
                           output_flags=";".join(f"{c.name}:{c.status}" for c in out_qc if c.status != "PASS"),
                           inference_time_s=res.inference_time_s, pred_wt_cm3=meas["regions"]["WT"]["volume_cm3"])
                # score against the ORIGINAL reference (unless the mask itself is under test)
                ref_path = v.label_path if pert.kind == "mask_fault" else case.preferred_label()[0]
                if pert.kind == "mask_fault" and not lab_ok:
                    row["evaluation"] = "not performed (reference excluded)"
                else:
                    orig_affine = nib.load(str(case.modalities["t1ce"])).affine
                    ref = load_label(ref_path).data.astype(np.uint8)
                    if ref.shape == seg.shape:
                        mets = evaluate_segmentation(seg, ref, orig_affine)
                        row["evaluation"] = "performed"
                        for r in config.REGIONS:
                            row[f"{r}_dice"] = mets[r]["dice"]
                            row[f"{r}_hd95_mm"] = mets[r]["hd95_mm"]
                            row[f"{r}_abs_volume_error_cm3"] = mets[r]["abs_volume_error_cm3"]
                    else:
                        row["evaluation"] = f"not performed (shape {seg.shape} vs reference {ref.shape})"
            except Exception as exc:
                crashed, err = True, f"{type(exc).__name__}: {exc}"
                row["traceback_tail"] = traceback.format_exc().splitlines()[-1][:300]
        row["overall_qc"] = row.get("overall_qc", row.get("input_qc"))
        row["outcome"] = classify_outcome(v.status, row.get("overall_qc"), crashed)
    except Exception as exc:  # failure while constructing the perturbation or validating
        crashed, err = True, f"{type(exc).__name__}: {exc}"
        row.update(outcome="crashed_before_validation", traceback_tail=traceback.format_exc().splitlines()[-1][:300])
    row["error"] = err[:500]
    row["detected"] = is_detected(pert.expected, row.get("outcome", ""), row.get("label_outcome"))
    row["runtime_s"] = time.perf_counter() - t0
    if not keep:
        shutil.rmtree(wd, ignore_errors=True)
    return row


def select_cases(cases: list, n: int) -> list:
    """Deterministic, evenly spaced subset of the sorted case list."""
    cases = sorted(cases, key=lambda c: c.case_id)
    if n >= len(cases):
        return cases
    if n <= 1:
        return cases[:max(n, 0)]
    idx = sorted({int(round(i * (len(cases) - 1) / (n - 1))) for i in range(n)})
    return [cases[i] for i in idx]
