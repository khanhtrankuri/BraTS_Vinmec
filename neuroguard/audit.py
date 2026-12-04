"""Pipeline audit: dataset discovery, modality ordering, NIfTI affines, label ontology, provenance.

Every audit item returns a dict ``{id, area, title, status, detail, evidence}`` where status
is PASS / WARN / FAIL. WARN marks something a reader must know about that is not a defect
(for example a documented header quirk, or a content heuristic that is only descriptive).
The audit only reads files. It never modifies source data.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from . import config
from .data_loader import NIFTI_RE, classify_file, discover_cases, load_label, load_nifti
from .model_registry import load_registry, read_bundle_configs, sha256_file
from .postprocessing import labels_to_regions
from .preprocessing import build_model_input, normalize

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
SOURCE_HASH_SNAPSHOT = config.MANIFEST_DIR / "source_file_sha256.csv"
BUNDLE_NAME_TO_KEY = {"T1c": "t1ce", "T1": "t1", "T2": "t2", "FLAIR": "flair"}


def item(id_, area, title, status, detail, evidence=None) -> dict:
    return {"id": id_, "area": area, "title": title, "status": status, "detail": detail, "evidence": evidence}


# --------------------------------------------------------------------------------------
# A. Dataset discovery
# --------------------------------------------------------------------------------------
def audit_discovery(dataset_dir: Path) -> tuple[list[dict], list]:
    cases = discover_cases(dataset_dir)
    out = []
    all_nifti = [p for p in Path(dataset_dir).rglob("*") if p.is_file() and NIFTI_RE.search(p.name)]
    unrecognized = [str(p.relative_to(dataset_dir)) for p in all_nifti if classify_file(p.name) is None]
    used = {p for c in cases for p in list(c.modalities.values()) + list(c.labels.values())}
    n_complete = sum(c.modalities_complete for c in cases)
    patients = Counter(c.patient_id for c in cases)
    multi = {p: n for p, n in patients.items() if n > 1}
    errors = {c.case_id: c.errors for c in cases if c.errors}
    status = PASS if cases and n_complete == len(cases) and not errors and not unrecognized else FAIL
    out.append(item("A1", "discovery", "Case discovery is complete and unambiguous", status,
                    f"{len(cases)} cases from {len(patients)} patients; {n_complete} with all 4 sequences; "
                    f"{len(all_nifti)} NIfTI files found, {len(used)} assigned to cases, {len(unrecognized)} unrecognised; "
                    f"{len(errors)} cases with discovery errors (duplicates / split directories); "
                    f"{len(multi)} patients with more than one session",
                    {"n_cases": len(cases), "n_patients": len(patients), "n_nifti_files": len(all_nifti),
                     "unrecognized_files": unrecognized, "discovery_errors": errors, "multi_session_patients": multi}))
    # suffix -> modality mapping actually used in this dataset
    suffixes: dict[str, Counter] = {}
    for c in cases:
        for key, p in list(c.modalities.items()) + list(c.labels.items()):
            sfx = p.name.split("_")[-1].split(".")[0]
            suffixes.setdefault(key, Counter())[sfx] += 1
    ambiguous = {k: dict(v) for k, v in suffixes.items() if len(v) > 1}
    out.append(item("A2", "discovery", "File-suffix to modality mapping is one-to-one", PASS if not ambiguous else WARN,
                    "; ".join(f"{k} <- {', '.join(f'_{s} (n={n})' for s, n in v.items())}" for k, v in sorted(suffixes.items())),
                    {k: dict(v) for k, v in suffixes.items()}))
    return out, cases


def audit_source_integrity(dataset_dir: Path, check_remote: bool = True) -> list[dict]:
    """Recompute SHA256 of every source file and compare with the pinned mirror metadata."""
    expected, source = {}, ""
    if check_remote:
        src = {}
        p_src = config.MANIFEST_DIR / "dataset_source.json"
        if p_src.exists():
            src = json.loads(p_src.read_text())
        repo = src.get("repository", "").replace("https://huggingface.co/datasets/", "")
        HF_MIRROR_REPO, HF_MIRROR_REVISION = repo or "MedOtter/BraTS-TCGA", src.get("revision")
        try:
            from huggingface_hub import HfApi
            if not HF_MIRROR_REVISION:
                raise RuntimeError("dataset_source.json has no pinned revision")
            info = HfApi().dataset_info(HF_MIRROR_REPO, revision=HF_MIRROR_REVISION, files_metadata=True)
            expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.startswith("dataset/lgg/") and s.lfs}
            source = f"Hugging Face API metadata {HF_MIRROR_REPO}@{HF_MIRROR_REVISION[:8]}"
            SOURCE_HASH_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
            with open(SOURCE_HASH_SNAPSHOT, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["relative_path", "sha256"])
                w.writerows(sorted(expected.items()))
        except Exception as exc:  # offline
            source = f"remote metadata unavailable ({type(exc).__name__}); "
    if not expected and SOURCE_HASH_SNAPSHOT.exists():
        with open(SOURCE_HASH_SNAPSHOT) as f:
            expected = {r["relative_path"]: r["sha256"] for r in csv.DictReader(f)}
        source += f"local snapshot {SOURCE_HASH_SNAPSHOT.name}"
    if not expected:
        return [item("A3", "discovery", "Source files unmodified (SHA256)", WARN,
                     "No reference hashes available (offline and no snapshot); integrity not verified", None)]
    bad, missing = [], []
    for rel, sha in sorted(expected.items()):
        p = Path(dataset_dir) / rel
        if not p.exists():
            missing.append(rel)
        elif sha256_file(p) != sha:
            bad.append(rel)
    ok = not bad and not missing
    return [item("A3", "discovery", "Source MRI and reference masks unmodified (SHA256 re-verified)", PASS if ok else FAIL,
                 f"{len(expected) - len(bad) - len(missing)}/{len(expected)} files match ({source}); "
                 f"{len(bad)} mismatched, {len(missing)} missing",
                 {"mismatched": bad, "missing": missing, "reference": source})]


# --------------------------------------------------------------------------------------
# B. Modality ordering
# --------------------------------------------------------------------------------------
def audit_modality_order(cases, bundle_dir: Path, max_cases: int | None = None) -> list[dict]:
    out = []
    _, meta = read_bundle_configs(bundle_dir)
    chdef = meta["network_data_format"]["inputs"]["image"]["channel_def"]
    bundle_order = [chdef[str(i)] for i in range(len(chdef))]
    mapped = [BUNDLE_NAME_TO_KEY.get(n) for n in bundle_order]
    ok = mapped == list(config.MODEL_CHANNEL_ORDER)
    out.append(item("B1", "modality_order", "Model channel order equals bundle metadata channel_def", PASS if ok else FAIL,
                    f"bundle {bundle_order} -> keys {mapped}; NeuroGuard {list(config.MODEL_CHANNEL_ORDER)}",
                    {"bundle_channel_def": chdef}))
    # prepare_datalist.py builds image = t1ce + t1 + t2 + flair; verify against the shipped script
    script = (Path(bundle_dir) / "scripts" / "prepare_datalist.py")
    txt = script.read_text() if script.exists() else ""
    ok2 = '"image": t1ce + t1 + t2 + flair' in txt
    out.append(item("B2", "modality_order", "Training datalist order (bundle prepare_datalist.py) matches", PASS if ok2 else WARN,
                    "prepare_datalist.py stacks image = t1ce + t1 + t2 + flair" if ok2 else "could not confirm from bundle script"))
    # per-case: tensor channel c == normalize(file of modality c), plus a content heuristic
    mism, heur, n = [], [], 0
    for c in cases[:max_cases] if max_cases else cases:
        if not c.modalities_complete:
            continue
        vols = {m: load_nifti(c.modalities[m]) for m in config.MODALITIES}
        x, _ = build_model_input(vols)
        n += 1
        for i, m in enumerate(config.MODEL_CHANNEL_ORDER):
            single = normalize(vols[m].data[None].astype(np.float32))[0]
            if not np.array_equal(single, x[i]):
                mism.append(f"{c.case_id}:{m}")
        lp, _ = c.preferred_label()
        if lp is not None:
            lab = load_label(lp).data
            et = lab == 4
            if et.sum() >= 50:
                d = float(x[0][et].mean() - x[1][et].mean())  # T1c minus T1 z-score inside reference ET
                heur.append({"case_id": c.case_id, "et_voxels": int(et.sum()), "t1c_minus_t1_z_in_ET": round(d, 3)})
    out.append(item("B3", "modality_order", "Each input-tensor channel is exactly the normalized file of its modality",
                    PASS if not mism and n else FAIL, f"{n} cases checked, {len(mism)} channel mismatches", {"mismatches": mism}))
    neg = [h for h in heur if h["t1c_minus_t1_z_in_ET"] <= 0]
    out.append(item("B4", "modality_order", "Content heuristic: reference ET is brighter on T1c than on T1 (z-score)",
                    PASS if heur and not neg else WARN,
                    f"{len(heur)} cases with >= 50 reference ET voxels; {len(heur) - len(neg)} have T1c > T1 inside ET"
                    f" (median difference {np.median([h['t1c_minus_t1_z_in_ET'] for h in heur]):.2f} z)" if heur else "no case with ET",
                    {"cases": heur, "non_positive": neg,
                     "note": "Descriptive plausibility check that the T1 and T1-Gd files are not swapped; not a proof."}))
    return out


# --------------------------------------------------------------------------------------
# C. NIfTI affine handling
# --------------------------------------------------------------------------------------
def audit_affines(cases, predictions_dir: Path) -> list[dict]:
    out = []
    codes, axcodes, zooms, dets = Counter(), Counter(), Counter(), []
    q_s_diff, within_case, label_diff, vox_vol_err = [], [], [], []
    pred_issues, n_pred = [], 0
    for c in cases:
        files = {m: c.modalities[m] for m in config.MODALITIES if m in c.modalities}
        lp, _ = c.preferred_label()
        if lp is not None:
            files["label"] = lp
        aff = {}
        for k, p in files.items():
            img = nib.load(str(p))
            h = img.header
            qc_, sc_ = int(h["qform_code"]), int(h["sform_code"])
            codes[f"{'label' if k == 'label' else 'image'}: qform={qc_} sform={sc_}"] += 1
            if qc_ > 0 and sc_ > 0:
                q_s_diff.append(float(np.abs(h.get_qform() - h.get_sform()).max()))
            A = np.asarray(img.affine, dtype=float)
            aff[k] = A
            axcodes["".join(str(a) for a in nib.aff2axcodes(A))] += 1
            zooms["x".join(f"{z:g}" for z in h.get_zooms()[:3])] += 1
            det = float(np.linalg.det(A[:3, :3]))
            dets.append(det)
            vox_vol_err.append(abs(abs(det) - float(np.prod(h.get_zooms()[:3]))))
        ref = aff.get("t1ce")
        if ref is not None:
            d = max(float(np.abs(aff[m] - ref).max()) for m in aff if m != "label")
            within_case.append(d)
            if "label" in aff:
                label_diff.append(float(np.abs(aff["label"] - ref).max()))
        pp = Path(predictions_dir) / c.case_id / "segmentation_pred.nii.gz"
        if pp.exists() and ref is not None:
            n_pred += 1
            pimg = nib.load(str(pp))
            src = nib.load(str(c.modalities["t1ce"]))
            probs = []
            if tuple(pimg.shape) != tuple(src.shape):
                probs.append(f"shape {pimg.shape} != {src.shape}")
            if float(np.abs(pimg.affine - ref).max()) > config.QC_THRESHOLDS["affine_atol_mm"]:
                probs.append("affine differs from T1-Gd")
            if (int(pimg.header["qform_code"]), int(pimg.header["sform_code"])) != (int(src.header["qform_code"]), int(src.header["sform_code"])):
                probs.append("qform/sform codes not copied")
            if pimg.get_data_dtype() != np.uint8:
                probs.append(f"dtype {pimg.get_data_dtype()}")
            if probs:
                pred_issues.append({c.case_id: probs})
    singular = sum(abs(d) < 1e-6 for d in dets)
    out.append(item("C1", "affine", "Header affines valid (non-singular, qform == sform where both set)",
                    PASS if singular == 0 and (not q_s_diff or max(q_s_diff) < 1e-4) else FAIL,
                    f"{len(dets)} headers; singular: {singular}; max |qform - sform| = {max(q_s_diff) if q_s_diff else 0:.2g} mm; "
                    f"orientation {dict(axcodes)}; spacing {dict(zooms)}",
                    {"header_codes": dict(codes), "orientation": dict(axcodes), "spacing": dict(zooms)}))
    label_codes = {k: v for k, v in codes.items() if k.startswith("label")}
    out.append(item("C2", "affine", "All modalities and the reference mask share one voxel-to-world mapping",
                    PASS if within_case and max(within_case) <= config.QC_THRESHOLDS["affine_atol_mm"]
                    and (not label_diff or max(label_diff) <= config.QC_THRESHOLDS["affine_atol_mm"]) else FAIL,
                    f"max affine difference between modalities {max(within_case):.2g} mm, reference mask vs T1-Gd "
                    f"{max(label_diff) if label_diff else float('nan'):.2g} mm over {len(within_case)} cases",
                    {"label_header_codes": label_codes}))
    if any("qform=1" in k for k in label_codes) and any("image: qform=2" in k for k in codes):
        out.append(item("C3", "affine", "Reference masks use a different qform_code than images (matrix identical)", WARN,
                        "Labels have qform_code 1 (scanner) while images have 2 (aligned); the matrices are identical, so "
                        "geometry checks compare matrices, never codes.", {"codes": dict(codes)}))
    out.append(item("C4", "affine", "Voxel volume = |det(affine[:3,:3])| equals product of header zooms",
                    PASS if vox_vol_err and max(vox_vol_err) < 1e-4 else FAIL, f"max deviation {max(vox_vol_err):.2g} mm³"))
    out.append(item("C5", "affine", "Exported predictions keep the input grid, affine, header codes and uint8 type",
                    PASS if n_pred and not pred_issues else (WARN if not n_pred else FAIL),
                    f"{n_pred} predictions checked, {len(pred_issues)} with issues", {"issues": pred_issues}))
    # display reorientation round trip (flips/transposes only)
    from . import visualization as viz
    if cases and "t1ce" in cases[0].modalities:
        A = nib.load(str(cases[0].modalities["t1ce"])).affine
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 255, size=(7, 9, 5)).astype(np.int16)
        A_small = A.copy()
        ras = viz.to_ras(arr, A_small)
        ornt = nib.orientations.io_orientation(A_small)
        back = nib.orientations.apply_orientation(ras, nib.orientations.ornt_transform(
            nib.orientations.axcodes2ornt(("R", "A", "S")), ornt))
        ok = np.array_equal(back, arr)
        out.append(item("C6", "affine", "Display reorientation to RAS is lossless (flip/transpose only)", PASS if ok else FAIL,
                        f"round trip on {''.join(nib.aff2axcodes(A))} affine: {'identical' if ok else 'DIFFERENT'}"))
    return out


# --------------------------------------------------------------------------------------
# D. Reference-mask label ontology
# --------------------------------------------------------------------------------------
def audit_labels(cases) -> list[dict]:
    out = []
    values, dtypes, types = Counter(), Counter(), Counter()
    absent = {"WT": [], "TC": [], "ET": []}
    outside_brain, per_case = [], []
    nonint = []
    for c in cases:
        lp, lt = c.preferred_label()
        if lp is None:
            continue
        types[lt] += 1
        img = nib.load(str(lp))
        dtypes[str(img.get_data_dtype())] += 1
        raw = np.asanyarray(img.dataobj)
        if np.issubdtype(raw.dtype, np.floating) and np.max(np.abs(raw - np.rint(raw))) > 1e-3:
            nonint.append(c.case_id)
        lab = np.rint(raw).astype(np.int16)
        u, cnt = np.unique(lab, return_counts=True)
        for v in u:
            values[int(v)] += 1
        reg = labels_to_regions(lab)
        for r in absent:
            if not reg[r].any():
                absent[r].append(c.case_id)
        brain = np.asanyarray(nib.load(str(c.modalities["flair"])).dataobj) != 0
        ob = int(((lab > 0) & ~brain).sum())
        if ob:
            outside_brain.append({"case_id": c.case_id, "voxels": ob})
        per_case.append({"case_id": c.case_id, "label_type": lt, **{f"n_label_{int(v)}": int(k) for v, k in zip(u, cnt)}})
    bad = sorted(set(values) - set(config.VALID_LABEL_VALUES))
    out.append(item("D1", "labels", "Reference label values within BraTS ontology {0,1,2,4}; integer-valued",
                    PASS if not bad and not nonint else FAIL,
                    f"values present (cases containing each): {dict(sorted(values.items()))}; stored dtypes {dict(dtypes)}; "
                    f"non-integer masks: {len(nonint)}; legacy label 3 present in {values.get(3, 0)} cases",
                    {"per_case_label_counts": per_case}))
    # region definition identical to the bundle's training transform
    from monai.transforms import ConvertToMultiChannelBasedOnBratsClasses
    toy = np.array([0, 1, 2, 4, 1, 4, 2, 0]).reshape(1, 2, 2, 2)
    monai_ch = np.asarray(ConvertToMultiChannelBasedOnBratsClasses()(toy))  # [TC, WT, ET]
    ours = labels_to_regions(toy[0])
    same = all(np.array_equal(monai_ch[i], ours[r]) for i, r in enumerate(("TC", "WT", "ET")))
    out.append(item("D2", "labels", "Region definitions WT={1,2,4}, TC={1,4}, ET={4} equal the bundle training transform",
                    PASS if same else FAIL, "compared with monai.transforms.ConvertToMultiChannelBasedOnBratsClasses"))
    out.append(item("D3", "labels", "Reference provenance", WARN if types.get("GlistrBoost") else PASS,
                    f"{dict(types)} (GlistrBoost = automated, not manually corrected)", dict(types)))
    out.append(item("D4", "labels", "Empty reference regions (handled as N/A, not 0)", WARN if any(absent.values()) else PASS,
                    "; ".join(f"{r} absent in {len(v)} cases" for r, v in absent.items()), absent))
    out.append(item("D5", "labels", "Reference tumour lies inside the skull-stripped brain",
                    PASS if not outside_brain else WARN, f"{len(outside_brain)} cases with reference voxels outside the FLAIR brain mask",
                    outside_brain))
    return out


# --------------------------------------------------------------------------------------
# E. Model provenance
# --------------------------------------------------------------------------------------
def audit_provenance(bundle_dir: Path, predictions_dir: Path, cases, load_weights: bool = True) -> list[dict]:
    out = []
    reg = load_registry()
    ckpt = Path(bundle_dir) / "models" / "model.pt"
    digest = sha256_file(ckpt) if ckpt.exists() else None
    ok = reg is not None and digest == reg.get("checkpoint_sha256")
    out.append(item("E1", "provenance", "Checkpoint SHA256 equals model registry", PASS if ok else FAIL,
                    f"on disk {digest}; registry {reg and reg.get('checkpoint_sha256')}; revision {reg and reg.get('repository_revision')}"))
    inf, meta = read_bundle_configs(bundle_dir)
    ok = inf.get("network_def") == config.EXPECTED_NETWORK == (reg or {}).get("architecture")
    out.append(item("E2", "provenance", "Network definition: bundle == registry == expected SegResNet", PASS if ok else FAIL,
                    json.dumps(inf.get("network_def"))))
    if load_weights:
        from .model import load_model
        m = load_model(bundle_dir, device="cpu")
        out.append(item("E3", "provenance", "Strict state-dict load (weights_only=True, strict=True)", PASS,
                        f"{m.n_parameters:,} parameters loaded; registered pretrained = {m.checkpoint_is_registered}"))
    shas, missing, revs = Counter(), [], Counter()
    for c in cases:
        p = Path(predictions_dir) / c.case_id / "model_provenance.json"
        if not p.exists():
            missing.append(c.case_id)
            continue
        d = json.loads(p.read_text())
        shas[d.get("checkpoint_sha256")] += 1
        revs[d.get("repository_revision")] += 1
    ok = len(shas) == 1 and reg is not None and next(iter(shas)) == reg.get("checkpoint_sha256") and not missing
    out.append(item("E4", "provenance", "Every saved prediction was produced by the registered checkpoint", PASS if ok else FAIL,
                    f"{sum(shas.values())} predictions, checkpoint SHA256 values {dict((k[:12] if k else k, v) for k, v in shas.items())}, "
                    f"{len(missing)} cases without provenance", {"missing": missing, "revisions": dict(revs)}))
    files = {p.name: sha256_file(p) for p in sorted((Path(bundle_dir) / "configs").glob("*.json"))}
    out.append(item("E5", "provenance", "Bundle configuration fingerprints recorded", PASS,
                    f"bundle {meta.get('name')} v{meta.get('version')} (MONAI {meta.get('monai_version')}); "
                    f"training data: {meta.get('data_source')}", files))
    return out


def run_audit(dataset_dir: Path = config.DATASET_DIR, bundle_dir: Path = config.MODEL_BUNDLE_DIR,
              predictions_dir: Path = config.CASES_OUTPUT_DIR, check_remote: bool = True, load_weights: bool = True,
              max_cases: int | None = None) -> dict:
    items, cases = audit_discovery(dataset_dir)
    items += audit_source_integrity(dataset_dir, check_remote=check_remote)
    items += audit_modality_order(cases, bundle_dir, max_cases=max_cases)
    items += audit_affines(cases, predictions_dir)
    items += audit_labels(cases)
    items += audit_provenance(bundle_dir, predictions_dir, cases, load_weights=load_weights)
    counts = Counter(i["status"] for i in items)
    return {"overall": FAIL if counts.get(FAIL) else (WARN if counts.get(WARN) else PASS),
            "counts": dict(counts), "items": items, "n_cases": len(cases)}
