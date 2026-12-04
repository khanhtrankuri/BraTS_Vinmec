# NeuroGuard 3D

**AI-Powered Brain Tumor MRI Segmentation & Volumetric Analysis** — research prototype.

> ⚠ **Research-use prototype. AI-generated segmentation requires clinical specialist review. Not intended for
> autonomous diagnosis or treatment planning.**

NeuroGuard 3D runs the official pretrained **MONAI `brats_mri_segmentation` bundle** (3D SegResNet, BraTS 2018)
on real multimodal brain MRI (**BraTS-TCGA-LGG**, 65 patients). It covers validation, inference, measurement,
evaluation, QC, reporting and an interactive Streamlit viewer. No training or fine-tuning is done.

---

## 1. Status (verified on this machine, 2026-12-04)

| Area | Status |
|---|---|
| Environment | conda env `khanh`, Python 3.10.22, PyTorch 2.12.1+cu126, MONAI 1.6.2, RTX 4090 (24 GB) — **verified** |
| Dataset | 65/65 BraTS-TCGA-LGG cases downloaded, **387/387 files SHA256-verified**, all valid (see §3 for source) |
| Model | Official bundle v0.5.4 @ HF revision `370f7f9d…`, checkpoint SHA256 `860ccb3f…750ae`, strict load — **verified** |
| Inference | Real GPU inference on **all 65 cases**, 0 failures |
| Bundle equivalence | NeuroGuard output == official bundle chain (MONAI 1.4.0): **0 differing voxels**, identical input tensor |
| Evaluation | 65/65 cases evaluated (WT/TC/ET Dice, HD95, sensitivity, precision, volume errors) |
| App | Streamlit started on `127.0.0.1:8501`; every section rendered in headless Chromium without exceptions; "Run AI Segmentation" button tested end-to-end |
| Tests | **58 passed** (`pytest`), incl. real-data GPU integration test and headless app test |
| BraTS-Africa | 146/146 cases zero-shot evaluated (95 glioma primary + 51 other neoplasms), see §5b; scanner/centre metadata unavailable |
| Not done (by design) | Fine-tuning/training, TensorRT/ONNX, clinical validation |

**Known environment quirk:** `nvidia-smi` fails with *"Driver/library version mismatch"*: the kernel module is
595.99.02 and NVML is 595.112, so a driver update is waiting for a reboot. CUDA compute works normally. VRAM is
measured with `torch.cuda` APIs instead of NVML.

## 2. Installation

```bash
cd NEUROGUARD_3D                # project root; all paths in this README are relative to it
source /opt/conda_lab/etc/profile.d/conda.sh   # conda install location on this machine (system path, not a project path)
conda activate khanh
export PYTHONNOUSERSITE=1      # IMPORTANT: ~/.local packages otherwise leak into the env
./setup.sh                     # installs torch cu126 + requirements, downloads model, prepares data
```

`requirements.txt` lists the direct, tested versions. `requirements-lock.txt` is a full `pip freeze` of `khanh`.
Copy `.env.example` to `.env` to override `DATASET_DIR`, `MODEL_BUNDLE_DIR`, `OUTPUT_DIR` or `CUDA_VISIBLE_DEVICES`.

## 3. Dataset preparation

The official source is TCIA: <https://www.cancerimagingarchive.net/analysis-result/brats-tcga-lgg/>
(DOI 10.7937/K9/TCIA.2017.GJQ7R0EF). TCIA delivers the ZIP via IBM Aspera, and **TCP connections to
TCIA time out from this host** (DNS resolves, connect times out).

```bash
# Route 1 (preferred) – official TCIA ZIP downloaded in a browser and copied here:
python scripts/prepare_dataset.py --zip data/raw/<downloaded>.zip
python scripts/prepare_dataset.py --help-download        # exact manual instructions

# Route 2 (used here) – same files, CC BY 3.0 redistribution on Hugging Face, pinned + SHA256-verified:
python scripts/prepare_dataset.py --from-hf-mirror       # MedOtter/BraTS-TCGA@adbd2a9e, LGG subset
python scripts/prepare_dataset.py --verify-mirror        # re-check hashes of an existing download

# Route 3 – data already extracted anywhere under DATASET_DIR (nested folders OK):
python scripts/prepare_dataset.py
```

**Provenance note:** this install uses the **Hugging Face redistribution**, recorded in
`data/manifests/dataset_source.json`. Its file names, the 65-patient count and the 62 manually corrected
labels all match the TCIA release. The files were verified against the pinned mirror revision, **not**
byte-compared with a TCIA archive.

Outputs: `data/manifests/dataset_manifest.csv` and `outputs/dataset_qc_summary.csv`. The summary shows
65 cases, all 4 modalities present, geometry valid, LPS orientation, 1 mm spacing, shape 240×240×155,
62 manually corrected + 3 automated-only references (TCGA-DU-A5TY, TCGA-FG-A4MT, TCGA-HT-8111), and label
values {0,1,2,4}.

## 4. Model download and inference

```bash
python scripts/download_model.py            # pinned revision; writes assets/model_registry.json
python scripts/infer_case.py \
  --case-dir data/raw/BraTS-TCGA-LGG/dataset/lgg/TCGA-CS-4942 \
  --model-dir assets/monai_bundle \
  --output-dir outputs/cases/TCGA-CS-4942 \
  --device cuda:0
# or: python scripts/infer_case.py --case-id TCGA-CS-4942     [--no-amp] [--no-stl] [--checkpoint X.pt] [--print-model]
python scripts/run_batch_inference.py [--force] [--cases ID ...]
```

Per-case outputs in `outputs/cases/<ID>/`:

- `segmentation_pred.nii.gz`
- `inference_metrics.json`, `preprocessing_metadata.json`, `model_provenance.json`
- `inference_log.txt`, `run_manifest.json`
- `measurements.{json,csv}`, `qc.json`, `evaluation.{json,csv}`, `input_validation.json`
- `report.html` (Vietnamese), `overlay_triplanar.png`, `segmentation_mesh.stl`

The pipeline replicates `configs/inference.json`:

- **Inputs:** T1-Gd, T1, T2 and FLAIR channels, in on-disk voxel order (no reorientation or resampling).
- **Normalization:** `NormalizeIntensity(nonzero=True, channel_wise=True)`.
- **Inferer:** `SlidingWindowInferer(roi=240×240×160, sw_batch=1, overlap=0.5)`. The 155-slice volume is zero-padded internally and cropped back.
- **Precision:** AMP fp16 under `torch.inference_mode()`.
- **Thresholding:** sigmoid, then threshold `>= 0.5`.
- **Labels:** ET→4, else TC→1, else WT→2.
- **Export:** saved with the T1-Gd affine/qform/sform, then reopened to verify shape, affine and labels.
- **Out-of-memory fallback:** retry with CPU stitching (same result). Only if that also fails, use a 160³ ROI, which is logged as a deviation.

### ⚠ MONAI version finding
Bundle v0.5.4 targets **MONAI 1.4.0**. From MONAI 1.5 on, `NormalizeIntensity` became invertible, so the bundle's
`Invertd` step de-normalizes the probability map. All voxels then pass the threshold, and
`python -m monai.bundle run --config_file configs/inference.json` under MONAI 1.6.2 returns an all-ET mask.
NeuroGuard does not use `Invertd`, because there are no spatial transforms to invert. It reproduces the intended
behaviour exactly:

```bash
pip install --no-deps --target .cache/monai140 monai==1.4.0
python scripts/verify_bundle_equivalence.py --case-id TCGA-CS-4942 --bundle-monai-path .cache/monai140
# -> normalized_input_max_abs_diff 0.0, label_map_differing_voxels 0 (outputs/bundle_equivalence_monai140.json)
```

## 5. Evaluation

```bash
python scripts/evaluate_dataset.py --run-missing   # infers missing cases, then evaluates all eligible
```

Outputs in `outputs/evaluation/`:

- `per_case_metrics.csv`, `summary_metrics.json`, `evaluation_manifest.csv`
- `evaluation_report.html`, `metric_distributions.png`, `volume_agreement.png`, `worst_*_overlay.png`

Metrics are recomputed from the exported NIfTI files. Regions: WT = {1,2,4}, TC = {1,4}, ET = {4}.

**Primary metrics: Dice, HD95 and NSD.** NSD is the Normalized Surface Dice (Nikolov et al. 2021):
- It is the fraction of both surfaces lying within a tolerance τ of the other surface.
- τ = `config.NSD_TOLERANCE_MM` = **1 mm**, fixed before any NSD result was inspected.
- It uses the same voxel surfaces and physical-spacing distances as HD95.
- It matches `monai.metrics.compute_surface_dice` within 1e-7.
- Empty masks: both empty → N/A; exactly one empty → 0.

To add NSD to an existing run without re-running inference, use
`python scripts/evaluate_brats_africa.py --metrics-only` (BraTS-Africa) or `python scripts/evaluate_dataset.py` (TCGA).
Both reuse the validated cached predictions.

**Undefined values are reported as N/A, never 0:**
- Dice is N/A when both masks are empty. The BraTS challenge would score this as 1; `both_empty` is exported so either convention can be applied.
- HD95 is N/A when either mask is empty.
- Relative volume error is N/A when the reference volume is 0.

HD95 uses physical spacing and is cross-checked against MONAI's `compute_hausdorff_distance` in the tests.

**Results — 65 cases (62 manually corrected references + 3 automated GLISTRboost):**

| Region | Dice mean ± SD | Dice median | HD95 median (mm) | \|ΔV\| median (cm³) | n (HD95) |
|---|---|---|---|---|---|
| WT | 0.918 | 0.934 | 4.12 | 5.45 | 65 |
| TC | 0.794 | 0.829 | 5.74 | 8.16 | 65 |
| ET | 0.470 | 0.662 | 7.18 | 1.03 | 45 |

The exact SDs are in `summary_metrics.json`. ET HD95 is undefined in 20 cases, where the prediction or the
reference has no enhancing tumour (common in LGG).

> **Retrospective reference-label comparison — independent test status unverified.** All 65 BraTS-TCGA-LGG
> patients were folded into BraTS training data from 2017 onward. The model was trained on BraTS 2018 (its own
> 200/42/43 split of 285 cases), so these patients may have been seen in training. **These numbers are not
> external validation.**

## 5b. BraTS-Africa zero-shot evaluation (2026-12-05)

The frozen pretrained model is evaluated without adaptation on **BraTS-Africa**: 146 patients from six Nigerian centres,
1.5 T (TCIA, DOI 10.7937/v8h6-8x67, CC BY 4.0). Nothing is trained or tuned. Full outputs are in
`outputs/brats_africa_eval/`. The Vietnamese research report is
`outputs/brats_africa_eval/reports/evaluation_summary_vi.md`.

```bash
python scripts/prepare_brats_africa.py --help-download   # official TCIA instructions (Aspera)
python scripts/prepare_brats_africa.py                   # find/extract archive, audit, manifests, pre-specified split
#   [--archive <zip>] [--from-hf-mirror] [--metadata-file <TCIA scanner/diagnosis xlsx|csv>] [--offline]
python scripts/evaluate_brats_africa.py --dry-run        # validate manifest, model and cache status
python scripts/evaluate_brats_africa.py --max-cases 1    # smoke test (writes *_partial files)
python scripts/evaluate_brats_africa.py --cohort all     # full run; --cohort glioma|other|unknown, --cases ID.., --force
python scripts/evaluate_brats_africa.py --protocol orientation_harmonized \
       --output-dir outputs/brats_africa_eval/sensitivity_orientation   # pre-specified sensitivity analysis
python scripts/analyze_brats_africa.py                   # statistics, subgroups, failure analysis, figures, reports
python scripts/qc_fixtures_brats_africa.py               # technical-QC detection on corrupted copies of one case
# results: outputs/brats_africa_eval/reports/evaluation_report.html (+ evaluation_summary_vi.md)
```

**Data provenance.** TCIA is unreachable from this host. With the data owner's approval, the official package
`PKG - BraTS-Africa.zip` was taken from a third-party Hugging Face upload:

- Source: `krohn/brats-africa@92a31dc1`, SHA256 `eb2c34fa…b290`.
- The SHA256 is identical to a second, independent upload.
- 300/300 files of the 60 BraTS 2023 SSA challenge-training cases are byte-identical to a third, independent
  redistribution of that official release.
- The archive was **not** byte-compared with a TCIA download.
- The TCIA "Scanner and Diagnosis Information" spreadsheet is not available. Cohorts therefore come from the
  official package folders (`95_Glioma`, `51_OtherNeoplasms`), and the scanner/centre analysis is **blocked**.
  Drop the spreadsheet into `data/raw/BraTS-Africa/metadata/` and rerun the prepare and analyze steps.

**Audit findings (before inference):**

- 146 cases, all 4 sequences present, 240×240×155 at 1 mm.
- Reference labels are exactly {0, 1 NCR, 2 SNFH, 3 ET}.
- Two code gaps were fixed in a new module, `neuroguard/brats_africa.py`, leaving the TCGA path untouched:
  - The existing loader did not recognise BraTS 2023 hyphenated names.
  - The existing label check rejected label 3.
- Labels are harmonized before scoring:
  - Prediction: WT {1,2,4}, TC {1,4}, ET {4}.
  - Reference: WT {1,2,3}, TC {1,3}, ET {3}.
- **Orientation:** 144/146 files have RAS headers whose voxel arrays are flipped in x/y relative to the BraTS 2018
  LPS layout (brain-mask overlap check); 2 are LPS. The bundle does not reorient, and training used `RandFlipd`
  on all axes, so:
  - The primary protocol is the literal bundle behaviour.
  - A lossless, exactly inverted reorientation to LPS is a **pre-specified sensitivity analysis** (never used for selection).
- **Pre-specified split** (`manifests/split_manifest.csv`), for future fine-tuning:
  - 60 challenge-training glioma cases → `future_finetune_pool`.
  - 35 other glioma cases → `reserved_holdout_test`.
  - 51 other-neoplasm cases → exploratory.

**Results (primary protocol, presumed glioma, n = 95/95 evaluated, 0 failures):**

| | WT | TC | ET |
|---|---|---|---|
| Mean Dice [95% BCa CI] | 0.883 [0.843, 0.905] | 0.796 [0.739, 0.838] | 0.763 [0.716, 0.796] |
| Median Dice (IQR) | 0.932 (0.892–0.949) | 0.883 (0.806–0.936) | 0.822 (0.742–0.875) |
| HD95 median, mm | 5.10 | 6.01 | 4.53 |
| Mean NSD @ 1 mm [95% CI] | 0.679 [0.639, 0.711] | 0.618 [0.563, 0.667] | 0.690 [0.641, 0.729] |
| Sensitivity / precision (mean) | 0.919 / 0.869 | 0.856 / 0.795 | 0.696 / 0.899 |
| Volume MAE, cm³ | 13.2 | 12.6 | 11.7 |

All 95 glioma references contain ET. ET is detected at case level in 94/95. ET is under-segmented: the median
relative volume error is −21.8%, and 19.4% of reference-ET voxels are labelled NCR by the model. Other-neoplasm cohort
(exploratory, n = 51): mean Dice WT 0.821, TC 0.769, ET 0.744.

**RTX 4090 benchmark:**

- Warm sliding-window inference over 145 fresh cases: median 0.231 s, P95 0.260 s.
- Peak allocated memory 2954 MiB.
- 146/146 cases succeeded; checkpoint SHA256 and in-memory weights unchanged.

**Technical QC fixtures:**

- 11/11 injected faults were detected.
- Clean cases: 0 FAIL among 146; 31 have heuristic REVIEW flags.

**Independence.** BraTS 2018 and BraTS-Africa come from different institutions and countries, and BraTS-Africa was
released in 2023, after the model was trained. Overlap is therefore implausible, but it was not verified at image
level. Treat this as a cross-dataset, cross-institution evaluation, not a verified independent external validation.

## 6. Web application

```bash
./run_demo.sh                                   # verifies the demo case, then starts the app
# or
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

The app is at **http://localhost:8501** and binds to localhost only. From a laptop, use SSH port forwarding:
`ssh -L 8501:localhost:8501 nghipv@lab-03`, then open http://localhost:8501.

Sections. The app is scoped to the clinician workflow: open a case, run the AI, review, measure, check warnings, export.

- **A. MRI Viewer** — axial/coronal/sagittal views, sequence choice, AI or reference overlay, opacity, region toggles
  and a contour mode. Slices follow the slider in real time while dragging (client-side viewer); mouse wheel and arrow
  keys also work. Uses radiological convention with orientation letters.
- **B. AI Inference** — real GPU run with progress, cached results and a "force re-run" option.
- **C. 3D Tumor** — Plotly marching cubes in world mm, region toggles, render-only mesh detail and camera reset.
- **D. Measurements** — WT/TC/ET volumes, bounding box, components.
- **E. Quality Control** — technical PASS/REVIEW/FAIL warnings.
- **F. Export** — NIfTI, CSV, QC JSON, HTML report and STL.

Research and engineering pages (dataset dashboard, case geometry, reference-label evaluation, evaluation-suite
dashboard, BraTS-Africa dashboard) were **removed from the app on 2026-12-05**. Their results are still produced by
the CLI scripts and can be read in the generated reports:

- `outputs/evaluation/`, `outputs/evaluation_suite/`
- `outputs/brats_africa_eval/reports/evaluation_report.html`

When no AI result exists, viewing the reference mask is labelled **REFERENCE MASK DEMO — NO AI INFERENCE PERFORMED**.

**Display orientation.** Arrays are reoriented to RAS with `nibabel.orientations`, using flips and transposes only
(no interpolation), and MRI and mask share the same transform. A unit test pins the corner-voxel mapping.

**Region colours.** WT = blue, TC = orange, ET = aqua everywhere. These are validated categorical slots,
colour-blind safe on the dark surface.

## 7. GPU and inference verification (actual measurements, RTX 4090)

| Item | Value |
|---|---|
| GPU / VRAM | NVIDIA GeForce RTX 4090, 23.5 GiB |
| Software | Python 3.10.22, PyTorch 2.12.1+cu126 (CUDA 12.6 build), MONAI 1.6.2 |
| Checkpoint | `assets/monai_bundle/models/model.pt`, SHA256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`, 4,702,227 params, strict load |
| Input → output | `[1, 4, 240, 240, 155]` → `240×240×155` uint8, labels {0,1,2,4} |
| GPU inference (AMP fp16) | cold 0.379 s; warm 0.255 ± 0.002 s (10 runs, `scripts/benchmark.py`) |
| GPU inference (fp32) | warm 0.288 s |
| Peak VRAM | 2954 MiB allocated / 3304 MiB reserved (AMP); 3892 MiB allocated (fp32) |
| Full case (load + preprocess + infer + postprocess) | ~0.83 s warm. The pipeline with export, QC, report and STL takes ~2.9 s median over 65 cases |

Benchmark files: `outputs/benchmark/benchmark_{amp,fp32}{.csv,_summary.json}`. Outputs were identical across
repeats. No comparison with any other GPU is claimed.

## 8. Tests

```bash
python -m pytest -q
```

Coverage:

- Case discovery: T1 vs T1-Gd, nested folders, multiple sessions.
- NIfTI loading, spatial validation (rejects an affine shift with the same shape), channel order vs. bundle metadata.
- Normalization, plus input-tensor equality with the bundle transforms.
- Architecture and strict checkpoint loading, plus a negative test.
- Label conversion vs. the bundle's own lambda; nested regions.
- Volumes with anisotropic and rotated affines.
- Dice / HD95 edge cases; HD95 vs. MONAI.
- QC rules, NIfTI export geometry, display orientation, STL export.
- Real-case GPU integration test.
- Headless Streamlit test that clicks the inference button.

GPU and real-data tests are skipped, not faked, when the resources are missing. Note: `tests/test_app.py` re-runs
real inference on TCGA-CS-4942 and rewrites `outputs/cases/TCGA-CS-4942`; the result is identical.

## 9. Quality control

QC returns PASS, REVIEW or FAIL for each check, with value, threshold and explanation. The thresholds are
**engineering heuristics, not clinically validated** (`neuroguard/config.py: QC_THRESHOLDS`). Current results:
59 PASS, 6 REVIEW, of which 4 have more than 5 disconnected WT components and 4 have raw-channel nesting
violations above 1% and 100 voxels. QC detects technical anomalies only; it is not a confidence score and
never declares a result clinically safe.

## 10. Portability, offline use and future fine-tuning

- **Offline use.** Once the bundle and data are on disk, nothing needs the internet. For an air-gapped machine,
  copy `assets/monai_bundle/` and `data/raw/`, then run
  `python scripts/download_model.py --skip-download --revision 370f7f9d062745fbac445e7fe6d6616d35df04ec`.
- **H200 or another GPU.** Device selection, AMP and the OOM fallback are generic, and `CUDA_VISIBLE_DEVICES` is
  honoured. No architecture changes are needed.
- **Swapping in a fine-tuned checkpoint (same architecture).** Pass `--checkpoint path.pt` to `infer_case.py`, or
  `load_model(checkpoint_path=...)`. Provenance then records it as a *custom checkpoint* with its own SHA256, and
  QC flags `model_provenance` as REVIEW. For a different architecture, add it to
  `neuroguard/model.py: SUPPORTED_NETWORKS` and supply a bundle `network_def`.
- **Planned, not implemented:**
  - BraTS 2021/2024 training with patient-level splits.
  - Augmentation and H200 mixed-precision training.
  - Checkpoint selection, TensorBoard/W&B tracking and multi-model benchmarking.
  - Uncertainty estimation and domain adaptation.
  - **External validation on a genuinely independent cohort** (e.g. local Vinmec data under ethics approval).

## 11. Technical limitations

- **Pretrained model.**
  - The bundle is an "example, not for diagnostic purposes". It was trained on BraTS 2018: 285 cases, mostly
    multi-institutional and skull-stripped, co-registered to SRI24 at 1 mm.
  - It needs exactly these 4 co-registered, skull-stripped sequences. Raw clinical DICOM would need the same
    BraTS preprocessing, which is not implemented.
- **BraTS versions.**
  - Labels changed across editions: BraTS 2017+ merged the old labels 1 and 3 into label 1 (NCR/NET).
  - BraTS 2021+ uses a larger cohort, and BraTS 2023+ relabels ET as 3.
  - Masks with label 3 are flagged as ambiguous and excluded until a mapping is verified.
- **Training overlap.** TCGA-LGG subjects are part of BraTS training data, so the metrics above are likely
  optimistic and are labelled as unverified independence.
- **Reference labels.** GLISTRboost labels are semi-automatic. 62 cases were manually corrected; 3 are
  automated-only and are flagged as such. A reference label is not ground-truth pathology.
- **No clinical validation.** Nothing here has been validated for clinical use. There are no treatment,
  surgery or prognosis outputs.
- **QC vs. confidence.** QC finds technical anomalies only. There is no calibrated AI confidence score.
- **Fine-tuning.** Would need properly licensed training data (e.g. BraTS 2021) with patient-level splits that
  exclude the evaluation cohort, plus an independent test set.

## 12. Demo script (Vietnamese, ~10 minutes)

**Kịch bản trình diễn cho nhà nghiên cứu AI y tế / Vinmec**

1. **Mở đầu (1 phút).** "NeuroGuard 3D là nguyên mẫu nghiên cứu, chạy mô hình SegResNet 3D tiền huấn luyện chính
   thức của MONAI (BraTS 2018) trên MRI não đa chuỗi thật (BraTS-TCGA-LGG, 65 bệnh nhân u thần kinh đệm bậc thấp).
   Chúng tôi chưa fine-tune; mục tiêu là kiểm chứng toàn bộ quy trình kỹ thuật." Chỉ vào khung cảnh báo màu đỏ:
   chỉ dùng cho nghiên cứu, bắt buộc bác sĩ chuyên khoa xem xét.
2. **Chọn ca (30 giây).** Ở thanh bên chọn `TCGA-CS-4942`.
3. **AI Inference (1,5 phút).** Tích "Force re-run", bấm **Run AI Segmentation**. Mô hình chạy thật trên GPU:
   khoảng 0,25–0,4 giây suy luận, khoảng 3 GB VRAM. Nhấn mạnh: kết quả lưu kèm SHA256 checkpoint và revision mô hình.
4. **MRI Viewer (2 phút).** Ba mặt phẳng axial/coronal/sagittal, kéo thanh trượt (ảnh đổi theo ngay khi kéo), đổi chuỗi FLAIR ↔ T1-Gd, chỉnh
   độ mờ, bật "Contour only". Giải thích màu: xanh dương = toàn bộ khối u (WT), cam = lõi u (TC),
   xanh ngọc = vùng ngấm thuốc (ET). Ảnh hiển thị theo quy ước chẩn đoán hình ảnh (bên phải bệnh nhân ở bên trái màn hình).
5. **3D Tumor (1 phút).** Xoay/phóng to khối u 3D trong hệ tọa độ thực (mm), bật/tắt từng vùng, bấm Reset camera.
6. **Measurements (1 phút).** WT ≈ 53,9 cm³, TC ≈ 23,2 cm³, ET ≈ 0,38 cm³; giải thích các vùng lồng nhau (không cộng dồn).
7. **QC & Export (1 phút).** Bảng QC PASS/REVIEW/FAIL (chỉ là kiểm tra kỹ thuật, không phải độ tin cậy lâm sàng).
   Tải NIfTI, CSV, báo cáo HTML tiếng Việt, file STL.
8. **Kết (30 giây).** Nếu được hỏi về độ chính xác: mở báo cáo
   `outputs/brats_africa_eval/reports/evaluation_report.html` (đánh giá zero-shot trên BraTS-Africa). Bước tiếp theo: fine-tune trên H200 với BraTS 2021/2024, chia tập theo bệnh nhân, và kiểm định
   ngoài trên dữ liệu độc lập (ví dụ dữ liệu Vinmec, có phê duyệt đạo đức).

## 13. Project layout

```
app.py                      Streamlit UI (presentation only)
neuroguard/                 config, data_loader, dataset_validation, preprocessing, model, model_registry,
                            inference, postprocessing, measurements, evaluation, quality_control,
                            visualization, reporting, pipeline (shared orchestration)
scripts/                    prepare_dataset, download_model, inspect_data, infer_case, run_batch_inference,
                            evaluate_dataset, benchmark, verify_demo, verify_bundle_equivalence
tests/                      pytest suite (unit + real-data GPU integration + headless app)
assets/model_registry.json  model provenance (bundle itself in assets/monai_bundle/)
data/manifests/             dataset_manifest.csv, dataset_source.json, dataset_validation_details.json
outputs/                    cases/<ID>/, evaluation/, reports/, benchmark/, dataset_qc_summary.csv
```

## 14. Citations and licences

- Data: Bakas S. et al., *Sci. Data* 4:170117 (2017), doi:10.1038/sdata.2017.117; TCIA DOI 10.7937/K9/TCIA.2017.GJQ7R0EF (CC BY 3.0).
- Model: MONAI `brats_mri_segmentation` (Apache-2.0). Myronenko A., "3D MRI brain tumor segmentation using autoencoder regularization", BrainLes 2018.
