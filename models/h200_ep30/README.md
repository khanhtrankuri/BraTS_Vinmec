# Model card: SegResNet 3D fine-tune trên BraTS-GoAT (`h200_ep30`)

> ⚠️ **Chỉ dùng cho nghiên cứu. Không dùng để chẩn đoán hay ra quyết định điều trị.** Mọi kết quả phân đoạn phải được bác sĩ chuyên khoa xem xét.
>
> *Research use only. Not for diagnostic or treatment decisions.*

## 1. Tóm tắt

| Mục | Giá trị |
|---|---|
| Kiến trúc | MONAI `SegResNet` 3D: `blocks_down [1,2,2,4]`, `blocks_up [1,1,1]`, `init_filters 16`, `dropout_prob 0.2`, 4 kênh vào, 3 kênh ra; 4 702 227 tham số |
| Khởi tạo | Bundle MONAI `brats_mri_segmentation` 0.5.4 (pretrained BraTS 2018), SHA256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae` |
| Dữ liệu fine-tune | BraTS 2024 GoAT (Generalizability Across Tumors), 1 351 ca có ground truth; chia theo bệnh nhân: 1 081 train / 270 val (seed 20261205) |
| Checkpoint khuyến nghị | `model_best.pt` = **epoch 25**, chọn theo max mean Dice WT/TC/ET trên GoAT val (chọn trước khi xem dữ liệu ngoài). BraTS-Africa không được dùng ở bất kỳ bước train hay chọn checkpoint nào |
| Mục đích | Phân đoạn u não trên MRI đa chuỗi đã đồng đăng ký và tách sọ, cho nghiên cứu |

## 2. Các file

| File | Nội dung | Kích thước | SHA256 |
|---|---|---|---|
| `model_best.pt` | `state_dict` của mạng, epoch 25 | 18.8 MB | `39d92f2de1ff7858aa14b7109e0f95e153039ba04ae6a6a6d65b183feaba023d` |
| `model_last.pt` | `state_dict`, epoch 30 | 18.8 MB | `f62d9b51560fae5f6d2eac2373992a60709c28ad23ef8ee04413f3d75d562200` |
| `checkpoint_last.pt` | dict `model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `history`, `args`, `best`, dùng để train tiếp | 56.5 MB | `00520757086b4659af9a3485b59422c8b7919110501c9caf7c0dc41cfc5dd812` |
| `train_provenance.json` | recipe, môi trường, lịch sử theo epoch, hash | | |
| `val_history.csv` | loss và metric val theo epoch (val mỗi 5 epoch) | | |
| `val_per_case_epoch{5,10,…,30}.csv` | Dice/HD95/NSD theo từng ca GoAT val | | |

Kiểm tra toàn vẹn sau khi tải:

```bash
sha256sum model_best.pt
```

## 3. Đầu vào, đầu ra và tiền xử lý

- **Đầu vào:** 4 kênh theo đúng thứ tự `[T1c (T1ce), T1n (T1), T2w (T2), T2f (FLAIR)]`. Ảnh NIfTI đã đồng đăng ký, tách sọ, spacing 1 mm, kích thước 240×240×155 như BraTS.
- **Tiền xử lý:** `LoadImaged` (nibabel, **không đổi hướng**) và `NormalizeIntensityd(nonzero=True, channel_wise=True)`, giống bundle 0.5.4.
- **Suy luận đã dùng khi đánh giá:** sliding window `roi_size [240,240,160]`, `overlap 0.5`, `blend_mode constant`, AMP fp16.
- **Đầu ra:** 3 kênh theo thứ tự **[TC, WT, ET]**; sigmoid, ngưỡng ≥ 0.5. Sigmoid **không phải xác suất đã hiệu chuẩn**.
- **Chuyển kênh thành bản đồ nhãn** (pipeline NeuroGuard 3D, ưu tiên ET > TC > WT, nên kết quả luôn lồng nhau ET ⊂ TC ⊂ WT): giá trị xuất ra là `{0 nền, 1 NCR, 2 ED, 4 ET}` theo quy ước **BraTS 2018**.
  - ⚠️ Mask tham chiếu BraTS 2023/2024 dùng `ET = 3`. Phải chuyển đổi quy ước trước khi so sánh.
- **Nhãn khi train:** BraTS-2023 → `TC = {1,3}`, `WT = {1,2,3}`, `ET = {3}`.

Nạp model (PyTorch + MONAI):

```python
import torch
from monai.networks.nets import SegResNet

net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
                in_channels=4, out_channels=3, dropout_prob=0.2)
sd = torch.load("model_best.pt", map_location="cpu", weights_only=True)
net.load_state_dict(sd, strict=True)
net.eval()
```

## 4. Huấn luyện

| Mục | Giá trị |
|---|---|
| Loss | `DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True)` |
| Optimizer | Adam, lr 1e-4, weight_decay 1e-5; `CosineAnnealingLR(T_max=30)` |
| Epoch | 30, mỗi epoch 68 bước; batch hiệu dụng 16 (4 × NVIDIA H200, DDP, 4 mẫu/GPU) |
| Patch | `roi 224×224×144`; bf16 AMP, TF32 |
| Seed | 20261205 |
| Thời gian | khoảng 55 phút (3 306 s) |
| Môi trường | Python 3.10, torch 2.12.1+cu126, MONAI 1.6.2, nibabel 5.4.2 |

## 5. Kết quả

### 5.1 GoAT val (270 ca, epoch 25)

Đây là chính tập dùng để chọn checkpoint, nên kết quả **lạc quan**.

| Vùng | Dice mean | HD95 mean (mm) | NSD mean (τ = 1 mm) |
|---|---|---|---|
| WT | 0.893 | 9.17 | 0.793 |
| TC | 0.883 | 7.05 | 0.831 |
| ET | 0.832 | 6.33 | 0.859 |

### 5.2 Đánh giá ngoài trên BraTS-Africa (146 ca, 6 trung tâm tại Nigeria)

Không dùng dữ liệu Africa để train hay chọn checkpoint. NSD tính với τ = 1 mm.

| Nhóm | Vùng | Dice mean ± SD | Dice median | HD95 median (mm) | NSD median |
|---|---|---|---|---|---|
| Glioma (n = 95) | WT | 0.911 ± 0.095 | 0.943 | 3.74 | 0.756 |
| | TC | 0.818 ± 0.239 | 0.908 | 3.74 | 0.732 |
| | ET | 0.793 ± 0.182 | 0.856 | 3.61 | 0.801 |
| U thần kinh trung ương khác (n = 51, khám phá) | WT | 0.843 ± 0.169 | 0.897 | 6.40 | 0.671 |
| | TC | 0.777 ± 0.254 | 0.881 | 5.51 | 0.649 |
| | ET | 0.762 ± 0.267 | 0.866 | 4.12 | 0.716 |

So với bundle gốc chạy zero-shot trên cùng 95 ca glioma (ghép cặp theo ca, KTC 95 % bootstrap):

| Vùng | Δ Dice [KTC 95 %] | Δ NSD [KTC 95 %] | Δ HD95 trung bình (mm) |
|---|---|---|---|
| WT | +0.028 [+0.015; +0.046] | +0.066 [+0.047; +0.090] | −2.0 |
| TC | +0.022 [+0.004; +0.038] | +0.042 [+0.021; +0.062] | −2.3 |
| ET | +0.030 [+0.015; +0.045] | +0.042 [+0.023; +0.060] | −1.5 |

- Mức cải thiện **nhỏ** so với độ lệch giữa các ca, và đến chủ yếu từ precision chứ không từ độ nhạy.
- Ở nhóm u khác, Dice TC không cải thiện có ý nghĩa.
- Tập holdout (35 ca) cải thiện không kém tập pool (60 ca), nên không thấy dấu hiệu model học thuộc ca Africa.

## 6. Giới hạn đã biết

Các con số dưới đây đo trên BraTS-Africa, mục 5.2.

- **ET bị phân đoạn thiếu có hệ thống:** 43/144 ca thiếu hơn 25 % thể tích ET; sai số thể tích ET median −5.4 cm³. Độ nhạy ET median 0.80, trong khi precision median 0.96.
- **Sai nhãn lõi u (TC) khi WT tốt:** 11/146 ca có TC Dice < 0.5 dù WT Dice ≥ 0.8. Ở các ca có lõi tham chiếu < 2 cm³, model hay gán phù thành NCR (suy ra từ số liệu, chưa đo trực tiếp).
- **Dương tính giả rời rạc** cách xa khối u hơn 10 mm: gặp ở 36/146 ca, phần lớn nhỏ (median 0.33 cm³), tối đa 25 cm³.
- **Thất bại toàn bộ** (WT Dice < 0.5): 4/146 ca, trong đó 3 ca thuộc nhóm u khác.
- **Kém hơn ở u nhỏ và u không phải glioma.**
- **Hướng ảnh:** model không đổi hướng ảnh khi đọc. Dữ liệu GoAT chủ yếu ở hướng LPS (1 303/1 351 ca).
- **Kiểm tra rò rỉ dữ liệu:** trùng lặp GoAT–Africa mới chỉ được loại trừ ở mức bản sao giống hệt về voxel. Nếu GoAT chứa ca Africa đã được xử lý lại thì kiểm tra này không phát hiện được.
- **Chưa đánh giá** trên dữ liệu lâm sàng tại Việt Nam hay ở cơ sở nào khác.

## 7. Giấy phép và trích dẫn

- **Code và trọng số gốc:** bundle MONAI `brats_mri_segmentation` phát hành theo Apache License 2.0. Trọng số trong thư mục này là sản phẩm dẫn xuất.
- **Dữ liệu:** người dùng phải tuân thủ điều khoản sử dụng dữ liệu của BraTS 2018, BraTS 2024 GoAT và BraTS-Africa, đồng thời trích dẫn các công bố mà ban tổ chức yêu cầu, trong đó có:
  - Menze BH et al. *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS).* IEEE TMI, 2015.
  - Bakas S et al. *Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features.* Scientific Data, 2017.
  - Các công bố của BraTS 2024 GoAT và BraTS-Africa theo hướng dẫn trên trang của từng thử thách.
