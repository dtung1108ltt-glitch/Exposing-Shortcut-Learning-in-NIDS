# Báo cáo Thí nghiệm Kiểm soát Loại TCP Appendices — T15 (`SHOR-16`, CHECKPOINT chờ duyệt)

- **Thời điểm chạy**: `2026-12-17T00:41:20+07:00`
- **Định nghĩa appendices chính**: `H1_primary_csv_tcp_teardown_v1` (chốt tại CHECKPOINT T09, `data/processed/t09_aux/cic_appendices_flags.parquet`, `sha256=e6dc4e30`).
  - Loại **`601,974`** luồng `appendix` khỏi CIC-IDS2017 (`501,150` train + `100,824` test; giữ lại `27,694` luồng `unknown` theo chốt T09).
  - Kích thước mẫu `CIC_no_app`: Train = **`1,514,800`** (từ `2,015,950`), Test = **`403,167`** (từ `503,991`).
  - Giữ nguyên tuyệt đối ranh giới thời gian T08 (`max(Timestamp train) <= min(Timestamp test)` từng lớp), 70 đặc trưng T05, 5 seed `42–46`, siêu tham số cố định T10–T13, `StandardScaler` chỉ fit trên `X_train` sạch (0 rò rỉ).

## 1. Bảng so sánh 3 chiều (AC1): `CIC gốc (T14)` vs `CIC đã loại appendices (T15)` vs `LYCOS (T14)`

| Mô hình | CIC gốc `Macro-F1 (6)` | CIC bỏ app `Macro-F1 (6)` (`95% CI`) | LYCOS `Macro-F1 (6)` | Δ (`Bỏ app − Gốc`) | Lấp khoảng cách `CIC→LYCOS` | CIC gốc `FPR` | CIC bỏ app `FPR` | LYCOS `FPR` | CIC gốc `Bot F1` | CIC bỏ app `Bot F1` | LYCOS `Bot F1` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | 89.81% | **90.78% ± 0.00%** `[90.42%, 91.14%]` | 98.83% | +0.97 pp | +10.7% | 0.2618% | 0.2743% | 0.0190% | 45.68% | 49.46% | 97.67% |
| **LightGBM** | 88.81% | **90.79% ± 0.03%** `[90.37%, 91.14%]` | 99.19% | +1.98 pp | +19.1% | 0.3425% | 0.2766% | 0.0148% | 39.18% | 49.40% | 99.66% |
| **CatBoost** | 89.51% | **90.65% ± 0.03%** `[90.29%, 91.04%]` | 99.11% | +1.14 pp | +11.9% | 0.3660% | 0.2753% | 0.0180% | 47.06% | 49.24% | 99.66% |
| **MLP** | 60.96% | **67.07% ± 0.04%** `[66.62%, 67.60%]` | 83.39% | +6.11 pp | +27.2% | 0.8500% | 0.0610% | 0.0372% | 0.00% | 0.00% | 97.33% |
| **LDA** | 45.54% | **49.60% ± 0.00%** `[49.45%, 49.75%]` | 59.98% | +4.05 pp | +28.1% | 12.6088% | 13.5585% | 4.7755% | 0.00% | 0.00% | 2.23% |
| **QDA** | 47.19% | **61.42% ± 0.00%** `[61.18%, 61.64%]` | 69.10% | +14.23 pp | +65.0% | 28.8685% | 12.9078% | 5.4572% | 0.00% | 0.00% | 16.61% |
| **SVM tuyến tính (SGD, hinge)** | 44.05% | **49.25% ± 0.17%** `[49.03%, 49.13%]` | 57.24% | +5.20 pp | +39.4% | 1.9454% | 1.1176% | 0.3729% | 0.00% | 0.00% | 6.07% |

### Chỉ số bổ sung 3 chiều: Accuracy, Macro-F1 (5 lớp bỏ `Bot`), và MCC

| Mô hình | CIC gốc `Acc` | CIC bỏ app `Acc` | LYCOS `Acc` | CIC gốc `F1(5 bỏ Bot)` | CIC bỏ app `F1(5 bỏ Bot)` | LYCOS `F1(5 bỏ Bot)` | CIC gốc `MCC` | CIC bỏ app `MCC` | LYCOS `MCC` | Lấp khoảng cách `MCC` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | 99.75% | 99.75% | 99.95% | 98.64% | **99.04%** | 99.06% | 99.33% | 99.36% | 99.86% | +5.1% |
| **LightGBM** | 99.69% | 99.75% | 99.95% | 98.73% | **99.06%** | 99.09% | 99.16% | 99.36% | 99.88% | +27.4% |
| **CatBoost** | 99.65% | 99.74% | 99.95% | 97.99% | **98.93%** | 99.00% | 99.06% | 99.34% | 99.87% | +34.8% |
| **MLP** | 98.68% | 99.70% | 99.82% | 73.15% | **80.48%** | 80.60% | 96.40% | 99.22% | 99.54% | +89.9% |
| **LDA** | 83.98% | 85.75% | 96.23% | 54.65% | **59.52%** | 71.53% | 60.72% | 68.77% | 91.35% | +26.3% |
| **QDA** | 77.33% | 89.97% | 95.80% | 56.63% | **73.71%** | 79.60% | 62.80% | 79.84% | 90.46% | +61.6% |
| **SVM tuyến tính (SGD, hinge)** | 91.95% | 98.50% | 99.17% | 52.87% | **59.10%** | 67.48% | 76.87% | 96.16% | 97.89% | +91.8% |

## 2. Ma trận phân rã 2×2 (Tách hiệu ứng *lọc tập Test* khỏi hiệu ứng *làm sạch tập Train*)

> So sánh `B − A` đo hiệu ứng thuần túy của việc loại `100,824` luồng appendix khỏi tập Test (cùng mô hình CIC gốc); so sánh **`C − B`** đo hiệu ứng thực sự của việc huấn luyện lại mô hình trên dữ liệu không có appendices (trên **cùng tập Test sạch `403,167` dòng**).

| Mô hình | `(A)` Tr=Gốc, Te=Gốc `F1(6)` | `(B)` Tr=Gốc, Te=Sạch `F1(6)` | `(C)` Tr=Sạch, Te=Sạch `F1(6)` | `(D)` Tr=Sạch, Te=Gốc `F1(6)` | Hiệu ứng lọc Test `(B−A)` | **Hiệu ứng sạch Train `(C−B)`** | `(B)` `Bot F1` → `(C)` `Bot F1` | `(B)` `FPR` → `(C)` `FPR` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | 89.81% | 90.23% | **90.78%** | 84.20% | +0.42 pp | **+0.55 pp** | 45.92% → 49.46% | 0.3149% → 0.2743% |
| **LightGBM** | 88.81% | 89.16% | **90.79%** | 84.46% | +0.35 pp | **+1.63 pp** | 39.48% → 49.40% | 0.4192% → 0.2766% |
| **CatBoost** | 89.51% | 90.00% | **90.65%** | 83.51% | +0.50 pp | **+0.64 pp** | 47.45% → 49.24% | 0.4453% → 0.2753% |
| **MLP** | 60.96% | 66.89% | **67.07%** | 59.11% | +5.93 pp | **+0.18 pp** | 0.00% → 0.00% | 0.2026% → 0.0610% |
| **LDA** | 45.54% | 47.96% | **49.60%** | 46.31% | +2.42 pp | **+1.64 pp** | 0.00% → 0.00% | 15.3883% → 13.5585% |
| **QDA** | 47.19% | 54.41% | **61.42%** | 55.65% | +7.21 pp | **+7.02 pp** | 0.00% → 0.00% | 13.2042% → 12.9078% |
| **SVM tuyến tính (SGD, hinge)** | 44.05% | 45.82% | **49.25%** | 45.61% | +1.77 pp | **+3.43 pp** | 0.00% → 0.00% | 2.2066% → 1.1176% |

## 3. Phân tích theo lớp cho các mô hình tuyến tính/bậc hai/mượt (`LDA`, `SVM`, `QDA`, `MLP`)

| Mô hình | Lớp (`SUPPORT`: Gốc → Sạch / LYCOS) | CIC gốc `F1` | CIC bỏ app `F1` | LYCOS `F1` | Δ (`Bỏ app − Gốc`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MLP | `Benign` (392,687 → 307,356 / 279,135) | 99.16% | **99.81%** | 99.88% | +0.65 pp |
| MLP | `DoS/DDoS` (75,948 → 61,841 / 54,396) | 97.25% | **99.80%** | 99.89% | +2.55 pp |
| MLP | `PortScan` (31,761 → 31,761 / 32,022) | 99.67% | **99.74%** | 99.82% | +0.07 pp |
| MLP | `Brute Force` (2,767 → 1,404 / 1,393) | 65.64% | **98.44%** | 98.63% | +32.80 pp |
| MLP | `Web Attack` (436 → 413 / 407) | 4.04% | **4.63%** | 4.80% | +0.59 pp |
| MLP | `Bot` (392 → 392 / 147) | 0.00% | **0.00%** | 97.33% | +0.00 pp |
| LDA | `Benign` (392,687 → 307,356 / 279,135) | 89.55% | **90.34%** | 97.47% | +0.79 pp |
| LDA | `DoS/DDoS` (75,948 → 61,841 / 54,396) | 74.98% | **85.66%** | 99.69% | +10.68 pp |
| LDA | `PortScan` (31,761 → 31,761 / 32,022) | 73.62% | **76.79%** | 93.57% | +3.18 pp |
| LDA | `Brute Force` (2,767 → 1,404 / 1,393) | 24.87% | **34.93%** | 55.60% | +10.06 pp |
| LDA | `Web Attack` (436 → 413 / 407) | 10.25% | **9.86%** | 11.33% | -0.39 pp |
| LDA | `Bot` (392 → 392 / 147) | 0.00% | **0.00%** | 2.23% | +0.00 pp |
| QDA | `Benign` (392,687 → 307,356 / 279,135) | 83.12% | **93.09%** | 97.18% | +9.97 pp |
| QDA | `DoS/DDoS` (75,948 → 61,841 / 54,396) | 74.43% | **84.50%** | 92.26% | +10.07 pp |
| QDA | `PortScan` (31,761 → 31,761 / 32,022) | 95.47% | **95.50%** | 98.63% | +0.03 pp |
| QDA | `Brute Force` (2,767 → 1,404 / 1,393) | 13.31% | **78.23%** | 92.73% | +64.93 pp |
| QDA | `Web Attack` (436 → 413 / 407) | 16.82% | **17.20%** | 17.20% | +0.38 pp |
| QDA | `Bot` (392 → 392 / 147) | 0.00% | **0.00%** | 16.61% | +0.00 pp |
| SVM tuyến tính (SGD, hinge) | `Benign` (392,687 → 307,356 / 279,135) | 95.05% | **99.10%** | 99.47% | +4.04 pp |
| SVM tuyến tính (SGD, hinge) | `DoS/DDoS` (75,948 → 61,841 / 54,396) | 72.95% | **98.61%** | 99.63% | +25.65 pp |
| SVM tuyến tính (SGD, hinge) | `PortScan` (31,761 → 31,761 / 32,022) | 96.27% | **96.87%** | 98.45% | +0.60 pp |
| SVM tuyến tính (SGD, hinge) | `Brute Force` (2,767 → 1,404 / 1,393) | 0.05% | **0.93%** | 39.85% | +0.88 pp |
| SVM tuyến tính (SGD, hinge) | `Web Attack` (436 → 413 / 407) | 0.00% | **0.00%** | 0.00% | +0.00 pp |
| SVM tuyến tính (SGD, hinge) | `Bot` (392 → 392 / 147) | 0.00% | **0.00%** | 6.07% | +0.00 pp |

## 4. Ước lượng cảnh báo giả trên 10 triệu sự kiện BENIGN (3 mô hình Boosting)

| Mô hình | CIC gốc `/10M` | CIC bỏ app `/10M` (`95% CI`) | LYCOS `/10M` | Tỷ lệ giảm (`Gốc / Bỏ app`) | Khoảng cách còn lại (`Bỏ app / LYCOS`) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| **XGBoost** | 26,180 | **27,428 ± 0** `[25,570, 29,220]` | 1,900 | 0.95× | 14.44× |
| **LightGBM** | 34,250 | **27,662 ± 27** `[25,800, 29,610]` | 1,480 | 1.24× | 18.69× |
| **CatBoost** | 36,600 | **27,532 ± 634** `[25,830, 29,450]` | 1,800 | 1.33× | 15.30× |

## 5. Kiểm tra độ nhạy theo chốt CHECKPOINT T09 (`H1_zero_data`, bỏ cả `unknown`, và `boundary_tie`)

| Biến thể | Mô hình | `n_train` / `n_test` | `Macro-F1 (6)` | Δ vs `H1_primary` | `FPR` | `Bot F1` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `H1_zero_data` | XGBoost | 1,650,824 / 452,289 | 90.60% | -0.18 pp | 0.2550% | 48.63% |
| `H1_zero_data` | LightGBM | 1,650,824 / 452,289 | 90.80% | +0.05 pp | 0.2471% | 49.46% |
| `H1_zero_data` | CatBoost | 1,650,824 / 452,289 | 90.45% | -0.23 pp | 0.8610% | 49.31% |
| `H1_zero_data` | MLP | 1,650,824 / 452,289 | 66.88% | -0.19 pp | 0.1311% | 0.00% |
| `H1_zero_data` | LDA | 1,650,824 / 452,289 | 46.56% | -3.04 pp | 13.1234% | 0.00% |
| `H1_zero_data` | QDA | 1,650,824 / 452,289 | 59.94% | -1.48 pp | 17.2746% | 0.00% |
| `H1_zero_data` | SVM tuyến tính (SGD, hinge) | 1,650,824 / 452,289 | 44.85% | -4.22 pp | 1.0071% | 0.00% |
| `drop_appendix_and_unknown` | XGBoost | 1,491,652 / 398,621 | 90.73% | -0.05 pp | 0.2741% | 49.39% |
| `drop_appendix_and_unknown` | LightGBM | 1,491,652 / 398,621 | 90.80% | +0.05 pp | 0.2810% | 49.37% |
| `drop_appendix_and_unknown` | CatBoost | 1,491,652 / 398,621 | 90.32% | -0.36 pp | 0.2701% | 47.00% |
| `drop_appendix_and_unknown` | MLP | 1,491,652 / 398,621 | 75.18% | +8.10 pp | 0.3180% | 48.64% |
| `drop_appendix_and_unknown` | LDA | 1,491,652 / 398,621 | 52.80% | +3.20 pp | 10.1560% | 0.00% |
| `drop_appendix_and_unknown` | QDA | 1,491,652 / 398,621 | 61.96% | +0.54 pp | 12.0791% | 0.00% |
| `drop_appendix_and_unknown` | SVM tuyến tính (SGD, hinge) | 1,491,652 / 398,621 | 49.33% | +0.26 pp | 0.7406% | 0.00% |
| `H1_primary_no_boundary_tie_test` | XGBoost | 1,514,800 / 387,358 | 90.72% | -0.06 pp | 0.2748% | 49.46% |
| `H1_primary_no_boundary_tie_test` | LightGBM | 1,514,800 / 387,358 | 90.73% | -0.06 pp | 0.2772% | 49.40% |
| `H1_primary_no_boundary_tie_test` | CatBoost | 1,514,800 / 387,358 | 90.58% | -0.06 pp | 0.2759% | 49.24% |
| `H1_primary_no_boundary_tie_test` | MLP | 1,514,800 / 387,358 | 67.02% | -0.05 pp | 0.0611% | 0.00% |
| `H1_primary_no_boundary_tie_test` | LDA | 1,514,800 / 387,358 | 48.07% | -1.53 pp | 13.5768% | 0.00% |
| `H1_primary_no_boundary_tie_test` | QDA | 1,514,800 / 387,358 | 60.78% | -0.64 pp | 12.9066% | 0.00% |
| `H1_primary_no_boundary_tie_test` | SVM tuyến tính (SGD, hinge) | 1,514,800 / 387,358 | 49.00% | -0.25 pp | 1.1195% | 0.00% |

## 6. Kết luận kiểm chứng giả thuyết & Chẩn đoán nguyên nhân còn lại (AC2)

- **Kết luận chính thức**: **ỦNG HỘ MỘT PHẦN / CHƯA PHỤC HỒI HOÀN TOÀN (loại appendices giúp cải thiện một phần nhưng KHÔNG đủ để đưa các mô hình tuyến tính/bậc hai ngang bằng LYCOS)**.
- **Định lượng mức phục hồi phân tách tuyến tính/bậc hai/mượt (`Macro-F1 6 lớp`)**:
  - `LDA`: `45.54%` → **`49.60%`** (LYCOS `59.98%`; Δ = `+4.05 pp`, lấp `28.08%` khoảng cách; hiệu ứng sạch Train `C−B` = `+1.64 pp`, `FPR`: `12.61%` → `13.56%`).
  - `SVM tuyến tính (SGD, hinge)`: `44.05%` → **`49.25%`** (LYCOS `57.24%`; Δ = `+5.20 pp`, lấp `39.4%` khoảng cách; `C−B` = `+3.43 pp`).
  - `QDA`: `47.19%` → **`61.42%`** (LYCOS `69.10%`; Δ = `+14.23 pp`, lấp `64.95%` khoảng cách; `C−B` = `+7.02 pp`, `FPR`: `28.87%` → `12.91%`).
  - `MLP`: `60.96%` → **`67.07%`** (LYCOS `83.39%`; Δ = `+6.11 pp`, lấp `27.24%` khoảng cách; `C−B` = `+0.18 pp`).
- **Tác động lên 3 mô hình Boosting (`XGBoost`, `LightGBM`, `CatBoost`)**:
  - `XGBoost`: Macro-F1(6) `89.81%` → **`90.78%`** (Bot F1: `45.68%` → `49.46%`, FPR: `0.2618%` → `0.2743%`).
  - `LightGBM`: Macro-F1(6) `88.81%` → **`90.79%`** (Bot F1: `39.18%` → `49.40%`, FPR: `0.3425%` → `0.2766%`).
  - `CatBoost`: Macro-F1(6) `89.51%` → **`90.65%`** (Bot F1: `47.06%` → `49.24%`, FPR: `0.3660%` → `0.2753%`).

### Bằng chứng định lượng về nguyên nhân còn lại sau khi loại appendices (chỉ đo trên `X_train`)
- **Toàn bộ `26` đặc trưng lỗi của CICFlowMeter (T07)** vẫn nằm nguyên trong ma trận 70 cột của `CIC_no_app`:
  - Cột trùng tuyệt đối `Fwd Header Length == Fwd Header Length.1`: **`True`** (100% dòng → QDA `reg_param=0.0` vẫn lỗi `LinAlgError: The covariance matrix of class 0 is not full rank. Increase the value of `reg_param` to reduce the collinearity.`).
  - Sai lệch cờ TCP `SYN Flag Count == Fwd PSH Flags`: **`True`** (100% dòng → mất tín hiệu bắt tay TCP SYN thật).
  - Độ lệch phân phối cực đại & đa cộng tuyến trên `X_train`: `CIC_orig` (rank thiếu `10`, cặp `|r|>=0.999` = `11`, số cột `|skew|>100` = `13`) → `CIC_no_app` (rank thiếu `11`, cặp `|r|>=0.999` = `18`, số cột `|skew|>100` = `11`) vs `LYCOS` (rank thiếu `2`, cặp `|r|>=0.999` = `24`, số cột `|skew|>100` = `15`).
- Các lỗi giá trị âm còn tồn tại trên `X_train` sau khi bỏ appendices:
  - `Flow Duration`: `64` → **`1`** dòng âm (`1.6%` còn lại, min=`-1`).
  - `Flow Bytes/s`: `34` → **`1`** dòng âm (`2.9%` còn lại, min=`-2.6e+08`).
  - `Flow Packets/s`: `64` → **`1`** dòng âm (`1.6%` còn lại, min=`-2e+06`).
  - `Flow IAT Mean`: `64` → **`1`** dòng âm (`1.6%` còn lại, min=`-1`).
  - `Flow IAT Max`: `64` → **`1`** dòng âm (`1.6%` còn lại, min=`-1`).
  - `Flow IAT Min`: `2,045` → **`1,883`** dòng âm (`92.1%` còn lại, min=`-14`).
  - `Fwd IAT Min`: `11` → **`11`** dòng âm (`100.0%` còn lại, min=`-8`).
  - `Fwd Header Length`: `35` → **`35`** dòng âm (`100.0%` còn lại, min=`-3.2e+10`).
  - `Bwd Header Length`: `22` → **`22`** dòng âm (`100.0%` còn lại, min=`-1.1e+09`).
  - `Fwd Header Length.1`: `35` → **`35`** dòng âm (`100.0%` còn lại, min=`-3.2e+10`).
  - `min_seg_size_forward`: `35` → **`35`** dòng âm (`100.0%` còn lại, min=`-5.4e+08`).

## 7. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên
- Ổn định số học trên **`49/49`** mô hình (`35` chính + `14` sensitivity): **`0`** NaN/Inf, **`0`** lá `|value| > 50` (XGB/LGB/CB), **`0`** cảnh báo hội tụ SVM.
- Nhất quán nội bộ `Accuracy/Precision/Recall/F1/MCC` trên **`35/35`** lần chạy chính: **`all_consistent = True`**, `max_abs_diff = 2.22e-16` (`< 1e-9`).
- Thời gian chạy: **`3171.72s`**, RAM đỉnh: **`5247.66 MiB`**, tệp nhãn nén `data/processed/t15_aux/t15_test_ypred.npz`: **`1.47 MiB`** (`sha256=c3d249da`).
- Tổng đĩa `data/raw + data/processed`: **`5.484 / 10.0 GB`** (`<= 10 GB`: `True`), ổ `D:` còn trống: **`24.535 GB`** (`>= 20.0 GB`: `True`).
