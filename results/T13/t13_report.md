# Báo cáo Baseline Models (`LR`, `RF`, `MLP`, 5 seed) — T13 (`SHOR-14`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T12:49:42+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T13; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
  - **Chống rò rỉ**: `StandardScaler` chỉ fit trên `X_train` cho `LR` và `MLP`; không dùng tập test để chọn siêu tham số hay early stopping (`early_stopping=False`).
- **Ghi chú phạm vi Jira vs Chỉ thị thực thi (`WARN`)**: Mô tả Jira `SHOR-14` gốc liệt kê 7 baseline (`RF, DT, k-NN, LDA, QDA, SVM, MLP`), trong khi chỉ thị trực tiếp cho `SHOR-14` ấn định chạy 3 baseline (`LR, RF, MLP` × 5 seed `42–46` + 7 bảng). Báo cáo trình bày đầy đủ 3 baseline này kèm bảng đối chiếu giao thức Rosay et al. (AC2) và ghi nhận 5 mô hình còn lại (`DT, k-NN, LDA, QDA, SVM`) tại CHECKPOINT để người dùng quyết định trước `T14`/`T15`.

## Cấu hình cố định từng Baseline (`scikit-learn 1.10.0`, 5 seed `42–46`)
- **LR**: `solver=lbfgs`, `alpha=1.0` (tương đương `C=1.0` trong sklearn 1.10), `max_iter=500`, `tol=1e-3`, `StandardScaler` (fit train-only), multinomial loss.
- **RF**: `n_estimators=100`, `max_depth=20`, `max_features='sqrt'`, `n_jobs=16`, đặc trưng gốc không scale.
- **MLP**: `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=4096`, `learning_rate_init=1e-3`, `max_iter=20`, `tol=1e-4`, `early_stopping=False`, `shuffle=True`, `StandardScaler` (fit train-only).

## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học từng baseline (`numerical_stability_audit.json`)

| Mô hình | Đủ số vòng / cây / hội tụ | Tràn số (RF `|leaf|>50` / LR,MLP `NaN/Inf`) | `Bot` F1 95% CI khác `[0, 0]` (CIC / LYCOS) | `pytest` |
| :--- | :--- | :--- | :--- | :--- |
| **LR** | `True` (`n_iter=[35, 64]` / `max_iter=500`) | `0` NaN/Inf (`max_abs_w=17.2082`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[2.63%, 13.75%]`) | **PASS (73/73)** |
| **RF** | `True` (`10/10` đủ `100/100` cây) | `0` lá `|value|>50` (`[0.0000, 1.0000]`, `0` NaN/Inf) | `True` (CIC `[47.69%, 51.15%]`; LYCOS `[98.99%, 100.00%]`) | **PASS (73/73)** |
| **MLP** | `True` (`n_iter=[20]` / `max_iter=20`) | `0` NaN/Inf (`max_abs_w=3.9842`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[97.67%, 100.00%]`) | **PASS (73/73)** |

## 2. Bảng kết quả 5 seed từng baseline (`mean ± std`, đơn vị %)

| Mô hình | Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LR** | **CIC-IDS2017** | **46.19% ± 0.00%** | 94.09% ± 0.00% | 93.89% ± 0.00% | 83.48% ± 0.00% | 2.50% ± 0.00% | 96.31% ± 0.00% | 85.02% ± 0.00% | 95.82% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** |
| **LR** | **LYCOS-IDS2017** | **67.37% ± 0.00%** | 99.52% ± 0.00% | 99.45% ± 0.00% | 98.79% ± 0.00% | 0.33% ± 0.00% | 99.70% ± 0.00% | 99.71% ± 0.00% | 98.74% ± 0.00% | 94.03% ± 0.00% | 4.31% ± 0.00% | **7.74% ± 0.00%** |
| **RF** | **CIC-IDS2017** | **90.29% ± 0.04%** | 99.76% ± 0.00% | 99.80% ± 0.00% | 99.34% ± 0.01% | 0.24% ± 0.00% | 99.85% ± 0.00% | 99.84% ± 0.00% | 99.84% ± 0.00% | 98.69% ± 0.10% | 94.30% ± 0.07% | **49.21% ± 0.26%** |
| **RF** | **LYCOS-IDS2017** | **99.36% ± 0.02%** | 99.96% ± 0.00% | 99.96% ± 0.00% | 99.90% ± 0.00% | 0.01% ± 0.00% | 99.98% ± 0.00% | 99.97% ± 0.00% | 99.90% ± 0.00% | 99.07% ± 0.02% | 97.56% ± 0.11% | **99.66% ± 0.00%** |
| **MLP** | **CIC-IDS2017** | **60.96% ± 0.27%** | 98.68% ± 0.31% | 98.56% ± 0.30% | 96.40% ± 0.81% | 0.85% ± 0.40% | 99.16% ± 0.20% | 97.25% ± 0.95% | 99.67% ± 0.04% | 65.64% ± 0.51% | 4.04% ± 0.99% | **0.00% ± 0.00%** |
| **MLP** | **LYCOS-IDS2017** | **83.39% ± 0.39%** | 99.82% ± 0.01% | 99.77% ± 0.01% | 99.54% ± 0.01% | 0.04% ± 0.00% | 99.88% ± 0.00% | 99.89% ± 0.01% | 99.82% ± 0.03% | 98.63% ± 0.09% | 4.80% ± 0.00% | **97.33% ± 2.38%** |

## 3. Bảng Bootstrap 95% CI cho F1 lớp `Bot` từng baseline (Stratified, `n=1,000`, `random_state=42`, seed 42)

| Mô hình | Bộ dữ liệu | `n_test` (`Bot`) | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI | TP / FN / FP (seed 42) | Macro-F1 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **LR** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=2803` | `[46.14%, 46.24%]` |
| **LR** | **LYCOS-IDS2017** | 147 | **7.74%** | 2.63% | 13.75% | 11.12 pp | `TP=6, FN=141, FP=2` | `[66.36%, 68.40%]` |
| **RF** | **CIC-IDS2017** | 392 | **49.43%** | 47.69% | 51.15% | 3.46 pp | `TP=391, FN=1, FP=799` | `[89.90%, 90.70%]` |
| **RF** | **LYCOS-IDS2017** | 147 | **99.66%** | 98.99% | 100.00% | 1.01 pp | `TP=147, FN=0, FP=1` | `[99.15%, 99.57%]` |
| **MLP** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=36` | `[60.38%, 61.27%]` |
| **MLP** | **LYCOS-IDS2017** | 147 | **98.99%** | 97.67% | 100.00% | 2.33 pp | `TP=147, FN=0, FP=3` | `[83.17%, 84.22%]` |

## 4. Bảng Sensitivity check `boundary_tie` từng baseline (`boundary_tie_rows.parquet=61d3a2ad`)

| Mô hình | Bộ dữ liệu | Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **LR** | CIC (`503,991->487,083`) | `f1_macro` | 46.1915% | 45.8133% | -0.3782 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_micro` | 94.0888% | 94.0790% | -0.0098 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_weighted` | 93.8931% | 93.8899% | -0.0032 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_Benign` | 96.3137% | 96.4220% | +0.1083 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 85.0164% | 84.5396% | -0.4768 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_PortScan` | 95.8192% | 93.9182% | -1.9010 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 0.0000% | 0.0000% | +0.0000 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 0.0000% | 0.0000% | +0.0000 pp |
| **LR** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **LR** | LYCOS (`367,500->367,500`; `0` dòng biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **RF** | CIC (`503,991->487,083`) | `f1_macro` | 90.2882% | 90.2245% | -0.0637 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_micro` | 99.7559% | 99.7485% | -0.0074 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_weighted` | 99.7955% | 99.7895% | -0.0061 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Benign` | 99.8482% | 99.8485% | +0.0003 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 99.8355% | 99.8258% | -0.0097 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.8449% | 99.7655% | -0.0793 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 98.6891% | 98.6850% | -0.0041 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 94.2980% | 94.0087% | -0.2893 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Bot` | 49.2136% | 49.2136% | +0.0000 pp |
| **RF** | LYCOS (`367,500->367,500`; `0` dòng biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **MLP** | CIC (`503,991->487,083`) | `f1_macro` | 60.9592% | 60.8724% | -0.0868 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_micro` | 98.6782% | 98.6450% | -0.0332 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_weighted` | 98.5619% | 98.5283% | -0.0336 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Benign` | 99.1618% | 99.1680% | +0.0061 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 97.2493% | 97.0601% | -0.1892 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.6651% | 99.4941% | -0.1710 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 65.6398% | 65.6634% | +0.0236 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 4.0390% | 3.8487% | -0.1902 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **MLP** | LYCOS (`367,500->367,500`; `0` dòng biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |

## 5. Bảng so sánh 4 chiều đầy đủ — CIC-IDS2017 (Baseline tốt nhất: **`RF`**)

| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | Baseline tốt nhất: `RF` (`T13`) | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.81% ± 0.00% | 88.81% ± 1.10% | 89.51% ± 0.23% | **90.29% ± 0.04%** | **Baseline(RF)** |
| `f1_micro` | 99.75% ± 0.00% | 99.69% ± 0.06% | 99.65% ± 0.10% | **99.76% ± 0.00%** | **Baseline(RF)** |
| `f1_weighted` | 99.80% ± 0.00% | 99.77% ± 0.04% | 99.70% ± 0.10% | **99.80% ± 0.00%** | **XGBoost** |
| `mcc` | 99.33% ± 0.00% | 99.16% ± 0.17% | 99.06% ± 0.26% | **99.34% ± 0.01%** | **Baseline(RF)** |
| `fpr` | 0.26% ± 0.00% | 0.34% ± 0.08% | 0.37% ± 0.13% | **0.24% ± 0.00%** | **Baseline(RF)** |
| `f1_Benign` | 99.85% ± 0.00% | 99.81% ± 0.04% | 99.78% ± 0.06% | **99.85% ± 0.00%** | **Baseline(RF)** |
| `f1_DoS_DDoS` | 99.90% ± 0.00% | 99.90% ± 0.00% | 99.55% ± 0.30% | **99.84% ± 0.00%** | **LightGBM** |
| `f1_PortScan` | 99.85% ± 0.00% | 99.85% ± 0.00% | 99.83% ± 0.00% | **99.84% ± 0.00%** | **XGBoost** |
| `f1_Brute_Force` | 99.29% ± 0.00% | 99.24% ± 0.03% | 98.87% ± 0.02% | **98.69% ± 0.10%** | **XGBoost** |
| `f1_Web_Attack` | 94.33% ± 0.00% | 94.88% ± 0.48% | 91.94% ± 0.80% | **94.30% ± 0.07%** | **LightGBM** |
| `f1_Bot` | 45.68% ± 0.00% | 39.18% ± 6.41% | 47.06% ± 1.28% | **49.21% ± 0.26%** | **Baseline(RF)** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 46.58% `[44.93%, 48.10%]` | 47.34% `[45.66%, 48.97%]` | **49.43% `[47.69%, 51.15%]`** | **Baseline(RF)** |

## 6. Bảng so sánh 4 chiều đầy đủ — LYCOS-IDS2017 (Baseline tốt nhất: **`RF`**)

| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | Baseline tốt nhất: `RF` (`T13`) | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.83% ± 0.00% | 99.19% ± 0.03% | 99.11% ± 0.09% | **99.36% ± 0.02%** | **Baseline(RF)** |
| `f1_micro` | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.96% ± 0.00%** | **Baseline(RF)** |
| `f1_weighted` | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.96% ± 0.00%** | **Baseline(RF)** |
| `mcc` | 99.86% ± 0.00% | 99.88% ± 0.00% | 99.87% ± 0.01% | **99.90% ± 0.00%** | **Baseline(RF)** |
| `fpr` | 0.02% ± 0.00% | 0.01% ± 0.00% | 0.02% ± 0.00% | **0.01% ± 0.00%** | **Baseline(RF)** |
| `f1_Benign` | 99.97% ± 0.00% | 99.97% ± 0.00% | 99.97% ± 0.00% | **99.98% ± 0.00%** | **Baseline(RF)** |
| `f1_DoS_DDoS` | 99.93% ± 0.00% | 99.94% ± 0.01% | 99.94% ± 0.01% | **99.97% ± 0.00%** | **Baseline(RF)** |
| `f1_PortScan` | 99.89% ± 0.00% | 99.89% ± 0.00% | 99.88% ± 0.01% | **99.90% ± 0.00%** | **Baseline(RF)** |
| `f1_Brute_Force` | 98.54% ± 0.00% | 99.02% ± 0.04% | 98.87% ± 0.18% | **99.07% ± 0.02%** | **Baseline(RF)** |
| `f1_Web_Attack` | 96.98% ± 0.00% | 96.64% ± 0.14% | 96.35% ± 0.64% | **97.56% ± 0.11%** | **Baseline(RF)** |
| `f1_Bot` | 97.67% ± 0.00% | 99.66% ± 0.00% | 99.66% ± 0.00% | **99.66% ± 0.00%** | **LightGBM/CatBoost/Baseline(RF)** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 99.66% `[98.99%, 100.00%]` | 99.66% `[98.99%, 100.00%]` | **99.66% `[98.99%, 100.00%]`** | **LightGBM/CatBoost/Baseline(RF)** |

## 7. Bảng tài nguyên thực thi 4 chiều & Ngân sách đĩa

| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost `lr=0.1` (`T12`, GPU) | Baselines `LR+RF+MLP` (`T13`, CPU) |
| :--- | ---: | ---: | ---: | ---: |
| Thời gian chạy | 323.71s | 1294.39s | 209.37s | **2351.95s** |
| RAM đỉnh (`PeakWorkingSetSize`) | 2787.75 MiB | 2723.76 MiB | 3214.53 MiB | **3403.6 MiB** |
| Dung lượng aux + results | 133.49 + 0.016 MiB | 155.03 + 0.043 MiB | 117.37 + 0.046 MiB | **358.42 + 0.06 MiB** |
| Tổng `data/raw + data/processed` | 6.041 / 10 GB | 6.192 / 10 GB | 6.421 / 10 GB | **6.772 / 10 GB (`<=10 GB: True`)** |
| Ổ `D:` còn trống | 24.048 GB | 23.889 GB | 23.657 GB | **23.302 GB (`>=20 GB: True`)** |

## 8. Bảng đối chiếu giao thức với Rosay và cộng sự (2022) — Jira AC2 (`rosay_protocol_comparison.csv`)

| Mô hình | Bộ dữ liệu | Tự đo `F1_macro` (T13) | Tự đo `Accuracy` | Tự đo `FPR` | Báo cáo Rosay et al. (2022) | Ghi chú lệch giao thức (`F5`) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **LR** | CIC-IDS2017 | 46.19% ± 0.00% | 94.09% ± 0.00% | 2.5033% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **MLP** | CIC-IDS2017 | 60.96% ± 0.27% | 98.68% ± 0.31% | 0.8500% ± 0.4026% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **RF** | CIC-IDS2017 | 90.29% ± 0.04% | 99.76% ± 0.00% | 0.2359% ± 0.0008% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **LR** | LYCOS-IDS2017 | 67.37% ± 0.00% | 99.52% ± 0.00% | 0.3310% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **MLP** | LYCOS-IDS2017 | 83.39% ± 0.39% | 99.82% ± 0.01% | 0.0372% ± 0.0027% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **RF** | LYCOS-IDS2017 | 99.36% ± 0.02% | 99.96% ± 0.00% | 0.0056% ± 0.0009% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/ngẫu nhiên cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |

