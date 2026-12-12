# Báo cáo Đầy đủ 8 Baseline Models (`LR`, `RF`, `MLP`, `DT`, `k-NN`, `LDA`, `QDA`, `SVM`, 5 seed) — T13 (`SHOR-14`, CHECKPOINT mới)

- **Thời điểm cập nhật**: `2026-12-12T13:49:43+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T13; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
  - **Chống rò rỉ**: `StandardScaler` chỉ fit trên `X_train` cho `LR`, `MLP`, `LDA`, `QDA`, `SVM`, `k-NN`; `RF` và `DT` dùng đặc trưng gốc; không dùng tập test chọn siêu tham số hay early stopping.

## Ghi chú CIC Bot F1 = 0% trên LR/MLP
- **Bot F1 = 0% trên CIC chưa phân biệt được hiệu ứng dịch phân phối theo thời gian và hiệu ứng đặc trưng lỗi; cần đối chứng 5-Fold (xem T14).** Không dùng kết quả này làm bằng chứng cho RQ2. Các trọng số đều hữu hạn (`0` NaN/Inf, không phải lỗi tràn số); trên LYCOS-IDS2017 cùng cấu hình, `LR` đạt `Bot F1 = 7.74% [2.63%, 13.75%]` và `MLP` đạt `Bot F1 = 98.99% [97.67%, 100.00%]`.

## Sai lệch so với báo cáo (`DISCREPANCY-T13-RQ1-MACRO-F1-GAP`, chuyển T22)
- So với báo cáo hiện tại, Macro-F1 6 lớp tự đo thấp hơn rất nhiều ở nhiều nhóm mô hình (làm thay đổi kết luận RQ1 của báo cáo, chuyển xử lý cho `T22`/`SHOR-23`):
  - **Boosting trên CIC**: báo cáo `99.86–99.89%`, tự đo `88.81–89.81%` (`XGB 89.81%`, `CB 89.51%`, `LGB 88.81%`).
  - **RF trên CIC**: báo cáo `99.90%`, tự đo `90.29% ± 0.04%`.
  - **Baseline tuyến tính trên LYCOS**: `LDA` báo cáo `96.69%`, tự đo `59.98% ± 0.00%`; `SVM tuyến tính (SGD, hinge)` báo cáo `99.51%`, tự đo `57.24% ± 3.74%`.
- **Giả thuyết nguyên nhân**: lớp `Bot` ở tập test rất ít (`392` CIC / `147` LYCOS) và lệch phân phối theo thời gian; khác giao thức chia tập 6 lớp theo thời gian so với Rosay và cộng sự (`results/T13/discrepancy_t13_rq1_gap.json`).

## Xác nhận giao thức siêu tham số & Quyết định kỹ thuật (`QDA`, `LR`, `RF`, `DT`, `k-NN`)
- **Siêu tham số cố định trước (`a priori`, KHÔNG chọn bằng validation hay tập test)**: `RF` (`n_estimators=100, max_depth=20, max_features=sqrt`), `DT` (`max_depth=20, criterion=gini`), `k-NN` (`n_neighbors=5, algorithm=brute, metric=euclidean`).
- **DECISION `QDA` (`reg_param=0.01`)**: chọn **chỉ trên `X_train`** (không chạm `X_test`) vì `reg_param=0.0` và `reg_param=1e-4` gây `LinAlgError` (ma trận hiệp phương sai lớp 0 không đầy hạng trong `sklearn 1.10`) do các cột trùng tuyệt đối trên CIC (`Fwd Header Length.1 == Fwd Header Length`).
- **Hội tụ `LR`**: **`0/10` lần chạy không hội tụ** (`5/5` seed CIC hội tụ tại vòng `64/500`; `5/5` seed LYCOS hội tụ tại vòng `35/500`, `0` `ConvergenceWarning`).
- **Trạng thái AC2 (`PARTIAL` — đã duyệt ngoại lệ)**: PDF Rosay et al. (2022) bị chặn Anubis PoW; trong `rosay_protocol_comparison.csv`, cột `rosay_2022_reported` ghi rõ `[chưa xác minh]` và cột `public_substitute_source` nêu rõ nguồn công khai thay thế (`lycos-ids.univ-lemans.fr/result-lycos.html` & `README.md`).

## Bổ sung baseline
- Theo quyết định duyệt CHECKPOINT phương án `(ii)` của người dùng, đã giữ nguyên toàn bộ 30 mô hình `LR`, `RF`, `MLP` đã chạy và bổ sung **5 baseline còn lại: `DT`, `k-NN`, `LDA`, `QDA`, `SVM`** (50 mô hình mới, tổng **80 mô hình** cho đủ 8 baseline) trên cùng split T08 và 5 seed `42–46` nhằm đáp ứng trọn vẹn mô tả Jira `SHOR-14` gốc và chuẩn bị dữ liệu đầu vào cho `T14` (`RQ1` cần `LDA`/`DT`) và `T15` (thí nghiệm loại appendices cần `LDA`, `SVM`, `QDA`, `MLP`).
- **Cấu hình cố định 8 baseline (`scikit-learn 1.10.0`)**:
  - `LR`: `solver=lbfgs`, `alpha=1.0` (`C=1.0`), `max_iter=500`, `tol=1e-3`, `StandardScaler` (train-only).
  - `RF`: `n_estimators=100`, `max_depth=20`, `max_features='sqrt'`, `n_jobs=16` (raw).
  - `MLP`: `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=4096`, `max_iter=20`, `early_stopping=False`, `StandardScaler` (train-only).
  - `DT`: `max_depth=20`, `criterion='gini'` (raw).
  - `k-NN`: `n_neighbors=5`, `algorithm='brute'`, `metric='euclidean'`, `weights='uniform'`, `n_jobs=16`, `StandardScaler` (train-only; tất định giữa 5 seed, không nhân bản `X_train` ra đĩa).
  - `LDA`: `solver='svd'`, `StandardScaler` (train-only).
  - `QDA`: `reg_param=0.01`, `tol=1e-4`, `StandardScaler` (train-only; `reg_param=0.01` cần thiết trong `sklearn 1.10` vì cột trùng `Fwd Header Length.1` gây lỗi ma trận suy biến `LinAlgError` ở `reg_param=0.0`).
  - `SVM tuyến tính (SGD, hinge)`: `SGDClassifier(loss='hinge', penalty='l2', alpha=1e-4, max_iter=100, tol=1e-3, n_jobs=16)` (Linear SVM song song, `StandardScaler` train-only).

## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học cho 8 baseline (`numerical_stability_audit.json`)

| Mô hình | Đủ số vòng / cây / hội tụ | Kiểm tra tràn số / hội tụ | `Bot` F1 95% CI khác `[0, 0]` (CIC / LYCOS) | `pytest` |
| :--- | :--- | :--- | :--- | :--- |
| **LR** | `True` (`0/10` không hội tụ: CIC `64/500`, LYCOS `35/500`) | `0` NaN/Inf (`max_abs_w=17.2082`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[2.63%, 13.75%]`) | **PASS (73/73)** |
| **RF** | `True` (`10/10` đủ `100/100` cây) | `0` lá `|value|>50` (`[0.0000, 1.0000]`, `0` NaN/Inf) | `True` (CIC `[47.69%, 51.15%]`; LYCOS `[98.99%, 100.00%]`) | **PASS (73/73)** |
| **MLP** | `True` (`n_iter=[20]` / `20`) | `0` NaN/Inf (`max_abs_w=3.9842`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[97.67%, 100.00%]`) | **PASS (73/73)** |
| **DT** | `True` (`10/10` cây, `depth=[20]` <= `20`) | `0` lá `|value|>50` (`[0.0000, 1.0000]`, `0` NaN/Inf) | `True` (CIC `[47.14%, 50.22%]`; LYCOS `[98.99%, 100.00%]`) | **PASS (73/73)** |
| **k-NN** | `True` (exact `k=5`, `algorithm='brute'`) | Không có weight; `0` NaN/Inf scaler & xác suất | `True` (CIC `[45.11%, 48.34%]`; LYCOS `[96.39%, 99.32%]`) | **PASS (73/73)** |
| **LDA** | `True` (`solver='svd'` giải tích) | `0` NaN/Inf (`max_abs_w=3878.7151`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[0.90%, 3.59%]`) | **PASS (73/73)** |
| **QDA** | `True` (`reg_param=0.01` giải tích) | `0` NaN/Inf tham số & xác suất (`max_abs_w=754.7968`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[15.90%, 17.36%]`) | **PASS (73/73)** |
| **SVM tuyến tính (SGD, hinge)** | `True` (`n_iter=[18, 19, 20, 22, 24, 27, 28, 29]` / `100`) | `0` ConvergenceWarning (`0`), `0` NaN/Inf (`max_abs_w=303.6689`) | `False` (CIC `[0.00%, 0.00%]`; LYCOS `[1.35%, 10.32%]`) | **PASS (73/73)** |

## 2. Bảng kết quả 5 seed cho 8 baseline (`mean ± std`, đơn vị %)

| Mô hình | Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LR** | **CIC-IDS2017** | **46.19% ± 0.00%** | 94.09% ± 0.00% | 93.89% ± 0.00% | 83.48% ± 0.00% | 2.50% ± 0.00% | 96.31% ± 0.00% | 85.02% ± 0.00% | 95.82% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** |
| **LR** | **LYCOS-IDS2017** | **67.37% ± 0.00%** | 99.52% ± 0.00% | 99.45% ± 0.00% | 98.79% ± 0.00% | 0.33% ± 0.00% | 99.70% ± 0.00% | 99.71% ± 0.00% | 98.74% ± 0.00% | 94.03% ± 0.00% | 4.31% ± 0.00% | **7.74% ± 0.00%** |
| **RF** | **CIC-IDS2017** | **90.29% ± 0.04%** | 99.76% ± 0.00% | 99.80% ± 0.00% | 99.34% ± 0.01% | 0.24% ± 0.00% | 99.85% ± 0.00% | 99.84% ± 0.00% | 99.84% ± 0.00% | 98.69% ± 0.10% | 94.30% ± 0.07% | **49.21% ± 0.26%** |
| **RF** | **LYCOS-IDS2017** | **99.36% ± 0.02%** | 99.96% ± 0.00% | 99.96% ± 0.00% | 99.90% ± 0.00% | 0.01% ± 0.00% | 99.98% ± 0.00% | 99.97% ± 0.00% | 99.90% ± 0.00% | 99.07% ± 0.02% | 97.56% ± 0.11% | **99.66% ± 0.00%** |
| **MLP** | **CIC-IDS2017** | **60.96% ± 0.27%** | 98.68% ± 0.31% | 98.56% ± 0.30% | 96.40% ± 0.81% | 0.85% ± 0.40% | 99.16% ± 0.20% | 97.25% ± 0.95% | 99.67% ± 0.04% | 65.64% ± 0.51% | 4.04% ± 0.99% | **0.00% ± 0.00%** |
| **MLP** | **LYCOS-IDS2017** | **83.39% ± 0.39%** | 99.82% ± 0.01% | 99.77% ± 0.01% | 99.54% ± 0.01% | 0.04% ± 0.00% | 99.88% ± 0.00% | 99.89% ± 0.01% | 99.82% ± 0.03% | 98.63% ± 0.09% | 4.80% ± 0.00% | **97.33% ± 2.38%** |
| **DT** | **CIC-IDS2017** | **90.10% ± 0.19%** | 99.50% ± 0.34% | 99.55% ± 0.34% | 98.67% ± 0.91% | 0.57% ± 0.44% | 99.69% ± 0.22% | 99.03% ± 1.12% | 99.85% ± 0.00% | 98.69% ± 0.15% | 94.67% ± 0.52% | **48.70% ± 0.10%** |
| **DT** | **LYCOS-IDS2017** | **98.90% ± 0.13%** | 99.94% ± 0.00% | 99.94% ± 0.00% | 99.86% ± 0.00% | 0.02% ± 0.00% | 99.97% ± 0.00% | 99.94% ± 0.01% | 99.86% ± 0.00% | 98.51% ± 0.16% | 95.84% ± 0.41% | **99.26% ± 0.55%** |
| **k-NN** | **CIC-IDS2017** | **89.46% ± 0.00%** | 99.70% ± 0.00% | 99.75% ± 0.00% | 99.19% ± 0.00% | 0.28% ± 0.00% | 99.81% ± 0.00% | 99.79% ± 0.00% | 99.78% ± 0.00% | 97.71% ± 0.00% | 93.03% ± 0.00% | **46.64% ± 0.00%** |
| **k-NN** | **LYCOS-IDS2017** | **98.83% ± 0.00%** | 99.92% ± 0.00% | 99.92% ± 0.00% | 99.79% ± 0.00% | 0.03% ± 0.00% | 99.95% ± 0.00% | 99.91% ± 0.00% | 99.74% ± 0.00% | 98.55% ± 0.00% | 96.80% ± 0.00% | **98.00% ± 0.00%** |
| **LDA** | **CIC-IDS2017** | **45.54% ± 0.00%** | 83.98% ± 0.00% | 85.86% ± 0.00% | 60.72% ± 0.00% | 12.61% ± 0.00% | 89.55% ± 0.00% | 74.98% ± 0.00% | 73.62% ± 0.00% | 24.87% ± 0.00% | 10.25% ± 0.00% | **0.00% ± 0.00%** |
| **LDA** | **LYCOS-IDS2017** | **59.98% ± 0.00%** | 96.23% ± 0.00% | 97.17% ± 0.00% | 91.35% ± 0.00% | 4.78% ± 0.00% | 97.47% ± 0.00% | 99.69% ± 0.00% | 93.57% ± 0.00% | 55.60% ± 0.00% | 11.33% ± 0.00% | **2.23% ± 0.00%** |
| **QDA** | **CIC-IDS2017** | **47.19% ± 0.00%** | 77.33% ± 0.00% | 82.08% ± 0.00% | 62.80% ± 0.00% | 28.87% ± 0.00% | 83.12% ± 0.00% | 74.43% ± 0.00% | 95.47% ± 0.00% | 13.31% ± 0.00% | 16.82% ± 0.00% | **0.00% ± 0.00%** |
| **QDA** | **LYCOS-IDS2017** | **69.10% ± 0.00%** | 95.80% ± 0.00% | 96.44% ± 0.00% | 90.46% ± 0.00% | 5.46% ± 0.00% | 97.18% ± 0.00% | 92.26% ± 0.00% | 98.63% ± 0.00% | 92.73% ± 0.00% | 17.20% ± 0.00% | **16.61% ± 0.00%** |
| **SVM tuyến tính (SGD, hinge)** | **CIC-IDS2017** | **44.05% ± 0.05%** | 91.95% ± 0.05% | 91.12% ± 0.05% | 76.87% ± 0.14% | 1.95% ± 0.06% | 95.05% ± 0.03% | 72.95% ± 0.14% | 96.27% ± 0.18% | 0.05% ± 0.05% | 0.00% ± 0.00% | **0.00% ± 0.00%** |
| **SVM tuyến tính (SGD, hinge)** | **LYCOS-IDS2017** | **57.24% ± 3.74%** | 99.17% ± 0.09% | 99.03% ± 0.13% | 97.89% ± 0.23% | 0.37% ± 0.01% | 99.47% ± 0.06% | 99.63% ± 0.02% | 98.45% ± 0.04% | 39.85% ± 22.23% | 0.00% ± 0.00% | **6.07% ± 0.70%** |

> *Ghi chú mô hình tất định*: `± 0.00` ở các mô hình tất định (`k-NN`, `LR`, `LDA`, `QDA`, và `XGBoost hist`) không phản ánh độ bất định thống kê; cần dùng khoảng tin cậy bootstrap (95% CI) thay thế khi so sánh.

## 3. Bảng Bootstrap 95% CI cho `Bot` F1 của 8 baseline (Stratified `n=1,000`, `random_state=42`, seed 42)

| Mô hình | Bộ dữ liệu | `n_test` (`Bot`) | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI | TP / FN / FP (seed 42) | Macro-F1 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **LR** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=2803` | `[46.14%, 46.24%]` |
| **LR** | **LYCOS-IDS2017** | 147 | **7.74%** | 2.63% | 13.75% | 11.12 pp | `TP=6, FN=141, FP=2` | `[66.36%, 68.40%]` |
| **RF** | **CIC-IDS2017** | 392 | **49.43%** | 47.69% | 51.15% | 3.46 pp | `TP=391, FN=1, FP=799` | `[89.90%, 90.70%]` |
| **RF** | **LYCOS-IDS2017** | 147 | **99.66%** | 98.99% | 100.00% | 1.01 pp | `TP=147, FN=0, FP=1` | `[99.15%, 99.57%]` |
| **MLP** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=36` | `[60.38%, 61.27%]` |
| **MLP** | **LYCOS-IDS2017** | 147 | **98.99%** | 97.67% | 100.00% | 2.33 pp | `TP=147, FN=0, FP=3` | `[83.17%, 84.22%]` |
| **DT** | **CIC-IDS2017** | 392 | **48.58%** | 47.14% | 50.22% | 3.08 pp | `TP=392, FN=0, FP=830` | `[89.59%, 90.31%]` |
| **DT** | **LYCOS-IDS2017** | 147 | **99.66%** | 98.99% | 100.00% | 1.01 pp | `TP=147, FN=0, FP=1` | `[98.65%, 99.19%]` |
| **k-NN** | **CIC-IDS2017** | 392 | **46.64%** | 45.11% | 48.34% | 3.23 pp | `TP=392, FN=0, FP=897` | `[89.07%, 89.90%]` |
| **k-NN** | **LYCOS-IDS2017** | 147 | **98.00%** | 96.39% | 99.32% | 2.93 pp | `TP=147, FN=0, FP=6` | `[98.49%, 99.14%]` |
| **LDA** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=12139` | `[45.37%, 45.72%]` |
| **LDA** | **LYCOS-IDS2017** | 147 | **2.23%** | 0.90% | 3.59% | 2.68 pp | `TP=10, FN=137, FP=739` | `[59.68%, 60.29%]` |
| **QDA** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=20159` | `[47.08%, 47.30%]` |
| **QDA** | **LYCOS-IDS2017** | 147 | **16.61%** | 15.90% | 17.36% | 1.46 pp | `TP=147, FN=0, FP=1476` | `[68.90%, 69.31%]` |
| **SVM tuyến tính (SGD, hinge)** | **CIC-IDS2017** | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `TP=0, FN=392, FP=0` | `[44.00%, 44.12%]` |
| **SVM tuyến tính (SGD, hinge)** | **LYCOS-IDS2017** | 147 | **5.30%** | 1.35% | 10.32% | 8.97 pp | `TP=4, FN=143, FP=0` | `[56.89%, 58.66%]` |

## 4. Bảng Sensitivity check `boundary_tie` cho 8 baseline (`boundary_tie_rows.parquet=61d3a2ad`)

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
| **LR** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **RF** | CIC (`503,991->487,083`) | `f1_macro` | 90.2882% | 90.2245% | -0.0637 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_micro` | 99.7559% | 99.7485% | -0.0074 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_weighted` | 99.7955% | 99.7895% | -0.0061 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Benign` | 99.8482% | 99.8485% | +0.0003 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 99.8355% | 99.8258% | -0.0097 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.8449% | 99.7655% | -0.0793 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 98.6891% | 98.6850% | -0.0041 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 94.2980% | 94.0087% | -0.2893 pp |
| **RF** | CIC (`503,991->487,083`) | `f1_Bot` | 49.2136% | 49.2136% | +0.0000 pp |
| **RF** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **MLP** | CIC (`503,991->487,083`) | `f1_macro` | 60.9592% | 60.8724% | -0.0868 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_micro` | 98.6782% | 98.6450% | -0.0332 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_weighted` | 98.5619% | 98.5283% | -0.0336 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Benign` | 99.1618% | 99.1680% | +0.0061 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 97.2493% | 97.0601% | -0.1892 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.6651% | 99.4941% | -0.1710 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 65.6398% | 65.6634% | +0.0236 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 4.0390% | 3.8487% | -0.1902 pp |
| **MLP** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **MLP** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **DT** | CIC (`503,991->487,083`) | `f1_macro` | 90.1020% | 90.0327% | -0.0693 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_micro` | 99.5035% | 99.4872% | -0.0162 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_weighted` | 99.5472% | 99.5327% | -0.0145 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_Benign` | 99.6853% | 99.6853% | +0.0000 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 99.0296% | 98.9607% | -0.0689 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.8465% | 99.7680% | -0.0785 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 98.6894% | 98.6778% | -0.0116 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 94.6654% | 94.4084% | -0.2570 pp |
| **DT** | CIC (`503,991->487,083`) | `f1_Bot` | 48.6958% | 48.6958% | +0.0000 pp |
| **DT** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **k-NN** | CIC (`503,991->487,083`) | `f1_macro` | 89.4620% | 89.3752% | -0.0868 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_micro` | 99.7024% | 99.6929% | -0.0095 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_weighted` | 99.7494% | 99.7415% | -0.0079 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_Benign` | 99.8130% | 99.8132% | +0.0002 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 99.7934% | 99.7799% | -0.0135 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_PortScan` | 99.7824% | 99.6711% | -0.1113 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 97.7102% | 97.6899% | -0.0203 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 93.0342% | 92.6582% | -0.3760 pp |
| **k-NN** | CIC (`503,991->487,083`) | `f1_Bot` | 46.6389% | 46.6389% | +0.0000 pp |
| **k-NN** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **LDA** | CIC (`503,991->487,083`) | `f1_macro` | 45.5433% | 43.9159% | -1.6274 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_micro` | 83.9777% | 83.7771% | -0.2006 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_weighted` | 85.8560% | 85.9328% | +0.0768 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_Benign` | 89.5494% | 89.7252% | +0.1758 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 74.9774% | 74.4461% | -0.5313 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_PortScan` | 73.6155% | 64.8967% | -8.7188 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 24.8679% | 24.7511% | -0.1168 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 10.2498% | 9.6766% | -0.5732 pp |
| **LDA** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **LDA** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **QDA** | CIC (`503,991->487,083`) | `f1_macro` | 47.1913% | 46.4936% | -0.6977 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_micro` | 77.3254% | 76.6003% | -0.7251 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_weighted` | 82.0833% | 81.5933% | -0.4900 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_Benign` | 83.1198% | 83.1225% | +0.0027 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 74.4299% | 73.0746% | -1.3553 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_PortScan` | 95.4704% | 93.4078% | -2.0626 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 13.3053% | 13.2248% | -0.0805 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 16.8224% | 16.1318% | -0.6906 pp |
| **QDA** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **QDA** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_macro` | 44.0549% | 43.6903% | -0.3646 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_micro` | 91.9503% | 92.0261% | +0.0757 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_weighted` | 91.1228% | 91.1951% | +0.0724 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_Benign` | 95.0548% | 95.2488% | +0.1940 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_DoS_DDoS` | 72.9509% | 72.2658% | -0.6851 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_PortScan` | 96.2717% | 94.5748% | -1.6969 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_Brute_Force` | 0.0519% | 0.0523% | +0.0004 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_Web_Attack` | 0.0000% | 0.0000% | +0.0000 pp |
| **SVM tuyến tính (SGD, hinge)** | CIC (`503,991->487,083`) | `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |
| **SVM tuyến tính (SGD, hinge)** | LYCOS (`367,500->367,500`; `0` biên) | Tất cả 9 chỉ số | Bất biến | Bất biến | `0.0000 pp` |

## 5. Bảng so sánh đầy đủ 11 mô hình (3 Boosting + 8 Baseline) — CIC-IDS2017

| Chỉ số | XGB (`T10`) | LGB (`T11`) | CB (`T12`) | LR | RF | MLP | DT | k-NN | LDA | QDA | SVM tuyến tính (SGD, hinge) | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.81% ± 0.00% | 88.81% ± 1.10% | 89.51% ± 0.23% | 46.19% ± 0.00% | 90.29% ± 0.04% | 60.96% ± 0.27% | 90.10% ± 0.19% | 89.46% ± 0.00% | 45.54% ± 0.00% | 47.19% ± 0.00% | 44.05% ± 0.05% | **RF** |
| `f1_micro` | 99.75% ± 0.00% | 99.69% ± 0.06% | 99.65% ± 0.10% | 94.09% ± 0.00% | 99.76% ± 0.00% | 98.68% ± 0.31% | 99.50% ± 0.34% | 99.70% ± 0.00% | 83.98% ± 0.00% | 77.33% ± 0.00% | 91.95% ± 0.05% | **RF** |
| `f1_weighted` | 99.80% ± 0.00% | 99.77% ± 0.04% | 99.70% ± 0.10% | 93.89% ± 0.00% | 99.80% ± 0.00% | 98.56% ± 0.30% | 99.55% ± 0.34% | 99.75% ± 0.00% | 85.86% ± 0.00% | 82.08% ± 0.00% | 91.12% ± 0.05% | **XGBoost** |
| `mcc` | 99.33% ± 0.00% | 99.16% ± 0.17% | 99.06% ± 0.26% | 83.48% ± 0.00% | 99.34% ± 0.01% | 96.40% ± 0.81% | 98.67% ± 0.91% | 99.19% ± 0.00% | 60.72% ± 0.00% | 62.80% ± 0.00% | 76.87% ± 0.14% | **RF** |
| `fpr` | 0.26% ± 0.00% | 0.34% ± 0.08% | 0.37% ± 0.13% | 2.50% ± 0.00% | 0.24% ± 0.00% | 0.85% ± 0.40% | 0.57% ± 0.44% | 0.28% ± 0.00% | 12.61% ± 0.00% | 28.87% ± 0.00% | 1.95% ± 0.06% | **RF** |
| `f1_Benign` | 99.85% ± 0.00% | 99.81% ± 0.04% | 99.78% ± 0.06% | 96.31% ± 0.00% | 99.85% ± 0.00% | 99.16% ± 0.20% | 99.69% ± 0.22% | 99.81% ± 0.00% | 89.55% ± 0.00% | 83.12% ± 0.00% | 95.05% ± 0.03% | **RF** |
| `f1_DoS_DDoS` | 99.90% ± 0.00% | 99.90% ± 0.00% | 99.55% ± 0.30% | 85.02% ± 0.00% | 99.84% ± 0.00% | 97.25% ± 0.95% | 99.03% ± 1.12% | 99.79% ± 0.00% | 74.98% ± 0.00% | 74.43% ± 0.00% | 72.95% ± 0.14% | **LightGBM** |
| `f1_PortScan` | 99.85% ± 0.00% | 99.85% ± 0.00% | 99.83% ± 0.00% | 95.82% ± 0.00% | 99.84% ± 0.00% | 99.67% ± 0.04% | 99.85% ± 0.00% | 99.78% ± 0.00% | 73.62% ± 0.00% | 95.47% ± 0.00% | 96.27% ± 0.18% | **XGBoost** |
| `f1_Brute_Force` | 99.29% ± 0.00% | 99.24% ± 0.03% | 98.87% ± 0.02% | 0.00% ± 0.00% | 98.69% ± 0.10% | 65.64% ± 0.51% | 98.69% ± 0.15% | 97.71% ± 0.00% | 24.87% ± 0.00% | 13.31% ± 0.00% | 0.05% ± 0.05% | **XGBoost** |
| `f1_Web_Attack` | 94.33% ± 0.00% | 94.88% ± 0.48% | 91.94% ± 0.80% | 0.00% ± 0.00% | 94.30% ± 0.07% | 4.04% ± 0.99% | 94.67% ± 0.52% | 93.03% ± 0.00% | 10.25% ± 0.00% | 16.82% ± 0.00% | 0.00% ± 0.00% | **LightGBM** |
| `f1_Bot` | 45.68% ± 0.00% | 39.18% ± 6.41% | 47.06% ± 1.28% | 0.00% ± 0.00% | 49.21% ± 0.26% | 0.00% ± 0.00% | 48.70% ± 0.10% | 46.64% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | **RF** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 46.58% `[44.93%, 48.10%]` | 47.34% `[45.66%, 48.97%]` | 0.00% `[0.00%, 0.00%]` | 49.43% `[47.69%, 51.15%]` | 0.00% `[0.00%, 0.00%]` | 48.58% `[47.14%, 50.22%]` | 46.64% `[45.11%, 48.34%]` | 0.00% `[0.00%, 0.00%]` | 0.00% `[0.00%, 0.00%]` | 0.00% `[0.00%, 0.00%]` | **RF** |

> *Ghi chú mô hình tất định*: `± 0.00` ở các mô hình tất định (`k-NN`, `LR`, `LDA`, `QDA`, và `XGBoost hist`) không phản ánh độ bất định thống kê; cần dùng khoảng tin cậy bootstrap (95% CI) thay thế khi so sánh.

## 6. Bảng so sánh đầy đủ 11 mô hình (3 Boosting + 8 Baseline) — LYCOS-IDS2017

| Chỉ số | XGB (`T10`) | LGB (`T11`) | CB (`T12`) | LR | RF | MLP | DT | k-NN | LDA | QDA | SVM tuyến tính (SGD, hinge) | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.83% ± 0.00% | 99.19% ± 0.03% | 99.11% ± 0.09% | 67.37% ± 0.00% | 99.36% ± 0.02% | 83.39% ± 0.39% | 98.90% ± 0.13% | 98.83% ± 0.00% | 59.98% ± 0.00% | 69.10% ± 0.00% | 57.24% ± 3.74% | **RF** |
| `f1_micro` | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.52% ± 0.00% | 99.96% ± 0.00% | 99.82% ± 0.01% | 99.94% ± 0.00% | 99.92% ± 0.00% | 96.23% ± 0.00% | 95.80% ± 0.00% | 99.17% ± 0.09% | **RF** |
| `f1_weighted` | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.45% ± 0.00% | 99.96% ± 0.00% | 99.77% ± 0.01% | 99.94% ± 0.00% | 99.92% ± 0.00% | 97.17% ± 0.00% | 96.44% ± 0.00% | 99.03% ± 0.13% | **RF** |
| `mcc` | 99.86% ± 0.00% | 99.88% ± 0.00% | 99.87% ± 0.01% | 98.79% ± 0.00% | 99.90% ± 0.00% | 99.54% ± 0.01% | 99.86% ± 0.00% | 99.79% ± 0.00% | 91.35% ± 0.00% | 90.46% ± 0.00% | 97.89% ± 0.23% | **RF** |
| `fpr` | 0.02% ± 0.00% | 0.01% ± 0.00% | 0.02% ± 0.00% | 0.33% ± 0.00% | 0.01% ± 0.00% | 0.04% ± 0.00% | 0.02% ± 0.00% | 0.03% ± 0.00% | 4.78% ± 0.00% | 5.46% ± 0.00% | 0.37% ± 0.01% | **RF** |
| `f1_Benign` | 99.97% ± 0.00% | 99.97% ± 0.00% | 99.97% ± 0.00% | 99.70% ± 0.00% | 99.98% ± 0.00% | 99.88% ± 0.00% | 99.97% ± 0.00% | 99.95% ± 0.00% | 97.47% ± 0.00% | 97.18% ± 0.00% | 99.47% ± 0.06% | **RF** |
| `f1_DoS_DDoS` | 99.93% ± 0.00% | 99.94% ± 0.01% | 99.94% ± 0.01% | 99.71% ± 0.00% | 99.97% ± 0.00% | 99.89% ± 0.01% | 99.94% ± 0.01% | 99.91% ± 0.00% | 99.69% ± 0.00% | 92.26% ± 0.00% | 99.63% ± 0.02% | **RF** |
| `f1_PortScan` | 99.89% ± 0.00% | 99.89% ± 0.00% | 99.88% ± 0.01% | 98.74% ± 0.00% | 99.90% ± 0.00% | 99.82% ± 0.03% | 99.86% ± 0.00% | 99.74% ± 0.00% | 93.57% ± 0.00% | 98.63% ± 0.00% | 98.45% ± 0.04% | **RF** |
| `f1_Brute_Force` | 98.54% ± 0.00% | 99.02% ± 0.04% | 98.87% ± 0.18% | 94.03% ± 0.00% | 99.07% ± 0.02% | 98.63% ± 0.09% | 98.51% ± 0.16% | 98.55% ± 0.00% | 55.60% ± 0.00% | 92.73% ± 0.00% | 39.85% ± 22.23% | **RF** |
| `f1_Web_Attack` | 96.98% ± 0.00% | 96.64% ± 0.14% | 96.35% ± 0.64% | 4.31% ± 0.00% | 97.56% ± 0.11% | 4.80% ± 0.00% | 95.84% ± 0.41% | 96.80% ± 0.00% | 11.33% ± 0.00% | 17.20% ± 0.00% | 0.00% ± 0.00% | **RF** |
| `f1_Bot` | 97.67% ± 0.00% | 99.66% ± 0.00% | 99.66% ± 0.00% | 7.74% ± 0.00% | 99.66% ± 0.00% | 97.33% ± 2.38% | 99.26% ± 0.55% | 98.00% ± 0.00% | 2.23% ± 0.00% | 16.61% ± 0.00% | 6.07% ± 0.70% | **LightGBM/CatBoost/RF** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 99.66% `[98.99%, 100.00%]` | 99.66% `[98.99%, 100.00%]` | 7.74% `[2.63%, 13.75%]` | 99.66% `[98.99%, 100.00%]` | 98.99% `[97.67%, 100.00%]` | 99.66% `[98.99%, 100.00%]` | 98.00% `[96.39%, 99.32%]` | 2.23% `[0.90%, 3.59%]` | 16.61% `[15.90%, 17.36%]` | 5.30% `[1.35%, 10.32%]` | **LightGBM/CatBoost/RF/DT** |

> *Ghi chú mô hình tất định*: `± 0.00` ở các mô hình tất định (`k-NN`, `LR`, `LDA`, `QDA`, và `XGBoost hist`) không phản ánh độ bất định thống kê; cần dùng khoảng tin cậy bootstrap (95% CI) thay thế khi so sánh.

## 7. Bảng tài nguyên thực thi cập nhật (4 chiều: 3 Boosting + 8 Baseline)

| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost `lr=0.1` (`T12`, GPU) | 8 Baselines `T13` (`3+5`, CPU) |
| :--- | ---: | ---: | ---: | ---: |
| Thời gian chạy | 323.71s | 1294.39s | 209.37s | **4960.64s** (`2351.95s` 3 BL + `2608.69s` 5 BL mới) |
| RAM đỉnh (`PeakWorkingSetSize`) | 2787.75 MiB | 2723.76 MiB | 3214.53 MiB | **5421.54 MiB** |
| Dung lượng aux + results | 133.49 + 0.016 MiB | 155.03 + 0.043 MiB | 117.37 + 0.046 MiB | **858.73 + 0.176 MiB** |
| Tổng `data/raw + data/processed` | 6.041 / 10 GB | 6.192 / 10 GB | 6.421 / 10 GB | **7.26 / 10 GB (`<=10 GB: True`)** |
| Ổ `D:` còn trống | 24.048 GB | 23.889 GB | 23.657 GB | **22.812 GB (`>=20 GB: True`)** |

## 8. Bảng đối chiếu giao thức với Rosay và cộng sự (2022) — Jira AC2 (`rosay_protocol_comparison.csv`)

| Mô hình | Bộ dữ liệu | Tự đo `F1_macro` (T13) | Tự đo `Accuracy` | Tự đo `FPR` | Báo cáo Rosay et al. (2022) | Ghi chú lệch giao thức (`F5`) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **LR** | CIC-IDS2017 | 46.19% ± 0.00% | 94.09% ± 0.00% | 2.5033% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **LR** | LYCOS-IDS2017 | 67.37% ± 0.00% | 99.52% ± 0.00% | 0.3310% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **RF** | CIC-IDS2017 | 90.29% ± 0.04% | 99.76% ± 0.00% | 0.2359% ± 0.0008% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **RF** | LYCOS-IDS2017 | 99.36% ± 0.02% | 99.96% ± 0.00% | 0.0056% ± 0.0009% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **MLP** | CIC-IDS2017 | 60.96% ± 0.27% | 98.68% ± 0.31% | 0.8500% ± 0.4026% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **MLP** | LYCOS-IDS2017 | 83.39% ± 0.39% | 99.82% ± 0.01% | 0.0372% ± 0.0027% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **DT** | CIC-IDS2017 | 90.10% ± 0.19% | 99.50% ± 0.34% | 0.5665% ± 0.4425% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **DT** | LYCOS-IDS2017 | 98.90% ± 0.13% | 99.94% ± 0.00% | 0.0153% ± 0.0014% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **k-NN** | CIC-IDS2017 | 89.46% ± 0.00% | 99.70% ± 0.00% | 0.2832% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **k-NN** | LYCOS-IDS2017 | 98.83% ± 0.00% | 99.92% ± 0.00% | 0.0308% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **LDA** | CIC-IDS2017 | 45.54% ± 0.00% | 83.98% ± 0.00% | 12.6088% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **LDA** | LYCOS-IDS2017 | 59.98% ± 0.00% | 96.23% ± 0.00% | 4.7755% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **QDA** | CIC-IDS2017 | 47.19% ± 0.00% | 77.33% ± 0.00% | 28.8685% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **QDA** | LYCOS-IDS2017 | 69.10% ± 0.00% | 95.80% ± 0.00% | 5.4572% ± 0.0000% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **SVM tuyến tính (SGD, hinge)** | CIC-IDS2017 | 44.05% ± 0.05% | 91.95% ± 0.05% | 1.9454% ± 0.0608% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |
| **SVM tuyến tính (SGD, hinge)** | LYCOS-IDS2017 | 57.24% ± 3.74% | 99.17% ± 0.09% | 0.3729% ± 0.0075% | `[chưa xác minh]` | Khác split (6 lớp theo thời gian vs nhị phân/cân bằng); PDF Rosay 2022 bị chặn Anubis PoW |


> *Ghi chú mô hình tất định*: `± 0.00` ở các mô hình tất định (`k-NN`, `LR`, `LDA`, `QDA`, và `XGBoost hist`) không phản ánh độ bất định thống kê; cần dùng khoảng tin cậy bootstrap (95% CI) thay thế khi so sánh.
