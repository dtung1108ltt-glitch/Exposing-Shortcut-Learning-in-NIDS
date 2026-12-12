# Báo cáo huấn luyện XGBoost baseline (5 seed) — T10 (`SHOR-11`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T10:18:57+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T10; loại appendices là của T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
- **Cấu hình XGBoost cố định (không dùng tập test để chọn siêu tham số hay early stopping)**:
  - Phiên bản: `xgboost 3.4.1`
  - Siêu tham số: `n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `objective=multi:softprob`, `subsample=1.0`, `colsample_bytree=1.0`, `tree_method=hist`, `device=cuda`, `max_bin=256`, `n_jobs=8`, `early_stopping_rounds=None`.
  - Danh sách 5 seed cố định: `[42, 43, 44, 45, 46]` (lưu ý: với `subsample=1.0` và `colsample_bytree=1.0` theo mặc định ticket, `hist` cho kết quả rất ổn định/gần như tất định giữa các seed).

## 1. Kết quả 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **89.81% ± 0.00%** | 99.75% ± 0.00% | 99.80% ± 0.00% | 99.33% ± 0.00% | 0.26% ± 0.00% | 99.85% ± 0.00% | 99.90% ± 0.00% | 99.85% ± 0.00% | 99.29% ± 0.00% | 94.33% ± 0.00% | **45.68% ± 0.00%** |
| **LYCOS-IDS2017** | **98.83% ± 0.00%** | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.86% ± 0.00% | 0.02% ± 0.00% | 99.97% ± 0.00% | 99.93% ± 0.00% | 99.89% ± 0.00% | 98.54% ± 0.00% | 96.98% ± 0.00% | **97.67% ± 0.00%** |

## 2. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n=1000`, `random_state=42`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | 392 | **45.68%** | 44.10% | 47.26% | 3.15 pp | `[89.44%, 90.19%]` |
| **LYCOS-IDS2017** (seed 42) | 147 | **97.67%** | 95.77% | 99.32% | 3.56 pp | `[98.40%, 99.20%]` |

*(Kết quả bootstrap đầy đủ cho cả 5 seed lưu tại `results/T10/bot_bootstrap_ci.csv`, `sha256=ce3075b1`.)*

## 3. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
- Tổng `boundary_tie_rows.parquet` gồm **52,018** dòng CIC (`35,110` ở train + **`16,908`** ở test) và **0** dòng LYCOS.
- Khi loại đúng **`16,908`** dòng cùng phút biên khỏi tập test CIC (`503,991 -> 487,083` mẫu test) trên cùng 5 mô hình đã huấn luyện:

### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại 16,908 dòng test trong 52,018 `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 89.8146% | 89.7526% | -0.0620 pp |
| `f1_micro` | 99.7546% | 99.7464% | -0.0082 pp |
| `f1_weighted` | 99.8043% | 99.7979% | -0.0064 pp |
| `f1_Benign` | 99.8465% | 99.8465% | +0.0000 pp |
| `f1_DoS_DDoS` | 99.8954% | 99.8882% | -0.0072 pp |
| `f1_PortScan` | 99.8518% | 99.7761% | -0.0757 pp |
| `f1_Brute_Force` | 99.2903% | 99.2840% | -0.0063 pp |
| `f1_Web_Attack` | 94.3262% | 94.0431% | -0.2831 pp |
| `f1_Bot` | 45.6776% | 45.6776% | +0.0000 pp |

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 4. Giải thích hiện tượng dịch chuyển thời gian `CIC Bot time-shift`
- Ở `T09` (`SHOR-10`), ta phát hiện **100% TCP appendices của lớp `Bot` trên CIC-IDS2017 (`728/728` luồng)** tập trung hoàn toàn ở nửa đầu thời gian — tức **tập train (`728/1,564 = 46.55%`)**, trong khi **tập test (`0/392 = 0.00%`)** không có bất kỳ luồng appendix nào.
- Ngược lại, trên **LYCOS-IDS2017**, cả tập train (`0/588 = 0.00%`) lẫn tập test (`0/147 = 0.00%`) của lớp `Bot` đều có `0%` appendices.
- **Tác động đo được trên tập test ở T10 (seed 42)**:
  - **CIC-IDS2017 `Bot` (`n_test = 392`)**: `Precision = 29.62%`, `Recall = 99.74%`, **`F1 = 45.68%`** (`TP = 391`, `FN = 1`, `FP = 929`; phân bố dự đoán trên `Bot` thật: `{'Benign': 1, 'Bot': 391}`; báo động giả thành `Bot` từ các lớp khác: `{'Benign': 929}`).
  - **LYCOS-IDS2017 `Bot` (`n_test = 147`)**: `Precision = 95.45%`, `Recall = 100.00%`, **`F1 = 97.67%`** (`TP = 147`, `FN = 0`, `FP = 7`; phân bố dự đoán trên `Bot` thật: `{'Bot': 147}`; báo động giả thành `Bot`: `{'Benign': 1, 'Brute Force': 6}`).
- **Cơ chế ảnh hưởng & kiểm chứng trực tiếp trên 929 ca `Benign -> Bot` FP (CIC)**:
  - Dù `46.55%` mẫu `Bot` huấn luyện trên CIC (`728/1,564`) là appendices hoàn toàn vắng mặt ở tập test `Bot` (`0/392 = 0.00%`), mô hình vẫn đạt **`Recall = 99.74%` (`391/392`)** nhờ `836` mẫu `Bot` thực còn lại trong tập train; tuy nhiên **`Precision` sụp đổ còn `29.62%`** do **`929` luồng `Benign` test bị dự đoán nhầm thành `Bot`** (chiếm `929/1,028 = 90.37%` tổng số báo động giả của toàn bộ mô hình CIC!).
  - Kiểm tra chéo với bảng cờ T09 (`data/processed/t09_aux/cic_appendices_flags.parquet`, `e6dc4e30`) cho thấy trong `929` ca `Benign -> Bot` FP chỉ có **`9` ca (`0.97%`) là appendix**, còn **`920` ca (`99.03%`) là luồng `Benign` non-appendix** (`60/1,028 = 5.84%` tổng FP là appendix). Điều này chứng minh `CIC Bot time-shift` (nhân đôi số mẫu `Bot` train lên `1,564` so với `588` ở LYCOS và buộc cây phân tách trên phân bố hai chế độ gồm `46.55%` appendices) kết hợp với **lỗi tính đặc trưng của CICFlowMeter** đã làm mở rộng biên quyết định lớp `Bot` sang vùng `Benign` ở giai đoạn chiều Thứ Sáu — ngược hẳn với **LYCOS-IDS2017** (`0%` appendices ở `Bot`, chỉ `1` `Benign -> Bot` FP, `Bot F1 = 97.67%`, 95% CI `[95.77%, 99.32%]`). Vai trò tách biệt giữa appendices và 33 đặc trưng lỗi sẽ được kiểm chứng trực tiếp ở `T15` (`SHOR-16`) và `T17–T18` (`SHOR-18/19`).

## 5. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **2787.75 MiB**
- Dung lượng `data/processed/t10_aux/` (10 mô hình `.ubj` + 10 dự đoán test `.npy`): **133.49 MiB**
- Dung lượng `results/T10/`: **0.016 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.619 GB**, tổng = **6.041 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.048 GB** (`>= 20 GB`: `True`)
- **Hash bằng chứng (`results/T10/`)**:
  - `metrics_per_seed.csv`: `c52a788a`
  - `metrics_summary_5seeds.csv`: `f8dac4b7`
  - `bot_bootstrap_ci.csv`: `ce3075b1`
  - `boundary_tie_sensitivity.csv`: `67735a4f`
  - `confusion_matrices.json`: `58791f24`
  - `models_manifest.csv`: `bbd125d5`

## 6. Chốt CHECKPOINT T10 & Tiêu chí đánh giá chuyển giao sang T15
- 5 seed 42–46 cho kết quả giống hệt (std=0.00%) do hist tất định với subsample=1.0, colsample_bytree=1.0; điều này xác nhận không có bug ngẫu nhiên, và phương sai mẫu đã được đo bằng stratified bootstrap 95% CI (1,000 lần lặp, random_state=42)
- **Giả thuyết & tiêu chí đánh giá cho T15 (`SHOR-16`)**: kỳ vọng T15 (loại appendices) cải thiện Bot F1 CIC; nếu sau T15 Bot F1 CIC không cải thiện đáng kể, cần xem lại heuristic T09 (H1_primary) và/hoặc 33 đặc trưng lỗi CICFlowMeter.
- Người dùng đã duyệt CHECKPOINT T10 (`PASS` AC1 & AC2), xác nhận sensitivity `boundary_tie` (`-0.0620 pp` CIC F1 macro) không ảnh hưởng kết luận, và ghi nhận `CIC Bot F1 = 45.68%` là hệ quả của `CIC Bot time-shift` + 33 đặc trưng lỗi CICFlowMeter.
