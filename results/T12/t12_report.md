# Báo cáo huấn luyện CatBoost baseline (5 seed) — T12 (`SHOR-13`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T11:34:24+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T12; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
- **Cấu hình CatBoost cố định (không dùng tập test để chọn siêu tham số hay early stopping)**:
  - Phiên bản: `catboost 1.2.10`
  - Siêu tham số ticket: `iterations=500`, `depth=6`, `loss_function=MultiClass`, `random_seed=[42, 43, 44, 45, 46]`.
  - Cơ chế ổn định mặc định của CatBoost: `l2_leaf_reg=3.0` (mặc định mạnh gấp 3× XGBoost/LightGBM ổn định) + cây đối xứng (Oblivious Trees); `learning_rate` mặc định tự tính theo kích thước tập (`CIC=0.5`, `LYCOS=0.5`); `device=GPU`, `thread_count=16`, `early_stopping_rounds=None`.

## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học (`leaf_stability_audit.json`, `93218789`)

| Tiêu chí | Kết quả | Chi tiết thực đo |
| :--- | :--- | :--- |
| 10/10 mô hình đủ 500 vòng (`500` cây đối xứng/mô hình) | **`True`** | CIC: 5/5 đủ `500/500`; LYCOS: 5/5 đủ `500/500` |
| 0 lá `\|value\| > 50` trên 10/10 mô hình | **`False`** | CIC: `[-652.6667, +655.6667]`; LYCOS: `[-140.2968, +120.6667]`; tổng `>50` = `77` |
| `Bot` F1 95% CI không còn `[0.00%, 0.00%]` | **`True`** | CIC: `33.92% [32.89%, 35.06%]`; LYCOS: `99.32% [98.33%, 100.00%]` |
| Toàn bộ bộ kiểm thử `pytest` | **`68/69 PASS, 1 FAIL`** | FAIL tại `test_t12_all_5_seeds_saved_and_no_test_tuning` do `zero_leaves_gt_50=False` (`77` lá `>50`) |

| Bộ dữ liệu | Seed | Số cây xây / yêu cầu | `min_leaf` | `max_leaf` | Số lá `\|value\| > 50` | Đủ 500 vòng? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `CIC-IDS2017` | 42 | 500 / 500 | -14.3553 | +11.9234 | **0** | `True` |
| `CIC-IDS2017` | 43 | 500 / 500 | -62.6496 | +32.5034 | **2** | `True` |
| `CIC-IDS2017` | 44 | 500 / 500 | -554.2312 | +611.6215 | **29** | `True` |
| `CIC-IDS2017` | 45 | 500 / 500 | -37.7842 | +21.1496 | **0** | `True` |
| `CIC-IDS2017` | 46 | 500 / 500 | -652.6667 | +655.6667 | **15** | `True` |
| `LYCOS-IDS2017` | 42 | 500 / 500 | -99.9768 | +120.6667 | **15** | `True` |
| `LYCOS-IDS2017` | 43 | 500 / 500 | -140.2968 | +46.5142 | **5** | `True` |
| `LYCOS-IDS2017` | 44 | 500 / 500 | -68.4159 | +30.0273 | **5** | `True` |
| `LYCOS-IDS2017` | 45 | 500 / 500 | -26.5970 | +27.7233 | **0** | `True` |
| `LYCOS-IDS2017` | 46 | 500 / 500 | -74.1577 | +60.8756 | **6** | `True` |

## 2. Bảng kết quả 5 seed CatBoost (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **88.35% ± 0.93%** | 99.43% ± 0.33% | 99.50% ± 0.33% | 98.48% ± 0.88% | 0.66% ± 0.43% | 99.65% ± 0.21% | 99.00% ± 1.10% | 99.83% ± 0.01% | 98.94% ± 0.11% | 92.05% ± 1.52% | **40.66% ± 5.07%** |
| **LYCOS-IDS2017** | **98.37% ± 0.86%** | 99.92% ± 0.04% | 99.92% ± 0.04% | 99.79% ± 0.10% | 0.06% ± 0.05% | 99.95% ± 0.02% | 99.94% ± 0.01% | 99.73% ± 0.23% | 98.93% ± 0.11% | 94.90% ± 0.82% | **96.79% ± 5.49%** |

## 3. Bảng Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n=1000`, `random_state=42`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | TP / FN / FP (seed 42) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **CIC-IDS2017** (seed 42) | 392 | **33.92%** | 32.89% | 35.06% | 2.18 pp | `TP=392, FN=0, FP=1527` | `[87.19%, 87.92%]` |
| **LYCOS-IDS2017** (seed 42) | 147 | **99.32%** | 98.33% | 100.00% | 1.67 pp | `TP=147, FN=0, FP=2` | `[98.57%, 99.16%]` |

## 4. Bảng Sensitivity check `boundary_tie` (`boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 88.3550% | 88.2525% | -0.1025 pp |
| `f1_micro` | 99.4317% | 99.4126% | -0.0191 pp |
| `f1_weighted` | 99.5029% | 99.4865% | -0.0164 pp |
| `f1_Benign` | 99.6452% | 99.6448% | -0.0003 pp |
| `f1_DoS_DDoS` | 98.9958% | 98.9230% | -0.0728 pp |
| `f1_PortScan` | 99.8338% | 99.7488% | -0.0850 pp |
| `f1_Brute_Force` | 98.9403% | 98.9309% | -0.0093 pp |
| `f1_Web_Attack` | 92.0534% | 91.6059% | -0.4474 pp |
| `f1_Bot` | 40.6615% | 40.6615% | +0.0000 pp |

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 5. Bảng so sánh 3 chiều đầy đủ — CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.81% ± 0.00% | 88.81% ± 1.10% | **88.35% ± 0.93%** | -1.4596 pp | -0.4529 pp | **XGBoost** |
| `f1_micro` | 99.75% ± 0.00% | 99.69% ± 0.06% | **99.43% ± 0.33%** | -0.3229 pp | -0.2593 pp | **XGBoost** |
| `f1_weighted` | 99.80% ± 0.00% | 99.77% ± 0.04% | **99.50% ± 0.33%** | -0.3014 pp | -0.2649 pp | **XGBoost** |
| `mcc` | 99.33% ± 0.00% | 99.16% ± 0.17% | **98.48% ± 0.88%** | -0.8548 pp | -0.6845 pp | **XGBoost** |
| `fpr` | 0.26% ± 0.00% | 0.34% ± 0.08% | **0.66% ± 0.43%** | +0.4017 pp | +0.3211 pp | **XGBoost** |
| `f1_Benign` | 99.85% ± 0.00% | 99.81% ± 0.04% | **99.65% ± 0.21%** | -0.2013 pp | -0.1611 pp | **XGBoost** |
| `f1_DoS_DDoS` | 99.90% ± 0.00% | 99.90% ± 0.00% | **99.00% ± 1.10%** | -0.8996 pp | -0.9009 pp | **LightGBM** |
| `f1_PortScan` | 99.85% ± 0.00% | 99.85% ± 0.00% | **99.83% ± 0.01%** | -0.0180 pp | -0.0120 pp | **XGBoost** |
| `f1_Brute_Force` | 99.29% ± 0.00% | 99.24% ± 0.03% | **98.94% ± 0.11%** | -0.3500 pp | -0.2951 pp | **XGBoost** |
| `f1_Web_Attack` | 94.33% ± 0.00% | 94.88% ± 0.48% | **92.05% ± 1.52%** | -2.2728 pp | -2.8263 pp | **LightGBM** |
| `f1_Bot` | 45.68% ± 0.00% | 39.18% ± 6.41% | **40.66% ± 5.07%** | -5.0161 pp | +1.4778 pp | **XGBoost** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 46.58% `[44.93%, 48.10%]` | **33.92%** `[32.89%, 35.06%]` | -11.7529 pp | -12.6506 pp | **LightGBM** |

## 6. Bảng so sánh 3 chiều đầy đủ — LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.83% ± 0.00% | 99.19% ± 0.03% | **98.37% ± 0.86%** | -0.4609 pp | -0.8168 pp | **LightGBM** |
| `f1_micro` | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.92% ± 0.04%** | -0.0287 pp | -0.0357 pp | **LightGBM** |
| `f1_weighted` | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.92% ± 0.04%** | -0.0286 pp | -0.0356 pp | **LightGBM** |
| `mcc` | 99.86% ± 0.00% | 99.88% ± 0.00% | **99.79% ± 0.10%** | -0.0728 pp | -0.0905 pp | **LightGBM** |
| `fpr` | 0.02% ± 0.00% | 0.01% ± 0.00% | **0.06% ± 0.05%** | +0.0386 pp | +0.0428 pp | **LightGBM** |
| `f1_Benign` | 99.97% ± 0.00% | 99.97% ± 0.00% | **99.95% ± 0.02%** | -0.0181 pp | -0.0227 pp | **LightGBM** |
| `f1_DoS_DDoS` | 99.93% ± 0.00% | 99.94% ± 0.01% | **99.94% ± 0.01%** | +0.0015 pp | -0.0081 pp | **LightGBM** |
| `f1_PortScan` | 99.89% ± 0.00% | 99.89% ± 0.00% | **99.73% ± 0.23%** | -0.1589 pp | -0.1570 pp | **XGBoost** |
| `f1_Brute_Force` | 98.54% ± 0.00% | 99.02% ± 0.04% | **98.93% ± 0.11%** | +0.3829 pp | -0.0952 pp | **LightGBM** |
| `f1_Web_Attack` | 96.98% ± 0.00% | 96.64% ± 0.14% | **94.90% ± 0.82%** | -2.0885 pp | -1.7468 pp | **XGBoost** |
| `f1_Bot` | 97.67% ± 0.00% | 99.66% ± 0.00% | **96.79% ± 5.49%** | -0.8845 pp | -2.8711 pp | **LightGBM** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 99.66% `[98.99%, 100.00%]` | **99.32%** `[98.33%, 100.00%]` | +1.6499 pp | -0.3367 pp | **LightGBM** |

## 7. Bảng tài nguyên thực thi 3 chiều & Ngân sách đĩa
| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost (`T12`, GPU) |
| :--- | ---: | ---: | ---: |
| Thời gian chạy | 323.71s | 1294.39s | **202.55s** |
| RAM đỉnh (`PeakWorkingSetSize`) | 2787.75 MiB | 2723.76 MiB | **3075.24 MiB** |
| Dung lượng aux + results | 133.49 + 0.016 MiB | 155.03 + 0.043 MiB | **117.37 + 0.022 MiB** |
| Tổng `data/raw + data/processed` | 6.041 / 10 GB | 6.192 / 10 GB | **6.307 / 10 GB (`<=10 GB: True`)** |
| Ổ `D:` còn trống | 24.048 GB | 23.889 GB | **23.773 GB (`>=20 GB: True`)** |

- **Hash bằng chứng (`results/T12/`)**:
  - `metrics_per_seed.csv`: `3ec0821c`
  - `metrics_summary_5seeds.csv`: `a5af20e4`
  - `bot_bootstrap_ci.csv`: `8bbbee23`
  - `boundary_tie_sensitivity.csv`: `0830e161`
  - `three_way_comparison.csv`: `d3f0339c`
  - `leaf_stability_audit.json`: `93218789`
  - `discrepancy_cb_leaf_overshoot.json`: `c8d1e405`
  - `confusion_matrices.json`: `3182587b`
  - `models_manifest.csv`: `5150cca5`

## 8. DISCREPANCY-T12-CB-AUTO-LR-LEAF-OVERSHOOT & CHECKPOINT chờ duyệt
- **DISCREPANCY (`results/T12/discrepancy_cb_leaf_overshoot.json`, `sha256=c8d1e405`)**: Vì ticket `SHOR-13` chỉ nêu `depth=6, iterations=500, loss_function=MultiClass` (không ấn định `learning_rate`), CatBoost `1.2.10` GPU đã tự chọn **`effective_learning_rate = 0.5`** (gấp 5× XGBoost `0.1` và 10× LightGBM `0.05`). Dù có điều chuẩn mặc định mạnh `l2_leaf_reg = 3.0` (không tràn `10^7` như LightGBM `reg_lambda=0`), `7/10` mô hình vẫn phát sinh **`77 / 1,920,000` lá (`0.0040%`) có `|value| > 50`** (CIC tối đa `±655.67` ở seed 46 và `±611.62` ở seed 44; LYCOS tối đa `-140.30` ở seed 43), đi kèm biến động mạnh ở chính các seed này (`CIC seed 44/46` `FPR = 1.13%–1.14%`; `LYCOS seed 43` `Bot F1 = 86.98%` vs `99.32%–99.66%` ở các seed khác).
- **Tuân thủ ràng buộc số học**: Không tự đổi `learning_rate` sau khi thấy kết quả test; dừng tại trạng thái `In Progress` sau BƯỚC 1 (đăng đủ 7 bảng lên Jira `SHOR-13`) chờ người dùng chọn:
  - **(a)** Giữ kết quả CatBoost mặc định (`auto learning_rate = 0.5`, `l2_leaf_reg = 3.0`, chỉ `0.004%` lá `>50`) và ghi nhận `DISCREPANCY` chờ thảo luận ở `SHOR-23`, hoặc
  - **(b)** Giữ nguyên 100% siêu tham số ticket (`depth=6, iterations=500, loss_function=MultiClass, l2_leaf_reg=3.0`), ấn định `learning_rate = 0.1` (tương đương XGBoost T10 thay cho GPU `auto = 0.5`), lưu nguyên trạng bản hiện tại vào `results/T12_default_auto_lr/` rồi chạy lại `SHOR-13` để kiểm tra `0` lá `|value| > 50`.
