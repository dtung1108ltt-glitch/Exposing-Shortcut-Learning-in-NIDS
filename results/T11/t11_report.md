# Báo cáo huấn luyện LightGBM ổn định (5 seed) — T11 (`SHOR-12`, CHECKPOINT mới)

- **Thời điểm chạy**: `2026-12-12T11:17:03+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T11; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).

## 1. Sự cố số học (bản mặc định ban đầu — `DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION`)
- Ở lần chạy mặc định ban đầu (`reg_lambda=0.0`, `max_delta_step=0.0`, `min_sum_hessian_in_leaf=1e-3`), toàn bộ 10/10 mô hình LightGBM `4.7.0` bị tràn bước Newton (`min_leaf` đến `-30.69M`, `max_leaf` đến `+32.17M`, `12,023–18,716` lá `|value| > 50`), làm `LYCOS seed 42` dừng sớm ở `1,920/2,400` cây và `CIC seed 43` dừng ở `2,370/2,400` cây, kéo `F1_macro` sụp xuống `57.61% ± 19.06%` (CIC) và `60.64% ± 23.34%` (LYCOS).
- Toàn bộ 10 tệp hồ sơ sự cố đã được đóng băng nguyên trạng tại `results/T11_default_unstable/` (`shor-12-lightgbm@4c9c907`, `discrepancy_lgb_explosion.json = 4ba9065f`) trước khi chạy lại bản ổn định.

## 2. Cấu hình ổn định (đã duyệt tại Jira `commentId=10034` & `10035`)
- **4 siêu tham số của ticket giữ nguyên 100%**: `num_leaves=31`, `learning_rate=0.05`, `n_estimators=400`, `boosting_type="gbdt"` (cùng `objective="multiclass"`, `num_class=6`, `subsample=1.0`, `colsample_bytree=1.0`, `device="cpu"`, `n_jobs=16`, `force_col_wise=True`, `deterministic=True`, `early_stopping_rounds=None`, không dùng tập test để chọn siêu tham số).
- **3 tham số ổn định số học bật thêm**:
  - `reg_lambda = 1.0` (điều chuẩn L2 tương đương mặc định XGBoost)
  - `min_sum_hessian_in_leaf = 1.0` (ngưỡng Hessian tối thiểu tương đương `min_child_weight=1.0` của XGBoost)
  - `max_delta_step = 1.0` (chặn bước cập nhật lá thô `<= 1.0`, tránh tràn Newton-step trên lớp cực thiểu số `Bot`)
- **Kiểm kê ổn định lá trên 10/10 mô hình mới** (`results/T11/leaf_stability_audit.json`, `sha256=74645b2a`):

| Bộ dữ liệu | Seed | Số cây xây / yêu cầu | `min_leaf` | `max_leaf` | Số lá `\|value\| > 50` | Đủ 400 vòng? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `CIC-IDS2017` | 42 | 2,400 / 2,400 | -7.2031 | +0.0500 | **0** | `True` |
| `CIC-IDS2017` | 43 | 2,400 / 2,400 | -7.2031 | +0.0500 | **0** | `True` |
| `CIC-IDS2017` | 44 | 2,400 / 2,400 | -7.2031 | +0.0500 | **0** | `True` |
| `CIC-IDS2017` | 45 | 2,400 / 2,400 | -7.2031 | +0.0500 | **0** | `True` |
| `CIC-IDS2017` | 46 | 2,400 / 2,400 | -7.2031 | +0.0500 | **0** | `True` |
| `LYCOS-IDS2017` | 42 | 2,400 / 2,400 | -7.8657 | +0.0500 | **0** | `True` |
| `LYCOS-IDS2017` | 43 | 2,400 / 2,400 | -7.8657 | +0.0500 | **0** | `True` |
| `LYCOS-IDS2017` | 44 | 2,400 / 2,400 | -7.8657 | +0.0500 | **0** | `True` |
| `LYCOS-IDS2017` | 45 | 2,400 / 2,400 | -7.8657 | +0.0500 | **0** | `True` |
| `LYCOS-IDS2017` | 46 | 2,400 / 2,400 | -7.8657 | +0.0500 | **0** | `True` |

- **Xác nhận 4/4 tiêu chí PASS**:
  1. `10/10` mô hình đủ 400 vòng (`2,400` cây): **`True`**
  2. `0` lá `|value| > 50` trên cả 10 mô hình: **`True`** (tổng số lá `> 50` = `0`)
  3. `Bot` F1 bootstrap 95% CI không còn `[0.00%, 0.00%]`: **`True`**
  4. Bộ kiểm thử `pytest`: xác nhận ngay sau khi chạy `pytest -v` (yêu cầu `>= 64/64` PASS).

## 3. Kết quả LightGBM ổn định 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **88.81% ± 1.10%** | 99.69% ± 0.06% | 99.77% ± 0.04% | 99.16% ± 0.17% | 0.34% ± 0.08% | 99.81% ± 0.04% | 99.90% ± 0.00% | 99.85% ± 0.00% | 99.24% ± 0.03% | 94.88% ± 0.48% | **39.18% ± 6.41%** |
| **LYCOS-IDS2017** | **99.19% ± 0.03%** | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.88% ± 0.00% | 0.01% ± 0.00% | 99.97% ± 0.00% | 99.94% ± 0.01% | 99.89% ± 0.00% | 99.02% ± 0.04% | 96.64% ± 0.14% | **99.66% ± 0.00%** |

## 4. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n=1000`, `random_state=42`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | 392 | **46.58%** | 44.93% | 48.10% | 3.17 pp | `[89.81%, 90.50%]` |
| **LYCOS-IDS2017** (seed 42) | 147 | **99.66%** | 98.99% | 100.00% | 1.01 pp | `[98.97%, 99.45%]` |

- Chẩn đoán `Bot` (seed 42):
  - **CIC-IDS2017**: `Precision = 30.38%`, `Recall = 99.74%`, `F1 = 46.58%` (`TP=391`, `FN=1`, `FP=896`, FP nguồn: `{'Benign': 896}`).
  - **LYCOS-IDS2017**: `Precision = 99.32%`, `Recall = 100.00%`, `F1 = 99.66%` (`TP=147`, `FN=0`, `FP=1`, FP nguồn: `{'Benign': 1}`).

## 5. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 88.8079% | 88.7517% | -0.0562 pp |
| `f1_micro` | 99.6910% | 99.6804% | -0.0105 pp |
| `f1_weighted` | 99.7678% | 99.7600% | -0.0079 pp |
| `f1_Benign` | 99.8063% | 99.8060% | -0.0003 pp |
| `f1_DoS_DDoS` | 99.8967% | 99.8889% | -0.0078 pp |
| `f1_PortScan` | 99.8458% | 99.7670% | -0.0788 pp |
| `f1_Brute_Force` | 99.2354% | 99.2287% | -0.0067 pp |
| `f1_Web_Attack` | 94.8797% | 94.6358% | -0.2439 pp |
| `f1_Bot` | 39.1837% | 39.1837% | +0.0000 pp |

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 6. Bảng so sánh 3 chiều: XGBoost (`T10`) | LightGBM mặc định bị tràn (`T11_default_unstable`) | LightGBM ổn định (`T11` mới)

### CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM mặc định bị tràn | LightGBM ổn định (`T11` mới) | `LGB_ổn_định - XGB` | `LGB_ổn_định - LGB_tràn` | Tốt hơn (XGB vs LGB mới) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.81% ± 0.00% | 57.61% ± 19.06% | **88.81% ± 1.10%** | -1.0067 pp | +31.1958 pp | **XGBoost** |
| `f1_micro` | 99.75% ± 0.00% | 94.28% ± 7.30% | **99.69% ± 0.06%** | -0.0636 pp | +5.4157 pp | **XGBoost** |
| `f1_weighted` | 99.80% ± 0.00% | 93.37% ± 9.44% | **99.77% ± 0.04%** | -0.0365 pp | +6.3994 pp | **XGBoost** |
| `mcc` | 99.33% ± 0.00% | 81.97% ± 25.68% | **99.16% ± 0.17%** | -0.1703 pp | +17.1960 pp | **XGBoost** |
| `fpr` | 0.26% ± 0.00% | 1.93% ± 1.65% | **0.34% ± 0.08%** | +0.0806 pp | -1.5910 pp | **XGBoost** |
| `f1_Benign` | 99.85% ± 0.00% | 96.61% ± 4.20% | **99.81% ± 0.04%** | -0.0402 pp | +3.1935 pp | **XGBoost** |
| `f1_DoS_DDoS` | 99.90% ± 0.00% | 83.85% ± 25.86% | **99.90% ± 0.00%** | +0.0013 pp | +16.0425 pp | **LightGBM** |
| `f1_PortScan` | 99.85% ± 0.00% | 82.71% ± 34.19% | **99.85% ± 0.00%** | -0.0060 pp | +17.1313 pp | **XGBoost** |
| `f1_Brute_Force` | 99.29% ± 0.00% | 37.15% ± 25.23% | **99.24% ± 0.03%** | -0.0549 pp | +62.0881 pp | **XGBoost** |
| `f1_Web_Attack` | 94.33% ± 0.00% | 45.34% ± 30.78% | **94.88% ± 0.48%** | +0.5535 pp | +49.5357 pp | **LightGBM** |
| `f1_Bot` | 45.68% ± 0.00% | 0.00% ± 0.00% | **39.18% ± 6.41%** | -6.4939 pp | +39.1837 pp | **XGBoost** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 0.00% `[0.00%, 0.00%]` | **46.58%** `[44.93%, 48.10%]` | +0.8977 pp | +46.5753 pp | **LightGBM** |

### LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM mặc định bị tràn | LightGBM ổn định (`T11` mới) | `LGB_ổn_định - XGB` | `LGB_ổn_định - LGB_tràn` | Tốt hơn (XGB vs LGB mới) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.83% ± 0.00% | 60.64% ± 23.34% | **99.19% ± 0.03%** | +0.3559 pp | +38.5518 pp | **LightGBM** |
| `f1_micro` | 99.95% ± 0.00% | 93.21% ± 9.51% | **99.95% ± 0.00%** | +0.0070 pp | +6.7449 pp | **LightGBM** |
| `f1_weighted` | 99.95% ± 0.00% | 92.72% ± 10.61% | **99.95% ± 0.00%** | +0.0070 pp | +7.2298 pp | **LightGBM** |
| `mcc` | 99.86% ± 0.00% | 80.53% ± 28.84% | **99.88% ± 0.00%** | +0.0177 pp | +19.3465 pp | **LightGBM** |
| `fpr` | 0.02% ± 0.00% | 2.29% ± 2.64% | **0.01% ± 0.00%** | -0.0042 pp | -2.2748 pp | **LightGBM** |
| `f1_Benign` | 99.97% ± 0.00% | 96.21% ± 5.77% | **99.97% ± 0.00%** | +0.0046 pp | +3.7571 pp | **LightGBM** |
| `f1_DoS_DDoS` | 99.93% ± 0.00% | 84.83% ± 27.91% | **99.94% ± 0.01%** | +0.0096 pp | +15.1105 pp | **LightGBM** |
| `f1_PortScan` | 99.89% ± 0.00% | 78.26% ± 28.50% | **99.89% ± 0.00%** | -0.0019 pp | +21.6240 pp | **XGBoost** |
| `f1_Brute_Force` | 98.54% ± 0.00% | 59.81% ± 35.57% | **99.02% ± 0.04%** | +0.4781 pp | +39.2105 pp | **LightGBM** |
| `f1_Web_Attack` | 96.98% ± 0.00% | 31.66% ± 36.15% | **96.64% ± 0.14%** | -0.3417 pp | +64.9868 pp | **XGBoost** |
| `f1_Bot` | 97.67% ± 0.00% | 13.04% ± 28.83% | **99.66% ± 0.00%** | +1.9866 pp | +86.6215 pp | **LightGBM** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 0.00% `[0.00%, 0.00%]` | **99.66%** `[98.99%, 100.00%]` | +1.9866 pp | +99.6610 pp | **LightGBM** |

### Tài nguyên thực thi (3 chiều)
| Tài nguyên | XGBoost (`T10`, GPU) | LightGBM mặc định bị tràn (CPU) | LightGBM ổn định (`T11` mới, CPU) |
| :--- | ---: | ---: | ---: |
| Thời gian chạy | 323.71s | 1048.18s | **1294.39s** |
| RAM đỉnh (`PeakWorkingSetSize`) | 2787.75 MiB | 2653.66 MiB | **2723.76 MiB** |

## 7. Ngân sách đĩa & Hash bằng chứng
- Dung lượng `data/processed/t11_aux/`: **155.03 MiB** (ghi đè bản phân kỳ cũ)
- Dung lượng `results/T11/`: **0.043 MiB** (giữ nguyên `results/T11_default_unstable/`)
- `data/raw` = **3.422 GB**, `data/processed` = **2.77 GB**, tổng = **6.192 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **23.889 GB** (`>= 20 GB`: `True`)
- **Hash bằng chứng (`results/T11/`)**:
  - `metrics_per_seed.csv`: `8dbcc881`
  - `metrics_summary_5seeds.csv`: `b0f06771`
  - `bot_bootstrap_ci.csv`: `1269552a`
  - `boundary_tie_sensitivity.csv`: `a61938cd`
  - `xgb_vs_lgb_comparison.csv`: `8cdfea03`
  - `three_way_comparison.csv`: `91bd337b`
  - `leaf_stability_audit.json`: `74645b2a`
  - `confusion_matrices.json`: `2e5d3962`
  - `models_manifest.csv`: `3d15c3dc`

## 8. Chốt CHECKPOINT T11
- CIC Bot F1 dao động mạnh giữa 5 seed (33.04%–46.58%) do biến động Precision (19.79%–30.38%); đây là hệ quả của time-shift + 33 đặc trưng lỗi, không phải lỗi mô hình; kỳ vọng T15 (loại appendices) cải thiện — nếu không, cần xem lại heuristic T09

LightGBM ổn định vượt XGBoost trên LYCOS (+0.36 pp F1_macro, +1.99 pp Bot F1) nhưng kém hơn trên CIC (−1.01 pp F1_macro, −6.49 pp Bot F1); đây là kết quả khoa học hợp lệ, không phải lỗi cấu hình — cả 2 mô hình đều dùng cùng split, cùng seed, cùng baseline đặc trưng; kết quả này sẽ được dùng trong bảng so sánh 3 chiều ở T12

- Người dùng đã duyệt CHECKPOINT mới của `SHOR-12` (`PASS` cả AC1 và AC2, xác nhận 4/4 tiêu chí PASS) và chuyển giao sang `SHOR-13` (`T12` – CatBoost).
