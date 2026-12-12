# Báo cáo huấn luyện LightGBM baseline (5 seed) — T11 (`SHOR-12`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T10:43:46+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T11; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).
- **Cấu hình LightGBM cố định (không dùng tập test để chọn siêu tham số hay early stopping)**:
  - Phiên bản: `lightgbm 4.7.0`
  - Siêu tham số: `num_leaves=31`, `learning_rate=0.05`, `n_estimators=400`, `boosting_type=gbdt`, `objective=multiclass`, `num_class=6`, `subsample=1.0`, `colsample_bytree=1.0`, `device=cpu`, `n_jobs=16`, `force_col_wise=True`, `deterministic=True`, `early_stopping_rounds=None`.
  - Danh sách 5 seed cố định: `[42, 43, 44, 45, 46]`.

## 1. Kết quả LightGBM 5 seed (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **57.61% ± 19.06%** | 94.28% ± 7.30% | 93.37% ± 9.44% | 81.97% ± 25.68% | 1.93% ± 1.65% | 96.61% ± 4.20% | 83.85% ± 25.86% | 82.71% ± 34.19% | 37.15% ± 25.23% | 45.34% ± 30.78% | **0.00% ± 0.00%** |
| **LYCOS-IDS2017** | **60.64% ± 23.34%** | 93.21% ± 9.51% | 92.72% ± 10.61% | 80.53% ± 28.84% | 2.29% ± 2.64% | 96.21% ± 5.77% | 84.83% ± 27.91% | 78.26% ± 28.50% | 59.81% ± 35.57% | 31.66% ± 36.15% | **13.04% ± 28.83%** |

## 2. Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n=1000`, `random_state=42`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CIC-IDS2017** (seed 42) | 392 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `[57.32%, 58.29%]` |
| **LYCOS-IDS2017** (seed 42) | 147 | **0.00%** | 0.00% | 0.00% | 0.00 pp | `[61.41%, 62.57%]` |

- Chẩn đoán `Bot` (seed 42):
  - **CIC-IDS2017**: `Precision = 0.00%`, `Recall = 0.00%`, `F1 = 0.00%` (`TP=0`, `FN=392`, `FP=300`, FP nguồn: `{'Benign': 296, 'DoS/DDoS': 4}`).
  - **LYCOS-IDS2017**: `Precision = 0.00%`, `Recall = 0.00%`, `F1 = 0.00%` (`TP=0`, `FN=147`, `FP=372`, FP nguồn: `{'Benign': 84, 'DoS/DDoS': 288}`).

## 3. Sensitivity check `boundary_tie` (dùng `boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 57.6121% | 57.6862% | +0.0741 pp |
| `f1_micro` | 94.2753% | 94.7099% | +0.4346 pp |
| `f1_weighted` | 93.3684% | 93.9689% | +0.6005 pp |
| `f1_Benign` | 96.6128% | 96.9270% | +0.3142 pp |
| `f1_DoS_DDoS` | 83.8542% | 83.5689% | -0.2853 pp |
| `f1_PortScan` | 82.7145% | 83.8651% | +1.1506 pp |
| `f1_Brute_Force` | 37.1473% | 37.3570% | +0.2097 pp |
| `f1_Web_Attack` | 45.3440% | 44.3991% | -0.9449 pp |
| `f1_Bot` | 0.0000% | 0.0000% | +0.0000 pp |

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 4. So sánh trực tiếp XGBoost (`T10`) vs LightGBM (`T11`) trên cùng split T08, cùng 5 seed 42–46

### CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM (`T11`) | `LGB - XGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.8146% ± 0.0000% | 57.6121% ± 19.0613% | -32.2025 pp | **XGBoost** |
| `f1_micro` | 99.7546% ± 0.0000% | 94.2753% ± 7.3020% | -5.4793 pp | **XGBoost** |
| `f1_weighted` | 99.8043% ± 0.0000% | 93.3684% ± 9.4404% | -6.4359 pp | **XGBoost** |
| `mcc` | 99.3336% ± 0.0000% | 81.9673% ± 25.6772% | -17.3663 pp | **XGBoost** |
| `fpr` | 0.2618% ± 0.0000% | 1.9334% ± 1.6528% | +1.6716 pp | **XGBoost** |
| `f1_Benign` | 99.8465% ± 0.0000% | 96.6128% ± 4.2006% | -3.2337 pp | **XGBoost** |
| `f1_DoS_DDoS` | 99.8954% ± 0.0000% | 83.8542% ± 25.8639% | -16.0412 pp | **XGBoost** |
| `f1_PortScan` | 99.8518% ± 0.0000% | 82.7145% ± 34.1889% | -17.1373 pp | **XGBoost** |
| `f1_Brute_Force` | 99.2903% ± 0.0000% | 37.1473% ± 25.2256% | -62.1430 pp | **XGBoost** |
| `f1_Web_Attack` | 94.3262% ± 0.0000% | 45.3440% ± 30.7842% | -48.9822 pp | **XGBoost** |
| `f1_Bot` | 45.6776% ± 0.0000% | 0.0000% ± 0.0000% | -45.6776 pp | **XGBoost** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 0.00% `[0.00%, 0.00%]` | -45.6776 pp | **XGBoost** |

### LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM (`T11`) | `LGB - XGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.8322% ± 0.0000% | 60.6363% ± 23.3394% | -38.1959 pp | **XGBoost** |
| `f1_micro` | 99.9453% ± 0.0000% | 93.2074% ± 9.5056% | -6.7379 pp | **XGBoost** |
| `f1_weighted` | 99.9452% ± 0.0000% | 92.7224% ± 10.6092% | -7.2228 pp | **XGBoost** |
| `mcc` | 99.8610% ± 0.0000% | 80.5322% ± 28.8443% | -19.3288 pp | **XGBoost** |
| `fpr` | 0.0190% ± 0.0000% | 2.2896% ± 2.6444% | +2.2706 pp | **XGBoost** |
| `f1_Benign` | 99.9662% ± 0.0000% | 96.2137% ± 5.7731% | -3.7525 pp | **XGBoost** |
| `f1_DoS_DDoS` | 99.9338% ± 0.0000% | 84.8329% ± 27.9076% | -15.1009 pp | **XGBoost** |
| `f1_PortScan` | 99.8906% ± 0.0000% | 78.2647% ± 28.5040% | -21.6259 pp | **XGBoost** |
| `f1_Brute_Force` | 98.5433% ± 0.0000% | 59.8109% ± 35.5675% | -38.7324 pp | **XGBoost** |
| `f1_Web_Attack` | 96.9849% ± 0.0000% | 31.6564% ± 36.1503% | -65.3285 pp | **XGBoost** |
| `f1_Bot` | 97.6744% ± 0.0000% | 13.0395% ± 28.8253% | -84.6349 pp | **XGBoost** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 0.00% `[0.00%, 0.00%]` | -97.6744 pp | **XGBoost** |

## 5. DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION — Sự cố phân kỳ số học (Leaf Explosion)
- **Hiện tượng**: Cả 10/10 mô hình LightGBM `4.7.0` chạy theo cấu hình mặc định ticket (`num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type=gbdt`, với mặc định thư viện `reg_lambda=0.0`, `max_delta_step=0.0`) đều bị **bùng nổ giá trị lá Newton-step (`±3.78×10^6` đến `±3.22×10^7`)** — phát hiện hoàn toàn từ trọng số cây huấn luyện (không cần dùng tập test), khiến `CIC seed 43` dừng sớm ở `2,370/2,400` cây và `LYCOS seed 42` dừng sớm ở `1,920/2,400` cây (làm FAIL 1/64 test tự động `test_t11_all_5_seeds_saved_and_no_test_tuning`), lưu tại `results/T11/discrepancy_lgb_explosion.json` (`sha256=4ba9065f`):
  - **CIC-IDS2017** (`5/5` seed): `min_leaf` từ `-13,140,127` đến `-3,786,256`, `max_leaf` từ `+2,650,655` đến `+11,808,166`, mỗi mô hình có **`16,928–18,716` lá `|value| > 50`** (`1,545–2,142` lá `> 10,000`).
  - **LYCOS-IDS2017** (`5/5` seed): `min_leaf` từ `-30,685,999` đến `-3,678,517`, `max_leaf` từ `+1,858,652` đến `+32,165,514`, mỗi mô hình có **`12,023–15,052` lá `|value| > 50`** (`627–1,537` lá `> 10,000`).
- **Nguyên nhân kỹ thuật**: Trong `multiclass` trên dữ liệu mất cân bằng cực đoan (`Bot = 0.04%–0.08%` của `1.47M–2.02M` dòng), khi xác suất dự đoán lớp thiểu số tiệm cận `0`/`1`, đạo hàm bậc 2 (Hessian `2*p*(1-p)`) giảm về `~1e-12`. Khác với XGBoost (mặc định `reg_lambda=1.0`), LightGBM mặc định `reg_lambda=0.0` và `max_delta_step=0.0`, khiến bước cập nhật `-sum(g)/(sum(h)+0)` tràn số học, làm sụp đổ phân bố xác suất softmax (tạo `std = 19%–23%` và `Bot F1 = 0%`).
- **Tuân thủ nguyên tắc chống rò rỉ**: Không tự ý đổi siêu tham số sau khi thấy kết quả test; giữ nguyên toàn bộ số đo thực của lần chạy mặc định và **dừng chờ người dùng chọn phương án `(a)` hoặc `(b)` tại CHECKPOINT**:
  - **(a)** Giữ nguyên kết quả mặc định bị phân kỳ (`reg_lambda=0.0`) và đánh dấu chờ thảo luận ở `SHOR-23`.
  - **(b) (Khuyến nghị để bảo toàn giá trị khoa học cho T14/T17/T21)**: Giữ nguyên 100% siêu tham số của ticket (`num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type=gbdt`) và chỉ bật cơ chế ổn định số học chuẩn dựa trên chẩn đoán tập huấn luyện (`reg_lambda=1.0` tương đương mặc định XGBoost + `max_delta_step=1.0`, `min_sum_hessian_in_leaf=1.0`), sau đó huấn luyện lại `SHOR-12` (lưu giữ song song bằng chứng bản mặc định bị tràn số trong `discrepancy_lgb_explosion.json`).

## 6. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **2653.66 MiB**
- Dung lượng `data/processed/t11_aux/` (10 mô hình `.txt` + 10 dự đoán test `.npy`): **161.27 MiB**
- Dung lượng `results/T11/`: **0.018 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.776 GB**, tổng = **6.198 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **23.887 GB** (`>= 20 GB`: `True`)
- **Hash bằng chứng (`results/T11/`)**:
  - `metrics_per_seed.csv`: `b034a213`
  - `metrics_summary_5seeds.csv`: `b9c54b7a`
  - `bot_bootstrap_ci.csv`: `5f66773b`
  - `boundary_tie_sensitivity.csv`: `7f9e0aa5`
  - `xgb_vs_lgb_comparison.csv`: `df783d46`
  - `confusion_matrices.json`: `e1f3f16b`
  - `models_manifest.csv`: `7201273c`
  - `discrepancy_lgb_explosion.json`: `4ba9065f`

## 7. CHECKPOINT & DISCREPANCY chờ duyệt
- Dừng tại trạng thái `In Progress` chờ người dùng quyết định `(a)/(b)` cho `DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION` và duyệt kết quả T11 trước khi chuyển `SHOR-12` sang `Done`.
