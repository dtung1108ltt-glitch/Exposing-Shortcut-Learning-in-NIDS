# Báo cáo huấn luyện CatBoost cố định `learning_rate=0.1` (5 seed) — T12 (`SHOR-13`, CHECKPOINT mới)

- **Thời điểm chạy**: `2026-12-12T11:46:18+07:00`
- **Phạm vi dữ liệu & split**:
  - Đúng **6 nhóm đích sau T06** (không Heartbleed, **chưa loại appendices** — baseline T12; loại appendices thuộc T15).
  - Dùng nguyên bảng chỉ mục T08 (`cic_split_indices.parquet=388253a4`, `lycos_split_indices.parquet=78796bde`), không chia lại.
  - Đặc trưng baseline T05: **70** đặc trưng CIC-IDS2017 / **73** đặc trưng LYCOS-IDS2017 (0 cột định danh/Timestamp/nhãn).

## Sự cố overshoot (bản mặc định `auto lr=0.5` — `DISCREPANCY-T12-CB-AUTO-LR-LEAF-OVERSHOOT`)
- Ở lần chạy mặc định đầu tiên không ấn định `learning_rate`, CatBoost `1.2.10` GPU tự chọn `learning_rate = 0.5` (gấp 5× XGBoost `0.1` và 10× LightGBM `0.05`), phát sinh **`77 / 1,920,000` lá (`0.0040%`) có `|value| > 50`** (CIC `[-652.67, +655.67]`, LYCOS `[-140.30, +120.67]`), làm **68/69 `pytest` PASS** (`1` FAIL tại `test_t12_all_5_seeds_saved_and_no_test_tuning`) và CatBoost xếp hạng **3/3** về `F1_macro` trên cả CIC (`88.35%`) lẫn LYCOS (`98.37%`).
- Toàn bộ 11 tệp báo cáo/kết quả bản `auto lr=0.5` đã được lưu nguyên trạng tại `results/T12_default_auto_lr/` (`discrepancy_cb_leaf_overshoot.json=c8d1e405`) cùng 10 `.cbm` + 10 `_test_proba.npy` tại `data/processed/t12_default_auto_lr_aux/`.

## Cấu hình cố định (đã duyệt phương án `(b)` tại Jira `commentId=10040`)
- Phiên bản: `catboost 1.2.10`
- **Giữ nguyên 100% siêu tham số ticket**: `depth=6`, `iterations=500`, `loss_function=MultiClass`, `l2_leaf_reg=3.0`, 5 seed cố định `[42, 43, 44, 45, 46]`.
- **Cố định `learning_rate = 0.1`** (tương đương XGBoost T10 để so sánh công bằng): `fixed to 0.1 to match XGBoost T10 for fair comparison; GPU auto=0.5 caused 77 leaves >50 and unfair comparison`; `device=GPU`, `thread_count=16`, `early_stopping_rounds=None`, không dùng tập test chọn siêu tham số.

## 1. Bảng xác nhận tiêu chí PASS & Ràng buộc số học (`leaf_stability_audit.json`, `08c7c3df`)

| Tiêu chí | Kết quả | Chi tiết thực đo |
| :--- | :--- | :--- |
| 10/10 mô hình đủ 500 vòng (`500` cây đối xứng/mô hình) | **`True`** | CIC: 5/5 đủ `500/500`; LYCOS: 5/5 đủ `500/500` |
| 0 lá `|value| > 50` trên 10/10 mô hình | **`True`** | CIC: `[-3.4469, +2.0464]`; LYCOS: `[-7.3035, +4.0431]`; tổng `>50` = `0` |
| `Bot` F1 95% CI không còn `[0.00%, 0.00%]` | **`True`** | CIC: `47.34% [45.66%, 48.97%]`; LYCOS: `99.66% [98.99%, 100.00%]` |
| Toàn bộ bộ kiểm thử `pytest` | **`PASS (69/69 PASS)`** | `69 passed in 22.80s` (`tests/test_t12_catboost.py` 4/4 PASS) |

| Bộ dữ liệu | Seed | Số cây xây / yêu cầu | `min_leaf` | `max_leaf` | Số lá `|value| > 50` | Đủ 500 vòng? |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `CIC-IDS2017` | 42 | 500 / 500 | -1.6481 | +1.6548 | **0** | `True` |
| `CIC-IDS2017` | 43 | 500 / 500 | -2.1676 | +1.8068 | **0** | `True` |
| `CIC-IDS2017` | 44 | 500 / 500 | -1.8947 | +2.0464 | **0** | `True` |
| `CIC-IDS2017` | 45 | 500 / 500 | -3.4469 | +2.0172 | **0** | `True` |
| `CIC-IDS2017` | 46 | 500 / 500 | -2.4245 | +1.6941 | **0** | `True` |
| `LYCOS-IDS2017` | 42 | 500 / 500 | -7.3035 | +3.9234 | **0** | `True` |
| `LYCOS-IDS2017` | 43 | 500 / 500 | -6.3469 | +2.5856 | **0** | `True` |
| `LYCOS-IDS2017` | 44 | 500 / 500 | -5.6228 | +4.0431 | **0** | `True` |
| `LYCOS-IDS2017` | 45 | 500 / 500 | -4.7942 | +1.9235 | **0** | `True` |
| `LYCOS-IDS2017` | 46 | 500 / 500 | -1.5105 | +3.4025 | **0** | `True` |

## 2. Bảng kết quả 5 seed CatBoost (`mean ± std`, đơn vị %)

| Bộ dữ liệu | F1 Macro | F1 Micro (=Acc) | F1 Weighted | MCC | FPR | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | **89.51% ± 0.23%** | 99.65% ± 0.10% | 99.70% ± 0.10% | 99.06% ± 0.26% | 0.37% ± 0.13% | 99.78% ± 0.06% | 99.55% ± 0.30% | 99.83% ± 0.00% | 98.87% ± 0.02% | 91.94% ± 0.80% | **47.06% ± 1.28%** |
| **LYCOS-IDS2017** | **99.11% ± 0.09%** | 99.95% ± 0.00% | 99.95% ± 0.00% | 99.87% ± 0.01% | 0.02% ± 0.00% | 99.97% ± 0.00% | 99.94% ± 0.01% | 99.88% ± 0.01% | 98.87% ± 0.18% | 96.35% ± 0.64% | **99.66% ± 0.00%** |

## 3. Bảng Bootstrap 95% CI cho F1 lớp `Bot` (Stratified Bootstrap, `n=1000`, `random_state=42`)

| Bộ dữ liệu | `n_test` lớp `Bot` | Point Estimate (`Bot` F1) | 95% CI Lower | 95% CI Upper | Độ rộng CI (pp) | TP / FN / FP (seed 42) | Macro-F1 95% CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **CIC-IDS2017** (seed 42) | 392 | **47.34%** | 45.66% | 48.97% | 3.31 pp | `TP=392, FN=0, FP=872` | `[89.13%, 89.99%]` |
| **LYCOS-IDS2017** (seed 42) | 147 | **99.66%** | 98.99% | 100.00% | 1.01 pp | `TP=147, FN=0, FP=1` | `[98.99%, 99.45%]` |

## 4. Bảng Sensitivity check `boundary_tie` (`boundary_tie_rows.parquet`, `sha256=61d3a2ad`)
### CIC-IDS2017 (`503,991 -> 487,083` mẫu test; loại `16,908` dòng test trong `52,018` `boundary_tie_rows.parquet`)
| Chỉ số | Trước loại biên | Sau loại biên | Chênh lệch (`delta_pp`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 89.5055% | 89.4068% | -0.0987 pp |
| `f1_micro` | 99.6529% | 99.6419% | -0.0110 pp |
| `f1_weighted` | 99.6988% | 99.6895% | -0.0094 pp |
| `f1_Benign` | 99.7841% | 99.7843% | +0.0002 pp |
| `f1_DoS_DDoS` | 99.5490% | 99.5181% | -0.0308 pp |
| `f1_PortScan` | 99.8326% | 99.7469% | -0.0856 pp |
| `f1_Brute_Force` | 98.8662% | 98.8562% | -0.0100 pp |
| `f1_Web_Attack` | 91.9388% | 91.4728% | -0.4660 pp |
| `f1_Bot` | 47.0625% | 47.0625% | +0.0000 pp |

### LYCOS-IDS2017 (`367,500 -> 367,500` mẫu test; `0` dòng biên)
- `0` dòng thuộc `boundary_tie_rows.parquet` → mọi chỉ số **bất biến (`0.0000 pp`)**.

## 5. Bảng so sánh 3 chiều đầy đủ — CIC-IDS2017 (70 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 89.81% ± 0.00% | 88.81% ± 1.10% | **89.51% ± 0.23%** | -0.3091 pp | +0.6976 pp | **XGBoost** |
| `f1_micro` | 99.75% ± 0.00% | 99.69% ± 0.06% | **99.65% ± 0.10%** | -0.1017 pp | -0.0381 pp | **XGBoost** |
| `f1_weighted` | 99.80% ± 0.00% | 99.77% ± 0.04% | **99.70% ± 0.10%** | -0.1055 pp | -0.0690 pp | **XGBoost** |
| `mcc` | 99.33% ± 0.00% | 99.16% ± 0.17% | **99.06% ± 0.26%** | -0.2742 pp | -0.1039 pp | **XGBoost** |
| `fpr` | 0.26% ± 0.00% | 0.34% ± 0.08% | **0.37% ± 0.13%** | +0.1042 pp | +0.0236 pp | **XGBoost** |
| `f1_Benign` | 99.85% ± 0.00% | 99.81% ± 0.04% | **99.78% ± 0.06%** | -0.0624 pp | -0.0222 pp | **XGBoost** |
| `f1_DoS_DDoS` | 99.90% ± 0.00% | 99.90% ± 0.00% | **99.55% ± 0.30%** | -0.3464 pp | -0.3477 pp | **LightGBM** |
| `f1_PortScan` | 99.85% ± 0.00% | 99.85% ± 0.00% | **99.83% ± 0.00%** | -0.0192 pp | -0.0132 pp | **XGBoost** |
| `f1_Brute_Force` | 99.29% ± 0.00% | 99.24% ± 0.03% | **98.87% ± 0.02%** | -0.4241 pp | -0.3692 pp | **XGBoost** |
| `f1_Web_Attack` | 94.33% ± 0.00% | 94.88% ± 0.48% | **91.94% ± 0.80%** | -2.3874 pp | -2.9409 pp | **LightGBM** |
| `f1_Bot` | 45.68% ± 0.00% | 39.18% ± 6.41% | **47.06% ± 1.28%** | +1.3849 pp | +7.8788 pp | **CatBoost** |
| `Bot F1 (95% CI)` | 45.68% `[44.10%, 47.26%]` | 46.58% `[44.93%, 48.10%]` | **47.34%** `[45.66%, 48.97%]` | +1.6654 pp | +0.7677 pp | **CatBoost** |

## 6. Bảng so sánh 3 chiều đầy đủ — LYCOS-IDS2017 (73 đặc trưng)
| Chỉ số | XGBoost (`T10`) | LightGBM ổn định (`T11`) | CatBoost cố định `lr=0.1` (`T12`) | `CatBoost − XGB` | `CatBoost − LGB` | Tốt hơn |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `f1_macro` | 98.83% ± 0.00% | 99.19% ± 0.03% | **99.11% ± 0.09%** | +0.2804 pp | -0.0755 pp | **LightGBM** |
| `f1_micro` | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.95% ± 0.00%** | +0.0035 pp | -0.0035 pp | **LightGBM** |
| `f1_weighted` | 99.95% ± 0.00% | 99.95% ± 0.00% | **99.95% ± 0.00%** | +0.0035 pp | -0.0035 pp | **LightGBM** |
| `mcc` | 99.86% ± 0.00% | 99.88% ± 0.00% | **99.87% ± 0.01%** | +0.0088 pp | -0.0089 pp | **LightGBM** |
| `fpr` | 0.02% ± 0.00% | 0.01% ± 0.00% | **0.02% ± 0.00%** | -0.0010 pp | +0.0032 pp | **LightGBM** |
| `f1_Benign` | 99.97% ± 0.00% | 99.97% ± 0.00% | **99.97% ± 0.00%** | +0.0028 pp | -0.0018 pp | **LightGBM** |
| `f1_DoS_DDoS` | 99.93% ± 0.00% | 99.94% ± 0.01% | **99.94% ± 0.01%** | +0.0055 pp | -0.0041 pp | **LightGBM** |
| `f1_PortScan` | 99.89% ± 0.00% | 99.89% ± 0.00% | **99.88% ± 0.01%** | -0.0093 pp | -0.0074 pp | **XGBoost** |
| `f1_Brute_Force` | 98.54% ± 0.00% | 99.02% ± 0.04% | **98.87% ± 0.18%** | +0.3312 pp | -0.1469 pp | **LightGBM** |
| `f1_Web_Attack` | 96.98% ± 0.00% | 96.64% ± 0.14% | **96.35% ± 0.64%** | -0.6344 pp | -0.2927 pp | **XGBoost** |
| `f1_Bot` | 97.67% ± 0.00% | 99.66% ± 0.00% | **99.66% ± 0.00%** | +1.9866 pp | +0.0000 pp | **LightGBM/CatBoost** |
| `Bot F1 (95% CI)` | 97.67% `[95.77%, 99.32%]` | 99.66% `[98.99%, 100.00%]` | **99.66%** `[98.99%, 100.00%]` | +1.9866 pp | +0.0000 pp | **LightGBM/CatBoost** |

## 7. Bảng tài nguyên thực thi 3 chiều & Ngân sách đĩa
| Hạng mục | XGBoost (`T10`, GPU) | LightGBM ổn định (`T11`, CPU) | CatBoost cố định `lr=0.1` (`T12`, GPU) |
| :--- | ---: | ---: | ---: |
| Thời gian chạy | 323.71s | 1294.39s | **209.37s** |
| RAM đỉnh (`PeakWorkingSetSize`) | 2787.75 MiB | 2723.76 MiB | **3214.53 MiB** |
| Dung lượng aux + results | 133.49 + 0.016 MiB | 155.03 + 0.043 MiB | **117.37 + 0.046 MiB** |
| Tổng `data/raw + data/processed` | 6.041 / 10 GB | 6.192 / 10 GB | **6.421 / 10 GB (`<=10 GB: True`)** |
| Ổ `D:` còn trống | 24.048 GB | 23.889 GB | **23.657 GB (`>=20 GB: True`)** |

## 8. Bảng so sánh trước/sau: CatBoost `auto lr=0.5` (`T12_default_auto_lr`) vs CatBoost cố định `lr=0.1` (`T12` mới)

### CIC-IDS2017
| Chỉ số | CatBoost `auto lr=0.5` | CatBoost cố định `lr=0.1` | Chênh lệch (`lr=0.1 − auto=0.5`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 88.35% ± 0.93% | **89.51% ± 0.23%** | +1.1505 pp |
| `f1_micro` | 99.43% ± 0.33% | **99.65% ± 0.10%** | +0.2212 pp |
| `f1_weighted` | 99.50% ± 0.33% | **99.70% ± 0.10%** | +0.1959 pp |
| `mcc` | 98.48% ± 0.88% | **99.06% ± 0.26%** | +0.5806 pp |
| `fpr` | 0.66% ± 0.43% | **0.37% ± 0.13%** | -0.2975 pp |
| `f1_Benign` | 99.65% ± 0.21% | **99.78% ± 0.06%** | +0.1389 pp |
| `f1_DoS_DDoS` | 99.00% ± 1.10% | **99.55% ± 0.30%** | +0.5532 pp |
| `f1_PortScan` | 99.83% ± 0.01% | **99.83% ± 0.00%** | -0.0012 pp |
| `f1_Brute_Force` | 98.94% ± 0.11% | **98.87% ± 0.02%** | -0.0741 pp |
| `f1_Web_Attack` | 92.05% ± 1.52% | **91.94% ± 0.80%** | -0.1146 pp |
| `f1_Bot` | 40.66% ± 5.07% | **47.06% ± 1.28%** | +6.4010 pp |
| `Bot F1 (95% CI)` | 33.92% `[32.89%, 35.06%]` | **47.34%** `[45.66%, 48.97%]` | +13.4183 pp |

### LYCOS-IDS2017
| Chỉ số | CatBoost `auto lr=0.5` | CatBoost cố định `lr=0.1` | Chênh lệch (`lr=0.1 − auto=0.5`) |
| :--- | ---: | ---: | ---: |
| `f1_macro` | 98.37% ± 0.86% | **99.11% ± 0.09%** | +0.7413 pp |
| `f1_micro` | 99.92% ± 0.04% | **99.95% ± 0.00%** | +0.0322 pp |
| `f1_weighted` | 99.92% ± 0.04% | **99.95% ± 0.00%** | +0.0321 pp |
| `mcc` | 99.79% ± 0.10% | **99.87% ± 0.01%** | +0.0816 pp |
| `fpr` | 0.06% ± 0.05% | **0.02% ± 0.00%** | -0.0396 pp |
| `f1_Benign` | 99.95% ± 0.02% | **99.97% ± 0.00%** | +0.0209 pp |
| `f1_DoS_DDoS` | 99.94% ± 0.01% | **99.94% ± 0.01%** | +0.0040 pp |
| `f1_PortScan` | 99.73% ± 0.23% | **99.88% ± 0.01%** | +0.1496 pp |
| `f1_Brute_Force` | 98.93% ± 0.11% | **98.87% ± 0.18%** | -0.0517 pp |
| `f1_Web_Attack` | 94.90% ± 0.82% | **96.35% ± 0.64%** | +1.4541 pp |
| `f1_Bot` | 96.79% ± 5.49% | **99.66% ± 0.00%** | +2.8711 pp |
| `Bot F1 (95% CI)` | 99.32% `[98.33%, 100.00%]` | **99.66%** `[98.99%, 100.00%]` | +0.3367 pp |

- **Hash bằng chứng (`results/T12/`)**:
  - `metrics_per_seed.csv`: `5375253b`
  - `metrics_summary_5seeds.csv`: `b2bdfc34`
  - `bot_bootstrap_ci.csv`: `0fd13ba0`
  - `boundary_tie_sensitivity.csv`: `815687a2`
  - `three_way_comparison.csv`: `1594d78e`
  - `cb_before_after_lr.csv`: `cc8f7d4b`
  - `leaf_stability_audit.json`: `08c7c3df`
  - `confusion_matrices.json`: `a1641f34`
  - `models_manifest.csv`: `a5d30149`

## 9. CHECKPOINT mới chờ duyệt
- Dừng tại trạng thái `In Progress` sau khi đăng comment Jira chứa đủ 7 bảng mới + bảng trước/sau, chờ người dùng duyệt trước khi chuyển `SHOR-13` sang `Done` và giao `SHOR-14` (`T13` – Baselines).
