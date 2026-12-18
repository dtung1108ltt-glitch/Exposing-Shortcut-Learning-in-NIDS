### [SHOR-18 / T17] Kết quả tính TreeSHAP (3 mô hình Boosting × 2 bộ dữ liệu × 5 seed)

**Kết quả:** Đã lấy mẫu kiểm thử phân tầng `N = 20,000` cho mỗi bộ dữ liệu (`StratifiedShuffleSplit`, `random_state=42`, chỉ trên tập test T08, 0 rò rỉ) và chạy `shap.TreeExplainer` (`tree_path_dependent`, `model_output='raw'`, theo lô `batch_size=2,000`) cho toàn bộ **30/30 mô hình** (`XGBoost`, `LightGBM ổn định`, `CatBoost lr=0.1` × 2 bộ × 5 seed `42..46`). Đã lưu 30 mảng SHAP có dấu `(20000, F, 6)` dạng `float32 .npy` tại `data/processed/t17_shap/` (`993.44 MiB`) và chốt quy ước gộp dùng chung cho T17–T21: `I[f] = mean_{i,c}(|S[i,f,c]|)` kèm quy tắc cộng có dấu trước khi lấy trị tuyệt đối cho các cột trùng ở T18–T21.

**Artifact:** `results/T17/shap_aggregation_convention.json`, `results/T17/t17_additivity_audit.csv`, `results/T17/t17_runtime_memory_log.csv`, `results/T17/t17_global_importance_all_seeds.csv`, `results/T17/t17_global_importance_summary.csv`, `results/T17/t17_per_class_importance_seed42.csv`, `results/T17/t17_expected_values.json`, `results/T17/t17_sample_audit.json`, `results/T17/t17_report.md`, `results/T17/run_config.json`, `src/t17_treeshap.py`, `tests/test_t17_treeshap.py`; dữ liệu `.npy` cục bộ (không commit): `data/processed/t17_shap/` (nhánh `shor-18-treeshap`).

**Checklist ACCEPTANCE:**
- AC1 (Kiểm tra tính cộng tính): **PASS** — `30/30` mô hình khớp `sum(SHAP) + expected_value == raw_margin`: max `|err|` float64 = `3.534e-05` (XGB `3.534e-05`, LGB `6.928e-14`, CB `2.132e-14`), max `|err|` sau lưu/nạp `float32 .npy` = `3.534e-05`, đối chiếu `softmax` với xác suất `T10–T12` có max `|Δproba|` = `9.262e-07` và khớp nhãn `argmax` = `100.0000%` (`results/T17/t17_additivity_audit.csv`).
- AC2 (Ghi lại thời gian chạy và bộ nhớ): **PASS** — đã ghi đầy đủ theo từng mô hình/seed (`results/T17/t17_runtime_memory_log.csv`); tổng thời gian chạy TreeSHAP 30 mô hình = `303.28s` (tổng toàn script `313.59s`), peak RAM tiến trình = `1507.54 MiB`.

**Sai lệch:** Không phát sinh DISCREPANCY. Ghi chú kỹ thuật: 5 mô hình XGBoost `seed 42..46` trùng byte (tất định trên GPU với `subsample=1.0, colsample_bytree=1.0`), nên `std=0.0` của XGBoost không dùng làm bằng chứng ổn định ngẫu nhiên.

**Tài nguyên:** Tổng thời gian `313.59s`, peak RAM `1507.54 MiB`, đĩa `data/raw + data/processed = 6.455 / 10.0 GiB`, ổ `D:` còn trống `22.607 GiB`.

**Việc tiếp theo:** Chuyển `SHOR-18` sang `Done`, sau đó thực hiện `SHOR-19` (`T18` — Biểu đồ SHAP Beeswarm/Bar plot và bảng Top-10 có gộp 4 cặp cột trùng & gắn cờ đặc trưng lỗi T07).
