### [CHECKPOINT T16 — SHOR-17] Kết quả thí nghiệm liên bộ dữ liệu (Cross-dataset CIC-IDS2017 ↔ LYCOS-IDS2017)

**Kết quả:**
- Đã huấn luyện `30` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1` × `2` miền nguồn × `5` seed `42–46`) trên đúng **`64`** đặc trưng ánh xạ `1-1` từ `T07` và đánh giá đủ 4 ô `CIC→CIC`, `CIC→LYCOS`, `LYCOS→LYCOS`, `LYCOS→CIC` trên ranh giới thời gian `T08`.
- **`CIC → LYCOS`**: Macro-F1(6) = `59.02%–62.19%` (giảm trung bình `-28.15 pp` so với `CIC→CIC` 64 đặc trưng), MCC = `16.21%–67.14%`, FPR = `0.0018%–0.0229%`.
- **`LYCOS → CIC`**: Macro-F1(6) = `21.85%–35.11%` (giảm trung bình `-69.34 pp` so với `LYCOS→LYCOS` 64 đặc trưng), MCC = `36.07%–42.41%`, FPR = `0.0722%–2.9332%`.
- Kết luận AC3: **XÁC NHẬN MẠNH (cả hai chiều CIC→LYCOS và LYCOS→CIC đều suy giảm nghiêm trọng Macro-F1 và MCC so với đánh giá nội miền trên đúng 64 đặc trưng chung)**.

**Artifact:** `results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`, `results/T16/t16_dropped_features.csv`, `results/T16/t16_sensitivity_checks.csv`, `results/T16/t16_false_alarms_10m.csv`, `results/T16/t16_shift_and_importance_diagnostics.json`, `results/T16/t16_numerical_stability_audit.json`, `results/T16/t16_report.md`, `data/processed/t16_aux/t16_test_ypred.npz` (`sha256=decd0c1c`).

**Checklist ACCEPTANCE (pending CHECKPOINT T16):**
- AC1 (Bảng cross-dataset + chỉ số theo từng lớp): PASS (pending CHECKPOINT) — `results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`.
- AC2 (Ghi rõ các đặc trưng bị loại vì không có đối ứng): PASS (pending CHECKPOINT) — `results/T16/t16_dropped_features.csv` (15 đặc trưng hoạt động: 6 CIC + 9 LYCOS).
- AC3 (Kết luận xác nhận/bác bỏ nhận định suy giảm khi triển khai thực tế): PASS (pending CHECKPOINT) — `results/T16/t16_report.md`, `results/T16/t16_shift_and_importance_diagnostics.json`.

**Sai lệch:** Không (đã kiểm kê 30/30 mô hình 0 NaN/Inf, completed_all_rounds=True; 0 lá |value|>50 ở LightGBM 10/10, CatBoost 10/10 và XGBoost LYCOS 5/5; XGBoost CIC_64 có 5 lá vượt ngưỡng 50 do 1 lá/40,088 mang giá trị +56.060566 lặp tất định qua 5 seed — khớp mức +51.8081 của XGBoost T10 gốc, không phải bùng nổ số học; 60/60 nhất quán nội bộ `max_abs_diff = 2.22e-16 < 1e-9`).
**Tài nguyên:** Thời gian `2822.66s`, RAM đỉnh `3255.91 MiB`, GPU RTX 4050 (XGB/CB) + CPU 16 luồng (LGB), đĩa `5.484/10.0 GB` (D: trống `24.517 GB`).
**Việc tiếp theo:** DỪNG tại CHECKPOINT T16 chờ người dùng duyệt kết luận trước khi chuyển `SHOR-17` sang `Done` và bắt đầu `SHOR-18` (`T17` TreeSHAP).
