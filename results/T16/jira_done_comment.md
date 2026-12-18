### [CHỐT CHECKPOINT T16 — SHOR-17 | ĐÓNG TICKET]

- **Quyết định người dùng (2026-12-18):** Duyệt CHECKPOINT T16 sau khi hoàn tất Phần A (A.1–A.8), Phần B.1 (40 đặc trưng hài hòa) và Phần B.2 (kiểm tra nhãn theo ngày & `labelling.py`).
- **Checklist ACCEPTANCE:**
  - AC1 (Bảng cross-dataset 2×2 + theo lớp + tách CI gộp 5 seed vs seed 42 + FNR & Recall theo lớp): **PASS** (`results/T16/t16_cross_dataset_summary.csv`, `results/T16/t16_per_class_metrics.csv`, `results/T16/t16_false_alarms_10m.csv`).
  - AC2 (Liệt kê 15 đặc trưng hoạt động bị loại vì không có đối ứng 1-1): **PASS** (`results/T16/t16_dropped_features.csv`).
  - AC3 (Kết luận nguyên văn A.7 + bổ sung B.1/B.2): **PASS** (`results/T16/t16_report.md`, `results/T16/t16_harmonized_40_summary.csv`, `results/T16/t16_label_audit_rules.json`).
- **Sai lệch:** Không phát sinh DISCREPANCY mới.
- **Trạng thái đích:** Chuyển `SHOR-17` từ `In Progress` sang `Done` (`transitionId=41`).
- **Việc tiếp theo:** Bắt đầu `SHOR-18` (`T17` — Tính TreeSHAP) trên nhánh `shor-18-treeshap`.
