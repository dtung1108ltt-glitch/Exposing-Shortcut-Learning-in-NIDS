**Kết quả (SHOR-22 / T21 — Độ ổn định giải thích RQ3):**
- **Thay thế hoàn toàn các giá trị `†` (`0,50`, `0,75`, `0,85`) và khép `F4`:** Xác minh toán học cả 3 giá trị `†` không thuộc tập hợp lệ `{k/(20-k) : k=0..10}` của Jaccard@Top-10. 100% giá trị đo thực tế (6 cặp chính, 150 cặp cross-seed, 60 cặp intra-seed, 6,000 lượt bootstrap) thỏa mãn `k/(20-k)` chính xác.
- **Trung bình 3 cặp liên mô hình (5-seed mean, T18 merged 67 vs 73, 95% Boot CI B=1,000):** CIC-IDS2017 `ρ = 0.8577` `[0.8549, 0.8585]`, `J@10 = 0.5079` `[0.5079, 0.5079]`; LYCOS-IDS2017 `ρ = 0.7199` `[0.7178, 0.7206]`, `J@10 = 0.4167` `[0.4167, 0.4167]` (`Δρ = -0.1378`, `ΔJ@10 = -0.0913`).
- **Chi tiết 6 cặp mô hình:**
  - CIC-IDS2017 | XGB vs LGB: `ρ = 0.9109` `[0.9080, 0.9120]`, `J@10 = 0.6667` (`8/12`) `[0.6667, 0.6667]` (cross-25: `ρ=0.9018±0.0099`, `J@10=0.6410±0.0523`).
  - CIC-IDS2017 | XGB vs CB: `ρ = 0.8407` `[0.8385, 0.8430]`, `J@10 = 0.4286` (`6/14`) `[0.4286, 0.4286]` (cross-25: `ρ=0.8069±0.0214`, `J@10=0.3905±0.0476`).
  - CIC-IDS2017 | LGB vs CB: `ρ = 0.8214` `[0.8163, 0.8219]`, `J@10 = 0.4286` (`6/14`) `[0.4286, 0.4286]` (cross-25: `ρ=0.7811±0.0271`, `J@10=0.4399±0.0698`).
  - LYCOS-IDS2017 | XGB vs LGB: `ρ = 0.8179` `[0.8168, 0.8204]`, `J@10 = 0.6667` (`8/12`) `[0.6667, 0.6667]` (cross-25: `ρ=0.7972±0.0104`, `J@10=0.5678±0.0920`).
  - LYCOS-IDS2017 | XGB vs CB: `ρ = 0.6603` `[0.6574, 0.6610]`, `J@10 = 0.2500` (`4/16`) `[0.2500, 0.2500]` (cross-25: `ρ=0.6584±0.0281`, `J@10=0.2833±0.0417`).
  - LYCOS-IDS2017 | LGB vs CB: `ρ = 0.6813` `[0.6775, 0.6821]`, `J@10 = 0.3333` (`5/15`) `[0.3333, 0.3333]` (cross-25: `ρ=0.6650±0.0231`, `J@10=0.2745±0.0543`).
- **Mốc nội bộ cùng thuật toán (10 cặp seed 42..46):**
  - CIC-IDS2017 | XGBoost: `ρ = 1.0000±0.0000`, `J@10 = 1.0000±0.0000` [GPU tất định — không dùng làm ổn định ngẫu nhiên].
  - CIC-IDS2017 | LightGBM: `ρ = 0.9762±0.0075`, `J@10 = 0.7667±0.1610`.
  - CIC-IDS2017 | CatBoost: `ρ = 0.9143±0.0115`, `J@10 = 0.6841±0.0812`.
  - LYCOS-IDS2017 | XGBoost: `ρ = 1.0000±0.0000`, `J@10 = 1.0000±0.0000` [GPU tất định — không dùng làm ổn định ngẫu nhiên].
  - LYCOS-IDS2017 | LightGBM: `ρ = 0.9708±0.0084`, `J@10 = 0.7758±0.1090`.
  - LYCOS-IDS2017 | CatBoost: `ρ = 0.8881±0.0179`, `J@10 = 0.5220±0.1090`.

**Artifact:**
- Code & Test: `src/t21_rq3_stability.py`, `tests/test_t21_rq3_stability.py` (nhánh `shor-22-rq3-stability`).
- Bảng & báo cáo: `results/T21/t21_rq3_pairwise_summary.csv`, `results/T21/t21_rq3_pairwise_per_seed.csv`, `results/T21/t21_rq3_intra_model_seeds.csv`, `results/T21/t21_rq3_intra_model_summary.csv`, `results/T21/t21_rq3_sensitivity.csv`, `results/T21/t21_rq3_per_class.csv`, `results/T21/t21_rq3_audit_and_f4.json`, `results/T21/t21_report.md`, `results/T21/run_config.json`.
- Biểu đồ 300 DPI (đính kèm trực tiếp trong bình luận): `rq3_stability_comparison_cic_vs_lycos.png`, `rq3_inter_vs_intra_stability_matrix.png`, `rq3_top10_overlap_and_rank_scatter.png`, `rq3_bootstrap_distributions_and_sensitivity.png`.

**Checklist ACCEPTANCE:**
- AC1 (Thay các giá trị † 0,50, 0,75, 0,85): **PASS** — `results/T21/t21_rq3_pairwise_summary.csv`, `results/T21/t21_rq3_audit_and_f4.json`.
- AC2 (Jaccard nhận giá trị hợp lệ k/(20-k) với tập Top-10): **PASS** — 100% kiểm tra tự động PASS tại `tests/test_t21_rq3_stability.py`.
- AC3 (Bảng RQ3 kèm khoảng tin cậy 95% bootstrap 1.000 lần + mốc intra-seed): **PASS** — `results/T21/t21_report.md`, `results/T21/t21_rq3_intra_model_summary.csv`, 4 biểu đồ 300 DPI.

**Sai lệch:** `DISCREPANCY-T21-F4-INVALID-JACCARD` và `DISCREPANCY-T21-RQ3-DIRECTION-AND-MAGNITUDE` (chuyển SHOR-23/T22 cập nhật báo cáo).

**Tài nguyên:** Thời gian chạy `20.48s`, Peak RAM `1064.81 MiB`, đĩa `6.456/10.0 GiB`, ổ `D:` trống `22.515 GiB`.

**Việc tiếp theo:** Chuyển `SHOR-22` sang `Done`; sẵn sàng chuyển sang `SHOR-23 (T22 — Cập nhật báo cáo bằng số liệu đo thật)` sau khi người dùng xác nhận (mọi phụ thuộc `T14, T15, T16, T19, T20, T21` đã `Done`).