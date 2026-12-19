**Kết quả:**
- Đã hoàn tất gộp đúng 3 cặp cột trùng xác nhận từ T07 trên CIC-IDS2017 bằng phép cộng có dấu trước khi lấy trị tuyệt đối (70→67 đặc trưng; bảo toàn cộng tính 15/15 mô hình `max|err|=0.00e+00`; giữ nguyên `Average Packet Size` theo T07 `is_duplicate=False` và giữ LYCOS 73 đặc trưng sạch).
- Đã sinh trọn bộ 14 biểu đồ độ phân giải in 300 DPI (`6` bar plot Top-15 phân rã 6 lớp 5-seed mean±std, `6` beeswarm Top-15 seed 42 `N=5,000` phân tầng trên trục tấn công `-S_Benign`, `2` hình tổng hợp so sánh `2×3`) tại `results/T18/plots/`.
- Số đặc trưng lỗi T07 (`flag_buggy=True`) lọt Top-10 trên CIC-IDS2017: XGBoost=4/10, LightGBM=4/10, CatBoost=3/10; trên LYCOS-IDS2017: 0/10 (`lycos_is_buggy=False`, tách riêng cột tham chiếu `cic_counterpart_flag_buggy` cho T19).
- Đã đối chiếu đầy đủ các đặc trưng báo cáo nêu trên CIC (`Fwd Header Length`, `SYN Flag Count`, `Init_Win_bytes_backward`, `Subflow`) và 5 tên cột F2 trên LYCOS; ghi nhận 5 `DISCREPANCY` khách quan tại `results/T18/t18_report_discrepancies.json`.

**Artifact:**
- Mã nguồn & test: `src/t18_shap_plots.py`, `tests/test_t18_shap_plots.py` (nhánh `shor-19-shap-plots`, base commit `a182acb`).
- Bảng & kiểm kê: `results/T18/t18_top10_tables.csv`, `results/T18/t18_merged_importance_summary.csv`, `results/T18/t18_merged_importance_all_seeds.csv`, `results/T18/t18_merged_per_class_seed42.csv`, `results/T18/t18_duplicate_merge_audit.json`, `results/T18/t18_report_discrepancies.json`, `results/T18/t18_report.md`, `results/T18/run_config.json`.
- Biểu đồ 300 DPI: 14 file PNG tại `results/T18/plots/` (`bar_*`, `beeswarm_*`, `summary_bar_2x3.png`, `summary_beeswarm_2x3.png`).

**Checklist ACCEPTANCE:**
- AC1 (Hình độ phân giải in được): **PASS** — 14/14 file PNG 300 DPI, kích thước rõ nét, không cắt chữ (`results/T18/plots/`, `tests/test_t18_shap_plots.py`).
- AC2 (Bảng Top-10 có cờ đặc trưng lỗi sau khi gộp cột trùng trước khi xếp hạng): **PASS** — 60 dòng Top-10 (3 mô hình × 2 bộ) sau gộp 3 cặp trùng CIC chính xác theo cộng tính Shapley (`results/T18/t18_top10_tables.csv`, `results/T18/t18_duplicate_merge_audit.json`).
- AC3 (Mọi sai khác so với báo cáo được ghi lại): **PASS** — ghi nhận đầy đủ 5 `DISCREPANCY` về thứ hạng CIC (`Fwd Header Length`, `SYN Flag Count`, `Subflow`, trạng thái sạch của `Init_Win_bytes_forward/backward`) và 5 tên cột `F2` LYCOS (`results/T18/t18_report_discrepancies.json`, `results/T18/t18_report.md`).

**Sai lệch:**
- `DISCREPANCY-T18-CIC-FWD-HEADER-LEN`: Sau gộp chính xác Fwd Header Length + Fwd Header Length.1 (67 đặc trưng): XGBoost=#15 (2.28%), LightGBM=#16 (2.07%), CatBoost=#4 (5.39%); vào Top-10 ở 1/3 mô hình.
- `DISCREPANCY-T18-CIC-SYN-FLAG`: Thực đo 5-seed (67 đặc trưng): XGBoost=#60 (0.00%), LightGBM=#59 (0.00%), CatBoost=#63 (0.00%); vào Top-10 ở 0/3 mô hình. Kiểm tra độ nhạy cộng có dấu với Fwd PSH Flags (đồng nhất 100% do lỗi gán cờ T07): XGBoost: combined(SYN+Fwd PSH)=0.0337 (hypo_rank=#45); LightGBM: combined(SYN+Fwd PSH)=0.0144 (hypo_rank=#50); CatBoost: combined(SYN+Fwd PSH)=0.0047 (hypo_rank=#59).
- `DISCREPANCY-T18-CIC-SUBFLOW`: Thực đo 5-seed (4 cột Subflow trên 67 đặc trưng): XGBoost: best=Subflow Bwd Bytes (#58), sum4=0.00%, LightGBM: best=Subflow Fwd Packets (#59), sum4=0.00%, CatBoost: best=Subflow Bwd Bytes (#39), sum4=2.35%; có cột Subflow lọt Top-10 ở 0/3 mô hình.
- `DISCREPANCY-T18-CIC-INIT-WIN-STATUS`: Init_Win_bytes_backward ĐÚNG nằm trong Top-3 ở cả 3/3 mô hình (XGBoost=#3 (7.15%), LightGBM=#2 (6.82%), CatBoost=#3 (6.32%)), nhưng đặc trưng #1 thực sự trên CIC ở cả 3/3 mô hình là Init_Win_bytes_forward (XGBoost=#1 (12.54%), LightGBM=#1 (8.82%), CatBoost=#1 (16.69%)); hơn nữa theo T07 cả hai cột Init_Win đều có flag_buggy=False (giá trị -1 là mã sentinel cho luồng không có gói TCP chiều tương ứng, tồn tại ở cả CIC lẫn LYCOS).
- `DISCREPANCY-T18-LYCOS-F2-NAMES-AND-RANKS`: 0/5 tên cột tồn tại trong LYCOS-IDS2017 (đã chốt ở T07). Khi ánh xạ sang 5 tên cột LycoSTand thật trên 73 đặc trưng (thứ tự XGB/LGB/CB): sbytes->fwd_pkt_len_tot (XGB/LGB/CB: #33/#37/#4); sintpkt->fwd_iat_mean (XGB/LGB/CB: #45/#46/#38); smeansz->fwd_pkt_len_mean (XGB/LGB/CB: #20/#23/#50); fwd_header_len->fwd_pkt_hdr_len_tot (XGB/LGB/CB: #18/#20/#27); flow_iat_mean->iat_mean (XGB/LGB/CB: #31/#31/#49). Chỉ 1/5 cột đối ứng thật lọt Top-10 ở ít nhất 1 mô hình; các đặc trưng đầu bảng thực tế trên LYCOS là XGB: flow_duration, fwd_iat_max, fwd_pkt_hdr_len_min; LGB: pkt_len_mean, fwd_tcp_init_win_bytes, bwd_pkt_len_std; CB: bwd_tcp_init_win_bytes, bwd_pkt_len_std, fwd_pkt_hdr_len_min.

**Tài nguyên:**
- Thời gian chạy: `69.82s` | Peak RAM: `531.83 MiB` | GPU: không dùng (tái sử dụng 30 tensor NPY T17, không nhân bản `.npy`) | Ngân sách đĩa: `6.455 / 10.0 GiB`, ổ `D:` trống `22.558 GiB`.

**Việc tiếp theo:**
- Đề xuất `SHOR-20/T19` (Chỉ số tỷ trọng đường tắt — Shortcut SHAP share & biểu đồ dịch chuyển thứ hạng, tiêu thụ trực tiếp `results/T18/t18_merged_importance_summary.csv` và `t18_merged_importance_all_seeds.csv`), hoặc song song `SHOR-21/T20` / `SHOR-22/T21` (đều mở khóa sau T18).
