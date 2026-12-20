**Kết quả:**
- Đã định lượng chỉ số **Shortcut SHAP Share** (nhóm 23/67 đặc trưng lỗi hoạt động sau gộp T18 trên CIC-IDS2017 so với 27/73 đặc trưng đối ứng sạch trên LYCOS-IDS2017, đồng thời đối chiếu đối xứng **Matched-64** 20/64 vs 20/64 và độ nhạy **Raw-70** 26/70) cho cả 3 mô hình Boosting (XGBoost, LightGBM, CatBoost × 5 seed `42..46` + Bootstrap 95% CI `B=1,000` trên seed 42).
- **XGBoost:** Full-space CIC `37.57% ± 0.00%` vs LYCOS đối ứng sạch `40.88% ± 0.00%` (`Δ=-3.31 pp`); Matched-64 CIC `34.76%` vs LYCOS `41.03%` (`Δ=-6.27 pp`).
- **LightGBM:** Full-space CIC `33.17% ± 1.01%` vs LYCOS đối ứng sạch `43.60% ± 1.46%` (`Δ=-10.44 pp`); Matched-64 CIC `31.14%` vs LYCOS `42.35%` (`Δ=-11.21 pp`).
- **CatBoost:** Full-space CIC `37.35% ± 1.75%` vs LYCOS đối ứng sạch `35.77% ± 2.87%` (`Δ=+1.59 pp`); Matched-64 CIC `34.26%` vs LYCOS `35.71%` (`Δ=-1.45 pp`).
- **Bản chất dịch chuyển RQ2:** Tỷ trọng tổng gộp trên CIC (`33.17%–37.57%`) và nhóm đối ứng sạch trên LYCOS (`35.77%–43.60%`) không chênh lệch một chiều về tổng độ lớn nhưng **khác nhau sâu sắc về cấu trúc bên trong** — trên CIC, lỗi tràn âm/thời gian (`negative_value_bug`: `26.38%–31.29%` vs `16.31%–26.55%` trên LYCOS) và lớp thiểu số (`Bot`: CIC `42.31%–51.51%` vs LYCOS `17.79%–26.76%` trên XGB/LGB) chịu ảnh hưởng mạnh, trong khi `SYN Flag Count` (#58/#57/#61 trên Matched-64) và `Subflow` bị vô hiệu hóa bởi lỗi CICFlowMeter; ngược lại trên LYCOS sạch, các đặc trưng được LycoSTand sửa lỗi phục hồi hạng mạnh (`flag_SYN`: +19 đến +52 bậc, TB +35.7; `pkt_len_var`: +28 đến +40 bậc, TB +35.0; `fwd_subflow_pkt_mean`: +21 đến +45 bậc, TB +33.0; `pkt_len_mean`: +13 đến +23 bậc, TB +18.7), còn `Packet Length Std` (-28.0 bậc), `Flow Packets/s` (-17.7 bậc), `Flow IAT Mean` (-15.0 bậc), `Flow Bytes/s` (-14.7 bậc), `Flow IAT Max` (-14.3 bậc) tụt hạng rõ rệt. Ngoài ra, 2 cột sạch `Init_Win_bytes_{forward,backward}` (`flag_buggy=False` theo T07) chiếm tới `15.64%–23.03%` trên CIC so với `5.47%–11.90%` trên LYCOS.

**Artifact:**
- Code & Test: `src/t19_shortcut_share.py`, `tests/test_t19_shortcut_share.py` (nhánh `shor-20-shortcut-share`, commit `37ead80`).
- Bảng số liệu & cấu hình: `results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_shortcut_share_per_seed.csv`, `results/T19/t19_shortcut_share_by_bug_type.csv`, `results/T19/t19_shortcut_share_per_class.csv`, `results/T19/t19_rank_shift_64pairs.csv`, `results/T19/t19_rank_shift_summary_across_models.csv`, `results/T19/t19_sensitivity_and_audit.json`, `results/T19/t19_report.md`, `results/T19/run_config.json`.
- Biểu đồ 300 DPI (5 hình): `results/T19/plots/shortcut_share_comparison.png`, `results/T19/plots/rank_shift_slope_3models.png`, `results/T19/plots/rank_shift_buggy20_matrix.png`, `results/T19/plots/rank_shift_top_movers.png`, `results/T19/plots/shortcut_share_per_class_heatmap.png`.

**Checklist ACCEPTANCE:**
- AC1 (Bảng tỷ trọng theo mô hình và bộ dữ liệu + công thức ghi rõ trong `run_config.json`): **PASS** — `results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_shortcut_share_by_bug_type.csv`, `results/T19/t19_shortcut_share_per_class.csv`, `results/T19/run_config.json` (tổng phân rã khớp 100.000000%, max_err < 1e-11).
- AC2 (Biểu đồ dịch chuyển thứ hạng): **PASS** — 5 biểu đồ 300 DPI tại `results/T19/plots/` (slopegraph 3 mô hình trên 64 cặp, ma trận đầy đủ 20 cặp lỗi T07, Top-16 dịch chuyển lớn nhất, so sánh tỷ trọng & phân rã lỗi, heatmap theo 6 lớp); kiểm thử tự động kiểm tra pHYs >= 299 DPI và kích thước bản in.

**Sai lệch:**
- Không phát sinh sai lệch mới ngoài `DISCREPANCY-T07-BUGGY-COUNT-34` (33 đặc trưng lỗi thực nghiệm vs 34 trong báo cáo) và 5 `DISCREPANCY` đã ghi ở T18; ghi nhận định lượng quan trọng cho SHOR-23/T22 rằng tổng tỷ trọng nhóm đối ứng sạch trên LYCOS không tự động thấp hơn CIC (do các đặc trưng được LycoSTand sửa lỗi như `flag_SYN`, `pkt_len_mean`, `fwd_subflow_pkt_mean`, `*_bulk_*` phục hồi đóng góp hợp pháp), nên không được diễn giải thô tổng tỷ trọng nhóm đối ứng LYCOS là 'đường tắt' (tuân thủ T16 Phần A.5).

**Tài nguyên:**
- Thời gian chạy `13.33s`, Peak RAM `938.38 MiB`, CPU/GPU không huấn luyện lại mô hình (tái sử dụng tensor T17 & bảng T18); ngân sách đĩa `6.455 / 10.0 GiB`, ổ `D:` trống `22.724 GiB`.

**Việc tiếp theo:**
- Đề xuất chuyển sang **SHOR-21 (T20: Ablation xóa Top-k đặc trưng đường tắt)** hoặc **SHOR-22 (T21: Độ ổn định giải thích RQ3)** — cả hai đều đã đủ phụ thuộc (`SHOR-19/T18` Done).
