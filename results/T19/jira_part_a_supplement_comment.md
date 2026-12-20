**Bổ sung PHẦN A cho SHOR-20 (T19) — giữ nguyên trạng thái Done (không huấn luyện lại mô hình):**

1. **Kiểm tra `Init_Win_bytes_forward/backward` trong T07 (A.1):**
   - Đối chiếu `src/t07_feature_mapping.py` (dòng 339–357) và `results/T07/error_flags_config.json`: `flag_buggy=False` được gán **do không có bằng chứng trong bộ quy tắc kiểm tra cấp CSV của T07** (chỉ loại trừ mã sentinel `-1` khỏi `negative_value_bug`; chưa kiểm chứng lỗi ghi đè cửa sổ TCP bởi gói cuối ở cấp PCAP/mã nguồn CICFlowMeter theo Rosay và cộng sự, trong khi T16 B.2 đã ghi nhận lệch lớn `Init_Win_bwd` trên DDoS Train: CIC 229 vs LYCOS 29,200).
   - Ghi nhận **`DISCREPANCY-T19-INIT-WIN-T07-LABEL`** và **GIỮ NGUYÊN gán nhãn gốc của T07** (không tự sửa `results/T07/mapping.csv`).

2. **Đổi nhãn Primary sang `Matched-64` (A.3), giữ Full-Space làm độ nhạy, bổ sung `sensitivity_initwin_buggy` (A.2) & Bất định (A.4):**
   - **PRIMARY Matched-64 (20/64 vs 20/64)**:
     * XGBoost (1 thực nghiệm GPU tất định, không dùng std làm bằng chứng): CIC `34.76%` [boot 34.71%, 34.81%] vs LYCOS đối ứng sạch `41.03%` [boot 40.95%, 41.10%]; Δ = `-6.27 pp` [boot -6.36, -6.18].
     * LightGBM: CIC `31.14% ± 1.12%` (s42 boot [32.96%, 33.15%]) vs LYCOS đối ứng sạch `42.35% ± 1.56%` (s42 boot [44.53%, 44.71%]); Δ qua 5 seed = `-11.21 ± 1.01 pp` (indep std `1.92 pp`; s42 boot [-11.70, -11.43]).
     * CatBoost: CIC `34.26% ± 1.92%` (s42 boot [33.83%, 33.97%]) vs LYCOS đối ứng sạch `35.71% ± 3.07%` (s42 boot [33.42%, 33.63%]); Δ qua 5 seed = `-1.45 ± 4.06 pp` (indep std `3.62 pp`; s42 boot [+0.24, +0.50]).
   - Sensitivity Full-Space (23/67 vs 27/73):
     * XGBoost (1 thực nghiệm GPU tất định, không dùng std làm bằng chứng): CIC `37.57%` [boot 37.51%, 37.61%] vs LYCOS đối ứng sạch `40.88%` [boot 40.80%, 40.95%]; Δ = `-3.31 pp` [boot -3.40, -3.22].
     * LightGBM: CIC `33.17% ± 1.01%` (s42 boot [34.80%, 35.00%]) vs LYCOS đối ứng sạch `43.60% ± 1.46%` (s42 boot [45.62%, 45.79%]); Δ qua 5 seed = `-10.44 ± 0.97 pp` (indep std `1.78 pp`; s42 boot [-10.94, -10.66]).
     * CatBoost: CIC `37.35% ± 1.75%` (s42 boot [37.11%, 37.26%]) vs LYCOS đối ứng sạch `35.77% ± 2.87%` (s42 boot [33.51%, 33.70%]); Δ qua 5 seed = `+1.59 ± 3.72 pp` (indep std `3.36 pp`; s42 boot [+3.46, +3.71]).
   - Sensitivity `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64 — KHÔNG phải kết quả chính):
     * XGBoost (1 thực nghiệm GPU tất định, không dùng std làm bằng chứng): CIC `55.34%` [boot 55.26%, 55.42%] vs LYCOS đối ứng sạch `46.73%` [boot 46.66%, 46.79%]; Δ = `+8.61 pp` [boot +8.51, +8.72].
     * LightGBM: CIC `47.26% ± 1.03%` (s42 boot [48.71%, 48.90%]) vs LYCOS đối ứng sạch `51.65% ± 1.07%` (s42 boot [52.69%, 52.89%]); Δ qua 5 seed = `-4.39 ± 1.12 pp` (indep std `1.49 pp`; s42 boot [-4.13, -3.85]).
     * CatBoost: CIC `58.42% ± 1.32%` (s42 boot [59.11%, 59.29%]) vs LYCOS đối ứng sạch `48.30% ± 3.68%` (s42 boot [42.71%, 42.94%]); Δ qua 5 seed = `+10.12 ± 4.16 pp` (indep std `3.91 pp`; s42 boot [+16.22, +16.52]).
   - Sensitivity `sensitivity_initwin_buggy` Full (25/67 vs 29/73 — KHÔNG phải kết quả chính):
     * XGBoost (1 thực nghiệm GPU tất định, không dùng std làm bằng chứng): CIC `57.26%` [boot 57.18%, 57.34%] vs LYCOS đối ứng sạch `46.35%` [boot 46.29%, 46.41%]; Δ = `+10.91 pp` [boot +10.81, +11.02].
     * LightGBM: CIC `48.81% ± 0.96%` (s42 boot [50.12%, 50.31%]) vs LYCOS đối ứng sạch `52.52% ± 1.00%` (s42 boot [53.49%, 53.68%]); Δ qua 5 seed = `-3.71 ± 1.08 pp` (indep std `1.38 pp`; s42 boot [-3.51, -3.23]).
     * CatBoost: CIC `60.38% ± 1.22%` (s42 boot [61.14%, 61.32%]) vs LYCOS đối ứng sạch `47.67% ± 3.44%` (s42 boot [42.34%, 42.55%]); Δ qua 5 seed = `+12.71 ± 3.90 pp` (indep std `3.65 pp`; s42 boot [+18.64, +18.92]).

3. **Diễn giải lại `t19_report.md` (A.5) & Ghi nhận `DISCREPANCY` (A.6):**
   - Chỉ số tổng Shortcut SHAP Share **không phân biệt được hai bộ dữ liệu** (Primary Matched-64: `-6.27`, `-11.21`, `-1.45 pp`; Full-Space: `-3.31`, `-10.44`, `+1.59 pp`, dấu không nhất quán). Bằng chứng hỗ trợ chỉ nằm ở phân rã theo loại lỗi (`negative_value_bug`) và dịch chuyển thứ hạng, nhưng có cả chiều ngược lại (`SYN Flag Count` tăng hạng mạnh ở LYCOS, mâu thuẫn mô tả báo cáo gốc). Nhận định theo lớp `Bot` được gắn cờ **không đáng tin** do support rất nhỏ (`16` CIC / `8` LYCOS trong mẫu SHAP; `392` / `147` toàn test) và Bot F1 trên CIC thấp (`39–47%`).
   - Trong kịch bản độ nhạy `sensitivity_initwin_buggy` (coi 2 cột `Init_Win` là lỗi phía CIC — KHÔNG phải kết quả chính), chênh lệch `CIC − LYCOS` là: Matched-64 (22/64 vs 22/64) = XGBoost `+8.61 pp`, LightGBM `-4.39 pp`, CatBoost `+10.12 pp`; Full-Space (25/67 vs 29/73) = XGBoost `+10.91 pp`, LightGBM `-3.71 pp`, CatBoost `+12.71 pp`.
   - Ghi nhận **`DISCREPANCY-T19-RQ2-UNREPRODUCED`**: *"RQ2 báo cáo gốc (SYN Flag Count, Init_Win_bytes_backward nằm Top SHAP CIC) chưa được tái lập; chuyển T22 viết lại"*.

**Artifact cập nhật (commit `20cd506`, nhánh `shor-20-shortcut-share`, pytest PASS):** `results/T19/t19_shortcut_share_summary.csv`, `results/T19/t19_diff_cic_minus_lycos_uncertainty.csv`, `results/T19/t19_sensitivity_and_audit.json`, `results/T19/t19_report.md`, `results/T19/run_config.json`, `results/T19/plots/shortcut_share_comparison.png`, `.agents/agent_Information_Of_Data.txt`.
