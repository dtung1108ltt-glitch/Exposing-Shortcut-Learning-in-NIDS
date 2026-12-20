# T19 (SHOR-20): Chỉ số Tỷ trọng Đường tắt (Shortcut SHAP Share) và Dịch chuyển Thứ hạng Đặc trưng

- **Thời điểm cập nhật (bổ sung Phần A):** `2026-12-20T09:46:30+07:00`
- **Đầu vào khóa chuẩn (0 huấn luyện lại):** `results/T07/mapping.csv` (giữ nguyên gán nhãn gốc T07), `results/T17/shap_aggregation_convention.json` + 30 mảng `.npy` (N=20,000 mẫu test phân tầng), `results/T18/t18_merged_importance_{summary,all_seeds}.csv` (67 CIC sau gộp 3 cặp trùng / 73 LYCOS).
- **Tài nguyên:** Thời gian `15.27s` | Peak RAM `939.05 MiB` | Ngân sách đĩa `6.455 / 10.0 GiB` (không nhân bản `.npy`), ổ `D:` trống `22.717 GiB`.

## 1. Định nghĩa, kết quả chính (Matched-64) và các kịch bản độ nhạy (khóa trong `run_config.json`)

- **Kết quả chính (`primary_matched_64`, PHẦN A.3):** Chuyển nhãn **Primary** sang không gian đối xứng **Matched-64** (`20/64` đặc trưng lỗi phía CIC theo T07 so với đúng `20/64` đặc trưng đối ứng sạch phía LYCOS trên cùng 64 cặp ánh xạ 1-1): $\text{Share}_{\text{matched64}}(m, d, s) = 100 \times \frac{\sum_{p \in \mathcal{P}_{20}} I_{m,d,s}(p_d)}{\sum_{p \in \mathcal{M}_{64}} I_{m,d,s}(p_d)}$. **Lý do:** Cùng số đặc trưng tử số và mẫu số (`20/64` vs `20/64`) giúp so sánh công bằng hai bộ dữ liệu, loại bỏ độ lệch cơ học do khác số cột (`23/67` vs `27/73`).
- **Kịch bản độ nhạy 1 (`sensitivity_full_space`):** Toàn bộ không gian mô hình sau gộp T18: `23/67` đặc trưng lỗi hoạt động trên CIC (`20` ánh xạ 1-1 + `Average Packet Size` [`N_vs_N+1`], `Fwd URG Flags`, `URG Flag Count`) so với `27/73` đặc trưng đối ứng sạch trên LYCOS (`20` ánh xạ 1-1 + `7` cột hoạt động mà đối ứng CIC phương sai 0 ở T04). Tuân thủ **T16 Phần A.5**, toàn bộ `73/73` cột LYCOS có `lycos_is_buggy=False`.
- **Kịch bản độ nhạy 2 (`sensitivity_initwin_buggy`, PHẦN A.2 — KHÔNG phải kết quả chính):** Coi thêm `Init_Win_bytes_forward` và `Init_Win_bytes_backward` là đặc trưng lỗi phía CIC (`Matched-64`: `22/64` vs `22/64`; `Full-Space`: `25/67` vs `29/73`), dùng để kiểm tra độ nhạy với bất định gán nhãn T07 ở Mục 1.1.
- **Kịch bản độ nhạy 3 (`sensitivity_raw70_unmerged`):** CIC thô 70 cột trước gộp T18 (`26/70`) so với sau gộp (`23/67`).
- **Bất định (PHẦN A.4):** Báo cáo đồng thời (a) **CI 95% bootstrap theo hàng mẫu SHAP** (`B = 1,000` lần trên `N = 20,000` mẫu, seed 42) cho từng tỷ trọng; và (b) với **LightGBM** và **CatBoost**, báo cáo **chênh lệch `CIC − LYCOS` qua 5 seed (`mean ± std`)**. **XGBoost** chạy GPU tất định (`subsample=1.0, colsample_bytree=1.0, tree_method='hist'`) nên **chỉ có 1 kết quả thực (`std = 0.00%`)** — tuyệt đối không dùng `std` của XGBoost làm bằng chứng thống kê.

### 1.1. Kiểm tra nguồn gốc `flag_buggy=False` của `Init_Win_bytes_forward/backward` trong T07 (PHẦN A.1)

- **Kết luận kiểm tra mã nguồn `src/t07_feature_mapping.py` (dòng 339–357) và `results/T07/error_flags_config.json`:** `flag_buggy=False` ở T07 cho `Init_Win_bytes_forward` và `Init_Win_bytes_backward` được gán **do không có bằng chứng trong kiểm tra cấp CSV của T07** (T07 chỉ loại trừ mã sentinel `-1` khỏi `negative_value_bug` vì `-1` xuất hiện ở cả CIC lẫn LYCOS, chứ KHÔNG kiểm chứng được lỗi ghi đè cửa sổ TCP bởi gói cuối ở cấp gói PCAP / mã nguồn CICFlowMeter như Rosay và cộng sự nêu; hơn nữa T16 Phần B.2 đã ghi nhận chênh lệch lớn `Init_Win_bwd` trên tập DDoS Train: CIC 229 vs LYCOS 29,200).
- **Xử lý theo quy tắc dự án:** Ghi nhận **`DISCREPANCY-T19-INIT-WIN-T07-LABEL`** và **GIỮ NGUYÊN gán nhãn gốc của T07 (`flag_buggy=False`, không tự sửa `results/T07/mapping.csv`)**; báo cáo tác động qua kịch bản độ nhạy `sensitivity_initwin_buggy` bên dưới và chuyển rà soát cuối sang T22 (`SHOR-23`).

## 2. Bảng Shortcut SHAP Share theo mô hình và bộ dữ liệu (ACCEPTANCE 1)

### 2.1. Bảng kết quả chính (`primary_matched_64`) và các kịch bản độ nhạy kèm bất định đầy đủ

| Kịch bản | Mô hình | CIC 5-seed Mean ± Std | CIC Seed-42 [95% Boot CI] | LYCOS Đối ứng sạch* 5-seed Mean ± Std | LYCOS Seed-42 [95% Boot CI] | Δ `CIC − LYCOS` qua seed (Mean ± Std, pp) | Seed-42 Δ [95% Boot CI] (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| **PRIMARY: Matched-64** (20/64 vs 20/64) | XGBoost | **34.76%** *(det.)* | 34.76% [34.71%, 34.81%] | **41.03%** *(det.)* | 41.03% [40.95%, 41.10%] | **-6.27 pp** *(1 thực nghiệm, GPU det.)* | -6.27 [-6.36, -6.18] |
| **PRIMARY: Matched-64** (20/64 vs 20/64) | LightGBM | **31.14% ± 1.12%** | 33.05% [32.96%, 33.15%] | **42.35% ± 1.56%** | 44.62% [44.53%, 44.71%] | **-11.21 ± 1.01 pp** *(indep std 1.92)* | -11.57 [-11.70, -11.43] |
| **PRIMARY: Matched-64** (20/64 vs 20/64) | CatBoost | **34.26% ± 1.92%** | 33.90% [33.83%, 33.97%] | **35.71% ± 3.07%** | 33.53% [33.42%, 33.63%] | **-1.45 ± 4.06 pp** *(indep std 3.62)* | +0.37 [+0.24, +0.50] |
| Sensitivity: Full-Space (CIC 23/67 vs LYCOS 27/73) | XGBoost | **37.57%** *(det.)* | 37.57% [37.51%, 37.61%] | **40.88%** *(det.)* | 40.88% [40.80%, 40.95%] | **-3.31 pp** *(1 thực nghiệm, GPU det.)* | -3.31 [-3.40, -3.22] |
| Sensitivity: Full-Space (CIC 23/67 vs LYCOS 27/73) | LightGBM | **33.17% ± 1.01%** | 34.90% [34.80%, 35.00%] | **43.60% ± 1.46%** | 45.70% [45.62%, 45.79%] | **-10.44 ± 0.97 pp** *(indep std 1.78)* | -10.80 [-10.94, -10.66] |
| Sensitivity: Full-Space (CIC 23/67 vs LYCOS 27/73) | CatBoost | **37.35% ± 1.75%** | 37.19% [37.11%, 37.26%] | **35.77% ± 2.87%** | 33.60% [33.51%, 33.70%] | **+1.59 ± 3.72 pp** *(indep std 3.36)* | +3.59 [+3.46, +3.71] |
| Sensitivity: `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64) | XGBoost | **55.34%** *(det.)* | 55.34% [55.26%, 55.42%] | **46.73%** *(det.)* | 46.73% [46.66%, 46.79%] | **+8.61 pp** *(1 thực nghiệm, GPU det.)* | +8.61 [+8.51, +8.72] |
| Sensitivity: `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64) | LightGBM | **47.26% ± 1.03%** | 48.80% [48.71%, 48.90%] | **51.65% ± 1.07%** | 52.79% [52.69%, 52.89%] | **-4.39 ± 1.12 pp** *(indep std 1.49)* | -3.99 [-4.13, -3.85] |
| Sensitivity: `sensitivity_initwin_buggy` Matched-64 (22/64 vs 22/64) | CatBoost | **58.42% ± 1.32%** | 59.20% [59.11%, 59.29%] | **48.30% ± 3.68%** | 42.83% [42.71%, 42.94%] | **+10.12 ± 4.16 pp** *(indep std 3.91)* | +16.37 [+16.22, +16.52] |
| Sensitivity: `sensitivity_initwin_buggy` Full (25/67 vs 29/73) | XGBoost | **57.26%** *(det.)* | 57.26% [57.18%, 57.34%] | **46.35%** *(det.)* | 46.35% [46.29%, 46.41%] | **+10.91 pp** *(1 thực nghiệm, GPU det.)* | +10.91 [+10.81, +11.02] |
| Sensitivity: `sensitivity_initwin_buggy` Full (25/67 vs 29/73) | LightGBM | **48.81% ± 0.96%** | 50.22% [50.12%, 50.31%] | **52.52% ± 1.00%** | 53.58% [53.49%, 53.68%] | **-3.71 ± 1.08 pp** *(indep std 1.38)* | -3.36 [-3.51, -3.23] |
| Sensitivity: `sensitivity_initwin_buggy` Full (25/67 vs 29/73) | CatBoost | **60.38% ± 1.22%** | 61.23% [61.14%, 61.32%] | **47.67% ± 3.44%** | 42.45% [42.34%, 42.55%] | **+12.71 ± 3.90 pp** *(indep std 3.65)* | +18.78 [+18.64, +18.92] |
| Sensitivity: Mapped-20 / All (20/67 vs 20/73) | XGBoost | **33.27%** *(det.)* | 33.27% [33.22%, 33.32%] | **39.40%** *(det.)* | 39.40% [39.32%, 39.47%] | **-6.13 pp** *(1 thực nghiệm, GPU det.)* | -6.13 [-6.22, -6.04] |
| Sensitivity: Mapped-20 / All (20/67 vs 20/73) | LightGBM | **30.23% ± 1.12%** | 32.14% [32.05%, 32.23%] | **40.63% ± 1.57%** | 43.03% [42.94%, 43.12%] | **-10.40 ± 0.96 pp** *(indep std 1.93)* | -10.89 [-11.03, -10.75] |
| Sensitivity: Mapped-20 / All (20/67 vs 20/73) | CatBoost | **32.65% ± 1.87%** | 32.21% [32.14%, 32.27%] | **33.76% ± 2.82%** | 31.90% [31.80%, 32.00%] | **-1.12 ± 3.88 pp** *(indep std 3.39)* | +0.30 [+0.18, +0.42] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | XGBoost | **37.57%** *(det.)* | 37.57% [37.51%, 37.61%] | **40.88%** *(det.)* | 40.88% [40.80%, 40.95%] | **-3.31 pp** *(1 thực nghiệm, GPU det.)* | -3.31 [-3.40, -3.22] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | LightGBM | **33.17% ± 1.01%** | 34.90% [34.80%, 35.00%] | **43.60% ± 1.46%** | 45.70% [45.62%, 45.79%] | **-10.44 ± 0.97 pp** *(indep std 1.78)* | -10.80 [-10.94, -10.66] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | CatBoost | **38.49% ± 1.73%** | 37.99% [37.92%, 38.07%] | **35.77% ± 2.87%** | 33.60% [33.51%, 33.70%] | **+2.72 ± 3.52 pp** *(indep std 3.35)* | +4.39 [+4.27, +4.51] |

### 2.2. Phân rã tỷ trọng theo nhóm lỗi T07 và nhóm đặc trưng sạch (`Init_Win` tách riêng — 5-seed mean %)

| Nhóm / Loại lỗi (`bug_type`) | XGB CIC | XGB LYCOS* | LGB CIC | LGB LYCOS* | CB CIC | CB LYCOS* |
|---|---:|---:|---:|---:|---:|---:|
| Negative-value / overflow (10) | 31.29% | 26.55% | 26.38% | 19.51% | 27.36% | 16.31% |
| Off-by-one pkt len N+1 (3) | 1.55% | 5.97% | 2.95% | 8.54% | 2.59% | 5.80% |
| Average Packet Size N vs N+1 (1 CIC) | 2.32% | 0.00% | 1.49% | 0.00% | 3.53% | 0.00% |
| Subflow == Total (4) | 0.00% | 3.65% | 0.00% | 5.56% | 2.34% | 8.64% |
| TCP flag misassignment (2) | 0.00% | 1.60% | 0.00% | 4.24% | 0.00% | 0.63% |
| Down/Up int truncation (1) | 0.42% | 1.62% | 0.91% | 2.77% | 0.36% | 2.38% |
| CIC URG (LYCOS zero-var, 2 CIC) | 1.98% | 0.00% | 1.45% | 0.00% | 1.18% | 0.00% |
| LYCOS Bulk/BwdPSH (CIC zero-var, 7 LYC) | 0.00% | 1.48% | 0.00% | 2.97% | 0.00% | 2.00% |
| Clean: Init_Win fwd+bwd (2, T07 clean) | 19.70% | 5.47% | 15.64% | 8.91% | 23.03% | 11.90% |
| Clean: Other features | 42.74% | 53.65% | 51.19% | 47.48% | 39.62% | 52.33% |
| **Tổng nhóm T07-buggy (CIC 23) / Đối ứng sạch (LYCOS 27)** | **37.57%** | **40.88%** | **33.17%** | **43.60%** | **37.35%** | **35.77%** |

### 2.3. Phân rã theo từng lớp lưu lượng (Full-Space 23/67 vs 27/73, 5-seed mean ± std)

> **Lưu ý độ tin cậy lớp thiểu số (PHẦN A.5):** Trong mẫu kiểm thử phân tầng `N=20,000` (T17), lớp **`Bot`** chỉ có support rất nhỏ (**16** mẫu trên CIC, **8** mẫu trên LYCOS; toàn tập test T08 chỉ có `392` / `147`), đồng thời Bot F1 trên CIC rất thấp (`39.18%–47.06%`). Tương tự **`Web Attack`** chỉ có `17` / `22` mẫu trong mẫu SHAP (`436` / `553` toàn test). Do đó mọi con số theo lớp `Bot` (và `Web Attack`) **không đáng tin** và **không được dùng làm bằng chứng chính**.

| Lớp (support trong mẫu SHAP CIC/LYCOS; toàn test CIC/LYCOS) | XGB CIC | XGB LYCOS* | LGB CIC | LGB LYCOS* | CB CIC | CB LYCOS* |
|---|---:|---:|---:|---:|---:|---:|
| Benign (15,583 / 15,191) | 23.70% (det.) | 46.47% (det.) | 21.77% ± 1.28% | 46.55% ± 1.92% | 24.99% ± 1.92% | 36.59% ± 2.95% |
| DoS/DDoS (3,014 / 2,960) | 25.15% (det.) | 29.33% (det.) | 22.13% ± 0.87% | 39.30% ± 0.98% | 32.37% ± 2.36% | 39.11% ± 5.08% |
| PortScan (1,260 / 1,743) | 36.76% (det.) | 52.07% (det.) | 29.90% ± 1.88% | 44.98% ± 1.27% | 42.95% ± 1.81% | 33.55% ± 2.89% |
| Brute Force (110 / 76) | 43.44% (det.) | 40.49% (det.) | 42.04% ± 5.85% | 59.84% ± 2.14% | 41.65% ± 1.91% | 35.18% ± 2.93% |
| Web Attack (17 / 22; test 436/553 — mẫu nhỏ) | 53.52% (det.) | 55.92% (det.) | 47.55% ± 1.56% | 39.77% ± 2.92% | 48.39% ± 2.58% | 33.58% ± 3.64% |
| Bot (16 / 8; test 392/147 — KHÔNG đáng tin) | 42.31% (det.) | 17.79% (det.) | 51.51% ± 3.42% | 26.76% ± 3.49% | N/A (SHAP=0) | N/A (SHAP=0) |

## 3. Dịch chuyển thứ hạng trên 64 cặp đặc trưng ánh xạ 1-1 (ACCEPTANCE 2)

- **Quy ước dấu:** `Δrank64 = rank64_CIC − rank64_LYCOS` (trên không gian đối xứng `1..64`). Giá trị **âm (`< 0`)** nghĩa là đặc trưng **tụt hạng trên LYCOS** (CIC đặt trọng số cao hơn vào bản CIC); giá trị **dương (`> 0`)** nghĩa là đặc trưng **tăng hạng trên LYCOS** (sau khi LycoSTand sửa lỗi, đặc trưng lên hạng cao hơn).

### 3.1. Bảng đầy đủ 20 cặp ánh xạ 1-1 thuộc nhóm lỗi T07 (sắp theo trung bình `Δrank64` 3 mô hình)

| Đặc trưng CIC (`flag_buggy=True`) | Đối ứng LYCOS (sạch) | Loại lỗi T07 | XGB (`#CIC→#LYC`, `Δr`) | LGB (`#CIC→#LYC`, `Δr`) | CB (`#CIC→#LYC`, `Δr`) | TB `Δr64` | TB `Δshare64` (pp) |
|---|---|---|---:|---:|---:|---:|---:|
| `Packet Length Std` | `pkt_len_std` | `off_by_one_pkt_len` | #32→#61 (-29) | #23→#62 (-39) | #29→#45 (-16) | **-28.0** | -0.88 |
| `Flow Packets/s` | `pkt_per_s` | `negative_value_bug` | #31→#45 (-14) | #28→#49 (-21) | #32→#50 (-18) | **-17.7** | -0.47 |
| `Flow IAT Mean` | `iat_mean` | `negative_value_bug` | #15→#29 (-14) | #20→#30 (-10) | #25→#46 (-21) | **-15.0** | -0.49 |
| `Flow Bytes/s` | `bytes_per_s` | `negative_value_bug` | #11→#24 (-13) | #10→#35 (-25) | #11→#17 (-6) | **-14.7** | -1.16 |
| `Flow IAT Max` | `iat_max` | `negative_value_bug` | #9→#15 (-6) | #7→#29 (-22) | #22→#37 (-15) | **-14.3** | -1.50 |
| `Bwd Header Length` | `bwd_pkt_hdr_len_tot` | `negative_value_bug` | #16→#30 (-14) | #26→#34 (-8) | #13→#32 (-19) | **-13.7** | -0.48 |
| `Fwd Header Length` | `fwd_pkt_hdr_len_tot` | `negative_value_bug` | #14→#17 (-3) | #16→#19 (-3) | #4→#25 (-21) | **-9.0** | -1.61 |
| `Flow IAT Min` | `iat_min` | `negative_value_bug` | #5→#13 (-8) | #5→#13 (-8) | #18→#23 (-5) | **-7.0** | -1.67 |
| `Fwd IAT Min` | `fwd_iat_min` | `negative_value_bug` | #12→#10 (+2) | #11→#8 (+3) | #10→#26 (-16) | **-3.7** | +0.02 |
| `CWE Flag Count` | `flag_cwr` | `flag_misassignment` | #58→#61 (-3) | #57→#62 (-5) | #61→#62 (-1) | **-3.0** | 0.00 |
| `min_seg_size_forward` | `fwd_pkt_hdr_len_min` | `negative_value_bug` | #4→#3 (+1) | #6→#7 (-1) | #2→#3 (-1) | **-0.3** | -1.86 |
| `Flow Duration` | `flow_duration` | `negative_value_bug` | #6→#1 (+5) | #17→#10 (+7) | #16→#13 (+3) | **+5.0** | +1.41 |
| `Subflow Fwd Bytes` | `fwd_subflow_bytes_mean` | `subflow_equals_total` | #58→#40 (+18) | #57→#42 (+15) | #41→#43 (-2) | **+10.3** | +0.49 |
| `Packet Length Mean` | `pkt_len_mean` | `off_by_one_pkt_len` | #30→#7 (+23) | #21→#1 (+20) | #20→#7 (+13) | **+18.7** | +3.63 |
| `Subflow Bwd Packets` | `bwd_subflow_pkt_mean` | `subflow_equals_total` | #58→#41 (+17) | #57→#41 (+16) | #50→#18 (+32) | **+21.7** | +1.06 |
| `Down/Up Ratio` | `down_up_ratio` | `truncation_bug` | #40→#20 (+20) | #35→#11 (+24) | #49→#11 (+38) | **+27.3** | +1.80 |
| `Subflow Bwd Bytes` | `bwd_subflow_bytes_mean` | `subflow_equals_total` | #56→#25 (+31) | #57→#26 (+31) | #37→#12 (+25) | **+29.0** | +1.54 |
| `Subflow Fwd Packets` | `fwd_subflow_pkt_mean` | `subflow_equals_total` | #58→#37 (+21) | #57→#12 (+45) | #38→#5 (+33) | **+33.0** | +2.32 |
| `Packet Length Variance` | `pkt_len_var` | `off_by_one_pkt_len` | #51→#14 (+37) | #56→#16 (+40) | #48→#20 (+28) | **+35.0** | +1.87 |
| `SYN Flag Count` | `flag_SYN` | `flag_misassignment` | #58→#22 (+36) | #57→#5 (+52) | #61→#42 (+19) | **+35.7** | +2.25 |

### 3.2. Các cặp dịch chuyển thứ hạng mạnh nhất trong nhóm 44 đặc trưng sạch (Top-5 tụt & Top-5 tăng theo TB 3 mô hình)

| Đặc trưng CIC (`clean`) | Đối ứng LYCOS (`clean`) | XGB (`#CIC→#LYC`, `Δr`) | LGB (`#CIC→#LYC`, `Δr`) | CB (`#CIC→#LYC`, `Δr`) | TB `Δr64` | TB `Δshare64` (pp) |
|---|---|---:|---:|---:|---:|---:|
| `Bwd Packet Length Min` | `bwd_pkt_len_min` | #19→#60 (-41) | #12→#60 (-48) | #30→#61 (-31) | **-40.0** | -1.69 |
| `PSH Flag Count` | `flag_psh` | #7→#39 (-32) | #8→#39 (-31) | #5→#9 (-4) | **-22.3** | -2.50 |
| `Fwd Packet Length Min` | `fwd_pkt_len_min` | #42→#54 (-12) | #29→#43 (-14) | #24→#60 (-36) | **-20.7** | -0.69 |
| `Bwd Packets/s` | `bwd_pkt_per_s` | #2→#36 (-34) | #3→#15 (-12) | #9→#24 (-15) | **-20.3** | -4.50 |
| `Flow IAT Std` | `iat_std` | #21→#46 (-25) | #37→#50 (-13) | #14→#31 (-17) | **-18.3** | -0.58 |
| `Bwd IAT Min` | `bwd_iat_min` | #23→#23 (0) | #32→#14 (+18) | #43→#28 (+15) | **+11.0** | +0.83 |
| `Fwd PSH Flags` | `fwd_flag_psh` | #43→#38 (+5) | #48→#51 (-3) | #55→#14 (+41) | **+14.3** | +0.88 |
| `Bwd IAT Max` | `bwd_iat_max` | #48→#12 (+36) | #42→#18 (+24) | #54→#51 (+3) | **+21.0** | +1.32 |
| `Fwd IAT Max` | `fwd_iat_max` | #24→#2 (+22) | #36→#28 (+8) | #45→#10 (+35) | **+21.7** | +2.51 |
| `RST Flag Count` | `flag_rst` | #58→#9 (+49) | #57→#4 (+53) | #61→#40 (+21) | **+41.0** | +3.06 |

## 4. Kết luận định lượng cho RQ2 (đã chỉnh theo PHẦN A.5)

- **Kết luận chính về chỉ số tổng (PHẦN A.3 & A.5):** Trên thước đo chính đối xứng **Primary Matched-64 (20/64 vs 20/64)**, chênh lệch `CIC − LYCOS` lần lượt là **-6.27 pp** (XGBoost, 1 thực nghiệm GPU tất định), **-11.21 pp** (LightGBM), và **-1.45 pp** (CatBoost). Trên kịch bản độ nhạy **Full-Space (23/67 vs 27/73)**, chênh lệch `CIC − LYCOS` là **-3.31 pp**, **-10.44 pp**, **+1.59 pp** (dấu không nhất quán). **Do đó, chỉ số tổng Shortcut SHAP Share (với gán nhãn gốc T07) KHÔNG phân biệt được hai bộ dữ liệu CIC-IDS2017 và LYCOS-IDS2017.**
- **Bằng chứng hỗ trợ và chiều ngược lại (phân rã loại lỗi & dịch chuyển thứ hạng):** Bằng chứng hỗ trợ nằm ở **phân rã theo loại lỗi** — nhóm `negative_value_bug` chiếm tỷ trọng cao hơn trên CIC (`26.38%–31.29%` vs `16.31%–26.55%` trên LYCOS) — và ở một nhóm đặc trưng tụt hạng trên LYCOS (`Packet Length Std`→`pkt_len_std` (TB -28.0 bậc), `Flow Packets/s`→`pkt_per_s` (TB -17.7 bậc), `Flow IAT Mean`→`iat_mean` (TB -15.0 bậc), `Flow Bytes/s`→`bytes_per_s` (TB -14.7 bậc)). **Tuy nhiên, tồn tại rõ rệt chiều ngược lại**: nhiều đặc trưng bị CICFlowMeter phá hỏng lại **tăng hạng mạnh trên LYCOS sạch** (`SYN Flag Count`→`flag_SYN` (TB +35.7 bậc), `Packet Length Variance`→`pkt_len_var` (TB +35.0 bậc), `Subflow Fwd Packets`→`fwd_subflow_pkt_mean` (TB +33.0 bậc), `Subflow Bwd Bytes`→`bwd_subflow_bytes_mean` (TB +29.0 bậc)), đáng chú ý nhất là **`SYN Flag Count → flag_SYN` tăng +36/+52/+19 bậc trên LYCOS**, mâu thuẫn trực tiếp với mô tả của báo cáo gốc vốn coi `SYN Flag Count` là đặc trưng đầu bảng trên CIC.
- **Kịch bản độ nhạy `sensitivity_initwin_buggy` (PHẦN A.2 — KHÔNG phải kết quả chính):** Khi coi `Init_Win_bytes_forward` và `Init_Win_bytes_backward` là đặc trưng lỗi phía CIC (2 cột này chiếm `15.64%–23.03%` trên CIC vs `5.47%–11.90%` trên LYCOS), chênh lệch `CIC − LYCOS` thay đổi đáng kể sang Matched-64 (22/64 vs 22/64): XGBoost `+8.61 pp`, LightGBM `-4.39 pp`, CatBoost `+10.12 pp`; Full-Space (25/67 vs 29/73): XGBoost `+10.91 pp`, LightGBM `-3.71 pp`, CatBoost `+12.71 pp`. Điều này cho thấy kết luận về tỷ trọng tổng phụ thuộc mạnh vào trạng thái lỗi của cặp `Init_Win` (đã ghi `DISCREPANCY-T19-INIT-WIN-T07-LABEL`, giữ nguyên nhãn gốc T07).
- **Cảnh báo độ tin cậy lớp `Bot` (PHẦN A.5):** Mặc dù bảng phân rã theo lớp ghi nhận tỷ trọng SHAP lỗi cao ở lớp `Bot` trên CIC, lớp `Bot` có **support quá nhỏ** (`16` mẫu CIC / `8` mẫu LYCOS trong mẫu SHAP `N=20,000`; `392` / `147` trên toàn tập test T08) và **Bot F1 trên CIC rất thấp (`39.18%–47.06%`)** nên **không đáng tin** và **không được dùng làm bằng chứng cho RQ2**.
- **Độ nhạy gộp cột trùng (Raw-70 vs Merged-67 trên CIC):** XGBoost và LightGBM thay đổi `0.00 pp`; CatBoost giảm `-1.14 pp` (`38.49% → 37.35%`).

## 5. Sai lệch (`DISCREPANCY`) ghi nhận chính thức tại T19 (chuyển `SHOR-23/T22`)

- **`DISCREPANCY-T19-INIT-WIN-T07-LABEL`:** `Init_Win_bytes_forward` và `Init_Win_bytes_backward` mang nhãn `flag_buggy=False` trong T07 là do thiếu bằng chứng kiểm chứng ở cấp CSV (chỉ loại trừ sentinel `-1`, chưa kiểm tra lỗi ghi đè cửa sổ TCP bởi gói cuối theo Rosay và cộng sự). Giữ nguyên gán nhãn gốc của T07 (không tự sửa `results/T07/mapping.csv`), bổ sung kịch bản độ nhạy `sensitivity_initwin_buggy` và chuyển rà soát sang T22.
  - *Bằng chứng:* `src/t07_feature_mapping.py:L339-L357; results/T07/mapping.csv; results/T19/t19_shortcut_share_summary.csv` | *Trạng thái:* `RECORDED_T07_UNCHANGED_DEFERRED_TO_SHOR-23`
- **`DISCREPANCY-T19-RQ2-UNREPRODUCED`:** RQ2 báo cáo gốc (SYN Flag Count, Init_Win_bytes_backward nằm Top SHAP CIC) chưa được tái lập; chuyển T22 viết lại (thực đo: `SYN Flag Count` đứng #60/#59/#63 trên CIC và tăng hạng mạnh +36/+52/+19 bậc trên LYCOS; `Init_Win_bytes_backward` đúng Top-3 nhưng `Init_Win_bytes_forward` mới là #1 cả 3/3 mô hình và cả 2 cột hiện mang `flag_buggy=False` ở T07; chỉ số tổng Shortcut SHAP Share không phân biệt được CIC và LYCOS).
  - *Bằng chứng:* `results/T18/t18_top10_tables.csv; results/T19/t19_shortcut_share_summary.csv; results/T19/t19_rank_shift_64pairs.csv` | *Trạng thái:* `RECORDED_DEFERRED_TO_SHOR-23`

## 6. Danh mục biểu đồ 300 DPI (ACCEPTANCE 2)

| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |
|---|---|---:|---:|---|
| `results/T19/plots/shortcut_share_comparison.png` | `shortcut_share_comparison` | 300 | 584.5 | `1604f94e` |
| `results/T19/plots/rank_shift_slope_3models.png` | `rank_shift_slope_3models` | 300 | 2731.5 | `8f2dd2cc` |
| `results/T19/plots/rank_shift_buggy20_matrix.png` | `rank_shift_buggy20_matrix` | 300 | 1077.4 | `d75b752e` |
| `results/T19/plots/rank_shift_top_movers.png` | `rank_shift_top_movers` | 300 | 922.3 | `05d3963f` |
| `results/T19/plots/shortcut_share_per_class_heatmap.png` | `shortcut_share_per_class_heatmap` | 300 | 492.7 | `dce0f8bd` |
