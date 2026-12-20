# T19 (SHOR-20): Chỉ số Tỷ trọng Đường tắt (Shortcut SHAP Share) và Dịch chuyển Thứ hạng Đặc trưng

- **Thời điểm hoàn tất:** `2026-12-20T09:35:12+07:00`
- **Đầu vào khóa chuẩn:** `results/T07/mapping.csv` (33 đặc trưng CIC lỗi thực nghiệm — DISCREPANCY-T07-BUGGY-COUNT-34), `results/T17/shap_aggregation_convention.json` + 30 mảng `.npy`, `results/T18/t18_merged_importance_{summary,all_seeds}.csv` (67 CIC sau gộp 3 cặp trùng / 73 LYCOS).
- **Tài nguyên:** Thời gian `13.33s` | Peak RAM `938.38 MiB` | Ngân sách đĩa `6.455 / 10.0 GiB` (không nhân bản `.npy`), ổ `D:` trống `22.724 GiB`.

## 1. Định nghĩa và công thức khóa trong `run_config.json`

- **Kế thừa T07, T17, T18:** Từ 33 đặc trưng CICFlowMeter có bằng chứng lỗi thực nghiệm ở T07 (`26` hoạt động T05 + `7` phương sai 0 bị loại ở T04; chênh `-1` so với con số `34` trong báo cáo gốc), sau bước gộp chính xác có dấu 3 cặp cột trùng ở T18 (`70 → 67` đặc trưng chuẩn CIC; `Fwd Header Length.1` gộp vào cột lỗi `Fwd Header Length`, còn `Avg Fwd/Bwd Segment Size` gộp vào 2 cột sạch `Fwd/Bwd Packet Length Mean`):
  - **CIC-IDS2017 (`B_cic_23`, 23/67 đặc trưng):** `20` đặc trưng ánh xạ 1-1 bị lỗi (`B_mapped_20`) + `3` đặc trưng hoạt động không ánh xạ (`Average Packet Size` [`N_vs_N+1`], `Fwd URG Flags`, `URG Flag Count` [`unmapped_lycos_zero_var`]).
  - **LYCOS-IDS2017 (`L_counterpart_27`, 27/73 đặc trưng đối ứng sạch):** Tuân thủ nghiêm **T16 Phần A.5**, toàn bộ `73/73` đặc trưng LYCOS đều sạch (`lycos_is_buggy=False`) và **không gọi là đường tắt lỗi trên LYCOS**. Ta đo tỷ trọng `mean(|SHAP|)` mà mô hình LYCOS phân bổ cho **nhóm đặc trưng đối ứng đã sửa lỗi** (`20` ánh xạ 1-1 `L_mapped_20` + `7` cột hoạt động trên LYCOS mà đối ứng CIC phương sai 0 ở T04: `bwd_flag_psh` và 6 cột `*_bulk_*`).
- **Hai thước đo song song (chống sai lệch mẫu số 67 vs 73):**
  1. **Primary Full-Space Share:** $\text{Share}_{\text{full}}(m, d, s) = 100 \times \frac{\sum_{f \in G_d} I_{m,d,s}(f)}{\sum_{f \in \mathcal{F}_d} I_{m,d,s}(f)}$ với $G_{\text{CIC}} = B_{\text{cic},23}$ (mẫu số 67) và $G_{\text{LYCOS}} = L_{\text{counterpart},27}$ (mẫu số 73).
  2. **Matched-64 Apples-to-Apples Share (20 vs 20 trên đúng 64 cặp ánh xạ 1-1):** $\text{Share}_{\text{matched64}}(m, d, s) = 100 \times \frac{\sum_{p \in \mathcal{P}_{20}} I_{m,d,s}(p_d)}{\sum_{p \in \mathcal{M}_{64}} I_{m,d,s}(p_d)}$.
- **Tách bạch phương sai (T16 Phần A.1 & A.2):** Báo cáo riêng cột `5-seed mean ± std` (seeds `42..46`) và cột `Seed-42 Bootstrap 95% CI` (`B = 1,000` lần lấy mẫu lại trên `N = 20,000` mẫu kiểm thử T17). Lưu ý **XGBoost** chạy tất định trên GPU (`subsample=1.0, colsample_bytree=1.0, tree_method='hist'`) nên `std = 0.00%` phản ánh tính tất định, không phải bằng chứng ổn định ngẫu nhiên.

## 2. Bảng Shortcut SHAP Share theo mô hình và bộ dữ liệu (ACCEPTANCE 1)

### 2.1. Bảng tổng hợp chính (Primary Full-Space, Matched-64, Mapped-20/All và Độ nhạy Raw-70)

| Định nghĩa tỷ trọng | Mô hình | CIC-IDS2017 5-seed Mean ± Std | CIC Seed-42 [95% Boot CI] | LYCOS Đối ứng sạch 5-seed Mean ± Std | LYCOS Seed-42 [95% Boot CI] | Chênh lệch `CIC − LYCOS` (5-seed, pp) | Seed-42 Δ [95% Boot CI] (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Primary Full-Space** (CIC 23/67 vs LYCOS 27/73) | XGBoost | **37.57% ± 0.00%** | 37.57% [37.51%, 37.61%] | **40.88% ± 0.00%** | 40.88% [40.80%, 40.95%] | **-3.31 pp** | -3.31 [-3.40, -3.22] |
| **Primary Full-Space** (CIC 23/67 vs LYCOS 27/73) | LightGBM | **33.17% ± 1.01%** | 34.90% [34.80%, 35.00%] | **43.60% ± 1.46%** | 45.70% [45.62%, 45.79%] | **-10.44 pp** | -10.80 [-10.94, -10.66] |
| **Primary Full-Space** (CIC 23/67 vs LYCOS 27/73) | CatBoost | **37.35% ± 1.75%** | 37.19% [37.11%, 37.26%] | **35.77% ± 2.87%** | 33.60% [33.51%, 33.70%] | **+1.59 pp** | +3.59 [+3.46, +3.71] |
| **Matched-64** (CIC 20/64 vs LYCOS 20/64) | XGBoost | **34.76% ± 0.00%** | 34.76% [34.71%, 34.81%] | **41.03% ± 0.00%** | 41.03% [40.95%, 41.10%] | **-6.27 pp** | -6.27 [-6.36, -6.18] |
| **Matched-64** (CIC 20/64 vs LYCOS 20/64) | LightGBM | **31.14% ± 1.12%** | 33.05% [32.96%, 33.15%] | **42.35% ± 1.56%** | 44.62% [44.53%, 44.71%] | **-11.21 pp** | -11.57 [-11.70, -11.43] |
| **Matched-64** (CIC 20/64 vs LYCOS 20/64) | CatBoost | **34.26% ± 1.92%** | 33.90% [33.83%, 33.97%] | **35.71% ± 3.07%** | 33.53% [33.42%, 33.63%] | **-1.45 pp** | +0.37 [+0.24, +0.50] |
| Mapped-20 / All (CIC 20/67 vs LYCOS 20/73) | XGBoost | **33.27% ± 0.00%** | 33.27% [33.22%, 33.32%] | **39.40% ± 0.00%** | 39.40% [39.32%, 39.47%] | **-6.13 pp** | -6.13 [-6.22, -6.04] |
| Mapped-20 / All (CIC 20/67 vs LYCOS 20/73) | LightGBM | **30.23% ± 1.12%** | 32.14% [32.05%, 32.23%] | **40.63% ± 1.57%** | 43.03% [42.94%, 43.12%] | **-10.40 pp** | -10.89 [-11.03, -10.75] |
| Mapped-20 / All (CIC 20/67 vs LYCOS 20/73) | CatBoost | **32.65% ± 1.87%** | 32.21% [32.14%, 32.27%] | **33.76% ± 2.82%** | 31.90% [31.80%, 32.00%] | **-1.12 pp** | +0.30 [+0.18, +0.42] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | XGBoost | **37.57% ± 0.00%** | 37.57% [37.51%, 37.61%] | **40.88% ± 0.00%** | 40.88% [40.80%, 40.95%] | **-3.31 pp** | -3.31 [-3.40, -3.22] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | LightGBM | **33.17% ± 1.01%** | 34.90% [34.80%, 35.00%] | **43.60% ± 1.46%** | 45.70% [45.62%, 45.79%] | **-10.44 pp** | -10.80 [-10.94, -10.66] |
| Sensitivity: CIC Raw Unmerged (26/70 vs LYCOS 27/73) | CatBoost | **38.49% ± 1.73%** | 37.99% [37.92%, 38.07%] | **35.77% ± 2.87%** | 33.60% [33.51%, 33.70%] | **+2.72 pp** | +4.39 [+4.27, +4.51] |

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

### 2.3. Phân rã Shortcut SHAP Share theo từng lớp lưu lượng (Primary Full-Space, 5-seed mean ± std)

| Lớp | XGB CIC | XGB LYCOS* | LGB CIC | LGB LYCOS* | CB CIC | CB LYCOS* |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 23.70% ± 0.00% | 46.47% ± 0.00% | 21.77% ± 1.28% | 46.55% ± 1.92% | 24.99% ± 1.92% | 36.59% ± 2.95% |
| DoS/DDoS | 25.15% ± 0.00% | 29.33% ± 0.00% | 22.13% ± 0.87% | 39.30% ± 0.98% | 32.37% ± 2.36% | 39.11% ± 5.08% |
| PortScan | 36.76% ± 0.00% | 52.07% ± 0.00% | 29.90% ± 1.88% | 44.98% ± 1.27% | 42.95% ± 1.81% | 33.55% ± 2.89% |
| Brute Force | 43.44% ± 0.00% | 40.49% ± 0.00% | 42.04% ± 5.85% | 59.84% ± 2.14% | 41.65% ± 1.91% | 35.18% ± 2.93% |
| Web Attack | 53.52% ± 0.00% | 55.92% ± 0.00% | 47.55% ± 1.56% | 39.77% ± 2.92% | 48.39% ± 2.58% | 33.58% ± 3.64% |
| Bot | 42.31% ± 0.00% | 17.79% ± 0.00% | 51.51% ± 3.42% | 26.76% ± 3.49% | N/A (SHAP=0) | N/A (SHAP=0) |

## 3. Dịch chuyển thứ hạng trên 64 cặp đặc trưng ánh xạ 1-1 (ACCEPTANCE 2)

- **Quy ước dấu:** `Δrank64 = rank64_CIC − rank64_LYCOS` (trên không gian đối xứng `1..64`). Giá trị **âm (`< 0`)** nghĩa là đặc trưng **tụt hạng trên LYCOS** (tức CIC phụ thuộc nhiều hơn vào phiên bản lỗi/CIC); giá trị **dương (`> 0`)** nghĩa là đặc trưng **tăng hạng trên LYCOS** (tức sau khi LycoSTand sửa lỗi tính toán, đặc trưng trở nên hữu ích hơn).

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

## 4. Nhận định định lượng khách quan cho RQ2

- **Tỷ trọng nhóm 23/67 đặc trưng lỗi CIC vs nhóm đối ứng sạch 27/73 trên LYCOS (Primary Full-Space):** Trên **CIC-IDS2017**, 23 đặc trưng có lỗi tính toán CICFlowMeter chiếm **33.17%–37.57%** tổng `mean(|SHAP|)` (và **31.14%–34.76%** trên không gian đối xứng Matched-64 20/64). Trên **LYCOS-IDS2017**, 27 đặc trưng đối ứng **đã được LycoSTand sửa sạch** (`lycos_is_buggy=False`, tuân thủ T16 Phần A.5) chiếm **35.77%–43.60%** tổng `mean(|SHAP|)` (và **35.71%–42.35%** trên Matched-64 20/64).
- **Kết quả quan trọng & trung thực (không ép giả thuyết một chiều):** Tổng tỷ trọng gộp giữa CIC và nhóm đối ứng sạch trên LYCOS **không chênh lệch lớn về mặt con số tổng** (thậm chí trên LightGBM và XGBoost, nhóm đối ứng sạch LYCOS cao hơn CIC vì các đặc trưng bị CICFlowMeter phá hỏng nay hoạt động trở lại trên LYCOS). Tuy nhiên, phân rã theo `bug_type`, theo lớp lưu lượng và dịch chuyển thứ hạng cho thấy **sự tái cấu trúc cơ chế giải thích rất rõ rệt**:
- **(a) Trên CIC-IDS2017, tỷ trọng lỗi tập trung áp đảo vào nhóm `negative_value_bug`** (`26.38%–31.29%` vs `16.31%–26.55%` trên LYCOS) và `Average Packet Size` (`N_vs_N+1`, riêng CatBoost 3.53%), trong khi các đặc trưng bị lỗi gán cờ (`SYN Flag Count`) và `Subflow` bị vô hiệu hóa gần như 0% trên XGBoost/LightGBM.
- **(b) Phân rã theo lớp — sự lệ thuộc đặc trưng lỗi cực mạnh ở lớp thiểu số `Bot` trên CIC:** Trên lớp `Bot` (nơi CIC sụp đổ chỉ đạt 39–47% F1 ở T14 so với 97.7–99.7% trên LYCOS), nhóm 23 đặc trưng lỗi CIC chiếm tới **42.31%** (XGBoost) và **51.51%** (LightGBM) tổng SHAP của lớp `Bot`, cao hơn gấp ~2× so với nhóm đối ứng sạch trên LYCOS (**17.79%** và **26.76%**, chênh +24.52 pp và +24.75 pp).
- **(c) Dịch chuyển thứ hạng trên 20 cặp lỗi T07 phân cực 2 chiều rõ rệt:** Nhóm tụt hạng mạnh nhất khi chuyển sang LYCOS sạch (CIC phụ thuộc mạnh vào bản lỗi hơn): `Packet Length Std`→`pkt_len_std` (TB -28.0 bậc), `Flow Packets/s`→`pkt_per_s` (TB -17.7 bậc), `Flow IAT Mean`→`iat_mean` (TB -15.0 bậc), `Flow Bytes/s`→`bytes_per_s` (TB -14.7 bậc). Ngược lại, nhóm tăng hạng mạnh nhất khi được LycoSTand sửa lỗi: `SYN Flag Count`→`flag_SYN` (TB +35.7 bậc), `Packet Length Variance`→`pkt_len_var` (TB +35.0 bậc), `Subflow Fwd Packets`→`fwd_subflow_pkt_mean` (TB +33.0 bậc), `Subflow Bwd Bytes`→`bwd_subflow_bytes_mean` (TB +29.0 bậc) — khẳng định nhiều đặc trưng bị CICFlowMeter tính sai (gán nhầm cờ SYN, chia N+1 `Packet Length Mean`/`Variance`, lỗi `Subflow`, hoặc phương sai 0 ở `bwd_flag_psh`/`*_bulk_*`) thực chất mang thông tin phân loại thật khi trích xuất đúng.
- **(d) Bối cảnh đặc trưng sạch `Init_Win_bytes_{forward,backward}` (T07 `flag_buggy=False`):** Hai cột cửa sổ TCP khởi tạo chiếm tới **15.64%–23.03%** tổng `mean(|SHAP|)` trên CIC-IDS2017 (đặc biệt CatBoost 23.03%, XGBoost 19.70%) so với chỉ **5.47%–11.90%** trên LYCOS-IDS2017 — gấp ~1.8× đến 3.6× trên CIC, là ứng viên quan trọng cho phân tích đường tắt testbed/môi trường ở T20 (Ablation) và T22.
- **(e) Độ nhạy gộp cột trùng (Raw-70 vs Merged-67 trên CIC):** XGBoost và LightGBM thay đổi `0.00 pp` (cột trùng đứng sau nhận SHAP=0); CatBoost giảm nhẹ `-1.14 pp` (`38.49% → 37.35%`) vì gộp `Avg Bwd Segment Size` (trùng) vào cột sạch `Bwd Packet Length Mean` và triệt tiêu dấu `Fwd Header Length + Fwd Header Length.1` (3.73%).

## 5. Danh mục biểu đồ 300 DPI (ACCEPTANCE 2)

| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |
|---|---|---:|---:|---|
| `results/T19/plots/shortcut_share_comparison.png` | `shortcut_share_comparison` | 300 | 538.0 | `8374c3b8` |
| `results/T19/plots/rank_shift_slope_3models.png` | `rank_shift_slope_3models` | 300 | 2731.5 | `8f2dd2cc` |
| `results/T19/plots/rank_shift_buggy20_matrix.png` | `rank_shift_buggy20_matrix` | 300 | 1077.4 | `d75b752e` |
| `results/T19/plots/rank_shift_top_movers.png` | `rank_shift_top_movers` | 300 | 922.3 | `05d3963f` |
| `results/T19/plots/shortcut_share_per_class_heatmap.png` | `shortcut_share_per_class_heatmap` | 300 | 492.7 | `dce0f8bd` |
