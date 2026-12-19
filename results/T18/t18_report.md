# T18 (SHOR-19): Biểu đồ TreeSHAP (Beeswarm, Bar Plot) và Bảng Top-10 Đặc trưng

- **Thời điểm hoàn tất:** `2026-12-19T20:43:07+07:00`
- **Dữ liệu nguồn:** 30 mảng TreeSHAP có dấu `(20,000, F, 6)` từ `T17` (`SHOR-18`) + từ điển ánh xạ và cờ lỗi từ `T07` (`SHOR-8`, `results/T07/mapping.csv`, `results/T07/duplicate_pairs_audit.json`).
- **Thời gian chạy:** `69.82s` | **Peak RAM:** `531.83 MiB` | **Ngân sách đĩa:** `6.455 / 10.0 GiB` (không nhân bản `.npy`), ổ `D:` trống `22.558 GiB`.

## 1. Quy tắc gộp cột trùng trước khi xếp hạng và kiểm tra bảo toàn cộng tính

- Tuân thủ `results/T17/shap_aggregation_convention.json` và kết quả kiểm tra `T07`: trên **CIC-IDS2017**, chỉ gộp đúng **3 cặp cột trùng đã xác nhận** (`is_duplicate=True`, 0 dòng lệch `> 1e-5`) bằng phép cộng có dấu **TRƯỚC** khi lấy trị tuyệt đối (`S_merged[i, G, c] = S[i, canon, c] + S[i, dup, c]`): `70 → 67` đặc trưng chuẩn.
  1. `Fwd Header Length` ← `Fwd Header Length` + `Fwd Header Length.1` (`flag_buggy=True`, `negative_value_bug`)
  2. `Fwd Packet Length Mean` ← `Fwd Packet Length Mean` + `Avg Fwd Segment Size` (`flag_buggy=False`, `had_merged_duplicate=True`)
  3. `Bwd Packet Length Mean` ← `Bwd Packet Length Mean` + `Avg Bwd Segment Size` (`flag_buggy=False`, `had_merged_duplicate=True`)
- **KHÔNG gộp** `Average Packet Size` vào `Packet Length Mean` vì `T07` đã bác bỏ tính trùng lặp (`is_duplicate=False`, công thức `N` vs `N+1` khác nhau trên `86.9535%` dòng, `max_abs_diff=1228.0`). **LYCOS-IDS2017** có 0 cột trùng, giữ nguyên **73** đặc trưng.
- **Bảo toàn tính cộng tính Shapley sau gộp (15/15 mô hình CIC):** `max |sum_G S_merged - sum_f S_raw| = 0.000e+00` (ngưỡng `< 1e-11` → **PASS 15/15**).
- **Quy ước gắn cờ lỗi (tuân thủ T16 Phần A.5):** `flag_buggy=True` chỉ áp dụng cho lỗi tính toán CICFlowMeter phía **CIC-IDS2017** (`23/67` đặc trưng chuẩn). Trên **LYCOS-IDS2017**, toàn bộ `73/73` đặc trưng có `flag_buggy=False` (`lycos_is_buggy=False`); cột `cic_counterpart_flag_buggy` được tách riêng để đối chiếu sang `T19`.
- **Ghi chú XGBoost:** 5 seed `42..46` cho mô hình trùng từng byte trên GPU (`subsample=1.0, colsample_bytree=1.0, tree_method='hist'`), nên `std = 0.000` phản ánh tính tất định, không phải bằng chứng ổn định ngẫu nhiên.

### Tác động của việc gộp 3 cặp cột trùng trên CIC-IDS2017 (5-seed mean)

| Mô hình | Cặp cột gộp (`Canon + Dup`) | `Canon` trước gộp (hạng) | `Dup` trước gộp (hạng) | Tổng ngây thơ `|A|+|B|` | Sau gộp có dấu `|A+B|` (hạng mới) | Dịch chuyển hạng | Tỷ lệ triệt tiêu dấu |
|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost | `Bwd Packet Length Mean` + `Avg Bwd Segment Size` | 0.3899 (#8) | 0.0000 (#60) | 0.3899 | **0.3899 (#8)** | +0 | 0.00% |
| XGBoost | `Fwd Header Length` + `Fwd Header Length.1` | 0.2297 (#15) | 0.0000 (#60) | 0.2297 | **0.2297 (#15)** | +0 | 0.00% |
| XGBoost | `Fwd Packet Length Mean` + `Avg Fwd Segment Size` | 0.0672 (#35) | 0.0000 (#60) | 0.0672 | **0.0672 (#35)** | +0 | 0.00% |
| LightGBM | `Bwd Packet Length Mean` + `Avg Bwd Segment Size` | 0.2864 (#4) | 0.0000 (#59) | 0.2864 | **0.2864 (#4)** | +0 | 0.00% |
| LightGBM | `Fwd Header Length` + `Fwd Header Length.1` | 0.1156 (#16) | 0.0000 (#59) | 0.1156 | **0.1156 (#16)** | +0 | 0.00% |
| LightGBM | `Fwd Packet Length Mean` + `Avg Fwd Segment Size` | 0.0633 (#32) | 0.0000 (#59) | 0.0633 | **0.0633 (#32)** | +0 | 0.00% |
| CatBoost | `Bwd Packet Length Mean` + `Avg Bwd Segment Size` | 0.1537 (#12) | 0.0770 (#29) | 0.2307 | **0.2216 (#7)** | +5 | 3.92% |
| CatBoost | `Fwd Header Length` + `Fwd Header Length.1` | 0.2506 (#6) | 0.1593 (#11) | 0.4099 | **0.3946 (#4)** | +2 | 3.73% |
| CatBoost | `Fwd Packet Length Mean` + `Avg Fwd Segment Size` | 0.0700 (#31) | 0.0005 (#63) | 0.0705 | **0.0702 (#29)** | +2 | 0.44% |

## 2. Bảng Top-10 đặc trưng (sau gộp cột trùng, có cờ đặc trưng lỗi — ACCEPTANCE 2)

### CIC-IDS2017 (67 đặc trưng sau gộp)

#### XGBoost — CIC-IDS2017 (**4/10** đặc trưng lỗi (`flag_buggy=True`), Top-10 chiếm **58.86%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (CIC) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Cờ lỗi (`flag_buggy`) | Loại lỗi (`bug_type`) | Gộp trùng | Lớp chi phối mạnh nhất | Đối ứng LYCOS |
|---:|---|---:|---:|---:|:---:|---|:---:|---|---|
| 1 | `Init_Win_bytes_forward` | 1.2629 ± 0.0000 | 12.54% | #1 | clean | `none` | Không | Bot | `fwd_tcp_init_win_bytes` |
| 2 | `Bwd Packets/s` | 0.8916 ± 0.0000 | 8.86% | #2 | clean | `none` | Không | PortScan | `bwd_pkt_per_s` |
| 3 | `Init_Win_bytes_backward` | 0.7202 ± 0.0000 | 7.15% | #3 | clean | `none` | Không | Bot | `bwd_tcp_init_win_bytes` |
| 4 | `min_seg_size_forward` | 0.5426 ± 0.0000 | 5.39% | #4 | **BUG** | `negative_value_bug` | Không | Brute Force | `fwd_pkt_hdr_len_min` |
| 5 | `Flow IAT Min` | 0.5255 ± 0.0000 | 5.22% | #5 | **BUG** | `negative_value_bug` | Không | Web Attack | `iat_min` |
| 6 | `Flow Duration` | 0.5093 ± 0.0000 | 5.06% | #6 | **BUG** | `negative_value_bug` | Không | PortScan | `flow_duration` |
| 7 | `PSH Flag Count` | 0.4046 ± 0.0000 | 4.02% | #7 | clean | `none` | Không | PortScan | `flag_psh` |
| 8 | `Bwd Packet Length Mean` | 0.3899 ± 0.0000 | 3.87% | #8 | clean | `none` | Có (`Avg Bwd Segment Size`) | Bot | `bwd_pkt_len_mean` |
| 9 | `Flow IAT Max` | 0.3575 ± 0.0000 | 3.55% | #9 | **BUG** | `negative_value_bug` | Không | Bot | `iat_max` |
| 10 | `Total Length of Fwd Packets` | 0.3224 ± 0.0000 | 3.20% | #10 | clean | `none` | Không | Benign | `fwd_pkt_len_tot` |

#### LightGBM — CIC-IDS2017 (**4/10** đặc trưng lỗi (`flag_buggy=True`), Top-10 chiếm **48.82%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (CIC) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Cờ lỗi (`flag_buggy`) | Loại lỗi (`bug_type`) | Gộp trùng | Lớp chi phối mạnh nhất | Đối ứng LYCOS |
|---:|---|---:|---:|---:|:---:|---|:---:|---|---|
| 1 | `Init_Win_bytes_forward` | 0.4913 ± 0.0217 | 8.82% | #1 | clean | `none` | Không | Benign | `fwd_tcp_init_win_bytes` |
| 2 | `Init_Win_bytes_backward` | 0.3798 ± 0.0043 | 6.82% | #2 | clean | `none` | Không | Benign | `bwd_tcp_init_win_bytes` |
| 3 | `Bwd Packets/s` | 0.3421 ± 0.0306 | 6.14% | #3 | clean | `none` | Không | DoS/DDoS | `bwd_pkt_per_s` |
| 4 | `Bwd Packet Length Mean` | 0.2864 ± 0.0073 | 5.14% | #4 | clean | `none` | Có (`Avg Bwd Segment Size`) | DoS/DDoS | `bwd_pkt_len_mean` |
| 5 | `Flow IAT Min` | 0.2660 ± 0.0190 | 4.77% | #6 | **BUG** | `negative_value_bug` | Không | Bot | `iat_min` |
| 6 | `min_seg_size_forward` | 0.2221 ± 0.0097 | 3.99% | #7 | **BUG** | `negative_value_bug` | Không | PortScan | `fwd_pkt_hdr_len_min` |
| 7 | `Flow IAT Max` | 0.2135 ± 0.0464 | 3.83% | #5 | **BUG** | `negative_value_bug` | Không | Bot | `iat_max` |
| 8 | `PSH Flag Count` | 0.1913 ± 0.0039 | 3.43% | #8 | clean | `none` | Không | PortScan | `flag_psh` |
| 9 | `Total Length of Bwd Packets` | 0.1641 ± 0.0213 | 2.95% | #10 | clean | `none` | Không | DoS/DDoS | `bwd_pkt_len_tot` |
| 10 | `Flow Bytes/s` | 0.1628 ± 0.0164 | 2.92% | #9 | **BUG** | `negative_value_bug` | Không | Bot | `bytes_per_s` |

#### CatBoost — CIC-IDS2017 (**3/10** đặc trưng lỗi (`flag_buggy=True`), Top-10 chiếm **56.32%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (CIC) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Cờ lỗi (`flag_buggy`) | Loại lỗi (`bug_type`) | Gộp trùng | Lớp chi phối mạnh nhất | Đối ứng LYCOS |
|---:|---|---:|---:|---:|:---:|---|:---:|---|---|
| 1 | `Init_Win_bytes_forward` | 1.2228 ± 0.0706 | 16.69% | #1 | clean | `none` | Không | Benign | `fwd_tcp_init_win_bytes` |
| 2 | `min_seg_size_forward` | 0.7076 ± 0.0937 | 9.66% | #2 | **BUG** | `negative_value_bug` | Không | Brute Force | `fwd_pkt_hdr_len_min` |
| 3 | `Init_Win_bytes_backward` | 0.4633 ± 0.0127 | 6.32% | #3 | clean | `none` | Không | Benign | `bwd_tcp_init_win_bytes` |
| 4 | `Fwd Header Length` | 0.3946 ± 0.0609 | 5.39% | #4 | **BUG** | `negative_value_bug` | Có (`Fwd Header Length.1`) | Brute Force | `fwd_pkt_hdr_len_tot` |
| 5 | `PSH Flag Count` | 0.3038 ± 0.0551 | 4.15% | #6 | clean | `none` | Không | PortScan | `flag_psh` |
| 6 | `Average Packet Size` | 0.2583 ± 0.0144 | 3.53% | #5 | **BUG** | `N_vs_N+1` | Không | PortScan | *(không có)* |
| 7 | `Bwd Packet Length Mean` | 0.2216 ± 0.0192 | 3.03% | #7 | clean | `none` | Có (`Avg Bwd Segment Size`) | DoS/DDoS | `bwd_pkt_len_mean` |
| 8 | `Bwd Packet Length Std` | 0.1914 ± 0.0069 | 2.61% | #9 | clean | `none` | Không | Benign | `bwd_pkt_len_std` |
| 9 | `Fwd Packet Length Max` | 0.1857 ± 0.0349 | 2.54% | #13 | clean | `none` | Không | DoS/DDoS | `fwd_pkt_len_max` |
| 10 | `Bwd Packets/s` | 0.1768 ± 0.0271 | 2.41% | #10 | clean | `none` | Không | DoS/DDoS | `bwd_pkt_per_s` |

### LYCOS-IDS2017 (73 đặc trưng sạch)

#### XGBoost — LYCOS-IDS2017 (**0/10** đặc trưng lỗi trên LYCOS (`lycos_is_buggy=False`; **4/10** có đối ứng CIC từng lỗi ở T07), Top-10 chiếm **44.42%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (LYCOS) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Lỗi LYCOS | Đối ứng CIC lỗi (T07)? | Loại lỗi phía CIC | Lớp chi phối mạnh nhất | Đối ứng CIC |
|---:|---|---:|---:|---:|:---:|:---:|---|---|---|
| 1 | `flow_duration` | 0.6123 ± 0.0000 | 7.45% | #1 | clean | Có | `negative_value_bug` | PortScan | `Flow Duration` |
| 2 | `fwd_iat_max` | 0.4683 ± 0.0000 | 5.69% | #2 | clean | Không | `none` | Bot | `Fwd IAT Max` |
| 3 | `fwd_pkt_hdr_len_min` | 0.4152 ± 0.0000 | 5.05% | #3 | clean | Có | `negative_value_bug` | Benign | `min_seg_size_forward` |
| 4 | `fwd_pkt_per_s` | 0.4126 ± 0.0000 | 5.02% | #4 | clean | Không | `none` | DoS/DDoS | `Fwd Packets/s` |
| 5 | `bwd_pkt_len_std` | 0.3291 ± 0.0000 | 4.00% | #5 | clean | Không | `none` | DoS/DDoS | `Bwd Packet Length Std` |
| 6 | `bwd_tcp_init_win_bytes` | 0.3178 ± 0.0000 | 3.86% | #6 | clean | Không | `none` | Bot | `Init_Win_bytes_backward` |
| 7 | `pkt_len_mean` | 0.3136 ± 0.0000 | 3.81% | #7 | clean | Có | `off_by_one_pkt_len` | DoS/DDoS | `Packet Length Mean` |
| 8 | `pkt_len_min` | 0.2758 ± 0.0000 | 3.35% | #8 | clean | Không | `none` | Benign | `Min Packet Length` |
| 9 | `flag_rst` | 0.2639 ± 0.0000 | 3.21% | #9 | clean | Không | `none` | PortScan | `RST Flag Count` |
| 10 | `fwd_iat_min` | 0.2446 ± 0.0000 | 2.97% | #10 | clean | Có | `negative_value_bug` | Web Attack | `Fwd IAT Min` |

#### LightGBM — LYCOS-IDS2017 (**0/10** đặc trưng lỗi trên LYCOS (`lycos_is_buggy=False`; **5/10** có đối ứng CIC từng lỗi ở T07), Top-10 chiếm **44.46%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (LYCOS) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Lỗi LYCOS | Đối ứng CIC lỗi (T07)? | Loại lỗi phía CIC | Lớp chi phối mạnh nhất | Đối ứng CIC |
|---:|---|---:|---:|---:|:---:|:---:|---|---|---|
| 1 | `pkt_len_mean` | 0.3191 ± 0.0175 | 6.66% | #1 | clean | Có | `off_by_one_pkt_len` | DoS/DDoS | `Packet Length Mean` |
| 2 | `fwd_tcp_init_win_bytes` | 0.2860 ± 0.0217 | 5.97% | #3 | clean | Không | `none` | Benign | `Init_Win_bytes_forward` |
| 3 | `bwd_pkt_len_std` | 0.2709 ± 0.0046 | 5.65% | #2 | clean | Không | `none` | DoS/DDoS | `Bwd Packet Length Std` |
| 4 | `flag_rst` | 0.2288 ± 0.0040 | 4.77% | #4 | clean | Không | `none` | PortScan | `RST Flag Count` |
| 5 | `flag_SYN` | 0.2032 ± 0.0069 | 4.24% | #5 | clean | Có | `flag_misassignment` | Benign | `SYN Flag Count` |
| 6 | `fwd_pkt_per_s` | 0.1943 ± 0.0138 | 4.05% | #6 | clean | Không | `none` | DoS/DDoS | `Fwd Packets/s` |
| 7 | `fwd_pkt_hdr_len_min` | 0.1938 ± 0.0088 | 4.04% | #7 | clean | Có | `negative_value_bug` | PortScan | `min_seg_size_forward` |
| 8 | `fwd_iat_min` | 0.1559 ± 0.0107 | 3.25% | #9 | clean | Có | `negative_value_bug` | Brute Force | `Fwd IAT Min` |
| 9 | `bwd_tcp_init_win_bytes` | 0.1412 ± 0.0155 | 2.95% | #13 | clean | Không | `none` | Bot | `Init_Win_bytes_backward` |
| 10 | `flow_duration` | 0.1378 ± 0.0252 | 2.87% | #12 | clean | Có | `negative_value_bug` | PortScan | `Flow Duration` |

#### CatBoost — LYCOS-IDS2017 (**0/10** đặc trưng lỗi trên LYCOS (`lycos_is_buggy=False`; **3/10** có đối ứng CIC từng lỗi ở T07), Top-10 chiếm **42.32%** tổng `mean(|SHAP|)`)

| Hạng | Đặc trưng (LYCOS) | Mean ± Std (5 seed) | Tỷ trọng (%) | Hạng s42 | Lỗi LYCOS | Đối ứng CIC lỗi (T07)? | Loại lỗi phía CIC | Lớp chi phối mạnh nhất | Đối ứng CIC |
|---:|---|---:|---:|---:|:---:|:---:|---|---|---|
| 1 | `bwd_tcp_init_win_bytes` | 0.5880 ± 0.1408 | 8.95% | #2 | clean | Không | `none` | Benign | `Init_Win_bytes_backward` |
| 2 | `bwd_pkt_len_std` | 0.3660 ± 0.0405 | 5.57% | #5 | clean | Không | `none` | DoS/DDoS | `Bwd Packet Length Std` |
| 3 | `fwd_pkt_hdr_len_min` | 0.3003 ± 0.0528 | 4.57% | #4 | clean | Có | `negative_value_bug` | DoS/DDoS | `min_seg_size_forward` |
| 4 | `fwd_pkt_len_tot` | 0.2593 ± 0.1430 | 3.95% | #3 | clean | Không | `none` | PortScan | `Total Length of Fwd Packets` |
| 5 | `fwd_subflow_pkt_mean` | 0.2495 ± 0.0348 | 3.80% | #6 | clean | Có | `subflow_equals_total` | DoS/DDoS | `Subflow Fwd Packets` |
| 6 | `fwd_pkt_len_std` | 0.2368 ± 0.2472 | 3.60% | #1 | clean | Không | `none` | Benign | `Fwd Packet Length Std` |
| 7 | `pkt_len_mean` | 0.2297 ± 0.0194 | 3.50% | #7 | clean | Có | `off_by_one_pkt_len` | DoS/DDoS | `Packet Length Mean` |
| 8 | `fwd_tcp_init_win_bytes` | 0.1938 ± 0.0911 | 2.95% | #19 | clean | Không | `none` | DoS/DDoS | `Init_Win_bytes_forward` |
| 9 | `flag_psh` | 0.1807 ± 0.0683 | 2.75% | #29 | clean | Không | `none` | PortScan | `PSH Flag Count` |
| 10 | `bwd_pkt_hdr_len_min` | 0.1761 ± 0.0124 | 2.68% | #9 | clean | Không | `none` | Web Attack | *(không ánh xạ 1-1: unmapped_lycos_only)* |

## 3. Đối chiếu với báo cáo gốc và ghi nhận sai lệch (ACCEPTANCE 3 — DISCREPANCY)

### 3.1. Kiểm tra các đặc trưng đầu bảng báo cáo nêu cho CIC-IDS2017

| Đặc trưng báo cáo nêu | `flag_buggy` (T07) | XGBoost (hạng / %) | LightGBM (hạng / %) | CatBoost (hạng / %) | Khớp nhận định "đầu bảng"? |
|---|:---:|---:|---:|---:|---|
| `Fwd Header Length` | BUG | #15 (2.28%) | #16 (2.07%) | #4 (5.39%) | KHÔNG khớp toàn bộ (1/3 mô hình vào Top-10) |
| `SYN Flag Count` | BUG | #60 (0.00%) | #59 (0.00%) | #63 (0.00%) | KHÔNG khớp toàn bộ (0/3 mô hình vào Top-10) |
| `Init_Win_bytes_backward` | clean | #3 (7.15%) | #2 (6.82%) | #3 (6.32%) | ĐÚNG Top-3 cả 3/3 (nhưng flag_buggy=False) |
| `Subflow Fwd Packets` | BUG | #60 (0.00%) | #59 (0.00%) | #40 (0.69%) | KHÔNG khớp toàn bộ (0/3 mô hình vào Top-10) |
| `Subflow Fwd Bytes` | BUG | #60 (0.00%) | #59 (0.00%) | #43 (0.64%) | KHÔNG khớp toàn bộ (0/3 mô hình vào Top-10) |
| `Subflow Bwd Packets` | BUG | #60 (0.00%) | #59 (0.00%) | #52 (0.30%) | KHÔNG khớp toàn bộ (0/3 mô hình vào Top-10) |
| `Subflow Bwd Bytes` | BUG | #58 (0.00%) | #59 (0.00%) | #39 (0.71%) | KHÔNG khớp toàn bộ (0/3 mô hình vào Top-10) |

### 3.2. Kiểm tra 5 tên cột LYCOS trong báo cáo (`F2`) và thứ hạng đối ứng LycoSTand thật

| Tên báo cáo (`F2`) | Tồn tại? | Tên thật LYCOS | XGBoost (hạng / %) | LightGBM (hạng / %) | CatBoost (hạng / %) | Vào Top-10? |
|---|:---:|---|---:|---:|---:|:---:|
| `sbytes` | False | `fwd_pkt_len_tot` | #33 (1.21%) | #37 (1.03%) | #4 (3.95%) | 1/3 |
| `sintpkt` | False | `fwd_iat_mean` | #45 (0.70%) | #46 (0.54%) | #38 (1.00%) | 0/3 |
| `smeansz` | False | `fwd_pkt_len_mean` | #20 (1.69%) | #23 (1.53%) | #50 (0.48%) | 0/3 |
| `fwd_header_len` | False | `fwd_pkt_hdr_len_tot` | #18 (1.89%) | #20 (1.72%) | #27 (1.49%) | 0/3 |
| `flow_iat_mean` | False | `iat_mean` | #31 (1.25%) | #31 (1.26%) | #49 (0.49%) | 0/3 |

### 3.3. Kiểm tra độ nhạy: `Average Packet Size + Packet Length Mean` và các cặp lỗi đồng nhất CIC (seed 42)

| Mô hình | Cặp kiểm tra độ nhạy | Quan hệ (T07) | Hạng `A` / `B` | Cộng có dấu `|A+B|` | Tỷ trọng (%) | Hạng giả định | Lọt Top-10? |
|---|---|---|---:|---:|---:|---:|:---:|
| XGBoost | `Packet Length Mean` + `Average Packet Size` | `T07_not_duplicate_N_vs_N+1` | #32 / #14 | 0.2436 | 2.42% | #14 | Không |
| XGBoost | `SYN Flag Count` + `Fwd PSH Flags` | `flag_misassignment_100pct_equal` | #60 / #45 | 0.0337 | 0.34% | #45 | Không |
| XGBoost | `CWE Flag Count` + `Fwd URG Flags` | `flag_misassignment_100pct_equal` | #60 / #60 | 0.0000 | 0.00% | #60 | Không |
| XGBoost | `Subflow Fwd Packets` + `Total Fwd Packets` | `subflow_equals_total_100pct` | #60 / #46 | 0.0333 | 0.33% | #46 | Không |
| XGBoost | `Subflow Fwd Bytes` + `Total Length of Fwd Packets` | `subflow_equals_total_100pct` | #60 / #10 | 0.3224 | 3.20% | #10 | Có |
| XGBoost | `Subflow Bwd Packets` + `Total Backward Packets` | `subflow_equals_total_100pct` | #60 / #41 | 0.0500 | 0.50% | #41 | Không |
| XGBoost | `Subflow Bwd Bytes` + `Total Length of Bwd Packets` | `subflow_equals_total_99.995pct` | #58 / #24 | 0.1037 | 1.03% | #24 | Không |
| LightGBM | `Packet Length Mean` + `Average Packet Size` | `T07_not_duplicate_N_vs_N+1` | #22 / #21 | 0.1387 | 2.50% | #14 | Không |
| LightGBM | `SYN Flag Count` + `Fwd PSH Flags` | `flag_misassignment_100pct_equal` | #58 / #50 | 0.0144 | 0.26% | #50 | Không |
| LightGBM | `CWE Flag Count` + `Fwd URG Flags` | `flag_misassignment_100pct_equal` | #58 / #58 | 0.0000 | 0.00% | #58 | Không |
| LightGBM | `Subflow Fwd Packets` + `Total Fwd Packets` | `subflow_equals_total_100pct` | #58 / #28 | 0.0682 | 1.23% | #28 | Không |
| LightGBM | `Subflow Fwd Bytes` + `Total Length of Fwd Packets` | `subflow_equals_total_100pct` | #58 / #29 | 0.0663 | 1.20% | #29 | Không |
| LightGBM | `Subflow Bwd Packets` + `Total Backward Packets` | `subflow_equals_total_100pct` | #58 / #41 | 0.0411 | 0.74% | #41 | Không |
| LightGBM | `Subflow Bwd Bytes` + `Total Length of Bwd Packets` | `subflow_equals_total_99.995pct` | #58 / #10 | 0.1726 | 3.11% | #10 | Có |
| CatBoost | `Packet Length Mean` + `Average Packet Size` | `T07_not_duplicate_N_vs_N+1` | #19 / #5 | 0.3111 | 4.37% | #5 | Có |
| CatBoost | `SYN Flag Count` + `Fwd PSH Flags` | `flag_misassignment_100pct_equal` | #63 / #59 | 0.0047 | 0.07% | #59 | Không |
| CatBoost | `CWE Flag Count` + `Fwd URG Flags` | `flag_misassignment_100pct_equal` | #63 / #63 | 0.0000 | 0.00% | #63 | Không |
| CatBoost | `Subflow Fwd Packets` + `Total Fwd Packets` | `subflow_equals_total_100pct` | #47 / #34 | 0.0685 | 0.96% | #32 | Không |
| CatBoost | `Subflow Fwd Bytes` + `Total Length of Fwd Packets` | `subflow_equals_total_100pct` | #45 / #43 | 0.0556 | 0.78% | #37 | Không |
| CatBoost | `Subflow Bwd Packets` + `Total Backward Packets` | `subflow_equals_total_100pct` | #57 / #44 | 0.0370 | 0.52% | #43 | Không |
| CatBoost | `Subflow Bwd Bytes` + `Total Length of Bwd Packets` | `subflow_equals_total_99.995pct` | #35 / #18 | 0.1453 | 2.04% | #12 | Không |

### 3.4. Danh sách `DISCREPANCY` chính thức ghi nhận ở T18 (không tự sửa báo cáo gốc; chuyển `SHOR-23/T22`)

- **`DISCREPANCY-T18-CIC-FWD-HEADER-LEN`**:
  - *Báo cáo nêu:* Báo cáo nêu 'Fwd Header Length' là đặc trưng đầu bảng trên CIC-IDS2017
  - *Thực đo:* Sau gộp chính xác Fwd Header Length + Fwd Header Length.1 (67 đặc trưng): XGBoost=#15 (2.28%), LightGBM=#16 (2.07%), CatBoost=#4 (5.39%); vào Top-10 ở 1/3 mô hình.
  - *Giả thuyết nguyên nhân:* Giá trị lỗi âm tràn số nguyên của Fwd Header Length chỉ xuất hiện trên 35/2,519,941 dòng, trong khi min_seg_size_forward (cùng lỗi âm header nhưng tách nhánh trực tiếp theo chiều dài header tối thiểu) và Init_Win_bytes_forward/backward có sức phân tách rộng hơn trên toàn bộ 20,000 mẫu test.
  - *Bằng chứng:* `results/T18/t18_top10_tables.csv; results/T18/t18_duplicate_merge_audit.json`
- **`DISCREPANCY-T18-CIC-SYN-FLAG`**:
  - *Báo cáo nêu:* Báo cáo nêu 'SYN Flag Count' là đặc trưng đầu bảng trên CIC-IDS2017
  - *Thực đo:* Thực đo 5-seed (67 đặc trưng): XGBoost=#60 (0.00%), LightGBM=#59 (0.00%), CatBoost=#63 (0.00%); vào Top-10 ở 0/3 mô hình. Kiểm tra độ nhạy cộng có dấu với Fwd PSH Flags (đồng nhất 100% do lỗi gán cờ T07): XGBoost: combined(SYN+Fwd PSH)=0.0337 (hypo_rank=#45); LightGBM: combined(SYN+Fwd PSH)=0.0144 (hypo_rank=#50); CatBoost: combined(SYN+Fwd PSH)=0.0047 (hypo_rank=#59).
  - *Giả thuyết nguyên nhân:* Trong CICFlowMeter, SYN Flag Count thực chất bị gán nhầm bằng Fwd PSH Flags (100% trùng giá trị, T07), không phản ánh cờ SYN thật; đồng thời các mô hình cây ưu tiên PSH Flag Count, Init_Win_bytes_forward/backward và tốc độ gói hơn cột nhị phân bị gán nhầm này.
  - *Bằng chứng:* `results/T18/t18_merged_importance_summary.csv; results/T18/t18_duplicate_merge_audit.json`
- **`DISCREPANCY-T18-CIC-SUBFLOW`**:
  - *Báo cáo nêu:* Báo cáo nêu nhóm đặc trưng 'Subflow' là đặc trưng đầu bảng trên CIC-IDS2017
  - *Thực đo:* Thực đo 5-seed (4 cột Subflow trên 67 đặc trưng): XGBoost: best=Subflow Bwd Bytes (#58), sum4=0.00%, LightGBM: best=Subflow Fwd Packets (#59), sum4=0.00%, CatBoost: best=Subflow Bwd Bytes (#39), sum4=2.35%; có cột Subflow lọt Top-10 ở 0/3 mô hình.
  - *Giả thuyết nguyên nhân:* Ở CIC-IDS2017, 4 cột Subflow trùng hệt (>=99.995%) với 4 cột Total Fwd/Bwd Packets/Bytes (T07) nhưng đứng sau trong thứ tự cột (chỉ mục 54–57 so với 2–5). Khi cây duyệt chia nhánh theo thứ tự cột (XGBoost/LightGBM), các cột Total đứng trước thường nhận phần lớn phân tách, làm SHAP của Subflow thấp hơn; xem kiểm tra độ nhạy Subflow+Total trong t18_duplicate_merge_audit.json.
  - *Bằng chứng:* `results/T18/t18_merged_importance_summary.csv; results/T18/t18_duplicate_merge_audit.json`
- **`DISCREPANCY-T18-CIC-INIT-WIN-STATUS`**:
  - *Báo cáo nêu:* Báo cáo nêu 'Init_Win_bytes_backward' trong nhóm đặc trưng đầu bảng CIC (nhưng chưa nêu rõ Init_Win_bytes_forward đứng #1 ở cả 3 mô hình và cả 2 cột Init_Win đều flag_buggy=False theo T07)
  - *Thực đo:* Init_Win_bytes_backward ĐÚNG nằm trong Top-3 ở cả 3/3 mô hình (XGBoost=#3 (7.15%), LightGBM=#2 (6.82%), CatBoost=#3 (6.32%)), nhưng đặc trưng #1 thực sự trên CIC ở cả 3/3 mô hình là Init_Win_bytes_forward (XGBoost=#1 (12.54%), LightGBM=#1 (8.82%), CatBoost=#1 (16.69%)); hơn nữa theo T07 cả hai cột Init_Win đều có flag_buggy=False (giá trị -1 là mã sentinel cho luồng không có gói TCP chiều tương ứng, tồn tại ở cả CIC lẫn LYCOS).
  - *Giả thuyết nguyên nhân:* Cửa sổ TCP khởi tạo phản ánh đặc trưng hệ điều hành/ngăn xếp mạng của máy tấn công/nạn nhân trong môi trường giả lập (đường tắt môi trường/testbed hoặc hành vi TCP thật — ngay trên LYCOS, fwd_tcp_init_win_bytes và bwd_tcp_init_win_bytes cũng lọt Top-2/Top-1), không phải lỗi tính toán của CICFlowMeter.
  - *Bằng chứng:* `results/T18/t18_top10_tables.csv; results/T07/mapping.csv`
- **`DISCREPANCY-T18-LYCOS-F2-NAMES-AND-RANKS`**:
  - *Báo cáo nêu:* Báo cáo liệt kê 5 tên cột LYCOS (sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean) ở nhóm đầu bảng LYCOS-IDS2017 (F2)
  - *Thực đo:* 0/5 tên cột tồn tại trong LYCOS-IDS2017 (đã chốt ở T07). Khi ánh xạ sang 5 tên cột LycoSTand thật trên 73 đặc trưng (thứ tự XGB/LGB/CB): sbytes->fwd_pkt_len_tot (XGB/LGB/CB: #33/#37/#4); sintpkt->fwd_iat_mean (XGB/LGB/CB: #45/#46/#38); smeansz->fwd_pkt_len_mean (XGB/LGB/CB: #20/#23/#50); fwd_header_len->fwd_pkt_hdr_len_tot (XGB/LGB/CB: #18/#20/#27); flow_iat_mean->iat_mean (XGB/LGB/CB: #31/#31/#49). Chỉ 1/5 cột đối ứng thật lọt Top-10 ở ít nhất 1 mô hình; các đặc trưng đầu bảng thực tế trên LYCOS là XGB: flow_duration, fwd_iat_max, fwd_pkt_hdr_len_min; LGB: pkt_len_mean, fwd_tcp_init_win_bytes, bwd_pkt_len_std; CB: bwd_tcp_init_win_bytes, bwd_pkt_len_std, fwd_pkt_hdr_len_min.
  - *Giả thuyết nguyên nhân:* Báo cáo gốc trộn quy ước đặt tên của UNSW-NB15 (sbytes, sintpkt, smeansz) và tên viết tắt tự đặt, cũng như xếp hạng chưa đo bằng TreeSHAP thực trên split thời gian T08.
  - *Bằng chứng:* `results/T18/t18_top10_tables.csv; results/T07/report_lycos_names_check.json`

## 4. Danh mục 14 biểu đồ độ phân giải in được (300 DPI — ACCEPTANCE 1)

| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |
|---|---|---:|---:|---|
| `results/T18/plots/bar_xgb_cic.png` | `bar_individual` | 300 | 380.3 | `6c373222` |
| `results/T18/plots/beeswarm_xgb_cic.png` | `beeswarm_individual` | 300 | 828.7 | `c06e1dfc` |
| `results/T18/plots/bar_lgb_cic.png` | `bar_individual` | 300 | 389.7 | `f927f30c` |
| `results/T18/plots/beeswarm_lgb_cic.png` | `beeswarm_individual` | 300 | 999.2 | `97f3da95` |
| `results/T18/plots/bar_cb_cic.png` | `bar_individual` | 300 | 384.6 | `1d44e812` |
| `results/T18/plots/beeswarm_cb_cic.png` | `beeswarm_individual` | 300 | 950.7 | `942e38c8` |
| `results/T18/plots/bar_xgb_lycos.png` | `bar_individual` | 300 | 334.8 | `03338c3c` |
| `results/T18/plots/beeswarm_xgb_lycos.png` | `beeswarm_individual` | 300 | 652.8 | `1e317cad` |
| `results/T18/plots/bar_lgb_lycos.png` | `bar_individual` | 300 | 345.4 | `f0127376` |
| `results/T18/plots/beeswarm_lgb_lycos.png` | `beeswarm_individual` | 300 | 974.9 | `7d6c5882` |
| `results/T18/plots/bar_cb_lycos.png` | `bar_individual` | 300 | 346.4 | `58e01c99` |
| `results/T18/plots/beeswarm_cb_lycos.png` | `beeswarm_individual` | 300 | 863.7 | `f5e7457b` |
| `results/T18/plots/summary_bar_2x3.png` | `bar_summary_2x3` | 300 | 881.6 | `3d9b1619` |
| `results/T18/plots/summary_beeswarm_2x3.png` | `beeswarm_summary_2x3` | 300 | 2147.8 | `2227b062` |
