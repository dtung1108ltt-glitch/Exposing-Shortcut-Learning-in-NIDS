# Báo cáo từ điển ánh xạ đặc trưng 1-1 và gắn cờ lỗi — T07 (`SHOR-8`)

- **Thời điểm chạy**: `2026-12-12T09:44:30+07:00`
- **Phạm vi dữ liệu**: Chỉ chạy trên tập **6 lớp sạch sau T06** (`CIC=2,519,941` dòng, `LYCOS=1,837,487` dòng; xác nhận **0 mẫu Heartbleed** lọt vào input).
- **Chiến lược lưu trữ**: Không nhân bản ma trận, không ghi đè `t05_aux/` hay `t06_aux/`; lưu bảng phụ tại `data/processed/t07_aux/` (chỉ **0.017 MiB**).

## Tổng kết từ điển ánh xạ 1-1 (`results/T07/mapping.csv`)
- Tổng số đặc trưng hoạt động (`T05`): **CIC-IDS2017 = 70**, **LYCOS-IDS2017 = 73**.
- **Số cặp ánh xạ 1-1 thành công**: **64** cặp (`CIC ↔ LYCOS`).
- **Các cột không ánh xạ 1-1 (đều giữ lại và gắn cờ tường minh, không tự động bỏ)**:
  - **3** cột trùng thực sự phía CIC (`is_duplicate=True`, 0 dòng lệch `> 1e-5`): `Avg Fwd Segment Size`, `Avg Bwd Segment Size`, `Fwd Header Length.1`.
  - **1** cột phía CIC **KHÔNG trùng** (`is_duplicate=False`, `bug_type=N_vs_N+1`): `Average Packet Size` (khác `Packet Length Mean` trên `86.9535%` dòng, `max_abs_diff=1228.0` do chia `N` vs `N+1`).
  - **2** cột phía CIC không có đối ứng hoạt động vì đối ứng ở LYCOS có phương sai 0 và đã bị loại ở `T04` (`Fwd URG Flags` ↔ `fwd_flag_urg`; `URG Flag Count` ↔ `flag_urg`).
  - **7** cột phía LYCOS không có đối ứng hoạt động vì đối ứng ở CIC có phương sai 0 (lỗi CICFlowMeter) và đã bị loại ở `T04` (`bwd_flag_psh` + 6 cột `*_bulk_*`).
  - **2** cột chỉ có ở LYCOS (`bwd_pkt_hdr_len_min`, `bwd_non_empty_pkt_cnt` — không có cột đối xứng tương ứng ở CIC-IDS2017).

## Đối chiếu 4 cặp cột trùng của CIC-IDS2017 (đo trên 2,519,941 dòng — đã kiểm tra lại theo [B](b))

| Cặp cột thật | Tên ghi trong ticket | `max_abs_diff` | Số dòng khác nhau (%) | Số dòng lệch `> 1e-5` | `is_duplicate` |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Average Packet Size` vs `Packet Length Mean` | `Average Packet Size = Packet Length Mean` | `1228` | 2,191,178 (86.9535%) | 2,191,178 | `False` |
| `Avg Fwd Segment Size` vs `Fwd Packet Length Mean` | `Fwd Packet Length Mean = Fwd Segment Size Avg` | `1.81899e-12` | 54,142 (2.1485%) | 0 | `True` |
| `Avg Bwd Segment Size` vs `Bwd Packet Length Mean` | `Bwd Packet Length Mean = Bwd Segment Size Avg` | `1e-06` | 37,766 (1.4987%) | 0 | `True` |
| `Fwd Header Length.1` vs `Fwd Header Length` | `Fwd Header Length = Fwd Header Length.1` | `0` | 0 (0.0%) | 0 | `True` |

## Đối chiếu 5 tên cột LYCOS trong báo cáo với tên cột thật (F2)

| Tên trong báo cáo | Tồn tại trong LYCOS? | Tên cột thật LYCOS | Ghi chú |
| :--- | :--- | :--- | :--- |
| `sbytes` | `False` | `fwd_pkt_len_tot` | UNSW-NB15 naming, not present in LYCOS-IDS2017 |
| `sintpkt` | `False` | `fwd_iat_mean` | UNSW-NB15 naming, not present in LYCOS-IDS2017 |
| `smeansz` | `False` | `fwd_pkt_len_mean` | UNSW-NB15 naming, not present in LYCOS-IDS2017 |
| `fwd_header_len` | `False` | `fwd_pkt_hdr_len_tot` | Shortened name, actual LycoSTand column is fwd_pkt_hdr_len_tot |
| `flow_iat_mean` | `False` | `iat_mean` | Prefixed name, actual LycoSTand column is iat_mean |

## Thống kê cờ lỗi và số đặc trưng lỗi (F7)
- Tổng số đặc trưng CIC lỗi có bằng chứng thực nghiệm trực tiếp: **26** đặc trưng hoạt động (`T05`) + **7** đặc trưng CIC phương sai 0 đã loại ở `T04` (nhưng đối ứng LYCOS khác 0) = **33** đặc trưng lỗi (chênh `-1` so với con số `34` trong báo cáo; danh sách đủ 34 cột từ toàn văn bài Rosay et al. 2022 hiện `[chưa xác minh]` do Anubis PoW trên HAL).

| Loại cờ lỗi (`error_flags`) | Số cột | Tiêu chí định nghĩa |
| :--- | ---: | :--- |
| `dtype_mismatch` | 14 | Numeric dtype differs between mapped CIC and LYCOS columns (e.g. int64 vs float64). |
| `negative_value_bug` | 11 | Physically non-negative CIC feature contains negative values (<0) on kept 6-class rows (excluding Init_Win -1 sentinel). |
| `unmapped_cic_zero_var` | 7 | Active LYCOS feature whose CIC counterpart had zero variance in CICFlowMeter and was dropped in T04. |
| `subflow_equals_total` | 4 | CIC Subflow feature equals Total flow count/bytes on >=99.99% of kept rows (broken subflow aggregation). |
| `duplicate_column` | 3 | Confirmed duplicate column in CIC-IDS2017 (is_duplicate=True; 0 rows with abs_diff > 1e-5). |
| `off_by_one_pkt_len` | 3 | CIC Packet Length statistics exhibit off-by-one phantom packet bug (N+1 denominator). |
| `flag_misassignment` | 2 | CIC TCP flag feature empirically identical (max_abs_diff == 0.0 on all 2,519,941 rows) to a different TCP flag. |
| `unmapped_lycos_only` | 2 | LYCOS-only feature with no counterpart in CIC-IDS2017. |
| `unmapped_lycos_zero_var` | 2 | Active CIC feature whose LYCOS counterpart had zero variance and was dropped in T04. |
| `N_vs_N+1` | 1 | CIC Average Packet Size (TotalBytes/N) diverges from Packet Length Mean (TotalBytes/(N+1)) on 86.95% of rows (max_abs_diff=1228.0); NOT a duplicate (is_duplicate=False). |
| `name_case_pdf_mismatch` | 1 | LYCOS CSV column name casing differs from LycoSTand_features.pdf (flag_SYN vs flag_syn). |
| `truncation_bug` | 1 | CIC feature is integer-truncated (0 non-integer rows) while LYCOS counterpart is continuous float. |

## Các DISCREPANCY phát hiện và kết quả chốt ở T07
- **DISCREPANCY-T07-LYCOS-NAMES** (chốt theo `(a)`): Báo cáo/ticket: 5 tên cột LYCOS trong báo cáo: sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean | Thực đo: 0/5 tên cột tồn tại trong LYCOS-IDS2017 (tên thật: fwd_pkt_len_tot, fwd_iat_mean, fwd_pkt_len_mean, fwd_pkt_hdr_len_tot, iat_mean; thêm lưu ý CSV dùng flag_SYN viết hoa khác flag_syn trong PDF)
- **DISCREPANCY-T07-DUPLICATE-PAIRS** (chốt theo `(b)`): Báo cáo/ticket: Average Packet Size = Packet Length Mean; Fwd Segment Size Avg; Bwd Segment Size Avg; Fwd Header Length = Fwd Header Length.1 | Thực đo: Average Packet Size != Packet Length Mean trên 2,191,178 dòng (86.9535%, max_abs_diff=1228, gt_1e5=2,191,178) -> KHÔNG trùng (đã sửa is_duplicate=False, bug_type=N_vs_N+1); 3 cột còn lại đều trùng thực sự (0 dòng lệch >1e-5): Avg Fwd Segment Size (max_diff=1.819e-12), Avg Bwd Segment Size (max_diff=1.000e-06), Fwd Header Length.1 (max_diff=0.0, neq=0).
- **DISCREPANCY-T07-BUGGY-COUNT-34** (chốt theo `(a)`): Báo cáo/ticket: 34 đặc trưng tính sai | Thực đo: 33 đặc trưng CIC lỗi có bằng chứng thực nghiệm trực tiếp (26 cột hoạt động T05 + 7 cột phương sai 0 ở T04 có đối ứng LYCOS khác 0); chênh -1 so với 34 và danh sách gốc đầy đủ trong toàn văn PDF Rosay et al. (2022) giữ [chưa xác minh]
- **Chốt xử lý**: DISCREPANCY-T07-LYCOS-NAMES và DISCREPANCY-T07-BUGGY-COUNT-34 đã chốt theo (a), đánh dấu [chưa xác minh] chờ SHOR-23; DISCREPANCY-T07-DUPLICATE-PAIRS đã chốt theo (b), kết quả kiểm tra lại ghi tại discrepancies_t07.json (0a60e4b6)

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **2217.89 MiB**
- Dung lượng `data/processed/t07_aux/`: **0.017 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.442 GB**, tổng = **5.864 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.23 GB** (`>= 20 GB`: `True`)
