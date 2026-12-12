# Báo cáo từ điển ánh xạ đặc trưng 1-1 và gắn cờ lỗi — T07 (`SHOR-8`)

- **Thời điểm chạy**: `2026-12-12T09:39:13+07:00`
- **Phạm vi dữ liệu**: Chỉ chạy trên tập **6 lớp sạch sau T06** (`CIC=2,519,941` dòng, `LYCOS=1,837,487` dòng; xác nhận **0 mẫu Heartbleed** lọt vào input).
- **Chiến lược lưu trữ**: Không nhân bản ma trận, không ghi đè `t05_aux/` hay `t06_aux/`; lưu bảng phụ tại `data/processed/t07_aux/` (chỉ **0.017 MiB**).

## Tổng kết từ điển ánh xạ 1-1 (`results/T07/mapping.csv`)
- Tổng số đặc trưng hoạt động (`T05`): **CIC-IDS2017 = 70**, **LYCOS-IDS2017 = 73**.
- **Số cặp ánh xạ 1-1 thành công**: **64** cặp (`CIC ↔ LYCOS`).
- **Các cột không ánh xạ 1-1 (đều giữ lại và gắn cờ tường minh, không tự động bỏ)**:
  - **4** cột trùng/bản sao phía CIC (`Average Packet Size`, `Avg Fwd Segment Size`, `Avg Bwd Segment Size`, `Fwd Header Length.1`).
  - **2** cột phía CIC không có đối ứng hoạt động vì đối ứng ở LYCOS có phương sai 0 và đã bị loại ở `T04` (`Fwd URG Flags` ↔ `fwd_flag_urg`; `URG Flag Count` ↔ `flag_urg`).
  - **7** cột phía LYCOS không có đối ứng hoạt động vì đối ứng ở CIC có phương sai 0 (lỗi CICFlowMeter) và đã bị loại ở `T04` (`bwd_flag_psh` + 6 cột `*_bulk_*`).
  - **2** cột chỉ có ở LYCOS (`bwd_pkt_hdr_len_min`, `bwd_non_empty_pkt_cnt` — không có cột đối xứng tương ứng ở CIC-IDS2017).

## Đối chiếu 4 cặp cột trùng của CIC-IDS2017 (đo trên 2,519,941 dòng)

| Cặp cột thật | Tên ghi trong ticket | `max_abs_diff` | Số dòng khác nhau (%) |
| :--- | :--- | ---: | ---: |
| `Average Packet Size` vs `Packet Length Mean` | `Average Packet Size = Packet Length Mean` | `1228` | 2,191,178 (86.9535%) |
| `Avg Fwd Segment Size` vs `Fwd Packet Length Mean` | `Fwd Packet Length Mean = Fwd Segment Size Avg` | `1.81899e-12` | 54,142 (2.1485%) |
| `Avg Bwd Segment Size` vs `Bwd Packet Length Mean` | `Bwd Packet Length Mean = Bwd Segment Size Avg` | `1e-06` | 37,766 (1.4987%) |
| `Fwd Header Length.1` vs `Fwd Header Length` | `Fwd Header Length = Fwd Header Length.1` | `0` | 0 (0.0%) |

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
| `duplicate_column` | 4 | Redundant duplicate/alias column in CIC-IDS2017 (is_duplicate=True). |
| `off_by_one_pkt_len` | 4 | CIC Packet Length statistics exhibit off-by-one phantom packet bug (Average Packet Size != Packet Length Mean on 86.95% of rows). |
| `subflow_equals_total` | 4 | CIC Subflow feature equals Total flow count/bytes on >=99.99% of kept rows (broken subflow aggregation). |
| `flag_misassignment` | 2 | CIC TCP flag feature empirically identical (max_abs_diff == 0.0 on all 2,519,941 rows) to a different TCP flag. |
| `unmapped_lycos_only` | 2 | LYCOS-only feature with no counterpart in CIC-IDS2017. |
| `unmapped_lycos_zero_var` | 2 | Active CIC feature whose LYCOS counterpart had zero variance and was dropped in T04. |
| `name_case_pdf_mismatch` | 1 | LYCOS CSV column name casing differs from LycoSTand_features.pdf (flag_SYN vs flag_syn). |
| `truncation_bug` | 1 | CIC feature is integer-truncated (0 non-integer rows) while LYCOS counterpart is continuous float. |

## Các DISCREPANCY phát hiện ở T07 (dừng chờ duyệt theo mục [B])
- **DISCREPANCY-T07-LYCOS-NAMES**: Báo cáo/ticket: 5 tên cột LYCOS trong báo cáo: sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean | Thực đo: 0/5 tên cột tồn tại trong LYCOS-IDS2017 (tên thật: fwd_pkt_len_tot, fwd_iat_mean, fwd_pkt_len_mean, fwd_pkt_hdr_len_tot, iat_mean; thêm lưu ý CSV dùng flag_SYN viết hoa khác flag_syn trong PDF)
- **DISCREPANCY-T07-DUPLICATE-PAIRS**: Báo cáo/ticket: Average Packet Size = Packet Length Mean; Fwd Segment Size Avg; Bwd Segment Size Avg | Thực đo: Average Packet Size != Packet Length Mean trên 2,191,178 dòng (86.9535%, max_abs_diff=1228) do lỗi N vs N+1; tên cột thật là Avg Fwd Segment Size và Avg Bwd Segment Size
- **DISCREPANCY-T07-BUGGY-COUNT-34**: Báo cáo/ticket: 34 đặc trưng tính sai | Thực đo: 33 đặc trưng CIC lỗi có bằng chứng thực nghiệm trực tiếp (26 cột hoạt động T05 + 7 cột phương sai 0 ở T04 có đối ứng LYCOS khác 0); chênh -1 so với 34 và danh sách gốc đầy đủ trong toàn văn PDF Rosay et al. (2022) giữ [chưa xác minh]

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **2240.72 MiB**
- Dung lượng `data/processed/t07_aux/`: **0.017 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.442 GB**, tổng = **5.864 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.23 GB** (`>= 20 GB`: `True`)
