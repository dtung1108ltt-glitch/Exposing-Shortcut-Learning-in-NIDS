# Báo cáo chia dữ liệu theo thời gian và kiểm tra rò rỉ — T08 (`SHOR-9`)

- **Thời điểm chạy**: `2026-12-12T09:55:34+07:00`
- **Quy ước chia tập (đã chốt CHECKPOINT)**:
  - **Split chính**: Intra-class Chronological Split **80/20** (sắp xếp tăng dần ổn định theo `(timestamp_epoch_us, row_id)` từng lớp trong 6 nhóm sạch sau T06, `cut = floor(0.8 * n_class)`).
  - **Split đối chứng**: 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` lưu cùng bảng chỉ mục (`cv5_fold ∈ 0..4`, chỉ dùng đối chứng).
- **Chiến lược lưu trữ (không nhân bản ma trận)**: chỉ lưu bảng chỉ mục tại `data/processed/t08_split/` (tổng chỉ **27.31 MiB**), không chạm `t05_aux/`, `t06_aux/`, `t07_aux/`.
  - CIC-IDS2017: `data/processed/t08_split/cic_split_indices.parquet` (`sha256=388253a4a106`, train=2,015,950, test=503,991).
  - LYCOS-IDS2017: `data/processed/t08_split/lycos_split_indices.parquet` (`sha256=78796bde896d`, train=1,469,987, test=367,500).
  - Danh sách chỉ mục các luồng cùng phút biên (`boundary_tie`): `data/processed/t08_split/boundary_tie_rows.parquet` (`sha256=61d3a2ad814b84af2a57eba7a6aedab1902d5e794c88c7edb6c127621f191bcf`, rút gọn `61d3a2ad`, tổng **52,018** dòng = 35,110 train + 16,908 test trên CIC; 0 dòng trên LYCOS; kích thước 390.55 KiB).

## Kiểm tra chống rò rỉ (Leakage Audit)
- **Trùng `row_id` giữa train và test**: CIC = **0**, LYCOS = **0** (PASS).
- **Trùng cặp `(file_idx, file_row_idx)`**: CIC = **0**, LYCOS = **0** (PASS).
- **`max(Timestamp train) <= min(Timestamp test)` trên mọi lớp (6/6)**: CIC = **`True`**, LYCOS = **`True`** (PASS).
- **Cảnh báo lớp thiểu số ở tập test & đề xuất đánh giá**:
  - **CIC-IDS2017**: `Bot` = **392** mẫu test, `Web Attack` = **436** mẫu test, `Brute Force` = **2,767** mẫu test.
  - **LYCOS-IDS2017**: `Bot` = **147** mẫu test, `Web Attack` = **407** mẫu test, `Brute Force` = **1,393** mẫu test.
  - **Rủi ro lớp thiểu số (`LYCOS Bot = 147` mẫu test)**: Lớp `Bot` trên LYCOS chỉ còn **147** mẫu ở tập test nên ước lượng điểm F1 dễ có phương sai lớn; **đề xuất ở T10 (`SHOR-11`) và các ticket đánh giá báo cáo confidence interval (khoảng tin cậy 95% bằng bootstrap) cho F1 lớp `Bot` thay vì chỉ báo cáo ước lượng điểm**.

## Bảng chi tiết Intra-class Chronological 80/20 — CIC-IDS2017 (2,519,941 dòng)

| Lớp | Tổng | Train (80%) | Test (20%) | `max(Timestamp train)` (UTC) | `min(Timestamp test)` (UTC) | Khoảng cách | `max<=min` | Trùng biên (train/test) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: |
| `Benign` | 1,963,432 | 1,570,745 | **392,687** | `2017-07-07 12:31:00` | `2017-07-07 12:31:00` | 0.0s | `True` | 366 / 798 |
| `DoS/DDoS` | 379,737 | 303,789 | **75,948** | `2017-07-07 19:04:00` | `2017-07-07 19:04:00` | 0.0s | `True` | 1,036 / 5,328 |
| `PortScan` | 158,804 | 127,043 | **31,761** | `2017-07-07 17:55:00` | `2017-07-07 17:55:00` | 0.0s | `True` | 33,639 / 10,729 |
| `Brute Force` | 13,832 | 11,065 | **2,767** | `2017-07-04 17:41:00` | `2017-07-04 17:41:00` | 0.0s | `True` | 66 / 24 |
| `Web Attack` | 2,180 | 1,744 | **436** | `2017-07-06 13:23:00` | `2017-07-06 13:23:00` | 0.0s | `True` | 3 / 29 |
| `Bot` | 1,956 | 1,564 | **392** | `2017-07-07 14:25:00` | `2017-07-07 14:26:00` | 60.0s | `True` | 0 / 0 |

## Bảng chi tiết Intra-class Chronological 80/20 — LYCOS-IDS2017 (1,837,487 dòng)

| Lớp | Tổng | Train (80%) | Test (20%) | `max(Timestamp train)` (UTC) | `min(Timestamp test)` (UTC) | Khoảng cách | `max<=min` | Trùng biên (train/test) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- | ---: |
| `Benign` | 1,395,675 | 1,116,540 | **279,135** | `2017-07-07 12:16:11.659239` | `2017-07-07 12:16:11.659401` | 0.0s | `True` | 0 / 0 |
| `DoS/DDoS` | 271,976 | 217,580 | **54,396** | `2017-07-07 19:05:09.496326` | `2017-07-07 19:05:09.496378` | 0.0s | `True` | 0 / 0 |
| `PortScan` | 160,106 | 128,084 | **32,022** | `2017-07-07 17:55:45.857471` | `2017-07-07 17:55:45.857494` | 0.0s | `True` | 0 / 0 |
| `Brute Force` | 6,962 | 5,569 | **1,393** | `2017-07-04 17:41:30.969307` | `2017-07-04 17:41:31.019980` | 0.1s | `True` | 0 / 0 |
| `Web Attack` | 2,033 | 1,626 | **407** | `2017-07-06 13:23:41.069175` | `2017-07-06 13:23:42.332404` | 1.3s | `True` | 0 / 0 |
| `Bot` | 735 | 588 | **147** | `2017-07-07 13:48:40.743877` | `2017-07-07 13:48:41.034662` | 0.3s | `True` | 0 / 0 |

## Ghi chú về trùng mốc thời gian biên (`boundary_tie`) và chốt CHECKPOINT
- CIC có boundary_tie do Timestamp độ phân giải 1 phút; đã thỏa max(train) <= min(test) nhưng không strict <; sẽ báo cáo sensitivity check ở T10/T11 (loại luồng cùng phút biên) để đánh giá ảnh hưởng rò rỉ tinh vi
- Danh sách `row_id` các luồng cùng phút biên đã được lưu chỉ mục (không nhân bản ma trận) tại `data/processed/t08_split/boundary_tie_rows.parquet` (`sha256=61d3a2ad814b84af2a57eba7a6aedab1902d5e794c88c7edb6c127621f191bcf`, `52,018` dòng trên CIC, `0` dòng trên LYCOS) để các bước sensitivity check sau dùng trực tiếp, không tính lại.
- Trên **LYCOS-IDS2017**, `timestamp` có độ phân giải **1 microsecond**, tách nghiêm ngặt `max(train) < min(test)` trên cả 6/6 lớp (`0` dòng trùng biên).
- **Quyết định CHECKPOINT**: Người dùng đã duyệt giữ nguyên phân chia `floor(0.8 * n_class)` cho cả hai bộ dữ liệu, chấp nhận `LYCOS Bot = 147` mẫu test và `boundary_tie` trên CIC thỏa `max(train) <= min(test)`.

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **1221.59 MiB**
- Dung lượng `data/processed/t08_split/`: **27.31 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.469 GB**, tổng = **5.891 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.2 GB** (`>= 20 GB`: `True`)
