# Báo cáo chia dữ liệu theo thời gian và kiểm tra rò rỉ — T08 (`SHOR-9`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T09:48:57+07:00`
- **Quy ước chia tập**:
  - **Split chính**: Intra-class Chronological Split **80/20** (sắp xếp tăng dần ổn định theo `(timestamp_epoch_us, row_id)` từng lớp trong 6 nhóm sạch sau T06, `cut = floor(0.8 * n_class)`).
  - **Split đối chứng**: 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` lưu cùng bảng chỉ mục (`cv5_fold ∈ 0..4`, chỉ dùng đối chứng).
- **Chiến lược lưu trữ (không nhân bản ma trận)**: chỉ lưu bảng chỉ mục tại `data/processed/t08_split/` (tổng chỉ **26.93 MiB**), không chạm `t05_aux/`, `t06_aux/`, `t07_aux/`.
  - CIC-IDS2017: `data/processed/t08_split/cic_split_indices.parquet` (`sha256=388253a4a106`, train=2,015,950, test=503,991).
  - LYCOS-IDS2017: `data/processed/t08_split/lycos_split_indices.parquet` (`sha256=78796bde896d`, train=1,469,987, test=367,500).

## Kiểm tra chống rò rỉ (Leakage Audit)
- **Trùng `row_id` giữa train và test**: CIC = **0**, LYCOS = **0** (PASS).
- **Trùng cặp `(file_idx, file_row_idx)`**: CIC = **0**, LYCOS = **0** (PASS).
- **`max(Timestamp train) <= min(Timestamp test)` trên mọi lớp (6/6)**: CIC = **`True`**, LYCOS = **`True`** (PASS).
- **Cảnh báo lớp thiểu số ở tập test**:
  - **CIC-IDS2017**: `Bot` = **392** mẫu test, `Web Attack` = **436** mẫu test, `Brute Force` = **2,767** mẫu test.
  - **LYCOS-IDS2017**: `Bot` = **147** mẫu test (nhỏ nhất — cần lưu ý phương sai ở các ticket đánh giá), `Web Attack` = **407** mẫu test, `Brute Force` = **1,393** mẫu test.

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

## Ghi chú về trùng mốc thời gian biên (`boundary_tie`)
- Trên **CIC-IDS2017**, `Timestamp` có độ phân giải **1 phút** (T3–T6) và 1 giây (T2), nên tại đúng phút cắt 80/20 có thể xuất hiện các luồng cùng phút ở cả cuối tập train và đầu tập test (`max(Timestamp train) == min(Timestamp test)`, vẫn thỏa `max <= min` nhưng không nghiêm ngặt `<`).
- Trên **LYCOS-IDS2017**, `timestamp` có độ phân giải **1 microsecond**, nên kiểm tra `strict_lt` cho biết mức tách thời gian gần như nghiêm ngặt tuyệt đối.
- **CHECKPOINT duyệt split**: Dừng ở trạng thái `In Progress` để người dùng xác nhận giữ nguyên split `floor(0.8 * n)` hiện tại hay yêu cầu điều chỉnh biên phút trùng trên CIC trước khi chuyển `SHOR-9` sang `Done`.

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **1229.92 MiB**
- Dung lượng `data/processed/t08_split/`: **26.93 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.468 GB**, tổng = **5.89 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.202 GB** (`>= 20 GB`: `True`)
