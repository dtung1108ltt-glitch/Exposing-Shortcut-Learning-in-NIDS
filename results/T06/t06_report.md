# Báo cáo đồng bộ nhãn 6 nhóm và loại Infiltration — T06 (`SHOR-7`)

- **Thời điểm chạy**: `2026-12-12T09:29:02+07:00`
- **Chiến lược lưu trữ**: Không nhân bản ma trận đặc trưng và không ghi đè `data/processed/t05_aux/`; lưu bảng phụ nhãn mới tại `data/processed/t06_aux/` (chỉ **26.72 MiB**).
  - CIC-IDS2017: `data/processed/t06_aux/cic_labels_aux.parquet` (`sha256=8763ef359973`, `2,827,876` dòng gốc → **2,519,941** dòng giữ lại, loại `307,935` dòng).
  - LYCOS-IDS2017: `data/processed/t06_aux/lycos_labels_aux.parquet` (`sha256=1fb4fc2cb326`, `1,837,498` dòng gốc → **1,837,487** dòng giữ lại, loại `11` dòng).

## Quyết định ranh giới Thứ Năm
- Áp dụng đồng nhất ngưỡng cắt của LYCOS (`labelling.py` dòng 345): **`timestamp_epoch_us >= 1499353200000000`** (`2017-07-06 15:00:00 UTC` = `12:00:00 ADT`).
- **CIC-IDS2017**:
  - Loại toàn bộ file `Thursday-WorkingHours-Afternoon-Infilteration` (`16:00–20:04 UTC`): **288,395** dòng (gồm toàn bộ **36** dòng `Infiltration` + `288,359` dòng `BENIGN`).
  - Loại thêm khung `15:00–15:59 UTC` trong `Thursday-WorkingHours-Morning-WebAttacks`: **19,529** dòng (`100% BENIGN`, `0` dòng tấn công bị mất; bảo toàn 100% cả `2,180` dòng `Web Attack` diễn ra trước `15:00 UTC`).
  - Tổng bị loại do ranh giới Thứ Năm (bao gồm `Infiltration`): **307,924** dòng.
- **LYCOS-IDS2017**:
  - Đã kết thúc Thứ Năm tại `14:59:58 UTC` (do `labelling.py` đã loại `249,046` dòng `>= 15:00:00 UTC` ở T02) → loại thêm **0** dòng ở T06; `Infiltration` = **0** dòng.

## Cảnh báo DISCREPANCY — `Heartbleed`
- Phát hiện lớp **`Heartbleed`** (`11` mẫu ở CIC-IDS2017, `11` mẫu ở LYCOS-IDS2017) tồn tại trong dữ liệu thực tế nhưng **không thuộc 6 nhóm đích** (`Benign`, `DoS/DDoS`, `PortScan`, `Brute Force`, `Web Attack`, `Bot`) và **không được nêu tên trong danh sách loại bỏ** của mô tả ticket/báo cáo (chỉ nêu `Infiltration` và chiều Thứ Năm).
- Trong lần chạy hiện tại, `Heartbleed` đang được đánh dấu `DROP_HEARTBLEED_DISCREPANCY` (`11` mẫu CIC + `11` mẫu LYCOS) để đảm bảo đúng 6 nhóm sạch, và **dừng chờ người dùng quyết định theo mục [B]** (`(a)` giữ loại bỏ và ghi chú sửa báo cáo ở `SHOR-23` hay `(b)` gộp/kiểm tra lại theo cách khác).

## Phân bố nhãn SAU đồng bộ (6 nhóm đích)

### CIC-IDS2017 (Tổng giữ lại: 2,519,941 / 2,827,876)

| Nhóm nhãn (6 lớp) | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
| `Benign` | 1,963,432 | 77.9158% |
| `DoS/DDoS` | 379,737 | 15.0693% |
| `PortScan` | 158,804 | 6.3019% |
| `Brute Force` | 13,832 | 0.5489% |
| `Web Attack` | 2,180 | 0.0865% |
| `Bot` | 1,956 | 0.0776% |

### LYCOS-IDS2017 (Tổng giữ lại: 1,837,487 / 1,837,498)

| Nhóm nhãn (6 lớp) | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
| `Benign` | 1,395,675 | 75.9556% |
| `DoS/DDoS` | 271,976 | 14.8015% |
| `PortScan` | 160,106 | 8.7133% |
| `Brute Force` | 6,962 | 0.3789% |
| `Web Attack` | 2,033 | 0.1106% |
| `Bot` | 735 | 0.0400% |

## Phân bố nhãn TRƯỚC đồng bộ (từ T05/T03 sạch)

### CIC-IDS2017 (Tổng trước: 2,827,876)

| Nhãn gốc | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
| `BENIGN` | 2,271,320 | 80.3189% |
| `DoS Hulk` | 230,124 | 8.1377% |
| `PortScan` | 158,804 | 5.6157% |
| `DDoS` | 128,025 | 4.5272% |
| `DoS GoldenEye` | 10,293 | 0.3640% |
| `FTP-Patator` | 7,935 | 0.2806% |
| `SSH-Patator` | 5,897 | 0.2085% |
| `DoS slowloris` | 5,796 | 0.2050% |
| `DoS Slowhttptest` | 5,499 | 0.1945% |
| `Bot` | 1,956 | 0.0692% |
| `Web Attack  Brute Force` | 1,507 | 0.0533% |
| `Web Attack  XSS` | 652 | 0.0231% |
| `Infiltration` | 36 | 0.0013% |
| `Web Attack  Sql Injection` | 21 | 0.0007% |
| `Heartbleed` | 11 | 0.0004% |

### LYCOS-IDS2017 (Tổng trước: 1,837,498)

| Nhãn gốc | Số mẫu | Tỷ lệ |
| :--- | ---: | ---: |
| `benign` | 1,395,675 | 75.9552% |
| `portscan` | 160,106 | 8.7133% |
| `dos_hulk` | 158,988 | 8.6524% |
| `ddos` | 95,683 | 5.2072% |
| `dos_goldeneye` | 6,765 | 0.3682% |
| `dos_slowloris` | 5,674 | 0.3088% |
| `dos_slowhttptest` | 4,866 | 0.2648% |
| `ftp_patator` | 4,003 | 0.2179% |
| `ssh_patator` | 2,959 | 0.1610% |
| `webattack_bruteforce` | 1,360 | 0.0740% |
| `bot` | 735 | 0.0400% |
| `webattack_xss` | 661 | 0.0360% |
| `webattack_sql_injection` | 12 | 0.0007% |
| `heartbleed` | 11 | 0.0006% |

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **1025.25 MiB**
- Dung lượng bảng phụ `data/processed/t06_aux/`: **26.72 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.442 GB**, tổng = **5.864 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.23 GB** (`>= 20 GB`: `True`)
