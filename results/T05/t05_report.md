# Báo cáo tách định danh và lưu bảng phụ Timestamp — T05 (`SHOR-6`)

- **Thời điểm chạy**: `2026-12-12T09:22:22+07:00`
- **Chiến lược lưu trữ (không nhân bản ma trận đặc trưng)**:
  - Đọc trực tiếp các cột đặc trưng `X` từ `data/processed/t04_no_zero_var/` qua PyArrow column projection theo `results/T05/feature_schema.json` và hàm bảo vệ `assert_no_identifiers()`.
  - Lưu bảng phụ nhẹ chứa `row_id`, `file_idx`, `source_file`, `file_row_idx`, `timestamp_raw`, `timestamp_epoch_us`, `label_raw` tại `data/processed/t05_aux/` (tổng chỉ **32.87 MiB**).

## Tóm tắt tách cột

| Bộ dữ liệu | Cột nguồn (T04) | Cột định danh & Timestamp bị tách (6) | Cột nhãn (1) | Số đặc trưng `X` đưa vào mô hình | Bảng phụ Timestamp |
| :--- | ---: | :--- | :--- | ---: | :--- |
| CIC-IDS2017 | 77 | `Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp` | `Label` | **70** | `data/processed/t05_aux/cic_timestamp_aux.parquet` (`1782f24e8568`) |
| LYCOS-IDS2017 | 80 | `flow_id, src_addr, src_port, dst_addr, dst_port, timestamp` | `label` | **73** | `data/processed/t05_aux/lycos_timestamp_aux.parquet` (`8595d2a25797`) |

## Kiểm tra chuẩn hóa Timestamp (phục vụ sắp xếp thời gian T08)

### CIC-IDS2017 (quy đổi 12h ADT → 24h UTC: giờ `1..5` cộng `+12h`, `ADT → UTC` cộng `+3h`)

| File | Số dòng | Min (UTC) | Max (UTC) | Dòng chiều cộng `+12h` |
| :--- | ---: | :--- | :--- | ---: |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.parquet` | 225,711 | `2017-07-07 18:30:00` | `2017-07-07 20:02:00` | 225,711 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.parquet` | 286,096 | `2017-07-07 16:00:00` | `2017-07-07 18:29:00` | 286,096 |
| `Friday-WorkingHours-Morning.pcap_ISCX.parquet` | 190,911 | `2017-07-07 11:59:00` | `2017-07-07 15:59:00` | 0 |
| `Monday-WorkingHours.pcap_ISCX.parquet` | 529,481 | `2017-07-03 11:55:58` | `2017-07-03 20:01:34` | 222,656 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.parquet` | 288,395 | `2017-07-06 16:00:00` | `2017-07-06 20:04:00` | 288,395 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.parquet` | 170,231 | `2017-07-06 11:59:00` | `2017-07-06 15:59:00` | 0 |
| `Tuesday-WorkingHours.pcap_ISCX.parquet` | 445,645 | `2017-07-04 11:53:00` | `2017-07-04 20:00:00` | 220,641 |
| `Wednesday-workingHours.pcap_ISCX.parquet` | 691,406 | `2017-07-05 11:42:00` | `2017-07-05 20:10:00` | 227,159 |

### LYCOS-IDS2017 (Unix epoch microseconds gốc)

| File | Số dòng | Min (UTC) | Max (UTC) |
| :--- | ---: | :--- | :--- |
| `Friday-WorkingHours.pcap_lycos.parquet` | 542,962 | `2017-07-07 11:59:50.315195` | `2017-07-07 20:02:39.567285` |
| `Monday-WorkingHours.pcap_lycos.parquet` | 367,181 | `2017-07-03 11:56:37.567312` | `2017-07-03 20:01:34.164007` |
| `Thursday-WorkingHours.pcap_lycos.parquet` | 112,481 | `2017-07-06 11:59:00.490140` | `2017-07-06 14:59:58.708313` |
| `Tuesday-WorkingHours.pcap_lycos.parquet` | 319,637 | `2017-07-04 11:53:44.398274` | `2017-07-04 20:00:30.041663` |
| `Wednesday-WorkingHours.pcap_lycos.parquet` | 495,237 | `2017-07-05 11:42:42.084372` | `2017-07-05 20:07:59.170242` |

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **659.03 MiB**
- Dung lượng bảng phụ `data/processed/t05_aux/`: **32.87 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.416 GB**, tổng = **5.838 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.257 GB** (`>= 20 GB`: `True`)
