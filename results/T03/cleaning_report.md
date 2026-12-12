# Báo cáo làm sạch dữ liệu thô — T03 (`SHOR-4`)

- **Thời điểm chạy**: `2026-12-12T09:05:21+07:00`
- **Xác minh AC2 (mốc > 280.000 mẫu rỗng ở CIC-IDS2017)**:
  - Số dòng rỗng hoàn toàn (`all-NaN`) thực đo ở CIC-IDS2017 = **288,602** (toàn bộ nằm trong `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.parquet`).
  - Đối chiếu mốc báo cáo (`> 280.000`): **KHỚP (PASS — không có DISCREPANCY)**.

## Bảng tổng hợp theo từng bước làm sạch

| Bộ dữ liệu | Bước | Số dòng trước | Số dòng loại | Số dòng sau | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | :--- |
| CIC-IDS2017 | 1. `strip_columns` | 3,119,345 | 0 | 3,119,345 | renamed_cols=70/85 |
| CIC-IDS2017 | 2. `drop_all_empty_rows` | 3,119,345 | 288,602 | 2,830,743 | all columns NaN |
| CIC-IDS2017 | 3. `drop_nan_rows` | 2,830,743 | 1,358 | 2,829,385 | overlap_with_inf=1358 |
| CIC-IDS2017 | 4. `drop_infinity_rows` | 2,829,385 | 1,509 | 2,827,876 | total_inf_before_nan_drop=2867 |
| LYCOS-IDS2017 | 1. `strip_columns` | 1,837,498 | 0 | 1,837,498 | renamed_cols=0/83 |
| LYCOS-IDS2017 | 2. `drop_all_empty_rows` | 1,837,498 | 0 | 1,837,498 | all columns NaN |
| LYCOS-IDS2017 | 3. `drop_nan_rows` | 1,837,498 | 0 | 1,837,498 | overlap_with_inf=0 |
| LYCOS-IDS2017 | 4. `drop_infinity_rows` | 1,837,498 | 0 | 1,837,498 | total_inf_before_nan_drop=0 |

## Chi tiết từng file — CIC-IDS2017 (85 cột sau strip)

| File | Dòng gốc | Rỗng hoàn toàn | Loại NaN | Loại Infinity | Dòng sạch | SHA-256 Parquet sạch (12) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.parquet` | 225,745 | 0 | 4 | 30 | 225,711 | `67b4f6f5afc1` |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.parquet` | 286,467 | 0 | 15 | 356 | 286,096 | `cd03c0a1ef35` |
| `Friday-WorkingHours-Morning.pcap_ISCX.parquet` | 191,033 | 0 | 28 | 94 | 190,911 | `79846fb4a64d` |
| `Monday-WorkingHours.pcap_ISCX.parquet` | 529,918 | 0 | 64 | 373 | 529,481 | `c067025c2019` |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.parquet` | 288,602 | 0 | 18 | 189 | 288,395 | `d9dd8a62b979` |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.parquet` | 458,968 | 288,602 | 20 | 115 | 170,231 | `f55901a968fb` |
| `Tuesday-WorkingHours.pcap_ISCX.parquet` | 445,909 | 0 | 201 | 63 | 445,645 | `ea8a70abea17` |
| `Wednesday-workingHours.pcap_ISCX.parquet` | 692,703 | 0 | 1,008 | 289 | 691,406 | `599801510414` |

- Cột có `NaN` (sau bước loại dòng rỗng): `{"Flow Bytes/s": 1358}`
- Cột có `±Infinity` (trước bước loại NaN): `{"Flow Packets/s": 2867, "Flow Bytes/s": 1509}`
- Cột số dạng `object/string` đã ép về `float64` (giữ `±inf`): `{}`

## Chi tiết từng file — LYCOS-IDS2017 (83 cột sau strip)

| File | Dòng gốc | Rỗng hoàn toàn | Loại NaN | Loại Infinity | Dòng sạch | SHA-256 Parquet sạch (12) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Friday-WorkingHours.pcap_lycos.parquet` | 542,962 | 0 | 0 | 0 | 542,962 | `0c63dd72d139` |
| `Monday-WorkingHours.pcap_lycos.parquet` | 367,181 | 0 | 0 | 0 | 367,181 | `3d1432567c92` |
| `Thursday-WorkingHours.pcap_lycos.parquet` | 112,481 | 0 | 0 | 0 | 112,481 | `a94307bdfac9` |
| `Tuesday-WorkingHours.pcap_lycos.parquet` | 319,637 | 0 | 0 | 0 | 319,637 | `cf224648e30f` |
| `Wednesday-WorkingHours.pcap_lycos.parquet` | 495,237 | 0 | 0 | 0 | 495,237 | `c81a847ed8c3` |

- Cột có `NaN` (sau bước loại dòng rỗng): `{}`
- Cột có `±Infinity`: `{}`

## Tài nguyên & ngân sách đĩa
- RAM đỉnh quá trình (`PeakWorkingSetSize`): **2859.14 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **1.865 GB**, tổng = **5.287 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.811 GB** (`>= 20 GB`: `True`)
