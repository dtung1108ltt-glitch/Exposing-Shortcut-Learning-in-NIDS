# Báo cáo loại đặc trưng phương sai bằng 0 — T04 (`SHOR-5`)

- **Thời điểm chạy**: `2026-12-12T09:12:59+07:00`
- **Đối chiếu báo cáo**:
  - CIC-IDS2017: thực đo **8** cột phương sai 0 (báo cáo: 8 cột — `Bwd PSH Flags`, `Bwd URG Flags`, 6 cột Bulk) → khớp: `True`.
  - LYCOS-IDS2017: thực đo **3** cột phương sai 0 (báo cáo: 3 cột URG) → khớp: `True`.
  - Ghi chú chênh lệch:
Không có sai lệch so với báo cáo.

## Danh sách cột phương sai bằng 0 — CIC-IDS2017 (85 → 77 cột, 2,827,876 dòng)

| Cột bị loại | Giá trị hằng | Phương sai (`ddof=0`) | Phương sai (`ddof=1`) |
| :--- | ---: | ---: | ---: |
| `Bwd PSH Flags` | `0.0` | `0.0` | `0.0` |
| `Bwd URG Flags` | `0.0` | `0.0` | `0.0` |
| `Fwd Avg Bytes/Bulk` | `0.0` | `0.0` | `0.0` |
| `Fwd Avg Packets/Bulk` | `0.0` | `0.0` | `0.0` |
| `Fwd Avg Bulk Rate` | `0.0` | `0.0` | `0.0` |
| `Bwd Avg Bytes/Bulk` | `0.0` | `0.0` | `0.0` |
| `Bwd Avg Packets/Bulk` | `0.0` | `0.0` | `0.0` |
| `Bwd Avg Bulk Rate` | `0.0` | `0.0` | `0.0` |

- Kiểm tra lại sau khi loại (`data/processed/t04_no_zero_var/cicids2017/`): còn **0** cột phương sai 0 (77 cột, 2,827,876 dòng).
- Xác minh nguồn gốc cột: cả 8 cột bị loại ở CIC-IDS2017 đều là cột gốc trong header CSV `TrafficLabelling` (`data/raw/cicids2017/*.pcap_ISCX.csv`, không phải cột dẫn xuất từ `T03`).

## Danh sách cột phương sai bằng 0 — LYCOS-IDS2017 (83 → 80 cột, 1,837,498 dòng)

| Cột bị loại | Giá trị hằng | Phương sai (`ddof=0`) | Phương sai (`ddof=1`) |
| :--- | ---: | ---: | ---: |
| `flag_urg` | `0.0` | `0.0` | `0.0` |
| `fwd_flag_urg` | `0.0` | `0.0` | `0.0` |
| `bwd_flag_urg` | `0.0` | `0.0` | `0.0` |

- Kiểm tra lại sau khi loại (`data/processed/t04_no_zero_var/lycos/`): còn **0** cột phương sai 0 (80 cột, 1,837,498 dòng).

## Tài nguyên & ngân sách đĩa
- RAM đỉnh (`PeakWorkingSetSize`): **2151.13 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.384 GB**, tổng = **5.806 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.291 GB** (`>= 20 GB`: `True`)
