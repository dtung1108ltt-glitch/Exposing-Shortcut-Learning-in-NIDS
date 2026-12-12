# Báo cáo phân tích TCP appendices bằng heuristic trên CSV — T09 (`SHOR-10`, CHECKPOINT)

- **Thời điểm chạy**: `2026-12-12T10:09:27+07:00`
- **Phạm vi dữ liệu & split**: Chạy đúng trên **6 nhóm đích sau T06** và **cùng tập train/test đã chốt ở T08** (`data/processed/t08_split/`, không chia lại, 0 mẫu Heartbleed).
  - CIC-IDS2017: `2,519,941` dòng (khớp `boundary_tie_rows.parquet`: `52,018` dòng).
  - LYCOS-IDS2017: `1,837,487` dòng (khớp `boundary_tie_rows.parquet`: `0` dòng).
- **Chiến lược lưu trữ (không nhân bản ma trận)**: lưu bảng cờ chỉ mục nén `zstd` tại `data/processed/t09_aux/` (**20.16 MiB**), không ghi đè `t05_aux/`–`t08_split/`.
  - `data/processed/t09_aux/cic_appendices_flags.parquet` (`sha256=e6dc4e30`, full `e6dc4e30a1c8ed0d7e586786240056b103d72e9bce5ce577d5752ae0e8a14065`).
  - `data/processed/t09_aux/lycos_appendices_flags.parquet` (`sha256=d553136d`, full `d553136d04c0618553ccef1fc93cec96a3ff5b90024c3e6a02a472208c389421`).

## 1. Định nghĩa Heuristic TCP appendices (`H1_primary_csv_tcp_teardown_v1`) và giới hạn CSV
- **File cấu hình**: `results/T09/heuristic_config.json` (`sha256=421887e7`).
- **Cơ chế mạng**: CICFlowMeter kết thúc luồng TCP ngay khi gặp gói `FIN` đầu tiên, khiến các gói đóng kết nối còn lại (`ACK`, `FIN/ACK`, hoặc bản tin đóng TLS ngắn kèm đệm Ethernet 6 byte/gói) bị tách thành các luồng dư cực ngắn (*TCP appendices*).
- **Tiêu chí gắn cờ `appendix` (`H1_primary`)**:
  1. Giao thức TCP (`Protocol == 6` trên CIC / `ip_prot == 6` trên LYCOS).
  2. Luồng cực ngắn: `tot_pkts = fwd_pkts + bwd_pkts <= 4`.
  3. Tổng payload nhỏ: `tot_bytes = fwd_bytes + bwd_bytes <= 64` (bao phủ 0 byte, Ethernet padding `6/12/18/24B` bị CICFlowMeter tính nhầm vào độ dài gói, và bản tin `TLS close_notify` ngắn `31–43B`).
  4. Cờ TCP đóng/xác nhận thuần: `RST == 0`, `PSH == 0`, và `(FIN > 0 OR ACK > 0)`.
  5. **Khác biệt có chủ đích theo lỗi T07**: Trên **LYCOS-IDS2017** yêu cầu thêm `flag_SYN == 0` (vì LycoSTand tính đúng cờ SYN nên loại được các phiên bắt tay 4 gói `SYN/SYN-ACK/ACK/FIN` hợp lệ không có payload). Trên **CIC-IDS2017** không thể dùng `SYN Flag Count == 0` vì T07 đã chứng minh `SYN Flag Count == Fwd PSH Flags` trên 100% dòng.
- **Phân loại `unknown` (không xác định được từ CSV)**:
  - `unknown_protocol_0`: `Protocol == 0` (không xác định được giao thức tầng vận chuyển).
  - `unknown_ambiguous_tcp`: luồng TCP thỏa mẫu ngắn `<=4` gói, `RST == 0`, `PSH == 0`, `(FIN > 0 OR ACK > 0)` (và `flag_SYN == 0` trên LYCOS) nhưng `tot_bytes > 64` — không thể khẳng định là appendix hay giao dịch nhỏ hợp lệ nếu không có PCAP.
- **Giới hạn bắt buộc nêu rõ**: Heuristic chỉ dùng thống kê luồng CSV (không đọc PCAP), nên không nhìn thấy chuỗi gói tin, số thứ tự TCP (SEQ/ACK) hay payload thực; đồng thời chịu giới hạn mất cờ SYN thật của CICFlowMeter.

## 2. Chốt mẫu số so với mốc 25,9% và 50% trong báo cáo
- **Đối chiếu mốc `25,9%`**:
  - Trên **CIC-IDS2017** (6 lớp sạch T08), `H1_primary` gắn cờ **`601,974`** luồng:
    - Tỷ lệ trên **toàn bộ luồng (ALL)**: **`23.89%`** (chênh `-2.01` điểm % so với `25,9%`).
    - Tỷ lệ trên **số luồng TCP (`Protocol == 6`)**: **`36.93%`** (cao hơn `25,9%` là `+11.03` điểm %).
  - Dưới biến thể chặt `H1_zero_data` (`act_data_pkt_fwd == 0`), tỷ lệ trên **TCP** là **`25.57%`** (`416,828/1,630,037`, chênh `-0.33` điểm % so với `25,9%`) và trên **ALL** là **`16.54%`** (chi tiết ở bảng nhạy cảm mục 4).
  - **Kết luận chốt mẫu số (`F1`, cần duyệt ở CHECKPOINT)**: Tỷ lệ phụ thuộc trực tiếp vào cả định nghĩa heuristic lẫn mẫu số: `H1_primary` cho **`23.89%` ALL** (sát `25,9%` trên toàn bộ dữ liệu) và **`36.93%` TCP**, trong khi `H1_zero_data` cho **`25.57%` TCP** (sát `25,9%` trên riêng luồng TCP) và **`16.54%` ALL**. Vì chưa đọc được toàn văn PDF Rosay et al. (2022) do Anubis PoW và chỉ dùng heuristic CSV (không có PCAP), định nghĩa mẫu số gốc của con số `25,9%` trong bài Rosay giữ ghi chú `[chưa xác minh]`, và dự án báo cáo tường minh **cả hai mẫu số (ALL và TCP)** để loại bỏ sự mập mờ của báo cáo gốc (`F1`).
- **Đối chiếu mốc `50%` theo lớp trên CIC-IDS2017**:
  - **`Brute Force`**: **`49.70%`** (`6,875/13,832` TCP) — khớp sát mốc **~50%**.
  - **`Bot`**: **`37.22%`** (`728/1,956` TCP) — tiệm cận **~50%**.
  - **`Benign` (TCP)**: **`46.40%`** (`498,101/1,073,535` TCP; `25.37%` trên toàn bộ Benign gồm cả UDP).
  - **`DoS/DDoS`**: **`25.30%`** (`96,091/379,737` TCP).
- **Đối chiếu LYCOS-IDS2017**: Chỉ **`1,344`** luồng bị gắn cờ (`0.073%` ALL / `0.141%` TCP), xác nhận LycoSTand đã gần như triệt tiêu hoàn toàn lỗi TCP appendices của CICFlowMeter.

## 3. Bảng tỷ lệ TCP appendices theo lớp và theo tập train/test (`H1_primary`)

### CIC-IDS2017 (`2,519,941` dòng)
| Lớp | Tổng luồng | Luồng TCP | Appendices (Tổng) | Tổng (% ALL / % TCP) | Train (% ALL / % TCP) | Test (% ALL / % TCP) | Unknown (% ALL) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALL` | 2,519,941 | 1,630,037 | **601,974** | 23.89% / 36.93% | 24.86% / 38.43% | 20.01% / 30.94% | 27,694 (1.10%) |
| `Benign` | 1,963,432 | 1,073,535 | **498,101** | 25.37% / 46.40% | 26.28% / 48.05% | 21.73% / 39.77% | 26,179 (1.33%) |
| `DoS/DDoS` | 379,737 | 379,737 | **96,091** | 25.30% / 25.30% | 26.99% / 26.99% | 18.57% / 18.57% | 1,509 (0.40%) |
| `PortScan` | 158,804 | 158,797 | **4** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 6 (0.00%) |
| `Brute Force` | 13,832 | 13,832 | **6,875** | 49.70% / 49.70% | 49.81% / 49.81% | 49.26% / 49.26% | 0 (0.00%) |
| `Web Attack` | 2,180 | 2,180 | **175** | 8.03% / 8.03% | 8.72% / 8.72% | 5.28% / 5.28% | 0 (0.00%) |
| `Bot` | 1,956 | 1,956 | **728** | 37.22% / 37.22% | 46.55% / 46.55% | 0.00% / 0.00% | 0 (0.00%) |

### LYCOS-IDS2017 (`1,837,487` dòng)
| Lớp | Tổng luồng | Luồng TCP | Appendices (Tổng) | Tổng (% ALL / % TCP) | Train (% ALL / % TCP) | Test (% ALL / % TCP) | Unknown (% ALL) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALL` | 1,837,487 | 949,804 | **1,344** | 0.07% / 0.14% | 0.07% / 0.14% | 0.07% / 0.13% | 2 (0.00%) |
| `Benign` | 1,395,675 | 507,992 | **1,344** | 0.10% / 0.26% | 0.10% / 0.27% | 0.09% / 0.26% | 2 (0.00%) |
| `DoS/DDoS` | 271,976 | 271,976 | **0** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0 (0.00%) |
| `PortScan` | 160,106 | 160,106 | **0** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0 (0.00%) |
| `Brute Force` | 6,962 | 6,962 | **0** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0 (0.00%) |
| `Web Attack` | 2,033 | 2,033 | **0** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0 (0.00%) |
| `Bot` | 735 | 735 | **0** | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0 (0.00%) |

## 4. So sánh các biến thể heuristic (Overall)
| Bộ dữ liệu | Biến thể | Số luồng gắn cờ | % trên ALL | % trên TCP |
| :--- | :--- | ---: | ---: | ---: |
| `CIC-IDS2017` | `H1_primary` | 601,974 | **23.89%** | **36.93%** |
| `CIC-IDS2017` | `H1_zero_data` | 416,828 | **16.54%** | **25.57%** |
| `CIC-IDS2017` | `H1_strict_zero_bytes` | 289,562 | **11.49%** | **17.76%** |
| `CIC-IDS2017` | `H1_reversed_port` | 314,928 | **12.50%** | **19.32%** |
| `CIC-IDS2017` | `H1_lycos_no_syn_guard` | 601,974 | **23.89%** | **36.93%** |
| `LYCOS-IDS2017` | `H1_primary` | 1,344 | **0.07%** | **0.14%** |
| `LYCOS-IDS2017` | `H1_zero_data` | 508 | **0.03%** | **0.05%** |
| `LYCOS-IDS2017` | `H1_strict_zero_bytes` | 438 | **0.02%** | **0.05%** |
| `LYCOS-IDS2017` | `H1_reversed_port` | 0 | **0.00%** | **0.00%** |
| `LYCOS-IDS2017` | `H1_lycos_no_syn_guard` | 36,326 | **1.98%** | **3.82%** |

## 5. Kiểm tra độ nhạy khi loại luồng trùng phút biên (`boundary_tie_rows.parquet`, `61d3a2ad`)
- Trên **CIC-IDS2017** (loại đúng `52,018` dòng từ `boundary_tie_rows.parquet`, không tính lại):
  - Overall: `23.89%` ALL / `36.93%` TCP → sau loại biên: **`24.34%` ALL / `38.04%` TCP** (chênh `+0.45` pp ALL).
  - Test: `20.01%` ALL / `30.94%` TCP → sau loại biên: **`20.47%` ALL / `32.23%` TCP** (chênh `+0.47` pp ALL).
- Trên **LYCOS-IDS2017**: `0` dòng `boundary_tie`, kết quả bất biến 100%.

## 6. Ảnh hưởng tới phân bố tập Test (đặc biệt lớp thiểu số `Bot`)
> **Lưu ý**: T09 chỉ gắn cờ và thống kê (không xóa dữ liệu của T08/T10). Bảng dưới đây lượng hóa ảnh hưởng dự kiến khi **T15 (`SHOR-16`)** loại các luồng `appendix` khỏi tập kiểm thử.

### CIC-IDS2017 Test (`503,991` dòng)
| Lớp | Test gốc (tỷ trọng) | Bị gắn cờ appendix (% lớp) | Unknown | Còn lại nếu loại (tỷ trọng mới) | Dịch chuyển tỷ trọng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Benign` | 392,687 (77.92%) | 85,331 (21.73%) | 4,510 | **307,356** (76.24%) | -1.68 pp |
| `DoS/DDoS` | 75,948 (15.07%) | 14,107 (18.57%) | 31 | **61,841** (15.34%) | +0.27 pp |
| `PortScan` | 31,761 (6.30%) | 0 (0.00%) | 5 | **31,761** (7.88%) | +1.58 pp |
| `Brute Force` | 2,767 (0.55%) | 1,363 (49.26%) | 0 | **1,404** (0.35%) | -0.20 pp |
| `Web Attack` | 436 (0.09%) | 23 (5.28%) | 0 | **413** (0.10%) | +0.02 pp |
| `Bot` | 392 (0.08%) | 0 (0.00%) | 0 | **392** (0.10%) | +0.02 pp |

### LYCOS-IDS2017 Test (`367,500` dòng)
| Lớp | Test gốc (tỷ trọng) | Bị gắn cờ appendix (% lớp) | Unknown | Còn lại nếu loại (tỷ trọng mới) | Dịch chuyển tỷ trọng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Benign` | 279,135 (75.96%) | 244 (0.09%) | 0 | **278,891** (75.94%) | -0.02 pp |
| `DoS/DDoS` | 54,396 (14.80%) | 0 (0.00%) | 0 | **54,396** (14.81%) | +0.01 pp |
| `PortScan` | 32,022 (8.71%) | 0 (0.00%) | 0 | **32,022** (8.72%) | +0.01 pp |
| `Brute Force` | 1,393 (0.38%) | 0 (0.00%) | 0 | **1,393** (0.38%) | +0.00 pp |
| `Web Attack` | 407 (0.11%) | 0 (0.00%) | 0 | **407** (0.11%) | +0.00 pp |
| `Bot` | 147 (0.04%) | 0 (0.00%) | 0 | **147** (0.04%) | +0.00 pp |

- **Tác động lên lớp thiểu số `Bot`**:
  - **LYCOS-IDS2017 `Bot` (`147` mẫu test)**: bị gắn cờ **`0`** mẫu (`0.00%`), `unknown = 0` → **KHÔNG ảnh hưởng, giữ nguyên `147/147` mẫu test** (và `0/588` trên tập train).
  - **CIC-IDS2017 `Bot` (`392` mẫu test)**: bị gắn cờ **`0`** mẫu (`0.00%`), `unknown = 0` → **KHÔNG ảnh hưởng tập test (`392/392` giữ nguyên)**; tuy nhiên trên **tập train** có tới **`728/1,564` (`46.55%`)** mẫu `Bot` bị gắn cờ appendix.
  - **Rủi ro dịch chuyển thời gian CIC Bot (`CIC Bot time-shift`)**: 100% appendices của lớp `Bot` trên CIC-IDS2017 (`728/728` luồng) tập trung hoàn toàn ở nửa đầu thời gian (train **46.55%** / test **0.00%**). Nếu mô hình học lối tắt nhận diện `Bot` dựa trên đặc trưng của các luồng appendix cực ngắn ở tập train, hiệu năng tổng quát hóa trên tập test (nơi 0% là appendix) có thể suy giảm mạnh; **đề xuất T10 (`SHOR-11`) giải thích rõ hiện tượng này khi báo cáo F1 lớp `Bot`**.

## 7. Tài nguyên, ngân sách đĩa & Hash bằng chứng
- RAM đỉnh (`PeakWorkingSetSize`): **1116.25 MiB**
- Dung lượng `data/processed/t09_aux/`: **20.16 MiB**
- `data/raw` = **3.422 GB**, `data/processed` = **2.488 GB**, tổng = **5.91 GB** (`<= 10 GB`: `True`)
- Dung lượng trống ổ `D:`: **24.179 GB** (`>= 20 GB`: `True`)
- **Hash bằng chứng**:
  - `results/T09/heuristic_config.json`: `421887e7`
  - `results/T09/appendices_by_class.csv`: `6f5260a1`
  - `results/T09/heuristic_variants_comparison.csv`: `d80176de`
  - `results/T09/test_class_impact.csv`: `d51c8e11`
  - `data/processed/t09_aux/cic_appendices_flags.parquet`: `e6dc4e30`
  - `data/processed/t09_aux/lycos_appendices_flags.parquet`: `d553136d`

## 8. Chốt CHECKPOINT T09
- H1_primary được chốt làm định nghĩa chính cho T09/T15; H1_zero_data là sensitivity check ở T15; unknown (27,694 dòng CIC) giữ lại ở T15 kèm sensitivity check riêng
- Trường `selected_as_primary = "H1_primary_csv_tcp_teardown_v1"` và `sensitivity_variants = ["H1_zero_data", "H1_strict_zero_bytes", "H1_reversed_port"]` kèm lý do chốt đã được ghi vào `results/T09/heuristic_config.json` (`sha256=421887e7`).
- Đã ghi nhận rủi ro dịch chuyển thời gian `CIC Bot` (100% appendices ở nửa đầu thời gian, train 46.55% / test 0.00%) và chuyển giao yêu cầu phân tích ảnh hưởng lên F1 lớp `Bot` cho `SHOR-11` (`T10`).
