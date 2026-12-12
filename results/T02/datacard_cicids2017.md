# Data Card — CIC-IDS2017 (bản ISCX CSV gốc)

- **Ngày lập / tải**: 2026-12-12 (ticket `SHOR-3` / `T02`)
- **Nguồn chính thức gốc**: Canadian Institute for Cybersecurity (UNB) — `https://www.unb.ca/cic/datasets/ids-2017.html` (cổng tải trực tiếp `https://cicresearch.ca/CICDataset/CIC-IDS-2017/` hiện yêu cầu form đăng ký, không tự điền form).
- **Nguồn phân phối lại chính thức đã dùng**: 8 file `cicids2017/csv_files/*.pcap_ISCX.zip` trong gói chính thức LYCOS-IDS2017 của Le Mans Université (`https://maupiti-git.univ-lemans.fr/lycos/lycos-ids2017/archive/master.zip`, git commit archive `65b9f2fea8195b8c5220ae1a4191d03ea65619bb`, `sha256=7457f65587fe609fbe983672c12577bb9a07996e6920f8e4a183b8a24a51cf1e` — tự tính, không có checksum chính thức).
- **Giấy phép & trích dẫn**:
  - UNB CIC (đọc trực tiếp tại `unb.ca/cic/datasets/ids-2017.html`): *"publicly available for researchers"*; yêu cầu trích dẫn Sharafaldin, Lashkari & Ghorbani (ICISSP 2018).
  - Le Mans Université (đọc trực tiếp tại `lycos-ids.univ-lemans.fr/download-lycos-ids2017.html`): *"available for researchers"*.
- **Định dạng lưu trữ cục bộ**:
  - Raw (chỉ đọc, không commit): `data/raw/cicids2017/*.csv` (8 file CSV giải nén từ zip gốc).
  - Processed (Parquet nén `zstd`, không commit): `data/processed/cicids2017/*.parquet` (giữ nguyên giá trị số, cột `' Label'` kiểu `category`, kiểm tra `CSV rows == Parquet rows`).
- **Quy mô thực đo**:
  - Tổng số dòng CSV = **3,119,345** (trong đó dòng rỗng hoàn toàn `all-NaN` = **288,602**; dòng không rỗng hoàn toàn = **2,830,743**).
  - Tổng số dòng Parquet = **3,119,345** (khớp 100%: `True`).
  - Số cột mỗi file = **85** (xác minh header: đủ `Flow ID`, `Source IP`, `Timestamp`; có cột trùng `Fwd Header Length` → pandas đọc thành `Fwd Header Length` và `Fwd Header Length.1`; có 70/85 cột chứa khoảng trắng thừa — khớp mô tả `_ISCX.csv gốc`).

## Bảng chi tiết từng file

| File CSV | Số dòng CSV | Dòng rỗng (all-NaN) | Số cột | SHA-256 CSV (12) | SHA-256 Parquet (12) | Số dòng Parquet |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225,745 | 0 | 85 | `1f779b4f0d78` | `1c1de076b359` | 225,745 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286,467 | 0 | 85 | `7e2ddaa80a58` | `80907ab7751e` | 286,467 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191,033 | 0 | 85 | `c061cd98f39d` | `3f792fa3d07e` | 191,033 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 529,918 | 0 | 85 | `96f26aea87d5` | `df6715b62784` | 529,918 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288,602 | 0 | 85 | `d74238e05402` | `37ad18959acd` | 288,602 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 458,968 | 288,602 | 85 | `e3deaff483d1` | `0e0a25dbebd3` | 458,968 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 445,909 | 0 | 85 | `ae9c88e10c41` | `a60c698df04e` | 445,909 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 692,703 | 0 | 85 | `ed538e85b841` | `9df255762446` | 692,703 |

## Phân bố nhãn thô (chưa làm sạch, chưa gộp 6 nhóm)

| Nhãn gốc (`' Label'`) | Số dòng |
| :--- | ---: |
| `BENIGN` | 2,273,097 |
| `<NA>` | 288,602 |
| `DoS Hulk` | 231,073 |
| `PortScan` | 158,930 |
| `DDoS` | 128,027 |
| `DoS GoldenEye` | 10,293 |
| `FTP-Patator` | 7,938 |
| `SSH-Patator` | 5,897 |
| `DoS slowloris` | 5,796 |
| `DoS Slowhttptest` | 5,499 |
| `Bot` | 1,966 |
| `Web Attack  Brute Force` | 1,507 |
| `Web Attack  XSS` | 652 |
| `Infiltration` | 36 |
| `Web Attack  Sql Injection` | 21 |
| `Heartbleed` | 11 |

## Đối chiếu với tài liệu công khai và Rosay et al. (2022)
- **Số liệu thực đo từ 8 file CSV**: tổng **3,119,345** dòng, gồm **288,602** dòng rỗng hoàn toàn (`all-NaN`, toàn bộ nằm ở `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`) và **2,830,743** dòng không rỗng hoàn toàn (sẽ kiểm chứng chính thức với mốc `> 280.000` mẫu rỗng ở `T03`).
- **Trang chính thức UNB CIC (`unb.ca/cic/datasets/ids-2017.html`)**: công bố mô tả 5 ngày thu thập và các loại tấn công, không in bảng tổng số dòng CSV.
- **README chính thức LYCOS (`README.md`) & `result-lycos.html`**: không ghi trực tiếp tổng số dòng thô toàn bộ dữ liệu mà công bố ma trận nhầm lẫn trên tập kiểm thử cân bằng nhị phân (`TP+FP+FN+TN = 220,214` luồng cho CIC-IDS2017).
- **Bài gốc Rosay et al. (2022) (ICISSP 2022, `hal-03563228`)**: chưa đọc được toàn văn PDF do `hal.science` chặn Anubis PoW → đối chiếu trực tiếp bảng số dòng trong bài gốc giữ trạng thái `[chưa xác minh]` (đánh AC2 = `PARTIAL` chờ duyệt ngoại lệ).
