# Báo cáo Thí nghiệm Liên bộ dữ liệu (Cross-dataset) — T16 (`SHOR-17`, CHECKPOINT chờ duyệt)

- **Thời điểm chạy**: `2026-12-17T08:08:30+07:00`
- **Giao thức không gian đặc trưng chung**: Chỉ sử dụng đúng **`64`** đặc trưng ánh xạ `1-1` từ từ điển `T07` (`results/T07/mapping.csv`, `mapping_status == 'mapped_1to1'`), giữ đúng thứ tự cột đối ứng giữa `CIC-IDS2017` và `LYCOS-IDS2017`, xác nhận `0` cột định danh (`assert_no_identifiers`).
- **Chống rò rỉ & tính công bằng**: Huấn luyện `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed cố định (`42–46`) = **`30`** mô hình trên đúng tập `Train` theo ranh giới thời gian `T08` (`CIC train = 2,015,950`, `LYCOS train = 1,469,987`), `0` chỉnh siêu tham số theo tập test. Đánh giá trên cả tập `Test` cùng miền (`in_domain_64`) lẫn tập `Test` chéo miền (`cross_dataset`: `LYCOS test = 367,500`, `CIC test = 503,991`).

## 1. Bảng kết quả Cross-Dataset 2×2 (AC1): `In-domain (64)` vs `Cross-dataset (64)` vs `T14 In-domain (full 70/73)`

| Mô hình | Chiều (`Train → Test`) | Chế độ | `Macro-F1 (6)` (`95% CI`) | `Macro-F1 (5 bỏ Bot)` | `MCC` (`95% CI`) | `FPR` (`95% CI`) | `Accuracy` | Δ `F1(6)` vs Nguồn nội miền (64) | Δ `F1(6)` vs Đích nội miền (64) | T14 Đích (full) `F1(6)` |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **XGBoost** | `CIC->CIC` | `in_domain_64` | **88.91% ± 0.00%** `[88.57%, 89.27%]` | 98.56% ± 0.00% | 99.21% ± 0.00% `[99.17%, 99.25%]` | 0.3173% ± 0.0000% `[0.2997%, 0.3346%]` | 99.71% ± 0.00% | +0.00 pp | +0.00 pp | 89.81% |
| **XGBoost** | `CIC->LYCOS` | `cross_dataset` | **62.19% ± 0.00%** `[61.52%, 62.83%]` | 56.88% ± 0.00% | 16.21% ± 0.00% `[16.04%, 16.39%]` | 0.0229% ± 0.0000% `[0.0172%, 0.0283%]` | 76.66% ± 0.00% | -26.72 pp | -36.54 pp | 98.83% |
| **XGBoost** | `LYCOS->LYCOS` | `in_domain_64` | **98.73% ± 0.00%** `[98.30%, 99.08%]` | 98.95% ± 0.00% | 99.86% ± 0.00% `[99.84%, 99.88%]` | 0.0197% ± 0.0000% `[0.0147%, 0.0254%]` | 99.94% ± 0.00% | +0.00 pp | +0.00 pp | 98.83% |
| **XGBoost** | `LYCOS->CIC` | `cross_dataset` | **21.85% ± 0.00%** `[21.58%, 22.18%]` | 26.22% ± 0.00% | 36.07% ± 0.00% `[35.82%, 36.32%]` | 0.2725% ± 0.0000% `[0.2567%, 0.2878%]` | 81.45% ± 0.00% | -76.88 pp | -67.06 pp | 89.81% |
| **LightGBM** | `CIC->CIC` | `in_domain_64` | **89.29% ± 0.87%** `[89.91%, 90.62%]` | 98.81% ± 0.07% | 99.23% ± 0.13% `[99.32%, 99.39%]` | 0.3100% ± 0.0612% `[0.2345%, 0.2656%]` | 99.72% ± 0.05% | +0.00 pp | +0.00 pp | 88.81% |
| **LightGBM** | `CIC->LYCOS` | `cross_dataset` | **59.02% ± 4.25%** `[57.66%, 58.16%]` | 70.60% ± 5.08% | 54.38% ± 14.13% `[50.32%, 50.78%]` | 0.0018% ± 0.0002% `[0.0004%, 0.0036%]` | 84.43% ± 3.73% | -30.27 pp | -40.15 pp | 99.19% |
| **LightGBM** | `LYCOS->LYCOS` | `in_domain_64` | **99.17% ± 0.05%** `[98.95%, 99.43%]` | 99.07% ± 0.06% | 99.88% ± 0.01% `[99.88%, 99.91%]` | 0.0156% ± 0.0022% `[0.0090%, 0.0176%]` | 99.95% ± 0.00% | +0.00 pp | +0.00 pp | 99.19% |
| **LightGBM** | `LYCOS->CIC` | `cross_dataset` | **35.11% ± 3.05%** `[36.47%, 37.70%]` | 42.13% ± 3.66% | 42.41% ± 10.17% `[48.50%, 48.92%]` | 0.0722% ± 0.0363% `[0.1011%, 0.1222%]` | 82.83% ± 1.98% | -64.06 pp | -54.18 pp | 88.81% |
| **CatBoost** | `CIC->CIC` | `in_domain_64` | **89.10% ± 1.15%** `[89.68%, 90.49%]` | 98.21% ± 0.17% | 99.16% ± 0.23% `[99.30%, 99.37%]` | 0.3171% ± 0.1095% `[0.2231%, 0.2521%]` | 99.69% ± 0.08% | +0.00 pp | +0.00 pp | 89.51% |
| **CatBoost** | `CIC->LYCOS` | `cross_dataset` | **61.63% ± 2.99%** `[61.55%, 62.21%]` | 73.48% ± 3.39% | 67.14% ± 8.45% `[68.76%, 69.07%]` | 0.0060% ± 0.0012% `[0.0025%, 0.0075%]` | 88.03% ± 2.66% | -27.47 pp | -37.64 pp | 99.11% |
| **CatBoost** | `LYCOS->LYCOS` | `in_domain_64` | **99.27% ± 0.03%** `[99.06%, 99.51%]` | 99.19% ± 0.04% | 99.87% ± 0.01% `[99.86%, 99.90%]` | 0.0184% ± 0.0024% `[0.0111%, 0.0204%]` | 99.95% ± 0.00% | +0.00 pp | +0.00 pp | 99.11% |
| **CatBoost** | `LYCOS->CIC` | `cross_dataset` | **32.19% ± 6.80%** `[39.36%, 40.12%]` | 38.62% ± 8.16% | 41.57% ± 8.65% `[39.23%, 39.78%]` | 2.9332% ± 0.6856% `[3.5114%, 3.6215%]` | 82.34% ± 1.88% | -67.08 pp | -56.91 pp | 89.51% |

> **Ghi chú CI**: `mean ± std` đo độ phân tán qua 5 seed cố định (`42–46`); `95% CI` bootstrap phân tầng (`n = 1,000, seed = 42`) tính trên ma trận nhầm lẫn của `seed = 42` (đồng nhất `T10–T15`).

## 2. Chỉ số theo từng lớp cho 2 chiều Cross-Dataset (AC1: `F1`, `OvR MCC`, `OvR FPR`, và `Benign→Class FPR`)

| Mô hình | Chiều | Lớp (`SUPPORT`) | `Precision` | `Recall` | `F1` | `OvR MCC` | `OvR FPR` | `Benign→Lớp FPR` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | `CIC->LYCOS` | `Benign` (279,135) | 76.51% ± 0.00% | 99.98% ± 0.00% | **86.69% ± 0.00%** | 15.02% ± 0.00% | 96.9377% ± 0.0000% | 0.0000% ± 0.0000% |
| XGBoost | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 96.77% ± 0.00% | 1.27% ± 0.00% | **2.50% ± 0.00%** | 10.17% ± 0.00% | 0.0073% ± 0.0000% | 0.0014% ± 0.0000% |
| XGBoost | `CIC->LYCOS` | `PortScan` (32,022) | 64.54% ± 0.00% | 0.28% ± 0.00% | **0.57% ± 0.00%** | 3.88% ± 0.00% | 0.0149% ± 0.0000% | 0.0179% ± 0.0000% |
| XGBoost | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 97.49% ± 0.00% | **98.73% ± 0.00%** | 98.73% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| XGBoost | `CIC->LYCOS` | `Web Attack` (407) | 96.29% ± 0.00% | 95.58% ± 0.00% | **95.93% ± 0.00%** | 95.93% ± 0.00% | 0.0041% ± 0.0000% | 0.0032% ± 0.0000% |
| XGBoost | `CIC->LYCOS` | `Bot` (147) | 86.45% ± 0.00% | 91.16% ± 0.00% | **88.74% ± 0.00%** | 88.77% ± 0.00% | 0.0057% ± 0.0000% | 0.0004% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `Benign` (392,687) | 80.93% ± 0.00% | 99.73% ± 0.00% | **89.35% ± 0.00%** | 35.66% ± 0.00% | 82.9045% ± 0.0000% | 0.0000% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 93.94% ± 0.00% | 24.75% ± 0.00% | **39.17% ± 0.00%** | 44.82% ± 0.00% | 0.2831% ± 0.0000% | 0.2722% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `PortScan` (31,761) | 98.72% ± 0.00% | 0.24% ± 0.00% | **0.48% ± 0.00%** | 4.73% ± 0.00% | 0.0002% ± 0.0000% | 0.0003% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `Brute Force` (2,767) | 100.00% ± 0.00% | 0.14% ± 0.00% | **0.29% ± 0.00%** | 3.79% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `Web Attack` (436) | 100.00% ± 0.00% | 0.92% ± 0.00% | **1.82% ± 0.00%** | 9.57% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| XGBoost | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | -0.01% ± 0.00% | 0.0012% ± 0.0000% | 0.0000% ± 0.0000% |
| LightGBM | `CIC->LYCOS` | `Benign` (279,135) | 83.11% ± 3.36% | 100.00% ± 0.00% | **90.75% ± 2.01%** | 53.10% ± 13.94% | 64.6917% ± 15.5357% | 0.0000% ± 0.0000% |
| LightGBM | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 99.79% ± 0.11% | 53.94% ± 25.24% | **66.98% ± 23.53%** | 69.00% ± 19.48% | 0.0163% ± 0.0050% | 0.0011% ± 0.0002% |
| LightGBM | `CIC->LYCOS` | `PortScan` (32,022) | 98.55% ± 1.11% | 0.21% ± 0.08% | **0.43% ± 0.16%** | 4.32% ± 0.90% | 0.0002% ± 0.0001% | 0.0003% ± 0.0002% |
| LightGBM | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 97.29% ± 0.13% | **98.62% ± 0.07%** | 98.63% ± 0.07% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| LightGBM | `CIC->LYCOS` | `Web Attack` (407) | 98.66% ± 0.21% | 93.96% ± 0.37% | **96.25% ± 0.21%** | 96.27% ± 0.21% | 0.0014% ± 0.0002% | 0.0004% ± 0.0000% |
| LightGBM | `CIC->LYCOS` | `Bot` (147) | 80.00% ± 44.72% | 0.54% ± 0.30% | **1.08% ± 0.60%** | 6.60% ± 3.69% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| LightGBM | `LYCOS->CIC` | `Benign` (392,687) | 82.01% ± 1.68% | 99.93% ± 0.04% | **90.08% ± 1.02%** | 41.80% ± 10.05% | 77.4750% ± 8.9561% | 0.0000% ± 0.0000% |
| LightGBM | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 98.66% ± 0.74% | 32.59% ± 13.12% | **47.74% ± 16.29%** | 52.51% ± 12.80% | 0.0677% ± 0.0333% | 0.0719% ± 0.0363% |
| LightGBM | `LYCOS->CIC` | `PortScan` (31,761) | 100.00% ± 0.00% | 0.19% ± 0.02% | **0.38% ± 0.03%** | 4.22% ± 0.16% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| LightGBM | `LYCOS->CIC` | `Brute Force` (2,767) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| LightGBM | `LYCOS->CIC` | `Web Attack` (436) | 99.60% ± 0.01% | 56.97% ± 1.66% | **72.47% ± 1.35%** | 75.31% ± 1.10% | 0.0002% ± 0.0000% | 0.0003% ± 0.0000% |
| LightGBM | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| CatBoost | `CIC->LYCOS` | `Benign` (279,135) | 86.47% ± 2.61% | 99.99% ± 0.00% | **92.73% ± 1.50%** | 65.69% ± 8.32% | 49.6882% ± 11.0555% | 0.0000% ± 0.0000% |
| CatBoost | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 99.82% ± 0.02% | 78.64% ± 17.79% | **87.07% ± 11.39%** | 86.67% ± 11.25% | 0.0238% ± 0.0047% | 0.0050% ± 0.0013% |
| CatBoost | `CIC->LYCOS` | `PortScan` (32,022) | 97.46% ± 2.33% | 0.07% ± 0.01% | **0.13% ± 0.01%** | 2.44% ± 0.12% | 0.0002% ± 0.0002% | 0.0000% ± 0.0000% |
| CatBoost | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 88.21% ± 8.11% | **93.57% ± 4.73%** | 93.82% ± 4.41% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| CatBoost | `CIC->LYCOS` | `Web Attack` (407) | 98.43% ± 0.53% | 89.78% ± 1.39% | **93.91% ± 0.95%** | 94.00% ± 0.93% | 0.0016% ± 0.0005% | 0.0010% ± 0.0002% |
| CatBoost | `CIC->LYCOS` | `Bot` (147) | 60.00% ± 54.77% | 1.22% ± 1.39% | **2.39% ± 2.71%** | 8.25% ± 8.25% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| CatBoost | `LYCOS->CIC` | `Benign` (392,687) | 83.40% ± 1.84% | 97.07% ± 0.69% | **89.71% ± 1.02%** | 40.72% ± 8.61% | 68.3267% ± 9.0812% | 0.0000% ± 0.0000% |
| CatBoost | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 98.24% ± 1.35% | 39.89% ± 6.82% | **56.45% ± 7.41%** | 59.18% ± 5.73% | 0.1279% ± 0.1107% | 0.1161% ± 0.0781% |
| CatBoost | `LYCOS->CIC` | `PortScan` (31,761) | 11.63% ± 24.20% | 10.72% ± 23.31% | **11.07% ± 23.80%** | 7.28% ± 24.23% | 2.6221% ± 0.5467% | 2.8170% ± 0.6573% |
| CatBoost | `LYCOS->CIC` | `Brute Force` (2,767) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |
| CatBoost | `LYCOS->CIC` | `Web Attack` (436) | 59.83% ± 54.62% | 32.57% ± 44.49% | **35.90% ± 48.95%** | 36.95% ± 48.45% | 0.0001% ± 0.0002% | 0.0001% ± 0.0001% |
| CatBoost | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% |

## 3. Ước lượng cảnh báo giả trên 10 triệu sự kiện BENIGN (`FPR × 10,000,000`)

| Mô hình | `CIC→CIC` (64) `/10M` | `LYCOS→CIC` (64) `/10M` (`95% CI`) | Tỷ số tăng trên CIC | `LYCOS→LYCOS` (64) `/10M` | `CIC→LYCOS` (64) `/10M` (`95% CI`) | Tỷ số tăng trên LYCOS |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **XGBoost** | 31,730.1 | **27,248.2** `[25,670.0, 28,780.0]` | 0.86× | 1,970.4 | **2,292.8** `[1,720.0, 2,830.0]` | 1.16× |
| **LightGBM** | 30,996.7 | **7,217.0** `[10,110.0, 12,220.0]` | 0.23× | 1,562.0 | **179.1** `[40.0, 360.0]` | 0.12× |
| **CatBoost** | 31,714.8 | **293,317.6** `[351,140.0, 362,150.0]` | 9.25× | 1,841.4 | **601.8** `[250.0, 750.0]` | 0.33× |

## 4. Danh sách đầy đủ các đặc trưng bị loại vì không có đối ứng 1-1 (AC2)

- Từ không gian đặc trưng hoạt động sau `T05` (`CIC = 70`, `LYCOS = 73`), giữ lại đúng **`64`** cặp ánh xạ `1-1` và loại **`15`** đặc trưng hoạt động (**`6` phía CIC-IDS2017**, **`9` phía LYCOS-IDS2017**).
- *(Nhắc lại lịch sử tiền xử lý trước `T05`: `T04` đã loại `8` cột phương sai 0 ở CIC [`Bwd PSH Flags`, `Bwd URG Flags`, `6` cột Bulk] và `3` cột URG phương sai 0 ở LYCOS; `T05` đã tách `6` cột định danh/Timestamp.)*

| Bộ dữ liệu | Tên đặc trưng bị loại | Trạng thái ánh xạ (`T07`) | `flag_buggy` | `bug_type` | Lý do không có đối ứng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CIC-IDS2017` | `Average Packet Size` | `unmapped_cic_n_vs_n_plus_1` | `True` | `N_vs_N+1` | NOT duplicate of 'Packet Length Mean': N vs N+1 formula divergence (max_abs_diff=1228, pct_neq=86.9535%, gt_1e5_rows=2191178) |
| `CIC-IDS2017` | `Avg Fwd Segment Size` | `cic_duplicate_of_mapped` | `True` | `duplicate_column` | confirmed duplicate of canonical CIC 'Fwd Packet Length Mean' (max_abs_diff=1.81899e-12, gt_1e5_rows=0) |
| `CIC-IDS2017` | `Avg Bwd Segment Size` | `cic_duplicate_of_mapped` | `True` | `duplicate_column` | confirmed duplicate of canonical CIC 'Bwd Packet Length Mean' (max_abs_diff=1e-06, gt_1e5_rows=0) |
| `CIC-IDS2017` | `Fwd Header Length.1` | `cic_duplicate_of_mapped` | `True` | `duplicate_column;negative_value_bug` | confirmed duplicate of canonical CIC 'Fwd Header Length' (max_abs_diff=0, gt_1e5_rows=0) |
| `CIC-IDS2017` | `Fwd URG Flags` | `unmapped_cic_lycos_zero_var` | `True` | `unmapped_lycos_zero_var` | LYCOS counterpart fwd_flag_urg was constant 0 and dropped in T04 |
| `CIC-IDS2017` | `URG Flag Count` | `unmapped_cic_lycos_zero_var` | `True` | `unmapped_lycos_zero_var` | LYCOS counterpart flag_urg was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `bwd_flag_psh` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Bwd PSH Flags was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `fwd_bulk_bytes_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Fwd Avg Bytes/Bulk was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `fwd_bulk_pkt_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Fwd Avg Packets/Bulk was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `fwd_bulk_rate_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Fwd Avg Bulk Rate was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `bwd_bulk_bytes_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Bwd Avg Bytes/Bulk was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `bwd_bulk_pkt_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Bwd Avg Packets/Bulk was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `bwd_bulk_rate_mean` | `unmapped_lycos_cic_zero_var` | `True` | `unmapped_cic_zero_var` | CIC counterpart Bwd Avg Bulk Rate was constant 0 and dropped in T04 |
| `LYCOS-IDS2017` | `bwd_pkt_hdr_len_min` | `unmapped_lycos_only` | `False` | `none` | LYCOS-only backward symmetric feature; no min_seg_size_backward in CIC-IDS2017 |
| `LYCOS-IDS2017` | `bwd_non_empty_pkt_cnt` | `unmapped_lycos_only` | `False` | `none` | LYCOS-only backward symmetric feature; no act_data_pkt_bwd in CIC-IDS2017 |

## 5. Kiểm tra độ nhạy (`seed = 42`: Full Target Dataset, `LYCOS→CIC` bỏ Appendices T09, và bỏ `boundary_tie`)

| Biến thể kiểm tra | Mô hình | Chiều | `n_eval` | `Macro-F1 (6)` | Δ vs `T08 Test (s42)` | `Macro-F1 (5 bỏ Bot)` | `MCC` | `FPR` | `Bot F1` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_boundary_tie_test` | XGBoost | `CIC->CIC` | 487,083 | 88.84% | -0.07 pp | 98.47% | 99.09% | 0.3179% | 40.69% |
| `no_boundary_tie_test` | XGBoost | `CIC->LYCOS` | 367,500 | 62.19% | +0.00 pp | 56.88% | 16.21% | 0.0229% | 88.74% |
| `full_target_lycos` | XGBoost | `CIC->LYCOS` | 1,837,487 | 72.83% | +10.63 pp | 69.15% | 55.97% | 0.0928% | 91.18% |
| `no_boundary_tie_test` | LightGBM | `CIC->CIC` | 487,083 | 90.21% | -0.05 pp | 98.85% | 99.26% | 0.2501% | 47.00% |
| `no_boundary_tie_test` | LightGBM | `CIC->LYCOS` | 367,500 | 57.94% | +0.00 pp | 69.53% | 50.55% | 0.0018% | 0.00% |
| `full_target_lycos` | LightGBM | `CIC->LYCOS` | 1,837,487 | 63.16% | +5.22 pp | 75.73% | 67.68% | 0.0722% | 0.27% |
| `no_boundary_tie_test` | CatBoost | `CIC->CIC` | 487,083 | 90.00% | -0.08 pp | 98.18% | 99.24% | 0.2378% | 49.09% |
| `no_boundary_tie_test` | CatBoost | `CIC->LYCOS` | 367,500 | 61.89% | +0.00 pp | 74.27% | 68.92% | 0.0050% | 0.00% |
| `full_target_lycos` | CatBoost | `CIC->LYCOS` | 1,837,487 | 63.13% | +1.24 pp | 75.76% | 73.15% | 0.0714% | 0.00% |
| `no_boundary_tie_test` | XGBoost | `LYCOS->LYCOS` | 367,500 | 98.73% | +0.00 pp | 98.95% | 99.86% | 0.0197% | 97.67% |
| `no_boundary_tie_test` | XGBoost | `LYCOS->CIC` | 487,083 | 22.19% | +0.33 pp | 26.62% | 38.02% | 0.2728% | 0.00% |
| `full_target_cic` | XGBoost | `LYCOS->CIC` | 2,519,941 | 28.55% | +6.70 pp | 34.26% | 28.59% | 1.0129% | 0.00% |
| `cic_test_no_appendices_h1` | XGBoost | `LYCOS->CIC` | 403,167 | 23.04% | +1.19 pp | 27.65% | 40.06% | 0.0732% | 0.00% |
| `no_boundary_tie_test` | LightGBM | `LYCOS->LYCOS` | 367,500 | 99.21% | +0.00 pp | 99.12% | 99.89% | 0.0133% | 99.66% |
| `no_boundary_tie_test` | LightGBM | `LYCOS->CIC` | 487,083 | 37.19% | +0.05 pp | 44.63% | 51.15% | 0.1113% | 0.00% |
| `full_target_cic` | LightGBM | `LYCOS->CIC` | 2,519,941 | 33.34% | -3.79 pp | 40.01% | 33.28% | 0.1033% | 0.00% |
| `cic_test_no_appendices_h1` | LightGBM | `LYCOS->CIC` | 403,167 | 39.03% | +1.89 pp | 46.83% | 53.07% | 0.0195% | 0.00% |
| `no_boundary_tie_test` | CatBoost | `LYCOS->LYCOS` | 367,500 | 99.31% | +0.00 pp | 99.24% | 99.88% | 0.0154% | 99.66% |
| `no_boundary_tie_test` | CatBoost | `LYCOS->CIC` | 487,083 | 39.86% | +0.10 pp | 47.83% | 41.45% | 3.5638% | 0.00% |
| `full_target_cic` | CatBoost | `LYCOS->CIC` | 2,519,941 | 35.65% | -4.11 pp | 42.79% | 23.77% | 6.1021% | 0.00% |
| `cic_test_no_appendices_h1` | CatBoost | `LYCOS->CIC` | 403,167 | 41.99% | +2.22 pp | 50.38% | 54.33% | 0.0488% | 0.00% |

## 6. Kết luận AC3 & Chẩn đoán nguyên nhân dịch chuyển liên bộ dữ liệu (chỉ đo trên `X_train`)

- **Kết luận chính thức (AC3)**: **XÁC NHẬN MẠNH (cả hai chiều CIC→LYCOS và LYCOS→CIC đều suy giảm nghiêm trọng Macro-F1 và MCC so với đánh giá nội miền trên đúng 64 đặc trưng chung)**.
- **Tóm tắt định lượng suy giảm (`Macro-F1 6 lớp`, trung bình 3 mô hình Boosting)**:
  - Chiều **`CIC → LYCOS`**: Macro-F1(6) từ **`88.91%–89.29%`** (CIC nội miền 64) và **`98.73%–99.27%`** (LYCOS nội miền 64) tụt xuống **`59.02%–62.19%`** (giảm trung bình **`-28.15 pp`** so với nguồn CIC nội miền 64); MCC xuống **`16.21%–67.14%`**; FPR = **`0.0018%–0.0229%`**.
  - Chiều **`LYCOS → CIC`**: Macro-F1(6) từ **`98.73%–99.27%`** (LYCOS nội miền 64) tụt xuống **`21.85%–35.11%`** (giảm trung bình **`-69.34 pp`** so với nguồn LYCOS nội miền 64); MCC xuống **`36.07%–42.41%`**; FPR = **`0.0722%–2.9332%`**.
- **Bằng chứng nguyên nhân trên `X_train` (0 rò rỉ tập test)**:
  1. Trong `64` đặc trưng chung vẫn còn **`20`** đặc trưng bị lỗi công thức CICFlowMeter (`flag_buggy=True` ở T07: `Packet Length Mean/Std/Var` chia `N+1`, `Subflow* == Total`, `Down/Up Ratio` cắt nguyên, `SYN Flag Count == Fwd PSH Flags`, tràn âm `Fwd/Bwd Header Length` & `Flow Duration/IAT`).
  2. **Lệch ngữ nghĩa cờ TCP giữa hai trình trích xuất**: có **`6`** cột cờ TCP mà CICFlowMeter xuất giá trị nhị phân `(0, 1)` (`max <= 1`) trong khi LycoSTand xuất số lượng gói tin thực (`max >> 1`): `Fwd PSH Flags`/`fwd_flag_psh` (CIC max=1, LYCOS max=1589), `SYN Flag Count`/`flag_SYN` (CIC max=1, LYCOS max=52), `PSH Flag Count`/`flag_psh` (CIC max=1, LYCOS max=9861), `ACK Flag Count`/`flag_ack` (CIC max=1, LYCOS max=511681), `CWE Flag Count`/`flag_cwr` (CIC max=0, LYCOS max=4), `ECE Flag Count`/`flag_ece` (CIC max=1, LYCOS max=2).
  3. **Tỷ trọng độ quan trọng (`gain`, seed=42) đặt vào nhóm đặc trưng lỗi & cờ lệch ngữ nghĩa**:
     - `XGBoost_CIC_64`: `20` đặc trưng lỗi T07 = **`25.47%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`7.81%`** gain.
     - `LightGBM_CIC_64`: `20` đặc trưng lỗi T07 = **`11.14%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`3.72%`** gain.
     - `CatBoost_CIC_64`: `20` đặc trưng lỗi T07 = **`43.01%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`2.42%`** gain.
     - `XGBoost_LYCOS_64`: `20` đặc trưng lỗi T07 = **`50.88%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`5.50%`** gain.
     - `LightGBM_LYCOS_64`: `20` đặc trưng lỗi T07 = **`45.76%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`12.92%`** gain.
     - `CatBoost_LYCOS_64`: `20` đặc trưng lỗi T07 = **`47.03%`** gain; `6` cờ TCP nhị phân-vs-đếm = **`3.49%`** gain.

## 7. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên
- Ổn định số học trên **`30/30`** mô hình (`completed_all_rounds = True`): **`0`** NaN/Inf; **`0`** lá `|value| > 50` trên `LightGBM` (`10/10`), `CatBoost` (`10/10`) và `XGBoost LYCOS` (`5/5`); riêng `XGBoost CIC_64` có `1/40,088` lá mang giá trị `+56.060566` (`min_leaf = -46.958588`, lặp tất định qua 5 seed → `5` lá tổng cộng), hoàn toàn hữu hạn và khớp mức `max_leaf = +51.8081` của chính `XGBoost CIC` gốc ở `T10` (không phải tràn/bùng nổ số học).
- Nhất quán nội bộ `Accuracy/Precision/Recall/F1/MCC` trên **`60/60`** lần đánh giá: **`all_consistent = True`**, `max_abs_diff = 2.22e-16` (`< 1e-9`).
- Thời gian chạy: **`2822.66s`**, RAM đỉnh: **`3255.91 MiB`**, tệp nhãn nén `data/processed/t16_aux/t16_test_ypred.npz`: **`0.4 MiB`** (`sha256=decd0c1c`).
- Tổng đĩa `data/raw + data/processed`: **`5.484 / 10.0 GB`** (`<= 10 GB`: `True`), ổ `D:` còn trống: **`24.517 GB`** (`>= 20.0 GB`: `True`).

## 8. Điểm dừng CHECKPOINT T16 — Câu hỏi cần người dùng duyệt
1. Xác nhận **PASS** cho cả 3 tiêu chí ACCEPTANCE (AC1 bảng cross-dataset đầy đủ + theo lớp; AC2 danh sách 15 đặc trưng bị loại; AC3 kết luận khách quan về suy giảm khi triển khai thực tế)?
2. Chốt kết luận AC3 để đưa vào bảng tổng hợp & chỉnh sửa báo cáo tại `SHOR-23` (`T22`)?
3. Cho phép chuyển `SHOR-17` sang `Done` (sau khi đồng bộ comment Jira từ `results/T16/jira_checkpoint_comment.md`) và tiếp tục `SHOR-18` (`T17` — Tính TreeSHAP)?
