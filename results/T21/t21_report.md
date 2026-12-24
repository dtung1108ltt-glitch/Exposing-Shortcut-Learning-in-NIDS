# T21 (SHOR-22): Độ ổn định giải thích TreeSHAP giữa các mô hình và giữa các seed (RQ3)

- **Thời điểm hoàn tất:** `2026-12-24T22:38:51+07:00` | **Thời gian chạy:** `20.48s` | **Peak RAM:** `1064.81 MiB`
- **Ngân sách đĩa:** `6.456 / 10.0 GiB` (0 bản sao `.npy` mới) | **Ổ `D:` trống:** `22.515 GiB`
- **Nhất quán với T18:** `max|err| = 2.22e-16` | **Kiểm tra hợp lệ Jaccard@Top-10:** `100%` hợp lệ `k/(20-k)` trên toàn bộ `6` cặp chính, `150` cặp cross-seed, `60` cặp intra-seed và `6,000` lượt bootstrap (`0` đồng hạng tại ranh giới hạng 10/11).
- **Quy ước kế thừa T17/T18:** Dùng `mean_{i,c}(|S_merged|)` trên mẫu kiểm thử phân tầng `N=20,000` (5 seed `42..46`), gộp có dấu đúng 3 cặp cột trùng CIC (`67` đặc trưng CIC vs `73` đặc trưng LYCOS; `lycos_is_buggy=False` tuân thủ T16 A.5). Spearman `ρ` tính qua `scipy.stats.spearmanr` (midrank chuẩn cho các đặc trưng SHAP=0 ở đuôi: CIC `5–9` cột, LYCOS `3–4` cột).

## 1. Kiểm chứng & Khép mục `F4`: Vì sao các giá trị `†` (`0,50`, `0,75`, `0,85`) bất khả thi toán học

Với hai tập Top-10 có lực lượng $|A| = |B| = 10$ và số phần tử chung $k = |A \cap B| \in \{0, 1, \dots, 10\}$, hệ số Jaccard chỉ có thể nhận **đúng 11 giá trị hữu tỷ rời rạc**:

$$J@10(A, B) = \frac{k}{20 - k} \in \left\{ \frac{0}{20}=0.0000,\ \frac{1}{19}=0.0526,\ \frac{2}{18}=0.1111,\ \frac{3}{17}=0.1765,\ \frac{4}{16}=0.2500,\ \frac{5}{15}=0.3333,\ \frac{6}{14}=0.4286,\ \frac{7}{13}=0.5385,\ \frac{8}{12}=0.6667,\ \frac{9}{11}=0.8182,\ \frac{10}{10}=1.0000 \right\}$$

| Giá trị `†` trong báo cáo gốc | Hợp lệ cho Top-10? | $k$ suy ra từ $k/(20-k)$ | Hai giá trị hợp lệ kề cận |
|---:|:---:|---:|---|
| **`0.50`** | **KHÔNG** | `6.6667` (không nguyên) | `6/14 = 0.4286` và `7/13 = 0.5385` |
| **`0.75`** | **KHÔNG** | `8.5714` (không nguyên) | `8/12 = 0.6667` và `9/11 = 0.8182` |
| **`0.85`** | **KHÔNG** | `9.1892` (không nguyên) | `9/11 = 0.8182` và `10/10 = 1.0000` |

-> **Kết luận `F4`:** Xác nhận 100% cả ba giá trị `†` (`0,50`, `0,75`, `0,85`) **không phải giá trị hợp lệ** cho Jaccard@Top-10 của một cặp mô hình và đã được thay hoàn toàn bằng kết quả đo thật ở Mục 2 (đồng thời ghi `DISCREPANCY-T21-F4-INVALID-JACCARD` chuyển SHOR-23/T22 cập nhật Chương 4).

## 2. Bảng RQ3 chính: Độ ổn định liên mô hình (`Spearman ρ` & `Jaccard@Top-10`, 95% Bootstrap CI `B=1,000`)

> *Ghi chú bất định:* `[Boot 95% CI]` là khoảng tin cậy bootstrap ghép cặp theo `N=20,000` hàng mẫu SHAP (`B=1,000`, `seed=42` CIC / `seed=43` LYCOS) trên vector tầm quan trọng trung bình 5 seed; cột `Cross-seed (25 cặp)` báo cáo `mean ± std` (và `[min, max]`) khi ghép mọi cặp seed `(s1, s2)` trong `{42..46}` (lưu ý XGBoost GPU tất định nên các cặp chứa XGBoost có 5 cặp thực độc lập, còn `LGB vs CB` có 25 cặp thực). Cột `Feat-Boot ρ 95% CI` là độ nhạy bootstrap theo đặc trưng.

| Bộ dữ liệu | Cặp mô hình | Spearman `ρ` [Sample Boot 95% CI] | Feat-Boot `ρ` 95% CI | Cross-seed `ρ` (Mean±Std) | Jaccard@Top-10 (`k/u`) [Sample Boot 95% CI] | Cross-seed `J@10` (Mean±Std [min–max]) | Số đặc trưng chung thuộc nhóm lỗi T07 / đối ứng sạch |
|---|---|---:|---:|---:|---:|---:|---:|
| CIC-IDS2017 | **XGB vs LGB** | **0.9109** [0.9080, 0.9120] | [0.8343, 0.9543] | 0.9018 ± 0.0099 | **0.6667** (`8/12`) [0.6667, 0.6667] | 0.6410 ± 0.0523 [0.538–0.667] | 3/8 |
| CIC-IDS2017 | **XGB vs CB** | **0.8407** [0.8385, 0.8430] | [0.7374, 0.8977] | 0.8069 ± 0.0214 | **0.4286** (`6/14`) [0.4286, 0.4286] | 0.3905 ± 0.0476 [0.333–0.429] | 1/6 |
| CIC-IDS2017 | **LGB vs CB** | **0.8214** [0.8163, 0.8219] | [0.7093, 0.8858] | 0.7811 ± 0.0271 | **0.4286** (`6/14`) [0.4286, 0.4286] | 0.4399 ± 0.0698 [0.333–0.667] | 1/6 |
| **CIC-IDS2017** | **Trung bình 3 cặp** | **0.8577** [0.8549, 0.8585] | — | 0.8299 | **0.5079** [0.5079, 0.5079] | 0.4905 | — |
| LYCOS-IDS2017 | **XGB vs LGB** | **0.8179** [0.8168, 0.8204] | [0.6748, 0.9123] | 0.7972 ± 0.0104 | **0.6667** (`8/12`) [0.6667, 0.6667] | 0.5678 ± 0.0920 [0.429–0.667] | 4/8 |
| LYCOS-IDS2017 | **XGB vs CB** | **0.6603** [0.6574, 0.6610] | [0.4529, 0.8090] | 0.6584 ± 0.0281 | **0.2500** (`4/16`) [0.2500, 0.2500] | 0.2833 ± 0.0417 [0.250–0.333] | 2/4 |
| LYCOS-IDS2017 | **LGB vs CB** | **0.6813** [0.6775, 0.6821] | [0.5054, 0.8030] | 0.6650 ± 0.0231 | **0.3333** (`5/15`) [0.3333, 0.3333] | 0.2745 ± 0.0543 [0.176–0.333] | 2/5 |
| **LYCOS-IDS2017** | **Trung bình 3 cặp** | **0.7199** [0.7178, 0.7206] | — | 0.7069 | **0.4167** [0.4167, 0.4167] | 0.3752 | — |

### Chênh lệch `Δ = LYCOS − CIC` (Bootstrap 95% CI độc lập, `B=1,000`)

| Cặp mô hình | `Δ Spearman ρ` [95% Boot CI] | `Δ Kendall τ-b` | `Δ Jaccard@Top-10` [95% Boot CI] | `Δ overlap k` | Kết luận chiều |
|---|---:|---:|---:|---:|---|
| **XGB vs LGB** | **-0.0930** [-0.0940, -0.0891] | -0.1148 | **0.0000** [0.0000, 0.0000] | 0.00 | ρ: CIC cao hơn; J@10: CI cắt 0 |
| **XGB vs CB** | **-0.1803** [-0.1842, -0.1784] | -0.1608 | **-0.1786** [-0.1786, -0.1786] | -2.00 | ρ: CIC cao hơn; J@10: CIC cao hơn |
| **LGB vs CB** | **-0.1400** [-0.1430, -0.1356] | -0.1272 | **-0.0952** [-0.0952, -0.0952] | -1.00 | ρ: CIC cao hơn; J@10: CIC cao hơn |
| **Mean (3 pairs)** | **-0.1378** [-0.1396, -0.1352] | -0.1342 | **-0.0913** [-0.0913, -0.0913] | -1.00 | ρ: CIC cao hơn; J@10: CIC cao hơn |

## 3. Mốc đối chiếu nội bộ cùng thuật toán giữa các seed (`C(5,2) = 10` cặp seed `42..46`)

> **Lưu ý bắt buộc về XGBoost (kế thừa T17–T20):** Vì `tree_method='hist'` trên CUDA với `subsample=1.0, colsample_bytree=1.0` cho ra 5 mô hình giống hệt từng byte qua các seed `42..46`, giá trị `ρ = 1.0000` và `J@10 = 1.0000` của XGBoost phản ánh **tính tất định GPU**, KHÔNG phải độ ổn định ngẫu nhiên. **LightGBM** và **CatBoost** mới là mốc trần ổn định ngẫu nhiên thực sự trong cùng thuật toán.

| Bộ dữ liệu | Mô hình | Số cặp seed | GPU tất định? | Intra Spearman `ρ` (Mean±Std [min–max]) | Intra `ρ` Boot 95% CI | Intra `J@10` (Mean±Std [min–max]) | Intra `J@10` Boot 95% CI |
|---|---|---:|:---:|---:|---:|---:|---:|
| CIC-IDS2017 | **XGBoost** | 10 | **Có [det.]** | **1.0000** ± 0.0000 [1.0000–1.0000] | [1.0000, 1.0000] | **1.0000** ± 0.0000 [1.000–1.000] | [1.0000, 1.0000] |
| CIC-IDS2017 | **LightGBM** | 10 | Không | **0.9762** ± 0.0075 [0.9614–0.9897] | [0.9752, 0.9763] | **0.7667** ± 0.1610 [0.667–1.000] | [0.7538, 0.7667] |
| CIC-IDS2017 | **CatBoost** | 10 | Không | **0.9143** ± 0.0115 [0.8944–0.9358] | [0.9138, 0.9163] | **0.6841** ± 0.0812 [0.538–0.818] | [0.6841, 0.7273] |
| LYCOS-IDS2017 | **XGBoost** | 10 | **Có [det.]** | **1.0000** ± 0.0000 [1.0000–1.0000] | [1.0000, 1.0000] | **1.0000** ± 0.0000 [1.000–1.000] | [1.0000, 1.0000] |
| LYCOS-IDS2017 | **LightGBM** | 10 | Không | **0.9708** ± 0.0084 [0.9595–0.9878] | [0.9705, 0.9713] | **0.7758** ± 0.1090 [0.667–1.000] | [0.7273, 0.7758] |
| LYCOS-IDS2017 | **CatBoost** | 10 | Không | **0.8881** ± 0.0179 [0.8629–0.9125] | [0.8872, 0.8889] | **0.5220** ± 0.1090 [0.429–0.667] | [0.5220, 0.5220] |

## 4. Danh sách đặc trưng Top-10 đồng thuận của từng cặp mô hình (5-seed mean)

- **CIC-IDS2017 — XGB vs LGB (`J@10 = 0.6667 = 8/12`):** Chung (8): `Init_Win_bytes_forward; Bwd Packets/s; Init_Win_bytes_backward; Flow IAT Min; min_seg_size_forward; Bwd Packet Length Mean; PSH Flag Count; Flow IAT Max`.
- **CIC-IDS2017 — XGB vs CB (`J@10 = 0.4286 = 6/14`):** Chung (6): `Init_Win_bytes_forward; Init_Win_bytes_backward; min_seg_size_forward; Bwd Packets/s; PSH Flag Count; Bwd Packet Length Mean`.
- **CIC-IDS2017 — LGB vs CB (`J@10 = 0.4286 = 6/14`):** Chung (6): `Init_Win_bytes_forward; Init_Win_bytes_backward; min_seg_size_forward; Bwd Packet Length Mean; Bwd Packets/s; PSH Flag Count`.
- **LYCOS-IDS2017 — XGB vs LGB (`J@10 = 0.6667 = 8/12`):** Chung (8): `bwd_pkt_len_std; pkt_len_mean; fwd_pkt_hdr_len_min; fwd_pkt_per_s; flow_duration; flag_rst; bwd_tcp_init_win_bytes; fwd_iat_min`.
- **LYCOS-IDS2017 — XGB vs CB (`J@10 = 0.2500 = 4/16`):** Chung (4): `fwd_pkt_hdr_len_min; bwd_pkt_len_std; bwd_tcp_init_win_bytes; pkt_len_mean`.
- **LYCOS-IDS2017 — LGB vs CB (`J@10 = 0.3333 = 5/15`):** Chung (5): `bwd_pkt_len_std; pkt_len_mean; bwd_tcp_init_win_bytes; fwd_pkt_hdr_len_min; fwd_tcp_init_win_bytes`.

## 5. Kiểm tra độ nhạy: Không gian đặc trưng (`Primary 67/73` vs `Matched-64` vs `Raw-70`) & Ngưỡng `Top-K` (`5/10/15`)

| Không gian | Bộ dữ liệu | Cặp | Số cột | Spearman `ρ` | Kendall `τ-b` | `J@Top-5` | `J@Top-10` | `J@Top-15` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `primary_full_merged` | CIC-IDS2017 | Mean (3 pairs) | 67 | 0.8577 | 0.6870 | 0.4484 | **0.5079** | 0.5526 |
| `primary_full_merged` | LYCOS-IDS2017 | Mean (3 pairs) | 73 | 0.7199 | 0.5527 | 0.1574 | **0.4167** | 0.3655 |
| `sensitivity_matched_64` | CIC-IDS2017 | XGB vs LGB | 64 | 0.9083 | 0.7632 | 0.6667 | 0.6667 (`8/12`) | 0.5789 |
| `sensitivity_matched_64` | CIC-IDS2017 | XGB vs CB | 64 | 0.8304 | 0.6497 | 0.4286 | 0.4286 (`6/14`) | 0.5000 |
| `sensitivity_matched_64` | CIC-IDS2017 | LGB vs CB | 64 | 0.8161 | 0.6293 | 0.2500 | 0.4286 (`6/14`) | 0.5000 |
| `sensitivity_matched_64` | CIC-IDS2017 | Mean (3 pairs) | 64 | 0.8516 | 0.6808 | 0.4484 | **0.5079** | 0.5263 |
| `sensitivity_matched_64` | LYCOS-IDS2017 | XGB vs LGB | 64 | 0.7849 | 0.6115 | 0.1111 | 0.6667 (`8/12`) | 0.4286 |
| `sensitivity_matched_64` | LYCOS-IDS2017 | XGB vs CB | 64 | 0.5760 | 0.4265 | 0.2500 | 0.3333 (`5/15`) | 0.2500 |
| `sensitivity_matched_64` | LYCOS-IDS2017 | LGB vs CB | 64 | 0.6084 | 0.4446 | 0.1111 | 0.3333 (`5/15`) | 0.3636 |
| `sensitivity_matched_64` | LYCOS-IDS2017 | Mean (3 pairs) | 64 | 0.6564 | 0.4942 | 0.1574 | **0.4444** | 0.3474 |
| `sensitivity_raw_unmerged` | CIC-IDS2017 | Mean (3 pairs) | 70 | 0.8178 | 0.6608 | 0.4484 | **0.4444** | 0.5526 |
| `sensitivity_raw_unmerged` | LYCOS-IDS2017 | Mean (3 pairs) | 73 | 0.7199 | 0.5527 | 0.1574 | **0.4167** | 0.3655 |

## 6. Phân rã ổn định theo 6 lớp (chẩn đoán thứ cấp)

| Lớp | CIC XGB–LGB (`ρ` / `J@10`) | CIC XGB–CB (`ρ` / `J@10`) | CIC LGB–CB (`ρ` / `J@10`) | LYC XGB–LGB (`ρ` / `J@10`) | LYC XGB–CB (`ρ` / `J@10`) | LYC LGB–CB (`ρ` / `J@10`) |
|---|---|---|---|---|---|---|
| **Benign** | 0.787 / 0.250 (4/16) | 0.749 / 0.333 (5/15) | 0.780 / 0.176 (3/17) | 0.682 / 0.429 (6/14) | 0.655 / 0.176 (3/17) | 0.620 / 0.176 (3/17) |
| **DoS/DDoS** | 0.895 / 0.538 (7/13) | 0.830 / 0.538 (7/13) | 0.769 / 0.429 (6/14) | 0.811 / 0.429 (6/14) | 0.768 / 0.429 (6/14) | 0.735 / 0.333 (5/15) |
| **PortScan** | 0.877 / 0.429 (6/14) | 0.622 / 0.333 (5/15) | 0.651 / 0.250 (4/16) | 0.886 / 0.429 (6/14) | 0.569 / 0.250 (4/16) | 0.595 / 0.111 (2/18) |
| **Brute Force** | 0.864 / 0.250 (4/16) | 0.636 / 0.333 (5/15) | 0.638 / 0.250 (4/16) | 0.861 / 0.429 (6/14) | 0.474 / 0.176 (3/17) | 0.588 / 0.111 (2/18) |
| **Web Attack** | 0.871 / 0.538 (7/13) | 0.691 / 0.429 (6/14) | 0.644 / 0.429 (6/14) | 0.733 / 0.250 (4/16) | 0.757 / 0.250 (4/16) | 0.559 / 0.053 (1/19) |
| **Bot** | 0.852 / 0.818 (9/11) | N/A (CB Bot=0) | N/A (CB Bot=0) | 0.755 / 0.250 (4/16) | N/A (CB Bot=0) | N/A (CB Bot=0) |

## 7. Kết luận khách quan cho RQ3 & Ghi nhận DISCREPANCY (chuyển SHOR-23/T22)

1. **Thay thế hoàn toàn số `†` và khép `F4`:** Cả ba giá trị `0,50`, `0,75`, `0,85` trong báo cáo gốc đều bất khả thi toán học cho Jaccard@Top-10. Giá trị thực đo 5-seed mean trên không gian chuẩn T18 đạt trung bình 3 cặp: **CIC-IDS2017** `ρ = 0.8577` `[0.8549, 0.8585]`, `J@10 = 0.5079` `[0.5079, 0.5079]`; **LYCOS-IDS2017** `ρ = 0.7199` `[0.7178, 0.7206]`, `J@10 = 0.4167` `[0.4167, 0.4167]`.
2. **Bác bỏ giả thuyết RQ3 gốc (`Δ = LYCOS − CIC` đều âm trên toàn bộ 3 cặp về `ρ` và 2/3 cặp về `J@10`):** Trung bình 3 cặp **giảm** khi chuyển từ CIC sang LYCOS: `Δρ = -0.1378` `[-0.1396, -0.1352]` và `ΔJ@10 = -0.0913` `[-0.0913, -0.0913]`. Chiều ngược này **bền vững trên mọi kiểm tra độ nhạy**: trên không gian đối xứng **Matched-64** (`64 vs 64`) chênh lệch thậm chí rộng hơn (`ρ`: `0.8516` vs `0.6564`, `Δ = -0.1952`; `J@10`: `0.5079` vs `0.4444`), và giữ nguyên ở `Top-5` (`0.4484` vs `0.1574`) lẫn `Top-15` (`0.5526` vs `0.3655`). **Diễn giải cơ chế:** Trên CIC-IDS2017, 3 mô hình đồng loạt hội tụ vào một nhóm hẹp các đặc trưng đường tắt/cửa sổ chi phối (`Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward`, `Bwd Packets/s`, `PSH Flag Count`, `Bwd Packet Length Mean` — cả 6 cột đều nằm chung Top-10 của 3/3 mô hình), tạo ra **hội tụ giả tạo nhờ đường tắt chung**. Khi loại bỏ lỗi CICFlowMeter trên LYCOS-IDS2017, nhiều đặc trưng sạch tương quan cao cùng đạt năng lực phân tách gần hoàn hảo (~99% Macro-F1), làm xuất hiện **hiệu ứng Rashomon** — mỗi kiến trúc cây (cây đối xứng CatBoost so với cây bất đối xứng XGBoost/LightGBM) chọn một tập con đặc trưng sạch khác nhau mà vẫn đạt độ chính xác cao hơn.
3. **So sánh liên mô hình với mốc nội bộ cùng thuật toán (`C(5,2)=10` cặp seed `42..46`):** Độ ổn định nội bộ ngẫu nhiên của **LightGBM** (`ρ = 0.9762 ± 0.0075` CIC; `0.9708 ± 0.0084` LYCOS; `J@10 = 0.7667` / `0.7758`) và **CatBoost** (`ρ = 0.9143 ± 0.0115` CIC; `0.8881 ± 0.0179` LYCOS; `J@10 = 0.6841` / `0.5220`) đều cao hơn rõ rệt so với độ đồng thuận liên mô hình (`ρ = 0.6603–0.9109`, `J@10 = 0.2500–0.6667`). Đáng chú ý, ngay cả độ ổn định nội bộ `J@10` của CatBoost cũng giảm từ `0.6841` (CIC) xuống `0.5220` (LYCOS), củng cố trực tiếp cơ chế hiệu ứng Rashomon trên không gian đặc trưng sạch tương quan cao (XGBoost `1.0000` là tất định GPU, không dùng làm bằng chứng ổn định ngẫu nhiên).
4. **Hai DISCREPANCY đã ghi nhận chuyển SHOR-23/T22:** `DISCREPANCY-T21-F4-INVALID-JACCARD` (xác nhận `0,50/0,75/0,85` sai toán học và thay bằng giá trị thực đo) và `DISCREPANCY-T21-RQ3-DIRECTION-AND-MAGNITUDE` (bác bỏ giả thuyết RQ3 ban đầu: CIC có độ đồng thuận SHAP cao hơn LYCOS trên 3/3 cặp về Spearman và 2/3 cặp về Jaccard@Top-10; chuyển T22 viết lại Chương 4).

## 8. Danh mục biểu đồ 300 DPI (`results/T21/plots/`)

| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |
|---|---|---:|---:|---|
| `results/T21/plots/rq3_stability_comparison_cic_vs_lycos.png` | `rq3_stability_comparison_cic_vs_lycos` | 300 | 373.2 | `37f9f927` |
| `results/T21/plots/rq3_inter_vs_intra_stability_matrix.png` | `rq3_inter_vs_intra_stability_matrix` | 300 | 426.8 | `3a777584` |
| `results/T21/plots/rq3_top10_overlap_and_rank_scatter.png` | `rq3_top10_overlap_and_rank_scatter` | 300 | 935.4 | `7ceb0ef0` |
| `results/T21/plots/rq3_bootstrap_distributions_and_sensitivity.png` | `rq3_bootstrap_distributions_and_sensitivity` | 300 | 440.3 | `78b04ff4` |
