# Báo cáo Thí nghiệm Liên bộ dữ liệu (Cross-dataset) — T16 (`SHOR-17`, CHECKPOINT chờ duyệt lại sau Phần A & B)

- **Thời điểm cập nhật báo cáo**: `2026-12-17T09:01:01+07:00` (không huấn luyện lại 30 mô hình 64 đặc trưng gốc chạy lúc `2026-12-17T08:08:30+07:00`).
- **Giao thức không gian đặc trưng chung (64 đặc trưng)**: Chỉ sử dụng đúng **`64`** đặc trưng ánh xạ `1-1` từ từ điển `T07` (`results/T07/mapping.csv`, `mapping_status == 'mapped_1to1'`), giữ đúng thứ tự cột đối ứng giữa `CIC-IDS2017` và `LYCOS-IDS2017`, xác nhận `0` cột định danh (`assert_no_identifiers`).
- **Chống rò rỉ & tính công bằng**: Huấn luyện `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed cố định (`42–46`) = **`30`** mô hình trên đúng tập `Train` theo ranh giới thời gian `T08` (`CIC train = 2,015,950`, `LYCOS train = 1,469,987`), `0` chọn siêu tham số theo tập test. Đánh giá trên cả tập `Test` cùng miền (`in_domain_64`) lẫn tập `Test` chéo miền (`cross_dataset`: `LYCOS test = 367,500`, `CIC test = 503,991`).
- **Nguồn gốc siêu tham số và xác nhận không dùng tập test (Mục A.6)**:
  - **XGBoost (`SHOR-11/T10`)**: giữ nguyên 100% siêu tham số ticket (`max_depth=6, learning_rate=0.1, n_estimators=300, objective=multi:softprob, subsample=1.0, colsample_bytree=1.0, tree_method=hist, device=cuda`).
  - **LightGBM (`SHOR-12/T11`)**: giữ nguyên 100% 4 siêu tham số ticket (`num_leaves=31, learning_rate=0.05, n_estimators=400, boosting_type=gbdt`) và bổ sung 3 tham số ổn định số học (`reg_lambda=1.0, max_delta_step=1.0, min_sum_hessian_in_leaf=1.0`) đã được người dùng phê duyệt tại `SHOR-12` (Jira `commentId=10034` & `10035`, `agent_log.txt` dòng 291 & 296). Quyết định dựa hoàn toàn trên **kiểm kê giá trị lá của mô hình sau huấn luyện** (`training_only_detectable=True`, lưu nguyên trạng tại `results/T11_default_unstable/discrepancy_lgb_explosion.json`, `sha256=4ba9065f`): bản mặc định LightGBM 4.7.0 (`reg_lambda=0.0, max_delta_step=0.0, min_sum_hessian_in_leaf=1e-3`) bùng nổ bước Newton tới `±3.22e7` trên `10/10` mô hình (`12,023–18,716` lá `|value| > 50`) và dừng sớm tràn số trên `2/10` mô hình (`2,370/2,400` và `1,920/2,400` cây). Ba giá trị bổ sung khớp điều chuẩn mặc định của XGBoost và chặn biên bước lá.
  - **CatBoost (`SHOR-13/T12`)**: giữ nguyên 100% siêu tham số ticket (`depth=6, iterations=500, loss_function=MultiClass, l2_leaf_reg=3.0`) và cố định `learning_rate=0.1` theo phê duyệt phương án `(b)` của người dùng tại `SHOR-13` (Jira `commentId=10040`, `agent_log.txt` dòng 344). Quyết định dựa hoàn toàn trên **kiểm kê giá trị lá của mô hình sau huấn luyện** (`training_only_detectable=True`, lưu nguyên trạng tại `results/T12_default_auto_lr/discrepancy_cb_leaf_overshoot.json`, `sha256=c8d1e405`) và đối xứng giữa các thuật toán: do ticket không chỉ định `lr`, CatBoost GPU tự chọn `lr=0.5` (gấp 5× XGBoost và 10× LightGBM), gây `77/1,920,000` lá `|value| > 50` trên `7/10` mô hình (`max |leaf| = 655.67`); cố định `lr=0.1` khớp với XGBoost T10 và triệt tiêu hoàn toàn tràn lá (`0/1,920,000` lá `>50`).
  - **Xác nhận bằng văn bản**: Các tham số trên của LightGBM và CatBoost **KHÔNG được chọn dựa trên tập test** (không tìm kiếm lưới, không tối ưu theo chỉ số test; chỉ áp một cấu hình cố định duy nhất dựa trên kiểm kê tràn lá tập huấn luyện và đối xứng chuẩn với XGBoost T10, được duyệt trước khi chạy lại).

## 1. Bảng kết quả Cross-Dataset 2×2 trên 64 đặc trưng (AC1)

> **Quy ước báo cáo CI (Mục A.1) & tính tất định XGBoost (Mục A.2)**:
> - Mọi cột `mean ± std` được tính qua **5 seed cố định (`42–46`)**. KHÔNG đặt CI bootstrap của `seed 42` cạnh `mean` trong cùng một ô vì chúng khác nguồn.
> - Hai nguồn CI được tách cột riêng biệt: **(i)** `CI 95% bootstrap gộp 5 seed` tính bằng bootstrap phân tầng (`n = 1,000, seed = 42`) trên **tổng nguyên 5 ma trận nhầm lẫn của 5 seed** (`5 × N_test` dự đoán); **(ii)** `CI bootstrap của seed 42 (không phải của giá trị trung bình)` tính trên ma trận nhầm lẫn riêng của `seed = 42` (`N_test` mẫu).
> - **Lưu ý XGBoost (`std = 0.00%`)**: XGBoost chạy với `subsample = 1.0`, `colsample_bytree = 1.0`, `tree_method = 'hist'` trên GPU (thuật toán tất định hoàn toàn), nên cả 5 seed `42–46` tạo ra đúng cùng một mô hình và mọi ô đều có `std = 0.00%`. **Không dùng `std = 0.00%` của XGBoost làm bằng chứng về độ ổn định.**

### 1a. Hiệu năng tổng thể (`Macro-F1`, `MCC`, `Accuracy`, đối chiếu nội miền 64 và T14 full)

| Mô hình | Chiều (`Train → Test`) | Chế độ | `Macro-F1 (6)` (`mean ± std`, 5 seed) | `Macro-F1 (6)` CI 95% bootstrap gộp 5 seed | `Macro-F1 (6)` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Macro-F1 (5 bỏ Bot)` (`mean ± std`, 5 seed) | `MCC` (`mean ± std`, 5 seed) | `MCC` CI 95% bootstrap gộp 5 seed | `MCC` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Accuracy` (`mean ± std`, 5 seed) | Δ `F1(6)` vs Nguồn nội miền (64) | Δ `F1(6)` vs Đích nội miền (64) | T14 Đích (full) `F1(6)` |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **XGBoost** | `CIC->CIC` | `in_domain_64` | **88.91% ± 0.00%** | `[88.74%, 89.08%]` | `[88.57%, 89.27%]` | 98.56% ± 0.00% | 99.21% ± 0.00% | `[99.19%, 99.23%]` | `[99.17%, 99.25%]` | 99.71% ± 0.00% | +0.00 pp | +0.00 pp | 89.81% |
| **XGBoost** | `CIC->LYCOS` | `cross_dataset` | **62.19% ± 0.00%** | `[61.90%, 62.47%]` | `[61.52%, 62.83%]` | 56.88% ± 0.00% | 16.21% ± 0.00% | `[16.13%, 16.29%]` | `[16.04%, 16.39%]` | 76.66% ± 0.00% | -26.72 pp | -36.54 pp | 98.83% |
| **XGBoost** | `LYCOS->LYCOS` | `in_domain_64` | **98.73% ± 0.00%** | `[98.56%, 98.91%]` | `[98.30%, 99.08%]` | 98.95% ± 0.00% | 99.86% ± 0.00% | `[99.85%, 99.87%]` | `[99.84%, 99.88%]` | 99.94% ± 0.00% | +0.00 pp | +0.00 pp | 98.83% |
| **XGBoost** | `LYCOS->CIC` | `cross_dataset` | **21.85% ± 0.00%** | `[21.72%, 21.99%]` | `[21.58%, 22.18%]` | 26.22% ± 0.00% | 36.07% ± 0.00% | `[35.96%, 36.19%]` | `[35.82%, 36.32%]` | 81.45% ± 0.00% | -76.88 pp | -67.06 pp | 89.81% |
| **LightGBM** | `CIC->CIC` | `in_domain_64` | **89.29% ± 0.87%** | `[89.06%, 89.36%]` | `[89.91%, 90.62%]` | 98.81% ± 0.07% | 99.23% ± 0.13% | `[99.21%, 99.25%]` | `[99.32%, 99.39%]` | 99.72% ± 0.05% | +0.00 pp | +0.00 pp | 88.81% |
| **LightGBM** | `CIC->LYCOS` | `cross_dataset` | **59.02% ± 4.25%** | `[59.33%, 59.74%]` | `[57.66%, 58.16%]` | 70.60% ± 5.08% | 54.38% ± 14.13% | `[55.31%, 55.49%]` | `[50.32%, 50.78%]` | 84.43% ± 3.73% | -30.27 pp | -40.15 pp | 99.19% |
| **LightGBM** | `LYCOS->LYCOS` | `in_domain_64` | **99.17% ± 0.05%** | `[99.05%, 99.28%]` | `[98.95%, 99.43%]` | 99.07% ± 0.06% | 99.88% ± 0.01% | `[99.87%, 99.89%]` | `[99.88%, 99.91%]` | 99.95% ± 0.00% | +0.00 pp | +0.00 pp | 99.19% |
| **LightGBM** | `LYCOS->CIC` | `cross_dataset` | **35.11% ± 3.05%** | `[35.04%, 35.60%]` | `[36.47%, 37.70%]` | 42.13% ± 3.66% | 42.41% ± 10.17% | `[43.11%, 43.32%]` | `[48.50%, 48.92%]` | 82.83% ± 1.98% | -64.06 pp | -54.18 pp | 88.81% |
| **CatBoost** | `CIC->CIC` | `in_domain_64` | **89.10% ± 1.15%** | `[88.75%, 89.10%]` | `[89.68%, 90.49%]` | 98.21% ± 0.17% | 99.16% ± 0.23% | `[99.14%, 99.18%]` | `[99.30%, 99.37%]` | 99.69% ± 0.08% | +0.00 pp | +0.00 pp | 89.51% |
| **CatBoost** | `CIC->LYCOS` | `cross_dataset` | **61.63% ± 2.99%** | `[61.53%, 62.11%]` | `[61.55%, 62.21%]` | 73.48% ± 3.39% | 67.14% ± 8.45% | `[67.29%, 67.43%]` | `[68.76%, 69.07%]` | 88.03% ± 2.66% | -27.47 pp | -37.64 pp | 99.11% |
| **CatBoost** | `LYCOS->LYCOS` | `in_domain_64` | **99.27% ± 0.03%** | `[99.16%, 99.37%]` | `[99.06%, 99.51%]` | 99.19% ± 0.04% | 99.87% ± 0.01% | `[99.86%, 99.88%]` | `[99.86%, 99.90%]` | 99.95% ± 0.00% | +0.00 pp | +0.00 pp | 99.11% |
| **CatBoost** | `LYCOS->CIC` | `cross_dataset` | **32.19% ± 6.80%** | `[34.58%, 35.31%]` | `[39.36%, 40.12%]` | 38.62% ± 8.16% | 41.57% ± 8.65% | `[41.83%, 42.08%]` | `[39.23%, 39.78%]` | 82.34% ± 1.88% | -67.08 pp | -56.91 pp | 89.51% |

### 1b. Tỷ lệ cảnh báo giả (`FPR`) và tỷ lệ bỏ sót tấn công (`FNR`) trên toàn ma trận 2×2 (64 đặc trưng)

| Mô hình | Chiều (`Train → Test`) | Chế độ | `FPR` (`mean ± std`, 5 seed) | `FPR` CI 95% bootstrap gộp 5 seed | `FPR` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `FNR` bỏ sót tấn công (`mean ± std`, 5 seed) | `FNR` CI 95% bootstrap gộp 5 seed | `FNR` CI bootstrap của seed 42 (không phải của giá trị trung bình) | `Recall gộp tấn công` (`1 − FNR`) |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | :---: | :---: | ---: |
| **XGBoost** | `CIC->CIC` | `in_domain_64` | 0.3173% ± 0.0000% | `[0.3096%, 0.3250%]` | `[0.2997%, 0.3346%]` | **0.17% ± 0.00%** | `[0.16%, 0.18%]` | `[0.15%, 0.19%]` | 99.83% ± 0.00% |
| **XGBoost** | `CIC->LYCOS` | `cross_dataset` | 0.0229% ± 0.0000% | `[0.0203%, 0.0254%]` | `[0.0172%, 0.0283%]` | **96.94% ± 0.00%** | `[96.91%, 96.97%]` | `[96.87%, 97.00%]` | 3.06% ± 0.00% |
| **XGBoost** | `LYCOS->LYCOS` | `in_domain_64` | 0.0197% ± 0.0000% | `[0.0176%, 0.0220%]` | `[0.0147%, 0.0254%]` | **0.16% ± 0.00%** | `[0.14%, 0.17%]` | `[0.13%, 0.18%]` | 99.84% ± 0.00% |
| **XGBoost** | `LYCOS->CIC` | `cross_dataset` | 0.2725% ± 0.0000% | `[0.2656%, 0.2796%]` | `[0.2567%, 0.2878%]` | **82.90% ± 0.00%** | `[82.81%, 83.00%]` | `[82.71%, 83.11%]` | 17.10% ± 0.00% |
| **LightGBM** | `CIC->CIC` | `in_domain_64` | 0.3100% ± 0.0612% | `[0.3022%, 0.3175%]` | `[0.2345%, 0.2656%]` | **0.15% ± 0.02%** | `[0.14%, 0.16%]` | `[0.12%, 0.16%]` | 99.85% ± 0.02% |
| **LightGBM** | `CIC->LYCOS` | `cross_dataset` | 0.0018% ± 0.0002% | `[0.0011%, 0.0025%]` | `[0.0004%, 0.0036%]` | **64.69% ± 15.54%** | `[64.59%, 64.81%]` | `[69.98%, 70.48%]` | 35.31% ± 15.54% |
| **LightGBM** | `LYCOS->LYCOS` | `in_domain_64` | 0.0156% ± 0.0022% | `[0.0136%, 0.0178%]` | `[0.0090%, 0.0176%]` | **0.12% ± 0.02%** | `[0.11%, 0.13%]` | `[0.08%, 0.12%]` | 99.88% ± 0.02% |
| **LightGBM** | `LYCOS->CIC` | `cross_dataset` | 0.0722% ± 0.0363% | `[0.0683%, 0.0757%]` | `[0.1011%, 0.1222%]` | **77.48% ± 8.96%** | `[77.37%, 77.58%]` | `[71.45%, 71.89%]` | 22.53% ± 8.96% |
| **CatBoost** | `CIC->CIC` | `in_domain_64` | 0.3171% ± 0.1095% | `[0.3092%, 0.3250%]` | `[0.2231%, 0.2521%]` | **0.23% ± 0.01%** | `[0.22%, 0.24%]` | `[0.20%, 0.26%]` | 99.77% ± 0.01% |
| **CatBoost** | `CIC->LYCOS` | `cross_dataset` | 0.0060% ± 0.0012% | `[0.0048%, 0.0073%]` | `[0.0025%, 0.0075%]` | **49.69% ± 11.06%** | `[49.60%, 49.79%]` | `[47.40%, 47.82%]` | 50.31% ± 11.06% |
| **CatBoost** | `LYCOS->LYCOS` | `in_domain_64` | 0.0184% ± 0.0024% | `[0.0161%, 0.0208%]` | `[0.0111%, 0.0204%]` | **0.14% ± 0.00%** | `[0.12%, 0.15%]` | `[0.11%, 0.16%]` | 99.86% ± 0.00% |
| **CatBoost** | `LYCOS->CIC` | `cross_dataset` | 2.9332% ± 0.6856% | `[2.9113%, 2.9557%]` | `[3.5114%, 3.6215%]` | **68.33% ± 9.08%** | `[68.22%, 68.45%]` | `[68.90%, 69.37%]` | 31.67% ± 9.08% |

> **Định nghĩa `FNR`**: `FNR = 1 − Recall_gộp_tấn_công = P(ŷ = Benign | y ∈ Attack) = CM[1:, 0].sum() / CM[1:, :].sum()`, đối xứng trực tiếp với `FPR = P(ŷ ∈ Attack | y = Benign)`. *(Ghi chú bổ sung: nếu tính `FNR` theo đúng lớp tấn công `1 − ΣTP_attack / ΣSupport_attack`, chênh lệch so với `FNR` nhị phân chỉ từ `0.01 pp` đến `0.07 pp` ở `CIC→LYCOS` và tối đa `1.27 pp` ở CatBoost `LYCOS→CIC`, vì phần lớn luồng tấn công bị dự đoán nhầm thẳng về `Benign`.)*

## 2. Chỉ số theo từng lớp cho 2 chiều Cross-Dataset (AC1: `Precision`, `Recall`, `F1`, `OvR MCC`, `OvR FPR`, `Benign→Class FPR`)

> **Cảnh báo lớp `Bot` (Mục A.4)**: Support của `Bot` rất nhỏ (`147` mẫu trên `LYCOS test` và `392` mẫu trên `CIC test`), và `Bot F1` biến thiên cực lớn giữa các mô hình (`CIC→LYCOS`: XGBoost `88.74%`, LightGBM `1.08%`, CatBoost `2.39%`; `LYCOS→CIC`: `0.00%` ở cả 3 mô hình). **Mọi kết luận dựa trên `Bot F1` đều không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình; KHÔNG dùng `Bot F1` làm bằng chứng.**
> **Lưu ý XGBoost**: `std = 0.00%` ở mọi lớp do chạy tất định (`subsample=1.0, colsample_bytree=1.0` trên GPU), không phải bằng chứng ổn định.

| Mô hình | Chiều | Lớp (`SUPPORT`) | `Precision` (`mean ± std`, 5 seed) | `Recall` (`mean ± std`, 5 seed) | `F1` (`mean ± std`, 5 seed) | `OvR MCC` (`mean ± std`, 5 seed) | `OvR FPR` (`mean ± std`, 5 seed) | `Benign→Lớp FPR` (`mean ± std`, 5 seed) | Ghi chú độ tin cậy |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| XGBoost | `CIC->LYCOS` | `Benign` (279,135) | 76.51% ± 0.00% | 99.98% ± 0.00% | **86.69% ± 0.00%** | 15.02% ± 0.00% | 96.9377% ± 0.0000% | 0.0000% ± 0.0000% | — |
| XGBoost | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 96.77% ± 0.00% | 1.27% ± 0.00% | **2.50% ± 0.00%** | 10.17% ± 0.00% | 0.0073% ± 0.0000% | 0.0014% ± 0.0000% | — |
| XGBoost | `CIC->LYCOS` | `PortScan` (32,022) | 64.54% ± 0.00% | 0.28% ± 0.00% | **0.57% ± 0.00%** | 3.88% ± 0.00% | 0.0149% ± 0.0000% | 0.0179% ± 0.0000% | — |
| XGBoost | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 97.49% ± 0.00% | **98.73% ± 0.00%** | 98.73% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| XGBoost | `CIC->LYCOS` | `Web Attack` (407) | 96.29% ± 0.00% | 95.58% ± 0.00% | **95.93% ± 0.00%** | 95.93% ± 0.00% | 0.0041% ± 0.0000% | 0.0032% ± 0.0000% | — |
| XGBoost | `CIC->LYCOS` | `Bot` (147) | 86.45% ± 0.00% | 91.16% ± 0.00% | **88.74% ± 0.00%** | 88.77% ± 0.00% | 0.0057% ± 0.0000% | 0.0004% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |
| XGBoost | `LYCOS->CIC` | `Benign` (392,687) | 80.93% ± 0.00% | 99.73% ± 0.00% | **89.35% ± 0.00%** | 35.66% ± 0.00% | 82.9045% ± 0.0000% | 0.0000% ± 0.0000% | — |
| XGBoost | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 93.94% ± 0.00% | 24.75% ± 0.00% | **39.17% ± 0.00%** | 44.82% ± 0.00% | 0.2831% ± 0.0000% | 0.2722% ± 0.0000% | — |
| XGBoost | `LYCOS->CIC` | `PortScan` (31,761) | 98.72% ± 0.00% | 0.24% ± 0.00% | **0.48% ± 0.00%** | 4.73% ± 0.00% | 0.0002% ± 0.0000% | 0.0003% ± 0.0000% | — |
| XGBoost | `LYCOS->CIC` | `Brute Force` (2,767) | 100.00% ± 0.00% | 0.14% ± 0.00% | **0.29% ± 0.00%** | 3.79% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| XGBoost | `LYCOS->CIC` | `Web Attack` (436) | 100.00% ± 0.00% | 0.92% ± 0.00% | **1.82% ± 0.00%** | 9.57% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| XGBoost | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | -0.01% ± 0.00% | 0.0012% ± 0.0000% | 0.0000% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |
| LightGBM | `CIC->LYCOS` | `Benign` (279,135) | 83.11% ± 3.36% | 100.00% ± 0.00% | **90.75% ± 2.01%** | 53.10% ± 13.94% | 64.6917% ± 15.5357% | 0.0000% ± 0.0000% | — |
| LightGBM | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 99.79% ± 0.11% | 53.94% ± 25.24% | **66.98% ± 23.53%** | 69.00% ± 19.48% | 0.0163% ± 0.0050% | 0.0011% ± 0.0002% | — |
| LightGBM | `CIC->LYCOS` | `PortScan` (32,022) | 98.55% ± 1.11% | 0.21% ± 0.08% | **0.43% ± 0.16%** | 4.32% ± 0.90% | 0.0002% ± 0.0001% | 0.0003% ± 0.0002% | — |
| LightGBM | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 97.29% ± 0.13% | **98.62% ± 0.07%** | 98.63% ± 0.07% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| LightGBM | `CIC->LYCOS` | `Web Attack` (407) | 98.66% ± 0.21% | 93.96% ± 0.37% | **96.25% ± 0.21%** | 96.27% ± 0.21% | 0.0014% ± 0.0002% | 0.0004% ± 0.0000% | — |
| LightGBM | `CIC->LYCOS` | `Bot` (147) | 80.00% ± 44.72% | 0.54% ± 0.30% | **1.08% ± 0.60%** | 6.60% ± 3.69% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |
| LightGBM | `LYCOS->CIC` | `Benign` (392,687) | 82.01% ± 1.68% | 99.93% ± 0.04% | **90.08% ± 1.02%** | 41.80% ± 10.05% | 77.4750% ± 8.9561% | 0.0000% ± 0.0000% | — |
| LightGBM | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 98.66% ± 0.74% | 32.59% ± 13.12% | **47.74% ± 16.29%** | 52.51% ± 12.80% | 0.0677% ± 0.0333% | 0.0719% ± 0.0363% | — |
| LightGBM | `LYCOS->CIC` | `PortScan` (31,761) | 100.00% ± 0.00% | 0.19% ± 0.02% | **0.38% ± 0.03%** | 4.22% ± 0.16% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| LightGBM | `LYCOS->CIC` | `Brute Force` (2,767) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| LightGBM | `LYCOS->CIC` | `Web Attack` (436) | 99.60% ± 0.01% | 56.97% ± 1.66% | **72.47% ± 1.35%** | 75.31% ± 1.10% | 0.0002% ± 0.0000% | 0.0003% ± 0.0000% | — |
| LightGBM | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |
| CatBoost | `CIC->LYCOS` | `Benign` (279,135) | 86.47% ± 2.61% | 99.99% ± 0.00% | **92.73% ± 1.50%** | 65.69% ± 8.32% | 49.6882% ± 11.0555% | 0.0000% ± 0.0000% | — |
| CatBoost | `CIC->LYCOS` | `DoS/DDoS` (54,396) | 99.82% ± 0.02% | 78.64% ± 17.79% | **87.07% ± 11.39%** | 86.67% ± 11.25% | 0.0238% ± 0.0047% | 0.0050% ± 0.0013% | — |
| CatBoost | `CIC->LYCOS` | `PortScan` (32,022) | 97.46% ± 2.33% | 0.07% ± 0.01% | **0.13% ± 0.01%** | 2.44% ± 0.12% | 0.0002% ± 0.0002% | 0.0000% ± 0.0000% | — |
| CatBoost | `CIC->LYCOS` | `Brute Force` (1,393) | 100.00% ± 0.00% | 88.21% ± 8.11% | **93.57% ± 4.73%** | 93.82% ± 4.41% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| CatBoost | `CIC->LYCOS` | `Web Attack` (407) | 98.43% ± 0.53% | 89.78% ± 1.39% | **93.91% ± 0.95%** | 94.00% ± 0.93% | 0.0016% ± 0.0005% | 0.0010% ± 0.0002% | — |
| CatBoost | `CIC->LYCOS` | `Bot` (147) | 60.00% ± 54.77% | 1.22% ± 1.39% | **2.39% ± 2.71%** | 8.25% ± 8.25% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |
| CatBoost | `LYCOS->CIC` | `Benign` (392,687) | 83.40% ± 1.84% | 97.07% ± 0.69% | **89.71% ± 1.02%** | 40.72% ± 8.61% | 68.3267% ± 9.0812% | 0.0000% ± 0.0000% | — |
| CatBoost | `LYCOS->CIC` | `DoS/DDoS` (75,948) | 98.24% ± 1.35% | 39.89% ± 6.82% | **56.45% ± 7.41%** | 59.18% ± 5.73% | 0.1279% ± 0.1107% | 0.1161% ± 0.0781% | — |
| CatBoost | `LYCOS->CIC` | `PortScan` (31,761) | 11.63% ± 24.20% | 10.72% ± 23.31% | **11.07% ± 23.80%** | 7.28% ± 24.23% | 2.6221% ± 0.5467% | 2.8170% ± 0.6573% | — |
| CatBoost | `LYCOS->CIC` | `Brute Force` (2,767) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | — |
| CatBoost | `LYCOS->CIC` | `Web Attack` (436) | 59.83% ± 54.62% | 32.57% ± 44.49% | **35.90% ± 48.95%** | 36.95% ± 48.45% | 0.0001% ± 0.0002% | 0.0001% ± 0.0001% | — |
| CatBoost | `LYCOS->CIC` | `Bot` (392) | 0.00% ± 0.00% | 0.00% ± 0.00% | **0.00% ± 0.00%** | 0.00% ± 0.00% | 0.0000% ± 0.0000% | 0.0000% ± 0.0000% | không đáng tin vì mẫu nhỏ và biến thiên lớn giữa mô hình |

## 3. Cảnh báo giả trên 10 triệu sự kiện BENIGN kết hợp tỷ lệ bỏ sót tấn công (`FNR`) và `Recall` từng lớp tấn công (Mục A.3)

### 3a. Cảnh báo giả (`/10M BENIGN`) và tỷ lệ bỏ sót tấn công (`FNR`)

| Mô hình | Chiều | Chế độ | Cảnh báo giả `/10M` (`mean ± std`, 5 seed) | `/10M` CI 95% bootstrap gộp 5 seed | `/10M` CI bootstrap của seed 42 (không phải của giá trị trung bình) | Tỷ số FPR vs Đích nội miền (64) | `FNR` bỏ sót tấn công (`mean ± std`, 5 seed) | `FNR` Đích nội miền (64) |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| **XGBoost** | `CIC->LYCOS` | `cross_dataset` | **2,292.8 ± 0.0** | `[2,030.0, 2,540.0]` | `[1,720.0, 2,830.0]` | 1.16× | **96.94% ± 0.00%** | 0.16% |
| **XGBoost** | `LYCOS->CIC` | `cross_dataset` | **27,248.2 ± 0.0** | `[26,560.0, 27,960.0]` | `[25,670.0, 28,780.0]` | 0.86× | **82.90% ± 0.00%** | 0.17% |
| **LightGBM** | `CIC->LYCOS` | `cross_dataset` | **179.1 ± 25.3** | `[110.0, 250.0]` | `[40.0, 360.0]` | 0.12× | **64.69% ± 15.54%** | 0.12% |
| **LightGBM** | `LYCOS->CIC` | `cross_dataset` | **7,217.0 ± 3,633.1** | `[6,830.0, 7,570.0]` | `[10,110.0, 12,220.0]` | 0.23× | **77.48% ± 8.96%** | 0.15% |
| **CatBoost** | `CIC->LYCOS` | `cross_dataset` | **601.8 ± 119.9** | `[480.0, 730.0]` | `[250.0, 750.0]` | 0.33× | **49.69% ± 11.06%** | 0.14% |
| **CatBoost** | `LYCOS->CIC` | `cross_dataset` | **293,317.6 ± 68,558.8** | `[291,130.0, 295,570.0]` | `[351,140.0, 362,150.0]` | 9.25× | **68.33% ± 9.08%** | 0.23% |

### 3b. `Recall` từng lớp tấn công trên 2 chiều Cross-Dataset (`mean ± std`, 5 seed)

| Mô hình | Chiều | `FNR` gộp tấn công | `DoS/DDoS` Recall | `PortScan` Recall | `Brute Force` Recall | `Web Attack` Recall | `Bot` Recall *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | `CIC->LYCOS` | **96.94% ± 0.00%** | 1.27% ± 0.00% | 0.28% ± 0.00% | 97.49% ± 0.00% | 95.58% ± 0.00% | 91.16% ± 0.00% (support=147) |
| **XGBoost** | `LYCOS->CIC` | **82.90% ± 0.00%** | 24.75% ± 0.00% | 0.24% ± 0.00% | 0.14% ± 0.00% | 0.92% ± 0.00% | 0.00% ± 0.00% (support=392) |
| **LightGBM** | `CIC->LYCOS` | **64.69% ± 15.54%** | 53.94% ± 25.24% | 0.21% ± 0.08% | 97.29% ± 0.13% | 93.96% ± 0.37% | 0.54% ± 0.30% (support=147) |
| **LightGBM** | `LYCOS->CIC` | **77.48% ± 8.96%** | 32.59% ± 13.12% | 0.19% ± 0.02% | 0.00% ± 0.00% | 56.97% ± 1.66% | 0.00% ± 0.00% (support=392) |
| **CatBoost** | `CIC->LYCOS` | **49.69% ± 11.06%** | 78.64% ± 17.79% | 0.07% ± 0.01% | 88.21% ± 8.11% | 89.78% ± 1.39% | 1.22% ± 1.39% (support=147) |
| **CatBoost** | `LYCOS->CIC` | **68.33% ± 9.08%** | 39.89% ± 6.82% | 10.72% ± 23.31% | 0.00% ± 0.00% | 32.57% ± 44.49% | 0.00% ± 0.00% (support=392) |

- **Diễn giải đúng về `FPR` vs `FNR` (Mục A.3)**:
  - **Chiều `CIC→LYCOS` thất bại do bỏ sót tấn công (`PortScan` và `DoS/DDoS`), KHÔNG phải do cảnh báo giả**: `FPR` thấp (`0.0018%–0.0229%`, tương ứng `179–2,293` cảnh báo giả/10M) xảy ra vì mô hình thiên mạnh về dự đoán `Benign`, kéo `FNR` vọt lên **`49.69%–96.94%`** (so với chỉ `0.12%–0.16%` khi đánh giá nội miền `LYCOS→LYCOS`). Cụ thể: `PortScan` (32,022 mẫu) gần như bị bỏ sót hoàn toàn ở cả 3 mô hình (`Recall = 0.07%–0.28%`), và `DoS/DDoS` (54,396 mẫu) bị bỏ sót nặng (`Recall`: XGBoost `1.27%`, LightGBM `53.94%`, CatBoost `78.64%`). **KHÔNG được diễn giải việc `FPR` giảm trên `CIC→LYCOS` (hay ở XGBoost/LightGBM trên `LYCOS→CIC`) là "cải thiện"**, vì đi kèm sự tăng vọt của tỷ lệ bỏ sót tấn công `FNR`.
  - **Chiều `LYCOS→CIC` thất bại đồng thời do bỏ sót rất nặng ở tất cả các lớp tấn công (`FNR = 68.33%–82.90%`) và cảnh báo giả tăng vọt ở CatBoost**: `PortScan` (31,761 mẫu, `Recall = 0.19%–10.72%`), `DoS/DDoS` (75,948 mẫu, `Recall = 24.75%–39.89%`), `Brute Force` (2,767 mẫu, `Recall = 0.00%–0.14%`), `Web Attack` (436 mẫu, `Recall = 0.92%–56.97%`), đồng thời CatBoost chịu **`293,317.6`** cảnh báo giả/10M (`9.25×` nội miền `CIC→CIC`), chủ yếu đẩy nhầm `Benign` sang `PortScan` (`Benign→PortScan FPR = 2.8170%`).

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

| Biến thể kiểm tra | Mô hình | Chiều | `n_eval` | `Macro-F1 (6)` | Δ vs `T08 Test (s42)` | `Macro-F1 (5 bỏ Bot)` | `MCC` | `FPR` | `Bot F1` *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |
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

- **Phát hiện về TCP appendices trên chiều `LYCOS→CIC` (Mục A.8)**: Khi loại các luồng TCP appendices (`H1_primary` từ `T09`, giảm `n_eval` từ `503,991` xuống `403,167`) khỏi tập `CIC test`, **`FPR` của CatBoost (`LYCOS→CIC`, `seed = 42`) giảm từ `3.5665%` (~`3.567%`) xuống `0.0488%` (giảm `73.1×`, xấp xỉ `73` lần)**; XGBoost giảm từ `0.2725%` xuống `0.0732%` (`3.7×`) và LightGBM giảm từ `0.1113%` xuống `0.0195%` (`5.7×`). Tuy nhiên, **`Macro-F1 (6 lớp)` chỉ tăng `+1.19 pp` (XGBoost), `+1.89 pp` (LightGBM) và `+2.22 pp` (CatBoost)** (từ `+1.19` đến `+2.22` điểm phần trăm). Đây là **bằng chứng một phần cho thấy TCP appendices gây ra cảnh báo giả ở chiều `LYCOS→CIC`**, nhưng **chưa giải thích hết suy giảm liên bộ dữ liệu** (đặc biệt tình trạng bỏ sót tấn công vẫn còn rất lớn).

## 6. Kết luận AC3 & Chẩn đoán nguyên nhân dịch chuyển liên bộ dữ liệu (chỉ đo trên `X_train`, Mục A.5 & A.7)

### 6a. Kết luận chính thức AC3 (Mục A.7)

> Khi đánh giá chéo giữa CIC-IDS2017 và LYCOS-IDS2017 (cùng PCAP, hai trình trích xuất khác nhau) trên 64 đặc trưng ánh xạ 1-1, Macro-F1 (6 lớp) của ba mô hình Boosting giảm 26 đến 30 điểm (CIC→LYCOS) và 64 đến 77 điểm (LYCOS→CIC) so với đánh giá nội miền. Suy giảm chủ yếu do bỏ sót PortScan và DoS (CIC→LYCOS) và do cảnh báo giả/bỏ sót ở nhiều lớp (LYCOS→CIC). Kết quả cho thấy mô hình không chuyển giao giữa hai bộ dữ liệu, nhưng KHÔNG đủ để kết luận về hiệu năng triển khai thực tế (chưa có dữ liệu ngoài IDS2017) và chưa tách được nguyên nhân: đặc trưng lỗi, lệch ngữ nghĩa cờ TCP, khác biệt về nhãn và phân phối thời gian. Việc quy nguyên nhân cho đường tắt cần kết quả T17 đến T19.

### 6b. Phân tích nguyên nhân trên `X_train` (0 rò rỉ tập test, tách 2 nhóm theo Mục A.5)

- **Nhóm (a) — 20 đặc trưng mà định nghĩa giữa CIC và LYCOS không tương đương (`flag_buggy=True` ở T07)**:
  - Trong `64` đặc trưng chung vẫn còn **`20`** đặc trưng mang lỗi công thức ở trình trích xuất CICFlowMeter (`Packet Length Mean/Std/Var` chia `N+1`, `Subflow* == Total`, `Down/Up Ratio` cắt nguyên, `SYN Flag Count == Fwd PSH Flags`, tràn âm `Fwd/Bwd Header Length` & `Flow Duration/IAT`).
  - **Phạm vi áp dụng đúng**: Nhãn `flag_buggy=True` là **lỗi phía CICFlowMeter**, **KHÔNG áp dụng cho mô hình huấn luyện trên LYCOS theo nghĩa "đường tắt"** (trên LYCOS, 20 đặc trưng này được LycoSTand tính đúng định nghĩa vật lý). Với mô hình LYCOS, nhóm 20 cột này được phân loại đúng là **"đặc trưng mà định nghĩa CIC và LYCOS không tương đương"**, chỉ dùng để giải thích vì sao mô hình học trên LYCOS bị lệch đầu vào khi dự đoán trên CIC (`LYCOS→CIC`). Không gán tỷ trọng gain của mô hình LYCOS trên 20 đặc trưng này là bằng chứng học đường tắt.
  - Trên mô hình huấn luyện phía **CIC** (`seed = 42`, đo gain trên `X_train`): `XGBoost_CIC_64` đặt **`25.47%`** gain, `LightGBM_CIC_64` đặt **`11.14%`** gain, `CatBoost_CIC_64` đặt **`43.01%`** gain vào 20 đặc trưng lỗi phía CIC này. *(Việc kiểm chứng định lượng mức độ phụ thuộc đường tắt bằng TreeSHAP thuộc phạm vi `T17–T19`.)*
- **Nhóm (b) — 6 cột cờ TCP lệch ngữ nghĩa giữa hai trình trích xuất (nhị phân `{0, 1}` ở CIC vs số lượng gói tin thực ở LYCOS)**:
  - Gồm **`6`** cột: `Fwd PSH Flags`/`fwd_flag_psh` (CIC max=1, LYCOS max=1589), `SYN Flag Count`/`flag_SYN` (CIC max=1, LYCOS max=52), `PSH Flag Count`/`flag_psh` (CIC max=1, LYCOS max=9861), `ACK Flag Count`/`flag_ack` (CIC max=1, LYCOS max=511681), `CWE Flag Count`/`flag_cwr` (CIC max=0, LYCOS max=4), `ECE Flag Count`/`flag_ece` (CIC max=1, LYCOS max=2) *(trong đó 2 cột `SYN Flag Count`/`flag_SYN` và `CWE Flag Count`/`flag_cwr` đồng thời nằm trong nhóm 20 cột `flag_buggy=True`)*. Hai cột cờ TCP còn lại (`FIN Flag Count`/`flag_fin` và `RST Flag Count`/`flag_rst`) đều có `max = 1` ở cả hai bộ dữ liệu.
  - Tỷ trọng gain đặt vào 6 cột cờ TCP lệch ngữ nghĩa (`seed = 42`, trên `X_train`): phía CIC = `7.81%` (XGB), `3.72%` (LGB), `2.42%` (CB); phía LYCOS = `5.50%` (XGB), `12.92%` (LGB), `3.49%` (CB). Do sự bất tương đương ngữ nghĩa (0/1 vs đếm gói), mọi ngưỡng tách > 1 mà mô hình LYCOS học được sẽ không bao giờ kích hoạt trên CIC, còn ngưỡng `<= 0.5` của mô hình CIC lại gom toàn bộ luồng có 1–500,000 gói cờ trên LYCOS vào cùng một nhánh.

## 7. Kiểm tra bổ sung B.1 — Ma trận 2×2 trên tập đặc trưng "hài hòa" (`40` đặc trưng vs `64` đặc trưng)

- **Xây dựng tập đặc trưng hài hòa**: Từ `64` đặc trưng ánh xạ 1-1, loại hợp của **`20`** đặc trưng `flag_buggy=True` (T07) và **`6`** cột cờ TCP lệch ngữ nghĩa nhị phân-vs-đếm. Hai nhóm giao nhau tại **`2`** đặc trưng (`SYN Flag Count`, `CWE Flag Count`), do đó tổng số đặc trưng bị loại là `20 + 6 − 2 =` **`24`** và số đặc trưng hài hòa còn lại là **`40`** (danh sách đầy đủ tại `results/T16/t16_harmonized_features.csv`).
- **Giao thức đồng nhất**: Huấn luyện lại đúng `3` mô hình Boosting (`XGBoost`, `LightGBM` ổn định, `CatBoost lr=0.1`) × `2` miền nguồn × `5` seed (`42–46`) = `30` mô hình trên cùng split `T08`, `0` chỉnh siêu tham số theo test. Lưu ý XGBoost vẫn chạy tất định (`std = 0.00%` không phải bằng chứng ổn định).
- **Ổn định số học & nhất quán nội bộ (tập 40 đặc trưng)**: `30/30` mô hình `completed_all_rounds = True`, `0` NaN/Inf; `0` lá `|value| > 50` trên `LightGBM` (`10/10`), `CatBoost` (`10/10`) và `XGBoost LYCOS_40` (`5/5`), riêng `XGBoost CIC_40` có `2/40,540` lá hữu hạn (`[-73.94, +66.76]`, lặp tất định qua 5 seed = `10` lá tổng, không tràn số); `60/60` đánh giá nhất quán nội bộ (`max_abs_diff = 2.22e-16`).

### 7a. So sánh trực tiếp `40` đặc trưng hài hòa vs `64` đặc trưng chung (`mean ± std`, 5 seed)

| Mô hình | Chiều | `Macro-F1 (6)` (64→40, Δ) | `Macro-F1 (5 bỏ Bot)` (64→40, Δ) | `MCC` (64→40, Δ) | `FNR` bỏ sót (64→40, Δ) | `FPR` (64→40, Δ) | `Macro-F1 (6)` CI 95% gộp 5 seed (40) | `Macro-F1 (6)` CI seed 42 (40, không phải của trung bình) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **XGBoost** | `CIC->CIC` | 88.91% → **84.23% ± 0.00%** (-4.69 pp) | 98.56% → 91.31% ± 0.00% (-7.25 pp) | 99.21% → 99.25% ± 0.00% (+0.04 pp) | 0.17% → 0.34% ± 0.00% (+0.17 pp) | 0.3173% → 0.2437% ± 0.0000% (-0.0736 pp) | `[83.89%, 84.56%]` | `[83.51%, 84.96%]` |
| **XGBoost** | `CIC->LYCOS` | 62.19% → **54.39% ± 0.00%** (-7.80 pp) | 56.88% → 49.10% ± 0.00% (-7.78 pp) | 16.21% → 14.68% ± 0.00% (-1.53 pp) | 96.94% → 97.48% ± 0.00% (+0.54 pp) | 0.0229% → 0.0301% ± 0.0000% (+0.0072 pp) | `[53.94%, 54.83%]` | `[53.39%, 55.39%]` |
| **XGBoost** | `LYCOS->LYCOS` | 98.73% → **93.39% ± 0.00%** (-5.34 pp) | 98.95% → 92.27% ± 0.00% (-6.67 pp) | 99.86% → 99.70% ± 0.00% (-0.16 pp) | 0.16% → 0.36% ± 0.00% (+0.20 pp) | 0.0197% → 0.0387% ± 0.0000% (+0.0190 pp) | `[93.07%, 93.71%]` | `[92.66%, 94.12%]` |
| **XGBoost** | `LYCOS->CIC` | 21.85% → **42.06% ± 0.00%** (+20.21 pp) | 26.22% → 50.47% ± 0.00% (+24.25 pp) | 36.07% → 35.02% ± 0.00% (-1.06 pp) | 82.90% → 81.57% ± 0.00% (-1.33 pp) | 0.2725% → 0.9124% ± 0.0000% (+0.6399 pp) | `[41.74%, 42.40%]` | `[41.30%, 42.83%]` |
| **LightGBM** | `CIC->CIC` | 89.29% → **87.30% ± 0.46%** (-1.99 pp) | 98.81% → 95.11% ± 0.56% (-3.70 pp) | 99.23% → 99.31% ± 0.02% (+0.08 pp) | 0.15% → 0.24% ± 0.01% (+0.10 pp) | 0.3100% → 0.2430% ± 0.0071% (-0.0670 pp) | `[87.03%, 87.55%]` | `[87.37%, 88.52%]` |
| **LightGBM** | `CIC->LYCOS` | 59.02% → **49.70% ± 4.56%** (-9.31 pp) | 70.60% → 59.48% ± 5.56% (-11.12 pp) | 54.38% → 30.96% ± 15.55% (-23.42 pp) | 64.69% → 86.37% ± 11.57% (+21.68 pp) | 0.0018% → 0.0359% ± 0.0102% (+0.0341 pp) | `[50.12%, 50.65%]` | `[50.32%, 51.29%]` |
| **LightGBM** | `LYCOS->LYCOS` | 99.17% → **96.77% ± 0.41%** (-2.40 pp) | 99.07% → 96.19% ± 0.49% (-2.88 pp) | 99.88% → 99.80% ± 0.01% (-0.08 pp) | 0.12% → 0.20% ± 0.02% (+0.08 pp) | 0.0156% → 0.0362% ± 0.0034% (+0.0206 pp) | `[96.55%, 96.99%]` | `[95.88%, 96.86%]` |
| **LightGBM** | `LYCOS->CIC` | 35.11% → **48.46% ± 0.38%** (+13.34 pp) | 42.13% → 58.15% ± 0.46% (+16.01 pp) | 42.41% → 46.88% ± 0.21% (+4.48 pp) | 77.48% → 69.00% ± 0.03% (-8.47 pp) | 0.0722% → 1.3017% ± 0.0626% (+1.2295 pp) | `[48.19%, 48.70%]` | `[47.31%, 48.47%]` |
| **CatBoost** | `CIC->CIC` | 89.10% → **74.08% ± 3.14%** (-15.02 pp) | 98.21% → 83.15% ± 0.67% (-15.06 pp) | 99.16% → 98.93% ± 0.69% (-0.24 pp) | 0.23% → 0.75% ± 0.11% (+0.51 pp) | 0.3171% → 0.2833% ± 0.3118% (-0.0338 pp) | `[74.59%, 75.47%]` | `[77.15%, 78.92%]` |
| **CatBoost** | `CIC->LYCOS` | 61.63% → **39.97% ± 6.28%** (-21.66 pp) | 73.48% → 47.97% ± 7.53% (-25.52 pp) | 67.14% → 37.78% ± 19.18% (-29.35 pp) | 49.69% → 80.01% ± 16.68% (+30.32 pp) | 0.0060% → 0.0110% ± 0.0056% (+0.0050 pp) | `[40.57%, 41.17%]` | `[35.68%, 37.00%]` |
| **CatBoost** | `LYCOS->LYCOS` | 99.27% → **89.08% ± 0.94%** (-10.19 pp) | 99.19% → 86.97% ± 1.12% (-12.22 pp) | 99.87% → 99.54% ± 0.11% (-0.33 pp) | 0.14% → 0.48% ± 0.02% (+0.35 pp) | 0.0184% → 0.0821% ± 0.0521% (+0.0637 pp) | `[88.70%, 89.51%]` | `[87.48%, 89.24%]` |
| **CatBoost** | `LYCOS->CIC` | 32.19% → **39.77% ± 1.07%** (+7.59 pp) | 38.62% → 47.73% ± 1.28% (+9.11 pp) | 41.57% → 43.82% ± 2.38% (+2.25 pp) | 68.33% → 69.29% ± 0.17% (+0.96 pp) | 2.9332% → 2.1904% ± 0.7838% (-0.7428 pp) | `[39.40%, 40.20%]` | `[37.71%, 39.49%]` |

### 7b. So sánh `Recall` từng lớp trên 2 chiều Cross-Dataset: `64` đặc trưng → `40` đặc trưng hài hòa (`mean ± std`, 5 seed)

| Mô hình | Chiều | `Benign` Recall (64→40) | `DoS/DDoS` Recall (64→40) | `PortScan` Recall (64→40) | `Brute Force` Recall (64→40) | `Web Attack` Recall (64→40) | `Bot` Recall (64→40) *(không đáng tin: mẫu nhỏ & biến thiên lớn)* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost** | `CIC->LYCOS` | 99.98% → **99.97% ± 0.00%** | 1.27% → **0.00% ± 0.00%** | 0.28% → **1.49% ± 0.00%** | 97.49% → **97.20% ± 0.00%** | 95.58% → **49.14% ± 0.00%** | 91.16% → **91.84% ± 0.00%** (support=147) |
| **XGBoost** | `LYCOS->CIC` | 99.73% → **99.09% ± 0.00%** | 24.75% → **24.78% ± 0.00%** | 0.24% → **0.39% ± 0.00%** | 0.14% → **47.74% ± 0.00%** | 0.92% → **48.39% ± 0.00%** | 0.00% → **0.00% ± 0.00%** (support=392) |
| **LightGBM** | `CIC->LYCOS` | 100.00% → **99.96% ± 0.01%** | 53.94% → **17.09% ± 19.48%** | 0.21% → **3.14% ± 5.81%** | 97.29% → **97.37% ± 0.04%** | 93.96% → **81.67% ± 3.60%** | 0.54% → **0.41% ± 0.37%** (support=147) |
| **LightGBM** | `LYCOS->CIC` | 99.93% → **98.70% ± 0.06%** | 32.59% → **43.11% ± 0.01%** | 0.19% → **0.38% ± 0.06%** | 0.00% → **46.40% ± 1.02%** | 56.97% → **75.28% ± 2.23%** | 0.00% → **0.00% ± 0.00%** (support=392) |
| **CatBoost** | `CIC->LYCOS` | 99.99% → **99.99% ± 0.01%** | 78.64% → **29.61% ± 26.99%** | 0.07% → **0.38% ± 0.04%** | 88.21% → **97.19% ± 0.21%** | 89.78% → **6.14% ± 3.01%** | 1.22% → **0.00% ± 0.00%** (support=147) |
| **CatBoost** | `LYCOS->CIC` | 97.07% → **97.81% ± 0.78%** | 39.89% → **43.05% ± 0.27%** | 10.72% → **0.16% ± 0.07%** | 0.00% → **48.13% ± 0.55%** | 32.57% → **16.88% ± 4.52%** | 0.00% → **0.00% ± 0.00%** (support=392) |

- **Trả lời câu hỏi B.1 (Suy giảm có còn khi đã loại 24 đặc trưng không tương đương không?)**:
  - Nội miền trên `40` đặc trưng hài hòa: `CIC→CIC` Macro-F1(6) = `74.08%–87.30%` (so với `88.91%–89.29%` trên 64 đặc trưng); `LYCOS→LYCOS` Macro-F1(6) = `89.08%–96.77%` (so với `98.73%–99.27%` trên 64 đặc trưng).
  - **Chiều `CIC→LYCOS`**: Macro-F1(6) chuyển từ `59.02%–62.19%` (64 đặc trưng) sang **`39.97%–54.39%`** (40 đặc trưng hài hòa), thay đổi so với nguồn nội miền `CIC→CIC (40)` là **`-37.60` đến `-29.83` pp** (`FNR` bỏ sót = `80.01%–97.48%`).
  - **Chiều `LYCOS→CIC`**: Macro-F1(6) chuyển từ `21.85%–35.11%` (64 đặc trưng) sang **`39.77%–48.46%`** (40 đặc trưng hài hòa), thay đổi so với nguồn nội miền `LYCOS→LYCOS (40)` là **`-51.33` đến `-48.32` pp** (`FNR` bỏ sót = `69.00%–81.57%`).
  - **Nhận định B.1**: suy giảm liên bộ dữ liệu **VẪN CÒN RÕ RỆT ở cả hai chiều** sau khi loại toàn bộ 24 đặc trưng không tương đương: `LYCOS→CIC` có cải thiện đáng kể so với bản 64 đặc trưng (`+7.59` đến `+20.21 pp`, nhờ `Brute Force` Recall tăng từ `0.00%–0.14%` lên `46.40%–48.13%`), nhưng vẫn tụt `48.32–51.33 pp` so với nội miền `LYCOS→LYCOS (40)` (`FNR = 69.00%–81.57%`, `PortScan Recall = 0.16%–0.39%`); còn `CIC→LYCOS` thậm chí giảm sâu thêm (`-21.66` đến `-7.80 pp`, `FNR = 80.01%–97.48%`, một phần do loại 24 cột làm `Web Attack` nội miền CIC/LYCOS cùng giảm và `DoS/DDoS` `CIC→LYCOS` giảm mạnh). Điều này chứng tỏ 24 đặc trưng không tương đương (`flag_buggy=True` ∪ 6 cờ TCP) **KHÔNG phải nguyên nhân duy nhất** — vẫn còn khác biệt trích xuất đặc trưng tồn dư ngay trong 40 đặc trưng hài hòa (xem Mục 8).

## 8. Kiểm tra bổ sung B.2 — Đối chiếu nhãn CIC vs LYCOS theo ngày và quy tắc `labelling.py` (không tải thêm dữ liệu)

### 8a. So sánh phân bố 6 lớp đồng bộ theo từng ngày (`T02` parquet gốc, đã loại Thursday afternoon & Infiltration/Heartbleed theo T06)

| Ngày | Lớp (`6 lớp T06`) | Số luồng CIC (`T02`→`T06`) | Số luồng LYCOS (`T02`→`T06`) | Chênh lệch (`LYCOS − CIC`) | Tỷ số (`LYCOS / CIC`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Monday` | `Benign` | 529,481 | 367,181 | -162,300 | 0.694× |
| `Monday` | `TOTAL_DAY` | 529,481 | 367,181 | -162,300 | 0.694× |
| `Tuesday` | `Benign` | 431,813 | 312,675 | -119,138 | 0.724× |
| `Tuesday` | `Brute Force` | 13,832 | 6,962 | -6,870 | 0.503× |
| `Tuesday` | `TOTAL_DAY` | 445,645 | 319,637 | -126,008 | 0.717× |
| `Wednesday` | `Benign` | 439,683 | 318,933 | -120,750 | 0.725× |
| `Wednesday` | `DoS/DDoS` | 251,712 | 176,293 | -75,419 | 0.700× |
| `Wednesday` | `TOTAL_DAY` | 691,395 | 495,226 | -196,169 | 0.716× |
| `Thursday` | `Benign` | 148,522 | 110,448 | -38,074 | 0.744× |
| `Thursday` | `Web Attack` | 2,180 | 2,033 | -147 | 0.933× |
| `Thursday` | `TOTAL_DAY` | 150,702 | 112,481 | -38,221 | 0.746× |
| `Friday` | `Benign` | 413,933 | 286,438 | -127,495 | 0.692× |
| `Friday` | `DoS/DDoS` | 128,025 | 95,683 | -32,342 | 0.747× |
| `Friday` | `PortScan` | 158,804 | 160,106 | +1,302 | 1.008× |
| `Friday` | `Bot` | 1,956 | 735 | -1,221 | 0.376× |
| `Friday` | `TOTAL_DAY` | 702,718 | 542,962 | -159,756 | 0.773× |
| `ALL_5_DAYS` | `TOTAL_6CLASS` | 2,519,941 | 1,837,487 | -682,454 | 0.729× |

### 8b. Đối chiếu quy tắc gán nhãn trong `data/raw/lycos_official/lycos-ids2017/labelling.py` với dữ liệu CIC thực tế cho `PortScan` và `DoS/DDoS`

| Lớp / Lớp con | Quy tắc `labelling.py` (LYCOS: IP, giao thức/cổng, khung giờ UTC/ADT) | Số luồng LYCOS | Số luồng CIC | Tỷ lệ luồng CIC khớp quy tắc IP/port/prot của LYCOS | Tỷ lệ luồng CIC nằm trong khung giờ của LYCOS | Khác biệt chính phát hiện được |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `DoS slowloris / dos_slowloris` | src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 12:01-13:11 & 17:24-17:25 UTC | 5,674 | 5,796 | 100.00% | 100.00% | CIC có 1,780 (30.7%) appendices trong nhãn tấn công; CIC gắn BENIGN cho 364 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (4 appendices); LYCOS/CIC=0.979× (-122) |
| `DoS Slowhttptest / dos_slowhttptest` | src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 13:15-13:37 UTC | 4,866 | 5,499 | 100.00% | 100.00% | CIC có 293 (5.3%) appendices trong nhãn tấn công; CIC gắn BENIGN cho 627 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (6 appendices); LYCOS/CIC=0.885× (-633) |
| `DoS Hulk / dos_hulk` | src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 13:43-14:07 UTC | 158,988 | 230,124 | 100.00% | 100.00% | CIC có 68,275 (29.7%) appendices trong nhãn tấn công; CIC gắn BENIGN cho 5,592 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (1,686 appendices); LYCOS/CIC=0.691× (-71,136) |
| `DoS GoldenEye / dos_goldeneye` | src=172.16.0.1, dst=192.168.10.50, dport=80; Wed 14:10-14:19 UTC | 6,765 | 10,293 | 100.00% | 100.00% | CIC có 2,577 (25.0%) appendices trong nhãn tấn công; CIC gắn BENIGN cho 206 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (3 appendices); LYCOS/CIC=0.657× (-3,528) |
| `DDoS / ddos` | src=172.16.0.1, dst=192.168.10.50, ip_prot=6; Fri 18:56:31-19:16:13 UTC | 95,683 | 128,025 | 100.00% | 98.10% | CIC có 23,166 (18.1%) appendices trong nhãn tấn công; CIC gắn BENIGN cho 31,340 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (0 appendices); CIC làm tròn phút (98.1% khớp tuyệt đối, 100.0% trong ±60s); LYCOS/CIC=0.747× (-32,342) |
| `PortScan / portscan` | src=172.16.0.1, dst=192.168.10.50, ip_prot=6; Fri 16:05:30-18:24:02 UTC (drop dst 205.174.165.73 >14:03:13) | 160,106 | 158,804 | 100.00% | 100.00% | CIC gắn BENIGN cho 791 luồng đảo hướng 192.168.10.50->172.16.0.1 trong khung giờ tấn công (787 appendices); LYCOS/CIC=1.008× (+1,302) |

### 8c. Phân rã thành phần `DoS/DDoS` và ranh giới thời gian `T08` (`Train 80%` vs `Test 20%`)

- **Chênh lệch số luồng theo ngày (cùng PCAP, 6 lớp T06)**: Tổng CIC = `2,519,941` vs LYCOS = `1,837,487` (`-682,454`, tỷ số `0.729×`), giảm đồng đều ~25%–31% trên cả 5 ngày (Monday `0.694×`, Tuesday `0.717×`, Wednesday `0.716×`, Thursday `0.746×`, Friday `0.773×`) do CICFlowMeter tách nhỏ luồng dài và tạo TCP appendices. Riêng lớp `DoS/DDoS` giảm từ `379,737` (CIC) xuống `271,976` (LYCOS, `0.716×`), `Brute Force` giảm từ `13,832` xuống `6,962` (`0.503×`), `Bot` giảm từ `1,956` xuống `735` (`0.376×`, do `labelling.py` xóa luồng `dst=205.174.165.73` sau `14:03:13 UTC` [483 Bot + 973 BENIGN trong CIC] và IP `52.6.13.28`/`52.7.235.158`), trong khi **`PortScan` lại tăng nhẹ từ `158,804` (CIC) lên `160,106` (LYCOS, `+1,302`, `1.008×`)**.
- **Quy tắc gán nhãn `PortScan` & `DoS/DDoS` trong `labelling.py` KHỚP gần như tuyệt đối với CIC về IP, cổng/giao thức và khung giờ**: `100.00%` luồng CIC thuộc 4 lớp DoS Thứ Tư (`slowloris`, `Slowhttptest`, `Hulk`, `GoldenEye`), `99.998%` (`128,022/128,025`) luồng CIC `DDoS` Thứ Sáu, và `99.996%` (`158,797/158,804`, chỉ 7 luồng không phải TCP) luồng CIC `PortScan` Thứ Sáu khớp đúng quy tắc `(172.16.0.1 -> 192.168.10.50, dport=80 hoặc ip_prot=6)` của `labelling.py`. Về khung giờ, `100.00%` khớp trong biên độ `±60s` (do CIC làm tròn nhãn thời gian về phút nguyên `:00`; chỉ `1.9%` DDoS ở phút `18:56:00` nằm trước mốc `18:56:31` của LYCOS do làm tròn phút), và có đúng **`0`** luồng CIC-BENIGN chiều xuôi nằm trong quy tắc tấn công của LYCOS.
- **Khác biệt thực sự về nhãn/luồng nằm ở các luồng đảo hướng & TCP appendices của CIC**: Trong chính khung giờ tấn công, CICFlowMeter sinh ra **`31,340`** luồng đảo hướng `192.168.10.50 -> 172.16.0.1` gắn nhãn **`BENIGN`** ở Thứ Sáu DDoS (trong đó `0` là appendices), **`6,789`** luồng đảo hướng gắn nhãn `BENIGN` ở Thứ Tư DoS, và **`791`** luồng đảo hướng gắn nhãn `BENIGN` ở Thứ Sáu PortScan (so với chỉ `7` luồng ở LYCOS Thứ Sáu và `6` ở LYCOS Thứ Tư). Ngoài ra, bản thân các luồng gắn nhãn tấn công `DoS/DDoS` của CIC chứa **`18.1%–30.7%`** TCP appendices (`DoS Hulk` `68,275` = `29.7%`, `DDoS` `23,166` = `18.1%`), trong khi `PortScan` có `0.00%` (`4/158,804`) appendices.
- **Cấu trúc chia thời gian `T08` (`Train 80%` / `Test 20%`) đồng nhất giữa hai bộ**: Ở **cả hai bộ dữ liệu**, tập `Test (20%)` của `DoS/DDoS` đều là **`100%` lớp con `DDoS` Thứ Sáu** (`CIC = 75,948`, `LYCOS = 54,396`), còn tập `Train (80%)` chứa đủ 4 lớp DoS Thứ Tư cộng phần đầu `DDoS` Thứ Sáu (`CIC = 52,077`, `LYCOS = 41,287`). Với `PortScan`, ranh giới thời gian Train/Test cũng gần như trùng khớp (`CIC`: `17:55:00 UTC`, `LYCOS`: `17:55:45 UTC`).
- **Bằng chứng tách nguyên nhân trực tiếp trên tập `Train` (40 đặc trưng hài hòa, 0 rò rỉ test)**: Vì quy tắc nhãn `PortScan` và `DoS/DDoS` giữa CIC và LYCOS khớp `99.996%–100%` về IP/cổng/khung giờ, **khác biệt nhãn KHÔNG phải nguyên nhân chính làm `PortScan` và `DoS/DDoS` thất bại**. Kiểm tra trên tập `Train` của **chính 40 đặc trưng hài hòa** (`flag_buggy=False` ở T07) phát hiện khác biệt sâu ở cấp độ trích xuất đặc trưng của hai công cụ trên cùng lưu lượng PCAP: (i) với **`PortScan`**, CICFlowMeter xuất `Bwd Packet Length Max/Min/Mean` trung vị = **`6` bytes** (gồm 6 byte đệm Ethernet của khung TCP RST-ACK ngắn) trong khi LycoSTand xuất **`0` bytes** (chỉ tính payload TCP), và `RST Flag Count` trung vị CIC = **`0`** vs LYCOS `flag_rst` = **`1`**; (ii) với **`DDoS` (trên tập Train)**, `Init_Win_bytes_backward` trung vị CIC = **`229`** vs LYCOS `bwd_tcp_init_win_bytes` = **`29200`** (lệch `128×`), `FIN Flag Count` trung vị CIC = `0` vs LYCOS `flag_fin` = `1`, và `Fwd IAT Total` trung vị CIC = **`173,053` µs** (`p90 = 73,800,000` µs) vs LYCOS `fwd_iat_tot` = **`2,133` µs** (`p90 = 24,762` µs, trung vị lệch **`81×`** do cơ chế đóng luồng/timeout khác nhau).

## 9. Kiểm kê ổn định số học, nhất quán nội bộ & Tài nguyên
- **Tập 64 đặc trưng (gốc T16)**: `30/30` mô hình (`completed_all_rounds = True`), `0` NaN/Inf; `0` lá `|value| > 50` trên `LightGBM` (`10/10`), `CatBoost` (`10/10`) và `XGBoost LYCOS` (`5/5`); riêng `XGBoost CIC_64` có `1/40,088` lá = `+56.060566` lặp tất định qua 5 seed (`5` lá tổng), khớp mức `+51.8081` của XGBoost T10 gốc. Nhất quán nội bộ `60/60`: `all_consistent = True`, `max_abs_diff = 2.22e-16`.
- **Tập 40 đặc trưng hài hòa (Phần B.1)**: Thời gian chạy **`1708.28s`**, RAM đỉnh **`2415.4 MiB`**, tệp nhãn nén `data/processed/t16_aux/t16_harmonized_40_ypred.npz`: **`0.4 MiB`** (`sha256=0b9a4634`).
- **Kiểm tra nhãn CIC vs LYCOS (Phần B.2)**: Thời gian chạy **`4.73s`**, RAM đỉnh **`2117.94 MiB`**, tải thêm dữ liệu: **`0 B`**.
- **Ngân sách đĩa hiện tại**: Tổng `data/raw + data/processed` = **`5.484 / 10.0 GB`** (`<= 10 GB`: `True`), ổ `D:` còn trống **`23.757 GB`** (`>= 20.0 GB`: `True`).

## 10. Điểm dừng CHECKPOINT T16 (sau Phần A & B) — Chờ người dùng duyệt
- Trạng thái theo quyết định duyệt có điều kiện: **AC1 = PASS** (sau Phần A), **AC2 = PASS**, **AC3 = đã viết lại đúng nguyên văn Phần A.7** (chờ người dùng xác nhận chuyển từ PARTIAL sang PASS).
- **CHƯA chuyển `SHOR-17` sang `Done`** và **CHƯA bắt đầu `SHOR-18` (`T17`)** cho đến khi người dùng duyệt lại toàn bộ Phần A và Phần B.
