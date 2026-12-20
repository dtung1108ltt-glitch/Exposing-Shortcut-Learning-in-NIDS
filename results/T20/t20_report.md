# T20 (SHOR-21): Thí nghiệm Ablation Xóa Top-k Đặc trưng Đường tắt (CHECKPOINT)

- **Thời điểm hoàn tất:** `2026-12-20T14:14:41+07:00` | **Commit gốc:** `f54ea94`
- **Nguồn xếp hạng đặc trưng (KHÔNG chạm tập test, Quy tắc B.1):** Xếp hạng thuần trên **TẬP TRAIN** bằng gain/importance từ các mô hình đã huấn luyện ở T10–T12 trên CIC-IDS2017 (`XGBoost`: `total_gain` T10; `LightGBM`: `gain` T11; `CatBoost`: `PredictionValuesChange` T12, trung bình 5 seed `42..46`, gộp 3 cột trùng T07 rồi chiếu lên không gian đối xứng 64 cặp ánh xạ 1-1 T07). **Tuyệt đối không dùng SHAP tập test của T17/T18.**
- **Tái sử dụng mốc `k=0` (Quy tắc B.4):** Tái sử dụng trực tiếp dự đoán 64 đặc trưng của T16 (`data/processed/t16_aux/t16_test_ypred.npz`, khớp `max_diff < 1e-6` với `results/T16/t16_metrics_per_seed.csv`).
- **Ngân sách & Giảm lược đã áp dụng (Quy tắc B.6 — đã ghi `DECISION` và được người dùng duyệt):** (1) Sau benchmark 1 mô hình/họ (ước tính 5 seed = `14,421.7s` ~ 4.01 giờ > 2.5 giờ), giảm LightGBM & CatBoost từ 5 xuống **3 seed (`42, 43, 44`)**, XGBoost **1 seed (`42`, GPU tất định)**. (2) Do CPU thermal/power throttle làm LightGBM chậm từ `211s/cặp` lên `~870s/cặp`, áp dụng thêm giảm lược bước (2) **bỏ `k=1` ở LightGBM seed 43–44** (giữ `k=1` đã xong ở seed 42) và bước (3) **giảm `control-random` của LightGBM từ 3 xuống 1 lần rút (`draw=42`) trên cả 3 seed `42..44`**. XGBoost (`22` mô hình) và CatBoost (`66` mô hình) vẫn chạy đầy đủ cả 4 mức `k = 1, 3, 5, 10` và 3 lần rút ngẫu nhiên. Tổng số mô hình huấn luyện mới: **134 mô hình** (0 lưu tệp mô hình; chỉ lưu `data/processed/t20_aux/t20_test_ypred.npz`).
- **Tài nguyên thực tế:** Thời gian chạy `13959.8s` (`232.7` phút) | Peak RAM `3050.27 MiB` | Ngân sách đĩa `6.456 / 10.0 GiB`, ổ `D:` trống `22.682 GiB` (>= 20.5 GiB ở mọi khối chạy).
- **Kiểm kê ổn định số học & nhất quán nội bộ:** `134/134` mô hình 0 NaN/Inf, `completed_all_rounds=True`, `max_consistency_diff=3.33e-16`.

## 1. Danh sách Top-10 đặc trưng bị xóa theo xếp hạng thuần tập Train (T10–T12)

- **XGBoost — `(a) buggy-top-10` (CIC):** `Fwd Header Length`, `Flow IAT Min`, `Bwd Header Length`, `Fwd IAT Min`, `Flow Duration`, `Flow Bytes/s`, `Flow IAT Mean`, `Packet Length Std`, `min_seg_size_forward`, `Packet Length Mean`
- **XGBoost — `(b) control-important-10` (CIC):** `Bwd Packet Length Std`, `Bwd Packets/s`, `Init_Win_bytes_backward`, `PSH Flag Count`, `Init_Win_bytes_forward`, `Fwd Packet Length Mean`, `Max Packet Length`, `Bwd IAT Min`, `Min Packet Length`, `Bwd Packet Length Max`
- **LightGBM — `(a) buggy-top-10` (CIC):** `Fwd Header Length`, `Flow Bytes/s`, `min_seg_size_forward`, `Fwd IAT Min`, `Flow IAT Min`, `Flow IAT Mean`, `Packet Length Std`, `Down/Up Ratio`, `Flow Packets/s`, `Packet Length Mean`
- **LightGBM — `(b) control-important-10` (CIC):** `Bwd Packets/s`, `Bwd Packet Length Std`, `Init_Win_bytes_backward`, `Min Packet Length`, `Init_Win_bytes_forward`, `Bwd Packet Length Min`, `PSH Flag Count`, `Fwd Packet Length Max`, `Total Fwd Packets`, `FIN Flag Count`
- **CatBoost — `(a) buggy-top-10` (CIC):** `min_seg_size_forward`, `Fwd Header Length`, `Fwd IAT Min`, `Flow Bytes/s`, `Flow IAT Min`, `Bwd Header Length`, `Flow Duration`, `Packet Length Mean`, `Flow IAT Max`, `Flow IAT Mean`
- **CatBoost — `(b) control-important-10` (CIC):** `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `PSH Flag Count`, `Bwd Packets/s`, `Bwd Packet Length Mean`, `Bwd Packet Length Std`, `Fwd Packet Length Max`, `Fwd IAT Mean`, `Total Length of Bwd Packets`, `Flow IAT Std`
- **`(c) control-random` (k=10, draw seed=42):** `Active Min`, `Active Std`, `Bwd IAT Std`, `FIN Flag Count`, `Fwd Packet Length Mean`, `Fwd Packets/s`, `Idle Mean`, `Max Packet Length`, `RST Flag Count`, `Total Fwd Packets`
- **`(c) control-random` (k=10, draw seed=43):** `ACK Flag Count`, `Active Max`, `Bwd Packet Length Mean`, `Bwd Packets/s`, `Flow IAT Std`, `Fwd IAT Mean`, `Fwd PSH Flags`, `Fwd Packet Length Max`, `Fwd Packet Length Min`, `Min Packet Length`
- **`(c) control-random` (k=10, draw seed=44):** `Active Min`, `Active Std`, `Bwd IAT Min`, `Bwd IAT Total`, `FIN Flag Count`, `Fwd PSH Flags`, `Fwd Packet Length Max`, `Fwd Packet Length Min`, `Idle Min`, `Total Fwd Packets`
- *(Trên LYCOS-IDS2017, áp dụng đối xứng đúng 10 đặc trưng đối ứng 1-1 tương ứng từ `results/T07/mapping.csv`.)*

## 2. Bảng kết quả Ablation Nội miền (`CIC→CIC` và `LYCOS→LYCOS`)

| Mô hình | Miền | Biến thể | k | Macro-F1(6) Mean ± Std [s42 Boot 95% CI] | Macro-F1(5 bỏ Bot) | MCC | FNR (%) | FPR (%) | Δ F1(6) vs k=0 | Δ MCC vs k=0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | `CIC->CIC` | `baseline_k0` | 0 | **88.91%** ± det. [88.57%, 89.27%] | 98.56% | 99.21% | 0.17% | 0.3173% | 0.00 pp | 0.00 pp |
| XGBoost | `CIC->CIC` | `buggy_top_k` | 1 | **88.00%** ± det. [87.66%, 88.34%] | 98.60% | 99.04% | 0.17% | 0.3973% | -0.91 pp | -0.17 pp |
| XGBoost | `CIC->CIC` | `buggy_top_k` | 3 | **86.07%** ± det. [85.75%, 86.41%] | 98.26% | 98.63% | 0.19% | 0.5895% | -2.84 pp | -0.58 pp |
| XGBoost | `CIC->CIC` | `buggy_top_k` | 5 | **81.53%** ± det. [80.80%, 82.21%] | 91.97% | 98.73% | 0.33% | 0.4971% | -7.38 pp | -0.48 pp |
| XGBoost | `CIC->CIC` | `buggy_top_k` | 10 | **84.16%** ± det. [83.38%, 84.93%] | 91.22% | 99.25% | 0.34% | 0.2412% | -4.75 pp | +0.04 pp |
| XGBoost | `CIC->CIC` | `control_important` | 1 | **89.91%** ± det. [89.51%, 90.29%] | 98.54% | 99.34% | 0.17% | 0.2549% | +1.00 pp | +0.13 pp |
| XGBoost | `CIC->CIC` | `control_important` | 3 | **89.98%** ± det. [89.58%, 90.39%] | 98.41% | 99.34% | 0.20% | 0.2463% | +1.07 pp | +0.13 pp |
| XGBoost | `CIC->CIC` | `control_important` | 5 | **84.48%** ± det. [83.93%, 84.95%] | 91.47% | 97.09% | 1.46% | 0.9598% | -4.43 pp | -2.12 pp |
| XGBoost | `CIC->CIC` | `control_important` | 10 | **84.43%** ± det. [83.89%, 84.90%] | 91.41% | 97.08% | 1.47% | 0.9588% | -4.48 pp | -2.13 pp |
| XGBoost | `CIC->CIC` | `control_random` | 10 | **88.83%** ± det. [87.69%, 88.36%] | 98.54% | 99.05% | 0.18% | 0.3895% | -0.08 pp | -0.16 pp |
| XGBoost | `LYCOS->LYCOS` | `baseline_k0` | 0 | **98.73%** ± det. [98.30%, 99.08%] | 98.95% | 99.86% | 0.16% | 0.0197% | 0.00 pp | 0.00 pp |
| XGBoost | `LYCOS->LYCOS` | `buggy_top_k` | 1 | **98.83%** ± det. [98.41%, 99.17%] | 99.06% | 99.86% | 0.15% | 0.0193% | +0.09 pp | 0.00 pp |
| XGBoost | `LYCOS->LYCOS` | `buggy_top_k` | 3 | **98.53%** ± det. [98.08%, 98.91%] | 98.70% | 99.85% | 0.16% | 0.0204% | -0.20 pp | -0.01 pp |
| XGBoost | `LYCOS->LYCOS` | `buggy_top_k` | 5 | **94.66%** ± det. [93.98%, 95.29%] | 93.66% | 99.73% | 0.31% | 0.0394% | -4.08 pp | -0.13 pp |
| XGBoost | `LYCOS->LYCOS` | `buggy_top_k` | 10 | **94.74%** ± det. [94.10%, 95.36%] | 93.76% | 99.74% | 0.29% | 0.0398% | -3.99 pp | -0.12 pp |
| XGBoost | `LYCOS->LYCOS` | `control_important` | 1 | **99.19%** ± det. [98.92%, 99.41%] | 99.09% | 99.87% | 0.15% | 0.0201% | +0.45 pp | +0.01 pp |
| XGBoost | `LYCOS->LYCOS` | `control_important` | 3 | **98.77%** ± det. [98.37%, 99.12%] | 98.98% | 99.86% | 0.15% | 0.0201% | +0.03 pp | 0.00 pp |
| XGBoost | `LYCOS->LYCOS` | `control_important` | 5 | **98.85%** ± det. [98.46%, 99.18%] | 99.09% | 99.86% | 0.15% | 0.0215% | +0.12 pp | 0.00 pp |
| XGBoost | `LYCOS->LYCOS` | `control_important` | 10 | **99.09%** ± det. [98.78%, 99.37%] | 99.11% | 99.86% | 0.15% | 0.0222% | +0.36 pp | 0.00 pp |
| XGBoost | `LYCOS->LYCOS` | `control_random` | 10 | **98.86%** ± det. [98.49%, 99.20%] | 99.04% | 99.86% | 0.15% | 0.0203% | +0.13 pp | 0.00 pp |
| LightGBM | `CIC->CIC` | `baseline_k0` | 0 | **89.82%** ± 0.59% [89.91%, 90.62%] | 98.81% | 99.31% | 0.15% | 0.2716% | 0.00 pp | 0.00 pp |
| LightGBM | `CIC->CIC` | `buggy_top_k` | 1 | **90.38%** ± 0.00% [90.01%, 90.77%] | 98.88% | 99.37% | 0.16% | 0.2419% | +0.56 pp | +0.06 pp |
| LightGBM | `CIC->CIC` | `buggy_top_k` | 3 | **90.32%** ± 0.25% [90.20%, 90.95%] | 98.75% | 99.37% | 0.15% | 0.2383% | +0.50 pp | +0.06 pp |
| LightGBM | `CIC->CIC` | `buggy_top_k` | 5 | **87.76%** ± 0.30% [87.57%, 88.66%] | 95.60% | 99.31% | 0.22% | 0.2481% | -2.07 pp | 0.00 pp |
| LightGBM | `CIC->CIC` | `buggy_top_k` | 10 | **87.61%** ± 0.43% [87.51%, 88.61%] | 95.40% | 99.32% | 0.23% | 0.2438% | -2.22 pp | +0.01 pp |
| LightGBM | `CIC->CIC` | `control_important` | 1 | **90.29%** ± 0.00% [89.92%, 90.65%] | 98.88% | 99.36% | 0.16% | 0.2465% | +0.46 pp | +0.05 pp |
| LightGBM | `CIC->CIC` | `control_important` | 3 | **90.06%** ± 0.01% [89.67%, 90.48%] | 98.53% | 99.33% | 0.18% | 0.2472% | +0.24 pp | +0.02 pp |
| LightGBM | `CIC->CIC` | `control_important` | 5 | **84.42%** ± 0.04% [83.94%, 84.98%] | 91.41% | 97.09% | 1.48% | 0.9495% | -5.40 pp | -2.22 pp |
| LightGBM | `CIC->CIC` | `control_important` | 10 | **84.37%** ± 0.02% [83.84%, 84.86%] | 91.35% | 97.09% | 1.49% | 0.9484% | -5.45 pp | -2.22 pp |
| LightGBM | `CIC->CIC` | `control_random` | 10 | **89.20%** ± 0.56% [88.68%, 89.32%] | 98.77% | 99.22% | 0.17% | 0.3113% | -0.62 pp | -0.09 pp |
| LightGBM | `LYCOS->LYCOS` | `baseline_k0` | 0 | **99.18%** ± 0.04% [98.95%, 99.43%] | 99.08% | 99.88% | 0.12% | 0.0160% | 0.00 pp | 0.00 pp |
| LightGBM | `LYCOS->LYCOS` | `buggy_top_k` | 1 | **99.20%** ± 0.00% [98.97%, 99.46%] | 99.11% | 99.88% | 0.14% | 0.0133% | +0.03 pp | 0.00 pp |
| LightGBM | `LYCOS->LYCOS` | `buggy_top_k` | 3 | **99.17%** ± 0.02% [98.93%, 99.42%] | 99.07% | 99.88% | 0.13% | 0.0149% | -0.01 pp | 0.00 pp |
| LightGBM | `LYCOS->LYCOS` | `buggy_top_k` | 5 | **97.47%** ± 0.04% [97.03%, 97.89%] | 97.03% | 99.82% | 0.18% | 0.0287% | -1.71 pp | -0.06 pp |
| LightGBM | `LYCOS->LYCOS` | `buggy_top_k` | 10 | **97.25%** ± 0.16% [96.64%, 97.56%] | 96.77% | 99.82% | 0.18% | 0.0289% | -1.93 pp | -0.06 pp |
| LightGBM | `LYCOS->LYCOS` | `control_important` | 1 | **99.18%** ± 0.00% [98.91%, 99.43%] | 99.08% | 99.89% | 0.13% | 0.0133% | 0.00 pp | +0.01 pp |
| LightGBM | `LYCOS->LYCOS` | `control_important` | 3 | **99.18%** ± 0.04% [98.94%, 99.44%] | 99.08% | 99.88% | 0.14% | 0.0153% | 0.00 pp | 0.00 pp |
| LightGBM | `LYCOS->LYCOS` | `control_important` | 5 | **99.14%** ± 0.04% [98.85%, 99.36%] | 99.03% | 99.87% | 0.14% | 0.0167% | -0.04 pp | -0.01 pp |
| LightGBM | `LYCOS->LYCOS` | `control_important` | 10 | **99.10%** ± 0.03% [98.86%, 99.36%] | 98.99% | 99.87% | 0.15% | 0.0167% | -0.07 pp | -0.01 pp |
| LightGBM | `LYCOS->LYCOS` | `control_random` | 10 | **99.10%** ± 0.03% [98.85%, 99.37%] | 98.99% | 99.87% | 0.13% | 0.0176% | -0.07 pp | -0.01 pp |
| CatBoost | `CIC->CIC` | `baseline_k0` | 0 | **89.23%** ± 1.20% [89.68%, 90.49%] | 98.14% | 99.16% | 0.23% | 0.3176% | 0.00 pp | 0.00 pp |
| CatBoost | `CIC->CIC` | `buggy_top_k` | 1 | **85.98%** ± 1.44% [84.37%, 85.02%] | 97.86% | 97.39% | 0.23% | 1.1825% | -3.25 pp | -1.77 pp |
| CatBoost | `CIC->CIC` | `buggy_top_k` | 3 | **87.96%** ± 1.10% [88.11%, 89.12%] | 96.48% | 99.21% | 0.24% | 0.2936% | -1.27 pp | +0.05 pp |
| CatBoost | `CIC->CIC` | `buggy_top_k` | 5 | **77.53%** ± 1.23% [75.99%, 77.83%] | 84.86% | 99.24% | 0.64% | 0.1601% | -11.70 pp | +0.08 pp |
| CatBoost | `CIC->CIC` | `buggy_top_k` | 10 | **74.70%** ± 2.44% [75.40%, 77.08%] | 83.90% | 97.60% | 0.69% | 0.9342% | -14.53 pp | -1.57 pp |
| CatBoost | `CIC->CIC` | `control_important` | 1 | **88.63%** ± 1.02% [88.71%, 89.51%] | 97.41% | 97.65% | 0.32% | 1.0205% | -0.60 pp | -1.51 pp |
| CatBoost | `CIC->CIC` | `control_important` | 3 | **84.11%** ± 0.25% [83.63%, 84.61%] | 91.09% | 97.07% | 1.50% | 0.9524% | -5.13 pp | -2.10 pp |
| CatBoost | `CIC->CIC` | `control_important` | 5 | **84.18%** ± 0.17% [83.70%, 84.67%] | 91.11% | 97.07% | 1.50% | 0.9511% | -5.06 pp | -2.09 pp |
| CatBoost | `CIC->CIC` | `control_important` | 10 | **84.14%** ± 0.12% [83.46%, 84.56%] | 91.19% | 97.07% | 1.49% | 0.9553% | -5.10 pp | -2.10 pp |
| CatBoost | `CIC->CIC` | `control_random` | 10 | **88.95%** ± 1.20% [88.65%, 89.42%] | 98.32% | 99.01% | 0.23% | 0.3929% | -0.29 pp | -0.15 pp |
| CatBoost | `LYCOS->LYCOS` | `baseline_k0` | 0 | **99.27%** ± 0.04% [99.06%, 99.51%] | 99.19% | 99.87% | 0.13% | 0.0179% | 0.00 pp | 0.00 pp |
| CatBoost | `LYCOS->LYCOS` | `buggy_top_k` | 1 | **99.21%** ± 0.08% [98.94%, 99.39%] | 99.12% | 99.75% | 0.14% | 0.0808% | -0.06 pp | -0.12 pp |
| CatBoost | `LYCOS->LYCOS` | `buggy_top_k` | 3 | **97.24%** ± 0.08% [96.93%, 97.70%] | 96.80% | 99.74% | 0.16% | 0.0806% | -2.03 pp | -0.13 pp |
| CatBoost | `LYCOS->LYCOS` | `buggy_top_k` | 5 | **90.41%** ± 0.57% [88.89%, 90.66%] | 88.56% | 99.67% | 0.44% | 0.0245% | -8.86 pp | -0.20 pp |
| CatBoost | `LYCOS->LYCOS` | `buggy_top_k` | 10 | **90.16%** ± 0.93% [88.15%, 90.00%] | 88.26% | 99.67% | 0.46% | 0.0251% | -9.11 pp | -0.21 pp |
| CatBoost | `LYCOS->LYCOS` | `control_important` | 1 | **99.15%** ± 0.15% [99.04%, 99.51%] | 99.12% | 99.75% | 0.13% | 0.0808% | -0.11 pp | -0.12 pp |
| CatBoost | `LYCOS->LYCOS` | `control_important` | 3 | **99.22%** ± 0.13% [99.11%, 99.55%] | 99.14% | 99.87% | 0.14% | 0.0195% | -0.04 pp | -0.01 pp |
| CatBoost | `LYCOS->LYCOS` | `control_important` | 5 | **99.22%** ± 0.06% [98.94%, 99.47%] | 99.15% | 99.81% | 0.14% | 0.0504% | -0.05 pp | -0.07 pp |
| CatBoost | `LYCOS->LYCOS` | `control_important` | 10 | **99.26%** ± 0.01% [99.02%, 99.47%] | 99.18% | 99.81% | 0.13% | 0.0500% | -0.01 pp | -0.06 pp |
| CatBoost | `LYCOS->LYCOS` | `control_random` | 10 | **99.20%** ± 0.01% [98.95%, 99.43%] | 99.15% | 99.87% | 0.13% | 0.0192% | -0.07 pp | 0.00 pp |

## 3. Bảng kết quả Ablation Chéo bộ dữ liệu (`CIC→LYCOS`)

| Mô hình | Biến thể xóa trên CIC | k | Macro-F1(6) Mean ± Std [s42 Boot 95% CI] | Macro-F1(5 bỏ Bot) | MCC | FNR (%) | FPR (%) | Δ F1(6) vs k=0 | Δ MCC vs k=0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | `baseline_k0` | 0 | **62.19%** ± det. [61.52%, 62.83%] | 56.88% | 16.21% | 96.94% | 0.0229% | 0.00 pp | 0.00 pp |
| XGBoost | `buggy_top_k` | 1 | **62.28%** ± det. [61.60%, 62.93%] | 56.42% | 16.18% | 96.91% | 0.0330% | +0.09 pp | -0.03 pp |
| XGBoost | `buggy_top_k` | 3 | **58.65%** ± det. [57.99%, 59.27%] | 51.67% | 13.00% | 97.76% | 0.1035% | -3.54 pp | -3.21 pp |
| XGBoost | `buggy_top_k` | 5 | **55.09%** ± det. [54.16%, 56.05%] | 47.48% | 12.96% | 98.07% | 0.0283% | -7.10 pp | -3.26 pp |
| XGBoost | `buggy_top_k` | 10 | **51.19%** ± det. [50.08%, 52.29%] | 46.80% | 12.89% | 98.03% | 0.0240% | -11.00 pp | -3.33 pp |
| XGBoost | `control_important` | 1 | **63.54%** ± det. [62.87%, 64.18%] | 58.67% | 22.48% | 94.01% | 0.0061% | +1.35 pp | +6.27 pp |
| XGBoost | `control_important` | 3 | **80.53%** ± det. [79.86%, 81.06%] | 78.16% | 77.28% | 36.20% | 0.0050% | +18.33 pp | +61.07 pp |
| XGBoost | `control_important` | 5 | **66.17%** ± det. [65.29%, 67.14%] | 78.09% | 77.13% | 36.34% | 0.0047% | +3.98 pp | +60.91 pp |
| XGBoost | `control_important` | 10 | **80.06%** ± det. [79.34%, 80.68%] | 78.04% | 77.21% | 36.25% | 0.0057% | +17.87 pp | +60.99 pp |
| XGBoost | `control_random` | 10 | **57.70%** ± det. [58.24%, 60.45%] | 56.74% | 16.59% | 96.82% | 0.0134% | -4.49 pp | +0.37 pp |
| LightGBM | `baseline_k0` | 0 | **57.83%** ± 5.25% [57.66%, 58.16%] | 69.21% | 50.54% | 68.67% | 0.0017% | 0.00 pp | 0.00 pp |
| LightGBM | `buggy_top_k` | 1 | **63.55%** ± 0.00% [63.12%, 64.10%] | 75.99% | 70.64% | 45.31% | 0.0029% | +5.72 pp | +20.10 pp |
| LightGBM | `buggy_top_k` | 3 | **52.37%** ± 4.64% [49.28%, 50.29%] | 62.66% | 32.41% | 86.05% | 0.0023% | -5.46 pp | -18.14 pp |
| LightGBM | `buggy_top_k` | 5 | **58.00%** ± 3.63% [56.89%, 58.18%] | 69.42% | 60.53% | 57.78% | 0.0187% | +0.18 pp | +9.98 pp |
| LightGBM | `buggy_top_k` | 10 | **54.77%** ± 9.21% [60.01%, 60.99%] | 65.72% | 50.58% | 64.66% | 0.0207% | -3.06 pp | +0.04 pp |
| LightGBM | `control_important` | 1 | **54.03%** ± 0.00% [53.61%, 54.61%] | 64.57% | 37.87% | 82.83% | 0.0029% | -3.80 pp | -12.67 pp |
| LightGBM | `control_important` | 3 | **80.74%** ± 0.05% [80.12%, 81.20%] | 78.01% | 77.28% | 36.22% | 0.0044% | +22.92 pp | +26.74 pp |
| LightGBM | `control_important` | 5 | **80.89%** ± 0.05% [80.28%, 81.31%] | 78.04% | 77.19% | 36.22% | 0.0390% | +23.07 pp | +26.64 pp |
| LightGBM | `control_important` | 10 | **65.37%** ± 0.54% [65.11%, 66.95%] | 77.82% | 77.11% | 36.42% | 0.0023% | +7.54 pp | +26.57 pp |
| LightGBM | `control_random` | 10 | **64.22%** ± 0.70% [64.53%, 65.56%] | 76.88% | 72.82% | 42.36% | 0.0021% | +6.39 pp | +22.28 pp |
| CatBoost | `baseline_k0` | 0 | **61.50%** ± 3.91% [61.55%, 62.21%] | 73.45% | 67.54% | 49.13% | 0.0057% | 0.00 pp | 0.00 pp |
| CatBoost | `buggy_top_k` | 1 | **62.64%** ± 1.67% [63.25%, 64.85%] | 73.94% | 73.79% | 40.96% | 0.0180% | +1.14 pp | +6.25 pp |
| CatBoost | `buggy_top_k` | 3 | **36.97%** ± 5.13% [30.53%, 31.81%] | 44.37% | 16.26% | 96.24% | 0.0167% | -24.53 pp | -51.28 pp |
| CatBoost | `buggy_top_k` | 5 | **16.59%** ± 3.77% [20.46%, 21.40%] | 19.91% | 2.61% | 99.78% | 0.0128% | -44.91 pp | -64.93 pp |
| CatBoost | `buggy_top_k` | 10 | **14.79%** ± 0.60% [14.44%, 14.47%] | 17.74% | 5.33% | 99.23% | 0.0136% | -46.72 pp | -62.22 pp |
| CatBoost | `control_important` | 1 | **41.14%** ± 7.75% [45.52%, 46.24%] | 49.37% | 72.40% | 42.93% | 0.0017% | -20.36 pp | +4.86 pp |
| CatBoost | `control_important` | 3 | **64.81%** ± 0.21% [64.28%, 64.83%] | 77.50% | 77.12% | 36.35% | 0.0131% | +3.30 pp | +9.57 pp |
| CatBoost | `control_important` | 5 | **63.38%** ± 1.25% [64.18%, 64.80%] | 76.05% | 77.06% | 36.42% | 0.0111% | +1.88 pp | +9.52 pp |
| CatBoost | `control_important` | 10 | **56.57%** ± 8.04% [54.01%, 56.93%] | 66.24% | 76.48% | 37.26% | 0.0103% | -4.93 pp | +8.94 pp |
| CatBoost | `control_random` | 10 | **38.40%** ± 8.20% [31.87%, 34.17%] | 45.55% | 42.82% | 74.01% | 0.0044% | -23.10 pp | -24.72 pp |

## 4. Bảng chênh lệch theo seed: `(a) buggy-top-k − (b) control-important` (Quy tắc B.7)

> *Quy tắc diễn giải (B.7):* Chênh lệch nhỏ hơn `1 std` (`|Δ| < std`) được gắn nhãn **`<= 1 std (không diễn giải)`**. Giá trị `< 0` nghĩa là xóa `(a) buggy-top-k` làm hiệu năng thấp hơn xóa `(b) control-important`; giá trị `> 0` nghĩa là xóa `(b) control-important` gây hại nhiều hơn (hoặc xóa `(a)` giúp cải thiện hơn ở `CIC→LYCOS`).

| Mô hình | Hướng | k | Δ F1(6) `(a)−(b)` | Δ F1(5 bỏ Bot) `(a)−(b)` | Δ MCC `(a)−(b)` | Δ FNR `(a)−(b)` | Vượt 1 std (F1-6 / MCC)? |
|---|---|---:|---:|---:|---:|---:|:---:|
| XGBoost | `CIC->CIC` | 1 | -1.90 pp (det.) | +0.06 pp (det.) | -0.30 pp (det.) | 0.00 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->CIC` | 3 | -3.91 pp (det.) | -0.15 pp (det.) | -0.71 pp (det.) | 0.00 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->CIC` | 5 | -2.95 pp (det.) | +0.50 pp (det.) | +1.63 pp (det.) | -1.12 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->CIC` | 10 | -0.27 pp (det.) | -0.19 pp (det.) | +2.17 pp (det.) | -1.13 pp (det.) | N/A (1 seed det.) |
| XGBoost | `LYCOS->LYCOS` | 1 | -0.36 pp (det.) | -0.04 pp (det.) | 0.00 pp (det.) | 0.00 pp (det.) | N/A (1 seed det.) |
| XGBoost | `LYCOS->LYCOS` | 3 | -0.23 pp (det.) | -0.28 pp (det.) | -0.01 pp (det.) | +0.01 pp (det.) | N/A (1 seed det.) |
| XGBoost | `LYCOS->LYCOS` | 5 | -4.20 pp (det.) | -5.43 pp (det.) | -0.13 pp (det.) | +0.16 pp (det.) | N/A (1 seed det.) |
| XGBoost | `LYCOS->LYCOS` | 10 | -4.35 pp (det.) | -5.35 pp (det.) | -0.13 pp (det.) | +0.14 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->LYCOS` | 1 | -1.26 pp (det.) | -2.25 pp (det.) | -6.30 pp (det.) | +2.91 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->LYCOS` | 3 | -21.88 pp (det.) | -26.48 pp (det.) | -64.28 pp (det.) | +61.56 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->LYCOS` | 5 | -11.08 pp (det.) | -30.61 pp (det.) | -64.17 pp (det.) | +61.72 pp (det.) | N/A (1 seed det.) |
| XGBoost | `CIC->LYCOS` | 10 | -28.87 pp (det.) | -31.24 pp (det.) | -64.32 pp (det.) | +61.78 pp (det.) | N/A (1 seed det.) |
| LightGBM | `CIC->CIC` | 1 | +0.10 pp (s42 only) | 0.00 pp (s42 only) | +0.01 pp (s42 only) | 0.00 pp (s42 only) | N/A (giảm lược bước 2: 1 seed) |
| LightGBM | `CIC->CIC` | 3 | +0.26 pp ± 0.24% | +0.22 pp ± 0.10% | +0.04 pp ± 0.02% | -0.04 pp ± 0.02% | Có / Có |
| LightGBM | `CIC->CIC` | 5 | +3.33 pp ± 0.27% | +4.19 pp ± 0.37% | +2.22 pp ± 0.01% | -1.27 pp ± 0.01% | Có / Có |
| LightGBM | `CIC->CIC` | 10 | +3.24 pp ± 0.44% | +4.05 pp ± 0.57% | +2.23 pp ± 0.01% | -1.26 pp ± 0.01% | Có / Có |
| LightGBM | `LYCOS->LYCOS` | 1 | +0.03 pp (s42 only) | +0.03 pp (s42 only) | -0.01 pp (s42 only) | +0.01 pp (s42 only) | N/A (giảm lược bước 2: 1 seed) |
| LightGBM | `LYCOS->LYCOS` | 3 | -0.01 pp ± 0.04% | -0.01 pp ± 0.05% | 0.00 pp ± 0.00% | -0.01 pp ± 0.01% | Không (<=1σ) / Có |
| LightGBM | `LYCOS->LYCOS` | 5 | -1.67 pp ± 0.03% | -2.00 pp ± 0.04% | -0.05 pp ± 0.00% | +0.04 pp ± 0.01% | Có / Có |
| LightGBM | `LYCOS->LYCOS` | 10 | -1.85 pp ± 0.18% | -2.22 pp ± 0.21% | -0.05 pp ± 0.01% | +0.03 pp ± 0.01% | Có / Có |
| LightGBM | `CIC->LYCOS` | 1 | +9.52 pp (s42 only) | +11.42 pp (s42 only) | +32.77 pp (s42 only) | -37.52 pp (s42 only) | N/A (giảm lược bước 2: 1 seed) |
| LightGBM | `CIC->LYCOS` | 3 | -28.38 pp ± 4.60% | -15.35 pp ± 5.42% | -44.87 pp ± 14.17% | +49.83 pp ± 12.00% | Có / Có |
| LightGBM | `CIC->LYCOS` | 5 | -22.89 pp ± 3.60% | -8.62 pp ± 4.48% | -16.66 pp ± 13.27% | +21.55 pp ± 16.84% | Có / Có |
| LightGBM | `CIC->LYCOS` | 10 | -10.60 pp ± 8.93% | -12.10 pp ± 11.03% | -26.53 pp ± 30.85% | +28.24 pp ± 28.35% | Có / Không (<=1σ) |
| CatBoost | `CIC->CIC` | 1 | -2.65 pp ± 1.52% | +0.45 pp ± 0.35% | -0.26 pp ± 0.32% | -0.08 pp ± 0.03% | Có / Không (<=1σ) |
| CatBoost | `CIC->CIC` | 3 | +3.86 pp ± 0.89% | +5.38 pp ± 0.14% | +2.14 pp ± 0.16% | -1.27 pp ± 0.02% | Có / Có |
| CatBoost | `CIC->CIC` | 5 | -6.64 pp ± 1.39% | -6.25 pp ± 2.73% | +2.17 pp ± 0.07% | -0.85 pp ± 0.04% | Có / Có |
| CatBoost | `CIC->CIC` | 10 | -9.43 pp ± 2.55% | -7.29 pp ± 1.96% | +0.53 pp ± 0.10% | -0.80 pp ± 0.08% | Có / Có |
| CatBoost | `LYCOS->LYCOS` | 1 | +0.05 pp ± 0.22% | 0.00 pp ± 0.16% | 0.00 pp ± 0.19% | 0.00 pp ± 0.00% | Không (<=1σ) / Không (<=1σ) |
| CatBoost | `LYCOS->LYCOS` | 3 | -1.99 pp ± 0.05% | -2.34 pp ± 0.14% | -0.13 pp ± 0.10% | +0.02 pp ± 0.01% | Có / Có |
| CatBoost | `LYCOS->LYCOS` | 5 | -8.81 pp ± 0.56% | -10.59 pp ± 0.70% | -0.13 pp ± 0.10% | +0.31 pp ± 0.02% | Có / Có |
| CatBoost | `LYCOS->LYCOS` | 10 | -9.10 pp ± 0.93% | -10.92 pp ± 1.12% | -0.14 pp ± 0.11% | +0.33 pp ± 0.03% | Có / Có |
| CatBoost | `CIC->LYCOS` | 1 | +21.50 pp ± 6.12% | +24.57 pp ± 7.51% | +1.39 pp ± 5.44% | -1.97 pp ± 7.39% | Có / Không (<=1σ) |
| CatBoost | `CIC->LYCOS` | 3 | -27.83 pp ± 4.93% | -33.13 pp ± 6.17% | -60.85 pp ± 8.27% | +59.89 pp ± 3.76% | Có / Có |
| CatBoost | `CIC->LYCOS` | 5 | -46.79 pp ± 2.93% | -56.15 pp ± 3.51% | -74.45 pp ± 2.55% | +63.36 pp ± 0.16% | Có / Có |
| CatBoost | `CIC->LYCOS` | 10 | -41.78 pp ± 7.48% | -48.50 pp ± 9.21% | -71.15 pp ± 5.50% | +61.98 pp ± 0.38% | Có / Có |

## 5. Recall từng lớp tại mốc `k=0` và `k=10` (ghi rõ support `Bot` và `Web Attack`)

- **Support tập test T08:** CIC-IDS2017 (`Benign=392,704`, `DoS/DDoS=75,938`, `PortScan=31,761`, `Brute Force=2,760`, **`Web Attack=436`**, **`Bot=392`**); LYCOS-IDS2017 (`Benign=279,134`, `DoS/DDoS=54,394`, `PortScan=32,020`, `Brute Force=1,252`, **`Web Attack=553`**, **`Bot=147`**). *Lưu ý: Bot (392/147) và Web Attack (436/553) có support nhỏ; đặc biệt Bot trên CIC không ổn định qua seed nên cần đối chiếu cùng Macro-F1 5 lớp bỏ Bot.*

| Mô hình | Hướng | Biến thể (k) | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack (sup 436/553) | Bot (sup 392/147) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost | `CIC->CIC` | `baseline_k0` (k=0) | 99.68% | 99.93% | 99.71% | 98.59% | 90.60% | 99.74% |
| XGBoost | `CIC->CIC` | `buggy_top_k` (k=10) | 99.76% | 99.93% | 99.71% | 98.37% | 46.33% | 96.94% |
| XGBoost | `CIC->CIC` | `control_important` (k=10) | 99.04% | 99.82% | 99.71% | 49.55% | 88.99% | 99.74% |
| XGBoost | `CIC->CIC` | `control_random` (k=10) | 99.61% | 99.91% | 99.71% | 98.55% | 90.60% | 99.83% |
| XGBoost | `LYCOS->LYCOS` | `baseline_k0` (k=0) | 99.98% | 99.95% | 99.81% | 97.20% | 94.35% | 100.00% |
| XGBoost | `LYCOS->LYCOS` | `buggy_top_k` (k=10) | 99.96% | 99.96% | 99.80% | 97.49% | 63.14% | 100.00% |
| XGBoost | `LYCOS->LYCOS` | `control_important` (k=10) | 99.98% | 99.95% | 99.81% | 97.85% | 95.09% | 100.00% |
| XGBoost | `LYCOS->LYCOS` | `control_random` (k=10) | 99.98% | 99.95% | 99.81% | 97.20% | 95.09% | 100.00% |
| XGBoost | `CIC->LYCOS` | `baseline_k0` (k=0) | 99.98% | 1.27% | 0.28% | 97.49% | 95.58% | 91.16% |
| XGBoost | `CIC->LYCOS` | `buggy_top_k` (k=10) | 99.98% | 0.00% | 0.03% | 97.20% | 37.10% | 87.07% |
| XGBoost | `CIC->LYCOS` | `control_important` (k=10) | 99.99% | 99.95% | 0.02% | 97.92% | 94.84% | 84.35% |
| XGBoost | `CIC->LYCOS` | `control_random` (k=10) | 99.99% | 1.65% | 0.15% | 97.49% | 93.61% | 60.32% |
| LightGBM | `CIC->CIC` | `baseline_k0` (k=0) | 99.73% | 99.94% | 99.71% | 98.52% | 92.05% | 99.91% |
| LightGBM | `CIC->CIC` | `buggy_top_k` (k=10) | 99.76% | 99.94% | 99.71% | 98.18% | 74.01% | 98.30% |
| LightGBM | `CIC->CIC` | `control_important` (k=10) | 99.05% | 99.79% | 99.70% | 49.63% | 88.69% | 99.91% |
| LightGBM | `CIC->CIC` | `control_random` (k=10) | 99.69% | 99.93% | 99.71% | 98.53% | 91.59% | 100.00% |
| LightGBM | `LYCOS->LYCOS` | `baseline_k0` (k=0) | 99.98% | 99.96% | 99.83% | 97.89% | 94.84% | 100.00% |
| LightGBM | `LYCOS->LYCOS` | `buggy_top_k` (k=10) | 99.97% | 99.96% | 99.83% | 97.68% | 82.96% | 100.00% |
| LightGBM | `LYCOS->LYCOS` | `control_important` (k=10) | 99.98% | 99.96% | 99.81% | 97.73% | 94.35% | 100.00% |
| LightGBM | `LYCOS->LYCOS` | `control_random` (k=10) | 99.98% | 99.96% | 99.81% | 97.49% | 94.76% | 100.00% |
| LightGBM | `CIC->LYCOS` | `baseline_k0` (k=0) | 100.00% | 47.47% | 0.23% | 97.34% | 94.19% | 0.45% |
| LightGBM | `CIC->LYCOS` | `buggy_top_k` (k=10) | 99.98% | 54.20% | 0.16% | 97.42% | 72.89% | 0.00% |
| LightGBM | `CIC->LYCOS` | `control_important` (k=10) | 100.00% | 99.95% | 0.01% | 98.09% | 92.96% | 1.59% |
| LightGBM | `CIC->LYCOS` | `control_random` (k=10) | 100.00% | 90.23% | 0.17% | 97.32% | 96.31% | 0.45% |
| CatBoost | `CIC->CIC` | `baseline_k0` (k=0) | 99.68% | 99.87% | 99.67% | 98.05% | 88.23% | 100.00% |
| CatBoost | `CIC->CIC` | `buggy_top_k` (k=10) | 99.07% | 99.89% | 99.67% | 98.12% | 14.14% | 45.32% |
| CatBoost | `CIC->CIC` | `control_important` (k=10) | 99.04% | 99.80% | 99.67% | 49.16% | 89.60% | 97.19% |
| CatBoost | `CIC->CIC` | `control_random` (k=10) | 99.61% | 99.86% | 99.67% | 98.06% | 89.63% | 100.00% |
| CatBoost | `LYCOS->LYCOS` | `baseline_k0` (k=0) | 99.98% | 99.96% | 99.81% | 97.63% | 96.23% | 100.00% |
| CatBoost | `LYCOS->LYCOS` | `buggy_top_k` (k=10) | 99.97% | 99.96% | 99.81% | 97.32% | 29.24% | 100.00% |
| CatBoost | `LYCOS->LYCOS` | `control_important` (k=10) | 99.95% | 99.96% | 99.81% | 97.65% | 96.40% | 100.00% |
| CatBoost | `LYCOS->LYCOS` | `control_random` (k=10) | 99.98% | 99.96% | 99.81% | 97.65% | 96.29% | 100.00% |
| CatBoost | `CIC->LYCOS` | `baseline_k0` (k=0) | 99.99% | 79.58% | 0.06% | 86.86% | 89.84% | 0.91% |
| CatBoost | `CIC->LYCOS` | `buggy_top_k` (k=10) | 99.99% | 1.09% | 0.09% | 0.00% | 0.00% | 0.00% |
| CatBoost | `CIC->LYCOS` | `control_important` (k=10) | 99.99% | 99.90% | 0.26% | 46.21% | 74.86% | 4.31% |
| CatBoost | `CIC->LYCOS` | `control_random` (k=10) | 100.00% | 41.26% | 0.06% | 14.92% | 62.60% | 1.36% |

## 6. Trả lời trực tiếp 2 câu hỏi kiểm định (Quy tắc B.5) & Hạn chế (Quy tắc B.8)

### Câu hỏi (i): Xóa đặc trưng lỗi trên CIC có làm giảm hiệu năng nội miền nhiều hơn xóa đặc trưng đối chứng không?

- **XGBoost (k=10 nội miền):** Trên **CIC**, xóa `(a) buggy-top-10` đổi Macro-F1(6) `-4.75 pp`, Macro-F1(5 bỏ Bot) `-7.33 pp`, MCC `+0.04 pp`; xóa `(b) control-important-10` đổi Macro-F1(6) `-4.48 pp`, Macro-F1(5) `-7.14 pp`, MCC `-2.13 pp`; `(c) control-random-10` đổi Macro-F1(6) `-0.08 pp`, MCC `-0.16 pp`. Chênh lệch `(a) − (b)` trên CIC: F1(6) = `-0.27 pp` (1 seed GPU det.); F1(5) = `-0.19 pp`; MCC = `+2.17 pp` (1 seed GPU det.). Đối chứng **LYCOS** tại k=10: `(a)` đổi F1(6) `-3.99 pp` / MCC `-0.12 pp`, `(b)` đổi F1(6) `+0.36 pp` / MCC `0.00 pp`.
- **LightGBM (k=10 nội miền):** Trên **CIC**, xóa `(a) buggy-top-10` đổi Macro-F1(6) `-2.22 pp`, Macro-F1(5 bỏ Bot) `-3.41 pp`, MCC `+0.01 pp`; xóa `(b) control-important-10` đổi Macro-F1(6) `-5.45 pp`, Macro-F1(5) `-7.46 pp`, MCC `-2.22 pp`; `(c) control-random-10` đổi Macro-F1(6) `-0.62 pp`, MCC `-0.09 pp`. Chênh lệch `(a) − (b)` trên CIC: F1(6) = `+3.24 pp` ± 0.44% [vượt 1 std]; F1(5) = `+4.05 pp`; MCC = `+2.23 pp` ± 0.01% [vượt 1 std]. Đối chứng **LYCOS** tại k=10: `(a)` đổi F1(6) `-1.93 pp` / MCC `-0.06 pp`, `(b)` đổi F1(6) `-0.07 pp` / MCC `-0.01 pp`.
- **CatBoost (k=10 nội miền):** Trên **CIC**, xóa `(a) buggy-top-10` đổi Macro-F1(6) `-14.53 pp`, Macro-F1(5 bỏ Bot) `-14.24 pp`, MCC `-1.57 pp`; xóa `(b) control-important-10` đổi Macro-F1(6) `-5.10 pp`, Macro-F1(5) `-6.95 pp`, MCC `-2.10 pp`; `(c) control-random-10` đổi Macro-F1(6) `-0.29 pp`, MCC `-0.15 pp`. Chênh lệch `(a) − (b)` trên CIC: F1(6) = `-9.43 pp` ± 2.55% [vượt 1 std]; F1(5) = `-7.29 pp`; MCC = `+0.53 pp` ± 0.10% [vượt 1 std]. Đối chứng **LYCOS** tại k=10: `(a)` đổi F1(6) `-9.11 pp` / MCC `-0.21 pp`, `(b)` đổi F1(6) `-0.01 pp` / MCC `-0.06 pp`.

### Câu hỏi (ii): Xóa đặc trưng lỗi có cải thiện hiệu năng liên bộ `CIC→LYCOS` không?

- **XGBoost (chéo miền `CIC→LYCOS`):** Mốc `k=0` (T16) F1(6)=`62.19%`, MCC=`16.21%`, FNR=`96.94%`. Khi xóa `(a) buggy-top-k`: k=1: F1=62.28% (+0.09 pp), MCC=16.18% (-0.03 pp); k=3: F1=58.65% (-3.54 pp), MCC=13.00% (-3.21 pp); k=5: F1=55.09% (-7.10 pp), MCC=12.96% (-3.26 pp); k=10: F1=51.19% (-11.00 pp), MCC=12.89% (-3.33 pp). Tại k=10, đối chứng `(b) control-important` đạt F1(6)=`80.06%` (+17.87 pp), MCC=`77.21%`; `(c) control-random` đạt F1(6)=`57.70%`, MCC=`16.59%`. Chênh `(a) − (b)` F1(6) tại k=10 = `-28.87 pp` (1 seed GPU det.).
- **LightGBM (chéo miền `CIC→LYCOS`):** Mốc `k=0` (T16) F1(6)=`57.83%`, MCC=`50.54%`, FNR=`68.67%`. Khi xóa `(a) buggy-top-k`: k=1: F1=63.55% (+5.72 pp), MCC=70.64% (+20.10 pp); k=3: F1=52.37% (-5.46 pp), MCC=32.41% (-18.14 pp); k=5: F1=58.00% (+0.18 pp), MCC=60.53% (+9.98 pp); k=10: F1=54.77% (-3.06 pp), MCC=50.58% (+0.04 pp). Tại k=10, đối chứng `(b) control-important` đạt F1(6)=`65.37%` (+7.54 pp), MCC=`77.11%`; `(c) control-random` đạt F1(6)=`64.22%`, MCC=`72.82%`. Chênh `(a) − (b)` F1(6) tại k=10 = `-10.60 pp` ± 8.93% [vượt 1 std].
- **CatBoost (chéo miền `CIC→LYCOS`):** Mốc `k=0` (T16) F1(6)=`61.50%`, MCC=`67.54%`, FNR=`49.13%`. Khi xóa `(a) buggy-top-k`: k=1: F1=62.64% (+1.14 pp), MCC=73.79% (+6.25 pp); k=3: F1=36.97% (-24.53 pp), MCC=16.26% (-51.28 pp); k=5: F1=16.59% (-44.91 pp), MCC=2.61% (-64.93 pp); k=10: F1=14.79% (-46.72 pp), MCC=5.33% (-62.22 pp). Tại k=10, đối chứng `(b) control-important` đạt F1(6)=`56.57%` (-4.93 pp), MCC=`76.48%`; `(c) control-random` đạt F1(6)=`38.40%`, MCC=`42.82%`. Chênh `(a) − (b)` F1(6) tại k=10 = `-41.78 pp` ± 7.48% [vượt 1 std].

### Kết luận tổng hợp cho 2 câu hỏi kiểm định & Phát hiện cơ chế nhân quả `Init_Win_bytes_backward`

- **Kết luận Câu hỏi (i) — Nội miền (`CIC→CIC` vs `LYCOS→LYCOS`):** **KHÔNG ủng hộ giả thuyết một chiều theo nhãn gốc T07.** (1) Về **MCC và FNR**, trên cả 3/3 mô hình CIC ở `k=5, 10`, xóa `(b) control-important` (chứa `Init_Win_bytes_forward/backward`, `PSH Flag Count`, `Bwd Packets/s`) làm MCC tụt mạnh hơn (`-2.10` đến `-2.22 pp`, FNR tăng ~9× lên `1.47%–1.50%`, Brute Force Recall tụt `98.5% → 49.5%`) so với xóa `(a) buggy-top-k` (chênh MCC `(a)−(b)` đều dương: XGB `+2.17 pp`, LGB `+2.23 ± 0.01 pp`, CB `+0.53 ± 0.10 pp`). (2) Về **Macro-F1**, chỉ CatBoost giảm nhiều hơn ở `(a)` (`-9.43 ± 2.55 pp`), LightGBM ngược lại giảm nhiều hơn ở `(b)` (`+3.24 ± 0.44 pp`), còn XGBoost ngang nhau ở `k=10` (`-0.27 pp`). (3) Quan trọng nhất, **đối chứng ngữ nghĩa trên LYCOS** cho thấy xóa chính các đối ứng sạch của `(a)` tại `k=5, 10` cũng làm **LYCOS giảm F1 mạnh đúng tại lớp `Web Attack`** (`-1.93` đến `-9.11 pp`, Web Attack Recall tụt xuống `29%–83%`), chứng tỏ phần giảm Macro-F1 này chủ yếu đến từ **mất tín hiệu ngữ nghĩa thật** (thời lượng/IAT/tốc độ luồng để tách `Web Attack`), không phải bằng chứng riêng cho lỗi CICFlowMeter. Ngược lại, sụp đổ Brute Force trên CIC khi xóa `(b)` lại **không hề xảy ra trên LYCOS** (LYCOS MCC đổi `<= 0.06 pp`, Brute Force Recall giữ `97.7%`).
- **Kết luận Câu hỏi (ii) — Liên bộ dữ liệu (`CIC→LYCOS`):** **BÁC BỎ với gán nhãn gốc T07 — nhưng xác nhận cơ chế đường tắt ở cặp `Init_Win_bytes_backward` (đang nằm trong `(b)` do `DISCREPANCY-T19-INIT-WIN-T07-LABEL`).** Xóa `(a) buggy-top-k` theo nhãn gốc T07 **không cải thiện** `CIC→LYCOS` (ngoài nhiễu nhỏ ở `k=1`), mà làm suy giảm mạnh tại `k=3, 5, 10` (XGB `-11.00 pp`, LGB `-3.06 pp` với `std=9.21%`, CatBoost sụp `-46.72 pp` xuống `14.79%`). **Phát hiện nhân quả then chốt:** Ngay khi `(b) control-important` loại tới `k=3` — đúng thời điểm **`Init_Win_bytes_backward`** bị loại ở cả 3 mô hình — `CIC→LYCOS` **bật tăng đồng loạt trên cả 3/3 mô hình**: XGBoost F1(6) `62.19% → 80.53%` (`+18.33 pp`, MCC `16.21% → 77.28%`, FNR `96.94% → 36.20%`), LightGBM `57.83% → 80.74% ± 0.05%` (`+22.92 pp`, MCC `50.54% → 77.28%`, FNR `68.67% → 36.22%`), CatBoost `61.50% → 64.81% ± 0.21%` (MCC `67.54% → 77.12%`, FNR `49.13% → 36.35%`) nhờ **DoS/DDoS Recall nhảy vọt lên `99.90%–99.95%`** (khớp chính xác lệch phân phối `Init_Win_bwd` DDoS Train `229` vs `29,200` đã phát hiện ở T16 B.2 và lỗi ghi đè cửa sổ TCP của CICFlowMeter theo Rosay và cộng sự; PortScan vẫn `~0%` do lệch đệm Ethernet 6B & RST nên FNR dừng ở `36.2%`).

### Hạn chế & Ghi chú phương pháp (Quy tắc B.8)

- **Số seed & mức giảm lược theo ngân sách thời gian:** CatBoost chạy 3 seed (`42..44`) đủ `k=1,3,5,10` & 3 lần rút ngẫu nhiên; LightGBM chạy 3 seed (`42..44`) đủ `k=3,5,10` nhưng áp dụng bước (2) bỏ `k=1` ở seed 43–44 (chỉ có seed 42 tại `k=1`) và bước (3) 1 lần rút `control-random` (`draw=42`) do CPU throttle; XGBoost chạy 1 seed (`42`) vì GPU tất định (`std=0` không phải bằng chứng ổn định thống kê).
- **Không gian đối xứng 64 đặc trưng ánh xạ 1-1:** Thực hiện trên 64 cột ánh xạ 1-1 từ T07 (khớp mốc `k=0` T16 và đảm bảo đối xứng ngữ nghĩa tuyệt đối CIC↔LYCOS, đồng thời tránh rò rỉ 3 cột trùng CIC `Fwd Header Length.1`, `Avg Fwd/Bwd Segment Size`).
- **Lớp thiểu số:** Support nhỏ ở `Bot` (`392` CIC / `147` LYCOS) và `Web Attack` (`436` / `553`) làm Macro-F1(6) nhạy với dao động nhỏ của lớp Bot; mọi kết luận đều đối chiếu song song với Macro-F1(5 bỏ Bot) và MCC.
- **Trạng thái nhãn `Init_Win` (T07):** Thực hiện đúng nguyên tắc dùng gán nhãn gốc T07 (`flag_buggy=False` cho `Init_Win_bytes_forward/backward`, nên 2 cột này nằm trong nhóm `control-important` thay vì `buggy-top-k` — cần đọc kết quả kèm `DISCREPANCY-T19-INIT-WIN-T07-LABEL`).

## 7. Danh mục biểu đồ 300 DPI

| File biểu đồ | Loại | DPI | Kích thước (KiB) | SHA-256 (8 ký tự) |
|---|---|---:|---:|---|
| `results/T20/plots/ablation_indomain_curves_f1_mcc.png` | `ablation_indomain_f1_mcc` | 300 | 927.3 | `aee78de4` |
| `results/T20/plots/ablation_indomain_curves_5cls_fnr_fpr.png` | `ablation_indomain_5cls_fnr_fpr` | 300 | 1167.5 | `5157e36d` |
| `results/T20/plots/ablation_cross_cic_to_lycos_curves.png` | `ablation_cross_cic_to_lycos` | 300 | 1291.7 | `b2c64494` |
| `results/T20/plots/ablation_diff_a_minus_b_summary.png` | `ablation_diff_a_minus_b` | 300 | 297.0 | `bf4f06eb` |
