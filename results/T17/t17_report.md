# T17 (SHOR-18): Tính TreeSHAP cho 3 mô hình Boosting trên CIC-IDS2017 & LYCOS-IDS2017

- **Thời điểm hoàn tất:** `2026-12-18T13:12:49+07:00`
- **Mô hình nguồn:** 30 mô hình đã huấn luyện cố định ở `T10` (XGBoost `.ubj`), `T11` (LightGBM ổn định `.txt`), `T12` (CatBoost `lr=0.1` `.cbm`) × 2 bộ dữ liệu × 5 seed (`42..46`).
- **Tổng thời gian chạy:** `313.59s` (`5.23` phút) | **Peak RAM:** `1507.54 MiB`.
- **Ngân sách đĩa:** `data/raw + data/processed = 6.455 / 10.0 GiB` (riêng `data/processed/t17_shap/` = `993.44 MiB`), ổ `D:` còn trống `22.607 GiB` (ngưỡng `>= 20.0 GiB`).

## 1. Lấy mẫu kiểm thử phân tầng (không rò rỉ)

Mỗi bộ dữ liệu lấy đúng **`N = 20,000`** mẫu kiểm thử phân tầng (`StratifiedShuffleSplit(n_splits=1, test_size=20000, random_state=42)`) **chỉ trên tập test T08** (`chrono_split == 'test'`, đã kiểm tra 0 trùng `row_id` với tập train, 0 Heartbleed, 0 cột định danh).

| Bộ dữ liệu | Tổng test T08 | Mẫu T17 | Benign | DoS/DDoS | PortScan | Brute Force | Web Attack | Bot | Boundary-tie trong mẫu | Appendices H1 trong mẫu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIC-IDS2017 | 503,991 | 20,000 | 15,583 | 3,014 | 1,260 | 110 | 17 | 16 | 693 | 3963 |
| LYCOS-IDS2017 | 367,500 | 20,000 | 15,191 | 2,960 | 1,743 | 76 | 22 | 8 | 0 | N/A |

## 2. Quy ước gộp SHAP qua các lớp (chốt dùng chung cho T17–T21)

- **Bộ giải thích:** `shap.TreeExplainer(model, feature_perturbation='tree_path_dependent', model_output='raw')` trong không gian log-odds / margin thô (`output_margin=True` / `raw_score=True` / `RawFormulaVal`), chạy theo lô `batch_size = 2,000` mẫu. Riêng với `CatBoost 1.2.10`, gọi trực tiếp động cơ C++ TreeSHAP mà `shap.TreeExplainer` bọc (`get_feature_importance(type='ShapValues', shap_calc_type='Exact')`) nhằm tránh lỗi mặc định `shap_calc_type='Regular'` gây sai số cộng tính tới `7.04e-2` trên ~10% mẫu; với `XGBoost`, đọc `expected_value` sau lời gọi `shap_values()` để đồng bộ giá trị cơ sở C++ `pred_contribs`.
- **Lưu trữ đĩa:** Toàn bộ 30 tensor có dấu `(20000, F, 6)` kiểu `float32` lưu thành file `.npy` tại `data/processed/t17_shap/shap_{slug}_{ds_slug}_seed{s}.npy`, kèm `sample_{ds_slug}_X.npy` và `sample_{ds_slug}_indices.parquet`.
- **Công thức gộp qua `C = 6` lớp (`TARGET_CLASSES`)**:
  - Mức mẫu × đặc trưng: `a[i, f] = (1/C) * sum_{c=0}^{C-1} |S[i, f, c]|`
  - Mức toàn cục từng đặc trưng: `I[f] = (1/N) * sum_{i=1}^{N} a[i, f] = mean_{i, c}(|S[i, f, c]|)`
  - Mức từng lớp: `I[f, c] = (1/N) * sum_{i=1}^{N} |S[i, f, c]|` (bảo toàn `I[f] = mean_c(I[f, c])`).
- **Quy tắc gộp cột trùng (chuẩn bị cho T18–T21):** Theo tính cộng tính tuyến tính của giá trị Shapley, T18/T19/T21 phải **cộng giá trị SHAP có dấu trước khi lấy trị tuyệt đối**: `S_merged[i, G, c] = sum_{f in G} S[i, f, c]`, rồi mới áp `mean_{i, c}(|S_merged|)`. Các giá trị trong T17 là giá trị **thô chưa gộp cột trùng**; gộp 4 cặp trùng CIC sẽ thực hiện ở `SHOR-19/T18`.
- **Ghi chú XGBoost 5 seed:** Kiểm tra SHA-256 xác nhận 5 mô hình XGBoost `seed 42..46` trùng từng byte trên cả CIC (`identical=True`) và LYCOS (`identical=True`) do `subsample=1.0, colsample_bytree=1.0, tree_method='hist'` trên GPU mang tính tất định. Do đó `std=0.0` của XGBoost **không** được dùng làm bằng chứng về độ ổn định ngẫu nhiên.
- File cấu hình dùng chung: `results/T17/shap_aggregation_convention.json`.

## 3. Kiểm tra tính cộng tính (ACCEPTANCE 1)

Tất cả **`30/30`** mô hình đều **PASS** kiểm tra cộng tính (`sum_f S[i, f, c] + expected_value[c] == raw_margin[i, c]`) cả trong `float64` (ngưỡng `< 1e-03`), sau lưu/nạp lại `float32 .npy` (ngưỡng `< 1e-03`), và đối chiếu xác suất `softmax` với tệp xác suất `T10–T12` (ngưỡng `< 1e-04`).

| Mô hình | Bộ dữ liệu | Số seed PASS | Max |err| float64 | Max |err| float32 (.npy) | Max |Δproba| vs T10–T12 | Khớp argmax |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | CIC-IDS2017 | 5/5 | 3.534e-05 | 3.534e-05 | 9.262e-07 | 100.0000% |
| LightGBM | CIC-IDS2017 | 5/5 | 6.928e-14 | 4.540e-07 | 8.958e-08 | 100.0000% |
| CatBoost | CIC-IDS2017 | 5/5 | 1.954e-14 | 4.432e-07 | 9.417e-08 | 100.0000% |
| XGBoost | LYCOS-IDS2017 | 5/5 | 2.288e-05 | 2.288e-05 | 8.281e-07 | 100.0000% |
| LightGBM | LYCOS-IDS2017 | 5/5 | 6.128e-14 | 5.576e-07 | 5.938e-08 | 100.0000% |
| CatBoost | LYCOS-IDS2017 | 5/5 | 2.132e-14 | 3.937e-07 | 6.350e-08 | 100.0000% |

## 4. Thời gian chạy và bộ nhớ (ACCEPTANCE 2)

| Mô hình | Bộ dữ liệu | Tổng thời gian 5 seed (s) | Trung bình / seed (s) | Tốc độ (s / 1,000 mẫu) | RSS sau chạy max (MiB) | Peak RAM tiến trình (MiB) | Tổng dung lượng 5 file .npy (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost | CIC-IDS2017 | 24.77 | 4.95 | 0.25 | 962.79 | 1507.54 | 160.22 |
| LightGBM | CIC-IDS2017 | 98.80 | 19.76 | 0.99 | 943.80 | 1507.54 | 160.22 |
| CatBoost | CIC-IDS2017 | 33.74 | 6.75 | 0.34 | 902.16 | 1507.54 | 160.22 |
| XGBoost | LYCOS-IDS2017 | 24.83 | 4.97 | 0.25 | 926.64 | 1507.54 | 167.08 |
| LightGBM | LYCOS-IDS2017 | 76.65 | 15.33 | 0.77 | 910.88 | 1507.54 | 167.08 |
| CatBoost | LYCOS-IDS2017 | 44.50 | 8.90 | 0.45 | 920.86 | 1507.54 | 167.08 |

## 5. Xem trước Top-5 đặc trưng thô (`mean(|SHAP|)`, chưa gộp cột trùng — phục vụ kiểm tra nhanh)

> Lưu ý: Bảng xếp hạng chính thức sau khi **gộp 4 cặp cột trùng CIC** và đối chiếu với báo cáo (kèm gắn cờ 34 đặc trưng lỗi T07) thuộc phạm vi `SHOR-19/T18`.

| Bộ dữ liệu | Mô hình | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
|---|---|---|---|---|---|---|
| CIC-IDS2017 | XGBoost | `Init_Win_bytes_forward` (1.263) | `Bwd Packets/s` (0.892) | `Init_Win_bytes_backward` (0.720) | `min_seg_size_forward` (0.543) | `Flow IAT Min` (0.526) |
| CIC-IDS2017 | LightGBM | `Init_Win_bytes_forward` (0.491) | `Init_Win_bytes_backward` (0.380) | `Bwd Packets/s` (0.342) | `Bwd Packet Length Mean` (0.286) | `Flow IAT Min` (0.266) |
| CIC-IDS2017 | CatBoost | `Init_Win_bytes_forward` (1.223) | `min_seg_size_forward` (0.708) | `Init_Win_bytes_backward` (0.463) | `PSH Flag Count` (0.304) | `Average Packet Size` (0.258) |
| LYCOS-IDS2017 | XGBoost | `flow_duration` (0.612) | `fwd_iat_max` (0.468) | `fwd_pkt_hdr_len_min` (0.415) | `fwd_pkt_per_s` (0.413) | `bwd_pkt_len_std` (0.329) |
| LYCOS-IDS2017 | LightGBM | `pkt_len_mean` (0.319) | `fwd_tcp_init_win_bytes` (0.286) | `bwd_pkt_len_std` (0.271) | `flag_rst` (0.229) | `flag_SYN` (0.203) |
| LYCOS-IDS2017 | CatBoost | `bwd_tcp_init_win_bytes` (0.588) | `bwd_pkt_len_std` (0.366) | `fwd_pkt_hdr_len_min` (0.300) | `fwd_pkt_len_tot` (0.259) | `fwd_subflow_pkt_mean` (0.250) |
