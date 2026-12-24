# Báo cáo Tổng hợp Tiến độ & Kết quả Dự án ShortcutLens theo Ngày (`T17` – `T21` | `2026-12-18` → `2026-12-24`)

- **Ngày lập báo cáo**: `2026-12-24 22:52+07:00`
- **Phạm vi**: Nối tiếp trực tiếp báo cáo ngày `2026-12-17` (`2026-12-17_progress_and_results_T01_to_T16.md`), bao phủ toàn bộ giai đoạn XAI, RQ2 và RQ3 từ **`SHOR-17/T16` (chốt Done)** qua **`SHOR-18/T17` → `SHOR-22/T21`**, kèm trạng thái đồng bộ **GitHub (`22/22` nhánh khớp `origin`)** và **Jira Space `SHOR` (live)**.
- **Tệp nguồn truy xuất**: `.agents/agent_log.txt` (dòng 520–631), `.agents/agent_Information_Of_Data.txt` (mục B, E, F), toàn bộ kết quả thực đo tại `results/T17/` đến `results/T21/`, trạng thái trực tiếp trên Jira Space `SHOR` và GitHub `https://github.com/dtung1108ltt-glitch/Exposing-Shortcut-Learning-in-NIDS.git`.
- **Trạng thái hiện tại**: Đã hoàn tất toàn bộ **21/23 ticket thực nghiệm** (`T01–T21`, chỉ còn lại `SHOR-23/T22` Cập nhật báo cáo và `SHOR-24/T23` Đóng gói tái lập); **`104/104` kiểm thử tự động (`pytest`) PASS**; tổng dữ liệu `data/raw + data/processed` = **`6.456 / 10.0 GiB`**, ổ `D:` còn trống **`22.515 GiB`** (`>= 20.0 GiB`); `0` tác vụ nền, working tree sạch tại nhánh `shor-22-rq3-stability` (`cfa2a2a`).

---

## 1. Bảng Tiến độ Toàn bộ 23 Ticket (`SHOR-2` → `SHOR-24`) & Đồng bộ GitHub

| Ticket Jira | Mã | Hạng mục | Trạng thái Jira (live) | Nhánh Git & Commit tip | Đồng bộ GitHub (`origin`) | Kết quả chính & Kiểm chứng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `SHOR-2` | `T01` | Thiết lập môi trường & cấu trúc dự án | `Done` | `shor-2-setup` (`0aa1abf`) | Synced | Khóa `uv.lock`, tái lập 100% |
| `SHOR-3` | `T02` | Thu thập dữ liệu & Data Card | `In Progress` *(AC2 PARTIAL đã duyệt)* | `shor-3-data` (`5501a16`) | Synced | Parquet `zstd` (`CIC 3,119,345`, `LYCOS 1,837,498`) |
| `SHOR-4` | `T03` | Làm sạch dữ liệu thô | `Done` | `shor-4-clean` (`61feff2`) | Synced | Xác minh `288,602` dòng rỗng CIC |
| `SHOR-5` | `T04` | Loại đặc trưng phương sai 0 | `Done` | `shor-5-zero-var` (`137b32c`) | Synced | Loại `8` cột CIC và `3` cột URG LYCOS |
| `SHOR-6` | `T05` | Loại định danh, bảng phụ Timestamp | `Done` | `shor-6-drop-ids` (`5f86d7c`) | Synced | `70` CIC / `73` LYCOS, `0` định danh |
| `SHOR-7` | `T06` | Đồng bộ nhãn 6 lớp & loại Infiltration | `Done` | `shor-7-labels` (`1fe14d2`) | Synced | Cắt chiều Thứ Năm `>= 15:00 UTC` + bỏ `11` Heartbleed |
| `SHOR-8` | `T07` | Từ điển ánh xạ 1-1 & gắn cờ lỗi | `Done` | `shor-8-feature-map` (`da055c2`) | Synced | `64` cặp 1-1, `33` cột lỗi thực nghiệm, `3` cặp trùng |
| `SHOR-9` | `T08` | Chia thời gian 80/20 & chống rò rỉ | `Done` | `shor-9-split` (`7d4b867`) | Synced | `CIC 2.02M/504K`, `LYCOS 1.47M/367.5K`, `0` rò rỉ |
| `SHOR-10` | `T09` | Tái lập TCP appendices CIC | `Done` | `shor-10-appendices` (`fc49a3c`) | Synced | `H1_primary`: CIC `23.89% ALL / 36.93% TCP`, LYCOS `0.07%` |
| `SHOR-11` | `T10` | Huấn luyện XGBoost (5 seed × 2 bộ) | `Done` | `shor-11-xgboost` (`2c60cc3`) | Synced | GPU hist tất định: CIC `89.81%`, LYCOS `98.83%` |
| `SHOR-12` | `T11` | Huấn luyện LightGBM (5 seed × 2 bộ) | `Done` | `shor-12-lightgbm` (`7e130c9`) | Synced | Ổn định lá (`0` lá `>50`): CIC `88.81%`, LYCOS `99.19%` |
| `SHOR-13` | `T12` | Huấn luyện CatBoost (5 seed × 2 bộ) | `Done` | `shor-13-catboost` (`64ffea3`) | Synced | Cố định `lr=0.1` (`0` lá `>50`): CIC `89.51%`, LYCOS `99.11%` |
| `SHOR-14` | `T13` | Chạy 8 Baseline trên cùng split | `Done` *(AC2 PARTIAL đã duyệt)* | `shor-14-baselines` (`e1750b6`) | Synced | `80` mô hình, `0` tràn số; RF dẫn đầu cả 2 bộ |
| `SHOR-15` | `T14` | Tính chỉ số & lập bảng RQ1 + 5-Fold | `In Progress` *(đã merge `main`)* | `shor-15-rq1` (`19ff426`) | Synced | Bảng RQ1 `11` mô hình, thay `2` ô `†` (`F3`), cảnh báo giả giảm `13.8–23.1×` |
| `SHOR-16` | `T15` | Kiểm soát: loại TCP appendices CIC | `Done` | `shor-16-ablation-appendices` (`40dd3dc`) | **Mới push (24/12)** | `49` mô hình, phân rã 2×2; ủng hộ một phần (`28%–65%`) |
| `SHOR-17` | `T16` | Thí nghiệm liên bộ dữ liệu (`CIC ↔ LYCOS`) | **`Done`** *(chốt 18/12, `#10051`)* | `shor-17-cross-dataset` (`c5c288d`) | **Cập nhật (24/12)** | `64` cột + `40` cột hài hòa + kiểm tra nhãn B.2 |
| `SHOR-18` | `T17` | Tính TreeSHAP (3 mô hình × 2 bộ × 5 seed) | **`Done`** *(18/12, `#10052`)* | `shor-18-treeshap` (`a182acb`) | **Mới push (24/12)** | `30/30` mô hình PASS cộng tính (`<= 3.53e-5`), mẫu `N=20,000`, `993.44 MiB` `.npy` |
| `SHOR-19` | `T18` | Biểu đồ SHAP & Bảng Top-10 sau gộp trùng | **`Done`** *(19/12, `#10053`)* | `shor-19-shap-plots` (`37ead80`) | **Mới push (24/12)** | `14` biểu đồ 300 DPI, gộp có dấu `3` cặp trùng CIC (`max|err|=0`), ghi `5` DISCREPANCY |
| `SHOR-20` | `T19` | Chỉ số tỷ trọng đường tắt (Shortcut SHAP share) | **`Done`** *(20/12, `#10086`, `#10087`)* | `shor-20-shortcut-share` (`f54ea94`) | Synced | Primary `Matched-64` + Phần A (`sensitivity_initwin_buggy`, bất định 5 seed), `5` biểu đồ 300 DPI, `2` DISCREPANCY |
| `SHOR-21` | `T20` | Ablation: xóa Top-k đặc trưng đường tắt | **`Done`** *(24/12, `#10088`, `#10089` + 4 ảnh)* | `shor-21-ablation-topk` (`7b4bb32`) | **Cập nhật (24/12)** | `134` mô hình mới + `21` baseline `k=0` T16, trả lời 2 câu hỏi kiểm định, phát hiện nhân quả `Init_Win_bytes_backward` tại `k=3`, `4` biểu đồ 300 DPI |
| `SHOR-22` | `T21` | Độ ổn định giải thích (RQ3) | **`Done`** *(24/12, `#10090` + 4 ảnh)* | `shor-22-rq3-stability` (`cfa2a2a`) | **Mới push (24/12)** | Thay `† (0.50, 0.75, 0.85)`, khép **`F4`**, Spearman + Jaccard@Top-10 (`k/(20-k)` 100% hợp lệ) + 95% Boot CI `B=1,000` + mốc intra-seed, bác bỏ giả thuyết RQ3 gốc, `4` biểu đồ 300 DPI |
| `SHOR-23` | `T22` | Cập nhật báo cáo bằng số liệu đo thật | `To Do` *(đủ 6/6 phụ thuộc)* | *(chưa tạo nhánh)* | — | Có **CHECKPOINT bắt buộc trước khi cập nhật báo cáo** |
| `SHOR-24` | `T23` | Đóng gói tái lập & rà soát | `To Do` *(chặn bởi T22)* | *(chưa tạo nhánh)* | — | Bước cuối cùng của dự án |

*(Nhánh `main` hiện ở `37c6131` khớp `origin/main`, giữ nguyên chưa merge các nhánh `SHOR-16..SHOR-22` theo nguyên tắc không tự ý merge `main` khi chưa được duyệt PR.)*

---

## 2. Diễn tiến Chi tiết theo Ngày (`2026-12-18` → `2026-12-24`)

### Ngày 3 — `2026-12-18` (12:55 – 14:57+07:00): Chốt `SHOR-17/T16` & Hoàn tất `SHOR-18/T17` (TreeSHAP)
1. **Chốt `SHOR-17/T16` (`commentId=10051`)**: Chuyển `SHOR-17` từ `In Progress` sang `Done` (`transitionId=41`) sau khi người dùng duyệt Phần A & B.
2. **Thực thi `SHOR-18/T17` (`313.59s`, Peak RAM `1,507.54 MiB`)**:
   - Lấy mẫu kiểm thử phân tầng `N = 20,000` trên tập test `T08` (`StratifiedShuffleSplit(random_state=42)`, `0` rò rỉ train, `0` Heartbleed).
   - Chạy TreeSHAP (`tree_path_dependent`, `model_output='raw'`) trên toàn bộ `30` mô hình cố định `T10–T12` (5 seed × 2 bộ). Phát hiện và khắc phục lỗi cộng tính của `CatBoost 1.2.10` (`shap_calc_type='Regular'` lệch tới `7.04e-2` trên ~10% mẫu) bằng `shap_calc_type='Exact'` (khôi phục độ chính xác máy `~1.95e-14`).
   - Khóa quy ước gộp dùng chung `T17–T21` tại `results/T17/shap_aggregation_convention.json` (`b34ab2a2`): $I[f] = \text{mean}_{i,c}(|S[i,f,c]|)$ và cộng có dấu cột trùng **trước** khi lấy $|\cdot|$.
   - Toàn bộ `30/30` mô hình PASS cộng tính (`max|err| <= 3.534e-5`, khớp `100.0000%` argmax softmax `T10–T12`), `91/91` pytest PASS, đồng bộ Jira `SHOR-18=Done` (`commentId=10052`), lưu `993.44 MiB` `.npy` cục bộ (`6.455/10.0 GiB`).

### Ngày 4 — `2026-12-19` (20:26 – 21:33+07:00): Hoàn tất `SHOR-19/T18` (Biểu đồ SHAP & Top-10 sau gộp trùng)
1. **Gộp cột trùng bảo toàn cộng tính (`max|err| = 0.00e+00`)**: Gộp có dấu đúng `3` cặp cột trùng xác nhận ở `T07` trên CIC (`70 → 67` đặc trưng chuẩn; KHÔNG gộp `Average Packet Size` vào `Packet Length Mean` vì lệch `N` vs `N+1` trên `86.95%` dòng; LYCOS giữ `73` cột với `lycos_is_buggy=False`).
2. **Sinh `14` biểu đồ 300 DPI** (`6` Bar Top-15, `6` Beeswarm Top-15 hướng tấn công `-S_Benign`, `2` tổng hợp 2×3) tại `results/T18/plots/`, chạy trong `69.82s` (`Peak RAM 531.83 MiB`).
3. **Ghi nhận `5` DISCREPANCY khách quan** so với báo cáo gốc (`Fwd Header Length`, `SYN Flag Count`, `Subflow`, `Init_Win_bytes_forward/backward`, và `5` tên cột F2 trên LYCOS); `95/95` pytest PASS; đồng bộ Jira `SHOR-19=Done` (`commentId=10053`).

### Ngày 5 — `2026-12-20` (09:30 – 14:17+07:00): Hoàn tất `SHOR-20/T19` (+ Phần A) & Thực thi `SHOR-21/T20` (CHECKPOINT)
1. **`SHOR-20/T19` (09:30 – 09:48)**:
   - Tính Shortcut SHAP Share & dịch chuyển thứ hạng trên đủ `64` cặp ánh xạ 1-1 kèm `5` biểu đồ 300 DPI (`98/98` pytest PASS, Jira `SHOR-20=Done`, `commentId=10086`).
   - Sau khi người dùng duyệt `SHOR-20`, thực hiện bổ sung **Phần A (`0` huấn luyện lại, `commentId=10087`)**: chuyển nhãn **Primary** sang không gian đối xứng **Matched-64 (`20/64 vs 20/64`)**, đẩy Full-Space (`23/67 vs 27/73`) sang độ nhạy, bổ sung độ nhạy `sensitivity_initwin_buggy`, bảng bất định `Δ(CIC−LYCOS)` qua 5 seed (`LightGBM`, `CatBoost`) + Bootstrap 95% CI (`B=1,000`), và ghi `2` DISCREPANCY (`DISCREPANCY-T19-INIT-WIN-T07-LABEL` & `DISCREPANCY-T19-RQ2-UNREPRODUCED`).
2. **`SHOR-21/T20` (09:49 – 14:17)**:
   - Xếp hạng đặc trưng **thuần trên tập Train** từ gain của mô hình `T10–T12` (tuyệt đối không chạm tập test hay SHAP T17/T18), tái dùng mốc `k=0` từ `T16`.
   - Sau benchmark `1` mô hình/họ (`4.01` giờ cho 5 seed > `2.5` giờ) và gặp CPU throttle trên LightGBM, áp dụng đúng thứ tự giảm lược B.6 được người dùng duyệt: bước (1) LGB/CB `3` seed `42..44`, XGB `1` seed `42` GPU tất định; bước (2) bỏ `k=1` ở LGB seed `43–44`; bước (3) LGB `control-random` `1` lần rút (`draw=42`).
   - Hoàn tất **`134` mô hình mới** (`13,959.8s`, `0` NaN/Inf, `0` tệp mô hình lưu đĩa, chỉ lưu `0.95 MiB` `t20_test_ypred.npz`), `4` biểu đồ 300 DPI, `101/101` pytest PASS, đăng bình luận CHECKPOINT (`commentId=10088`) và dừng chờ duyệt.

### Ngày 6 — `2026-12-24` (22:20 – 22:52+07:00): Chốt `SHOR-21/T20`, Hoàn tất `SHOR-22/T21` (RQ3), Đẩy ảnh Jira & Đồng bộ GitHub
1. **Chốt CHECKPOINT `SHOR-21/T20` (22:24)**: Người dùng duyệt CHECKPOINT T20; tải trực tiếp **4/4 biểu đồ 300 DPI** của T20 lên Atlassian Media, nhúng vào bình luận chốt trên `SHOR-21` (`commentId=10089`, `inlineMediaCount=4`), chuyển `SHOR-21` sang `Done`, commit `7b4bb32`.
2. **Hoàn tất `SHOR-22/T21` (22:26 – 22:41)**:
   - Tính `Spearman ρ` (xử lý hạng đồng qua `scipy.stats.spearmanr`) và `Jaccard@Top-10` ($k/(20-k)$) cho `3` cặp mô hình × `2` bộ dữ liệu trên không gian T18 (`67` CIC vs `73` LYCOS), kèm 95% Paired Sample Bootstrap CI (`B=1,000`, `N=20,000`), phân bố `25` cặp cross-seed, mốc nội bộ `10` cặp seed cùng thuật toán (`42..46`), độ nhạy `Matched-64 / Raw-70 / Top-5 / Top-15`, phân rã 6 lớp, và chứng minh toán học khép mục **`F4`**.
   - Xuất `4` biểu đồ 300 DPI đã kiểm tra trực quan không chồng chữ (`20.48s`, Peak RAM `1,064.81 MiB`), đạt **`104/104` pytest PASS**, ghi `2` DISCREPANCY (`DISCREPANCY-T21-F4-INVALID-JACCARD`, `DISCREPANCY-T21-RQ3-DIRECTION-AND-MAGNITUDE`), tải trực tiếp **4/4 biểu đồ 300 DPI** lên bình luận Jira `SHOR-22` (`commentId=10090`, `inlineMediaCount=4`), chuyển `SHOR-22` sang `Done` (`cfa2a2a`).
3. **Kiểm toán & Push toàn bộ nhánh còn thiếu lên GitHub (22:50)**: Xác nhận `0` dữ liệu thô, `0` tệp lớn `>5 MB`, `0` bí mật; push thành công `6` nhánh (`shor-16`, `shor-17`, `shor-18`, `shor-19`, `shor-21`, `shor-22`), đưa **22/22 nhánh** đồng bộ 100% với `origin`.

---

## 3. Tổng hợp Kết quả Định lượng Giai đoạn XAI, RQ2 & RQ3 (`T17` – `T21`)

### 3.1. TreeSHAP & Xếp hạng Top-10 sau Gộp cột trùng (`T17` & `T18`)
- **Độ chính xác cộng tính (`T17`, `30/30` mô hình PASS)**: `max|err|` float64 đạt `1.95e-14–6.93e-14` (LightGBM & CatBoost Exact) và `2.29e-5–3.53e-5` (XGBoost); khớp argmax `100.0000%` với dự đoán `T10–T12`.
- **Tác động gộp 3 cặp trùng CIC (`T18`, `max|err| = 0.00e+00`)**: Trên XGBoost/LightGBM cột bản sao nhận `0.0000` SHAP (do chọn 1 cột nhất quán), nhưng trên **CatBoost** SHAP bị chia đôi giữa 2 cột trùng — sau khi gộp có dấu, `Fwd Header Length` tăng `#6 → #4` (`5.39%`) và `Bwd Packet Length Mean` tăng `#12 → #7` (`3.03%`).
- **Tỷ lệ đặc trưng lỗi T07 trong Top-10 (`T18`)**: CIC có `4/10` (XGBoost), `4/10` (LightGBM), `3/10` (CatBoost) đặc trưng `flag_buggy=True` (tập trung chủ yếu vào nhóm `negative_value_bug` như `min_seg_size_forward`, `Flow IAT Min/Max`, `Flow Duration`, `Fwd Header Length`). Trên LYCOS, `0/10` đặc trưng bị lỗi (`lycos_is_buggy=False`; `3–5/10` có đối ứng phía CIC từng bị lỗi ở T07).
- **Đối chiếu các đặc trưng nêu trong báo cáo gốc (5 DISCREPANCY T18)**:
  - `Init_Win_bytes_forward` (chứ không phải `Init_Win_bytes_backward`) mới là đặc trưng **#1 trên cả 3/3 mô hình CIC** (`12.54%`, `8.82%`, `16.69%`), còn `Init_Win_bytes_backward` đứng `#3/#2/#3` (`7.15%`, `6.82%`, `6.32%`) — và cả 2 cột này hiện mang nhãn `flag_buggy=False` theo kiểm tra cấp CSV của T07.
  - `Fwd Header Length` chỉ lọt Top-10 ở `1/3` mô hình (CatBoost `#4`, còn XGB `#15`, LGB `#16`); **`SYN Flag Count` đạt `#60/#59/#63` (`0.00%`)** và **cả 4 cột `Subflow` đạt `0/3` Top-10** (XGB/LGB `0.00%`, CB tốt nhất `#39`).

### 3.2. Chỉ số Tỷ trọng Đường tắt — Shortcut SHAP Share (`T19` + Phần A)

| Kịch bản | Mô hình | CIC 5-seed Mean ± Std | LYCOS Đối ứng sạch* 5-seed Mean ± Std | Δ `CIC − LYCOS` (Mean ± Std, pp) |
| :--- | :--- | ---: | ---: | ---: |
| **PRIMARY: Matched-64 (`20/64` vs `20/64`)** | XGBoost *(GPU det.)* | **34.76%** | **41.03%** | **-6.27 pp** *(1 thực nghiệm)* |
| **PRIMARY: Matched-64 (`20/64` vs `20/64`)** | LightGBM | **31.14% ± 1.12%** | **42.35% ± 1.56%** | **-11.21 ± 1.01 pp** |
| **PRIMARY: Matched-64 (`20/64` vs `20/64`)** | CatBoost | **34.26% ± 1.92%** | **35.71% ± 3.07%** | **-1.45 ± 4.06 pp** |
| Sensitivity: Full-Space (`23/67` vs `27/73`) | XGB / LGB / CB | `37.57%` / `33.17%` / `37.35%` | `40.88%` / `43.60%` / `35.77%` | `-3.31` / `-10.44±0.97` / `+1.59±3.72` |
| Sensitivity: `initwin_buggy` Matched-64 (`22/64`) | XGB / LGB / CB | `55.34%` / `47.26%` / `58.42%` | `46.73%` / `51.65%` / `48.30%` | `+8.61` / `-4.39±1.12` / `+10.12±4.16` |

- **Kết luận RQ2 (đã chuẩn hóa Phần A.5)**: Chỉ số tổng Shortcut SHAP Share (với nhãn gốc T07) **không phân biệt được hai bộ dữ liệu** (Matched-64 đều âm: CIC thấp hơn đối ứng sạch LYCOS). Phân rã theo loại lỗi cho thấy nhóm `negative_value_bug` cao hơn ở CIC (`26.4%–31.3%` vs `16.3%–26.6%`) và `Init_Win` chiếm tỷ trọng vượt trội ở CIC (`15.6%–23.0%` vs `5.5%–11.9%`), trong khi các cột bị hỏng nặng trên CIC như `SYN Flag Count` (`Δr64 = +35.7`), `Packet Length Variance` (`+35.0`), `Subflow Fwd Packets` (`+33.0`) lại **tăng hạng mạnh trên LYCOS** sau khi được sửa sạch (ngược chiều với nhận định gốc).

### 3.3. Thí nghiệm Ablation Xóa Top-k Đặc trưng (`T20` / `SHOR-21` — Đã duyệt `Done`)

- **Xếp hạng thuần tập Train (`T10–T12`)**, `134` mô hình mới trên không gian 64 cột ánh xạ 1-1 (+ tái dùng `k=0` T16):

| Mô hình | Hướng | `k=0` (T16) F1(6) / MCC | `(a) buggy-top-10` F1(6) / MCC | `(b) control-imp-10` F1(6) / MCC | `(b) control-imp-3` (loại `Init_Win_bwd`) F1(6) / MCC |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **XGBoost** *(1 seed det.)* | `CIC → CIC` | `88.91%` / `99.21%` | `84.16%` / `99.25%` | `84.43%` / `97.08%` | `89.98%` / `99.34%` |
| **LightGBM** *(3 seed)* | `CIC → CIC` | `89.82%` / `99.31%` | `87.61%` / `99.32%` | `84.37%` / `97.09%` | `90.06%` / `99.33%` |
| **CatBoost** *(3 seed)* | `CIC → CIC` | `89.23%` / `99.16%` | `74.70%` / `97.60%` | `84.14%` / `97.07%` | `84.11%` / `97.07%` |
| **XGBoost** *(1 seed det.)* | `CIC → LYCOS` | `62.19%` / `16.21%` | `51.19%` / `12.89%` | `80.06%` / `77.21%` | **`80.53%` / `77.28%`** *(+61.1 pp MCC)* |
| **LightGBM** *(3 seed)* | `CIC → LYCOS` | `57.83%` / `50.54%` | `54.77%` / `50.58%` | `65.37%` / `77.11%` | **`80.74%` / `77.28%`** *(+26.7 pp MCC)* |
| **CatBoost** *(3 seed)* | `CIC → LYCOS` | `61.50%` / `67.54%` | `14.79%` / `5.33%` | `56.57%` / `76.48%` | **`64.81%` / `77.12%`** *(+9.6 pp MCC)* |

- **Hai kết luận kiểm định đã duyệt**:
  1. **Câu hỏi (i) nội miền**: Không ủng hộ giả thuyết một chiều theo nhãn gốc T07 — xóa `(b) control-important` làm CIC tụt MCC nặng hơn trên `3/3` mô hình (`-2.10` đến `-2.22 pp`, Brute Force Recall `98.5% → 49.5%`, trong khi LYCOS miễn nhiễm); phần tụt F1 khi xóa `(a)` ở `k=5, 10` xảy ra song song trên cả CIC và LYCOS ở lớp `Web Attack` (mất tín hiệu ngữ nghĩa thời lượng/IAT).
  2. **Câu hỏi (ii) liên bộ `CIC → LYCOS`**: Xóa `(a) buggy-top-k` theo nhãn gốc T07 **không cải thiện** (`-3.1` đến `-46.7 pp` tại `k=10`). Ngược lại, **phát hiện nhân quả then chốt**: ngay khi `(b)` xóa tới `k=3` (đúng bước loại **`Init_Win_bytes_backward`** ở cả 3 mô hình), `CIC → LYCOS` **nhảy vọt đồng loạt trên `3/3` mô hình** (MCC đều đạt `77.1%–77.3%`, DoS/DDoS Recall `→ 99.90%–99.95%`), chứng minh nhân quả rằng `Init_Win_bytes_backward` là đường tắt trích xuất mạnh nhất cản trở tổng quát hóa DDoS giữa CIC và LYCOS.

### 3.4. Độ ổn định Giải thích — RQ3 (`T21` / `SHOR-22` — Đã chốt `Done`)

- **Bảng RQ3 chính (5-seed mean, T18 merged `67` CIC vs `73` LYCOS, 95% Paired Sample Bootstrap CI `B=1,000`)**:

| Bộ dữ liệu | Cặp mô hình | Spearman `ρ` [95% Boot CI] | Cross-seed `ρ` (25 cặp) | Jaccard@Top-10 (`k/u`) [95% Boot CI] | Cross-seed `J@10` (25 cặp) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **CIC-IDS2017** | `XGB vs LGB` | **0.9109** `[0.9080, 0.9120]` | `0.9018 ± 0.0099` | **0.6667 (`8/12`)** `[0.6667, 0.6667]` | `0.6410 ± 0.0523` |
| **CIC-IDS2017** | `XGB vs CB` | **0.8407** `[0.8385, 0.8430]` | `0.8069 ± 0.0214` | **0.4286 (`6/14`)** `[0.4286, 0.4286]` | `0.3905 ± 0.0476` |
| **CIC-IDS2017** | `LGB vs CB` | **0.8214** `[0.8163, 0.8219]` | `0.7811 ± 0.0271` | **0.4286 (`6/14`)** `[0.4286, 0.4286]` | `0.4399 ± 0.0698` |
| **CIC-IDS2017** | **Mean (3 pairs)** | **0.8577** `[0.8549, 0.8585]` | `0.8299` | **0.5079** `[0.5079, 0.5079]` | `0.4905` |
| **LYCOS-IDS2017** | `XGB vs LGB` | **0.8179** `[0.8168, 0.8204]` | `0.7972 ± 0.0104` | **0.6667 (`8/12`)** `[0.6667, 0.6667]` | `0.5678 ± 0.0920` |
| **LYCOS-IDS2017** | `XGB vs CB` | **0.6603** `[0.6574, 0.6610]` | `0.6584 ± 0.0281` | **0.2500 (`4/16`)** `[0.2500, 0.2500]` | `0.2833 ± 0.0417` |
| **LYCOS-IDS2017** | `LGB vs CB` | **0.6813** `[0.6775, 0.6821]` | `0.6650 ± 0.0231` | **0.3333 (`5/15`)** `[0.3333, 0.3333]` | `0.2745 ± 0.0543` |
| **LYCOS-IDS2017** | **Mean (3 pairs)** | **0.7199** `[0.7178, 0.7206]` | `0.7069` | **0.4167** `[0.4167, 0.4167]` | `0.3752` |
| **`Δ = LYCOS − CIC`** | **Mean (3 pairs)** | **-0.1378** `[-0.1396, -0.1352]` | `-0.1230` | **-0.0913** `[-0.0913, -0.0913]` | `-0.1153` |

- **Mốc nội bộ cùng thuật toán (`10` cặp seed `42..46`)**: `LightGBM` CIC `ρ = 0.9762±0.0075` / `J@10 = 0.7667±0.1610`, LYCOS `0.9708±0.0084` / `0.7758±0.1090`; `CatBoost` CIC `0.9143±0.0115` / `0.6841±0.0812`, LYCOS `0.8881±0.0179` / `0.5220±0.1090`; `XGBoost` `1.0000` (`is_gpu_deterministic=True` — tất định GPU).
- **Kết luận RQ3**: **Bác bỏ giả thuyết RQ3 gốc** (CIC có đồng thuận SHAP cao hơn LYCOS trên `3/3` cặp về `ρ` và `2/3` cặp về `J@10`, bền vững trên `Matched-64` [`0.8516` vs `0.6564`, `Δ = -0.1952`] và `Top-5 / Top-15`). Trên CIC, 3 mô hình hội tụ giả tạo vào cùng nhóm đường tắt/cửa sổ chi phối (`6` đặc trưng chung Top-10 cho cả `3/3` mô hình); sang LYCOS, không gian đặc trưng sạch tương quan cao tạo ra **hiệu ứng Rashomon** (ngay cả CatBoost intra-seed `J@10` cũng giảm `0.684 → 0.522`).

---

## 4. Tổng hợp `DISCREPANCY` Mới (`T17` – `T21`) & Trạng thái Mục `F1` – `F8`

| Mã DISCREPANCY | Ticket | Nội dung sai lệch khách quan (chuyển `SHOR-23/T22`) |
| :--- | :--- | :--- |
| `DISCREPANCY-T18-CIC-FWD-HEADER-LEN` | `T18` | `Fwd Header Length` sau gộp chỉ vào Top-10 ở `1/3` mô hình (CB `#4`, XGB `#15`, LGB `#16`) |
| `DISCREPANCY-T18-CIC-SYN-FLAG` | `T18` | `SYN Flag Count` đạt `#60/#59/#63` (`0.00%`, `0/3` Top-10; kể cả gộp độ nhạy `Fwd PSH Flags` vẫn `#45–#59`) |
| `DISCREPANCY-T18-CIC-SUBFLOW` | `T18` | Cả 4 cột `Subflow` đạt `0/3` Top-10 (XGB/LGB `0.00%`, CB tốt nhất `#39`) |
| `DISCREPANCY-T18-CIC-INIT-WIN-STATUS` | `T18` | `Init_Win_bytes_forward` mới là `#1` cả `3/3` mô hình CIC (`Init_Win_bytes_backward` `#3/#2/#3`); cả 2 đang `flag_buggy=False` theo T07 |
| `DISCREPANCY-T18-LYCOS-F2-NAMES-AND-RANKS` | `T18` | `0/5` tên F2 tồn tại trên LYCOS; 5 đối ứng LycoSTand thật chỉ có `1/5` vào Top-10 ở `1/3` mô hình (`fwd_pkt_len_tot` CB `#4`) |
| `DISCREPANCY-T19-INIT-WIN-T07-LABEL` | `T19` | `flag_buggy=False` cho `Init_Win_bytes_{forward,backward}` ở T07 là do không có bằng chứng cấp CSV (giữ nguyên T07, kiểm chứng nhân quả ở T20 `k=3`) |
| `DISCREPANCY-T19-RQ2-UNREPRODUCED` | `T19` | RQ2 báo cáo gốc (`SYN Flag Count`, `Init_Win_bytes_backward` nằm Top SHAP CIC & tỷ trọng đường tắt giảm sang LYCOS) chưa được tái lập |
| `DISCREPANCY-T21-F4-INVALID-JACCARD` | `T21` | Khép **`F4`**: cả 3 giá trị `†` (`0,50`, `0,75`, `0,85`) bất khả thi toán học cho `k/(20-k)`, đã thay hoàn toàn bằng số đo thật |
| `DISCREPANCY-T21-RQ3-DIRECTION-AND-MAGNITUDE` | `T21` | Bác bỏ giả thuyết RQ3 gốc: CIC có độ đồng thuận SHAP cao hơn LYCOS (`Δρ = -0.1378`, `ΔJ@10 = -0.0913`) do hội tụ đường tắt chung vs hiệu ứng Rashomon |

- **Trạng thái `F1–F8`**: Đã kiểm tra & khép **`7/8` mục** (`F1` T09, `F2` & `F7` T07/T18, `F3` T14, **`F4` T21**, `F5` T13, `F8` T06); chỉ còn **`F6`** (12 đặc trưng NetFlow ở phần hướng phát triển, rà ở `T22`).

---

## 5. Kiểm toán Đồng bộ GitHub, Kiểm thử & Tài nguyên

- **Đồng bộ GitHub (`https://github.com/dtung1108ltt-glitch/Exposing-Shortcut-Learning-in-NIDS.git`)**:
  - Đã kiểm tra rà soát trước khi đẩy: `0` tệp dữ liệu trong `data/raw/` hoặc `data/processed/` (chỉ có `.gitkeep` 0 byte), `0` tệp `> 5 MB`, `0` bí mật/token.
  - Đã push thành công `6` nhánh còn thiếu/lệch (`shor-16-ablation-appendices`, `shor-17-cross-dataset`, `shor-18-treeshap`, `shor-19-shap-plots`, `shor-21-ablation-topk`, `shor-22-rq3-stability`) → **22/22 nhánh cục bộ khớp 100% với `origin`**.
- **Biểu đồ 300 DPI đã sinh (tổng `27` hình từ `T18–T21`)**: `T18` (`14` hình), `T19` (`5` hình), `T20` (`4` hình — đã nhúng trực tiếp Jira `SHOR-21` `#10089`), `T21` (`4` hình — đã nhúng trực tiếp Jira `SHOR-22` `#10090`).
- **Kiểm thử & Tài nguyên**: **`104/104` pytest PASS** (`T01–T21`, `23.61s`); `data/raw` = `3.422 GiB`, `data/processed` = `3.034 GiB` → tổng dữ liệu **`6.456 / 10.0 GiB`**; ổ `D:` trống **`22.515 GiB`** (`>= 20.0 GiB`).

---

## 6. Việc Tiếp theo (`SHOR-23/T22` & `SHOR-24/T23`)

1. **`SHOR-23` (`T22 — Cập nhật báo cáo bằng số liệu đo thật`)**: Toàn bộ `6/6` phụ thuộc (`T14, T15, T16, T19, T20, T21`) đã `Done`. Cần người dùng xác nhận bắt đầu và cung cấp đường dẫn tới tệp báo cáo gốc để tạo **bản đề xuất cập nhật mới + bảng đối chiếu thay đổi** (tuyệt đối không ghi đè báo cáo gốc; có **CHECKPOINT bắt buộc** trước khi chốt).
2. **`SHOR-24` (`T23 — Đóng gói tái lập và rà soát`)**: Thực hiện sau khi `SHOR-23` hoàn tất (`README`, script chạy toàn pipeline, `Makefile`, tái lập bảng RQ1 trong sai số `mean ± std`).
