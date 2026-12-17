# Báo cáo Tổng hợp Quá trình Thực hiện & Kết quả Dự án ShortcutLens (`T01` – `T16`)

- **Ngày lập báo cáo**: `2026-12-17 09:20+07:00`
- **Phạm vi**: Toàn bộ quá trình thực hiện từ khởi tạo dự án (`SHOR-2/T01`, `2026-12-12`) đến điểm dừng hiện tại (`SHOR-17/T16` sau Phần A, B.1, B.2 và C, `2026-12-17`).
- **Tệp nguồn truy xuất**: `.agents/agent_log.txt` (dòng 52–519), `.agents/agent_Information_Of_Data.txt` (mục A–F), toàn bộ kết quả thực đo tại `results/T01/` đến `results/T16/`, và trạng thái trực tiếp trên Jira Space `SHOR`.
- **Trạng thái hiện tại**: Hoàn thành thực thi **16/23 ticket** (`T01–T16`); **`87/87` kiểm thử tự động (`pytest`) PASS**; tổng dữ liệu `data/raw + data/processed` = **`5.484 / 10.0 GB`**, ổ `D:` còn trống **`23.757 GB`**; đang **DỪNG tại CHECKPOINT `SHOR-17` (`T16`)** chờ người dùng duyệt lại Phần A & B trước khi chuyển `SHOR-17` sang `Done` hay bắt đầu `SHOR-18` (`T17` — TreeSHAP).

---

## 1. Tổng quan Mục tiêu, Hạ tầng & Nguyên tắc Bất biến

- **Mục tiêu khoa học**: Kiểm chứng định lượng giả thuyết học đường tắt (*shortcut learning*) trên Hệ thống Phát hiện Xâm nhập Mạng (NIDS) thông qua so sánh đối chứng giữa `CIC-IDS2017` (trích xuất bằng CICFlowMeter, chứa nhiều lỗi công thức và TCP appendices) và `LYCOS-IDS2017` (cùng tập gói tin PCAP 5 ngày, trích xuất lại bằng LycoSTand) theo 3 câu hỏi nghiên cứu: **RQ1** (hiệu năng phân loại & cảnh báo giả), **RQ2** (phụ thuộc đặc trưng đường tắt qua TreeSHAP), và **RQ3** (độ ổn định giải thích giữa các mô hình Boosting).
- **Môi trường khóa phiên bản (`T01`)**:
  - **Phần cứng**: CPU Intel64 (20 luồng logic), RAM `15.78 GB`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM)`, Windows 11.
  - **Phần mềm (`uv.lock` sha256 `728dee57`)**: Python `3.12.8`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `catboost 1.2.10`, `shap 0.54.1`, `scikit-learn 1.10.0`, `pandas 2.3.3`, `pyarrow 24.0.0`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pytest 9.2.0`.
- **Nguyên tắc chống rò rỉ & tái lập**: 5 seed cố định `42–46`; loại 100% cột định danh (`Flow ID`, IP, Port, Timestamp) khỏi ma trận `X`; chia tập chính **Intra-class Chronological 80/20** theo `Timestamp` từng lớp (`T08`); `StandardScaler` chỉ fit trên `X_train`; `0` chọn siêu tham số theo tập test; mọi file dữ liệu gốc/trung gian lớn không commit vào Git và giữ chặt ngân sách đĩa `<= 10 GB` dữ liệu, ổ `D: >= 20 GB` trống.

---

## 2. Bảng Tiến độ Toàn bộ 23 Ticket (`SHOR-2` → `SHOR-24`)

| Ticket Jira | Mã | Hạng mục | Trạng thái Jira (live) | Nhánh Git & Commit tip | Kết quả chính & Kiểm chứng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SHOR-2` | `T01` | Thiết lập môi trường & cấu trúc dự án | `Done` | `shor-2-setup` (`0aa1abf`) | Khóa `uv.lock`, kiểm chứng tái lập 2 lần chạy khớp 100% |
| `SHOR-3` | `T02` | Thu thập dữ liệu & lập Data Card | `In Progress` *(AC2 PARTIAL đã duyệt)* | `shor-3-data` (`5501a16`) | Tải archive chính thức LYCOS + 8 CSV CIC, chạy `labelling.py` đã rà soát tĩnh, dựng Parquet `zstd` (`CIC 3,119,345`, `LYCOS 1,837,498`) |
| `SHOR-4` | `T03` | Làm sạch dữ liệu thô | `Done` | `shor-4-clean` (`61feff2`) | Xác minh `288,602` dòng rỗng (all-NaN) + `1,358` NaN + `1,509` Inf trên CIC (`-> 2,827,876`); LYCOS `0` dòng lỗi (`1,837,498`) |
| `SHOR-5` | `T04` | Loại đặc trưng phương sai bằng 0 | `Done` | `shor-5-zero-var` (`137b32c`) | Khớp chính xác `8` cột CIC (`85 -> 77`) và `3` cột URG LYCOS (`83 -> 80`) |
| `SHOR-6` | `T05` | Loại định danh, giữ bảng phụ Timestamp | `Done` | `shor-6-drop-ids` (`5f86d7c`) | Schema `70` cột CIC / `73` cột LYCOS, `0` định danh, bảng phụ Timestamp chuẩn hóa UTC µs (không nhân bản ma trận) |
| `SHOR-7` | `T06` | Đồng bộ nhãn 6 nhóm & loại Infiltration | `Done` | `shor-7-labels` (`1fe14d2`) | Cắt đồng nhất chiều Thứ Năm `>= 15:00 UTC` (loại `307,924` CIC gồm `36` Infiltration) + loại `11` Heartbleed mỗi bộ (DISCREPANCY đã duyệt) -> `CIC 2,519,941`, `LYCOS 1,837,487` |
| `SHOR-8` | `T07` | Từ điển ánh xạ đặc trưng 1-1 & gắn cờ lỗi | `Done` | `shor-8-feature-map` (`da055c2`) | `64` cặp ánh xạ 1-1, `15` cột hoạt động không đối ứng (`6` CIC + `9` LYCOS), `33` đặc trưng lỗi đo thực nghiệm (`26` hoạt động + `7` T04), phát hiện `3` DISCREPANCY đã chốt |
| `SHOR-9` | `T08` | Chia thời gian 80/20 & kiểm tra rò rỉ | `Done` | `shor-9-split` (`7d4b867`) | `CIC train 2,015,950 / test 503,991`; `LYCOS train 1,469,987 / test 367,500`; `0` trùng dòng; `6/6` lớp `max_train <= min_test`; lưu `boundary_tie_rows.parquet` (`52,018` CIC, `0` LYCOS) |
| `SHOR-10` | `T09` | Tái lập thống kê TCP appendices CIC | `Done` | `shor-10-appendices` (`fc49a3c`) | Chốt heuristic `H1_primary`: CIC `601,974` (`23.89% ALL / 36.93% TCP`; Brute Force `49.70%`, Bot `37.22%`, DoS `25.30%`), LYCOS `1,344` (`0.07% ALL / 0.14% TCP`) |
| `SHOR-11` | `T10` | Huấn luyện XGBoost (5 seed × 2 bộ) | `Done` | `shor-11-xgboost` (`2c60cc3`) | `10` mô hình GPU hist tất định (`std=0.00%`): CIC `F1(6)=89.81%`, LYCOS `98.83%` |
| `SHOR-12` | `T11` | Huấn luyện LightGBM (5 seed × 2 bộ) | `Done` | `shor-12-lightgbm` (`7e130c9`) | Xử lý bùng nổ lá mặc định (`±3.22e7`) bằng 3 tham số ổn định duyệt trước (`commentId=10034/10035`): CIC `88.81%`, LYCOS `99.19%` (`0` lá `>50`) |
| `SHOR-13` | `T12` | Huấn luyện CatBoost (5 seed × 2 bộ) | `Done` | `shor-13-catboost` (`64ffea3`) | Xử lý tràn lá GPU auto `lr=0.5` (`77` lá `>50`) bằng cố định `lr=0.1` (`commentId=10040`): CIC `89.51%`, LYCOS `99.11%` (`0` lá `>50`) |
| `SHOR-14` | `T13` | Huấn luyện 8 Baseline trên cùng split | `Done` *(AC2 PARTIAL đã duyệt)* | `shor-14-baselines` (`e1750b6`) | Đủ `80` mô hình (`LR, RF, MLP, DT, k-NN, LDA, QDA, SVM tuyến tính`), `0` tràn số; RF dẫn đầu cả 2 bộ (`CIC 90.29%`, `LYCOS 99.36%`) |
| `SHOR-15` | `T14` | Tính chỉ số & lập bảng RQ1 + đối chứng 5-Fold | `In Progress` *(đã merge `main` `6e60ef8`)* | `shor-15-rq1` (`19ff426`) | Bảng RQ1 `11` mô hình (`110/110` nhất quán `max_diff=0.0`), đối chứng 5-Fold `50` fold, cảnh báo giả/10M, thay `2` ô `†` (`F3`), ghi `4` DISCREPANCY lớn |
| `SHOR-16` | `T15` | Kiểm soát: loại TCP appendices khỏi CIC | `Done` | `shor-16-ablation-appendices` (`40dd3dc`) | `49` mô hình (`7` thuật toán × 5 seed + độ nhạy), phân rã 2×2; kết luận **Ủng hộ một phần / chưa phục hồi hoàn toàn** (`commentId=10049`) |
| `SHOR-17` | `T16` | Thí nghiệm liên bộ dữ liệu (`CIC ↔ LYCOS`) | `In Progress` *(CHECKPOINT chờ duyệt)* | `shor-17-cross-dataset` (`bb44831`) | `64` đặc trưng (`30` mô hình) + Phần A (8 chỉnh sửa) + Phần B.1 (`40` đặc trưng hài hòa, `30` mô hình) + Phần B.2 (kiểm tra nhãn); `87/87` pytest PASS; Jira `commentId=10050` |
| `SHOR-18..24` | `T17–T23` | TreeSHAP, Top-10, Shortcut share, Ablation Top-k, RQ3, Cập nhật báo cáo, Đóng gói | `To Do` | *(chưa tạo nhánh)* | Bị chặn theo quy trình — chưa bắt đầu cho đến khi người dùng duyệt `SHOR-17` |

*(Ghi chú đồng bộ Jira: trên hệ thống Jira hiện tại, `SHOR-3/T02` và `SHOR-15/T14` vẫn đang ở trạng thái `In Progress` dù nhánh đã merge vào `main` tại commit `6e60ef8`; `SHOR-17/T16` được giữ đúng trạng thái `In Progress` theo lệnh không chuyển `Done` cho đến khi người dùng duyệt lại sau Phần B.)*

---

## 3. Diễn tiến Chi tiết theo Ngày Thực hiện

### Ngày 1 — `2026-12-12` (08:16 – 17:32+07:00): Xây dựng toàn bộ nền móng `T01` → `T14`
1. **08:16 – 09:57 (`SHOR-2/T01` → `SHOR-9/T08`)**: Khởi tạo môi trường `uv` khóa phiên bản (`T01`); tải & xác minh toàn vẹn dữ liệu gốc CIC/LYCOS qua gói chính thức của Đại học Le Mans kèm kiểm duyệt tĩnh `labelling.py` (`T02`); làm sạch dữ liệu (`T03`), loại phương sai 0 (`T04`), tách định danh & chuẩn hóa Timestamp UTC µs (`T05`), đồng bộ nhãn 6 lớp kèm xử lý `DISCREPANCY` lớp `Heartbleed` (`T06`), dựng từ điển ánh xạ 64 đặc trưng 1-1 & phát hiện 3 sai lệch lớn ở `T07`, và chốt split thời gian 80/20 không rò rỉ tại CHECKPOINT `T08`.
2. **10:00 – 14:06 (`SHOR-10/T09` → `SHOR-14/T13`)**: Tái lập thống kê TCP appendices và chốt heuristic `H1_primary` (`T09`); huấn luyện `XGBoost` (`T10`), phát hiện & xử lý sự cố bùng nổ bước Newton ở `LightGBM` mặc định (`T11`, lưu nguyên trạng hồ sơ sự cố tại `results/T11_default_unstable/`), phát hiện & xử lý sự cố tràn lá GPU `auto lr=0.5` ở `CatBoost` (`T12`, lưu nguyên trạng tại `results/T12_default_auto_lr/`), và hoàn thiện đủ `8` mô hình baseline (`80` mô hình ở `T13`, kèm 7 điểm chỉnh sửa nhận định và `DISCREPANCY-T13-RQ1-MACRO-F1-GAP`).
3. **14:06 – 17:32 (Dọn đĩa & `SHOR-15/T14` & chuẩn hóa Git)**: Thực hiện dọn đĩa theo lệnh trước `SHOR-15` (nén 80 dự đoán T13 thành `t13_test_ypred.npz` `1.12 MiB`, xóa CSV trung gian đã có Parquet), giảm dung lượng dữ liệu từ `7.260 GB` xuống `5.482 GB`; hoàn tất bảng RQ1 đầy đủ `11` mô hình + đối chứng 5-Fold StratifiedKFold (`4,601s`, `77/77` pytest PASS); viết lại lịch sử cục bộ 1 lần duy nhất (`git-filter-repo`) để che đường dẫn người dùng cục bộ trong log T02 trước lần push đầu tiên; merge `SHOR-2..SHOR-15` vào nhánh `main` (`6e60ef8`).

### Ngày 2 — `2026-12-16` (23:45) → `2026-12-17` (09:05+07:00): Kiểm chứng cơ chế `T15` & `T16`
1. **23:45 (16/12) – 00:47 (17/12) (`SHOR-16/T15`)**: Thực thi thí nghiệm kiểm soát loại `601,974` dòng TCP appendices (`H1_primary`) khỏi CIC-IDS2017 và huấn luyện lại `7` mô hình (`49` mô hình × 5 seed + độ nhạy `H1_zero_data`, `drop_appendix_and_unknown`, `boundary_tie` + phân rã 2×2 Train×Test + chẩn đoán lỗi tồn dư trên `X_train`); người dùng duyệt CHECKPOINT T15, đăng `commentId=10049` và chuyển `SHOR-16` sang `Done` (`81/81` pytest PASS).
2. **07:18 – 08:11 (17/12) (`SHOR-17/T16` — Lần chạy chính 64 đặc trưng)**: Huấn luyện `30` mô hình Boosting trên `64` đặc trưng ánh xạ 1-1 (`2,823s`, `60` lần đánh giá 2×2 + `21` phép kiểm tra độ nhạy + chẩn đoán dịch chuyển trên `X_train`), đạt `85/85` pytest PASS và dừng tại CHECKPOINT T16.
3. **08:23 – 09:05 (17/12) (`SHOR-17/T16` — Duyệt có điều kiện: Phần A, B.1, B.2 và C)**:
   - Ghi nhận toàn bộ `12` mục `DECISION` vào `.agents/agent_log.txt`.
   - **Phần A (`1.38s`, 0 huấn luyện lại)**: Bổ sung CI 95% bootstrap gộp 5 seed tách cột riêng khỏi CI seed 42, thêm FNR và Recall từng lớp, ghi chú XGBoost tất định, đánh dấu lớp Bot không đáng tin, tách nhóm nguyên nhân Mục 6, xác nhận bằng văn bản nguồn gốc siêu tham số không dùng tập test, thay nguyên văn kết luận AC3 A.7 (bỏ `"XÁC NHẬN MẠNH"`), và bổ sung phát hiện appendices `73×`.
   - **Phần B.1 (`1,708.28s`, RAM đỉnh `2,415.4 MiB`)**: Huấn luyện lại ma trận 2×2 (`30` mô hình, `60` đánh giá) trên **`40` đặc trưng hài hòa** (loại hợp của `20` đặc trưng `flag_buggy=True` và `6` cờ TCP lệch ngữ nghĩa, giao `2` cột → loại `24`).
   - **Phần B.2 (`4.73s`, RAM đỉnh `2,117.94 MiB`, 0 tải thêm)**: Đối chiếu phân bố nhãn theo 5 ngày và kiểm tra trực tiếp từng quy tắc `labelling.py` cho `PortScan` & `DoS/DDoS` với dữ liệu CIC thực tế + chẩn đoán sai lệch trích xuất trên `Train` của 40 đặc trưng hài hòa.
   - **Phần C**: Hoàn thiện `87/87` pytest PASS, chuyển `SHOR-17` sang `In Progress` (`transitionId=21`, KHÔNG chuyển `Done`), đăng bình luận `commentId=10050` qua Atlassian MCP, commit `bb44831` và push nhánh `shor-17-cross-dataset` (KHÔNG merge `main`), dừng chờ duyệt.

---

## 4. Tổng hợp Kết quả Định lượng Qua Các Giai đoạn

### 4.1. Luồng Dữ liệu, Ánh xạ Đặc trưng & TCP Appendices (`T02` – `T09`)

| Giai đoạn | CIC-IDS2017 (dòng × cột) | LYCOS-IDS2017 (dòng × cột) | Kết quả xác minh chính |
| :--- | :--- | :--- | :--- |
| `T02` Dữ liệu thô → Parquet | `3,119,345 × 85` (8 file) | `2,090,609` → `1,837,498 × 83` (5 file) | Kiểm duyệt tĩnh `labelling.py` sạch; xác minh 70/85 cột CIC có khoảng trắng thừa |
| `T03` Làm sạch | `2,827,876 × 85` | `1,837,498 × 83` | Xác minh `288,602` dòng all-NaN (khớp mốc `>280,000`), `1,358` NaN, `1,509` Inf trên CIC; `0` NaN/Inf còn lại |
| `T04` Loại phương sai 0 | `2,827,876 × 77` (-8 cột) | `1,837,498 × 80` (-3 cột URG) | Khớp tuyệt đối 8 cột CIC và 3 cột URG LYCOS |
| `T05` Tách định danh | `70` đặc trưng `X` | `73` đặc trưng `X` | Tách 6 cột định danh/Timestamp + 1 nhãn; bảng phụ UTC µs không nhân bản ma trận |
| `T06` Đồng bộ 6 lớp | `2,519,941` dòng giữ | `1,837,487` dòng giữ | Loại đồng nhất chiều Thứ Năm `>= 15:00 UTC` (`307,924` CIC gồm `36` Infiltration) & `11` Heartbleed mỗi bộ |
| `T07` Ánh xạ 1-1 & Cờ lỗi | `64` chung + `6` bỏ (`70`) | `64` chung + `9` bỏ (`73`) | Thực nghiệm chứng minh `33` đặc trưng lỗi CIC (`26` hoạt động + `7` zero-var T04); trong 64 cột chung còn `20` cột `flag_buggy=True` |
| `T08` Split thời gian 80/20 | Train `2,015,950` / Test `503,991` | Train `1,469,987` / Test `367,500` | `0` trùng dòng; `6/6` lớp `max_train <= min_test`; lớp thiểu số Test: `Bot` (`392` CIC / `147` LYCOS), `Web Attack` (`436` / `407`) |
| `T09` TCP Appendices (`H1_primary`) | `601,974` (`23.89% ALL` / `36.93% TCP`) | `1,344` (`0.07% ALL` / `0.14% TCP`) | Brute Force `49.70%` (khớp ~50%), Bot `37.22%` (Train `46.55%` vs Test `0.00%` — time-shift), DoS `25.30%`, Benign `25.37%`, PortScan `0.00%` |

### 4.2. Kết quả RQ1 — Hiệu năng 11 Mô hình & Đối chứng 5-Fold (`T10` – `T14`)

- **Bảng tổng hợp chính trên Split Thời gian 80/20 (`5` seed `42–46`, full `70` CIC / `73` LYCOS đặc trưng)**:

| Mô hình | CIC `Macro-F1 (6)` | CIC `Macro-F1 (5 bỏ Bot)` | CIC `FPR` (Cảnh báo giả/10M) | LYCOS `Macro-F1 (6)` | LYCOS `Macro-F1 (5 bỏ Bot)` | LYCOS `FPR` (Cảnh báo giả/10M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **90.29% ± 0.04%** | 98.50% | 0.2359% | **99.36% ± 0.02%** | 99.30% | 0.0056% |
| **Decision Tree** | 90.10% ± 0.19% | 98.38% | 0.5665% | 98.90% ± 0.13% *(thay † 99.85%)* | 98.82% | 0.0153% |
| **XGBoost** *(GPU tất định)* | 89.81% ± 0.00% | 98.64% | 0.2618% (`26,180`) | 98.83% ± 0.00% | 99.06% | 0.0190% (`1,900`) |
| **CatBoost (`lr=0.1`)** | 89.51% ± 0.23% | 97.99% | 0.3660% (`36,600`) | 99.11% ± 0.09% | 99.00% | 0.0180% (`1,800`) |
| **k-NN** | 89.46% ± 0.00% | 98.03% | 0.2832% | 98.83% ± 0.00% | 98.99% | 0.0308% |
| **LightGBM (ổn định)** | 88.81% ± 1.10% | 98.73% | 0.3425% (`34,250`) | 99.19% ± 0.03% | 99.09% | 0.0148% (`1,480`) |
| **MLP** | 60.96% ± 0.27% | 73.15% | 0.8500% | 83.39% ± 0.39% | 80.60% | 0.0372% |
| **QDA (`reg=0.01`)** | 47.19% ± 0.00% | 56.63% | 28.8685% | 69.10% ± 0.00% | 79.60% | 5.4572% |
| **Logistic Regression** | 46.19% ± 0.00% | 55.43% | 2.5033% | 67.37% ± 0.00% | 79.30% | 0.3310% |
| **LDA** | 45.54% ± 0.00% | 54.65% | 12.6088% | 59.98% ± 0.00% *(Acc `96.23%`, thay †)* | 71.53% | 4.7755% |
| **SVM tuyến tính (SGD)** | 44.05% ± 0.05% | 52.87% | 1.9454% | 57.24% ± 3.74% | 67.48% | 0.3729% |

- **Phát hiện cốt lõi RQ1**:
  1. Cảnh báo giả trên `10 triệu` sự kiện `BENIGN` của 3 mô hình Boosting giảm **`13.78×` đến `23.14×`** khi chuyển từ CIC (`26,180–36,600`) sang LYCOS (`1,480–1,900`).
  2. `Macro-F1 (6 lớp)` của các mô hình cây trên CIC bị kéo xuống ~`88.8%–90.3%` chủ yếu do lớp `Bot` (`392` mẫu test, F1 chỉ `39.2%–49.2%`); khi bỏ `Bot`, `Macro-F1 (5 lớp)` đạt `97.99%–98.73%`.
  3. Đối chứng **5-Fold StratifiedKFold**: trên CIC, `Bot F1` nhảy tăng `+17.8` đến `+42.6 pp` (lên `67.1%–81.8%`, kéo Macro-F1 lên `93.8%–96.7%`), chứng minh dịch chuyển thời gian gây sụp đổ nặng lớp Bot trên CIC; nhưng ngay cả ở 5-Fold, CIC Bot F1 vẫn kém LYCOS (`99.5%–99.9%`) khoảng `18–33 pp`.

### 4.3. Thí nghiệm Kiểm soát Loại TCP Appendices (`T15` / `SHOR-16` — Đã duyệt `Done`)

- Loại `601,974` dòng appendices (`H1_primary`) khỏi CIC-IDS2017 (`Train`: `-501,150`, `Test`: `-100,824`, giữ `27,694` unknown):
  - **Mô hình tuyến tính/bậc hai/mạng nơ-ron**: `LDA` `45.54% → 49.60%` (`+4.05 pp`, lấp `28.1%` khoảng cách tới LYCOS `59.98%`, hiệu ứng sạch Train `C−B = +1.64 pp`, FPR tăng `12.61% → 13.56%`); `SVM tuyến tính` `44.05% → 49.25%` (`+5.20 pp`, lấp `39.4%`); `QDA` `47.19% → 61.42%` (`+14.23 pp`, lấp `65.0%`, `C−B = +7.02 pp`); `MLP` `60.96% → 67.07%` (`+6.11 pp`; 5 lớp bỏ Bot `80.48%` sát LYCOS `80.60%`, FPR giảm `0.85% → 0.061%`).
  - **3 mô hình Boosting**: tăng nhẹ `+0.97` đến `+1.98 pp` (lên `90.65%–90.79%`), nhưng cảnh báo giả trên `10M BENIGN` vẫn là `27,428–27,662` (cao hơn LYCOS `14.44×–18.69×`).
  - **Kết luận đã duyệt (`commentId=10049`)**: **Ủng hộ một phần / chưa phục hồi hoàn toàn** — loại appendices chỉ thu hẹp ~`28%–65%` khoảng cách vì toàn bộ **`26` đặc trưng hoạt động bị lỗi CICFlowMeter (`T07`)** (gồm tràn âm `Fwd/Bwd Header Length`, trùng cột tuyệt đối, thiếu hạng ma trận `11/70`) vẫn tồn tại nguyên vẹn.

### 4.4. Thí nghiệm Liên bộ dữ liệu Cross-Dataset (`T16` / `SHOR-17` — Sau Phần A & B, Chờ duyệt)

1. **Kết quả chính trên `64` đặc trưng ánh xạ 1-1 (5 seed `42–46`, không huấn luyện lại ở Phần A)**:
   - **`CIC → LYCOS`**: `Macro-F1 (6)` tụt từ `88.91%–89.29%` (`CIC→CIC`) xuống **`59.02%–62.19%`** (giảm `26.72–30.27` điểm), `MCC = 16.21%–67.14%`, `FPR = 0.0018%–0.0229%`, nhưng **`FNR` bỏ sót tấn công vọt lên `49.69%–96.94%`** (do bỏ sót gần như toàn bộ `PortScan` [`Recall 0.07%–0.28%`] và phần lớn `DoS/DDoS` [`Recall 1.27%–78.64%`]). Thất bại do **bỏ sót tấn công**, không phải cảnh báo giả.
   - **`LYCOS → CIC`**: `Macro-F1 (6)` tụt từ `98.73%–99.27%` (`LYCOS→LYCOS`) xuống **`21.85%–35.11%`** (giảm `64.06–76.88` điểm), `MCC = 36.07%–42.41%`, **`FNR = 68.33%–82.90%`**, `FPR = 0.0722%–2.9332%` (riêng CatBoost `293,318/10M`, gấp `9.25×` nội miền).
   - **Phát hiện TCP appendices (Mục A.8)**: Loại appendices `H1_primary` khỏi `CIC test` giảm `FPR` CatBoost (`LYCOS→CIC`, seed 42) **`73×`** (từ `3.567%` xuống `0.0488%`), nhưng `Macro-F1 (6)` chỉ tăng `+1.19` đến `+2.22 pp` → bằng chứng một phần cho cảnh báo giả, chưa giải thích hết suy giảm.
   - **Kết luận AC3 (nguyên văn Mục A.7)**: *"Khi đánh giá chéo giữa CIC-IDS2017 và LYCOS-IDS2017 (cùng PCAP, hai trình trích xuất khác nhau) trên 64 đặc trưng ánh xạ 1-1, Macro-F1 (6 lớp) của ba mô hình Boosting giảm 26 đến 30 điểm (CIC→LYCOS) và 64 đến 77 điểm (LYCOS→CIC) so với đánh giá nội miền. Suy giảm chủ yếu do bỏ sót PortScan và DoS (CIC→LYCOS) và do cảnh báo giả/bỏ sót ở nhiều lớp (LYCOS→CIC). Kết quả cho thấy mô hình không chuyển giao giữa hai bộ dữ liệu, nhưng KHÔNG đủ để kết luận về hiệu năng triển khai thực tế (chưa có dữ liệu ngoài IDS2017) và chưa tách được nguyên nhân: đặc trưng lỗi, lệch ngữ nghĩa cờ TCP, khác biệt về nhãn và phân phối thời gian. Việc quy nguyên nhân cho đường tắt cần kết quả T17 đến T19."*

2. **Kiểm tra bổ sung B.1 — Tập `40` đặc trưng hài hòa** (loại hợp `20` đặc trưng `flag_buggy=True` và `6` cờ TCP nhị phân-vs-đếm; giao `2` cột `SYN Flag Count`/`CWE Flag Count` → loại `24`, giữ `40`):
   - **Nội miền (40)**: `CIC→CIC` `74.08%–87.30%`, `LYCOS→LYCOS` `89.08%–96.77%` (giảm chủ yếu ở `Web Attack`).
   - **`CIC → LYCOS` (40)**: `Macro-F1 (6)` giảm sâu thêm còn **`39.97%–54.39%`** (`-7.80` đến `-21.66 pp` so với 64 đặc trưng; `FNR = 80.01%–97.48%`, `PortScan Recall 0.38%–3.14%`, `DoS/DDoS Recall 0.00%–29.61%`).
   - **`LYCOS → CIC` (40)**: `Macro-F1 (6)` tăng `+7.59` đến `+20.21 pp` lên **`39.77%–48.46%`** (nhờ `Brute Force Recall` hồi phục từ `0.00%–0.14%` lên `46.40%–48.13%`), nhưng vẫn tụt `-48.32` đến `-51.33 pp` so với `LYCOS→LYCOS (40)` (`FNR = 69.00%–81.57%`, `PortScan Recall 0.16%–0.39%`).
   - **Trả lời B.1**: Suy giảm liên bộ dữ liệu **VẪN CÒN RÕ RỆT** sau khi loại toàn bộ 24 đặc trưng không tương đương.

3. **Kiểm tra bổ sung B.2 — Đối chiếu nhãn CIC vs LYCOS theo ngày & `labelling.py` (0 tải thêm)**:
   - Quy tắc nhãn `PortScan` và `DoS/DDoS` giữa CIC và `labelling.py` **khớp `99.996%–100%`** về cặp IP (`172.16.0.1 → 192.168.10.50`), cổng/giao thức và khung giờ (`±60s` làm tròn phút của CIC); có `0` luồng `CIC-BENIGN` chiều xuôi nằm trong quy tắc tấn công LYCOS; tập `Test (20%)` của `DoS/DDoS` là **`100%` Friday `DDoS`** ở cả 2 bộ dữ liệu.
   - Khác biệt nhãn chỉ tập trung ở luồng đảo hướng `192.168.10.50 → 172.16.0.1` gắn `BENIGN` trong CIC (`31,340` DDoS, `6,789` DoS, `791` PortScan vs `7`/`6` ở LYCOS) và `18.1%–30.7%` appendices nằm trong CIC `DoS/DDoS`.
   - **Nguyên nhân sâu tách được trên tập `Train` của 40 đặc trưng hài hòa (0 rò rỉ)**: Ngay trong 40 đặc trưng `flag_buggy=False`, hai trình trích xuất vẫn xuất giá trị khác biệt cơ bản trên cùng PCAP — `PortScan`: CIC tính **6 byte đệm Ethernet** vào `Bwd Packet Length` (trung vị `6B` vs LYCOS `0B`) và `RST Flag Count` trung vị `0` vs LYCOS `flag_rst = 1`; `DDoS (Train)`: `Init_Win_bytes_backward` trung vị `229` vs LYCOS `29,200` (`128×`), `FIN Flag Count` `0` vs `1`, `Fwd IAT Total` trung vị `173,053 µs` vs `2,133 µs` (`81×`). Kết luận: thất bại `PortScan`/`DoS` chủ yếu do **khác biệt trích xuất đặc trưng tồn dư & phân định luồng** chứ không phải do khác biệt quy tắc gán nhãn.

---

## 5. Tổng hợp Toàn bộ `DISCREPANCY` & Lưu ý Dữ liệu (`F1` – `F8`)

| Mã / Ticket | Nội dung sai lệch phát hiện | Quyết định & Trạng thái |
| :--- | :--- | :--- |
| `DISCREPANCY-T06-HEARTBLEED` (`T06`) | `11` mẫu Heartbleed (mỗi bộ) không thuộc 6 lớp đích và không nêu trong danh sách loại của báo cáo | Đã duyệt phương án `(a)`: loại để giữ đúng 6 lớp, chuyển giải thích sang `SHOR-23/T22` |
| `DISCREPANCY-T07-LYCOS-NAMES` (`T07`, `F2`) | `0/5` tên cột LYCOS trong báo cáo (`sbytes, sintpkt, smeansz, fwd_header_len, flow_iat_mean`) tồn tại trong dữ liệu thật (`flag_SYN` viết hoa) | Đã ghi nhận, dùng tên thật 100%, chuyển cập nhật báo cáo sang `SHOR-23/T22` |
| `DISCREPANCY-T07-DUP-4PAIRS` (`T07`) | `Average Packet Size != Packet Length Mean` trên `86.9535%` dòng (lệch `N` vs `N+1`), không phải cặp trùng | Đã tách trạng thái `unmapped_cic_n_vs_n_plus_1`, chỉ xác nhận 3 cặp trùng thực sự |
| `DISCREPANCY-T07-BUGGY-COUNT-34` (`T07`, `F7`) | Thực nghiệm trực tiếp chứng minh `33` đặc trưng lỗi (`26` hoạt động + `7` T04) so với mốc `34` (PDF Rosay 2022 bị chặn Anubis PoW) | Đã duyệt giữ trung thực con số `33` + ghi `[chưa xác minh]` cho mốc `34`, chuyển `SHOR-23/T22` |
| `DISCREPANCY-T11-LGB-MULTICLASS-EXPLOSION` (`T11`) | LightGBM 4.7.0 mặc định (`reg_lambda=0`) bùng nổ lá tới `±3.22e7` trên `10/10` mô hình, `2/10` dừng sớm | Đã giải quyết bằng 3 tham số ổn định (`reg_lambda=1.0, max_delta_step=1.0, min_sum_hessian_in_leaf=1.0`), lưu gốc tại `results/T11_default_unstable/` |
| `DISCREPANCY-T12-CB-AUTO-LR-LEAF-OVERSHOOT` (`T12`) | CatBoost GPU tự chọn `lr=0.5` gây `77/1,920,000` lá `|value| > 50` trên `7/10` mô hình | Đã giải quyết bằng cố định `lr=0.1` khớp XGBoost T10 (`0` lá `>50`), lưu gốc tại `results/T12_default_auto_lr/` |
| `DISCREPANCY-T13-RQ1-MACRO-F1-GAP` & 4 sai lệch `T14` (`F3`, `F5`) | Macro-F1 tự đo thấp hơn báo cáo (CIC Boosting `88.8–89.8%` vs `99.86–99.89%`, LYCOS LDA `59.98%` vs `96.69%`, SVM `57.24%` vs `99.51%`); thay 2 ô `†` (`LDA Acc 96.23%`, `DT F1 98.90%`) | Đã ghi nhận đầy đủ tại `results/T14/rq1_report_discrepancies.json` (`b71a7912`), chuyển xử lý báo cáo sang `SHOR-23/T22` |
| **`T15` & `T16` (Parts A, B.1, B.2)** | **0 DISCREPANCY mới** | Đã xác minh bằng văn bản siêu tham số LightGBM/CatBoost không chọn từ tập test; kết quả nhất quán nội bộ 100% |

- **Trạng thái danh mục kiểm tra `F1–F8`**: Đã kiểm tra xong `6/8` mục (`F1` ở T09, `F2` & `F7` ở T07, `F3` ở T14, `F5` ở T13, `F8` ở T06); còn `F4` (Jaccard@Top-10 hợp lệ `k/(20-k)`, sẽ kiểm ở `T21`) và `F6` (12 đặc trưng NetFlow ở phần hướng phát triển, sẽ rà ở `T22`).

---

## 6. Kiểm thử Tự động, Quản trị Tài nguyên & Rủi ro Còn lại

- **Kiểm thử tự động**: **`87/87` pytest PASS** (phủ liên tục từ `tests/test_t01_setup.py` đến `tests/test_t16_cross_dataset.py`, gồm kiểm tra chống rò rỉ định danh, thứ tự thời gian, ổn định lá số học, nhất quán nội bộ `max_abs_diff < 1e-9`, ngân sách đĩa, và đầy đủ kiểm tra Phần A, B.1, B.2 của T16).
- **Ngân sách đĩa (ổn định & an toàn)**:
  - `data/raw` = `3.422 GB`, `data/processed` = `2.062 GB` → Tổng dữ liệu = **`5.484 / 10.0 GB`** (dư `4.516 GB` cho giai đoạn SHAP `T17–T21`).
  - Ổ `D:` còn trống = **`23.757 GB`** (`>= 20.0 GB`).
- **Hạn chế/lưu ý kỹ thuật đã khóa minh bạch**:
  1. Toàn văn PDF bài Rosay et al. (2022) trên HAL bị cổng chống bot Anubis PoW chặn nên các số liệu chi tiết của bài gốc không suy diễn mà giữ nhãn `[chưa xác minh]` (chỉ dùng metadata HAL API và trang chính thức `lycos-ids.univ-lemans.fr`).
  2. Lớp `Bot` có support tập test rất nhỏ (`147` LYCOS, `392` CIC) nên không dùng `Bot F1` đơn lẻ làm bằng chứng ở `T16`; `XGBoost` chạy GPU `hist` với `subsample=1.0, colsample_bytree=1.0` là tất định (`std = 0.00%`) nên không dùng `std` của XGBoost làm bằng chứng ổn định.

---

## 7. Kế hoạch Tiếp theo (`T17` – `T23`) & Điểm Dừng Hiện tại

1. **Điểm dừng hiện tại (CHECKPOINT `SHOR-17/T16`)**: Chờ người dùng duyệt lại toàn bộ kết quả **Phần A** và **Phần B (B.1 & B.2)** trên nhánh `shor-17-cross-dataset` (`bb44831`, Jira `commentId=10050`). Chưa chuyển `SHOR-17` sang `Done`, chưa merge vào `main`, chưa bắt đầu `SHOR-18`.
2. **Lộ trình sau khi duyệt `SHOR-17`**:
   - **`SHOR-18` (`T17`)**: Tính `TreeSHAP` trên mẫu phân tầng `10,000–20,000` cho `3` mô hình Boosting × `2` bộ dữ liệu (`CIC` & `LYCOS`), kiểm chứng tính cộng tính, chốt quy ước `mean(|SHAP|)`.
   - **`SHOR-19` (`T18`) & `SHOR-20` (`T19`)**: Vẽ Beeswarm/Bar plot, gộp cột trùng trước khi xếp hạng Top-10, tính tỷ trọng **Shortcut SHAP share** & dịch chuyển hạng giữa CIC và LYCOS (trả lời định lượng **RQ2**).
   - **`SHOR-21` (`T20`)**: Ablation xóa Top-`k` (`k = 1, 3, 5, 10`) đặc trưng đường tắt trên CIC kèm đối chứng LYCOS.
   - **`SHOR-22` (`T21`)**: Tính `Spearman rho` và `Jaccard@Top-10` kèm `95% CI` bootstrap `1,000` lần, thay các giá trị `†` của **RQ3** (`F4`).
   - **`SHOR-23` (`T22`) & `SHOR-24` (`T23`)**: Tạo bản đề xuất cập nhật báo cáo mới (không ghi đè báo cáo gốc, xử lý toàn bộ `DISCREPANCY` đã gom), rồi đóng gói tái lập toàn pipeline (`README`, script, `Makefile`).
