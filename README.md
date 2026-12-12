# ShortcutLens

Phát hiện học đường tắt (shortcut learning) trong hệ thống phát hiện xâm nhập mạng (NIDS) bằng Explainable AI, so sánh hai bộ dữ liệu CIC-IDS2017 và LYCOS-IDS2017.

## Vấn đề

Các mô hình ML trên CIC-IDS2017 thường đạt Macro-F1 trên 99%, nhưng công cụ trích xuất luồng CICFlowMeter mắc nhiều lỗi (đóng luồng TCP sớm sinh ra TCP appendices, tính sai 34 đặc trưng, 4 cặp cột trùng, nhận nhầm giao thức, gán nhãn sai). Mô hình có thể học các artifact này thay vì hành vi tấn công thật. LYCOS-IDS2017 là phiên bản được làm sạch lại từ PCAP bằng công cụ LycoSTand.

## Câu hỏi nghiên cứu

| RQ | Nội dung |
|---|---|
| RQ1 | Macro-F1, MCC, FPR của XGBoost, LightGBM, CatBoost (và các baseline) thay đổi thế nào khi chuyển từ CIC-IDS2017 sang LYCOS-IDS2017? |
| RQ2 | Qua TreeSHAP, lỗi của CICFlowMeter có ép mô hình bám vào đặc trưng đường tắt không? |
| RQ3 | Mức nhất quán giải thích giữa các thuật toán (Spearman, Jaccard@Top-10) có tăng trên dữ liệu sạch không? |

## Phương pháp

1. **Làm sạch:** bỏ dòng rỗng, NaN, Infinity và đặc trưng phương sai 0; loại Flow ID, IP, Port, Timestamp khỏi đặc trưng.
2. **Đồng bộ nhãn:** 6 nhóm (Benign, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot); loại lớp Infiltration và lưu lượng chiều Thứ Năm.
3. **Chia dữ liệu:** Intra-class Chronological Split 80/20 theo Timestamp từng lớp; 5-Fold StratifiedKFold để đối chứng.
4. **Ánh xạ đặc trưng 1-1** giữa hai bộ dữ liệu, gắn cờ 34 đặc trưng lỗi.
5. **Mô hình:** XGBoost, LightGBM, CatBoost (5 seed: 42 đến 46), cùng baseline RF, DT, k-NN, LR, LDA, QDA, SVM, MLP.
6. **Giải thích:** shap.TreeExplainer trên mẫu kiểm thử phân tầng 10.000 đến 20.000; đo độ ổn định bằng Spearman ρ và Jaccard@Top-10.

## Quy trình thực hiện

Công việc được chia thành Epic SHOR-1 và 23 ticket (SHOR-2 đến SHOR-24, ứng với T01 đến T23) trong Jira, do agent thực hiện theo các file trong `.agents/`:

| File | Vai trò |
|---|---|
| `agent_prompt.txt` | Prompt chính cho agent |
| `agent_behavior.txt` | Quy trình, đầu ra và kiểm tra của từng ticket |
| `agent_log.txt` | Nhật ký thực hiện (chỉ ghi nối tiếp) |
| `agent_Information_Of_Data.txt` | Nguồn dữ liệu, phần mềm và nguồn gốc từng con số |
| `shortcutlens_tickets.txt` | Nội dung ticket |

Các nhóm ticket: chuẩn bị (T01 đến T02), dữ liệu (T03 đến T09), huấn luyện và RQ1 (T10 đến T14), kiểm chứng cơ chế (T15 đến T16), XAI cho RQ2 và RQ3 (T17 đến T21), báo cáo và đóng gói tái lập (T22 đến T23).

## Cấu trúc thư mục

```
data/raw/         dữ liệu gốc (chỉ đọc, không commit)
data/processed/   dữ liệu dẫn xuất (không commit)
src/              mã nguồn theo ticket
results/Txx/      kết quả của từng ticket
.agents/          file điều khiển agent
```

## Nguyên tắc

- Không bịa số liệu; điều chưa kiểm chứng ghi "[chưa xác minh]".
- Không dùng tập test để chọn siêu tham số; mọi bước học từ dữ liệu chỉ fit trên tập train.
- Mọi con số trong báo cáo phải truy được về file kết quả, seed và commit.
- Số liệu đo khác báo cáo thì ghi nhận DISCREPANCY, không tự sửa.

## Giới hạn đã biết

- Lớp Infiltration bị loại nên LYCOS-IDS2017 chưa đánh giá được kịch bản này.
- Phân tích XAI mới tập trung vào mô hình cây.
- Một số số liệu trong báo cáo ban đầu cần được thay bằng kết quả đo thật qua các ticket; kết quả của dự án là cơ sở cuối cùng, không phải số trong bản báo cáo nháp.

## Tài liệu tham khảo chính

Rosay và cộng sự (2022), phân tích lỗi CIC-IDS2017 và LycoSTand/LYCOS-IDS2017; Sharafaldin và cộng sự (2018), CIC-IDS2017; Lundberg và cộng sự, TreeSHAP; Sarhan và cộng sự, NF-UQ-NIDS. Thông tin đầy đủ và trạng thái xác minh nằm trong `.agents/agent_Information_Of_Data.txt`.
