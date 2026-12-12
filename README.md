# Fraud Detection - IEEE-CIS Dataset

Notebook xây dựng mô hình phát hiện giao dịch gian lận (fraud detection) trên bộ dữ liệu **IEEE-CIS Fraud Detection** (Kaggle), sử dụng LightGBM. Dự án tập trung vào việc xử lý dữ liệu đúng cách cho bài toán chuỗi thời gian (tránh data leakage), feature engineering có cơ sở thống kê, và đánh giá mô hình đáng tin cậy bằng cross-validation theo thời gian.

## 1.Mục tiêu

Từ dữ liệu giao dịch thẻ (ẩn danh một phần), dự đoán xác suất một giao dịch là gian lận (`isFraud`). Bài toán mất cân bằng lớp mạnh (tỷ lệ fraud ~3.5%), mô phỏng đúng bối cảnh thực tế trong fintech/risk modeling.

## 2.Dữ liệu

Bộ dữ liệu gốc từ cuộc thi [IEEE-CIS Fraud Detection trên Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection), gồm 4 file: `train_transaction.csv`, `train_identity.csv`, `test_transaction.csv`, `test_identity.csv`. Do dung lượng lớn, dữ liệu **không được đính kèm trong repo** — cần tải trực tiếp từ Kaggle và đặt cùng thư mục với notebook.

## 3.Quy trình thực hiện

1. **Đọc và gộp dữ liệu**: merge `transaction` và `identity` theo `TransactionID` (left join).
2. **EDA tổng quan**: kiểm tra shape, cột thiếu dữ liệu, tỷ lệ mất cân bằng lớp.
3. **Nhóm cột `V` theo pattern missing**: hơn 300 cột `V` ẩn danh được gom nhóm theo pattern giá trị thiếu giống nhau, chuẩn bị cho bước giảm chiều.
4. **Chia train/validation theo thời gian** (`TransactionDT`), không chia ngẫu nhiên, để mô phỏng đúng bối cảnh dùng quá khứ dự đoán tương lai.
5. **Giảm chiều nhóm cột `V` bằng PCA** (impute median → chuẩn hóa → PCA giữ 90% phương sai), fit trên train, transform sang val/test.
6. **Phát hiện missing có ý nghĩa (MNAR)**: dùng kiểm định chi-square để tìm các cột mà việc "bị thiếu dữ liệu" có tương quan với khả năng gian lận, chuyển thành feature dạng cờ (flag).
7. **Xử lý outlier & log-transform** cho `TransactionAmt`.
8. **Feature engineering nâng cao**: phần thập phân số tiền, tần suất xuất hiện mức tiền, thống kê hành vi theo từng thẻ (`card1`, `card2`, `card5`) và độ lệch so với hành vi thông thường (tỷ lệ, z-score).
9. **Huấn luyện LightGBM baseline** với `scale_pos_weight` xử lý mất cân bằng lớp, early stopping trên tập validation.
10. **Cross-validation kiểu expanding window theo thời gian** (4 fold) để có điểm đánh giá đáng tin cậy hơn một lần chia đơn.
11. **Tối ưu tham số bằng Optuna** (10 trials, tối ưu hoá điểm CV trung bình có trừ hao độ lệch chuẩn để ưu tiên sự ổn định).
12. **Huấn luyện mô hình cuối** trên toàn bộ dữ liệu có nhãn, áp dụng lại đúng pipeline transform cho tập test, xuất file `submission.csv`.

## 4.Kết quả

| Mô hình | Validation AUC | Validation PR-AUC | CV AUC (4-fold) |
|---|---|---|---|
| Baseline (tham số mặc định hợp lý) | 0.9128 | 0.5361 | 0.9012 ± 0.0136 |
| Optuna | 0.9133 | 0.5315 | 0.9061 ± 0.0138 |

CV AUC tăng nhẹ nhưng nằm trong nhiễu giữa các fold, độ lệch chuẩn không giảm (0.0136 → 0.0138), PR-AUC trên val giảm nhẹ, nên Optuna 10 trial chưa chứng minh được cải thiện rõ ràng.

### 4.1 Kết quả trên Kaggle Leaderboard
 
| Chỉ số | Điểm số |
|---|---|
| Public score | 0.932593 |
| Private score | 0.904071 |
 
Private score (0.9041) khá sát với điểm CV trung bình thu được từ quy trình expanding-window (0.9061 ± 0.0138) — chênh lệch nằm trong khoảng độ lệch chuẩn giữa các fold. Điều này cho thấy chiến lược đánh giá theo thời gian (time-based split/CV) trong notebook phản ánh khá tốt hiệu năng thực tế trên dữ liệu chưa từng thấy, thay vì bị optimistic bias như khi đánh giá bằng random split.

## 5.Hạn chế & hướng cải thiện tiếp theo

- Tỷ lệ fraud dự đoán trên tập test (~18%) chênh lệch đáng kể so với tỷ lệ thật trên tập train (~3.5%) — cần điều tra thêm nguyên nhân (lệch phân phối, category chưa khớp giữa train/test...) trước khi xem đây là kết quả cuối cùng.
- Chưa phân tích ở mức threshold cụ thể (confusion matrix, precision/recall tại ngưỡng vận hành thực tế).
- Chưa dùng SHAP hay công cụ giải thích mô hình để diễn giải sâu hơn ngoài feature importance.

## 6.Công cụ sử dụng

`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `optuna`, `scipy`, `matplotlib`
