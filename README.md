# Phân tích và dự đoán khả năng rời bỏ dịch vụ của khách hàng viễn thông bằng Orange Data Mining

Bộ dữ liệu: Telco Customer Churn (7.043 khách hàng, 21 cột).

## Mở workflow
1. Cài Orange 3 (https://orangedatamining.com/download/).
2. **Giải nén toàn bộ** ZIP trước (không mở `.ows` ngay trong file ZIP).
3. Mở `Telco_Churn_Orange.ows` (File → Open). Giữ nguyên thư mục `data/` nằm cạnh file `.ows`.

### Xử lý lỗi thường gặp
- **Các mô hình hiện dấu X, báo "Data has no target variable"**: widget File chưa nhận cột `Churn` làm biến mục tiêu.
  Bấm đúp widget File → chọn lại `data/telco_churn_clean.tab`, hoặc trong bảng Columns đặt Role của `Churn` = **target** → Apply.
  (Từ bản cập nhật này, `telco_churn_clean.csv` cũng đã ghi sẵn vai trò trong tên cột: `cD#Churn` = target, `mS#customerID` = meta.)
- **Widget File báo không tìm thấy file**: bấm nút `…` và chọn `data/telco_churn_clean.tab`.

## Cấu trúc
| Thư mục / file | Nội dung |
|---|---|
| `Telco_Churn_Orange.ows` | Workflow Orange: 27 widget (khám phá dữ liệu, Rank, k-Means, 6 mô hình, Test and Score, Confusion Matrix, ROC, Nomogram, Tree Viewer, Predictions 70/30) |
| `data/telco_churn_clean.tab` | Dữ liệu đã làm sạch (định dạng Orange) |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dữ liệu gốc |
| `figures/orange/` | Ảnh chụp giao diện các widget Orange |
| `figures/h1…h8` | Biểu đồ phân tích |
| `scripts/` | Script Python tái tạo toàn bộ kết quả |

## Chạy lại scripts
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python orange3 PyQt6 PyQt6-WebEngine matplotlib seaborn
.venv/bin/python scripts/01_lam_sach.py
.venv/bin/python scripts/02_mo_hinh.py
.venv/bin/python scripts/03_bieu_do.py
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/04_tao_workflow.py
.venv/bin/python scripts/05_kmeans.py
.venv/bin/python scripts/06_chup_orange.py "$PWD/Telco_Churn_Orange.ows" "$PWD/figures/orange"
```

## Kết quả chính (10-fold CV trong Orange, lớp Churn = Yes)
| Mô hình | AUC | CA | F1 | Recall |
|---|---|---|---|---|
| Gradient Boosting | 0.847 | 0.804 | 0.587 | 0.525 |
| Logistic Regression | 0.845 | 0.804 | 0.597 | 0.548 |
| Random Forest | 0.830 | 0.795 | 0.563 | 0.499 |
| Naive Bayes | 0.823 | 0.732 | 0.615 | 0.806 |
| kNN | 0.750 | 0.763 | 0.498 | 0.443 |
| Tree | 0.618 | 0.751 | 0.500 | 0.470 |
