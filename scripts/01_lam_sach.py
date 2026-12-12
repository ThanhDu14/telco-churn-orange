"""Bước 1: Làm sạch dữ liệu Telco Customer Churn và xuất file .tab cho Orange."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Kích thước gốc:", raw.shape)

df = raw.copy()
# TotalCharges chứa chuỗi rỗng " " ở khách hàng có tenure = 0 (mới ký hợp đồng)
blank = df["TotalCharges"].str.strip() == ""
print("Số dòng TotalCharges rỗng:", blank.sum(), "| tenure của các dòng này:", df.loc[blank, "tenure"].unique())
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
# SeniorCitizen là biến phân loại mã hóa 0/1 -> đổi về No/Yes cho đồng nhất
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
print("Trùng customerID:", df["customerID"].duplicated().sum(), "| Thiếu dữ liệu còn lại:", int(df.isna().sum().sum()))

# CSV: ghi vai trò ngay trong tên cột theo cú pháp của Orange (cD# = target phân loại, mS# = meta chuỗi)
# để mở bằng widget File vẫn nhận đúng Churn là biến mục tiêu
df.rename(columns={"Churn": "cD#Churn", "customerID": "mS#customerID"}).to_csv(
    ROOT / "data" / "telco_churn_clean.csv", index=False)

# File .tab định dạng gốc của Orange: dòng 1 tên cột, dòng 2 kiểu, dòng 3 vai trò
numeric = {"tenure", "MonthlyCharges", "TotalCharges"}
types, flags = [], []
for c in df.columns:
    if c == "customerID":
        types.append("string"); flags.append("meta")
    elif c in numeric:
        types.append("continuous"); flags.append("")
    else:
        types.append("discrete"); flags.append("class" if c == "Churn" else "")
with open(ROOT / "data" / "telco_churn_clean.tab", "w", encoding="utf-8") as f:
    f.write("\t".join(df.columns) + "\n" + "\t".join(types) + "\n" + "\t".join(flags) + "\n")
    df.to_csv(f, sep="\t", index=False, header=False)
print("Đã lưu:", df.shape)
print(df["Churn"].value_counts())
