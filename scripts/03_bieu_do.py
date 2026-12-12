"""Bước 3: Vẽ biểu đồ cho báo cáo (PNG, 200 dpi)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
df = pd.read_csv(ROOT / "data" / "telco_churn_clean.csv").rename(columns=lambda c: c.split("#")[-1])
R = json.load(open(ROOT / "data" / "ket_qua.json"))

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlecolor": TXT})
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=200); plt.close(fig)
overall = (df.Churn == "Yes").mean()

# 1. Tỷ lệ churn tổng thể
fig, ax = plt.subplots(figsize=(6, 1.6))
n_no, n_yes = (df.Churn == "No").sum(), (df.Churn == "Yes").sum()
ax.barh([0], [n_no], color=BLUE, height=0.5)
ax.barh([0], [n_yes], left=[n_no + 25], color=ORANGE, height=0.5)
ax.text(n_no / 2, 0, f"Ở lại: {n_no:,} ({n_no/len(df):.1%})", ha="center", va="center", color="white", weight="bold")
ax.text(n_no + 25 + n_yes / 2, 0, f"Rời bỏ: {n_yes:,} ({overall:.1%})", ha="center", va="center", color="white", weight="bold")
ax.axis("off"); ax.set_title("Phân bố biến mục tiêu Churn (n = 7.043)", loc="left")
save(fig, "h1_phan_bo_churn.png")

# 2. Tỷ lệ churn theo các biến phân loại quan trọng (small multiples)
df["NhomTenure"] = pd.cut(df.tenure, [-1, 12, 24, 48, 72], labels=["0–12", "13–24", "25–48", "49–72"])
cols = [("Contract", "Loại hợp đồng"), ("NhomTenure", "Thời gian gắn bó (tháng)"),
        ("InternetService", "Dịch vụ Internet"), ("PaymentMethod", "Phương thức thanh toán"),
        ("OnlineSecurity", "Bảo mật trực tuyến"), ("TechSupport", "Hỗ trợ kỹ thuật"),
        ("PaperlessBilling", "Hóa đơn điện tử"), ("SeniorCitizen", "Người cao tuổi")]
fig, axes = plt.subplots(4, 2, figsize=(10, 11))
for ax, (c, title) in zip(axes.flat, cols):
    r = df.groupby(c, observed=True).Churn.apply(lambda s: (s == "Yes").mean())
    n = df.groupby(c, observed=True).size()
    labels = [str(x).replace(" (automatic)", " (tự động)").replace("No internet service", "Không có Internet") for x in r.index]
    y = np.arange(len(r))
    ax.barh(y, r.values, color=ORANGE, height=0.6)
    for yi, v, k in zip(y, r.values, n.values):
        ax.text(v + 0.01, yi, f"{v:.1%}  (n={k:,})", va="center", fontsize=8.5, color=TXT)
    ax.axvline(overall, color=TXT2, lw=1, ls="--")
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, 0.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title(title, loc="left"); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
fig.suptitle(f"Tỷ lệ rời bỏ theo nhóm khách hàng (đường gạch = trung bình {overall:.1%})", x=0.01, ha="left", weight="bold")
save(fig, "h2_ty_le_churn_theo_nhom.png")

# 3. Phân phối biến số theo Churn (box plot)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (c, t) in zip(axes, [("tenure", "Tenure (tháng)"), ("MonthlyCharges", "Cước hằng tháng ($)"), ("TotalCharges", "Tổng cước ($)")]):
    data = [df.loc[df.Churn == k, c] for k in ["No", "Yes"]]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, medianprops=dict(color="white", lw=2),
                    flierprops=dict(markersize=3, markerfacecolor=TXT2, markeredgecolor="none"))
    for p, col in zip(bp["boxes"], [BLUE, ORANGE]): p.set_facecolor(col); p.set_edgecolor(col)
    ax.set_xticks([1, 2], ["Ở lại", "Rời bỏ"]); ax.set_title(t, loc="left"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for i, d in enumerate(data, 1):
        ax.text(i + 0.3, d.median(), f"trung vị\n{d.median():,.0f}", fontsize=8, color=TXT2, va="center")
save(fig, "h3_box_plot_bien_so.png")

# 4. Xếp hạng thuộc tính (Information Gain)
ig = pd.Series(R["rank"]["InfoGain"]).sort_values()
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(ig.index, ig.values, color=BLUE, height=0.65)
for i, v in enumerate(ig.values): ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_title("Xếp hạng thuộc tính theo Information Gain (widget Rank)", loc="left")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
save(fig, "h4_rank_infogain.png")

# 5. ROC (10-fold CV)
probs, actual = np.load(ROOT / "data" / "_cv_probs.npy"), np.load(ROOT / "data" / "_cv_actual.npy")
names = list(R["cv"].keys())
colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for i, (n, c) in enumerate(zip(names, colors)):
    fpr, tpr, _ = roc_curve(actual, probs[i])
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{n} (AUC = {R['cv'][n]['AUC']:.3f})")
ax.plot([0, 1], [0, 1], color=TXT2, lw=1, ls="--")
ax.set_xlabel("Tỷ lệ dương tính giả (FPR)"); ax.set_ylabel("Tỷ lệ dương tính thật (TPR / Recall)")
ax.set_title("Đường ROC – lớp Churn = Yes, 10-fold CV", loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.grid(color=GRID); ax.set_axisbelow(True)
save(fig, "h5_roc.png")

# 6. Ma trận nhầm lẫn Logistic Regression (CV)
cm = np.array(R["cv"]["Logistic Regression"]["CM"])
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#1757ac"]))
lab = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{lab[i][j]}\n{cm[i, j]:,}\n({cm[i, j]/cm[i].sum():.1%})", ha="center", va="center",
                color="white" if cm[i, j] > 2000 else TXT, fontsize=10)
ax.set_xticks([0, 1], ["Dự đoán: Ở lại", "Dự đoán: Rời bỏ"]); ax.set_yticks([0, 1], ["Thực tế: Ở lại", "Thực tế: Rời bỏ"])
ax.spines[:].set_visible(False); ax.set_title("Ma trận nhầm lẫn – Logistic Regression", loc="left")
save(fig, "h6_confusion_lr.png")

# 7. Hệ số Logistic Regression (top 14 theo trị tuyệt đối)
coef = pd.Series(R["lr_coef"])
coef = coef.reindex(coef.abs().sort_values(ascending=False).index)[:14][::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(coef.index, coef.values, color=[ORANGE if v > 0 else BLUE for v in coef.values], height=0.65)
ax.axvline(0, color=TXT2, lw=1)
ax.set_title("Hệ số Logistic Regression (cam: tăng nguy cơ rời bỏ, xanh: giảm)", loc="left")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
save(fig, "h7_lr_he_so.png")

# 8. Ngưỡng phân loại cho LR: precision/recall theo ngưỡng
p = probs[0]; th = np.linspace(0.1, 0.7, 61)
P = [precision_score(actual, p >= t) for t in th]; Rc = [recall_score(actual, p >= t) for t in th]; F = [f1_score(actual, p >= t) for t in th]
best = th[int(np.argmax(F))]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for y, c, n in [(P, BLUE, "Precision"), (Rc, ORANGE, "Recall"), (F, AQUA, "F1")]:
    ax.plot(th, y, color=c, lw=2); ax.text(0.705, y[-1], n, color=TXT, va="center", fontsize=9)
ax.axvline(0.5, color=TXT2, ls="--", lw=1); ax.axvline(best, color=TXT2, ls=":", lw=1)
ax.text(0.5, 0.05, " ngưỡng mặc định 0,5", fontsize=8, color=TXT2); ax.text(best, 0.12, f" F1 cao nhất @ {best:.2f}", fontsize=8, color=TXT2)
ax.set_xlabel("Ngưỡng xác suất dự đoán Churn = Yes"); ax.set_xlim(0.1, 0.78); ax.set_ylim(0, 1)
ax.set_title("Logistic Regression: ảnh hưởng của ngưỡng phân loại", loc="left"); ax.grid(color=GRID); ax.set_axisbelow(True)
save(fig, "h8_nguong_lr.png")
i = int(np.argmax(F))
R["lr_best_threshold"] = dict(threshold=float(best), precision=P[i], recall=Rc[i], f1=F[i])
json.dump(R, open(ROOT / "data" / "ket_qua.json", "w"), ensure_ascii=False, indent=1)
print(R["lr_best_threshold"])
print(df.groupby("Contract").Churn.apply(lambda s: (s=="Yes").mean()))
print(df.groupby("NhomTenure", observed=True).Churn.apply(lambda s: (s=="Yes").mean()))
print(df.groupby("InternetService").Churn.apply(lambda s: (s=="Yes").mean()))
print(df.groupby("PaymentMethod").Churn.apply(lambda s: (s=="Yes").mean()))
print(df.groupby("Churn")[["tenure","MonthlyCharges","TotalCharges"]].median())
