"""Bước 5: Phân cụm k-Means (giống widget k-Means: chuẩn hóa cột, k-means++, 10 lần khởi tạo)
trên 3 biến số tenure, MonthlyCharges, TotalCharges; chọn k theo Silhouette (k = 2..8)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from Orange.data import Table, Domain
from Orange.clustering import KMeans
from Orange.preprocess import Normalize
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
data = Table(str(ROOT / "data" / "telco_churn_clean.tab"))
cols = ["tenure", "MonthlyCharges", "TotalCharges"]
sub = data.transform(Domain([data.domain[c] for c in cols], data.domain.class_var))
norm = Normalize()(sub)
sil = {}
rng = np.random.RandomState(0)
idx = rng.choice(len(norm), 5000, replace=False)
for k in range(2, 9):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    lab = km.get_model(norm).labels
    sil[k] = float(silhouette_score(norm.X[idx], lab[idx]))
best = max(sil, key=sil.get)
print("Silhouette:", {k: round(v, 3) for k, v in sil.items()}, "-> k tốt nhất =", best)

df = pd.read_csv(ROOT / "data" / "telco_churn_clean.csv").rename(columns=lambda c: c.split("#")[-1])
res = {"silhouette": sil, "best_k": best, "profiles": {}}
for k in sorted({best, 3}):
    lab = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0).get_model(norm).labels
    df[f"C{k}"] = lab
    prof = df.groupby(f"C{k}").agg(n=("tenure", "size"), tenure=("tenure", "mean"), MonthlyCharges=("MonthlyCharges", "mean"),
                                    TotalCharges=("TotalCharges", "mean"), churn=("Churn", lambda s: (s == "Yes").mean()),
                                    m2m=("Contract", lambda s: (s == "Month-to-month").mean()),
                                    fiber=("InternetService", lambda s: (s == "Fiber optic").mean()))
    prof = prof.sort_values("tenure")
    print(f"\nk={k}\n", prof.round(3))
    res["profiles"][k] = prof.round(4).reset_index().to_dict("records")
json.dump(res, open(ROOT / "data" / "ket_qua_kmeans.json", "w"), indent=1)
