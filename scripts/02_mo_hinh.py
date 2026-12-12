"""Bước 2: Xếp hạng thuộc tính + huấn luyện, đánh giá mô hình bằng thư viện Orange
(cùng các thuật toán và tham số mặc định như các widget trong workflow .ows)."""
from pathlib import Path
import json
import numpy as np
import Orange
from Orange.data import Table
from Orange.evaluation import CrossValidation, TestOnTestData, scoring
from Orange.preprocess import score

ROOT = Path(__file__).resolve().parents[1]
data = Table(str(ROOT / "data" / "telco_churn_clean.tab"))
yes = data.domain.class_var.values.index("Yes")
out = {}

# ---- Xếp hạng thuộc tính (widget Rank)
rank = {}
for name, m in [("InfoGain", score.InfoGain()), ("GainRatio", score.GainRatio()),
                ("Gini", score.Gini()), ("Chi2", score.Chi2())]:
    s = m(data)
    rank[name] = {a.name: float(v) for a, v in zip(data.domain.attributes, s)}
out["rank"] = rank

# ---- Các mô hình (widget Learners) - tham số giống mặc định của widget
learners = [
    Orange.classification.LogisticRegressionLearner(C=1, penalty="l2"),
    Orange.classification.RandomForestLearner(n_estimators=100, min_samples_split=5, random_state=0),
    Orange.classification.GBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0),
    Orange.classification.TreeLearner(max_depth=100, min_samples_leaf=2, min_samples_split=5),
    Orange.classification.NaiveBayesLearner(),
    Orange.classification.KNNLearner(n_neighbors=5),
]
names = ["Logistic Regression", "Random Forest", "Gradient Boosting", "Decision Tree", "Naive Bayes", "kNN"]

def metrics(res):
    rows = {}
    ca = scoring.CA(res); auc = scoring.AUC(res)
    f1 = scoring.F1(res, target=yes); pr = scoring.Precision(res, target=yes); rc = scoring.Recall(res, target=yes)
    cms = scoring.skl_metrics.confusion_matrix
    for i, n in enumerate(names):
        cm = cms(res.actual, res.predicted[i]).tolist()
        rows[n] = dict(AUC=auc[i], CA=ca[i], F1=f1[i], Precision=pr[i], Recall=rc[i], CM=cm)
    return rows

# 10-fold stratified CV (widget Test & Score)
cv = CrossValidation(k=10, stratified=True, random_state=0)
res_cv = cv(data, learners)
out["cv"] = metrics(res_cv)
np.save(ROOT / "data" / "_cv_probs.npy", res_cv.probabilities[:, :, yes])
np.save(ROOT / "data" / "_cv_actual.npy", res_cv.actual)

# Hold-out 70/30 phân tầng (widget Data Sampler -> Test on test data)
from sklearn.model_selection import train_test_split
idx_tr, idx_te = train_test_split(np.arange(len(data)), test_size=0.3, stratify=data.Y, random_state=42)
train, test = data[idx_tr], data[idx_te]
res_ho = TestOnTestData()(train, test, learners)
out["holdout"] = metrics(res_ho)
out["holdout_n"] = [len(train), len(test)]

# Hệ số Logistic Regression (Nomogram) và độ quan trọng RF
lr = learners[0](data)
out["lr_coef"] = {a.name: float(c) for a, c in zip(lr.domain.attributes, lr.coefficients[0])}
rf = learners[1](data)
out["rf_importance"] = {a.name: float(c) for a, c in zip(rf.domain.attributes, rf.skl_model.feature_importances_)}

# Cây quyết định nông (độ sâu 3) để rút luật dễ đọc
tree = Orange.classification.TreeLearner(max_depth=3, min_samples_leaf=50)(data)
out["tree_text"] = tree.print_tree()

json.dump(out, open(ROOT / "data" / "ket_qua.json", "w"), ensure_ascii=False, indent=1)
for part in ["cv", "holdout"]:
    print(f"\n=== {part}")
    for n, r in out[part].items():
        print(f"{n:20s} AUC={r['AUC']:.3f} CA={r['CA']:.3f} F1={r['F1']:.3f} P={r['Precision']:.3f} R={r['Recall']:.3f} CM={r['CM']}")
print("\nTop InfoGain:", sorted(rank["InfoGain"].items(), key=lambda x: -x[1])[:8])
print(out["tree_text"])
