"""Bước 4: Sinh file workflow Orange (.ows) bằng chính API của Orange Canvas.
Mỗi widget được khởi tạo thật, chỉnh tham số, rồi lưu settings giống như khi bấm Save trong Orange."""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
from AnyQt.QtWidgets import QApplication
from orangecanvas.scheme import Scheme, SchemeNode, SchemeLink
from orangecanvas.scheme.readwrite import scheme_to_ows_stream
from orangecanvas.registry import WidgetRegistry
from orangewidget.workflow.discovery import WidgetDiscovery
from orangewidget.utils.filedialogs import RecentPath
import Orange.canvas.config as cfgmod

ROOT = Path(__file__).resolve().parents[1]
OWS = ROOT / "Telco_Churn_Orange.ows"
DATA_REL = "data/telco_churn_clean.tab"

app = QApplication(sys.argv)
reg = WidgetRegistry()
WidgetDiscovery(reg).run(cfgmod.Config().widgets_entry_points())
desc = {w.qualified_name.rsplit(".", 1)[-1]: w for w in reg.widgets()}

def settings(cls_path, _setup=None, **attrs):
    mod, cls = cls_path.rsplit(".", 1)
    W = getattr(__import__(mod, fromlist=[cls]), cls)
    w = W()
    for k, v in attrs.items():
        setattr(w, k, v)
    if _setup:
        _setup(w)
    data = w.settingsHandler.pack_data(w)
    w.onDeleteWidget(); w.deleteLater()
    return data

scheme = Scheme(title="Dự đoán khách hàng rời bỏ – Telco Customer Churn",
                description="Đồ án: Phân tích và dự đoán khả năng rời bỏ dịch vụ của khách hàng viễn thông bằng Orange Data Mining")
nodes = {}
def node(key, clsname, title, x, y, props=None):
    n = SchemeNode(desc[clsname], title=title, position=(x, y), properties=props or {})
    scheme.add_node(n); nodes[key] = n
def link(a, out, b, inp):
    src, dst = nodes[a], nodes[b]
    oc = next(c for c in src.description.outputs if c.name == out)
    ic = next(c for c in dst.description.inputs if c.name == inp)
    scheme.add_link(SchemeLink(src, oc, dst, ic))

# ---- File: đường dẫn tương đối theo thư mục chứa .ows
rp = RecentPath(str(ROOT / DATA_REL), "basedir", DATA_REL, title="telco_churn_clean.tab")
file_props = settings("Orange.widgets.data.owfile.OWFile", active_path=rp, source=0)
node("file", "OWFile", "File – Telco Churn", 0, 300, file_props)

# ---- Khám phá dữ liệu
node("table", "OWTable", "Data Table", 180, 40)
node("dist", "OWDistributions", "Distributions", 180, 140)
node("box", "OWBoxPlot", "Box Plot", 180, 240)
node("mosaic", "OWMosaicDisplay", "Mosaic Display", 180, 340)
node("rank", "OWRank", "Rank", 180, 440)
for k in ["table", "dist", "box", "mosaic", "rank"]:
    link("file", "Data", k, "Data")

# ---- Phân cụm k-Means: Select Columns (3 biến số) -> Preprocess (chuẩn hóa) -> k-Means
from Orange.data import Table
DATA = Table(str(ROOT / DATA_REL))
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
def pick_numeric(w):
    w.set_data(DATA)
    d = DATA.domain
    w.used_attrs[:] = [d[c] for c in NUM]
    w.available_attrs[:] = [a for a in d.attributes if a.name not in NUM]
    w.set_data(None)  # lưu lựa chọn vào context
sel_props = settings("Orange.widgets.data.owselectcolumns.OWSelectAttributes", _setup=pick_numeric)
node("sel", "OWSelectAttributes", "Select Columns", 180, -120, sel_props)
link("file", "Data", "sel", "Data")
pre_props = settings("Orange.widgets.data.owpreprocess.OWPreprocess",
                     storedsettings={"name": "", "preprocessors": [("orange.preprocess.scale", {"method": 2})]})
node("pre", "OWPreprocess", "Preprocess (Standardize)", 380, -120, pre_props)
link("sel", "Data", "pre", "Data")
km_props = settings("Orange.widgets.unsupervised.owkmeans.OWKMeans",
                    optimize_k=True, k_from=2, k_to=8, selection=1, normalize=False, smart_init=0, n_init=10, max_iterations=300)
node("km", "OWKMeans", "k-Means", 580, -120, km_props)
link("pre", "Preprocessed Data", "km", "Data")
node("km_tab", "OWTable", "Data Table (cụm)", 780, -200)
node("km_dist", "OWDistributions", "Distributions (cụm)", 780, -110)
node("km_sc", "OWScatterPlot", "Scatter Plot (cụm)", 780, -20)
for k in ["km_tab", "km_dist", "km_sc"]:
    link("km", "Data", k, "Data")

# ---- Mô hình
learners = [("lr", "OWLogisticRegression", "Logistic Regression"),
            ("rf", "OWRandomForest", "Random Forest"),
            ("gb", "OWGradientBoosting", "Gradient Boosting"),
            ("tree", "OWTreeLearner", "Tree"),
            ("nb", "OWNaiveBayes", "Naive Bayes"),
            ("knn", "OWKNNLearner", "kNN")]
rf_props = settings("Orange.widgets.model.owrandomforest.OWRandomForest", n_estimators=100, use_random_state=True)
for i, (k, c, t) in enumerate(learners):
    node(k, c, t, 420, 560 + i * 90, rf_props if k == "rf" else None)
    link("file", "Data", k, "Data")

ts_props = settings("Orange.widgets.evaluate.owtestandscore.OWTestAndScore",
                    resampling=0, n_folds=3, cv_stratified=True)  # n_folds index 3 = 10 fold
node("ts", "OWTestAndScore", "Test and Score (10-fold CV)", 680, 700, ts_props)
link("file", "Data", "ts", "Data")
for k, _, _ in learners:
    link(k, "Learner", "ts", "Learner")
node("cm", "OWConfusionMatrix", "Confusion Matrix", 900, 600)
node("roc", "OWROCAnalysis", "ROC Analysis", 900, 720)
link("ts", "Evaluation Results", "cm", "Evaluation Results")
link("ts", "Evaluation Results", "roc", "Evaluation Results")

# ---- Diễn giải mô hình
node("tv", "OWTreeGraph", "Tree Viewer", 680, 860)
link("tree", "Model", "tv", "Tree")
node("nomo", "OWNomogram", "Nomogram (LR)", 680, 520)
link("lr", "Model", "nomo", "Classifier")
link("file", "Data", "nomo", "Data")

# ---- Hold-out 70/30 + Predictions
smp_props = settings("Orange.widgets.data.owdatasampler.OWDataSampler",
                     sampling_type=0, sampleSizePercentage=70, stratify=True, use_seed=True)
node("smp", "OWDataSampler", "Data Sampler (70/30)", 180, 1260, smp_props)
link("file", "Data", "smp", "Data")
node("lr_tr", "OWLogisticRegression", "Logistic Regression (train 70%)", 420, 1360)
link("smp", "Data Sample", "lr_tr", "Data")
node("pred", "OWPredictions", "Predictions (test 30%)", 680, 1260)
link("smp", "Remaining Data", "pred", "Data")
link("lr_tr", "Model", "pred", "Predictors")
node("cm2", "OWConfusionMatrix", "Confusion Matrix (test)", 900, 1260)
link("pred", "Evaluation Results", "cm2", "Evaluation Results")

with open(OWS, "wb") as f:
    scheme_to_ows_stream(scheme, f, pretty=True, pickle_fallback=True)
print("Đã ghi", OWS, "-", len(scheme.nodes), "widget,", len(scheme.links), "liên kết")
