"""Bước 6: Mở workflow .ows trong Orange (chế độ không màn hình), chờ tính toán xong,
kiểm tra lỗi từng widget và chụp ảnh giao diện các widget phục vụ báo cáo."""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import Orange.canvas.__main__ as M
for f in ("check_for_updates", "send_usage_statistics", "pull_notifications"):
    setattr(M, f, lambda *a, **k: None)   # không gọi mạng
import traceback
import orangewidget.workflow.errorreporting as ER
ER.internet_on = lambda: False
ER.ErrorReporting.handle_exception = classmethod(lambda cls, exc: traceback.print_exception(*exc))  # không mở hộp thoại báo lỗi
from AnyQt.QtCore import QTimer, QRectF
from AnyQt.QtWidgets import QApplication
from AnyQt.QtCore import Qt

OWS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

class V(M.OMain):
    def open_files(self, paths):
        super().open_files(paths)
        self.t0 = time.time(); print("opened", flush=True)
        QTimer.singleShot(5000, self.wait)

    def w(self, title):
        sch = self.window.current_document().scheme()
        n = next(n for n in sch.nodes if n.title == title)
        return sch.widget_manager.widget_for_node(n)

    def wait(self):
        print("wait tick", round(time.time()-self.t0), flush=True)
        ts = self.w("Test and Score (10-fold CV)")
        m = ts.score_table.model
        done = m.rowCount() == 6 and all(m.index(r, 1).data() not in (None, "") for r in range(6))
        if not done and time.time() - self.t0 < 400:
            QTimer.singleShot(3000, self.wait); return
        QTimer.singleShot(4000, self.safe_shoot)

    def safe_shoot(self):
        try:
            self.shoot()
        except Exception:
            traceback.print_exc()
            self.application.exit(1)

    def snap(self, title, name, size=(1200, 760), setup=None):
        ow = self.w(title)
        ow.resize(*size); ow.show()
        if setup: setup(ow)
        for _ in range(30):
            QApplication.processEvents(); time.sleep(0.05)
        ow.grab().save(os.path.join(OUT, name + ".png"))
        print("chụp", name, flush=True)

    def shoot(self):
        win = self.window
        win.resize(1900, 1150); win.show()
        doc = win.current_document()
        sch = doc.scheme()
        QApplication.processEvents()
        rect = doc.scene().itemsBoundingRect().adjusted(-30, -30, 30, 30)
        doc.scene().clearSelection()
        doc.view().fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        for _ in range(20): QApplication.processEvents(); time.sleep(0.05)
        win.grab().save(os.path.join(OUT, "00_canvas.png"))
        # chỉ vùng canvas (rõ nét hơn)
        from AnyQt.QtGui import QImage, QPainter
        img = QImage(int(rect.width() * 1.4), int(rect.height() * 1.4), QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.white)
        p = QPainter(img); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        doc.scene().render(p, QRectF(img.rect()), rect); p.end()
        img.save(os.path.join(OUT, "00_workflow.png"))

        print("=== Kiểm tra lỗi widget")
        for n in sch.nodes:
            ow = sch.widget_manager.widget_for_node(n)
            errs = [m.formatted for m in getattr(ow, "Error", None).active] if hasattr(ow, "Error") else []
            warns = [m.formatted for m in getattr(ow, "Warning", None).active] if hasattr(ow, "Warning") else []
            print(f"{n.title:34s} lỗi={errs} cảnh báo={warns}")
        f = self.w("File – Telco Churn")
        print("File: số dòng =", None if f.data is None else len(f.data))

        ts = self.w("Test and Score (10-fold CV)")
        m = ts.score_table.model
        print("=== Test and Score")
        print([m.headerData(c, Qt.Orientation.Horizontal) for c in range(m.columnCount())])
        for r in range(m.rowCount()):
            print([m.index(r, c).data() for c in range(m.columnCount())])

        d = f.data.domain
        def ts_target(ow):
            ow.class_selection = "Yes"; ow._on_target_class_changed() if hasattr(ow, "_on_target_class_changed") else None
        self.snap("File – Telco Churn", "01_file", (900, 700))
        self.snap("Data Table", "02_data_table", (1400, 700))
        def dist(ow):
            ow.var = d["Contract"]; ow.cvar = d.class_var; ow._on_var_changed(); ow._on_cvar_changed()
        self.snap("Distributions", "03_distributions_contract", (1200, 720), dist)
        def dist2(ow):
            ow.var = d["tenure"]; ow.cvar = d.class_var; ow._on_var_changed(); ow._on_cvar_changed()
        self.snap("Distributions", "03b_distributions_tenure", (1200, 720), dist2)
        def box(ow):
            ow.attribute = d["MonthlyCharges"]; ow.group_var = d.class_var; ow.attr_changed(None) if False else None
            ow.update_graph() if hasattr(ow, "update_graph") else None
        def box(ow):
            ow.attribute = d["MonthlyCharges"]; ow.group_var = d.class_var
            ow._set_list_view_selections(); ow._variables_changed(ow.apply_group_sorting)
        self.snap("Box Plot", "04_box_plot", (1200, 720), box)
        def mosaic(ow):
            ow.variable1 = d["Contract"]; ow.variable2 = d["InternetService"]
            ow.variable3 = None; ow.variable4 = None; ow.variable_color = d.class_var
            ow.update_graph()
        self.snap("Mosaic Display", "05_mosaic", (1100, 800), mosaic)
        from AnyQt.QtWidgets import QCheckBox
        def rank(ow):
            for cb in ow.findChildren(QCheckBox):
                if cb.text() in ("Information Gain", "χ²"):
                    cb.setChecked(True)
        self.snap("Rank", "06_rank", (1300, 800), rank)
        self.snap("Select Columns", "07_select_columns", (1000, 700))
        self.snap("Preprocess (Standardize)", "08_preprocess", (1000, 650))
        self.snap("k-Means", "09_kmeans", (900, 600))
        self.snap("Data Table (cụm)", "10_kmeans_table", (1200, 650))
        km = self.w("Distributions (cụm)")
        kd = km.data.domain if km.data is not None else None
        def kdist(ow):
            ow.var = kd["Cluster"]; ow.cvar = kd.class_var; ow._on_var_changed(); ow._on_cvar_changed()
        if kd is not None:
            self.snap("Distributions (cụm)", "11_kmeans_dist_churn", (1100, 700), kdist)
        def sc(ow):
            sd = ow.data.domain
            ow.attr_x = sd["tenure"]; ow.attr_y = sd["MonthlyCharges"]; ow.attr_color = sd["Cluster"]; ow.attr_changed()
        self.snap("Scatter Plot (cụm)", "12_kmeans_scatter", (1200, 800), sc)
        self.snap("Logistic Regression", "13_lr_widget", (700, 600))
        self.snap("Random Forest", "14_rf_widget", (700, 650))
        self.snap("Gradient Boosting", "15_gb_widget", (700, 700))
        self.snap("Tree", "16_tree_widget", (650, 600))
        def ts_yes(ow):
            ow.class_selection = "Yes"; ow._on_target_class_changed()
        self.snap("Test and Score (10-fold CV)", "17_test_score", (1400, 700))
        self.snap("Test and Score (10-fold CV)", "17b_test_score_yes", (1400, 700), ts_yes)
        self.snap("Confusion Matrix", "18_confusion", (1100, 600))
        def roc(ow):
            ow.target_index = 1; ow._on_target_changed()
        self.snap("ROC Analysis", "19_roc", (1200, 800), roc)
        def nomo(ow):
            ow.target_class_index = 1; ow._class_combo_changed()
        self.snap("Nomogram (LR)", "20_nomogram", (1400, 900), nomo)
        def tv(ow):
            ow.max_tree_depth = 2; ow.target_class_index = 2; ow.toggle_color_cls(); ow.toggle_tree_depth()
        self.snap("Tree Viewer", "21_tree_viewer", (1600, 900), tv)
        self.snap("Data Sampler (70/30)", "22_data_sampler", (600, 650))
        self.snap("Predictions (test 30%)", "23_predictions", (1500, 750))
        self.snap("Confusion Matrix (test)", "24_confusion_test", (1100, 600))
        pr = self.w("Predictions (test 30%)")
        cm2 = self.w("Confusion Matrix (test)")
        print("Predictions test rows:", None if pr.data is None else len(pr.data))
        self.application.exit(0)

V().run([sys.argv[0], "--no-splash", "--no-welcome", OWS])
