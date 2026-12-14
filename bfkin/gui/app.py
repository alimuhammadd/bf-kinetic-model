"""
Main window: one 1D kinetic blast-furnace model in three stages, one per paper.

Tabs
  1 Model        run one stage of the model for furnace A or D (profiles, top gas, W_p and C_r)
  2 Reproduction the figures and tables of the three papers next to this model's results
  3 Operating study (1970b)  W_p and C_r as a function of one operating variable or parameter
  4 2D model     axisymmetric r-z furnace (layered burden, 2D gas flow, the kinetics of the papers in each ring)
  5 AI surrogate  Gaussian-process surrogate of the 2D model: instant results for new inputs
  6 Log
"""
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
                               QFormLayout, QComboBox, QDoubleSpinBox, QPushButton, QLabel, QGroupBox,
                               QTableWidget, QPlainTextEdit, QSplitter, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QSpinBox, QScrollArea)

from . import i18n
from .widgets import (PlotCanvas, start_worker, fill_table, export_csv, note, apply_light_theme, set_text_size)
from .. import stages as S
from .. import kinetic1d as K
from .. import muchi_cases as mc
from .. import paper_data as PD
from .. import reproduction as RP

APP_TITLE = "BF Kinetic Model — Muchi (1967), Yagi & Muchi (1970a, 1970b)"

from .texts import STAGE_TEXT, MODES, ABOUT, STUDY_NOTE, NOTE_2D, NOTE_AI


def _spin(lo, hi, step, val, dec=1, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    s.setKeyboardTracking(False)
    return s


# ------------------------------------------------------------------------------------------- jobs (threads)
def model_job(furnace, stage, mode, inp, progress=None, cancel=None):
    """Run one stage. inp: dict of operating inputs. Returns dict for the GUI."""
    c = S.configure(furnace, stage)
    blast_changed = (abs(inp["Tb"] - c.Tb) > 0.5 or abs(inp["humidity"] - c.humidity) > 0.05
                     or abs(inp["xO2"] - c.o2_enrich * 100.0) > 0.01)
    c.Fb, c.Tb, c.humidity, c.p_top = inp["Fb"], inp["Tb"], inp["humidity"], inp["P0"]
    c.o2_enrich = inp["xO2"] / 100.0
    if blast_changed:          # tuyere-level gas temperature from the flame temperature (Muchi Eq. 92)
        c = S.use_flame_temperature(c, furnace)
    if stage != "1967":
        c.hp_correlation = inp["hp"]
    if stage == "1970b":
        if abs(inp["dp1"] - c.d_ore * 1e3) > 1e-6:
            c = S.set_ore_diameter(c, furnace, inp["dp1"] * 1e-3)
        if inp["fs0"] > 0:
            c = S.set_prereduction(c, inp["fs0"])
    t0 = time.time()
    b = S.basis(furnace)
    if mode == 1:
        o = S.productivity(c, b)
        r, Wp, Cr, conv = o["result"], o["Wp"], o["Cr"], o["converged"]
        W_coke = o["basis"].W_coke * o["q"]
        W_hm = o["basis"].W_hm
    else:
        r = K.run(c)
        conv = r.converged
        W_coke, W_hm = b.W_coke, b.W_hm
        Wp = W_hm / 1000.0
        Cr = S.carbon_ratio(c, W_coke, b.C_coke, W_hm)
    return dict(r=r, furnace=furnace, stage=stage, mode=mode, Wp=Wp, Cr=Cr, conv=conv, W_coke=W_coke, W_hm=W_hm,
                secs=time.time() - t0)


# ------------------------------------------------------------------------------------------------- tabs
class ModelTab(QWidget):
    def __init__(self, log):
        super().__init__()
        self.log = log
        self.result = None
        lay = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)

        left = QWidget()
        lv = QVBoxLayout(left)
        g = QGroupBox("Model")
        f = QFormLayout(g)
        self.stage = QComboBox()
        for k, v in S.STAGES.items():
            self.stage.addItem(v, k)
        self.furnace = QComboBox()
        self.furnace.addItem("Blast furnace (A)", "A")
        self.furnace.addItem("Blast furnace (D)", "D")
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        f.addRow("Stage (paper)", self.stage)
        f.addRow("Furnace", self.furnace)
        f.addRow("Mode", self.mode)
        lv.addWidget(g)
        self.desc = QLabel()
        self.desc.setWordWrap(True)
        self.desc.setObjectName("hint")
        lv.addWidget(self.desc)

        g2 = QGroupBox("Operating conditions")
        f2 = QFormLayout(g2)
        self.Fb = _spin(1500, 7000, 50, 2942.2, 1, "Nm³/min")
        self.Tb = _spin(1000, 1600, 10, 1366, 0, "K")
        self.hum = _spin(0, 80, 1, 23.2, 1, "g/Nm³")
        self.P0 = _spin(1.0, 7.0, 0.1, 2.033, 3, "×10⁴ kg/m²")
        self.xO2 = _spin(0, 15, 0.5, 0.0, 1, "%")
        self.dp1 = _spin(8, 40, 0.5, 19.35, 2, "mm")
        self.fs0 = _spin(0, 0.9, 0.05, 0.0, 2)
        self.hp = QComboBox()
        self.hp.addItem("Ranz, single particle (Eq. 12)", "single")
        self.hp.addItem("Ranz, packed bed (Eq. 13)", "packed")
        f2.addRow("Blast volume Fb", self.Fb)
        f2.addRow("Blast temperature Tb", self.Tb)
        f2.addRow("Blast humidity (steam)", self.hum)
        f2.addRow("Top pressure P0 (abs)", self.P0)
        f2.addRow("O₂ enrichment xO2", self.xO2)
        f2.addRow("Ore diameter dp1 (1970b)", self.dp1)
        f2.addRow("Pre-reduction fs0 (1970b)", self.fs0)
        f2.addRow("Heat transfer hp (1970a/b)", self.hp)
        lv.addWidget(g2)
        self.btn_defaults = QPushButton("Load the paper's conditions for this furnace / stage")
        self.btn_defaults.clicked.connect(self.load_defaults)
        lv.addWidget(self.btn_defaults)
        self.btn = QPushButton("Run model")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.run)
        lv.addWidget(self.btn)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lv.addWidget(self.bar)
        self.res = QLabel()
        self.res.setObjectName("result")
        self.res.setWordWrap(True)
        lv.addWidget(self.res)
        lv.addStretch(1)
        self.table = QTableWidget()
        b_csv = QPushButton("Export profiles (CSV)")
        b_csv.clicked.connect(self.export)
        lv.addWidget(b_csv)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(left)
        split.addWidget(sc)

        self.tabs = QTabWidget()
        self.plot = PlotCanvas(2, 2, figsize=(8, 7))
        self.rates = PlotCanvas(1, 2, figsize=(8, 5))
        self.tabs.addTab(self.plot, "Profiles")
        self.tabs.addTab(self.rates, "Reaction rates")
        self.tabs.addTab(self.table, "Results table")
        split.addWidget(self.tabs)
        split.setSizes([430, 900])
        self.stage.currentIndexChanged.connect(self.load_defaults)
        self.furnace.currentIndexChanged.connect(self.load_defaults)
        self.load_defaults()

    def load_defaults(self):
        st, fur = self.stage.currentData(), self.furnace.currentData()
        c = S.configure(fur, st)
        self.Fb.setValue(c.Fb)
        self.Tb.setValue(c.Tb)
        self.hum.setValue(c.humidity)
        self.P0.setValue(c.p_top / 1e4)
        self.xO2.setValue(c.o2_enrich * 100.0)
        self.dp1.setValue((c.d_ore if c.d_ore > 0 else c.dp) * 1e3)
        self.fs0.setValue(0.0)
        self.hp.setCurrentIndex(0)
        self.dp1.setEnabled(st == "1970b")
        self.fs0.setEnabled(st == "1970b")
        self.hp.setEnabled(st != "1967")
        self.mode.setCurrentIndex(1 if st == "1970b" else 0)
        self.desc.setText(STAGE_TEXT[st])

    def inputs(self):
        return dict(Fb=self.Fb.value(), Tb=self.Tb.value(), humidity=self.hum.value(), P0=self.P0.value() * 1e4,
                    xO2=self.xO2.value(), dp1=self.dp1.value(), fs0=self.fs0.value(), hp=self.hp.currentData())

    def run(self):
        self.btn.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.res.setText("")
        args = (self.furnace.currentData(), self.stage.currentData(), self.mode.currentIndex(), self.inputs())
        self.log(f"Run: furnace {args[0]}, stage {args[1]}, mode {MODES[args[2]]}")
        self.res.setText("Computing… (plant mode: about 20 s; productivity mode: 1-3 minutes)")
        start_worker(self, model_job, *args, on_done=self.show, on_fail=self.fail)

    def fail(self, msg):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        self.log("Error: " + msg.splitlines()[-1] if msg else "Error")
        QMessageBox.warning(self, "Run failed", msg[-1500:])

    def show(self, out):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        self.result = out
        r = out["r"]
        tg = r.top_gas()
        eta_co = tg["CO2"] / (tg["CO"] + tg["CO2"])
        eta_h2 = tg["H2O"] / max(tg["H2"] + tg["H2O"], 1e-12)
        status = "converged" if out["conv"] else "NOT converged — check the inputs"
        self.res.setText(f"<b>W_p = {out['Wp']:.1f} t/h, C_r = {out['Cr']:.1f} kg C/t pig</b> "
                         f"(coke rate {out['W_coke'] / out['W_hm'] * 1000:.0f} kg/t) · {status} · "
                         f"{out['secs']:.0f} s")
        rows = [("Production rate W_p (t/h)", out["Wp"]), ("Carbon ratio C_r (kg C/t)", out["Cr"]),
                ("Coke rate (kg/t pig)", out["W_coke"] / out["W_hm"] * 1000.0),
                ("Top gas temperature T0 (K)", tg["T"]), ("Top gas CO x0 (-)", tg["CO"]),
                ("Top gas CO2 y0 (-)", tg["CO2"]), ("Top gas H2 w0 (-)", tg["H2"]), ("Top gas H2O v0 (-)", tg["H2O"]),
                ("CO utilisation η_CO (-)", eta_co), ("H2 utilisation η_H2 (-)", eta_h2),
                ("Reduction at the tuyere level fs (-)", float(r.fs[-1])),
                ("Gas pressure at the tuyere level (×10⁴ kg/m²)", r.p[-1] / 1e4),
                ("Flame temperature (K)", r.T_flame), ("Wall coefficient U (kcal/m²·h·K)", r.U)]
        c = r.case
        if c.silica_reduction:
            si = 28.086 * K.trapz(r.R["R8"] * c.geom.area(r.z), r.z) / out["W_hm"] * 100.0
            rows.append(("Si in pig iron (wt%)", si))
        fill_table(self.table, ["Quantity", "Model"], rows, fmt="{:.4g}")
        self.log(f"  W_p {out['Wp']:.1f} t/h, C_r {out['Cr']:.1f} kg C/t, T0 {tg['T']:.0f} K, "
                 f"x0 {tg['CO']:.4f}, y0 {tg['CO2']:.4f} ({out['secs']:.0f} s)")
        RP.draw_profiles(self.plot, r, f"Furnace {out['furnace']}, stage {out['stage']}")
        RP.draw_rates(self.rates, r)

    def export(self):
        if not self.result:
            return
        r = self.result["r"]
        hdr = ["z (m)", "T (K)", "t (K)", "fs", "fl", "x CO", "y CO2", "w H2", "v H2O", "p (kg/m2)"]
        rows = [[r.z[i], r.T[i], r.t[i], r.fs[i], r.fl[i], r.x[i], r.y[i], r.w[i], r.v[i], r.p[i]]
                for i in range(len(r.z))]
        export_csv(self, hdr, rows, "profiles.csv")


class ReproductionTab(QWidget):
    def __init__(self, log):
        super().__init__()
        self.log = log
        self.cache = {}
        lay = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("Figures and tables of the three papers"))
        self.list = QListWidget()
        self.list.setWordWrap(True)
        for key, title in RP.ITEMS:
            it = QListWidgetItem(i18n.tr(title))
            it.setData(Qt.UserRole, key)
            if key.startswith("#"):
                it.setFlags(Qt.NoItemFlags)
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.list.addItem(it)
        self.list.currentItemChanged.connect(self.select)
        lv.addWidget(self.list, 1)
        self.btn = QPushButton("Recompute this item with the model")
        self.btn.clicked.connect(self.recompute)
        lv.addWidget(self.btn)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lv.addWidget(self.bar)
        split.addWidget(left)
        right = QWidget()
        rv = QVBoxLayout(right)
        self.plot = PlotCanvas(1, 2, figsize=(9, 5))
        rv.addWidget(self.plot, 5)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.RichText)
        self.text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.text)
        sc.setMaximumHeight(110)
        rv.addWidget(sc, 0)
        self.table = QTableWidget()
        rv.addWidget(self.table, 3)
        split.addWidget(right)
        split.setSizes([400, 1000])

    def current(self):
        it = self.list.currentItem()
        return None if it is None else it.data(Qt.UserRole)

    def select(self, *_):
        key = self.current()
        if not key or key.startswith("#"):
            return
        need = RP.needs_run(key)
        if need and key not in self.cache:
            self.recompute()
            return
        self.draw(key)

    def draw(self, key):
        try:
            text, hdr, rows = RP.draw_item(self.plot, key, self.cache.get(key))
        except Exception as e:          # missing stored result etc.
            self.plot.placeholder(f"Not available: {e}")
            return
        self.text.setText(text)
        fill_table(self.table, hdr, rows, fmt="{:.4g}")

    def recompute(self):
        key = self.current()
        if not key or key.startswith("#"):
            return
        self.btn.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.plot.placeholder("Computing with the model… (profiles: about 20 s; a study of W_p and C_r: "
                              "a few minutes)")
        self.log(f"Reproduction: computing {key}")
        start_worker(self, RP.compute_item, key, on_done=lambda out, k=key: self.done(k, out), on_fail=self.fail)

    def done(self, key, out):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        self.cache[key] = out
        self.log(f"Reproduction: {key} done")
        if self.current() == key:
            self.draw(key)

    def fail(self, msg):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        self.log("Error: " + (msg.splitlines()[-1] if msg else ""))
        QMessageBox.warning(self, "Computation failed", msg[-1500:])


class StudyTab(QWidget):
    """W_p and C_r of furnace A (stage 1970b) against one operating variable chosen by the user."""
    VARS = [("Top pressure P0 (×10⁴ kg/m²)", "P0", 1.433, 6.0), ("Blast volume Fb (Nm³/min)", "Fb", 2000, 5000),
            ("Blast temperature Tb (K)", "Tb", 1366, 1466), ("Steam (g/Nm³)", "hum", 10, 60),
            ("O₂ enrichment (%)", "xO2", 0, 10), ("Ore diameter dp1 (mm)", "dp1", 13, 30),
            ("Pre-reduction fs0 (-)", "fs0", 0, 0.6)]

    def __init__(self, log):
        super().__init__()
        self.log = log
        lay = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        g = QGroupBox("Study (furnace A, stage 1970b, productivity mode)")
        f = QFormLayout(g)
        self.var = QComboBox()
        for lab, *_ in self.VARS:
            self.var.addItem(lab)
        self.lo = _spin(-1e5, 1e5, 1, 1.433, 3)
        self.hi = _spin(-1e5, 1e5, 1, 6.0, 3)
        self.n = QSpinBox()
        self.n.setRange(2, 9)
        self.n.setValue(5)
        f.addRow("Variable", self.var)
        f.addRow("From", self.lo)
        f.addRow("To", self.hi)
        f.addRow("Points", self.n)
        lv.addWidget(g)
        lv.addWidget(note(STUDY_NOTE))
        self.btn = QPushButton("Run study")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.run)
        lv.addWidget(self.btn)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lv.addWidget(self.bar)
        self.table = QTableWidget()
        lv.addWidget(self.table, 1)
        lay.addWidget(left, 1)
        self.plot = PlotCanvas(1, 1, figsize=(7, 5))
        lay.addWidget(self.plot, 2)
        self.var.currentIndexChanged.connect(self.set_range)
        self.set_range()

    def set_range(self):
        _, _, lo, hi = self.VARS[self.var.currentIndex()]
        self.lo.setValue(lo)
        self.hi.setValue(hi)

    def run(self):
        lab, key, _, _ = self.VARS[self.var.currentIndex()]
        xs = list(np.linspace(self.lo.value(), self.hi.value(), self.n.value()))
        self.btn.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setRange(0, 100)
        self.log(f"Study: {lab} from {xs[0]:g} to {xs[-1]:g}")
        start_worker(self, RP.custom_study, key, xs, on_done=lambda out, l=lab: self.show(l, out),
                     on_fail=self.fail, on_progress=lambda p: self.bar.setValue(int(p)))

    def fail(self, msg):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        QMessageBox.warning(self, "Study failed", msg[-1500:])

    def show(self, lab, rows):
        self.btn.setEnabled(True)
        self.bar.setVisible(False)
        fill_table(self.table, [lab, "W_p (t/h)", "C_r (kg C/t)", "converged"],
                   [(r["x"], r["Wp"], r["Cr"], "yes" if r["ok"] else "no") for r in rows], fmt="{:.4g}")
        RP.draw_study(self.plot, lab, rows)
        self.log(f"Study done: {len(rows)} points")


class Model2DTab(QWidget):
    """2D (axisymmetric r-z) furnace: stored runs shown at once, new runs computed in a thread."""
    def __init__(self, log):
        super().__init__()
        from .. import kinetic2d as K2
        self.K2 = K2
        self.log = log
        self.stored = K2.stored_runs()
        self.d = None
        lay = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        g = QGroupBox("2D model (furnace A, stage 1970b)")
        f = QFormLayout(g)
        self.burden = QComboBox()
        for k, (lab, _) in K2.BURDENS.items():
            self.burden.addItem(lab, k)
        self.tb = _spin(1100, 1600, 10, 1366, 0, "K")
        self.nr = QSpinBox(); self.nr.setRange(3, 10); self.nr.setValue(6)
        self.field = QComboBox()
        for k, lab in (("T", "Gas temperature"), ("t", "Solid temperature"), ("fs", "Reduction degree"),
                       ("co", "Local gas utilisation")):
            self.field.addItem(lab, k)
        f.addRow("Burden distribution", self.burden)
        f.addRow("Blast temperature Tb", self.tb)
        f.addRow("Radial rings", self.nr)
        f.addRow("Colour by", self.field)
        self.view = QComboBox()
        self.view.addItem("Ring fields (temperatures, reduction)", "rings")
        self.view.addItem("Layer-resolved gas flow (fine grid)", "layers")
        f.addRow("View", self.view)
        lv.addWidget(g)
        lv.addWidget(note(NOTE_2D))
        self.btn = QPushButton("Show / run 2D model")
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.run)
        lv.addWidget(self.btn)
        self.bar = QProgressBar(); self.bar.setVisible(False)
        lv.addWidget(self.bar)
        self.table = QTableWidget()
        lv.addWidget(self.table, 1)
        lay.addWidget(left, 1)
        self.plot = PlotCanvas(1, 3, figsize=(11, 6))
        lay.addWidget(self.plot, 3)
        self.field.currentIndexChanged.connect(self.draw)
        self.view.currentIndexChanged.connect(self.draw)
        self.fine = None
        if (self.burden.currentData(), 1366) in self.stored:     # show the stored standard case at once
            self.run()

    def run(self):
        bk = self.burden.currentData()
        tb = int(round(self.tb.value()))
        if self.nr.value() == 6 and (bk, tb) in self.stored:
            self.fine = self.K2.stored_fine(bk, tb)
            self.show(self.stored[(bk, tb)])
            return
        self.btn.setEnabled(False)
        self.bar.setVisible(True); self.bar.setRange(0, 0)
        self.log(f"2D run: {bk}, Tb {tb} K, {self.nr.value()} rings")

        def job(bk, tb, nr, progress=None, cancel=None):
            r2, r1 = self.K2.run_case(bk, float(tb), n_r=nr)
            d = self.K2.to_dict(r2, r1, bk, float(tb))
            if r2.fine is not None:
                f = r2.fine
                d["_fine"] = {k: (np.asarray(v)[::2] if np.ndim(v) == 2 or k in ("zc", "Rz") else np.asarray(v))
                              for k, v in f.items()}
            return d
        start_worker(self, job, bk, tb, self.nr.value(), on_done=self.show_live, on_fail=self.fail)

    def show_live(self, d):
        self.fine = d.pop("_fine", None)
        self.show(d)

    def fail(self, msg):
        self.btn.setEnabled(True); self.bar.setVisible(False)
        QMessageBox.warning(self, "Run failed", msg[-1500:])

    def show(self, d):
        self.btn.setEnabled(True); self.bar.setVisible(False)
        self.d = d
        cz = d["cz"]
        rows = [("Top gas temperature, mixed (°C)", d["Ttop_mix"]), ("Top gas η_CO", d["eta"]),
                ("1D model: top gas (°C)", d.get("Ttop1d", float("nan"))), ("1D model: η_CO", d.get("eta1d", float("nan"))),
                ("Cohesive zone top, centre (m)", cz[0][0]), ("Cohesive zone top, wall (m)", cz[-1][0]),
                ("Pressure drop (kPa)", d["dP"] * 9.80665 / 1000)]
        rows += [(f"Ring {j + 1}: coke fraction / gas share at top", f"{x:.3f} / {s:.3f}")
                 for j, (x, s) in enumerate(zip(d["Xc"], d["share_top"]))]
        fill_table(self.table, ["Quantity", "Value"], rows, fmt="{:.4g}")
        self.log(f"2D: top gas {d['Ttop_mix']:.0f} °C, η_CO {d['eta']:.3f}")
        self.draw()

    def draw(self, *_):
        if self.d is None:
            return
        from .. import plot2d as P2
        if self.view.currentData() == "layers":
            if self.fine is None:
                self.plot.placeholder("No layer-resolved field for this case.")
                return
            self.plot.reset(1, 4)
            P2.layers_panels([self.plot.ax(0, i) for i in range(4)], self.fine)
            self.plot.draw()
            return
        self.plot.reset(1, 3)
        P2.section(self.plot.ax(0, 0), self.d, self.field.currentData())
        P2.top_gas(self.plot.ax(0, 1), self.d)
        P2.profiles(self.plot.ax(0, 2), self.d, "T")
        self.plot.draw()


class SurrogateTab(QWidget):
    """AI surrogate (Gaussian processes trained on 2D runs): instant 2D results inside the training box."""
    def __init__(self, log):
        super().__init__()
        import os
        from .. import surrogate as SG, kinetic2d as K2
        self.SG = SG
        self.log = log
        path = os.path.join(os.path.dirname(__file__), "..", "data", "surrogate2d.json")
        self.model = SG.Surrogate.load(path) if os.path.exists(path) else None
        runs = K2.stored_runs()
        self.tmpl = next(iter(runs.values())) if runs else None
        lay = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        g = QGroupBox("AI surrogate of the 2D model (furnace A, stage 1970b)")
        f = QFormLayout(g)
        self.sp = []
        defaults = (28.0, 1366.0, 2942.2, 0.0)
        for (key, lab, lo, hi), dv in zip(SG.INPUTS, defaults):
            s = _spin(lo, hi, (hi - lo) / 50, dv, 3 if key == "o2" else 1)
            s.valueChanged.connect(self.predict)
            f.addRow(lab, s)
            self.sp.append(s)
        self.field = QComboBox()
        for k, lab in (("T", "Gas temperature"), ("t", "Solid temperature"), ("fs", "Reduction degree"),
                       ("co", "Local gas utilisation")):
            self.field.addItem(lab, k)
        self.field.currentIndexChanged.connect(self.predict)
        f.addRow("Colour by", self.field)
        lv.addWidget(g)
        lv.addWidget(note(NOTE_AI))
        self.table = QTableWidget()
        lv.addWidget(self.table, 1)
        lay.addWidget(left, 1)
        self.plot = PlotCanvas(1, 2, figsize=(10, 6))
        lay.addWidget(self.plot, 3)
        if self.model is None or self.tmpl is None:
            self.plot.placeholder("No trained surrogate found (bfkin/data/surrogate2d.json).")
        else:
            self.predict()

    def predict(self, *_):
        if self.model is None or self.tmpl is None:
            return
        from .. import plot2d as P2
        x = [s.value() for s in self.sp]
        p = self.model.predict(x)
        d = dict(z=self.tmpl["z"], R=self.tmpl["R"], xe=self.tmpl["xe"], T=p["T"], t=p["t"], fs=p["fs"], co=p["co"],
                 Ttop=[p[f"Ttop{j}"] for j in range(6)], eta_ring=[p[f"eta{j}"] for j in range(6)])
        self.plot.reset(1, 2)
        P2.section(self.plot.ax(0, 0), d, self.field.currentData(), arrows=False)
        P2.top_gas(self.plot.ax(0, 1), d)
        self.plot.ax(0, 0).set_title("AI prediction: " + self.plot.ax(0, 0).get_title(), fontsize=10)
        self.plot.draw()
        err = self.model.m.get("test_errors", {})
        rows = [("Top gas temperature, mixed (°C)", p["Ttop_mix"], err.get("Ttop_mix", {}).get("mae", float("nan"))),
                ("Top gas η_CO", p["eta"], err.get("eta", {}).get("mae", float("nan"))),
                ("Pressure drop (kPa)", p["dP"], err.get("dP", {}).get("mae", float("nan"))),
                ("Cohesive zone top, centre (m)", p["cz0"], err.get("cz0", {}).get("mae", float("nan"))),
                ("Cohesive zone top, wall (m)", p["cz5"], err.get("cz5", {}).get("mae", float("nan")))]
        fill_table(self.table, ["Quantity", "AI prediction", "Mean error on test runs"], rows, fmt="{:.4g}")
        self.table.resizeColumnsToContents()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 880)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        tabs = QTabWidget()
        tabs.addTab(ModelTab(self.log), "1  Model")
        tabs.addTab(ReproductionTab(self.log), "2  Reproduction of the papers")
        tabs.addTab(StudyTab(self.log), "3  Operating study (1970b)")
        tabs.addTab(Model2DTab(self.log), "4  2D model")
        tabs.addTab(SurrogateTab(self.log), "5  AI surrogate")
        tabs.addTab(self.logbox, "6  Log")
        self.setCentralWidget(tabs)
        self._menus()
        self.statusBar().showMessage("One model, three stages: 1967 → 1970a → 1970b")
        i18n.translate_tree(self)

    def log(self, text):
        self.logbox.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def _menus(self):
        mb = self.menuBar()
        view = mb.addMenu("&View")
        size = view.addMenu("Text size")
        for lab, pt in (("Small", 9), ("Normal", 10), ("Large", 12), ("Extra large", 14)):
            a = QAction(lab, self)
            a.triggered.connect(lambda _=False, p=pt: set_text_size(QApplication.instance(), p))
            size.addAction(a)
        lang = mb.addMenu("&Language")
        grp = QActionGroup(self)
        for code, name in i18n.LANGS.items():
            a = QAction(name, self, checkable=True)
            a.setChecked(code == i18n.LANG)
            a.triggered.connect(lambda _=False, c=code: self.set_lang(c))
            grp.addAction(a)
            lang.addAction(a)
        hlp = mb.addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self.about)
        hlp.addAction(a)

    def set_lang(self, code):
        i18n.save_language(code)
        QMessageBox.information(self, "Language", "The language will change when the program is restarted.")

    def about(self):
        QMessageBox.information(self, "About", ABOUT)


def main():
    i18n.load_saved_language()
    app = QApplication(sys.argv)
    i18n.install()
    apply_light_theme(app)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
