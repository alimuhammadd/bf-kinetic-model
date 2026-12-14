"""Shared GUI components: plot canvas, worker thread, tables, style."""
import csv
import traceback

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
                               QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QLabel)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

BLUE = "#1F3A93"
GREY = "#5A5A5A"
YELLOW = "#E8B500"

STYLE = """
QWidget { color: #1F2329; font-family: 'Segoe UI', 'Noto Sans', 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', sans-serif; font-size: __FS__pt; }
QMainWindow, QMdiArea { background: #E9ECF1; }
QMdiSubWindow { background: #F6F7F9; }
QMenuBar { background: #FFFFFF; border-bottom: 1px solid #E1E4EA; padding: 2px 4px; }
QMenuBar::item { padding: 4px 10px; border-radius: 4px; }
QMenuBar::item:selected { background: #EEF2FB; }
QMenu { background: #FFFFFF; border: 1px solid #D9DDE4; padding: 4px; }
QMenu::item { padding: 5px 22px; border-radius: 4px; }
QMenu::item:selected { background: #E5ECFA; color: #1F2329; }
QStatusBar { background: #FFFFFF; color: #5B6270; border-top: 1px solid #E1E4EA; }
QToolBar { background: #FFFFFF; border-bottom: 1px solid #E1E4EA; spacing: 4px; padding: 3px; }
QPushButton { background: #FFFFFF; border: 1px solid #C9CED6; border-radius: 6px; padding: 6px 14px; min-height: 22px; }
QPushButton:hover { background: #EEF2FB; border-color: #9FB0D6; }
QPushButton:pressed { background: #DDE5F7; }
QPushButton#primary { background: #1F3A93; color: white; border: 1px solid #1F3A93; font-weight: 600; }
QPushButton#primary:hover { background: #2A4BB0; border-color: #2A4BB0; }
QPushButton:disabled { color: #A0A4AB; background: #F1F2F4; border-color: #E1E4EA; }
QToolButton { border-radius: 5px; padding: 3px 8px; }
QToolButton:hover { background: #EEF2FB; }
QAbstractSpinBox, QLineEdit, QComboBox { background: #FFFFFF; border: 1px solid #C9CED6; border-radius: 5px; padding: 3px 6px; min-height: 22px; selection-background-color: #C9D6F2; selection-color: #1F2329; }
QAbstractSpinBox:hover, QLineEdit:hover, QComboBox:hover { border-color: #9FB0D6; }
QAbstractSpinBox:focus, QLineEdit:focus, QComboBox:focus { border: 1px solid #1F3A93; }
QComboBox::drop-down { border: 0; width: 22px; }
QComboBox::down-arrow { image: url(__ASSETS__/arrow_down.svg); width: 10px; height: 6px; }
QAbstractSpinBox { padding-right: 20px; }
QAbstractSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 18px; border: 0; border-left: 1px solid #E6E9EE; border-top-right-radius: 5px; background: #FAFBFC; }
QAbstractSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 18px; border: 0; border-left: 1px solid #E6E9EE; border-bottom-right-radius: 5px; background: #FAFBFC; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: #E5ECFA; }
QAbstractSpinBox::up-arrow { image: url(__ASSETS__/arrow_up.svg); width: 9px; height: 5px; }
QAbstractSpinBox::down-arrow { image: url(__ASSETS__/arrow_down.svg); width: 9px; height: 5px; }
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::down-arrow:disabled { image: none; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #AEB4BE; border-radius: 4px; background: #FFFFFF; }
QCheckBox::indicator:hover { border-color: #1F3A93; }
QCheckBox::indicator:checked { background: #1F3A93; border-color: #1F3A93; image: url(__ASSETS__/check.svg); }
QComboBox QAbstractItemView { background: #FFFFFF; border: 1px solid #D9DDE4; selection-background-color: #E5ECFA; selection-color: #1F2329; outline: 0; }
QTableWidget, QTableView { background: #FFFFFF; border: 1px solid #E1E4EA; border-radius: 6px; gridline-color: #EEF0F3; }
QHeaderView { background: transparent; }
QHeaderView::section { background: #F3F5F8; color: #2B2F36; padding: 6px 8px; border: 0; border-bottom: 2px solid #D5DAE2; border-right: 1px solid #E6E9EE; font-weight: 600; }
QHeaderView::section:vertical { background: #F7F8FA; color: #6B7280; border: 0; border-right: 1px solid #E6E9EE; border-bottom: 1px solid #EEF0F3; font-weight: 400; padding: 2px 6px; }
QTableCornerButton::section { background: #F3F5F8; border: 0; border-bottom: 2px solid #D5DAE2; }
QTableView { alternate-background-color: #F7F9FC; selection-background-color: #DCE5F8; selection-color: #1F2329; }
QTableView::item { padding: 3px 8px; border: 0; }
QTabWidget::pane { border: 1px solid #E1E4EA; border-radius: 6px; background: #FFFFFF; top: -1px; }
QTabBar::tab { background: transparent; color: #4B5260; padding: 7px 14px; margin-right: 2px; border: 0; border-bottom: 3px solid transparent; }
QTabBar::tab:hover { background: #EEF2FB; color: #1F2329; }
QTabBar::tab:selected { color: #1F3A93; font-weight: 600; border-bottom: 3px solid #1F3A93; background: #FFFFFF; }
QTabBar::scroller { width: 64px; }
QTabBar QToolButton { background: #FFFFFF; border: 1px solid #C9CED6; border-radius: 5px; margin: 3px 1px; padding: 0; }
QTabBar QToolButton:hover { background: #E5ECFA; border-color: #1F3A93; }
QTabBar QToolButton:disabled { background: #F3F4F6; border-color: #E1E4EA; }
QTabBar QToolButton::left-arrow { image: url(__ASSETS__/arrow_left.svg); width: 7px; height: 12px; }
QTabBar QToolButton::right-arrow { image: url(__ASSETS__/arrow_right.svg); width: 7px; height: 12px; }
QTabBar QToolButton::left-arrow:disabled, QTabBar QToolButton::right-arrow:disabled { image: none; }
QToolTip { background: #FFFFFF; color: #1F2329; border: 1px solid #C9CED6; padding: 6px; }
QLabel#note { color: #5B6270; }
QLabel#result { font-size: __FSR__pt; background: #F3F6FC; border: 1px solid #DCE3F1; border-radius: 8px; padding: 10px; }
QLabel#result:!enabled { color: #A0A4AB; }
QGroupBox { font-weight: 600; background: #FFFFFF; border: 1px solid #E1E4EA; border-radius: 8px; margin-top: 16px; padding: 12px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; padding: 0 4px; color: #1F3A93; }
QCheckBox { spacing: 6px; }
QProgressBar { border: 1px solid #C9CED6; border-radius: 6px; text-align: center; background: #FFFFFF; min-height: 16px; }
QProgressBar::chunk { background: #1F3A93; border-radius: 5px; }
QScrollBar:vertical { background: transparent; width: 11px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 2px; }
QScrollBar::handle:vertical { background: #C3C8D1; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:horizontal { background: #C3C8D1; border-radius: 4px; min-width: 30px; }
QScrollBar::handle:hover { background: #9AA2AF; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSplitter::handle { background: #E1E4EA; }
QSplitter::handle:hover { background: #9FB0D6; }
QPlainTextEdit, QTextEdit { background: #FFFFFF; border: 1px solid #E1E4EA; border-radius: 6px; }
"""


TEXT_SIZES = {"Small": 9.0, "Normal": 10.0, "Large": 11.5, "Extra large": 13.0}
TEXT_SIZE = 10.0


def set_text_size(app, pt):
    """Change the font size of the whole application (widgets now, plots at their next redraw)."""
    global TEXT_SIZE
    TEXT_SIZE = float(pt)
    import matplotlib
    matplotlib.rcParams["font.size"] = 9.0 * TEXT_SIZE / 10.0
    import os
    assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets").replace("\\", "/")
    app.setStyleSheet(STYLE.replace("__FSR__", f"{TEXT_SIZE + 1:g}").replace("__FS__", f"{TEXT_SIZE:g}")
                      .replace("__ASSETS__", assets))


_RESULT_PATCHED = False


def _patch_result_labels():
    """Result boxes (QLabel#result) are drawn as a tinted card; hide the card while it is empty."""
    global _RESULT_PATCHED
    if _RESULT_PATCHED:
        return
    _RESULT_PATCHED = True
    orig_set = QLabel.setText
    orig_name = QLabel.setObjectName

    def setText(self, text):
        orig_set(self, text)
        if self.objectName() == "result":
            self.setVisible(bool(text))

    def setObjectName(self, name):
        orig_name(self, name)
        if name == "result":
            self.setOpenExternalLinks(True)      # bfhelp: links of the troubleshooter
            if not self.text():
                self.setVisible(False)

    QLabel.setText = setText
    QLabel.setObjectName = setObjectName


def apply_light_theme(app, text_pt=None):
    """Force a light theme, also when Windows/Mac use dark mode.

    Without this, in dark mode the text becomes white on a white background (unreadable).
    """
    from PySide6.QtGui import QPalette, QColor
    try:  # Qt >= 6.8
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except Exception:
        pass
    app.setStyle("Fusion")
    pal = QPalette()
    c = {
        QPalette.Window: "#F4F5F7", QPalette.WindowText: "#1A1A1A",
        QPalette.Base: "#FFFFFF", QPalette.AlternateBase: "#EEF1F5",
        QPalette.Text: "#1A1A1A", QPalette.Button: "#FFFFFF", QPalette.ButtonText: "#1A1A1A",
        QPalette.ToolTipBase: "#FFFFFF", QPalette.ToolTipText: "#1A1A1A",
        QPalette.Highlight: "#1F3A93", QPalette.HighlightedText: "#FFFFFF",
        QPalette.PlaceholderText: "#7A7A7A", QPalette.BrightText: "#FFFFFF",
        QPalette.Light: "#FFFFFF", QPalette.Midlight: "#E3E6EA", QPalette.Mid: "#A0A5AD",
        QPalette.Dark: "#7D838C", QPalette.Shadow: "#4A505B",
    }
    for role, col in c.items():
        pal.setColor(QPalette.All, role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#9A9A9A"))
    app.setPalette(pal)
    import matplotlib
    # CJK fallback so Chinese labels render in the plots (first available font is used per glyph)
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei", "PingFang SC",
                                              "Noto Sans CJK SC", "Noto Sans CJK TC", "WenQuanYi Micro Hei",
                                              "Arial Unicode MS"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    # quieter, modern plot look: no top/right frame, light grid, soft axis colour
    matplotlib.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8A9099", "axes.labelcolor": "#2B2F36", "axes.titleweight": "normal",
        "axes.titlesize": "medium", "xtick.color": "#4B5260", "ytick.color": "#4B5260",
        "grid.color": "#DDE1E7", "grid.linewidth": 0.8, "legend.framealpha": 0.92, "legend.edgecolor": "#E1E4EA",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    })
    set_text_size(app, text_pt or TEXT_SIZE)
    _patch_result_labels()


class PlotCanvas(QWidget):
    """Matplotlib canvas + toolbar + save-PNG button."""

    def __init__(self, nrows=1, ncols=1, figsize=(6, 4), parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.axes = self.fig.subplots(nrows, ncols, squeeze=False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        tb = NavigationToolbar2QT(self.canvas, self)
        row = QHBoxLayout()
        row.addWidget(tb)
        btn = QPushButton("Save figure (PNG, 300 dpi)")
        btn.clicked.connect(self.save_png)
        row.addWidget(btn)
        lay.addLayout(row)
        lay.addWidget(self.canvas)
        self.placeholder()

    def placeholder(self, text="No results yet — press the compute / run button on the left."):
        """Empty-state message instead of blank 0–1 axes (every drawing routine calls reset() first)."""
        self.fig.clear()
        self.axes = self.fig.subplots(1, 1, squeeze=False)
        a = self.axes[0][0]
        a.set_axis_off()
        a.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color="#7F8C8D", transform=a.transAxes)
        self.draw()

    def ax(self, i=0, j=0):
        return self.axes[i][j]

    def reset(self, nrows=1, ncols=1):
        self.fig.clear()
        self.axes = self.fig.subplots(nrows, ncols, squeeze=False)

    def draw(self):
        from .i18n import translate_figure
        translate_figure(self.fig)
        self.canvas.draw_idle()

    def save_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "figure.png",
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        import os
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        if ext not in self.canvas.get_supported_filetypes():
            path += ".png"                      # unknown or missing extension -> PNG
        try:
            from .i18n import translate_figure
            translate_figure(self.fig)
            self.fig.savefig(path, dpi=300)
        except Exception as e:                  # e.g. no write permission
            QMessageBox.warning(self, "Save failed", f"Could not save the figure:\n{e}")


class Worker(QObject):
    """Runs a heavy function in a separate thread so the GUI does not freeze."""
    progress = Signal(float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def is_cancelled(self):
        return self._cancel

    def run(self):
        try:
            res = self.fn(*self.args, progress=self.progress.emit, cancel=self.is_cancelled, **self.kwargs)
            self.finished.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class _Relay(QObject):
    """Receiver object living in the GUI thread.

    IMPORTANT: callbacks (lambdas/plain functions) must not be connected directly to the
    worker's signals, because Qt would run them in the worker thread -> touching widgets from
    another thread -> crash. By connecting to slots of a QObject in the GUI thread, Qt
    automatically uses a queued connection to the GUI thread.
    """

    def __init__(self, on_done, on_progress, on_fail, parent):
        super().__init__(parent)
        self._done, self._prog, self._fail = on_done, on_progress, on_fail

    @Slot(object)
    def done(self, res):
        if self._done:
            self._done(res)

    @Slot(float)
    def progress(self, f):
        if self._prog:
            self._prog(f)

    @Slot(str)
    def fail(self, msg):
        self._fail(msg)


def start_worker(owner, fn, *args, on_done=None, on_progress=None, on_fail=None, **kwargs):
    """Create QThread + Worker, connect the signals (thread-safe), then start."""
    thread = QThread(owner)
    worker = Worker(fn, *args, **kwargs)
    worker.moveToThread(thread)
    relay = _Relay(on_done, on_progress,
                   on_fail or (lambda msg: QMessageBox.critical(owner, "Error", msg)), owner)
    thread.started.connect(worker.run)
    worker.progress.connect(relay.progress, Qt.QueuedConnection)
    worker.finished.connect(relay.done, Qt.QueuedConnection)
    worker.failed.connect(relay.fail, Qt.QueuedConnection)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    owner._jobs = [j for j in getattr(owner, "_jobs", []) if j[0].isRunning()]
    owner._jobs.append((thread, worker, relay))
    thread.start()
    return worker


def fill_table(table: QTableWidget, headers, rows, fmt=None):
    """Fill a QTableWidget. fmt: dict column index -> format string, or one format string for all columns."""
    if isinstance(fmt, str):
        fmt = {j: fmt for j in range(len(headers))}
    fmt = fmt or {}
    table.clear()
    table.setColumnCount(len(headers))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels(headers)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if isinstance(v, (float, np.floating)):
                s = fmt.get(j, "{:.3g}").format(v) if np.isfinite(v) else "-"
            else:
                s = str(v)
            it = QTableWidgetItem(s)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            if len(s) > 28:
                it.setToolTip(s)                      # full text when the column is narrow
            if isinstance(v, (float, int, np.floating)):
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(i, j, it)
    hh = table.horizontalHeader()
    hh.setSectionResizeMode(QHeaderView.ResizeToContents)
    # stretch the last column only if it holds text; a stretched numeric column pushes its numbers
    # far to the right, away from their labels -> then the first (label) column takes the free space
    last_numeric = bool(rows) and all(isinstance(r[-1], (float, int, np.floating)) for r in rows if len(r))
    hh.setStretchLastSection(not last_numeric)
    if last_numeric and 0 < len(headers) <= 4:
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)          # row numbers are noise in result tables
    table.setWordWrap(False)
    table.resizeColumnsToContents()


def export_csv(parent, headers, rows, default="results.csv"):
    path, _ = QFileDialog.getSaveFileName(parent, "Export CSV", default, "CSV (*.csv)")
    if not path:
        return
    if not path.lower().endswith(".csv"):
        path += ".csv"
    try:
        # utf-8-sig: Excel on Windows then shows °C, ₂, ③ etc. correctly
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
    except OSError as e:                         # e.g. the file is open in Excel (locked)
        QMessageBox.warning(parent, "Export failed", f"Could not write the file:\n{e}\n\n"
                            "If it is open in Excel, close it and try again.")


def note(text):
    lab = QLabel(text)
    lab.setObjectName("note")
    lab.setWordWrap(True)
    return lab


def arm_reset(button, root, after=None, exclude=()):
    """Remember the current values of all spin boxes / combo boxes inside `root`; clicking `button`
    restores them (signals blocked, then `after()` is called once)."""
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox
    snap = []
    for w in root.findChildren(QAbstractSpinBox):
        if w not in exclude and hasattr(w, "value"):
            snap.append((w, "v", w.value()))
    for w in root.findChildren(QComboBox):
        if w not in exclude:
            snap.append((w, "i", w.currentIndex()))

    def restore():
        for w, kind, v in snap:
            w.blockSignals(True)
            if kind == "v":
                w.setValue(v)
            else:
                w.setCurrentIndex(v)
            w.blockSignals(False)
        if after:
            after()
    button.clicked.connect(restore)
    return button
