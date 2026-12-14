"""
User-interface language: English (default) or Simplified Chinese (中文).

How it works
------------
All texts in the code stay in English. When Chinese is selected, `install()` wraps the Qt setters
(setText, setTitle, addItem, header labels, message boxes, ...) so every text is passed through `tr()`
before it is shown; `translate_tree()` translates widgets that were created with text in their
constructor, and `translate_figure()` translates matplotlib titles, labels, legends and annotations
just before a figure is drawn or saved.

`tr()` first looks for the whole text in ZH (exact match). Otherwise it replaces known phrases
(PHRASES, longest first) inside the text, so composed messages such as
"<b>Ore:</b> 1613 kg/tHM (mean Fe 58.4%)" are translated while numbers and units stay unchanged.
Numbers, units, chemical formulas and literature references are never translated.

The chosen language is stored with QSettings and applied when the main window is (re)built.
"""
import re

LANG = "en"
LANGS = {"en": "English", "zh": "中文 (简体)"}


def set_language(lang):
    global LANG
    LANG = lang if lang in LANGS else "en"


# ---------------------------------------------------------------------------------------------
# Exact translations (whole text) and phrases (inside composed texts); filled in zh_texts.py
# ---------------------------------------------------------------------------------------------
from .zh_texts import ZH, PHRASES  # noqa: E402

_PH_SORTED = None
_LETTER = re.compile(r"[A-Za-z]")


def _phrases():
    global _PH_SORTED
    if _PH_SORTED is None:
        merged = {k: v for k, v in ZH.items() if len(k) >= 8 and "\n" not in k and k != v}
        merged.update(PHRASES)            # whole labels (long, matched first) + composed-text phrases
        items = sorted(merged.items(), key=lambda kv: -len(kv[0]))
        out = []
        for en, zh in items:
            pat = re.escape(en)
            if _LETTER.match(en[0]):
                pat = r"(?<![A-Za-z])" + pat
            if _LETTER.match(en[-1]):
                pat = pat + r"(?![A-Za-z])"
            out.append((re.compile(pat), zh))
        _PH_SORTED = out
    return _PH_SORTED


def tr(text):
    """Translate a UI text to the current language (identity for English)."""
    if LANG == "en" or not isinstance(text, str) or not text or not _LETTER.search(text):
        return text
    if text in ZH:
        return ZH[text]
    s = text.strip()
    if s in ZH:
        return text.replace(s, ZH[s])
    out = text
    for pat, zh in _phrases():
        out = pat.sub(lambda _m, z=zh: z, out)
    return out


# ---------------------------------------------------------------------------------------------
# Qt integration
# ---------------------------------------------------------------------------------------------
_installed = False


_qt_translator = None


def apply_qt_translator():
    """Qt's own texts (window menu Restore/Close, Yes/No buttons): Chinese .qm file when LANG == 'zh'."""
    global _qt_translator
    try:
        import os
        import PySide6
        from PySide6.QtCore import QTranslator, QCoreApplication
        app = QCoreApplication.instance()
        if app is None:
            return
        if _qt_translator is not None:
            app.removeTranslator(_qt_translator)
            _qt_translator = None
        if LANG == "zh":
            path = os.path.join(os.path.dirname(PySide6.__file__), "Qt", "translations")
            t = QTranslator(app)
            if t.load("qtbase_zh_CN", path) or t.load("qt_zh_CN", path):
                app.installTranslator(t)
                _qt_translator = t
    except Exception:
        pass


def install():
    """Wrap the Qt text setters so every text shown goes through tr() (only for non-English)."""
    global _installed
    apply_qt_translator()
    if _installed or LANG == "en":
        return
    _installed = True
    from PySide6 import QtWidgets as W
    from PySide6.QtGui import QAction

    def wrap1(cls, name, idx=0):
        orig = getattr(cls, name)

        def f(self, *a, **k):
            a = list(a)
            if len(a) > idx and isinstance(a[idx], str):
                a[idx] = tr(a[idx])
            return orig(self, *a, **k)
        setattr(cls, name, f)

    for cls in (W.QLabel, W.QAbstractButton):
        wrap1(cls, "setText")
    wrap1(W.QGroupBox, "setTitle")
    wrap1(W.QWidget, "setToolTip")
    wrap1(W.QWidget, "setWindowTitle")
    wrap1(QAction, "setText")
    wrap1(W.QStatusBar, "showMessage")
    wrap1(W.QComboBox, "addItem")
    wrap1(W.QTabWidget, "addTab", 1)
    wrap1(W.QTabWidget, "setTabText", 1)
    wrap1(W.QPlainTextEdit, "appendPlainText")
    wrap1(W.QProgressBar, "setFormat")

    orig_items = W.QComboBox.addItems
    W.QComboBox.addItems = lambda self, items: orig_items(self, [tr(x) for x in items])
    orig_hdr = W.QTableWidget.setHorizontalHeaderLabels
    W.QTableWidget.setHorizontalHeaderLabels = lambda self, labels: orig_hdr(self, [tr(x) for x in labels])
    orig_set = W.QTableWidget.setItem

    def set_item(self, r, c, item):
        if item is not None:
            t = item.text()
            if t and not _is_number(t):
                nt = tr(t)
                if nt != t:
                    item.setText(nt)
            tip = item.toolTip()
            if tip:
                item.setToolTip(tr(tip))
        return orig_set(self, r, c, item)
    W.QTableWidget.setItem = set_item
    orig_vh = W.QTableWidget.setVerticalHeaderLabels
    W.QTableWidget.setVerticalHeaderLabels = lambda self, labels: orig_vh(self, [tr(x) for x in labels])

    for name in ("information", "warning", "critical", "question"):
        orig = getattr(W.QMessageBox, name)

        def mb(*a, _o=orig, **k):
            a = list(a)
            for i in (1, 2):
                if len(a) > i and isinstance(a[i], str):
                    a[i] = tr(a[i])
            return _o(*a, **k)
        setattr(W.QMessageBox, name, staticmethod(mb))

    # matplotlib: translate every text right before it is rendered (ticks, legends, labels, annotations)
    from matplotlib.text import Text
    orig_set_text = Text.set_text

    def set_text(self, s):            # also used for tick labels -> layout measures the Chinese text
        return orig_set_text(self, tr(s) if isinstance(s, str) else s)
    Text.set_text = set_text

    orig_save = W.QFileDialog.getSaveFileName

    def save(*a, **k):
        a = list(a)
        if len(a) > 1 and isinstance(a[1], str):
            a[1] = tr(a[1])
        return orig_save(*a, **k)
    W.QFileDialog.getSaveFileName = staticmethod(save)


def _is_number(s):
    try:
        float(s.replace(",", "."))
        return True
    except (ValueError, AttributeError):
        return False


def translate_tree(root):
    """Translate texts of widgets that were created with text in their constructor."""
    if LANG == "en":
        return
    from PySide6 import QtWidgets as W
    widgets = [root] + root.findChildren(W.QWidget)
    for w in widgets:
        if isinstance(w, (W.QLabel, W.QAbstractButton)):
            t = w.text()
            if t and tr(t) != t:
                w.setText(t)        # wrapped setter translates
        if isinstance(w, W.QGroupBox) and w.title():
            w.setTitle(w.title())
        if isinstance(w, W.QComboBox):
            for i in range(w.count()):
                w.setItemText(i, tr(w.itemText(i)))
        if isinstance(w, W.QTabWidget):
            for i in range(w.count()):
                w.setTabText(i, w.tabText(i))
        if isinstance(w, W.QTableWidget):
            for j in range(w.columnCount()):
                h = w.horizontalHeaderItem(j)
                if h is not None:
                    h.setText(tr(h.text()))
        if w.toolTip():
            w.setToolTip(w.toolTip())
        if isinstance(w, W.QMenu):
            for a in w.actions():
                if a.text():
                    a.setText(a.text())
    from PySide6.QtGui import QAction
    for a in root.findChildren(QAction):
        if a.text():
            a.setText(a.text())


def translate_figure(fig):
    """Translate all texts of a matplotlib figure (titles, labels, legends, annotations)."""
    if LANG == "en":
        return
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        if s:
            ns = tr(s)
            if ns != s:
                t.set_text(ns)


# ---------------------------------------------------------------------------------------------
# Settings (persist language and text size)
# ---------------------------------------------------------------------------------------------
def settings():
    from PySide6.QtCore import QSettings
    return QSettings("USTB-Ironmaking", "BF Kinetic Model")


def load_saved_language():
    try:
        set_language(str(settings().value("language", "en")))
    except Exception:
        set_language("en")
    return LANG


def save_language(lang):
    settings().setValue("language", lang)

