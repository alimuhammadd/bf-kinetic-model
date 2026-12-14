"""GUI smoke tests (offscreen) and translation coverage."""
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PySide6 = pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from bfkin import reproduction as RP  # noqa: E402
from bfkin.gui import i18n, texts  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication(sys.argv)
    from bfkin.gui.widgets import apply_light_theme
    apply_light_theme(a)
    return a


def test_main_window_builds(app):
    from bfkin.gui.app import MainWindow
    w = MainWindow()
    w.show()
    app.processEvents()
    tabs = w.centralWidget()
    assert tabs.count() == 6
    model = tabs.widget(0)
    for i in range(model.stage.count()):          # every stage loads its paper conditions
        model.stage.setCurrentIndex(i)
        app.processEvents()
    assert model.mode.currentIndex() == 1         # 1970b -> productivity mode
    t2 = tabs.widget(3)                           # 2D tab: stored standard case is drawn
    assert t2.d is not None
    for i in range(t2.field.count()):
        t2.field.setCurrentIndex(i)
        app.processEvents()
    t2.view.setCurrentIndex(1)                   # layer-resolved gas flow
    app.processEvents()
    ai = tabs.widget(4)                           # AI surrogate predicts at once
    if ai.model is not None:
        ai.sp[0].setValue(30.0)
        app.processEvents()
    w.close()


@pytest.mark.parametrize("key", [k for k, _ in RP.ITEMS if not k.startswith("#") and not k.startswith("m67")])
def test_stored_reproduction_items_draw(app, key):
    if RP.needs_run(key):
        pytest.skip("no stored result")
    from bfkin.gui.widgets import PlotCanvas
    p = PlotCanvas()
    txt, hdr, rows = RP.draw_item(p, key)
    assert txt and hdr and len(rows) > 0


def test_chinese_texts_complete():
    from bfkin.gui.zh_texts import ZH
    for t in list(texts.STAGE_TEXT.values()) + texts.MODES + [texts.ABOUT, texts.STUDY_NOTE, texts.NOTE_2D, texts.NOTE_AI]:
        assert t in ZH, t[:60]
    for _, title in RP.ITEMS:
        assert title in ZH, title
    i18n.set_language("zh")
    try:
        assert i18n.tr("Run model") == "运行模型"
        assert "产量" in i18n.tr("Production rate W_p (t/h)")
    finally:
        i18n.set_language("en")
