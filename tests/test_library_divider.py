"""'My signs': the divider between the sign dictionary above and the edit panel below drags all the way up, until ONE
row of sign cards is left (what is above the list scrolls out of view), at every window size, offscreen.
The divider lives in the signs column only: the Categories card keeps the full page height beside it."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest

from test_ui_theming_library import app, make_dict, pump, win as sign_frames
from lingestra.app.library_tab import CELL, LIST_MIN_H, SPLIT_DEFAULT, SPLIT_KEY, WIDE_MIN, LibraryTab
from lingestra.library import SignLibrary
from lingestra.security.store import SecureStore

WIDE = [(1000, 700), (1360, 860), (900, 600)]
NARROW = [(760, 700), (700, 600)]


@pytest.fixture
def lib(tmp_path):
    lb = SignLibrary(SecureStore(tmp_path / "store", passphrase="test-pass"), data_root=make_dict(tmp_path / "dict"))
    for i, n in enumerate(("Hello", "Thanks", "Please", "Sorry")):
        lb.add_recorded(n, sign_frames(11 + i))
    return lb


def open_tab(lib, size):
    t = LibraryTab(lib, editable=True); t.set_chip("all"); t.resize(*size); t.show(); pump(10)
    t.list.setCurrentRow(0); pump(10)
    return t


def drag(t, dy):
    h = t.split.handle(1); c = h.rect().center()
    QTest.mousePress(h, Qt.LeftButton, Qt.NoModifier, c); app.processEvents()
    QTest.mouseMove(h, c + QPoint(0, dy)); app.processEvents()
    QTest.mouseRelease(h, Qt.LeftButton, Qt.NoModifier, c + QPoint(0, dy)); pump(10)


def rect_in(t, w):
    return QRect(w.mapTo(t, QPoint(0, 0)), w.size())


def list_rows_visible(t):
    """Full rows of cards showing in the list, and whether the list is really inside the scrolled dictionary's view."""
    rows = t.list.viewport().height() // CELL.height()
    vp = t.dict_scroll.viewport()
    y = t.list.mapTo(vp, QPoint(0, 0)).y()
    return rows, y >= 0 and y + LIST_MIN_H <= vp.height()


def check_up_and_down(t, grows=True):
    """Divider all the way up: one full row of cards, in view, the edit panel takes the rest; then back down."""
    top_min = t.split.widget(0).minimumHeight()
    assert t.split.widget(0) is t.dict_scroll and t.split.widget(1) is t.panel
    assert LIST_MIN_H <= top_min <= 220                                          # about one row of cards + its frame
    assert t.list.count() >= 8
    handle = t.split.handle(1).height()
    drag(t, -5000)
    top, bot = t.split.sizes()
    assert top == top_min                                                        # all the way up
    assert bot >= t.split.height() - top_min - handle - 1                        # the panel took everything else
    rows, inside = list_rows_visible(t)
    assert rows == 1 and inside                                                  # exactly one full row, in view
    assert t.list.visualItemRect(t.list.item(0)).bottom() <= t.list.viewport().height()
    assert t.dict_scroll.verticalScrollBar().maximum() > 0                       # what is above the list scrolls instead
    assert t.dict_scroll.horizontalScrollBar().maximum() == 0 and t.page_scroll.horizontalScrollBar().maximum() == 0
    assert t.save_bar.isVisibleTo(t)                                             # the edit panel is whole
    assert t.b_save.mapTo(t.panel, QPoint(0, 0)).y() + t.b_save.height() <= t.panel.height()
    up_list = t.list.height()
    drag(t, 5000)                                                                # back down: the list grows again
    top2, bot2 = t.split.sizes()
    assert bot2 >= t.PANEL_MIN and bot2 < bot and top2 > top
    assert t.list.height() > up_list if grows else t.list.height() >= up_list      # (a very short window: it scrolls instead)
    assert top2 == t.split.height() - handle - bot2
    return top_min


@pytest.mark.parametrize("size", WIDE)
def test_wide_divider_goes_up_to_one_row_and_categories_keep_full_height(lib, size):
    t = open_tab(lib, size)
    try:
        assert t.width() >= WIDE_MIN and t._wide
        card = t.tree_panel
        h0 = card.height()
        r0 = rect_in(t, card)
        assert h0 == t.signs_col.height() and h0 > t.panel.height()              # the whole column height, not the dictionary's
        assert rect_in(t, t.panel).bottom() <= r0.bottom() + 1 and r0.top() <= rect_in(t, t.dict_scroll).top() + 1
        check_up_and_down(t, grows=size[1] >= 700)
        # the Categories card did not change while the divider moved, and the edit panel stays right of it
        assert card.height() == h0 and rect_in(t, card) == r0
        for state in ("up", "down"):
            drag(t, -5000 if state == "up" else 5000)
            assert card.height() == h0 and rect_in(t, card) == r0
            pr = rect_in(t, t.panel)
            assert pr.left() > r0.right() and not pr.intersects(r0)
            assert not rect_in(t, t.dict_scroll).intersects(r0)
            assert t.tree.isVisibleTo(t) and t.tree.height() > 0
    finally:
        t.close()


@pytest.mark.parametrize("size", NARROW)
def test_narrow_divider_goes_up_to_one_row(lib, size):
    t = open_tab(lib, size)
    try:
        assert t.width() < WIDE_MIN and not t._wide
        check_up_and_down(t, grows=size[1] >= 700)
        assert not rect_in(t, t.panel).intersects(rect_in(t, t.tree_fold))        # the folded header stays above the divider
        assert rect_in(t, t.tree_panel).bottom() < rect_in(t, t.split.handle(1)).top()
    finally:
        t.close()


@pytest.mark.parametrize("size", WIDE + NARROW)
def test_squeezing_a_drag_in_steps_never_blocks(lib, size):
    t = open_tab(lib, size)
    try:
        last = t.split.sizes()[0]
        for _ in range(12):                                                      # many small drags up: always moves or is at the limit
            drag(t, -60)
            top = t.split.sizes()[0]
            assert top <= last and (top < last or top == t.split.widget(0).minimumHeight())
            assert list_rows_visible(t)[1]
            last = top
        assert last == t.split.widget(0).minimumHeight()
    finally:
        t.close()


def test_ratio_is_saved_and_double_click_resets(lib):
    t = open_tab(lib, (1000, 700))
    try:
        assert abs(t.split.ratio - SPLIT_DEFAULT) < 0.03 or t.split.ratio == SPLIT_DEFAULT
        drag(t, -5000)
        top, bot = t.split.sizes()
        assert t.split.ratio == pytest.approx(top / (top + bot), abs=0.001) and t.split.ratio < SPLIT_DEFAULT
        assert lib.store.load_settings()[SPLIT_KEY] == pytest.approx(t.split.ratio, abs=0.001)
        r = t.split.ratio
        t2 = open_tab(lib, (1000, 700))                                         # a new tab: the saved position comes back
        try:
            a, b = t2.split.sizes()
            assert t2.split.ratio == pytest.approx(r, abs=0.001) and abs(a / (a + b) - r) < 0.03
        finally:
            t2.close()
        h = t.split.handle(1)
        QTest.mouseDClick(h, Qt.LeftButton, Qt.NoModifier, h.rect().center()); pump(10)
        a, b = t.split.sizes()
        assert t.split.ratio == SPLIT_DEFAULT and abs(a / (a + b) - SPLIT_DEFAULT) < 0.03
        assert lib.store.load_settings()[SPLIT_KEY] == pytest.approx(SPLIT_DEFAULT, abs=0.001)
    finally:
        t.close()


def test_dictionary_above_the_list_still_scrolls_to_its_top(lib):
    t = open_tab(lib, (1000, 700))
    try:
        drag(t, -5000)
        sb = t.dict_scroll.verticalScrollBar()
        assert sb.maximum() > 0
        sb.setValue(0); pump()
        assert t.b_new_sign.mapTo(t.dict_scroll.viewport(), QPoint(0, 0)).y() >= 0   # the toolbar can be scrolled to
        sb.setValue(sb.maximum()); pump()                                            # ...and back down to the list
        assert list_rows_visible(t)[1]
    finally:
        t.close()
