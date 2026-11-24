"""Window layout (UI overhaul, layout task 3): draggable / floatable Camera + Panels docks, the collapsible sidebar,
the library divider, saved layout (QSettings 'ui/' keys, defensive restore), Reset layout, minimum sizes. Offscreen.
QSettings is isolated by tests/conftest.py; every test here starts and ends with no saved layout."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth
from PySide6.QtCore import QByteArray, QEvent, QPoint, QRect, QSettings, QSize, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QLabel, QPushButton

from lingestra.app import layout_state as ls
from lingestra.app import library_tab as lt_mod
from lingestra.app import main_window as mw
from lingestra.app import theme
from lingestra.app.library_tab import LibraryTab
from lingestra.app.main_window import Config, MainWindow
from lingestra.library import SignLibrary
from lingestra.security.store import SecureStore

app = QApplication.instance() or QApplication([])
MODES = ("light", "dark")


def pump(ms=60):
    end = time.time() + ms / 1000
    while time.time() < end:
        app.processEvents()
    app.processEvents()


def _dispose(w):
    w.close(); w.deleteLater()
    app.processEvents(); QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()


def make(tmp_path, size=(1360, 860), name="store"):
    w = MainWindow(Config(store_dir=str(tmp_path / name)), worker_factory=lambda *a, **k: None)
    w.resize(*size); w.show(); pump(80)
    return w


@pytest.fixture(autouse=True)
def clean_layout():
    ls.clear()
    yield
    ls.clear()


@pytest.fixture
def win(tmp_path):
    w = make(tmp_path)
    yield w
    _dispose(w)


@pytest.fixture
def window_saved(monkeypatch):
    """The window rectangle is only remembered on real screens; these tests exercise it on the offscreen platform."""
    monkeypatch.setattr(ls, "RESTORE_WINDOW_OFFSCREEN", True)


def frame(color=(30, 200, 40)):
    f = np.zeros((480, 640, 3), np.uint8); f[:] = color
    return f


def shows_frame(win, bgr=(30, 200, 40)):
    """Feed a camera frame and check the camera view really painted it (centre pixel = the frame's colour)."""
    win.on_preview(frame(bgr), None); pump(40)
    pm = win.camera.pixmap()
    if pm is None or pm.isNull():
        return False
    img = pm.toImage(); c = img.pixelColor(img.width() // 2, img.height() // 2)
    return abs(c.red() - bgr[2]) < 6 and abs(c.green() - bgr[1]) < 6 and abs(c.blue() - bgr[0]) < 6


def widths(win):
    ws = win.workspace
    return ws.cam_dock.width(), ws.panels_dock.width()


def drag_divider(win, cam_w):
    ws = win.workspace
    total = sum(widths(win))
    ws.resizeDocks([ws.cam_dock, ws.panels_dock], [cam_w, total - cam_w], Qt.Horizontal); pump(60)


def set_mode(mode):
    theme.manager.set_mode(mode, persist=False); pump(20)


# ------------------------------------------------------------------ the docks
def test_default_layout_is_camera_left_panels_right_at_five_to_four(win):
    ws = win.workspace
    assert ws.is_default() and ws.cam_dock.x() < ws.panels_dock.x()
    cw, pw = widths(win)
    assert 1.1 < cw / pw < 1.45, (cw, pw)
    assert win.stage.isVisibleTo(win) and win.panels.isVisibleTo(win) and win.panels.parent() is not None


@pytest.mark.parametrize("which", ["cam_dock", "panels_dock"])
def test_docks_move_and_float_but_cannot_be_closed(win, which):
    d = getattr(win.workspace, which)
    f = d.features()
    assert f & QDockWidget.DockWidgetMovable and f & QDockWidget.DockWidgetFloatable and not f & QDockWidget.DockWidgetClosable
    assert d.titleBarWidget() is not None and d.titleBarWidget().height() <= 26            # slim title bar
    assert d.titleBarWidget().button.toolTip()


def test_dock_titles_follow_the_section(win):
    assert win.workspace.cam_dock.windowTitle() == "Camera" and win.workspace.panels_dock.windowTitle() == "Talk"
    win.show_section("signs"); assert win.workspace.panels_dock.windowTitle() == "My signs"
    win.show_section("teach"); assert win.workspace.panels_dock.windowTitle() == "Teach a sign"


@pytest.mark.parametrize("mode", MODES)
def test_dragging_the_divider_changes_widths_and_survives_a_restart(tmp_path, mode):
    set_mode(mode)
    w = make(tmp_path)
    try:
        before = widths(w)
        drag_divider(w, 540)
        cw, pw = widths(w)
        assert abs(cw - 540) <= 4 and cw < before[0] - 40 and pw > before[1] + 40
        _dispose(w)
        w = make(tmp_path)
        cw2, pw2 = widths(w)
        assert abs(cw2 - cw) <= 6 and abs(pw2 - pw) <= 6, ((cw, pw), (cw2, pw2))
    finally:
        _dispose(w)


def test_panels_can_be_dragged_to_the_other_side_and_that_is_remembered(tmp_path):
    w = make(tmp_path)
    try:
        ws = w.workspace
        ws.removeDockWidget(ws.cam_dock); ws.addDockWidget(Qt.RightDockWidgetArea, ws.cam_dock); ws.cam_dock.show(); pump(80)
        assert ws.cam_dock.x() > ws.panels_dock.x() and not ws.is_default()
        _dispose(w)
        w = make(tmp_path)
        assert w.workspace.cam_dock.x() > w.workspace.panels_dock.x()
    finally:
        _dispose(w)


def test_docks_can_be_stacked_and_tabbed(win):
    ws = win.workspace
    ws.splitDockWidget(ws.cam_dock, ws.panels_dock, Qt.Vertical); pump(60)
    assert ws.panels_dock.y() > ws.cam_dock.y() and abs(ws.panels_dock.x() - ws.cam_dock.x()) < 6
    ws.tabifyDockWidget(ws.cam_dock, ws.panels_dock); pump(60)
    assert ws.panels_dock in ws.tabifiedDockWidgets(ws.cam_dock)


@pytest.mark.parametrize("mode", MODES)
def test_floating_and_redocking_the_camera_keeps_frames_flowing(win, mode):
    set_mode(mode)
    ws = win.workspace
    assert shows_frame(win, (30, 200, 40))
    ws.cam_dock.float_out(); pump(80)
    assert ws.cam_dock.isFloating() and ws.cam_dock.windowFlags() & Qt.WindowStaysOnTopHint
    assert shows_frame(win, (200, 30, 40)) and win.stage.camera_visible
    win.stage.canvas  # still the same stage widget
    assert win.stage.window() is ws.cam_dock
    ws.cam_dock.toggle_float(); pump(80)
    assert not ws.cam_dock.isFloating() and win.stage.window() is win
    assert shows_frame(win, (40, 30, 200))
    assert ws.is_default() or ws.cam_dock in ws.docks


SMALL = QSize(260, 200)


@pytest.mark.parametrize("mode", MODES)
def test_the_floating_camera_shrinks_to_a_small_always_on_top_window_and_still_paints(win, mode):
    set_mode(mode)
    ws, st = win.workspace, win.stage
    big_badge = win.stage.mirror_btn.sizeHint().width()
    ws.cam_dock.float_out(); pump(80)
    ws.cam_dock.resize(SMALL); pump(120)
    d = ws.cam_dock
    assert d.isFloating() and d.windowFlags() & Qt.WindowStaysOnTopHint
    assert d.width() <= SMALL.width() + 12 and d.height() <= SMALL.height() + 12, d.size()      # the minimum allows this
    assert win.camera.width() >= 240 and win.camera.height() >= 150, win.camera.size()
    assert shows_frame(win, (30, 200, 40))
    # the Mirror badge is still whole and readable: inside the picture, with a smaller font
    badge = st.mirror_btn
    assert badge.isVisible() and badge._compact and badge.sizeHint().width() < big_badge
    assert badge.text() in ("Mirror: On", "Mirror: Off")
    assert st.camera_page.rect().contains(badge.mapTo(st.camera_page, badge.rect().topLeft()))
    assert st.camera_page.rect().contains(badge.mapTo(st.camera_page, badge.rect().bottomRight()))
    # the capture overlay scales down with the picture and stays inside it, text still >= 11 px
    for big, sub, compact in (("3", "Get ready...", False), ("Sign now", "Raise your hands and sign", True),
                              ("Oops", "That did not work. Please try again.", False)):
        st.set_overlay(big, sub, "warning", retry=(big == "Oops"), compact=compact); pump(60)
        ov = st.overlay
        assert ov.isVisible() and not badge.isVisible()          # the badge steps aside for the card on a small camera
        r = ov.geometry()
        assert st.camera_page.rect().adjusted(-1, -1, 1, 1).contains(r), (big, r, st.camera_page.rect())
        assert st._ov_scale < 1.0
        assert int(st.ov_sub.styleSheet().split("font-size:")[1].split("px")[0]) >= 11
    st.go_live(); pump(40)
    assert badge.isVisible()
    ws.cam_dock.toggle_float(); pump(80)
    assert not ws.cam_dock.isFloating() and shows_frame(win, (40, 30, 200))


def test_a_camera_floated_small_does_not_come_back_docked_as_a_sliver(win):
    ws = win.workspace
    for _ in range(3):                                          # the second round used to leave a 260 px sliver behind
        ws.cam_dock.float_out(); pump(80); ws.cam_dock.resize(SMALL); pump(120)
        ws.cam_dock.toggle_float(); pump(500)
        total = ws.width()
        assert not ws.cam_dock.isFloating() and ws.cam_dock.x() < ws.panels_dock.x()
        assert ws.cam_dock.width() >= total / 3 and ws.panels_dock.width() >= total / 3, widths(win)
        assert shows_frame(win, (40, 200, 40))


@pytest.mark.parametrize("mode", MODES)
def test_the_overlay_and_badge_are_full_size_again_on_a_big_camera(win, mode):
    set_mode(mode)
    st = win.stage
    st.set_overlay("3", "Get ready...", "warning"); pump(60)
    assert st._ov_scale == 1.0 and not st.mirror_btn._compact
    assert "110px" in st.ov_big.styleSheet() and "26px" in st.ov_sub.styleSheet()
    assert win.camera.minimumSize() == QSize(240, 180)          # the 4:3 floor, not the old 480 x 360
    st.go_live()


def test_title_bar_button_floats_and_docks_again(win):
    d = win.workspace.cam_dock
    d.titleBarWidget().button.click(); pump(60)
    assert d.isFloating()
    d.titleBarWidget().button.click(); pump(60)
    assert not d.isFloating()


def test_a_floated_camera_is_remembered(tmp_path):
    w = make(tmp_path)
    try:
        w.workspace.cam_dock.float_out(); pump(80)
        _dispose(w)
        w = make(tmp_path)
        assert w.workspace.cam_dock.isFloating()
        assert shows_frame(w)
    finally:
        _dispose(w)


# ------------------------------------------------------------------ reset layout
def test_reset_layout_restores_every_default_at_once(tmp_path):
    w = make(tmp_path)
    try:
        ws = w.workspace
        d0 = widths(w)
        drag_divider(w, 760)
        ws.cam_dock.float_out(); pump(60)
        w.set_sidebar_collapsed(True, animate=False)
        w.lib_tab.set_tree_width(400)
        w.reset_layout(); pump(80)
        assert ws.is_default() and not ws.cam_dock.isFloating()
        cw, pw = widths(w)
        assert abs(cw - d0[0]) <= 8 and abs(pw - d0[1]) <= 8, ((cw, pw), d0)
        assert not w.sidebar_collapsed and w.sidebar.width() == mw.SIDEBAR_W
        assert w.lib_tab._tree_w == lt_mod.TREE_W
        assert QSettings("Lingestra", "Lingestra").value(ls.K_WORKSPACE) is None          # nothing saved any more
        assert shows_frame(w)
    finally:
        _dispose(w)


@pytest.mark.parametrize("mode", MODES)
def test_settings_has_a_reset_layout_button_that_works(win, mode):
    set_mode(mode)
    b = win.reset_layout_btn
    assert isinstance(b, QPushButton) and b.text() == "Reset layout"
    helper = [l.text() for l in win.appearance_card.findChildren(QLabel)]
    assert "Puts the camera, panels and sidebar back where they started." in helper
    win.show_section("settings"); pump(40)
    assert b.isVisibleTo(win) and b.parent() is not None and win.appearance_card.isAncestorOf(b)
    win.set_sidebar_collapsed(True, animate=False); drag_divider(win, 760)
    b.click(); pump(80)
    assert win.sidebar.width() == mw.SIDEBAR_W and win.workspace.is_default()


# ------------------------------------------------------------------ defensive restore
def _store(key, value, version=ls.VERSION):
    s = QSettings("Lingestra", "Lingestra")
    s.setValue(ls.K_VERSION, version); s.setValue(key, value); s.sync()


BAD = [
    pytest.param(ls.K_WORKSPACE, QByteArray(b"definitely not a saved state"), ls.VERSION, id="corrupt-workspace"),
    pytest.param(ls.K_WORKSPACE, "just a string", ls.VERSION, id="wrong-type-workspace"),
    pytest.param(ls.K_WORKSPACE, QByteArray(), ls.VERSION, id="empty-workspace"),
    pytest.param(ls.K_SIDEBAR, "banana", ls.VERSION, id="bad-sidebar"),
    pytest.param(ls.K_TREE_W, "wide", ls.VERSION, id="bad-tree-width"),
    pytest.param(ls.K_TREE_W, 5, ls.VERSION, id="tiny-tree-width"),
    pytest.param(ls.K_WINDOW, "1,2,three", ls.VERSION, id="corrupt-window"),
    pytest.param(ls.K_WINDOW, "99999,99999,20,20,0", ls.VERSION, id="silly-window"),
    pytest.param(ls.K_SIDEBAR, 1, ls.VERSION + 7, id="old-or-future-version"),
]


@pytest.mark.parametrize("key,value,version", BAD)
def test_corrupt_or_old_saved_data_is_ignored_safely(tmp_path, window_saved, key, value, version):
    _store(key, value, version)
    w = make(tmp_path)
    try:
        assert w.workspace.is_default() and shows_frame(w)
        assert not w.sidebar_collapsed and w.sidebar.width() == mw.SIDEBAR_W
        assert w.minimumSize() == QSize(*mw.MIN_SIZE) and w.width() >= mw.MIN_SIZE[0]
        w.show_section("signs"); pump(40)
        assert w.lib_tab._tree_w in range(lt_mod.TREE_MIN, lt_mod.TREE_MAX + 1)
    finally:
        _dispose(w)


def test_an_old_version_is_replaced_by_the_next_save(tmp_path):
    _store(ls.K_SIDEBAR, 1, ls.VERSION + 3)
    assert ls.read_bool(ls.K_SIDEBAR, False) is False and ls.read(ls.K_SIDEBAR) is None
    ls.write(ls.K_TREE_W, 333)
    assert ls.read_int(ls.K_TREE_W, 0, 0, 999) == 333 and ls.read(ls.K_SIDEBAR) is None


def test_a_window_saved_off_screen_comes_back_on_screen(tmp_path, window_saved):
    _store(ls.K_WINDOW, "99999,88888,1200,700,0")
    w = make(tmp_path, size=(1360, 860))
    try:
        screens = [s.availableGeometry() for s in QApplication.screens()]
        r = w.geometry()
        assert any(s.intersected(r).width() >= 120 and s.intersected(r).height() >= 120 for s in screens), (r, screens)
    finally:
        _dispose(w)


def test_fit_rect_clamps_to_the_screens():
    screens = [QRect(0, 0, 1920, 1080)]
    assert ls.fit_rect(QRect(100, 80, 1000, 700), screens) == QRect(100, 80, 1000, 700)            # fine as it is
    r = ls.fit_rect(QRect(5000, 4000, 1000, 700), screens)                                          # nowhere on a screen
    assert screens[0].contains(r) and r.size() == QSize(1000, 700)
    r = ls.fit_rect(QRect(-600, 50, 1000, 700), screens)                                            # half off the left edge
    assert r.left() == 0 and r.size() == QSize(1000, 700)
    r = ls.fit_rect(QRect(0, 0, 4000, 3000), screens, QSize(900, 600))                              # bigger than the screen
    assert r.size() == QSize(1920, 1080)
    r = ls.fit_rect(QRect(0, 0, 400, 300), screens, QSize(900, 600))                                # smaller than the minimum
    assert r.size() == QSize(900, 600)
    two = [QRect(0, 0, 1920, 1080), QRect(1920, 0, 1280, 1024)]
    assert ls.fit_rect(QRect(2100, 100, 1000, 700), two) == QRect(2100, 100, 1000, 700)             # second monitor is fine
    assert ls.fit_rect(QRect(2100, 100, 1000, 700), []) == QRect(2100, 100, 1000, 700)              # no screen info: unchanged


def test_window_rectangle_is_remembered(tmp_path, window_saved, monkeypatch):
    monkeypatch.setattr(ls, "_screens", lambda: [QRect(0, 0, 3000, 2000)])           # (the offscreen screen is only 800 px)
    w = make(tmp_path, size=(1100, 700))
    try:
        w.move(40, 30); pump(40)
        _dispose(w)
        w = MainWindow(Config(store_dir=str(tmp_path / "store")), worker_factory=lambda *a, **k: None)   # (not resized by make())
        w.show(); pump(60)
        assert (w.width(), w.height()) == (1100, 700)
    finally:
        _dispose(w)


def test_layout_helpers_never_raise_on_a_broken_store(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no settings")
    monkeypatch.setattr(ls, "_qs", boom)
    assert ls.read("ui/x", 5) == 5 and ls.read_int("ui/x", 7, 0, 9) == 7 and ls.read_bool("ui/x", True) is True
    ls.write("ui/x", 1); ls.clear()


# ------------------------------------------------------------------ sidebar
@pytest.mark.parametrize("mode", MODES)
def test_sidebar_collapses_to_a_64px_icon_rail_and_back(win, mode):
    set_mode(mode)
    assert win.sidebar.width() == 196 and win.sb_title.isVisibleTo(win) and not win.nav["talk"].toolTip()
    win.set_sidebar_collapsed(True, animate=False); pump(40)
    assert win.sidebar.width() == 64 and win.sidebar_collapsed
    assert not win.sb_title.isVisibleTo(win) and not win.sb_sub.isVisibleTo(win)
    for key, _ic, text in mw.SECTIONS:
        assert win.nav[key].toolTip() == text and win.nav[key].width() == 64
    assert win.help_btn.toolTip() == "How it works" and win.sb_toggle.toolTip()
    win.nav["signs"].click(); pump(40)
    assert win.section == "signs" and win.nav["signs"].isChecked()                          # still works as navigation
    win.set_sidebar_collapsed(False, animate=False); pump(40)
    assert win.sidebar.width() == 196 and win.sb_title.isVisibleTo(win) and not win.nav["talk"].toolTip()


def test_ctrl_b_toggles_the_sidebar_softly(win):
    QTest.keyClick(win, Qt.Key_B, Qt.ControlModifier); pump(400)
    assert win.sidebar.width() == 64 and win.sidebar_collapsed
    QTest.keyClick(win, Qt.Key_B, Qt.ControlModifier); pump(400)
    assert win.sidebar.width() == 196 and not win.sidebar_collapsed


def test_the_sidebar_animation_is_short_and_ends_exactly(win):
    assert mw.ANIM_MS <= 150
    t0 = time.time(); win.toggle_sidebar()
    while win.sidebar.width() != 64 and time.time() - t0 < 1:
        app.processEvents()
    assert win.sidebar.width() == 64 and time.time() - t0 < 0.5


def test_the_toggle_button_collapses_and_expands(win):
    win.sb_toggle.click(); pump(400); assert win.sidebar.width() == 64
    win.sb_toggle.click(); pump(400); assert win.sidebar.width() == 196


def test_sidebar_choice_is_remembered(tmp_path):
    w = make(tmp_path)
    try:
        w.set_sidebar_collapsed(True, animate=False)
        _dispose(w)
        w = make(tmp_path)
        assert w.sidebar.width() == 64 and w.sidebar_collapsed and w.nav["teach"].toolTip() == "Teach a sign"
        w.set_sidebar_collapsed(False, animate=False)
        _dispose(w)
        w = make(tmp_path)
        assert w.sidebar.width() == 196
    finally:
        _dispose(w)


def test_a_narrow_window_shows_the_rail_without_changing_the_saved_choice(tmp_path):
    w = make(tmp_path, size=(1000, 700))
    try:
        assert w.sidebar.width() == 64 and not w._sidebar_user
        w.resize(1500, 860); pump(80)
        assert w.sidebar.width() == 196
    finally:
        _dispose(w)


def test_no_sidebar_button_shows_a_focus_ring_at_start(win):
    assert not any(b.hasFocus() for b in (*win.nav.values(), win.help_btn, win.sb_toggle))
    fw = win.focusWidget()
    assert fw is None or fw is win.centralWidget()


# ------------------------------------------------------------------ library divider
@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "dict"; (root / "landmarks").mkdir(parents=True)
    man = []
    for k, (nm, cat) in enumerate((("Mother", "Family"), ("Father", "Family"), ("Red", "Colors"), ("Blue", "Colors"))):
        man.append(dict(id=str(100 + k), category=cat, label=nm, variant=1))
        np.save(root / "landmarks" / f"{100 + k}.npy",
                synth.sign_frames(synth.SIGNS["alpha"], noise=0.004, rng=np.random.default_rng(k)).astype(np.float32))
    (root / "manifest.json").write_text(json.dumps(man))
    return SignLibrary(SecureStore(tmp_path / "store", passphrase="test-pass"), data_root=root)


def _drop(t):
    t.close(); t.deleteLater(); app.processEvents(); QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def tab(lib, width=1100):
    t = LibraryTab(lib, editable=True); t.resize(width, 900); t.show(); pump(80)
    return t


def test_library_has_a_draggable_divider_when_wide_and_folds_when_narrow(lib):
    t = tab(lib, 1100)
    try:
        assert t.tree_split.isVisibleTo(t) and t.tree_panel.parent() is t.tree_split and t.signs_col.parent() is t.tree_split
        assert not t.tree_split.childrenCollapsible() and isinstance(t.tree_split.handle(1), ls.DotHandle)
        assert abs(t.tree_panel.width() - lt_mod.TREE_W) <= 4
        t.resize(480, 900); pump(80)
        assert not t.tree_split.isVisibleTo(t) and t.tree_fold.toggle.isVisibleTo(t)
        assert t.tree_panel.parent() is not t.tree_split and t.tree_panel.maximumWidth() > 1000
        t.resize(1100, 900); pump(80)
        assert t.tree_split.isVisibleTo(t) and t.tree_panel.maximumWidth() == lt_mod.TREE_MAX
    finally:
        _drop(t)


def test_library_divider_width_persists_and_is_clamped(lib):
    t = tab(lib)
    try:
        t.tree_split.setSizes([380, 700]); pump(80)
        assert abs(t.tree_width() - 380) <= 3
        t._tree_save.flush()
        assert ls.read_int(ls.K_TREE_W, 0, 0, 2000) == t.tree_width()
        t.tree_split.setSizes([10, 1000]); pump(40)
        assert t.tree_panel.width() >= max(lt_mod.TREE_MIN, t.tree_panel.minimumSizeHint().width())      # cannot be squashed
        t.tree_split.setSizes([900, 100]); pump(40)
        assert t.tree_panel.width() <= lt_mod.TREE_MAX
    finally:
        _drop(t)
    t2 = tab(lib)
    try:
        assert abs(t2.tree_width() - ls.read_int(ls.K_TREE_W, 0, 0, 2000)) <= 3 and t2.tree_width() != lt_mod.TREE_W
    finally:
        _drop(t2)


def test_library_divider_double_click_resets(lib):
    t = tab(lib)
    try:
        t.set_tree_width(420); pump(60); assert abs(t.tree_width() - 420) <= 3
        t.tree_split.reset_requested.emit(); pump(60)
        assert abs(t.tree_width() - lt_mod.TREE_W) <= 3 and ls.read_int(ls.K_TREE_W, 0, 0, 2000) == lt_mod.TREE_W
        t.set_tree_width(420); pump(60)
        t.reset_layout(); pump(60)
        assert abs(t.tree_width() - lt_mod.TREE_W) <= 3 and abs(t.split.ratio - lt_mod.SPLIT_DEFAULT) < 0.01
    finally:
        _drop(t)


def test_library_divider_inside_the_main_window_is_saved_on_close(tmp_path):
    w = make(tmp_path)
    try:
        w.workspace.cam_dock.float_out(); pump(80)             # the panels have the whole width: the divider shows
        w.show_section("signs"); pump(120)
        lt = w.lib_tab
        assert lt.tree_split.isVisibleTo(lt), lt.width()
        lt.tree_split.setSizes([400, max(lt.tree_split.width() - 400, 100)]); pump(60)
        _dispose(w); w = None
        assert ls.read_int(ls.K_TREE_W, 0, 0, 2000) in range(396, 405)
    finally:
        if w is not None:
            _dispose(w)


# ------------------------------------------------------------------ minimum size / no clipping
def _clipped(win):
    """Visible labels and buttons that stick out of the window sideways."""
    bad = []
    for cls in (QLabel, QPushButton):
        for w in win.findChildren(cls):
            if not w.isVisibleTo(win) or not w.isVisible() or w.width() < 2 or not w.text():
                continue
            dock = w.parent()
            while dock is not None and not isinstance(dock, QDockWidget):
                dock = dock.parent()
            if dock is not None and not dock.isFloating() and not win.workspace.rect().intersects(dock.geometry()):
                continue                                           # the hidden tab of a tabbed dock (Qt parks it off screen)
            tl = w.mapTo(win, QPoint(0, 0)); r = tl.x() + w.width()
            if tl.x() < -1 or r > win.width() + 1:
                bad.append((cls.__name__, w.text()[:30], tl.x(), r))
    return bad


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [(900, 600), (1360, 860)])
@pytest.mark.parametrize("section", ["talk", "signs", "teach", "settings"])
def test_nothing_is_clipped_sideways_from_900x600_up(tmp_path, mode, size, section):
    set_mode(mode)
    w = make(tmp_path, size=size)
    try:
        assert w.width() >= size[0] - 1 and w.height() >= size[1] - 1
        w.show_section(section); pump(120)
        assert _clipped(w) == []
    finally:
        _dispose(w)


def test_minimum_window_size_is_900x600(win):
    assert (win.minimumWidth(), win.minimumHeight()) == (900, 600)
    win.resize(300, 300); pump(60)
    assert win.width() >= 900 and win.height() >= 600


def test_docks_become_tabs_when_there_is_no_room_and_split_again(tmp_path):
    w = make(tmp_path, size=(900, 600))
    try:
        ws = w.workspace
        assert ws.tabifiedDockWidgets(ws.cam_dock) and w.sidebar.width() == 64
        assert shows_frame(w)
        w.resize(1400, 860); pump(150)
        assert not ws.tabifiedDockWidgets(ws.cam_dock) and ws.is_default() and w.sidebar.width() == 196
    finally:
        _dispose(w)


def test_the_automatic_tabs_are_not_saved_as_the_users_arrangement(tmp_path):
    w = make(tmp_path, size=(900, 600))
    try:
        _dispose(w)
        w = make(tmp_path, size=(1400, 860))
        assert w.workspace.is_default() and not w.workspace.tabifiedDockWidgets(w.workspace.cam_dock)
    finally:
        _dispose(w)


# ------------------------------------------------------------------ theme
def _px(widget, x, y):
    return QColor(widget.grab().toImage().pixel(x, y)).name()


def test_dock_title_bars_follow_the_theme_live(win):
    bar = win.workspace.cam_dock.titleBarWidget()
    seen = {}
    for mode in MODES:
        set_mode(mode)
        seen[mode] = _px(bar, bar.width() // 2, 4)
        assert seen[mode] == theme.c("surface_alt"), (mode, seen[mode])
    assert seen["light"] != seen["dark"]


def test_splitter_handles_follow_the_theme_live(lib):
    t = tab(lib)
    try:
        h = t.tree_split.handle(1)
        got = {}
        for mode in MODES:
            set_mode(mode)
            img = h.grab().toImage()
            got[mode] = QColor(img.pixel(img.width() // 2, img.height() // 2)).name()
        assert got["light"] != got["dark"]
        set_mode("dark")
        assert got["dark"] == theme.c("handle")
    finally:
        set_mode("light"); _drop(t)


def test_handles_show_grip_dots_only_on_hover(lib):
    t = tab(lib)
    try:
        h = t.tree_split.handle(1)
        rest = h.grab().toImage()
        h._hover = True; h.update()
        hov = h.grab().toImage()
        h._hover = False
        assert rest != hov
    finally:
        _drop(t)
