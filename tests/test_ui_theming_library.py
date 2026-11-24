"""'My signs' tab (library tab, recordings panel, category picker) in the light AND dark theme, offscreen:
no hard-coded colours, live restyling, token-driven custom painting, text contrast, responsive layout."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth
from PySide6.QtCore import QModelIndex, QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyleOptionViewItem

from lingestra.app import category_picker as cp
from lingestra.app import library_tab as lt_mod
from lingestra.app import theme
from lingestra.app.library_tab import (CARD_PAD, CELL, ROLE_FLAGS, GripHandle, GroupSwitchDialog, LibraryTab, SignDelegate,
                                       THUMB, wrap_two_lines)
from lingestra.app.recordings_panel import RecordingsPanel
from lingestra.library import SignLibrary
from lingestra.security.store import SecureStore

app = QApplication.instance() or QApplication([])
theme.install(app)
NAMES = ["Mother", "Father", "Brother", "Sister", "Red", "Blue"]
LONG = "Insurance Against Other People's Property Damage"


def pump(n=6):
    for _ in range(n):
        app.processEvents()


def wait_until(cond, timeout=5.0, step=10):
    """Pump the event loop in short real-time steps until cond() holds (or the timeout passes); returns cond()."""
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            return bool(cond())
        QTest.qWait(step)
    return True


def thumbnails_settled(tab):
    """Every timer that draws thumbnails has run dry and at least one thumbnail exists."""
    return bool(tab._cache) and not tab.pending_thumbnails() and not tab._vis.isActive() and not tab._fill.isActive()


def win(seed, name="alpha"):
    return synth.sign_frames(synth.SIGNS[name], noise=0.004, rng=np.random.default_rng(seed)).astype(np.float32)


def make_dict(root, n=6):
    (root / "landmarks").mkdir(parents=True)
    man = []
    for k in range(n):
        man.append(dict(id=str(100 + k), category=("Family", "Colors")[k % 2], label=NAMES[k], variant=1))
        np.save(root / "landmarks" / f"{100 + k}.npy", win(k, ("alpha", "beta", "gamma")[k % 3]))
    (root / "manifest.json").write_text(json.dumps(man))
    return root


@pytest.fixture
def lib(tmp_path):
    lb = SignLibrary(SecureStore(tmp_path / "store", passphrase="test-pass"), data_root=make_dict(tmp_path / "dict"))
    lb.add_recorded("Hello", win(11)); lb.add_recorded("Thanks", win(12)); lb.add_recorded(LONG, win(13))
    return lb


@pytest.fixture
def mode():
    """mode('dark') switches the theme for the test; the previous one is restored afterwards."""
    before = theme.manager.mode

    def go(m):
        theme.manager.set_mode(m, persist=False); pump()
    yield go
    theme.manager.set_mode(before, persist=False); pump()


@pytest.fixture
def tab(lib):
    t = LibraryTab(lib, editable=True)
    t.set_chip("all"); t.resize(520, 860); t.show(); pump()
    yield t
    t.close()


def image(w):
    pump()
    return w.grab().toImage().convertToFormat(QImage.Format_RGB32)


def arr(img):
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()].copy()


def near(c1, c2, tol=6):
    a, b = QColor(c1), QColor(c2)
    return max(abs(a.red() - b.red()), abs(a.green() - b.green()), abs(a.blue() - b.blue())) <= tol


def paint_row(flags, text, state=QStyle.State_Enabled, size=CELL, pm=None):
    """Paint one SignDelegate cell onto an image (page background underneath); returns (image, option.rect)."""
    img = QImage(size, QImage.Format_RGB32); img.fill(theme.qc("surface_alt"))
    p = QPainter(img)
    opt = QStyleOptionViewItem(); opt.rect = QRect(0, 0, size.width(), size.height()); opt.state = state
    opt.font = app.font()

    class Idx:                                              # the two roles the delegate reads
        def data(self, role):
            return {Qt.DisplayRole: text, ROLE_FLAGS: flags, Qt.DecorationRole: pm}.get(role)
    SignDelegate().paint(p, opt, Idx())
    p.end()
    return img, QRect(0, 0, size.width(), size.height())


def lum(c):
    c = QColor(c)
    ch = [(v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4) for v in (c.redF(), c.greenF(), c.blueF())]
    return .2126 * ch[0] + .7152 * ch[1] + .0722 * ch[2]


def ratio(a, b):
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + .05) / (lo + .05)


# ------------------------------------------------------------------ the tab builds and paints in both themes
def test_tab_builds_and_paints_non_blank_in_light_and_dark(tab, mode):
    mode("light"); light = arr(image(tab))
    mode("dark"); dark = arr(image(tab))
    for a in (light, dark):
        assert len({tuple(px) for px in a.reshape(-1, 4)[::11]}) > 8, "blank"
    assert light.shape == dark.shape and not np.array_equal(light, dark)
    assert dark[:, :, :3].mean() < light[:, :, :3].mean() - 40                 # really a dark page, not a tint


def test_theme_switch_restyles_the_open_tab_without_restart(tab, mode):
    mode("light")
    assert near(image(tab.body).pixelColor(1, 1), theme.c("bg"))
    tab.say("Oops", err=True)
    assert theme.PALETTES["light"]["danger_text"] in tab.ed_msg.styleSheet()
    mode("dark")
    assert near(image(tab.body).pixelColor(1, 1), theme.c("bg"))               # same instance, new colours
    assert theme.PALETTES["dark"]["danger_text"] in tab.ed_msg.styleSheet()
    assert theme.PALETTES["light"]["danger_text"] not in tab.ed_msg.styleSheet()
    assert theme.PALETTES["dark"]["surface_alt"] in tab.list.styleSheet()
    assert theme.PALETTES["dark"]["warning_tint"] in tab.undo_bar.styleSheet()


def test_status_message_colour_survives_a_reload_and_follows_the_theme(tab, mode):
    mode("light")
    tab.say("Could not do that", err=True)
    tab.reload()
    assert tab.ed_msg.text() == "Could not do that"
    assert theme.PALETTES["light"]["danger_text"] in tab.ed_msg.styleSheet()
    mode("dark")
    assert theme.PALETTES["dark"]["danger_text"] in tab.ed_msg.styleSheet()
    tab.say("Saved")
    assert theme.PALETTES["dark"]["success_text"] in tab.ed_msg.styleSheet()


# ------------------------------------------------------------------ the sign cards use tokens
@pytest.mark.parametrize("m", ["light", "dark"])
def test_delegate_card_fill_follows_surface_and_primary_tint(mode, m):
    mode(m)
    probe = lambda img, r: img.pixelColor(r.x() + CARD_PAD + 5, r.y() + CARD_PAD + 60)        # inside the card, left of the picture
    img, r = paint_row({}, "Mother")
    assert near(probe(img, r), theme.c("surface"))
    img, r = paint_row({}, "Mother", QStyle.State_Enabled | QStyle.State_Selected)
    assert near(probe(img, r), theme.c("primary_tint"))
    img, r = paint_row({}, "Mother", QStyle.State_Enabled | QStyle.State_MouseOver)
    assert near(probe(img, r), theme.c("surface_hover"))


def test_delegate_card_border_and_selection_ring_use_tokens(mode):
    for m in ("light", "dark"):
        mode(m)
        img, r = paint_row({}, "Mother")
        assert near(img.pixelColor(r.x() + CARD_PAD, r.y() + r.height() // 2), theme.c("border"), 40)
        img, r = paint_row({}, "Mother", QStyle.State_Enabled | QStyle.State_Selected)
        ring = img.pixelColor(r.x() + CARD_PAD + 1, r.y() + r.height() // 2)
        assert near(ring, theme.c("primary"), 12)


def test_delegate_badges_use_success_and_badge_mine_tokens(mode):
    for m in ("light", "dark"):
        mode(m)
        img, r = paint_row(dict(active=True, mine=1), "Mother")
        tx = r.x() + CARD_PAD + (r.width() - 2 * CARD_PAD - THUMB.width()) // 2
        ty = r.y() + CARD_PAD + 6
        assert near(img.pixelColor(tx + 4 + 4, ty + 4 + 9), theme.c("success"), 8), m          # 'On'
        assert near(img.pixelColor(tx + 4 + 4, ty + 4 + 21 + 9), theme.c("badge_mine"), 8), m   # 'Mine'
        assert ratio(theme.c("on_primary"), theme.c("badge_mine")) >= 4.5


def test_delegate_placeholder_picture_is_the_stage_colour(mode):
    for m in ("light", "dark"):
        mode(m)
        img, r = paint_row({}, "Mother")
        tx = r.x() + CARD_PAD + (r.width() - 2 * CARD_PAD - THUMB.width()) // 2
        assert near(img.pixelColor(tx + THUMB.width() // 2, r.y() + CARD_PAD + 6 + THUMB.height() - 4), theme.c("stage_bg"), 3)


@pytest.mark.parametrize("m", ["light", "dark"])
def test_delegate_word_text_contrast_is_at_least_3_to_1(mode, m):
    mode(m)
    for state, bg in ((QStyle.State_Enabled, "surface"), (QStyle.State_Enabled | QStyle.State_Selected, "primary_tint")):
        img, r = paint_row({}, "Mother", state)
        band = [img.pixelColor(x, y) for y in range(r.y() + CARD_PAD + 100, r.bottom() - CARD_PAD)
                for x in range(r.x() + CARD_PAD + 8, r.right() - CARD_PAD - 8)]
        assert max(ratio(c, theme.c(bg)) for c in band) >= 3.0, (m, bg)
        img, r = paint_row(dict(suffix="(variant 1 of 2)"), "Mother  (variant 1 of 2)", state)    # the muted suffix line too
        band = [img.pixelColor(x, y) for y in range(r.y() + CARD_PAD + 120, r.bottom() - CARD_PAD)
                for x in range(r.x() + CARD_PAD + 8, r.right() - CARD_PAD - 8)]
        assert max(ratio(c, theme.c(bg)) for c in band) >= 3.0


def test_cards_in_the_list_differ_between_themes_and_thumbnails_are_redrawn(tab, mode):
    mode("light"); tab.refresh(); tab._vis.start()
    assert wait_until(lambda: thumbnails_settled(tab)), "thumbnails were rendered"
    light = arr(image(tab.list.viewport()))
    mode("dark")                                                 # the baked skeleton colours are thrown away and redrawn
    assert wait_until(lambda: thumbnails_settled(tab)), "thumbnails were redrawn in the dark theme"
    dark = arr(image(tab.list.viewport()))
    assert not np.array_equal(light, dark)


# ------------------------------------------------------------------ names: elide / wrap, tooltips
def test_long_names_wrap_to_two_lines_elide_and_have_the_full_name_in_the_tooltip(tab):
    tab.search.setText("Insurance"); tab.refresh()
    assert tab.list.count() == 1
    assert LONG in tab.list.item(0).toolTip().replace("<br>", "\n").replace("&#x27;", "'")
    fm = QFontMetrics(app.font())
    lines = wrap_two_lines(fm, LONG, 110)
    assert 1 < len(lines) <= 2 and all(fm.horizontalAdvance(x) <= 110 for x in lines)
    assert lines[1].endswith("…") or fm.horizontalAdvance(" ".join(lines)) <= 220          # the second line is elided when it does not fit
    assert wrap_two_lines(fm, "Home", 110) == ["Home"]
    one = wrap_two_lines(fm, "Pneumonoultramicroscopicsilicovolcanoconiosis", 90)
    assert len(one) == 1 and one[0].endswith("…") and fm.horizontalAdvance(one[0]) <= 90


def test_every_list_item_has_a_tooltip_with_its_name(tab):
    tab.search.setText(""); tab.refresh()
    assert tab.list.count() >= 6
    for i in range(tab.list.count()):
        it = tab.list.item(i)
        assert it.toolTip() and it.data(Qt.DisplayRole).split("  (")[0].split("&")[0][:6] in it.toolTip()


# ------------------------------------------------------------------ the grip
def test_grip_handle_paints_tokens_and_reacts_to_the_theme(tab, mode):
    h = tab.split.handle(1)
    assert isinstance(h, GripHandle)
    shots = {}
    for m in ("light", "dark"):
        mode(m)
        img = image(h)
        mid = img.pixelColor(img.width() // 2, img.height() // 2); edge = img.pixelColor(10, img.height() // 2)
        assert mid != edge                                              # the dots are really drawn
        assert near(edge, theme.c("handle"), 8)                         # the pill is the handle token
        assert near(mid, theme.c("text_muted"), 8)                      # the dots are readable (>= 3:1 on the pill)
        assert ratio(theme.c("text_muted"), theme.c("handle")) >= 3.0
        shots[m] = arr(img)
    assert not np.array_equal(shots["light"], shots["dark"])
    mode("light"); h.hover = True; h.update()
    img = image(h)
    assert near(img.pixelColor(img.width() // 2, img.height() // 2), theme.c("primary"), 8)       # hover = the accent
    assert near(img.pixelColor(10, img.height() // 2), theme.c("primary_tint"), 8)


# ------------------------------------------------------------------ one button / chip family, responsive layout
def test_chips_and_toolbar_buttons_share_height_and_the_chip_family(tab):
    sm = theme.CONTROL["sm"]
    assert {b.property("kind") for b in tab.chips.values()} == {"chip"}
    heights = {b.height() for b in tab.chips.values()} | {tab.b_move_sel.height(), tab.b_new_sign.height(),
                                                         tab.b_pkg_export.height(), tab.b_pkg_import.height(),
                                                         tab.b_all_on.height(), tab.b_groups.height()}
    assert heights == {sm}, heights
    assert tab.b_pkg_export.property("kind") == tab.b_pkg_import.property("kind") == tab.b_move_sel.property("kind")
    assert not any(b.styleSheet() for b in (tab.b_move_sel, tab.b_new_sign, tab.b_pkg_export, tab.b_pkg_import,
                                            tab.b_all_on, tab.b_all_off, tab.b_groups, *tab.chips.values())), "no overrides"


@pytest.mark.parametrize("width", [440, 520, 700, 900, 1200])
def test_no_clipped_buttons_or_overflow_at_narrow_and_wide_widths(lib, width):
    t = LibraryTab(lib, editable=True); t.set_chip("all"); t.resize(width, 900); t.show(); pump(10)
    try:
        t.list.setCurrentRow(0); pump()
        for name in ("b_new_sign", "b_move_sel", "b_pkg_export", "b_pkg_import", "b_all_on", "b_all_off", "b_groups"):
            b = getattr(t, name)
            assert b.isVisibleTo(t)
            assert b.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 8, (width, name, b.width())
            right = b.mapTo(t, QPoint(b.width(), 0)).x()
            assert right <= t.width() + 1, (width, name, right)
        for b in t.chips.values():
            assert b.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 8
        assert t.search.fontMetrics().horizontalAdvance(t.search.placeholderText()) <= t.search.width() or width < 480
        assert t.search.toolTip() == t.search.placeholderText()
    finally:
        t.close()


def test_category_tree_sits_beside_the_list_when_wide_and_folds_when_narrow(lib):
    t = LibraryTab(lib, editable=True); t.resize(480, 900); t.show(); pump(10)
    try:
        assert not t.tree.isVisibleTo(t) and t.tree_fold.toggle.isVisibleTo(t) and not t.tree_title.isVisibleTo(t)
        assert "All signs" in t.tree_fold.toggle.text()
        t.tree_fold.toggle.click(); pump()
        assert t.tree.isVisibleTo(t) and all(b.isVisibleTo(t) for b in t.tbtns.values())
        t.select_node(cp.ALL_NODE); pump()
        t.resize(1000, 900); pump(10)
        assert t.tree.isVisibleTo(t) and t.tree_title.isVisibleTo(t) and not t.tree_fold.toggle.isVisibleTo(t)
        assert t.tree_panel.x() < t.list.mapTo(t, QPoint(0, 0)).x()                 # on the left of the list
        for b in t.tbtns.values():
            assert b.width() >= b.fontMetrics().horizontalAdvance(b.text()) + 8, b.text()
    finally:
        t.close()


def test_pick_hint_stays_at_the_top_of_the_panel_with_nothing_selected(tab):
    tab.list.setCurrentItem(None); pump()
    assert tab.pick_hint.isVisibleTo(tab) and not tab.edit_scroll.isVisibleTo(tab)
    assert tab.pick_hint.y() <= 8 and tab.pick_hint.height() < tab.panel.height()


def test_page_fits_the_default_window_without_scrolling(lib):
    t = LibraryTab(lib, editable=True); t.resize(490, 824); t.show(); pump(10)
    try:
        assert t.body.minimumSizeHint().height() <= t.page_scroll.viewport().height()
        assert not t.page_scroll.verticalScrollBar().isVisible()
    finally:
        t.close()


# ------------------------------------------------------------------ category tree
def test_category_tree_rows_selection_and_drop_indicator_use_tokens(lib, mode):
    tree = cp.CategoryTree(lib.taxonomy, all_item="All signs", drag=True)
    tree.fill(); tree.resize(300, 420); tree.show(); pump()
    it = tree.item_of(cp.ALL_NODE)
    assert 30 <= tree.visualItemRect(it).height() <= 36                              # comfortable rows
    for m in ("light", "dark"):
        mode(m)
        assert theme.PALETTES[m]["primary_tint"] in tree.styleSheet() and theme.PALETTES[m]["primary_text"] in tree.styleSheet()
        tree.setCurrentItem(it); img = image(tree.viewport()); r = tree.visualItemRect(it)
        assert near(img.pixelColor(r.x() + 3, r.center().y()), theme.c("primary_tint"), 8)      # selection = primary tint
        other = tree.topLevelItem(1)
        ro = tree.visualItemRect(other)
        tree._set_drop((ro, "on")); img = image(tree.viewport())
        assert near(img.pixelColor(ro.x() + 4, ro.center().y() + 0), theme.c("primary"), 80) or \
            near(img.pixelColor(ro.x() + 3, ro.center().y()), theme.c("primary"), 80)       # the themed drop outline
        tree._set_drop((ro, "below")); img = image(tree.viewport())
        row = [img.pixelColor(x, ro.bottom() - 1) for x in range(ro.x() + 20, ro.x() + 120)]
        assert any(near(c, theme.c("primary"), 30) for c in row), m
        tree._set_drop(None)
    tree.close()


def test_picker_and_dialogs_have_no_private_colours(lib, mode):
    pk = cp.CategoryPicker(lib)
    for m in ("light", "dark"):
        mode(m)
        assert theme.PALETTES[m]["surface"] in pk.popup.styleSheet()
    dlg = cp.ChooseCategoryDialog(None, lib, "Where?", "Pick one")
    assert not dlg.styleSheet()                                                      # the application sheet paints it
    mode("dark")
    dlg.show(); pump()
    assert near(image(dlg).pixelColor(2, 2), theme.c("bg"))
    dlg.close()


# ------------------------------------------------------------------ recordings panel
@pytest.fixture
def rec_lib(lib):
    sid = lib.add_recorded("Water", win(21))
    lib.add_take(sid, win(22)) if hasattr(lib, "add_take") else None
    return lib, sid


def test_recordings_panel_buttons_are_a_matched_pair_and_follow_the_theme(rec_lib, mode):
    lib, sid = rec_lib
    panel = RecordingsPanel(lib); panel.resize(440, 500); panel.set_sign(sid); panel.show(); pump()
    row = panel.rows[0]
    assert row.b_watch.property("kind") in (None, "") and row.b_del.property("kind") == "danger"
    assert row.b_watch.height() == row.b_del.height() == theme.CONTROL["sm"]
    assert abs(row.b_watch.width() - row.b_del.width()) <= 1
    assert not row.b_watch.styleSheet() and not row.b_del.styleSheet()
    shots = {}
    for m in ("light", "dark"):
        mode(m)
        assert theme.PALETTES[m]["surface_alt"] in row.styleSheet()
        shots[m] = arr(image(panel))
        assert len({tuple(p) for p in shots[m].reshape(-1, 4)[::9]}) > 4
    assert not np.array_equal(shots["light"], shots["dark"])
    panel.close()


def test_recordings_panel_messages_use_state_tokens(rec_lib, mode):
    lib, sid = rec_lib
    panel = RecordingsPanel(lib); panel.set_sign(sid)
    panel._style_note(True)
    assert theme.PALETTES["light"]["danger_text"] in panel.note.styleSheet()
    mode("dark")
    assert theme.PALETTES["dark"]["danger_text"] in panel.note.styleSheet()
    panel._style_note(False)
    assert theme.PALETTES["dark"]["success_text"] in panel.note.styleSheet()
    panel.close()


def test_disabled_buttons_stay_readable_in_both_themes():
    for m in ("light", "dark"):
        t = theme.PALETTES[m]
        assert ratio(t["text_faint"], t["surface"]) >= 3.0 and ratio(t["text_faint"], t["surface_alt"]) >= 3.0


# ------------------------------------------------------------------ the 'Switch by group' dialog
def test_group_dialog_in_both_themes_with_a_footer_and_readable_disabled_buttons(tab, mode):
    dlg = GroupSwitchDialog(tab); dlg.show(); pump()
    try:
        assert not dlg.styleSheet()
        shots = {}
        for m in ("light", "dark"):
            mode(m)
            img = image(dlg); shots[m] = arr(img)
            assert near(img.pixelColor(2, 2), theme.c("bg"))
        assert not np.array_equal(shots["light"], shots["dark"])
        assert dlg.layout().contentsMargins().bottom() >= theme.SPACE[3]              # the Done bar is not flush with the edge
        offs = [b for (_l, b_on, b_off) in dlg.rows.values() for b in (b_on, b_off) if not b.isEnabled()]
        assert offs and all(b.height() == theme.CONTROL["sm"] for b in offs)
        scr = app.primaryScreen().availableGeometry()
        assert dlg.width() <= scr.width() and dlg.height() <= scr.height()
    finally:
        dlg.close()


# ------------------------------------------------------------------ no literal colours in these files
FILES = [ROOT / "lingestra" / "app" / n for n in ("library_tab.py", "recordings_panel.py", "category_picker.py")]
LITERAL = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b(?![\w-])|\brgba?\(", re.I)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_hard_coded_colour_literals(path):
    bad = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        code = line.split("  #")[0]                                      # (a trailing comment may mention colours)
        if LITERAL.search(code):
            bad.append((n, line.strip()))
    assert not bad, bad


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_legacy_theme_constants_or_baked_stylesheets(path):
    src = path.read_text(encoding="utf-8")
    assert not re.search(r"theme\.(BG|CARD|LINE|TEXT|MUTED|PRIMARY|PRIMARY_DARK|GOOD|GOOD_BG|WARN|WARN_BG|BAD|BAD_BG|INFO_BG|NAVY|SCREEN)\b", src)
    for m in re.finditer(r"setStyleSheet\(([^)]*)\)", src):
        assert "theme." not in m.group(1) and "color" not in m.group(1), m.group(0)
