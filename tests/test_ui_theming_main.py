"""Main window theming (restyle task 2a): both themes build and paint, every colour comes from tokens and follows the
theme live, the Appearance card switches / persists the theme, and the Talk / Settings layouts stay tidy.
QSettings is isolated and the theme starts 'light' for every test (tests/conftest.py); dark tests set it explicitly."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gc
import re
from collections import Counter
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton, QWidget

from lingestra.app import theme
from lingestra.app import main_window as mw
from lingestra.app.main_window import Config, MainWindow
from lingestra.app.widgets import Switch, TickBox

app = QApplication.instance() or QApplication([])
ROOT = Path(__file__).resolve().parents[1]
MODES = ("light", "dark")
HEX = re.compile(r"#[0-9a-fA-F]{6}\b")


def _dispose(w):
    """Really destroy a window: live windows slow down every later application-wide restyle (other test files)."""
    w.close(); w.deleteLater()
    app.processEvents(); QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()


def _make(tmp_path, name="store"):
    win = MainWindow(Config(store_dir=str(tmp_path / name)), worker_factory=lambda *a, **k: None)
    win.resize(1360, 860); win.show(); app.processEvents()
    return win


@pytest.fixture
def win(tmp_path):
    w = _make(tmp_path)
    yield w
    _dispose(w)


def _grab_colours(widget):
    img = widget.grab().toImage()
    return img, Counter(img.pixel(x, y) for x in range(0, img.width(), 7) for y in range(0, img.height(), 7))


def _dominant(widget_img, rect):
    """Most frequent colour in a rectangle of a grabbed window image ('#rrggbb'); None when the rectangle is off-image."""
    cnt = Counter()
    for x in range(max(0, rect.left()), min(widget_img.width(), rect.right() + 1), 2):
        for y in range(max(0, rect.top()), min(widget_img.height(), rect.bottom() + 1), 2):
            cnt[widget_img.pixel(x, y) & 0xFFFFFF] += 1
    return "#%06x" % cnt.most_common(1)[0][0] if cnt else None


def _own_colour(w):
    """'color:' of a widget's own (resolved) stylesheet as '#rrggbb', else None. 'background-color' is ignored."""
    m = re.search(r"(?<![-\w])color:\s*(#[0-9a-fA-F]{6})\b", w.styleSheet())
    return m.group(1) if m else None


def _own_bg(w):
    m = re.search(r"(?<![-\w])background(?:-color)?:\s*(#[0-9a-fA-F]{6})\b", w.styleSheet())
    return m.group(1) if m else None


def _visible_labels(win):
    return [lb for lb in win.findChildren(QLabel) if lb.isVisible() and lb.text().strip() and lb.width() > 4]


def _settings_page(win):
    return win.pages.widget(1)


# ------------------------------------------------------------------------------------------------ source lint
def test_main_window_has_no_raw_colour_literal_or_legacy_colour_constant():
    src = (ROOT / "lingestra" / "app" / "main_window.py").read_text()
    code = "\n".join(line.split("  # ")[0] for line in src.splitlines())
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(", code), "raw colour literal in main_window.py"
    legacy = re.findall(r"theme\.(BG|CARD|LINE|TEXT|MUTED|PRIMARY|PRIMARY_DARK|GOOD|GOOD_BG|WARN|WARN_BG|BAD|BAD_BG|INFO_BG|NAVY|SCREEN)\b", code)
    assert not legacy, f"legacy (non-live) colour constants still used: {legacy}"


# ------------------------------------------------------------------------------------------------ builds + paints
@pytest.mark.parametrize("mode", MODES)
def test_window_builds_and_paints_in_both_themes(tmp_path, mode):
    theme.manager.set_mode(mode, persist=False)
    w = _make(tmp_path)
    try:
        for section in ("talk", "settings"):
            w.show_section(section); app.processEvents()
            img, colours = _grab_colours(w)
            assert img.width() >= 1000 and len(colours) > 6, (mode, section)         # not a blank / single-colour window
        w.show_section("talk"); app.processEvents()
        img = w.grab().toImage()
        assert "#%06x" % (img.pixel(img.width() - 3, 3) & 0xFFFFFF) == theme.c("bg")          # themed page background
        assert theme.manager.effective == mode
    finally:
        _dispose(w)


@pytest.mark.parametrize("mode", MODES)
def test_every_inline_colour_is_a_token_of_the_active_theme(tmp_path, mode):
    """Any hex colour in any widget stylesheet of the window must be one of the active theme's tokens."""
    theme.manager.set_mode(mode, persist=False)
    w = _make(tmp_path)
    try:
        for kind in ("ready", "watching", "working", "got", "notsure", "unknown", "error"):
            w.set_pill(kind, "x")
        w._set_dots(0.95); w.words = ["a"]; w._refresh_sentence()
        w.last_msg = ["hi", "Sent", True]; w._show_last()
        w._say("hello"); w._pass_say("ok"); w._pass_say("bad", err=True)
        allowed = {v.lower() for v in theme.PALETTES[mode].values() if v.startswith("#")}
        bad = []
        for x in [w] + w.findChildren(QWidget):
            for hexv in HEX.findall(x.styleSheet()):
                if hexv.lower() not in allowed:
                    bad.append((type(x).__name__, hexv))
        assert not bad, bad[:5]
    finally:
        _dispose(w)


# ------------------------------------------------------------------------------------------------ status pill
def test_pill_text_keeps_primary_hover_token_in_light(win):
    win.set_pill("got", "Mother")
    assert theme.c("primary_hover") == "#1d4ed8" and "#1d4ed8" in win.pill.styleSheet()


@pytest.mark.parametrize("mode", MODES)
def test_every_pill_state_is_readable(win, mode):
    theme.manager.set_mode(mode, persist=False)
    for kind in mw.PILL:
        win.set_pill(kind, "Ready")
        fg, bg = _own_colour(win.pill), _own_bg(win.pill)
        assert fg and bg, (mode, kind, win.pill.styleSheet())
        assert theme.contrast(fg, bg) >= 4.5, (mode, kind, fg, bg, theme.contrast(fg, bg))


def test_pill_restyles_live_when_the_theme_changes(win):
    win.set_pill("notsure", "Not sure")
    light = win.pill.styleSheet()
    theme.manager.set_mode("dark", persist=False)
    dark = win.pill.styleSheet()
    assert light != dark and theme.c("warning_tint") in dark
    assert win.pill_state == "notsure" and win.pill.text() == "Not sure"            # same state, new colours
    theme.manager.set_mode("light", persist=False)
    assert win.pill.styleSheet() == light


def test_pill_is_not_a_light_box_in_dark_mode(win):
    theme.manager.set_mode("dark", persist=False)
    win.set_pill("ready"); app.processEvents()
    bg = _own_bg(win.pill)
    assert bg == theme.c("surface") and QColor(bg).lightness() < 80


def test_confidence_dots_use_state_tokens_and_sit_beside_the_pill(win):
    win.set_pill("got", "Mother"); win._set_dots(0.97); app.processEvents()
    assert win.dots.color == "success" and win.sure_word.text() == "Very sure" and win.dots_box.isVisible()
    win._set_dots(0, "warning"); win.dots.set_level(1, "warning")
    assert win.dots.color == "warning"
    g_pill, g_box = win.pill.geometry(), win.dots_box.geometry()
    assert g_pill.right() <= g_box.left() and abs(g_pill.top() - g_box.top()) <= 2 and abs(g_pill.bottom() - g_box.bottom()) <= 2


# ------------------------------------------------------------------------------------------------ contrast of all text
@pytest.mark.parametrize("mode", MODES)
def test_label_text_contrast_is_at_least_3_to_1(tmp_path, mode):
    """Declared label colour against the dominant colour actually painted behind it, on the Talk and Settings pages."""
    theme.manager.set_mode(mode, persist=False)
    w = _make(tmp_path)
    w.resize(1360, 3600); app.processEvents()                                      # tall: nothing is scrolled out of view
    try:
        w.words = ["Mother"]; w._refresh_sentence()
        w.set_pill("notsure", "Not sure - did you mean Mother or Friend?"); w._set_dots(0, "warning")
        w.last_msg = ["hi", "Sent", True]; w._show_last(); w._say("A quiet line.")
        bad, seen = [], 0
        for section in ("talk", "settings"):
            w.show_section(section); app.processEvents()
            img = w.grab().toImage()
            for lb in _visible_labels(w):
                fg = _own_colour(lb)
                if not fg:
                    continue
                tl = lb.mapTo(w, lb.rect().topLeft())
                rect = lb.rect().translated(tl)
                bg = _dominant(img, rect)
                if bg is None or not lb.visibleRegion().boundingRect().height() >= lb.height() - 1:
                    continue                                                       # scrolled out of view
                seen += 1
                if theme.contrast(fg, bg) < 3.0:
                    bad.append((section, lb.text()[:30], fg, bg, round(theme.contrast(fg, bg), 2)))
        assert seen > 25 and not bad, (seen, bad[:6])
    finally:
        _dispose(w)


@pytest.mark.parametrize("mode", MODES)
def test_enabled_button_text_is_readable(tmp_path, mode):
    """Brightest-vs-dominant colour inside every enabled button of the main pages (painted pixels)."""
    theme.manager.set_mode(mode, persist=False)
    w = _make(tmp_path)
    w.resize(1360, 3600); app.processEvents()
    try:
        w.words = ["Mother"]; w._refresh_sentence()
        bad, seen = [], 0
        for section in ("talk", "settings"):
            w.show_section(section); app.processEvents()
            img = w.grab().toImage()
            for b in w.findChildren(QPushButton):
                if not (b.isVisible() and b.isEnabled() and b.text().strip() and b.width() > 20 and b.parent() is not None):
                    continue
                tl = b.mapTo(w, b.rect().topLeft())
                rect = b.rect().adjusted(6, 6, -6, -6).translated(tl)
                if rect.right() >= img.width() or rect.bottom() >= img.height() or rect.left() < 0 or rect.top() < 0:
                    continue                                                       # scrolled partly out of the window
                bgc = _dominant(img, rect); seen += 1
                far = max(((img.pixel(x, y) & 0xFFFFFF) for x in range(rect.left(), rect.right() + 1, 2)
                           for y in range(rect.top(), rect.bottom() + 1, 1)), key=lambda p: theme.contrast("#%06x" % p, bgc))
                if theme.contrast("#%06x" % far, bgc) < 3.0:
                    bad.append((section, b.text(), bgc, "#%06x" % far))
        assert seen >= 15 and not bad, (seen, bad[:6])
    finally:
        _dispose(w)


@pytest.mark.parametrize("mode", MODES)
def test_banners_and_intro_card_are_readable(win, mode):
    theme.manager.set_mode(mode, persist=False)
    win.many_text.setText("many"); win.many_card.show(); win.store_card.show(); app.processEvents()
    pairs = [(win.many_text, "warning_text", "warning_tint"), (win.send_note, "warning_text", "warning_tint"),
             (win.learn_lbl, "text", "info_tint")]
    for lb, fg_tok, bg_tok in pairs:
        fg = _own_colour(lb) or theme.c("text")
        assert fg == theme.c(fg_tok), (lb.text(), fg)
        assert theme.contrast(fg, theme.c(bg_tok)) >= 4.5
    # the 'How it works' intro and the empty-state card sit on the info tint: muted + normal text both pass
    for tok in ("text", "text_muted"):
        assert theme.contrast(theme.c(tok), theme.c("info_tint")) >= 4.5
    assert win.help_card.objectName() == "softcard" and win.store_card.objectName() == "warncard"


# ------------------------------------------------------------------------------------------------ live restyle
def test_runtime_switch_restyles_status_labels_and_cards_without_restart(win):
    before_count = theme.manager.bound_count()
    assert before_count > 20                                                     # the window registered its themed widgets
    win._pass_say("Saved", err=False); win._say("quiet")
    snap = {n: getattr(win, n).styleSheet() for n in ("status", "pass_note", "control_status", "last_empty", "cam_status",
                                                     "storage_note", "sure_hint", "caption", "pill")}
    theme.manager.set_mode("dark", persist=False)
    changed = [n for n, s in snap.items() if getattr(win, n).styleSheet() != s]
    assert set(changed) >= {"status", "pass_note", "control_status", "cam_status", "storage_note", "sure_hint", "caption", "pill"}, changed
    for card_ in _settings_page(win).findChildren(QFrame, "card"):
        for lb in card_.findChildren(QLabel):
            if _own_colour(lb):
                assert _own_colour(lb).lower() in {v.lower() for v in theme.PALETTES["dark"].values() if v.startswith("#")}
    assert abs(theme.manager.bound_count() - before_count) <= 2                  # no leak: re-styling reuses the bindings
    # a state set AFTER the switch uses the new theme too
    win._pass_say("bad", err=True)
    assert theme.c("danger_text") in win.pass_note.styleSheet() and theme.manager.effective == "dark"


def test_sidebar_follows_the_theme(win):
    title = next(lb for lb in win.nav["talk"].parent().findChildren(QLabel) if lb.text() == "Lingestra")
    assert theme.c("on_primary") in title.styleSheet()
    theme.manager.set_mode("dark", persist=False)
    assert theme.c("on_primary") in title.styleSheet() and theme.PALETTES["light"]["on_primary"] not in title.styleSheet()
    assert win.nav["talk"].isChecked()                                           # sidebar widgets keep their state


def test_stage_overlay_words_are_light_on_the_dark_overlay(win):
    dark_bg = theme.PALETTES["dark"]["stage_bg"]
    for kind in mw.STAGE_WORD:
        col = win._on_stage(kind)
        assert re.fullmatch(r"#[0-9a-f]{6}", col) and theme.contrast(col, dark_bg) >= 4.5


# ------------------------------------------------------------------------------------------------ Appearance card
def test_appearance_card_is_first_with_segmented_control_and_helper(win):
    page = _settings_page(win)
    cards = page.findChildren(QFrame, "card")
    assert cards[0] is win.appearance_card
    titles = [lb.text() for lb in win.appearance_card.findChildren(QLabel)]
    assert titles[0] == "Appearance" and "System follows your computer's dark or light setting." in titles
    assert [b.text() for b in win.theme_group.buttons()] == ["System", "Light", "Dark"]
    assert all(b.property("kind") == "seg" and b.isCheckable() for b in win.theme_btns.values())
    assert win.theme_btns["light"].isChecked() and not win.theme_btns["dark"].isChecked()        # reflects the mode on open


def test_appearance_choice_switches_theme_and_persists_in_both_places(tmp_path):
    w = _make(tmp_path)
    try:
        w.theme_btns["dark"].click(); app.processEvents()
        assert theme.manager.mode == "dark" and theme.manager.effective == "dark"
        assert QSettings("Lingestra", "Lingestra").value(theme.SETTINGS_KEY) == "dark"
        assert w.settings["theme"] == "dark" and w.store.load_settings()["theme"] == "dark"
        w.theme_btns["system"].click()
        assert theme.manager.mode == "system" and w.settings["theme"] == "system"
        w.theme_btns["light"].click()
        assert theme.manager.mode == "light" and w.store.load_settings()["theme"] == "light"
    finally:
        _dispose(w)


def test_appearance_control_follows_changes_made_elsewhere(win):
    theme.manager.set_mode("dark", persist=False)
    assert win.theme_btns["dark"].isChecked() and not win.theme_btns["light"].isChecked()
    theme.manager.set_mode("light", persist=False)
    assert win.theme_btns["light"].isChecked() and not win.theme_btns["dark"].isChecked()


def test_window_opens_with_the_current_mode_selected(tmp_path):
    theme.manager.set_mode("dark", persist=False)
    w = _make(tmp_path)
    try:
        assert w.theme_btns["dark"].isChecked()
    finally:
        _dispose(w)


def test_qsettings_keeps_the_choice_when_the_store_is_read_only(tmp_path):
    w = _make(tmp_path)
    try:
        def boom(_s):
            raise OSError("read-only")
        w.store.save_settings = boom
        w.theme_btns["dark"].click()                                                # must not raise
        assert theme.manager.mode == "dark"
        assert QSettings("Lingestra", "Lingestra").value(theme.SETTINGS_KEY) == "dark"
    finally:
        _dispose(w)


def test_store_choice_applies_when_qsettings_has_none(tmp_path):
    from lingestra.security.store import SecureStore
    d = tmp_path / "pre"
    st = SecureStore(d); st.save_settings({"theme": "dark"})
    QSettings("Lingestra", "Lingestra").remove(theme.SETTINGS_KEY)
    w = MainWindow(Config(store_dir=str(d)), worker_factory=lambda *a, **k: None)
    try:
        assert theme.manager.mode == "dark" and w.theme_btns["dark"].isChecked()
    finally:
        _dispose(w)


# ------------------------------------------------------------------------------------------------ layout
def _settings_column(win):
    page = _settings_page(win)
    layout = page.widget().layout()
    return next(layout.itemAt(i).widget() for i in range(layout.count()) if layout.itemAt(i).widget() is not None)


def test_settings_column_is_responsive_up_to_the_maximum(win):
    win.show_section("settings"); app.processEvents()
    col = _settings_column(win)
    win.resize(1200, 800); app.processEvents()
    mid = col.width()
    win.resize(1900, 900); app.processEvents()
    wide = col.width()
    assert mid > 780 and wide == mw.SETTINGS_MAX_W and wide >= mid                    # fills the width, then stops at ~980
    assert col.geometry().left() > 196                                              # centred, not glued to the sidebar


def test_settings_cards_share_one_anatomy_and_padding(win):
    win.show_section("settings"); app.processEvents()
    cards = _settings_page(win).findChildren(QFrame, "card")
    assert len(cards) >= 8
    for c in cards:
        m = c.layout().contentsMargins()
        assert (m.left(), m.top(), m.right(), m.bottom()) == mw.PAD_CARD
    # Browser connection and the passphrase card are ordinary settings cards with a title label first
    for c in ([x for x in cards if x.findChild(Switch) is win.control_sw][0],
              [x for x in cards if win.b_pass_set in x.findChildren(QPushButton)][0]):
        first = c.layout().itemAt(0).widget()
        assert isinstance(first, QLabel) and first.text() in ("Browser connection", "Protect my signs with a passphrase")


def test_on_off_options_are_switches_not_tick_boxes(win):
    assert not _settings_page(win).findChildren(TickBox)
    for name in ("mirror_cb", "preview_cb", "browser_cam_cb", "continuous_sw", "learn_sw", "use_model_sw", "tech_sw",
                 "multi_core_sw", "finger_answers_sw", "control_sw", "pause", "submit_cb"):
        assert isinstance(getattr(win, name), Switch), name
    assert win.preview_cb.text() == "Allow the browser panel to show my camera"        # text kept for accessibility / tests


def test_segmented_buttons_share_height_and_never_clip_their_text(win):
    heights, clipped = set(), []
    for page_btns in (win.policy_btns, win.meta_btns, win.delivery_btns, win.sure_btns, win.hold_btns, win.theme_btns):
        for key, b in page_btns.items():
            heights.add(b.minimumHeight())
            f = QFont(b.font()); f.setBold(True)
            if b.minimumWidth() < QFontMetrics(f).horizontalAdvance(b.text()) + 8:
                clipped.append(b.text())
    assert heights == {theme.CONTROL["md"]} and not clipped
    win.show_section("talk"); app.processEvents()
    for b in list(win.policy_btns.values()) + list(win.meta_btns.values()) + list(win.delivery_btns.values()):
        f = QFont(b.font()); f.setBold(True)
        assert b.width() >= QFontMetrics(f).horizontalAdvance(b.text()) + 12, (b.text(), b.width())   # 'Copy automatically' too


def test_talk_panel_has_no_dead_gap_under_the_message_and_one_primary_action(win):
    win.show_section("talk"); app.processEvents()
    gap = win.send_hint.geometry().top() - win.caption.geometry().bottom()
    assert 0 <= gap <= 16 and win.caption.minimumHeight() <= 56
    # Send now is the only primary button of the message card; Clear is the outlined danger kind
    assert win.b_send.property("kind") == "primary" and win.b_undo.property("kind") in (None, "")
    assert win.b_clear.property("kind") == "danger"
    card_ = win.b_send.parentWidget()
    while card_ is not None and card_.objectName() != "card":
        card_ = card_.parentWidget()
    assert [b.text() for b in card_.findChildren(QPushButton) if b.property("kind") == "primary"] == ["Send now"]
    # the submit option and its hint read as one row: same parent row, hint under the title
    row = win.submit_hint.parentWidget()
    assert win.submit_cb.parentWidget() is row and row.height() < 130


def test_user_visible_strings_are_unchanged(win):
    texts = {b.text() for b in win.findChildren(QPushButton)} | {lb.text() for lb in win.findChildren(QLabel)}
    for t in ("Send now", "Undo last word", "Clear", "Don't copy", "Copy automatically", "Send with Space", "Clipboard", "Browser",
              "Press Send for me after typing", "When a message is finished:", "Add how sure I was and how fast:",
              "Where should my message go?", "My message", "Last message sent", "Restart camera", "Browser connection",
              "Protect my signs with a passphrase", "Your privacy", "Settings", "Appearance",
              "Mirror my camera (like looking in a mirror)", "Allow a browser extension to connect"):
        assert t in texts, t
