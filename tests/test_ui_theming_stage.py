"""Theming of the camera stage, the Teach tab and the dialogs (finger check, export / import, passphrase):
every colour comes from a design token, light and dark both render, a runtime theme switch restyles live."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from lingestra.app import package_dialogs as pd
from lingestra.app import passphrase_dialogs as PD
from lingestra.app import stage as stage_mod
from lingestra.app import theme
from lingestra.app.finger_dialog import FingerDialog
from lingestra.app.new_signs_tab import NewSignsTab
from lingestra.app.stage import MainStage, Segment
from test_app_package_ui import export_file, hooked, new_lib, win as sign_window

app = QApplication.instance() or QApplication([])
theme.install(app)
MODES = ("light", "dark")
FILES = ("stage.py", "new_signs_tab.py", "finger_dialog.py", "package_dialogs.py", "passphrase_dialogs.py")
UNRESOLVED = re.compile(r"\{[a-z_0-9]+(?:@\d+)?\}")            # a {token} placeholder that was never substituted
HEX = re.compile(r"(?<![\w&])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")


@pytest.fixture(autouse=True)
def restore_mode():
    before = theme.manager.mode
    yield
    theme.manager.set_mode(before, persist=False); app.processEvents()


def use(mode):
    theme.manager.set_mode(mode, persist=False); app.processEvents()


def host(widget, w=900, h=700):
    """The widget on a page (so the grab shows the themed background), shown offscreen."""
    page = QWidget(); page.setObjectName("page"); QVBoxLayout(page).addWidget(widget)
    page.resize(w, h); page.show(); app.processEvents()
    return page


def shot(widget):
    app.processEvents()
    return widget.grab().toImage()


def distinct(img, step=7):
    w, h = img.width(), img.height()
    return len({img.pixel(x, y) for x in range(0, w, step) for y in range(0, h, step)})


def differ(a, b):
    """Fraction of sampled pixels that differ between two grabs of the same size."""
    w, h = min(a.width(), b.width()), min(a.height(), b.height())
    n = d = 0
    for x in range(0, w, 5):
        for y in range(0, h, 5):
            n += 1; d += a.pixel(x, y) != b.pixel(x, y)
    return d / n


def sheet_colors(widget):
    """(text colour, background colour) written in a widget's stylesheet, as '#rrggbb'."""
    ss = widget.styleSheet()
    fg = re.search(r"(?<![-\w])color:(#[0-9a-fA-F]{6})", ss)
    bg = re.search(r"(?<![-\w])background:(#[0-9a-fA-F]{6})", ss)
    return (fg.group(1) if fg else None), (bg.group(1) if bg else None)


def frames():
    return synth.sign_frames(synth.SIGNS["alpha"], noise=0.004, rng=np.random.default_rng(3)).astype(np.float32)


def play_stage(chips=3):
    st = MainStage()
    segs = [Segment(w, frames()) for w in ("Hello", "Thanks", "Water", "Red")[:chips]]
    st.play(segs, autoplay=False)
    return st


class FakeWin(QWidget):
    finger_cal = None

    def set_finger_cal(self, cal):
        self.finger_cal = cal


# ------------------------------------------------------------------------------------------ the stage
@pytest.mark.parametrize("mode", MODES)
def test_stage_idle_review_and_playback_render(mode):
    use(mode)
    st = MainStage(); p = host(st)
    assert distinct(shot(p)) > 4                                    # idle camera page: icon + line on the stage
    st.play([Segment("Hello", frames()), Segment("Thanks", frames())], autoplay=False)
    assert distinct(shot(p)) > 6
    st.show_review(frames(), "A new sign"); assert distinct(shot(p)) > 6


def test_stage_light_and_dark_differ_and_switch_restyles_live():
    use("light"); st = play_stage(); p = host(st)
    light = shot(p); chip_light = st._chips[0].styleSheet(); title_light = st.title.styleSheet()
    use("dark")
    dark = shot(p)
    assert differ(light, dark) > 0.4
    assert st._chips[0].styleSheet() != chip_light and st.title.styleSheet() != title_light     # no restart needed


def test_idle_state_shows_until_the_first_picture_and_never_under_the_overlay():
    st = MainStage(); p = host(st)
    assert st.idle_state.isVisibleTo(p) and st.mirror_btn.isVisibleTo(p)
    img = np.zeros((480, 640, 3), np.uint8)
    st.camera.update_view(img, None)
    assert not st.idle_state.isVisibleTo(p)
    st.camera.update_view(None, None)
    assert st.idle_state.isVisibleTo(p)
    st.show_capture(); app.processEvents()
    assert st.overlay.isVisibleTo(p) and not st.idle_state.isVisibleTo(p)
    st.go_live(); assert st.idle_state.isVisibleTo(p) and not st.overlay.isVisibleTo(p)


def test_review_buttons_are_one_family_same_size():
    st = MainStage(); p = host(st, 1000, 800)
    st.show_review(frames(), "A new sign"); app.processEvents()
    keep, retake, discard = st.b_keep, st.b_retake, st.b_discard
    assert [b.property("kind") for b in (keep, retake, discard)] == ["primary", None, "danger"]
    assert len({b.height() for b in (keep, retake, discard)}) == 1
    assert len({b.width() for b in (keep, retake, discard)}) == 1
    assert keep.height() == st.name_edit.height() == theme.CONTROL["lg"]
    for b in (keep, retake, discard):
        assert "font-weight:600" in b.styleSheet()                   # one weight for the three


def test_playback_controls_are_one_height_and_themed_mirror_button():
    st = play_stage(); p = host(st, 1000, 800)
    hs = {b.height() for b in (st.play_btn, st.back_btn, st.mirror_btn2, *st.speed_btns.values())}
    assert hs == {theme.CONTROL["md"]}
    assert st.mirror_btn2.text() == "Mirror: On" and not UNRESOLVED.search(st.mirror_btn2.styleSheet())
    before = st.mirror_btn2.styleSheet(); use("dark")
    assert st.mirror_btn2.styleSheet() != before


@pytest.mark.parametrize("mode", MODES)
def test_chip_and_title_text_contrast(mode):
    use(mode); st = play_stage()
    fg, bg = sheet_colors(st._chips[0]); assert theme.contrast(fg, bg) >= 4.5             # current word
    fg, bg = sheet_colors(st._chips[1]); assert theme.contrast(fg, bg) >= 4.5             # the other words
    assert theme.contrast(sheet_colors(st.title)[0], theme.c("bg")) >= 4.5
    st.show_review(frames(), "x"); st.set_review_message("Type a name first.")
    assert theme.contrast(sheet_colors(st.review_msg)[0], theme.c("bg")) >= 4.5


@pytest.mark.parametrize("mode", MODES)
def test_overlay_text_contrast_on_the_stage(mode):
    use(mode); stage_bg = theme.c("stage_bg")
    assert theme.contrast(theme.c("stage_text"), stage_bg) >= 4.5
    for name in ("warning", "success", "danger"):
        assert theme.contrast(stage_mod.on_stage(name), stage_bg) >= 4.5, name
    st = MainStage(); p = host(st)
    st.set_overlay("3", "Get ready...", "warning")
    fg, _ = sheet_colors(st.ov_big); assert fg == stage_mod.on_stage("warning")
    sub_fg, _ = sheet_colors(st.ov_sub); assert theme.contrast(sub_fg, stage_bg) >= 4.5
    # the scrim is a stage-coloured translucent card (no light background that could swallow the text)
    m = re.search(r"QFrame#overlay\{background:rgba\((\d+), ?(\d+), ?(\d+), ?([\d.]+)\)", st.overlay.styleSheet())
    assert m and float(m.group(4)) >= 0.5


def test_overlay_restyles_on_theme_switch_and_keeps_compact_layout():
    use("light"); st = MainStage(); p = host(st)
    st.set_overlay("Recording", "Lower your hands when you finish", "danger", compact=True)
    ov_light = st.overlay.styleSheet(); big_light = st.ov_big.styleSheet()
    use("dark")
    assert st.overlay.styleSheet() != ov_light
    assert "40px" in st.ov_big.styleSheet() and st.ov_big.styleSheet() == big_light      # the on-stage colour is theme-proof
    assert st.ov_cancel.minimumHeight() == theme.CONTROL["md"]
    st.set_overlay("Oops", "No hands seen", "danger", retry=True)
    assert st.ov_retry.isVisibleTo(p) and st.ov_retry.minimumHeight() == theme.CONTROL["lg"]


def test_title_shrinks_for_long_words_and_keeps_the_pinned_rule():
    st = MainStage()
    st.play([Segment("L" * 80, frames())], autoplay=False)
    assert st.title.styleSheet().count("21px") == 1
    st.play([Segment("Hello", frames())], autoplay=False)
    assert "21px" not in st.title.styleSheet()


# ------------------------------------------------------------------------------------------ teach tab
@pytest.fixture
def lib(tmp_path):
    return new_lib(tmp_path, "t", dictionary=False)


def teach_tab(lib, n=2):
    tab = NewSignsTab(lib, lib.store, editable=True)
    for i in range(n):
        lib.store.save_unknown(sign_window(20 + i), {"created": 1_700_000_000 + i})
    tab.refresh()
    return tab


@pytest.mark.parametrize("mode", MODES)
def test_teach_tab_renders(mode, lib):
    use(mode); tab = teach_tab(lib); p = host(tab, 560, 860)
    assert len(tab.cards) == 2 and distinct(shot(p)) > 8
    tab.cards[0].canvas.set_index(5); tab.select_card(tab.cards[0])
    assert not UNRESOLVED.search(tab.cards[0].styleSheet()) and theme.c("primary") in tab.cards[0].styleSheet()
    tab.show_saved(lib.add_recorded("Hello", sign_window(5))); assert tab.nudge.isVisibleTo(p)
    tab.say("Added 'Hello' as a new sign."); fg, _ = sheet_colors(tab.status)
    assert theme.contrast(fg, theme.c("bg")) >= 4.5
    tab.close()


def test_teach_tab_switch_restyles_cards_status_and_empty_state(lib):
    use("light"); tab = teach_tab(lib); p = host(tab, 560, 860)
    tab.select_card(tab.cards[0]); light_sel = tab.cards[0].styleSheet()
    tab.say("Deleted.", err=True); light_status = tab.status.styleSheet()
    light = shot(p)
    use("dark")
    assert tab.cards[0].styleSheet() != light_sel and tab.status.styleSheet() != light_status
    assert differ(light, shot(p)) > 0.5
    tab.close()
    empty = NewSignsTab(lib, lib.store); assert "dashed" in empty.empty.styleSheet(); empty.close()


def test_pending_card_thumbnail_scales_with_the_card(lib):
    tab = teach_tab(lib, 1); p = host(tab, 460, 800)
    narrow = tab.cards[0].canvas.width()
    p.resize(900, 800); app.processEvents()
    wide = tab.cards[0].canvas.width()
    assert theme.CONTROL["lg"] <= narrow < wide <= 176 and tab.cards[0].canvas.width() == tab.cards[0].canvas.height()
    tab.close()


def test_cards_stack_with_even_spacing(lib):
    tab = teach_tab(lib, 3); p = host(tab, 600, 1000)
    tab.scroll.verticalScrollBar().setValue(0)
    gaps = {tab.cards[i + 1].y() - (tab.cards[i].y() + tab.cards[i].height()) for i in range(2)}
    assert gaps == {16}
    tab.close()


# ------------------------------------------------------------------------------------------ dialogs
def settle(dlg, w=None, h=None):
    if w:
        dlg.resize(w, h or dlg.height())
    dlg.show(); app.processEvents()
    return dlg


def row_heights(dlg, *buttons):
    return {b.height() for b in buttons}


@pytest.mark.parametrize("mode", MODES)
def test_finger_dialog_renders_and_buttons_match(mode):
    use(mode); d = settle(FingerDialog(FakeWin()))
    assert distinct(shot(d)) > 6
    bs = (d.b_teach, d.b_reset, d.b_copy, d.b_done)
    assert len({b.height() for b in bs}) == 1 and len({b.width() for b in bs}) == 1
    assert d.b_done.property("kind") == "primary" and not d.b_reset.isEnabled()
    assert "QDialog" not in d.styleSheet()
    d.close()


def test_finger_dialog_disabled_button_is_still_readable_and_switch_is_live():
    use("light"); d = settle(FingerDialog(FakeWin())); light = shot(d); ss = d.b_reset.styleSheet()
    use("dark"); assert d.b_reset.styleSheet() != ss and differ(light, shot(d)) > 0.5
    assert theme.contrast(theme.c("text_faint"), theme.c("surface")) >= 3.0
    d.close()


@pytest.fixture
def libs(tmp_path):
    lb = new_lib(tmp_path, "a")
    lb.add_recorded("Hello", sign_window(11)); lb.add_recorded("Thanks", sign_window(12))
    return lb, new_lib(tmp_path, "b", dictionary=False), tmp_path


@pytest.mark.parametrize("mode", MODES)
def test_export_dialog_renders(mode, libs):
    use(mode); lb = libs[0]; d = settle(hooked(pd.ExportDialog(None, lb, [], None)))
    assert distinct(shot(d)) > 6 and "QDialog" not in d.styleSheet()
    assert len({b.height() for b in (d.b_cancel, d.b_export)}) == 1
    assert d.b_export.property("kind") == "primary" and d.b_cancel.property("kind") is None
    d.close()


@pytest.mark.parametrize("mode", MODES)
def test_import_dialog_renders_with_a_preview(mode, libs):
    use(mode); lb, dest, tmp = libs
    d = settle(hooked(pd.ImportDialog(None, dest)))
    d.open_file(export_file(lb, tmp)); app.processEvents()
    assert d.table.rowCount() >= 2 and d.table.alternatingRowColors() and d.summary.isVisibleTo(d)
    assert d.table.item(0, 2).foreground().color().name() == theme.c(pd.STATUS_TONE["new"])
    assert distinct(shot(d)) > 8
    assert len({b.height() for b in (d.b_cancel, d.b_import)}) == 1 and "QDialog" not in d.styleSheet()
    d.close()


def test_import_dialog_switch_restyles_table_and_banners(libs):
    lb, dest, tmp = libs
    use("light"); d = settle(hooked(pd.ImportDialog(None, dest))); d.open_file(export_file(lb, tmp))
    light = shot(d); fg = d.table.item(0, 2).foreground().color().name()
    use("dark")
    assert d.table.item(0, 2).foreground().color().name() != fg and differ(light, shot(d)) > 0.5
    d.close()


def test_dialogs_fit_a_small_screen_and_scroll(libs):
    lb, dest, tmp = libs
    imp = pd.ImportDialog(None, dest)
    assert imp.width() <= 1366 and imp.height() <= 768 - 100
    exp = pd.ExportDialog(None, lb, [], None)
    assert exp.width() <= 1366 and exp.height() <= 768 - 60
    for d in (imp, exp):
        d.resize(d.minimumWidth(), d.minimumHeight()); settle(d)        # still usable at the minimum: the middle scrolls
        assert d.scroll.isVisibleTo(d) and d.b_cancel.isVisibleTo(d)
        assert d.minimumHeight() <= 480 and d.minimumWidth() <= 640
        d.close()


def test_warning_banners_are_readable_in_both_themes(libs):
    for mode in MODES:
        use(mode)
        d = settle(hooked(pd.ExportDialog(None, libs[0], [], None)))
        banners = [w for w in d.findChildren(QLabel) if "forgotten passphrase" in w.text()]
        assert banners
        fg, bg = sheet_colors(banners[0]); assert theme.contrast(fg, bg) >= 4.5
        d.close()
        s = settle(PD.SetPassphraseDialog())
        fg, bg = sheet_colors(s.warning); assert theme.contrast(fg, bg) >= 4.5 and s.warning.text() == PD.WARNING_TEXT
        s.new.setText("abc"); s.confirm.setText("abd")
        fg, bg = sheet_colors(s.problem); assert s.problem.isVisibleTo(s) and theme.contrast(fg, bg) >= 4.5
        s.close()


@pytest.mark.parametrize("mode", MODES)
def test_passphrase_dialogs_render_and_buttons_match(mode):
    use(mode)
    for d in (PD.SetPassphraseDialog(), PD.SetPassphraseDialog(change=True), PD.TurnOffPassphraseDialog(),
              PD.UnlockDialog(wrong=True)):
        settle(d)
        assert distinct(shot(d)) > 5 and "QDialog" not in d.styleSheet()
        pair = (d.b_cancel, d.b_ok) if hasattr(d, "b_cancel") else (d.b_skip, d.b_ok)
        assert len({b.height() for b in pair}) == 1 and d.b_ok.property("kind") == "primary"
        for field in [getattr(d, n) for n in ("old", "new", "confirm", "field") if getattr(d, n, None) is not None]:
            assert field.width() >= d.width() - 2 * 24 - 4                      # fields use the full width
        d.close()


def test_unlock_dialog_error_banner_restyles_live():
    use("light"); d = settle(PD.UnlockDialog(wrong=True)); ss = d.error.styleSheet(); light = shot(d)
    use("dark"); assert d.error.styleSheet() != ss and differ(light, shot(d)) > 0.5
    d.close()


# ------------------------------------------------------------------------------------------ no literals
@pytest.mark.parametrize("name", FILES)
def test_no_colour_literal_remains(name):
    src = (ROOT / "lingestra" / "app" / name).read_text()
    code = "\n".join(line.split("  # ")[0] for line in src.splitlines())
    assert not HEX.search(code), HEX.findall(code)
    assert not re.search(r"\brgba?\(", code)
    assert not re.search(r"theme\.(BG|CARD|LINE|TEXT|MUTED|PRIMARY|GOOD|BAD|WARN|NAVY|SCREEN)\b", code)
