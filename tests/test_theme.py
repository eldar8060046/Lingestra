"""Design system tests: tokens, contrast, QSS validity, light/dark/system switching, persistence, bindings and
every custom widget in both themes. Never touches the user's real QSettings (a temp path is used)."""
import gc
import re
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings, QStandardPaths, Qt, QtMsgType, qInstallMessageHandler
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGroupBox, QLabel, QLineEdit,
                               QListWidget, QMenu, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton,
                               QSlider, QSpinBox, QSplitter, QTabWidget, QTableWidget, QTextEdit, QTreeWidget,
                               QWidget)

from lingestra.app import theme
from lingestra.app.widgets import (ClarifyPanel, Collapsible, Dots, NavButton, SkeletonCanvas, Switch, TickBox,
                                   CameraView, btn, card, heading, hint, mirror_button, plain_label, set_kind)

_app = QApplication.instance() or QApplication([])
theme.install(_app)                          # the app look (style, palette, QSS) is part of what these tests paint

# Files that must not contain raw colour literals ('#rrggbb', 'rgb(', 'rgba('). theme.py is the only exempt file.
# Every other module of the app is covered (test_lint_list_covers_every_app_module keeps it that way).
LINT_FILES = [f"lingestra/app/{n}.py" for n in (
    "__init__", "__main__", "category_picker", "finger_dialog", "layout_state", "library_tab", "main_window",
    "new_signs_tab", "package_dialogs", "passphrase_dialogs", "qt_clipboard", "recordings_panel", "stage", "widgets",
    "worker")]
ROOT = Path(__file__).resolve().parents[1]
STYLE_WARNING = re.compile(r"stylesheet|style sheet|could not parse|unknown (property|pseudo|attribute)|unknown error", re.I)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Own QSettings location + restore the manager afterwards."""
    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(fmt, QSettings.UserScope, str(tmp_path))
    m = theme.manager
    saved = (m._mode, m._loaded, m._hook)
    m._loaded = True
    m.set_mode("light", persist=False)
    yield
    m._mode, m._loaded, m._hook = saved
    m._mode = "system"
    m.refresh()
    default = QStandardPaths.writableLocation(QStandardPaths.GenericConfigLocation)
    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(fmt, QSettings.UserScope, default)


def both(fn):
    return pytest.mark.parametrize("mode", ["light", "dark"])(fn)


# ------------------------------------------------------------------------------------------------ tokens
def test_palettes_have_identical_complete_key_sets():
    assert set(theme.PALETTES) == {"light", "dark"}
    assert set(theme.PALETTES["light"]) == set(theme.PALETTES["dark"]) == set(theme.TOKEN_NAMES)
    required = ("bg surface surface_alt surface_hover border border_strong text text_muted text_faint on_primary primary "
                "primary_hover primary_press primary_tint primary_text success success_tint success_text warning "
                "warning_tint warning_text danger danger_tint danger_text info_tint info_text selection focus_ring "
                "sidebar_bg sidebar_text sidebar_hover sidebar_active stage_bg stage_text overlay scrim badge_mine "
                "skeleton_body skeleton_left skeleton_right skeleton_head handle").split()
    assert not [k for k in required if k not in theme.TOKEN_NAMES]


@both
def test_token_values_are_valid_colours(mode):
    for k, v in theme.PALETTES[mode].items():
        assert re.fullmatch(r"#[0-9a-f]{6}", v) or (k in ("overlay", "scrim") and re.fullmatch(r"rgba\(\d+, \d+, \d+, \d+\)", v)), (k, v)
    assert QColor(theme.PALETTES[mode]["bg"]).isValid()


@both
def test_contrast_pairs_meet_wcag_in_every_theme(mode):
    pal = theme.PALETTES[mode]
    bad = [(a, b, round(theme.contrast(pal[a], pal[b]), 2), need) for a, b, need in theme.CONTRAST_PAIRS
           if theme.contrast(pal[a], pal[b]) < need]
    assert not bad, f"{mode}: {bad}"


def test_contrast_pairs_only_use_known_tokens_and_cover_all_fills():
    names = set(theme.TOKEN_NAMES)
    assert all(a in names and b in names for a, b, _ in theme.CONTRAST_PAIRS)
    covered = {b for _, b, _ in theme.CONTRAST_PAIRS}
    for fill in ("primary", "success", "warning", "danger", "badge_mine", "sidebar_active", "stage_bg", "primary_tint"):
        assert fill in covered


def test_contrast_function_reference_values():
    assert theme.contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert theme.contrast("#777777", "#777777") == pytest.approx(1.0)


def test_dark_is_a_real_dark_theme_not_pure_black_or_white():
    d, l = theme.PALETTES["dark"], theme.PALETTES["light"]
    assert theme.contrast(d["bg"], d["text"]) > 10
    assert d["bg"] not in ("#000000",) and d["text"] not in ("#ffffff",)
    # layered surfaces get lighter towards the viewer
    lum = lambda h: sum(int(h[i:i + 2], 16) for i in (1, 3, 5))
    assert lum(d["bg"]) < lum(d["surface"]) < lum(d["surface_alt"]) < lum(d["surface_hover"])
    assert lum(l["bg"]) < lum(l["surface"]) + 1


def test_scales():
    assert theme.SPACE == (4, 8, 12, 16, 24, 32)
    assert theme.RADIUS == {"sm": 6, "md": 10, "lg": 14, "pill": 999}
    assert theme.CONTROL == {"sm": 32, "md": 40, "lg": 48}
    assert theme.FONT == {"caption": 12, "body": 14, "body_lg": 15, "title": 17, "h2": 20, "h1": 26}
    assert theme.BASE_PX == 15 and "Inter" in theme.FONT_FAMILIES


# ------------------------------------------------------------------------------------------------ accessors
def test_c_qc_rgba_follow_the_active_theme():
    assert theme.c("primary") == theme.PALETTES["light"]["primary"]
    assert theme.qc("primary") == QColor(theme.PALETTES["light"]["primary"])
    theme.manager.set_mode("dark", persist=False)
    assert theme.c("primary") == theme.PALETTES["dark"]["primary"]
    assert theme.rgba("text", 0.5).startswith("rgba(") and theme.rgba("text", 0.5).endswith(",128)")
    assert theme.qc("overlay").alpha() == 170
    assert theme.c("#abcdef") == "#abcdef"
    with pytest.raises(KeyError):
        theme.c("nope")


def test_legacy_names_follow_the_theme_dynamically():
    legacy = {"BG": "bg", "CARD": "surface", "LINE": "border", "TEXT": "text", "MUTED": "text_muted",
              "PRIMARY": "primary", "GOOD": "success", "GOOD_BG": "success_tint", "WARN": "warning",
              "WARN_BG": "warning_tint", "BAD": "danger", "BAD_BG": "danger_tint", "INFO_BG": "info_tint",
              "NAVY": "sidebar_bg", "SCREEN": "stage_bg"}
    for mode in ("light", "dark"):
        theme.manager.set_mode(mode, persist=False)
        for old, tok in legacy.items():
            assert getattr(theme, old) == theme.PALETTES[mode][tok], (mode, old)
    assert theme.PRIMARY_DARK
    theme.manager.set_mode("light", persist=False)
    assert theme.PRIMARY_DARK == "#1d4ed8"            # the value the old tests / PILL rely on
    with pytest.raises(AttributeError):
        theme.NOT_A_NAME
    from lingestra.app.theme import PRIMARY            # from-import goes through __getattr__ as well
    assert PRIMARY == theme.c("primary")


def test_stylesheet_is_rebuilt_for_the_current_theme_on_every_access():
    light = theme.STYLESHEET
    theme.manager.set_mode("dark", persist=False)
    dark = theme.STYLESHEET
    assert light != dark and theme.PALETTES["light"]["surface"] in light and theme.PALETTES["dark"]["surface"] in dark


def test_fmt_placeholders():
    t = theme.PALETTES["light"]
    assert theme.fmt("color:{text};x:{nope}") == f"color:{t['text']};x:{{nope}}"
    assert theme.fmt("{primary@50}").startswith("rgba(") and theme.fmt("{primary@50}").endswith(",128)")
    assert theme.fmt("{radius_md}px {h_lg} {fs_body} {space_16}") == "10px 48 14 16"
    assert theme.fmt("QLabel{color:{text};}", "dark") == f"QLabel{{color:{theme.PALETTES['dark']['text']};}}"


# ------------------------------------------------------------------------------------------------ QSS
def _collect_qt_messages():
    msgs = []
    qInstallMessageHandler(lambda t, c, m: msgs.append((t, m)))
    return msgs


def _sample_widgets():
    ws = []
    for cls in (QPushButton, QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox,
                QRadioButton, QListWidget, QTreeWidget, QTableWidget, QSlider, QProgressBar, QGroupBox, QTabWidget,
                QSplitter, QLabel, QDialog, QMenu):
        ws.append(cls())
    for kind in ("", "primary", "good", "warn", "danger", "chip", "seg", "link"):
        b = QPushButton("x"); b.setProperty("kind", kind); b.setCheckable(True); ws.append(b)
    return ws


@both
def test_qss_builds_without_qt_warnings(mode):
    msgs = _collect_qt_messages()
    try:
        theme.manager.set_mode(mode, persist=False)
        theme.install(_app)
        assert _app.styleSheet() == theme.build_qss(mode)
        ws = _sample_widgets()
        for w in ws:
            w.ensurePolished(); w.show(); w.grab()
        _app.processEvents()
        # a window-level copy of the sheet must parse as well
        probe = QWidget(); probe.setStyleSheet(theme.build_qss(mode)); probe.ensurePolished()
    finally:
        qInstallMessageHandler(None)
    bad = [m for t, m in msgs if STYLE_WARNING.search(m)]
    assert not bad, bad[:5]
    assert len(ws) > 25                                  # the sample really covered many widget classes


def test_qss_covers_the_required_widgets_and_selectors():
    q = theme.build_qss("dark")
    for sel in ("QToolTip", "QMenu", "QGroupBox", "QProgressBar", "QSlider", "QCheckBox::indicator", "QRadioButton::indicator",
                "QSplitter::handle", "QDockWidget::title", "QMainWindow::separator", "QDialog", "QMessageBox",
                "QProgressDialog", "QTabWidget::pane", "QTabBar::tab", "QScrollBar", "QComboBox QAbstractItemView",
                "QTableView", "QTreeView" if "QTreeView" in q else "QAbstractItemView", "QLineEdit", "QPlainTextEdit",
                "QSpinBox", "QFrame#card", "QFrame#softcard", "QFrame#warncard", "QFrame#sidebar", "QWidget#page"):
        assert sel in q, sel
    for kind in ("primary", "good", "warn", "danger", "chip", "seg", "link"):
        assert f'QPushButton[kind="{kind}"]' in q
    assert "{" not in re.sub(r"\{[^{}]*\}", "", q), "unbalanced braces"
    assert not re.search(r"\{[a-z_0-9@]+\}", q), "an unreplaced token placeholder is left in the QSS"
    assert "url(" in q                                   # check / radio / arrow images were generated


def test_disabled_buttons_stay_legible():
    for mode in ("light", "dark"):
        t = theme.PALETTES[mode]
        assert theme.contrast(t["text_faint"], t["surface_alt"]) >= 3.0


def test_install_is_idempotent_and_applies_style_palette_qss_font():
    theme.install(_app); theme.install(_app)
    assert _app.style().name().lower() in ("fusion", "")          # '' = the QSS proxy around Fusion
    assert _app.style().baseStyle().name().lower() == "fusion" if hasattr(_app.style(), "baseStyle") else True
    assert _app.palette().window().color() == QColor(theme.c("bg"))
    assert _app.palette().text().color() == QColor(theme.c("text"))
    assert _app.palette().base().color() == QColor(theme.c("surface"))
    assert _app.styleSheet() == theme.build_qss()
    assert _app.font().pixelSize() == theme.FONT["body"]
    assert _app.font().families()[:2] == theme.FONT_FAMILIES[:2]
    theme.install(None)                                   # no QApplication: harmless


def test_theme_switch_swaps_the_application_palette_and_qss():
    theme.install(_app)
    theme.manager.set_mode("dark", persist=False)
    assert _app.palette().window().color() == QColor(theme.PALETTES["dark"]["bg"])
    assert theme.PALETTES["dark"]["surface"] in _app.styleSheet()
    theme.manager.set_mode("light", persist=False)
    assert _app.palette().window().color() == QColor(theme.PALETTES["light"]["bg"])


def test_parentless_dialog_inherits_the_application_theme():
    theme.install(_app)
    for mode in ("light", "dark"):
        theme.manager.set_mode(mode, persist=False)
        d = QDialog(); d.resize(80, 60); d.show()
        assert d.grab().toImage().pixelColor(2, 2) == QColor(theme.PALETTES[mode]["bg"])
        d.close()


# ------------------------------------------------------------------------------------------------ manager
def test_set_mode_changes_effective_and_emits_once_per_change():
    seen = []
    theme.manager.changed.connect(seen.append)
    try:
        theme.manager.set_mode("dark", persist=False)
        theme.manager.set_mode("dark", persist=False)
        theme.manager.set_mode("light", persist=False)
    finally:
        theme.manager.changed.disconnect(seen.append)
    assert seen == ["dark", "light"]
    assert theme.manager.mode == "light" and theme.manager.effective == "light"
    with pytest.raises(ValueError):
        theme.manager.set_mode("sepia")


def test_system_mode_follows_the_colour_scheme_and_falls_back_to_light(monkeypatch):
    scheme = {"v": Qt.ColorScheme.Dark}
    monkeypatch.setattr(theme.manager, "_system_scheme", lambda: scheme["v"])
    theme.manager.set_mode("system", persist=False)
    assert theme.manager.mode == "system" and theme.manager.effective == "dark"
    seen = []
    theme.manager.changed.connect(seen.append)
    try:
        scheme["v"] = Qt.ColorScheme.Light; theme.manager._on_scheme(scheme["v"])
        assert theme.manager.effective == "light"
        scheme["v"] = Qt.ColorScheme.Unknown; theme.manager._on_scheme(scheme["v"])
        assert theme.manager.effective == "light"                    # unknown -> light (and no flicker)
        scheme["v"] = Qt.ColorScheme.Dark; theme.manager._on_scheme(scheme["v"])
        assert theme.manager.effective == "dark" and theme.PRIMARY == theme.PALETTES["dark"]["primary"]
    finally:
        theme.manager.changed.disconnect(seen.append)
    assert seen == ["light", "dark"]
    theme.manager.set_mode("light", persist=False)                    # an explicit choice ignores the OS
    scheme["v"] = Qt.ColorScheme.Dark; theme.manager._on_scheme(scheme["v"])
    assert theme.manager.effective == "light"


def test_system_scheme_exception_falls_back_to_light(monkeypatch):
    def boom():
        raise RuntimeError("platform broke")
    monkeypatch.setattr(theme.manager, "_system_scheme", boom)
    theme.manager.set_mode("system", persist=False)
    assert theme.manager.effective == "light"


def test_persistence_round_trip_through_qsettings():
    theme.manager.set_mode("dark")                                    # persist=True
    assert QSettings("Lingestra", "Lingestra").value("ui/theme") == "dark"
    theme.manager._mode, theme.manager._loaded = "system", False      # a fresh process
    theme.manager.load()
    assert theme.manager.mode == "dark"
    QSettings("Lingestra", "Lingestra").setValue("ui/theme", "garbage")
    theme.manager._mode, theme.manager._loaded = "system", False
    theme.manager.load()
    assert theme.manager.mode == "system"


def test_persist_false_does_not_write_and_hook_is_called_on_persist():
    got = []
    theme.manager.set_persist_hook(got.append)
    theme.manager.set_mode("dark", persist=False)
    assert got == [] and QSettings("Lingestra", "Lingestra").value("ui/theme") is None
    theme.manager.set_mode("light")
    assert got == ["light"] and QSettings("Lingestra", "Lingestra").value("ui/theme") == "light"
    theme.manager.set_persist_hook(lambda m: 1 / 0)                   # a broken hook never breaks the switch
    theme.manager.set_mode("dark")
    assert theme.manager.effective == "dark"


# ------------------------------------------------------------------------------------------------ bind / style
def test_bind_runs_now_and_on_every_change():
    w = QWidget(); calls = []
    theme.bind(w, lambda x: calls.append((x is w, theme.manager.effective)))
    assert calls == [(True, "light")]
    theme.manager.set_mode("dark", persist=False)
    theme.manager.set_mode("light", persist=False)
    assert calls == [(True, "light"), (True, "dark"), (True, "light")]


def _settled_bound_count():
    gc.collect(); theme.manager._run_binds()
    return theme.manager.bound_count()


def test_bind_is_weak_and_cleaned_up_when_the_widget_is_destroyed():
    before = _settled_bound_count()
    w = QWidget(); theme.bind(w, lambda x: None)
    assert theme.manager.bound_count() == before + 1
    del w; gc.collect()
    assert theme.manager.bound_count() == before
    # a C++-deleted widget that Python still references is skipped, not crashed on
    w2 = QWidget(); calls = []
    theme.bind(w2, lambda x: calls.append(1))
    from shiboken6 import delete
    delete(w2)
    theme.manager.set_mode("dark", persist=False)
    assert calls == [1]
    assert _settled_bound_count() == before


def test_a_failing_bind_does_not_stop_the_others(capsys):
    a, b = QWidget(), QWidget(); hit = []
    theme.bind(a, lambda x: 1 / 0 if hit else None)
    theme.bind(b, lambda x: hit.append(1))
    theme.manager.set_mode("dark", persist=False)
    assert hit == [1, 1]
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_style_formats_tokens_and_follows_the_theme():
    w = QLabel("x")
    theme.style(w, "background:{surface}; border:1px solid {border}")
    t = theme.PALETTES["light"]
    assert w.styleSheet() == f"background:{t['surface']}; border:1px solid {t['border']}"
    theme.manager.set_mode("dark", persist=False)
    d = theme.PALETTES["dark"]
    assert w.styleSheet() == f"background:{d['surface']}; border:1px solid {d['border']}"
    theme.style(w, "color:{text}")                                    # replaces the template, no duplicate binding
    assert w.styleSheet() == f"color:{d['text']}"
    theme.manager.set_mode("light", persist=False)
    assert w.styleSheet() == f"color:{t['text']}"


def test_style_without_tokens_is_plain_and_not_bound():
    before = _settled_bound_count()
    w = QLabel("x"); theme.style(w, "font-size:14px;")
    assert w.styleSheet() == "font-size:14px;" and theme.manager.bound_count() == before


def test_plain_label_accepts_tokens_and_raw_strings():
    a = plain_label("a", style="color:{danger_text};"); b = plain_label("b", style="color:red;")
    assert theme.PALETTES["light"]["danger_text"] in a.styleSheet() and "color:red" in b.styleSheet()
    theme.manager.set_mode("dark", persist=False)
    assert theme.PALETTES["dark"]["danger_text"] in a.styleSheet() and "color:red" in b.styleSheet()
    assert a.textFormat() == Qt.PlainText


def test_heading_and_hint_use_tokens_and_still_take_raw_colours():
    h, k = heading("H"), hint("k")
    assert theme.c("text") in h.styleSheet() and theme.c("text_muted") in k.styleSheet()
    assert "color:danger_text" not in heading("H", color="danger_text").styleSheet()
    assert theme.c("danger_text") in heading("H", color="danger_text").styleSheet()
    assert "#123456" in heading("H", color="#123456").styleSheet()
    theme.manager.set_mode("dark", persist=False)
    assert theme.c("text") in h.styleSheet()


# ------------------------------------------------------------------------------------------------ icons
def _opaque_colors(pm):
    img = pm.toImage(); out = set()
    for y in range(0, img.height(), 2):
        for x in range(0, img.width(), 2):
            c = img.pixelColor(x, y)
            if c.alpha() > 250:
                out.add(c.name())
    return out


def test_icon_resolves_the_colour_at_call_time_and_recolours():
    a = theme.icon("check", "text", 40)
    theme.manager.set_mode("dark", persist=False)
    b = theme.icon("check", "text", 40)
    assert theme.PALETTES["light"]["text"] in _opaque_colors(a)
    assert theme.PALETTES["dark"]["text"] in _opaque_colors(b)
    assert a.size() == b.size() and a.deviceIndependentSize().width() == 40
    assert "#ff0000" in _opaque_colors(theme.icon("check", "#ff0000", 40))


def test_icon_keeps_the_legacy_positional_signature_and_draws_every_name():
    pm = theme.icon("mirror", 28, "#ffffff")
    assert pm.deviceIndependentSize().width() == 28 and "#ffffff" in _opaque_colors(pm)
    tile = theme.icon("talk", 56, "#ffffff", bg=theme.c("primary"))
    assert theme.c("primary") in _opaque_colors(tile)
    for name in "talk signs teach settings help mirror camera toggle send check hand".split():
        assert _opaque_colors(theme.icon(name, "text", 32)), name


def test_button_icon_follows_the_theme():
    b = btn("Go", "primary", icon_name="check")
    on = _opaque_colors(b.icon().pixmap(28, 28))
    assert theme.PALETTES["light"]["on_primary"] in on
    n = btn("Plain", icon_name="check")
    assert theme.PALETTES["light"]["text"] in _opaque_colors(n.icon().pixmap(28, 28))
    theme.manager.set_mode("dark", persist=False)
    assert theme.PALETTES["dark"]["text"] in _opaque_colors(n.icon().pixmap(28, 28))
    set_kind(n, "primary")
    assert theme.PALETTES["dark"]["on_primary"] in _opaque_colors(n.icon().pixmap(28, 28))


# ------------------------------------------------------------------------------------------------ widgets
def _lm():
    rng = np.random.default_rng(3)
    lm = rng.random((67, 3)).astype(np.float32)
    lm[:, 0] = 0.25 + lm[:, 0] * 0.5; lm[:, 1] = 0.15 + lm[:, 1] * 0.7
    return np.stack([lm, lm])


def _mk_canvas():
    s = SkeletonCanvas(); s.resize(300, 300); s.set_frames(_lm()); return s


def _mk_camera():
    v = CameraView(); v.resize(480, 360); v.update_view(None, _lm()[0]); return v


def _mk_switch_on():
    s = Switch(True); return s


def _mk_tick():
    t = TickBox("Tick me"); t.setChecked(True); t.resize(140, 30); return t


def _mk_collapsible():
    c = Collapsible("More"); c.body_layout.addWidget(QLabel("inside")); c.set_open(True); return c


def _mk_nav():
    n = NavButton("talk", "Talk"); n.setChecked(True); n.set_badge(4); n.resize(170, 60); return n


def _mk_nav_off():
    n = NavButton("signs", "Signs"); n.resize(170, 60); return n


def _mk_dots():
    d = Dots(); d.set_level(2); return d


def _mk_mirror():
    m = mirror_button(); m.setChecked(True); return m


def _mk_clarify():
    c = ClarifyPanel(); c.show_candidates([("Mother", .5), ("Father", .3)]); c.set_finger(3); c.resize(700, 260); return c


def _mk_card():
    c = card("card"); c.resize(200, 80); return c


def _mk_btn(kind):
    return lambda: btn("Button", kind, icon_name="check")


FACTORIES = {"canvas": _mk_canvas, "camera": _mk_camera, "switch": _mk_switch_on, "tickbox": _mk_tick,
             "collapsible": _mk_collapsible, "nav": _mk_nav, "nav_off": _mk_nav_off, "dots": _mk_dots,
             "mirror": _mk_mirror, "clarify": _mk_clarify, "card": _mk_card,
             "heading": lambda: heading("Heading"), "hint": lambda: hint("A hint"),
             "label": lambda: plain_label("Plain", style="color:{danger_text};")}
FACTORIES.update({f"btn_{k or 'default'}": _mk_btn(k) for k in ("", "primary", "good", "warn", "danger", "chip", "seg", "link")})


def _grab(w):
    w.show(); _app.processEvents()
    img = w.grab().toImage().convertToFormat(img_fmt())
    return img


def img_fmt():
    from PySide6.QtGui import QImage
    return QImage.Format_RGB32


def _arr(img):
    ptr = img.constBits()
    return np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width()].copy()


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_widget_constructs_paints_and_restyles_between_themes(name):
    theme.manager.set_mode("light", persist=False)
    w = FACTORIES[name]()
    light = _arr(_grab(w))
    assert len({tuple(p) for p in light.reshape(-1, 4)[::7]}) > 1, "blank in light"
    theme.manager.set_mode("dark", persist=False)           # same instance, no restart
    dark = _arr(_grab(w))
    assert len({tuple(p) for p in dark.reshape(-1, 4)[::7]}) > 1, "blank in dark"
    assert light.shape == dark.shape and not np.array_equal(light, dark), "did not repaint on theme change"
    theme.manager.set_mode("light", persist=False)
    assert np.array_equal(_arr(_grab(w)), light), "light is not restored exactly"
    w.close()


def test_skeleton_canvas_draws_the_figure_in_both_themes_with_slim_strokes():
    for mode in ("light", "dark"):
        theme.manager.set_mode(mode, persist=False)
        s = _mk_canvas(); s.show()
        arr = _arr(s.grab().toImage().convertToFormat(img_fmt()))
        bg = arr[2, 150].copy()
        drawn = (np.abs(arr.astype(int) - bg.astype(int)).sum(axis=2) > 60).mean()
        assert 0.005 < drawn < 0.25, (mode, drawn)
        s.close()
    big = SkeletonCanvas(); big.resize(1200, 1200); big.set_frames(_lm()); big.show()
    small = _mk_canvas(); small.show()
    frac = lambda w: (np.abs(_arr(w.grab().toImage().convertToFormat(img_fmt())).astype(int)
                             - np.array(_arr(w.grab().toImage().convertToFormat(img_fmt()))[2, 2]).astype(int)).sum(axis=2) > 60).mean()
    assert frac(big) < frac(small) * 1.2                         # strokes do not get thicker relative to the canvas


def test_skeleton_uses_the_theme_stage_colour():
    for mode in ("light", "dark"):
        theme.manager.set_mode(mode, persist=False)
        s = SkeletonCanvas(); s.resize(120, 120); s.show()
        assert s.grab().toImage().pixelColor(60, 60) == QColor(theme.c("stage_bg"))
        v = CameraView(); v.update_view(None, None)
        assert v.styleSheet().count(theme.c("stage_bg")) == 1


def test_switch_on_is_the_accent_colour_not_green():
    s = Switch(True); s.show()
    img = s.grab().toImage()
    assert img.pixelColor(8, 16) == QColor(theme.c("primary"))
    theme.manager.set_mode("dark", persist=False)
    assert s.grab().toImage().pixelColor(8, 16) == QColor(theme.c("primary"))
    s.setChecked(False)
    assert s.grab().toImage().pixelColor(50, 16) == QColor(theme.c("border_strong"))


def test_mirror_button_on_state_uses_primary():
    m = mirror_button(); m.setChecked(True)
    assert theme.c("primary") in m.styleSheet() and "#16a34a" not in m.styleSheet()
    assert m.text() == "Mirror: On"
    theme.manager.set_mode("dark", persist=False)
    assert theme.c("primary") in m.styleSheet()


def test_clarify_panel_keeps_the_5px_highlight_and_restyles():
    c = ClarifyPanel(); c.show_candidates([("Mother", .5), ("Father", .3)])
    assert c.word_btns[0].minimumHeight() >= 56 and c.b_skip.minimumHeight() >= 56
    c.set_finger(4)
    assert "5px solid" in c.word_btns[1].styleSheet() and "5px solid" not in c.word_btns[0].styleSheet()
    assert theme.c("warning") in c.word_btns[1].styleSheet()
    theme.manager.set_mode("dark", persist=False)
    assert "5px solid" in c.word_btns[1].styleSheet() and theme.c("warning") in c.word_btns[1].styleSheet()
    assert theme.c("warning_text") in c.title.styleSheet()
    c.set_finger(0)
    assert not any("5px solid" in b.styleSheet() for b in c.word_btns + [c.b_skip, c.b_retry])


def test_tickbox_looks_like_the_qss_check_box():
    theme.install(_app)
    for mode in ("light", "dark"):
        theme.manager.set_mode(mode, persist=False)
        for checked in (False, True):
            a, b = QCheckBox("Option"), TickBox("Option")
            for w in (a, b):
                w.setChecked(checked); w.resize(160, 30); w.show()
            ia = _arr(a.grab().toImage().convertToFormat(img_fmt()))[4:26, 0:22].astype(int)
            ib = _arr(b.grab().toImage().convertToFormat(img_fmt()))[4:26, 0:22].astype(int)
            assert np.abs(ia - ib).mean() < (3 if not checked else 12), (mode, checked, np.abs(ia - ib).mean())
            a.close(); b.close()


def test_widgets_hold_no_stale_colour_after_many_switches():
    w = _mk_clarify()
    for _ in range(3):
        theme.manager.set_mode("dark", persist=False); theme.manager.set_mode("light", persist=False)
    assert theme.c("warning_text") in w.title.styleSheet()


# ------------------------------------------------------------------------------------------------ lint
@pytest.mark.parametrize("rel", LINT_FILES)
def test_no_raw_colour_literals_outside_theme_py(rel):
    src = (ROOT / rel).read_text()
    hits = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|\brgba?\s*\(", src)
    assert not hits, f"{rel} has raw colour literals {hits[:5]}: use theme tokens"


def test_lint_list_covers_every_app_module():
    on_disk = {f"lingestra/app/{p.name}" for p in (ROOT / "lingestra" / "app").glob("*.py")} - {"lingestra/app/theme.py"}
    assert on_disk == set(LINT_FILES), sorted(on_disk ^ set(LINT_FILES))


def test_lint_list_is_sane():
    assert LINT_FILES and all((ROOT / f).exists() for f in LINT_FILES)
    assert "lingestra/app/theme.py" not in LINT_FILES
