"""Lingestra design system: semantic colour tokens (light + dark), spacing / radius / size scales, the global
Qt stylesheet and palette built from them, a light / dark / system switch, and small drawn icons.

THE CONTRACT (other modules build on this; keep it stable)
==========================================================
Colours (resolved at CALL time, so they always follow the active theme)
    c(name)              -> '#rrggbb' (or an 'rgba(r,g,b,a)' string for the two translucent tokens 'overlay'/'scrim')
    qc(name)             -> QColor
    rgba(name, alpha)    -> 'rgba(r,g,b,a)' for QSS; alpha is a float 0..1 (0.4 = 40 %)
    tokens()             -> dict of all colour tokens of the active theme
    contrast(fg, bg)     -> WCAG contrast ratio of two '#rrggbb' strings

Switching / reacting
    manager              QObject singleton. Signal changed(str) fires with the new EFFECTIVE theme ('light'|'dark')
                         AFTER the application palette + stylesheet were swapped and every bind() callback ran.
                         manager.mode  in {'system','light','dark'}   (what the user chose)
                         manager.effective in {'light','dark'}        (what is shown; 'system' follows the OS
                                                                       colour scheme, Unknown falls back to light)
                         manager.set_mode(mode, persist=True)         persist=True writes QSettings('Lingestra',
                                                                       'Lingestra') key 'ui/theme' and calls the hook
                         manager.set_persist_hook(fn)                 fn(mode) is called on every persisted change
                                                                       (mirror it into the app settings dict)
                         manager.refresh()                            re-read the OS scheme (called automatically)
    install(app)         call once after creating the QApplication (idempotent): Fusion style, palette from the
                         tokens, application-wide QSS (so every dialog, even parentless, inherits it), app font.
    bind(widget, fn)     run fn(widget) now and again on every theme change. The widget is referenced weakly and the
                         binding disappears with it. Use it for anything that bakes a colour: icons, pixmaps, QSS.
    style(widget, qss)   bind() that does widget.setStyleSheet(fmt(qss)); calling it again replaces the template.
    fmt(template)        substitute tokens once (no binding): '{surface}' -> '#ffffff'; '{primary@40}' -> rgba at 40 %.
                         Placeholders are {colour_token}, {colour_token@percent}, {radius_sm|md|lg|pill},
                         {h_sm|md|lg}, {fs_caption|body|body_lg|title|h2|h1}, {space_4|8|12|16|24|32}; numbers have
                         no unit (write '{radius_md}px'). Unknown braces (QSS blocks) are left alone, so raw QSS works.
                         NB radius_pill (999) is for painting; QSS drops radii above half the widget height.
    icon(name, color='text', size=24, bg=None)   QPixmap; color/bg are tokens or '#hex'. The legacy positional order
                         icon(name, size, color, bg) is still understood. Re-run it from a bind() to recolour.

Scales (plain data)
    SPACE (4,8,12,16,24,32)   RADIUS {sm:6, md:10, lg:14, pill:999}   CONTROL {sm:32, md:40, lg:48}
    FONT {caption:12, body:14, body_lg:15, title:17, h2:20, h1:26} (px)   FONT_FAMILIES   make_font(px, bold)

Legacy constants (BG, CARD, LINE, TEXT, MUTED, PRIMARY, PRIMARY_DARK, GOOD, GOOD_BG, WARN, WARN_BG, BAD, BAD_BG,
INFO_BG, NAVY, SCREEN, STYLESHEET) still work through a module __getattr__ and return the CURRENT theme's value on
every access (STYLESHEET is rebuilt per access). New code should use c('token') instead. BASE_PX is a plain int.

Colour tokens (identical key set in PALETTES['light'] and ['dark'])
    surfaces   bg surface surface_alt surface_hover border border_strong
    text       text text_muted text_faint(placeholder/disabled/unchecked borders, >= 3:1) on_primary(text on any fill)
    accent     primary primary_hover primary_press primary_tint primary_text   (the ONE accent = selected / active)
    states     success/_tint/_text  warning/_tint/_text  danger/_tint/_text  info_tint info_text   (state only,
               never 'selected')
    chrome     selection (text selection) focus_ring sidebar_bg sidebar_text sidebar_hover sidebar_active handle
               (splitter grip) stage_bg stage_text (camera / skeleton canvas) overlay scrim (translucent rgba)
               badge_mine skeleton_body skeleton_left skeleton_right skeleton_head
CONTRAST_PAIRS lists every (foreground, background, minimum ratio) that tests/test_theme.py enforces in both themes.
"""
import atexit
import re
import shutil
import tempfile
import weakref
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPalette, QPen, QPixmap,
                           QPolygonF)

try:                                        # PySide6 always ships shiboken6; guard anyway
    from shiboken6 import isValid as _is_valid
except Exception:                           # pragma: no cover
    _is_valid = lambda o: True

# --------------------------------------------------------------------------------------------- scales
SPACE = (4, 8, 12, 16, 24, 32)
RADIUS = {"sm": 6, "md": 10, "lg": 14, "pill": 999}
CONTROL = {"sm": 32, "md": 40, "lg": 48}
FONT = {"caption": 12, "body": 14, "body_lg": 15, "title": 17, "h2": 20, "h1": 26}
FONT_FAMILIES = ["Inter", "Segoe UI", "SF Pro Text", "Noto Sans", "Ubuntu", "Helvetica Neue", "Arial", "sans-serif"]
BASE_PX = 15                                # legacy

# --------------------------------------------------------------------------------------------- colour tokens
PALETTES = {
    "light": dict(
        bg="#f3f5f9", surface="#ffffff", surface_alt="#f7f9fc", surface_hover="#eceff5",
        border="#e1e6ee", border_strong="#c6cedb",
        text="#1b2434", text_muted="#586377", text_faint="#778398", on_primary="#ffffff",
        primary="#2563eb", primary_hover="#1d4ed8", primary_press="#1e40af", primary_tint="#e6eefe",
        primary_text="#1d4ed8",
        success="#15803d", success_tint="#dcf5e4", success_text="#166534",
        warning="#b45309", warning_tint="#fdf0cd", warning_text="#8a3d08",
        danger="#d02323", danger_tint="#fde4e4", danger_text="#b01c1c",
        info_tint="#dfeafc", info_text="#1e429f",
        selection="#c7dafc", focus_ring="#3b7bf0",
        sidebar_bg="#18202f", sidebar_text="#cfd6e3", sidebar_hover="#273247", sidebar_active="#2563eb",
        stage_bg="#0f172a", stage_text="#e2e8f0",
        overlay="rgba(15, 23, 42, 150)", scrim="rgba(15, 23, 42, 120)",
        badge_mine="#7c3aed",
        skeleton_body="#4fd1c5", skeleton_left="#90cdf4", skeleton_right="#f6ad55", skeleton_head="#cbd5e0",
        handle="#cfd6e2"),
    "dark": dict(
        bg="#10141d", surface="#171c28", surface_alt="#1c2230", surface_hover="#242c3d",
        border="#283042", border_strong="#3a455c",
        text="#e4e8f0", text_muted="#9aa5b9", text_faint="#6e7b92", on_primary="#f8fafc",
        primary="#3563d1", primary_hover="#3a69d9", primary_press="#2c52b0", primary_tint="#1d2b4d",
        primary_text="#8fb2ff",
        success="#1f7a45", success_tint="#15301f", success_text="#6fdc9c",
        warning="#b45309", warning_tint="#33260f", warning_text="#f3b45a",
        danger="#c53030", danger_tint="#38191c", danger_text="#ff9a9a",
        info_tint="#17294a", info_text="#9cc0ff",
        selection="#2c4378", focus_ring="#5b8def",
        sidebar_bg="#0b0f17", sidebar_text="#c3cbd9", sidebar_hover="#1a2233", sidebar_active="#3563d1",
        stage_bg="#090d14", stage_text="#e2e8f0",
        overlay="rgba(4, 7, 12, 170)", scrim="rgba(0, 0, 0, 150)",
        badge_mine="#7a45d6",
        skeleton_body="#45c2b7", skeleton_left="#7fb8e6", skeleton_right="#e8a14c", skeleton_head="#b8c2d0",
        handle="#323c52"),
}
TOKEN_NAMES = tuple(PALETTES["light"])
_TRANSLUCENT = ("overlay", "scrim")

# (foreground, background, minimum WCAG ratio): text on fills >= 4.5, UI parts / faint text >= 3
CONTRAST_PAIRS = [
    ("text", "bg", 4.5), ("text", "surface", 4.5), ("text", "surface_alt", 4.5), ("text", "surface_hover", 4.5),
    ("text_muted", "bg", 4.5), ("text_muted", "surface", 4.5), ("text_muted", "surface_alt", 4.5),
    ("text_muted", "surface_hover", 4.5), ("text_muted", "primary_tint", 4.5),
    ("text_faint", "surface", 3.0), ("text_faint", "bg", 3.0), ("text_faint", "surface_alt", 3.0),
    ("on_primary", "primary", 4.5), ("on_primary", "primary_hover", 4.5), ("on_primary", "primary_press", 4.5),
    ("on_primary", "success", 4.5), ("on_primary", "warning", 4.5), ("on_primary", "danger", 4.5),
    ("on_primary", "badge_mine", 4.5), ("on_primary", "sidebar_active", 4.5),
    ("primary_text", "surface", 4.5), ("primary_text", "bg", 4.5), ("primary_text", "primary_tint", 4.5),
    ("primary_text", "surface_hover", 4.5), ("text", "primary_tint", 4.5), ("text", "selection", 4.5),
    ("success_text", "success_tint", 4.5), ("success_text", "surface", 4.5),
    ("warning_text", "warning_tint", 4.5), ("warning_text", "surface", 4.5),
    ("danger_text", "danger_tint", 4.5), ("danger_text", "surface", 4.5), ("danger_text", "surface_hover", 4.5),
    ("info_text", "info_tint", 4.5),
    ("text", "warning_tint", 4.5), ("text_muted", "warning_tint", 4.5), ("text", "info_tint", 4.5),
    ("text_muted", "info_tint", 4.5), ("text", "success_tint", 4.5), ("text", "danger_tint", 4.5),
    ("sidebar_text", "sidebar_bg", 4.5), ("sidebar_text", "sidebar_hover", 4.5), ("stage_text", "stage_bg", 4.5),
    ("primary", "surface", 3.0), ("primary", "bg", 3.0), ("focus_ring", "surface", 3.0), ("focus_ring", "bg", 3.0),
    ("skeleton_body", "stage_bg", 3.0), ("skeleton_left", "stage_bg", 3.0), ("skeleton_right", "stage_bg", 3.0),
    ("skeleton_head", "stage_bg", 3.0),
]


def contrast(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio of two '#rrggbb' colours."""
    def lum(h):
        h = h.lstrip("#")
        ch = []
        for i in (0, 2, 4):
            v = int(h[i:i + 2], 16) / 255
            ch.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    a, b = sorted((lum(fg), lum(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def _parse(value: str):
    """'#rrggbb' or 'rgba(r, g, b, a)' -> (r, g, b, a) ints."""
    v = value.strip()
    if v.startswith("#"):
        v = v.lstrip("#")
        if len(v) == 3:
            v = "".join(ch * 2 for ch in v)
        return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), 255
    nums = [float(x) for x in re.findall(r"[\d.]+", v)]
    return int(nums[0]), int(nums[1]), int(nums[2]), int(nums[3]) if len(nums) > 3 else 255


# --------------------------------------------------------------------------------------------- theme manager
MODES = ("system", "light", "dark")
SETTINGS_KEY = "ui/theme"


class ThemeManager(QObject):
    """Holds the chosen mode, resolves the effective theme and notifies. See the module docstring."""
    changed = Signal(str)

    def __init__(self):
        super().__init__()
        self._mode = "system"
        self._hook = None
        self._app = None                    # QApplication once installed
        self._loaded = False
        self._shown = None                  # effective theme the app was last switched to
        self._sys = "light"                 # cached OS scheme while installed
        self._refs = {}                     # id(widget) -> weakref (bind registry, registration order)

    # ---------------------------------------------------------------- state
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def effective(self) -> str:
        if self._mode != "system":
            return self._mode
        return self._sys if self._app is not None else self._resolve_system()

    def _system_scheme(self):
        """The OS colour scheme (Qt.ColorScheme); a hook for tests."""
        app = QGuiApplication.instance()
        return app.styleHints().colorScheme() if app is not None else Qt.ColorScheme.Unknown

    def _resolve_system(self) -> str:
        try:
            return "dark" if self._system_scheme() == Qt.ColorScheme.Dark else "light"
        except Exception:
            return "light"

    # ---------------------------------------------------------------- persistence
    def set_persist_hook(self, fn):
        """fn(mode) is called whenever set_mode(..., persist=True) stores a new mode (None removes the hook)."""
        self._hook = fn

    def load(self):
        """Read the stored mode once (QSettings, works without the encrypted store)."""
        if self._loaded:
            return
        self._loaded = True
        try:
            v = QSettings("Lingestra", "Lingestra").value(SETTINGS_KEY, "system")
        except Exception:
            v = "system"
        if v in MODES:
            self._mode = v

    def set_mode(self, mode: str, persist: bool = True):
        if mode not in MODES:
            raise ValueError(f"theme mode must be one of {MODES}, not {mode!r}")
        self._loaded = True                 # an explicit choice beats whatever is stored
        self._mode = mode
        if persist:
            try:
                s = QSettings("Lingestra", "Lingestra"); s.setValue(SETTINGS_KEY, mode); s.sync()
            except Exception:
                pass
            if self._hook is not None:
                try:
                    self._hook(mode)
                except Exception:
                    import traceback; traceback.print_exc()
        self.refresh()

    # ---------------------------------------------------------------- applying
    def refresh(self):
        """Re-evaluate the effective theme; when it changed, restyle the application, run the bindings, emit."""
        if self._app is not None:
            self._sys = self._resolve_system()
        eff = self.effective
        if eff == self._shown:
            return
        self._shown = eff
        if self._app is not None:
            self._apply(self._app, eff)
        self._run_binds()
        self.changed.emit(eff)

    def _apply(self, app, eff):
        app.setPalette(build_palette(eff))
        qss = build_qss(eff)
        if app.styleSheet() != qss:
            app.setStyleSheet(qss)

    def _on_scheme(self, *_):
        if self._mode == "system":
            self.refresh()

    def install(self, app):
        self.load()
        first = self._app is None
        self._app = app
        if first:
            try:
                app.styleHints().colorSchemeChanged.connect(self._on_scheme)
            except Exception:
                pass
        if first or app.style().name().lower() not in ("fusion", ""):     # '' = the stylesheet proxy of Fusion
            app.setStyle("Fusion")
        app.setFont(app_font())
        self._sys = self._resolve_system()
        eff = self.effective
        self._apply(app, eff)
        if self._shown != eff:
            self._shown = eff
            self._run_binds()
            self.changed.emit(eff)
        else:
            self._shown = eff

    # ---------------------------------------------------------------- bindings
    def _register(self, widget):
        key = id(widget)
        self._refs[key] = weakref.ref(widget, lambda _r, k=key: self._refs.pop(k, None))

    def bound_count(self) -> int:
        return len(self._refs)

    def _run_binds(self):
        for key, ref in list(self._refs.items()):
            w = ref()
            if w is None or not _is_valid(w):
                self._refs.pop(key, None)
                continue
            for fn in list(getattr(w, "_theme_binds", ())):
                _call(fn, w)


def _call(fn, w):
    try:
        fn(w)
    except RuntimeError:                    # the C++ object is gone
        pass
    except Exception:
        import traceback; traceback.print_exc()


manager = ThemeManager()


# --------------------------------------------------------------------------------------------- colour access
def tokens(mode=None) -> dict:
    return PALETTES[mode or manager.effective]


def c(name: str) -> str:
    """Token -> '#rrggbb' of the active theme ('#hex' strings pass through)."""
    if name.startswith("#"):
        return name
    return PALETTES[manager.effective][name]


def qc(name) -> QColor:
    if isinstance(name, QColor):
        return QColor(name)
    r, g, b, a = _parse(c(name))
    return QColor(r, g, b, a)


def _rgba_of(value: str, alpha: float) -> str:
    r, g, b, a = _parse(value)
    return f"rgba({r},{g},{b},{int(round(max(0.0, min(1.0, alpha)) * 255))})"


def rgba(name: str, alpha: float) -> str:
    return _rgba_of(c(name), alpha)


# --------------------------------------------------------------------------------------------- template formatting
_TOKEN_RE = re.compile(r"\{([a-z][a-z_0-9]*)(?:@(\d{1,3}))?\}")
_scale_map = {}
for _k, _v in RADIUS.items():
    _scale_map[f"radius_{_k}"] = _v
for _k, _v in CONTROL.items():
    _scale_map[f"h_{_k}"] = _v
for _k, _v in FONT.items():
    _scale_map[f"fs_{_k}"] = _v
for _v in SPACE:
    _scale_map[f"space_{_v}"] = _v


def fmt(template: str, mode=None) -> str:
    """Substitute {token}, {token@percent} and scale placeholders; anything else is left untouched."""
    pal = PALETTES[mode or manager.effective]

    def rep(m):
        k, a = m.group(1), m.group(2)
        if k in pal:
            return _rgba_of(pal[k], int(a) / 100) if a is not None else pal[k]
        if k in _scale_map:
            return str(_scale_map[k])
        return m.group(0)
    return _TOKEN_RE.sub(rep, template)


def bind(widget, fn):
    """Run fn(widget) now and on every theme change (weak, auto-cleaned with the widget)."""
    lst = getattr(widget, "_theme_binds", None)
    if lst is None:
        lst = widget._theme_binds = []
        manager._register(widget)
    lst.append(fn)
    _call(fn, widget)
    return fn


def style(widget, template: str):
    """widget.setStyleSheet(fmt(template)), re-applied on every theme change. Calling again replaces the template."""
    if hasattr(widget, "_theme_style"):                  # already bound: just swap the template
        widget._theme_style = template
        widget.setStyleSheet(fmt(template))
    elif fmt(template) == template:                      # nothing theme-dependent: no binding needed
        widget.setStyleSheet(template)
    else:
        widget._theme_style = template
        bind(widget, lambda w: w.setStyleSheet(fmt(w._theme_style)))


def install(app):
    """Apply the design system to the QApplication (idempotent). Call right after creating it."""
    if app is not None:
        manager.install(app)


# --------------------------------------------------------------------------------------------- font
def app_font() -> QFont:
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(FONT["body"])
    f.setStyleStrategy(QFont.PreferAntialias)
    return f


def make_font(px, bold=False):
    f = QFont(); f.setPixelSize(px); f.setBold(bold)
    return f


# --------------------------------------------------------------------------------------------- palette
def build_palette(mode=None) -> QPalette:
    t = PALETTES[mode or manager.effective]
    q = lambda k: QColor(t[k])
    p = QPalette()
    R, G = QPalette.ColorRole, QPalette.ColorGroup
    for role, key in ((R.Window, "bg"), (R.WindowText, "text"), (R.Base, "surface"), (R.AlternateBase, "surface_alt"),
                      (R.Text, "text"), (R.Button, "surface"), (R.ButtonText, "text"), (R.BrightText, "on_primary"),
                      (R.ToolTipBase, "sidebar_bg"), (R.ToolTipText, "sidebar_text"), (R.PlaceholderText, "text_faint"),
                      (R.Highlight, "selection"), (R.HighlightedText, "text"), (R.Link, "primary_text"),
                      (R.LinkVisited, "primary_text"), (R.Light, "surface"), (R.Midlight, "surface_hover"),
                      (R.Mid, "border"), (R.Dark, "border_strong"), (R.Shadow, "stage_bg")):
        p.setColor(role, q(key))
    if hasattr(R, "Accent"):
        p.setColor(R.Accent, q("primary"))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G.Disabled, role, q("text_faint"))
    p.setColor(G.Disabled, R.Highlight, q("border"))
    p.setColor(G.Disabled, R.HighlightedText, q("text_faint"))
    return p


# --------------------------------------------------------------------------------------------- QSS
def tick_points(box: QRectF):
    """The three points of the check mark inside a 22x22 check box rectangle (shared by TickBox and the QSS image)."""
    k = box.width() / 22.0
    return [QPointF(box.x() + 5 * k, box.y() + 11.5 * k), QPointF(box.x() + 9.5 * k, box.y() + 16 * k),
            QPointF(box.x() + 17 * k, box.y() + 6.5 * k)]


_asset_dir = None
_assets_cache = {}


def _assets(mode) -> dict:
    """Tick / dot / dash PNGs for the QSS check box and radio indicators (QSS can only draw images from files)."""
    global _asset_dir
    if mode in _assets_cache:
        return _assets_cache[mode]
    if QGuiApplication.instance() is None:
        return {}
    if _asset_dir is None:
        _asset_dir = Path(tempfile.mkdtemp(prefix="lingestra-theme-"))
        atexit.register(shutil.rmtree, str(_asset_dir), True)
    t = PALETTES[mode]
    out = {}
    for name in ("tick", "dot", "dash", "up", "down"):
        pm = QPixmap(22, 22); pm.fill(Qt.transparent)
        p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
        if name == "tick":
            p.setPen(QPen(QColor(t["on_primary"]), 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline(tick_points(QRectF(0, 0, 22, 22)))
        elif name == "dot":
            p.setPen(Qt.NoPen); p.setBrush(QColor(t["primary"])); p.drawEllipse(QPointF(11, 11), 5, 5)
        elif name == "dash":
            p.setPen(QPen(QColor(t["on_primary"]), 2.6, Qt.SolidLine, Qt.RoundCap)); p.drawLine(QPointF(6, 11), QPointF(16, 11))
        else:                                                    # chevrons of combo boxes and spin boxes
            y = 9 if name == "down" else 13
            d = 4 if name == "down" else -4
            p.setPen(QPen(QColor(t["text_muted"]), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline([QPointF(6.5, y - d * .5), QPointF(11, y + d * .5), QPointF(15.5, y - d * .5)])
        p.end()
        path = _asset_dir / f"{mode}_{name}.png"
        pm.save(str(path))
        out[name] = path.as_posix()
    _assets_cache[mode] = out
    return out


def _kind_rules(kind, bg, fg, border, hover, press, weight="600", extra="", pad_focus="6px 15px"):
    """Base / hover / pressed / focus / disabled rules of one button kind (all equally specific, order matters)."""
    s = f'QPushButton[kind="{kind}"]'
    return f"""
{s} {{ background:{bg}; color:{fg}; border:1px solid {border}; font-weight:{weight}; {extra} }}
{s}:hover {{ background:{hover}; }}
{s}:pressed {{ background:{press}; }}
{s}:focus {{ border:2px solid {{focus_ring}}; padding:{pad_focus}; }}
{s}:disabled {{ background:{{surface_alt}}; color:{{text_faint}}; border:1px solid {{border}}; }}
"""


def _qss_template(assets: dict) -> str:
    tick = f"image:url({assets['tick']});" if assets else ""
    dot = f"image:url({assets['dot']});" if assets else ""
    dash = f"image:url({assets['dash']});" if assets else ""
    kinds = "".join([
        _kind_rules("primary", "{primary}", "{on_primary}", "{primary}", "{primary_hover}", "{primary_press}"),
        _kind_rules("good", "{success}", "{on_primary}", "{success}", "{success@85}", "{success@70}"),
        _kind_rules("warn", "{warning}", "{on_primary}", "{warning}", "{warning@85}", "{warning@70}"),
        _kind_rules("danger", "{surface}", "{danger_text}", "{danger@60}", "{danger_tint}", "{danger_tint}", "500"),
        _kind_rules("chip", "{surface}", "{text}", "{border_strong}", "{surface_hover}", "{border}", "normal",
                    "border-radius:15px; padding:5px 12px;", "4px 11px"),
        _kind_rules("seg", "{surface}", "{text}", "{border_strong}", "{surface_hover}", "{border}", "normal",
                    "border-radius:{radius_md}px; padding:8px 14px;", "7px 13px"),
    ])
    up = f"image:url({assets['up']});" if assets else ""
    down = f"image:url({assets['down']});" if assets else ""
    return _qss_body(kinds, tick, dot, dash, up, down)


def _qss_body(kinds, tick, dot, dash, up, down):
    return """
/* ---- base ---- */
QWidget { color:{text}; font-size:{fs_body}px; }
QMainWindow, QDialog, QMessageBox, QProgressDialog, QInputDialog, QWidget#page { background:{bg}; }
QLabel { background:transparent; }
QToolTip { background:{sidebar_bg}; color:{sidebar_text}; border:1px solid {sidebar_hover}; padding:6px 8px;
  font-size:{fs_body}px; }
/* ---- cards ---- */
QFrame#card { background:{surface}; border:1px solid {border}; border-radius:{radius_lg}px; }
QFrame#softcard { background:{info_tint}; border:1px solid {primary@30}; border-radius:{radius_lg}px; }
QFrame#warncard { background:{warning_tint}; border:1px solid {warning@45}; border-radius:{radius_lg}px; }
QFrame#sidebar { background:{sidebar_bg}; border:none; }
QFrame#sidebar QLabel { color:{sidebar_text}; }
QScrollArea { border:none; background:transparent; }
QScrollArea > QWidget > QWidget { background:transparent; }
/* ---- scroll bars ---- */
QScrollBar:vertical { background:transparent; width:12px; margin:2px; }
QScrollBar:horizontal { background:transparent; height:12px; margin:2px; }
QScrollBar::handle:vertical { background:{border_strong}; border-radius:4px; min-height:32px; margin:0 1px; }
QScrollBar::handle:horizontal { background:{border_strong}; border-radius:4px; min-width:32px; margin:1px 0; }
QScrollBar::handle:hover { background:{text_faint}; }
QScrollBar::handle:pressed { background:{primary}; }
QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; background:none; border:none; }
QScrollBar::add-page, QScrollBar::sub-page { background:transparent; }
/* ---- buttons: one height / radius / padding system ---- */
QPushButton { background:{surface}; color:{text}; border:1px solid {border_strong}; border-radius:{radius_md}px;
  padding:7px 16px; font-size:{fs_body}px; }
QPushButton:hover { background:{surface_hover}; border-color:{text_faint}; }
QPushButton:pressed { background:{border}; }
QPushButton:checked { background:{primary_tint}; border-color:{primary}; color:{primary_text}; }
QPushButton:focus { border:2px solid {focus_ring}; padding:6px 15px; }
QPushButton:disabled { background:{surface_alt}; color:{text_faint}; border:1px solid {border}; }
""" + kinds + """
QPushButton[kind="chip"]:checked { background:{primary_tint}; color:{primary_text}; border:1px solid {primary}; font-weight:600; }
QPushButton[kind="chip"]:checked:hover { background:{primary_tint}; }
QPushButton[kind="seg"]:checked { background:{primary}; color:{on_primary}; border:1px solid {primary}; font-weight:600; }
QPushButton[kind="seg"]:checked:hover { background:{primary_hover}; }
QPushButton[kind="seg"]:checked:disabled { background:{surface_alt}; color:{text_faint}; border:1px solid {border}; }
QPushButton[kind="link"] { background:transparent; border:1px solid transparent; color:{primary_text}; text-decoration:underline;
  padding:3px 6px; font-weight:normal; }
QPushButton[kind="link"]:hover { background:{primary_tint}; border-color:transparent; }
QPushButton[kind="link"]:pressed { background:{primary_tint}; }
QPushButton[kind="link"]:focus { border:1px solid {focus_ring}; padding:3px 6px; }
QPushButton[kind="link"]:disabled { background:transparent; color:{text_faint}; border:1px solid transparent; }
QToolButton { background:transparent; border:1px solid transparent; border-radius:{radius_sm}px; padding:4px; }
QToolButton:hover { background:{surface_hover}; }
QToolButton:pressed { background:{border}; }
QToolButton:checked { background:{primary_tint}; }
QToolButton:focus { border:1px solid {focus_ring}; }
QToolButton:disabled { color:{text_faint}; }
/* ---- text inputs ---- */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:{surface}; color:{text};
  border:1px solid {border_strong}; border-radius:{radius_md}px; padding:7px 10px; min-height:22px;
  selection-background-color:{selection}; selection-color:{text}; font-size:{fs_body}px; }
QLineEdit:hover, QTextEdit:hover, QPlainTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover { border-color:{text_faint}; }
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QComboBox:on { border:2px solid {focus_ring}; padding:6px 9px; }
QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled { background:{surface_alt}; color:{text_faint}; border-color:{border}; }
QComboBox { padding-right:30px; }
QComboBox::drop-down { subcontrol-origin:padding; subcontrol-position:center right; width:28px; border:none; }
QComboBox::down-arrow { """ + down + """ width:14px; height:14px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:24px;
  border:none; background:transparent; margin:3px 3px 0 0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:24px;
  border:none; background:transparent; margin:0 3px 3px 0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { """ + up + """ width:14px; height:14px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { """ + down + """ width:14px; height:14px; }
QSpinBox { padding-right:28px; } QDoubleSpinBox { padding-right:28px; }
QComboBox QAbstractItemView { background:{surface}; color:{text}; border:1px solid {border_strong}; border-radius:0;
  padding:4px; outline:none; selection-background-color:{primary_tint}; selection-color:{primary_text}; }
QComboBox QAbstractItemView::item { min-height:30px; padding:2px 8px; border-radius:{radius_sm}px; }
QComboBox QAbstractItemView::item:selected { background:{primary_tint}; color:{primary_text}; }
/* ---- item views ---- */
QAbstractItemView { background:{surface}; alternate-background-color:{surface_alt}; color:{text};
  border:1px solid {border}; border-radius:{radius_md}px; outline:none;
  selection-background-color:{primary_tint}; selection-color:{primary_text}; }
QAbstractItemView::item { padding:4px 8px; border-radius:{radius_sm}px; }
QAbstractItemView::item:hover { background:{surface_hover}; }
QAbstractItemView::item:selected { background:{primary_tint}; color:{primary_text}; }
QAbstractItemView::item:disabled { color:{text_faint}; }
QListWidget { background:transparent; border:none; outline:none; }
QTableView { gridline-color:{border}; }
QHeaderView::section { background:{surface_alt}; color:{text_muted}; border:none; border-bottom:1px solid {border};
  padding:6px 10px; font-weight:600; }
QTableCornerButton::section { background:{surface_alt}; border:none; }
/* ---- menus ---- */
QMenu { background:{surface}; color:{text}; border:1px solid {border_strong}; padding:4px; }
QMenu::item { padding:6px 24px 6px 12px; margin:1px 2px; border-radius:{radius_sm}px; }
QMenu::item:selected { background:{primary_tint}; color:{primary_text}; }
QMenu::item:disabled { color:{text_faint}; background:transparent; }
QMenu::separator { height:1px; background:{border}; margin:4px 8px; }
QMenuBar { background:{bg}; }
QMenuBar::item { padding:4px 10px; border-radius:{radius_sm}px; background:transparent; }
QMenuBar::item:selected { background:{surface_hover}; }
/* ---- group box, progress, slider ---- */
QGroupBox { background:transparent; border:1px solid {border}; border-radius:{radius_md}px; margin-top:14px; padding:14px 10px 10px 10px; }
QGroupBox::title { subcontrol-origin:margin; subcontrol-position:top left; left:12px; padding:0 6px; color:{text_muted};
  font-weight:600; }
QProgressBar { border:none; border-radius:4px; background:{border}; color:{text}; text-align:center; min-height:8px; }
QProgressBar::chunk { background:{primary}; border-radius:4px; }
QSlider::groove:horizontal { height:6px; background:{border_strong}; border-radius:3px; }
QSlider::sub-page:horizontal { background:{primary}; border-radius:3px; }
QSlider::handle:horizontal { width:18px; height:18px; margin:-6px 0; border-radius:9px; background:{primary};
  border:2px solid {surface}; }
QSlider::handle:horizontal:hover { background:{primary_hover}; }
QSlider::groove:horizontal:disabled { background:{border}; }
QSlider::sub-page:horizontal:disabled { background:{text_faint}; }
QSlider::handle:horizontal:disabled { background:{text_faint}; }
/* ---- check boxes and radios: the same box TickBox paints (22 px, 6 px radius, 2 px border) ---- */
QCheckBox, QRadioButton { spacing:10px; background:transparent; }
QCheckBox:disabled, QRadioButton:disabled { color:{text_faint}; }
QCheckBox::indicator, QRadioButton::indicator { width:18px; height:18px; border:2px solid {text_faint};
  background:{surface}; border-radius:6px; }
QRadioButton::indicator { border-radius:11px; }
QCheckBox::indicator:hover, QRadioButton::indicator:hover { border-color:{primary}; }
QCheckBox::indicator:focus, QRadioButton::indicator:focus { border-color:{focus_ring}; }
QCheckBox::indicator:checked { background:{primary}; border-color:{primary}; """ + tick + """ }
QCheckBox::indicator:indeterminate { background:{primary}; border-color:{primary}; """ + dash + """ }
QRadioButton::indicator:checked { background:{surface}; border-color:{primary}; """ + dot + """ }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { background:{surface_alt}; border-color:{border}; }
/* ---- splitters and docks ---- */
QSplitter::handle { background:transparent; }
QSplitter::handle:horizontal { width:7px; margin:0 2px; background:{handle}; border-radius:2px; image:none; }
QSplitter::handle:vertical { height:7px; margin:2px 0; background:{handle}; border-radius:2px; image:none; }
QSplitter::handle:hover { background:{primary}; }
QSplitter::handle:pressed { background:{primary_press}; }
QMainWindow::separator { background:{handle}; width:6px; height:6px; }
QMainWindow::separator:hover { background:{primary}; }
QDockWidget { color:{text}; }
QDockWidget::title { background:{surface_alt}; border:1px solid {border}; padding:7px 10px; text-align:left; font-weight:600; }
/* ---- tabs ---- */
QTabWidget::pane { border:1px solid {border}; border-radius:{radius_md}px; background:{surface}; top:-1px; }
QTabBar { background:transparent; }
QTabBar::tab { background:transparent; color:{text_muted}; border:none; border-bottom:2px solid transparent;
  padding:8px 16px; margin-right:4px; }
QTabBar::tab:hover { color:{text}; background:{surface_hover}; border-top-left-radius:{radius_sm}px; border-top-right-radius:{radius_sm}px; }
QTabBar::tab:selected { color:{primary_text}; border-bottom:2px solid {primary}; font-weight:600; }
QTabBar::tab:disabled { color:{text_faint}; }
QStatusBar { background:transparent; color:{text_muted}; }
"""


def build_qss(mode=None) -> str:
    """The application stylesheet for 'light' / 'dark' (default: the active theme)."""
    mode = mode or manager.effective
    return fmt(_qss_template(_assets(mode)), mode)


# --------------------------------------------------------------------------------------------- legacy names
_LEGACY = {"BG": "bg", "CARD": "surface", "LINE": "border", "TEXT": "text", "MUTED": "text_muted", "PRIMARY": "primary",
           "PRIMARY_DARK": "primary_hover", "GOOD": "success", "GOOD_BG": "success_tint", "WARN": "warning",
           "WARN_BG": "warning_tint", "BAD": "danger", "BAD_BG": "danger_tint", "INFO_BG": "info_tint",
           "NAVY": "sidebar_bg", "SCREEN": "stage_bg"}


def __getattr__(name):                       # PEP 562: legacy constants follow the active theme
    if name in _LEGACY:
        return c(_LEGACY[name])
    if name == "STYLESHEET":
        return build_qss()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------------------------------------- icons
def _col(x, default="text") -> QColor:
    if isinstance(x, QColor):
        return QColor(x)
    x = x or default
    return qc(x) if x in PALETTES["light"] else QColor(x)


def icon(name, color="text", size=24, bg=None) -> QPixmap:
    """Simple line icons drawn with QPainter, coloured NOW (re-run from bind() to follow the theme). name in:
    talk signs teach settings help mirror camera toggle send check hand. Also accepts the legacy order
    icon(name, size, color, bg)."""
    if isinstance(color, (int, float)):                  # legacy positional order
        color, size = (size if isinstance(size, str) else "#ffffff"), int(color)
    size = int(size)
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr); pm.setDevicePixelRatio(dpr); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    s = float(size)
    if bg:
        p.setPen(Qt.NoPen); p.setBrush(_col(bg)); p.drawRoundedRect(QRectF(0, 0, s, s), s * .28, s * .28)
    col = _col(color)
    pen = QPen(col, max(1.8, s / 15), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen); p.setBrush(Qt.NoBrush)
    u = s / 10.0                                    # 10x10 grid
    R = lambda x, y, w, h: QRectF(x * u, y * u, w * u, h * u)
    P = lambda x, y: QPointF(x * u, y * u)
    if name == "talk":
        path = QPainterPath(); path.addRoundedRect(R(1.5, 2, 7, 5), u, u)
        p.drawPath(path)
        p.drawPolyline([P(3.5, 7), P(3, 9), P(5.5, 7)])
        p.setBrush(col)
        for x in (3.4, 5, 6.6):
            p.drawEllipse(P(x, 4.5), u * .35, u * .35)
    elif name == "signs":
        for x, y in ((1.5, 1.5), (5.4, 1.5), (1.5, 5.4), (5.4, 5.4)):
            p.drawRoundedRect(R(x, y, 3.1, 3.1), u * .6, u * .6)
    elif name == "teach":
        p.drawEllipse(R(1.2, 1.2, 7.6, 7.6)); p.drawLine(P(5, 3), P(5, 7)); p.drawLine(P(3, 5), P(7, 5))
    elif name == "settings":
        for y, kx in ((2.5, 3), (5, 7), (7.5, 4.5)):
            p.drawLine(P(1.5, y), P(8.5, y)); p.setBrush(_col(bg) if bg else col); p.drawEllipse(P(kx, y), u * .9, u * .9)
            p.setBrush(Qt.NoBrush)
    elif name == "help":
        p.drawEllipse(R(1, 1, 8, 8)); p.setFont(make_font(int(s * .55), True)); p.drawText(R(1, 1, 8, 8), Qt.AlignCenter, "?")
    elif name == "mirror":
        p.drawLine(P(5, 1.5), P(5, 8.5))
        p.setBrush(col)
        p.drawPolygon(QPolygonF([P(4, 3), P(4, 7), P(1.2, 5)]))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(QPolygonF([P(6, 3), P(6, 7), P(8.8, 5)]))
    elif name == "camera":
        p.drawRoundedRect(R(1, 2.8, 8, 5.4), u * .8, u * .8); p.drawEllipse(P(5, 5.5), u * 1.4, u * 1.4)
    elif name == "toggle":
        p.drawRoundedRect(R(1, 3, 8, 4), u * 2, u * 2); p.setBrush(col); p.drawEllipse(P(7, 5), u * 1.2, u * 1.2)
    elif name == "send":
        p.drawPolygon(QPolygonF([P(1, 5), P(9, 1.5), P(6.5, 8.5), P(5, 5.8)])); p.drawLine(P(5, 5.8), P(9, 1.5))
    elif name == "check":
        p.drawPolyline([P(2, 5.3), P(4.2, 7.5), P(8.2, 2.8)])
    elif name == "hand":
        p.drawRoundedRect(R(2.6, 4.6, 4.8, 4), u * 1.4, u * 1.4)
        for x, top in ((2.9, 2.6), (4.1, 1.5), (5.3, 1.5), (6.5, 2.6)):
            p.drawLine(P(x, 4.8), P(x, top))
    p.end()
    return pm
