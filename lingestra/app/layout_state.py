"""Window layout helpers: persistence of the user's arrangement (window, docks, sidebar, library splitter) and the small
widgets the arrangement is made of (dock title bar, dock workspace, hover-dots splitter, fitting scroll area).

PERSISTENCE (store independent: QSettings('Lingestra', 'Lingestra'), keys under 'ui/')
    ui/layout_version      VERSION below; data written under another version is ignored (and replaced on the next save)
    ui/window              'x,y,w,h,maximized'
    ui/workspace           QMainWindow.saveState() bytes of the Camera / Panels dock workspace
    ui/sidebar_collapsed   0 | 1
    ui/library_tree_w      width of the category card beside the signs list
Every reader is defensive (wrong type, corrupt bytes, off-screen window, old version -> the default) and nothing here
ever raises into the UI. clear() / reset_layout() forget everything saved.

PIECES
    Debounce(fn, ms)         call fn once, ms after the last poke() (flush() runs it now)
    fit_rect(...)            pure: put a saved window rectangle on the screens that exist now
    save_window / restore_window(win)
    FitScroll                scroll area whose page is at least its minimum size (scrolls when the area is smaller)
    DotSplitter              QSplitter with grip dots on hover, double-click = reset_requested
    DockTitleBar, Workspace  the draggable / floatable / stackable Camera + Panels area
"""
from PySide6.QtCore import QByteArray, QEvent, QObject, QRect, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QDockWidget, QHBoxLayout, QMainWindow, QScrollArea, QSizePolicy,
                               QSplitter, QSplitterHandle, QWidget)

from . import theme

VERSION = 1
ORG, APP = "Lingestra", "Lingestra"
K_VERSION = "ui/layout_version"
K_WINDOW = "ui/window"
K_WORKSPACE = "ui/workspace"
K_SIDEBAR = "ui/sidebar_collapsed"
K_TREE_W = "ui/library_tree_w"
LAYOUT_KEYS = (K_WINDOW, K_WORKSPACE, K_SIDEBAR, K_TREE_W)
DEBOUNCE_MS = 400
VISIBLE_MIN = 120                       # a restored window shows at least this much of itself on a screen


# --------------------------------------------------------------------------------------------- QSettings access
def _qs():
    return QSettings(ORG, APP)


def _current(s):
    try:
        return int(s.value(K_VERSION, 0)) == VERSION
    except Exception:
        return False


def read(key, default=None):
    """The saved value, or default (nothing saved, or saved by another layout version, or unreadable)."""
    try:
        s = _qs()
        if not _current(s) or not s.contains(key):
            return default
        v = s.value(key)
        return default if v is None else v
    except Exception:
        return default


def write(key, value):
    """Save one value (and the version). Data of another version is dropped first. Never raises."""
    try:
        s = _qs()
        if not _current(s):
            for k in LAYOUT_KEYS:
                s.remove(k)
        s.setValue(K_VERSION, VERSION)
        s.setValue(key, value)
        s.sync()
    except Exception:
        pass


def clear():
    """Forget every saved layout value (the theme choice is not part of the layout)."""
    try:
        s = _qs()
        for k in LAYOUT_KEYS + (K_VERSION,):
            s.remove(k)
        s.sync()
    except Exception:
        pass


reset_layout = clear                    # name used by the Settings page / tests


def read_int(key, default, lo, hi):
    try:
        v = int(float(read(key)))
        return v if lo <= v <= hi else default
    except Exception:
        return default


def read_bool(key, default=False):
    v = read(key)
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    try:
        return bool(int(v))
    except Exception:
        return default


class Debounce(QObject):
    """fn() runs once, `ms` after the last poke(); flush() runs it at once if one is pending."""

    def __init__(self, fn, ms=DEBOUNCE_MS, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._t = QTimer(self); self._t.setSingleShot(True); self._t.setInterval(ms)
        self._t.timeout.connect(self._fire)

    def poke(self, *_):
        self._t.start()

    def pending(self):
        return self._t.isActive()

    def flush(self):
        if self._t.isActive():
            self._t.stop(); self._fire()

    def cancel(self):
        self._t.stop()

    def _fire(self):
        try:
            self._fn()
        except Exception:
            pass                         # a layout hiccup must never break the app


# --------------------------------------------------------------------------------------------- window geometry
def fit_rect(rect, screens, min_size=QSize(0, 0)):
    """Put a saved window rectangle on the screens that exist now (pure: QRects in, QRect out).
    No screens -> unchanged. Too big -> shrunk to the best screen (never below min_size); (almost) off every screen ->
    centred on the first screen; partly outside -> moved back inside."""
    screens = [QRect(s) for s in screens if s is not None and not QRect(s).isEmpty()]
    if not screens:
        return QRect(rect)
    best = max(screens, key=lambda s: _area(rect.intersected(s)))
    inter = rect.intersected(best)
    if inter.width() < min(VISIBLE_MIN, rect.width()) or inter.height() < min(VISIBLE_MIN, rect.height()):
        best = screens[0]
        rect = QRect(best.x() + (best.width() - rect.width()) // 2, best.y() + (best.height() - rect.height()) // 2,
                     rect.width(), rect.height())
    w = max(min_size.width(), min(rect.width(), best.width()))
    h = max(min_size.height(), min(rect.height(), best.height()))
    x = max(best.left(), min(rect.x(), best.right() + 1 - w))
    y = max(best.top(), min(rect.y(), best.bottom() + 1 - h))
    return QRect(x, y, w, h)


def _area(r):
    return max(r.width(), 0) * max(r.height(), 0)


def _screens():
    try:
        return [s.availableGeometry() for s in QGuiApplication.screens()]
    except Exception:
        return []


def window_string(win):
    r = win.normalGeometry() if win.isMaximized() or win.isFullScreen() else win.geometry()
    p = win.pos() if not (win.isMaximized() or win.isFullScreen()) else r.topLeft()
    return "%d,%d,%d,%d,%d" % (p.x(), p.y(), r.width(), r.height(), 1 if win.isMaximized() else 0)


RESTORE_WINDOW_OFFSCREEN = False        # tests of the window rectangle itself switch this on


def window_restore_enabled():
    """The window rectangle is remembered on real screens only: the 'offscreen' platform has no window manager or real
    monitors, so a size saved there means nothing (and would leak from one headless run into the next)."""
    try:
        return RESTORE_WINDOW_OFFSCREEN or QGuiApplication.platformName() != "offscreen"
    except Exception:
        return True


def save_window(win):
    write(K_WINDOW, window_string(win))


def restore_window(win, screens=None):
    """Apply the saved size / position (clamped to the screens). Returns True when something valid was applied."""
    try:
        parts = str(read(K_WINDOW)).split(",")
        x, y, w, h, mx = (int(p) for p in parts)
        if not (100 <= w <= 20000 and 100 <= h <= 20000 and abs(x) < 100000 and abs(y) < 100000):
            return False
        r = fit_rect(QRect(x, y, w, h), _screens() if screens is None else screens, win.minimumSize())
        win.resize(r.size())
        win.move(r.topLeft())
        if mx:
            win.setWindowState(win.windowState() | Qt.WindowMaximized)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------------- scroll area
COMFORT_CAM_W = 492        # docked side by side the Camera is given at least this much (the old fixed minimum); floated it can shrink


class FitScroll(QScrollArea):
    """Gives its page the viewport size, but never less than the page's own minimum size (then it scrolls, so a small
    window clips nothing). Its own minimum width follows the page, so a dock around it keeps the page whole."""

    def __init__(self, page, min_height=120, parent=None):
        super().__init__(parent)
        self._min_h = min_height
        self.setFrameShape(QScrollArea.NoFrame)
        self.setWidget(page)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        page.installEventFilter(self)
        self.fit()

    def minimumSizeHint(self):
        w = self.widget()
        sb = self.verticalScrollBar().sizeHint().width() if self.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff else 0
        return QSize((w.minimumSizeHint().width() if w else 0) + sb, self._min_h)

    def fit(self):
        w = self.widget()
        if w is None:
            return
        vp, mh = self.viewport().size(), w.minimumSizeHint()
        size = QSize(max(vp.width(), mh.width()), max(vp.height(), mh.height()))
        if w.size() != size:
            w.resize(size)

    def resizeEvent(self, e):
        super().resizeEvent(e); self.fit()

    def eventFilter(self, o, ev):
        if o is self.widget() and ev.type() in (QEvent.LayoutRequest, QEvent.Show):
            QTimer.singleShot(0, self.fit); self.updateGeometry()
        return False


# --------------------------------------------------------------------------------------------- splitter with grip dots
class DotHandle(QSplitterHandle):
    """The themed handle (QSS 'QSplitter::handle') plus three grip dots while the pointer is over it."""

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self._hover = False
        self.setMouseTracking(True)
        theme.bind(self, lambda w: w.update())

    def enterEvent(self, e):
        self._hover = True; self.update(); super().enterEvent(e)

    def leaveEvent(self, e):
        self._hover = False; self.update(); super().leaveEvent(e)

    def mouseDoubleClickEvent(self, e):
        sp = self.splitter()
        if hasattr(sp, "reset_requested"):
            sp.reset_requested.emit()
        else:
            super().mouseDoubleClickEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self._hover and not (self.isEnabled() and self.underMouse()):
            return
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen); p.setBrush(theme.qc("on_primary"))
        r = QRectF(self.rect()); cx, cy = r.center().x(), r.center().y()
        horiz = self.orientation() == Qt.Horizontal            # a horizontal splitter has an upright bar
        for k in (-1, 0, 1):
            dx, dy = (0, k * 7) if horiz else (k * 7, 0)
            p.drawEllipse(QRectF(cx + dx - 1.5, cy + dy - 1.5, 3, 3))
        p.end()


class DotSplitter(QSplitter):
    """QSplitter whose handles show grip dots on hover; double-clicking a handle emits reset_requested."""
    reset_requested = Signal()

    def createHandle(self):
        return DotHandle(self.orientation(), self)


# --------------------------------------------------------------------------------------------- docks
class _TitleButton(QAbstractButton):
    """Small float / re-dock button of a dock title bar (drawn from tokens)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.floating = False
        self.setFixedSize(24, 22); self.setCursor(Qt.PointingHandCursor); self.setFocusPolicy(Qt.NoFocus)
        theme.bind(self, lambda w: w.update())

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self.underMouse():
            p.setPen(Qt.NoPen); p.setBrush(theme.qc("surface_hover")); p.drawRoundedRect(r, 5, 5)
        pen = QPen(theme.qc("text" if self.underMouse() else "text_muted"), 1.5)
        p.setPen(pen); p.setBrush(Qt.NoBrush)
        c = r.center()
        if self.floating:                                   # 'put it back': a window with an arrow into its frame
            p.drawRect(QRectF(c.x() - 5, c.y() - 4, 10, 8)); p.drawLine(int(c.x() - 5), int(c.y() - 1), int(c.x() + 5), int(c.y() - 1))
        else:                                               # 'pop out': a small window overlapping a bigger one
            p.drawRect(QRectF(c.x() - 5, c.y() - 2, 7, 6)); p.drawRect(QRectF(c.x() - 2, c.y() - 5, 7, 6))
        p.end()


class DockTitleBar(QWidget):
    """Slim title bar of a dock: grip dots, the title and a float / re-dock button. Everything but the button lets mouse
    events through to the dock, so dragging the bar moves (or floats) the dock and double-clicking floats it."""
    HEIGHT = 24

    def __init__(self, dock):
        super().__init__(dock)
        self.dock = dock
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 5, 0)
        lay.addStretch(1)
        self.button = _TitleButton(self); lay.addWidget(self.button)
        self.button.clicked.connect(lambda: self.dock.toggle_float())
        dock.windowTitleChanged.connect(lambda _t: self.update())
        dock.topLevelChanged.connect(self._sync)
        theme.bind(self, lambda w: w.update())
        self._sync(dock.isFloating())

    def _sync(self, floating):
        self.button.floating = bool(floating); self.button.update()
        tip = "Put it back in the window" if floating else "Pop out into its own window"
        self.button.setToolTip(tip); self.button.setAccessibleName(tip)
        self.setToolTip("Drag to move (or drop it beside or on top of the other one)")

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        p.fillRect(r, theme.qc("surface_alt"))
        p.setPen(QPen(theme.qc("border"), 1)); p.drawLine(0, r.bottom(), r.right(), r.bottom())
        p.setPen(Qt.NoPen); p.setBrush(theme.qc("text_faint"))
        for col in range(2):                                # grip: 2 x 3 dots
            for row in range(3):
                p.drawEllipse(QRectF(10 + col * 6, r.center().y() - 7 + row * 6 + 0.5, 3, 3))
        p.setPen(theme.qc("text_muted")); p.setFont(theme.make_font(theme.FONT["caption"], True))
        p.drawText(QRectF(30, 0, max(r.width() - 66, 0), r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                   p.fontMetrics().elidedText(self.dock.windowTitle(), Qt.ElideRight, max(r.width() - 66, 0)))
        p.end()


class Dock(QDockWidget):
    """A movable, floatable, stackable dock that can never be closed (no close button; 'Reset layout' always works)."""

    def __init__(self, name, title, content, parent=None):
        super().__init__(title, parent)
        self.setObjectName(name)
        self.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.setAllowedAreas(Qt.AllDockWidgetAreas)
        self.setTitleBarWidget(DockTitleBar(self))
        self.setWidget(content)

    def toggle_float(self):
        if self.isFloating():
            self.setFloating(False)
        else:
            self.float_out()

    def float_out(self):
        """Pop out as a window that stays above the others (handy for a camera view during a call)."""
        self.setFloating(True)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.show(); self.raise_()


class Workspace(QMainWindow):
    """The work area: a Camera dock and a Panels dock inside a window of their own. They can be dragged to either side,
    stacked, tabbed or floated; changed fires whenever the arrangement or a divider moves."""
    changed = Signal()

    def __init__(self, camera, panels, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Widget)
        self.setObjectName("workspace")
        self.setDockNestingEnabled(True)
        self.setDockOptions(QMainWindow.AllowNestedDocks | QMainWindow.AllowTabbedDocks | QMainWindow.AnimatedDocks)
        self.cam_dock = Dock("dock_camera", "Camera", FitScroll(camera), self)
        self.panels_dock = Dock("dock_panels", "Panels", FitScroll(panels), self)
        self.docks = (self.cam_dock, self.panels_dock)
        self._quiet = True
        self._sized = False
        self._restored = False               # a saved arrangement was applied: keep its sizes
        self._auto = None                    # state to go back to once the window is wide again (docks tabbed for lack of room)
        for d in self.docks:
            d.installEventFilter(self)
            d.topLevelChanged.connect(self._poke); d.dockLocationChanged.connect(self._poke)
            d.topLevelChanged.connect(self._floating_changed)
        self._arrange()

    def _poke(self, *_):
        if not self._quiet:
            self.changed.emit()

    def _floating_changed(self, floating):
        """A dock that was floated as a tiny window (the Camera can be ~240 px wide) must not come back docked as a
        sliver: docked again side by side, a dock narrower than a third of the area gets the default 5 : 4 split."""
        if not floating and not self._quiet:
            QTimer.singleShot(250, self._rebalance_after_dock)       # after the dock animation

    def _rebalance_after_dock(self):
        a, b = self.cam_dock, self.panels_dock
        if a.isFloating() or b.isFloating() or not self._side_by_side():
            return
        total = max(a.width() + b.width(), self.width() - 40)
        if total > 0 and min(a.width(), b.width()) < total / 3:
            cam = round(total * 5 / 9)
            # the first request after a re-dock only wakes the stale layout up; the second (next turn of the loop) sticks
            self.resizeDocks([a, b], [cam - 2, total - cam + 2], Qt.Horizontal)
            QTimer.singleShot(20, self, lambda: self.resizeDocks([a, b], [cam, total - cam], Qt.Horizontal))

    def eventFilter(self, o, ev):
        if ev.type() in (QEvent.Resize, QEvent.Move) and o in self.docks:
            self._poke()
        return False

    def _arrange(self):
        """Camera on the left, panels on the right, side by side."""
        self._auto = None; self._restored = False
        for d in self.docks:
            d.setFloating(False); self.removeDockWidget(d)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.cam_dock)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.panels_dock)
        self.splitDockWidget(self.cam_dock, self.panels_dock, Qt.Horizontal)
        for d in self.docks:
            d.show()
        self._sized = False
        QTimer.singleShot(0, self.apply_default_sizes)

    def apply_default_sizes(self):
        """Camera : panels = 5 : 4 (the original proportions)."""
        if self.width() <= 0:
            return
        self.layout().activate()
        if not self._restored and not any(d.isFloating() or d.isHidden() for d in self.docks) and self.dockWidgetArea(self.cam_dock) == \
                self.dockWidgetArea(self.panels_dock) and not self.tabifiedDockWidgets(self.cam_dock):
            total = self.cam_dock.width() + self.panels_dock.width()
            self.resizeDocks([self.cam_dock, self.panels_dock], [round(total * 5 / 9), total - round(total * 5 / 9)],
                             Qt.Horizontal)
        self._sized = True
        self._quiet = False
        self.adapt()

    # ---- not enough room for two docks side by side: they become tabs until the window is wide again
    def side_by_side_min(self):
        """Width the two docks need next to each other (their pages' minimum widths, so nothing is ever clipped)."""
        cam = max(self.cam_dock.widget().minimumSizeHint().width(), COMFORT_CAM_W)   # the Camera may be tiny when floated, but
        return cam + self.panels_dock.widget().minimumSizeHint().width() + 10      # a docked one keeps a usable width

    def _side_by_side(self):
        a, b = self.cam_dock, self.panels_dock
        return (not a.isFloating() and not b.isFloating() and not self.tabifiedDockWidgets(a)
                and self.dockWidgetArea(a) == self.dockWidgetArea(b) and abs(a.y() - b.y()) < 40 and a.x() != b.x())

    def adapt(self):
        if self._quiet or not self.isVisible():
            return
        if self._auto is not None and not self.tabifiedDockWidgets(self.cam_dock):
            self._auto = None                                   # the user pulled them apart: leave them alone
        need = self.side_by_side_min()
        if self._auto is None and self.width() < need and self._side_by_side():
            self._auto = self.saveState(VERSION)
            self._quiet = True
            self.tabifyDockWidget(self.cam_dock, self.panels_dock)
            self.cam_dock.raise_()
            self._quiet = False
        elif self._auto is not None and self.width() >= need + 24:
            auto, self._auto = self._auto, None
            self._quiet = True
            if not self.restoreState(auto, VERSION):
                self._arrange(); self.apply_default_sizes()
            self._quiet = False

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self.adapt)

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._sized:
            QTimer.singleShot(0, self.apply_default_sizes)

    def reset(self):
        """Back to the original arrangement, at once."""
        self._quiet = True
        self._arrange()
        if self.isVisible():
            self.apply_default_sizes()

    def state(self):
        """The arrangement to save (the one from before the docks were tabbed for lack of room, if they are)."""
        return self._auto if self._auto is not None else self.saveState(VERSION)

    def restore(self, data):
        """Apply a saved arrangement. Returns False (and leaves the default one) for anything unusable."""
        try:
            if isinstance(data, (bytes, bytearray)):
                data = QByteArray(bytes(data))
            if not isinstance(data, QByteArray) or data.isEmpty():
                return False
            self._quiet = True
            ok = self.restoreState(data, VERSION)
            if ok and self._sane():
                self._sized = True; self._restored = True
                QTimer.singleShot(0, lambda: setattr(self, "_quiet", False))
                return True
        except Exception:
            pass
        self.reset()
        return False

    def _sane(self):
        """A restored floating dock must be reachable on a screen."""
        screens = _screens()
        for d in self.docks:
            if d.isFloating() and screens:
                g = d.geometry()
                if not any(_area(g.intersected(s)) >= min(VISIBLE_MIN, g.width()) * min(VISIBLE_MIN, g.height())
                           for s in screens):
                    return False
        return True

    def is_default(self):
        """True when both docks sit side by side, camera on the left (the original arrangement)."""
        return (not any(d.isFloating() for d in self.docks) and not self.tabifiedDockWidgets(self.cam_dock)
                and self.cam_dock.x() < self.panels_dock.x())
