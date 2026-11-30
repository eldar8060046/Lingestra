"""'My signs' screen: searchable cards with a skeleton icon + word, filter chips, and a simple edit panel.

Everything user-provided (labels, notes, aliases, categories) is shown as plain text only
(item text roles, QLabel PlainText, QPlainTextEdit). Thumbnails are rendered lazily in small time
slices and cached per (sign id, mirror state), so flipping the mirror never shows a stale icon.
MIRROR is display-only: the library data and what the recogniser gets are never flipped.
"""
import html
import re
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog, QFileDialog, QHBoxLayout,
                               QFrame, QBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QSplitterHandle, QStyle, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from ..library import LibraryError, norm_text
from ..taxonomy import LANG_ESL
from . import category_picker as cp
from . import layout_state as ls
from . import package_dialogs as pd
from . import theme
from .recordings_panel import RecordingsPanel
from .widgets import (Collapsible, Switch, TickBox, auto_direction, card, frame_pixmap, heading, hint, plain_label)

ROOT = Path(__file__).resolve().parents[2]
CELL = QSize(144, 150)                # one card in the signs grid (thumbnail + up to two lines of word)
THUMB = QSize(124, 90)
LIST_PAD = 14                         # the list's frame + padding around its rows of cards
LIST_MIN_H = CELL.height() + LIST_PAD  # the least the signs list is ever squeezed to: ONE full row of cards
CARD_PAD = 4                          # space between the cell edge and the card (the word gets up to two lines)
ROLE_ID, ROLE_FLAGS = Qt.UserRole, Qt.UserRole + 1
GOAL_EXAMPLES = 3
MUTED = "color:{text_muted};font-size:{fs_body}px;"          # a style TEMPLATE: tokens follow the theme
CAPTION = "color:{text_muted};font-size:{fs_caption}px;"
TREE_W = 300                          # default width of the category card beside the list (the user can drag it)
TREE_MIN, TREE_MAX = 260, 560         # how narrow / wide the user can drag it
WIDE_MIN = 800                        # the tab is at least this wide: categories on the left, else above the list
BULK_CONFIRM = 100                    # switching on more than this many signs at once asks first
UNDO_MS = 30000
SPLIT_KEY = "my_signs_split_v2"       # saved setting: share of the signs column given to the dictionary above the edit panel
SPLIT_DEFAULT = 0.72                  # (the old key held the list's share only: a new key, so no stale value is read)
HANDLE_H = 20
ALL_CATS = "All categories"
CHIPS = (("mine", "Recorded by me"), ("inuse", "Switched on"), ("all", "All dictionary"))


def my_examples(e):
    """How many examples were recorded by the user (dictionary signs keep one dictionary example)."""
    n = e.takes if e.source == "recorded" else max(e.takes - 1, 0)
    return max(n - getattr(e, "auto", 0), 0)          # examples learned automatically are not 'recorded by me'


def is_mine(e):
    """'Recorded by me': a sign I recorded from scratch, or a dictionary sign I added my own example to."""
    return e.source == "recorded" or my_examples(e) > 0


def recordings_count(e):
    """Examples that are not the built-in dictionary clip (recorded by me or learned from a correction)."""
    return e.takes if e.source == "recorded" else max(e.takes - 1, 0)


def examples_text(e):
    n = e.takes
    txt = f"{n} example{'s' if n != 1 else ''}"
    return txt + (" - add more to improve recognition" if my_examples(e) < GOAL_EXAMPLES else "")


def _px_font(base, px, bold=False):
    f = QFont(base); f.setPixelSize(px); f.setBold(bold)
    return f


def wrap_two_lines(fm, text, width):
    """Split `text` over at most two lines for `width` px: the first line takes whole words, the second is elided.
    A text that fits (or has no space to break at) stays on one (elided) line."""
    if fm.horizontalAdvance(text) <= width:
        return [text]
    words = text.split()
    first = ""
    for i, w in enumerate(words):
        cand = (first + " " + w).strip()
        if fm.horizontalAdvance(cand) > width:
            break
        first = cand
    else:
        return [text]
    if not first:                                         # the first word alone is too wide
        return [fm.elidedText(text, Qt.ElideRight, width)]
    rest = " ".join(words[len(first.split()):])
    return [first, fm.elidedText(rest, Qt.ElideRight, width)]


class SignDelegate(QStyledItemDelegate):
    """Card = rounded skeleton icon with small badges, the word (up to two lines, elided) underneath.
    Every colour is read from the theme at paint time, so a theme switch only needs a repaint."""

    def sizeHint(self, option, index):
        return CELL

    def paint(self, p, option, index):
        flags = index.data(ROLE_FLAGS) or {}
        F = theme.FONT
        p.save(); p.setRenderHint(QPainter.Antialiasing)
        r = option.rect.adjusted(CARD_PAD, CARD_PAD, -CARD_PAD, -CARD_PAD)
        sel = bool(option.state & QStyle.State_Selected)
        over = bool(option.state & QStyle.State_MouseOver)
        if flags.get("hidden"):
            p.setOpacity(0.5)
        rad = theme.RADIUS["lg"]
        if sel:
            p.setBrush(theme.qc("primary_tint")); p.setPen(QPen(theme.qc("primary"), 2))
            box = QRectF(r).adjusted(1, 1, -1, -1)
        else:
            focus = bool(option.state & QStyle.State_HasFocus)
            p.setBrush(theme.qc("surface_hover" if over else "surface"))
            p.setPen(QPen(theme.qc("focus_ring" if focus else "border_strong" if over else "border"), 2 if focus else 1))
            box = QRectF(r).adjusted(1, 1, -1, -1) if focus else QRectF(r).adjusted(.5, .5, -.5, -.5)
        p.drawRoundedRect(box, rad, rad)
        tr = QRect(r.x() + (r.width() - THUMB.width()) // 2, r.y() + 6, THUMB.width(), THUMB.height())
        pm = index.data(Qt.DecorationRole)
        path = QPainterPath(); path.addRoundedRect(QRectF(tr), theme.RADIUS["md"], theme.RADIUS["md"])
        p.save(); p.setClipPath(path)
        if isinstance(pm, QPixmap):
            p.drawPixmap(tr, pm)
        else:
            p.fillRect(tr, theme.qc("stage_bg"))
        p.restore()
        # badges (top left of the picture)
        y, f = tr.y() + 4, _px_font(option.font, F["caption"], True)
        p.setFont(f); fm = QFontMetrics(f)
        n_mine = int(flags.get("mine") or 0)               # how many recordings of mine this sign has
        for key, text, col in (("active", "On", "success"), ("mine", f"Mine {n_mine}" if n_mine > 1 else "Mine", "badge_mine")):
            if flags.get(key):
                w, h = fm.horizontalAdvance(text) + 14, 18
                p.setPen(Qt.NoPen); p.setBrush(theme.qc(col)); p.drawRoundedRect(QRect(tr.x() + 4, y, w, h), h / 2, h / 2)
                p.setPen(theme.qc("on_primary")); p.drawText(QRect(tr.x() + 4, y, w, h), Qt.AlignCenter, text)
                y += h + 3
        # the word: one or two lines, centred in the space under the picture
        f2 = _px_font(option.font, F["body"], True); fm2 = QFontMetrics(f2)
        f3 = _px_font(option.font, F["caption"]); fm3 = QFontMetrics(f3)
        full = str(index.data(Qt.DisplayRole) or "")
        suffix = str(flags.get("suffix") or "")
        avail = r.width() - 12
        if suffix and full.endswith(suffix):              # 'Brown' + a small, muted '(variant 2 of 3)' underneath
            lines = [(fm2.elidedText(full[:-len(suffix)].rstrip(), Qt.ElideRight, avail), f2, "text", fm2.height()),
                     (fm3.elidedText(suffix, Qt.ElideRight, avail), f3, "text_muted", fm3.height())]
        else:
            lines = [(t, f2, "text", fm2.height()) for t in wrap_two_lines(fm2, full, avail)]
        top = tr.bottom() + 1 + max((r.bottom() - 5 - tr.bottom() - sum(l[3] for l in lines)) // 2, 4)
        for txt, font, col, h in lines:
            p.setFont(font); p.setPen(theme.qc(col))
            p.drawText(QRect(r.x() + 6, top, avail, h), Qt.AlignHCenter | Qt.AlignVCenter | Qt.TextSingleLine, txt)
            top += h
        p.restore()


class GripHandle(QSplitterHandle):
    """Drag bar between the signs list and the edit panel: a centred grip of three dots."""

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.hover = False
        self.setCursor(Qt.SplitVCursor); self.setMouseTracking(True)
        self.setToolTip("Drag to make the signs list taller or shorter\n(double-click to put it back)")
        self.setAccessibleName("Drag to make the signs list taller or shorter")
        theme.bind(self, lambda w: w.update())

    def enterEvent(self, e):
        self.hover = True; self.update(); super().enterEvent(e)

    def leaveEvent(self, e):
        self.hover = False; self.update(); super().leaveEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self.splitter().drag_finished()

    def mouseDoubleClickEvent(self, e):
        self.splitter().reset_ratio()

    def paintEvent(self, _e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        down = bool(self.hover or (QApplication.mouseButtons() & Qt.LeftButton and self.underMouse()))
        r = QRectF(self.rect()).adjusted(.5, 4.5, -.5, -4.5)
        p.setPen(QPen(theme.qc("primary" if down else "border_strong"), 1))
        p.setBrush(theme.qc("primary_tint" if down else "handle"))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setPen(Qt.NoPen); p.setBrush(theme.qc("primary" if down else "text_muted"))
        cx, cy = r.center().x(), r.center().y()
        for dx in (-12, 0, 12):
            p.drawEllipse(QRectF(cx + dx - 2.5, cy - 2.5, 5, 5))
        p.end()


class GripSplitter(QSplitter):
    """Vertical splitter with a visible grip. Remembers a ratio (top share) the owner persists."""
    drag_done = Signal()
    reset_done = Signal()

    def __init__(self, parent=None):
        super().__init__(Qt.Vertical, parent)
        self.setChildrenCollapsible(False); self.setHandleWidth(HANDLE_H)
        self.ratio = SPLIT_DEFAULT
        self._busy = False
        self.installEventFilter(self)

    def createHandle(self):
        return GripHandle(self.orientation(), self)

    def drag_finished(self):
        t, b = self.sizes()[:2]
        if t + b > 0:
            self.ratio = t / (t + b)
        self.drag_done.emit()

    def reset_ratio(self):
        self.ratio = SPLIT_DEFAULT; self.apply_ratio(); self.reset_done.emit()

    def apply_ratio(self):
        if self._busy or self.count() < 2:
            return
        total = sum(self.sizes())
        if total <= 0:
            return
        lo = self.widget(0).minimumHeight()
        hi = total - self.widget(1).minimumHeight()
        top = max(lo, min(int(round(total * self.ratio)), hi))
        if abs(top - self.sizes()[0]) > 1:
            self._busy = True
            try:
                self.setSizes([top, total - top])
            finally:
                self._busy = False

    def eventFilter(self, o, ev):
        if o is self and ev.type() == QEvent.Resize:
            QTimer.singleShot(0, self.apply_ratio)
        return False

    def showEvent(self, ev):
        super().showEvent(ev); QTimer.singleShot(0, self.apply_ratio)


class PageScroll(QScrollArea):
    """Gives its page the viewport size, but never less than the page's real minimum height (then it scrolls).
    (QScrollArea's own 'resizable' mode sizes wrapped-text pages by their preferred height instead.)"""

    def __init__(self, fit_width=False):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame); self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.keep = None                  # a child that must stay in view (the list) when squeezed
        self.fit_width = fit_width        # never narrower than the page (a column inside a splitter: it has no sideways scroll)

    def minimumSizeHint(self):
        s, w = super().minimumSizeHint(), self.widget()
        if self.fit_width and w is not None:
            return QSize(max(s.width(), w.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()), s.height())
        return s

    def setWidget(self, w):
        super().setWidget(w); w.installEventFilter(self); self.fit()

    def fit(self):
        w = self.widget()
        if w is None:
            return
        vp = self.viewport().size()
        h = max(vp.height(), w.minimumSizeHint().height())
        w.resize(vp.width(), h)
        self.reveal()

    def reveal(self):
        """Squeezed (the page is taller than the view): scroll just enough that `keep` (the list) is in view, never zero rows."""
        k, w, sb = self.keep, self.widget(), self.verticalScrollBar()
        if k is None or w is None or sb.maximum() <= 0:
            return
        y = k.mapTo(w, QPoint(0, 0)).y()
        need = min(k.height(), self.viewport().height())      # all of it when it fits (list + its filter row), else its start
        v = max(y + need - self.viewport().height(), min(sb.value(), y))
        v = max(0, min(v, sb.maximum()))
        if v != sb.value():
            sb.setValue(v)

    def resizeEvent(self, e):
        super().resizeEvent(e); self.fit()

    def eventFilter(self, o, ev):
        if o is self.widget() and ev.type() in (QEvent.LayoutRequest, QEvent.Show):
            QTimer.singleShot(0, self.fit)
        return False


class AdaptiveRow(QWidget):
    """Text on the left, buttons on the right; when the column is narrow the buttons drop below the text."""

    def __init__(self, label, buttons, parent=None):
        super().__init__(parent)
        self.label, self.buttons = label, buttons
        S = theme.SPACE
        self.box = QBoxLayout(QBoxLayout.LeftToRight, self); self.box.setContentsMargins(0, 0, 0, 0); self.box.setSpacing(S[1])
        self.box.addWidget(label, 1)
        self.btns = QWidget(); bl = QHBoxLayout(self.btns); bl.setContentsMargins(0, 0, 0, 0); bl.setSpacing(S[1])
        for b in buttons:
            bl.addWidget(b)
        self.box.addWidget(self.btns)

    def resizeEvent(self, e):
        need = self.label.sizeHint().width() + self.btns.sizeHint().width() + 2 * theme.SPACE[1]
        d = QBoxLayout.LeftToRight if self.width() >= need else QBoxLayout.TopToBottom
        if self.box.direction() != d:
            self.box.setDirection(d)
        super().resizeEvent(e)


class SignList(QListWidget):
    """The signs list. Selected signs can be dragged onto a node of the category tree (drag payload = sign ids)."""

    def mimeTypes(self):
        return [cp.SIGN_MIME]

    def mimeData(self, items):
        return cp.sign_mime([it.data(ROLE_ID) for it in items])


class LibraryTab(QWidget):
    play_entry = Signal(str)             # sign id -> main view plays its animation
    play_phrase = Signal(list, list)     # (sign ids, words not found)
    record_requested = Signal(str, str)  # ('replace' | 'take', sign id)
    changed = Signal()                   # an edit / switch was saved (templates + label_map must be refreshed)
    teach_first = Signal()               # 'teach your first sign' call to action
    message = Signal(str)
    form_filled = Signal()               # the detail form was refreshed (the main window adds the learned-examples list)
    watch_take = Signal(str, int)        # (sign id, example number): play that example of mine in the main view

    def __init__(self, library, editable=True, model_loaded=True, parent=None):
        super().__init__(parent)
        self.lib, self.editable, self.model_loaded = library, editable, model_loaded
        self.cur = None                  # id of the sign shown in the edit panel
        self.mirror = True               # display only
        self._cache = {}                 # (id, mirror) -> QPixmap
        self._queue = []                 # ids waiting for a thumbnail
        self._phrase = ([], [])
        self.confirm = self._ask         # tests replace these hooks (no modal dialogs)
        self.choose_dir = self._pick_dir
        self.confirm_many = self._ask_many
        self.undo_ms = UNDO_MS
        self._undo = None                # {ids: previous states} of the last bulk switch-off
        self._settings_io = None         # (get, set) installed by bind_settings; default: the window / the store
        self._mem_settings = {}
        self.category = None             # name of the category node chosen in the tree (None = all / a language)
        self.node = None                 # taxonomy node chosen in the tree (None = 'All signs')
        self.tax = getattr(library, "taxonomy", None)
        self._tree_busy = False
        self.ask_name = lambda title, label, text="": cp.ask_name(self, title, label, text)       # tests replace these hooks
        self.show_error = lambda text: cp.show_error(self, text)
        self.pick_category = lambda title, text, default=None: cp.pick_category(self, self.lib, title, text, default)
        self.make_export_dialog = lambda: pd.ExportDialog(self, self.lib, self.selected_ids(), self.node)   # tests replace these
        self.make_import_dialog = lambda: pd.ImportDialog(self, self.lib)
        self.run_dialog = lambda dlg: dlg.exec() == QDialog.Accepted
        self.inform = lambda title, text: QMessageBox.information(self, title, text)
        self._debounce = QTimer(self); self._debounce.setSingleShot(True); self._debounce.setInterval(160)
        self._debounce.timeout.connect(self.refresh)
        self._vis = QTimer(self); self._vis.setSingleShot(True); self._vis.setInterval(30)
        self._vis.timeout.connect(self._collect_visible)
        self._fill = QTimer(self); self._fill.setInterval(8); self._fill.timeout.connect(self._fill_some)
        self._undo_timer = QTimer(self); self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(self._hide_undo)
        self._tree_timer = QTimer(self); self._tree_timer.setSingleShot(True); self._tree_timer.setInterval(0)
        self._tree_timer.timeout.connect(self.reload)
        self._build()
        if self.tax is not None:
            self.tax.listeners.append(self._tax_changed)       # a category was changed elsewhere (a picker, an import)
        self.split.ratio = self._load_ratio()
        self._pick_default_chip()
        self.refresh()

    # ------------------------------------------------------------------ library helpers (guarded)
    def _can_switch(self):
        return hasattr(self.lib, "set_active") and hasattr(self.lib, "is_active")

    def is_active(self, e):
        if hasattr(self.lib, "is_active"):
            try:
                return bool(self.lib.is_active(e.id))
            except Exception:
                return False
        return e.source == "recorded" or e.takes > 1

    def in_use_count(self):
        return sum(1 for e in self.lib.entries() if self.is_active(e))

    # ------------------------------------------------------------------ construction
    def _build(self):
        S, CH = theme.SPACE, theme.CONTROL
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0)
        # the whole screen scrolls when the window is very small, so nothing is ever cut off
        self.page_scroll = PageScroll()
        body = QWidget(); body.setObjectName("page"); self.body = body
        self.page_scroll.setWidget(body); outer.addWidget(self.page_scroll)
        v = QVBoxLayout(body); v.setContentsMargins(0, 0, S[1], 0); v.setSpacing(S[1])
        title = QVBoxLayout(); title.setSpacing(S[0] // 2)
        title.addWidget(heading("My signs", theme.FONT["h1"]))
        title.addWidget(hint("Tap a sign to watch it, then switch it on to use it."))
        v.addLayout(title)
        self.search = QLineEdit(); self.search.setClearButtonEnabled(True); self.search.setMinimumHeight(CH["md"])
        ph = "Search for a word, in English or Arabic (for example: mother, أم)"
        self.search.setPlaceholderText(ph); self.search.setToolTip(ph)          # (the tooltip shows it in full on a narrow screen)
        self.search.textChanged.connect(self._on_search_text)
        self.search.returnPressed.connect(self.on_enter)
        v.addWidget(self.search)

        fl = QHBoxLayout(); fl.setSpacing(S[1])
        self.chip_group = QButtonGroup(self); self.chip_group.setExclusive(True); self.chips = {}
        for key, text in CHIPS:
            b = cp.sized_btn(text, "chip", CH["sm"]); b.setCheckable(True); b.setMinimumWidth(b.fontMetrics().horizontalAdvance(text) + 2 * S[3])
            self.chip_group.addButton(b); self.chips[key] = b; fl.addWidget(b)
            b.toggled.connect(self._filters_changed)
        fl.addStretch(1)
        v.addLayout(fl)

        # the category tree beside (wide) or above (narrow) everything about the signs
        self.main_box = main = QBoxLayout(QBoxLayout.LeftToRight); main.setSpacing(S[2])
        self.tree_split = ls.DotSplitter(Qt.Horizontal, body)       # wide: a draggable divider between the card and the list
        self.tree_split.setChildrenCollapsible(False); self.tree_split.setHandleWidth(11)
        self.tree_split.reset_requested.connect(self.reset_tree_width)
        self.tree_split.hide()
        self._tree_w = ls.read_int(ls.K_TREE_W, TREE_W, TREE_MIN, TREE_MAX)
        self._tree_ready = False                                # True once the saved width was applied (then resizes are the user's)
        self._tree_save = ls.Debounce(self._save_tree_w, parent=self)
        main.addWidget(self._build_tree_panel())
        right = QWidget(); right.setObjectName("signs_col"); rv = QVBoxLayout(right); self.signs_col = right
        rv.setContentsMargins(0, 0, 0, 0); rv.setSpacing(S[1])
        main.addWidget(right, 1)
        self.tree_panel.installEventFilter(self)
        v.addLayout(main, 1)
        # the draggable divider lives in the signs column only (the category card keeps the full height beside it):
        # above it the sign dictionary (in a scroll area, so a squeezed top part scrolls and never blocks the drag),
        # below it the edit panel of the chosen sign
        split = GripSplitter(); self.split = split; rv.addWidget(split, 1)
        self.dict_scroll = PageScroll(fit_width=True)
        dict_body = QWidget(); self.dict_body = dict_body
        self.dict_scroll.setWidget(dict_body); split.addWidget(self.dict_scroll)
        v = QVBoxLayout(dict_body); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(S[1])

        # (the old category drop-down is kept in sync with the tree but hidden: the tree replaced it)
        self.cat_combo = QComboBox(self.body); self.cat_combo.hide()
        self.cat_combo.currentIndexChanged.connect(self._category_changed)
        self.count = plain_label("", wrap=True, style=MUTED)
        self.b_move_sel = cp.sized_btn("Move selected to...", "", CH["sm"], tip="Move the selected signs to a category (hold Ctrl or Shift to select several)")
        self.b_move_sel.clicked.connect(self.move_selected_dialog)
        self.b_new_sign = cp.sized_btn("Record a new sign", "primary", CH["sm"], tip="Record a new sign and choose its category")
        self.b_new_sign.clicked.connect(self.record_new)
        self.b_pkg_export = cp.sized_btn("Export...", "", CH["sm"], tip="Save signs (with their examples) in a file to share or keep")
        self.b_pkg_import = cp.sized_btn("Import...", "", CH["sm"], tip="Add signs from a file someone gave you")
        self.b_pkg_export.clicked.connect(self.open_export); self.b_pkg_import.clicked.connect(self.open_import)
        cr = QHBoxLayout(); cr.setSpacing(S[1])                         # how many signs, and the actions on them
        cr.addWidget(self.count, 1); cr.addWidget(self.b_move_sel); cr.addWidget(self.b_new_sign)
        v.addLayout(cr)
        self._fill_categories()
        self._fill_tree()
        v.addWidget(self._build_bulk())

        self.phrase_row = QWidget(); pr = QHBoxLayout(self.phrase_row); pr.setContentsMargins(0, 0, 0, 0); pr.setSpacing(S[1])
        self.phrase_btn = cp.sized_btn("Show the whole phrase", "primary", CH["md"])
        self.phrase_btn.clicked.connect(self.play_current_phrase); self.phrase_btn.hide()
        self.missing = plain_label("", wrap=True, style="color:{warning_text};font-size:{fs_body}px;"); self.missing.hide()
        pr.addWidget(self.phrase_btn); pr.addWidget(self.missing, 1)
        self.phrase_row.hide(); v.addWidget(self.phrase_row)

        top = QWidget(); tl = QVBoxLayout(top); tl.setContentsMargins(0, 0, 0, 0); tl.setSpacing(S[0])
        self.empty = plain_label("", wrap=True, style="color:{text_muted};font-size:{fs_body_lg}px;padding:12px;")
        self.empty.setAlignment(Qt.AlignCenter); self.empty.hide()
        self.b_first = cp.sized_btn("Teach my first sign", "primary", CH["lg"], size_px=theme.FONT["title"])
        self.b_first.clicked.connect(self.teach_first); self.b_first.hide()
        self.list = SignList(); self.list.setObjectName("signlist")
        theme.style(self.list, "QListWidget#signlist{background:{surface_alt};border:1px solid {border};"
                               "border-radius:{radius_lg}px;padding:4px;outline:none;}")
        theme.bind(self.list, lambda w: w.viewport().update())
        self.list.setViewMode(QListView.IconMode); self.list.setResizeMode(QListView.Adjust)
        self.list.setMovement(QListView.Static); self.list.setUniformItemSizes(True)
        self.list.setGridSize(CELL); self.list.setSpacing(0); self.list.setWrapping(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)      # several signs: move / drag them together
        self.list.setDragEnabled(True); self.list.setDragDropMode(QAbstractItemView.DragOnly)
        self.list.setDefaultDropAction(Qt.MoveAction)
        self.list.itemSelectionChanged.connect(self._update_selection_buttons)
        self.list.setItemDelegate(SignDelegate(self.list)); self.list.setMinimumHeight(LIST_MIN_H)
        self.list.itemClicked.connect(lambda it: self.play_entry.emit(it.data(ROLE_ID)))
        self.list.itemDoubleClicked.connect(lambda it: self.play_entry.emit(it.data(ROLE_ID)))
        self.list.itemActivated.connect(lambda it: self.play_entry.emit(it.data(ROLE_ID)))
        self.list.currentItemChanged.connect(self._on_current)
        self.list.verticalScrollBar().valueChanged.connect(lambda _: self._vis.start())
        tl.addWidget(self.empty); tl.addWidget(self.b_first, 0, Qt.AlignHCenter); tl.addWidget(self.list, 1)
        self.chk_hidden = TickBox("Show signs I hid")
        f = self.chk_hidden.font(); f.setPixelSize(theme.FONT["body"]); self.chk_hidden.setFont(f)
        self.chk_hidden.toggled.connect(self._filters_changed)
        br = QHBoxLayout(); br.setSpacing(S[1])                         # under the list: the filter, and the sign files
        br.addWidget(self.chk_hidden); br.addStretch(1); br.addWidget(self.b_pkg_export); br.addWidget(self.b_pkg_import)
        tl.addLayout(br)
        top_min = LIST_MIN_H + S[0] + max(self.chk_hidden.sizeHint().height(), CH["sm"])
        top.setMinimumHeight(top_min); v.addWidget(top, 1)
        self.dict_scroll.keep = top                    # a squeezed dictionary always scrolls to show one full row of the list
        self.dict_scroll.setMinimumHeight(top_min)     # ...so the divider can go up until just that is left
        panel = self._build_edit(); self.panel = panel
        panel.setMinimumHeight(self.PANEL_MIN)
        split.addWidget(panel)
        split.setStretchFactor(0, 1); split.setStretchFactor(1, 1)
        split.drag_done.connect(self._save_ratio); split.reset_done.connect(self._save_ratio)
        theme.bind(self, LibraryTab._on_theme)
        self._adapt()

    def _on_theme(self):
        """Thumbnails bake the skeleton colours of the theme they were drawn in: draw them again."""
        self._cache.clear(); self._queue = []
        for i in range(self.list.count()):
            self.list.item(i).setData(Qt.DecorationRole, None)
        self.list.viewport().update()
        self._vis.start()

    # ------------------------------------------------------------------ responsive layout
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._adapt()

    def _adapt(self):
        """Wide: the category tree is a card on the left. Narrow (the usual case beside the big stage): the tree
        sits above the list behind a 'Categories' header that opens and closes it."""
        if not hasattr(self, "main_box") or self.tax is None:
            return
        wide = self.width() >= WIDE_MIN
        if wide == getattr(self, "_wide", None):
            return
        self._wide = wide
        self._tree_ready = False
        self.main_box.setDirection(QBoxLayout.TopToBottom)
        if wide:                                                # the card and the list live in the draggable splitter
            self.main_box.removeWidget(self.tree_panel); self.main_box.removeWidget(self.signs_col)
            self.tree_panel.setMinimumWidth(max(TREE_MIN, self.tree_panel.minimumSizeHint().width()))
            self.tree_panel.setMaximumWidth(TREE_MAX)
            self.tree_split.addWidget(self.tree_panel); self.tree_split.addWidget(self.signs_col)
            self.tree_split.setStretchFactor(0, 0); self.tree_split.setStretchFactor(1, 1)
            self.main_box.addWidget(self.tree_split, 1); self.tree_split.show()
            QTimer.singleShot(0, self._apply_tree_w)
        else:
            self.main_box.removeWidget(self.tree_split); self.tree_split.hide()
            self.tree_panel.setMinimumWidth(0); self.tree_panel.setMaximumWidth(16777215)
            if self.main_box.indexOf(self.tree_panel) < 0:            # (not there yet only after having been wide)
                self.main_box.addWidget(self.tree_panel)
            if self.main_box.indexOf(self.signs_col) < 0:
                self.main_box.addWidget(self.signs_col, 1)
            self.tree_panel.show(); self.signs_col.show()
        self.tree_title.setVisible(wide); self.tree_fold.toggle.setVisible(not wide)
        self.tree_fold.set_open(True if wide else self._tree_open)
        self.tree_fold.body.setVisible(True if wide else self._tree_open)
        self.tree.setMinimumHeight(CELL.height() // 2 if wide else 160)
        m = theme.SPACE[2] if wide else theme.SPACE[1]                 # a folded header is a slim bar
        self.tree_panel.layout().setContentsMargins(m, m if wide else theme.SPACE[0], m, m if wide else theme.SPACE[0])

    # ------------------------------------------------------------------ draggable divider (category card | signs list)
    def _apply_tree_w(self):
        """Give the category card its saved width (wide layout only; retried when the tab is first shown)."""
        if not getattr(self, "_wide", False):
            return
        total = self.tree_split.width()
        if total <= 0 or not self.tree_split.isVisible():
            return
        w = max(self.tree_panel.minimumWidth(), min(self._tree_w, self.tree_panel.maximumWidth(),
                                                     total - self.tree_split.handleWidth() - self.signs_col.minimumSizeHint().width()))
        self._tree_ready = False
        try:
            self.tree_split.setSizes([w, max(total - w, 1)])
        finally:
            self._tree_ready = True

    def tree_width(self):
        """Width of the category card beside the list (the saved / default one while the layout is narrow)."""
        return self.tree_panel.width() if getattr(self, "_wide", False) and self._tree_ready else self._tree_w

    def set_tree_width(self, w):
        self._tree_w = max(TREE_MIN, min(int(w), TREE_MAX)); self._apply_tree_w()
        if getattr(self, "_wide", False):
            self._tree_save.poke()

    def reset_tree_width(self):
        self._tree_save.cancel(); self._tree_w = TREE_W; self._apply_tree_w(); ls.write(ls.K_TREE_W, TREE_W)

    def _save_tree_w(self):
        if getattr(self, "_wide", False) and self._tree_ready and self.tree_panel.width() > 0:
            self._tree_w = max(TREE_MIN, min(self.tree_panel.width(), TREE_MAX))
        ls.write(ls.K_TREE_W, self._tree_w)

    def flush_layout(self):
        self._tree_save.flush()

    def reset_layout(self):
        """Settings > Reset layout: both dividers back to where they started."""
        self.reset_tree_width(); self.split.reset_ratio()

    def eventFilter(self, o, ev):
        if o is self.tree_panel and ev.type() == QEvent.Resize and getattr(self, "_tree_ready", False) \
                and getattr(self, "_wide", False):
            self._tree_w = max(TREE_MIN, min(self.tree_panel.width(), TREE_MAX)); self._tree_save.poke()
        return False

    def showEvent(self, ev):
        super().showEvent(ev)
        if getattr(self, "_wide", False) and not self._tree_ready:
            QTimer.singleShot(0, self._apply_tree_w)

    # ------------------------------------------------------------------ category tree
    def _build_tree_panel(self):
        S, CH = theme.SPACE, theme.CONTROL
        panel = card(); self.tree_panel = panel                 # (a card, like the other panels)
        self._tree_open = False                                 # narrow layout: is the tree folded open?
        tv = QVBoxLayout(panel); tv.setContentsMargins(S[2], S[2], S[2], S[2]); tv.setSpacing(S[1])
        self.tree_title = plain_label("Categories", style=CAPTION + "font-weight:bold;")
        self.tree_fold = Collapsible("Categories")              # narrow layout: the header that opens the tree
        self.tree_fold.toggle.toggled.connect(self._tree_folded)
        tv.addWidget(self.tree_title); tv.addWidget(self.tree_fold)
        self.tree = None
        if self.tax is None:                                  # (a library without a taxonomy: no tree)
            panel.hide(); return panel
        inner = self.tree_fold.body_layout; inner.setContentsMargins(0, 0, 0, 0); inner.setSpacing(S[1])
        self.tree = cp.CategoryTree(self.tax, all_item="All signs", drag=True)
        self.tree.setMinimumHeight(2 * CELL.height())
        self.tree.setToolTip("Drag a category onto another one to move it, or signs onto a category to put them there")
        self.tree.currentItemChanged.connect(self._tree_current)
        self.tree.node_dropped.connect(self.on_node_dropped)
        self.tree.signs_dropped.connect(self.on_signs_dropped)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_context)
        inner.addWidget(self.tree, 1)
        self.tbtns = {}
        grid = QVBoxLayout(); grid.setSpacing(S[1])
        rows = ((("new", "New category"), ("sub", "New sub-category")), (("rename", "Rename"), ("delete", "Delete")),
                (("up", "Move up"), ("down", "Move down")))
        actions = dict(new=self.new_category, sub=self.new_subcategory, rename=self.rename_node, delete=self.delete_node,
                       up=lambda: self.move_node_step(-1), down=lambda: self.move_node_step(1))
        for pair in rows:
            r = QHBoxLayout(); r.setSpacing(S[1])
            for key, text in pair:
                b = cp.sized_btn(text, "danger" if key == "delete" else "", CH["sm"])
                theme.style(b, "QPushButton{padding:4px 6px;font-size:{fs_caption}px;}")        # two to a row in a narrow card
                b.clicked.connect(lambda _=False, f=actions[key]: f())
                self.tbtns[key] = b; r.addWidget(b, 1)
            grid.addLayout(r)
        inner.addLayout(grid)
        self.tree_hint = hint("", theme.FONT["caption"]); inner.addWidget(self.tree_hint)
        self._tree_current_name()
        return panel

    def _tree_folded(self, on):
        self._tree_open = bool(on)

    def _tree_current_name(self):
        """Narrow layout: the folded header names the chosen category."""
        if self.tree is None:
            return
        it = self.tree.currentItem()
        name = it.text(0).split("  (")[0] if it is not None else "All signs"
        self.tree_fold.set_title(f"Categories: {name}")
        self.tree_fold.toggle.setToolTip("Show or hide the categories")

    def tree_editable(self):
        """The tree can be changed only when signs can be saved at all (persistent store, not read-only)."""
        return bool(self.editable and self.tax is not None and getattr(self.lib, "persistent", True))

    def _tax_changed(self, _changed=None):
        try:
            self._tree_timer.start()                           # one refresh, after the current change is finished
        except RuntimeError:                                   # this tab was deleted
            if self._tax_changed in self.tax.listeners:
                self.tax.listeners.remove(self._tax_changed)

    def _fill_tree(self):
        """Rebuild the tree with the sign counts (signs that are not hidden), keep the chosen node."""
        if self.tax is None:
            return
        entries = self.lib.entries()
        counts = cp.counts_by_node(self.tax, entries); counts[cp.ALL_NODE] = len(entries)
        if self.node is not None and not cp.has_node(self.tax, self.node):
            self.node = None
        self._tree_busy = True
        try:
            self.tree.fill(counts)
            self.tree.select_node(self.node if self.node is not None else cp.ALL_NODE)
        finally:
            self._tree_busy = False
        self._sync_category()
        self._update_tree_buttons()
        self._tree_current_name()

    def _sync_category(self):
        """`category` (a name, for the bulk buttons) follows the chosen node; the hidden combo follows it too."""
        n = self.tax.node(self.node) if self.node is not None else None
        self.category = n["name"] if n is not None and n["kind"] == "category" else None
        self.cat_combo.blockSignals(True)
        self.cat_combo.setCurrentIndex(max(self.cat_combo.findData(self.category), 0) if self.category else 0)
        self.cat_combo.blockSignals(False)

    def _tree_current(self, it, _prev=None):
        if self._tree_busy:
            return
        nid = self.tree.node_of_item(it)
        self.node = nid or None
        self._sync_category()
        self._update_tree_buttons()
        self._tree_current_name()
        self.refresh()

    def node_ids(self):
        """Ids of the chosen node and everything below it (None = no filter)."""
        return None if self.node is None else set(cp.subtree(self.tax, self.node))

    def select_node(self, nid):
        """Choose a node in the tree (None = All signs)."""
        return self.tree.select_node(nid if nid is not None else cp.ALL_NODE)

    def selected_category_node(self):
        """The chosen node when it is a category (a default place for a new sign), else None."""
        if self.tax is None or self.node is None or not cp.has_node(self.tax, self.node):
            return None
        return self.node if self.tax.node(self.node)["kind"] == "category" else None

    def _update_tree_buttons(self):
        if self.tax is None:
            return
        can, n = self.tree_editable(), self.node
        node = self.tax.node(n) if n is not None else None
        b = self.tbtns
        b["new"].setEnabled(can); b["sub"].setEnabled(can and node is not None)
        b["rename"].setEnabled(can and node is not None)
        b["delete"].setEnabled(can and node is not None and n != LANG_ESL)
        pos = sib = None
        if node is not None:
            sib = self.tax.children(node["parent"]); pos = sib.index(n)
        b["up"].setEnabled(can and pos is not None and pos > 0)
        b["down"].setEnabled(can and pos is not None and pos < len(sib) - 1)
        self.tree_hint.setText("" if can else "The categories can only be looked at: the safe storage is not available.")
        self.tree_hint.setVisible(not can)
        self._update_selection_buttons()

    def _update_selection_buttons(self):
        self._update_pkg_buttons()
        if not hasattr(self, "list") or not hasattr(self, "b_new_sign"):
            return
        self.b_move_sel.setEnabled(self.tree_editable() and bool(self.list.selectedItems()))
        self.b_new_sign.setEnabled(self.editable)

    def can_import(self):
        """Signs can be imported only when they can be saved (editable and a persistent store)."""
        return bool(self.editable and getattr(self.lib, "persistent", True))

    def _update_pkg_buttons(self):
        if not hasattr(self, "b_pkg_import"):
            return
        self.b_pkg_import.setEnabled(self.can_import())
        try:
            has = bool(self.lib.entries())
        except Exception:
            has = False
        self.b_pkg_export.setEnabled(has)

    def _tree_do(self, fn):
        """Run a taxonomy change; a LibraryError is shown in a message box, never raised. Returns fn()'s result or None."""
        if not self.tree_editable():
            return None
        try:
            out = fn()
        except LibraryError as ex:
            self.show_error(str(ex)); return None
        except Exception as ex:
            self.show_error(f"Could not save: {ex}"); return None
        self.reload()
        return True if out is None else out

    def _parent_for_new(self, sub):
        """Where a new category goes: below the chosen node ('sub') or beside it; a language / All: top level."""
        n = self.node
        if n is None:
            return LANG_ESL if cp.has_node(self.tax, LANG_ESL) else None
        node = self.tax.node(n)
        return n if sub or node["kind"] == "language" else node["parent"]

    def _new(self, sub):
        if not self.tree_editable():
            return None
        parent = self._parent_for_new(sub)
        if parent is None:
            return None
        where = self.tax.node(parent)["name"]
        name = self.ask_name("New sub-category" if sub else "New category", f"Name of the new category in '{where}':", "")
        if name is None:
            return None
        nid = self._tree_do(lambda: self.tax.add_node(parent, name))
        if isinstance(nid, str):
            self.select_node(nid)
        return nid

    def new_category(self):
        return self._new(False)

    def new_subcategory(self):
        return self._new(True)

    def rename_node(self):
        n = self.node
        if n is None or not self.tree_editable():
            return False
        name = self.ask_name("Rename", "New name:", self.tax.node(n)["name"])
        if name is None:
            return False
        return bool(self._tree_do(lambda: self.tax.rename_node(n, name)))

    def delete_text(self, nid):
        """The confirmation text of a delete: it says where the signs go (the parent)."""
        node = self.tax.node(nid)
        parent = self.tax.node(node["parent"]) if node["parent"] is not None else None
        dest = "Unsorted" if parent is None or parent["kind"] == "language" else parent["name"]
        n = len(self.tax.signs_in(nid)); k = len(self.tax.children(nid))
        text = f"Delete the category '{node['name']}'?\n\nIts {n:,} sign{'s' if n != 1 else ''} move to '{dest}'"
        if k:
            text += f", and its {k} sub-categor{'ies' if k != 1 else 'y'} move up with them"
        return text + ". No sign is deleted."

    def delete_node(self):
        n = self.node
        if n is None or n == LANG_ESL or not self.tree_editable():
            return False
        if not self.confirm("Delete category", self.delete_text(n)):
            return False
        ok = self._tree_do(lambda: self.tax.delete_node(n))
        return bool(ok)

    def move_node_step(self, step):
        """Move the chosen node one place up (-1) or down (+1) among its siblings."""
        n = self.node
        if n is None or not self.tree_editable():
            return False
        parent = self.tax.node(n)["parent"]
        sib = self.tax.children(parent); i = sib.index(n); j = i + step
        if not 0 <= j < len(sib):
            return False
        sib[i], sib[j] = sib[j], sib[i]
        return bool(self._tree_do(lambda: self.tax.reorder(parent, sib)))

    def on_node_dropped(self, node, parent, index):
        """A category was dropped in the tree (re-parent / reorder). Called by the tree's drop handler."""
        return bool(self._tree_do(lambda: self.tax.move_node(node, parent, index)))

    def on_signs_dropped(self, ids, nid):
        """Signs were dropped onto a node: move them all with ONE taxonomy call."""
        return self.move_signs_to(ids, nid)

    def move_signs_to(self, ids, nid):
        ids = [i for i in dict.fromkeys(ids)]
        if not ids or not self.tree_editable():
            return False
        if not nid or self.tax.node(nid)["kind"] != "category":
            if self.tree_editable():
                self.show_error("Drop the signs on a category (not on 'All signs' or on a language).")
            return False
        ok = self._tree_do(lambda: self.tax.move_signs(ids, nid))
        if ok:
            self.message.emit(f"Moved {len(ids):,} sign{'s' if len(ids) != 1 else ''} to '{self.tax.node(nid)['name']}'.")
        return bool(ok)

    def selected_ids(self):
        return [it.data(ROLE_ID) for it in self.list.selectedItems()]

    def move_selected_dialog(self):
        """'Move selected to...': choose a category, then move all selected signs at once."""
        ids = self.selected_ids()
        if not ids or not self.tree_editable():
            return False
        nid = self.pick_category("Move to...", f"Choose the category for the {len(ids):,} selected sign{'s' if len(ids) != 1 else ''}.")
        return False if nid is None else self.move_signs_to(ids, nid)

    def record_new(self):
        """'Record a new sign' (the main window asks for the word and the category when it is kept)."""
        if self.editable:
            self.record_requested.emit("new", "")

    def tree_menu(self, nid=None):
        """The right-click menu of the tree (same actions as the buttons; disabled when read-only)."""
        m = QMenu(self)
        for key, text in (("new", "New category"), ("sub", "New sub-category"), ("rename", "Rename"), ("delete", "Delete"),
                          ("up", "Move up"), ("down", "Move down")):
            a = m.addAction(text); a.setEnabled(self.tbtns[key].isEnabled())
            a.triggered.connect(lambda _=False, k=key: self.tbtns[k].click())
        return m

    def _tree_context(self, pos):
        it = self.tree.itemAt(pos)
        if it is not None:
            self.tree.setCurrentItem(it)
        self.tree_menu().exec(self.tree.viewport().mapToGlobal(pos))

    PANEL_MIN = 112          # the Save / Cancel row plus a sliver of the form

    # ------------------------------------------------------------------ remembered splitter position
    def bind_settings(self, get, set_):
        """Optional: main window hands over its own settings (get(key, default), set(key, value))."""
        self._settings_io = (get, set_)
        self.split.ratio = self._load_ratio(); self.split.apply_ratio()

    def _load_ratio(self):
        try:
            if self._settings_io:
                v = self._settings_io[0](SPLIT_KEY, None)
            else:
                st = getattr(self.lib, "store", None)
                v = (st.load_settings() if hasattr(st, "load_settings") else self._mem_settings).get(SPLIT_KEY)
            v = float(v)
            return v if 0.05 <= v <= 0.95 else SPLIT_DEFAULT
        except Exception:
            return SPLIT_DEFAULT

    def _save_ratio(self):
        v = round(float(self.split.ratio), 3)
        try:
            if self._settings_io:
                self._settings_io[1](SPLIT_KEY, v); return
            w = self.window()
            if w is not self and hasattr(w, "_save_setting"):     # the main window keeps the one true settings dict
                w._save_setting(SPLIT_KEY, v); return
            st = getattr(self.lib, "store", None)
            if hasattr(st, "save_settings") and hasattr(st, "load_settings"):
                cur = dict(st.load_settings() or {}); cur[SPLIT_KEY] = v; st.save_settings(cur)
                if hasattr(st, "audit"):
                    st.audit("settings_update", "settings", "signer", {"key": SPLIT_KEY})
                return
        except Exception:
            pass                                                  # never break the screen over a setting
        self._mem_settings[SPLIT_KEY] = v

    # ------------------------------------------------------------------ switch on / off in bulk
    def _build_bulk(self):
        S, CH = theme.SPACE, theme.CONTROL
        box = card(); self.bulk_box = box
        bl = QVBoxLayout(box); bl.setContentsMargins(S[2], S[1], S[2], S[1]); bl.setSpacing(S[1])
        self.all_label = plain_label("", style="font-size:{fs_body_lg}px;font-weight:bold;")
        self.b_all_on = cp.sized_btn("Switch all on", "", CH["sm"]); self.b_all_off = cp.sized_btn("Switch all off", "", CH["sm"])
        self.b_all_on.setToolTip("Switch on every sign in the dictionary (signs you hid stay as they are)")
        self.b_all_off.setToolTip("Switch off every sign, including the ones you recorded. You can undo it for a little while.")
        self.b_all_on.clicked.connect(lambda: self.bulk(None, True)); self.b_all_off.clicked.connect(lambda: self.bulk(None, False))
        self.b_groups = cp.sized_btn("Switch by group...", "", CH["sm"])
        self.b_groups.setToolTip("Switch a whole collection (recorded by me, switched on, dictionary) "
                                 "or any category on or off")
        self.b_groups.clicked.connect(self.open_groups)
        self.all_row = AdaptiveRow(self.all_label, [self.b_all_on, self.b_all_off, self.b_groups]); bl.addWidget(self.all_row)
        self.cat_label = plain_label("", wrap=True, style="font-size:{fs_body_lg}px;")
        self.b_cat_on = cp.sized_btn("Switch on", "", CH["sm"]); self.b_cat_off = cp.sized_btn("Switch off", "", CH["sm"])
        self.b_cat_on.clicked.connect(lambda: self.bulk(self.category, True))
        self.b_cat_off.clicked.connect(lambda: self.bulk(self.category, False))
        self.cat_row = AdaptiveRow(self.cat_label, [self.b_cat_on, self.b_cat_off]); bl.addWidget(self.cat_row)
        # undo bar
        self.undo_bar = QFrame(); self.undo_bar.setObjectName("undobar")
        theme.style(self.undo_bar, "QFrame#undobar{background:{warning_tint};border:1px solid {warning@45};"
                                   "border-radius:{radius_md}px;}")
        ul = QHBoxLayout(self.undo_bar); ul.setContentsMargins(S[1] + 4, S[0], S[0], S[0]); ul.setSpacing(S[1])
        self.undo_label = plain_label("", wrap=True, style="font-size:{fs_body_lg}px;font-weight:bold;color:{warning_text};")
        self.b_undo = cp.sized_btn("Undo", "primary", CH["sm"]); self.b_undo.clicked.connect(self.undo_bulk)
        ul.addWidget(self.undo_label, 1); ul.addWidget(self.b_undo)
        self.undo_bar.hide(); bl.addWidget(self.undo_bar)
        return box

    def _fill_categories(self):
        keep = self.category
        cats = [c for c in self.lib.categories() if c] if hasattr(self.lib, "categories") else []
        self.cat_combo.blockSignals(True)
        self.cat_combo.clear(); self.cat_combo.addItem(ALL_CATS, None)
        for c in cats:
            self.cat_combo.addItem(c, c)
        i = self.cat_combo.findData(keep) if keep else 0
        self.cat_combo.setCurrentIndex(max(i, 0))
        self.cat_combo.blockSignals(False)

    def _node_named(self, name):
        """The category node called `name`: a top-level one of the Emirati language first, else the first anywhere."""
        if self.tax is None or not name:
            return None
        nid = self.tax.find_child(LANG_ESL, name)
        if nid is not None:
            return nid
        k = norm_text(name)
        for top in self.tax.children(None):
            for n in cp.subtree(self.tax, top):
                if self.tax.node(n)["kind"] == "category" and norm_text(self.tax.node(n)["name"]) == k:
                    return n
        return None

    def set_category(self, name):
        """Choose a category by name in the tree (None = all signs)."""
        if self.tax is None:
            return
        self.select_node(self._node_named(name) if name else None)

    def _category_changed(self, *_):
        self.set_category(self.cat_combo.currentData())

    def node_entries(self):
        """Signs (not hidden) of the chosen node's whole sub-tree; None when no node is chosen."""
        ids = self.node_ids()
        return None if ids is None else [e for e in self.lib.entries() if e.node_id in ids]

    def active_counts(self, category=None):
        if category is not None and category == self.category and self.node is not None:
            es = self.node_entries()                                   # the sub-tree, not just same-named signs
            return sum(1 for e in es if self.is_active(e)), len(es)
        if hasattr(self.lib, "active_counts"):
            return self.lib.active_counts(category)
        es = [e for e in self.lib.entries() if not category or e.category == category]
        return sum(1 for e in es if self.is_active(e)), len(es)

    def update_bulk(self):
        n_on, n = self.active_counts()
        self.all_label.setText(f"Signs switched on: {n_on:,} of {n:,}")
        can = self.editable and self._can_switch() and hasattr(self.lib, "set_active_many")
        self.b_all_on.setEnabled(can and n_on < n); self.b_all_off.setEnabled(can and n_on > 0)
        cat = self.category
        if cat:
            c_on, c_n = self.active_counts(cat)
            self.cat_label.setText(f"{cat}: {c_on:,} of {c_n:,} switched on")
            tip = f"Acts on all {c_n:,} signs of '{cat}', not only the ones shown in the list"
            self.b_cat_on.setEnabled(can and c_on < c_n); self.b_cat_off.setEnabled(can and c_on > 0)
            self.cat_label.setToolTip(tip)
            self.b_cat_on.setText(f"Switch on all {cat}"); self.b_cat_off.setText(f"Switch off all {cat}")
            self.cat_row.setVisible(True)
        else:
            tip = "Choose a category above to switch a whole category on or off"
            self.cat_label.setText("Pick a category above to use these buttons.")
            self.cat_label.setToolTip(tip)
            self.b_cat_on.setEnabled(False); self.b_cat_off.setEnabled(False)
            self.b_cat_on.setText("Switch on"); self.b_cat_off.setText("Switch off")
            self.cat_row.setVisible(False)                   # nothing to act on until a category is chosen
        theme.style(self.cat_label, "background:transparent;font-size:{fs_body_lg}px;" + ("" if cat else "color:{text_muted};"))
        self.b_cat_on.setToolTip(tip); self.b_cat_off.setToolTip(tip)
        if not cat:
            self.b_cat_on.setToolTip(tip); self.b_cat_off.setToolTip(tip)

    def bulk(self, category, on):
        """Switch every (not hidden) sign of a category - or of all - on or off in one go."""
        if category is not None and category == self.category and self.node is not None:
            ids = [e.id for e in self.node_entries()]                  # the chosen node and its sub-categories
        else:
            ids = [e.id for e in self.lib.entries(category=category)]
        return self.bulk_ids(ids, on)

    # ---- groups: three collections and every category
    COLLECTIONS = (("mine", "Recorded by me"), ("inuse", "Switched on"), ("all", "All dictionary"))

    def group_ids(self, kind, key=None):
        """Ids (not hidden) of one group: kind 'mine' | 'inuse' | 'all' | 'category' (key = the category name)."""
        if kind == "category":
            return [e.id for e in self.lib.entries(category=key)]
        es = self.lib.entries()
        if kind == "mine":
            return [e.id for e in es if is_mine(e)]
        if kind == "inuse":
            return [e.id for e in es if self.is_active(e)]
        return [e.id for e in es]

    def groups(self):
        """[(kind, key, title, n_on, n_total)] for the three collections, then every category."""
        out = []
        for kind, title in self.COLLECTIONS:
            ids = self.group_ids(kind)
            out.append((kind, None, title, sum(1 for i in ids if self.is_active_id(i)), len(ids)))
        for c in (self.lib.categories() if hasattr(self.lib, "categories") else []):
            if c:
                ids = self.group_ids("category", c)
                out.append(("category", c, c, sum(1 for i in ids if self.is_active_id(i)), len(ids)))
        return out

    def bulk_group(self, kind, key, on):
        return self.bulk_ids(self.group_ids(kind, key), on)

    def open_groups(self):
        dlg = GroupSwitchDialog(self)
        self._groups_dialog = dlg
        dlg.exec()

    def bulk_ids(self, ids, on):
        """Switch the given signs on or off with ONE write, ONE audit record, ONE templates push and an Undo."""
        if not self.editable or not hasattr(self.lib, "set_active_many"):
            return False
        changing = [i for i in ids if self.is_active_id(i) != on]
        if not changing:
            return False
        if on and len(changing) > BULK_CONFIRM:
            if not self.confirm_many(len(changing)):
                return False
        try:
            prev = self.lib.set_active_many(ids, on)
        except Exception as ex:
            self.message.emit(f"Could not change that: {ex}"); self.say(f"Could not change that: {ex}", err=True)
            return False
        n = len(changing)
        word = f"{n:,} sign{'s' if n != 1 else ''}"
        if on:
            self._show_undo(f"Switched on {word}", prev)
        else:
            mine = sum(1 for i in changing if self._is_mine(i))
            extra = f" (including {mine} of yours)" if mine else ""
            self._show_undo(f"Switched off {word}{extra}", prev)
        self.reload(); self.changed.emit()                  # one refresh, ONE templates push
        return True

    def _is_mine(self, id_):
        try:
            e = self.lib.get(id_)
            return e.source == "recorded" or my_examples(e) > 0
        except Exception:
            return False

    def is_active_id(self, id_):
        try:
            return bool(self.lib.is_active(id_))
        except Exception:
            return False

    def _show_undo(self, text, prev):
        self._undo = prev
        self.undo_label.setText(text + ("" if prev else "."))
        self.b_undo.setVisible(bool(prev)); self.undo_bar.show()
        self._undo_timer.start(self.undo_ms)

    def _hide_undo(self):
        self._undo = None; self.undo_bar.hide(); self._undo_timer.stop()

    def undo_bulk(self):
        prev = self._undo
        self._hide_undo()
        if not prev:
            return
        try:
            self.lib.restore_active(prev)
        except Exception as ex:
            self.say(f"Could not undo that: {ex}", err=True); return
        self.reload(); self.changed.emit()
        self._show_undo("Back the way it was", None)
        self._undo_timer.start(3000)

    def _ask_many(self, n):
        mb = QMessageBox(self); mb.setIcon(QMessageBox.Question); mb.setWindowTitle("Switch on a lot of signs?")
        mb.setText(f"You are about to switch on {n:,} signs.")
        mb.setInformativeText("Switching on very many dictionary signs makes me confuse one sign with another. "
                              "Signs you recorded yourself work best.\n\n"
                              "Tip: switch on one category at a time, or just the signs you need. "
                              "If you cancel, nothing changes.")
        ok = mb.addButton(f"Yes, switch on all {n:,}", QMessageBox.AcceptRole)
        cancel = mb.addButton("No, keep it as it is", QMessageBox.RejectRole); mb.setDefaultButton(cancel)
        mb.exec()
        return mb.clickedButton() is ok

    def _build_edit(self):
        S, CH = theme.SPACE, theme.CONTROL
        wrap = QWidget(); wv = QVBoxLayout(wrap); wv.setContentsMargins(0, 0, 0, 0); wv.setSpacing(S[1])
        self.pick_hint = hint("Tap a sign above to see it, switch it on, or record your own example.", theme.FONT["body_lg"])
        self.pick_hint.setAlignment(Qt.AlignCenter)             # (a calm card at the top: the hint stays with the panel)
        theme.style(self.pick_hint, "background:{surface};border:1px dashed {border_strong};border-radius:{radius_lg}px;"
                                    "padding:16px;color:{text_muted};font-size:{fs_body_lg}px;")
        wv.addWidget(self.pick_hint, 0, Qt.AlignTop)
        sa = QScrollArea(); sa.setWidgetResizable(True); self.edit_scroll = sa; sa.setMinimumHeight(60)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sa.setFrameShape(QFrame.NoFrame)
        box = card(); self.edit_box = box
        g = QVBoxLayout(box); g.setContentsMargins(S[3], S[2], S[3], S[2]); g.setSpacing(S[1])
        self.ed_head = heading("", theme.FONT["h2"])
        self.ed_info = plain_label("", wrap=True, style=MUTED)
        g.addWidget(self.ed_head); g.addWidget(self.ed_info)
        self.need_mine = plain_label("", wrap=True, style="color:{warning_text};background:{warning_tint};"
                                     "border-radius:{radius_md}px;padding:8px 12px;font-size:{fs_body}px;")
        g.addWidget(self.need_mine)
        self.b_take = cp.sized_btn("Record my own example", "primary", CH["lg"], size_px=theme.FONT["title"])
        self.b_take.clicked.connect(lambda: self._record("take"))
        g.addWidget(self.b_take)

        row = QHBoxLayout(); row.setSpacing(S[2])
        self.sw_active = Switch(False); self.sw_active.setAccessibleName("Switched on - use in conversation")
        self.sw_active.toggled.connect(self.set_active_cur)
        lab = plain_label("Switched on", style="font-size:{fs_title}px;font-weight:bold;")
        row.addWidget(self.sw_active); row.addWidget(lab); row.addStretch(1)
        self.active_row = QWidget(); self.active_row.setLayout(row)
        g.addWidget(self.active_row)
        self.active_note = hint("When this is on, I will recognise this sign while you talk.", theme.FONT["body"])
        g.addWidget(self.active_note)

        self.ed_label = QLineEdit(); self.ed_label.setMaxLength(80); self.ed_label.setMinimumHeight(CH["md"])
        self.ed_label.setPlaceholderText("The word that gets written when I see this sign")
        self.ed_label.textChanged.connect(lambda t: auto_direction(self.ed_label, t))
        g.addWidget(plain_label("Word that gets written", style=MUTED)); g.addWidget(self.ed_label)
        sv = QHBoxLayout(); sv.setSpacing(S[1])
        self.b_save = cp.sized_btn("Save", "good", CH["md"]); self.b_cancel = cp.sized_btn("Cancel", "", CH["md"])
        self.b_save.clicked.connect(self.save); self.b_cancel.clicked.connect(self._fill_form)
        sv.addWidget(self.b_save); sv.addWidget(self.b_cancel); sv.addStretch(1)
        self.ed_msg = plain_label("", wrap=True, style="font-size:{fs_body}px;")

        more = Collapsible("More options"); self.more = more; ml = more.body_layout
        self.ed_notes = QPlainTextEdit(); self.ed_notes.setFixedHeight(2 * CH["lg"] - S[1])
        self.ed_notes.setPlaceholderText("Notes about this sign (optional)")
        self.ed_alias = QLineEdit(); self.ed_alias.setPlaceholderText("Other words that find this sign, separated by commas")
        self.ed_cat = cp.CategoryPicker(self.lib)
        self.ed_notes.textChanged.connect(lambda: auto_direction(self.ed_notes, self.ed_notes.toPlainText()))
        self.ed_alias.textChanged.connect(lambda t: auto_direction(self.ed_alias, t))
        for n, w in (("Notes", self.ed_notes), ("Other words", self.ed_alias), ("Category", self.ed_cat)):
            ml.addWidget(plain_label(n, style=MUTED)); ml.addWidget(w)
        self.b_rerec = cp.sized_btn("Record this sign again (replace)", "", CH["md"])
        self.b_hide = cp.sized_btn("Hide", "", CH["md"]); self.b_reset = cp.sized_btn("Undo my changes", "", CH["md"])
        self.b_delete = cp.sized_btn("Delete this sign", "danger", CH["md"])
        self.b_export = cp.sized_btn("Save my examples for training...", "", CH["md"])
        self.b_rerec.clicked.connect(lambda: self._record("replace"))
        self.b_hide.clicked.connect(self.toggle_hidden); self.b_reset.clicked.connect(self.reset_sign)
        self.b_delete.clicked.connect(self.delete_sign); self.b_export.clicked.connect(self.export_signs)
        r2 = QHBoxLayout(); r2.setSpacing(S[1]); r2.addWidget(self.b_hide); r2.addWidget(self.b_reset)
        ml.addWidget(self.b_rerec); ml.addLayout(r2); ml.addWidget(self.b_delete); ml.addWidget(self.b_export)
        ml.addWidget(hint("Your changes are stored encrypted on this computer. The dictionary files are never changed.", theme.FONT["caption"]))
        g.addWidget(more)
        # 'My recordings': a second drop-down under 'More options' - the examples I recorded (or learned) of this sign
        self.rec_box = Collapsible("My recordings"); rl = self.rec_box.body_layout
        self.rec_panel = RecordingsPanel(self.lib, mirror=getattr(self, "mirror", True), editable=self.editable)
        self.rec_panel.watch.connect(self.watch_take)
        self.rec_panel.record_more.connect(lambda _sid: self._record("take"))
        self.rec_panel.changed.connect(lambda: self.cur is not None and self.after_change(self.cur))
        rl.addWidget(self.rec_panel)
        g.addWidget(self.rec_box)
        self.rec_box.hide()
        sa.setWidget(box); wv.addWidget(sa, 1)
        for coll in (more, self.rec_box):                       # an opened section scrolls to the top of the small panel
            coll.toggle.toggled.connect(lambda on, c=coll: on and QTimer.singleShot(0, lambda: self._reveal(c)))
        self.save_bar = QWidget(); self.save_bar.setLayout(sv)          # pinned below the scroll area: always visible
        sv.setContentsMargins(0, S[0], 0, 0)
        wv.addWidget(self.ed_msg); wv.addWidget(self.save_bar)
        self._edit_widgets = [self.ed_label, self.ed_notes, self.ed_alias, self.ed_cat, self.b_save, self.b_cancel,
                              self.b_reset, self.b_hide, self.b_delete, self.b_rerec, self.b_take, self.sw_active]
        if not self.editable:
            self.say("The safe storage is not available, so signs can only be looked at "
                     "(editing and recording are switched off).", err=True)
            self.b_export.setEnabled(False)
        self._set_edit_enabled(False)
        sa.hide(); self.save_bar.hide(); self.ed_msg.hide()
        return wrap

    def _reveal(self, coll):
        try:
            y = coll.mapTo(self.edit_box, QPoint(0, 0)).y()
            self.edit_scroll.verticalScrollBar().setValue(max(y - theme.SPACE[1], 0))
        except RuntimeError:
            pass                                                   # the tab was closed meanwhile

    # ------------------------------------------------------------------ mirror (display only)
    def set_mirror(self, on):
        on = bool(on)
        if on == self.mirror:
            return
        self.mirror = on
        self.rec_panel.set_mirror(on)
        for i in range(self.list.count()):          # icons are re-fetched from the cache keyed by mirror state
            it = self.list.item(i)
            it.setData(Qt.DecorationRole, self._cache.get((it.data(ROLE_ID), on)))
        self._queue = []
        self._vis.start()

    # ------------------------------------------------------------------ filtering / search
    def _pick_default_chip(self):
        key = "inuse" if self.in_use_count() > 0 else "all"
        self.chips[key].setChecked(True)

    def chip(self):
        for k, b in self.chips.items():
            if b.isChecked():
                return k
        return "all"

    def set_chip(self, key):
        self.chips[key].setChecked(True)

    def _filters_changed(self, *_):
        self.refresh()

    def _on_search_text(self, t):
        auto_direction(self.search, t)
        self._debounce.start()

    def _query(self):
        return self.search.text().strip()

    def results(self):
        q = self._query()
        ids = self.node_ids()                    # the chosen node's whole sub-tree (taxonomy), None = everything
        if q:                                    # searching looks through every sign (of the chosen node)
            res = self.lib.search(q, limit=600 if ids is None else 5000)
            return [e for e in res if e.node_id in ids] if ids is not None else res
        res = self.lib.entries(self.chk_hidden.isChecked())
        if ids is not None:
            res = [e for e in res if e.node_id in ids]
        c = self.chip()
        if c == "mine":
            res = [e for e in res if is_mine(e)]
        elif c == "inuse":
            res = [e for e in res if self.is_active(e)]
        return res

    def refresh(self, keep=None):
        """Rebuild the list from the current query / filters (cheap: items only, icons come lazily)."""
        self._debounce.stop()
        keep = keep or self.cur
        sb = self.list.verticalScrollBar(); pos = sb.value() if keep else 0
        res = self.results()
        self.list.setUpdatesEnabled(False); self.list.blockSignals(True)
        self.list.clear()
        sel = None
        variants = self.variant_numbers()
        for e in res:
            it = QListWidgetItem()
            var = variants.get(e.id)                        # (k, n): the k-th of n different signs for this word
            it.setText(f"{e.label}  (variant {var[0]} of {var[1]})" if var else e.label)
            it.setData(ROLE_ID, e.id)
            n_rec = recordings_count(e)
            it.setData(ROLE_FLAGS, dict(active=self.is_active(e), mine=n_rec, hidden=e.hidden,
                                        suffix=f"(variant {var[0]} of {var[1]})" if var else ""))
            tip = e.label + (f"\n{e.category}" if e.category else "") + \
                (f"\nThis word has {var[1]} different signs; this is variant {var[0]}. Each keeps its own examples." if var else "") + \
                (("\n" + ", ".join(e.aliases)) if e.aliases else "") + \
                (f"\nYou have {n_rec} recording{'s' if n_rec != 1 else ''} of this sign: open 'My recordings' below to see or delete them" if n_rec else "")
            it.setToolTip(html.escape(tip).replace("\n", "<br>")); it.setSizeHint(CELL)
            pm = self._cache.get((e.id, self.mirror))
            if pm is not None:
                it.setData(Qt.DecorationRole, pm)
            self.list.addItem(it)
            if e.id == keep:
                sel = it
        if sel is not None:
            self.list.setCurrentItem(sel)
        self.list.blockSignals(False); self.list.setUpdatesEnabled(True)
        sb.setValue(pos)
        q = self._query(); n = len(res)
        self.count.setText(f"{n:,} sign{'s' if n != 1 else ''}" + (f" for '{q}'" if q else ""))
        self.update_bulk(); self._update_pkg_buttons()
        self.empty.setVisible(n == 0); self.list.setVisible(n > 0); self.b_first.setVisible(False)
        if n == 0:
            if q:
                self.empty.setText(f"I couldn't find '{q}'" + (f" in {self.category}" if self.category else "") +
                                   ". Try another spelling, or look in 'All dictionary'.")
            elif self.chip() == "mine":
                self.empty.setText("You haven't taught me any signs yet. Teach your first sign and it will appear here.")
                self.b_first.setVisible(self.editable)
            elif self.chip() == "inuse":
                self.empty.setText("No signs are switched on yet. Open 'All dictionary', tap a sign and switch on "
                                   "'Switched on'.")
            else:
                self.empty.setText("No signs to show.")
        self._update_phrase(q)
        if sel is None and self.cur is not None:
            self.count.setText(self.count.text() + " (the selected sign is not in this list)")
        self._vis.start()

    def variant_numbers(self):
        """{sign id: (k, n)} for the signs that share a word with others (not hidden ones), numbered by id."""
        groups = {}
        for e in self.lib.entries():
            groups.setdefault(norm_text(e.label), []).append(e.id)
        out = {}
        for ids in groups.values():
            if len(ids) > 1:
                for k, i in enumerate(sorted(ids), 1):
                    out[i] = (k, len(ids))
        return out

    def _update_phrase(self, q):
        self._phrase = ([], [])
        words = [w for w in re.split(r"\W+", norm_text(q)) if w]
        if len(words) >= 2:
            found, missing = self.lib.resolve_phrase(q)
            self._phrase = ([e.id for e in found], missing)
        ids, missing = self._phrase
        self.phrase_btn.setVisible(bool(ids) and len(words) >= 2)
        self.phrase_row.setVisible(bool(ids) and len(words) >= 2 or bool(missing))
        self.phrase_btn.setText(f"Show the whole phrase ({len(ids)} sign{'s' if len(ids) != 1 else ''})")
        self.missing.setVisible(bool(missing))
        self.missing.setText("No sign found for: " + ", ".join(missing) if missing else "")

    def play_current_phrase(self):
        ids, missing = self._phrase
        if ids:
            self.play_phrase.emit(list(ids), list(missing))

    def on_enter(self):
        """Enter in the search box: play the phrase (multi-word) or the top result."""
        self.refresh()
        ids, missing = self._phrase
        if len(ids) >= 2:
            self.play_current_phrase()
        elif self.list.count():
            self.play_entry.emit(self.list.item(0).data(ROLE_ID))
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------------ lazy thumbnails
    def _collect_visible(self):
        vp = self.list.viewport().rect().adjusted(0, -CELL.height(), 0, CELL.height() * 2)
        rows = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.DecorationRole) is None and self.list.visualItemRect(it).intersects(vp):
                rows.append(it.data(ROLE_ID))
        if not rows and self.list.count() and not self.list.isVisible():
            rows = [self.list.item(i).data(ROLE_ID) for i in range(min(40, self.list.count()))
                    if self.list.item(i).data(Qt.DecorationRole) is None]
        self._queue = rows
        if rows:
            self._fill.start()

    def _thumb(self, id_, mirror):
        try:
            pm = frame_pixmap(self.lib.thumbnail_frame(id_), THUMB.width(), THUMB.height(), mirror=mirror)
        except Exception:
            pm = QPixmap(THUMB); pm.fill(theme.qc("stage_bg"))
            p = QPainter(pm); p.setPen(theme.qc("stage_text")); p.drawText(pm.rect(), Qt.AlignCenter, "no picture"); p.end()
        return pm

    def _fill_some(self):
        t0 = time.perf_counter()
        by_id = None
        mirror = self.mirror
        while self._queue and time.perf_counter() - t0 < 0.012:
            id_ = self._queue.pop(0)
            if (id_, mirror) not in self._cache:
                self._cache[(id_, mirror)] = self._thumb(id_, mirror)
            if by_id is None:
                by_id = {self.list.item(i).data(ROLE_ID): self.list.item(i) for i in range(self.list.count())}
            it = by_id.get(id_)
            if it is not None:
                it.setData(Qt.DecorationRole, self._cache[(id_, mirror)])
        if not self._queue:
            self._fill.stop()

    def pending_thumbnails(self):
        return len(self._queue)

    def invalidate(self, id_):
        for m in (True, False):
            self._cache.pop((id_, m), None)

    # ------------------------------------------------------------------ selection / edit panel
    def select(self, id_):
        for i in range(self.list.count()):
            if self.list.item(i).data(ROLE_ID) == id_:
                self.list.setCurrentRow(i); self.list.scrollToItem(self.list.item(i)); return True
        return False

    def _on_current(self, it, _prev):
        self.cur = it.data(ROLE_ID) if it is not None else None
        self._fill_form()

    def _set_edit_enabled(self, on):
        for w in self._edit_widgets:
            w.setEnabled(bool(on) and self.editable)

    def _fill_form(self, *_):
        self._fill_form_inner()
        self.form_filled.emit()

    def _fill_form_inner(self):
        if self.cur is None:
            self.edit_scroll.hide(); self.save_bar.hide(); self.ed_msg.hide(); self.pick_hint.show(); self._set_edit_enabled(False)
            self.rec_panel.set_sign(None); self.rec_box.hide()
            return
        try:
            e = self.lib.get(self.cur)
        except KeyError:
            self.cur = None; self._fill_form(); return
        self.edit_scroll.show(); self.save_bar.show(); self.ed_msg.setVisible(bool(self.ed_msg.text())); self.pick_hint.hide()
        self._set_edit_enabled(True)
        self.ed_head.setText(e.label); auto_direction(self.ed_head, e.label)
        mine = my_examples(e)
        kind = "Your own sign" if e.source == "recorded" else "Dictionary sign"
        self.ed_info.setText(f"{kind}  -  {examples_text(e)}")
        if mine == 0:
            self.need_mine.setText("To recognise this sign reliably, I need at least one example recorded by YOU. "
                                   "Tap the blue button to record yours.")
        elif mine < GOAL_EXAMPLES:
            self.need_mine.setText(f"You recorded {mine} example{'s' if mine != 1 else ''}. "
                                   f"{GOAL_EXAMPLES - mine} more will help me a lot.")
        self.need_mine.setVisible(mine < GOAL_EXAMPLES)
        self.b_take.setText("Record my own example" if mine == 0 else "Record another example")
        self.ed_label.setText(e.label); self.ed_notes.setPlainText(e.notes)
        self.ed_alias.setText(", ".join(e.aliases))
        self.ed_cat.refresh_tree(); self.ed_cat.set_node_id(e.node_id)
        self._fill_recordings(e)
        self.b_hide.setText("Show again" if e.hidden else "Hide this sign")
        self.b_delete.setEnabled(self.editable and e.source == "recorded")
        self.b_delete.setToolTip("Only signs you recorded can be deleted" if e.source != "recorded" else "")
        self.b_reset.setEnabled(self.editable and (e.edited or e.hidden))
        can = self._can_switch()
        self.active_row.setVisible(can); self.active_note.setVisible(can)
        self.sw_active.blockSignals(True); self.sw_active.setChecked(self.is_active(e)); self.sw_active.blockSignals(False)
        self.active_note.setText("On: I will recognise this sign while you talk." if self.is_active(e) else
                                 "Off: I will not look for this sign." + (
                                     "  It works best after you record your own example." if mine == 0 else ""))

    def _fill_recordings(self, e):
        """The 'My recordings' drop-down: only for signs that have an example of mine (recorded or learned)."""
        n = recordings_count(e)
        if n == 0:
            self.rec_panel.set_sign(None); self.rec_box.hide()
            return
        self.rec_panel.set_sign(e.id)
        self.rec_box.set_title(f"My recordings ({n})")
        self.rec_box.show()

    def say(self, text, err=False):
        self.ed_msg.setText(text); self.ed_msg.setVisible(bool(text) and self.edit_scroll.isVisibleTo(self))
        self._msg_err = bool(err)
        self._style_msg()

    def _style_msg(self):
        theme.style(self.ed_msg, "font-size:{fs_body}px;color:{" + ("danger_text" if getattr(self, "_msg_err", False) else "success_text") + "};")

    @staticmethod
    def parse_aliases(text):
        return [a.strip() for a in re.split(r"[,،;\n]", text) if a.strip()]

    def _do(self, fn, ok_msg):
        if self.cur is None or not self.editable:
            return False
        try:
            fn()
        except LibraryError as ex:
            self.say(str(ex), err=True); return False
        except Exception as ex:
            self.say(f"Could not save: {ex}", err=True); return False
        self.say(ok_msg)
        self.after_change(self.cur)
        return True

    def reload(self):
        """Re-read list / form after the library changed (also from outside this tab)."""
        keep_msg = self.ed_msg.text(), getattr(self, "_msg_err", False)
        self._tree_timer.stop()
        self._fill_tree()
        self._fill_categories()
        self.refresh(keep=self.cur)
        self._fill_form()
        self.ed_msg.setText(keep_msg[0]); self._msg_err = keep_msg[1]; self._style_msg()
        self.ed_msg.setVisible(bool(keep_msg[0]) and self.edit_scroll.isVisibleTo(self))

    def after_change(self, id_):
        self.invalidate(id_)
        self.reload()
        self.changed.emit()

    def set_active_cur(self, on):
        i = self.cur
        if i is None or not self.editable or not self._can_switch():
            return
        try:
            self.lib.set_active(i, bool(on))
        except Exception as ex:
            self.say(f"Could not change that: {ex}", err=True)
            self.sw_active.blockSignals(True); self.sw_active.setChecked(not on); self.sw_active.blockSignals(False)
            return
        self.say("Switched on." if on else "Switched off.")
        self.reload(); self.changed.emit()

    def save(self):
        i = self.cur

        def go():
            self.lib.update(i, label=self.ed_label.text(), notes=self.ed_notes.toPlainText(),
                            aliases=self.parse_aliases(self.ed_alias.text()))
            nid = self.ed_cat.node_id()
            if nid and nid != self.lib.get(i).node_id:
                self.lib.taxonomy.move_sign(i, nid)              # the category picker chose another place
        self._do(go, "Saved. The new word is used in your messages right away.")

    def reset_sign(self):
        i = self.cur
        if self.confirm("Undo my changes", "Go back to the original word and picture for this sign?"):
            self._do(lambda: self.lib.reset(i), "Back to the original.")

    def toggle_hidden(self):
        i = self.cur
        if i is None:
            return
        hid = self.lib.get(i).hidden
        self._do(lambda: (self.lib.unhide if hid else self.lib.hide)(i), "This sign is visible again." if hid else
                 "Hidden. Tick 'Show signs I hid' to see it again.")

    def delete_sign(self):
        i = self.cur
        if i is None:
            return
        if self.lib.get(i).source != "recorded":
            self.say("Dictionary signs cannot be deleted. You can hide them instead.", err=True); return
        if self.confirm("Delete sign", "Delete this sign and all your examples of it for good?"):
            if self._do(lambda: self.lib.delete_recorded(i), "Deleted."):
                self.cur = None; self._fill_form()

    def _record(self, mode):
        if self.cur is not None and self.editable:
            self.record_requested.emit(mode, self.cur)

    def export_signs(self):
        if not self.editable:
            return
        if not self.confirm("Save my examples for training",
                            "This writes your recorded examples (body and hand points only, no video) as plain, "
                            "UNENCRYPTED files into a folder you choose, so they can be used to train the "
                            "recogniser.\n\nKeep that folder private. Continue?"):
            return
        d = self.choose_dir()
        if not d:
            return
        try:
            n = self.lib.export_user_signs(d)
            self.say(f"Saved {n} example(s) to {d}")
        except Exception as ex:
            self.say(f"That did not work: {ex}", err=True)

    # ------------------------------------------------------------------ export / import of sign files (.lsign)
    def open_export(self):
        """'Export...': the dialog saves the chosen signs / category / everything to a file (GUI thread, progress box)."""
        if not self.b_pkg_export.isEnabled():
            return False
        dlg = self.make_export_dialog()
        self.run_dialog(dlg)
        rep = getattr(dlg, "report", None)
        if rep is not None:
            self.say(f"Saved {rep.signs:,} sign{'s' if rep.signs != 1 else ''} to {rep.path}")
        return rep is not None

    def open_import(self):
        """'Import...': the dialog previews a file and imports it; afterwards the list, the tree and the recogniser
        are refreshed ONCE (the `changed` signal -> the main window pushes the templates)."""
        if not self.can_import():
            return False
        dlg = self.make_import_dialog()
        timers = (self._fill, self._vis, self._debounce)
        for t in timers:                                     # nothing else reads the library while the batch runs
            t.stop()
        try:
            self.run_dialog(dlg)
        finally:
            rep = getattr(dlg, "report", None)
            self.after_import(rep, touched=getattr(dlg, "attempted", False))
        return rep is not None

    def after_import(self, rep, touched=True):
        """Refresh after an import attempt. A successful import (rep) announces ONE change and shows a summary."""
        if rep is not None:
            for i in rep.changed_ids:
                self._cache.pop((i, True), None); self._cache.pop((i, False), None)
            self._queue = []
        if rep is not None or touched:
            self.reload()
        if rep is None:
            self._vis.start()
            return
        if rep.changed_ids:
            self.changed.emit()                              # the templates reach the recogniser once
        text = pd.result_text(rep)
        self.say(text.split("\n")[0])
        self.inform("Import finished", text)
        self.message.emit(text.split("\n")[0])

    # ------------------------------------------------------------------ dialogs (replaceable in tests)
    def _ask(self, title, text):
        return QMessageBox.question(self, title, text) == QMessageBox.Yes

    def _pick_dir(self):
        return QFileDialog.getExistingDirectory(self, "Choose a folder", str(ROOT / "data" / "user_signs"))


class GroupSwitchDialog(QDialog):
    """'Switch by group': one row per collection and per category with 'n of m switched on' and its own
    Switch on / Switch off buttons. Acts on ALL (not hidden) signs of the group, like the buttons on the
    My signs screen (same confirmation for very many signs, same Undo bar there)."""

    def __init__(self, tab, parent=None):
        super().__init__(parent or tab)
        S, CH = theme.SPACE, theme.CONTROL
        self.tab = tab
        self.setWindowTitle("Switch signs on or off by group")
        scr = QGuiApplication.primaryScreen()
        av = scr.availableGeometry() if scr is not None else QRect(0, 0, 1280, 800)
        self.resize(min(700, av.width() - 2 * S[4]), min(660, av.height() - 2 * S[4]))
        self.rows = {}                                    # (kind, key) -> (label, b_on, b_off)
        v = QVBoxLayout(self); v.setContentsMargins(S[4], S[3] + S[1], S[4], S[3]); v.setSpacing(S[1])
        v.addWidget(heading("Switch signs on or off by group", theme.FONT["h2"]))
        v.addWidget(hint("A group switches ALL of its signs at once. You can undo the last change on the My signs screen.", theme.FONT["body"]))
        self.note = plain_label("", wrap=True, style="font-size:{fs_body_lg}px;font-weight:bold;color:{success_text};")
        v.addWidget(self.note)
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setFrameShape(QFrame.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget(); self.col = QVBoxLayout(inner); self.col.setContentsMargins(0, 0, S[2], 0); self.col.setSpacing(S[1])
        self.col.setAlignment(Qt.AlignTop)
        sa.setWidget(inner); v.addWidget(sa, 1)
        self._build_rows()
        sep = QFrame(); sep.setFixedHeight(1); theme.style(sep, "background:{border};border:none;")
        v.addSpacing(S[1]); v.addWidget(sep)
        foot = QHBoxLayout(); foot.setContentsMargins(0, S[1], 0, 0)               # a footer, not flush with the edge
        close = cp.sized_btn("Done", "primary", CH["md"]); close.setMinimumWidth(close.fontMetrics().horizontalAdvance("Done") + 6 * S[3])
        close.clicked.connect(self.accept); close.setDefault(True)
        foot.addStretch(1); foot.addWidget(close)
        v.addLayout(foot)
        self.refresh()

    def _build_rows(self):
        S, CH = theme.SPACE, theme.CONTROL
        self.col.addWidget(plain_label("Collections", style="font-size:{fs_title}px;font-weight:bold;"))
        first_cat = True
        for kind, key, title, _on, _n in self.tab.groups():
            if kind == "category" and first_cat:
                self.col.addSpacing(S[1]); self.col.addWidget(plain_label("Categories", style="font-size:{fs_title}px;font-weight:bold;"))
                first_cat = False
            row = card(); h = QHBoxLayout(row); h.setContentsMargins(S[2], S[1], S[1], S[1]); h.setSpacing(S[1])
            label = plain_label("", wrap=True, style="font-size:{fs_body_lg}px;")
            b_on, b_off = cp.sized_btn("Switch on", "", CH["sm"]), cp.sized_btn("Switch off", "", CH["sm"])
            for b in (b_on, b_off):
                b.setMinimumWidth(b.fontMetrics().horizontalAdvance("Switch off") + 4 * S[3])
            b_on.clicked.connect(lambda _=False, k=kind, c=key: self._act(k, c, True))
            b_off.clicked.connect(lambda _=False, k=kind, c=key: self._act(k, c, False))
            h.addWidget(label, 1); h.addWidget(b_on); h.addWidget(b_off)
            self.col.addWidget(row)
            self.rows[(kind, key)] = (label, b_on, b_off)

    def refresh(self):
        can = self.tab.editable and self.tab._can_switch() and hasattr(self.tab.lib, "set_active_many")
        for kind, key, title, n_on, n in self.tab.groups():
            r = self.rows.get((kind, key))
            if r is None:
                continue
            label, b_on, b_off = r
            label.setText(f"Switched on right now: {n_on:,}" if kind == "inuse"
                          else f"{title}: {n_on:,} of {n:,} switched on")
            b_on.setEnabled(can and n_on < n); b_off.setEnabled(can and n_on > 0)
            tip = f"Acts on all {n:,} sign{'s' if n != 1 else ''} of '{title}'"
            b_on.setToolTip(tip); b_off.setToolTip(tip)

    def _act(self, kind, key, on):
        before = self.tab.undo_label.text()
        changed = self.tab.bulk_group(kind, key, on)
        if changed:
            self.note.setText(self.tab.undo_label.text())
        self.refresh()
