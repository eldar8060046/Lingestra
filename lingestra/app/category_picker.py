"""Category chooser and tree helpers for the sign taxonomy (Language > Category > Sub-category).

CategoryTree     QTreeWidget over `library.taxonomy`; also used by the 'My signs' screen (counts, drag and drop).
CategoryPicker   combo-like control whose popup is that tree; only category nodes can be chosen, with an inline
                 'New category here...' action. node_id() / set_node_id() get and set the choice.
Helpers          same_label_signs / check_duplicate (the 'same word already exists' prompt) and add_recorded_in.

Everything the user typed (names, labels) is shown as plain text only: item text roles and plain QLabels, and
tooltips are escaped. Dialogs are module-level functions so tests can replace them (no modal dialogs in tests).
"""
import html
import inspect
import json

from PySide6.QtCore import QMimeData, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFrame, QHBoxLayout, QInputDialog, QListWidget,
                               QMessageBox, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..library import USER_CATEGORY, LibraryError, norm_text
from ..taxonomy import LANG_ESL
from . import theme
from .widgets import btn, heading, hint, plain_label

ROLE_NODE = Qt.UserRole
ALL_NODE = ""                                    # node id stored on the 'All signs' item
SIGN_MIME = "application/x-lingestra-signs"      # JSON list of sign ids (dragged from the signs list)
NODE_MIME = "application/x-lingestra-node"       # one node id (dragged inside the tree)


# ---------------------------------------------------------------- small shared helpers
def sized_btn(text, kind="", height=None, **kw):
    """widgets.btn with an exact height (a push button otherwise grows to its padded size hint, 36 px, so a 32 px
    control and a 'chip' would not line up)."""
    b = btn(text, kind, height, **kw)
    b.setFixedHeight(height or theme.CONTROL["md"])
    return b


def show_error(parent, text, title="That did not work"):
    QMessageBox.warning(parent, title, str(text))


def ask_name(parent, title, label, text=""):
    """Ask for a name; returns the text or None when cancelled."""
    val, ok = QInputDialog.getText(parent, title, label, text=text)
    return val if ok else None


def subtree(tax, nid):
    """`nid` and every node below it."""
    out, todo = [], [nid]
    while todo:
        x = todo.pop()
        out.append(x)
        todo.extend(tax.children(x))
    return out


def counts_by_node(tax, entries):
    """{node id: number of the given entries in that node's whole sub-tree} (entries need .node_id)."""
    direct = {}
    for e in entries:
        if e.node_id:
            direct[e.node_id] = direct.get(e.node_id, 0) + 1

    def total(nid, out):
        n = direct.get(nid, 0) + sum(total(c, out) for c in tax.children(nid))
        out[nid] = n
        return n
    out = {}
    for lang in tax.children(None):
        total(lang, out)
    return out


def drop_zone(y, top, height):
    """Where inside an item a drop landed: 'above' (top quarter), 'below' (bottom quarter) or 'on'."""
    if height <= 0:
        return "on"
    f = (y - top) / height
    return "above" if f < 0.25 else "below" if f > 0.75 else "on"


def drop_target(tax, node, target, zone):
    """(new parent, index) for dropping `node` at `zone` of `target`; None when the drop means nothing.
    The index counts the siblings WITHOUT the moved node (what Taxonomy.move_node expects)."""
    if node == target:
        return None
    if zone == "on":
        return target, len(tax.children(target))
    parent = tax.node(target)["parent"]
    if parent is None:                                   # languages are not reordered by dropping
        return None
    sibs = tax.children(parent)
    pos = sibs.index(target) + (1 if zone == "below" else 0)
    if node in sibs and sibs.index(node) < pos:
        pos -= 1
    return parent, pos


def has_node(tax, nid):
    try:
        tax.node(nid)
        return True
    except LibraryError:
        return False


def default_node(tax):
    """The 'My signs' category of the Emirati language; created when it does not exist yet."""
    nid = tax.find_child(LANG_ESL, USER_CATEGORY)
    return nid if nid is not None else tax.add_node(LANG_ESL, USER_CATEGORY)


# ---------------------------------------------------------------- the tree
class CategoryTree(QTreeWidget):
    """Language > category > sub-category tree. Item text is plain; data role ROLE_NODE holds the node id
    (ALL_NODE on the optional 'All signs' item). `node_dropped(node, new_parent, index)` and
    `signs_dropped(sign_ids, node)` are emitted by drag and drop; the owner does the actual change."""
    node_dropped = Signal(str, str, int)
    signs_dropped = Signal(list, str)

    def __init__(self, tax, parent=None, categories_only=False, all_item=None, drag=False):
        super().__init__(parent)
        self.tax = tax
        self.categories_only = categories_only      # languages are shown but cannot be chosen
        self.all_text = all_item                    # text of the top 'All signs' item, or None
        self._items = {}
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setIndentation(theme.SPACE[3]); self.setAnimated(False)
        self._drop = None                           # (QRect of the target row, zone) while something is dragged over
        # comfortable rows (~32 px), a quiet look inside a card or popup; the selection is the one accent
        theme.style(self, "QTreeWidget{background:transparent;border:none;outline:none;}"
                          "QTreeWidget::item{padding:6px 8px;border-radius:{radius_sm}px;}"
                          "QTreeWidget::item:hover{background:{surface_hover};}"
                          "QTreeWidget::item:selected{background:{primary_tint};color:{primary_text};}")
        theme.bind(self, lambda w: w.viewport().update())
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        if drag:
            self.setDragEnabled(True); self.setAcceptDrops(True)
            self.setDropIndicatorShown(False)       # (the drop target is painted below, in theme colours)
            self.setDragDropMode(QAbstractItemView.DragDrop)
            self.setDefaultDropAction(Qt.MoveAction)

    # ---- content
    def fill(self, counts=None):
        """Rebuild from the taxonomy (keeps the expanded nodes and the selection). counts: {node id: n}."""
        open_ids = {n for n, it in self._items.items() if it.isExpanded()}
        first = not self._items
        cur = self.current_node()
        self.blockSignals(True)
        self.clear(); self._items = {}
        if self.all_text is not None:
            it = QTreeWidgetItem([self._text(self.all_text, None if counts is None else counts.get(ALL_NODE))])
            it.setData(0, ROLE_NODE, ALL_NODE)
            it.setFlags(it.flags() & ~Qt.ItemIsDragEnabled)
            self.addTopLevelItem(it); self._items[ALL_NODE] = it
        for top in self.tax.tree():
            self._add(None, top, counts)
        for nid, it in self._items.items():
            if nid != ALL_NODE and (first and self.tax.node(nid)["kind"] == "language" or nid in open_ids):
                it.setExpanded(True)
        self.blockSignals(False)
        if cur is not None and cur in self._items:
            self.select_node(cur)

    @staticmethod
    def _text(name, n):
        return name if n is None else f"{name}  ({n:,})"

    def _add(self, parent_item, node, counts):
        it = QTreeWidgetItem([self._text(node["name"], None if counts is None else counts.get(node["id"]))])
        it.setData(0, ROLE_NODE, node["id"])
        if node["kind"] == "language":
            it.setFlags(it.flags() & ~Qt.ItemIsDragEnabled)
            if self.categories_only:
                it.setFlags(it.flags() & ~Qt.ItemIsSelectable)
        (parent_item.addChild if parent_item is not None else self.addTopLevelItem)(it)
        self._items[node["id"]] = it
        for c in node["children"]:
            self._add(it, c, counts)

    # ---- nodes <-> items
    def node_of_item(self, it):
        return None if it is None else it.data(0, ROLE_NODE)

    def current_node(self):
        return self.node_of_item(self.currentItem())

    def item_of(self, nid):
        return self._items.get(nid)

    def select_node(self, nid):
        it = self._items.get(nid)
        if it is None:
            return False
        p = it.parent()
        while p is not None:
            p.setExpanded(True); p = p.parent()
        self.setCurrentItem(it); self.scrollToItem(it)
        return True

    # ---- drag and drop
    def mimeTypes(self):
        return [NODE_MIME, SIGN_MIME]

    def mimeData(self, items):
        md = QMimeData()
        ids = [self.node_of_item(i) for i in items if self.node_of_item(i)]
        if ids:
            md.setData(NODE_MIME, ids[0].encode("utf-8"))
        return md

    def dragMoveEvent(self, ev):
        md = ev.mimeData()
        if md.hasFormat(NODE_MIME) or md.hasFormat(SIGN_MIME):
            super().dragMoveEvent(ev)
            ev.acceptProposedAction()
            pos = ev.position().toPoint()
            it = self.itemAt(pos)
            if it is None:
                self._set_drop(None)
            else:
                rect = self.visualItemRect(it)
                # signs always land ON a category; a category can also go above / below another one
                zone = "on" if md.hasFormat(SIGN_MIME) or self.node_of_item(it) == ALL_NODE \
                    else drop_zone(pos.y(), rect.top(), rect.height())
                self._set_drop((rect, zone))
        else:
            ev.ignore()

    def dragLeaveEvent(self, ev):
        self._set_drop(None)
        super().dragLeaveEvent(ev)

    def _set_drop(self, drop):
        if drop != self._drop:
            self._drop = drop
            self.viewport().update()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._drop is None:
            return
        rect, zone = self._drop
        p = QPainter(self.viewport()); p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(rect).adjusted(2, 1, -2, -1)
        if zone == "on":                                        # a tinted outline around the row it would join
            fill = theme.qc("primary"); fill.setAlpha(46)
            p.setBrush(fill); p.setPen(QPen(theme.qc("primary"), 2))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), theme.RADIUS["sm"], theme.RADIUS["sm"])
        else:                                                   # a line between two rows, with a dot at its start
            y = r.top() if zone == "above" else r.bottom()
            p.setPen(QPen(theme.qc("primary"), 2, Qt.SolidLine, Qt.RoundCap)); p.drawLine(QPointF(r.left() + 5, y), QPointF(r.right(), y))
            p.setPen(Qt.NoPen); p.setBrush(theme.qc("primary")); p.drawEllipse(QPointF(r.left() + 3, y), 3.5, 3.5)
        p.end()

    def dragEnterEvent(self, ev):
        md = ev.mimeData()
        if md.hasFormat(NODE_MIME) or md.hasFormat(SIGN_MIME):
            ev.acceptProposedAction()
        else:
            ev.ignore()

    def dropEvent(self, ev):
        self._set_drop(None)
        md = ev.mimeData()
        pos = ev.position().toPoint()
        it = self.itemAt(pos)
        target = self.node_of_item(it)
        if it is None or target is None:
            ev.ignore(); return
        ev.acceptProposedAction()
        if md.hasFormat(SIGN_MIME):
            try:
                ids = [str(i) for i in json.loads(bytes(md.data(SIGN_MIME)).decode("utf-8"))]
            except Exception:
                return
            self.signs_dropped.emit(ids, target)
        elif md.hasFormat(NODE_MIME) and target != ALL_NODE:
            node = bytes(md.data(NODE_MIME)).decode("utf-8")
            r = self.drop_result(node, target, drop_zone(pos.y(), self.visualItemRect(it).top(),
                                                        self.visualItemRect(it).height()))
            if r is not None:
                self.node_dropped.emit(node, r[0], r[1])

    def drop_result(self, node, target, zone):
        try:
            return drop_target(self.tax, node, target, zone)
        except LibraryError:
            return None


def sign_mime(ids):
    md = QMimeData()
    md.setData(SIGN_MIME, json.dumps(list(ids)).encode("utf-8"))
    return md


# ---------------------------------------------------------------- the picker
class CategoryPicker(QWidget):
    """Combo-like chooser: a button showing 'Language > Category > ...'; its popup is the category tree.
    Only category nodes can be chosen. Without an explicit choice the node is 'My signs' (created on demand
    the first time node_id() is asked for)."""
    changed = Signal(str)

    def __init__(self, library, parent=None, default=None):
        super().__init__(parent)
        self.lib = library
        self.tax = library.taxonomy
        self._node = default                        # None = the 'My signs' default
        self.ask_name = lambda title, label, text="": ask_name(self, title, label, text)    # replaceable (tests)
        self.show_error = lambda text: show_error(self, text)
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        self.button = QPushButton(); self.button.setMinimumHeight(theme.CONTROL["md"]); self.button.setCursor(Qt.PointingHandCursor)
        theme.style(self.button, "QPushButton{text-align:left;padding:7px 12px;}")
        self.button.setAccessibleName("Category")
        self.button.clicked.connect(self.open_popup)
        lay.addWidget(self.button, 1)
        self.popup = QFrame(self, Qt.Popup); self.popup.setObjectName("catpopup")
        theme.style(self.popup, "QFrame#catpopup{background:{surface};border:1px solid {border_strong};}")
        pv = QVBoxLayout(self.popup); pv.setContentsMargins(theme.SPACE[1], theme.SPACE[1], theme.SPACE[1], theme.SPACE[1])
        pv.setSpacing(theme.SPACE[1])
        self.tree = CategoryTree(self.tax, categories_only=True)
        self.tree.setMinimumSize(300, 260)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemActivated.connect(self._clicked)
        self.b_new = sized_btn("New category here...", "", theme.CONTROL["sm"], tip="Make a new category under the highlighted one")
        self.b_new.clicked.connect(self.new_here)
        pv.addWidget(self.tree, 1); pv.addWidget(self.b_new)
        self.refresh_tree()
        self._show()

    # ---- value
    def node_id(self):
        """The chosen category node id (creates 'My signs' when that default is still unused)."""
        if self._node is None or not has_node(self.tax, self._node):
            try:
                self._node = default_node(self.tax)
            except LibraryError:
                return None
        return self._node

    def set_node_id(self, nid):
        if nid is not None:
            try:
                self.tax.node(nid)
            except LibraryError:
                nid = None
        self._node = nid
        self._show()

    def path_text(self):
        try:
            if self._node is not None and has_node(self.tax, self._node):
                return " > ".join(self.tax.path_of_node(self._node))
        except LibraryError:
            pass
        return " > ".join((self.tax.node(LANG_ESL)["name"], USER_CATEGORY)) if has_node(self.tax, LANG_ESL) else USER_CATEGORY

    def _show(self):
        self.button.setText(self.path_text() + "   ▾")
        self.button.setToolTip(html.escape(self.path_text()))

    def set_editable(self, on):
        self.button.setEnabled(bool(on))

    # ---- popup
    def refresh_tree(self):
        self.tree.fill()
        if self._node is not None:
            self.tree.select_node(self._node)

    def open_popup(self):
        self.refresh_tree()
        self.popup.move(self.button.mapToGlobal(self.button.rect().bottomLeft()))
        self.popup.resize(max(self.button.width(), 320), 340)
        self.popup.show()

    def _clicked(self, it, *_):
        nid = self.tree.node_of_item(it)
        if nid is None or self.tax.node(nid)["kind"] != "category":
            return                                   # a language only expands
        self.choose(nid)
        self.popup.hide()

    def choose(self, nid):
        """Pick a category node (what a click in the popup does)."""
        if self.tax.node(nid)["kind"] != "category":
            raise LibraryError("choose a category, not a language")
        self.set_node_id(nid)
        self.changed.emit(nid)

    def new_here(self):
        """Make a new category under the highlighted node (a language: top level) and choose it."""
        parent = self.tree.current_node() or self._node or LANG_ESL
        self.popup.hide()
        name = self.ask_name("New category", f"Name of the new category under '{self.tax.node(parent)['name']}':", "")
        if name is None:
            return None
        try:
            nid = self.tax.add_node(parent, name)
        except LibraryError as ex:
            self.show_error(str(ex)); return None
        self.refresh_tree()
        self.choose(nid)
        return nid


class ChooseCategoryDialog(QDialog):
    """Modal 'where should it go?' dialog around a CategoryPicker."""

    def __init__(self, parent, library, title, text, default=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        S, CH = theme.SPACE, theme.CONTROL
        v = QVBoxLayout(self); v.setContentsMargins(S[3] + S[0], S[3], S[3] + S[0], S[3]); v.setSpacing(S[2])
        v.addWidget(heading(title, theme.FONT["h2"])); v.addWidget(hint(text, theme.FONT["body_lg"]))
        self.picker = CategoryPicker(library, default=default)
        v.addWidget(self.picker)
        row = QHBoxLayout(); row.setSpacing(S[1])
        ok = sized_btn("OK", "primary", CH["md"]); cancel = sized_btn("Cancel", "", CH["md"])
        ok.clicked.connect(self.accept); cancel.clicked.connect(self.reject)
        row.addStretch(1); row.addWidget(cancel); row.addWidget(ok)
        v.addLayout(row)


def pick_category(parent, library, title="Where should it go?", text="Choose the category for this sign.",
                  default=None):
    """Modal category chooser. Returns the node id, or None when cancelled. (Tests replace this function.)"""
    dlg = ChooseCategoryDialog(parent, library, title, text, default)
    return dlg.picker.node_id() if dlg.exec() else None


# ---------------------------------------------------------------- the 'same word already exists' prompt
def same_label_signs(library, label):
    """Non-hidden signs whose label is the same word (library.norm_text comparison)."""
    k = norm_text(label)
    return [e for e in library.entries() if norm_text(e.label) == k] if k else []


class DuplicateDialog(QDialog):
    """'There is already a sign for this word': another example of it, a new variant, or cancel."""

    def __init__(self, parent, label, matches):
        super().__init__(parent)
        self.setWindowTitle("This word already has a sign")
        self.setMinimumWidth(460)
        self.choice = None
        S, CH = theme.SPACE, theme.CONTROL
        v = QVBoxLayout(self); v.setContentsMargins(S[3] + S[0], S[3], S[3] + S[0], S[3]); v.setSpacing(S[2])
        v.addWidget(heading("This word already has a sign", theme.FONT["h2"]))
        many = len(matches) > 1
        v.addWidget(plain_label(f"There {'are' if many else 'is'} already {len(matches)} sign{'s' if many else ''} "
                                f"for '{label}'. What is this new recording?", wrap=True, style="font-size:{fs_body_lg}px;"))
        self.list = QListWidget()
        theme.style(self.list, "QListWidget{background:{surface};border:1px solid {border};border-radius:{radius_md}px;padding:4px;}")
        self.list.setMaximumHeight(140)
        for e in matches:
            n = e.takes
            self.list.addItem(f"{e.label}  -  {' > '.join(e.path[1:] or e.path)}  -  {n} example{'s' if n != 1 else ''}")
            self.list.item(self.list.count() - 1).setData(Qt.UserRole, e.id)
        self.list.setCurrentRow(0)
        self.list.setVisible(many)
        v.addWidget(self.list)
        self.b_take = sized_btn("Add as another example of the existing sign", "primary", CH["lg"])
        self.b_new = sized_btn("Add as a new variant (a different sign for the same word)", "", CH["lg"])
        self.b_cancel = sized_btn("Cancel", "", CH["md"])
        self.b_take.clicked.connect(self._take); self.b_new.clicked.connect(self._variant); self.b_cancel.clicked.connect(self.reject)
        for b in (self.b_take, self.b_new, self.b_cancel):
            v.addWidget(b)

    def current_sign(self):
        it = self.list.currentItem()
        return it.data(Qt.UserRole) if it is not None else None

    def _take(self):
        self.choice = ("take", self.current_sign()); self.accept()

    def _variant(self):
        self.choice = ("new", None); self.accept()


def ask_duplicate(parent, label, matches):
    """Modal prompt. Returns ('take', sign_id) | ('new', None) | None (cancel). (Tests replace this function.)"""
    dlg = DuplicateDialog(parent, label, matches)
    return dlg.choice if dlg.exec() and dlg.choice else None


def check_duplicate(parent, library, label):
    """Creation flows call this first. ('new', None) = go ahead as a new sign (no clash, or the user chose a
    new variant); ('take', sign_id) = add the recording as another example of that sign; None = cancelled."""
    matches = same_label_signs(library, label)
    if not matches:
        return ("new", None)
    return ask_duplicate(parent, label, matches)


# ---------------------------------------------------------------- creating a sign in a chosen node
def add_recorded_in(library, label, clip, node_id=None, **kw):
    """library.add_recorded(...) and place the new sign in `node_id` ('My signs' when None). Returns the sign id."""
    tax = library.taxonomy
    if node_id is None:
        node_id = default_node(tax)
    node = tax.node(node_id)
    if node["kind"] != "category":
        raise LibraryError("signs can only be placed in a category")
    path = tax.path_of_node(node_id)
    if "node_id" in inspect.signature(library.add_recorded).parameters:       # newer library: takes the node itself
        return library.add_recorded(label, clip, node_id=node_id, **kw)
    top = tax.find_child(LANG_ESL, path[1]) if len(path) > 1 and tax.path_of_node(LANG_ESL)[0] == path[0] else None
    category = path[1] if top is not None else USER_CATEGORY      # an existing top-level category to start from
    id_ = library.add_recorded(label, clip, category=category, **kw)
    if tax.node_of(id_) != node_id:
        tax.move_sign(id_, node_id)
    return id_
