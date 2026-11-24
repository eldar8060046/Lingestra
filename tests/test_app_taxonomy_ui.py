"""Tree UI + category chooser (step 2 of docs/sign_library_design.md): offscreen, real SignLibrary + SecureStore.

The tree panel of the 'My signs' screen, its actions (the same code path the buttons use), drag-and-drop handlers
(called directly), the CategoryPicker, the category chooser and the same-word prompt of the creation flows."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication

from lingestra import features as F
from lingestra.app import category_picker as cp
from lingestra.app.library_tab import LibraryTab, ROLE_ID
from lingestra.app.new_signs_tab import NewSignsTab, PendingCard
from lingestra.library import SignLibrary, LibraryError, USER_CATEGORY, _MemStore
from lingestra.security.store import SecureStore
from lingestra.taxonomy import LANG_ESL, UNSORTED

app = QApplication.instance() or QApplication([])
MANIFEST = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
CATS = sorted({e["category"] for e in MANIFEST}, key=str.lower)


def window(n=40, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros((n, F.N_PTS, 3), np.float32)
    w[:] = rng.uniform(0.4, 0.6, (n, F.N_PTS, 3)) * 0.01
    w[:, F.L_SH] = [0.6, 0.4, 0]; w[:, F.R_SH] = [0.4, 0.4, 0]
    w[:, F.N_POSE:] = np.nan
    w[:, F.N_POSE + 21:] = 0.3 + rng.uniform(0, 0.01, (n, 21, 3))
    return w


class Hooks:
    """Replaces the dialogs of a LibraryTab: records errors, answers name / confirm prompts."""

    def __init__(self, tab, names=(), confirm=True):
        self.errors, self.confirms, self.names = [], [], list(names)
        tab.show_error = self.errors.append
        tab.ask_name = lambda title, label, text="": self.names.pop(0) if self.names else None
        tab.confirm = lambda title, text: (self.confirms.append(text), confirm)[1]


@pytest.fixture
def lib(tmp_path):
    return SignLibrary(SecureStore(tmp_path / "store", passphrase="test-pass"))


@pytest.fixture
def tab(lib):
    t = LibraryTab(lib, editable=True)
    t.set_chip("all")
    t.show()
    app.processEvents()
    yield t
    t.close()


def top(lib, name):
    return lib.taxonomy.find_child(LANG_ESL, name)


def cat_item_text(tab, nid):
    return tab.tree.item_of(nid).text(0)


def ids_in_list(tab):
    return [tab.list.item(i).data(ROLE_ID) for i in range(tab.list.count())]


def small_cat(lib):
    cats = {}
    for e in lib.entries():
        cats.setdefault(e.category, []).append(e.id)
    name = min((c for c in cats if len(cats[c]) > 3), key=lambda c: len(cats[c]))
    return name, cats[name]


# ---------------------------------------------------------------- the tree
def test_tree_shows_esl_with_21_categories_and_counts(tab, lib):
    t = tab.tree
    assert t.topLevelItemCount() == 2                                   # 'All signs' + the one language
    all_it, lang = t.topLevelItem(0), t.topLevelItem(1)
    assert all_it.text(0) == f"All signs  ({len(lib.entries()):,})"
    assert t.node_of_item(lang) == LANG_ESL and lang.text(0).startswith("Emirati Sign Language")
    assert lang.childCount() == 21 == len(CATS)
    got = {lang.child(i).text(0).split("  (")[0]: int(lang.child(i).text(0).split("(")[1].rstrip(")").replace(",", ""))
           for i in range(lang.childCount())}
    want = {c: len(lib.entries(category=c)) for c in CATS}
    assert got == want and sum(got.values()) == len(lib.entries())
    assert f"({len(lib.entries()):,})" in lang.text(0)                  # a language counts its whole sub-tree


def test_tree_counts_skip_hidden_and_follow_sub_categories(tab, lib):
    name, ids = small_cat(lib)
    nid = top(lib, name)
    lib.hide(ids[0])
    tab.reload()
    assert cat_item_text(tab, nid) == f"{name}  ({len(ids) - 1})"
    sub = lib.taxonomy.add_node(nid, "Deep")
    lib.taxonomy.move_signs(ids[1:3], sub)
    tab.reload()
    assert cat_item_text(tab, nid) == f"{name}  ({len(ids) - 1})"        # moved down, still counted in the parent
    assert cat_item_text(tab, sub) == "Deep  (2)"


def test_node_names_are_shown_as_plain_text(tab, lib):
    nid = lib.taxonomy.add_node(LANG_ESL, "<b>bold & co")
    tab.reload()
    it = tab.tree.item_of(nid)
    assert it.text(0).startswith("<b>bold & co") and not it.toolTip(0)
    assert cp.CategoryPicker(lib).tree.item_of(nid).text(0) == "<b>bold & co"


def test_selecting_a_node_shows_its_whole_subtree(tab, lib):
    name, ids = small_cat(lib)
    nid = top(lib, name)
    sub = lib.taxonomy.add_node(nid, "Sub")
    lib.taxonomy.move_signs(ids[:2], sub)
    app.processEvents()                                                  # the tab refreshes itself after a taxonomy change
    tab.select_node(nid)
    assert tab.node == nid and tab.category == name
    assert sorted(ids_in_list(tab)) == sorted(ids)                       # category + its sub-category
    tab.select_node(sub)
    assert sorted(ids_in_list(tab)) == sorted(ids[:2]) and tab.category == "Sub"
    tab.select_node(LANG_ESL)
    assert tab.list.count() == len(lib.entries()) and tab.category is None
    tab.select_node(None)
    assert tab.node is None and tab.list.count() == len(lib.entries())


def test_node_filter_combines_with_search_and_does_not_match_by_leaf_name(tab, lib):
    name, ids = small_cat(lib)
    lib.taxonomy.move_signs([ids[0]], lib.taxonomy.add_node(top(lib, CATS[0] if CATS[0] != name else CATS[1]), name))
    tab.select_node(top(lib, name))
    assert ids[0] not in ids_in_list(tab)                                # same leaf NAME elsewhere is another node
    label = lib.get(ids[1]).label
    tab.search.setText(label); tab.refresh()
    got = ids_in_list(tab)
    assert ids[1] in got and all(lib.get(i).node_id == top(lib, name) for i in got)


def test_old_set_category_api_drives_the_tree(tab, lib):
    name, ids = small_cat(lib)
    tab.set_category(name)
    assert tab.node == top(lib, name) and tab.tree.current_node() == tab.node
    assert tab.cat_combo.currentText() == name and sorted(ids_in_list(tab)) == sorted(ids)
    tab.set_category(None)
    assert tab.node is None and tab.cat_combo.currentText() == "All categories"


# ---------------------------------------------------------------- actions (same code path as the buttons)
def test_new_category_and_sub_category(tab, lib):
    h = Hooks(tab, names=["Mine A", "Inner"])
    tab.select_node(top(lib, CATS[0]))
    tab.tbtns["new"].click()                                             # beside the chosen category
    nid = tab.node
    assert lib.taxonomy.node(nid)["parent"] == LANG_ESL and lib.taxonomy.node(nid)["name"] == "Mine A"
    tab.tbtns["sub"].click()                                             # below it
    sub = tab.node
    assert lib.taxonomy.node(sub)["parent"] == nid and tab.tree.item_of(sub).parent() is tab.tree.item_of(nid)
    assert cat_item_text(tab, sub) == "Inner  (0)" and not h.errors


def test_rename(tab, lib):
    h = Hooks(tab, names=["Renamed"])
    nid = top(lib, CATS[0]); n = len(lib.entries(category=CATS[0]))
    tab.select_node(nid); tab.tbtns["rename"].click()
    assert lib.taxonomy.node(nid)["name"] == "Renamed" and cat_item_text(tab, nid) == f"Renamed  ({n})"
    assert len(lib.entries(category="Renamed")) == n and tab.category == "Renamed" and not h.errors


def test_delete_asks_where_the_signs_go_and_moves_them_to_the_parent(tab, lib):
    h = Hooks(tab)
    name, ids = small_cat(lib)
    parent = top(lib, name)
    sub = lib.taxonomy.add_node(parent, "Temp")
    lib.taxonomy.move_signs(ids[:2], sub)
    tab.reload()
    tab.select_node(sub); tab.tbtns["delete"].click()
    assert "'Temp'" in h.confirms[0] and "2 signs" in h.confirms[0] and f"'{name}'" in h.confirms[0]
    assert not cp.has_node(lib.taxonomy, sub) and all(lib.get(i).node_id == parent for i in ids)
    assert tab.node is None                                              # the deleted node is no longer chosen


def test_delete_top_level_category_sends_signs_to_unsorted_and_cancel_keeps_it(tab, lib):
    name, ids = small_cat(lib)
    nid = top(lib, name)
    h = Hooks(tab, confirm=False)
    tab.select_node(nid); tab.tbtns["delete"].click()
    assert UNSORTED in h.confirms[0] and cp.has_node(lib.taxonomy, nid)  # cancelled: nothing changed
    h.confirm = True; tab.confirm = lambda t, x: True
    tab.tbtns["delete"].click()
    uns = top(lib, UNSORTED)
    assert not cp.has_node(lib.taxonomy, nid) and uns and all(lib.get(i).node_id == uns for i in ids)
    assert cat_item_text(tab, uns) == f"{UNSORTED}  ({len(ids)})"


def test_move_up_and_down_reorder_siblings(tab, lib):
    Hooks(tab)
    a, b = top(lib, CATS[0]), top(lib, CATS[1])
    tab.select_node(b); tab.tbtns["up"].click()
    assert lib.taxonomy.children(LANG_ESL)[:2] == [b, a] and tab.node == b
    lang = tab.tree.item_of(LANG_ESL)
    assert tab.tree.node_of_item(lang.child(0)) == b
    tab.tbtns["down"].click()
    assert lib.taxonomy.children(LANG_ESL)[:2] == [a, b]
    assert not tab.tbtns["up"].isEnabled() or tab.node != a
    tab.select_node(a); assert not tab.tbtns["up"].isEnabled() and tab.tbtns["down"].isEnabled()


def test_library_errors_are_shown_never_raised(tab, lib):
    h = Hooks(tab, names=[CATS[1].upper(), "x"])
    tab.select_node(top(lib, CATS[0]))
    tab.tbtns["new"].click()                                             # a sibling with that name already exists
    assert len(h.errors) == 1 and "already exists" in h.errors[0]
    tab.select_node(LANG_ESL); assert not tab.tbtns["delete"].isEnabled()
    assert tab.delete_node() is False                                    # the language cannot be deleted
    assert tab.on_node_dropped(top(lib, CATS[0]), top(lib, CATS[0]), 0) is False and len(h.errors) == 2


# ---------------------------------------------------------------- drag and drop
def test_drop_target_zones_and_indexes(lib):
    tax = lib.taxonomy
    kids = tax.children(LANG_ESL)
    a, b, c = kids[0], kids[1], kids[2]
    assert cp.drop_zone(1, 0, 20) == "above" and cp.drop_zone(10, 0, 20) == "on" and cp.drop_zone(19, 0, 20) == "below"
    assert cp.drop_target(tax, a, b, "on") == (b, 0)
    assert cp.drop_target(tax, a, c, "below") == (LANG_ESL, 2)           # a leaves slot 0: the index counts without it
    assert cp.drop_target(tax, c, a, "above") == (LANG_ESL, 0)
    assert cp.drop_target(tax, a, a, "on") is None and cp.drop_target(tax, a, LANG_ESL, "above") is None


def test_dropping_a_category_reparents_and_reorders(tab, lib):
    h = Hooks(tab)
    tax = lib.taxonomy
    a, b, c = tax.children(LANG_ESL)[:3]
    assert tab.on_node_dropped(a, b, 0) and tax.node(a)["parent"] == b      # drag a onto b
    assert tab.tree.item_of(a).parent() is tab.tree.item_of(b)
    assert tab.on_node_dropped(a, LANG_ESL, 1) and tax.node(a)["parent"] == LANG_ESL
    assert tax.children(LANG_ESL).index(a) == 1                             # reordered among siblings
    assert not h.errors


def test_tree_drop_event_decodes_sign_and_node_drops(tab, lib):
    tax = lib.taxonomy
    name, ids = small_cat(lib)
    dest = top(lib, CATS[0] if CATS[0] != name else CATS[1])
    src = top(lib, name)
    got = []
    tab.tree.signs_dropped.connect(lambda i, n: got.append(("signs", i, n)))
    tab.tree.node_dropped.connect(lambda n, p, i: got.append(("node", n, p, i)))
    tab.tree.expandAll(); app.processEvents()
    rect = tab.tree.visualItemRect(tab.tree.item_of(dest))
    pos = QPointF(rect.center().x(), rect.center().y())
    mime = cp.sign_mime(ids[:3])                                         # (a QDropEvent does not own its mime data)
    ev = QDropEvent(pos, Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    tab.tree.dropEvent(ev)
    assert got == [("signs", ids[:3], dest)]
    md = QMimeData(); md.setData(cp.NODE_MIME, src.encode())
    tab.tree.dropEvent(QDropEvent(pos, Qt.MoveAction, md, Qt.LeftButton, Qt.NoModifier))
    assert got[1] == ("node", src, dest, 0)       # dropped on the item: becomes its last child


def test_sign_list_drag_payload_and_one_call_move(tab, lib, monkeypatch):
    name, ids = small_cat(lib)
    dest = top(lib, CATS[0] if CATS[0] != name else CATS[1])
    tab.select_node(top(lib, name))
    for i in range(3):
        tab.list.item(i).setSelected(True)
    sel = tab.selected_ids()
    assert len(sel) == 3
    md = tab.list.mimeData([tab.list.item(i) for i in range(3)])
    assert json.loads(bytes(md.data(cp.SIGN_MIME)).decode()) == sel
    calls = []
    real = lib.taxonomy.move_signs
    monkeypatch.setattr(lib.taxonomy, "move_signs", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    moved = []
    tab.message.connect(moved.append)
    assert tab.on_signs_dropped(sel, dest)
    assert len(calls) == 1 and list(calls[0][0]) == sel                     # ONE call for many signs
    assert all(lib.get(i).node_id == dest for i in sel) and "Moved 3 signs" in moved[0]
    assert sorted(ids_in_list(tab)) == sorted(set(ids) - set(sel))


def test_drop_on_language_or_all_is_refused_with_a_message(tab, lib):
    h = Hooks(tab)
    sid = lib.entries()[0].id
    before = lib.get(sid).node_id
    assert tab.on_signs_dropped([sid], LANG_ESL) is False and tab.on_signs_dropped([sid], cp.ALL_NODE) is False
    assert len(h.errors) == 2 and lib.get(sid).node_id == before


def test_move_selected_dialog_moves_all_selected(tab, lib):
    name, ids = small_cat(lib)
    dest = top(lib, CATS[0] if CATS[0] != name else CATS[1])
    tab.select_node(top(lib, name))
    tab.pick_category = lambda title, text, default=None: dest
    assert not tab.b_move_sel.isEnabled()
    tab.list.item(0).setSelected(True); tab.list.item(1).setSelected(True)
    assert tab.b_move_sel.isEnabled()
    first_two = tab.selected_ids()
    assert tab.move_selected_dialog()
    assert all(lib.get(i).node_id == dest for i in first_two)


# ---------------------------------------------------------------- read-only library
def test_read_only_library_disables_the_actions(lib):
    t = LibraryTab(lib, editable=False)
    t.select_node(top(lib, CATS[0]))
    assert not any(b.isEnabled() for b in t.tbtns.values()) and not t.b_move_sel.isEnabled() and not t.b_new_sign.isEnabled()
    sid = t.list.item(0).data(ROLE_ID)
    assert t.on_signs_dropped([sid], top(lib, CATS[1])) is False and t.delete_node() is False
    assert lib.get(sid).node_id != top(lib, CATS[1])
    assert all(not a.isEnabled() for a in t.tree_menu().actions())
    t.close()


def test_in_memory_library_is_not_editable_in_the_tree():
    mem = SignLibrary()                                                  # no store: nothing is saved
    t = LibraryTab(mem, editable=True)
    assert not mem.persistent and not any(b.isEnabled() for b in t.tbtns.values())
    t.close()


# ---------------------------------------------------------------- the picker
def test_picker_default_is_my_signs_created_on_demand(lib):
    p = cp.CategoryPicker(lib)
    assert top(lib, USER_CATEGORY) is None and "My signs" in p.button.text()
    nid = p.node_id()
    assert nid == top(lib, USER_CATEGORY) and lib.taxonomy.node(nid)["kind"] == "category"
    assert p.node_id() == nid                                            # not created twice


def test_picker_get_set_and_only_categories_are_choosable(lib):
    p = cp.CategoryPicker(lib)
    got = []
    p.changed.connect(got.append)
    nid = top(lib, CATS[3]); sub = lib.taxonomy.add_node(nid, "Child")
    p.refresh_tree()
    p.set_node_id(sub)
    assert p.node_id() == sub and p.path_text() == f"Emirati Sign Language > {CATS[3]} > Child"
    assert not (p.tree.item_of(LANG_ESL).flags() & Qt.ItemIsSelectable)  # a language is not choosable
    p._clicked(p.tree.item_of(LANG_ESL))
    assert p.node_id() == sub and not got
    p._clicked(p.tree.item_of(nid))                                      # a click on a category chooses it
    assert p.node_id() == nid and got == [nid]
    with pytest.raises(LibraryError):
        p.choose(LANG_ESL)
    p.set_node_id("c_doesnotexist")
    assert p.node_id() == top(lib, USER_CATEGORY)                        # an unknown node falls back to the default


def test_picker_new_category_here(lib):
    p = cp.CategoryPicker(lib)
    p.set_node_id(top(lib, CATS[0]))
    p.refresh_tree(); p.tree.select_node(top(lib, CATS[0]))
    p.ask_name = lambda title, label, text="": "Fresh"
    nid = p.new_here()
    assert lib.taxonomy.node(nid)["parent"] == top(lib, CATS[0]) and p.node_id() == nid
    errs = []
    p.show_error = errs.append
    p.ask_name = lambda *a, **k: "fresh"
    p.tree.select_node(top(lib, CATS[0]))
    assert p.new_here() is None and "already exists" in errs[0]          # error shown, not raised


# ---------------------------------------------------------------- edit panel
def test_edit_panel_uses_the_picker_and_saves_through_the_taxonomy(tab, lib):
    sid = lib.entries()[0].id
    tab.select(sid) or tab.list.setCurrentRow(0)
    sid = tab.cur
    assert isinstance(tab.ed_cat, cp.CategoryPicker) and tab.ed_cat.node_id() == lib.get(sid).node_id
    dest = top(lib, CATS[-1] if lib.get(sid).node_id != top(lib, CATS[-1]) else CATS[0])
    tab.ed_cat.choose(dest)
    tab.save()
    assert lib.get(sid).node_id == dest and lib.get(sid).path[-1] == lib.taxonomy.node(dest)["name"]


# ---------------------------------------------------------------- creation flows: placement + same-word prompt
def test_add_recorded_in_places_a_sign_in_a_nested_node(lib):
    top_n = top(lib, CATS[0]); sub = lib.taxonomy.add_node(top_n, "Nested")
    sid = cp.add_recorded_in(lib, "Zebra", window(), sub)
    assert lib.get(sid).node_id == sub and lib.get(sid).path == ("Emirati Sign Language", CATS[0], "Nested")
    sid2 = cp.add_recorded_in(lib, "Yak", window(), None)                # default: My signs
    assert lib.get(sid2).category == USER_CATEGORY
    with pytest.raises(LibraryError):
        cp.add_recorded_in(lib, "Bad", window(), LANG_ESL)


def test_duplicate_check_ignores_hidden_and_normalises(lib, monkeypatch):
    a = cp.add_recorded_in(lib, "Qzxv Falcon", window(), None)
    assert [e.id for e in cp.same_label_signs(lib, "  QZXV FALCON ")] == [a]
    lib.hide(a)
    assert cp.same_label_signs(lib, "qzxv falcon") == []
    assert cp.check_duplicate(None, lib, "qzxv falcon") == ("new", None)      # no prompt when nothing clashes
    lib.unhide(a)
    seen = []
    monkeypatch.setattr(cp, "ask_duplicate", lambda parent, label, matches: (seen.append([e.id for e in matches]), ("take", a))[1])
    assert cp.check_duplicate(None, lib, "Qzxv Falcon") == ("take", a) and seen == [[a]]


@pytest.fixture
def nt(lib):
    store = lib.store
    n = NewSignsTab(lib, store, editable=True)
    yield n
    n.close()


def card_for(nt, name):
    nt.store.save_unknown(window(), {})
    nt.refresh()
    c = nt.cards[0]
    c.name.setText(name)
    return c


def test_promote_asks_when_the_word_exists_branches(nt, lib, monkeypatch):
    first = cp.add_recorded_in(lib, "Qzxv Camel", window(), None)
    asked = []
    # 1. another example of the existing sign
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: (asked.append([e.id for e in m]), ("take", first))[1])
    c = card_for(nt, "qzxv camel"); n0 = len(lib.entries())
    assert nt.promote(c) == first
    assert asked == [[first]] and len(lib.entries()) == n0 and lib.get(first).takes == 2 and not nt.cards
    # 2. a new variant, placed where the picker says
    sub = lib.taxonomy.add_node(top(lib, CATS[2]), "Kept")
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: ("new", None))
    c = card_for(nt, "Qzxv Camel"); c.picker.set_node_id(sub)
    nid = nt.promote(c)
    assert nid not in (None, first) and len(lib.entries()) == n0 + 1
    assert lib.get(nid).label == "Qzxv Camel" and lib.get(nid).node_id == sub and lib.get(first).takes == 2
    # 3. cancel: nothing changes and the card stays
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: None)
    c = card_for(nt, "Qzxv Camel")
    assert nt.promote(c) is None and len(lib.entries()) == n0 + 1 and nt.cards == [c]
    assert lib.get(first).takes == 2


def test_promote_without_a_clash_goes_to_my_signs_by_default(nt, lib, monkeypatch):
    monkeypatch.setattr(cp, "ask_duplicate", lambda *a: pytest.fail("no prompt expected"))
    c = card_for(nt, "Qzxv Ibex")
    nid = nt.promote(c)
    assert lib.get(nid).category == USER_CATEGORY and lib.get(nid).path[-1] == USER_CATEGORY


def test_several_signs_with_one_label_are_all_offered(lib, monkeypatch):
    a = cp.add_recorded_in(lib, "Qzxv Date", window(), None)
    b = cp.add_recorded_in(lib, "Qzxv Date", window(1 + 40, 1), top(lib, CATS[0]))
    got = {}
    class D(cp.DuplicateDialog):
        def exec(self):
            got["ids"] = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
            got["visible"] = self.list.isVisibleTo(self) or not self.list.isHidden()
            self.list.setCurrentRow(1); self._take(); return 1
    monkeypatch.setattr(cp, "DuplicateDialog", D)
    ch = cp.ask_duplicate(None, "Qzxv Date", cp.same_label_signs(lib, "Qzxv Date"))
    assert ch[0] == "take" and ch[1] == got["ids"][1] and set(got["ids"]) == {a, b} and got["visible"]


# ---------------------------------------------------------------- main window: the capture 'Keep' flow
from test_app_library_ui import win, teach, clip as lib_clip      # noqa: E402,F401  (the same window fixture)
from lingestra.live.recorder import RecState                      # noqa: E402


def finish_capture(win, name):
    c = lib_clip()
    win.worker.capture_result.emit(RecState("done", "Recorded", 0, len(c), c), 25.0)
    win.stage.name_edit.setText(name)
    return win.stage


def test_keep_flow_asks_category_and_places_the_new_sign(win, monkeypatch):
    lib = win.library
    sub = lib.taxonomy.add_node(top(lib, CATS[1]), "Keep here")
    asked = []
    monkeypatch.setattr(cp, "pick_category", lambda parent, l, title, text, default=None: (asked.append(default), sub)[1])
    n0 = len(lib.entries())
    w, st = teach(win, name="Qzxv Newbie")
    finish_capture(win, "Qzxv Newbie"); st.b_keep.click()
    e = lib.search("Qzxv Newbie")[0]
    assert len(lib.entries()) == n0 + 1 and e.node_id == sub and asked == [None] and st.mode == "live"


def test_keep_flow_cancelling_the_chooser_keeps_the_review(win, monkeypatch):
    monkeypatch.setattr(cp, "pick_category", lambda *a, **k: None)
    n0 = len(win.library.entries())
    w, st = teach(win, name="Qzxv Nobody")
    finish_capture(win, "Qzxv Nobody"); st.b_keep.click()
    assert st.mode == "review" and len(win.library.entries()) == n0 and win._capture is not None


def test_keep_flow_same_word_prompt_branches(win, monkeypatch):
    lib = win.library
    first = cp.add_recorded_in(lib, "Qzxv Mole", window(), None)
    monkeypatch.setattr(cp, "pick_category", lambda *a, **k: pytest.fail("no category question for an extra example"))
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: ("take", first))
    n0 = len(lib.entries())
    w, st = teach(win, name="qzxv mole")
    finish_capture(win, "qzxv mole"); st.b_keep.click()
    assert len(lib.entries()) == n0 and lib.get(first).takes == 2 and st.mode == "live"
    # cancel in the prompt: back to the review, nothing saved
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: None)
    w, st = teach(win, name="Qzxv Mole")
    finish_capture(win, "Qzxv Mole"); st.b_keep.click()
    assert st.mode == "review" and len(lib.entries()) == n0 and lib.get(first).takes == 2
    # a new variant: a second sign with the same word, placed where the chooser says
    dest = top(lib, CATS[0])
    monkeypatch.setattr(cp, "ask_duplicate", lambda p, label, m: ("new", None))
    monkeypatch.setattr(cp, "pick_category", lambda *a, **k: dest)
    st.b_keep.click()
    same = [e for e in lib.entries() if e.label == "Qzxv Mole"]
    assert len(same) == 2 and {e.node_id for e in same} == {dest, lib.get(first).node_id} and st.mode == "live"


def test_library_tab_record_new_sign_defaults_to_the_chosen_category(win, monkeypatch):
    lib, lt = win.library, win.lib_tab
    lt.select_node(top(lib, CATS[4]))
    seen = []
    monkeypatch.setattr(cp, "pick_category", lambda parent, l, title, text, default=None: (seen.append(default), default)[1])
    w, st = win.worker, win.stage
    w.calls.clear()
    assert lt.b_new_sign.isEnabled()
    lt.b_new_sign.click()
    assert ("start_capture",) in w.calls and st.mode == "capture"
    finish_capture(win, "Qzxv Fromlib"); st.b_keep.click()
    assert seen == [top(lib, CATS[4])] and lib.search("Qzxv Fromlib")[0].node_id == top(lib, CATS[4])
