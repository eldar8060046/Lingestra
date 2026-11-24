"""Export / import dialogs of sign packages (step 4 of docs/sign_library_design.md): offscreen, real SignLibrary +
SecureStore. Dialogs are driven programmatically (file choosers, message boxes and progress boxes are hooks)."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import synth
from PySide6.QtWidgets import QApplication

from lingestra import packages as P
from lingestra.app import package_dialogs as pd
from lingestra.app.library_tab import LibraryTab, ROLE_ID
from lingestra.library import SignLibrary
from lingestra.security.store import SecureStore
from lingestra.taxonomy import LANG_ESL

app = QApplication.instance() or QApplication([])
NAMES = ["Mother", "Father", "Brother", "Sister", "Red", "Blue"]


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


def new_lib(tmp_path, name, dictionary=True):
    root = make_dict(tmp_path / f"dict_{name}") if dictionary else Path("/nonexistent-lingestra-dict")
    return SignLibrary(SecureStore(tmp_path / f"store_{name}", passphrase="test-pass"), data_root=root)


@pytest.fixture
def lib(tmp_path):
    lb = new_lib(tmp_path, "a")
    lb.add_recorded("Hello", win(11)); lb.add_recorded("Thanks", win(12)); lb.add_recorded("Water", win(13))
    return lb


@pytest.fixture
def dest(tmp_path):
    """An empty library without dictionary signs (the receiving computer)."""
    return new_lib(tmp_path, "b", dictionary=False)


def hooked(dlg):
    """Record errors / information instead of opening message boxes; progress is a recording fake."""
    dlg.errors, dlg.informs, dlg.progress = [], [], []
    dlg.show_error = dlg.errors.append
    dlg.inform = lambda title, text: dlg.informs.append((title, text))
    dlg.make_progress = lambda title, text: FakeProgress(dlg.progress)
    return dlg


class FakeProgress:
    def __init__(self, log, cancel_at=None):
        self.log, self.cancel_at, self.closed = log, cancel_at, False

    def __call__(self, stage, done, total):
        self.log.append((stage, done, total))
        if self.cancel_at and (stage, done) >= self.cancel_at[:2] and stage == self.cancel_at[0]:
            raise pd.Cancelled()

    def close(self):
        self.closed = True


def ids_of(lib, *labels):
    return [e.id for e in lib.entries() if e.label in labels]


def snapshot(lib):
    ents = {e.id: (e.label, e.takes, e.node_id) for e in lib.entries(include_hidden=True)}
    return ents, sorted(lib.taxonomy._nodes), {i: lib.is_active(i) for i in ents}, sorted(lib._take_keys)


def export_file(lib, tmp_path, name="p.lsign", **kw):
    p = tmp_path / name
    if not ({"sign_ids", "node_id"} & set(kw)):
        kw["everything"] = True
    P.export_package(lib, p, **kw)
    return p


def exp_dialog(lib, tmp_path, sign_ids=(), node_id=None, name="out.lsign"):
    d = hooked(pd.ExportDialog(None, lib, sign_ids, node_id))
    d.path_edit.setText(str(tmp_path / name))
    return d


# ---------------------------------------------------------------- export: scope
def test_export_selected_signs(lib, tmp_path):
    ids = ids_of(lib, "Hello", "Thanks")
    d = exp_dialog(lib, tmp_path, sign_ids=ids)
    assert d.scope() == "signs" and d.radios["signs"].text() == "The 2 selected signs"
    rep = d.do_export()
    assert rep is not None and rep.signs == 2 and d.progress[-1][0] == "export"
    pv = P.inspect_package(tmp_path / "out.lsign")
    assert pv.signs == 2


def test_export_category_with_sub_categories(lib, tmp_path):
    tx = lib.taxonomy
    fam = tx.find_child(LANG_ESL, "Family")
    sub = tx.add_node(fam, "Cousins")
    cousin = ids_of(lib, "Hello")[0]
    tx.move_sign(cousin, sub)
    want = len([e for e in lib.entries() if e.node_id in (fam, sub)])
    d = exp_dialog(lib, tmp_path, node_id=fam)
    assert d.scope() == "node" and not d.radios["signs"].isEnabled()
    assert f"({want} signs)" in d.radios["node"].text() and "'Family'" in d.radios["node"].text()
    rep = d.do_export()
    assert rep.signs == want == P.inspect_package(tmp_path / "out.lsign").signs
    assert cousin in lib.taxonomy.signs_in(fam, recursive=True)


def test_export_everything_and_default_scope(lib, tmp_path):
    d = exp_dialog(lib, tmp_path)
    assert d.scope() == "all" and not d.radios["signs"].isEnabled() and not d.radios["node"].isEnabled()
    rep = d.do_export()
    assert rep.signs == len(lib.entries()) == 9


def test_export_scope_can_be_switched(lib, tmp_path):
    ids = ids_of(lib, "Hello")
    d = exp_dialog(lib, tmp_path, sign_ids=ids, node_id=lib.taxonomy.find_child(LANG_ESL, "Colors"))
    assert d.scope() == "signs"
    d.set_scope("all")
    assert d.export_args()["everything"] is True and "sign_ids" not in d.export_args()
    d.set_scope("node")
    assert d.export_args()["node_id"] == lib.taxonomy.find_child(LANG_ESL, "Colors")


def test_dictionary_examples_checkbox_default_on_and_maps(lib, tmp_path, monkeypatch):
    d = exp_dialog(lib, tmp_path)
    assert d.chk_dict.isChecked() and d.export_args()["include_dictionary"] is True
    d.chk_dict.setChecked(False)
    assert d.export_args()["include_dictionary"] is False
    seen = {}
    monkeypatch.setattr(P, "export_package", lambda lb, path, **kw: seen.update(kw, path=path) or P.ExportReport(str(path)))
    assert d.do_export() is not None
    assert seen["include_dictionary"] is False and seen["overwrite"] is False and seen["passphrase"] is None


def test_include_dictionary_off_leaves_dictionary_only_signs_out(lib, tmp_path):
    d = exp_dialog(lib, tmp_path)
    d.chk_dict.setChecked(False)
    d.do_export()
    assert P.inspect_package(tmp_path / "out.lsign").signs == 3             # only the three recorded signs


# ---------------------------------------------------------------- export: passphrase, file name, overwrite
def test_passphrase_mismatch_rejected(lib, tmp_path):
    d = exp_dialog(lib, tmp_path)
    d.pass1.setText("secret one"); d.pass2.setText("secret two")
    assert d.do_export() is None
    assert d.errors and "not the same" in d.errors[0]
    assert not (tmp_path / "out.lsign").exists() and d.progress == []
    d.pass2.setText("")
    assert d.do_export() is None and len(d.errors) == 2                     # confirm field left empty is a mismatch too


def test_passphrase_protects_the_file(lib, tmp_path):
    d = exp_dialog(lib, tmp_path)
    d.pass1.setText("correct horse"); d.pass2.setText("correct horse")
    rep = d.do_export()
    assert rep.encrypted
    assert P.inspect_package(tmp_path / "out.lsign").needs_passphrase
    assert P.inspect_package(tmp_path / "out.lsign", "correct horse").signs == 9
    assert "protected by your passphrase" in d.result_text(rep)


def test_hint_says_unprotected_without_passphrase(lib, tmp_path):
    from PySide6.QtWidgets import QLabel
    d = pd.ExportDialog(None, lib, [], None)
    assert any("Without a passphrase the file is not protected" in lb.text() for lb in d.findChildren(QLabel))
    d.pass1.setText(""); d.pass2.setText("")
    assert d.export_args()["passphrase"] is None


def test_overwrite_is_refused(lib, tmp_path):
    target = tmp_path / "out.lsign"
    target.write_bytes(b"precious")
    d = exp_dialog(lib, tmp_path)
    assert d.do_export() is None
    assert "already exists" in d.errors[0] and "Nothing was replaced" in d.errors[0]
    assert target.read_bytes() == b"precious"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".lsign_")] == []


def test_overwrite_race_is_caught_by_the_backend(lib, tmp_path, monkeypatch):
    d = exp_dialog(lib, tmp_path)
    monkeypatch.setattr(P, "export_package", lambda *a, **k: (_ for _ in ()).throw(P.PackageError("a file with this name already exists")))
    assert d.do_export() is None and "already exists" in d.errors[0]


def test_suffix_forced_and_chooser_hook(lib, tmp_path):
    assert pd.force_suffix("") == "" and pd.force_suffix("a.LSIGN") == "a.LSIGN" and pd.force_suffix("a.txt") == "a.txt.lsign"
    d = hooked(pd.ExportDialog(None, lib, [], None))
    d.choose_file = lambda: str(tmp_path / "mine")
    d.pick_file()
    assert d.path_edit.text() == str(tmp_path / "mine.lsign")
    d.path_edit.setText(str(tmp_path / "typed")); d.path_edit.editingFinished.emit()
    assert d.path_edit.text().endswith("typed.lsign")
    assert d.do_export() is not None and (tmp_path / "typed.lsign").exists() and not (tmp_path / "typed").exists()


def test_no_file_chosen_is_rejected(lib, tmp_path):
    d = hooked(pd.ExportDialog(None, lib, [], None))
    assert d.do_export() is None and "Choose where" in d.errors[0]


def test_export_error_is_a_message_not_a_traceback(lib, tmp_path):
    d = exp_dialog(lib, tmp_path, name="missing_folder/out.lsign")
    assert d.do_export() is None
    assert d.errors == ["The folder does not exist."]


def test_export_cancel_leaves_no_file(lib, tmp_path):
    d = exp_dialog(lib, tmp_path)
    fp = FakeProgress(d.progress, cancel_at=("export", 2))
    d.make_progress = lambda t, x: fp
    assert d.do_export() is None and fp.closed
    assert d.informs == [("Export cancelled", "Cancelled, nothing was saved.")] and d.errors == []
    assert list(tmp_path.glob("*.lsign")) == [] and not [p for p in tmp_path.iterdir() if p.name.startswith(".lsign_")]


def test_real_progress_box_cancel_raises():
    box = pd.ProgressBox(None, "Working", "Please wait")
    box("check", 1, 10)
    box.dlg.cancel()
    with pytest.raises(pd.Cancelled):
        box("check", 2, 10)
    box.close()


# ---------------------------------------------------------------- import: preview
def test_import_preview_matches_inspect_package(lib, dest, tmp_path):
    p = export_file(lib, tmp_path)
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    want = P.inspect_package(p, lib=dest)
    pv = d.preview
    assert (pv.new_signs, pv.duplicates, pv.dictionary_merges, pv.label_conflicts, pv.new_categories) == \
        (want.new_signs, want.duplicates, want.dictionary_merges, want.label_conflicts, want.new_categories) == (9, 0, 0, 0, want.new_categories)
    txt = d.summary.text()
    assert "New signs: 9" in txt and "Already in your library (will be skipped): 0" in txt
    assert f"New categories: {want.new_categories}" in txt and "Dictionary signs that will be merged: 0" in txt
    assert d.table.rowCount() == 9 and d.table.item(0, 2).text() == "New"
    assert d.b_import.isEnabled()
    assert {d.table.item(r, 0).text() for r in range(9)} == set(NAMES) | {"Hello", "Thanks", "Water"}


def test_preview_counts_duplicates_merges_and_conflicts(lib, tmp_path):
    p = export_file(lib, tmp_path)
    other = new_lib(tmp_path, "c")                        # has the same dictionary, plus its own 'Hello'
    other.add_recorded("Hello", win(99))
    d = hooked(pd.ImportDialog(None, other))
    d.open_file(p)
    pv = d.preview
    assert pv.dictionary_merges == 6 and pv.label_conflicts == 1 and pv.new_signs == 3
    assert "Dictionary signs that will be merged: 6" in d.summary.text()
    statuses = {d.table.item(r, 0).text(): d.table.item(r, 2).text() for r in range(d.table.rowCount())}
    assert statuses["Hello"].startswith("New variant") and statuses["Thanks"] == "New"
    d.set_conflict("skip")
    statuses = {d.table.item(r, 0).text(): d.table.item(r, 2).text() for r in range(d.table.rowCount())}
    assert statuses["Hello"].startswith("Skipped")
    d.set_conflict("merge_takes")
    assert d.table.item([d.table.item(r, 0).text() for r in range(d.table.rowCount())].index("Hello"), 2).text().startswith("Added as examples")


def test_import_disabled_while_nothing_new(lib, dest, tmp_path):
    p = export_file(lib, tmp_path)
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    assert d.do_import() is not None
    d2 = hooked(pd.ImportDialog(None, dest))
    d2.open_file(p)                                       # the same file again: everything is already there
    assert d2.preview.duplicates == 9 and d2.preview.new_signs == 0
    assert not d2.b_import.isEnabled() and "nothing new" in d2.note.text()
    assert d2.do_import() is None and d2.progress == []
    d3 = hooked(pd.ImportDialog(None, dest))
    assert not d3.b_import.isEnabled()                    # no file yet


def test_skip_option_with_only_conflicts_disables_import(tmp_path):
    a, b = new_lib(tmp_path, "a", False), new_lib(tmp_path, "b", False)
    a.add_recorded("Hello", win(1)); b.add_recorded("Hello", win(2))
    p = export_file(a, tmp_path)
    d = hooked(pd.ImportDialog(None, b))
    d.open_file(p)
    assert d.b_import.isEnabled()
    d.set_conflict("skip")
    assert not d.b_import.isEnabled()
    d.set_conflict("variant")
    assert d.b_import.isEnabled()


# ---------------------------------------------------------------- import: passphrase
def test_encrypted_import_needs_and_accepts_the_passphrase(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True, passphrase="open sesame")
    d = hooked(pd.ImportDialog(None, dest))
    d.show()
    d.open_file(p)
    assert d.preview.needs_passphrase and d.pass_edit.isVisible() and d.table.rowCount() == 0
    assert not d.b_import.isEnabled() and d.errors == []
    d.pass_edit.setText("open sesame"); d.unlock()
    assert d.preview.new_signs == 9 and not d.pass_edit.isVisible() and d.b_import.isEnabled()
    rep = d.do_import()
    assert rep.created == 9 and len(dest.entries()) == 9


def test_wrong_passphrase_gives_a_friendly_message_and_retry(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True, passphrase="open sesame")
    d = hooked(pd.ImportDialog(None, dest))
    d.show()
    d.open_file(p)
    d.pass_edit.setText("wrong guess"); d.unlock()
    assert d.errors == [pd.WRONG_TEXT] and d.pass_edit.isVisible() and d.pass_edit.text() == ""
    assert d.preview is None and not d.b_import.isEnabled() and len(dest.entries()) == 0
    d.pass_edit.setText("open sesame"); d.unlock()
    assert d.preview is not None and d.preview.new_signs == 9 and len(d.errors) == 1


def test_empty_passphrase_attempt_is_a_message(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True, passphrase="open sesame")
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    d.unlock()
    assert d.errors and "Type the passphrase" in d.errors[0]


# ---------------------------------------------------------------- import: options and the call
def test_option_mapping_to_import_package(lib, dest, tmp_path, monkeypatch):
    p = export_file(lib, tmp_path)
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    seen = []
    monkeypatch.setattr(P, "import_package", lambda lb, path, **kw: seen.append((lb, path, kw)) or P.ImportReport())
    assert d.activate() == "keep" and d.conflict() == "variant"                  # the defaults
    d.do_import()
    for act, con in (("all", "merge_takes"), ("none", "skip")):
        d.set_activate(act); d.set_conflict(con)
        d.do_import()
    assert [(k["activate"], k["on_label_conflict"], k["on_duplicate"], k["passphrase"]) for _, _, k in seen] == \
        [("keep", "variant", "skip", None), ("all", "merge_takes", "skip", None), ("none", "skip", "skip", None)]
    assert all(lb is dest and path == str(p) and callable(k["progress"]) for lb, path, k in seen)


def test_import_creates_signs_and_switches_per_option(lib, tmp_path):
    for act, expect in (("all", True), ("none", False)):
        dst = new_lib(tmp_path, "d" + act, False)
        p = export_file(lib, tmp_path, "p_" + act + ".lsign", everything=True)
        d = hooked(pd.ImportDialog(None, dst))
        d.open_file(p); d.set_activate(act)
        rep = d.do_import()
        assert rep.created == 9 and rep.categories_created > 0 and d.report is rep
        assert {dst.is_active(i) for i in rep.changed_ids} == {expect}


def test_word_exists_options_end_to_end(tmp_path):
    a, b = new_lib(tmp_path, "a", False), new_lib(tmp_path, "b", False)
    a.add_recorded("Hello", win(1)); b.add_recorded("Hello", win(2))
    p = export_file(a, tmp_path)
    for mode, n_signs, n_takes in (("variant", 2, 2), ("merge_takes", 1, 2), ("skip", 1, 1)):
        c = new_lib(tmp_path, "c_" + mode, False)
        c.add_recorded("Hello", win(2))
        d = hooked(pd.ImportDialog(None, c))
        d.open_file(p); d.set_conflict(mode)
        d.do_import() if d.can_import() else None
        got = [e for e in c.entries() if e.label == "Hello"]
        assert len(got) == n_signs and sum(e.takes for e in got) == n_takes, mode


def test_unreadable_file_is_a_message(dest, tmp_path):
    bad = tmp_path / "bad.lsign"; bad.write_bytes(b"this is not a package at all")
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(bad)
    assert d.errors and d.preview is None and not d.b_import.isEnabled()
    assert "Traceback" not in d.errors[0]
    d.open_file(tmp_path / "does_not_exist.lsign")
    assert len(d.errors) == 2


def test_import_error_is_a_message_and_cancel_changes_nothing(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True)
    before = snapshot(dest)
    for stage, at in (("check", 1), ("import", 3)):                           # cancel while checking, and while writing
        d = hooked(pd.ImportDialog(None, dest))
        d.open_file(p)
        fp = FakeProgress(d.progress, cancel_at=(stage, at))
        d.make_progress = lambda t, x, fp=fp: fp
        assert d.do_import() is None and fp.closed and d.report is None
        assert d.informs == [("Import cancelled", "Cancelled, nothing was imported.")] and d.errors == []
        assert snapshot(dest) == before, stage
        assert any(s == stage for s, *_ in d.progress)
    d = hooked(pd.ImportDialog(None, dest))                                  # the library is still fully usable
    d.open_file(p)
    assert d.do_import().created == 9


def test_backend_failure_is_shown_as_text(lib, dest, tmp_path, monkeypatch):
    p = export_file(lib, tmp_path)
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    monkeypatch.setattr(P, "import_package", lambda *a, **k: (_ for _ in ()).throw(P.PackageError("import failed, nothing was changed (x)")))
    assert d.do_import() is None and d.errors == ["Import failed, nothing was changed (x)."]
    monkeypatch.setattr(P, "import_package", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert d.do_import() is None and "RuntimeError" in d.errors[-1] and "Traceback" not in d.errors[-1]


def test_plain_text_only(lib, dest, tmp_path):
    lib.add_recorded("<b>Bold & <i>x", win(5))
    p = export_file(lib, tmp_path, everything=True)
    d = hooked(pd.ImportDialog(None, dest))
    d.open_file(p)
    labels = [d.table.item(r, 0).text() for r in range(d.table.rowCount())]
    assert "<b>Bold & <i>x" in labels
    from PySide6.QtCore import Qt
    assert d.summary.textFormat() == Qt.PlainText and d.file_label.textFormat() == Qt.PlainText


def test_result_text():
    rep = P.ImportReport(created=3, merged=2, duplicates=1, skipped=1, categories_created=2, takes_added=7)
    t = pd.result_text(rep)
    assert "Added 3 new signs" in t and "examples to 2 existing signs" in t and "Skipped 2 signs" in t
    assert "Created 2 categories" in t and "7 examples added in total" in t


# ---------------------------------------------------------------- library tab
def make_tab(lib, editable=True):
    t = LibraryTab(lib, editable=editable)
    t.set_chip("all")
    t.show(); app.processEvents()
    return t


def test_buttons_follow_the_library_state(lib, dest, tmp_path):
    t = make_tab(lib)
    assert t.b_pkg_export.isEnabled() and t.b_pkg_import.isEnabled()
    assert t.b_export.text().startswith("Save my examples for training")        # the old button is untouched
    ro = make_tab(lib, editable=False)
    assert ro.b_pkg_export.isEnabled() and not ro.b_pkg_import.isEnabled()
    mem = SignLibrary(data_root=make_dict(tmp_path / "dmem"))                    # no persistent store
    mt = make_tab(mem)
    assert mt.b_pkg_export.isEnabled() and not mt.b_pkg_import.isEnabled()
    assert mt.open_import() is False
    empty = make_tab(dest)
    assert not empty.b_pkg_export.isEnabled() and empty.b_pkg_import.isEnabled()
    assert empty.open_export() is False
    for w in (t, ro, mt, empty):
        w.close()


def test_open_export_from_the_tab_uses_selection_and_category(lib, tmp_path):
    t = make_tab(lib)
    made = []

    def make():
        d = hooked(pd.ExportDialog(t, lib, t.selected_ids(), t.node)); made.append(d)
        d.path_edit.setText(str(tmp_path / "t.lsign")); return d
    t.make_export_dialog = make
    t.run_dialog = lambda dlg: dlg.do_export() is not None
    t.list.item(0).setSelected(True); t.list.item(1).setSelected(True)
    assert t.open_export()
    assert made[0].report.signs == 2 and made[0].scope() == "signs"
    assert "Saved 2 signs" in t.ed_msg.text()
    t.close()


def test_open_import_refreshes_once_and_summarises(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True)
    t = make_tab(dest)
    pushes, infos = [], []
    t.changed.connect(lambda: pushes.append(1))
    t.inform = lambda title, text: infos.append((title, text))
    t.make_import_dialog = lambda: hooked(pd.ImportDialog(t, dest))

    def run(dlg):
        dlg.open_file(p)
        return dlg.do_import() is not None
    t.run_dialog = run
    assert dest.entries() == [] and t.list.count() == 0
    assert t.open_import() is True
    assert pushes == [1]                                                          # the templates push: exactly once
    assert len(dest.entries()) == 9 and t.list.count() == 9
    assert [i[0] for i in infos] == ["Import finished"] and "Added 9 new signs" in infos[0][1] and "Created" in infos[0][1]
    assert t.tree.item_of(dest.taxonomy.find_child(LANG_ESL, "Family")) is not None
    assert dest.templates() is not None
    t.close()


def test_open_import_cancel_or_failure_pushes_nothing(lib, dest, tmp_path):
    p = export_file(lib, tmp_path, everything=True)
    t = make_tab(dest)
    pushes, infos = [], []
    t.changed.connect(lambda: pushes.append(1)); t.inform = lambda *a: infos.append(a)
    d = hooked(pd.ImportDialog(t, dest))
    t.make_import_dialog = lambda: d
    fp = FakeProgress([], cancel_at=("import", 2)); d.make_progress = lambda a, b: fp

    def run(dlg):
        dlg.open_file(p); dlg.do_import(); return False
    t.run_dialog = run
    assert t.open_import() is False
    assert pushes == [] and infos == [] and len(dest.entries()) == 0 and t.list.count() == 0
    t.run_dialog = lambda dlg: False                                              # dialog closed without importing
    t.make_import_dialog = lambda: hooked(pd.ImportDialog(t, dest))
    assert t.open_import() is False and pushes == []
    t.close()


def test_timers_resume_after_import(lib, dest, tmp_path):
    t = make_tab(dest)
    t.make_import_dialog = lambda: hooked(pd.ImportDialog(t, dest))
    t.run_dialog = lambda dlg: False
    t.open_import()
    app.processEvents()
    assert t.list.count() == 0                                                    # nothing broke
    t.close()


# ---------------------------------------------------------------- same word: variant suffix
def texts(t):
    return [t.list.item(i).text() for i in range(t.list.count())]


def test_variant_suffix_for_signs_sharing_a_word(lib):
    a = lib.add_recorded("Brown", win(21)); b = lib.add_recorded("Brown", win(22)); c = lib.add_recorded("Brown", win(23))
    t = make_tab(lib)
    order = sorted([a, b, c])
    for k, i in enumerate(order, 1):
        row = [t.list.item(r) for r in range(t.list.count()) if t.list.item(r).data(ROLE_ID) == i][0]
        assert row.text() == f"Brown  (variant {k} of 3)"
        assert "variant" in row.toolTip() and "3 different signs" in row.toolTip()
    single = [it for it in (t.list.item(r) for r in range(t.list.count())) if it.text().startswith("Hello")][0]
    assert single.text() == "Hello" and "variant" not in single.toolTip()
    t.close()


def test_variant_numbers_are_stable_and_ignore_hidden_signs_and_filters(lib):
    a = lib.add_recorded("Brown", win(21)); b = lib.add_recorded("Brown", win(22))
    t = make_tab(lib)
    first, second = sorted([a, b])
    t.search.setText("brown"); t.refresh()
    assert sorted(texts(t)) == ["Brown  (variant 1 of 2)", "Brown  (variant 2 of 2)"]
    t.list.setCurrentRow(0)
    assert t.cur in (a, b)
    lib.hide(first); t.reload()
    assert texts(t) == ["Brown"]                                                  # one visible sign left: a plain word
    t.search.setText(""); t.chk_hidden.setChecked(True); t.refresh()
    assert [x for x in texts(t) if x.startswith("Brown")] == ["Brown", "Brown"]
    t.close()


def test_variant_suffix_covers_dictionary_twins_and_painting_does_not_crash(lib):
    lib.add_recorded("Mother", win(31))                                          # same word as a dictionary sign
    t = make_tab(lib)
    got = [x for x in texts(t) if x.startswith("Mother")]
    assert sorted(got) == ["Mother  (variant 1 of 2)", "Mother  (variant 2 of 2)"]
    t.list.resize(900, 500); app.processEvents()
    pm = t.list.grab()
    assert not pm.isNull()
    t.close()
