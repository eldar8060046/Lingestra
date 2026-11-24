"""Export / import dialogs for sign packages (.lsign), step 4 of docs/sign_library_design.md.

Everything runs on the GUI thread (the library and the secure store live there): a progress box is driven by the
backend's progress callback and keeps the window alive with processEvents(). Raising from that callback is the
supported way to cancel; the backend then removes its temporary file (export) or rolls the library back (import).
All text that comes from a file or from the library (words, categories) is shown as plain text only. Errors are
shown in a message box, never as a traceback. Tests replace the hooks (`choose_file`, `show_error`, `inform`,
`make_progress`) so no modal box is opened.
"""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QDialog, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLineEdit, QMessageBox, QProgressDialog, QRadioButton,
                               QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import packages as P
from ..library import LibraryError
from . import category_picker as cp
from . import theme
from .stage import field_height
from .widgets import TickBox, btn, heading, hint, plain_label

EXT = P.EXT
FILTER = "Lingestra signs (*.lsign)"
SCOPES = ("signs", "node", "all")
ACTIVATE = (("keep", "Keep the setting saved in the file"),
            ("all", "Switch all imported signs on"),
            ("none", "Leave all imported signs off"))
CONFLICT = (("variant", "Add as a new variant (a different sign for the same word)"),
            ("merge_takes", "Add as examples to the existing sign"),
            ("skip", "Skip them"))
STATUS_TONE = {"new": "success_text", "conflict": "warning_text", "duplicate": "text_muted", "dictionary": "info_text"}
WRONG_TEXT = "That passphrase did not work. Check it and try again (or the file may be damaged)."


class Cancelled(Exception):
    """Raised from a progress callback when the user pressed Cancel."""


def fmt_size(n):
    n = float(n or 0)
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{int(n)} bytes" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024


def plural(n, one, many=None):
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def force_suffix(text):
    """The path as typed with '.lsign' guaranteed at the end ('' stays '')."""
    t = (text or "").strip()
    if not t:
        return ""
    return t if t.lower().endswith(EXT) else t + EXT


def friendly(ex):
    """User text for an exception from the backend (a PackageError / LibraryError message, never a traceback)."""
    msg = str(ex).strip() or type(ex).__name__
    if msg == P.WRONG:
        return WRONG_TEXT
    return msg[:1].upper() + msg[1:] + ("" if msg.endswith((".", "!", "?")) else ".")


class ProgressBox:
    """A modal progress window driven by the backend callback progress(stage, done, total)."""
    TEXT = {"check": "Checking the examples...", "import": "Adding the signs...", "export": "Saving the signs..."}

    def __init__(self, parent, title, text=""):
        self.text = text
        self.dlg = QProgressDialog(text, "Cancel", 0, 0, parent)       # (0, 0) = busy bar until the first callback
        self.dlg.setWindowTitle(title)
        self.dlg.setWindowModality(Qt.WindowModal)
        self.dlg.setMinimumDuration(0)
        self.dlg.setAutoClose(False); self.dlg.setAutoReset(False)
        self.dlg.setValue(0)
        self.dlg.show()
        QApplication.processEvents()

    def __call__(self, stage, done, total):
        d = self.dlg
        d.setLabelText(self.TEXT.get(stage, self.text))
        d.setMaximum(max(int(total), 1)); d.setValue(max(0, min(int(done), max(int(total), 1))))
        QApplication.processEvents()
        if d.wasCanceled():
            raise Cancelled()

    def close(self):
        try:
            self.dlg.close(); self.dlg.deleteLater()
        except RuntimeError:
            pass


class _Base(QDialog):
    """Shared hooks and layout helpers."""

    def __init__(self, parent, lib, title, min_width):
        super().__init__(parent)
        self.lib = lib
        self.setWindowTitle(title)
        self.setMinimumWidth(min_width)
        self.report = None                                  # set when the work succeeded
        self.attempted = False                              # the library may have been touched (even if it failed)
        self.show_error = lambda text: cp.show_error(self, text)                       # tests replace these hooks
        self.inform = lambda title, text: QMessageBox.information(self, title, text)
        self.make_progress = lambda title, text: ProgressBox(self, title, text)
        # heading and the button row stay put; everything between them scrolls on a small screen
        outer = QVBoxLayout(self); outer.setContentsMargins(24, 20, 24, 20); outer.setSpacing(16)
        outer.addWidget(heading(title, theme.FONT["h2"]))
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.scroll.setFrameShape(QFrame.NoFrame)
        self.body = QWidget(); self.root = QVBoxLayout(self.body)
        self.root.setContentsMargins(0, 0, 8, 0); self.root.setSpacing(4)
        self.scroll.setWidget(self.body); outer.addWidget(self.scroll, 1)
        self.footer = QHBoxLayout(); self.footer.setSpacing(8); outer.addLayout(self.footer)

    def _finish_layout(self, width, max_height):
        """Default size: as tall as the content wants, but never more than max_height (the rest scrolls)."""
        self.setMinimumHeight(360)
        self.resize(width, max(360, min(self.body.sizeHint().height() + 150, max_height)))

    @staticmethod
    def _line(parent_layout, label):
        """Section title: a little air above it, then the bold label."""
        parent_layout.addSpacing(12)
        parent_layout.addWidget(plain_label(label, style="font-size:{fs_body}px;color:{text};font-weight:600;"))

    @staticmethod
    def _banner(text, kind="warning"):
        """A note as a tinted banner (kind: warning | info)."""
        lb = plain_label(text, wrap=True)
        theme.style(lb, f"background:{{{kind}_tint}};color:{{{kind}_text}};border:1px solid "
                        + ("{warning@45}" if kind == "warning" else "{primary@30}")
                        + ";border-radius:{radius_md}px;padding:8px 12px;font-size:{fs_body}px;")
        return lb

    @staticmethod
    def _password(placeholder):
        e = QLineEdit(); e.setEchoMode(QLineEdit.Password); e.setPlaceholderText(placeholder)
        field_height(e, theme.CONTROL["md"])
        return e

    @staticmethod
    def _wait(on):
        if on:
            QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        else:
            QGuiApplication.restoreOverrideCursor()


# ====================================================================== export
class ExportDialog(_Base):
    """Save signs to a .lsign file: the chosen signs, a whole category, or everything."""

    def __init__(self, parent, lib, sign_ids=(), node_id=None):
        super().__init__(parent, lib, "Export signs", 520)
        self.sign_ids = list(dict.fromkeys(sign_ids or ()))
        self.node_id = node_id if node_id is not None and self._node_ok(node_id) else None
        self.choose_file = self._pick_file                  # returns a path or '' (tests replace it)
        v = self.root
        v.addWidget(hint("Save signs, with their examples, in one file that you can give to someone else or keep as a "
                         "copy. They can import it into their own Lingestra.", theme.FONT["body_lg"]))
        self._line(v, "What to export")
        self.scope_group = QButtonGroup(self); self.radios = {}
        n_vis = len(self.lib.entries())
        self.radios["signs"] = QRadioButton(f"The {plural(len(self.sign_ids), 'selected sign')}")
        self.radios["node"] = QRadioButton(self._node_text())
        self.radios["all"] = QRadioButton(f"Everything ({plural(n_vis, 'sign')})")
        for key in SCOPES:
            self.scope_group.addButton(self.radios[key]); v.addWidget(self.radios[key])
        self.radios["signs"].setEnabled(bool(self.sign_ids))
        self.radios["node"].setEnabled(self.node_id is not None)
        self.radios["all"].setEnabled(n_vis > 0)
        first = "signs" if self.sign_ids else "node" if self.node_id is not None else "all"
        self.radios[first].setChecked(True)
        self.radios["node"].setToolTip("All the signs in this category and in the categories inside it")

        self.chk_dict = TickBox("Include the dictionary landmark examples"); self.chk_dict.setChecked(True)
        v.addWidget(self.chk_dict)
        v.addWidget(hint("Leave this on so the file also works on a computer that does not have the dictionary files. "
                         "It makes the file bigger.", theme.FONT["caption"]))

        self._line(v, "Protect the file (optional)")
        self.pass1 = self._password("Passphrase (optional)")
        self.pass2 = self._password("Type the passphrase again")
        v.addWidget(self.pass1); v.addWidget(self.pass2)
        v.addWidget(self._banner("Without a passphrase the file is not protected. If you set one, keep it safe: "
                                 "a forgotten passphrase cannot be recovered.", "warning"))

        self._line(v, "Save as")
        row = QHBoxLayout(); row.setSpacing(8)
        self.path_edit = QLineEdit(); field_height(self.path_edit, theme.CONTROL["md"])
        self.path_edit.setPlaceholderText("Choose where to save the file")
        self.path_edit.editingFinished.connect(self._normalise_path)
        self.b_choose = btn("Choose...", "", theme.CONTROL["md"]); self.b_choose.clicked.connect(self.pick_file)
        row.addWidget(self.path_edit, 1); row.addWidget(self.b_choose)
        v.addLayout(row)

        v.addStretch(1)
        self.b_cancel = btn("Cancel", "", theme.CONTROL["md"]); self.b_export = btn("Export", "primary", theme.CONTROL["md"])
        self.b_cancel.setAutoDefault(False); self.b_export.setDefault(True)
        for b in (self.b_cancel, self.b_export):
            b.setMinimumWidth(112)
        self.b_cancel.clicked.connect(self.reject); self.b_export.clicked.connect(self.export_clicked)
        self.footer.addStretch(1); self.footer.addWidget(self.b_cancel); self.footer.addWidget(self.b_export)
        self._finish_layout(560, 700)

    # ---- helpers
    def _node_ok(self, nid):
        try:
            self.lib.taxonomy.node(nid)
            return True
        except Exception:
            return False

    def _node_text(self):
        if self.node_id is None:
            return "The selected category and its sub-categories"
        name = self.lib.taxonomy.node(self.node_id)["name"]
        n = self.node_sign_count()
        return f"The category '{name}' and its sub-categories ({plural(n, 'sign')})"

    def node_sign_count(self):
        if self.node_id is None:
            return 0
        vis = {e.id for e in self.lib.entries()}
        return sum(1 for i in self.lib.taxonomy.signs_in(self.node_id, recursive=True) if i in vis)

    def scope(self):
        for k in SCOPES:
            if self.radios[k].isChecked():
                return k
        return "all"

    def set_scope(self, key):
        self.radios[key].setChecked(True)

    def _pick_file(self):
        start = self.target_text() or str(Path.home() / ("lingestra-signs" + EXT))
        path, _ = QFileDialog.getSaveFileName(self, "Save signs as", start, FILTER,
                                              options=QFileDialog.DontConfirmOverwrite)
        return path

    def pick_file(self):
        path = self.choose_file()
        if path:
            self.path_edit.setText(force_suffix(path))

    def _normalise_path(self):
        t = force_suffix(self.path_edit.text())
        if t != self.path_edit.text():
            self.path_edit.setText(t)

    def target_text(self):
        return force_suffix(self.path_edit.text())

    # ---- the export itself
    def problem(self):
        """What is wrong with the form (text for the user), or None."""
        if not self.target_text():
            return "Choose where to save the file first."
        if self.pass1.text() != self.pass2.text():
            return "The two passphrases are not the same. Type them again."
        if self.scope() == "signs" and not self.sign_ids:
            return "No signs are selected."
        if Path(self.target_text()).exists():
            return (f"A file named '{Path(self.target_text()).name}' already exists there. Nothing was replaced: "
                    "please choose another name.")
        return None

    def export_args(self):
        """The keyword arguments for packages.export_package (without the path and the progress callback)."""
        kw = dict(passphrase=self.pass1.text() or None, include_dictionary=self.chk_dict.isChecked(), overwrite=False)
        s = self.scope()
        if s == "signs":
            kw["sign_ids"] = list(self.sign_ids)
        elif s == "node":
            kw["node_id"] = self.node_id
        else:
            kw["everything"] = True
        return kw

    def do_export(self):
        """Validate, export on the GUI thread with a progress box. Returns the ExportReport, or None."""
        bad = self.problem()
        if bad:
            self.show_error(bad); return None
        path = self.target_text()
        self.path_edit.setText(path)
        pb = self.make_progress("Exporting signs", "Saving the signs...")
        self.attempted = True
        try:
            rep = P.export_package(self.lib, path, progress=pb, **self.export_args())
        except Cancelled:
            pb.close()
            self.inform("Export cancelled", "Cancelled, nothing was saved.")
            return None
        except (P.PackageError, LibraryError) as ex:
            pb.close()
            self.show_error(friendly(ex)); return None
        except Exception as ex:                                            # never a traceback for the user
            pb.close()
            self.show_error(f"The export did not work ({type(ex).__name__}). Nothing was saved.")
            return None
        pb.close()
        self.report = rep
        return rep

    def result_text(self, rep=None):
        rep = rep or self.report
        t = (f"Saved {plural(rep.signs, 'sign')} with {plural(rep.takes, 'example')} "
             f"({fmt_size(rep.size)}) to:\n{rep.path}\n\n")
        t += "The file is protected by your passphrase." if rep.encrypted else "The file is not protected by a passphrase."
        if rep.skipped:
            t += f"\n{plural(rep.skipped, 'sign')} could not be saved because they have no usable example."
        if rep.warnings:
            t += f"\n{plural(len(rep.warnings), 'note')}: " + "; ".join(dict.fromkeys(rep.warnings))
        return t

    def export_clicked(self):
        rep = self.do_export()
        if rep is not None:
            self.inform("Export finished", self.result_text(rep))
            self.accept()


# ====================================================================== import
class ImportDialog(_Base):
    """Choose a .lsign file, look at what is inside (nothing is changed yet), then import it."""

    def __init__(self, parent, lib):
        super().__init__(parent, lib, "Import signs", 640)
        self.choose_file = self._pick_file                  # returns a path or '' (tests replace it)
        self.path = None
        self.preview = None
        self.passphrase = None
        v = self.root
        v.addWidget(hint("Add signs from a file someone gave you (or a copy you made). First you see what is inside; "
                         "nothing changes until you press Import.", theme.FONT["body_lg"]))
        row = QHBoxLayout(); row.setSpacing(8)
        self.file_label = plain_label("No file chosen", wrap=True,
                                      style="font-size:{fs_body}px;color:{text_muted};background:{surface};"
                                            "border:1px solid {border};border-radius:{radius_md}px;padding:0 12px;")
        self.file_label.setMinimumHeight(theme.CONTROL["md"])
        self.b_choose = btn("Choose a file...", "", theme.CONTROL["md"]); self.b_choose.clicked.connect(self.pick_file)
        row.addWidget(self.file_label, 1); row.addWidget(self.b_choose)
        v.addLayout(row)

        self.pass_box = QVBoxLayout()
        self.pass_msg = self._banner("This file is protected by a passphrase. Type it to look inside.", "info")
        self.pass_edit = self._password("Passphrase")
        self.pass_edit.returnPressed.connect(self.unlock)
        self.b_unlock = btn("Open", "primary", theme.CONTROL["md"]); self.b_unlock.clicked.connect(self.unlock)
        prow = QHBoxLayout(); prow.setSpacing(8); prow.addWidget(self.pass_edit, 1); prow.addWidget(self.b_unlock)
        self.pass_widgets = [self.pass_msg, self.pass_edit, self.b_unlock]
        self.pass_box.addWidget(self.pass_msg); self.pass_box.addLayout(prow)
        v.addLayout(self.pass_box)
        self._show_passphrase(False)

        self.summary = plain_label("", wrap=True,
                                   style="font-size:{fs_body}px;background:{surface_alt};border:1px solid {border};"
                                         "border-radius:{radius_md}px;padding:12px 16px;")
        v.addWidget(self.summary); self.summary.hide()

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Word", "Category", "What happens"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.verticalHeader().hide(); self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setAlternatingRowColors(True); self.table.setShowGrid(False)
        theme.bind(self.table, lambda w: self._fill_items())            # status colours follow the theme
        hh = self.table.horizontalHeader(); hh.setStretchLastSection(True); hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter); hh.setSectionResizeMode(0, QHeaderView.Interactive)
        self.table.setColumnWidth(0, 170); self.table.setColumnWidth(1, 200)
        self.table.setMinimumHeight(170)
        v.addWidget(self.table, 1)

        self.act_group, self.act_radios = self._radio_group(v, "Switch imported signs on for recognition", ACTIVATE)
        self.con_group, self.con_radios = self._radio_group(v, "When a word already exists", CONFLICT)
        for g in (self.act_group, self.con_group):
            g.buttonToggled.connect(lambda *_: self._options_changed())

        self.note = self._banner("", "info"); self.note.hide(); v.addWidget(self.note)
        self.b_cancel = btn("Cancel", "", theme.CONTROL["md"]); self.b_import = btn("Import", "primary", theme.CONTROL["md"])
        self.b_cancel.setAutoDefault(False); self.b_import.setDefault(True)
        for b in (self.b_cancel, self.b_import):
            b.setMinimumWidth(112)
        self.b_cancel.clicked.connect(self.reject); self.b_import.clicked.connect(self.import_clicked)
        self.footer.addStretch(1); self.footer.addWidget(self.b_cancel); self.footer.addWidget(self.b_import)
        self._set_preview(None)
        self.setMinimumWidth(600); self.setMinimumHeight(420)
        self.resize(700, 620)                          # fits a 1366 x 768 screen; the content scrolls

    def _radio_group(self, layout, title, options):
        self._line(layout, title)
        g, radios = QButtonGroup(self), {}
        for i, (key, text) in enumerate(options):
            r = QRadioButton(text); g.addButton(r); layout.addWidget(r); radios[key] = r
            r.setChecked(i == 0)
        return g, radios

    # ---- options
    def activate(self):
        return next(k for k, r in self.act_radios.items() if r.isChecked())

    def conflict(self):
        return next(k for k, r in self.con_radios.items() if r.isChecked())

    def set_activate(self, key):
        self.act_radios[key].setChecked(True)

    def set_conflict(self, key):
        self.con_radios[key].setChecked(True)

    def import_args(self):
        """The keyword arguments for packages.import_package (without the library, path and progress)."""
        return dict(passphrase=self.passphrase, activate=self.activate(), on_label_conflict=self.conflict(),
                    on_duplicate="skip")

    def _options_changed(self):
        self._fill_items()
        self._update_buttons()

    # ---- choosing and reading the file
    def _pick_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a sign file", str(Path.home()), FILTER + ";;All files (*)")
        return path

    def pick_file(self):
        path = self.choose_file()
        if path:
            self.open_file(path)

    def _show_passphrase(self, on):
        for w in self.pass_widgets:
            w.setVisible(on)

    def open_file(self, path, passphrase=None):
        """Read the file's contents (a preview). Asks for the passphrase of a protected file."""
        self.path = str(path)
        self.passphrase = passphrase or None
        self.file_label.setText(Path(self.path).name)
        self.pass_edit.clear()
        self._look()

    def unlock(self):
        """'Open' next to the passphrase field."""
        if self.path is None:
            return
        self.passphrase = self.pass_edit.text() or None
        if self.passphrase is None:
            self.show_error("Type the passphrase first."); return
        self._look(retry=True)

    def _look(self, retry=False):
        self._wait(True)
        try:
            pv = P.inspect_package(self.path, self.passphrase, lib=self.lib)
        except P.PassphraseRequired:
            pv = P.PackagePreview(encrypted=True, needs_passphrase=True)
        except (P.PackageError, LibraryError) as ex:
            self._wait(False)
            wrong = str(ex) == P.WRONG and self.passphrase is not None
            self._set_preview(None, keep_passphrase=wrong)
            if wrong:
                self._show_passphrase(True)
                self.pass_msg.setText(WRONG_TEXT)
                self.pass_edit.clear(); self.pass_edit.setFocus()
            self.show_error(friendly(ex) if not wrong else WRONG_TEXT)
            return
        except Exception as ex:
            self._wait(False)
            self._set_preview(None)
            self.show_error(f"This file could not be read ({type(ex).__name__}).")
            return
        self._wait(False)
        self._set_preview(pv)

    def _set_preview(self, pv, keep_passphrase=False):
        self.preview = pv
        if pv is None:
            self.table.setRowCount(0)
            self._say_summary("" if self.path is None else "This file could not be opened.")
            if not keep_passphrase:
                self._show_passphrase(False); self.passphrase = None
            self._update_buttons()
            return
        if pv.needs_passphrase:
            self.table.setRowCount(0)
            self._show_passphrase(True)
            self.pass_msg.setText("This file is protected by a passphrase. Type it to look inside.")
            self._say_summary("")
            self._update_buttons()
            self.pass_edit.setFocus()
            return
        self._show_passphrase(False)
        self._say_summary(self.summary_text(pv))
        self._fill_items()
        self._update_buttons()

    def _say_summary(self, text):
        self.summary.setText(text); self.summary.setVisible(bool(text))

    # ---- the preview text and list
    @staticmethod
    def summary_text(pv):
        lines = [f"This file has {plural(pv.signs, 'sign')} with {plural(pv.takes, 'example')} "
                 f"(about {fmt_size(pv.bytes_total)} of data, file size {fmt_size(pv.file_size)}).",
                 f"New signs: {pv.new_signs:,}",
                 f"Already in your library (will be skipped): {pv.duplicates:,}",
                 f"Dictionary signs that will be merged: {pv.dictionary_merges:,}",
                 f"Words you already have (same word, other sign): {pv.label_conflicts:,}",
                 f"New categories: {pv.new_categories:,}"]
        if pv.encrypted:
            lines.append("The file was protected by a passphrase.")
        return "\n".join(lines)

    def status_text(self, st):
        c = self.conflict()
        if st == "new":
            return "New"
        if st == "conflict":
            return {"variant": "New variant (you already have this word)",
                    "merge_takes": "Added as examples to your sign",
                    "skip": "Skipped (you already have this word)"}[c]
        if st == "duplicate":
            return "Already added before (skipped)"
        if st == "dictionary":
            return "Dictionary sign: missing examples are added"
        return st

    def _fill_items(self):
        pv = self.preview
        t = self.table
        t.setUpdatesEnabled(False)
        try:
            items = pv.items if pv is not None and not pv.needs_passphrase else []
            t.setRowCount(len(items))
            for r, it in enumerate(items):
                path = list(it.get("path") or ())
                cells = (str(it.get("label", "")), " > ".join(path[1:] or path), self.status_text(it.get("status", "")))
                tone = STATUS_TONE.get(it.get("status", ""), "text")
                for c, text in enumerate(cells):
                    cell = QTableWidgetItem(); cell.setText(text); cell.setToolTip(text)      # plain text, never rich
                    cell.setFlags(Qt.ItemIsEnabled)
                    cell.setForeground(theme.qc(tone if c == 2 else "text"))
                    t.setItem(r, c, cell)
        finally:
            t.setUpdatesEnabled(True)

    def new_count(self):
        """How many signs an import would add or change with the chosen options."""
        pv = self.preview
        if pv is None or pv.needs_passphrase:
            return 0
        n = pv.new_signs + pv.dictionary_merges
        if self.conflict() == "skip":
            n -= pv.label_conflicts
        return max(n, 0)

    def can_import(self):
        return self.new_count() > 0

    def _update_buttons(self):
        ok = self.can_import()
        self.b_import.setEnabled(ok)
        pv = self.preview
        if pv is None or pv.needs_passphrase:
            self.note.setText("")
        elif not ok:
            self.note.setText("There is nothing new in this file, so there is nothing to import.")
        else:
            self.note.setText("")
        self.note.setVisible(bool(self.note.text()))

    # ---- the import itself
    def do_import(self):
        """Import on the GUI thread with a progress box. Returns the ImportReport, or None (failed or cancelled)."""
        if not self.can_import() or self.path is None:
            return None
        pb = self.make_progress("Importing signs", "Opening the file...")
        self.attempted = True
        try:
            rep = P.import_package(self.lib, self.path, progress=pb, **self.import_args())
        except Cancelled:
            pb.close()
            self.inform("Import cancelled", "Cancelled, nothing was imported.")
            return None
        except P.PassphraseRequired:
            pb.close()
            self.show_error("This file is protected by a passphrase. Open it with the passphrase first."); return None
        except (P.PackageError, LibraryError) as ex:
            pb.close()
            self.show_error(friendly(ex)); return None
        except Exception as ex:
            pb.close()
            self.show_error(f"The import did not finish ({type(ex).__name__}). Nothing new was added.")
            return None
        pb.close()
        self.report = rep
        return rep

    def import_clicked(self):
        if self.do_import() is not None:
            self.accept()


def result_text(rep):
    """The summary shown after an import (plain text)."""
    lines = [f"Added {plural(rep.created, 'new sign')}."]
    if rep.merged:
        lines.append(f"Added examples to {plural(rep.merged, 'existing sign')}.")
    skipped = rep.duplicates + rep.skipped
    if skipped:
        lines.append(f"Skipped {plural(skipped, 'sign')} (already there or left out by your choice).")
    if rep.categories_created:
        lines.append(f"Created {plural(rep.categories_created, 'category', 'categories')}.")
    if rep.takes_added:
        lines.append(f"{plural(rep.takes_added, 'example')} added in total.")
    return "\n".join(lines)
