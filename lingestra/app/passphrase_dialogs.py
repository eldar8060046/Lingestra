"""Dialogs and the background worker for the optional app passphrase (step 6 of docs/sign_library_design.md).

Plain text only. Password fields use QLineEdit.Password. The typed text is never logged, never put in a message and
never kept after the dialog is closed: read it with .passphrase() / .values() and drop it.
"""
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout

from ..security.store import (MAX_PASSPHRASE, MIN_PASSPHRASE, InvalidPassphrase, StoreError, WrongPassphrase)
from . import theme
from .stage import field_height
from .widgets import btn

WARNING_TEXT = "There is no way to recover your signs if you forget this passphrase."
WRONG_TEXT = "That passphrase is not right. Please try again."


BANNER = {   # a state message as a tinted banner: (fill, text, border) tokens
    "warning": "background:{warning_tint};color:{warning_text};border:1px solid {warning@45};",
    "danger": "background:{danger_tint};color:{danger_text};border:1px solid {danger@45};",
}
BANNER_PAD = "border-radius:{radius_md}px;padding:8px 12px;font-weight:600;font-size:{fs_body}px;"


def _label(text, style="", wrap=True):
    """Plain-text label; `style` may use {tokens} (it follows the theme)."""
    lb = QLabel(text); lb.setTextFormat(Qt.PlainText); lb.setWordWrap(wrap)
    theme.style(lb, "background:transparent;" + style)
    return lb


def _banner(text, kind):
    """A label drawn as a warning / danger banner."""
    lb = _label(text)
    theme.style(lb, BANNER[kind] + BANNER_PAD)
    return lb


def _field(label_text, field):
    """A bold label directly above its (full width) field."""
    box = QVBoxLayout(); box.setSpacing(4)
    box.addWidget(_label(label_text, "font-weight:600;font-size:{fs_body}px;")); box.addWidget(field)
    return box


def _button_row(*buttons):
    """Right-aligned row of equal-height buttons (the last one is the primary action)."""
    row = QHBoxLayout(); row.setSpacing(8); row.addStretch(1)
    for b in buttons:
        row.addWidget(b)
    return row


def _password_field(placeholder=""):
    e = QLineEdit(); e.setEchoMode(QLineEdit.Password); field_height(e, theme.CONTROL["md"])
    e.setMaxLength(MAX_PASSPHRASE)
    e.setPlaceholderText(placeholder)
    return e


def _fit_height(dlg):
    """Grow the dialog if a message that just appeared (a wrapped banner) needs more room than it has."""
    lay = dlg.layout()
    lay.activate()
    need = lay.totalHeightForWidth(dlg.width())
    if need > dlg.height():
        dlg.resize(dlg.width(), need)


class UnlockDialog(QDialog):
    """Asked at startup when the signs are protected. Result: Accepted (read .passphrase()) or Rejected.
    'Open without my signs' sets .skipped and rejects; closing the window / Esc rejects too (same outcome)."""

    def __init__(self, wrong=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Unlock my signs")
        self.setModal(True); self.skipped = False
        v = QVBoxLayout(self); v.setContentsMargins(24, 24, 24, 24); v.setSpacing(16)
        head = QVBoxLayout(); head.setSpacing(4); v.addLayout(head)
        head.addWidget(_label("Your signs are protected with a passphrase.", "font-size:{fs_title}px;font-weight:bold;"))
        head.addWidget(_label("Type your passphrase to open them.", "color:{text_muted};"))
        self.field = _password_field("Passphrase")
        self.field.returnPressed.connect(self._try)
        self.field.textChanged.connect(self._typed)
        v.addWidget(self.field)
        self.error = _banner(WRONG_TEXT, "danger")
        self.error.setVisible(bool(wrong)); v.addWidget(self.error)
        self.b_skip = btn("Open without my signs", "", theme.CONTROL["md"])
        self.b_skip.setAutoDefault(False); self.b_skip.clicked.connect(self._skip)
        self.b_ok = btn("Unlock", "primary", theme.CONTROL["md"]); self.b_ok.setDefault(True); self.b_ok.setMinimumWidth(112)
        self.b_ok.setEnabled(False); self.b_ok.clicked.connect(self._try)
        v.addLayout(_button_row(self.b_skip, self.b_ok))
        v.addWidget(_label("Without my signs, the dictionary still works but nothing new can be saved.",
                           "color:{text_muted};font-size:{fs_caption}px;"))
        self.setMinimumWidth(460)
        self.resize(480, 10); _fit_height(self)

    def _typed(self, text):
        self.b_ok.setEnabled(bool(text))

    def _try(self):
        if self.field.text():
            self.accept()

    def _skip(self):
        self.skipped = True
        self.reject()

    def passphrase(self) -> str:
        return self.field.text()


class _PassphraseFormDialog(QDialog):
    """Shared layout: optional 'current' field, optional new + confirm fields, an inline message, OK / Cancel."""

    def __init__(self, title, intro, ok_text, ask_old, ask_new, danger=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title); self.setModal(True)
        self.ask_old, self.ask_new = ask_old, ask_new
        v = QVBoxLayout(self); v.setContentsMargins(24, 24, 24, 24); v.setSpacing(16)
        v.addWidget(_label(intro, "font-size:{fs_body_lg}px;"))
        self.old = self.new = self.confirm = None
        if ask_old:
            self.old = _password_field(); v.addLayout(_field("Your current passphrase", self.old))
            self.old.textChanged.connect(self._validate)
        if ask_new:
            self.new = _password_field(); v.addLayout(_field("New passphrase", self.new))
            self.confirm = _password_field(); v.addLayout(_field("Type it again", self.confirm))
            self.new.textChanged.connect(self._validate); self.confirm.textChanged.connect(self._validate)
            self.rule = _label(f"At least {MIN_PASSPHRASE} characters.", "color:{text_muted};font-size:{fs_caption}px;")
            v.addWidget(self.rule)
            self.problem = _banner("", "danger")
            self.problem.setVisible(False); v.addWidget(self.problem)
            self.warning = _banner(WARNING_TEXT, "warning")
            v.addWidget(self.warning)
        self.b_cancel = btn("Cancel", "", theme.CONTROL["md"]); self.b_cancel.setAutoDefault(False)
        self.b_ok = btn(ok_text, "primary", theme.CONTROL["md"]); self.b_ok.setDefault(True)
        self.b_cancel.setMinimumWidth(96); self.b_ok.setMinimumWidth(96)
        self.b_cancel.clicked.connect(self.reject); self.b_ok.clicked.connect(self._accept)
        v.addLayout(_button_row(self.b_cancel, self.b_ok))
        self.setMinimumWidth(480)
        self.resize(500, 10)
        self._validate(); _fit_height(self)

    def problem_text(self) -> str:
        """What is wrong with the form right now ('' = fine)."""
        if self.ask_old and not self.old.text():
            return "Type your current passphrase."
        if self.ask_new:
            n, c = self.new.text(), self.confirm.text()
            if len(n) < MIN_PASSPHRASE:
                return "" if not n and not c else f"The new passphrase needs at least {MIN_PASSPHRASE} characters."
            if c != n:
                return "The two new passphrases are not the same." if c else ""
        return ""

    def _ready(self) -> bool:
        if self.ask_old and not self.old.text():
            return False
        if self.ask_new:
            n = self.new.text()
            return len(n) >= MIN_PASSPHRASE and n == self.confirm.text()
        return True

    def _validate(self, *_):
        self.b_ok.setEnabled(self._ready())
        if self.ask_new:
            text = self.problem_text() if (self.new.text() or self.confirm.text()) else ""
            if self.ask_old and text.startswith("Type your current"):
                text = ""
            self.problem.setText(text); self.problem.setVisible(bool(text))
            _fit_height(self)

    def _accept(self):
        if self._ready():
            self.accept()

    def values(self):
        """(new, old): the texts typed (None for a field that was not asked)."""
        return (self.new.text() if self.ask_new else None, self.old.text() if self.ask_old else None)


class SetPassphraseDialog(_PassphraseFormDialog):
    """Turn the passphrase on (new + confirm) or, with change=True, replace it (also asks the current one)."""

    def __init__(self, change=False, parent=None):
        super().__init__("Change my passphrase" if change else "Protect my signs with a passphrase",
                         "Choose a new passphrase. You will type it each time you start Lingestra."
                         if change else
                         "Choose a passphrase. You will type it each time you start Lingestra, "
                         "and your signs stay locked without it.",
                         "Change passphrase" if change else "Turn on", ask_old=change, ask_new=True, parent=parent)
        self.change = change


class TurnOffPassphraseDialog(_PassphraseFormDialog):
    """Asks the current passphrase before the protection is removed."""

    def __init__(self, parent=None):
        super().__init__("Turn off the passphrase",
                         "Your signs will open without a passphrase again. Type your current passphrase to confirm.",
                         "Turn off", ask_old=True, ask_new=False, parent=parent)


def friendly_failure(ex) -> str:
    """A plain-language reason for a failed re-key. Never includes the passphrase or the technical detail."""
    if isinstance(ex, WrongPassphrase):
        return "That current passphrase is not right. Nothing was changed."
    if isinstance(ex, InvalidPassphrase):
        return f"The new passphrase must have {MIN_PASSPHRASE} to {MAX_PASSPHRASE} characters. Nothing was changed."
    if isinstance(ex, StoreError):
        return "I could not change the protection, so nothing was changed. Your signs are as they were."
    return "Something went wrong, so nothing was changed. Your signs are as they were."


class RekeyThread(QThread):
    """Runs SecureStore.set_passphrase / clear_passphrase off the GUI thread. The passphrase texts live only in this
    object and are dropped as soon as the run is over."""
    progressed = Signal(int, int)
    succeeded = Signal()
    failed = Signal(object)

    def __init__(self, store, new, old, parent=None):
        super().__init__(parent)
        self._store, self._new, self._old = store, new, old     # new=None -> turn the passphrase off

    def run(self):
        try:
            cb = lambda done, total: self.progressed.emit(int(done), int(total))
            if self._new is None:
                self._store.clear_passphrase(self._old, progress=cb)
            else:
                self._store.set_passphrase(self._new, self._old, progress=cb)
        except Exception as ex:                                  # mapped to a friendly message by the window
            self._new = self._old = None
            self.failed.emit(ex)
            return
        finally:
            self._new = self._old = None
        self.succeeded.emit()
