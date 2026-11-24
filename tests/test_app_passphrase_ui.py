"""Optional app passphrase in the UI (step 6 of docs/sign_library_design.md): unlock at startup, the Settings card
(set / change / turn off with a background re-key) and the busy guard. Offscreen. Real SecureStore in tmp dirs;
the OS keyring is never touched (LINGESTRA_NO_KEYRING). Modal dialogs are never executed: the two seams
MainWindow._ask_unlock / MainWindow._prompt_passphrase are monkeypatched (the dialog classes are tested directly)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys, threading, time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QLineEdit

from lingestra.app import passphrase_dialogs as PD
from lingestra.app.main_window import Config, MainWindow
from lingestra.security.store import (InvalidPassphrase, SecureStore, StoreError, WrongPassphrase)
from test_app_offscreen import FakeWorker

app = QApplication.instance() or QApplication([])
MODEL = str(ROOT / "models" / "demo_family.keras")
REAL_ASK = MainWindow._ask_unlock
PW, PW2 = "correct horse", "battery staple 2"


class SW(FakeWorker):
    """FakeWorker that also holds the store like the real RecognitionWorker."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.store = k.get("store")


@pytest.fixture(autouse=True)
def no_real_keyring(monkeypatch):
    monkeypatch.setenv("LINGESTRA_NO_KEYRING", "1")


@pytest.fixture
def wins():
    made = []
    yield made
    for w in made:
        w.store_busy = False
        w.close()


def pump(cond=None, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents(); time.sleep(0.01)
        if cond is not None and cond():
            return True
    return cond is None


def launch(wins, tmp_path, monkeypatch, answers=(), flag=None, never_ask=False):
    """Start the real app window on tmp_path (the real _open_store path). `answers` feed the unlock question."""
    asked, queue = [], list(answers)

    def ask(self, wrong=False):
        if never_ask:
            raise AssertionError("the unlock question must not appear")
        asked.append(wrong)
        return queue.pop(0) if queue else None
    monkeypatch.setattr(MainWindow, "_ask_unlock", ask)
    w = MainWindow(Config(source="landmarks:x.npy", model=MODEL, store_dir=str(tmp_path), passphrase=flag),
                   worker_factory=SW)
    wins.append(w); w.show(); w.start_worker(); app.processEvents()
    return w, asked


def answer_prompts(monkeypatch, w, new=None, old=None, cancel=False):
    calls = []

    def prompt(kind):
        calls.append(kind)
        return None if cancel else (new, old)
    monkeypatch.setattr(w, "_prompt_passphrase", prompt)
    return calls


def settled(w):
    return pump(lambda: not w.store_busy and w._rekey is None)


def set_pass(wins, w, monkeypatch, new=PW, old=None, kind="set"):
    answer_prompts(monkeypatch, w, new=new, old=old)
    assert w._passphrase_flow(kind)
    assert settled(w)


def put(w, key="k1", obj=None):
    w.store.save_blob("misc", key, obj or {"v": 1, "text": "sign é"}, actor="t")


# ---------------------------------------------------------------- state and the settings card
def test_default_is_off_and_opens_without_a_prompt(wins, tmp_path, monkeypatch):
    w, asked = launch(wins, tmp_path, monkeypatch, never_ask=True)
    assert w.store is not None and w.store.protection() == "none" and w.editable and not w.store_error
    assert w.passphrase_state() == "none" and SecureStore.peek_protection(tmp_path) == "none"


def test_card_state_when_off(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    assert w.pass_state.text() == "Off: your signs open without a passphrase"
    assert (w.b_pass_set.isEnabled(), w.b_pass_change.isEnabled(), w.b_pass_off.isEnabled()) == (True, False, False)
    assert w.b_pass_set.text() == "Set passphrase..." and w.b_pass_change.text() == "Change..."
    assert w.b_pass_off.text() == "Turn off..."


def test_set_passphrase_runs_in_background_and_updates_the_card(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w)
    store = w.store
    calls = answer_prompts(monkeypatch, w, new=PW)
    assert w._passphrase_flow("set") is True and calls == ["set"]
    assert w.store_busy and w._rekey is not None          # started, not finished in the GUI thread's call
    assert settled(w)
    assert w.store.protection() == "passphrase" and SecureStore.peek_protection(tmp_path) == "passphrase"
    assert w.pass_state.text().startswith("On")
    assert (w.b_pass_set.isEnabled(), w.b_pass_change.isEnabled(), w.b_pass_off.isEnabled()) == (False, True, True)
    assert "passphrase is on" in w.pass_note.text() and not w.pass_note.isHidden()
    assert w.store is store and w.store.load_blob("misc", "k1") == {"v": 1, "text": "sign é"}


def test_one_shared_store_instance_survives_a_rekey(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w)
    store = w.store
    set_pass(wins, w, monkeypatch)
    assert w.store is store and w.library.store is store and w.new_tab.store is store
    assert w.worker.store is store                         # handed back to the recognition worker
    assert w.library.store.load_blob("misc", "k1")["v"] == 1
    set_pass(wins, w, monkeypatch, new=PW2, old=PW, kind="change")
    assert w.store is store and w.worker.store is store and store.load_blob("misc", "k1")["v"] == 1


def test_settings_saved_before_and_after_a_rekey_stay_readable(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    w._save_setting("mirror", False)
    set_pass(wins, w, monkeypatch)
    w.store_busy = False
    assert w.store.load_settings()["mirror"] is False


# ---------------------------------------------------------------- startup unlock
def test_relaunch_prompts_and_unlocks(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w); set_pass(wins, w, monkeypatch)
    w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=[PW])
    assert asked == [False]
    assert w2.store is not None and w2.store.protection() == "passphrase" and w2.editable and not w2.store_error
    assert w2.store.load_blob("misc", "k1")["v"] == 1
    assert w2.pass_state.text().startswith("On") and w2.b_pass_change.isEnabled()


def test_wrong_passphrase_asks_again_then_unlocks(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=["not the one", "still wrong", PW])
    assert asked == [False, True, True]                    # the retries carry the 'not right' flag
    assert w2.store is not None and not w2.store_error


def test_open_without_my_signs_is_the_read_only_state(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=[None])      # None = 'Open without my signs' / cancel
    assert asked == [False]
    assert w2.store is None and w2.store_error and "locked" in w2.store_error
    assert w2.editable is False and w2.library.persistent is False
    assert w2.status.isVisibleTo(w2) and w2.status.text() == w2.store_error
    assert w2.pass_state.text().startswith("Not available")
    assert not (w2.b_pass_set.isEnabled() or w2.b_pass_change.isEnabled() or w2.b_pass_off.isEnabled())
    assert SecureStore.peek_protection(tmp_path) == "passphrase"          # nothing was touched


def test_cancel_after_a_wrong_try_is_read_only_too(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=["nope", None])
    assert asked == [False, True] and w2.store is None and w2.editable is False


def test_cli_passphrase_flag_skips_the_prompt(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w); set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    w2, _ = launch(wins, tmp_path, monkeypatch, flag=PW, never_ask=True)
    assert w2.store is not None and w2.store.protection() == "passphrase" and w2.store.load_blob("misc", "k1")["v"] == 1


def test_wrong_cli_passphrase_falls_back_to_the_question(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=[PW], flag="wrong flag")
    assert asked == [True] and w2.store is not None


def test_cli_passphrase_on_a_new_directory_still_creates_a_protected_store(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path / "fresh", monkeypatch, flag=PW, never_ask=True)
    assert w.store.protection() == "passphrase"
    w.close(); wins.clear()
    w2, asked = launch(wins, tmp_path / "fresh", monkeypatch, answers=[PW])
    assert asked == [False] and w2.store is not None


def test_real_unlock_dialog_through_ask_unlock_with_exec_patched(wins, tmp_path, monkeypatch):
    """The real UnlockDialog class behind _ask_unlock; only the modal loop (exec) is replaced."""
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()
    seen = []

    def fake_exec(self):
        seen.append(self.error.isHidden())
        self.field.setText(PW if len(seen) > 1 else "wrong one")
        return QDialog.Accepted
    monkeypatch.setattr(PD.UnlockDialog, "exec", fake_exec)
    monkeypatch.setattr(MainWindow, "_ask_unlock", REAL_ASK)
    w2 = MainWindow(Config(source="landmarks:x.npy", model=MODEL, store_dir=str(tmp_path)), worker_factory=SW)
    wins.append(w2)
    assert w2.store is not None and seen == [True, False]  # second showing carries the 'not right' message


def test_open_without_signs_button_through_ask_unlock(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch); w.close(); wins.clear()

    def fake_exec(self):
        self.b_skip.click()
        return QDialog.Rejected if self.skipped else QDialog.Accepted
    monkeypatch.setattr(PD.UnlockDialog, "exec", fake_exec)
    monkeypatch.setattr(MainWindow, "_ask_unlock", REAL_ASK)
    w2 = MainWindow(Config(source="landmarks:x.npy", model=MODEL, store_dir=str(tmp_path)), worker_factory=SW)
    wins.append(w2)
    assert w2.store is None and w2.editable is False and w2.store_error


# ---------------------------------------------------------------- change / turn off / failures
def test_change_passphrase(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w); set_pass(wins, w, monkeypatch)
    set_pass(wins, w, monkeypatch, new=PW2, old=PW, kind="change")
    assert "changed" in w.pass_note.text() and w.pass_state.text().startswith("On")
    w.close(); wins.clear()
    with pytest.raises(WrongPassphrase):
        SecureStore(tmp_path, passphrase=PW)
    w2, asked = launch(wins, tmp_path, monkeypatch, answers=[PW2])
    assert w2.store.load_blob("misc", "k1")["v"] == 1


def test_turn_off_passphrase(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w); set_pass(wins, w, monkeypatch)
    set_pass(wins, w, monkeypatch, new=None, old=PW, kind="off")
    assert w.pass_state.text().startswith("Off") and w.b_pass_set.isEnabled() and not w.b_pass_off.isEnabled()
    assert "is off" in w.pass_note.text() and SecureStore.peek_protection(tmp_path) == "none"
    w.close(); wins.clear()
    w2, _ = launch(wins, tmp_path, monkeypatch, never_ask=True)
    assert w2.store.protection() == "none" and w2.store.load_blob("misc", "k1")["v"] == 1


def test_wrong_current_passphrase_fails_friendly_and_changes_nothing(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w); set_pass(wins, w, monkeypatch)
    set_pass(wins, w, monkeypatch, new=PW2, old="not mine at all", kind="change")
    assert "not right" in w.pass_note.text() and "Nothing was changed" in w.pass_note.text()
    assert PW2 not in w.pass_note.text() and "not mine" not in w.pass_note.text()
    assert w.pass_state.text().startswith("On") and w.editable and not w.store_busy
    set_pass(wins, w, monkeypatch, new=None, old="also wrong", kind="off")
    assert "not right" in w.pass_note.text() and w.store.protection() == "passphrase"
    w.close(); wins.clear()
    w2, _ = launch(wins, tmp_path, monkeypatch, answers=[PW])             # the original passphrase still opens it
    assert w2.store.load_blob("misc", "k1")["v"] == 1


def test_too_short_new_passphrase_is_refused_and_data_is_intact(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w)
    set_pass(wins, w, monkeypatch, new="short")
    assert "8 to 256" in w.pass_note.text() and w.store.protection() == "none"
    assert w.store.load_blob("misc", "k1")["v"] == 1 and w.editable and w.b_pass_set.isEnabled()


def test_store_error_failure_is_friendly_and_restores_everything(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w)

    def boom(*a, **k):
        raise StoreError("re-keying failed: /secret/path detail")
    monkeypatch.setattr(w.store, "set_passphrase", boom)
    set_pass(wins, w, monkeypatch)
    assert w.pass_note.text() == "I could not change the protection, so nothing was changed. Your signs are as they were."
    assert "/secret" not in w.pass_note.text()
    assert w.editable and w.lib_tab.editable and w.new_tab.editable and w.panels.isEnabled()
    assert w.worker.store is w.store and w.store.load_blob("misc", "k1")["v"] == 1


def test_unexpected_error_is_also_friendly(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    monkeypatch.setattr(w.store, "set_passphrase", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    set_pass(wins, w, monkeypatch)
    assert "nothing was changed" in w.pass_note.text() and w.editable and not w.store_busy


def test_prompt_cancel_and_wrong_state_do_nothing(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    calls = answer_prompts(monkeypatch, w, cancel=True)
    assert w._passphrase_flow("set") is False and calls == ["set"] and not w.store_busy
    assert w._passphrase_flow("change") is False and w._passphrase_flow("off") is False
    assert calls == ["set"]                                # Change/Off are not offered while the passphrase is off


# ---------------------------------------------------------------- busy guard
def test_busy_flag_blocks_library_edits_and_store_use_during_a_rekey(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    put(w)
    store, gate, started = w.store, threading.Event(), threading.Event()
    real = store.set_passphrase

    def slow(new, old=None, *, progress=None, keep_backup=False):
        started.set(); progress(1, 4); progress(2, 4)
        assert gate.wait(10)
        return real(new, old, progress=progress, keep_backup=keep_backup)
    monkeypatch.setattr(store, "set_passphrase", slow)
    answer_prompts(monkeypatch, w, new=PW)
    assert w._passphrase_flow("set")
    assert started.wait(5) and pump(lambda: w._rekey_dlg is not None and w._rekey_dlg.value() == 2, 3)
    # --- while it runs
    assert w.store_busy and w.editable is False
    assert w.lib_tab.editable is False and w.new_tab.editable is False and not w.panels.isEnabled()
    assert w.worker.store is None                          # the recognition worker must not save unknown signs now
    assert w._rekey_dlg.maximum() == 4 and w._rekey_dlg.isModal()
    assert not (w.b_pass_set.isEnabled() or w.b_pass_change.isEnabled() or w.b_pass_off.isEnabled())
    w.begin_capture("new", None, "x")                      # recording is refused with a plain message
    assert w._capture is None and "protecting" in w.new_tab.status.text()
    w._save_setting("mirror", False)                        # kept in memory, written after the re-key
    assert w.settings["mirror"] is False and w._settings_pending
    w.close()                                               # closing is refused until it finishes
    assert w.isVisible() and w.worker is not None
    assert w._passphrase_flow("set") is False and w._rekey_kind == "set"
    # --- finished
    gate.set()
    assert settled(w)
    assert w.editable and w.lib_tab.editable and w.new_tab.editable and w.panels.isEnabled()
    assert w.worker.store is store and w._rekey_dlg is None and not w._settings_pending
    assert store.load_settings()["mirror"] is False and store.load_blob("misc", "k1")["v"] == 1
    assert w.pass_state.text().startswith("On")


def test_recording_in_progress_blocks_a_rekey(wins, tmp_path, monkeypatch):
    w, _ = launch(wins, tmp_path, monkeypatch)
    w._capture = dict(mode="new", id=None, name="x", clip=None, fps=25.0)
    calls = answer_prompts(monkeypatch, w, new=PW)
    assert w._passphrase_flow("set") is False and calls == [] and not w.store_busy
    assert "recording" in w.pass_note.text()
    w._capture = None


def test_busy_does_not_leave_a_read_only_window_editable_afterwards(wins, tmp_path, monkeypatch):
    """A window that was NOT editable before (no signs open) stays that way."""
    w, _ = launch(wins, tmp_path, monkeypatch)
    w.editable = False
    w._set_store_busy(True); w._set_store_busy(False)
    assert w.editable is False


# ---------------------------------------------------------------- dialogs (never executed)
def labels(dlg):
    return [lb.text() for lb in dlg.findChildren(QLabel)]


def test_set_dialog_validates_inline_and_warns_honestly():
    d = PD.SetPassphraseDialog()
    assert not d.b_ok.isEnabled() and d.old is None
    assert PD.WARNING_TEXT in labels(d) and "There is no way to recover your signs" in PD.WARNING_TEXT
    assert "At least 8 characters." in labels(d)
    for f in (d.new, d.confirm):
        assert f.echoMode() == QLineEdit.Password
    d.new.setText("short"); d.confirm.setText("short")
    assert not d.b_ok.isEnabled() and "at least 8" in d.problem.text() and not d.problem.isHidden()
    d.new.setText(PW); d.confirm.setText("different one")
    assert not d.b_ok.isEnabled() and "not the same" in d.problem.text()
    d.confirm.setText(PW)
    assert d.b_ok.isEnabled() and d.problem.isHidden() and d.values() == (PW, None)
    d.b_ok.click()
    assert d.result() == QDialog.Accepted


def test_change_dialog_asks_the_current_passphrase_too():
    d = PD.SetPassphraseDialog(change=True)
    assert d.old is not None and d.old.echoMode() == QLineEdit.Password and "Your current passphrase" in labels(d)
    d.new.setText(PW2); d.confirm.setText(PW2)
    assert not d.b_ok.isEnabled()                          # the current one is missing
    d.old.setText(PW)
    assert d.b_ok.isEnabled() and d.values() == (PW2, PW)


def test_turn_off_dialog_asks_only_the_current_passphrase():
    d = PD.TurnOffPassphraseDialog()
    assert d.new is None and d.confirm is None and d.old.echoMode() == QLineEdit.Password and not d.b_ok.isEnabled()
    d.old.setText(PW)
    assert d.b_ok.isEnabled() and d.values() == (None, PW)


def test_unlock_dialog_wrong_message_and_buttons():
    d = PD.UnlockDialog()
    assert d.field.echoMode() == QLineEdit.Password and d.b_ok.text() == "Unlock" and not d.b_ok.isEnabled()
    assert d.error.isHidden() and d.b_skip.text() == "Open without my signs"
    d2 = PD.UnlockDialog(wrong=True)
    assert not d2.error.isHidden() and d2.error.text() == "That passphrase is not right. Please try again."
    assert not any("hint" in t.lower() or "remind" in t.lower() for t in labels(d2))      # no hint of any secret
    d2.field.setText(PW)
    assert d2.b_ok.isEnabled() and d2.passphrase() == PW
    d2.b_ok.click()
    assert d2.result() == QDialog.Accepted and not d2.skipped


def test_unlock_dialog_skip_rejects_and_remembers():
    d = PD.UnlockDialog()
    d.field.setText("typed")
    d.b_skip.click()
    assert d.skipped and d.result() == QDialog.Rejected


def test_no_dialog_or_card_text_ever_contains_the_typed_passphrase(wins, tmp_path, monkeypatch):
    secret = "zebra-cannot-be-seen-9"
    w, _ = launch(wins, tmp_path, monkeypatch)
    set_pass(wins, w, monkeypatch, new=secret)
    set_pass(wins, w, monkeypatch, new="another long one", old="bad-guess-123", kind="change")
    texts = [w.pass_state.text(), w.pass_note.text(), w.status.text(), w.storage_note.text()]
    assert not any(secret in t or "bad-guess" in t for t in texts)
    assert PD.friendly_failure(WrongPassphrase(secret)).count(secret) == 0
    assert PD.friendly_failure(InvalidPassphrase(secret)).count(secret) == 0
