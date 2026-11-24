"""SessionController (extension commands -> window methods, state pushes), the worker's delivery routing and the
MainWindow wiring (Delivery control, 'Browser connection' card). Offscreen; throwaway stores under pytest's tmp_path."""
import json
import os
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

import pytest
from PySide6.QtWidgets import QApplication

from lingestra.app.main_window import Config, MainWindow
from lingestra.app.worker import RecognitionWorker
from lingestra.control import protocol as P
from lingestra.control.pairing import PairingManager
from lingestra.control.server import ControlServer
from lingestra.control.session import SessionController
from lingestra.output.chat_sender import SendResult
from lingestra.output.router import DeliveryRouter
from lingestra.security.store import SecureStore
from test_app_offscreen import Ev, FakeWorker
from test_control_server import Client, pump, settle

app = QApplication.instance() or QApplication([])
MODEL = str(ROOT / "models" / "demo_family.keras")


# ---- SessionController with a stand-in window
class Host:
    def __init__(self):
        self.delivery, self.meta_mode, self.send_policy = "clipboard", "off", "auto"
        self.submit_after_typing = False
        self.mirror = True
        self.calls, self.view = [], {"partial": "", "suggestions": [], "status": "ready"}

    def control_view(self): return dict(self.view)
    def undo_word(self): self.calls.append("undo")
    def clear_sentence(self): self.calls.append("clear")
    def send_now(self): self.calls.append("send")
    def skip_question(self): self.calls.append("skip")
    def retry_question(self): self.calls.append("retry")
    def pick_word(self, label): self.calls.append(("pick", label))
    def set_delivery(self, v): self.delivery = v; self.calls.append(("delivery", v))
    def set_meta_mode(self, v): self.meta_mode = v; self.calls.append(("meta", v))
    def set_send_policy(self, v): self.send_policy = v; self.calls.append(("policy", v))
    def set_submit_after_typing(self, v): self.submit_after_typing = v; self.calls.append(("submit", v))
    def set_mirror(self, v, save=True): self.mirror = v; self.calls.append(("mirror", v))


@pytest.fixture
def sess():
    host, srv = Host(), ControlServer(PairingManager())
    sent = []
    srv.send_state = sent.append                       # spy: no socket needed here
    return host, srv, SessionController(host, srv), sent


def test_commands_call_the_windows_existing_methods(sess):
    host, srv, s, _ = sess
    for name, label in (("undo_last_word", ""), ("clear", ""), ("send_now", ""), ("skip", ""), ("retry", ""),
                        ("pick", "water")):
        srv.command.emit(name, label)
    assert host.calls == ["undo", "clear", "send", "skip", "retry", ("pick", "water")]
    srv.command.emit("explode", "")
    assert len(host.calls) == 6


def test_settings_call_the_windows_setters_and_reject_junk(sess):
    host, srv, s, _ = sess
    srv.setting.emit("delivery", "browser"); srv.setting.emit("meta_mode", "inline"); srv.setting.emit("send_policy", "manual")
    assert host.calls == [("delivery", "browser"), ("meta", "inline"), ("policy", "manual")]
    srv.setting.emit("delivery", "pigeon"); srv.setting.emit("volume", "11")
    assert len(host.calls) == 3


def test_state_is_built_from_the_window_and_pushed_once_per_change(sess):
    host, srv, s, sent = sess
    host.view = {"partial": "hello wor", "suggestions": [("world", 0.7)], "status": "unsure"}
    host.delivery = "browser"
    s.push_now()
    assert sent == [{"type": "state", "delivery": "browser", "meta_mode": "off", "send_policy": "auto",
                     "submit": False, "partial": "hello wor", "suggestions": [{"label": "world", "confidence": 0.7}], "status": "unsure",
                     "preview_allowed": False, "preview": False,
                  "camera_source": "local", "browser_camera_allowed": False, "camera_stream": False,
                  "mirror": True}]
    s.push_now()
    assert len(sent) == 1                                           # unchanged: not sent again
    host.view["status"] = "ready"
    s.push_now()
    assert len(sent) == 2 and sent[1]["status"] == "ready"


def test_schedule_coalesces_bursts_and_commands_trigger_a_push(sess):
    host, srv, s, sent = sess
    for i in range(5):
        host.view = {"partial": "w" * i, "suggestions": [], "status": "ready"}
        s.schedule()
    assert sent == []
    assert pump(app, lambda: sent) and len(sent) == 1 and sent[0]["partial"] == "wwww"
    host.view["partial"] = ""
    srv.command.emit("clear", "")
    assert pump(app, lambda: len(sent) == 2)


def test_target_is_kept_and_reset_on_disconnect(sess):
    host, srv, s, _ = sess
    seen = []
    s.target_changed.connect(seen.append)
    t = {"origin": "https://chat.example", "kind": "input", "site_enabled": True}
    srv.target.emit(t)
    assert s.target == t and seen == [t]
    srv.connected_changed.emit(False)
    assert s.target["kind"] == "none" and len(seen) == 2


# ---- the worker routes by `delivery`
class BE:
    def __init__(self, ok=True, boom=False, submit_ok=False):
        self.ok, self.boom, self.got, self.submits = ok, boom, [], []
        self.supports_submit = submit_ok

    def deliver(self, text, submit=False):
        self.got.append(text); self.submits.append(submit)
        if self.boom:
            raise RuntimeError("x")
        return SendResult(self.ok, "m", "d")


def _worker(ext, clip, delivery):
    w = RecognitionWorker("webcam", "m", delivery=delivery, extension=ext)
    w._router = DeliveryRouter({"clipboard": clip, "extension": ext}, default="clipboard", fallback="clipboard")
    sent = []
    w.sent.connect(lambda t, ok, d: sent.append((t, ok, d)))
    return w, sent


def test_worker_default_delivery_is_clipboard_and_switches_live():
    ext, clip = BE(), BE()
    w, sent = _worker(ext, clip, "clipboard")
    assert RecognitionWorker("webcam", "m").delivery == "clipboard"
    w._send("one")
    assert clip.got == ["one"] and ext.got == []
    w.delivery = "browser"
    w._send("two")
    assert ext.got == ["two"] and clip.got == ["one"] and sent[-1][1] is True


@pytest.mark.parametrize("ext", [BE(ok=False), BE(boom=True)])
def test_worker_browser_failure_falls_back_to_clipboard(ext):
    clip = BE()
    w, sent = _worker(ext, clip, "browser")
    w._send("hi")
    assert ext.got == ["hi"] and clip.got == ["hi"] and sent[-1][1] is True


def test_worker_respects_pause_before_any_delivery():
    ext, clip = BE(), BE()
    w, sent = _worker(ext, clip, "browser")
    w.paused = True
    w._send("hi")
    assert ext.got == [] and clip.got == [] and sent[-1][1] is False


# ---- MainWindow
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make(tmp_path, **settings):
    store = SecureStore(tmp_path, passphrase="test-pass")
    store.save_settings({"seen_help": True, "control_port": free_port(), **settings})
    w = MainWindow(Config(source="landmarks:x.npy", model=MODEL), worker_factory=FakeWorker, store=store)
    w.show(); w.start_worker(); app.processEvents()
    return w


def reopen(tmp_path):
    store = SecureStore(tmp_path, passphrase="test-pass")
    w = MainWindow(Config(source="landmarks:x.npy", model=MODEL), worker_factory=FakeWorker, store=store)
    w.show(); w.start_worker(); app.processEvents()
    return w


def test_delivery_control_saves_and_pushes_to_the_worker(tmp_path):
    win = make(tmp_path)
    w = win.worker
    assert list(win.delivery_btns) == ["clipboard", "browser"]
    assert [b.text() for b in win.delivery_btns.values()] == ["Clipboard", "Browser"]
    assert win.delivery == "clipboard" and w.delivery == "clipboard" and win.delivery_btns["clipboard"].isChecked()
    assert win.delivery_btns["browser"].isVisibleTo(win.talk_panel)
    win.delivery_btns["browser"].click()
    assert win.delivery == "browser" and w.delivery == "browser"
    assert [k for k, b in win.delivery_btns.items() if b.isChecked()] == ["browser"]
    assert win.store.load_settings()["delivery"] == "browser"
    win.set_delivery("bogus")
    assert win.delivery == "browser"
    win.close()
    w2 = reopen(tmp_path)                                           # restored, and pushed to the new worker
    assert w2.delivery == "browser" and w2.delivery_btns["browser"].isChecked() and w2.worker.delivery == "browser"
    w2.close()


def test_browser_connection_card_defaults_and_toggle(tmp_path):
    win = make(tmp_path)
    assert win.control_sw.isChecked() is False and not win.control.is_listening()    # OFF by default
    assert win.control_status.text() == "Not connected"
    assert str(win._control_port()) in win.control_port_lbl.text()
    win.show_section("settings")
    assert not win.control_code_row.isVisible() and win.b_forget.isVisible()
    win.control_sw.click()                                                           # switch on
    assert win.control.is_listening() and win.store.load_settings()["control_enabled"] is True
    assert win.control_code_row.isVisible() and win.b_new_code.isVisible()
    code1 = win.pairing.current_code()
    assert code1 and win.control_code_lbl.text() == f"{code1[:3]} {code1[3:]}"
    win.b_new_code.click()
    assert win.control_code_lbl.text().replace(" ", "") == win.pairing.current_code()
    win.control_sw.click()                                                           # and off again
    assert not win.control.is_listening() and not win.control_code_row.isVisible()
    assert win.pairing.current_code() is None and win.store.load_settings()["control_enabled"] is False
    win.close()


def test_enabled_setting_restarts_the_server_on_next_start_and_close_stops_it(tmp_path):
    win = make(tmp_path, control_enabled=True)
    assert win.control.is_listening() and win.control_sw.isChecked()
    win.close()
    assert not win.control.is_listening()


def test_pair_a_browser_through_the_window_and_use_it(tmp_path):
    win = make(tmp_path, control_enabled=True)
    win.show_section("settings")
    code = win.pairing.current_code()
    c = Client(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=code)
    assert c.wait(3) and c.types()[:3] == ["paired", "welcome", "state"]
    token = c.msgs[0]["token"]
    assert pump(app, lambda: win.control_status.text() == "Connected to Chrome")
    # only the hash is persisted
    saved = win.store.load_settings()
    assert len(saved["control_tokens"]) == 1 and token not in json.dumps(saved) and code not in json.dumps(saved)
    assert win.pairing.verify_token(token)
    # state mirrors the window; extension commands drive the existing methods
    st = c.msgs[2]
    assert st["delivery"] == "clipboard" and st["meta_mode"] == "off" and st["status"] == "ready"
    n = len(c.msgs)
    c.send({"type": "set", "key": "delivery", "value": "browser"})
    assert pump(app, lambda: win.delivery == "browser") and win.worker.delivery == "browser"
    assert pump(app, lambda: any(m["type"] == "state" and m["delivery"] == "browser" for m in c.msgs[n:]))
    c.send({"type": "set", "key": "meta_mode", "value": "inline"})
    assert pump(app, lambda: win.meta_mode == "inline") and win.worker.meta_mode == "inline"
    c.send({"type": "set", "key": "send_policy", "value": "manual"})
    assert pump(app, lambda: win.send_policy == "manual")
    win.on_events([Ev("sign", "hello", 0.9)])
    assert pump(app, lambda: any(m["type"] == "state" and m["partial"] == "hello" for m in c.msgs))
    c.send({"type": "cmd", "name": "undo_last_word"})
    assert pump(app, lambda: ("undo_last_word",) in win.worker.calls) and win.words == []
    win.on_events([Ev("sign", "a", 0.9), Ev("sign", "b", 0.9)])
    c.send({"type": "cmd", "name": "clear"})
    assert pump(app, lambda: ("clear_sentence",) in win.worker.calls) and win.words == []
    c.send({"type": "cmd", "name": "send_now"})
    win.on_events([Ev("sign", "x", 0.9)])
    c.send({"type": "cmd", "name": "send_now"})
    assert pump(app, lambda: ("flush",) in win.worker.calls)
    # a target message shows up in the status area
    c.send({"type": "target", "origin": "https://chat.example", "kind": "textarea", "site_enabled": True})
    assert pump(app, lambda: "textarea" in win.control_target_lbl.text() and "chat.example" in win.control_target_lbl.text())
    # pick / skip with no open question do nothing
    k = len(win.worker.calls)
    c.send({"type": "cmd", "name": "pick", "label": "water"}); c.send({"type": "cmd", "name": "skip"})
    settle(app, 0.2)
    assert win.worker.calls[k:] == []
    win.close()


def test_pick_and_skip_with_an_open_question(tmp_path):
    win = make(tmp_path, control_enabled=True)
    win.on_events([Ev("clarify", "water", 0.5, candidates=[("water", 0.5), ("walk", 0.3)])])
    view = win.control_view()
    assert view["status"] == "unsure" and [s[0] for s in view["suggestions"]] == ["water", "walk"]
    win.pick_word("not-offered")
    assert ("confirm", "not-offered") not in win.worker.calls
    win.pick_word("walk")
    assert ("confirm", "walk") in win.worker.calls
    win.on_events([Ev("clarify", "water", 0.5, candidates=[("water", 0.5)])])
    win.skip_question()
    assert ("skip",) in win.worker.calls
    win.close()


def test_forget_all_browsers_drops_tokens_and_the_connection(tmp_path):
    win = make(tmp_path, control_enabled=True)
    c = Client(app, win.control.port); assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert c.wait(2) and pump(app, win.control.is_connected)
    token = c.msgs[0]["token"]
    assert win.store.load_settings()["control_tokens"] and win.b_forget.isEnabled()
    win.b_forget.click()
    assert win.store.load_settings()["control_tokens"] == [] and not win.pairing.verify_token(token)
    assert pump(app, lambda: c.closed) and win.control_status.text() == "Not connected"
    win.close()


def test_tokens_survive_a_restart_but_the_code_does_not(tmp_path):
    win = make(tmp_path, control_enabled=True)
    token = win.pairing.issue_token(); win._on_pairing_changed()
    win.close()
    w2 = reopen(tmp_path)
    assert w2.pairing.verify_token(token)                                  # hash restored from the settings store
    s = json.dumps(w2.store.load_settings())
    assert token not in s
    w2.close()


def test_a_busy_port_is_reported_not_fatal(tmp_path):
    blocker = ControlServer(); assert blocker.start(0)
    win = make(tmp_path, control_port=blocker.port, control_enabled=True)
    assert not win.control.is_listening() and "Could not start" in win.control_status.text()
    win.close(); blocker.stop()


def test_real_worker_gets_the_extension_backend_only_when_wired(tmp_path):
    win = make(tmp_path)
    be = win._extension_backend()
    assert be is win._extension_backend() and be.server is win.control
    w = RecognitionWorker("webcam", "m", extension=be, delivery="browser")
    assert w._extension is be and w.delivery == "browser"
    win.close()


# ---- opt-in "Press Send for me after typing"
def test_session_set_submit_calls_the_window_and_pushes_state(sess):
    host, srv, s, sent = sess
    srv.setting.emit("submit", True)
    assert host.calls == [("submit", True)] and host.submit_after_typing is True
    s.push_now()
    assert sent[-1]["submit"] is True
    srv.setting.emit("submit", "true"); srv.setting.emit("submit", 1)       # only real booleans
    srv.setting.emit("submit", False)
    assert host.calls == [("submit", True), ("submit", False)]
    s.push_now()
    assert sent[-1]["submit"] is False


def test_worker_submit_default_off_and_only_for_browser_delivery():
    assert RecognitionWorker("webcam", "m").submit_after_typing is False
    ext, clip = BE(submit_ok=True), BE()
    w, sent = _worker(ext, clip, "browser")
    w._send("one")                                                  # setting off: never submitted
    assert ext.got == ["one"] and ext.submits == [False]
    w.submit_after_typing = True                                    # live switch
    w._send("two")
    assert ext.got == ["one", "two"] and ext.submits == [False, True] and sent[-1][1] is True
    w.delivery = "clipboard"                                        # clipboard delivery: the flag is ignored
    w._send("three")
    assert clip.got == ["three"] and clip.submits == [False]


def test_worker_fallback_to_clipboard_never_submits():
    ext, clip = BE(ok=False, submit_ok=True), BE()
    w, sent = _worker(ext, clip, "browser")
    w.submit_after_typing = True
    w._send("hi")
    assert ext.submits == [True] and clip.got == ["hi"] and clip.submits == [False] and sent[-1][1] is True


def test_submit_control_is_off_by_default_saves_and_pushes_to_the_worker(tmp_path):
    win = make(tmp_path)
    w = win.worker
    assert win.submit_after_typing is False and w.submit_after_typing is False
    assert win.submit_cb.text() == "Press Send for me after typing" and not win.submit_cb.isChecked()
    assert win.submit_cb.isVisibleTo(win.talk_panel)
    assert "Browser" in win.submit_hint.text() and "everyone in the call" in win.submit_hint.text()
    assert win.store.load_settings().get("submit_after_typing", False) is False
    win.submit_cb.click()
    assert win.submit_after_typing is True and w.submit_after_typing is True
    assert win.store.load_settings()["submit_after_typing"] is True
    assert win.session.build_state()["submit"] is True
    win.set_submit_after_typing(False)                                # programmatic (extension popup) path
    assert not win.submit_cb.isChecked() and w.submit_after_typing is False
    win.set_submit_after_typing(True)
    win.close()
    w2 = reopen(tmp_path)                                             # restored, and pushed to the new worker
    assert w2.submit_after_typing is True and w2.submit_cb.isChecked() and w2.worker.submit_after_typing is True
    w2.close()


def test_extension_set_submit_reaches_the_window_and_comes_back_in_state(tmp_path):
    win = make(tmp_path, control_enabled=True)
    win.show_section("settings")
    c = Client(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert c.wait(3) and c.types()[:3] == ["paired", "welcome", "state"] and c.msgs[2]["submit"] is False
    n = len(c.msgs)
    c.send({"type": "set", "key": "submit", "value": True})
    assert pump(app, lambda: win.submit_after_typing is True) and win.worker.submit_after_typing is True
    assert win.submit_cb.isChecked()
    assert pump(app, lambda: any(m["type"] == "state" and m["submit"] is True for m in c.msgs[n:]))
    win.close()


# ---- "Mirror my camera" (the app's own setting, shared with the panel)
def test_session_set_mirror_calls_the_window_and_always_answers_with_state(sess):
    host, srv, s, sent = sess
    s.push_now()
    assert sent[-1]["mirror"] is True and len(sent) == 1
    srv.setting.emit("mirror", False)
    assert host.calls == [("mirror", False)] and host.mirror is False
    s.push_now()
    assert sent[-1]["mirror"] is False and len(sent) == 2
    srv.setting.emit("mirror", "false"); srv.setting.emit("mirror", 1); srv.setting.emit("mirror", None)   # only real booleans
    assert host.calls == [("mirror", False)]
    n = len(sent)
    srv.setting.emit("mirror", False)                                  # unchanged: still answered (forced)
    s.push_now()
    assert len(sent) == n + 1 and sent[-1]["mirror"] is False
    srv.setting.emit("mirror", True)
    s.push_now()
    assert sent[-1]["mirror"] is True and host.calls[-1] == ("mirror", True)


def test_mirror_without_a_window_setter_is_ignored_but_state_still_answers():
    class Bare(Host):
        set_mirror = None
    host, srv = Bare(), ControlServer(PairingManager())
    sent = []
    srv.send_state = sent.append
    s = SessionController(host, srv)
    srv.setting.emit("mirror", False)
    s.push_now()
    assert host.calls == [] and sent[-1]["mirror"] is True


def test_window_mirror_defaults_on_follows_the_extension_persists_and_does_not_loop(tmp_path):
    win = make(tmp_path, control_enabled=True)
    assert win.mirror is True and win.mirror_cb.isChecked() and win.session.build_state()["mirror"] is True
    ticks = []
    win.mirror_cb.toggled.connect(ticks.append)                        # a user-driven toggle would fire this
    c = Client(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert c.wait(3) and c.types()[:3] == ["paired", "welcome", "state"] and c.msgs[2]["mirror"] is True
    n = len(c.msgs)
    c.send({"type": "set", "key": "mirror", "value": False})
    assert pump(app, lambda: win.mirror is False)
    assert not win.mirror_cb.isChecked()                               # the Settings tick followed the extension
    assert win.store.load_settings()["mirror"] is False                # persisted like a tick
    assert pump(app, lambda: any(m["type"] == "state" and m["mirror"] is False for m in c.msgs[n:]))
    settle(app, 0.3)
    states = [m for m in c.msgs[n:] if m["type"] == "state"]
    assert len(states) == 1                                            # exactly one answer: no signal loop / echo
    assert ticks == [] and win.mirror is False
    m = len(c.msgs)
    win.mirror_cb.click()                                              # the user ticks it in Settings: the panel is told
    assert win.mirror is True and win.store.load_settings()["mirror"] is True
    assert pump(app, lambda: any(x["type"] == "state" and x["mirror"] is True for x in c.msgs[m:]))
    c.send({"type": "set", "key": "mirror", "value": "no"})            # junk is ignored
    settle(app, 0.2)
    assert win.mirror is True
    win.close()
    w2 = reopen(tmp_path)                                              # persisted
    assert w2.mirror is True
    w2.close()


def test_preview_frames_follow_the_mirror_setting_in_local_mode(tmp_path):
    win = make(tmp_path, control_enabled=True)
    seen = []
    orig = win.session.feed_preview
    win.session.feed_preview = lambda frame, mirror: (seen.append(mirror), orig(frame, mirror))[1]
    import numpy as np
    frame = np.zeros((48, 64, 3), np.uint8)
    win.on_preview(frame, None)
    win.set_mirror(False)
    win.on_preview(frame, None)
    win.set_mirror(True)
    win.on_preview(frame, None)
    assert seen == [True, False, True]
    win.close()


def test_session_keeps_via_and_preset_and_resets_them_on_disconnect(sess):
    host, srv, s, _ = sess
    t = {"origin": "https://meet.google.com", "kind": "textarea", "site_enabled": True,
         "via": "preset", "preset": "Google Meet"}
    srv.target.emit(t)
    assert s.target == t
    srv.connected_changed.emit(False)
    assert "via" not in s.target and "preset" not in s.target and s.target["kind"] == "none"


def test_status_line_says_where_text_goes(tmp_path):
    win = make(tmp_path)
    win.control.is_connected = lambda: True
    win.control.browser = lambda: "chrome"
    base = {"origin": "https://meet.google.com", "kind": "textarea", "site_enabled": True}
    win.session.target = {**base, "via": "pinned"}
    win._update_control_ui()
    assert "pinned box" in win.control_target_lbl.text()
    win.session.target = {**base, "via": "preset", "preset": "Google Meet"}
    win._update_control_ui()
    assert "Google Meet chat box" in win.control_target_lbl.text()
    win.session.target = {**base, "via": "focus"}
    win._update_control_ui()
    assert win.control_target_lbl.text().startswith("Last field you clicked: textarea on https://meet.google.com")
    win.session.target = dict(base)                                   # old client: no via, same wording
    win._update_control_ui()
    assert win.control_target_lbl.text().startswith("Last field you clicked: textarea")
    win.close()
