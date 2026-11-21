"""ControlServer + ExtensionBackend with a real QWebSocket client over 127.0.0.1 (offscreen Qt event loop)."""
import hashlib
import json
import logging
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtWebSockets import QWebSocket
from PySide6.QtWidgets import QApplication

from lingestra.control import protocol as P
from lingestra.control.backend import ExtensionBackend
from lingestra.control.pairing import PairingManager
from lingestra.control.server import ControlServer
from lingestra.output.chat_sender import SendResult
from lingestra.output.router import DeliveryRouter

EXT = "chrome-extension://abcdefghijklmnop"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents(); time.sleep(0.005)
        if cond():
            return True
    return cond()


def settle(app, secs=0.25):
    pump(app, lambda: False, secs)


class Client:
    def __init__(self, app, port, origin=EXT):
        self.app, self.msgs, self.closed, self.opened = app, [], False, False
        self.ws = QWebSocket(origin)
        self.ws.connected.connect(lambda: setattr(self, "opened", True))
        self.ws.disconnected.connect(lambda: setattr(self, "closed", True))
        self.ws.textMessageReceived.connect(lambda t: self.msgs.append(json.loads(t)))
        self.ws.open(QUrl(f"ws://127.0.0.1:{port}"))

    def send(self, obj):
        self.ws.sendTextMessage(obj if isinstance(obj, str) else json.dumps(obj))

    def types(self):
        return [m["type"] for m in self.msgs]

    def wait(self, n=1, timeout=3.0):
        return pump(self.app, lambda: len(self.msgs) >= n, timeout)

    def hello(self, **kw):
        self.send({"type": "hello", "v": 1, "browser": "chrome", **kw})

    def close(self):
        self.ws.close()


@pytest.fixture
def srv(app):
    s = ControlServer(PairingManager())
    assert s.start(0)
    yield s
    s.stop()
    settle(app, 0.05)


def paired(app, srv, browser="chrome"):
    """A fully authenticated client (paired by code)."""
    code = srv.pairing.new_code()
    c = Client(app, srv.port)
    assert pump(app, lambda: c.opened)
    c.send({"type": "hello", "v": 1, "browser": browser, "code": code})
    assert c.wait(2) and c.types()[:2] == ["paired", "welcome"]
    assert pump(app, srv.is_connected)
    return c


# ---- Origin policy
def test_origin_policy_is_a_small_pure_function():
    assert P.origin_allowed("chrome-extension://x") and P.origin_allowed("moz-extension://y")
    assert not P.origin_allowed("") and not P.origin_allowed("https://evil.example") and not P.origin_allowed(None)


@pytest.mark.parametrize("origin", ["", "https://evil.example", "http://localhost:8080", "null"])
def test_bad_or_missing_origin_is_closed_without_a_reply(app, srv, origin):
    code = srv.pairing.new_code()
    c = Client(app, srv.port, origin)
    assert pump(app, lambda: c.closed, 2.0)
    assert not c.opened                                                          # the handshake itself was refused
    c.send({"type": "hello", "v": 1, "browser": "chrome", "code": code})      # even a valid hello must go nowhere
    settle(app)
    assert c.msgs == [] and not srv.is_connected()
    assert srv.pairing.current_code() == code                                    # the code was never even tried
    assert not c.ws.isValid()


def test_binds_to_loopback_only_and_is_off_until_started(app):
    s = ControlServer()
    assert not s.is_listening() and not s.is_connected()
    assert s.start(0) and s.is_listening()
    assert s._server.serverAddress().toString() == "127.0.0.1"
    s.stop()
    assert not s.is_listening()


def test_start_reports_a_busy_port(app):
    a, b = ControlServer(), ControlServer()
    assert a.start(0)
    assert b.start(a.port) is False and b.last_error and not b.is_listening()
    a.stop()


# ---- hello / pairing
def test_hello_with_code_pairs_and_welcomes(app, srv):
    seen = []
    srv.connected_changed.connect(seen.append)
    pairs = []
    srv.pairing_changed.connect(lambda: pairs.append(1))
    c = paired(app, srv, "firefox")
    assert c.msgs[0]["type"] == "paired" and len(c.msgs[0]["token"]) == 43
    assert c.msgs[1] == {"type": "welcome", "v": 1, "app": "Lingestra"}
    assert srv.is_connected() and srv.browser() == "firefox" and seen == [True] and pairs
    assert srv.pairing.export_hashes() == [hashlib.sha256(c.msgs[0]["token"].encode()).hexdigest()]
    assert srv.pairing.current_code() is None                                      # single use
    c.close()
    assert pump(app, lambda: not srv.is_connected()) and seen == [True, False]


def test_state_is_sent_after_welcome_and_on_every_push(app, srv):
    srv.send_state(P.state("browser", partial="hi"))                               # cached before anyone connects
    c = paired(app, srv)
    assert c.wait(3) and c.types() == ["paired", "welcome", "state"] and c.msgs[2]["partial"] == "hi"
    srv.send_state(P.state("clipboard", partial="hi there"))
    assert c.wait(4) and c.msgs[3]["partial"] == "hi there" and c.msgs[3]["delivery"] == "clipboard"


def test_wrong_code_gets_error_and_close(app, srv):
    srv.pairing.new_code()
    c = Client(app, srv.port)
    assert pump(app, lambda: c.opened)
    c.hello(code="000000" if srv.pairing.current_code() != "000000" else "111111")
    assert c.wait(1) and c.msgs[0]["type"] == "error" and c.msgs[0]["code"] == "bad_code"
    assert pump(app, lambda: c.closed) and not srv.is_connected()
    assert "token" not in json.dumps(c.msgs)


def test_used_code_cannot_be_replayed(app, srv):
    code = srv.pairing.new_code()
    c1 = paired(app, srv); c1.close(); pump(app, lambda: not srv.is_connected())
    c2 = Client(app, srv.port); assert pump(app, lambda: c2.opened)
    c2.hello(code=code)
    assert c2.wait(1) and c2.msgs[0]["code"] == "bad_code"


def test_hello_with_token_welcomes_without_pairing_again(app, srv):
    c1 = paired(app, srv)
    token = c1.msgs[0]["token"]
    c1.close(); assert pump(app, lambda: not srv.is_connected())
    c2 = Client(app, srv.port); assert pump(app, lambda: c2.opened)
    c2.hello(token=token)
    assert c2.wait(1) and c2.types()[0] == "welcome" and "paired" not in c2.types()
    assert pump(app, srv.is_connected)


def test_wrong_token_is_an_error(app, srv):
    c = Client(app, srv.port); assert pump(app, lambda: c.opened)
    c.hello(token="not-a-real-token")
    assert c.wait(1) and c.msgs[0]["type"] == "error" and c.msgs[0]["code"] == "bad_token"
    assert pump(app, lambda: c.closed) and not srv.is_connected()


def test_five_failures_lock_new_hellos(app, srv):
    srv.pairing.new_code()
    for _ in range(5):
        c = Client(app, srv.port); assert pump(app, lambda: c.opened)
        c.hello(token="nope"); assert c.wait(1) and c.msgs[0]["code"] == "bad_token"
    good = srv.pairing.new_code()
    c = Client(app, srv.port); assert pump(app, lambda: c.opened)
    c.hello(code=good)
    assert c.wait(1) and c.msgs[0]["type"] == "error" and c.msgs[0]["code"] == "locked"
    assert not srv.is_connected()


def test_first_frame_must_be_hello(app, srv):
    c = Client(app, srv.port); assert pump(app, lambda: c.opened)
    c.send({"type": "cmd", "name": "clear"})
    assert c.wait(1) and c.msgs[0]["code"] == "bad_frame" and pump(app, lambda: c.closed)
    c = Client(app, srv.port); assert pump(app, lambda: c.opened)
    c.send("this is not json")
    assert c.wait(1) and c.msgs[0]["code"] == "bad_frame" and pump(app, lambda: c.closed)
    c = Client(app, srv.port); assert pump(app, lambda: c.opened)
    c.send({"type": "hello", "v": 7, "code": "1"})
    assert c.wait(1) and c.msgs[0]["code"] == "bad_frame" and pump(app, lambda: c.closed)


def test_new_authenticated_client_replaces_the_old_one(app, srv):
    c1 = paired(app, srv)
    c2 = paired(app, srv, "edge")
    assert pump(app, lambda: c1.closed) and srv.is_connected() and srv.browser() == "edge"
    c2.close(); assert pump(app, lambda: not srv.is_connected())


# ---- after authentication
def test_cmd_set_target_signals_and_junk_is_ignored(app, srv):
    got = {"cmd": [], "set": [], "target": []}
    srv.command.connect(lambda n, l: got["cmd"].append((n, l)))
    srv.setting.connect(lambda k, v: got["set"].append((k, v)))
    srv.target.connect(got["target"].append)
    c = paired(app, srv)
    c.send({"type": "cmd", "name": "undo_last_word"})
    c.send({"type": "cmd", "name": "pick", "label": "water"})
    c.send({"type": "cmd", "name": "pick"})                    # invalid: pick needs a label
    c.send({"type": "cmd", "name": "format_disk"})             # unknown command
    c.send({"type": "set", "key": "delivery", "value": "browser"})
    c.send({"type": "set", "key": "delivery", "value": "carrier-pigeon"})
    c.send({"type": "target", "origin": "https://chat.example", "kind": "textarea", "site_enabled": True})
    c.send({"type": "target", "origin": "x", "kind": "nonsense", "site_enabled": True})
    c.send({"type": "future-thing", "x": 1})                   # unknown type: ignored, not fatal
    c.send({"type": "hello", "v": 1, "code": "123456"})        # a repeated hello is ignored too
    c.send({"type": "cmd", "name": "skip"})
    assert pump(app, lambda: ("skip", "") in got["cmd"])
    assert got["cmd"] == [("undo_last_word", ""), ("pick", "water"), ("skip", "")]
    assert got["set"] == [("delivery", "browser")]
    assert got["target"] == [{"origin": "https://chat.example", "kind": "textarea", "site_enabled": True}]
    assert srv.is_connected() and not c.closed


def test_oversized_frame_is_dropped_and_the_socket_closed(app, srv):
    cmds = []
    srv.command.connect(lambda n, l: cmds.append(n))
    c = paired(app, srv)
    c.send(json.dumps({"type": "cmd", "name": "clear", "pad": "a" * (P.MAX_FRAME + 10)}))
    settle(app, 0.4)
    assert cmds == []
    assert pump(app, lambda: not srv.is_connected()) and c.closed   # Qt closes the socket on a too-big message


def test_insert_ack_round_trip(app, srv):
    results = []
    srv.insert_result.connect(lambda i, ok, err: results.append((i, ok, err)))
    c = paired(app, srv)
    id1 = srv.request_insert("hello\n(confidence 90%)")
    assert c.wait(3) and c.msgs[-1] == {"type": "insert", "id": id1, "text": "hello\n(confidence 90%)"}
    c.send({"type": "ack", "id": id1, "ok": True, "method": "input-event", "verified": True})
    assert pump(app, lambda: results) and results == [(id1, True, "")]
    id2 = srv.request_insert("again")
    assert id2 != id1 and c.wait(4)
    c.send({"type": "ack", "id": id2, "ok": False, "method": "none", "verified": False, "error": "no_target"})
    assert pump(app, lambda: len(results) == 2) and results[1] == (id2, False, "no_target")
    c.send({"type": "ack", "id": 999, "ok": True, "method": "none", "verified": False})       # unknown id: ignored
    settle(app, 0.1)
    assert len(results) == 2


def test_request_insert_without_a_client_fails_asynchronously(app, srv):
    results = []
    srv.insert_result.connect(lambda i, ok, err: results.append((i, ok, err)))
    i = srv.request_insert("x")
    assert results == []                                        # never inline
    assert pump(app, lambda: results) and results == [(i, False, "not_connected")]


def test_disconnect_fails_pending_inserts(app, srv):
    results = []
    srv.insert_result.connect(lambda i, ok, err: results.append((i, ok, err)))
    c = paired(app, srv)
    i = srv.request_insert("x"); c.close()
    assert pump(app, lambda: results) and results[0][:2] == (i, False)


def test_stop_drops_the_client_and_forget_is_possible(app, srv):
    c = paired(app, srv)
    srv.stop()
    assert pump(app, lambda: c.closed) and not srv.is_connected() and not srv.is_listening()
    srv.pairing.forget_all()
    assert srv.pairing.export_hashes() == []


# ---- ExtensionBackend (called from a worker thread, like the recognition worker)
def in_thread(app, fn, timeout=6.0):
    box = {}
    t = threading.Thread(target=lambda: box.update(r=fn()), daemon=True)
    t.start()
    assert pump(app, lambda: "r" in box, timeout), "worker thread did not finish"
    t.join(1)
    return box["r"]


def test_backend_false_when_not_connected(app, srv):
    be = ExtensionBackend(srv, timeout_s=1.0)
    t0 = time.time()
    assert in_thread(app, lambda: be.send("hello")) is False
    assert time.time() - t0 < 1.0                                  # fails fast, does not wait for the timeout
    res = in_thread(app, lambda: be.deliver("hello"))
    assert res.ok is False and res.method == "extension" and "not connected" in res.detail


def test_backend_true_only_on_ok_ack(app, srv):
    be = ExtensionBackend(srv, timeout_s=2.5)
    c = paired(app, srv)
    n = len(c.msgs)

    def answer(ok):
        def on(text):
            m = json.loads(text)
            if m["type"] == "insert":
                c.send({"type": "ack", "id": m["id"], "ok": ok, "method": "input-event", "verified": ok,
                        **({} if ok else {"error": "no_target"})})
        return on
    c.ws.textMessageReceived.connect(on1 := answer(True))
    assert in_thread(app, lambda: be.send("one")) is True
    c.ws.textMessageReceived.disconnect(on1)
    c.ws.textMessageReceived.connect(on2 := answer(False))
    res = in_thread(app, lambda: be.deliver("two"))
    assert res.ok is False and "no_target" in res.detail
    c.ws.textMessageReceived.disconnect(on2)
    assert [m["text"] for m in c.msgs[n:] if m["type"] == "insert"] == ["one", "two"]


def test_backend_false_on_timeout_and_late_ack_is_harmless(app, srv):
    be = ExtensionBackend(srv, timeout_s=0.3)
    c = paired(app, srv)
    n = len(c.msgs)
    t0 = time.time()
    assert in_thread(app, lambda: be.send("nobody answers")) is False
    assert 0.25 <= time.time() - t0 < 2.0
    settle(app, 0.1)
    assert srv._pending == set() and be._waiters == {}
    ins = [m for m in c.msgs[n:] if m["type"] == "insert"]
    c.send({"type": "ack", "id": ins[0]["id"], "ok": True, "method": "input-event", "verified": True})
    settle(app, 0.1)
    assert srv.is_connected()


def test_backend_works_when_called_on_the_gui_thread_too(app, srv):
    be = ExtensionBackend(srv, timeout_s=0.3)
    assert be.send("x") is False


class FakeClip:
    def __init__(self):
        self.got = []

    def deliver(self, text):
        self.got.append(text)
        return SendResult(True, "clipboard-only", "ok")


def test_router_falls_back_to_the_clipboard(app, srv):
    clip = FakeClip()
    be = ExtensionBackend(srv, timeout_s=0.3)
    router = DeliveryRouter({"clipboard": clip, "extension": be}, default="clipboard", fallback="clipboard")
    # not connected -> clipboard
    r = in_thread(app, lambda: router.send("one", None, "off", backend="extension"))
    assert r.ok and r.method == "clipboard-only" and clip.got == ["one"]
    # connected but silent (timeout) -> clipboard
    c = paired(app, srv)
    r = in_thread(app, lambda: router.send("two", None, "off", backend="extension"))
    assert r.method == "clipboard-only" and clip.got == ["one", "two"]
    # connected and acking -> extension only
    def on(text):
        m = json.loads(text)
        if m["type"] == "insert":
            c.send({"type": "ack", "id": m["id"], "ok": True, "method": "input-event", "verified": True})
    c.ws.textMessageReceived.connect(on)
    r = in_thread(app, lambda: router.send("three", None, "off", backend="extension"))
    assert r.ok and r.method == "extension" and clip.got == ["one", "two"]
    # the default backend (clipboard) is untouched by the extension
    assert router.send("four", None, "off").method == "clipboard-only" and clip.got[-1] == "four"


def test_message_text_is_never_logged(app, srv, caplog):
    caplog.set_level(logging.DEBUG)
    be = ExtensionBackend(srv, timeout_s=0.3)
    c = paired(app, srv)
    token = c.msgs[0]["token"]
    in_thread(app, lambda: be.send("SECRET-SENTENCE-XYZ"))
    c.send({"type": "cmd", "name": "pick", "label": "SECRET-LABEL-XYZ"})
    settle(app, 0.1)
    logs = caplog.text
    assert "SECRET-SENTENCE-XYZ" not in logs and "SECRET-LABEL-XYZ" not in logs and token not in logs


# ---- opt-in submit
def test_insert_submit_flag_and_submitted_ack_round_trip(app, srv):
    results, subs = [], []
    srv.insert_result.connect(lambda i, ok, err: results.append((i, ok, err)))
    srv.insert_submitted.connect(lambda i, s: subs.append((i, s)))
    c = paired(app, srv)
    id1 = srv.request_insert("send me", True)
    assert c.wait(3) and c.msgs[-1] == {"type": "insert", "id": id1, "text": "send me", "submit": True}
    c.send({"type": "ack", "id": id1, "ok": True, "method": "input-event", "verified": True, "submitted": True})
    assert pump(app, lambda: results) and results == [(id1, True, "")] and subs == [(id1, True)]
    id2 = srv.request_insert("not me")                                  # default: no submit key at all
    assert c.wait(4) and "submit" not in c.msgs[-1]
    c.send({"type": "ack", "id": id2, "ok": True, "method": "input-event", "verified": True, "submitted": True})
    assert pump(app, lambda: len(results) == 2) and subs == [(id1, True)]   # a submitted claim without a request is ignored
    id3 = srv.request_insert("typed only", True)
    assert c.wait(5)
    c.send({"type": "ack", "id": id3, "ok": True, "method": "input-event", "verified": True, "submitted": False})
    assert pump(app, lambda: len(results) == 3) and subs[-1] == (id3, False)


def test_blank_text_is_never_asked_to_submit(app, srv):
    c = paired(app, srv)
    srv.request_insert("  \n ", True)
    assert c.wait(3) and "submit" not in c.msgs[-1]


def test_set_submit_signal_carries_a_bool_and_rejects_strings(app, srv):
    got = []
    srv.setting.connect(lambda k, v: got.append((k, v)))
    c = paired(app, srv)
    c.send({"type": "set", "key": "submit", "value": True})
    c.send({"type": "set", "key": "submit", "value": "true"})          # not a boolean: dropped
    c.send({"type": "set", "key": "submit", "value": False})
    assert pump(app, lambda: len(got) >= 2)
    settle(app, 0.1)
    assert got == [("submit", True), ("submit", False)] and got[0][1] is True


def test_backend_passes_submit_and_reports_the_outcome(app, srv):
    be = ExtensionBackend(srv, timeout_s=2.5)
    c = paired(app, srv)
    seen = []

    def on(text):
        m = json.loads(text)
        if m["type"] == "insert":
            seen.append(m.get("submit", False))
            c.send({"type": "ack", "id": m["id"], "ok": True, "method": "input-event", "verified": True,
                    "submitted": m["text"] == "sent"})
    c.ws.textMessageReceived.connect(on)
    r = in_thread(app, lambda: be.deliver("sent", submit=True))
    assert r.ok and r.detail == "inserted in the browser and sent"
    r = in_thread(app, lambda: be.deliver("typed", submit=True))
    assert r.ok and r.detail == "inserted in the browser (press Send yourself)"
    r = in_thread(app, lambda: be.deliver("plain"))
    assert r.ok and r.detail == "inserted in the browser"
    assert seen == [True, True, False]


def test_router_never_submits_through_the_clipboard_fallback(app, srv):
    class Clip:
        supports_submit = False
        def __init__(self): self.calls = []
        def deliver(self, text, **kw): self.calls.append((text, kw)); return SendResult(True, "clipboard-only", "ok")
    clip = Clip()
    be = ExtensionBackend(srv, timeout_s=0.3)
    router = DeliveryRouter({"clipboard": clip, "extension": be}, default="clipboard", fallback="clipboard")
    r = in_thread(app, lambda: router.send("one", None, "off", backend="extension", submit=True))   # not connected
    assert r.method == "clipboard-only" and clip.calls == [("one", {})]
    c = paired(app, srv)
    r = in_thread(app, lambda: router.send("two", None, "off", backend="extension", submit=True), timeout=8)   # silent
    assert r.method == "clipboard-only" and clip.calls[-1] == ("two", {})
    router.send("three", None, "off", submit=True)                                   # clipboard selected: submit ignored
    assert clip.calls[-1] == ("three", {})
    assert [m for m in c.msgs if m["type"] == "insert" and m.get("submit")]            # the extension did get submit:true
