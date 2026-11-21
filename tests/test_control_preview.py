"""Camera preview for the browser panel: encoder, ControlServer.send_frame, `set preview`, the allow/requested/connected
gate in SessionController and the Settings tick. Offscreen Qt, real QWebSocket clients on 127.0.0.1."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from lingestra.control import protocol as P
from lingestra.control.pairing import PairingManager
from lingestra.control.preview import MAX_BYTES, MAX_WIDTH, PREVIEW_MAX_FPS, PreviewEncoder, PreviewGate
from lingestra.control.server import ControlServer
from lingestra.control.session import SessionController
from test_control_server import Client, pump, settle
from test_control_session import Host, make, reopen

app = QApplication.instance() or QApplication([])
import cv2  # noqa: E402


class BinClient(Client):
    """Client that also records binary messages."""
    def __init__(self, app_, port):
        self.bins = []
        super().__init__(app_, port)
        self.ws.binaryMessageReceived.connect(lambda b: self.bins.append(bytes(b)))


def pair_bin(srv_):
    code = srv_.pairing.new_code()
    c = BinClient(app, srv_.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=code)
    assert c.wait(2) and c.types()[:2] == ["paired", "welcome"]
    assert pump(app, srv_.is_connected)
    return c


def frame(w=640, h=480, noise=False):
    if noise:
        return np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8)
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = 255                      # left half white
    return img


class Clock:
    t = 100.0
    def __call__(self): return self.t


# ---- encoder
def test_encoder_makes_a_small_valid_jpeg():
    for f in (frame(), frame(1920, 1080, noise=True), frame(160, 90)):
        b = PreviewEncoder().encode(f)
        assert b is not None and b[:2] == b"\xff\xd8" and b[-2:] == b"\xff\xd9" and len(b) <= MAX_BYTES
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[1] <= MAX_WIDTH == 360
    big = cv2.imdecode(np.frombuffer(PreviewEncoder().encode(frame(1280, 720)), np.uint8), 1)
    assert big.shape[:2] == (202, 360)                                    # aspect ratio kept
    small = cv2.imdecode(np.frombuffer(PreviewEncoder().encode(frame(160, 90)), np.uint8), 1)
    assert small.shape[:2] == (90, 160)                                   # never upscaled


def test_encoder_mirrors_like_the_app_preview():
    enc = PreviewEncoder(clock=Clock())
    plain = cv2.imdecode(np.frombuffer(enc.encode(frame(), mirror=False), np.uint8), 1)
    enc.reset()
    mirr = cv2.imdecode(np.frombuffer(enc.encode(frame(), mirror=True), np.uint8), 1)
    assert plain[:, :100].mean() > 200 and plain[:, -100:].mean() < 60
    assert mirr[:, :100].mean() < 60 and mirr[:, -100:].mean() > 200


def test_encoder_is_limited_to_the_max_fps_with_an_injected_clock():
    assert PREVIEW_MAX_FPS == 30.0
    clk = Clock(); enc = PreviewEncoder(clock=clk)
    assert enc.encode(frame()) is not None
    clk.t += 0.01
    assert enc.encode(frame()) is None                                    # too soon (10 ms at a 30 fps cap)
    clk.t += 0.02
    assert enc.encode(frame()) is not None                                # ~33 ms since the last frame
    sent = 0
    for _ in range(300):                                                  # 3 s of 100 fps input
        clk.t += 0.01
        sent += enc.encode(frame()) is not None
    assert 80 <= sent <= 100                                              # ~30 fps (a little slack for camera jitter)


def test_encoder_passes_a_30_fps_camera_through_even_with_timing_jitter():
    import random
    rnd = random.Random(3); clk = Clock(); enc = PreviewEncoder(clock=clk)
    sent = 0
    for _ in range(300):                                                  # 10 s of a 30 fps camera, +-3 ms arrival jitter
        clk.t += 1 / 30 + rnd.uniform(-0.003, 0.003)
        sent += enc.encode(frame()) is not None
    assert sent >= 290                                                    # not aliased down to 15 fps by a 32 ms gap


def test_encoder_cap_is_a_parameter():
    clk = Clock(); enc = PreviewEncoder(max_fps=10, clock=clk)
    assert enc.encode(frame()) is not None
    clk.t += 0.05
    assert enc.encode(frame()) is None
    clk.t += 0.06
    assert enc.encode(frame()) is not None


@pytest.mark.parametrize("bad", [None, "x", np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8),
                                 np.zeros((0, 10, 3), np.uint8), np.zeros((10, 10, 3), np.float32)])
def test_encoder_refuses_bad_frames(bad):
    assert PreviewEncoder().encode(bad) is None


def test_gate_needs_allowed_and_requested_and_connected():
    g = PreviewGate()
    assert not g.allowed and not g.active(True) and g.jpeg(frame(), False, True) is None
    assert g.request(True) is False and not g.requested                  # refused while not allowed
    g.set_allowed(True)
    assert g.jpeg(frame(), False, True) is None                          # not requested yet
    g.request(True)
    assert g.jpeg(frame(), False, False) is None                         # not connected
    assert g.jpeg(frame(), False, True)[:2] == b"\xff\xd8"
    g.set_allowed(False)
    assert not g.requested and g.jpeg(frame(), False, True) is None      # switching off drops the request too
    g.set_allowed(True)
    assert not g.active(True)                                            # ... it must be asked for again


# ---- protocol
def test_protocol_preview_setting_and_state_fields():
    assert P.validate_set({"key": "preview", "value": True}) == ("preview", True)
    assert P.validate_set({"key": "preview", "value": False}) == ("preview", False)
    for bad in ("true", 1, 0, None, [], "on"):
        assert P.validate_set({"key": "preview", "value": bad}) is None
    st = P.state()
    assert st["preview_allowed"] is False and st["preview"] is False
    st = P.state(preview_allowed=True, preview=True)
    assert st["preview_allowed"] is True and st["preview"] is True
    assert P.state(preview_allowed="yes", preview=1)["preview"] is False


# ---- ControlServer.send_frame
def jpeg_bytes(n=2000):
    return b"\xff\xd8" + b"\x00" * (n - 4) + b"\xff\xd9"


def test_send_frame_delivers_a_binary_jpeg_to_the_client_only(srv):
    c = pair_bin(srv)
    other = Client(app, srv.port)                                         # unauthenticated: must never get frames
    assert pump(app, lambda: other.opened)
    j = PreviewEncoder().encode(frame())
    assert srv.send_frame(j) is True
    assert pump(app, lambda: len(c.bins) == 1)
    assert c.bins[0] == j and c.bins[0][:2] == b"\xff\xd8"
    assert c.types() == ["paired", "welcome"]                             # nothing else arrived as text
    settle(app)
    assert other.msgs == []


def test_send_frame_refuses_without_client_and_for_bad_frames(srv):
    assert srv.send_frame(jpeg_bytes()) is False                          # no client
    c = pair_bin(srv)
    assert srv.send_frame(b"") is False
    assert srv.send_frame(jpeg_bytes(128 * 1024 + 1)) is False            # over 128 KiB
    assert srv.send_frame(b"not a jpeg") is False
    assert srv.send_frame("text") is False
    assert srv.send_frame(jpeg_bytes(128 * 1024)) is True                 # exactly the limit is fine
    assert pump(app, lambda: len(c.bins) == 1) and len(c.bins[0]) == 128 * 1024
    settle(app)
    assert len(c.bins) == 1


def test_send_frame_skips_while_the_socket_has_unsent_data(srv):
    c = pair_bin(srv)
    real = srv._client

    class Busy:
        sent = []
        def __init__(self, n): self.n = n
        def bytesToWrite(self): return self.n
        def sendBinaryMessage(self, b): Busy.sent.append(bytes(b)); return len(b)

    srv._client = Busy(10)
    assert srv.send_frame(jpeg_bytes()) is False and Busy.sent == []      # skipped, never queued
    srv._client = Busy(0)
    assert srv.send_frame(jpeg_bytes()) is True and len(Busy.sent) == 1
    srv._client = real
    settle(app)
    assert c.bins == []


def test_set_preview_emits_preview_requested_and_validates(srv):
    c = pair_bin(srv)
    got, plain = [], []
    srv.preview_requested.connect(got.append)
    srv.setting.connect(lambda k, v: plain.append((k, v)))
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: got == [True])
    c.send({"type": "set", "key": "preview", "value": False})
    assert pump(app, lambda: got == [True, False])
    for bad in ("true", 1, None):
        c.send({"type": "set", "key": "preview", "value": bad})
    c.send({"type": "set", "key": "submit", "value": True})
    assert pump(app, lambda: plain == [("submit", True)])
    settle(app)
    assert got == [True, False] and srv.is_connected()


# ---- SessionController gate (stand-in window)
@pytest.fixture
def srv():
    s = ControlServer(PairingManager())
    assert s.start(0)
    yield s
    s.stop()
    settle(app, 0.05)


@pytest.fixture
def sess(srv):
    host = Host(); host.allow_preview = False
    s = SessionController(host, srv)
    c = pair_bin(srv)
    s.push_now()
    return host, srv, s, c


def last_state(c):
    return [m for m in c.msgs if m["type"] == "state"][-1]


def test_nothing_binary_is_sent_while_allow_preview_is_off(sess):
    host, srv, s, c = sess
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: len(c.msgs) >= 4 and last_state(c)["preview_allowed"] is False)
    assert last_state(c)["preview"] is False and s.gate.requested is False
    for _ in range(5):
        assert s.feed_preview(frame(), False) is False
        s.gate.encoder.reset()
    settle(app)
    assert c.bins == []


def test_frames_flow_only_when_allowed_requested_and_connected(sess):
    host, srv, s, c = sess
    host.allow_preview = True; s.schedule()
    assert pump(app, lambda: last_state(c)["preview_allowed"] is True)
    assert last_state(c)["preview"] is False
    assert s.feed_preview(frame(), False) is False                        # allowed, but the panel has not asked
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: last_state(c)["preview"] is True)
    s.gate.encoder._clock = Clock()                                       # frozen clock: the limiter is deterministic
    assert s.feed_preview(frame(), True) is True
    assert pump(app, lambda: len(c.bins) == 1) and c.bins[0][:2] == b"\xff\xd8"
    assert s.feed_preview(frame(), True) is False                         # rate limit (same instant as the previous frame)
    c.send({"type": "set", "key": "preview", "value": False})
    assert pump(app, lambda: last_state(c)["preview"] is False)
    s.gate.encoder.reset()
    assert s.feed_preview(frame(), True) is False


def test_switching_the_setting_off_stops_streaming_and_tells_the_client(sess):
    host, srv, s, c = sess
    host.allow_preview = True
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: s.preview_active())
    assert pump(app, lambda: last_state(c)["preview"] is True)
    assert s.feed_preview(frame(), False) is True
    host.allow_preview = False; s.schedule()
    assert pump(app, lambda: last_state(c)["preview"] is False and last_state(c)["preview_allowed"] is False)
    s.gate.encoder.reset()
    n = len(c.bins)
    assert s.feed_preview(frame(), False) is False                        # stopped at once ...
    host.allow_preview = True
    assert s.feed_preview(frame(), False) is False                        # ... and stays off until asked again
    settle(app)
    assert len(c.bins) == n


def test_streaming_stops_on_disconnect_and_a_new_client_starts_with_preview_off(sess):
    host, srv, s, c = sess
    host.allow_preview = True
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: s.preview_active())
    c.close()
    assert pump(app, lambda: not srv.is_connected())
    assert s.gate.requested is False and s.feed_preview(frame(), False) is False
    c2 = pair_bin(srv)                                                    # the cached state must not say preview:true
    assert pump(app, lambda: any(m["type"] == "state" for m in c2.msgs))
    assert pump(app, lambda: last_state(c2)["preview"] is False and last_state(c2)["preview_allowed"] is True)
    assert s.feed_preview(frame(), False) is False
    settle(app)
    assert c2.bins == []


def test_stop_preview_ends_the_stream_when_the_camera_stops(sess):
    host, srv, s, c = sess
    host.allow_preview = True
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: s.preview_active())
    s.stop_preview()
    assert pump(app, lambda: last_state(c)["preview"] is False)
    assert s.feed_preview(frame(), False) is False


# ---- MainWindow
def test_settings_tick_defaults_off_persists_and_pushes_state(tmp_path):
    win = make(tmp_path, control_enabled=True)
    win.show_section("settings")
    assert win.allow_preview is False and win.preview_cb.isChecked() is False
    assert win.preview_cb.text() == "Allow the browser panel to show my camera"
    assert win.store.load_settings().get("allow_preview") in (None, False)
    c = BinClient(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert pump(app, lambda: "state" in c.types())
    st = [m for m in c.msgs if m["type"] == "state"][-1]
    assert st["preview_allowed"] is False and st["preview"] is False
    win.preview_cb.click()
    assert win.allow_preview is True and win.store.load_settings()["allow_preview"] is True
    assert pump(app, lambda: [m for m in c.msgs if m["type"] == "state"][-1]["preview_allowed"] is True)
    win.close()
    w2 = reopen(tmp_path)                                                 # restored from the store
    assert w2.allow_preview is True and w2.preview_cb.isChecked()
    w2.close()


def test_window_streams_frames_only_when_allowed_asked_and_connected(tmp_path):
    win = make(tmp_path, control_enabled=True)
    c = BinClient(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert pump(app, lambda: "state" in c.types())

    def states():
        return [m for m in c.msgs if m["type"] == "state"]

    c.send({"type": "set", "key": "preview", "value": True})
    settle(app)
    win.on_preview(frame(), None)                                         # switch OFF (default): nothing binary at all
    settle(app)
    assert c.bins == [] and states()[-1]["preview"] is False and states()[-1]["preview_allowed"] is False

    win.preview_cb.click()                                                # allow it, then the panel asks
    assert pump(app, lambda: states()[-1]["preview_allowed"] is True)
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: states()[-1]["preview"] is True)
    win.on_preview(frame(), None)
    assert pump(app, lambda: len(c.bins) == 1) and c.bins[0][:2] == b"\xff\xd8"

    win.restart_worker()                                                  # the camera stops: streaming ends
    assert pump(app, lambda: states()[-1]["preview"] is False)
    win.session.gate.encoder.reset()
    win.on_preview(frame(), None)
    settle(app)
    assert len(c.bins) == 1

    c.send({"type": "set", "key": "preview", "value": True})              # ask again, then untick: stops + tells the panel
    assert pump(app, lambda: states()[-1]["preview"] is True)
    win.preview_cb.click()
    assert pump(app, lambda: states()[-1]["preview"] is False and states()[-1]["preview_allowed"] is False)
    win.session.gate.encoder.reset()
    win.on_preview(frame(), None)
    settle(app)
    assert len(c.bins) == 1
    win.close()


# ---- the e2e harness honours the same rule
def test_e2e_harness_frame_command_honours_the_allow_flag():
    import json as _json
    import subprocess
    pr = subprocess.Popen([sys.executable, str(ROOT / "tests" / "e2e_extension" / "app_harness.py")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        hs = _json.loads(pr.stdout.readline())
        c = BinClient(app, hs["port"])
        assert pump(app, lambda: c.opened)
        c.hello(code=hs["code"])
        assert c.wait(2)

        def cmd(line):
            pr.stdin.write(line + "\n"); pr.stdin.flush(); settle(app, 0.4)

        cmd("frame"); c.send({"type": "set", "key": "preview", "value": True}); cmd("frame")
        assert c.bins == []                                                # not allowed: nothing sent, request ignored
        cmd("allow_preview 1"); c.send({"type": "set", "key": "preview", "value": True}); cmd("frame")
        assert len(c.bins) == 1 and c.bins[0][:2] == b"\xff\xd8"
        assert [m for m in c.msgs if m["type"] == "state"][-1]["preview"] is True
        cmd("allow_preview 0"); cmd("frame")
        assert len(c.bins) == 1
        assert [m for m in c.msgs if m["type"] == "state"][-1]["preview_allowed"] is False
        pr.stdin.write("quit\n"); pr.stdin.flush()
        out = [_json.loads(l) for l in pr.stdout.read().splitlines() if l.startswith("{")]
        assert [e["ok"] for e in out if e["event"] == "frame_sent"] == [False, False, True, False]
        assert {"event": "set", "key": "preview", "value": True} in out
    finally:
        pr.kill(); pr.wait()
