"""Browser owns the camera (docs/extension_protocol.md, Phase 3b): RemoteFrameSource, make_source('browser'), the server's
binary camera frames, `set camera_source`, the session / window wiring (settings, status texts, no fallback, silent
preview in browser mode) and the e2e harness commands. Offscreen; throwaway stores under pytest's tmp_path."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QByteArray
from PySide6.QtWidgets import QApplication

from lingestra import features as F
from lingestra.app.worker import RecognitionWorker, make_source
from lingestra.control import protocol as P
from lingestra.control.pairing import PairingManager
from lingestra.control.server import ControlServer
from lingestra.control.session import SessionController
from lingestra.live import sources
from lingestra.live.sources import RemoteFrameSource
from test_control_preview import BinClient, frame as camera_img, pair_bin
from test_control_server import EXT, Client, pump, settle
from test_control_session import Host, free_port, make, reopen

app = QApplication.instance() or QApplication([])
MODEL = str(ROOT / "models" / "demo_family.keras")


def jpeg(w=64, h=48, color=(255, 0, 0), quality=70):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return bytes(buf)


class StubExtractor:
    """Stands in for the (slow) MediaPipe extractor: one NaN landmark frame per image."""
    def __init__(self, video_mode=False): pass
    def process(self, rgb, ts_ms): return np.full((67, 3), np.nan, np.float32)
    def close(self): pass


@pytest.fixture
def stub_extractor(monkeypatch):
    monkeypatch.setattr(F, "LandmarkExtractor", StubExtractor)


def run_iter(src):
    out = []
    th = threading.Thread(target=lambda: out.extend(src), daemon=True)
    th.start()
    return out, th


def wait_for(cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


# ---- RemoteFrameSource
def test_newest_frame_wins_and_the_real_bgr_reaches_last_frame_bgr(stub_extractor):
    src = RemoteFrameSource()
    blue, green, red = jpeg(color=(255, 0, 0)), jpeg(color=(0, 255, 0)), jpeg(64, 48, (0, 0, 255))
    for j in (blue, green, red):
        assert src.push_jpeg(j)
    assert src.frames_received == 3 and src.frames_skipped == 2
    out, th = run_iter(src)                                  # only the newest (red) is ever decoded
    assert wait_for(lambda: len(out) == 1)
    bgr = src.last_frame_bgr
    assert bgr is not None and bgr.shape == (48, 64, 3) and bgr.dtype == np.uint8
    b, g, r = (float(bgr[..., i].mean()) for i in range(3))
    assert r > 200 and b < 60 and g < 60                     # BGR order: the red JPEG
    assert src.aspect == pytest.approx(64 / 48)
    assert out[0][0].shape == (67, 3) and out[0][1] == 0.0   # t = seconds since the first frame
    src.close(); th.join(2)
    assert not th.is_alive() and len(out) == 1


def test_timestamps_are_strictly_increasing_and_start_at_zero(stub_extractor):
    ms = []
    class Rec(StubExtractor):
        def process(self, rgb, ts_ms): ms.append(ts_ms); return super().process(rgb, ts_ms)
    F.LandmarkExtractor = Rec                                # restored by the monkeypatch fixture's undo
    src = RemoteFrameSource()
    out, th = run_iter(src)
    for i in range(5):
        src.push_jpeg(jpeg(color=(i * 40, 0, 0)))
        assert wait_for(lambda i=i: len(out) == i + 1)
    src.close(); th.join(2)
    assert ms[0] == 0 and all(b > a for a, b in zip(ms, ms[1:])) and out[0][1] == 0.0
    assert all(b[1] >= a[1] for a, b in zip(out, out[1:]))


def test_bad_non_jpeg_and_oversized_frames_are_dropped_and_counted(stub_extractor):
    src = RemoteFrameSource()
    big = b"\xff\xd8" + b"\0" * (RemoteFrameSource.MAX_BYTES + 1)
    huge_dims = jpeg(4000, 4000)                              # tiny file, would decode to 16 Mpx
    assert len(huge_dims) < RemoteFrameSource.MAX_BYTES
    for bad in (b"", b"\xff", b"hello world", b"\x89PNG\r\n\x1a\n" + b"0" * 50, b"\xff\xd8\xff\xd9", big, huge_dims,
                b"\xff\xd8" + b"\xff\xe0\x00\x04ab" * 3, None, "text", 12):
        assert src.push_jpeg(bad) is False
    assert src.frames_received == 0 and src.frames_rejected == 11 and src.last_frame_age() is None
    out, th = run_iter(src)
    time.sleep(0.15)
    assert out == [] and src.last_frame_bgr is None            # nothing was decoded
    good = jpeg()
    corrupt = good[:150] + bytes(len(good) - 150)             # real header, destroyed data: passes the cheap checks
    src.push_jpeg(corrupt)
    time.sleep(0.15)
    assert out == [] or src.frames_rejected >= 12             # decode failure: dropped silently and counted
    src.push_jpeg(good)
    assert wait_for(lambda: len(out) >= 1)                    # the stream carries on after a bad frame
    src.close(); th.join(2)


def test_close_ends_iteration_promptly_even_while_waiting(stub_extractor):
    src = RemoteFrameSource()
    out, th = run_iter(src)
    time.sleep(0.1)                                           # the loop is blocked on the empty mailbox
    t0 = time.time(); src.close(); th.join(2)
    assert not th.is_alive() and time.time() - t0 < 0.5
    assert src.push_jpeg(jpeg()) is False                     # closed: nothing is accepted any more
    out2, th2 = run_iter(src)                                 # iterating a closed source ends at once
    th2.join(1)
    assert not th2.is_alive() and out2 == []


def test_no_physical_camera_is_ever_opened(monkeypatch, stub_extractor):
    def boom(*a, **k): raise AssertionError("the physical camera must not be opened")
    monkeypatch.setattr(cv2, "VideoCapture", boom)
    src = RemoteFrameSource()
    src.push_jpeg(jpeg())
    out, th = run_iter(src)
    assert wait_for(lambda: len(out) == 1)
    src.close(); th.join(2)


def test_last_frame_age_and_counters():
    now = [100.0]
    src = RemoteFrameSource(clock=lambda: now[0])
    assert src.last_frame_age() is None and src.frames_received == 0
    src.push_jpeg(jpeg())
    now[0] = 101.5
    assert src.last_frame_age() == pytest.approx(1.5) and src.frames_received == 1


def test_push_is_safe_from_many_threads():
    src = RemoteFrameSource()
    j = jpeg()
    ts = [threading.Thread(target=lambda: [src.push_jpeg(j) for _ in range(50)]) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert src.frames_received == 200 and src.frames_skipped == 199


# ---- make_source / worker
def test_make_source_browser_returns_the_registered_source_and_existing_specs_are_unchanged():
    rs = RemoteFrameSource()
    assert make_source("browser", remote=rs) is rs
    with pytest.raises(RuntimeError):
        make_source("browser")                                # never silently a webcam
    w = make_source("webcam:2")
    assert isinstance(w, sources.WebcamSource) and w.index == 2 and make_source("webcam").index == 0
    assert isinstance(make_source("video:x.mp4"), sources.VideoFileSource)


def test_worker_stop_unblocks_a_waiting_browser_source(stub_extractor):
    rs = RemoteFrameSource()
    w = RecognitionWorker("browser", MODEL, remote_source=rs)
    out, th = run_iter(rs)
    time.sleep(0.1)
    w.stop()                                                  # what the window does when the camera source changes
    th.join(2)
    assert not th.is_alive() and w._stop is True


# ---- protocol
def test_protocol_camera_source_and_state_fields():
    assert P.validate_set({"key": "camera_source", "value": "browser"}) == ("camera_source", "browser")
    assert P.validate_set({"key": "camera_source", "value": "local"}) == ("camera_source", "local")
    for bad in ("remote", "", None, True, 1, "Browser", ["browser"]):
        assert P.validate_set({"key": "camera_source", "value": bad}) is None
    st = P.state()
    assert st["camera_source"] == "local" and st["browser_camera_allowed"] is False and st["camera_stream"] is False
    st = P.state(camera_source="browser", browser_camera_allowed=True, camera_stream=True)
    assert (st["camera_source"], st["browser_camera_allowed"], st["camera_stream"]) == ("browser", True, True)
    assert P.state(camera_source="x", browser_camera_allowed=1, camera_stream="y")["camera_source"] == "local"
    assert P.is_camera_jpeg(jpeg()) and not P.is_camera_jpeg(b"\x89PNG....") and not P.is_camera_jpeg(b"\xff\xd8")
    assert not P.is_camera_jpeg(b"\xff\xd8" + b"0" * P.MAX_CAMERA_FRAME)


# ---- server: binary camera frames
@pytest.fixture
def srv():
    s = ControlServer(PairingManager())
    assert s.start(0)
    yield s
    s.stop()
    settle(app, 0.05)


def send_bin(c, data):
    c.ws.sendBinaryMessage(QByteArray(data))


def test_server_accepts_binary_only_in_browser_mode_from_the_authenticated_client(srv):
    got, reqs, sets = [], [], []
    srv.camera_frame.connect(got.append)
    srv.camera_source_requested.connect(reqs.append)
    srv.setting.connect(lambda k, v: sets.append((k, v)))
    c = pair_bin(srv)
    j = jpeg()
    send_bin(c, j); settle(app)
    assert got == [] and srv.is_connected()                   # default gate: not browser mode -> dropped silently, still connected
    srv.camera_gate = lambda: True
    send_bin(c, j); send_bin(c, b"\x89PNG not a jpeg"); send_bin(c, b"\xff"); send_bin(c, b"")
    assert pump(app, lambda: len(got) == 1)
    settle(app)
    assert got == [j] and srv.is_connected()                  # non-JPEGs ignored without closing the connection
    send_bin(c, b"\xff\xd8" + b"0" * (P.MAX_CAMERA_FRAME + 1))          # over 256 KiB: refused (Qt closes the socket)
    assert pump(app, lambda: not srv.is_connected())
    assert got == [j]
    c.close()
    c2 = pair_bin(srv)
    big_ok = b"\xff\xd8" + b"\0" * (200 * 1024)               # a 200 KiB binary message is within the limit
    send_bin(c2, big_ok)
    assert pump(app, lambda: len(got) == 2) and got[1] == big_ok
    c2.send({"type": "set", "key": "camera_source", "value": "browser"})
    c2.send({"type": "set", "key": "camera_source", "value": "cloud"})
    assert pump(app, lambda: reqs == ["browser"])
    settle(app)
    assert reqs == ["browser"] and sets == []                 # junk ignored; the request never reaches `setting`


def test_text_over_64kib_is_still_refused_after_the_binary_limit_was_raised(srv):
    c = pair_bin(srv)
    c.send(json.dumps({"type": "cmd", "name": "clear", "pad": "a" * (P.MAX_FRAME + 10)}))
    assert pump(app, lambda: not srv.is_connected()) and pump(app, lambda: c.closed)


def test_unauthenticated_binary_is_never_processed_and_closes_the_socket(srv):
    got = []
    srv.camera_gate = lambda: True                            # even if the app were in browser mode
    srv.camera_frame.connect(got.append)
    c = Client(app, srv.port)
    assert pump(app, lambda: c.opened)
    send_bin(c, jpeg())                                       # before hello
    assert pump(app, lambda: c.closed)
    assert got == [] and not srv.is_connected()
    c = Client(app, srv.port)                                 # bad hello, then frames
    assert pump(app, lambda: c.opened)
    c.hello(code="000000"); send_bin(c, jpeg())
    settle(app)
    assert got == [] and not srv.is_connected()


@pytest.mark.parametrize("origin", ["", "https://evil.example", "http://localhost:8080"])
def test_wrong_origin_never_gets_frames_processed(srv, origin):
    got = []
    srv.camera_gate = lambda: True
    srv.camera_frame.connect(got.append)
    c = Client(app, srv.port, origin)
    assert pump(app, lambda: c.closed, 2.0)
    send_bin(c, jpeg()); settle(app)
    assert got == [] and not srv.is_connected()


def test_replaced_client_cannot_feed_frames(srv):
    got = []
    srv.camera_gate = lambda: True
    srv.camera_frame.connect(got.append)
    c1 = pair_bin(srv)
    c2 = pair_bin(srv)                                        # replaces c1
    assert pump(app, lambda: c1.closed)
    send_bin(c1, jpeg()); settle(app)
    assert got == []
    send_bin(c2, jpeg())
    assert pump(app, lambda: len(got) == 1)


# ---- session with a stand-in window
class CamHost(Host):
    def __init__(self):
        super().__init__()
        self.allow_browser_camera, self.camera_source, self.allow_preview = False, "local", False
        self.frames, self.streaming, self.connected = [], False, True
    def set_camera_source(self, v):
        self.calls.append(("camera_source", v))
        if v == "browser" and not self.allow_browser_camera:
            return False
        self.camera_source = v
        return True
    def push_browser_frame(self, j): self.frames.append(j)
    def browser_camera_streaming(self): return self.streaming


@pytest.fixture
def sess():
    host, srv = CamHost(), ControlServer(PairingManager())
    sent = []
    srv.send_state = sent.append
    srv.is_connected = lambda: host.connected
    return host, srv, SessionController(host, srv), sent


def test_not_allowed_request_is_refused_with_a_corrective_state(sess):
    host, srv, s, sent = sess
    s.push_now()
    n = len(sent)
    srv.camera_source_requested.emit("browser")
    assert pump(app, lambda: len(sent) > n)                   # forced state even though nothing changed
    assert sent[-1]["camera_source"] == "local" and sent[-1]["browser_camera_allowed"] is False
    assert host.camera_source == "local"
    n = len(sent)
    srv.camera_source_requested.emit("browser")               # asking again is answered again
    assert pump(app, lambda: len(sent) > n)
    srv.camera_source_requested.emit("moon")                  # junk never reaches the window
    assert ("camera_source", "moon") not in host.calls


def test_allowed_request_switches_and_state_carries_the_camera_fields(sess):
    host, srv, s, sent = sess
    host.allow_browser_camera = True
    srv.camera_source_requested.emit("browser")
    assert pump(app, lambda: sent)
    assert host.camera_source == "browser"
    st = sent[-1]
    assert (st["camera_source"], st["browser_camera_allowed"], st["camera_stream"]) == ("browser", True, False)
    host.streaming = True
    s.push_now()
    assert sent[-1]["camera_stream"] is True
    srv.setting.emit("camera_source", "local")                # also accepted through the generic setting path
    assert host.camera_source == "local"
    s.push_now()
    assert sent[-1]["camera_source"] == "local" and sent[-1]["camera_stream"] is False


def test_session_gate_and_frame_routing(sess):
    host, srv, s, _ = sess
    assert srv.camera_gate() is False                         # default OFF
    srv.camera_frame.emit(b"\xff\xd8abcd")
    assert host.frames == []
    host.allow_browser_camera, host.camera_source = True, "browser"
    assert srv.camera_gate() is True
    srv.camera_frame.emit(b"\xff\xd8abcd")
    assert host.frames == [b"\xff\xd8abcd"]
    host.connected = False
    assert srv.camera_gate() is False
    srv.camera_frame.emit(b"\xff\xd8zzzz")
    assert len(host.frames) == 1
    host.connected, host.allow_browser_camera = True, False   # the tick wins over a stale source value
    assert srv.camera_gate() is False


def test_preview_gate_is_silent_in_browser_mode(sess):
    host, srv, s, sent = sess
    sentf = []
    srv.send_frame = lambda j: sentf.append(j) or True
    host.allow_preview = True
    s.gate.set_allowed(True); s.gate.request(True)
    img = camera_img()
    assert s.feed_preview(img, False) is True and len(sentf) == 1       # local mode: frames flow
    assert s.build_state()["preview"] is True
    host.allow_browser_camera, host.camera_source = True, "browser"
    s.gate.encoder.reset()
    assert s.feed_preview(img, False) is False and len(sentf) == 1      # browser mode: nothing is sent to the panel
    assert s.preview_active() is False and s.build_state()["preview"] is False
    host.camera_source = "local"
    s.gate.encoder.reset()
    assert s.feed_preview(img, False) is True                           # and resumes when switched back


# ---- MainWindow
def test_settings_default_off_persist_and_show_the_hint(tmp_path):
    win = make(tmp_path)
    assert win.allow_browser_camera is False and win.camera_source == "local"
    assert win.browser_cam_cb.text() == "Let the browser provide the camera" and not win.browser_cam_cb.isChecked()
    assert not win.cam_src_sel.isVisibleTo(win.cam_src_sel.parentWidget())   # the chooser only shows once allowed
    texts = " ".join(l.text() for l in win.findChildren(type(win.cam_src_note)))
    assert ("Lingestra stops using your webcam and receives the picture from your browser instead, so Google Meet can "
            "use the camera too. Needs the Lingestra panel open on your call page.") in texts
    saved = win.store.load_settings()
    assert "allow_browser_camera" not in saved or saved["allow_browser_camera"] is False
    win.browser_cam_cb.click()
    assert win.allow_browser_camera is True and win.store.load_settings()["allow_browser_camera"] is True
    assert win.cam_src_sel.isVisibleTo(win.cam_src_sel.parentWidget()) and win.camera_source == "local"
    assert [win.cam_src_sel.itemText(i) for i in range(2)] == ["This computer's webcam", "The browser's camera"]
    win.close()
    w2 = reopen(tmp_path)
    assert w2.allow_browser_camera is True and w2.browser_cam_cb.isChecked() and w2.camera_source == "local"
    w2.close()


def test_camera_source_is_persisted_and_a_stale_value_without_the_tick_is_ignored(tmp_path):
    win = make(tmp_path, camera_source="browser")                      # saved "browser" but never allowed
    assert win.camera_source == "local"
    win.close()
    win = make(tmp_path / "b", allow_browser_camera=True, camera_source="browser")
    win._dev_source = None
    assert win.allow_browser_camera and win.camera_source == "browser" and win._source_spec() == "browser"
    win.close()


def connect_client(win):
    c = BinClient(app, win.control.port)
    assert pump(app, lambda: c.opened)
    c.hello(code=win.pairing.current_code())
    assert pump(app, lambda: "state" in c.types())
    assert pump(app, win.control.is_connected)
    return c


def states(c):
    return [m for m in c.msgs if m["type"] == "state"]


def go_browser(win, c):
    win._dev_source = None                                             # tests use a recording; the real spec is the webcam
    win.browser_cam_cb.click()
    win.cam_src_sel.setCurrentIndex(win.cam_src_sel.findData("browser"))


def test_switching_needs_the_tick_and_a_client_and_restarts_the_worker(tmp_path):
    win = make(tmp_path, control_enabled=True)
    win._dev_source = None
    w1 = win.worker
    assert w1.spec == "landmarks:x.npy" or w1.spec == "webcam"
    # not allowed: refused, nothing restarts
    assert win.set_camera_source("browser") is False and win.camera_source == "local" and win.worker is w1
    c = connect_client(win)
    c.send({"type": "set", "key": "camera_source", "value": "browser"})  # not allowed: refused with a corrective state
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "local" and len(states(c)) >= 2)
    n = len(states(c))
    c.send({"type": "set", "key": "camera_source", "value": "browser"})
    assert pump(app, lambda: len(states(c)) > n)                       # forced answer
    assert states(c)[-1]["camera_source"] == "local" and states(c)[-1]["browser_camera_allowed"] is False
    assert win.worker is w1
    win.browser_cam_cb.click()                                         # allowed, still local
    assert pump(app, lambda: states(c)[-1]["browser_camera_allowed"] is True) and states(c)[-1]["camera_source"] == "local"
    assert win.worker is w1
    c.send({"type": "set", "key": "camera_source", "value": "browser"})
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "browser")
    w2 = win.worker
    assert w2 is not w1 and w2.spec == "browser" and w2.remote_source is win._remote and win._remote is not None
    assert win.camera_source == "browser" and win.store.load_settings()["camera_source"] == "browser"
    assert win.cam_src_sel.currentData() == "browser" and not win.cam_sel.isEnabled()
    c.send({"type": "set", "key": "camera_source", "value": "local"})
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "local")
    w3 = win.worker
    assert w3 is not w2 and w3.spec != "browser" and w3.remote_source is None and win._remote is None
    assert win.store.load_settings()["camera_source"] == "local"
    # the settings control: picking the browser camera without a client is refused with an explanation
    c.close()
    assert pump(app, lambda: not win.control.is_connected())
    win.cam_src_sel.setCurrentIndex(win.cam_src_sel.findData("browser"))
    assert win.camera_source == "local" and win.cam_src_sel.currentData() == "local" and win.worker is w3
    assert "Connect your browser" in win.cam_src_note.text()
    win.close()


def test_unticking_the_allow_switch_returns_to_the_webcam_and_tells_the_panel(tmp_path):
    win = make(tmp_path, control_enabled=True)
    c = connect_client(win)
    go_browser(win, c)
    assert win.camera_source == "browser" and win.worker.spec == "browser"
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "browser")
    win.browser_cam_cb.click()
    assert win.allow_browser_camera is False and win.camera_source == "local" and win.worker.spec != "browser"
    assert not win.cam_src_sel.isVisibleTo(win.cam_src_sel.parentWidget())
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "local" and states(c)[-1]["browser_camera_allowed"] is False)
    saved = win.store.load_settings()
    assert saved["allow_browser_camera"] is False and saved["camera_source"] == "local"
    win.close()


def test_frames_flow_from_the_socket_to_the_remote_source_only_in_browser_mode(tmp_path):
    win = make(tmp_path, control_enabled=True)
    c = connect_client(win)
    send_bin(c, jpeg()); settle(app)
    assert win._remote is None                                         # local mode: dropped before reaching anything
    go_browser(win, c)
    rs = win._remote
    assert rs is not None and rs.frames_received == 0
    send_bin(c, jpeg(80, 60, (0, 255, 0)))
    assert pump(app, lambda: rs.frames_received == 1)
    send_bin(c, b"not a jpeg"); send_bin(c, b"\xff\xd8\xff\xd9")
    settle(app)
    assert rs.frames_received == 1 and win.control.is_connected()
    assert pump(app, lambda: states(c)[-1]["camera_stream"] is True)   # `state` tells the panel frames are arriving
    win.close()


def test_status_texts_waiting_working_stopped_and_no_fallback(tmp_path):
    win = make(tmp_path, control_enabled=True)
    c = connect_client(win)
    go_browser(win, c)
    waiting = "Waiting for the browser camera..."
    assert win.cam_status.text() == waiting and win.worker.spec == "browser"
    rs = win._remote
    now = [time.monotonic()]
    rs._clock = lambda: now[0]
    send_bin(c, jpeg())
    assert pump(app, lambda: rs.frames_received == 1)
    win._update_camera_status()
    assert win.cam_status.text() == "Browser camera working."
    now[0] += 2.5                                                      # frames stop for > 2 s
    win._update_camera_status()
    assert win.cam_status.text() == "Browser camera stopped - open your call page or switch back."
    assert win.browser_camera_streaming() is False
    assert pump(app, lambda: states(c)[-1]["camera_stream"] is False)
    assert win.camera_source == "browser" and win.worker.spec == "browser"   # no automatic fallback to the webcam
    w_before = win.worker
    c.close()                                                          # the browser goes away
    assert pump(app, lambda: not win.control.is_connected())
    assert win.camera_source == "browser" and win.worker is w_before and win.worker.spec == "browser"
    assert pump(app, lambda: win.cam_status.text() == waiting)         # mode kept, waiting text shown
    assert win.store.load_settings()["camera_source"] == "browser"
    win.close()


def test_preview_to_the_panel_is_silent_in_browser_mode_but_the_apps_own_view_works(tmp_path, monkeypatch):
    win = make(tmp_path, control_enabled=True)
    c = connect_client(win)
    win.preview_cb.click()
    assert pump(app, lambda: states(c)[-1]["preview_allowed"] is True)
    c.send({"type": "set", "key": "preview", "value": True})
    assert pump(app, lambda: states(c)[-1]["preview"] is True)
    img = camera_img()
    win.on_preview(img, None)
    assert pump(app, lambda: len(c.bins) == 1)                         # local mode: the preview flows
    go_browser(win, c)
    assert pump(app, lambda: states(c)[-1]["camera_source"] == "browser" and states(c)[-1]["preview"] is False)
    shown = []
    win.camera.update_view = lambda f, lm: shown.append(f)
    monkeypatch.setattr(type(win.stage), "camera_visible", property(lambda self: True))
    win.session.gate.encoder.reset()
    win.on_preview(img, None)
    settle(app)
    assert len(c.bins) == 1                                            # nothing more went to the panel
    assert win.session.feed_preview(img, True) is False
    assert len(shown) == 1 and shown[0] is img                         # the app's own preview window keeps working
    win.close()


def test_window_close_releases_the_remote_source(tmp_path, stub_extractor):
    win = make(tmp_path, control_enabled=True)
    c = connect_client(win)
    go_browser(win, c)
    rs = win._remote
    out, th = run_iter(rs)
    time.sleep(0.1)
    win.close()
    th.join(2)
    assert not th.is_alive() and win._remote is None


# ---- e2e harness (the extension tests drive this process)
def test_e2e_harness_browser_camera_commands(tmp_path):
    pr = subprocess.Popen([sys.executable, str(ROOT / "tests" / "e2e_extension" / "app_harness.py")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    dump = tmp_path / "frame.jpg"
    try:
        hs = json.loads(pr.stdout.readline())
        c = BinClient(app, hs["port"])
        assert pump(app, lambda: c.opened)
        c.hello(code=hs["code"])
        assert c.wait(2)

        def cmd(line, secs=0.4):
            pr.stdin.write(line + "\n"); pr.stdin.flush(); settle(app, secs)

        send_bin(c, jpeg()); settle(app)                                  # local mode: dropped
        c.send({"type": "set", "key": "camera_source", "value": "browser"}); settle(app, 0.4)   # not allowed: refused
        assert states(c)[-1]["camera_source"] == "local" and states(c)[-1]["browser_camera_allowed"] is False
        cmd("camera_source browser")                                      # the app-side command honours the flag too
        assert states(c)[-1]["camera_source"] == "local"
        cmd("allow_browser_camera 1")
        assert states(c)[-1]["browser_camera_allowed"] is True
        c.send({"type": "set", "key": "camera_source", "value": "browser"}); settle(app, 0.4)
        assert states(c)[-1]["camera_source"] == "browser" and states(c)[-1]["preview"] is False
        for i in range(5):
            send_bin(c, jpeg(96, 72, (10 * i, 200, 30)))
        settle(app, 1.4)
        assert states(c)[-1]["camera_stream"] is True
        cmd(f"dump_frame {dump}")
        cmd("camera_source local")
        assert states(c)[-1]["camera_source"] == "local"
        send_bin(c, jpeg()); settle(app)                                  # back to local: dropped again
        pr.stdin.write("quit\n"); pr.stdin.flush()
        out = [json.loads(l) for l in pr.stdout.read().splitlines() if l.startswith("{")]
    finally:
        pr.kill(); pr.wait()
    sets = [e for e in out if e["event"] == "set" and e["key"] == "camera_source"]
    assert [e["value"] for e in sets] == ["browser", "browser"]
    counts = [e["count"] for e in out if e["event"] == "browser_frames"]
    assert counts and counts[-1] == 5 and counts == sorted(counts)
    fd = [e for e in out if e["event"] == "frame_dumped"][0]
    assert fd["width"] == 96 and fd["height"] == 72 and fd["bytes"] == dump.stat().st_size > 0
    assert dump.read_bytes()[:2] == b"\xff\xd8"
    assert [e["ok"] for e in out if e["event"] == "camera_source"] == [False, True]
