"""End-to-end: "the browser owns the camera" (extension/content/camera.js + panel.js + background.js) in REAL Chromium with a
synthetic camera, against the REAL app control server (app_harness.py), protocol "Phase 3b additions".

The camera is Chromium's fake device fed with a known picture (--use-file-for-fake-video-capture, a y4m file: left half red,
right half blue, a white box) so un-mirrored output can be verified. Frames are inspected where they leave the extension (a
test-only spy on WebSocket.send in the service worker that records sizes, the JPEG magic and the LAST frame) and where they
arrive (harness `browser_frames` / `dump_frame`). The panel lives in a closed shadow root: it is read from the extension's
isolated world over CDP (PanelView). `navigator.mediaDevices.getUserMedia` is spied on in that same isolated world, so
every track the extension ever opens can be checked for readyState "ended". Frame bytes are only decoded in memory."""
import base64
import io
import time

import pytest

pytest.importorskip("playwright")

from test_full_chain import (  # noqa: E402  (shared helpers; test functions are NOT imported)
    EXT_DIR, Env, Harness, _serve, disable_site, enable_site, open_popup, until,
)
from test_panel import (  # noqa: E402
    PanelView, clear_prefs, open_more, sent_sets, site_enabled,
)


# ---- the fake camera file ---------------------------------------------------------------------------------------------
def write_y4m(path, frames=15, w=640, h=480):
    """A 30 fps I420 video: left half red, right half blue, a white box that wobbles (not left/right symmetric)."""
    import numpy as np
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
        for i in range(frames):
            rgb = np.zeros((h, w, 3), np.uint8)
            rgb[:, : w // 2] = (220, 30, 30)
            rgb[:, w // 2:] = (30, 30, 220)
            x0 = 20 + (i * 4) % 40
            rgb[20:100, x0:x0 + 80] = (255, 255, 255)
            rgb = np.clip(rgb.astype(np.int16) + np.random.default_rng(i).integers(-12, 13, rgb.shape), 0, 255).astype(np.uint8)  # picture-like size
            r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
            y = 0.299 * r + 0.587 * g + 0.114 * b
            u, v = (b - y) * 0.564 + 128, (r - y) * 0.713 + 128
            sub = lambda p: p.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
            f.write(b"FRAME\n" + np.clip(y, 0, 255).astype(np.uint8).tobytes()
                    + np.clip(sub(u), 0, 255).astype(np.uint8).tobytes() + np.clip(sub(v), 0, 255).astype(np.uint8).tobytes())


SPY = """() => {
    globalThis.__bin = { n: 0, t: [], sizes: [], bad: 0, maxBuf: 0, last: null };
    const o = WebSocket.prototype.send;
    WebSocket.prototype.send = function (d) {
        if (d instanceof ArrayBuffer) {
            const u = new Uint8Array(d);
            const b = globalThis.__bin;
            b.n++; b.t.push(performance.now()); b.sizes.push(u.length);
            if (u[0] !== 0xff || u[1] !== 0xd8) b.bad++;
            b.maxBuf = Math.max(b.maxBuf, this.bufferedAmount);
            b.last = u;
        }
        return o.call(this, d);
    };
}"""


def make_env(pw, tmp_path_factory, kind):
    """kind: "fake" = fake camera + auto-accepted prompt; "denied" = fake camera, prompt not accepted (headless denies)."""
    e = Env()
    e.site_a, e.site_b = _serve(), _serve()
    e.url_a = f"http://127.0.0.1:{e.site_a.server_address[1]}"
    e.url_b = f"http://127.0.0.1:{e.site_b.server_address[1]}"
    e.app = Harness()
    ext = str(EXT_DIR)
    args = ["--headless=new", f"--disable-extensions-except={ext}", f"--load-extension={ext}", "--no-first-run", "--no-default-browser-check"]
    if kind in ("fake", "denied"):
        y4m = tmp_path_factory.mktemp("cam") / "pattern.y4m"
        write_y4m(y4m)
        args += ["--use-fake-device-for-media-stream", f"--use-file-for-fake-video-capture={y4m}"]
    if kind == "fake":
        args += ["--use-fake-ui-for-media-stream"]
    e.ctx = pw.chromium.launch_persistent_context(
        user_data_dir=str(tmp_path_factory.mktemp("cam_profile")), headless=False, args=args, ignore_default_args=["--disable-extensions"])
    if kind == "fake":
        for url in (e.url_a, e.url_b):
            e.ctx.grant_permissions(["camera"], origin=url)
    e.worker = e.ctx.service_workers[0] if e.ctx.service_workers else e.ctx.wait_for_event("serviceworker", timeout=20000)
    e.ext_id = e.worker.url.split("/")[2]
    e.base = e.ctx.new_page()
    e.base.goto("about:blank")
    e.popup_url = f"chrome-extension://{e.ext_id}/popup/popup.html"
    e.install_spy()
    e.worker.evaluate("""() => {
        const o = WebSocket.prototype.send;
        WebSocket.prototype.send = function (d) { globalThis.__sock = this; return o.call(this, d); };
    }""")
    e.worker.evaluate(SPY)
    popup = open_popup(e)
    popup.evaluate("(p) => chrome.storage.local.set({port: p})", e.app.port)
    popup.fill("#code", e.app.code)
    popup.click("#pair")
    e.app.wait(e.base, "paired")
    e.app.wait(e.base, "connected", up=True)
    until(e.base, lambda: e.worker.evaluate("() => !!globalThis.__sock"), msg="socket captured")
    popup.close()
    return e


def close_env(e):
    e.ctx.close()
    e.app.close()
    e.site_a.shutdown()
    e.site_b.shutdown()


@pytest.fixture(scope="module")
def cenv(pw, tmp_path_factory):
    e = make_env(pw, tmp_path_factory, "fake")
    yield e
    close_env(e)


@pytest.fixture(scope="module")
def denied_env(pw, tmp_path_factory):
    e = make_env(pw, tmp_path_factory, "denied")
    yield e
    close_env(e)


@pytest.fixture(autouse=True)
def _tidy(request):
    yield
    for name in ("cenv", "denied_env"):
        if name not in request.fixturenames:
            continue
        env = request.getfixturevalue(name)
        for p in list(env.ctx.pages):
            if p is not env.base and not p.is_closed():
                p.close()
        env.base.bring_to_front()
        env.app.cmd("allow_browser_camera 0")
        env.app.cmd("allow_preview 0")
        env.base.wait_for_timeout(400)
        clear_prefs(env)


# ---- helpers ----------------------------------------------------------------------------------------------------------
def bin_n(env):
    return env.worker.evaluate("() => __bin.n")


def bin_reset(env):
    env.worker.evaluate("() => { const b = __bin; b.n = 0; b.t = []; b.sizes = []; b.bad = 0; b.maxBuf = 0; }")


def last_jpeg(env):
    return bytes(env.worker.evaluate("() => Array.from(__bin.last || [])"))


def decode(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    return im.convert("RGB")


def is_red_blue(im):
    """Un-mirrored: red on the LEFT, blue on the RIGHT (the source picture; a mirrored image would be the other way round)."""
    w, h = im.size
    l, r = im.getpixel((w * 3 // 20, h * 3 // 5)), im.getpixel((w * 17 // 20, h * 3 // 5))
    return l[0] > l[2] + 60 and r[2] > r[0] + 60


def allow_browser(env, flag):
    n = env.app.count("allow_browser_camera")
    env.app.cmd(f"allow_browser_camera {1 if flag else 0}")
    env.app.wait(env.base, "allow_browser_camera", after=n)


def bswitch(view):
    return view.ev("(() => { const b = QA('.switch')[2]; return {disabled: b.disabled, checked: b.getAttribute('aria-checked')}; })()")


def cam_info(view):
    return view.ev("window.__lingestraPanel.camera()")


def spy_gum(view):
    """Wrap getUserMedia in the extension's own JS world: counts calls and keeps every stream (for readyState checks)."""
    view.ev("""(() => {
        if (window.__gum) return true;
        window.__gum = {calls: 0, streams: []};
        const md = navigator.mediaDevices;
        const o = md.getUserMedia.bind(md);
        md.getUserMedia = async (c) => { window.__gum.calls++; const s = await o(c); window.__gum.streams.push(s); return s; };
        return true;
    })()""")


def gum_calls(view):
    return view.ev("window.__gum ? window.__gum.calls : 0")


def tracks(view):
    return view.ev("window.__gum ? window.__gum.streams.flatMap(s => s.getTracks().map(t => t.readyState)) : []")


def wait_set(env, value, n):
    return env.app.wait(env.base, "set", after=n, key="camera_source", value=value)


def nsets(env, value):
    return env.app.count("set", key="camera_source", value=value)


def open_cam_panel(env, name="chat_button.html", base=None):
    """Like test_panel.open_panel, but the panel shows the REAL state of the app (no injected state, which would also
    contradict an ongoing capture)."""
    base = base or env.url_a
    page = env.ctx.new_page()
    page.goto(f"{base}/{name}")
    if not site_enabled(env, base):
        enable_site(env, page)
    page.bring_to_front()
    until(env.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel host")
    view = PanelView(env, page)
    until(page, view.has_ui, msg="panel ui")
    env.app.cmd("state")
    until(page, lambda: view.text(".conn") == "Connected to Lingestra" and not view.hidden(".ctl"), msg="panel shows state")
    open_more(view)
    spy_gum(view)
    return page, view


def turn_on(env, page, view):
    """Allow it in the app, press the panel's switch, wait until frames arrive at the app side of the socket."""
    allow_browser(env, True)
    until(page, lambda: not bswitch(view)["disabled"], msg="browser camera switch enabled")
    n = nsets(env, "browser")
    bin_reset(env)
    view.click(".switch", nth=2)
    wait_set(env, "browser", n)
    until(page, lambda: (cam_info(view) or {}).get("running"), timeout=15, msg="capture running")
    until(env.base, lambda: bin_n(env) >= 5, timeout=15, msg="frames leave the extension")


def assert_released(env, view, settle=0.4):
    """Every track the extension opened is ended and no more frames leave the extension."""
    until(env.base, lambda: tracks(view) and all(t == "ended" for t in tracks(view)), msg="all camera tracks ended")
    env.base.wait_for_timeout(int(settle * 1000))
    a = bin_n(env)
    env.base.wait_for_timeout(600)
    assert bin_n(env) == a, "frames still leave the extension after the camera was released"


# ---- local mode: nothing runs --------------------------------------------------------------------------------------------
def test_local_mode_never_touches_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    allow_browser(cenv, True)                                  # the app allows it, but the user never turned the switch on
    n_sets = len(sent_sets(cenv, "camera_source"))
    page.wait_for_timeout(1500)
    assert gum_calls(view) == 0
    assert cam_info(view) is None                              # no capture controller was even created
    assert tracks(view) == []
    assert bin_n(cenv) == 0
    assert len(sent_sets(cenv, "camera_source")) == n_sets     # no unsolicited `set camera_source`
    assert bswitch(view) == {"disabled": False, "checked": "false"}
    assert view.hidden(".camchip")


def test_switch_is_disabled_with_a_hint_while_the_app_does_not_allow_it(cenv):
    allow_browser(cenv, False)
    page, view = open_cam_panel(cenv)
    allow_browser(cenv, False)                                 # push the app's real state (not allowed) to the panel
    until(page, lambda: bswitch(view)["disabled"], msg="disabled")
    assert bswitch(view) == {"disabled": True, "checked": "false"}
    assert "Turn on 'Let the browser provide the camera' in Lingestra > Settings" in view.text(".bcamnote")
    assert not view.hidden(".bcamnote")
    assert "Use the browser's camera for Lingestra" in view.ev("QA('.switch')[2].textContent")
    n = len(sent_sets(cenv, "camera_source"))
    view.click(".switch", nth=2)
    page.wait_for_timeout(400)
    assert len(sent_sets(cenv, "camera_source")) == n and gum_calls(view) == 0
    allow_browser(cenv, True)
    until(page, lambda: not bswitch(view)["disabled"] and view.hidden(".bcamnote"), msg="enabled once allowed")


# ---- capture, encode, relay ----------------------------------------------------------------------------------------------
def test_frames_are_jpeg_small_unmirrored_and_fast_enough(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    bin_reset(cenv)
    t0 = time.time()
    page.wait_for_timeout(3000)
    secs = time.time() - t0
    stats = cenv.worker.evaluate("() => ({n: __bin.n, bad: __bin.bad, maxBuf: __bin.maxBuf, max: Math.max(...__bin.sizes), min: Math.min(...__bin.sizes)})")
    fps = stats["n"] / secs
    print(f"\nBROWSER CAMERA relay: {fps:.1f} fps, frame bytes {stats['min']}..{stats['max']}, mode {cam_info(view)['mode']}")
    assert fps >= 15 and fps <= 31, fps                         # target 30 fps, never above it
    assert stats["bad"] == 0                                    # every binary message starts with FF D8
    assert stats["max"] <= 256 * 1024 and stats["min"] > 500
    assert stats["maxBuf"] <= 128 * 1024                        # back-pressure: never sent into a backed-up socket
    data = last_jpeg(cenv)
    assert data[:2] == b"\xff\xd8"
    im = decode(data)
    assert im.size[0] <= 640 and im.size[1] <= 480 and im.size == (640, 480)
    assert is_red_blue(im), "frame is mirrored or not the camera picture"
    info = cam_info(view)
    assert info["sent"] - info["acked"] in (0, 1)
    # status texts and indicator
    until(page, lambda: view.text(".bcamstatus") == "Browser camera on - Lingestra is using it", msg="app sees the stream")
    assert not view.hidden(".camchip") and "Camera on" in view.text(".camchip")
    assert bswitch(view)["checked"] == "true"


@pytest.mark.parametrize("mode", ["processor", "rvfc", "timer"])
def test_every_frame_source_keeps_the_rate(cenv, mode):
    """MediaStreamTrackProcessor (preferred, independent of page rendering), requestVideoFrameCallback and a plain timer."""
    page, view = open_cam_panel(cenv)
    if mode != "processor":
        view.ev("delete window.MediaStreamTrackProcessor")
    if mode == "timer":
        view.ev("delete HTMLVideoElement.prototype.requestVideoFrameCallback")
    turn_on(cenv, page, view)
    assert cam_info(view)["mode"] == mode
    bin_reset(cenv)
    page.wait_for_timeout(3000)
    n = bin_n(cenv)
    assert n >= 45, (mode, n)                                  # >= 15 fps over 3 s
    assert is_red_blue(decode(last_jpeg(cenv)))


def test_capture_keeps_running_while_the_tab_is_hidden_and_the_panel_collapsed(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    view.ev("(() => { Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'hidden'}); "
            "document.dispatchEvent(new Event('visibilitychange')); return true; })()")
    view.click(".icon")                                        # collapse (the first icon button)
    until(page, lambda: view.ev("window.__lingestraPanel.state().collapsed"), msg="collapsed")
    bin_reset(cenv)
    page.wait_for_timeout(1500)
    assert bin_n(cenv) >= 20
    assert set(tracks(view)) == {"live"}
    assert not view.hidden(".camchip")                         # the indicator stays visible in the title bar
    view.click(".icon")                                        # expand again


def test_single_frame_in_flight_and_stale_frames_are_dropped_not_queued(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    view.ev("(() => { window.__maxIn = 0; setInterval(() => { const i = window.__lingestraPanel.camera(); "
            "if (i) window.__maxIn = Math.max(window.__maxIn, i.sent - i.acked); }, 4); return true; })()")
    page.wait_for_timeout(1500)
    assert view.ev("window.__maxIn") <= 1                      # never more than one frame between panel and background
    # Freeze the service worker for 500 ms: it cannot ack, so the camera frames of that time must be dropped, not queued.
    n0 = bin_n(cenv)
    cenv.worker.evaluate("() => { setTimeout(() => { const t = Date.now(); while (Date.now() - t < 500); }, 0); return true; }")
    page.wait_for_timeout(150)
    before = cam_info(view)
    page.wait_for_timeout(250)
    mid = cam_info(view)                                       # still inside the freeze
    assert mid["sent"] - before["sent"] == 0, (before, mid)    # one frame is waiting for its ack: nothing else was posted
    assert mid["dropped"] - before["dropped"] >= 5, (before, mid)
    page.wait_for_timeout(300)
    page.wait_for_timeout(1000)
    after = cam_info(view)
    assert after["sent"] > mid["sent"]                         # and it flows again
    assert bin_n(cenv) - n0 <= 1 + 31 * 1.6                    # no burst of queued frames afterwards (<= ~30 fps)
    assert view.ev("window.__maxIn") <= 1


def test_background_drops_frames_while_the_socket_is_backed_up(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    cenv.worker.evaluate("() => Object.defineProperty(globalThis.__sock, 'bufferedAmount', {configurable: true, get: () => 5000000})")
    page.wait_for_timeout(400)
    a = bin_n(cenv)
    acked0 = cam_info(view)["acked"]
    page.wait_for_timeout(1000)
    assert bin_n(cenv) == a                                    # nothing is sent into a backed-up socket
    assert cam_info(view)["acked"] > acked0 + 5                # ... but each frame is still answered, so the panel keeps going
    cenv.worker.evaluate("() => { delete globalThis.__sock.bufferedAmount; }")
    until(cenv.base, lambda: bin_n(cenv) > a + 5, msg="flows again when the socket drains")


# ---- true end to end with the app --------------------------------------------------------------------------------------
def test_end_to_end_frames_reach_the_app_and_stop_when_switched_back_to_local(cenv, tmp_path):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    def total():
        return ([0] + [e["count"] for e in cenv.app.snapshot() if e.get("event") == "browser_frames"])[-1]
    c0 = total()
    until(cenv.base, lambda: total() >= c0 + 20, timeout=10, msg="the app's accepted-frame count grows")
    out = tmp_path / "frame.jpg"
    n = cenv.app.count("frame_dumped")
    cenv.app.cmd(f"dump_frame {out}")
    dumped = cenv.app.wait(cenv.base, "frame_dumped", after=n)
    assert dumped.get("error") is None and 5_000 < dumped["bytes"] <= 256 * 1024
    assert (dumped["width"], dumped["height"]) == (640, 480)
    im = decode(out.read_bytes())
    assert is_red_blue(im)
    until(page, lambda: view.text(".bcamstatus") == "Browser camera on - Lingestra is using it", msg="app reports the stream")
    # back to local from the panel: the camera is released and the app stops receiving
    n = nsets(cenv, "local")
    view.click(".switch", nth=2)
    wait_set(cenv, "local", n)
    assert_released(cenv, view)
    until(page, lambda: bswitch(view)["checked"] == "false" and view.hidden(".camchip"), msg="switch and indicator off")
    c = cenv.app.count("browser_frames")
    page.wait_for_timeout(1500)
    final = [e["count"] for e in cenv.app.snapshot() if e.get("event") == "browser_frames"][-1]
    assert cenv.app.count("browser_frames") <= c + 1           # at most the trailing count line of the last frames
    page.wait_for_timeout(1200)
    assert [e["count"] for e in cenv.app.snapshot() if e.get("event") == "browser_frames"][-1] == final
    popup = open_popup(cenv)
    until(popup, lambda: "Lingestra's own camera" in popup.inner_text("#camera-mode"), msg="popup shows the camera mode (read only)")
    popup.close()


def test_app_side_switch_back_to_local_releases_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    cenv.app.cmd("camera_source local")                        # the user switches back in Lingestra
    assert_released(cenv, view)
    until(page, lambda: bswitch(view)["checked"] == "false", msg="switch follows the app state")
    assert gum_calls(view) == 1


def test_unticking_the_app_option_releases_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    allow_browser(cenv, False)
    assert_released(cenv, view)
    until(page, lambda: bswitch(view)["disabled"], msg="switch disabled again")


# ---- every way of stopping releases the camera ----------------------------------------------------------------------------
def test_closing_the_panel_stops_the_camera_and_switches_to_local(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    n = nsets(cenv, "local")
    view.click("button[aria-label^='Hide']")
    wait_set(cenv, "local", n)
    assert_released(cenv, view)
    until(cenv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel gone")


def test_collapsing_the_panel_does_not_stop_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    n = nsets(cenv, "local")
    view.click(".icon")
    until(page, lambda: view.ev("window.__lingestraPanel.state().collapsed"), msg="collapsed")
    bin_reset(cenv)
    page.wait_for_timeout(1200)
    assert bin_n(cenv) >= 15 and set(tracks(view)) == {"live"}
    assert nsets(cenv, "local") == n
    assert not view.hidden(".camchip")


def test_disabling_the_site_stops_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    n = nsets(cenv, "local")
    disable_site(cenv, page)
    wait_set(cenv, "local", n)
    assert_released(cenv, view)
    until(cenv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel removed")
    enable_site(cenv, page)


def test_navigating_away_releases_the_camera_before_the_page_goes(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    view.ev("(() => { addEventListener('pagehide', () => sessionStorage.setItem('lg_trk', JSON.stringify("
            "window.__gum.streams.flatMap(s => s.getTracks().map(t => t.readyState))))); return true; })()")
    page.goto(f"{cenv.url_a}/plain_input.html")
    assert page.evaluate("() => sessionStorage.getItem('lg_trk')") == '["ended"]'
    until(cenv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 1, msg="panel on the new page")
    view2 = PanelView(cenv, page)
    until(page, view2.has_ui, msg="panel ui")
    page.wait_for_timeout(800)
    assert cam_info(view2) is None                             # the new page does not capture: it is not the owner


def test_closing_the_tab_stops_the_capture_and_frees_the_slot_for_another_tab(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    n_local = nsets(cenv, "local")
    page.close()
    cenv.base.wait_for_timeout(500)
    a = bin_n(cenv)
    cenv.base.wait_for_timeout(700)
    assert bin_n(cenv) == a                                    # nothing leaves the extension any more
    assert nsets(cenv, "local") == n_local                     # protocol: no automatic fallback, the user switches back
    # another tab can now take over: its switch shows the app's browser mode, off + on makes it the owner
    page2, view2 = open_cam_panel(cenv)
    allow_browser(cenv, True)
    cenv.app.cmd("state")
    until(page2, lambda: bswitch(view2)["checked"] == "true", msg="switch mirrors state.camera_source")
    assert view2.text(".bcamstatus") in ("Waiting for the camera...", "Browser camera on - Lingestra is using it")
    view2.click(".switch", nth=2)                              # off
    wait_set(cenv, "local", n_local)
    until(page2, lambda: bswitch(view2)["checked"] == "false", msg="off")
    n = nsets(cenv, "browser")
    bin_reset(cenv)
    view2.click(".switch", nth=2)                              # on
    wait_set(cenv, "browser", n)
    until(cenv.base, lambda: bin_n(cenv) >= 5, timeout=15, msg="frames from the second tab")
    assert is_red_blue(decode(last_jpeg(cenv)))


def test_websocket_disconnect_releases_the_camera_and_it_does_not_resume_by_itself(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    calls = gum_calls(view)
    cenv.app.cmd("stop")
    cenv.app.wait(cenv.base, "stopped")
    assert_released(cenv, view)
    until(page, lambda: view.text(".conn") == "Not connected to Lingestra", msg="panel shows offline")
    n = cenv.app.count("connected", up=True)
    cenv.app.cmd("start")
    cenv.app.wait(cenv.base, "connected", after=n, up=True, timeout=30)
    until(page, lambda: view.text(".conn") == "Connected to Lingestra", timeout=15, msg="panel reconnected")
    bin_reset(cenv)
    page.wait_for_timeout(1500)
    assert gum_calls(view) == calls and bin_n(cenv) == 0      # no capture without the user turning the switch on again


# ---- only one capture tab ------------------------------------------------------------------------------------------------
def test_a_second_tab_is_refused_with_a_visible_message(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    page2, view2 = open_cam_panel(cenv, base=cenv.url_b)
    allow_browser(cenv, True)                                  # push the real state (browser mode) to both panels
    until(page2, lambda: view2.text(".bcamstatus") == "The camera is shared from another tab.", msg="second tab knows")
    assert bswitch(view2)["checked"] == "false"
    n = nsets(cenv, "browser")
    view2.click(".switch", nth=2)
    until(page2, lambda: "already shared from another tab" in view2.text(".cammsg") and not view2.hidden(".cammsg"), msg="refusal message")
    page2.wait_for_timeout(300)
    assert nsets(cenv, "browser") == n                        # nothing was asked of the app
    assert gum_calls(view2) == 0 and cam_info(view2) is None
    assert set(tracks(view)) == {"live"}                       # the first tab is not disturbed
    bin_reset(cenv)
    page.wait_for_timeout(800)
    assert bin_n(cenv) >= 10


# ---- errors ---------------------------------------------------------------------------------------------------------------
def error_case(env, expect, reject_with=None):
    """Press the switch with the app allowing it; the browser (or `reject_with`, a DOMException name forced in the
    extension's world for errors Chromium cannot produce here) refuses the camera."""
    page, view = open_cam_panel(env)
    if reject_with:
        view.ev("(() => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException('test', %r)); "
                "window.__gum.calls = 0; return true; })()" % reject_with)
    allow_browser(env, True)
    until(page, lambda: not bswitch(view)["disabled"], msg="enabled")
    n_b, n_l = nsets(env, "browser"), nsets(env, "local")
    bin_reset(env)
    view.click(".switch", nth=2)
    wait_set(env, "browser", n_b)
    until(page, lambda: not view.hidden(".cammsg"), timeout=15, msg="error message shown")
    assert expect in view.text(".cammsg"), view.text(".cammsg")
    wait_set(env, "local", n_l)                                # the extension asks the app to go back to local
    until(page, lambda: bswitch(view)["checked"] == "false", msg="switch off again")
    assert tracks(view) == [] and view.hidden(".camchip") and bin_n(env) == 0
    calls = gum_calls(view)
    page.wait_for_timeout(800)
    assert gum_calls(view) == calls and calls <= 1             # and it does not retry by itself


def test_permission_denied_shows_a_message_and_goes_back_to_local(denied_env):
    error_case(denied_env, "did not give this page the camera")


def test_no_camera_shows_a_message_and_goes_back_to_local(cenv):
    error_case(cenv, "No camera was found", reject_with="NotFoundError")


def test_camera_in_use_shows_a_message_and_goes_back_to_local(cenv):
    error_case(cenv, "in use by another program", reject_with="NotReadableError")


# ---- preview in browser mode ------------------------------------------------------------------------------------------------
def test_browser_mode_preview_is_local_and_the_app_is_never_asked_for_preview_frames(cenv):
    page, view = open_cam_panel(cenv)
    n_ap = cenv.app.count("allow_preview")
    cenv.app.cmd("allow_preview 1")
    cenv.app.wait(cenv.base, "allow_preview", after=n_ap)
    until(page, lambda: not view.ev("QA('.switch')[1].disabled"), msg="local preview allowed")
    n = cenv.app.count("set", key="preview")
    view.click(".switch", nth=1)                               # local mode: the app is asked for preview frames
    assert cenv.app.wait(cenv.base, "set", after=n, key="preview")["value"] is True
    turn_on(cenv, page, view)                                  # browser mode: the app is told to stop and never asked again
    assert cenv.app.wait(cenv.base, "set", after=n + 1, key="preview")["value"] is False
    sets_before = len(sent_sets(cenv, "preview"))
    assert not view.ev("QA('.switch')[1].disabled")
    until(page, lambda: (cam_info(view) or {}).get("previewed", 0) > 20, timeout=10, msg="local frames painted")
    a = cam_info(view)["previewed"]
    page.wait_for_timeout(2000)
    rate = (cam_info(view)["previewed"] - a) / 2.0
    print(f"\nBROWSER CAMERA local preview: {rate:.1f} fps")
    assert rate >= 15                                          # straight from the camera, not through the app
    assert not view.hidden("canvas")
    w, h = view.ev("(() => { const c = Q('canvas'); return [c.width, c.height]; })()")
    assert 0 < w <= 640 and 0 < h <= 480
    l, r = view.pixel(w * 3 // 20, h * 3 // 5), view.pixel(w * 17 // 20, h * 3 // 5)
    assert l[0] > l[2] + 60 and r[2] > r[0] + 60               # the panel shows the camera image
    assert len(sent_sets(cenv, "preview")) == sets_before
    assert not any(m["value"] is True for m in sent_sets(cenv, "preview")[n + 1:])
    assert view.hidden(".live")                                # no "Camera preview on" (that is the app's preview)
    # back to local: the app preview is requested again (switch is still on)
    m = cenv.app.count("set", key="preview")
    view.click(".switch", nth=2)
    assert cenv.app.wait(cenv.base, "set", after=m, key="preview")["value"] is True


# ---- last: forgetting the computer -----------------------------------------------------------------------------------------
def test_forgetting_the_computer_stops_the_camera(cenv):
    page, view = open_cam_panel(cenv)
    turn_on(cenv, page, view)
    popup = open_popup(cenv, page)
    popup.click("#forget")
    popup.close()
    page.bring_to_front()
    assert_released(cenv, view)
    until(cenv.base, lambda: page.evaluate("() => document.querySelectorAll('lingestra-panel').length") == 0, msg="panel removed")
