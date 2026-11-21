"""End-to-end: the panel's "Mirror my camera (like a mirror)" switch (extension/content/panel.js + background.js) in REAL
Chromium with a fake camera, against the REAL app control server (app_harness.py). Docs: docs/extension_protocol.md, "Mirror".

The app's Mirror setting is the single source of truth (`set mirror` extension -> app, `state.mirror` app -> extension).
  - local camera mode: the app mirrors the frames it sends by itself, so the panel must NOT flip again (no CSS transform);
  - browser camera mode: the frames sent to the app stay raw / un-mirrored (the app reads real hands); the panel flips only
    what it DISPLAYS (CSS scaleX(-1) on the preview canvas) while state.mirror is true.
Same fake camera as test_browser_camera.py (left half red, right half blue)."""
import pytest

pytest.importorskip("playwright")

from test_browser_camera import (  # noqa: E402  (shared helpers/fixtures builders; test functions are NOT imported)
    assert_released, bin_n, close_env, decode, is_red_blue, last_jpeg, make_env, nsets, open_cam_panel,
    turn_on,
)
from test_panel import sent_sets  # noqa: E402
from test_full_chain import open_popup, until  # noqa: E402

FLIP = "matrix(-1, 0, 0, 1, 0, 0)"


@pytest.fixture(scope="module")
def menv(pw, tmp_path_factory):
    e = make_env(pw, tmp_path_factory, "fake")
    yield e
    close_env(e)


@pytest.fixture(autouse=True)
def _tidy(menv):
    yield
    for p in list(menv.ctx.pages):
        if p is not menv.base and not p.is_closed():
            p.close()
    menv.base.bring_to_front()
    menv.app.cmd("allow_browser_camera 0")
    menv.app.cmd("allow_preview 0")
    menv.app.cmd("mirror 1")                                   # the app's default
    menv.base.wait_for_timeout(500)
    menv.worker.evaluate("() => chrome.storage.local.remove(['panelPos', 'panelCollapsed', 'panelHidden'])")


# ---- helpers ----------------------------------------------------------------------------------------------------------
def mswitch(view):
    return view.ev("(() => { const b = QA('.mswitch')[0]; return {checked: b.getAttribute('aria-checked'), role: b.getAttribute('role'), "
                   "label: b.getAttribute('aria-label'), hidden: b.hidden || b.getClientRects().length === 0, "
                   "tag: b.tagName, tab: b.tabIndex}; })()")


def flip(view):
    return view.ev("getComputedStyle(Q('canvas')).transform")


def mirror_sets(env):
    return sent_sets(env, "mirror")


def local_preview_on(env, page, view):
    """The app allows the preview, the user switches 'Show my camera' on (local mode: the app is asked for frames)."""
    n_ap = env.app.count("allow_preview")
    env.app.cmd("allow_preview 1")
    env.app.wait(env.base, "allow_preview", after=n_ap)
    until(page, lambda: not view.ev("QA('.switch')[1].disabled"), msg="local preview allowed")
    n = env.app.count("set", key="preview")
    view.click(".switch", nth=1)
    assert env.app.wait(env.base, "set", after=n, key="preview")["value"] is True
    until(page, lambda: not view.hidden("canvas"), msg="canvas visible")


def send_frame(env, page, view):
    """One preview frame from the app (the harness mirrors its synthetic frame by the app's Mirror flag) painted in the panel."""
    k, n = view.paint_count(), env.app.count("frame_sent")
    env.app.cmd("frame")
    assert env.app.wait(env.base, "frame_sent", after=n)["ok"] is True
    until(page, lambda: view.paint_count() > k, msg="frame painted")


def left_blue(view):
    """The synthetic frame is a blue ramp that grows from left to right: an un-mirrored frame is dark blue on the left."""
    return view.pixel(10, 20)[2]


def set_mirror_via_panel(env, page, view, want):
    n = env.app.count("set", key="mirror")
    view.click(".mswitch")
    assert env.app.wait(env.base, "set", after=n, key="mirror")["value"] is want
    until(page, lambda: mswitch(view)["checked"] == ("true" if want else "false"), msg=f"switch follows state.mirror={want}")


# ---- the switch ---------------------------------------------------------------------------------------------------------
def test_switch_shows_with_the_preview_is_labelled_and_defaults_to_the_apps_setting(menv):
    page, view = open_cam_panel(menv)
    assert mswitch(view)["hidden"] is True                     # nothing is showing yet: no camera area, no switch
    local_preview_on(menv, page, view)
    m = mswitch(view)
    assert m == {"checked": "true", "role": "switch", "label": "Mirror my camera (like a mirror)", "hidden": False,
                 "tag": "BUTTON", "tab": 0}, m              # the app's default is on
    assert "Mirror my camera (like a mirror)" in view.ev("QA('.mswitch')[0].textContent")
    view.click(".switch", nth=1)                               # preview off again: the switch goes with it
    until(page, lambda: view.hidden("canvas") and mswitch(view)["hidden"], msg="switch hides with the camera area")


def test_toggle_sends_a_real_boolean_set_mirror_and_follows_the_apps_state(menv):
    page, view = open_cam_panel(menv)
    local_preview_on(menv, page, view)
    n = len(mirror_sets(menv))
    set_mirror_via_panel(menv, page, view, False)
    set_mirror_via_panel(menv, page, view, True)
    got = mirror_sets(menv)[n:]
    assert got == [{"type": "set", "key": "mirror", "value": False}, {"type": "set", "key": "mirror", "value": True}]
    assert all(type(m["value"]) is bool for m in got)
    # a change made in the app itself (the Settings tick) reaches the panel through `state`
    k = len(mirror_sets(menv))
    menv.app.cmd("mirror 0")
    until(page, lambda: mswitch(view)["checked"] == "false", msg="panel follows the app (off)")
    menv.app.cmd("mirror 1")
    until(page, lambda: mswitch(view)["checked"] == "true", msg="panel follows the app (on)")
    page.wait_for_timeout(300)
    assert len(mirror_sets(menv)) == k                         # following the app never sends anything back (no loop)


def test_the_background_only_forwards_boolean_mirror_values(menv):
    popup = open_popup(menv)                                   # same validated path as the panel's `set` (forwardSet)
    n = len(mirror_sets(menv))
    for bad in ("true", 1, 0, None, "false", [True]):
        res = popup.evaluate("v => chrome.runtime.sendMessage({type: 'popup:set', key: 'mirror', value: v})", bad)
        assert res == {"ok": False}, bad
    popup.wait_for_timeout(300)
    assert mirror_sets(menv)[n:] == []
    assert popup.evaluate("() => chrome.runtime.sendMessage({type: 'popup:set', key: 'mirror', value: false})") == {"ok": True}
    until(menv.base, lambda: len(mirror_sets(menv)) == n + 1, msg="the boolean was forwarded")
    assert mirror_sets(menv)[n:] == [{"type": "set", "key": "mirror", "value": False}]
    popup.close()


def test_switch_is_keyboard_operable_and_focus_is_not_stolen(menv):
    page, view = open_cam_panel(menv)
    local_preview_on(menv, page, view)
    view.ev("QA('.mswitch')[0].focus()")
    n = menv.app.count("set", key="mirror")
    page.keyboard.press("Space")
    assert menv.app.wait(menv.base, "set", after=n, key="mirror")["value"] is False
    until(page, lambda: mswitch(view)["checked"] == "false", msg="Space toggled it")
    page.keyboard.press("Enter")
    assert menv.app.wait(menv.base, "set", after=n + 1, key="mirror")["value"] is True
    until(page, lambda: mswitch(view)["checked"] == "true", msg="Enter toggled it")
    assert page.evaluate("() => window.__enter") == 0          # the page never saw the key
    # a real mouse click keeps the focus in the page's chat box (mousedown is prevented, like every panel control)
    page.click("#f")
    assert page.evaluate("() => document.activeElement && document.activeElement.id") == "f"
    n = menv.app.count("set", key="mirror")
    view.click(".mswitch")
    assert menv.app.wait(menv.base, "set", after=n, key="mirror")["value"] is False
    assert page.evaluate("() => document.activeElement && document.activeElement.id") == "f"


# ---- local mode: the app mirrors, the panel must not flip again --------------------------------------------------------------
def test_local_mode_shows_the_apps_frames_without_an_extra_flip(menv):
    page, view = open_cam_panel(menv)
    local_preview_on(menv, page, view)
    send_frame(menv, page, view)
    assert flip(view) == "none"                                # mirror on: the app flipped the picture, the panel does not
    assert left_blue(view) > 200                               # (a mirrored ramp is bright on the left)
    set_mirror_via_panel(menv, page, view, False)
    send_frame(menv, page, view)                               # the app now sends un-mirrored frames
    assert flip(view) == "none"
    assert left_blue(view) < 60
    set_mirror_via_panel(menv, page, view, True)
    send_frame(menv, page, view)
    assert flip(view) == "none" and left_blue(view) > 200


# ---- browser mode: raw frames to the app, flip only on the display ------------------------------------------------------------
def test_browser_mode_flips_only_the_displayed_canvas_and_frames_to_the_app_stay_unmirrored(menv, tmp_path):
    page, view = open_cam_panel(menv)
    n_ap = menv.app.count("allow_preview")
    menv.app.cmd("allow_preview 1")
    menv.app.wait(menv.base, "allow_preview", after=n_ap)
    until(page, lambda: not view.ev("QA('.switch')[1].disabled"), msg="local preview allowed")
    view.click(".switch", nth=1)                               # Show my camera (kept on when the camera becomes the browser's)
    turn_on(menv, page, view)
    until(page, lambda: not view.hidden("canvas") and not mswitch(view)["hidden"], msg="canvas and mirror switch visible")
    until(page, lambda: view.ev("window.__lingestraPanel.camera().previewed > 3"), msg="local frames painted")
    assert mswitch(view)["checked"] == "true"                  # the app default
    until(page, lambda: flip(view) == FLIP, msg="displayed canvas is flipped while state.mirror is on")

    def raw_to_app():
        """What leaves the extension for the app (spy) AND what the app received (harness dump): red LEFT, blue RIGHT."""
        until(menv.base, lambda: bin_n(menv) >= 1, msg="frames flow")
        assert is_red_blue(decode(last_jpeg(menv)))
        n = menv.app.count("frame_dumped")
        path = tmp_path / "app_frame.jpg"
        menv.app.cmd(f"dump_frame {path}")
        ev = menv.app.wait(menv.base, "frame_dumped", after=n)
        assert ev["bytes"] > 0 and is_red_blue(decode(path.read_bytes()))

    raw_to_app()
    # the canvas pixels are the raw camera picture (left red); only the CSS flips it for the eye
    w, h = view.ev("(() => { const c = Q('canvas'); return [c.width, c.height]; })()")
    l, r = view.pixel(w * 3 // 20, h * 3 // 5), view.pixel(w * 17 // 20, h * 3 // 5)
    assert l[0] > l[2] + 60 and r[2] > r[0] + 60
    set_mirror_via_panel(menv, page, view, False)              # panel -> app -> state.mirror=false -> flip removed
    until(page, lambda: flip(view) == "none", msg="flip removed when mirror is off")
    raw_to_app()
    menv.app.cmd("mirror 1")                                   # the user ticks it in the app: the flip returns
    until(page, lambda: flip(view) == FLIP and mswitch(view)["checked"] == "true", msg="flip back when the app turns mirror on")
    raw_to_app()
    # back to the physical camera (local mode): the app's own preview is mirrored by the app, so the panel does not flip
    k = nsets(menv, "local")
    view.click(".switch", nth=2)
    menv.app.wait(menv.base, "set", after=k, key="camera_source", value="local")
    until(page, lambda: flip(view) == "none", msg="no flip in local mode even though mirror is on")
    assert mswitch(view)["checked"] == "true"
    assert_released(menv, view)
